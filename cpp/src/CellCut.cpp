// The cut-cell wall on the adaptive mesh (CellPhysics::ibm_cut): CutWall2 on a window of the finest level round the body. The body band
// keeps every cell the wall reads at the finest level, so the wall's cells are leaves of one size, its faces are faces between two of them,
// and the subcycling never meets it (no coarse-fine face in the band).
#include "fv/CellFlux.hpp"

#include <algorithm>
#include <stdexcept>

namespace fv {

void CellFluxEngine::cut_setup(const CellMesh& m) {
    if (cut_wall_ || !cut_wall()) return;
    if (m.dim == 3) throw std::invalid_argument("ibm_wall = cut is not available on the 3-D adaptive mesh (for now)");
    if (phys_.ibm_velocity) throw std::invalid_argument("ibm_wall = cut needs a static body (for now)");
    // the body's geometry (its polygon, closest wall points and curvature), kept with the wall
    cut_body_ = std::make_shared<ImmersedBoundary>(moving_geometry(m));
    const int M = m.max_level;
    const Mesh fine = generate_cartesian_mesh(m.Lx, m.Ly, m.nx_at(M), m.ny_at(M), m.x0, m.y0);
    const Polygon2D poly = cut_body_->boundary_polygon();
    int i0 = 0, j0 = 0;
    const Mesh win = cut_window(fine, poly, i0, j0);
    cut_geo_ = std::make_shared<const CutGeometry>(build_cut_geometry(win, poly, i0, j0));
    cut_wall_ = std::make_shared<CutWall2>(win, cut_geo_, *cut_body_, eos_, riemann_, phys_.cut_options);
}

void CellFluxEngine::cut_mask(std::vector<char>& mask, int nx_fine) const {
    const CutGeometry& g = *cut_geo_;
    const Mesh& w = cut_wall_->mesh();
    for (int c = 0; c < w.num_cells(); ++c)
        mask[static_cast<size_t>(g.j0 + c / w.nx) * nx_fine + (g.i0 + c % w.nx)] = g.alpha[static_cast<size_t>(c)] == 0.0 ? 1 : 0;
}

std::vector<int> CellFluxEngine::cut_fine_cells(const CellMesh& m) {
    cut_setup(m);
    std::vector<int> out;
    if (!cut_wall_) return out;
    const CutGeometry& g = *cut_geo_;
    const int nw = cut_wall_->mesh().nx, NX = m.nx_at(m.max_level);
    for (const int c : g.cut) out.push_back((g.j0 + c / nw) * NX + (g.i0 + c % nw));
    return out;
}

void CellFluxEngine::map_cut_cells(const CellMesh& m) {
    cut_ready_ = false;
    leaf_cut_.clear();
    cut_bface_.clear();
    cut_wface_.clear();
    if (!cut_wall_) return;
    const CutWall2& w = *cut_wall_;
    const Mesh& wm = w.mesh();
    const CutGeometry& g = *cut_geo_;
    const int M = m.max_level;
    cut_leaf_.assign(static_cast<size_t>(wm.num_cells()), -1);
    for (const int c : w.zone()) {
        const int leaf = m.find(M, g.i0 + c % wm.nx, g.j0 + c / wm.nx);
        if (leaf < 0) return;   // not (yet) a finest-level leaf: the wall is not ready
        cut_leaf_[static_cast<size_t>(c)] = leaf;
    }
    leaf_cut_.assign(static_cast<size_t>(nleaf_), -1);
    for (const int c : w.band_cells()) {
        const int leaf = cut_leaf_[static_cast<size_t>(c)], i = c % wm.nx, j = c / wm.nx;
        leaf_cut_[static_cast<size_t>(leaf)] = c;
        const int wf[4] = {wm.xface(i, j), wm.xface(i + 1, j), wm.yface(i, j), wm.yface(i, j + 1)};
        for (int s = 0; s < 4; ++s) {
            const int k0 = m.side_ptr[static_cast<size_t>(4 * leaf + s)], k1 = m.side_ptr[static_cast<size_t>(4 * leaf + s + 1)];
            if (k1 - k0 != 1) return;
            const int f = m.side_face[static_cast<size_t>(k0)];
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            if (face.kind == CellFaceKind::CoarseFine) return;   // a band face across a level jump: not ready
            cut_wface_[wf[s]] = f;
            if (face.kind == CellFaceKind::Interior) cut_bface_.push_back(f);
        }
    }
    std::sort(cut_bface_.begin(), cut_bface_.end());
    cut_bface_.erase(std::unique(cut_bface_.begin(), cut_bface_.end()), cut_bface_.end());
    cut_R_.assign(static_cast<size_t>(wm.num_cells()), State{});
    cut_ready_ = true;
}

void CellFluxEngine::cut_pass(const CellMesh& m, const double* u_target, double& s) {
    CutWall2& w = *cut_wall_;
    const Mesh& wm = w.mesh();
    const Field& U = *us_;
    Field& Ug = w.states();
    for (const int c : w.zone()) Ug[static_cast<size_t>(c)] = U[static_cast<size_t>(cut_leaf_[static_cast<size_t>(c)])];
    const auto held = [](int) { return true; };
    const auto face_of = [&](int wf) {
        const auto it = cut_wface_.find(wf);
        if (it == cut_wface_.end()) throw std::logic_error("cut-cell wall: a face of the band is not mapped");
        return it->second;
    };
    if (muscl_) {
        // the faces of the band cells: the reconstruction's states (collected, not solved), each band cell's side replaced by its fit's value
        // at the face's wetted midpoint, then the Riemann problems
        collect_ = true;
        collect_level_ = m.max_level;
        fluxes(m, cut_bface_, u_target);
        collect_ = false;
        w.reconstruct([&](int wf, bool right, const State& st) {
            const auto it = cut_wface_.find(wf);
            if (it != cut_wface_.end()) (right ? PR_ : PL_)[static_cast<size_t>(it->second)] = st;
        });
        for (const int f : cut_bface_) {
            double sm = 0.0;
            F_[static_cast<size_t>(f)] = riemann_.face_flux(PL_[static_cast<size_t>(f)], PR_[static_cast<size_t>(f)], m.faces[static_cast<size_t>(f)].axis, sm);
            s = std::max(s, sm);
        }
    }
    // the band cells' convective residuals: the cut cells from their wetted faces and the wall, the others the plain flux balance (as gather)
    w.fluxes(muscl_ != nullptr, held, [&](int wf) { return &F_[static_cast<size_t>(face_of(wf))]; },
             [&](int c, const State& r) { cut_R_[static_cast<size_t>(c)] = r; }, s);
    for (const int c : w.band_cells()) {
        if (w.is_cut(c)) continue;
        const int leaf = cut_leaf_[static_cast<size_t>(c)], i = c % wm.nx, j = c / wm.nx;
        const int wf[4] = {wm.xface(i, j), wm.xface(i + 1, j), wm.yface(i, j), wm.yface(i, j + 1)};
        State G[4];
        for (int k = 0; k < 4; ++k) {
            const int f = face_of(wf[k]);
            const double len = m.faces[static_cast<size_t>(f)].length;
            for (int q = 0; q < kNVar; ++q) G[k][q] = F_[static_cast<size_t>(f)][q] * len;
        }
        const double inv_area = 1.0 / m.area(leaf);
        State& r = cut_R_[static_cast<size_t>(c)];
        for (int q = 0; q < kNVar; ++q) r[q] = ((0.0 - (G[1][q] - G[0][q])) - (G[3][q] - G[2][q])) * inv_area;
    }
    if (phys_.ns) {
        // the band's viscous part: the faces between two band cells from their fits, the faces shared with an ordinary leaf with the
        // engine's own viscous flux (the one that leaf receives), the wall shear
        w.keep_residuals(held, [&](int c) -> const State& { return cut_R_[static_cast<size_t>(c)]; });
        const auto ordinary = [&](int a, int b, bool xface) -> State {
            (void)b;
            const int i = a % wm.nx, j = a / wm.nx;
            return Fv_[static_cast<size_t>(face_of(xface ? wm.xface(i + 1, j) : wm.yface(i, j + 1)))];
        };
        s = std::max(s, w.viscous(*phys_.ns, ordinary, held, [&](int c, const State& r) { cut_R_[static_cast<size_t>(c)] = r; }));
    }
    cut_loads_ = w.loads();
}

void CellFluxEngine::cut_links(Field& R, int cb, int ce) const {
    const auto leaf_of = [&](int c) { return cut_leaf_[static_cast<size_t>(c)]; };
    cut_wall_->link_residuals([&](int c) { return leaf_of(c) >= cb && leaf_of(c) < ce; },
                              [&](int c) -> const State& {
                                  const int l = leaf_of(c);
                                  if (l < cb || l >= ce) throw std::logic_error("cut-cell wall: a linked cell's residual is not at hand");
                                  return R[static_cast<size_t>(l - cb)];
                              },
                              [&](int c, const State& r) { R[static_cast<size_t>(leaf_of(c) - cb)] = r; });
}

void CellFluxEngine::cut_post_stage(const CellMesh& m, Field& Ul, int b) {
    (void)m;
    if (!cut_ready_) return;
    CutWall2& w = *cut_wall_;
    Field& Ug = w.states();
    const int e = b + static_cast<int>(Ul.size());
    const auto local = [&](int c) {
        const int l = cut_leaf_[static_cast<size_t>(c)];
        if (l < b || l >= e) throw std::logic_error("cut-cell wall: a cell of its zone is not among the leaves advanced");
        return static_cast<size_t>(l - b);
    };
    for (const int c : w.zone()) Ug[static_cast<size_t>(c)] = Ul[local(c)];
    w.post_stage();
    for (const int c : w.touched()) Ul[local(c)] = Ug[static_cast<size_t>(c)];
    for (const std::vector<int>& grp : w.link_groups())
        for (size_t t = 1; t < grp.size(); ++t) Ul[local(grp[t])] = Ug[static_cast<size_t>(grp[t])];
}

void CellFluxEngine::cut_link_states(const CellMesh& m, Field& U) {
    (void)m;
    if (!cut_ready_) return;
    CutWall2& w = *cut_wall_;
    Field& Ug = w.states();
    for (const int c : w.zone()) Ug[static_cast<size_t>(c)] = U[static_cast<size_t>(cut_leaf_[static_cast<size_t>(c)])];
    w.link_states(Ug);
    for (const std::vector<int>& grp : w.link_groups())
        for (const int c : grp) U[static_cast<size_t>(cut_leaf_[static_cast<size_t>(c)])] = Ug[static_cast<size_t>(c)];
}

double CellFluxEngine::fluid_fraction(const CellMesh& m, int leaf) const {
    if (!solid_.empty() && solid_[static_cast<size_t>(leaf)]) return 0.0;
    if (!cut_wall_ || m.level[static_cast<size_t>(leaf)] != m.max_level) return 1.0;
    const CutGeometry& g = *cut_geo_;
    const Mesh& w = cut_wall_->mesh();
    const int i = m.ci[static_cast<size_t>(leaf)] - g.i0, j = m.cj[static_cast<size_t>(leaf)] - g.j0;
    if (i < 0 || i >= w.nx || j < 0 || j >= w.ny) return 1.0;
    return g.alpha[static_cast<size_t>(w.cell(i, j))];
}

}   // namespace fv
