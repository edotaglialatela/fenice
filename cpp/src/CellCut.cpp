// The cut-cell wall on the adaptive mesh (CellPhysics::ibm_cut): CutWall2 on a window of the finest level round the body. The body band
// keeps every cell the wall reads at the finest level, so the wall's cells are leaves of one size, its faces are faces between two of them,
// and the subcycling never meets it (no coarse-fine face in the band).
//
// Several ranks (cut_allgather set): every rank runs the whole wall in the serial order from the states of the whole zone, gathered from
// their owners (each rank sends those of the zone leaves it owns), and writes only what it owns: the residuals of its band leaves, and the
// faces of the band it computes (a face shared by two ranks is computed by both, from the same fits). The sliver links gather the group
// members' residuals, the redistribution the zone's stage states. So the wall's operations, its loads and its wave speed are the serial
// ones on every rank, for any number of ranks.
#include "fv/CellFlux.hpp"

#include <algorithm>
#include <stdexcept>

namespace fv {

void CellFluxEngine::cut_setup(const CellMesh& m) {
    if (cut_wall_ || cut_wall3_ || !cut_wall()) return;
    if (phys_.ibm_velocity) throw std::invalid_argument("ibm_wall = cut needs a static body (for now)");
    // the body's geometry (its polygon, closest wall points and curvature), kept with the wall
    cut_body_ = std::make_shared<ImmersedBoundary>(moving_geometry(m));
    if (m.dim == 3) {   // the octree: CutWall3 (CellCut3.cpp)
        cut3_setup(m);
        return;
    }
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

std::vector<int> CellFluxEngine::cut_zone_fine_cells(const CellMesh& m) {
    cut_setup(m);
    std::vector<int> out;
    if (!cut_wall_) return out;
    const CutGeometry& g = *cut_geo_;
    const int nw = cut_wall_->mesh().nx, NX = m.nx_at(m.max_level);
    for (const int c : cut_wall_->zone()) out.push_back((g.j0 + c / nw) * NX + (g.i0 + c % nw));
    return out;
}

bool CellFluxEngine::cut_owns(int c) const {
    const int l = cut_leaf_[static_cast<size_t>(c)];
    return l >= 0 && (owned_mask_.empty() || owned_mask_[static_cast<size_t>(l)]);
}

void CellFluxEngine::map_cut_cells(const CellMesh& m, const CellMesh* whole, int known) {
    cut_ready_ = false;
    leaf_cut_.clear();
    cut_bface_all_.clear();
    cut_bface_.clear();
    cut_wface_.clear();
    if (cut_wall3_) {
        map_cut_cells3(m, whole, known);
        return;
    }
    if (!cut_wall_) return;
    const CutWall2& w = *cut_wall_;
    const Mesh& wm = w.mesh();
    const CutGeometry& g = *cut_geo_;
    const int M = m.max_level;
    // ready when every zone cell is a finest-level leaf of the whole mesh: a fact given (the ranks' count, CellParallel), or looked up
    if (known == 0) return;
    if (known < 0) {
        const CellMesh& all = whole ? *whole : m;
        for (const int c : w.zone())
            if (all.find(M, g.i0 + c % wm.nx, g.j0 + c / wm.nx) < 0) return;
    }
    // the zone's leaves this mesh holds (a rank's share holds a part of it)
    cut_leaf_.assign(static_cast<size_t>(wm.num_cells()), -1);
    for (const int c : w.zone()) cut_leaf_[static_cast<size_t>(c)] = m.find(M, g.i0 + c % wm.nx, g.j0 + c / wm.nx);
    leaf_cut_.assign(static_cast<size_t>(nleaf_), -1);
    for (const int c : w.band_cells()) {
        const int leaf = cut_leaf_[static_cast<size_t>(c)], i = c % wm.nx, j = c / wm.nx;
        if (leaf < 0) continue;
        leaf_cut_[static_cast<size_t>(leaf)] = c;
        const int wf[4] = {wm.xface(i, j), wm.xface(i + 1, j), wm.yface(i, j), wm.yface(i, j + 1)};
        for (int s = 0; s < 4; ++s) {
            const int k0 = m.side_ptr[static_cast<size_t>(4 * leaf + s)], k1 = m.side_ptr[static_cast<size_t>(4 * leaf + s + 1)];
            if (k1 - k0 != 1) continue;   // a side the share does not hold (its leaf is not owned: nothing of it is computed here)
            const int f = m.side_face[static_cast<size_t>(k0)];
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            if (face.kind == CellFaceKind::CoarseFine) throw std::logic_error("cut-cell wall: a face of its band is a coarse-fine face");
            cut_wface_[wf[s]] = f;
            if (face.kind == CellFaceKind::Interior) cut_bface_all_.push_back(f);
        }
    }
    std::sort(cut_bface_all_.begin(), cut_bface_all_.end());
    cut_bface_all_.erase(std::unique(cut_bface_all_.begin(), cut_bface_all_.end()), cut_bface_all_.end());
    cut_R_.assign(static_cast<size_t>(wm.num_cells()), State{});
    cut_ready_ = true;
    cut_filter_faces(m);
}

void CellFluxEngine::cut_filter_faces(const CellMesh& m) {
    cut_bface_.clear();
    // (a build of a rank's share has no lists yet: set_partition makes them, and filters again)
    if (!cut_ready_ || lface_.size() <= static_cast<size_t>(m.max_level)) return;
    // the band faces this rank computes (every one without a partition)
    const std::vector<int>& mine = lface_[static_cast<size_t>(m.max_level)];
    std::vector<int> sorted(mine.begin(), mine.end());
    std::sort(sorted.begin(), sorted.end());
    for (const int f : cut_bface_all_)
        if (std::binary_search(sorted.begin(), sorted.end(), f)) cut_bface_.push_back(f);
}

void CellFluxEngine::cut_gather_zone(const Field& src, int b, int e) {
    CutWall2& w = *cut_wall_;
    Field& Ug = w.states();
    std::vector<double> mine;
    std::vector<char> filled(Ug.size(), 0);   // (before a partition every rank sends the whole zone: the same states several times)
    for (const int c : w.zone()) {
        const int l = cut_leaf_[static_cast<size_t>(c)];
        if (!cut_owns(c) || l < b || l >= e) continue;
        const State& u = src[static_cast<size_t>(l - b)];
        if (!cut_allgather) {
            Ug[static_cast<size_t>(c)] = u;
            filled[static_cast<size_t>(c)] = 1;
            continue;
        }
        mine.push_back(static_cast<double>(c));
        mine.insert(mine.end(), u.begin(), u.end());
    }
    if (cut_allgather) {
        std::vector<double> all;
        cut_allgather(mine, all);
        for (size_t k = 0; k + 6 <= all.size(); k += 6) {
            const size_t c = static_cast<size_t>(all[k]);
            for (int q = 0; q < kNVar; ++q) Ug[c][static_cast<size_t>(q)] = all[k + 1 + static_cast<size_t>(q)];
            filled[c] = 1;
        }
    }
    for (const int c : w.zone())
        if (!filled[static_cast<size_t>(c)]) throw std::logic_error("cut-cell wall: the states of its zone are not all at hand");
}

void CellFluxEngine::cut_pass(const CellMesh& m, const double* u_target, double& s) {
    if (cut_wall3_) {
        cut3_pass(m, u_target, s);
        return;
    }
    CutWall2& w = *cut_wall_;
    const Mesh& wm = w.mesh();
    cut_gather_zone(*us_, 0, nleaf_);
    const auto held = [&](int c) { return cut_owns(c); };
    const auto face_of = [&](int wf) {
        const auto it = cut_wface_.find(wf);
        if (it == cut_wface_.end()) throw std::logic_error("cut-cell wall: a face of the band is not mapped");
        return it->second;
    };
    if (muscl_) {
        // the faces of the band cells this rank computes: the reconstruction's states (collected, not solved), each band cell's side
        // replaced by its fit's value at the face's wetted midpoint, then the Riemann problems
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
        if (w.is_cut(c) || !held(c)) continue;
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
        // engine's own viscous flux (the one that leaf receives), the wall shear (the residuals of the band cells this rank does not own
        // are not written: a face it does not hold counts zero there)
        w.keep_residuals(held, [&](int c) -> const State& { return cut_R_[static_cast<size_t>(c)]; });
        const auto ordinary = [&](int a, int b, bool xface) -> State {
            (void)b;
            const int i = a % wm.nx, j = a / wm.nx;
            const auto it = cut_wface_.find(xface ? wm.xface(i + 1, j) : wm.yface(i, j + 1));
            return it == cut_wface_.end() ? State{} : Fv_[static_cast<size_t>(it->second)];
        };
        s = std::max(s, w.viscous(*phys_.ns, ordinary, held, [&](int c, const State& r) { cut_R_[static_cast<size_t>(c)] = r; }));
    }
    cut_loads_ = w.loads();
}

void CellFluxEngine::cut_links(Field& R, int cb, int ce) const {
    if (cut_wall3_) cut_links_of(*cut_wall3_, R, cb, ce);
    else cut_links_of(*cut_wall_, R, cb, ce);
}

template <class Wall>
void CellFluxEngine::cut_links_of(const Wall& wall, Field& R, int cb, int ce) const {
    const auto leaf_of = [&](int c) { return cut_leaf_[static_cast<size_t>(c)]; };
    const auto mine = [&](int c) { return cut_owns(c) && leaf_of(c) >= cb && leaf_of(c) < ce; };
    std::vector<State> got;   // several ranks: every member's residual, by window cell
    if (cut_allgather) {
        std::vector<double> send, all;
        for (const std::vector<int>& grp : wall.link_groups())
            for (const int c : grp)
                if (mine(c)) {
                    send.push_back(static_cast<double>(c));
                    const State& r = R[static_cast<size_t>(leaf_of(c) - cb)];
                    send.insert(send.end(), r.begin(), r.end());
                }
        cut_allgather(send, all);
        got.assign(static_cast<size_t>(wall.mesh().num_cells()), State{});
        for (size_t k = 0; k + 6 <= all.size(); k += 6)
            for (int q = 0; q < kNVar; ++q) got[static_cast<size_t>(all[k])][static_cast<size_t>(q)] = all[k + 1 + static_cast<size_t>(q)];
    }
    wall.link_residuals(mine,
                              [&](int c) -> const State& {
                                  if (cut_allgather) return got[static_cast<size_t>(c)];
                                  const int l = leaf_of(c);
                                  if (l < cb || l >= ce) throw std::logic_error("cut-cell wall: a linked cell's residual is not at hand");
                                  return R[static_cast<size_t>(l - cb)];
                              },
                              [&](int c, const State& r) { R[static_cast<size_t>(leaf_of(c) - cb)] = r; });
}

void CellFluxEngine::cut_post_stage(const CellMesh& m, Field& Ul, int b) {
    (void)m;
    if (!cut_ready_) return;
    if (cut_wall3_) {
        cut3_post_stage(Ul, b);
        return;
    }
    CutWall2& w = *cut_wall_;
    const int e = b + static_cast<int>(Ul.size());
    cut_gather_zone(Ul, b, e);
    w.post_stage();
    const Field& Ug = w.states();
    const auto put = [&](int c) {
        const int l = cut_leaf_[static_cast<size_t>(c)];
        if (cut_owns(c) && l >= b && l < e) Ul[static_cast<size_t>(l - b)] = Ug[static_cast<size_t>(c)];
    };
    for (const int c : w.touched()) put(c);
    for (const std::vector<int>& grp : w.link_groups())
        for (size_t t = 1; t < grp.size(); ++t) put(grp[t]);
}

void CellFluxEngine::cut_link_states(const CellMesh& m, Field& U) {
    (void)m;
    if (!cut_ready_) return;
    if (cut_wall3_) {
        cut3_link_states(U);
        return;
    }
    CutWall2& w = *cut_wall_;
    cut_gather_zone(U, 0, nleaf_);
    Field& Ug = w.states();
    w.link_states(Ug);
    for (const std::vector<int>& grp : w.link_groups())
        for (const int c : grp)
            if (cut_owns(c)) U[static_cast<size_t>(cut_leaf_[static_cast<size_t>(c)])] = Ug[static_cast<size_t>(c)];
}

double CellFluxEngine::fluid_fraction(const CellMesh& m, int leaf) const {
    if (!solid_.empty() && solid_[static_cast<size_t>(leaf)]) return 0.0;
    if (m.level[static_cast<size_t>(leaf)] != m.max_level) return 1.0;
    if (cut_wall3_) return cut3_fluid_fraction(m, leaf);
    if (!cut_wall_) return 1.0;
    const CutGeometry& g = *cut_geo_;
    const Mesh& w = cut_wall_->mesh();
    const int i = m.ci[static_cast<size_t>(leaf)] - g.i0, j = m.cj[static_cast<size_t>(leaf)] - g.j0;
    if (i < 0 || i >= w.nx || j < 0 || j >= w.ny) return 1.0;
    return g.alpha[static_cast<size_t>(w.cell(i, j))];
}

}   // namespace fv
