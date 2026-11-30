// The cut-cell wall on the octree (CellPhysics::ibm_cut on a 3-D adaptive mesh): CutWall3 on a window of the finest level round the body, as
// CellCut.cpp does in 2-D. The body band (seven finest cells round the surface) keeps every cell the wall reads at the finest level. The faces
// of the band on a z side of the domain take the fits' states too (an extruded body reaches them): on a periodic z axis the face across the
// seam, on a z wall the boundary face with the side's ghost of the fit's state. Several ranks: the gathers of CellCut.cpp.
#include "fv/CellFlux.hpp"

#include <algorithm>
#include <stdexcept>

namespace fv {

void CellFluxEngine::cut3_setup(const CellMesh& m) {
    const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M), NZ = m.nz_at(M);
    if (static_cast<long long>(NX) * NY * NZ > 2147483647LL)
        throw std::invalid_argument("ibm_wall = cut: the finest level has more than 2^31 cells (not available yet)");
    const Mesh fine = generate_cartesian_mesh_3d(m.Lx, m.Ly, m.Lz, NX, NY, NZ, m.x0, m.y0, m.z0);
    CutWall3::Options o = phys_.cut_options3;
    o.domain[0] = NX;
    o.domain[1] = NY;
    o.domain[2] = NZ;
    std::array<int, 6> win{};
    Mesh w;
    CutGeometry3 g;
    if (o.sphere) {   // a triangulated surface clipped to the cells (edges at most a quarter of a finest cell), as on the uniform mesh
        const double c[3] = {o.cx, o.cy, phys_.cut_cz}, r = o.radius;
        const double lo[3] = {c[0] - r, c[1] - r, c[2] - r}, hi[3] = {c[0] + r, c[1] + r, c[2] + r};
        w = cut_window3(fine, lo, hi, false, win);
        g = build_cut_geometry3(fine, sphere_tri_mesh(c[0], c[1], c[2], r, 0.25 * std::min({fine.dx, fine.dy, fine.dz})), &win);
    } else {   // a section extruded along z: the 2-D window of a layer, every layer of the level
        const Mesh layer = generate_cartesian_mesh(m.Lx, m.Ly, NX, NY, m.x0, m.y0);
        const Polygon2D poly = cut_body_->boundary_polygon();
        int i0 = 0, j0 = 0;
        const Mesh lw = cut_window(layer, poly, i0, j0);
        win = {i0, j0, 0, lw.nx, lw.ny, NZ};
        w = fine;
        w.nx = lw.nx;
        w.ny = lw.ny;
        g = extrude_cut_geometry(w, build_cut_geometry(lw, poly, i0, j0));
    }
    cut_wall3_ = std::make_shared<CutWall3>(w, std::move(g), *cut_body_, eos_, riemann_, o);
}

bool CellFluxEngine::cut3_solid(const CellMesh& m, int leaf, bool fallback) const {
    const CutGeometry3& g = cut_wall3_->geometry();
    const Mesh& w = cut_wall3_->mesh();
    const int i = m.ci[static_cast<size_t>(leaf)] - g.i0, j = m.cj[static_cast<size_t>(leaf)] - g.j0, k = m.ck[static_cast<size_t>(leaf)] - g.k0;
    if (m.level[static_cast<size_t>(leaf)] != m.max_level || i < 0 || i >= w.nx || j < 0 || j >= w.ny || k < 0 || k >= w.nz) return fallback;
    return g.solid[static_cast<size_t>(w.cell(i, j, k))] != 0;
}

void CellFluxEngine::map_cut_cells3(const CellMesh& m, const CellMesh* whole, int known) {
    const CutWall3& wl = *cut_wall3_;
    const Mesh& wm = wl.mesh();
    const CutGeometry3& g = wl.geometry();
    const int M = m.max_level;
    const auto at = [&](int c, int& i, int& j, int& k) {
        i = c % wm.nx;
        j = (c / wm.nx) % wm.ny;
        k = c / (wm.nx * wm.ny);
    };
    if (known == 0) return;
    if (known < 0) {
        const CellMesh& all = whole ? *whole : m;
        for (const int c : wl.zone()) {
            int i, j, k;
            at(c, i, j, k);
            if (all.find(M, g.i0 + i, g.j0 + j, g.k0 + k) < 0) return;
        }
    }
    cut_leaf_.assign(static_cast<size_t>(wm.num_cells()), -1);
    for (const int c : wl.zone()) {
        int i, j, k;
        at(c, i, j, k);
        cut_leaf_[static_cast<size_t>(c)] = m.find(M, g.i0 + i, g.j0 + j, g.k0 + k);
    }
    leaf_cut_.assign(static_cast<size_t>(nleaf_), -1);
    for (const int c : wl.band_cells()) {
        const int leaf = cut_leaf_[static_cast<size_t>(c)];
        if (leaf < 0) continue;
        int i, j, k;
        at(c, i, j, k);
        leaf_cut_[static_cast<size_t>(leaf)] = c;
        const int wf[6] = {wm.xface(i, j, k), wm.xface(i + 1, j, k), wm.yface(i, j, k), wm.yface(i, j + 1, k), wm.zface(i, j, k), wm.zface(i, j, k + 1)};
        for (int s = 0; s < 6; ++s) {
            const int k0 = m.side_ptr[static_cast<size_t>(6 * leaf + s)], k1 = m.side_ptr[static_cast<size_t>(6 * leaf + s + 1)];
            if (k1 - k0 != 1) continue;   // a side the share does not hold
            const int f = m.side_face[static_cast<size_t>(k0)];
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            if (face.kind == CellFaceKind::CoarseFine) throw std::logic_error("cut-cell wall: a face of its band is a coarse-fine face");
            cut_wface_[wf[s]] = f;
            // recomputed from the fits: the faces between two leaves, and those on a z side (the uniform wall's rule)
            if (face.kind == CellFaceKind::Interior || (face.kind == CellFaceKind::Boundary && s >= 4)) cut_bface_all_.push_back(f);
        }
    }
    std::sort(cut_bface_all_.begin(), cut_bface_all_.end());
    cut_bface_all_.erase(std::unique(cut_bface_all_.begin(), cut_bface_all_.end()), cut_bface_all_.end());
    // the faces the viscous sum of a band leaf leaves out (the wall computes them)
    cut_skip_.clear();
    for (const int wf : wl.skipped_faces()) {
        const auto it = cut_wface_.find(wf);
        if (it != cut_wface_.end()) cut_skip_.insert(it->second);
    }
    cut_R_.assign(static_cast<size_t>(wm.num_cells()), State{});
    cut_sweep_.assign(static_cast<size_t>(wm.num_cells()), State{});
    cut_ready_ = true;
    cut_filter_faces(m);
}

void CellFluxEngine::cut3_gather_zone(const Field& src, int b, int e) {
    CutWall3& wl = *cut_wall3_;
    Field& Uz = wl.states();
    const std::vector<int>& zone = wl.zone();
    std::vector<double> mine;
    std::vector<char> filled(zone.size(), 0);
    for (size_t t = 0; t < zone.size(); ++t) {
        const int c = zone[t], l = cut_leaf_[static_cast<size_t>(c)];
        if (!cut_owns(c) || l < b || l >= e) continue;
        const State& u = src[static_cast<size_t>(l - b)];
        if (!cut_allgather) {
            Uz[t] = u;
            filled[t] = 1;
            continue;
        }
        mine.push_back(static_cast<double>(t));
        mine.insert(mine.end(), u.begin(), u.end());
    }
    if (cut_allgather) {
        std::vector<double> all;
        cut_allgather(mine, all);
        for (size_t k = 0; k + 6 <= all.size(); k += 6) {
            const size_t t = static_cast<size_t>(all[k]);
            for (int q = 0; q < kNVar; ++q) Uz[t][static_cast<size_t>(q)] = all[k + 1 + static_cast<size_t>(q)];
            filled[t] = 1;
        }
    }
    for (const char f : filled)
        if (!f) throw std::logic_error("cut-cell wall: the states of its zone are not all at hand");
}

void CellFluxEngine::cut3_pass(const CellMesh& m, const double* u_target, double& s) {
    CutWall3& wl = *cut_wall3_;
    const Mesh& wm = wl.mesh();
    cut3_gather_zone(*us_, 0, nleaf_);
    const auto held = [&](int c) { return cut_owns(c); };
    const auto face_of = [&](int wf) {
        const auto it = cut_wface_.find(wf);
        if (it == cut_wface_.end()) throw std::logic_error("cut-cell wall: a face of the band is not mapped");
        return it->second;
    };
    if (muscl_) {
        collect_ = true;
        collect_level_ = m.max_level;
        fluxes(m, cut_bface_, u_target);
        collect_ = false;
        wl.reconstruct(
            [&](int wf, bool right, const State& st) {
                const auto it = cut_wface_.find(wf);
                if (it != cut_wface_.end()) (right ? PR_ : PL_)[static_cast<size_t>(it->second)] = st;
            },
            [&](int side, const State& inner) { return bc_.ghost_state(static_cast<Face>(side), inner, 0.0); });
        for (const int f : cut_bface_) {
            double sm = 0.0;
            F_[static_cast<size_t>(f)] = riemann_.face_flux(PL_[static_cast<size_t>(f)], PR_[static_cast<size_t>(f)], m.faces[static_cast<size_t>(f)].axis, sm);
            s = std::max(s, sm);
        }
    }
    wl.fluxes(muscl_ != nullptr, held, [&](int wf) { return &F_[static_cast<size_t>(face_of(wf))]; },
              [&](int c, const State& r) { cut_R_[static_cast<size_t>(c)] = r; }, s);
    // the other band cells: the plain flux balance of gather's 3-D branch
    const auto faces_of = [&](int c, int* f) {
        const int i = c % wm.nx, j = (c / wm.nx) % wm.ny, k = c / (wm.nx * wm.ny);
        const int wf[6] = {wm.xface(i, j, k), wm.xface(i + 1, j, k), wm.yface(i, j, k), wm.yface(i, j + 1, k), wm.zface(i, j, k), wm.zface(i, j, k + 1)};
        for (int q = 0; q < 6; ++q) f[q] = face_of(wf[q]);
    };
    for (const int c : wl.band_cells()) {
        if (wl.is_cut(c) || !held(c)) continue;
        int f[6];
        faces_of(c, f);
        State G[6];
        for (int q = 0; q < 6; ++q) {
            const double len = m.faces[static_cast<size_t>(f[q])].length;
            for (int v = 0; v < kNVar; ++v) G[q][v] = F_[static_cast<size_t>(f[q])][v] * len;
        }
        const double inv_vol = 1.0 / m.volume(cut_leaf_[static_cast<size_t>(c)]);
        State& r = cut_R_[static_cast<size_t>(c)];
        for (int v = 0; v < kNVar; ++v) r[v] = (((0.0 - (G[1][v] - G[0][v])) - (G[3][v] - G[2][v])) - (G[5][v] - G[4][v])) * inv_vol;
    }
    if (phys_.ns) {
        // the band's viscous part: the engine's viscous fluxes over the faces the wall leaves to it (per unit volume of the whole cell, the
        // expression of gather), the fits' faces and the wall shear from the wall
        wl.keep_residuals(held, [&](int c) -> const State& { return cut_R_[static_cast<size_t>(c)]; });
        for (const int c : wl.band_cells()) {
            if (!held(c)) continue;
            int f[6];
            faces_of(c, f);
            State H[6];
            for (int q = 0; q < 6; ++q) H[q] = cut_skip_.count(f[q]) ? State{} : Fv_[static_cast<size_t>(f[q])];
            const double inv_vol = 1.0 / m.volume(cut_leaf_[static_cast<size_t>(c)]);
            State& r = cut_sweep_[static_cast<size_t>(c)];
            for (int v = 0; v < kNVar; ++v) r[v] = (((0.0 + (H[1][v] - H[0][v])) + (H[3][v] - H[2][v])) + (H[5][v] - H[4][v])) * inv_vol;
        }
        s = std::max(s, wl.viscous(*phys_.ns, [&](int c) -> const State& { return cut_sweep_[static_cast<size_t>(c)]; }, held,
                                   [&](int c, const State& r) { cut_R_[static_cast<size_t>(c)] = r; }));
    }
    cut_loads_ = wl.loads();
}

void CellFluxEngine::cut3_post_stage(Field& Ul, int b) {
    CutWall3& wl = *cut_wall3_;
    const int e = b + static_cast<int>(Ul.size());
    cut3_gather_zone(Ul, b, e);
    wl.post_stage();
    const Field& Uz = wl.states();
    const auto put = [&](int c) {
        const int l = cut_leaf_[static_cast<size_t>(c)];
        if (cut_owns(c) && l >= b && l < e) Ul[static_cast<size_t>(l - b)] = Uz[static_cast<size_t>(wl.slot(c))];
    };
    for (const int c : wl.touched_cells()) put(c);
    for (const std::vector<int>& grp : wl.link_groups())
        for (size_t t = 1; t < grp.size(); ++t) put(grp[t]);
}

void CellFluxEngine::cut3_link_states(Field& U) {
    CutWall3& wl = *cut_wall3_;
    cut3_gather_zone(U, 0, nleaf_);
    wl.link_states();
    const Field& Uz = wl.states();
    for (const std::vector<int>& grp : wl.link_groups())
        for (const int c : grp)
            if (cut_owns(c)) U[static_cast<size_t>(cut_leaf_[static_cast<size_t>(c)])] = Uz[static_cast<size_t>(wl.slot(c))];
}

double CellFluxEngine::cut3_fluid_fraction(const CellMesh& m, int leaf) const {
    const CutGeometry3& g = cut_wall3_->geometry();
    const Mesh& w = cut_wall3_->mesh();
    const int i = m.ci[static_cast<size_t>(leaf)] - g.i0, j = m.cj[static_cast<size_t>(leaf)] - g.j0, k = m.ck[static_cast<size_t>(leaf)] - g.k0;
    if (i < 0 || i >= w.nx || j < 0 || j >= w.ny || k < 0 || k >= w.nz) return 1.0;
    return g.alpha_of(w.cell(i, j, k));
}

}   // namespace fv
