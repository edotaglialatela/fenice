// The cut-cell wall on the octree (a 3-D adaptive mesh): CutWall3 on a window of the finest level round the body, as
// CellCut.cpp does in 2-D. The body band (seven finest cells round the surface) keeps every cell the wall reads at the finest level. The faces
// of the band on a z side of the domain take the fits' states too (an extruded body reaches them): on a periodic z axis the face across the
// seam, on a z wall the boundary face with the side's ghost of the fit's state. Several ranks: the zone's states gathered as in CellCut.cpp,
// but each rank fits only the band cells its leaves and faces read (CutWall3::share_of, set in cut_filter_faces) and balances only the cut
// cells it owns; the per-cut-cell wall pressure, transpiration, traction and speeds are gathered and summed in the cut cells' order, so the
// loads and the wave speed are still the serial ones on every rank. The redistribution and the move run on the whole zone on every rank.
#include "fv/CellFlux.hpp"
#include "fv/Profile.hpp"
#include "fv/Surface.hpp"
#include "fv/Switches.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace fv {

namespace {
// The corners of the bounding box of a triangulated body.
void corners(const TriMesh& b, double* lo, double* hi) {
    for (size_t d = 0; d < 3; ++d) {
        lo[d] = hi[d] = b.v.front()[d];
        for (const auto& v : b.v) {
            lo[d] = std::min(lo[d], v[d]);
            hi[d] = std::max(hi[d], v[d]);
        }
    }
}
}   // namespace

void CellFluxEngine::cut3_setup(const CellMesh& m) {
    const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M), NZ = m.nz_at(M);
    if (static_cast<long long>(NX) * NY * NZ > 2147483647LL)
        throw std::invalid_argument("the cut-cell wall: the finest level has more than 2^31 cells (not available yet)");
    const Mesh fine = generate_cartesian_mesh_3d(m.Lx, m.Ly, m.Lz, NX, NY, NZ, m.x0, m.y0, m.z0);
    const CutWall3::Options o = cut3_wall_options(m);
    std::array<int, 6> win{};
    Mesh w;
    CutGeometry3 g;
    if (cut_moving() && o.sphere) {   // a moving sphere: the window of its pose with the slack, the centre where the pose puts it
        const ImmersedBoundary::BodyPose& po = cut_body_->built_pose();
        const CutWall3::Options& b = phys_.cut_options3;
        const double c[3] = {b.cx + po.x, b.cy + po.y, phys_.cut_cz + po.z}, r = o.radius;
        const double lo[3] = {c[0] - r, c[1] - r, c[2] - r}, hi[3] = {c[0] + r, c[1] + r, c[2] + r};
        w = cut3_move_window(m, lo, hi, win);
        g = build_cut_geometry3(fine, sphere_tri_mesh(c[0], c[1], c[2], o.radius, 0.25 * std::min({fine.dx, fine.dy, fine.dz})), &win);
    } else if (o.sphere) {   // a triangulated surface clipped to the cells (edges at most a quarter of a finest cell), as on the uniform mesh
        const double c[3] = {o.cx, o.cy, phys_.cut_cz}, r = o.radius;
        const double lo[3] = {c[0] - r, c[1] - r, c[2] - r}, hi[3] = {c[0] + r, c[1] + r, c[2] + r};
        w = cut_window3(fine, lo, hi, false, win);
        g = build_cut_geometry3(fine, sphere_tri_mesh(c[0], c[1], c[2], r, 0.25 * std::min({fine.dx, fine.dy, fine.dz})), &win);
    } else if (cut_moving() && o.surface) {
        const TriMesh b = cut_body_->surface_mesh(cut_body_->built_pose());
        double lo[3], hi[3];
        corners(b, lo, hi);
        w = cut3_move_window(m, lo, hi, win);
        g = build_cut_geometry3(fine, b, &win);
    } else if (o.surface) {
        const Surface& b = *cut_body_->surface();
        w = cut_window3(fine, b.lo().data(), b.hi().data(), false, win);
        g = build_cut_geometry3(fine, b.mesh(), &win);
    } else {   // a section extruded along z: the 2-D window of a layer (a moving one: with the slack, as in 2-D), every layer of the level
        const Mesh layer = generate_cartesian_mesh(m.Lx, m.Ly, NX, NY, m.x0, m.y0);
        const Polygon2D poly = cut_body_->boundary_polygon(std::min(layer.dx, layer.dy));
        int i0 = 0, j0 = 0;
        const Mesh lw = cut_moving() ? cut_move_window(m, poly, i0, j0) : cut_window(layer, poly, i0, j0);
        win = {i0, j0, 0, lw.nx, lw.ny, NZ};
        w = fine;
        w.nx = lw.nx;
        w.ny = lw.ny;
        if (cut_moving()) {
            cut3_layer_ = std::make_shared<const CutGeometry>(build_cut_geometry(lw, poly, i0, j0));
            g = extrude_cut_geometry(w, *cut3_layer_);
        } else {
            g = extrude_cut_geometry(w, build_cut_geometry(lw, poly, i0, j0));
        }
    }
    cut_wall3_ = std::make_shared<CutWall3>(w, std::move(g), *cut_body_, eos_, riemann_, o);
    cut_implicit();
}

CutWall3::Options CellFluxEngine::cut3_wall_options(const CellMesh& m) const {
    CutWall3::Options o = phys_.cut_options3;
    const int M = m.max_level;
    o.domain[0] = m.nx_at(M);
    o.domain[1] = m.ny_at(M);
    o.domain[2] = m.nz_at(M);
    if (cut_moving()) {   // its loads about its centre or pivot where it is now, the wall's velocity from the pose
        const ImmersedBoundary::BodyPose& po = cut_body_->built_pose();
        o.moving = true;
        o.cx += po.x;
        o.cy += po.y;
        o.cz = phys_.cut_cz;
        o.cz += po.z;
    }
    return o;
}

Mesh CellFluxEngine::cut3_move_window(const CellMesh& m, const double* lo, const double* hi, std::array<int, 6>& win) const {
    const int M = m.max_level;
    const Mesh fine = generate_cartesian_mesh_3d(m.Lx, m.Ly, m.Lz, m.nx_at(M), m.ny_at(M), m.nz_at(M), m.x0, m.y0, m.z0);
    Mesh w = cut_window3(fine, lo, hi, false, win);
    // kCutMoveSlack cells more on every side (inside the mesh; along z the whole axis once it reaches a side, cut_window3's rule): the wall's
    // geometry does not depend on its window, so the window is taken again only when the body has moved on that far
    const int n[3] = {fine.nx, fine.ny, fine.nz};
    for (int d = 0; d < 3; ++d) {
        int a = std::max(0, win[static_cast<size_t>(d)] - kCutMoveSlack);
        int b = std::min(n[d] - 1, win[static_cast<size_t>(d)] + win[static_cast<size_t>(d + 3)] - 1 + kCutMoveSlack);
        if (d == 2 && (a == 0 || b == n[2] - 1)) {
            a = 0;
            b = n[2] - 1;
        }
        win[static_cast<size_t>(d)] = a;
        win[static_cast<size_t>(d + 3)] = b - a + 1;
    }
    w.nx = win[3];
    w.ny = win[4];
    w.nz = win[5];
    return w;
}

void CellFluxEngine::cut3_classify(const CellMesh& m, std::vector<char>& solid) {
    // a finest leaf of the window is solid when it has no fluid; any other leaf by the centre test (no body near it)
    const ImmersedBoundary& ib = moving_geometry(m);
    const int n = m.num_leaves();
    solid.assign(static_cast<size_t>(n), 0);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) solid[c] = static_cast<char>(cut3_solid(m, c, ib.solid_at(m.xc(c), m.yc(c), m.zc(c))));
}

void CellFluxEngine::cut3_ghost_table(const CellMesh& m) {
    // the window's cells with no fluid are the solid cells (the window covers the body), the candidates in the order of the finest level: the
    // same table on every rank
    const int M = m.max_level;
    const Mesh fine = generate_cartesian_mesh_3d(m.Lx, m.Ly, m.Lz, m.nx_at(M), m.ny_at(M), m.nz_at(M), m.x0, m.y0, m.z0);
    const CutGeometry3& g = cut_wall3_->geometry();
    const Mesh& w = cut_wall3_->mesh();
    const std::array<int, 6> box = {g.i0, g.j0, g.k0, w.nx, w.ny, w.nz};
    std::vector<char> sol(static_cast<size_t>(w.num_cells()), 0);
    std::vector<int> cand;
    for (int c = 0; c < w.num_cells(); ++c)
        if (g.solid[static_cast<size_t>(c)]) {
            sol[static_cast<size_t>(c)] = 1;
            const int i = c % w.nx, j = (c / w.nx) % w.ny, k = c / (w.nx * w.ny);
            cand.push_back(((g.k0 + k) * fine.ny + (g.j0 + j)) * fine.nx + (g.i0 + i));
        }
    auto ib = std::make_shared<ImmersedBoundary>(*cut_body_);
    ib->enable_ghost_cells_sparse_box3(fine, phys_.ibm_slip, cand, box, sol);
    ghost_ib_ = ib;
}

void CellFluxEngine::cut3_move(const CellMesh& m, Field& U, double dt, const std::vector<double>& weights) {
    const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M), NZ = m.nz_at(M);
    const double hx = m.dx(M), hy = m.dy(M), hz = m.dz(M);
    // the substep's work and transpiration from the records of its stages (the stage weights of the scheme)
    if (cut_powers_.size() != weights.size() || cut_convs_.size() != weights.size())
        throw std::logic_error("cut-cell wall: the stage records do not match the time scheme's stages");
    {
        double wsum = 0.0;
        for (size_t s = 0; s < weights.size(); ++s) wsum += weights[s] * cut_powers_[s];
        cut_work_ += dt * wsum;
    }
    const std::shared_ptr<ImmersedBoundary> old_body = cut_body_;
    const std::shared_ptr<CutWall3> old_wall = cut_wall3_;
    const CutGeometry3& og = old_wall->geometry();
    const Mesh& owin = old_wall->mesh();
    const auto global = [&](const CutGeometry3& g, const Mesh& w, int c) {
        return ((g.k0 + c / (w.nx * w.ny)) * NY + (g.j0 + (c / w.nx) % w.ny)) * NX + (g.i0 + c % w.nx);
    };
    // the step's transpiration, given back: per old cut cell (finest-level cells)
    std::vector<std::pair<int, State>> given;
    for (size_t k = 0; k < og.cut.size(); ++k) {
        State a{};
        for (size_t s = 0; s < weights.size(); ++s)
            for (int q = 0; q < kNVar; ++q) a[q] += weights[s] * cut_convs_[s][k][q];
        for (int q = 0; q < kNVar; ++q) a[q] *= dt;
        given.push_back({global(og, owin, og.cut[k]), a});
    }
    cut_powers_.clear();
    cut_convs_.clear();
    const char* not_fine = "The cut-cell wall of the moving body reads a cell that is not at the finest level (the body band did not follow it)";
    const auto leaf_of = [&](int fc) {
        const int l = m.find(M, fc % NX, (fc / NX) % NY, fc / (NX * NY));
        if (l < 0 && !cut_allgather) throw std::runtime_error(not_fine);
        return l;
    };
    // the body at the new pose (the host moved the factory's body); a sphere's spin moves no geometry
    ibm_geo_.reset();
    const ImmersedBoundary& now = moving_geometry(m);
    const ImmersedBoundary::BodyPose& po = old_body->built_pose();
    const ImmersedBoundary::BodyPose& pn = now.built_pose();
    // (a surface turns about any axis, an extruded section about z; the turn of a circle or a sphere moves nothing)
    const bool sphere = phys_.cut_options3.sphere, surface = phys_.cut_options3.surface, closed = sphere || surface, round = phys_.cut_options3.round;
    const double travel = surface ? old_body->surface_travel(po, pn, hx, hy, hz)
                          : sphere ? std::max({std::abs(pn.x - po.x) / hx, std::abs(pn.y - po.y) / hy, std::abs(pn.z - po.z) / hz})
                                   : std::max(std::abs(pn.x - po.x) / hx, std::abs(pn.y - po.y) / hy) +
                                         (round ? 0.0 : std::abs(pn.angle - po.angle) * old_body->rotation_reach() / std::min(hx, hy));
    marked_travel_ += travel;
    if (travel == 0.0) {   // the geometry stays: the wall's velocity, the amounts back (every rank to the copies it holds)
        for (const auto& e : given) {
            const int l = leaf_of(e.first);
            if (l < 0) continue;
            const int i = e.first % NX - og.i0, j = (e.first / NX) % NY - og.j0, k = e.first / (NX * NY) - og.k0;
            const double vol = og.alpha_of(owin.cell(i, j, k)) * m.volume(l);
            for (int q = 0; q < kNVar; ++q) U[static_cast<size_t>(l)][q] += e.second[q] / vol;
        }
        cut_body_->set_velocity(pn.u, pn.v, pn.w);
        cut_body_->set_angular_velocity(pn.omega, pn.omega_x, pn.omega_y);
        if (ghost_ib_) {
            ghost_ib_->set_velocity(pn.u, pn.v, pn.w);
            ghost_ib_->set_angular_velocity(pn.omega, pn.omega_x, pn.omega_y);
        }
        return;
    }
    if (travel > 0.5) throw std::runtime_error("the cut-cell wall: the moving body travelled more than half a finest cell in a substep (lower the CFL number)");
    const double ub[3] = {old_body->pose().u, old_body->pose().v, old_body->pose().w};   // the translation during the substep that ends here
    // a body that turns: the rigid motion of the substep about the pivot of the old pose (as the 2-D cut_move)
    const double om = round ? 0.0 : old_body->pose().omega, px = phys_.cut_options3.cx + po.x, py = phys_.cut_options3.cy + po.y;
    const double om3[3] = {surface ? old_body->pose().omega_x : 0.0, surface ? old_body->pose().omega_y : 0.0, om}, pivot[3] = {px, py, phys_.cut_cz + po.z};
    // the window: kept while the new pose's window lies in it, else the window of the new pose (the old geometry built again on it)
    const Mesh fine = generate_cartesian_mesh_3d(m.Lx, m.Ly, m.Lz, NX, NY, NZ, m.x0, m.y0, m.z0);
    const CutWall3::Options& b0 = phys_.cut_options3;
    const double r = b0.radius, edge = 0.25 * std::min({fine.dx, fine.dy, fine.dz});
    const double cn[3] = {b0.cx + pn.x, b0.cy + pn.y, phys_.cut_cz + pn.z}, co[3] = {b0.cx + po.x, b0.cy + po.y, phys_.cut_cz + po.z};
    // the triangulated body of a pose, and the corners of its box (a sphere's from its radius)
    const auto body_of = [&](const ImmersedBoundary::BodyPose& at, const double* c) { return surface ? now.surface_mesh(at) : sphere_tri_mesh(c[0], c[1], c[2], r, edge); };
    const auto box_of = [&](const TriMesh& b, const double* c, double* lo, double* hi) {
        if (surface) return corners(b, lo, hi);
        for (int d = 0; d < 3; ++d) {
            lo[d] = c[d] - r;
            hi[d] = c[d] + r;
        }
    };
    const auto inside = [](const std::array<int, 6>& a, const std::array<int, 6>& b) {
        for (size_t d = 0; d < 3; ++d)
            if (a[d] < b[d] || a[d] + a[d + 3] > b[d] + b[d + 3]) return false;
        return true;
    };
    std::array<int, 6> win = {og.i0, og.j0, og.k0, owin.nx, owin.ny, owin.nz}, need{};
    Mesh wm = owin;
    CutGeometry3 rebuilt;
    const CutGeometry3* from = &og;
    // an extruded section: its 2-D window and the layer's geometries of the two poses (lw: the window of a layer; a2 old, g2 new)
    const Mesh layer = generate_cartesian_mesh(m.Lx, m.Ly, NX, NY, m.x0, m.y0);
    const Polygon2D old_poly = closed ? Polygon2D{} : old_body->boundary_polygon(std::min(layer.dx, layer.dy));
    const Polygon2D poly = closed ? Polygon2D{} : now.boundary_polygon(std::min(layer.dx, layer.dy));
    std::shared_ptr<const CutGeometry> a2 = cut3_layer_, g2;
    Mesh lw;
    TriMesh body;
    if (closed) {
        double lo[3], hi[3];
        body = body_of(pn, cn);
        box_of(body, cn, lo, hi);
        cut_window3(fine, lo, hi, false, need);
        if (!inside(need, win)) {
            wm = cut3_move_window(m, lo, hi, win);
            const TriMesh old_mesh = body_of(po, co);
            std::array<int, 6> old_need{};
            box_of(old_mesh, co, lo, hi);
            cut_window3(fine, lo, hi, false, old_need);
            if (!inside(old_need, win)) throw std::logic_error("cut-cell wall: the new window does not hold the old pose");
            rebuilt = build_cut_geometry3(fine, old_mesh, &win);
            from = &rebuilt;
        }
    } else {   // (the window spans every layer: only x and y change)
        int ni0 = 0, nj0 = 0;
        const Mesh nw = cut_window(layer, poly, ni0, nj0);
        need = {ni0, nj0, 0, nw.nx, nw.ny, NZ};
        if (!inside(need, win)) {
            int i0 = 0, j0 = 0;
            const Mesh mw = cut_move_window(m, poly, i0, j0);
            win = {i0, j0, 0, mw.nx, mw.ny, NZ};
            wm = fine;
            wm.nx = mw.nx;
            wm.ny = mw.ny;
            int oi0 = 0, oj0 = 0;
            const Mesh ow = cut_window(layer, old_poly, oi0, oj0);
            if (!inside({oi0, oj0, 0, ow.nx, ow.ny, NZ}, win)) throw std::logic_error("cut-cell wall: the new window does not hold the old pose");
            a2 = std::make_shared<const CutGeometry>(build_cut_geometry(mw, old_poly, i0, j0));
            rebuilt = extrude_cut_geometry(wm, *a2);
            from = &rebuilt;
        }
        lw = layer;   // the window of a layer: its counts, the mesh's spacing, origin and extent (as cut_window's)
        lw.nx = wm.nx;
        lw.ny = wm.ny;
        g2 = std::make_shared<const CutGeometry>(build_cut_geometry(lw, poly, win[0], win[1]));
    }
    const CutGeometry3& a = *from;
    cut_body_ = std::make_shared<ImmersedBoundary>(now);   // (the old body stays alive with the old wall until the end)
    CutGeometry3 ngeo;
    if (closed) {
        const bool share_build = cut_allgather && cut_ranks > 1;   // (several ranks: they share the sums of the build)
        const CutGather gather_fn = cut_allgather;
        ngeo = build_cut_geometry3(fine, body, &win, share_build ? &gather_fn : nullptr, cut_rank, cut_ranks);
    } else {
        ngeo = extrude_cut_geometry(wm, *g2);
    }
    auto wall = std::make_shared<CutWall3>(wm, std::move(ngeo), *cut_body_, eos_, riemann_, cut3_wall_options(m));
    const CutGeometry3& g = wall->geometry();
    const int nx = wm.nx, ny = wm.ny, nz = wm.nz, n = wm.num_cells();
    const int stride[3] = {1, nx, nx * ny};
    // the faces whose aperture may change: those of the cut cells of either geometry, each once (its lower cell, its axis)
    std::vector<long long> faces;
    const auto add_faces = [&](int c) {
        const int idx[3] = {c % nx, (c / nx) % ny, c / (nx * ny)}, nd[3] = {nx, ny, nz};
        for (int d = 0; d < 3; ++d) {
            if (idx[d] > 0) faces.push_back(3LL * (c - stride[d]) + d);
            if (idx[d] < nd[d] - 1) faces.push_back(3LL * c + d);
        }
    };
    for (const int c : a.cut) add_faces(c);
    for (const int c : g.cut) add_faces(c);
    std::sort(faces.begin(), faces.end());
    faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
    // their apertures averaged over the substep (a sphere or a surface: swept_apertures3; an extruded section: the 2-D
    // swept_apertures of the layer's window for every layer's x and y faces, computed by every rank, and its z faces exchange nothing, the body
    // having no z velocity)
    std::vector<double> bbar;
    std::vector<int> face2;   // an extruded section: per face its face in the layer's window (-1: a z face)
    if (!closed) {
        std::vector<int> slot(static_cast<size_t>(lw.num_faces()), -1);
        std::vector<SweptFace> sf;
        bbar.resize(faces.size());
        face2.resize(faces.size());
        for (size_t fi = 0; fi < faces.size(); ++fi) {
            const int lo = static_cast<int>(faces[fi] / 3), d = static_cast<int>(faces[fi] % 3), i = lo % nx, j = (lo / nx) % ny;
            if (d == 2) {
                face2[fi] = -1;
                bbar[fi] = a.face_beta(wm, lo, 5);
                continue;
            }
            const int f2 = d == 0 ? lw.xface(i + 1, j) : lw.yface(i, j + 1);
            face2[fi] = f2;
            if (slot[static_cast<size_t>(f2)] >= 0) continue;
            slot[static_cast<size_t>(f2)] = static_cast<int>(sf.size());
            sf.push_back({d, i + (d == 0 ? 1 : 0), j + (d == 1 ? 1 : 0), 0, a2->beta[static_cast<size_t>(f2)], g2->beta[static_cast<size_t>(f2)]});
        }
        const std::vector<double> avg =
            swept_apertures(lw, old_poly, pn.x - po.x, pn.y - po.y, round ? 0.0 : pn.angle - po.angle, px, py, sf, win[0], win[1]);
        for (size_t fi = 0; fi < faces.size(); ++fi)
            if (face2[fi] >= 0) bbar[fi] = avg[static_cast<size_t>(slot[static_cast<size_t>(face2[fi])])];
    } else {
        std::vector<SweptFace> sf;
        for (const long long f : faces) {
            const int lo = static_cast<int>(f / 3), d = static_cast<int>(f % 3);
            const int idx[3] = {lo % nx, (lo / nx) % ny, lo / (nx * ny)};
            sf.push_back({d, idx[0] + (d == 0 ? 1 : 0), idx[1] + (d == 1 ? 1 : 0), idx[2] + (d == 2 ? 1 : 0), a.face_beta(wm, lo, 2 * d + 1),
                          g.face_beta(wm, lo, 2 * d + 1)});
        }
        const bool share = cut_allgather && cut_ranks > 1;
        const int part = share ? cut_rank : 0, parts = share ? cut_ranks : 1;
        if (surface && pn.q != po.q)
            bbar = swept_apertures3(fine, [&](double s) { return cut_body_->surface_mesh(ImmersedBoundary::between(po, pn, s)); }, sf, win[0], win[1], win[2], part, parts);
        else
            bbar = swept_apertures3(fine, body, {co[0] - cn[0], co[1] - cn[1], co[2] - cn[2]}, sf, win[0], win[1], win[2], part, parts);
        if (share) {   // each rank computed a share of the planes: (face, value) of every rank
            std::vector<double> mine, all;
            for (size_t fi = 0; fi < bbar.size(); ++fi)
                if (bbar[fi] == bbar[fi]) {
                    mine.push_back(static_cast<double>(fi));
                    mine.push_back(bbar[fi]);
                }
            cut_allgather(mine, all);
            for (size_t k = 0; k + 2 <= all.size(); k += 2) bbar[static_cast<size_t>(all[k])] = all[k + 1];
            for (const double b : bbar)
                if (!(b == b)) throw std::logic_error("cut-cell wall: a swept aperture was computed by no rank");
        }
    }
    // the cells the move reads (window cells): the cells whose fluid changed, the old cut cells and the cells of the faces whose aperture
    // changed, each with its 3 x 3 x 3 block, and the new wall's zone and link groups
    std::vector<char> mark(static_cast<size_t>(n), 0);
    const auto block = [&](int c) {
        const int i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
        for (int kk = std::max(0, k - 1); kk <= std::min(nz - 1, k + 1); ++kk)
            for (int jj = std::max(0, j - 1); jj <= std::min(ny - 1, j + 1); ++jj)
                for (int ii = std::max(0, i - 1); ii <= std::min(nx - 1, i + 1); ++ii) mark[static_cast<size_t>(wm.cell(ii, jj, kk))] = 1;
    };
    for (const int c : a.cut) block(c);
    for (const int c : g.cut) block(c);
    for (int c = 0; c < n; ++c)
        if (a.solid[static_cast<size_t>(c)] != g.solid[static_cast<size_t>(c)]) block(c);
    for (size_t fi = 0; fi < faces.size(); ++fi) {
        const int lo = static_cast<int>(faces[fi] / 3), d = static_cast<int>(faces[fi] % 3);
        if (a.face_beta(wm, lo, 2 * d + 1) != g.face_beta(wm, lo, 2 * d + 1) || bbar[fi] != a.face_beta(wm, lo, 2 * d + 1)) {
            block(lo);
            block(lo + stride[d]);
        }
    }
    for (const int c : wall->zone()) mark[static_cast<size_t>(c)] = 1;
    for (const std::vector<int>& grp : wall->link_groups())
        for (const int c : grp) mark[static_cast<size_t>(c)] = 1;
    std::vector<int> reads, leaves;
    for (int c = 0; c < n; ++c)
        if (mark[static_cast<size_t>(c)]) {
            reads.push_back(c);
            leaves.push_back(leaf_of(global(g, wm, c)));
        }
    Field Uw(static_cast<size_t>(n), State{});
    if (cut_allgather) {   // several ranks: the states of the read set from their owners (every rank moves the wall the same way)
        std::vector<double> mine, all;
        for (size_t k = 0; k < reads.size(); ++k) {
            const int l = leaves[k];
            if (l < 0 || (!owned_mask_.empty() && !owned_mask_[static_cast<size_t>(l)])) continue;
            mine.push_back(static_cast<double>(reads[k]));
            mine.insert(mine.end(), U[static_cast<size_t>(l)].begin(), U[static_cast<size_t>(l)].end());
        }
        cut_allgather(mine, all);
        std::vector<char> filled(static_cast<size_t>(n), 0);
        for (size_t k = 0; k + 6 <= all.size(); k += 6) {
            const size_t c = static_cast<size_t>(all[k]);
            for (int q = 0; q < kNVar; ++q) Uw[c][static_cast<size_t>(q)] = all[k + 1 + static_cast<size_t>(q)];
            filled[c] = 1;
        }
        for (const int c : reads)
            if (!filled[static_cast<size_t>(c)]) throw std::runtime_error(not_fine);
    } else {
        for (size_t k = 0; k < reads.size(); ++k) Uw[static_cast<size_t>(reads[k])] = U[static_cast<size_t>(leaves[k])];
    }
    // the given amounts (window cells), then the substep's swept volume across the faces whose aperture changed
    // (phi = -dt (bbar - beta_old) A u_b . n)
    std::vector<std::pair<int, State>> extra;
    std::vector<CutOrphanVolume> orphans;
    for (const auto& e : given)
        extra.push_back({wm.cell(e.first % NX - g.i0, (e.first / NX) % NY - g.j0, e.first / (NX * NY) - g.k0), e.second});
    const double A[3] = {hy * hz, hx * hz, hx * hy};
    for (size_t fi = 0; fi < faces.size(); ++fi) {
        const int lo = static_cast<int>(faces[fi] / 3), d = static_cast<int>(faces[fi] % 3), hi = lo + stride[d];
        const double db = bbar[fi] - a.face_beta(wm, lo, 2 * d + 1);
        if (db == 0.0) continue;
        double un = 0.0;   // the wall's velocity normal to the face
        if (closed) {
            un = swept_face_velocity(wm, a, g, lo, d, ub, om3, pivot);
        } else {   // the rigid velocity at the face's wetted midpoint averaged over the two poses (as in 2-D); a z face: none
            if (d == 2) continue;
            const size_t f2 = static_cast<size_t>(face2[fi]);
            const double mid = 0.5 * (a2->face_mid[f2] + g2->face_mid[f2]);
            const int i = lo % nx, j = (lo / nx) % ny;
            if (d == 0) un = ub[0] - om * (m.y0 + (win[1] + j + mid) * hy - py);
            else un = ub[1] + om * (m.x0 + (win[0] + i + mid) * hx - px);
        }
        const double phi = -dt * db * A[d] * un;   // the volume the lower cell gains (the upper one loses)
        if (phi == 0.0) continue;
        const int gain = phi > 0.0 ? lo : hi, give = phi > 0.0 ? hi : lo;
        const int src = a.alpha_of(give) > 0.0 ? give : a.alpha_of(gain) > 0.0 ? gain : -1;
        if (src < 0) { orphans.push_back({gain, give, std::abs(phi)}); continue; }   // (two cells without fluid: their donors' state, in the remap)
        State t, mt;
        for (int q = 0; q < kNVar; ++q) {
            t[q] = Uw[static_cast<size_t>(src)][q] * std::abs(phi);
            mt[q] = -t[q];
        }
        extra.push_back({gain, t});
        extra.push_back({give, mt});
    }
    cut_remap3(wm, a, g, Uw, &extra, &orphans);
    cut_wall3_ = wall;
    cut_implicit();   // (the wall of the new pose: its small cells' diagonals; the zone's states are given back)
    if (!closed) cut3_layer_ = g2;
    {   // the remapped states: a sliver's control volume one state, the small cells redistributed
        const std::vector<int>& zone = wall->zone();
        Field& Uz = wall->states();
        for (size_t t = 0; t < zone.size(); ++t) Uz[t] = Uw[static_cast<size_t>(zone[t])];
        wall->link_states();
        wall->post_stage();
        for (const int c : wall->touched_cells()) Uw[static_cast<size_t>(c)] = Uz[static_cast<size_t>(wall->slot(c))];
        for (const std::vector<int>& grp : wall->link_groups())
            for (const int c : grp) Uw[static_cast<size_t>(c)] = Uz[static_cast<size_t>(wall->slot(c))];
    }
    for (size_t k = 0; k < reads.size(); ++k)   // (every copy this rank holds: owned and halo leaves get the same bits)
        if (leaves[k] >= 0) U[static_cast<size_t>(leaves[k])] = Uw[static_cast<size_t>(reads[k])];
    cut_after_move(m);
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
    // Zone cells are unique. On a whole mesh the local lookup also establishes readiness.
    const std::vector<int>& zone = wl.zone();
    const int count = static_cast<int>(zone.size());
    cut_leaf_.assign(static_cast<size_t>(wm.num_cells()), -1);
    int missing = 0;
#pragma omp parallel for schedule(static) reduction(+ : missing) if (count >= kOmpMinCellWork)
    for (int t = 0; t < count; ++t) {
        const int c = zone[static_cast<size_t>(t)];
        int i, j, k;
        at(c, i, j, k);
        const int leaf = m.find(M, g.i0 + i, g.j0 + j, g.k0 + k);
        cut_leaf_[static_cast<size_t>(c)] = leaf;
        if (known < 0 && (whole ? whole->find(M, g.i0 + i, g.j0 + j, g.k0 + k) : leaf) < 0) ++missing;
    }
    if (missing) return;
    leaf_cut_.assign(static_cast<size_t>(nleaf_), -1);
    cut_wface_.assign(static_cast<size_t>(wm.num_faces()), -1);
    cut_skip_.assign(m.faces.size(), 0);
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
            cut_wface_[static_cast<size_t>(wf[s])] = f;
            // recomputed from the fits: the faces between two leaves, and those on a side whose states the wall gives
            if (face.kind == CellFaceKind::Interior || (face.kind == CellFaceKind::Boundary && wl.gives_side(s))) cut_skip_[static_cast<size_t>(f)] = 1;
        }
    }
    // A band face can occur twice. Collect it once in face order, then reuse the marks for the viscous sum.
    for (size_t f = 0; f < cut_skip_.size(); ++f)
        if (cut_skip_[f]) {
            cut_bface_all_.push_back(static_cast<int>(f));
            cut_skip_[f] = 0;
        }
    for (const int wf : wl.skipped_faces()) {
        const int f = cut_wface_[static_cast<size_t>(wf)];
        if (f >= 0) cut_skip_[static_cast<size_t>(f)] = 1;
    }
    clear_band(cut_R_, wm, wl.band_cells());
    clear_band(cut_sweep_, wm, wl.band_cells());
    cut_ready_ = true;
    cut_filter_faces(m);
}

void CellFluxEngine::cut3_gather_zone(const Field& src, int b, int e, Field* into) {
    ProfileScope profile(Section::CutGather);
    CutWall3& wl = *cut_wall3_;
    const std::vector<int>& zone = wl.zone();
    if (into && into->size() != zone.size()) into->assign(zone.size(), State{});
    Field& Uz = into ? *into : wl.states();
    if (cut_zone_plan()) {   // a rank's share: the states it reads, from their owners
        cut_zone_exchange(src, b, e, Uz, false);
        return;
    }
    std::vector<char> filled(zone.size(), 0);
    const auto leaf_at = [&](size_t t) {   // the leaf of a zone cell this rank gives, or -1
        const int c = zone[t], l = cut_leaf_[static_cast<size_t>(c)];
        return cut_owns(c) && l >= b && l < e ? l : -1;
    };
    if (!cut_allgather) {
        const int nz = static_cast<int>(zone.size());
#pragma omp parallel for schedule(static) if (nz >= kOmpMinCellWork)
        for (int t = 0; t < nz; ++t) {
            const int l = leaf_at(static_cast<size_t>(t));
            if (l < 0) continue;
            Uz[static_cast<size_t>(t)] = src[static_cast<size_t>(l - b)];
            filled[static_cast<size_t>(t)] = 1;
        }
    } else {
        std::vector<double> mine, all;
        for (size_t t = 0; t < zone.size(); ++t) {
            const int l = leaf_at(t);
            if (l < 0) continue;
            const State& u = src[static_cast<size_t>(l - b)];
            mine.push_back(static_cast<double>(t));
            mine.insert(mine.end(), u.begin(), u.end());
        }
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

std::vector<std::pair<int, CutWall3::WallSample>> CellFluxEngine::wall_samples(const Field& U) {
    std::vector<std::pair<int, CutWall3::WallSample>> out;
    if (!cut_ready_ || !cut_wall3_ || !phys_.ns) return out;
    CutWall3& wl = *cut_wall3_;
    cut3_gather_zone(U, 0, nleaf_);
    wl.set_road_speed(bc_.params().u_in);
    wl.fit();
    const auto held = [&](int c) { return cut_owns(c); };
    std::vector<CutWall3::WallSample> samples;
    wl.viscous(*phys_.ns, {}, held, {}, &samples);
    const std::vector<int>& cut = wl.geometry().cut;
    for (size_t k = 0; k < cut.size(); ++k)
        if (held(cut[k])) out.emplace_back(cut_leaf_[static_cast<size_t>(cut[k])], samples[k]);
    return out;
}

void CellFluxEngine::cut3_pass(const CellMesh& m, const double* u_target, double& s) {
    CutWall3& wl = *cut_wall3_;
    const Mesh& wm = wl.mesh();
    const bool gathered = cut_inputs_;   // (compute_level_fluxes gathered the zone before the ordinary fluxes)
    cut_inputs_ = false;
    if (!gathered) cut3_gather_zone(*us_, 0, nleaf_);
    cut_keep_start();
    cut_wall3_->set_road_speed(bc_.params().u_in);
    const auto held = [&](int c) { return cut_owns(c); };
    const auto face_of = [&](int wf) { return cut_wface_[static_cast<size_t>(wf)]; };   // (mapped for every cell held: cut_check_faces)
    if (muscl_) {
        collect_ = true;   // the reconstruction's states of the band's faces (as in 2-D, cut_pass)
        collect_level_ = m.max_level;
        fluxes(m, cut_plain_faces(), u_target);
        collect_ = false;
        const long long f0 = wl.num_first_order();
        wl.reconstruct(
            [&](int wf, bool right, const State& st) {
                const int f = face_of(wf);
                if (f >= 0) (right ? PR_ : PL_)[static_cast<size_t>(f)] = st;
            },
            [&](int side, const State& inner) { return bc_.ghost_state(static_cast<Face>(side), inner, 0.0); },
            fallback_on ? &cut_fo_ : nullptr, gathered && phys_.sst != nullptr);   // (the model's gradients: the fits of this pass are made)
        cut_first_order_ += wl.num_first_order() - f0;
        cut_solve_faces(m, s);
    }
    wl.fluxes(muscl_ != nullptr, held, [&](int wf) { return &F_[static_cast<size_t>(face_of(wf))]; },
              [&](int c, const State& r) { cut_R_[static_cast<size_t>(c)] = r; }, s);
    // the other band cells: the plain flux balance of gather's 3-D branch
    const auto faces_of = [&](int c, int* f) {
        const int i = c % wm.nx, j = (c / wm.nx) % wm.ny, k = c / (wm.nx * wm.ny);
        const int wf[6] = {wm.xface(i, j, k), wm.xface(i + 1, j, k), wm.yface(i, j, k), wm.yface(i, j + 1, k), wm.zface(i, j, k), wm.zface(i, j, k + 1)};
        for (int q = 0; q < 6; ++q) f[q] = face_of(wf[q]);
    };
    // (each band cell its own residual: the cells in parallel)
    const std::vector<int> bcells = wl.share_band_cells();   // (every cell `held` holds: share_of)
    const int nbc = static_cast<int>(bcells.size());
#pragma omp parallel for schedule(static) if (nbc >= kOmpMinWork / 4)
    for (int t = 0; t < nbc; ++t) {
        const int c = bcells[static_cast<size_t>(t)];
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
        if (!muscl_) wl.fit();   // (with a reconstruction wl.reconstruct made it)
#pragma omp parallel for schedule(static) if (nbc >= kOmpMinWork / 4)
        for (int t = 0; t < nbc; ++t) {
            const int c = bcells[static_cast<size_t>(t)];
            if (!held(c)) continue;
            int f[6];
            faces_of(c, f);
            State H[6];
            for (int q = 0; q < 6; ++q) H[q] = cut_skip_[static_cast<size_t>(f[q])] ? State{} : Fv_[static_cast<size_t>(f[q])];
            const double inv_vol = 1.0 / m.volume(cut_leaf_[static_cast<size_t>(c)]);
            State& r = cut_sweep_[static_cast<size_t>(c)];
            for (int v = 0; v < kNVar; ++v) r[v] = (((0.0 + (H[1][v] - H[0][v])) + (H[3][v] - H[2][v])) + (H[5][v] - H[4][v])) * inv_vol;
        }
        if (phys_.sst)   // (as in 2-D, cut_pass)
            wl.set_shear([&](int kc) {
                             const int sample = wl.samples()[static_cast<size_t>(kc)].first;
                             if (sample < 0) return CutWall3::Shear{};
                             const SstCut law = sst_cut_law(kc, wl.states()[static_cast<size_t>(wl.slot(sample))]);
                             return CutWall3::Shear{law.tau, {law.u, law.v, law.w}};
                         },
                         [&](int c) { return sst_eddy_[static_cast<size_t>(cut_leaf_[static_cast<size_t>(c)])][0]; }, eos_.transport_law().thermal_conductivity(1.0, SstModel::kPrandtl));
        s = std::max(s, wl.viscous(*phys_.ns, [&](int c) -> const State& { return cut_sweep_[static_cast<size_t>(c)]; }, held,
                                   [&](int c, const State& r) { cut_R_[static_cast<size_t>(c)] = r; }));
        if (phys_.sst) wl.set_shear(nullptr, nullptr, 0.0);   // (they refer to this pass)
    }
    if (phys_.sst) sst_cut_fluxes(m);
    cut_loads_ = wl.loads();
    cut_loads6_ = wl.loads6();
    if (cut_rec_) cut_record(cut_loads6_, wl.wall_power(), wl.wall_convected());   // a moving wall: the stage's work and transpiration (cut3_move)
}

void CellFluxEngine::cut3_post_stage(Field& Ul, int b, Field* scalars) {
    CutWall3& wl = *cut_wall3_;
    const bool change = cut_start_kept_ && (!scalars || cut_start_T_kept_);
    cut_start_kept_ = cut_start_T_kept_ = false;
    const int e = b + static_cast<int>(Ul.size());
    cut3_gather_zone(Ul, b, e);
    if (scalars) cut3_gather_zone(*scalars, 0, nleaf_, &sst_zone_);
    // (a rank's share: only the redistribution of the cells it writes back)
    wl.post_stage(cut_allgather ? CutWall3::Held([&](int c) {
        const int l = cut_leaf_[static_cast<size_t>(c)];
        return cut_owns(c) && l >= b && l < e;
    }) : CutWall3::Held(), scalars ? &sst_zone_ : nullptr, change ? &cut_start_ : nullptr, change && scalars ? &cut_start_T_ : nullptr);
    const Field& Uz = wl.states();
    const auto put = [&](int c) {
        const int l = cut_leaf_[static_cast<size_t>(c)];
        if (!cut_owns(c) || l < b || l >= e) return;
        const size_t t = static_cast<size_t>(wl.slot(c));
        Ul[static_cast<size_t>(l - b)] = Uz[t];
        if (scalars) (*scalars)[static_cast<size_t>(l)] = sst_zone_[t];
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
