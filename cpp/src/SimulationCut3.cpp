// The cut-cell wall on a 3-D uniform mesh: the host side of CutWall3 (CutWall3.cpp holds the wall's operations). The wall
// runs on the whole mesh as its window; this file loads the zone's states (serial: copied; MPI: this strip's and the others' fetched) and writes
// only the cells and faces of this strip, so any rank count gives the serial bits. Under MPI the wall works on the strip's share
// (CutWall3::set_share, set with the fetch plans in SimulationRun.cpp): the fits of the band cells the strip reads, the balances of its cut
// cells, the per-cut-cell results gathered over the ranks.
#include "fv/Profile.hpp"
#include "fv/Simulation.hpp"
#include "fv/Surface.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "SimulationInternal.hpp"

namespace fv {

using sim_detail::lower;

std::function<void(int, const CutWall3::WallSample&)> Simulation::wall_fields(SnapshotScalars& out, size_t n, double q) const {
    for (const char* key : {"WallMask", "WallShear", "WallShearX", "FrictionVelocity", "MatchingYPlus", "WallModelFallback"}) out[key].resize(n);
    if (q > 0) out["SkinFrictionCoefficient"].resize(n);
    return [this, &out, q](int cell, const CutWall3::WallSample& s) {
        const size_t c = static_cast<size_t>(cell);
        const double ut = std::sqrt(s.tau / s.rho);
        out["WallMask"][c] = 1;
        out["WallShear"][c] = s.tau;
        out["WallShearX"][c] = s.tx;
        out["FrictionVelocity"][c] = ut;
        out["MatchingYPlus"][c] = s.h > 0 ? s.h * ut * s.rho / p.mu : 0;
        out["WallModelFallback"][c] = s.fallback ? 1 : 0;
        if (q > 0) out["SkinFrictionCoefficient"][c] = s.tau / q;
    };
}

SnapshotScalars Simulation::les_scalars_leaves(CellFluxEngine& engine, const CellMesh& m) const {
    SnapshotScalars out;
    if (!p.use_les || !engine.cut_wall3() || !engine.cut_ready()) return out;
    const auto record = wall_fields(out, static_cast<size_t>(m.num_leaves()), 0.5 * p.rho_in * p.u_in * p.u_in);
    for (const auto& [leaf, sample] : engine.wall_samples(m.U)) record(leaf, sample);
    return out;
}

void Simulation::add_les_ratio(SnapshotScalars& out, const Field& state, const std::vector<char>* solid, double& bulk, double& mean_mass) const {
    const Mesh& m = mesh;
    const int n = m.num_cells();
    const auto in_body = [&](int c) { return solid && (*solid)[static_cast<size_t>(c)]; };
    auto& ratio = out["SGSViscosityRatio"];
    if (p.mu > 0) ratio.resize(n);
    const bool periodic[] = {parse_bc(p.bc_xmin) == BCType::Periodic, parse_bc(p.bc_ymin) == BCType::Periodic,
                             parse_bc(p.bc_zmin) == BCType::Periodic};
    const int dims[] = {m.nx, m.ny, m.nz}, stride[] = {1, m.nx, m.nx * m.ny};
    const double h[] = {m.dx, m.dy, m.dz};
    const bool wale = p.les_model == "wale";
    const double length = (wale ? NavierStokes::kWaleCw : NavierStokes::kSmagorinskyCs) * std::cbrt(m.cell_volume());
    double mass = 0, momentum = 0;
    for (int c = 0; c < n; ++c) {
        if (in_body(c)) continue;
        mass += state[c][0];
        momentum += state[c][1];
        if (p.mu == 0) continue;
        // Cell-centred estimate. Use a one-sided difference beside solids and physical sides.
        double grad[3][3] = {};
        for (int d = 0; d < 3; ++d) {
            const int pos = (c / stride[d]) % dims[d];
            auto neighbour = [&](int dir) {
                int next = c + dir * stride[d];
                if (pos + dir < 0 || pos + dir >= dims[d]) {
                    if (!periodic[d]) return c;
                    next -= dir * stride[d] * dims[d];
                }
                return in_body(next) ? c : next;
            };
            const int l = neighbour(-1), r = neighbour(1);
            if (l == r) continue;
            const double dist = h[d] * ((l != c) + (r != c));
            for (int a = 0; a < 3; ++a)
                grad[a][d] = (state[r][kMom[a]] / state[r][0] - state[l][kMom[a]] / state[l][0]) / dist;
        }
        double s2 = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                const double twice = grad[a][b] + grad[b][a];
                s2 += 0.5 * twice * twice;
            }
        ratio[c] = state[c][0] * length * length * (wale ? NavierStokes::wale_rate(grad) : std::sqrt(s2)) / p.mu;
    }
    if (p.mu == 0) out.erase("SGSViscosityRatio");
    bulk = mass > 0 ? momentum / mass : 0;
    mean_mass = mass / n;
}

SnapshotScalars Simulation::les_scalars(const Field& state) const {
    SnapshotScalars out;
    if (!p.use_les || p.les_model == "dmm1" || (!cut3_ && !p.use_channel_wall_model)) return out;
    const Mesh& m = mesh;
    const int n = m.num_cells();
    const auto* geometry = cut3_ ? &cut3_->geometry() : nullptr;
    double bulk = 0, mean_mass = 0;
    add_les_ratio(out, state, geometry ? &geometry->solid : nullptr, bulk, mean_mass);
    const double q = geometry ? 0.5 * p.rho_in * p.u_in * p.u_in : 0.5 * mean_mass * bulk * bulk;
    const auto record = wall_fields(out, static_cast<size_t>(n), q);
    if (geometry) {
        // Refit on the gathered snapshot. No stale stage values or changes to the live MPI share.
        CutWall3 wall(m, *geometry, *ibm, fluid, riemann, cut3_options());
        for (size_t t = 0; t < wall.zone().size(); ++t) wall.states()[t] = state[wall.zone()[t]];
        wall.fit();
        std::vector<CutWall3::WallSample> samples;
        wall.viscous(*ns, {}, {}, {}, &samples);
        for (size_t i = 0; i < samples.size(); ++i) record(geometry->cut[i], samples[i]);
    } else {
        const double cp = fluid.transport_law().thermal_conductivity(1.0, 1.0);
        for (int k = 0; k < m.nz; ++k)
            for (int side : {0, 1})
                for (int i = 0; i < m.nx; ++i) {   // written in the wall cell, read from the model's sampling cell
                    const int off = NavierStokes::kChannelSampleCell;
                    const int c = m.cell(i, side ? m.ny - 1 : 0, k), from = m.cell(i, side ? m.ny - 1 - off : off, k);
                    record(c, CutWall3::channel_sample(fluid.cons_to_prim(state[from]), NavierStokes::channel_sample_height(m.dy),
                                                       p.mu, cp, p.pr));
                }
    }
    return out;
}

void Simulation::cut3_setup(bool verbose) {
    const Mesh& m = mesh;
    // the body: a sphere as a triangulated surface (edges at most a quarter cell, the vertices on the sphere), clipped exactly to the cells;
    // a surface as it is; a circle or polygon extruded along z through every layer
    const bool sphere = lower(p.ibm_shape) == "sphere";
    CutGeometry3 g;
    if (sphere) {
        g = build_cut_geometry3(m, sphere_tri_mesh(p.ibm_cx, p.ibm_cy, p.ibm_cz, p.ibm_radius, 0.25 * std::min({m.dx, m.dy, m.dz})));
    } else if (p.ibm_surface()) {
        g = build_cut_geometry3(m, ibm->surface()->mesh());
    } else {
        const Mesh layer = generate_cartesian_mesh(m.Lx, m.Ly, m.nx, m.ny, m.x0, m.y0);
        cut3_layer_ = std::make_shared<const CutGeometry>(build_cut_geometry(layer, ibm->boundary_polygon()));
        g = extrude_cut_geometry(m, *cut3_layer_);
    }
    cut3_ = std::make_shared<CutWall3>(m, std::move(g), *ibm, fluid, riemann, cut3_options());
    ibm->set_mask(std::vector<char>(cut3_->geometry().solid));   // the cells of the body: those with no fluid
    if (verbose)
        std::printf("[IBM] Cut-cell wall (3-D): %zu cut cells, %zu small ones redistributed, %zu link groups, %zu band cells (%d from the ghost "
                    "values), zone of %zu cells\n", cut3_->num_cut(), cut3_->num_small(), cut3_->link_groups().size(), cut3_->num_band(),
                    cut3_->num_fallback(), cut3_->zone().size());
    if (verbose && p.ibm_surface()) sim_detail::warn_thin_body(cut_thin_cells3(cut3_->geometry()));
    if (verbose && p.use_viscous)
        std::printf("[IBM] Cut-cell wall (3-D): no-slip, quadratic velocity fit (%d cells keep a linear one)\n", cut3_->num_linear());
}

CutWall3::Options Simulation::cut3_options() const {
    const Mesh& m = mesh;
    CutWall3::Options o;
    o.viscous = p.use_viscous;
    o.equilibrium = p.ibm_wall_model == "equilibrium";
    o.shock_blend = p.shock_blend;
    o.cx = p.ibm_cx;
    o.cy = p.ibm_cy;
    o.sphere = lower(p.ibm_shape) == "sphere";
    o.surface = p.ibm_surface();
    o.round = o.sphere || lower(p.ibm_shape) == "cylinder";   // (a spin moves no geometry)
    o.radius = p.ibm_radius;
    o.domain[0] = m.nx;
    o.domain[1] = m.ny;
    o.domain[2] = m.nz;
    const auto is_wall = [](BCType t) { return t == BCType::Wall || t == BCType::NoSlip || t == BCType::MovingWall; };
    o.zper = parse_bc(p.bc_zmin) == BCType::Periodic && parse_bc(p.bc_zmax) == BCType::Periodic;
    o.wall_lo = is_wall(parse_bc(p.bc_zmin));
    o.wall_hi = is_wall(parse_bc(p.bc_zmax));
    o.cz = p.ibm_cz;
    if (p.ibm_moving()) {   // its loads about its centre or pivot where it is now, the wall's velocity from the pose
        o.moving = true;
        o.cx += ibm->built_pose().x;
        o.cy += ibm->built_pose().y;
        o.cz += ibm->built_pose().z;
    }
    return o;
}

void Simulation::cut3_move(const ImmersedBoundary::BodyPose& pose, Field* U, const CutView* io) {
    ProfileScope profile(Section::CutMove);
    const Mesh& m = mesh;
    const ImmersedBoundary::BodyPose& old = ibm->built_pose();
    // a sphere: its spin does not move its geometry; a triangulated surface moves and turns in any direction; a section extruded along z moves in
    // x and y and turns about z (a circle's turn moves nothing)
    const bool sphere = lower(p.ibm_shape) == "sphere", surface = p.ibm_surface(), closed = sphere || surface;
    const bool round = sphere || lower(p.ibm_shape) == "cylinder";
    const double travel =
        surface  ? ibm->surface_travel(old, pose, m.dx, m.dy, m.dz)
        : sphere ? std::max({std::abs(pose.x - old.x) / m.dx, std::abs(pose.y - old.y) / m.dy, std::abs(pose.z - old.z) / m.dz})
                 : std::max(std::abs(pose.x - old.x) / m.dx, std::abs(pose.y - old.y) / m.dy) +
                       (round ? 0.0 : std::abs(pose.angle - old.angle) * ibm->rotation_reach() / std::min(m.dx, m.dy));
    std::vector<std::pair<int, State>> extra;   // the step's transpiration, given back (cut_added_), then the face exchanges
    std::vector<CutOrphanVolume> orphans;      // the swept volumes between two cells without fluid at the start (in the remap)
    extra.swap(cut_added_);
    const double dt = cut_step_dt_;
    cut_step_dt_ = 0.0;
    const std::shared_ptr<CutWall3> from = cut3_;
    if (U && travel == 0.0) {   // the geometry stays: the wall's velocity, the amounts back
        std::vector<int> cells;
        for (const auto& e : extra) cells.push_back(e.first);
        if (io) io->load(cells, *U);
        for (const auto& e : extra) {
            const double vol = from->geometry().alpha_of(e.first) * m.cell_volume();
            for (int q = 0; q < kNVar; ++q) (*U)[static_cast<size_t>(e.first)][q] += e.second[q] / vol;
        }
        if (io) io->store(cells, *U);
        ibm->set_velocity(pose.u, pose.v, pose.w);
        ibm->set_angular_velocity(pose.omega, pose.omega_x, pose.omega_y);
        return;
    }
    if (travel > 0.5) throw std::runtime_error("the cut-cell wall: the moving body travelled more than half a cell in a step (lower the CFL number)");
    const double ub[3] = {ibm->pose().u, ibm->pose().v, ibm->pose().w};   // the translation during the step that ends here
    const CutGeometry3& a = from->geometry();
    const std::array<double, 3> back = {old.x - pose.x, old.y - pose.y, old.z - pose.z};   // (before `old`, the built pose, moves on)
    // a body that turns: its motion over the step, as in 2-D (the rigid velocity of the pose it was built at; the turn of a circle or a sphere is
    // along its wall)
    const double om = round ? 0.0 : ibm->pose().omega, px = p.ibm_cx + old.x, py = p.ibm_cy + old.y;
    const double om3[3] = {surface ? ibm->pose().omega_x : 0.0, surface ? ibm->pose().omega_y : 0.0, om}, pivot[3] = {px, py, p.ibm_cz + old.z};
    const ImmersedBoundary::BodyPose from_pose = old;
    const double move_x = pose.x - old.x, move_y = pose.y - old.y, turn = round ? 0.0 : pose.angle - old.angle;
    const Polygon2D old_poly = closed ? Polygon2D{} : ibm->boundary_polygon();
    ibm->set_pose(m, pose, !surface);   // (a surface: the mask is the wall's, below)
    const Mesh layer = generate_cartesian_mesh(m.Lx, m.Ly, m.nx, m.ny, m.x0, m.y0);
    TriMesh body;
    std::shared_ptr<const CutGeometry> layer_now;   // an extruded section: the 2-D geometry of a layer at the new pose
    CutGeometry3 gnew;
    if (closed) {
        body = surface ? ibm->surface_mesh(pose)
                       : sphere_tri_mesh(p.ibm_cx + pose.x, p.ibm_cy + pose.y, p.ibm_cz + pose.z, p.ibm_radius, 0.25 * std::min({m.dx, m.dy, m.dz}));
        gnew = build_cut_geometry3(m, body);
    } else {
        layer_now = std::make_shared<const CutGeometry>(build_cut_geometry(layer, ibm->boundary_polygon()));
        gnew = extrude_cut_geometry(m, *layer_now);
    }
    auto wall = std::make_shared<CutWall3>(m, std::move(gnew), *ibm, fluid, riemann, cut3_options());
    const CutGeometry3& b = wall->geometry();
    ibm->rebuild_with_mask(m, std::vector<char>(b.solid));
    // the cut cells' rebuilt wall leaves the viscous sweep's left-out faces stale
    std::fill(cut3_skip_key_, cut3_skip_key_ + 4, -1);
    const int nx = m.nx, ny = m.ny, nz = m.nz, n = m.num_cells();
    const int stride[3] = {1, nx, nx * ny};
    // the faces whose aperture may change: those of the cut cells of either geometry, each once (its lower cell, its axis)
    std::vector<long long> faces;
    if (U) {
        const auto add_faces = [&](int c) {
            const int idx[3] = {c % nx, (c / nx) % ny, c / (nx * ny)}, nd[3] = {nx, ny, nz};
            for (int d = 0; d < 3; ++d) {
                if (idx[d] > 0) faces.push_back(3LL * (c - stride[d]) + d);
                if (idx[d] < nd[d] - 1) faces.push_back(3LL * c + d);
            }
        };
        for (const int c : a.cut) add_faces(c);
        for (const int c : b.cut) add_faces(c);
        std::sort(faces.begin(), faces.end());
        faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
    }
    // their apertures averaged over the step (a sphere or a surface: swept_apertures3, for a translation from the new pose back to the old one, the
    // same samples; an extruded section: the 2-D swept_apertures of a layer for every layer's x and y faces, and its z faces exchange nothing, the
    // body having no z velocity)
    std::vector<double> bbar;
    std::vector<int> face2;   // an extruded section: per face its face in the layer (-1: a z face)
    if (U && closed) {
        std::vector<SweptFace> sf;
        for (const long long f : faces) {
            const int lo = static_cast<int>(f / 3), d = static_cast<int>(f % 3);
            const int idx[3] = {lo % nx, (lo / nx) % ny, lo / (nx * ny)};
            sf.push_back({d, idx[0] + (d == 0 ? 1 : 0), idx[1] + (d == 1 ? 1 : 0), idx[2] + (d == 2 ? 1 : 0), a.face_beta(m, lo, 2 * d + 1),
                          b.face_beta(m, lo, 2 * d + 1)});
        }
        if (surface && pose.q != from_pose.q)
            bbar = swept_apertures3(m, [&](double s) { return ibm->surface_mesh(ImmersedBoundary::between(from_pose, pose, s)); }, sf);
        else
            bbar = swept_apertures3(m, body, back, sf);
    } else if (U) {
        const CutGeometry &a2 = *cut3_layer_, &b2 = *layer_now;
        std::vector<int> slot(static_cast<size_t>(layer.num_faces()), -1), list;
        std::vector<SweptFace> sf;
        bbar.resize(faces.size());
        face2.resize(faces.size());
        for (size_t fi = 0; fi < faces.size(); ++fi) {
            const int lo = static_cast<int>(faces[fi] / 3), d = static_cast<int>(faces[fi] % 3), i = lo % nx, j = (lo / nx) % ny;
            if (d == 2) {
                face2[fi] = -1;
                bbar[fi] = a.face_beta(m, lo, 5);
                continue;
            }
            const int f2 = d == 0 ? layer.xface(i + 1, j) : layer.yface(i, j + 1);
            face2[fi] = f2;
            if (slot[static_cast<size_t>(f2)] >= 0) continue;
            slot[static_cast<size_t>(f2)] = static_cast<int>(list.size());
            list.push_back(f2);
            sf.push_back({d, i + (d == 0 ? 1 : 0), j + (d == 1 ? 1 : 0), 0, a2.beta[static_cast<size_t>(f2)], b2.beta[static_cast<size_t>(f2)]});
        }
        const std::vector<double> avg = swept_apertures(layer, old_poly, move_x, move_y, turn, px, py, sf);
        for (size_t fi = 0; fi < faces.size(); ++fi)
            if (face2[fi] >= 0) bbar[fi] = avg[static_cast<size_t>(slot[static_cast<size_t>(face2[fi])])];
    }
    // the cells the move reads (fetched into the view with io): the cells whose fluid changed, the old cut cells and the cells of the faces
    // whose aperture changed, each with its 3 x 3 x 3 block, and the new wall's zone and link groups
    std::vector<int> reads;
    if (U) {
        std::vector<char> mark(static_cast<size_t>(n), 0);
        const auto block = [&](int c) {
            const int i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
            for (int kk = std::max(0, k - 1); kk <= std::min(nz - 1, k + 1); ++kk)
                for (int jj = std::max(0, j - 1); jj <= std::min(ny - 1, j + 1); ++jj)
                    for (int ii = std::max(0, i - 1); ii <= std::min(nx - 1, i + 1); ++ii) mark[static_cast<size_t>(m.cell(ii, jj, kk))] = 1;
        };
        for (const int c : a.cut) block(c);
        for (const int c : b.cut) block(c);
        for (int c = 0; c < n; ++c)
            if (a.solid[static_cast<size_t>(c)] != b.solid[static_cast<size_t>(c)]) block(c);
        for (size_t fi = 0; fi < faces.size(); ++fi) {
            const int lo = static_cast<int>(faces[fi] / 3), d = static_cast<int>(faces[fi] % 3);
            if (a.face_beta(m, lo, 2 * d + 1) != b.face_beta(m, lo, 2 * d + 1) || bbar[fi] != a.face_beta(m, lo, 2 * d + 1)) {
                block(lo);
                block(lo + stride[d]);
            }
        }
        for (const int c : wall->zone()) mark[static_cast<size_t>(c)] = 1;
        for (const std::vector<int>& grp : wall->link_groups())
            for (const int c : grp) mark[static_cast<size_t>(c)] = 1;
        for (int c = 0; c < n; ++c)
            if (mark[static_cast<size_t>(c)]) reads.push_back(c);
        if (io) io->load(reads, *U);
        // the step's swept volume across the faces (as in 2-D: phi = -dt (bbar - beta_old) A u_b . n)
        const double A[3] = {m.dy * m.dz, m.dx * m.dz, m.dx * m.dy};
        for (size_t fi = 0; fi < faces.size(); ++fi) {
            const int lo = static_cast<int>(faces[fi] / 3), d = static_cast<int>(faces[fi] % 3), hi = lo + stride[d];
            const double db = bbar[fi] - a.face_beta(m, lo, 2 * d + 1);
            if (db == 0.0) continue;
            double un = 0.0;   // the wall's velocity normal to the face
            if (closed) {
                un = swept_face_velocity(m, a, b, lo, d, ub, om3, pivot);
            } else {   // the rigid velocity at the face's wetted midpoint averaged over the two poses (as in 2-D); a z face: none
                if (d == 2) continue;
                const size_t f2 = static_cast<size_t>(face2[fi]);
                const double mid = 0.5 * (cut3_layer_->face_mid[f2] + layer_now->face_mid[f2]);
                const int i = lo % nx, j = (lo / nx) % ny;
                if (d == 0) un = ub[0] - om * (m.y0 + (j + mid) * m.dy - py);
                else un = ub[1] + om * (m.x0 + (i + mid) * m.dx - px);
            }
            const double phi = -dt * db * A[d] * un;   // the volume the lower cell gains (the upper one loses)
            if (phi == 0.0) continue;
            const int gain = phi > 0.0 ? lo : hi, give = phi > 0.0 ? hi : lo;
            const int src = a.alpha_of(give) > 0.0 ? give : a.alpha_of(gain) > 0.0 ? gain : -1;
            if (src < 0) { orphans.push_back({gain, give, std::abs(phi)}); continue; }   // (two cells without fluid: their donors' state, in the remap)
            State t, mt;
            for (int q = 0; q < kNVar; ++q) {
                t[q] = (*U)[static_cast<size_t>(src)][q] * std::abs(phi);
                mt[q] = -t[q];
            }
            extra.push_back({gain, t});
            extra.push_back({give, mt});
        }
        cut_remap3(m, a, b, *U, &extra, &orphans);
    }
    cut3_ = wall;
    if (!closed) cut3_layer_ = layer_now;
    if (U) {   // the remapped states: a sliver's control volume one state, the small cells redistributed
        const std::vector<int>& zone = cut3_->zone();
        Field& Uz = cut3_->states();
        for (size_t t = 0; t < zone.size(); ++t) Uz[t] = (*U)[static_cast<size_t>(zone[t])];
        cut3_->link_states();
        cut3_->post_stage();
        for (const int c : cut3_->touched_cells()) (*U)[static_cast<size_t>(c)] = Uz[static_cast<size_t>(cut3_->slot(c))];
        for (const std::vector<int>& grp : cut3_->link_groups())
            for (const int c : grp) (*U)[static_cast<size_t>(c)] = Uz[static_cast<size_t>(cut3_->slot(c))];
        if (io) io->store(reads, *U);
    }
}

void Simulation::cut3_load_zone(const Field& U) {
    ProfileScope profile(Section::CutResidual);
    cut3_zone_values(U, cut3_->states());
}

void Simulation::cut3_zone_values(const Field& U, Field& Uz) {
    const std::vector<int>& zone = cut3_->zone();
    if (Uz.size() != zone.size()) Uz.assign(zone.size(), State{});
    const size_t nzone = zone.size();
    if (!cut_strip_) {
        for (size_t t = 0; t < nzone; ++t) Uz[t] = U[static_cast<size_t>(zone[t])];
        return;
    }
    const CutStrip& st = *cut_strip_;
    st.fetch_zone(U, cut_remote_);
    size_t r = 0;
    for (size_t t = 0; t < nzone; ++t) {
        const int c = zone[t];
        const int l = cut_lcell(c);
        if (l >= 0) {
            Uz[t] = U[static_cast<size_t>(l)];
            continue;
        }
        if (r >= cut_remote_.size() || st.zone_remote[r] != c) throw std::logic_error("cut-cell wall (3-D): the zone fetch does not match the zone");
        Uz[t] = cut_remote_[r++];
    }
}

void Simulation::cut3_fit() { cut3_->fit(); }

void Simulation::cut3_reconstruct(const BoundaryManager& bm) {
    ProfileScope profile(Section::CutResidual);
    const long long f0 = cut3_->num_first_order();
    cut3_->reconstruct(
        [this](int f, bool right, const State& V) {
            const int lf = cut_lface(f);
            if (lf >= 0) (right ? UR_ : UL_)[static_cast<size_t>(lf)] = V;
        },
        [&bm](int side, const State& V) { return bm.ghost_state(static_cast<Face>(side), V, 0.0); }, fb_active_ ? &cut_fo_ : nullptr);
    cut_first_order_ += cut3_->num_first_order() - f0;
}

FaceOverride Simulation::cut3_face_override(const Mesh& m, const BoundaryManager& bm) {
    ProfileScope profile(Section::CutResidual);
    const size_t nf = static_cast<size_t>(m.num_faces());
    if (cut_ovr_.size() != nf) {
        cut_ovr_.assign(nf, 0);
        cut_ovr_set_.clear();
    }
    for (const int f : cut_ovr_set_) cut_ovr_[static_cast<size_t>(f)] = 0;
    cut_ovr_set_.clear();
    const auto mark = [this](int f, unsigned char bit) {
        if (!cut_ovr_[static_cast<size_t>(f)]) cut_ovr_set_.push_back(f);
        cut_ovr_[static_cast<size_t>(f)] |= bit;
    };
    // the fluxes the wall reads: the faces of its band cells this strip holds
    for (const int c : cut3_->band_cells()) {
        const int l = cut_lcell(c);
        if (l < 0) continue;
        const int i = l % m.nx, j = (l / m.nx) % m.ny, k = l / (m.nx * m.ny);
        for (const int f : {m.xface(i, j, k), m.xface(i + 1, j, k), m.yface(i, j, k), m.yface(i, j + 1, k), m.zface(i, j, k), m.zface(i, j, k + 1)})
            mark(f, 4);
    }
    // the band's face states (as the two passes write them after the reconstruction)
    const long long f0 = cut3_->num_first_order();
    cut3_->reconstruct(
        [this, &mark](int f, bool right, const State& V) {
            const int lf = cut_lface(f);
            if (lf < 0) return;
            (right ? UR_ : UL_)[static_cast<size_t>(lf)] = V;
#pragma omp critical(fv_cut3_override_mark)
            mark(lf, right ? 2 : 1);   // (the wall writes its face states from several threads)
        },
        [&bm](int side, const State& V) { return bm.ghost_state(static_cast<Face>(side), V, 0.0); }, fb_active_ ? &cut_fo_ : nullptr);
    cut_first_order_ += cut3_->num_first_order() - f0;
    FaceOverride ov;
    ov.bits = &cut_ovr_;
    ov.F = &F_;
    return ov;
}

void Simulation::cut3_fluxes(const MusclReconstruction* mu, Field& R, double& S) {
    ProfileScope profile(Section::CutResidual);
    cut3_->fluxes(
        mu != nullptr, [this](int c) { return cut_lcell(c) >= 0; }, [this](int f) { return &F_[static_cast<size_t>(cut_lface(f))]; },
        [this, &R](int c, const State& r) { R[static_cast<size_t>(cut_lcell(c))] = r; }, S);
    cut_loads_ = cut3_->loads();
}

void Simulation::cut3_link_residuals(Field& R) const {
    ProfileScope profile(Section::CutResidual);
    std::vector<State> remote;
    if (cut_strip_) cut_strip_->fetch_links(R, remote);
    const auto residual_of = [&](int c) -> const State& {
        const int l = cut_lcell(c);
        if (l >= 0) return R[static_cast<size_t>(l)];
        const std::vector<int>& lr = cut_strip_->link_remote;
        const auto it = std::lower_bound(lr.begin(), lr.end(), c);
        if (it == lr.end() || *it != c) throw std::logic_error("cut-cell wall (3-D): a linked cell's residual was not fetched");
        return remote[static_cast<size_t>(it - lr.begin())];
    };
    cut3_->link_residuals([this](int c) { return cut_lcell(c) >= 0; }, residual_of,
                          [this, &R](int c, const State& r) { R[static_cast<size_t>(cut_lcell(c))] = r; });
}

void Simulation::cut3_link_states(Field& U) const {
    // a fresh start on the whole mesh: every link group's control volume one state
    const std::vector<int>& zone = cut3_->zone();
    Field& Uz = cut3_->states();
    for (size_t t = 0; t < zone.size(); ++t) Uz[t] = U[static_cast<size_t>(zone[t])];
    cut3_->link_states();
    for (const std::vector<int>& grp : cut3_->link_groups())
        for (const int c : grp) U[static_cast<size_t>(c)] = Uz[static_cast<size_t>(cut3_->slot(c))];
}

void Simulation::cut3_post_stage(Field& U) {
    ProfileScope profile(Section::CutStage);
    cut3_zone_values(U, cut3_->states());
    cut3_->post_stage();
    const Field& Uz = cut3_->states();
    for (const int c : cut3_->touched_cells()) {
        const int l = cut_lcell(c);
        if (l >= 0) U[static_cast<size_t>(l)] = Uz[static_cast<size_t>(cut3_->slot(c))];
    }
    for (const std::vector<int>& grp : cut3_->link_groups())
        for (size_t t = 1; t < grp.size(); ++t) {
            const int l = cut_lcell(grp[t]);
            if (l >= 0) U[static_cast<size_t>(l)] = Uz[static_cast<size_t>(cut3_->slot(grp[t]))];
        }
}

void Simulation::cut3_keep_residuals(const Field& R) {
    ProfileScope profile(Section::CutResidual);
    cut3_->keep_residuals([this](int c) { return cut_lcell(c) >= 0; },
                          [this, &R](int c) -> const State& { return R[static_cast<size_t>(cut_lcell(c))]; });
}

std::array<double, 3> Simulation::cut3_inventory(const Field& U, const CutStrip* strip) const {
    const CutGeometry3& g = cut3_->geometry();
    const Mesh& m = mesh;
    const int nxl = strip ? strip->nxl : m.nx, nyl = strip ? strip->nyl : m.ny, i0 = strip ? strip->i0 : 0, j0 = strip ? strip->j0 : 0;
    double sums[3] = {0.0, 0.0, 0.0};
    // the strip's cells in ascending global order, walked together with the sorted cut cells
    size_t kc = 0;
    for (int k = 0; k < m.nz; ++k)
        for (int j = 0; j < nyl; ++j)
            for (int i = 0; i < nxl; ++i) {
                const int c = m.cell(i0 + i, j0 + j, k);
                if (g.solid[static_cast<size_t>(c)]) continue;
                while (kc < g.cut.size() && g.cut[kc] < c) ++kc;
                const double a = kc < g.cut.size() && g.cut[kc] == c ? g.alpha[kc] : 1.0;
                const State& s = U[static_cast<size_t>((k * nyl + j) * nxl + i)];
                sums[0] += a * s[0];
                sums[1] += a * 0.5 * (s[1] * s[1] + s[2] * s[2] + s[4] * s[4]) / s[0];
                sums[2] += a * s[3];
            }
    return {sums[0], sums[1], sums[2]};
}

const std::array<std::vector<std::vector<int>>, 3>* Simulation::cut3_viscous_skip(const Mesh& lm) {
    const int key[4] = {cut_strip_ ? cut_strip_->i0 : 0, cut_strip_ ? cut_strip_->j0 : 0, lm.nx, lm.ny};
    if (std::equal(key, key + 4, cut3_skip_key_)) return &cut3_skip_;
    std::copy(key, key + 4, cut3_skip_key_);
    const int nxl = lm.nx, nyl = lm.ny, nz = lm.nz, nxf = lm.num_xfaces(), nyf = lm.num_yfaces();
    cut3_skip_[0].assign(static_cast<size_t>(nyl * nz), {});
    cut3_skip_[1].assign(static_cast<size_t>((nyl + 1) * nz), {});
    cut3_skip_[2].assign(static_cast<size_t>(nyl * (nz + 1)), {});
    for (const int fg : cut3_->skipped_faces()) {   // a global face, if this strip holds it
        const int f = cut_lface(fg);
        if (f < 0) continue;
        if (f < nxf) {
            const int k = f / ((nxl + 1) * nyl), r = f % ((nxl + 1) * nyl);
            cut3_skip_[0][static_cast<size_t>(k * nyl + r / (nxl + 1))].push_back(r % (nxl + 1));
        } else if (f < nxf + nyf) {
            const int q = f - nxf, k = q / (nxl * (nyl + 1)), r = q % (nxl * (nyl + 1));
            cut3_skip_[1][static_cast<size_t>(k * (nyl + 1) + r / nxl)].push_back(r % nxl);
        } else {
            const int q = f - nxf - nyf, k = q / (nxl * nyl), r = q % (nxl * nyl);
            cut3_skip_[2][static_cast<size_t>(k * nyl + r / nxl)].push_back(r % nxl);
        }
    }
    for (auto& rows : cut3_skip_)
        for (auto& r : rows) {
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
        }
    return &cut3_skip_;
}

double Simulation::cut3_viscous(const Field& Rv, Field& R) {
    ProfileScope profile(Section::CutResidual);
    const double S = cut3_->viscous(
        *ns, [this, &Rv](int c) -> const State& { return Rv[static_cast<size_t>(cut_lcell(c))]; }, [this](int c) { return cut_lcell(c) >= 0; },
        [this, &R](int c, const State& r) { R[static_cast<size_t>(cut_lcell(c))] = r; });
    cut_loads_ = cut3_->loads();
    return S;
}

Field& Simulation::cut3_sweep_field() { return cut3_Rsweep_; }

const std::vector<int>& Simulation::cut3_zone() const { return cut3_->zone(); }
const std::vector<std::vector<int>>& Simulation::cut3_groups() const { return cut3_->link_groups(); }

}  // namespace fv
