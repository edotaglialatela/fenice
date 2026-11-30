// The cut-cell wall on a 3-D uniform mesh (ibm_wall = "cut"): the host side of CutWall3 (CutWall3.cpp holds the wall's operations). The wall
// runs on the whole mesh as its window; this file loads the zone's states (serial: copied; MPI: this strip's and the others' fetched) and writes
// only the cells and faces of this strip, so any rank count gives the serial bits.
#include "fv/Simulation.hpp"

#include <algorithm>
#include <stdexcept>

#include "SimulationInternal.hpp"

namespace fv {

using sim_detail::lower;

void Simulation::cut3_setup(bool verbose) {
    const Mesh& m = mesh;
    // the body: a sphere as a triangulated surface (edges at most a quarter cell, the vertices on the sphere), clipped exactly to the cells;
    // a circle or polygon extruded along z through every layer
    const bool sphere = lower(p.ibm_shape) == "sphere";
    CutGeometry3 g;
    if (sphere) {
        g = build_cut_geometry3(m, sphere_tri_mesh(p.ibm_cx, p.ibm_cy, p.ibm_cz, p.ibm_radius, 0.25 * std::min({m.dx, m.dy, m.dz})));
    } else {
        const Mesh layer = generate_cartesian_mesh(m.Lx, m.Ly, m.nx, m.ny, m.x0, m.y0);
        g = extrude_cut_geometry(m, build_cut_geometry(layer, ibm->boundary_polygon()));
    }
    CutWall3::Options o;
    o.viscous = p.use_viscous;
    o.shock_blend = p.shock_blend;
    o.cx = p.ibm_cx;
    o.cy = p.ibm_cy;
    o.sphere = sphere;
    o.radius = p.ibm_radius;
    o.domain[0] = m.nx;
    o.domain[1] = m.ny;
    o.domain[2] = m.nz;
    const auto is_wall = [](BCType t) { return t == BCType::Wall || t == BCType::NoSlip || t == BCType::MovingWall; };
    o.zper = parse_bc(p.bc_zmin) == BCType::Periodic && parse_bc(p.bc_zmax) == BCType::Periodic;
    o.wall_lo = is_wall(parse_bc(p.bc_zmin));
    o.wall_hi = is_wall(parse_bc(p.bc_zmax));
    cut3_ = std::make_shared<CutWall3>(m, std::move(g), *ibm, fluid, riemann, o);
    ibm->set_mask(std::vector<char>(cut3_->geometry().solid));   // the cells of the body: those with no fluid
    if (verbose)
        std::printf("[IBM] Cut-cell wall (3-D): %zu cut cells, %zu small ones redistributed, %zu link groups, %zu band cells (%d from the ghost "
                    "values), zone of %zu cells\n", cut3_->num_cut(), cut3_->num_small(), cut3_->link_groups().size(), cut3_->num_band(),
                    cut3_->num_fallback(), cut3_->zone().size());
    if (verbose && p.use_viscous)
        std::printf("[IBM] Cut-cell wall (3-D): no-slip, quadratic velocity fit (%d cells keep a linear one)\n", cut3_->num_linear());
}

void Simulation::cut3_load_zone(const Field& U) {
    const std::vector<int>& zone = cut3_->zone();
    Field& Uz = cut3_->states();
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
    cut3_->reconstruct(
        [this](int f, bool right, const State& V) {
            const int lf = cut_lface(f);
            if (lf >= 0) (right ? UR_ : UL_)[static_cast<size_t>(lf)] = V;
        },
        [&bm](int side, const State& V) { return bm.ghost_state(static_cast<Face>(side), V, 0.0); });
}

void Simulation::cut3_fluxes(const MusclReconstruction* mu, Field& R, double& S) {
    cut3_->fluxes(
        mu != nullptr, [this](int c) { return cut_lcell(c) >= 0; }, [this](int f) { return &F_[static_cast<size_t>(cut_lface(f))]; },
        [this, &R](int c, const State& r) { R[static_cast<size_t>(cut_lcell(c))] = r; }, S);
    cut_loads_ = cut3_->loads();
}

void Simulation::cut3_link_residuals(Field& R) const {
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
    cut3_load_zone(U);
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
