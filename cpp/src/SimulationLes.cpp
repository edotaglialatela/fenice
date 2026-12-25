// The fields of the LES snapshots: the eddy viscosity ratio and what the wall model gives at the walls.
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
    if (!p.use_les || p.les_model == "dmm1" || !p.use_channel_wall_model) return out;
    const Mesh& m = mesh;
    double bulk = 0, mean_mass = 0;
    add_les_ratio(out, state, nullptr, bulk, mean_mass);
    const auto record = wall_fields(out, static_cast<size_t>(m.num_cells()), 0.5 * mean_mass * bulk * bulk);
    const double cp = fluid.transport_law().thermal_conductivity(1.0, 1.0);
    for (int k = 0; k < m.nz; ++k)
        for (int side : {0, 1})
            for (int i = 0; i < m.nx; ++i) {   // written in the wall cell, read from the model's sampling cell
                const int off = NavierStokes::kChannelSampleCell;
                const int c = m.cell(i, side ? m.ny - 1 : 0, k), from = m.cell(i, side ? m.ny - 1 - off : off, k);
                record(c, CutWall3::channel_sample(fluid.cons_to_prim(state[from]), NavierStokes::channel_sample_height(m.dy), p.mu, cp, p.pr));
            }
    return out;
}

}  // namespace fv
