#include "fv/Boundaries.hpp"

#include <cctype>
#include <stdexcept>

namespace fv {

namespace {
std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
}   // namespace

BCType parse_bc(const std::string& s_in) {
    const std::string s = lower(s_in);
    if (s == "wall" || s == "inviscid wall (slip)") return BCType::Wall;
    if (s == "no_slip" || s == "viscous wall (no-slip)") return BCType::NoSlip;
    if (s == "moving_wall" || s == "moving wall") return BCType::MovingWall;
    if (s == "vel_inlet" || s == "velocity inlet") return BCType::VelInlet;
    if (s == "massflow_inlet" || s == "mass flow inlet") return BCType::MassflowInlet;
    if (s == "outlet" || s == "pressure outlet") return BCType::Outlet;
    if (s == "transmissive") return BCType::Transmissive;
    if (s == "periodic") return BCType::Periodic;
    if (s == "nonreflecting" || s == "non_reflecting" || s == "non-reflecting outlet") return BCType::NonReflecting;
    throw std::invalid_argument("Unknown boundary condition type: '" + s_in + "'");
}

std::string bc_name(BCType t) {
    switch (t) {
    case BCType::Wall: return "wall";
    case BCType::NoSlip: return "no_slip";
    case BCType::MovingWall: return "moving_wall";
    case BCType::TotalInlet: return "total_inlet";
    case BCType::VelInlet: return "vel_inlet";
    case BCType::MassflowInlet: return "massflow_inlet";
    case BCType::Outlet: return "outlet";
    case BCType::Transmissive: return "transmissive";
    case BCType::NonReflecting: return "nonreflecting";
    default: return "periodic";
    }
}

void BoundaryManager::set_boundary_types(BCType left, BCType right, BCType bottom, BCType top) {
    rules_.types[0] = left;
    rules_.types[1] = right;
    rules_.types[2] = bottom;
    rules_.types[3] = top;
}

// ---------------------------------------------------------------------------
// Convective ghost cells
// ---------------------------------------------------------------------------

void BoundaryManager::apply_boundary_conditions(const Field& U, FaceField& UL, FaceField& UR, bool interior) const {
    const int nx = mesh_.nx, ny = mesh_.ny, nz = mesh_.nz;
    const Mesh& m = mesh_;
    UL.resize(m.num_faces());   // every face is written below (interior + sides)
    UR.resize(m.num_faces());

    const int nkx = interior ? ny * nz : 0, nky = interior ? (ny - 1) * nz : 0;
    // Interior x-faces
#pragma omp parallel for schedule(static) if (nx * ny * nz >= kOmpMinWork)
    for (int kj = 0; kj < nkx; ++kj) {
        const int j = kj % ny, k = kj / ny;
        for (int i = 1; i < nx; ++i) {
            const int f = m.xface(i, j, k);
            UL[f] = U[m.cell(i - 1, j, k)];
            UR[f] = U[m.cell(i, j, k)];
        }
    }
    // Interior y-faces
#pragma omp parallel for schedule(static) if (nx * ny * nz >= kOmpMinWork)
    for (int kj = 0; kj < nky; ++kj) {
        const int j = kj % (ny - 1) + 1, k = kj / (ny - 1);
        for (int i = 0; i < nx; ++i) {
            const int f = m.yface(i, j, k);
            UL[f] = U[m.cell(i, j - 1, k)];
            UR[f] = U[m.cell(i, j, k)];
        }
    }
    // Interior z-faces (3-D)
    if (interior && m.is3d()) {
#pragma omp parallel for schedule(static) if (nx * ny * nz >= kOmpMinWork)
        for (int kj = 0; kj < ny * (nz - 1); ++kj) {
            const int j = kj % ny, k = kj / ny + 1;
            for (int i = 0; i < nx; ++i) {
                const int f = m.zface(i, j, k);
                UL[f] = U[m.cell(i, j, k - 1)];
                UR[f] = U[m.cell(i, j, k)];
            }
        }
    }

    // Sides in a fixed order: right, top, left, bottom (then back, front in 3-D).
    apply_side(U, UL, UR, Face::Right);
    apply_side(U, UL, UR, Face::Top);
    apply_side(U, UL, UR, Face::Left);
    apply_side(U, UL, UR, Face::Bottom);
    if (m.is3d()) {
        apply_side(U, UL, UR, Face::Back);
        apply_side(U, UL, UR, Face::Front);
    }
}

State BoundaryManager::ghost_state(Face side, const State& Ui, double u_target) const {
    const BCType bc = type(side);
    if (bc == BCType::Periodic || bc == BCType::NonReflecting)
        throw std::logic_error("BoundaryManager::ghost_state: no single-cell ghost state for this boundary type");
    return side_ghost(rules_, static_cast<int>(side), Ui, u_target, eos_);
}

void BoundaryManager::NrbcMean::add(const BoundaryManager& bc, Face side, const State& Ui, double w) {
    const State W = bc.eos_.cons_to_prim(Ui);
    const double out = (static_cast<int>(side) & 1) ? 1.0 : -1.0;
    mach += w * (out * W[kMom[face_axis(side)]] / bc.eos_.sound_speed(W[3], W[0]));
    for (int a = 0; a < 3; ++a) velocity[a] += w * W[kMom[a]];
    weight += w;
}

void BoundaryManager::NrbcMean::finish() {
    mach = std::min(std::abs(mach / weight), 1.0);
    for (double& v : velocity) v /= weight;
}

State BoundaryManager::nonreflecting_ghost(Face side, const State& Ui, const NrbcTangent& tg, const double* hs, const NrbcMean& mean) const {
    return nonreflecting_side_ghost(rules_, static_cast<int>(side), Ui, tg, hs, mean, eos_);
}

bool BoundaryManager::fill_ghost_slab(const Field& U, Face side, int depth, Field& slab) const {
    const Mesh& m = mesh_;
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    const int axis = face_axis(side);
    const int n_axis = axis == 0 ? nx : (axis == 1 ? ny : nz);
    if (n_axis < depth) return false;
    const bool high = (side == Face::Right || side == Face::Top || side == Face::Back);
    const double ut = u_target_[static_cast<int>(side)];
    for (int l = 0; l < depth; ++l) {   // l cells from the boundary
        const int d = high ? l : depth - 1 - l;
        const int a = high ? n_axis - 1 - l : l;   // index of the interior cell along the axis
        if (axis == 0) {
            slab.resize(static_cast<size_t>(ny) * nz * depth);
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j) slab[(static_cast<size_t>(k) * ny + j) * depth + d] = ghost_state(side, U[m.cell(a, j, k)], ut);
        } else if (axis == 1) {
            slab.resize(static_cast<size_t>(depth) * nz * nx);
            for (int k = 0; k < nz; ++k)
                for (int i = 0; i < nx; ++i) slab[(static_cast<size_t>(d) * nz + k) * nx + i] = ghost_state(side, U[m.cell(i, a, k)], ut);
        } else {
            slab.resize(static_cast<size_t>(depth) * ny * nx);
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) slab[(static_cast<size_t>(d) * ny + j) * nx + i] = ghost_state(side, U[m.cell(i, j, a)], ut);
        }
    }
    return true;
}

State BoundaryManager::viscous_ghost(Face side, const State& in) const { return viscous_side_ghost<2>(rules_, static_cast<int>(side), in, eos_); }

State BoundaryManager::viscous_ghost_3d(Face side, const State& in) const { return viscous_side_ghost<3>(rules_, static_cast<int>(side), in, eos_); }

void BoundaryManager::apply_side(const Field& U, FaceField& UL, FaceField& UR, Face side) const {
    const int n = mesh_.boundary_count(side);
    if (n == 0) return;
    const BCType bc = type(side);
    const bool isR = (side == Face::Right || side == Face::Top || side == Face::Back);   // ghost goes into U_R
    const int axis = face_axis(side);
    const int nx = mesh_.nx, ny = mesh_.ny, nz = mesh_.nz;

    // Mass-flow inlet needs the side-averaged interior density.
    double u_target = 0.0;
    if (bc == BCType::MassflowInlet) {
        double sum = 0.0, count = n;
        for (int k = 0; k < n; ++k) sum += eos_.cons_to_prim(U[mesh_.boundary_cell(side, k)])[0];
        const double rho_avg = std::max(sum / count, 1e-5);
        u_target = (rules_.params.rho_in * rules_.params.u_in) / rho_avg;
    }
    u_target_[static_cast<int>(side)] = u_target;
    NrbcMean mean;
    if (bc == BCType::NonReflecting && nrbc_averages()) {
        for (int k = 0; k < n; ++k) mean.add(*this, side, U[mesh_.boundary_cell(side, k)], 1.0);
        mean.finish();
    }

    for (int k = 0; k < n; ++k) {
        const int f = mesh_.boundary_face(side, k);
        const int cell = mesh_.boundary_cell(side, k);
        const State& Ui = U[cell];
        State Ug;

        if (bc == BCType::Periodic) {
            int opp;
            switch (side) {
            case Face::Left: opp = cell + (nx - 1); break;
            case Face::Right: opp = cell - (nx - 1); break;
            case Face::Bottom: opp = cell + (ny - 1) * nx; break;
            case Face::Top: opp = cell - (ny - 1) * nx; break;
            case Face::Front: opp = cell + (nz - 1) * ny * nx; break;
            default: opp = cell - (nz - 1) * ny * nx; break;
            }
            Ug = U[opp];
        } else if (bc != BCType::NonReflecting) {
            Ug = ghost_state(side, Ui, u_target);
        } else {
            // Non-reflecting: the tangential neighbours of the cell (central, wrapped or one-sided at the ends)
            NrbcTangent tg;
            const int ijk[3] = {cell % nx, (cell / nx) % ny, cell / (nx * ny)};
            const int n3[3] = {nx, ny, nz};
            for (int t = 0; t < 3; ++t) {
                if (t == axis || n3[t] == 1) continue;
                const bool wrap = type(static_cast<Face>(2 * t)) == BCType::Periodic &&
                                  type(static_cast<Face>(2 * t + 1)) == BCType::Periodic;
                auto prim = [&](int d) {
                    int idx[3] = {ijk[0], ijk[1], ijk[2]};
                    idx[t] = d;
                    return eos_.cons_to_prim(U[mesh_.cell(idx[0], idx[1], idx[2])]);
                };
                int lo = ijk[t] - 1, hi = ijk[t] + 1;
                double span = 2.0;
                if (wrap) {
                    lo = (lo + n3[t]) % n3[t];
                    hi = hi % n3[t];
                } else {
                    if (lo < 0) {
                        lo = 0;
                        span -= 1.0;
                    }
                    if (hi >= n3[t]) {
                        hi = n3[t] - 1;
                        span -= 1.0;
                    }
                    if (span <= 0.0) continue;
                }
                tg.use[t] = true;
                tg.Wlo[t] = prim(lo);
                tg.Whi[t] = prim(hi);
                tg.span[t] = span;
            }
            const double hs[3] = {mesh_.dx, mesh_.dy, mesh_.dz};
            Ug = nonreflecting_ghost(side, Ui, tg, hs, mean);
        }

        if (isR) {
            UL[f] = Ui;
            UR[f] = Ug;
        } else {
            UL[f] = Ug;
            UR[f] = Ui;
        }
    }
}

// ---------------------------------------------------------------------------
// Diffusive ghost cells
// ---------------------------------------------------------------------------

void BoundaryManager::get_padded_U(const Field& U, Field& P) const {
    if (mesh_.is3d()) throw std::logic_error("BoundaryManager::get_padded_U is for 2-D meshes");
    const int nx = mesh_.nx, ny = mesh_.ny;
    const int W = nx + 2;
    PaddedFrame F;
    get_padded_frame(U, F);
    P.resize(static_cast<size_t>(ny + 2) * W);
#pragma omp parallel for schedule(static) if (nx * ny >= kOmpMinWork)
    for (int jj = 0; jj < ny + 2; ++jj) {
        State* row = &P[static_cast<size_t>(jj) * W];
        if (jj == 0 || jj == ny + 1) {
            const Field& g = jj == 0 ? F.bottom : F.top;
            for (int ii = 0; ii < W; ++ii) row[ii] = g[ii];
        } else {
            row[0] = F.left[jj - 1];
            for (int i = 0; i < nx; ++i) row[i + 1] = U[(jj - 1) * nx + i];
            row[nx + 1] = F.right[jj - 1];
        }
    }
}

void BoundaryManager::get_padded_frame(const Field& U, PaddedFrame& F) const {
    const int nx = mesh_.nx, ny = mesh_.ny;
    const int W = nx + 2;
    F.bottom.resize(W);
    F.top.resize(W);
    F.left.resize(ny);
    F.right.resize(ny);

    // Edge padding (zero-gradient everywhere, corners included)
    for (int ii = 0; ii < W; ++ii) {
        const int i = std::min(std::max(ii - 1, 0), nx - 1);
        F.bottom[ii] = U[i];
        F.top[ii] = U[(ny - 1) * nx + i];
    }
    for (int j = 0; j < ny; ++j) {
        F.left[j] = U[j * nx];
        F.right[j] = U[j * nx + nx - 1];
    }

    // the ghost entry at padded (jj, ii); only the ring is addressed
    auto at = [&](int jj, int ii) -> State& {
        if (jj == 0) return F.bottom[ii];
        if (jj == ny + 1) return F.top[ii];
        return ii == 0 ? F.left[jj - 1] : F.right[jj - 1];
    };
    const double u_in = rules_.params.u_in, v_in = rules_.params.v_in;
    const bool e2 = rules_.params.boundary_order == 2;

    // Bottom
    switch (type(Face::Bottom)) {
    case BCType::NoSlip:
        for (int i = 0; i < nx; ++i) {
            const State& in = U[i];
            at(0, i + 1)[1] = -in[1];
            at(0, i + 1)[2] = -in[2];
        }
        break;
    case BCType::MovingWall:
        for (int i = 0; i < nx; ++i) {
            const State& in = U[i];
            at(0, i + 1)[1] = 2.0 * in[0] * u_in - in[1];
            at(0, i + 1)[2] = -in[2];
            if (e2) match_kinetic_energy(at(0, i + 1), in);
        }
        break;
    case BCType::VelInlet:
        for (int i = 0; i < nx; ++i) at(0, i + 1) = ghost_state(Face::Bottom, U[i]);
        break;
    case BCType::Wall:
        for (int i = 0; i < nx; ++i) at(0, i + 1)[2] = -U[i][2];
        break;
    case BCType::Periodic:
        for (int i = 0; i < nx; ++i) at(0, i + 1) = U[(ny - 1) * nx + i];
        break;
    default: break;
    }
    // Top
    switch (type(Face::Top)) {
    case BCType::NoSlip:
        for (int i = 0; i < nx; ++i) {
            const State& in = U[(ny - 1) * nx + i];
            at(ny + 1, i + 1)[1] = -in[1];
            at(ny + 1, i + 1)[2] = -in[2];
        }
        break;
    case BCType::Wall:
        for (int i = 0; i < nx; ++i) at(ny + 1, i + 1)[2] = -U[(ny - 1) * nx + i][2];
        break;
    case BCType::Periodic:
        for (int i = 0; i < nx; ++i) at(ny + 1, i + 1) = U[i];
        break;
    case BCType::MovingWall:
        for (int i = 0; i < nx; ++i) {
            const State& in = U[(ny - 1) * nx + i];
            at(ny + 1, i + 1)[1] = 2.0 * in[0] * u_in - in[1];
            at(ny + 1, i + 1)[2] = -in[2];
            if (e2) match_kinetic_energy(at(ny + 1, i + 1), in);
        }
        break;
    case BCType::VelInlet:
        for (int i = 0; i < nx; ++i) at(ny + 1, i + 1) = ghost_state(Face::Top, U[(ny - 1) * nx + i]);
        break;
    default: break;
    }
    // Left
    switch (type(Face::Left)) {
    case BCType::NoSlip:
        for (int j = 0; j < ny; ++j) {
            const State& in = U[j * nx];
            at(j + 1, 0)[1] = -in[1];
            at(j + 1, 0)[2] = -in[2];
        }
        break;
    case BCType::Wall:
        for (int j = 0; j < ny; ++j) at(j + 1, 0)[1] = -U[j * nx][1];
        break;
    case BCType::Periodic:
        for (int j = 0; j < ny; ++j) at(j + 1, 0) = U[j * nx + nx - 1];
        break;
    case BCType::MovingWall:
        for (int j = 0; j < ny; ++j) {
            const State& in = U[j * nx];
            at(j + 1, 0)[1] = -in[1];
            at(j + 1, 0)[2] = 2.0 * in[0] * v_in - in[2];
            if (e2) match_kinetic_energy(at(j + 1, 0), in);
        }
        break;
    case BCType::VelInlet:
        for (int j = 0; j < ny; ++j) at(j + 1, 0) = ghost_state(Face::Left, U[j * nx]);
        break;
    default: break;
    }
    // Right
    switch (type(Face::Right)) {
    case BCType::NoSlip:
        for (int j = 0; j < ny; ++j) {
            const State& in = U[j * nx + nx - 1];
            at(j + 1, nx + 1)[1] = -in[1];
            at(j + 1, nx + 1)[2] = -in[2];
        }
        break;
    case BCType::Wall:
        for (int j = 0; j < ny; ++j) at(j + 1, nx + 1)[1] = -U[j * nx + nx - 1][1];
        break;
    case BCType::Periodic:
        for (int j = 0; j < ny; ++j) at(j + 1, nx + 1) = U[j * nx];
        break;
    case BCType::MovingWall:
        for (int j = 0; j < ny; ++j) {
            const State& in = U[j * nx + nx - 1];
            at(j + 1, nx + 1)[1] = -in[1];
            at(j + 1, nx + 1)[2] = 2.0 * in[0] * v_in - in[2];
            if (e2) match_kinetic_energy(at(j + 1, nx + 1), in);
        }
        break;
    case BCType::VelInlet:
        for (int j = 0; j < ny; ++j) at(j + 1, nx + 1) = ghost_state(Face::Right, U[j * nx + nx - 1]);
        break;
    default: break;
    }
}

void BoundaryManager::fix_frame_corners(PaddedFrame3& F) const {
    if (rules_.params.boundary_order != 2) return;
    // The twelve edges: an entry that is ghost along the two axes a < b takes the ghost of the lower axis applied to the entry shifted
    // inside along it (a face-ghost entry of the other axis, which this does not write)
    const int n3[3] = {F.nx, F.ny, F.nz};
    const auto at = [&](const int p[3]) -> State& { return F.at(p[0], p[1], p[2]); };
    for (int t = 0; t < 3; ++t) {
        const int a = t == 0 ? 1 : 0, b = t == 2 ? 1 : 2;
        for (int e = 0; e < 4; ++e) {
            int p[3];
            p[a] = (e & 1) ? n3[a] + 1 : 0;
            p[b] = (e & 2) ? n3[b] + 1 : 0;
            const int d = a;   // the axis whose boundary condition fills the entry
            const bool hi = p[d] != 0;
            const Face side = static_cast<Face>(2 * d + (hi ? 1 : 0));
            for (p[t] = 1; p[t] <= n3[t]; ++p[t]) {
                int q[3] = {p[0], p[1], p[2]};
                if (type(side) == BCType::Periodic) {
                    q[d] = hi ? 1 : n3[d];
                    at(p) = at(q);
                } else {
                    q[d] = hi ? n3[d] : 1;   // adjacent interior layer
                    at(p) = viscous_ghost_3d(side, at(q));   // the wall rules (boundary_order = 2 here: the moving wall matches the energy)
                }
            }
        }
    }
}

void BoundaryManager::fix_frame_corners(PaddedFrame& F) const {
    if (rules_.params.boundary_order != 2) return;
    const int nx = mesh_.nx, ny = mesh_.ny;
    auto at = [&](int jj, int ii) -> State& {
        if (jj == 0) return F.bottom[ii];
        if (jj == ny + 1) return F.top[ii];
        return ii == 0 ? F.left[jj - 1] : F.right[jj - 1];
    };
    auto ghost = [&](bool right, int jj) {
        const State in = at(jj, right ? nx : 1);
        State g = in;
        switch (type(right ? Face::Right : Face::Left)) {
        case BCType::NoSlip: g[1] = -in[1]; g[2] = -in[2]; break;
        case BCType::Wall: g[1] = -in[1]; break;
        case BCType::MovingWall:
            g[1] = -in[1];
            g[2] = 2.0 * in[0] * rules_.params.v_in - in[2];
            match_kinetic_energy(g, in);
            break;
        case BCType::VelInlet: g = ghost_state(right ? Face::Right : Face::Left, in); break;
        case BCType::Periodic: g = at(jj, right ? 1 : nx); break;
        default: break;
        }
        return g;
    };
    for (int jj : {0, ny + 1}) {
        const State l = ghost(false, jj), r = ghost(true, jj);
        at(jj, 0) = l;
        at(jj, nx + 1) = r;
    }
}

// The ghost entries of the 3-D padded state. An entry outside along one axis takes the rule of its side (the opposite cell on a periodic
// one), an entry on an edge or a corner copies the nearest cell.
void BoundaryManager::get_padded_frame(const Field& U, PaddedFrame3& F) const {
    const Mesh& m = mesh_;
    const int n3[3] = {m.nx, m.ny, m.nz};
    F.resize(m.nx, m.ny, m.nz);
    const auto fill = [&](int ii, int jj, int kk) {
        int c[3] = {ii - 1, jj - 1, kk - 1}, axis = -1, outside = 0;
        bool hi = false;
        for (int d = 0; d < 3; ++d) {
            if (c[d] >= 0 && c[d] < n3[d]) continue;
            axis = d;
            hi = c[d] >= 0;
            ++outside;
            c[d] = hi ? n3[d] - 1 : 0;
        }
        const Face side = static_cast<Face>(2 * axis + (hi ? 1 : 0));
        State& g = F.at(ii, jj, kk);
        if (outside == 1 && type(side) == BCType::Periodic) {
            c[axis] = hi ? 0 : n3[axis] - 1;
            g = U[m.cell(c[0], c[1], c[2])];
        } else {
            const State& in = U[m.cell(c[0], c[1], c[2])];
            g = outside == 1 ? viscous_ghost_3d(side, in) : in;   // a copy of `in` on a side that is not a wall or a velocity inlet
        }
    };
    const bool threaded = m.nx * m.ny * m.nz >= kOmpMinWork;
#pragma omp parallel for schedule(static) if (threaded)
    for (int jj = 0; jj < m.ny + 2; ++jj)
        for (int kk : {0, m.nz + 1})
            for (int ii = 0; ii < m.nx + 2; ++ii) fill(ii, jj, kk);
#pragma omp parallel for schedule(static) if (threaded)
    for (int kk = 1; kk <= m.nz; ++kk) {
        for (int jj : {0, m.ny + 1})
            for (int ii = 0; ii < m.nx + 2; ++ii) fill(ii, jj, kk);
        for (int jj = 1; jj <= m.ny; ++jj) {
            fill(0, jj, kk);
            fill(m.nx + 1, jj, kk);
        }
    }
}

}   // namespace fv
