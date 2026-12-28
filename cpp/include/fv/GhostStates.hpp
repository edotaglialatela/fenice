// The ghost states at the sides of a Cartesian domain, one text for the CPU (BoundaryManager) and the graphics card (FlowKernels.inl): no
// standard header, no exception. S is a state with [q], E the gas with cons_to_prim, prim_to_cons and sound_speed(p, rho).
#pragma once

#include "fv/KernelTypes.hpp"

namespace fv {

// Boundary-condition types (see the module page for the ghost-state formulas).
enum class BCType { Wall, NoSlip, MovingWall, VelInlet, MassflowInlet, Outlet, Transmissive, Periodic, NonReflecting, TotalInlet };

// Parameters of the inlet / outlet / moving-wall / non-reflecting BCs.
struct BCParams {
    double u_in = 0.0, v_in = 0.0, rho_in = 1.0, p_out = 1.0;   // inlet/wall velocity, inlet density, outlet pressure
    double nrbc_sigma = 0.28;             // non-reflecting outlet: relaxation towards p_out (0: none)
    double nrbc_beta = -1.0;              // NRBC transverse weight (1: none, 0: full; < 0: Mach number averaged over the side)
    double length[3] = {1.0, 1.0, 1.0};   // global domain size per axis (relaxation length of the NRBC)
    int boundary_order = 1;               // 2: the viscous ghost of a moving wall keeps the internal energy of the interior cell
};

// The types and the parameters of the six sides (left, right, bottom, top, front, back).
struct SideRules {
    BCType types[6] = {BCType::Transmissive, BCType::Transmissive, BCType::Wall, BCType::Wall, BCType::Periodic, BCType::Periodic};
    BCParams params;
};

// Tangential neighbours of a cell next to a non-reflecting side: for each tangential axis t (use[t]) the primitive states at both ends of the
// central difference (the cell itself at a domain end, then span = 1) and the number of cell widths between them (2, or 1 at an end).
template <class S>
struct TangentStates {
    bool use[3] = {false, false, false};
    S Wlo[3], Whi[3];
    double span[3] = {2.0, 2.0, 2.0};
};

// The motion that carries a pattern across a non-reflecting side: averages over the side of the Mach number out of the domain and the velocity.
struct SideMotion {
    double mach = 0.0, velocity[3] = {0.0, 0.0, 0.0};
};

// std::max and std::min, which the card's compiler does not have.
inline double larger_of(double a, double b) { return a < b ? b : a; }
inline double smaller_of(double a, double b) { return b < a ? b : a; }

// The slot of the momentum along an axis (kMom).
inline int momentum_slot(int axis) { return axis == 2 ? 4 : axis + 1; }

// A solid side that does not move along its normal: its ghost mirrors the normal velocity, so that no mass and no energy is carried through it.
inline bool closed_side(const SideRules& rules, int side) {
    const BCType bc = rules.types[side];
    if (bc == BCType::MovingWall) return side / 2 == 2 || (side / 2 == 0 ? rules.params.u_in : rules.params.v_in) == 0.0;
    return bc == BCType::Wall || bc == BCType::NoSlip;
}

// Density of the ghost of a velocity inlet: the mean of ghost and cell is rho_in, as for the velocity. Beside a cell denser than
// 1.5 rho_in the ghost stops at rho_in / 2 (the reflected value would go negative).
inline double inlet_ghost_density(double rho_in, double rho) { return larger_of(2.0 * rho_in - rho, 0.5 * rho_in); }

// BoundaryManager::ghost_state (a periodic or non-reflecting side is the caller's error).
template <class S, class E>
inline S side_ghost(const SideRules& rules, int side, const S& Ui, double u_target, const E& eos) {
    const BCType bc = rules.types[side];
    const BCParams& values = rules.params;
    if (bc == BCType::Transmissive) return Ui;
    const int axis = side / 2;
    const double nxn = axis == 0 ? 1.0 : 0.0;
    const double nyn = axis == 1 ? 1.0 : 0.0;
    const double nzn = axis == 2 ? 1.0 : 0.0;
    const S Wi = eos.cons_to_prim(Ui);
    S Wg = Wi;
    switch (bc) {
    case BCType::Wall: {
        const double Vn = Wi[1] * nxn + Wi[2] * nyn + Wi[4] * nzn;
        Wg[1] = Wi[1] - 2.0 * Vn * nxn;
        Wg[2] = Wi[2] - 2.0 * Vn * nyn;
        Wg[4] = Wi[4] - 2.0 * Vn * nzn;
        break;
    }
    case BCType::NoSlip:
        Wg[1] = -Wi[1];
        Wg[2] = -Wi[2];
        Wg[4] = -Wi[4];
        break;
    case BCType::VelInlet: Wg[0] = inlet_ghost_density(values.rho_in, Wi[0]); [[fallthrough]];
    case BCType::MovingWall:
        Wg[1] = 2.0 * values.u_in - Wi[1];
        Wg[2] = 2.0 * values.v_in - Wi[2];
        Wg[4] = -Wi[4];   // wall / inlet velocity has no z-component
        break;
    case BCType::MassflowInlet:
        Wg[1] = 2.0 * u_target - Wi[1];
        Wg[2] = 2.0 * values.v_in - Wi[2];
        Wg[4] = -Wi[4];
        break;
    case BCType::Outlet: {
        const double Vn = Wi[1] * nxn + Wi[2] * nyn + Wi[4] * nzn;
        const bool outflow = Vn >= 0;
        Wg[1] = outflow ? Wi[1] : 0.0;
        Wg[2] = outflow ? Wi[2] : 0.0;
        Wg[4] = outflow ? Wi[4] : 0.0;
        Wg[3] = larger_of(values.p_out, 1e-5);
        break;
    }
    default: break;
    }
    return eos.prim_to_cons(Wg);
}

// BoundaryManager::nonreflecting_ghost.
template <class S, class E>
inline S nonreflecting_side_ghost(const SideRules& rules, int side, const S& Ui, const TangentStates<S>& tg, const double* hs, const SideMotion& mean, const E& eos) {
    const BCParams& values = rules.params;
    const bool isR = side % 2 == 1;
    const int axis = side / 2;
    const S Wi = eos.cons_to_prim(Ui);
    S Wg = Wi;
    // Characteristic outlet (Rudy & Strikwerda 1980; Poinsot & Lele 1992; transverse
    // terms: Lodato, Domingo & Vervisch 2008). The ghost differs from the cell only in
    // the incoming acoustic characteristic w1 = p - rho c u_out, whose amplitude is
    //   L1 = K (p - p_out) - (1 - beta) T1,   K = sigma c (1 - M^2) / L,
    // with T1 the transverse terms of the w1 equation. A pattern that leaves is carried by the mean velocity of the side: beta is
    // the mean Mach number (Granet et al. 2010; the local one fails where a strong vortex stops or reverses the flow), and the
    // transport along the side in T1 is relative to the mean velocity (w1 moves along the side with that one). Across one cell the jump is
    // dw1 = -h L1 / (c - u_out); the K part alone gives -sigma (1 + M) h / L (p - p_out).
    // Outgoing acoustic, entropy and vorticity waves are extrapolated (as transmissive).
    const double s = isR ? 1.0 : -1.0;   // outward normal along the axis
    const int qv = momentum_slot(axis);
    const double u_out = s * Wi[qv];
    const double c = eos.sound_speed(Wi[3], Wi[0]);
    const double M = smaller_of(larger_of(u_out / c, -1.0), 1.0);
    if (M >= 1.0) return eos.prim_to_cons(Wg);   // supersonic outflow: nothing enters
    const double h = hs[axis];
    const double K = values.nrbc_sigma * c * (1.0 - M * M) / values.length[axis];
    const double beta = values.nrbc_beta >= 0.0 ? values.nrbc_beta : mean.mach;
    double T1 = 0.0;   // sum over tangential axes t, v_t' = v_t - its mean: v_t' dp/dt + rho c^2 dv_t/dt - rho c s v_t' du_n/dt
    if (beta < 1.0)
        for (int t = 0; t < 3; ++t) {
            if (!tg.use[t]) continue;
            const S &Wl = tg.Wlo[t], &Wh = tg.Whi[t];
            const double ht = tg.span[t] * hs[t];
            const int qt = momentum_slot(t);
            const double vt = Wi[qt] - mean.velocity[t];
            T1 += vt * (Wh[3] - Wl[3]) / ht + Wi[0] * c * c * (Wh[qt] - Wl[qt]) / ht -
                  Wi[0] * c * s * vt * (Wh[qv] - Wl[qv]) / ht;
        }
    const double dw1 = -h * (K * (Wi[3] - values.p_out) - (1.0 - beta) * T1) / (c - u_out);
    Wg[3] = Wi[3] + 0.5 * dw1;
    Wg[qv] = Wi[qv] - s * dw1 / (2.0 * Wi[0] * c);
    Wg[0] = Wi[0] + 0.5 * dw1 / (c * c);
    return eos.prim_to_cons(Wg);
}

// The ghost of a moving wall flips and shifts the momentum; its total energy must follow, so that the ghost has the
// internal energy (pressure, temperature) of the interior cell: copying E would put a spurious jump of temperature
// of the order of the kinetic energy difference across the wall.
template <class S>
inline void match_kinetic_energy(S& g, const S& in) {
    g[3] = in[3] + 0.5 * (g[1] * g[1] + g[2] * g[2] + g[4] * g[4] - in[1] * in[1] - in[2] * in[2] - in[4] * in[4]) / in[0];
}

// BoundaryManager::viscous_ghost (dim 2) and viscous_ghost_3d (dim 3): the zero-gradient copy with the momentum rules of the side.
template <int dim, class S, class E>
inline S viscous_side_ghost(const SideRules& rules, int side, const S& in, const E& eos) {
    const BCParams& values = rules.params;
    const double wall[3] = {values.u_in, values.v_in, 0.0};   // velocity of a moving wall
    const int d = side / 2;
    S g = in;
    switch (rules.types[side]) {
    case BCType::NoSlip:
        for (int t = 0; t < dim; ++t) g[momentum_slot(t)] = -in[momentum_slot(t)];
        break;
    case BCType::Wall: g[momentum_slot(d)] = -in[momentum_slot(d)]; break;
    case BCType::MovingWall:
        for (int t = 0; t < dim; ++t) {
            const int q = momentum_slot(t);
            g[q] = t == d ? -in[q] : 2.0 * in[0] * wall[t] - in[q];
        }
        if (values.boundary_order == 2) match_kinetic_energy(g, in);
        break;
    case BCType::VelInlet: return side_ghost(rules, side, in, 0.0, eos);
    default: break;
    }
    return g;
}

}   // namespace fv
