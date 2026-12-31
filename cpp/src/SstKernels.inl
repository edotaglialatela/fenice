// The k-omega SST model on the graphics card (CellSst.cpp, Sst.hpp): what each kernel does for one cell, face or cut cell. A piece of text after FlowKernels.inl
// (and, in one_double, WallKernels.inl), in the namespaces one_double and one_single: rho k and rho omega, their balances and the wall law are always double,
// what the faces and the sources are made of is Real. Of a pair of numbers k (or rho k) is the first. In double the expressions and their order are the CPU's;
// tanh, exp, log and cbrt are the functions of the card there, whose last digit may differ.

inline Real greatest(Real a, Real b) { return a < b ? b : a; }
inline Real least(Real a, Real b) { return b < a ? b : a; }

// CellFluxEngine::sst_limit for leaf first + i: k and omega back in their range after a stage. U: the flow at the same stage.
struct SstLimitArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstLimit;
    static constexpr bool kInSingle = kSingle;
    const double* U;
    double* T;
    long long stride;
    int first;
    SstNumbers law;
};
inline void item(const SstLimitArgs& a, int i) {
    const int c = a.first + i;
    const double rho = a.U[c];
    double k = a.T[c];
    if (k < 0.0) a.T[c] = k = 0.0;
    const double low = larger_of(k / (a.law.max_ratio * a.law.mu), 1e-10 * a.law.omega_in) * rho;
    if (a.T[a.stride + c] < low) a.T[a.stride + c] = low;
}

// The wall law of a cut cell from the states U (CellFluxEngine::sst_cut_law, CutWall3::equilibrium_shear): the shear, the density at the wall and the
// tangential velocity of its sample, at [q bands + k]. Beyond the table the shear is kNoWallLaw, which ends the run (WallBalanceArgs).
struct SstWallLawArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstWallLaw;
    static constexpr bool kInSingle = kSingle;
    WallTable t;
    const int* sample;       // of a band cell: the leaf its law is read in, -1
    const double* U;
    long long stride;
    GasLaw gas;
    double mu, cp, prandtl;
    const double* ratios;    // CutWall3::wall_ratios
    double* law;
    double u_road;           // the speed of a road under the body, which a sample beyond it sees (CutWall3::mirror_sample)
};
inline double cubic(const double* p, double t) {   // through the values at the nodes -1, 0, 1, 2
    return p[0] * (-t * (t - 1) * (t - 2) / 6) + p[1] * ((t + 1) * (t - 1) * (t - 2) / 2) + p[2] * (-(t + 1) * t * (t - 2) / 2) + p[3] * ((t + 1) * t * (t - 1) / 6);
}
inline double tabulated_shear(const double* ratios, double speed, double h, double rho, double T, double mu, double rise) {
    const double beta = rise / (T + rise), rw = rho * T / (T + rise), re = rw * speed * h / mu;
    if (!(re >= kWallReMin && re <= kWallReMax && beta >= 0.0 && beta <= kWallBetaMax)) {
        if (speed == 0.0) return 0.0;
        if (re < kWallReMin) return mu * speed / h;
        return re == re ? kNoWallLaw : re;   // (not a number stays one)
    }
    const double span = log(kWallReMax / kWallReMin);
    const double x = log(re / kWallReMin) / span * (kWallReNodes - 1), y = beta / kWallBetaMax * (kWallBetaNodes - 1);
    int i = static_cast<int>(x), j = static_cast<int>(y);
    i = i < 1 ? 1 : (i > kWallReNodes - 3 ? kWallReNodes - 3 : i);
    j = j < 1 ? 1 : (j > kWallBetaNodes - 3 ? kWallBetaNodes - 3 : j);
    double column[4];
    FV_UNROLL
    for (int k = 0; k < 4; ++k) {
        double p[4];
        FV_UNROLL
        for (int e = 0; e < 4; ++e) p[e] = ratios[(j - 1 + k) * kWallReNodes + i - 1 + e];
        column[k] = cubic(p, x - i);
    }
    const double f = exp(cubic(column, y - j));
    return rw * speed * speed * f * f;
}
inline void item(const SstWallLawArgs& a, int k) {
    const WallTable& t = a.t;
    const long long n = t.bands;
    double out[5] = {};
    if (a.sample[k] >= 0) {
        const one_double::VEos E(a.gas);
        const int c = a.sample[k];
        one_double::Vec5 u;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) u.q[q] = one_double::number(a.U[q * a.stride + c]);
        u = E.cons_to_prim(u);
        one_double::Numbers<5> W;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) W.q[q] = u.q[q].x;
        one_double::mirror(W, t.sample_mark[k]);
        if (t.sample_mark[k] & kRoad) W.q[1] = 2.0 * a.u_road - W.q[1];
        const one_double::Numbers<3> w = one_double::numbers<3>(t.wall_vector, n, k);
        const double area = sqrt(w.q[0] * w.q[0] + w.q[1] * w.q[1] + w.q[2] * w.q[2]), nf[3] = {w.q[0] / area, w.q[1] / area, w.q[2] / area};
        const double un = W.q[1] * nf[0] + W.q[2] * nf[1] + W.q[4] * nf[2], v[3] = {W.q[1] - un * nf[0], W.q[2] - un * nf[1], W.q[4] - un * nf[2]};
        const double speed = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), T = W.q[3] / W.q[0], root = cbrt(a.prandtl);
        out[0] = tabulated_shear(a.ratios, speed, t.sample_height[k], W.q[0], T, a.mu, root * speed * speed / (2.0 * a.cp));
        out[1] = W.q[3] / (T + root * speed * speed / (2 * a.cp));
        FV_UNROLL
        for (int d = 0; d < 3; ++d) out[2 + d] = v[d];
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.law[q * n + k] = out[q];
}

// SstModel::wall_omega
inline double wall_omega(const SstNumbers& s, double nu, double u_tau, double k, double y) {
    const double u = larger_of(u_tau, s.wall_share * (sqrt(sqrt(s.beta_star)) * sqrt(k)));
    const double visc = 6.0 * nu / (s.beta[0] * y * y), outer = u / (sqrt(s.beta_star) * s.kappa * y);
    return sqrt(visc * visc + outer * outer);
}

// omega of a leaf beside the body, from the shear of the cut cell nearest to it (the end of CellFluxEngine::sst_limit).
struct SstNearWallArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstNearWall;
    static constexpr bool kInSingle = kSingle;
    const int *leaf, *cut;   // cut: the band cell
    const double* distance;
    const unsigned char* road; // the leaf is below the samples of a road too: the larger value
    const double *U, *shear; // shear: SstWallLawArgs::law
    double* T;
    long long stride, bands;
    SstNumbers law;
};
inline void item(const SstNearWallArgs& a, int i) {
    const int c = a.leaf[i], k = a.cut[i];
    if (a.shear[k] >= kNoWallLaw) {   // no number: the run stops
        a.T[a.stride + c] = a.shear[k] * kNoWallLaw * 0.0;
        return;
    }
    const double rho = a.U[c];
    const double omega = rho * wall_omega(a.law, a.law.mu / rho, sqrt(a.shear[k] / a.shear[a.bands + k]), a.T[c] / rho, a.distance[i]);
    a.T[a.stride + c] = a.road[i] ? larger_of(a.T[a.stride + c], omega) : omega;
}

// The leaves at the sides with the wall law, no-slip sides and roads (CellFluxEngine::SstTables::sides), by leaf: entry e is leaf[e], `from` cells from side[e].
struct WallLawEntries {
    const int *leaf, *side, *from, *n, *at;   // at: the leaves the law reads, at [4 e + q]
    const double *height, *distance;
    int count;
    const double *open, *share;   // CellFluxEngine::SstTables::Side
};
// The wall law of an entry from the states U (CellFluxEngine::sst_wall, sst_road_law): what CutWall3::channel_sample gives of it, and the velocity along the side.
struct SideLaw {
    double tau, rho, v[2];   // rho: at the wall; v: along the lower and the upper of the other axes
};
struct WallLawSide {
    const double* U;
    long long stride;
    GasLaw gas;
    double mu, cp, prandtl, u_road;
    const double* ratios;
    BCType types[6];
};
inline SideLaw side_law(const WallLawEntries& t, const WallLawSide& a, int e) {
    const one_double::VEos E(a.gas);
    const auto of = [&](int q, int slot) { return a.U[slot * a.stride + t.at[4 * e + q]]; };
    one_double::Vec5 u;
    FV_UNROLL
    for (int q = 0; q < 5; ++q)
        u.q[q] = one_double::number(t.n[e] == 1 ? of(0, q) : (t.n[e] == 2 ? 0.5 * (of(0, q) + of(1, q)) : 0.25 * ((of(0, q) + of(1, q)) + (of(2, q) + of(3, q)))));
    u = E.cons_to_prim(u);
    double W[5];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) W[q] = u.q[q].x;
    if (a.types[t.side[e]] == BCType::MovingWall) W[1] -= a.u_road;
    const int axis = t.side[e] >> 1;
    SideLaw s;
    s.v[0] = axis == 0 ? W[2] : W[1];
    s.v[1] = axis == 2 ? W[2] : W[4];
    const double speed = sqrt(s.v[0] * s.v[0] + s.v[1] * s.v[1]), T = W[3] / W[0], root = cbrt(a.prandtl);
    s.tau = tabulated_shear(a.ratios, speed, t.height[e], W[0], T, a.mu, root * speed * speed / (2.0 * a.cp));
    s.rho = W[3] / (T + root * speed * speed / (2 * a.cp));
    return s;
}
// omega of a leaf below the samples of the sides, the largest where it is near two of them (CellFluxEngine::sst_limit).
struct SstSideOmegaArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstSideOmega;
    static constexpr bool kInSingle = kSingle;
    WallLawEntries t;
    WallLawSide wall;
    int first;               // item i: entry first + i, which does those of its leaf if it is the first of them
    double* T;
    SstNumbers law;
};
inline void item(const SstSideOmegaArgs& a, int i) {
    const int e = a.first + i, c = a.t.leaf[e];
    if (e > 0 && a.t.leaf[e - 1] == c) return;
    const double rho = a.wall.U[c], nu = a.law.mu / rho;
    double most = 0.0;
    for (int q = e; q < a.t.count && a.t.leaf[q] == c; ++q) {
        const SideLaw s = side_law(a.t, a.wall, q);
        if (s.tau >= kNoWallLaw) {   // no number: the run stops
            most = s.tau * kNoWallLaw * 0.0;
            break;
        }
        most = larger_of(most, rho * wall_omega(a.law, nu, sqrt(s.tau / s.rho), a.T[c] / rho, a.t.distance[q]));
    }
    a.T[a.wall.stride + c] = most;
}
// The velocity gradients of a leaf beside such a side are those of a flow that slides along it (the first part of CellFluxEngine::sst_cells).
struct SstSideSlopeArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstSideSlope;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    WallLawEntries t;
    int first;
    const double* U;
    Real* G;
    long long stride;
    double h[3];             // of the level of the entries
};
inline void item(const SstSideSlopeArgs& a, int i) {
    const int e = a.first + i, c = a.t.leaf[e], s = a.t.side[e], axis = s >> 1;
    if (a.t.from[e] != 0) return;
    const int in = a.cells.neighbour[static_cast<long long>(s ^ 1) * a.cells.cells + c];
    const double sign = s & 1 ? -1.0 : 1.0;
    const auto velocity = [&](int k, int q) { return a.U[q * a.stride + k] / a.U[k]; };
    FV_UNROLL
    for (int u = 0; u < 3; ++u)
        if (u != axis && u < a.cells.dim) a.G[(3 * u + axis) * a.stride + c] = static_cast<Real>(sign * (velocity(in, kSlot[u]) - velocity(c, kSlot[u])) / a.h[axis]);
}
// The shear of the wall law at the faces of such a side, the work of a road, and what they say on the time step (CellFluxEngine::sst_wall_fluxes): to Fv, in single
// off the flux of FluxArgs, which goes before.
struct SstSideFluxArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstSideFlux;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    WallLawEntries t;
    WallLawSide wall;
    int first;
    Real *F, *Fv;            // as in SideFluxArgs
    Real* speed;             // SstCellArgs::speed of the level
    long long stride;
    double area[3], reach, k_cond, gm1;   // reach: as in GradientArgs
};
// The shear over the speed along the side.
inline double side_drag(const SstSideFluxArgs& a, int e, const SideLaw& w) {
    const double speed = a.cells.dim == 3 ? sqrt(w.v[0] * w.v[0] + w.v[1] * w.v[1]) : fabs(w.v[0]);
    return speed != 0.0 ? w.tau / speed : a.wall.mu / a.t.height[e];
}
// The bound of the speed of entry e's leaf.
inline Real side_speed(const SstSideFluxArgs& a, int e, const SideLaw& w) {
    if (w.tau >= kNoWallLaw) return static_cast<Real>(kNoWallSpeed);
    const int c = a.t.leaf[e];
    const one_double::VEos E(a.wall.gas);
    one_double::Vec5 u;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) u.q[q] = one_double::number(a.wall.U[q * a.wall.stride + c]);
    u = E.cons_to_prim(u);
    const double rho = u.q[0].x, mu = larger_of(a.wall.mu, side_drag(a, e, w) * a.t.height[e]);
    double fast = larger_of(fabs(u.q[1].x), fabs(u.q[2].x));
    if (a.cells.dim == 3) fast = larger_of(fast, fabs(u.q[4].x));
    const double nu = larger_of(4.0 / 3.0 * (mu / rho), a.k_cond * a.gm1 / rho) + 1e-12;
    return static_cast<Real>((fast + E.sound_speed(u.q[3], u.q[0]).x + a.reach * nu) / a.t.share[e]);
}
inline void item(const SstSideFluxArgs& a, int i) {
    const int e = a.first + i, c = a.t.leaf[e], s = a.t.side[e], axis = s >> 1;
    if (a.t.from[e] != 0) return;
    const bool low = !(s & 1);
    const int owner = low ? a.cells.neighbour[static_cast<long long>(s) * a.cells.cells + c] : c;
    const SideLaw w = side_law(a.t, a.wall, e);
    const double drag = side_drag(a, e, w), sign = low ? 1.0 : -1.0;
    double out[4] = {};      // momentum along x, y, z and energy
    const double area = a.area[axis] * a.t.open[e];   // (a body may cover part of a road face)
    out[axis == 0 ? 1 : 0] = sign * drag * w.v[0] * area;
    if (a.cells.dim == 3) out[axis == 2 ? 1 : 2] = sign * drag * w.v[1] * area;
    if (a.wall.types[s] == BCType::MovingWall) out[3] = a.wall.u_road * out[0];
    FV_UNROLL
    for (int k = 0; k < 4; ++k) {
        if (kSingle) a.F[(5 * axis + kSlot[k]) * a.stride + owner] -= static_cast<Real>(out[k]);
        else a.Fv[(4 * axis + k) * a.stride + owner] = static_cast<Real>(out[k]);
    }
    // the leaf's bound, which it holds once: at an edge of the domain its first entry takes those of all its sides (two items must not write one number)
    for (int q = e - 1; q >= 0 && a.t.leaf[q] == c; --q)
        if (a.t.from[q] == 0) return;
    Real most = greatest(a.speed[c - a.cells.first], side_speed(a, e, w));
    for (int q = e + 1; q < a.t.count && a.t.leaf[q] == c; ++q)
        if (a.t.from[q] == 0) most = greatest(most, side_speed(a, q, side_law(a.t, a.wall, q)));
    a.speed[c - a.cells.first] = most;
}

// k and omega of leaf first + i for a pass (CellFluxEngine::sst_divide). U: as the stencils see it.
struct SstValueArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstValue;
    static constexpr bool kInSingle = kSingle;
    const double *U, *T;
    Real* values;
    const unsigned char* body;
    long long stride;
    int first;
    SstNumbers law;
};
inline void item(const SstValueArgs& a, int i) {
    const int c = a.first + i;
    const bool solid = a.body[c] & 1;   // (nothing takes it)
    a.values[c] = static_cast<Real>(solid ? a.law.k_in : a.T[c] / a.U[c]);
    a.values[a.stride + c] = static_cast<Real>(solid ? a.law.omega_in : a.T[a.stride + c] / a.U[c]);
}

// The means of finer leaves, after those of the flow (MeanArgs, CellFluxEngine::sst_virtuals).
struct SstMeanArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstMean;
    static constexpr bool kInSingle = kSingle;
    const int* child;
    long long count;
    int means, first;
    const double* U;
    double* T;
    Real* values;
    long long stride;
    int dim;
};
inline void item(const SstMeanArgs& a, int i) {
    const long long v = a.first + i;
    const int c = a.means + static_cast<int>(v);
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        double* const T = a.T + q * a.stride;
        const auto of = [&](int k) { return T[a.child[k * a.count + v]]; };
        const double low = (of(0) + of(1)) + (of(2) + of(3));
        T[c] = a.dim == 2 ? low * 0.25 : (low + ((of(4) + of(5)) + (of(6) + of(7)))) * 0.125;
        a.values[q * a.stride + c] = static_cast<Real>(T[c] / a.U[c]);
    }
}

// k and omega across a level jump (JumpArgs, the second part of CellFluxEngine::sst_virtuals): of the cells the finer leaves see the coarse leaf's with its limited
// slopes, and those of the coarse side at the faces.
struct SstJumpArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstJump;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const int* around;
    long long slots;
    int first;
    const double *U, *T;
    Real *values, *coarse_side;   // coarse_side: of jump cell jumps + j at [q (means - jumps) + j]
    long long stride;
    Limiter limiter;
    bool reconstruct;
};
template <int dim, int axis>
inline void sst_jump_item(const SstJumpArgs& a, int i, int side) {
    constexpr int per = dim == 2 ? 2 : 4, t1 = axis == 0 ? 1 : 0, t2 = axis == 2 ? 1 : 2;
    const long long k = a.first + i, faces = static_cast<long long>(a.cells.means) - a.cells.jumps;
    const int jump = a.cells.jumps + static_cast<int>(k) * per, C = a.cells.stands_for[jump - a.cells.cells];
    const double near = side == 2 * axis + 1 ? -0.25 : 0.25;
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        const double* const T = a.T + q * a.stride;
        const double own = T[C] / a.U[C];
        const auto slope = [&](int d) {   // (none at a side of the domain)
            const int lo = a.around[2ll * d * a.slots + k], hi = a.around[(2ll * d + 1) * a.slots + k];
            const double b = lo >= 0 ? T[lo] / a.U[lo] : own, f = hi >= 0 ? T[hi] / a.U[hi] : own;
            return limited(a.limiter, own - b, f - own);
        };
        const double sn = a.reconstruct ? slope(axis) : 0.0, s1 = a.reconstruct ? slope(t1) : 0.0, s2 = dim == 3 && a.reconstruct ? slope(t2) : 0.0;
        FV_UNROLL
        for (int p = 0; p < per; ++p) {
            const double x1 = p & 1 ? 0.25 : -0.25, x2 = p & 2 ? 0.25 : -0.25;
            double at = own + near * sn + x1 * s1, face = own + 2.0 * near * sn + x1 * s1;
            if (dim == 3) {
                const double across = x2 * s2;
                at += across;
                face += across;
            }
            a.values[q * a.stride + jump + p] = static_cast<Real>(at > 0.0 ? at : own);
            a.coarse_side[q * faces + k * per + p] = static_cast<Real>(face > 0.0 ? face : own);
        }
    }
}
inline void item(const SstJumpArgs& a, int i) {
    const int side = a.around[(a.cells.dim == 2 ? 8 : 18) * a.slots + a.first + i];
    if (a.cells.dim == 2) {
        if (side < 2) sst_jump_item<2, 0>(a, i, side);
        else sst_jump_item<2, 1>(a, i, side);
    } else {
        if (side < 2) sst_jump_item<3, 0>(a, i, side);
        else if (side < 4) sst_jump_item<3, 1>(a, i, side);
        else sst_jump_item<3, 2>(a, i, side);
    }
}

// The velocity gradients of a band cell become those of its fit (the first part of CellFluxEngine::sst_cells).
struct SstBandSlopeArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstBandSlope;
    static constexpr bool kInSingle = kSingle;
    WallTable t;
    const double* slope;     // WallFields::slope
    const int* leaf;
    Real* G;
    long long stride;
};
inline void item(const SstBandSlopeArgs& a, int k) {
    const long long n = a.t.bands;
    const int c = a.leaf[a.t.cell[k]];
    FV_UNROLL
    for (int u = 0; u < 3; ++u)
        FV_UNROLL
        for (int b = 0; b < 3; ++b) a.G[(3 * u + b) * a.stride + c] = static_cast<Real>(a.slope[(5 * b + kSlot[u]) * n + k]);
}
// The eddy viscosity of the band cells for the kernels of the wall, which are in double.
struct SstBandEddyArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstBandEddy;
    static constexpr bool kInSingle = kSingle;
    WallTable t;
    const int* leaf;
    const Real* eddy;
    double* to;
};
inline void item(const SstBandEddyArgs& a, int k) { a.to[k] = static_cast<double>(a.eddy[a.leaf[a.t.cell[k]]]); }

inline bool is_wall(BCType t) { return t == BCType::NoSlip || t == BCType::MovingWall; }   // (CellFluxEngine::sst_slides)
inline bool is_inlet(BCType t) { return t == BCType::VelInlet || t == BCType::MassflowInlet || t == BCType::TotalInlet; }

// The model at a cell (SstModel::evaluate, CellFluxEngine::sst_cells): the eddy viscosity and the diffusivities of k and omega, and of a leaf of the level the
// sources of rho k and rho omega, their destruction rates and the cell's bound of the time step (CellFluxEngine::sst_speed).
struct SstCellArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstCell;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const int* list;            // the leaves (null: those of the level)
    const Real *values, *W, *G, *distance;
    Real *eddy, *rate, *speed;  // eddy: three numbers per cell; rate: four per leaf, speed: of item i (null: not asked)
    long long stride;
    VEos gas = VEos(GasLaw{});
    Real two_h[3];
    Real k_cond, turbulent_heat, gm1, reach;   // turbulent_heat: the conductivity of a unit eddy viscosity; reach: as in GradientArgs
    BCType types[6];
    const unsigned char* body;
    SstNumbers law;
};
template <int dim>
inline void sst_cell_item(const SstCellArgs& a, int i) {
    const int c = a.list ? a.list[i] : a.cells.first + i;
    const long long n = a.cells.cells, m = a.stride;
    if (a.body[c] & 1) {
        FV_UNROLL
        for (int q = 0; q < 3; ++q) a.eddy[q * m + c] = Real(0);
        if (a.rate)
            FV_UNROLL
            for (int q = 0; q < 4; ++q) a.rate[q * n + c] = Real(0);
        if (a.speed) a.speed[i] = Real(0);
        return;
    }
    const Real rho = a.W[c], k = a.values[c], w = a.values[m + c];
    const Real k_in = static_cast<Real>(a.law.k_in), w_in = static_cast<Real>(a.law.omega_in);
    Real grad = Real(0);
    FV_UNROLL
    for (int d = 0; d < dim; ++d) {
        Real kn[2] = {}, wn[2] = {};
        FV_UNROLL
        for (int e = 0; e < 2; ++e) {
            const int s = 2 * d + e, code = a.cells.neighbour[s * n + c];
            if (code >= a.cells.ghosts) {   // an inlet holds the free stream on the side, the others give no gradient
                const bool inlet = is_inlet(a.types[s]);
                kn[e] = inlet ? Real(2) * k_in - k : k;
                wn[e] = inlet ? Real(2) * w_in - w : w;
            } else if (code < a.cells.cells && (a.body[code] & 1)) {
                kn[e] = k;
                wn[e] = w;
            } else {
                kn[e] = a.values[code];
                wn[e] = a.values[m + code];
            }
        }
        FV_UNROLL
        for (int e = 0; e < 2; ++e) {   // a wall gives the one-sided difference
            const int s = 2 * d + e;
            if (!is_wall(a.types[s]) || a.cells.neighbour[s * n + c] < a.cells.ghosts) continue;
            kn[e] = Real(2) * k - kn[e ^ 1];
            wn[e] = Real(2) * w - wn[e ^ 1];
        }
        const Real part = (kn[1] - kn[0]) / a.two_h[d] * ((wn[1] - wn[0]) / a.two_h[d]);
        grad = d == 0 ? part : grad + part;
    }
    const auto G = [&](int u, int x) { return a.G[(3 * u + x) * m + c]; };
    const Real z = G(1, 0) - G(0, 1);
    Real vorticity;
    if (dim == 3) {
        const Real x = G(2, 1) - G(1, 2), y = G(0, 2) - G(2, 0);
        vorticity = sqrt(x * x + y * y + z * z);
    } else {
        vorticity = fabs(z);
    }
    // SstModel::evaluate
    const auto number_of = [](double x) { return static_cast<Real>(x); };
    const Real mu = number_of(a.law.mu), beta_star = number_of(a.law.beta_star), a1 = number_of(a.law.a1), sigma = number_of(a.law.sigma_w[1]), d = a.distance[c];
    const Real nu = mu / rho, cross = Real(2) * rho * sigma / w * grad;
    const Real x1 = sqrt(k) / (beta_star * w * d), x2 = Real(500) * nu / (d * d * w);
    const Real x3 = Real(4) * rho * sigma * k / (greatest(cross, number_of(1e-20)) * d * d);
    const Real arg1 = least(greatest(x1, x2), x3), arg2 = greatest(Real(2) * x1, x2);
    const Real f1 = tanh((arg1 * arg1) * (arg1 * arg1));
    const Real f2 = vorticity <= a1 * w ? Real(1) : tanh(arg2 * arg2);
    const auto mix = [&](double inner, double outer) { return f1 * number_of(inner) + (Real(1) - f1) * number_of(outer); };
    const Real mu_t = rho * a1 * k / greatest(a1 * w, vorticity * f2);
    a.eddy[c] = mu_t;
    a.eddy[m + c] = mu + mix(a.law.sigma_k[0], a.law.sigma_k[1]) * mu_t;
    a.eddy[2 * m + c] = mu + mix(a.law.sigma_w[0], a.law.sigma_w[1]) * mu_t;
    if (a.rate) {
        const Real o2 = vorticity * vorticity, sink = beta_star * rho * k * w, beta = mix(a.law.beta[0], a.law.beta[1]), extra = (Real(1) - f1) * cross;
        a.rate[c] = least(mu_t * o2, number_of(a.law.limit) * sink) - sink;
        a.rate[n + c] = mix(a.law.gamma[0], a.law.gamma[1]) * rho * o2 - beta * rho * w * w + extra;
        a.rate[2 * n + c] = beta_star * w;
        a.rate[3 * n + c] = beta * w + greatest(-extra, Real(0)) / (rho * w);
    }
    if (a.speed) {
        const Real u = fabs(a.W[m + c]), v = fabs(a.W[2 * m + c]);
        Real fast = greatest(u, v);
        if (dim == 3) fast = greatest(fast, fabs(a.W[4 * m + c]));
        const Real wide = greatest(number_of(4.0 / 3.0) * ((mu + mu_t) / rho), ((a.k_cond + mu_t * a.turbulent_heat) * a.gm1) / rho) + number_of(1e-12);
        a.speed[i] = fast + a.gas.sound_speed(number(a.W[3 * m + c]), number(rho)).x + a.reach * wide;
    }
}
inline void item(const SstCellArgs& a, int i) {
    if (a.cells.dim == 2) sst_cell_item<2>(a, i);
    else sst_cell_item<3>(a, i);
}

// The flux of k or omega in a cell's place beyond c in direction s for a limited slope: c's own beyond a side and inside the body.
template <int s>
inline Real sst_outer(const CellTable& g, const unsigned char* body, const Real* values, int c) {
    const int b = g.neighbour[static_cast<long long>(s) * g.cells + c];
    return b >= g.ghosts || (b < g.cells && (body[b] & 1)) ? values[c] : values[b];
}
// What the mass flux carries across a face between two cells of a level.
template <int axis>
inline Real sst_carried(const CellTable& g, const unsigned char* body, const Real* values, int left, int right, bool rightward, bool reconstruct, Limiter limiter) {
    const Real a = values[left], b = values[right];
    if (!reconstruct) return rightward ? a : b;
    if (rightward) return a + Real(0.5) * vlimiter(limiter, number(a - sst_outer<2 * axis>(g, body, values, left)), number(b - a)).x;
    return b - Real(0.5) * vlimiter(limiter, number(sst_outer<2 * axis + 1>(g, body, values, right) - b), number(b - a)).x;
}

// The fluxes of rho k and rho omega through the faces of one axis, times their measure (CellFluxEngine::sst_fluxes): carried by the mass flux of FluxArgs,
// which the wall has corrected at the faces of its band. The items are those of FluxArgs.
struct SstFluxArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstFlux;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const Real *values, *coarse_side, *eddy;
    const Real* mass;        // FluxArgs::F of this axis
    Real* to;                // of this axis, at [q stride + owner]
    long long stride;
    Real h, area;
    Limiter limiter;
    bool reconstruct;
    BCType types[2];         // of the sides of this axis
    const unsigned char* body;
    int axis;
    Real k_in, omega_in;
};
template <int axis>
inline void sst_flux_item(const SstFluxArgs& a, int i) {
    const FaceCells f = face_cells<axis, true>(a.cells, i);
    if (f.none) return;
    const long long m = a.stride, all = a.cells.means - a.cells.jumps;
    const Real mass = a.mass[f.owner];
    const auto total = [&](Real carried, Real spread) { return kSingle ? mass * carried - spread * a.area : (mass * carried - spread) * a.area; };
    const bool low = i >= a.cells.count, inlet = f.side && is_inlet(a.types[low ? 0 : 1]);
    const int leaf_l = f.jump < 0 ? a.cells.stands_for[f.left - a.cells.cells] : f.left, leaf_r = f.jump > 0 ? a.cells.stands_for[f.right - a.cells.cells] : f.right;
    Real out[2] = {};
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        const Real* const x = a.values + q * m;
        const Real* const g = a.eddy + (q + 1) * m;
        if (f.side) {
            const int c = low ? f.right : f.left;
            const Real in = x[c], beyond = q == 0 ? a.k_in : a.omega_in;
            const Real slope = inlet ? (low ? in - beyond : beyond - in) / (Real(0.5) * a.h) : Real(0);
            const bool enters = inlet && (low ? mass > Real(0) : mass < Real(0));
            out[q] = total(enters ? beyond : in, g[c] * slope);
            continue;
        }
        const Real spread = Real(0.5) * (g[leaf_l] + g[leaf_r]);
        if (f.jump != 0 && a.reconstruct) {
            const bool fine_left = f.jump > 0;
            const int fine = fine_left ? f.left : f.right, coarse = fine_left ? f.right : f.left;
            const Real own = x[fine], beyond = x[coarse];
            const Real behind = fine_left ? sst_outer<2 * axis>(a.cells, a.body, x, fine) : sst_outer<2 * axis + 1>(a.cells, a.body, x, fine);
            const Real carried = (mass > Real(0)) == fine_left ? own + Real(0.5) * vlimiter(a.limiter, number(own - behind), number(beyond - own)).x
                                                               : a.coarse_side[q * all + (coarse - a.cells.jumps)];
            out[q] = total(carried, spread * (fine_left ? beyond - own : own - beyond) / a.h);
            continue;
        }
        const Real across = f.jump != 0 ? Real(1.5) * a.h : a.h;
        out[q] = total(f.jump != 0 ? (mass > Real(0) ? x[f.left] : x[f.right]) : sst_carried<axis>(a.cells, a.body, x, f.left, f.right, mass > Real(0), a.reconstruct, a.limiter),
                       spread * (x[f.right] - x[f.left]) / across);
    }
    a.to[f.owner] = out[0];
    a.to[m + f.owner] = out[1];
}
inline void item(const SstFluxArgs& a, int i) {
    if (a.axis == 0) sst_flux_item<0>(a, i);
    else if (a.axis == 1) sst_flux_item<1>(a, i);
    else sst_flux_item<2>(a, i);
}

// The same at the faces of the wall's band, on their wetted part (CellFluxEngine::sst_cut_fluxes).
struct SstBandFluxArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstBandFlux;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const int *left, *right, *face;   // the cells of face i; the wall's number of it (WallFaceTable), -1: the wall does not compute it
    const unsigned char* axis;
    const double *wet, *across;       // the wetted fraction, the distance of the centroids
    const Real *values, *eddy, *F;    // F: FluxArgs::F, of axis d from d * 5 * stride on
    const double* made;               // WallFaceArgs::made
    long long made_count;
    Real* to;                         // SstFluxArgs::to, of axis d from d * 2 * stride on
    long long stride;
    double area[3];
    Limiter limiter;
    bool reconstruct;
    const unsigned char* body;
};
template <int axis>
inline void sst_band_flux_item(const SstBandFluxArgs& a, int i) {
    const int left = a.left[i], right = a.right[i];
    const long long m = a.stride;
    const double wet = a.wet[i], area = a.area[axis];
    double mass = kSingle && a.face[i] >= 0 ? a.made[a.face[i]] : static_cast<double>(a.F[5 * axis * m + left]);   // (in single: times the measure)
    if (kSingle) mass /= area;
    const auto fluid = [&](int c) { return c < a.cells.cells && !(a.body[c] & 1); };
    const bool low = left >= a.cells.ghosts, side = low || right >= a.cells.ghosts;
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        const Real* const x = a.values + q * m;
        const Real* const g = a.eddy + (q + 1) * m;
        double flux = 0.0;
        if (side) {
            const int own = low ? right : left;
            const double carried = fluid(own) ? mass * wet * area : 0.0;
            flux = carried * x[own];
        } else if (wet > 0.0 && fluid(left) && fluid(right)) {
            const double carried = sst_carried<axis>(a.cells, a.body, x, left, right, mass > 0.0, a.reconstruct, a.limiter), spread = Real(0.5) * (g[left] + g[right]);
            flux = (mass * carried - spread * static_cast<double>(x[right] - x[left]) / a.across[i]) * wet * area;
        }
        a.to[(2 * axis + q) * m + left] = static_cast<Real>(flux);
    }
}
inline void item(const SstBandFluxArgs& a, int i) {
    if (a.axis[i] == 0) sst_band_flux_item<0>(a, i);
    else if (a.axis[i] == 1) sst_band_flux_item<1>(a, i);
    else sst_band_flux_item<2>(a, i);
}

// Their fluxes through the faces of a level jump over a step of the coarse level (RegisterArgs).
struct SstRegisterArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstRegister;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const int* around;
    long long slots;
    int first;
    const Real* flux;        // SstFluxArgs::to, of axis d from d * 2 * stride on
    double* sum;             // of jump cell jumps + j at [q (means - jumps) + j]
    long long stride;
    double weight;
    bool fresh;
};
inline void item(const SstRegisterArgs& a, int i) {
    const int per = a.cells.dim == 2 ? 2 : 4, j = a.first + i;
    const int side = a.around[(a.cells.dim == 2 ? 8 : 18) * a.slots + j / per], axis = side >> 1;
    const int owner = side & 1 ? a.cells.fine[j] : a.cells.jumps + j;
    const long long all = a.cells.means - a.cells.jumps;
    FV_UNROLL
    for (int q = 0; q < 2; ++q) a.sum[q * all + j] = (a.fresh ? 0.0 : a.sum[q * all + j]) + a.weight * a.flux[(2 * axis + q) * a.stride + owner];
}

// The end of a stage for one leaf (CellFluxEngine::sst_gather, sst_stage): the balance of its fluxes and sources with the destruction implicit, before the flow's own
// update (UpdateArgs, whose arguments these are: the density's balance is made again).
struct SstUpdateArgs : UpdateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstUpdate;
    const Real *flux, *rate; // SstFluxArgs::to of all axes; SstCellArgs::rate
    const double* sum_flux;  // SstRegisterArgs::sum
    double *T, *T0;          // T0: the start of the step
};
// T + dt (balance) of rho k and rho omega: `R` their balances without the sources and that of the density, `rate` the model at the cell.
inline void sst_next(const double* T, double rho, const double* R, const double* rate, double dt, double* next) {
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        const double with_rho = T[q] / rho * R[2];
        next[q] = T[q] + dt * (with_rho + (R[q] - with_rho + rate[q]) / (1.0 + dt * rate[2 + q]));
    }
}
template <int dim>
inline void sst_leaf_next(const SstUpdateArgs& a, int i, double* T, double* next) {
    const long long n = a.cells.cells, m = a.stride, all = a.cells.means - a.cells.jumps;
    FV_UNROLL
    for (int q = 0; q < 2; ++q) T[q] = a.T[q * m + i];
    double R[3] = {}, rate[4] = {};
    if (!(a.leaf_in_body[i] & 1)) {
        const int finer = a.finer[i];
        FV_UNROLL
        for (int q = 0; q < 2; ++q) {
            double sum = 0.0;
            FV_UNROLL
            for (int d = 0; d < dim; ++d) {
                const Real* const f = a.flux + (2 * d + q) * m;
                const auto through = [&](int s, int owner) {
                    if (!(finer >> s & 1)) return static_cast<double>(f[owner]);
                    const int v = a.cells.neighbour[s * n + i] - a.cells.means;
                    const double* const x = a.sum_flux + q * all + static_cast<long long>(a.slot_of[6 * v + s]) * (dim == 2 ? 2 : 4);
                    return dim == 2 ? x[0] + x[1] : x[0] + x[1] + x[2] + x[3];
                };
                sum = sum - (through(2 * d + 1, i) - through(2 * d, a.cells.neighbour[2 * d * n + i]));
            }
            R[q] = sum * a.inv_volume;
        }
        R[2] = density_rate<dim>(a, i);
        FV_UNROLL
        for (int q = 0; q < 4; ++q) rate[q] = static_cast<double>(a.rate[q * n + i]);
    }
    sst_next(T, a.seen[i], R, rate, a.dt, next);
}
template <int dim>
inline void sst_update_item(const SstUpdateArgs& a, int item) {
    const int i = a.cells.first + item;
    double T[2], next[2];
    sst_leaf_next<dim>(a, i, T, next);
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        if (!a.combine) a.T0[q * a.stride + i] = T[q];
        const double start = a.combine ? a.T0[q * a.stride + i] : T[q];
        a.T[q * a.stride + i] = a.a * start + a.b * next[q];
    }
}
inline void item(const SstUpdateArgs& a, int i) {
    if (a.cells.dim == 2) sst_update_item<2>(a, i);
    else sst_update_item<3>(a, i);
}
// T + dt (balance) of the leaves outside the band that the redistribution reads, to the wall's zone (BesideWallArgs).
struct SstBesideArgs : SstUpdateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstBeside;
    const int *list, *leaf;
    double *start, *moved;   // rho k and rho omega of the zone before and after the flux step
    long long zone;
};
inline void item(const SstBesideArgs& a, int k) {
    const int slot = a.list[k];
    double T[2], next[2];
    if (a.cells.dim == 2) sst_leaf_next<2>(a, a.leaf[slot], T, next);
    else sst_leaf_next<3>(a, a.leaf[slot], T, next);
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        a.start[q * a.zone + slot] = T[q];
        a.moved[q * a.zone + slot] = next[q];
    }
}

// The balances of rho k, rho omega and the density of a band cell, on its own fluid volume.
struct SstBandRateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstBandRate;
    static constexpr bool kInSingle = kSingle;
    WallTable t;
    const int *leaf, *neighbour;   // neighbour: CellTable
    const Real* flux;
    const double* density;         // WallFields::rate, of which the first variable is read
    double* to;                    // at [q bands + k]
    long long stride, leaves;
    double volume;
};
inline void item(const SstBandRateArgs& a, int k) {
    const WallTable& t = a.t;
    const int c = a.leaf[t.cell[k]];
    const double inv = 1.0 / ((t.is_cut[k] ? t.fluid_cut[k] : 1.0) * a.volume);
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        double sum = 0.0;
        FV_UNROLL
        for (int d = 0; d < 3; ++d) {
            const Real* const f = a.flux + (2 * d + q) * a.stride;
            sum = sum - (static_cast<double>(f[c]) - static_cast<double>(f[a.neighbour[2 * d * a.leaves + c]]));
        }
        a.to[q * static_cast<long long>(t.bands) + k] = sum * inv;
    }
    a.to[2 * static_cast<long long>(t.bands) + k] = a.density[k];
}
// A band cell after the flux step: the balances averaged over its link group, T + dt (balance) to the zone (WallStepArgs).
struct SstWallStepArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstWallStep;
    static constexpr bool kInSingle = kSingle;
    WallTable t;
    const int* leaf;
    const double *balance, *T, *seen;   // balance: SstBandRateArgs::to; seen: the flow as the stencils see it
    const Real* rate;
    double *start, *moved;   // as in SstBesideArgs
    long long stride, leaves;
    double dt;
};
inline void item(const SstWallStepArgs& a, int k) {
    const WallTable& t = a.t;
    const long long n = t.bands;
    double R[3];
    FV_UNROLL
    for (int q = 0; q < 3; ++q) R[q] = a.balance[q * n + k];
    if (t.group_size > 0 && t.group[k] >= 0) {
        double volume = 0.0;
        FV_UNROLL
        for (int q = 0; q < 3; ++q) R[q] = 0.0;
        for (int e = 0; e < t.group_size; ++e) {
            const int m = t.group[e * n + k];
            if (m < 0) break;
            const double v = t.group_volume[e * n + k];
            FV_UNROLL
            for (int q = 0; q < 3; ++q) R[q] += a.balance[q * n + m] * v;
            volume += v;
        }
        FV_UNROLL
        for (int q = 0; q < 3; ++q) R[q] /= volume;
    }
    const int slot = t.cell[k], c = a.leaf[slot];
    double T[2], next[2], rate[4];
    FV_UNROLL
    for (int q = 0; q < 2; ++q) T[q] = a.T[q * a.stride + c];
    FV_UNROLL
    for (int q = 0; q < 4; ++q) rate[q] = static_cast<double>(a.rate[q * a.leaves + c]);
    sst_next(T, a.seen[c], R, rate, a.dt, next);
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        a.start[q * static_cast<long long>(t.zone) + slot] = T[q];
        a.moved[q * static_cast<long long>(t.zone) + slot] = next[q];
    }
}

// rho k and rho omega of the redistribution (CutWall3::redistribute_change): their change is shared as the flow's, and a neighbourhood that is low gives its cells
// mass with its mean k and omega instead.
struct SstShared {
    const double *start, *moved;     // SstBesideArgs
    double *mean;                    // of a neighbourhood: what it holds of them over its mass
    double *average, *incline;       // of their change: variable q along axis a at 2 a + q
    double change(long long zone, int q, int c) const { return moved[q * zone + c] - start[q * zone + c]; }
};
struct SstWallAverageArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstWallAverage;
    static constexpr bool kInSingle = kSingle;
    WallTable t;
    SstShared f;
    const double* density;   // WallFields::moved
};
inline void item(const SstWallAverageArgs& a, int i) {
    const WallTable& t = a.t;
    const long long s = t.smalls, z = t.zone;
    const int own = t.small_cell[i], m = t.members[i];
    double mass = t.share_self[i] * a.density[own], sum[2], change[2];
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        sum[q] = t.share_self[i] * a.f.moved[q * z + own];
        change[q] = t.share_self[i] * a.f.change(z, q, own);
    }
    for (int e = 0; e < m; ++e) {
        const double v = t.share[e * s + i];
        const int c = t.member[e * s + i];
        mass += v * a.density[c];
        FV_UNROLL
        for (int q = 0; q < 2; ++q) {
            sum[q] += v * a.f.moved[q * z + c];
            change[q] += v * a.f.change(z, q, c);
        }
    }
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        a.f.mean[q * s + i] = sum[q] / mass;
        a.f.average[q * s + i] = change[q] / t.total[i];
    }
}
// The limited slopes of the change (WallInclineArgs without the wall and without a bound to keep positive).
struct SstWallInclineArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstWallIncline;
    static constexpr bool kInSingle = kSingle;
    WallTable t;
    SstShared f;
};
inline void item(const SstWallInclineArgs& a, int i) {
    const WallTable& t = a.t;
    const long long s = t.smalls, z = t.zone;
    double g[6] = {};
    if (t.sloped[i]) {
        double Q[2], lo[2], hi[2];
        FV_UNROLL
        for (int q = 0; q < 2; ++q) Q[q] = lo[q] = hi[q] = a.f.average[q * s + i];
        one_double::PairSum<6> sum;
        const int count = t.around[i];
        for (int e = 0; e < count; ++e) {
            const long long at = e * s + i;
            const int from = t.nearby[at];
            double o[6];
            FV_UNROLL
            for (int q = 0; q < 2; ++q) {
                const double u = from >= 0 ? a.f.change(z, q, from) : a.f.average[q * s - 1 - from], dq = u - Q[q];
                FV_UNROLL
                for (int d = 0; d < 3; ++d) o[2 * d + q] = t.nearby_pull[(3 * e + d) * s + i] * dq;
                lo[q] = smaller_of(lo[q], u);
                hi[q] = larger_of(hi[q], u);
            }
            sum.add(o, t.nearby_mark[at] & 1);
        }
        const one_double::Numbers<6> inv = one_double::numbers<6>(t.inv_small, s, i);
        const int m = t.members[i];
        FV_UNROLL
        for (int q = 0; q < 2; ++q) {
            const double r[3] = {sum.sum[q], sum.sum[2 + q], sum.sum[4 + q]};
            double y[3], phi = 1.0;
            one_double::apply_sym(inv.q, r, y);
            for (int e = 0; e <= m; ++e) {
                const one_double::Numbers<3> off = e == 0 ? one_double::numbers<3>(t.self_offset, s, i) : one_double::numbers<3>(t.member_offset + 3ll * (e - 1) * s, s, i);
                double dq = 0.0;
                FV_UNROLL
                for (int d = 0; d < 3; ++d) dq += y[d] * off.q[d];
                if (dq > 0.0) phi = smaller_of(phi, (hi[q] - Q[q]) / dq);
                else if (dq < 0.0) phi = smaller_of(phi, (lo[q] - Q[q]) / dq);
            }
            FV_UNROLL
            for (int d = 0; d < 3; ++d) g[2 * d + q] = y[d] * phi;
        }
    }
    FV_UNROLL
    for (int q = 0; q < 6; ++q) a.f.incline[q * s + i] = g[q];
}
// The end of a stage for a cell of the wall: its redistributed rho k and rho omega (WallGiveArgs and WallWriteArgs in one).
struct SstWallWriteArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstWallWrite;
    static constexpr bool kInSingle = kSingle;
    WallTable t;
    one_double::WallFields f;
    SstShared share;
    const int* leaf;
    const double* T0;
    double* T;
    long long stride;
    double a, b;
};
inline void item(const SstWallWriteArgs& a, int i) {
    const WallTable& t = a.t;
    const long long s = t.smalls, z = t.zone;
    const int from = t.source[i], c = a.leaf[t.write[i]];
    double u[2];
    FV_UNROLL
    for (int q = 0; q < 2; ++q) u[q] = a.share.moved[q * z + from];
    if (t.touched[i]) {
        // a linear value of neighbourhood n at an offset from its centroid: variable q of `vars`
        const auto linear = [&](const double* average, const double* incline, int vars, int q, int n, const one_double::Numbers<3>& off) {
            double v = average[q * s + n];
            FV_UNROLL
            for (int d = 0; d < 3; ++d) v += incline[(vars * d + q) * s + n] * off.q[d];
            return v;
        };
        double change[2];
        FV_UNROLL
        for (int q = 0; q < 2; ++q) {
            change[q] = a.share.change(z, q, from);
            u[q] = t.keep[i] * change[q];
        }
        bool first = t.own[i] >= 0;
        one_double::each_share<true>(t, i, [&](int n, double weight, const one_double::Numbers<3>& off, int) {
            FV_UNROLL
            for (int q = 0; q < 2; ++q) {
                const double given = weight * linear(a.share.average, a.share.incline, 2, q, n, off);
                u[q] = first ? given : u[q] + given;
            }
            first = false;
        });
        FV_UNROLL
        for (int q = 0; q < 2; ++q) u[q] = a.share.start[q * z + from] + u[q];
        one_double::each_share<false>(t, i, [&](int n, double weight, const one_double::Numbers<3>& off, int) {
            if (!a.f.low[n]) return;
            const double rho = linear(a.f.average, a.f.incline, 5, 0, n, off);
            FV_UNROLL
            for (int q = 0; q < 2; ++q)
                u[q] += weight * (rho * a.share.mean[q * s + n] - a.share.moved[q * z + from]) - weight * (linear(a.share.average, a.share.incline, 2, q, n, off) - change[q]);
        });
    }
    FV_UNROLL
    for (int q = 0; q < 2; ++q) a.T[q * a.stride + c] = a.a * a.T0[q * a.stride + c] + a.b * u[q];
}

// k and omega of the leaves the finer levels read follow the density of ExtrapolateArgs, which goes before (CellAdvance::extrapolate_coarser). With `keep` the state
// at the start of the step is stored, of the leaves first + i, before KeepArgs' first use of it.
struct SstExtrapolateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SstExtrapolate;
    static constexpr bool kInSingle = kSingle;
    const int* list;
    const double *U, *P;     // P: KeepArgs
    double *T, *T0;
    long long stride;
    int first;
    bool keep;
};
inline void item(const SstExtrapolateArgs& a, int i) {
    const int c = a.keep ? a.first + i : a.list[i];
    const double ratio = a.keep ? 1.0 : a.U[c] / a.P[c];   // (1 where the state was refused)
    FV_UNROLL
    for (int q = 0; q < 2; ++q) {
        if (a.keep) a.T0[q * a.stride + c] = a.T[q * a.stride + c];
        else a.T[q * a.stride + c] = a.T0[q * a.stride + c] * ratio;
    }
}
