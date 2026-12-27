// What the graphics card does for one item (a cell, a face) of each kernel, and the arguments of the kernel, one plain struct each: the
// card (DeviceKernels.cu) and the CPU (Device.cpp) call the same functions. A piece of text after LaneOps.inl and FluxKernels.inl, in the
// namespaces one_double and one_single of DeviceKernels.hpp: Real is the type the fluxes are computed in, states and balances are double.
// Arrays are stored per variable: variable q of item i at [q * stride + i]. Indices into them are long long (long has 32 bits on Windows).

constexpr bool kSingle = sizeof(Real) != sizeof(double);   // (each argument struct repeats it for the caller: kInSingle)

inline Vec5 read5(const Real* a, long long stride, int i) {
    Vec5 r;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) r.q[q] = number(a[q * stride + i]);
    return r;
}

// Primitive states of the cells, made in double and stored as Real (EOS::cons_to_prim).
struct PrimitivesArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Primitives;
    static constexpr bool kInSingle = kSingle;
    const double* U;
    Real* W;
    long long stride;
    GasLaw gas;
    double shift = 0.0;   // in single the pressures are counted from it (VEos::shift)
};
inline void store_primitives(const GasLaw& gas, double shift, const double* u, Real* W, long long stride, int i) {
    if (kSingle) {   // the same with few operations in double (a card for graphics has few units for them): the difference of the energies alone
        const double rho = u[0] < kEosEps ? kEosEps : u[0];
        const Real inv = Real(1) / static_cast<Real>(rho);
        const double guess = static_cast<double>(inv), exact = guess * (2.0 - rho * guess);   // 1 / rho to about 1e-14
        double p = (gas.gamma - 1.0) * (u[3] - 0.5 * exact * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]));
        if (!gas.ideal) p -= gas.gamma * gas.p_inf;
        W[i] = static_cast<Real>(rho);
        W[stride + i] = static_cast<Real>(u[1]) * inv;
        W[2 * stride + i] = static_cast<Real>(u[2]) * inv;
        W[3 * stride + i] = static_cast<Real>((p < kEosEps ? kEosEps : p) - shift);
        W[4 * stride + i] = static_cast<Real>(u[4]) * inv;
        return;
    }
    const one_double::VEos E(gas);
    one_double::Vec5 U;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) U.q[q] = one_double::number(u[q]);
    const one_double::Vec5 w = E.cons_to_prim(U);
    FV_UNROLL
    for (int q = 0; q < 5; ++q) W[q * stride + i] = static_cast<Real>(w.q[q].x);
}
inline void item(const PrimitivesArgs& a, int i) {
    double u[5];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) u[q] = a.U[q * a.stride + i];
    store_primitives(a.gas, a.shift, u, a.W, a.stride, i);
}

// From the reconstructed primitive states to the entry of the HLLC core. In double the way of the CPU, over the conservative states (its
// bits); in single straight from the primitive states: E minus the kinetic energy would lose the pressure of a fast cold flow.
inline void entry_prim(const VEos& E, const Vec5& wl, const Vec5& wr, Face4& f) {
    f.UL = E.prim_to_cons(wl);
    f.UR = E.prim_to_cons(wr);
    if (!kSingle) {
        entry_cons4(E, f);
        return;
    }
    f.WL = wl;
    f.WR = wr;
    f.inv_L = dv(set1(1.0), wl.q[0]);
    f.inv_R = dv(set1(1.0), wr.q[0]);
    f.c_L = E.sound_speed_inv(wl.q[3], f.inv_L);
    f.c_R = E.sound_speed_inv(wr.q[3], f.inv_R);
}

// HLLC (with the low-Mach states if asked) of a face normal to `axis`: the flux and the wave speed.
inline V solve(const VEos& E, Face4& f, bool lowmach, double blend, int axis, Vec5& flux) {
    if (lowmach) lowmach4(E, f);
    AxisMasks ax;
    ax.m1 = mask(axis == 1);
    ax.m2 = mask(axis == 2);
    V s;
    hllc4(E, blend, ax, f, flux, s);
    return s;
}
// The same to F and smax (null: not asked) of face i.
inline void solve(const VEos& E, Face4& f, bool lowmach, double blend, int axis, Real* F, long long stride, Real* smax, int i) {
    Vec5 flux;
    const V s = solve(E, f, lowmach, blend, axis, flux);
    FV_UNROLL
    for (int q = 0; q < 5; ++q) F[q * stride + i] = flux.q[q].x;
    if (smax) smax[i] = s.x;
}

// Fluxes between given conservative states (RiemannSolver::face_flux).
struct RiemannArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Riemann;
    static constexpr bool kInSingle = kSingle;
    const double *UL, *UR;
    const int* axis;
    Real *F, *smax;
    long long stride;
    GasLaw gas;
    double blend;
    bool lowmach;
};
inline void item(const RiemannArgs& a, int i) {
    const VEos E(a.gas);
    Face4 f;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        f.UL.q[q] = set1(a.UL[q * a.stride + i]);
        f.UR.q[q] = set1(a.UR[q * a.stride + i]);
    }
    entry_cons4(E, f);
    solve(E, f, a.lowmach, a.blend, a.axis[i], a.F, a.stride, a.smax, i);
}

// MUSCL and HLLC on faces of one direction, from the primitive states of the four cells round each face: cells[4 i] .. cells[4 i + 3]
// (RiemannSolver::muscl_face_flux_batch).
struct MusclArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Muscl;
    static constexpr bool kInSingle = kSingle;
    const Real* W;
    long long cell_stride;
    const int *cells, *axis;
    Real *F, *smax;
    long long stride;
    GasLaw gas;
    double blend;
    Limiter limiter;
    bool lowmach;
};
inline void item(const MusclArgs& a, int i) {
    const VEos E(a.gas);
    const V half = set1(0.5);
    const long long at = 4ll * i;
    const Vec5 c0 = read5(a.W, a.cell_stride, a.cells[at]), c1 = read5(a.W, a.cell_stride, a.cells[at + 1]), c2 = read5(a.W, a.cell_stride, a.cells[at + 2]),
               c3 = read5(a.W, a.cell_stride, a.cells[at + 3]);
    Vec5 wl, wr;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        const V b = sub(c2.q[q], c1.q[q]);
        wl.q[q] = add(c1.q[q], mul(half, vlimiter(a.limiter, sub(c1.q[q], c0.q[q]), b)));
        wr.q[q] = sub(c2.q[q], mul(half, vlimiter(a.limiter, sub(c3.q[q], c2.q[q]), b)));
    }
    Face4 f;
    entry_prim(E, wl, wr, f);
    solve(E, f, a.lowmach, a.blend, a.axis[i], a.F, a.stride, a.smax, i);
}
