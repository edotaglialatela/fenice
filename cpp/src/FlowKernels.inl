// The time step of a uniform mesh on the graphics card (DeviceFlow.cpp): what each kernel does for one cell or face. A piece of text after
// DeviceLoops.inl, in the namespaces one_double and one_single: in double every kernel gives the bits of the solver's own passes (the tiles
// and the face list of CellFluxEngine), so the expressions and their order are those of CellFluxResidual.cpp. In single the states, the
// differences of the fluxes and the update stay in double, the rest is Real: no bare double constant beside a Real.

// Where the viscous flux and the velocities stand among the variables: momentum along x, y, z, then the energy.
constexpr int kSlot[4] = {1, 2, 4, 3};

// The axis and the dimension are compile-time numbers inside the kernels: an array with a run-time index does not fit the registers of the card.
// The cell outward of c in direction s (2 axis + upper) as the reconstruction reads it. Beside a side without ghost layers the last cell repeats.
template <int s>
inline int outward(const CellTable& g, int c) {
    if (c >= g.cells) return c + g.beside[s];
    const int b = g.neighbour[static_cast<long long>(s) * g.cells + c];
    return b >= g.cells && !g.layered[s] ? c : b;
}

// A face belongs to the cell below it, that of a lower side of the domain to the ghost cell there: item i of an axis is the face of cell i,
// or beyond the cells that of ghost cell i - cells of the lower side.
struct FaceCells {
    int owner, left, right;
    bool side;         // on a side of the domain
    bool layered;      // of it: with ghost layers
};
template <int axis>
inline FaceCells face_cells(const CellTable& g, int i) {
    FaceCells f;
    f.side = i >= g.cells;
    f.owner = f.side ? g.first_ghost[2 * axis] + (i - g.cells) : i;
    f.left = f.owner;
    f.right = f.side ? g.side_cell[f.owner - g.cells] : g.neighbour[static_cast<long long>(2 * axis + 1) * g.cells + i];
    f.layered = f.side && g.layered[2 * axis];
    if (f.right >= g.cells) {
        f.side = true;
        f.layered = g.layered[2 * axis + 1];
    }
    return f;
}

// The viscous flux of a face normal to axis d, times its measure: momentum along x, y, z and energy.
struct Viscosity {
    Real mu, k_cond;
};
template <int dim, int d>
inline void viscous_flux(const Real* vL, const Real* vR, Real TL, Real TR, const Real Gc[3][3], Real h, Real area, const Viscosity& law, Real* out) {
    const Real mu = law.mu, k_cond = law.k_cond, half = Real(0.5);
    Real Gn[3] = {}, vf[3] = {}, tau[3] = {};
    FV_UNROLL
    for (int a = 0; a < dim; ++a) {
        Gn[a] = (vR[a] - vL[a]) / h;
        vf[a] = half * (vL[a] + vR[a]);
    }
    const Real dT = (TR - TL) / h;
    FV_UNROLL
    for (int a = 0; a < dim; ++a) {
        if (a == d) {
            Real others = Real(0);
            FV_UNROLL
            for (int o = 0; o < dim; ++o)
                if (o != d) others += Gc[o][o];
            tau[a] = mu * (static_cast<Real>(kMuDiag) * Gn[d] - static_cast<Real>(kMuOff) * others);
        } else {
            tau[a] = mu * (Gn[a] + Gc[d][a]);
        }
    }
    const Real q_d = -k_cond * dT;
    Real work = vf[0] * tau[0] + vf[1] * tau[1];
    if (dim == 3) work = work + vf[2] * tau[2];
    FV_UNROLL
    for (int a = 0; a < 3; ++a) out[a] = tau[a] * area;
    out[3] = (work - q_d) * area;
}

// The fluxes of the faces of one axis, with their wave speeds. In double the convective flux and, times the measure of the face, the viscous one
// are kept apart, for the bits of the CPU; in single F is their difference times the measure: half the numbers to write and to read again.
struct FluxArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Flux;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const double* U;      // read without a reconstruction
    const Real* W;
    Real *F, *smax;       // of this axis (smax null: not asked)
    long long stride;
    VEos gas = VEos(GasLaw{});
    double blend, weno_eps;
    Limiter limiter;
    FaceStates states;
    int axis;
    bool lowmach;
    const char* plain;    // cells whose faces take the flux without the low-Mach correction (null: none)
    // viscous terms (G null: none)
    const Real* G;
    Real* Fv;             // of this axis, momentum along x, y, z and energy (double only)
    Viscosity law;
    Real h, area;
};
template <int dim, int axis>
inline void flux_item(const FluxArgs& a, int i) {
    const VEos E = a.gas;
    const FaceCells f = face_cells<axis>(a.cells, i);
    constexpr int lo = 2 * axis, hi = lo + 1;
    Face4 face;
    const Vec5 c1 = read5(a.W, a.stride, f.left), c2 = read5(a.W, a.stride, f.right);
    Vec5 wl = c1, wr = c2;
    if (a.states == FaceStates::Cells) {
        if (kSingle) {
            entry_prim(E, c1, c2, face);
        } else {
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                face.UL.q[q] = set1(a.U[q * a.stride + f.left]);
                face.UR.q[q] = set1(a.U[q * a.stride + f.right]);
            }
            entry_cons4(E, face);
        }
    } else {
        if (!f.side || f.layered) {
            const int i0 = outward<lo>(a.cells, f.left), i3 = outward<hi>(a.cells, f.right);
            const Vec5 c0 = read5(a.W, a.stride, i0), c3 = read5(a.W, a.stride, i3);
            if (a.states == FaceStates::Muscl) {
                const V half = set1(0.5);
                FV_UNROLL
                for (int q = 0; q < 5; ++q) {
                    const V b = sub(c2.q[q], c1.q[q]);
                    wl.q[q] = add(c1.q[q], mul(half, vlimiter(a.limiter, sub(c1.q[q], c0.q[q]), b)));
                    wr.q[q] = sub(c2.q[q], mul(half, vlimiter(a.limiter, sub(c3.q[q], c2.q[q]), b)));
                }
            } else {
                const Vec5 d0 = read5(a.W, a.stride, outward<lo>(a.cells, i0)), d3 = read5(a.W, a.stride, outward<hi>(a.cells, i3));
                const V eps = set1(a.weno_eps);
                FV_UNROLL
                for (int q = 0; q < 5; ++q) {
                    wl.q[q] = weno5z_v(d0.q[q], c0.q[q], c1.q[q], c2.q[q], c3.q[q], eps);
                    wr.q[q] = weno5z_v(d3.q[q], c3.q[q], c2.q[q], c1.q[q], c0.q[q], eps);
                }
                keep_positive_v(E, wl, c1.q);
                keep_positive_v(E, wr, c2.q);
            }
        }
        entry_prim(E, wl, wr, face);
    }
    bool lowmach = a.lowmach;
    if (a.plain && ((f.left < a.cells.cells && a.plain[f.left]) || (f.right < a.cells.cells && a.plain[f.right]))) lowmach = false;
    Vec5 flux;
    const V speed = solve(E, face, lowmach, a.blend, axis, flux);
    // (all read before the first store, all computed before it: a store in between makes the compiler read again)
    const bool viscous = a.G && !f.side;   // (the faces on a side: SideFluxArgs)
    Real out[4] = {};
    if (viscous) {
        const auto mean = [&](int u, int x) {
            const Real* const g = a.G + (3 * u + x) * a.stride;
            return Real(0.5) * (g[f.left] + g[f.right]);
        };
        Real vL[3] = {}, vR[3] = {}, Gc[3][3] = {};
        FV_UNROLL
        for (int u = 0; u < dim; ++u) {
            vL[u] = c1.q[kSlot[u]].x;
            vR[u] = c2.q[kSlot[u]].x;
            if (u == axis) continue;
            Gc[u][u] = mean(u, u);
            Gc[axis][u] = mean(axis, u);
        }
        viscous_flux<dim, axis>(vL, vR, c1.q[3].x / c1.q[0].x, c2.q[3].x / c2.q[0].x, Gc, a.h, a.area, a.law, out);
    }
    Real total[5];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) total[q] = kSingle ? flux.q[q].x * a.area : flux.q[q].x;
    if (kSingle)
        FV_UNROLL
        for (int k = 0; k < 4; ++k) total[kSlot[k]] -= out[k];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.F[q * a.stride + f.owner] = total[q];
    if (a.smax) a.smax[f.owner] = speed.x;
    if (!kSingle && viscous)
        FV_UNROLL
        for (int k = 0; k < 4; ++k) a.Fv[k * a.stride + f.owner] = out[k];
}

inline void item(const FluxArgs& a, int i) {
    if (a.cells.dim == 2) {
        if (a.axis == 0) flux_item<2, 0>(a, i);
        else flux_item<2, 1>(a, i);
    } else {
        if (a.axis == 0) flux_item<3, 0>(a, i);
        else if (a.axis == 1) flux_item<3, 1>(a, i);
        else flux_item<3, 2>(a, i);
    }
}

// The velocity gradients of a cell (d u_a / d x_b at [(3 a + b) stride + i]), from central differences of the conservative state, and its bound of
// the time step with viscous terms (viscous_cell_speed, viscous_cell_speed_3d).
struct GradientArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Gradient;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const double *U, *Ughost;   // Ughost: the viscous ghost states, of ghost cell g at [q ghosts + g - cells]
    long long ghosts;
    const Real* W;
    Real *G, *speed;
    long long stride;
    VEos gas = VEos(GasLaw{});
    Real two_h[3];
    Real mu, heat, reach;       // heat: k_cond (gamma - 1); reach: 2 L sum(1/h^2)
};
template <int dim>
inline void gradient_item(const GradientArgs& a, int i) {
    const Real rho = a.W[i], p = a.W[3 * a.stride + i];
    Real vel[3] = {}, grad[3][3] = {};
    FV_UNROLL
    for (int d = 0; d < dim; ++d) vel[d] = a.W[kSlot[d] * a.stride + i];
    FV_UNROLL
    for (int b = 0; b < dim; ++b) {
        const int lo = a.cells.neighbour[static_cast<long long>(2 * b) * a.cells.cells + i], hi = a.cells.neighbour[static_cast<long long>(2 * b + 1) * a.cells.cells + i];
        const auto difference = [&](int q) {
            const double u0 = lo < a.cells.cells ? a.U[q * a.stride + lo] : a.Ughost[q * a.ghosts + (lo - a.cells.cells)];
            const double u1 = hi < a.cells.cells ? a.U[q * a.stride + hi] : a.Ughost[q * a.ghosts + (hi - a.cells.cells)];
            return static_cast<Real>(u1 - u0) / a.two_h[b];
        };
        const Real drho = difference(0);
        FV_UNROLL
        for (int d = 0; d < dim; ++d) grad[d][b] = (difference(kSlot[d]) - vel[d] * drho) / rho;
    }
    const auto larger = [](Real x, Real y) { return x < y ? y : x; };
    Real v = larger(fabs(vel[0]), fabs(vel[1]));
    if (dim == 3) v = larger(v, fabs(vel[2]));
    const Real nu = larger(static_cast<Real>(4.0 / 3.0) * (a.mu / rho), a.heat / rho) + static_cast<Real>(1e-12);
    a.speed[i] = v + a.gas.sound_speed(number(p), number(rho)).x + a.reach * nu;
    FV_UNROLL
    for (int d = 0; d < dim; ++d)
        FV_UNROLL
        for (int b = 0; b < dim; ++b) a.G[(3 * d + b) * a.stride + i] = grad[d][b];
}
inline void item(const GradientArgs& a, int i) {
    if (a.cells.dim == 2) gradient_item<2>(a, i);
    else gradient_item<3>(a, i);
}

// The largest of `count` numbers, `parts` at a time: item i looks at every parts-th number from i on. Not-a-number is left out, as by the CPU.
struct LargestArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Largest;
    static constexpr bool kInSingle = kSingle;
    const Real* from;
    Real* to;
    long long count;
    int parts;
};
inline void item(const LargestArgs& a, int i) {
    Real m = Real(0);
    for (long long k = i; k < a.count; k += a.parts)
        if (a.from[k] > m) m = a.from[k];
    a.to[i] = m;
}

// Adds x to the sum s + e of two numbers without an error in s: what s loses goes to e.
inline void add_exactly(Real& s, Real& e, Real x) {
    const Real t = s + x, back = t - s;
    e += (s - (t - back)) + (x - back);
    s = t;
}

// The end of a stage for one cell: the balance of its fluxes r (CellFluxEngine::leaf_balance), body force and source, then
// out = v + dt r, or a u0 + b (v + dt r) of the later stages (TimeScheme.cpp), and the primitive state of out for the next stage.
struct UpdateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Update;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const Real *F, *Fv;            // of axis d from d * 5 * stride (Fv, in double: d * 4 * stride; null: inviscid) on
    const double *u0, *v, *source; // (source null: none)
    double* out;
    Real* W;
    GasLaw gas;
    long long stride;
    double a, b, dt;
    double area[3], inv_volume, g[3];
    bool combine, body;
};
template <int dim>
inline void update_item(const UpdateArgs& a, int i) {
    const long long n = a.cells.cells;
    double r[5], u[5];
    int low[3];
    FV_UNROLL
    for (int d = 0; d < dim; ++d) low[d] = a.cells.neighbour[2 * d * n + i];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        double s = 0.0;
        Real sum = Real(0), lost = Real(0);
        FV_UNROLL
        for (int d = 0; d < dim; ++d) {
            const Real* const f = a.F + (5 * d + q) * a.stride;
            if (kSingle) {   // (times the measure already) without rounding: what leaves a cell enters the next one
                add_exactly(sum, lost, f[low[d]]);
                add_exactly(sum, lost, -f[i]);
            } else s = s - (f[i] * a.area[d] - f[low[d]] * a.area[d]);
        }
        if (kSingle) s = static_cast<double>(sum) + static_cast<double>(lost);
        r[q] = s * a.inv_volume;
        u[q] = a.v[q * a.stride + i];
    }
    if (!kSingle && a.Fv) {
        FV_UNROLL
        for (int k = 0; k < 4; ++k) {
            double s = 0.0;
            FV_UNROLL
            for (int d = 0; d < dim; ++d) {
                const Real* const f = a.Fv + (4 * d + k) * a.stride;
                s = s + (f[i] - f[low[d]]);
            }
            r[kSlot[k]] += s * a.inv_volume;
        }
    }
    if (a.body) {
        r[1] += u[0] * a.g[0];
        r[2] += u[0] * a.g[1];
        r[3] += u[1] * a.g[0] + u[2] * a.g[1];
        if (a.g[2] != 0.0) {
            r[3] += u[4] * a.g[2];
            r[4] += u[0] * a.g[2];
        }
    }
    if (a.source)
        FV_UNROLL
        for (int q = 0; q < 5; ++q) r[q] += a.source[q * n + i];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        const double e = u[q] + a.dt * r[q];
        u[q] = a.combine ? a.a * a.u0[q * a.stride + i] + a.b * e : e;
        a.out[q * a.stride + i] = u[q];
    }
    store_primitives(a.gas, u, a.W, a.stride, i);
}
inline void item(const UpdateArgs& a, int i) {
    if (a.cells.dim == 2) update_item<2>(a, i);
    else update_item<3>(a, i);
}

// The arguments of a precision, for DeviceFlow.
struct FlowKernels {
    using Number = Real;
    using Primitives = PrimitivesArgs;
    using Flux = FluxArgs;
    using Gradient = GradientArgs;
    using Largest = LargestArgs;
    using Update = UpdateArgs;
    using Law = Viscosity;
    using Gas = VEos;
};
