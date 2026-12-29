// The time step of a Cartesian mesh on the graphics card (DeviceFlow.cpp): what each kernel does for one cell or face. A piece of text after
// DeviceLoops.inl, in the namespaces one_double and one_single: in double every kernel gives the bits of the solver's own passes (the tiles
// and the face list of CellFluxEngine), so the expressions and their order are those of CellFluxResidual.cpp. In single the states, the
// differences of the fluxes and the update stay in double, the rest is Real: no bare double constant beside a Real.

// Where the viscous flux and the velocities stand among the variables: momentum along x, y, z, then the energy.
constexpr int kSlot[4] = {1, 2, 4, 3};

// The axis and the dimension are compile-time numbers inside the kernels: an array with a run-time index does not fit the registers of the card.
// The cell outward of c, a leaf or a ghost cell, in direction s as the reconstruction reads it. Beside a side without ghost layers the last
// cell repeats.
template <int s>
inline int outward(const CellTable& g, int c) {
    if (c >= g.ghosts) return c + g.beside[s];
    const int b = g.neighbour[static_cast<long long>(s) * g.cells + c];
    return b >= g.ghosts && !g.layered[s] ? c : b;
}

// A face belongs to the cell below it: a leaf, or across the lower side of a leaf the ghost cell or the jump cell there. The items of an axis are
// the leaves of the level, the ghost cells beyond its lower side, the jump cells across the lower side of the level's leaves.
struct FaceCells {
    int owner, left, right;
    bool side;         // on a side of the domain
    bool layered;      // of it: with ghost layers
    bool none;         // no face of this level: finer leaves lie above
    int jump;          // the jump cell of a face to a coarser leaf: -1 the left one, 1 the right one, 0 none
};
template <int axis, bool refined>
inline FaceCells face_cells(const CellTable& g, int i) {
    constexpr int lo = 2 * axis, hi = lo + 1;
    FaceCells f;
    f.side = f.layered = f.none = false;
    f.jump = 0;
    if (i < g.count) {
        f.owner = g.first + i;
        f.right = g.neighbour[static_cast<long long>(hi) * g.cells + f.owner];
        if (f.right >= g.ghosts) {
            f.side = true;
            f.layered = g.layered[hi];
        } else if (refined && f.right >= g.cells) {
            f.none = f.right >= g.means;
            f.jump = 1;
        }
    } else if (!refined || i < g.count + g.beside[lo]) {
        f.owner = g.first_ghost[lo] + (i - g.count);
        f.right = g.stands_for[f.owner - g.cells];
        f.side = true;
        f.layered = g.layered[lo];
    } else {
        f.owner = g.low_jump[axis] + (i - g.count - g.beside[lo]);
        f.right = g.fine[f.owner - g.jumps];
        f.jump = -1;
    }
    f.left = f.owner;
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
    const Real* coarse_side;   // the state of the coarse side at the face of jump cell jumps + j at [q (means - jumps) + j]
    Real* F;              // of this axis
    Real* smax;           // the wave speed of item i
    long long stride;
    VEos gas = VEos(GasLaw{});
    double blend, weno_eps;
    Limiter limiter;
    FaceStates states;
    int axis;
    bool lowmach;
    const char* plain;    // cells whose faces take the flux without the low-Mach correction (null: none)
    bool closed[2];       // the lower and the upper side of this axis (closed_side)
    // viscous terms (G null: none)
    const Real* G;
    Real* Fv;             // of this axis, momentum along x, y, z and energy (double only)
    Viscosity law;
    const Real* eddy;     // with the SST model (TurbulentFluxArgs): SstCellArgs::eddy, and the conductivity of a unit eddy viscosity
    Real turbulent_heat;
    bool slides[2];       // with the SST model: the flow slides along the lower and the upper side of this axis, which have the wall law
    Real h, area, jump_h; // jump_h: the distance of the velocities on the two sides of a face to a coarser leaf
    const unsigned char* body;   // as in ForceArgs (WalledFluxArgs, WalledRefinedFluxArgs)
};
template <int dim, int axis, bool refined, bool walled, bool turbulent>
inline void flux_item(const FluxArgs& a, int i) {
    const VEos E = a.gas;
    const FaceCells f = face_cells<axis, refined>(a.cells, i);
    if (refined && f.none) {
        a.smax[i] = Real(0);
        return;
    }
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
            // (behind a jump cell there is nothing to read: its side of the face is made already)
            const int i0 = refined && f.jump < 0 ? f.left : outward<lo>(a.cells, f.left), i3 = refined && f.jump > 0 ? f.right : outward<hi>(a.cells, f.right);
            Vec5 c0 = read5(a.W, a.stride, i0), c3 = read5(a.W, a.stride, i3);
            // beside a side with the wall law the velocities along it go on linearly from the first leaf and the one behind it (`slide` in CellFluxEngine::fluxes)
            const auto slide = [&](Vec5& ghost, const Vec5& first, const Vec5& behind, double layers) {
                FV_UNROLL
                for (int u = 0; u < dim; ++u)
                    if (u != axis) ghost.q[kSlot[u]] = sub(first.q[kSlot[u]], mul(set1(layers), sub(behind.q[kSlot[u]], first.q[kSlot[u]])));
            };
            const bool slides_lo = turbulent && !f.side && a.slides[0], slides_hi = turbulent && !f.side && a.slides[1];
            if (slides_lo && i0 >= a.cells.ghosts) slide(c0, c1, c2, 1.0);
            if (slides_hi && i3 >= a.cells.ghosts) slide(c3, c2, c1, 1.0);
            if (a.states == FaceStates::Muscl) {
                const V half = set1(0.5);
                FV_UNROLL
                for (int q = 0; q < 5; ++q) {
                    const V b = sub(c2.q[q], c1.q[q]);
                    wl.q[q] = add(c1.q[q], mul(half, vlimiter(a.limiter, sub(c1.q[q], c0.q[q]), b)));
                    wr.q[q] = sub(c2.q[q], mul(half, vlimiter(a.limiter, sub(c3.q[q], c2.q[q]), b)));
                }
            } else {
                const V eps = set1(a.weno_eps);
                const auto whole = [&](const Vec5& c) { return add(c.q[3], E.shift); };   // (in single: the regularisation is a part of the whole pressure)
                // the six cells: leaves of the level and ghost cells, as far as they are known to have a cell behind them
                const auto plain_cell = [&](int c) {
                    if (walled && c < a.cells.cells && (a.body[c] & 1)) return false;
                    return !refined || c >= a.cells.ghosts || (c >= a.cells.first && c < a.cells.first + a.cells.count);
                };
                bool six = !(refined && f.jump != 0) && plain_cell(i0) && plain_cell(i3);
                if (walled) six = six && plain_cell(f.left) && plain_cell(f.right);
                const int j0 = six ? outward<lo>(a.cells, i0) : i0, j3 = six ? outward<hi>(a.cells, i3) : i3;
                six = six && plain_cell(j0) && plain_cell(j3);
                if (six) {
                    Vec5 d0 = read5(a.W, a.stride, j0), d3 = read5(a.W, a.stride, j3);
                    if (slides_lo && j0 >= a.cells.ghosts) i0 >= a.cells.ghosts ? slide(d0, c1, c2, 2.0) : slide(d0, c0, c1, 1.0);
                    if (slides_hi && j3 >= a.cells.ghosts) i3 >= a.cells.ghosts ? slide(d3, c2, c1, 2.0) : slide(d3, c3, c2, 1.0);
                    FV_UNROLL
                    for (int q = 0; q < 5; ++q) {
                        if (kSingle && q == 3) {
                            wl.q[3] = weno5z_of(d0.q[3], c0.q[3], c1.q[3], c2.q[3], c3.q[3], weno5z_eps(whole(d0), whole(c0), whole(c1), whole(c2), whole(c3), eps));
                            wr.q[3] = weno5z_of(d3.q[3], c3.q[3], c2.q[3], c1.q[3], c0.q[3], weno5z_eps(whole(d3), whole(c3), whole(c2), whole(c1), whole(c0), eps));
                            continue;
                        }
                        wl.q[q] = weno5z_v(d0.q[q], c0.q[q], c1.q[q], c2.q[q], c3.q[q], eps);
                        wr.q[q] = weno5z_v(d3.q[q], c3.q[q], c2.q[q], c1.q[q], c0.q[q], eps);
                    }
                } else {
                    FV_UNROLL
                    for (int q = 0; q < 5; ++q) {
                        if (kSingle && q == 3) {
                            wl.q[3] = weno3z_of(c0.q[3], c1.q[3], c2.q[3], weno3z_eps(whole(c0), whole(c1), whole(c2), eps));
                            wr.q[3] = weno3z_of(c3.q[3], c2.q[3], c1.q[3], weno3z_eps(whole(c3), whole(c2), whole(c1), eps));
                            continue;
                        }
                        wl.q[q] = weno3z_v(c0.q[q], c1.q[q], c2.q[q], eps);
                        wr.q[q] = weno3z_v(c3.q[q], c2.q[q], c1.q[q], eps);
                    }
                }
                if (!refined || f.jump == 0) {
                    keep_positive_v(E, wl, c1.q);
                    keep_positive_v(E, wr, c2.q);
                }
            }
            if (refined && f.jump != 0) {
                const long long all = a.cells.means - a.cells.jumps;
                const Vec5 coarse = read5(a.coarse_side, all, (f.jump < 0 ? f.left : f.right) - a.cells.jumps);
                (f.jump < 0 ? wl : wr) = coarse;
            }
        }
        entry_prim(E, wl, wr, face);
    }
    // the leaves of the two sides: of a jump cell its coarse leaf
    const int leaf_l = refined && f.jump < 0 ? a.cells.stands_for[f.left - a.cells.cells] : f.left, leaf_r = refined && f.jump > 0 ? a.cells.stands_for[f.right - a.cells.cells] : f.right;
    bool lowmach = a.lowmach;
    if (a.plain && ((leaf_l < a.cells.cells && a.plain[leaf_l]) || (leaf_r < a.cells.cells && a.plain[leaf_r]))) lowmach = false;
    Vec5 flux;
    const V speed = solve(E, face, lowmach, a.blend, axis, flux);
    // (all read before the first store, all computed before it: a store in between makes the compiler read again)
    const bool viscous = a.G && !f.side;   // (the faces on a side: SideFluxArgs)
    Real out[4] = {};
    if (viscous) {
        const auto mean = [&](int u, int x) {
            const Real* const g = a.G + (3 * u + x) * a.stride;
            return Real(0.5) * (g[leaf_l] + g[leaf_r]);
        };
        // (in double a jump cell's velocities come from its conservative state, as on the CPU: its primitive one may differ by a rounding)
        const auto velocities = [&](int c, const Vec5& w) {
            if (kSingle) return w;
            Vec5 u;
            FV_UNROLL
            for (int q = 0; q < 5; ++q) u.q[q] = set1(a.U[q * a.stride + c]);
            return E.cons_to_prim(u);
        };
        const Vec5 w1 = refined && f.jump < 0 ? velocities(f.left, c1) : c1, w2 = refined && f.jump > 0 ? velocities(f.right, c2) : c2;
        Real vL[3] = {}, vR[3] = {}, Gc[3][3] = {};
        FV_UNROLL
        for (int u = 0; u < dim; ++u) {
            vL[u] = w1.q[kSlot[u]].x;
            vR[u] = w2.q[kSlot[u]].x;
            if (u == axis) continue;
            Gc[u][u] = mean(u, u);
            Gc[axis][u] = mean(axis, u);
        }
        const auto temperature = [&](const Vec5& c) { return (kSingle ? c.q[3].x + E.shift.x : c.q[3].x) / c.q[0].x; };
        Viscosity law = a.law;
        if (turbulent) {
            const Real mu_t = Real(0.5) * (a.eddy[leaf_l] + a.eddy[leaf_r]);
            law.mu += mu_t;
            law.k_cond += mu_t * a.turbulent_heat;
        }
        viscous_flux<dim, axis>(vL, vR, temperature(w1), temperature(w2), Gc, refined && f.jump != 0 ? a.jump_h : a.h, a.area, law, out);
    }
    Real total[5];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) total[q] = kSingle ? flux.q[q].x * a.area : flux.q[q].x;
    if (kSingle)
        FV_UNROLL
        for (int k = 0; k < 4; ++k) total[kSlot[k]] -= out[k];
    // (the flux of two mirrored states is a difference of equal numbers: in single its rounding would let mass and energy through a wall)
    if (kSingle && f.side && a.closed[i < a.cells.count ? 1 : 0]) total[0] = total[3] = Real(0);
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.F[q * a.stride + f.owner] = total[q];
    // (a face with nothing but the inside of the body, or a side of the domain, on both sides has no say in the time step)
    const auto inside = [&](int c) { return c >= a.cells.cells || (a.body[c] & 2); };
    a.smax[i] = walled && inside(leaf_l) && inside(leaf_r) ? Real(0) : speed.x;
    if (!kSingle && viscous)
        FV_UNROLL
        for (int k = 0; k < 4; ++k) a.Fv[k * a.stride + f.owner] = out[k];
}

template <bool refined, bool walled, bool turbulent = false>
inline void flux_item(const FluxArgs& a, int i) {
    if (a.cells.dim == 2) {
        if (a.axis == 0) flux_item<2, 0, refined, walled, turbulent>(a, i);
        else flux_item<2, 1, refined, walled, turbulent>(a, i);
    } else {
        if (a.axis == 0) flux_item<3, 0, refined, walled, turbulent>(a, i);
        else if (a.axis == 1) flux_item<3, 1, refined, walled, turbulent>(a, i);
        else flux_item<3, 2, refined, walled, turbulent>(a, i);
    }
}
inline void item(const FluxArgs& a, int i) { flux_item<false, false>(a, i); }
// The same on a refined mesh, a kernel of its own: in one with both the uniform mesh pays for the registers of this one. With a body two more.
struct RefinedFluxArgs : FluxArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::RefinedFlux;
};
inline void item(const RefinedFluxArgs& a, int i) { flux_item<true, false>(a, i); }
struct WalledFluxArgs : FluxArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WalledFlux;
};
inline void item(const WalledFluxArgs& a, int i) { flux_item<false, true>(a, i); }
struct WalledRefinedFluxArgs : FluxArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WalledRefinedFlux;
};
inline void item(const WalledRefinedFluxArgs& a, int i) { flux_item<true, true>(a, i); }
// Any mesh, with the eddy viscosity of the SST model (body: all zero without one).
struct TurbulentFluxArgs : FluxArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::TurbulentFlux;
};
inline void item(const TurbulentFluxArgs& a, int i) { flux_item<true, true, true>(a, i); }

// The rules of the sides on the card: a state with [q] and the gas, always in double.
struct CellState {
    double q[5];
    double& operator[](int k) { return q[k]; }
    double operator[](int k) const { return q[k]; }
};
struct SideGas {
    one_double::VEos law = one_double::VEos(GasLaw{});
    CellState cons_to_prim(const CellState& u) const { return of(law.cons_to_prim(to(u))); }
    CellState prim_to_cons(const CellState& w) const { return of(law.prim_to_cons(to(w))); }
    double sound_speed(double p, double rho) const { return law.sound_speed(one_double::number(p), one_double::number(rho)).x; }
    static one_double::Vec5 to(const CellState& s) {
        one_double::Vec5 v;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) v.q[q] = one_double::number(s.q[q]);
        return v;
    }
    static CellState of(const one_double::Vec5& v) {
        CellState s;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) s.q[q] = v.q[q].x;
        return s;
    }
};
inline CellState read_state(const double* U, long long stride, int c) {
    CellState s;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) s.q[q] = U[q * stride + c];
    return s;
}

// The states of listed cells one after the other: the cells whose average a side needs, for the CPU to add up in its order.
struct BesideArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Beside;
    static constexpr bool kInSingle = kSingle;
    const double* U;
    const int* list;
    double* to;
    long long stride;
};
inline void item(const BesideArgs& a, int i) {
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.to[5ll * i + q] = a.U[q * a.stride + a.list[i]];
}

// The means of finer leaves (CellFluxEngine::eval): item i is mean cell means + first + i, of the children at [q count + first + i].
struct MeanArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Mean;
    static constexpr bool kInSingle = kSingle;
    const int* child;
    long long count;       // all mean cells
    int means, first;      // the first mean cell
    double* U;
    Real* W;
    long long stride;
    GasLaw gas;
    double shift;          // as in PrimitivesArgs
    int dim;
};
template <int dim>
inline void mean_item(const MeanArgs& a, int i) {
    const long long v = a.first + i;
    double u[5];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        const double* const U = a.U + q * a.stride;
        const auto of = [&](int k) { return U[a.child[k * a.count + v]]; };
        const double low = (of(0) + of(1)) + (of(2) + of(3));
        u[q] = dim == 2 ? low * 0.25 : (low + ((of(4) + of(5)) + (of(6) + of(7)))) * 0.125;
    }
    const int c = a.means + static_cast<int>(v);
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.U[q * a.stride + c] = u[q];
    store_primitives(a.gas, a.shift, u, a.W, a.stride, c);
}
inline void item(const MeanArgs& a, int i) {
    if (a.dim == 2) mean_item<2>(a, i);
    else mean_item<3>(a, i);
}

// A level jump, all in double: item i is slot first + i, the finer leaves across one side of a coarse leaf. Each sees there the coarse leaf's quadratic
// averaged over a cell of its own size, or where that leaves the range of the cells it reads the coarse leaf's limited slopes
// (CellFluxEngine::eval_interp); without a reconstruction the coarse leaf itself. And the state of the coarse side of each face (the
// coarse-fine faces of CellFluxEngine::fluxes).
struct JumpArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Jump;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const int* around;     // DeviceTables::around
    long long slots;
    int first;
    SideRules rules;
    double u_target[6];
    SideGas gas;
    double shift;          // as in PrimitivesArgs
    double* U;
    Real *W, *coarse_side; // coarse_side: FluxArgs
    long long stride;
    Limiter limiter;
    double weno_eps;
    bool reconstruct, weno;
};
inline double limited(Limiter l, double a, double b) { return one_double::vlimiter(l, one_double::number(a), one_double::number(b)).x; }
template <int dim, int axis>
inline void jump_item(const JumpArgs& a, int i, int side) {
    constexpr int per = dim == 2 ? 2 : 4, t1 = axis == 0 ? 1 : 0, t2 = axis == 2 ? 1 : 2, pairs = dim == 2 ? 1 : 3;
    const long long k = a.first + i, faces = static_cast<long long>(a.cells.means) - a.cells.jumps;
    const int jump = a.cells.jumps + static_cast<int>(k) * per, C = a.cells.stands_for[jump - a.cells.cells];
    const CellState u0 = read_state(a.U, a.stride, C), Wc = a.gas.cons_to_prim(u0);
    const auto write = [&](int p, const CellState& u, const CellState& w) {
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            a.U[q * a.stride + jump + p] = u.q[q];
            a.W[q * a.stride + jump + p] = static_cast<Real>(kSingle && q == 3 ? w.q[q] - a.shift : w.q[q]);
        }
    };
    if (!a.reconstruct) {
        for (int p = 0; p < per; ++p) write(p, u0, Wc);
        return;
    }
    const auto around = [&](int e) { return a.around[e * a.slots + k]; };
    // the quadratic of the coarse leaf, in its widths about its centre (jump_quadratic)
    const double g1 = a.gas.law.gm1.x, gp = a.gas.law.ideal ? 0.0 : a.gas.law.gpinf.x;
    const auto pressure = [&](const CellState& u) { return g1 * (u.q[3] - 0.5 * (u.q[1] * u.q[1] + u.q[2] * u.q[2] + u.q[4] * u.q[4]) / u.q[0]) - gp; };
    const bool whole = around(2 * dim) >= 0;   // (then a side without a cell is a mirror: CellFluxEngine::mirror_side)
    const auto mirrored = [](CellState u, int d) {
        u.q[momentum_slot(d)] = -u.q[momentum_slot(d)];
        return u;
    };
    CellState s1[3] = {}, s2[3] = {}, cr[3] = {}, least = u0, most = u0;
    double p_least = 0.0, p_most = 0.0;
    if (whole) {
        p_least = p_most = pressure(u0);
        const auto take = [&](const CellState& v) {
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                if (v.q[q] < least.q[q]) least.q[q] = v.q[q];
                if (most.q[q] < v.q[q]) most.q[q] = v.q[q];
            }
            const double p = pressure(v);
            if (p < p_least) p_least = p;
            if (p_most < p) p_most = p;
        };
        FV_UNROLL
        for (int d = 0; d < dim; ++d) {
            const CellState ub = around(2 * d) < 0 ? mirrored(u0, d) : read_state(a.U, a.stride, around(2 * d)),
                            uf = around(2 * d + 1) < 0 ? mirrored(u0, d) : read_state(a.U, a.stride, around(2 * d + 1));
            take(ub);
            take(uf);
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                s1[d].q[q] = 0.5 * (uf.q[q] - ub.q[q]);
                s2[d].q[q] = 0.5 * (uf.q[q] - 2.0 * u0.q[q] + ub.q[q]);
            }
        }
        FV_UNROLL
        for (int n = 0; n < pairs; ++n) {
            const int e = 2 * dim + 4 * n, da = n == 2 ? 1 : 0, db = n == 0 ? 1 : 2;
            const auto corner = [&](int up, int vp) {
                CellState v = read_state(a.U, a.stride, around(e + 2 * up + vp));
                if (around(2 * da + up) < 0) v = mirrored(v, da);
                return around(2 * db + vp) < 0 ? mirrored(v, db) : v;
            };
            const CellState d00 = corner(0, 0), d01 = corner(0, 1), d10 = corner(1, 0), d11 = corner(1, 1);
            take(d00);
            take(d01);
            take(d10);
            take(d11);
            FV_UNROLL
            for (int q = 0; q < 5; ++q) cr[n].q[q] = 0.25 * ((d11.q[q] - d10.q[q]) - (d01.q[q] - d00.q[q]));
        }
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            const double w = most.q[q] - least.q[q];
            least.q[q] -= w;
            most.q[q] += w;
        }
        const double w = p_most - p_least;
        p_least -= w;
        p_most += w;
    }
    // its average over a fine cell centred at x (quad_value), and whether that is a state in range (quad_inside)
    const auto value = [&](double n, double x1, double x2) {
        const auto x = [&](int d) { return d == axis ? n : (d == t1 ? x1 : x2); };
        constexpr double sub = 0.5 * 0.5 / 12.0 - 1.0 / 12.0;
        CellState v = u0;
        FV_UNROLL
        for (int d = 0; d < dim; ++d)
            FV_UNROLL
            for (int q = 0; q < 5; ++q) v.q[q] += s1[d].q[q] * x(d) + s2[d].q[q] * (x(d) * x(d) + sub);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            v.q[q] += cr[0].q[q] * x(0) * x(1);
            if (dim == 3) v.q[q] += cr[1].q[q] * x(0) * x(2) + cr[2].q[q] * x(1) * x(2);
        }
        return v;
    };
    const auto inside = [&](const CellState& v) {
        if (!(v.q[0] > 0.0 && g1 * (v.q[3] * v.q[0] - 0.5 * (v.q[1] * v.q[1] + v.q[2] * v.q[2] + v.q[4] * v.q[4])) > gp * v.q[0])) return false;
        const double p = pressure(v);
        if (!(p >= p_least && p <= p_most)) return false;
        bool in = true;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) in = in && v.q[q] >= least.q[q] && v.q[q] <= most.q[q];
        return in;
    };
    // the primitive state across side s of the coarse leaf: beyond a side of the domain its ghost, or without ghost layers its own
    const auto beyond = [&](int s) {
        const int c = around(s);
        if (c >= 0) return a.gas.cons_to_prim(read_state(a.U, a.stride, c));
        if (a.cells.layered[s]) return a.gas.cons_to_prim(side_ghost(a.rules, s, u0, a.u_target[s], a.gas));
        return Wc;
    };
    const bool fine_below = side == 2 * axis + 1;   // the fine leaves see the coarse one across their upper side
    const auto weno3 = [&](double c0, double c1, double c2) {
        return one_double::weno3z_v(one_double::number(c0), one_double::number(c1), one_double::number(c2), one_double::number(a.weno_eps)).x;
    };
    CellState below{}, above{}, slope{}, slope1{}, slope2{};   // of the coarse leaf: its neighbours along the normal and its limited slopes
    bool sloped = false;
    const auto make_slopes = [&] {
        if (sloped) return;
        sloped = true;
        below = beyond(2 * axis);
        above = beyond(2 * axis + 1);
        const CellState l1 = beyond(2 * t1), h1 = beyond(2 * t1 + 1);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            slope.q[q] = limited(a.limiter, Wc.q[q] - below.q[q], above.q[q] - Wc.q[q]);
            slope1.q[q] = limited(a.limiter, Wc.q[q] - l1.q[q], h1.q[q] - Wc.q[q]);
        }
        if (dim == 3) {
            const CellState l2 = beyond(2 * t2), h2 = beyond(2 * t2 + 1);
            FV_UNROLL
            for (int q = 0; q < 5; ++q) slope2.q[q] = limited(a.limiter, Wc.q[q] - l2.q[q], h2.q[q] - Wc.q[q]);
        }
    };
    const double near = fine_below ? -0.25 : 0.25;
    for (int p = 0; p < per; ++p) {
        const double x1 = p & 1 ? 0.25 : -0.25, x2 = dim == 3 ? (p & 2 ? 0.25 : -0.25) : 0.0;
        bool placed = false, second = false;
        CellState u{}, w{}, behind{};
        if (whole) {
            u = value(near, x1, x2);
            placed = inside(u);
            if (placed) {
                w = a.gas.cons_to_prim(u);
                behind = value(-near, x1, x2);
                second = inside(behind);
            }
        }
        const CellState wf = a.gas.cons_to_prim(read_state(a.U, a.stride, a.cells.fine[k * per + p]));   // the fine leaf
        CellState at_face;
        if (second) {
            const CellState wb = a.gas.cons_to_prim(behind);
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                if (a.weno) at_face.q[q] = weno3(wb.q[q], w.q[q], wf.q[q]);
                else if (fine_below) at_face.q[q] = w.q[q] - 0.5 * limited(a.limiter, wb.q[q] - w.q[q], w.q[q] - wf.q[q]);
                else at_face.q[q] = w.q[q] + 0.5 * limited(a.limiter, w.q[q] - wb.q[q], wf.q[q] - w.q[q]);
            }
        } else {
            make_slopes();
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                double s;
                if (fine_below) s = a.weno ? weno3(above.q[q], Wc.q[q], below.q[q]) : Wc.q[q] - 0.5 * limited(a.limiter, above.q[q] - Wc.q[q], Wc.q[q] - below.q[q]);
                else s = a.weno ? weno3(below.q[q], Wc.q[q], above.q[q]) : Wc.q[q] + 0.5 * limited(a.limiter, Wc.q[q] - below.q[q], above.q[q] - Wc.q[q]);
                s += x1 * slope1.q[q];
                if (dim == 3) s += x2 * slope2.q[q];
                at_face.q[q] = s;
            }
        }
        if (!placed) {
            make_slopes();
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                w.q[q] = Wc.q[q] + near * slope.q[q] + x1 * slope1.q[q];
                if (dim == 3) w.q[q] = w.q[q] + x2 * slope2.q[q];
            }
            u = a.gas.prim_to_cons(w);
        }
        write(p, u, w);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) a.coarse_side[q * faces + k * per + p] = static_cast<Real>(kSingle && q == 3 ? at_face.q[q] - a.shift : at_face.q[q]);
    }
}
inline void item(const JumpArgs& a, int i) {
    const int side = a.around[(a.cells.dim == 2 ? 8 : 18) * a.slots + a.first + i];
    if (a.cells.dim == 2) {
        if (side < 2) jump_item<2, 0>(a, i, side);
        else jump_item<2, 1>(a, i, side);
    } else {
        if (side < 2) jump_item<3, 0>(a, i, side);
        else if (side < 4) jump_item<3, 1>(a, i, side);
        else jump_item<3, 2>(a, i, side);
    }
}

// The states of ghost cell ghosts + first + i: the primitive one the reconstruction reads, the conservative one of a run without reconstruction, and
// for the viscous terms that of the gradients (BoundaryManager::ghost_state, nonreflecting_ghost, viscous_ghost, viscous_ghost_3d).
struct GhostArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Ghost;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    SideRules rules;
    SideMotion motion[6];
    double u_target[6];
    double h[3];
    SideGas gas;
    double shift;         // as in PrimitivesArgs
    double *U, *Uvisc;    // Uvisc (null: inviscid): of ghost cell ghosts + g at [q count + g]
    Real* W;
    long long stride, count;   // count: all ghost cells
    int first;
    bool conserved;       // write the ghosts of U
};
template <int dim>
inline void ghost_item(const GhostArgs& a, int item) {
    const int i = a.first + item, g = a.cells.ghosts + i, s = a.cells.ghost_kind[i] & 7, layer = a.cells.ghost_kind[i] >> 3;
    const int c = a.cells.stands_for[g - a.cells.cells];
    const CellState Ui = read_state(a.U, a.stride, c);
    CellState u;
    if (a.rules.types[s] == BCType::NonReflecting) {
        TangentStates<CellState> tg;
        for (int t = 0; t < dim; ++t) {
            if (t == s / 2) continue;
            const int cl = a.cells.neighbour[2ll * t * a.cells.cells + c], ch = a.cells.neighbour[(2ll * t + 1) * a.cells.cells + c];
            const bool low = cl < a.cells.ghosts, high = ch < a.cells.ghosts;
            double span = 2.0;
            if (!low) span -= 1.0;
            if (!high) span -= 1.0;
            if (span <= 0.0) continue;
            tg.use[t] = true;
            tg.Wlo[t] = a.gas.cons_to_prim(low ? read_state(a.U, a.stride, cl) : Ui);
            tg.Whi[t] = a.gas.cons_to_prim(high ? read_state(a.U, a.stride, ch) : Ui);
            tg.span[t] = span;
        }
        u = nonreflecting_side_ghost(a.rules, s, Ui, tg, a.h, a.motion[s], a.gas);
    } else {
        u = side_ghost(a.rules, s, Ui, a.u_target[s], a.gas);
    }
    CellState w = a.gas.cons_to_prim(u);
    if (kSingle) w[3] -= a.shift;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.W[q * a.stride + g] = static_cast<Real>(w.q[q]);
    if (a.conserved)
        FV_UNROLL
        for (int q = 0; q < 5; ++q) a.U[q * a.stride + g] = u.q[q];
    if (!a.Uvisc || layer > 0) return;
    const CellState v = viscous_side_ghost<dim>(a.rules, s, Ui, a.gas);
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.Uvisc[q * a.count + i] = v.q[q];
}
inline void item(const GhostArgs& a, int i) {
    if (a.cells.dim == 2) ghost_item<2>(a, i);
    else ghost_item<3>(a, i);
}

// The viscous flux of the face at ghost cell ghosts + first + i of a first layer, in double (CellFluxEngine::viscous_fluxes, viscous_fluxes_3d): to Fv, in
// single off the flux of FluxArgs, which goes before.
struct SideFluxArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::SideFlux;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    SideRules rules;
    SideGas gas;
    const double* U;
    const Real* G;
    Real *F, *Fv;         // of axis d from d * 5 * stride (Fv: d * 4 * stride) on
    long long stride;
    int first;
    double h[3], area[3], mu, k_cond;
    const Real* eddy;     // as in FluxArgs (null: none)
    double turbulent_heat;
    bool slides[6];       // as in FluxArgs, of every side: the flux of its faces is SstSideFluxArgs'
};
template <int dim, int d>
inline void side_flux_item(const SideFluxArgs& a, int i, int s) {
    const int c = a.cells.stands_for[a.cells.ghosts + i - a.cells.cells], n = a.cells.cells;
    const bool ghost_left = s % 2 == 0;
    const CellState Uc = read_state(a.U, a.stride, c), Wc = a.gas.cons_to_prim(Uc),
                    Wg = a.gas.cons_to_prim(viscous_side_ghost<dim>(a.rules, s, Uc, a.gas));
    double vL[3] = {}, vR[3] = {}, Gc[3][3] = {}, out[4];
    FV_UNROLL
    for (int u = 0; u < dim; ++u) {
        vL[u] = (ghost_left ? Wg : Wc)[kSlot[u]];
        vR[u] = (ghost_left ? Wc : Wg)[kSlot[u]];
    }
    const double Tc = Wc[3] / Wc[0], Tg = Wg[3] / Wg[0];
    FV_UNROLL
    for (int b = 0; b < dim; ++b) {
        if (b == d) continue;
        if (a.rules.params.boundary_order != 2) {   // the gradient of the cell
            Gc[b][b] = static_cast<double>(a.G[(3 * b + b) * a.stride + c]);
            Gc[d][b] = static_cast<double>(a.G[(3 * d + b) * a.stride + c]);
            continue;
        }
        // the difference along b of the face values (ghost and cell average) of the two neighbours; a neighbour beyond a side of b is the ghost
        // of the cell there, and its ghost the corner entry of the padded state (BoundaryManager::fix_frame_corners)
        double fval[2][3] = {};
        FV_UNROLL
        for (int hi = 0; hi < 2; ++hi) {
            const int ts = 2 * b + hi, code = a.cells.neighbour[static_cast<long long>(ts) * n + c];
            CellState in, gh;
            if (code < a.cells.ghosts) {
                in = read_state(a.U, a.stride, code);
                gh = viscous_side_ghost<dim>(a.rules, s, in, a.gas);
            } else {
                in = viscous_side_ghost<dim>(a.rules, ts, Uc, a.gas);
                gh = d < b ? viscous_side_ghost<dim>(a.rules, s, in, a.gas)
                           : viscous_side_ghost<dim>(a.rules, ts, viscous_side_ghost<dim>(a.rules, s, Uc, a.gas), a.gas);
            }
            const CellState wg = a.gas.cons_to_prim(gh), wi = a.gas.cons_to_prim(in);
            FV_UNROLL
            for (int u = 0; u < dim; ++u) fval[hi][u] = 0.5 * (wg[kSlot[u]] + wi[kSlot[u]]);
        }
        FV_UNROLL
        for (int hi = 0; hi < 2; ++hi)   // (the flow slides along that side: the one-sided difference)
            if (a.slides[2 * b + hi] && a.cells.neighbour[static_cast<long long>(2 * b + hi) * n + c] >= a.cells.ghosts)
                FV_UNROLL
                for (int u = 0; u < dim; ++u) fval[hi][u] = 0.5 * (vL[u] + vR[u]) - (fval[hi ^ 1][u] - 0.5 * (vL[u] + vR[u]));
        Gc[b][b] = (fval[1][b] - fval[0][b]) / (2.0 * a.h[b]);
        Gc[d][b] = (fval[1][d] - fval[0][d]) / (2.0 * a.h[b]);
    }
    one_double::Viscosity law;
    law.mu = a.mu;
    law.k_cond = a.k_cond;
    if (a.eddy) {
        const double mu_t = static_cast<double>(a.eddy[c]);
        law.mu += mu_t;
        law.k_cond += mu_t * a.turbulent_heat;
    }
    one_double::viscous_flux<dim, d>(vL, vR, ghost_left ? Tg : Tc, ghost_left ? Tc : Tg, Gc, a.h[d], a.area[d], law, out);
    const int owner = ghost_left ? a.cells.ghosts + i : c;
    FV_UNROLL
    for (int k = 0; k < 4; ++k) {
        if (kSingle) a.F[(5 * d + kSlot[k]) * a.stride + owner] -= static_cast<Real>(out[k]);
        else a.Fv[(4 * d + k) * a.stride + owner] = static_cast<Real>(out[k]);
    }
}
inline void item(const SideFluxArgs& a, int k) {
    const int i = a.first + k, s = a.cells.ghost_kind[i] & 7;
    if (a.cells.ghost_kind[i] >> 3 || a.slides[s]) return;
    if (a.cells.dim == 2) {
        if (s < 2) side_flux_item<2, 0>(a, i, s);
        else side_flux_item<2, 1>(a, i, s);
    } else {
        if (s < 2) side_flux_item<3, 0>(a, i, s);
        else if (s < 4) side_flux_item<3, 1>(a, i, s);
        else side_flux_item<3, 2>(a, i, s);
    }
}

// The velocity gradients of a cell (d u_a / d x_b at [(3 a + b) stride + i]), from central differences of the conservative state, and its bound of
// the time step with viscous terms (viscous_cell_speed, viscous_cell_speed_3d).
struct GradientArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Gradient;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const int* list;            // the leaves (null: those of the level)
    const double *U, *Ughost;   // Ughost: the viscous ghost states (GhostArgs::Uvisc)
    long long ghosts;           // all ghost cells
    const Real* W;
    Real *G, *speed;            // speed: of item i (null: not asked)
    long long stride;
    VEos gas = VEos(GasLaw{});
    Real two_h[3];
    Real mu, heat, reach;       // heat: k_cond (gamma - 1); reach: 2 L sum(1/h^2)
    const unsigned char* body;  // as in ForceArgs (null: no body)
};
template <int dim>
inline void gradient_item(const GradientArgs& a, int k) {
    const int i = a.list ? a.list[k] : a.cells.first + k;
    const Real rho = a.W[i], p = a.W[3 * a.stride + i];
    Real vel[3] = {}, grad[3][3] = {};
    FV_UNROLL
    for (int d = 0; d < dim; ++d) vel[d] = a.W[kSlot[d] * a.stride + i];
    FV_UNROLL
    for (int b = 0; b < dim; ++b) {
        const int lo = a.cells.neighbour[static_cast<long long>(2 * b) * a.cells.cells + i], hi = a.cells.neighbour[static_cast<long long>(2 * b + 1) * a.cells.cells + i];
        const auto difference = [&](int q) {
            const double u0 = lo < a.cells.ghosts ? a.U[q * a.stride + lo] : a.Ughost[q * a.ghosts + (lo - a.cells.ghosts)];
            const double u1 = hi < a.cells.ghosts ? a.U[q * a.stride + hi] : a.Ughost[q * a.ghosts + (hi - a.cells.ghosts)];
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
    if (a.speed) a.speed[k] = a.body && (a.body[i] & 2) ? Real(0) : v + a.gas.sound_speed(number(p), number(rho)).x + a.reach * nu;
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

// The flux through the faces of a level jump over a step of the coarse level, summed in double: what the fine leaves lose the coarse one gets
// (CellFluxEngine::accumulate_registers). Item i is jump cell jumps + first + i.
struct RegisterArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Register;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const int* around;            // DeviceTables::around, for the sides
    long long slots;
    int first;
    const Real *F, *Fv;           // as in UpdateArgs
    double *sum, *sum_visc;       // of jump cell jumps + j at [q (means - jumps) + j]; in single F holds both
    long long stride;
    double weight;
    bool fresh;                   // the first of the sum
};
inline void item(const RegisterArgs& a, int i) {
    const int per = a.cells.dim == 2 ? 2 : 4, j = a.first + i;
    const int side = a.around[(a.cells.dim == 2 ? 8 : 18) * a.slots + j / per], axis = side >> 1;
    const int owner = side & 1 ? a.cells.fine[j] : a.cells.jumps + j;   // (the cell below the face)
    const long long all = a.cells.means - a.cells.jumps;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.sum[q * all + j] = (a.fresh ? 0.0 : a.sum[q * all + j]) + a.weight * a.F[(5 * axis + q) * a.stride + owner];
    if (!kSingle && a.Fv)
        FV_UNROLL
        for (int k = 0; k < 4; ++k) a.sum_visc[k * all + j] = (a.fresh ? 0.0 : a.sum_visc[k * all + j]) + a.weight * a.Fv[(4 * axis + k) * a.stride + owner];
}

// The end of a stage for one leaf: the balance of its fluxes r (CellFluxEngine::leaf_balance), body force and source, then
// U = U + dt r, or a u0 + b (U + dt r) of the later stages (TimeScheme.cpp), and its primitive state for the next stage.
struct UpdateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Update;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    const Real *F, *Fv;            // of axis d from d * 5 * stride (Fv, in double: d * 4 * stride; null: inviscid) on
    const double* U;
    double *to, *u0;               // to: the new state (U: in place); u0: the start of the step (null: the first stage does not keep it)
    const double* source;          // (null: none)
    Real* W;
    GasLaw gas;
    double shift;                  // as in PrimitivesArgs
    long long stride;
    double a, b, dt;
    double area[3], inv_volume, g[3];
    bool combine, body;            // combine: a later stage; else u0 is written
    // sides with finer leaves (RefinedUpdateArgs)
    const unsigned char* finer;    // DeviceTables::finer
    const int* slot_of;            // DeviceTables::slot_of
    const double *sum, *sum_visc;  // RegisterArgs
    double fine_area[3];
    // with a body (WalledUpdateArgs): the mask of ForceArgs and the state the stencils see, which body forces are made of
    const unsigned char* leaf_in_body;
    const double* seen;
};
// The sum over the faces of the finer leaves across side s of leaf i, of component q of `sum` (RegisterArgs).
template <int dim>
inline double from_finer(const UpdateArgs& a, int i, const double* sum, int q, int s, double area) {
    const long long all = a.cells.means - a.cells.jumps;
    const int v = a.cells.neighbour[static_cast<long long>(s) * a.cells.cells + i] - a.cells.means;
    const double* const f = sum + q * all + static_cast<long long>(a.slot_of[6 * v + s]) * (dim == 2 ? 2 : 4);
    const double two = f[0] * area + f[1] * area;
    return dim == 2 ? two : two + (f[2] * area + f[3] * area);
}
// What the fluxes of FluxArgs change of variable q of leaf i; `finer`: its sides with finer leaves, `low`: the cells below it.
template <int dim, bool refined>
inline double flux_rate(const UpdateArgs& a, int i, int q, int finer, const int* low) {
    double s = 0.0;
    Real sum = Real(0), lost = Real(0);
    FV_UNROLL
    for (int d = 0; d < dim; ++d) {
        const Real* const f = a.F + (5 * d + q) * a.stride;
        const bool finer_low = refined && (finer >> (2 * d) & 1), finer_high = refined && (finer >> (2 * d + 1) & 1);
        if (kSingle) {   // (times the measure already) without rounding: what leaves a cell enters the next one
            if (finer_low) s += from_finer<dim>(a, i, a.sum, q, 2 * d, 1.0);
            else add_exactly(sum, lost, f[low[d]]);
            if (finer_high) s -= from_finer<dim>(a, i, a.sum, q, 2 * d + 1, 1.0);
            else add_exactly(sum, lost, -f[i]);
        } else {
            const double upper = finer_high ? from_finer<dim>(a, i, a.sum, q, 2 * d + 1, a.fine_area[d]) : f[i] * a.area[d];
            const double lower = finer_low ? from_finer<dim>(a, i, a.sum, q, 2 * d, a.fine_area[d]) : f[low[d]] * a.area[d];
            s = s - (upper - lower);
        }
    }
    if (kSingle) s = s + (static_cast<double>(sum) + static_cast<double>(lost));
    return s * a.inv_volume;
}
// The rate of change of the density of leaf i.
template <int dim>
inline double density_rate(const UpdateArgs& a, int i) {
    int low[3];
    FV_UNROLL
    for (int d = 0; d < dim; ++d) low[d] = a.cells.neighbour[2ll * d * a.cells.cells + i];
    const double r = flux_rate<dim, true>(a, i, 0, a.finer[i], low);
    return a.source ? r + a.source[i] : r;
}
// The state u of leaf i and its rate of change r.
template <int dim, bool refined>
inline void leaf_rate(const UpdateArgs& a, int i, double* r, double* u) {
    const long long n = a.cells.cells;
    const int finer = refined ? a.finer[i] : 0;
    int low[3];
    FV_UNROLL
    for (int d = 0; d < dim; ++d) low[d] = a.cells.neighbour[2 * d * n + i];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        r[q] = flux_rate<dim, refined>(a, i, q, finer, low);
        u[q] = a.U[q * a.stride + i];
    }
    if (!kSingle && a.Fv) {
        FV_UNROLL
        for (int k = 0; k < 4; ++k) {
            double s = 0.0;
            FV_UNROLL
            for (int d = 0; d < dim; ++d) {
                const Real* const f = a.Fv + (4 * d + k) * a.stride;
                const double upper = refined && (finer >> (2 * d + 1) & 1) ? from_finer<dim>(a, i, a.sum_visc, k, 2 * d + 1, 1.0) : f[i];
                const double lower = refined && (finer >> (2 * d) & 1) ? from_finer<dim>(a, i, a.sum_visc, k, 2 * d, 1.0) : f[low[d]];
                s = s + (upper - lower);
            }
            r[kSlot[k]] += s * a.inv_volume;
        }
    }
    if (a.body) {
        double s[5];
        FV_UNROLL
        for (int q = 0; q < 5; ++q) s[q] = refined && a.seen ? a.seen[q * a.stride + i] : u[q];
        r[1] += s[0] * a.g[0];
        r[2] += s[0] * a.g[1];
        r[3] += s[1] * a.g[0] + s[2] * a.g[1];
        if (a.g[2] != 0.0) {
            r[3] += s[4] * a.g[2];
            r[4] += s[0] * a.g[2];
        }
    }
    if (a.source)
        FV_UNROLL
        for (int q = 0; q < 5; ++q) r[q] += a.source[q * n + i];
}
template <int dim, bool refined, bool walled>
inline void update_item(const UpdateArgs& a, int item) {
    const int i = a.cells.first + item;
    double r[5], u[5];
    leaf_rate<dim, refined>(a, i, r, u);
    if (walled && (a.leaf_in_body[i] & 2))
        FV_UNROLL
        for (int q = 0; q < 5; ++q) r[q] = 0.0;
    double start[5] = {};
    if (a.combine)
        FV_UNROLL
        for (int q = 0; q < 5; ++q) start[q] = a.u0[q * a.stride + i];
    if (a.u0 && !a.combine)
        FV_UNROLL
        for (int q = 0; q < 5; ++q) a.u0[q * a.stride + i] = u[q];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        const double e = u[q] + a.dt * r[q];
        u[q] = a.combine ? a.a * start[q] + a.b * e : e;
        a.to[q * a.stride + i] = u[q];
    }
    if (!walled) store_primitives(a.gas, a.shift, u, a.W, a.stride, i);   // (else ForceArgs makes them)
}
inline void item(const UpdateArgs& a, int i) {
    if (a.cells.dim == 2) update_item<2, false, false>(a, i);
    else update_item<3, false, false>(a, i);
}
// The same where some leaves have finer neighbours.
struct RefinedUpdateArgs : UpdateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::RefinedUpdate;
};
inline void item(const RefinedUpdateArgs& a, int i) {
    if (a.cells.dim == 2) update_item<2, true, false>(a, i);
    else update_item<3, true, false>(a, i);
}
// The same with a body. The cells of its wall get their state from WallWriteArgs after this.
struct WalledUpdateArgs : UpdateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WalledUpdate;
};
inline void item(const WalledUpdateArgs& a, int i) {
    if (a.cells.dim == 2) update_item<2, true, true>(a, i);
    else update_item<3, true, true>(a, i);
}
// The states U + dt r of the leaves outside the band that the redistribution of the wall's small cells reads, to its zone.
struct BesideWallArgs : UpdateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::BesideWall;
    const int *list, *leaf;        // places in the zone, and the leaves of the zone
    double* moved;
    long long zone;
};
inline void item(const BesideWallArgs& a, int k) {
    const int slot = a.list[k];
    double r[5], u[5];
    if (a.cells.dim == 2) leaf_rate<2, true>(a, a.leaf[slot], r, u);
    else leaf_rate<3, true>(a, a.leaf[slot], r, u);
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.moved[q * a.zone + slot] = u[q] + a.dt * r[q];
}

// The time history of a level with a finer one (CellAdvance::advance): item i is leaf first + i. Its state at the start of the step goes to P, and
// before that the rate over the step before, from the state P held (none, rho = 0, of a new leaf), to R.
struct KeepArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Keep;
    static constexpr bool kInSingle = kSingle;
    const double* U;
    double *P, *R;          // R null: no step before; of leaf c at [q rates + c]
    long long stride, rates;
    int first;
    double per_time;        // 1 / the time between the two states
};
inline void item(const KeepArgs& a, int i) {
    const int c = a.first + i;
    const bool held = a.R && a.P[c] > 0.0;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        const double u = a.U[q * a.stride + c];
        if (a.R) a.R[q * a.rates + c] = held ? (u - a.P[q * a.stride + c]) * a.per_time : 0.0;
        a.P[q * a.stride + c] = u;
    }
}
// The state of listed leaves at a time of the finer level's stages (CellAdvance::extrapolate_coarser), or with R null at the start again.
struct ExtrapolateArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Extrapolate;
    static constexpr bool kInSingle = kSingle;
    const int* list;
    const double *P, *R;
    double* U;
    Real* W;
    long long stride, rates;
    double time;            // since the start
    GasLaw gas;
    double shift;           // as in PrimitivesArgs
};
inline void item(const ExtrapolateArgs& a, int i) {
    const int c = a.list[i];
    double s[5], u[5];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) u[q] = s[q] = a.P[q * a.stride + c];
    if (a.R) {
        FV_UNROLL
        for (int q = 0; q < 5; ++q) u[q] = s[q] + a.time * a.R[q * a.rates + c];
        const double ke = 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / (u[0] > 0.0 ? u[0] : 1.0);
        if (!(u[0] > 0.0 && u[3] - ke > 0.0))
            FV_UNROLL
            for (int q = 0; q < 5; ++q) u[q] = s[q];
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.U[q * a.stride + c] = u[q];
    store_primitives(a.gas, a.shift, u, a.W, a.stride, c);
}
