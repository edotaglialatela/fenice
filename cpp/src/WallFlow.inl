// A body at rest in the flow on the graphics card: the kernels that read or write the states and the fluxes of the leaves. A piece of text after
// FlowKernels.inl (and, in one_double, WallKernels.inl), in the namespaces one_double and one_single: the wall itself is always computed in double.

// The state a body lets the stencils see (CellFluxEngine::force_level): of leaf first + i of its level, and its primitive one. The solid leaves are at
// rest; those with a ghost value get it from GhostLeafArgs after this.
struct ForceArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Force;
    static constexpr bool kInSingle = kSingle;
    const double* U;
    double* seen;
    Real* W;
    const unsigned char* body;   // of a leaf: 1 solid, 2 inside the body (CellFluxEngine::inside_body)
    long long stride;
    int first;
    bool in_place;               // a fluid leaf keeps its state bit for bit (CellFluxEngine::forced_in_place)
    GasLaw gas;
    double shift;                // as in PrimitivesArgs
};
inline void item(const ForceArgs& a, int i) {
    const int c = a.first + i;
    const bool solid = a.body[c] & 1;
    double u[5];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) u[q] = a.U[q * a.stride + c];
    if (solid || !a.in_place) {
        const one_double::VEos E(a.gas);
        one_double::Vec5 w;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) w.q[q] = one_double::number(u[q]);
        w = E.cons_to_prim(w);
        if (solid) w.q[1] = w.q[2] = w.q[4] = one_double::number(0.0);
        w = E.prim_to_cons(w);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) u[q] = w.q[q].x;
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.seen[q * a.stride + c] = u[q];
    store_primitives(a.gas, a.shift, u, a.W, a.stride, c);
}

// The solid leaves beside the wall, from the fluid at their image points (ImmersedBoundary::fill_ghosts).
struct GhostLeafArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::GhostLeaf;
    static constexpr bool kInSingle = kSingle;
    const int* leaves;           // of ghost leaf i: itself, then the eight cells of its image point (-1: no weight), at [k count + i]
    const double* numbers;       // the eight weights, the wall's normal, the ratio of the distances, the curvature, the distance to the image point
    long long count, stride;
    const double* U;
    double* to;
    Real* W;                     // null: not asked
    GasLaw gas;
    double shift, g[3];
    int dim;
    bool slip, curved, gravity;
};
inline void item(const GhostLeafArgs& a, int i) {
    const one_double::VEos E(a.gas);
    const long long n = a.count;
    const int c = a.leaves[i];
    if (c < 0) return;
    double w[5] = {};
    FV_UNROLL
    for (int k = 0; k < 8; ++k) {
        const int from = a.leaves[(k + 1) * n + i];
        if (from < 0) continue;
        one_double::Vec5 u;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) u.q[q] = one_double::number(a.U[q * a.stride + from]);
        u = E.cons_to_prim(u);
        const double weight = a.numbers[k * n + i];
        FV_UNROLL
        for (int q = 0; q < 5; ++q) w[q] += weight * u.q[q].x;
    }
    const double nx = a.numbers[8 * n + i], ny = a.numbers[9 * n + i], nz = a.numbers[10 * n + i], ratio = a.numbers[11 * n + i], kappa = a.numbers[12 * n + i],
                 span = a.numbers[13 * n + i];
    const bool d3 = a.dim == 3;
    if (a.gravity) w[3] -= w[0] * span * (a.g[0] * nx + a.g[1] * ny + (d3 ? a.g[2] * nz : 0.0));
    const double un = d3 ? w[1] * nx + w[2] * ny + w[4] * nz : w[1] * nx + w[2] * ny;
    if (a.curved && a.slip && kappa != 0.0) {
        const double tx = w[1] - un * nx, ty = w[2] - un * ny, pi = w[3], pinf = a.gas.p_inf;
        const double ut = sqrt(tx * tx + ty * ty);
        const double weight = larger_of(0.0, 1.0 - fabs(un) / (0.2 * ut + 1e-300));
        const double dp = weight * w[0] * kappa * (tx * tx + ty * ty) * span;
        const double pg = smaller_of(larger_of(pi - dp, 0.5 * (pi + pinf) - pinf), 2.0 * (pi + pinf) - pinf);
        w[0] *= pow((pg + pinf) / (pi + pinf), 1.0 / a.gas.gamma);
        w[3] = pg;
    }
    double ux, uy, uz = 0.0;
    if (a.slip) {
        ux = w[1] - un * nx - ratio * un * nx;
        uy = w[2] - un * ny - ratio * un * ny;
        if (d3) uz = w[4] - un * nz - ratio * un * nz;
    } else {
        ux = -ratio * w[1];
        uy = -ratio * w[2];
        if (d3) uz = -ratio * w[4];
    }
    const double made[5] = {w[0], ux, uy, w[3], uz};
    one_double::Vec5 v;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) v.q[q] = one_double::number(made[q]);
    v = E.prim_to_cons(v);
    double u[5];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        u[q] = v.q[q].x;
        a.to[q * a.stride + c] = u[q];
    }
    if (a.W) store_primitives(a.gas, a.shift, u, a.W, a.stride, c);
}

// One state for all of the listed leaves: the solid ones farther inside, at the end of a step (CellFluxEngine::solid_reset).
struct ResetArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::Reset;
    static constexpr bool kInSingle = kSingle;
    const int* list;
    double* U;
    long long stride;
    double state[5];
};
inline void item(const ResetArgs& a, int i) {
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.U[q * a.stride + a.list[i]] = a.state[q];
}

// The fluxes of the faces of the band cells, with the fit's states at the middle of their wetted parts (CutWall3::reconstruct, CellFluxEngine::cut_solve_faces).
struct WallFaceArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallFace;
    static constexpr bool kInSingle = kSingle;
    CellTable cells;
    WallFaceTable faces;
    WallTable t;
    one_double::WallFields f;
    const double* U;             // as the stencils see it
    const Real* W;
    Real* F;                     // of axis d from d * 5 * stride on
    double* made;                // in single: the flux times the measure of face i, in double, at [q count + i]
    Real* smax;
    long long stride;
    const unsigned char* body;
    SideRules rules;
    SideGas side_gas;
    GasLaw gas;
    double shift, blend, weno_eps, area[3];
    Limiter limiter;
    FaceStates states;
    bool lowmach;
    bool slides[6];   // as in FluxArgs, of every side
};
// The conservative states of the flow on the two sides of a face, made in double.
template <int axis>
inline void plain_sides(const WallFaceArgs& a, int left, int right, one_double::Vec5& ul, one_double::Vec5& ur) {
    namespace d = one_double;
    const d::VEos E(a.gas);
    const CellTable& g = a.cells;
    const auto conserved = [&](int c) {
        d::Vec5 u;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) u.q[q] = d::number(a.U[q * a.stride + c]);
        return u;
    };
    if (a.states == FaceStates::Cells) {
        ul = conserved(left);
        ur = conserved(right);
        return;
    }
    const auto primitive = [&](int c) {
        if (kSingle && c < g.ghosts) return E.cons_to_prim(conserved(c));
        d::Vec5 w;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) w.q[q] = d::number(static_cast<double>(a.W[q * a.stride + c]));
        if (kSingle) w.q[3] = d::number(w.q[3].x + a.shift);
        return w;
    };
    constexpr int lo = 2 * axis, hi = lo + 1;
    const d::Vec5 c1 = primitive(left), c2 = primitive(right);
    d::Vec5 wl = c1, wr = c2;
    const bool side = left >= g.ghosts || right >= g.ghosts;
    if (!side || g.layered[left >= g.ghosts ? lo : hi]) {
        const int i0 = outward<lo>(g, left), i3 = outward<hi>(g, right);
        d::Vec5 c0 = primitive(i0), c3 = primitive(i3);
        // beside a side with the wall law the velocities along it go on linearly, as in the flow's flux (flux_item)
        const auto slide = [&](d::Vec5& ghost, const d::Vec5& first, const d::Vec5& behind, double layers) {
            FV_UNROLL
            for (int u = 0; u < 3; ++u)
                if (u != axis && u < a.t.dim) ghost.q[kSlot[u]] = d::sub(first.q[kSlot[u]], d::mul(d::set1(layers), d::sub(behind.q[kSlot[u]], first.q[kSlot[u]])));
        };
        const bool slides_lo = !side && a.slides[lo], slides_hi = !side && a.slides[hi];
        if (slides_lo && i0 >= g.ghosts) slide(c0, c1, c2, 1.0);
        if (slides_hi && i3 >= g.ghosts) slide(c3, c2, c1, 1.0);
        if (a.states == FaceStates::Muscl) {
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                const d::V b = d::sub(c2.q[q], c1.q[q]), half = d::set1(0.5);
                wl.q[q] = d::add(c1.q[q], d::mul(half, d::vlimiter(a.limiter, d::sub(c1.q[q], c0.q[q]), b)));
                wr.q[q] = d::sub(c2.q[q], d::mul(half, d::vlimiter(a.limiter, d::sub(c3.q[q], c2.q[q]), b)));
            }
        } else {
            const d::V eps = d::set1(a.weno_eps);
            const auto fluid = [&](int c) { return c >= g.ghosts || (c >= g.first && c < g.first + g.count && !(a.body[c] & 1)); };
            bool six = fluid(left) && fluid(right) && fluid(i0) && fluid(i3);
            const int j0 = six ? outward<lo>(g, i0) : i0, j3 = six ? outward<hi>(g, i3) : i3;
            six = six && fluid(j0) && fluid(j3);
            if (six) {
                d::Vec5 d0 = primitive(j0), d3 = primitive(j3);
                if (slides_lo && j0 >= g.ghosts) i0 >= g.ghosts ? slide(d0, c1, c2, 2.0) : slide(d0, c0, c1, 1.0);
                if (slides_hi && j3 >= g.ghosts) i3 >= g.ghosts ? slide(d3, c2, c1, 2.0) : slide(d3, c3, c2, 1.0);
                FV_UNROLL
                for (int q = 0; q < 5; ++q) {
                    wl.q[q] = d::weno5z_v(d0.q[q], c0.q[q], c1.q[q], c2.q[q], c3.q[q], eps);
                    wr.q[q] = d::weno5z_v(d3.q[q], c3.q[q], c2.q[q], c1.q[q], c0.q[q], eps);
                }
            } else {
                FV_UNROLL
                for (int q = 0; q < 5; ++q) {
                    wl.q[q] = d::weno3z_v(c0.q[q], c1.q[q], c2.q[q], eps);
                    wr.q[q] = d::weno3z_v(c3.q[q], c2.q[q], c1.q[q], eps);
                }
            }
            d::keep_positive_v(E, wl, c1.q);
            d::keep_positive_v(E, wr, c2.q);
        }
    }
    ul = E.prim_to_cons(wl);
    ur = E.prim_to_cons(wr);
}
template <int axis>
inline void wall_face_item(const WallFaceArgs& a, int i) {
    namespace d = one_double;
    const d::VEos E(a.gas);
    const long long n = a.t.bands, count = a.faces.count;
    const int left = a.faces.left[i], right = a.faces.right[i], kl = a.faces.fit_left[i], kr = a.faces.fit_right[i];
    d::Face4 face, plain;
    // (not both from the fits, or the flow's flux to be replaced by the difference)
    const bool difference = kSingle && a.faces.parted[i] != 1, ghost = left >= a.cells.ghosts || right >= a.cells.ghosts;
    if (difference || ((kl < 0 || kr < 0) && !(ghost && (kl >= 0 || kr >= 0)))) plain_sides<axis>(a, left, right, plain.UL, plain.UR);
    const auto fitted = [&](int k, int side) {
        const d::Numbers<5> w = d::wall_value(a.t, a.f, k, d::numbers<3>(a.t.face_offset + 3 * side * n, n, k), a.t.dim == 2);
        d::Vec5 v;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) v.q[q] = d::number(w.q[q]);
        return E.prim_to_cons(v);
    };
    face.UL = kl >= 0 ? fitted(kl, 2 * axis + 1) : plain.UL;
    face.UR = kr >= 0 ? fitted(kr, 2 * axis) : plain.UR;
    if (ghost && (kl >= 0 || kr >= 0)) {   // on a side of the domain: the ghost of the fit's state
        const bool low = left >= a.cells.ghosts;
        const CellState g = side_ghost(a.rules, 2 * axis + (low ? 0 : 1), SideGas::of(low ? face.UR : face.UL), 0.0, a.side_gas);
        (low ? face.UL : face.UR) = SideGas::to(g);
    }
    const auto flux_of = [&](d::Face4& f, double* F) {
        d::Vec5 flux;
        d::entry_cons4(E, f);
        const double s = d::solve(E, f, a.lowmach, a.blend, axis, flux).x;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) F[q] = flux.q[q].x;
        return s;
    };
    double F[5];
    a.smax[i] = static_cast<Real>(flux_of(face, F));
    Real* const to = a.F + 5 * axis * a.stride + left;
    if (!kSingle) {
        FV_UNROLL
        for (int q = 0; q < 5; ++q) to[q * a.stride] = static_cast<Real>(F[q]);
        return;
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q) F[q] *= a.area[axis];
    if (difference) {
        // the flow's flux with its viscous part, in single: the change of the convective part is added to it, and both sides of the face take that number.
        // On a side of the domain the viscous part stays alone (a cut cell weighs the two parts differently, and nobody else reads this face).
        double before[5];
        flux_of(plain, before);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            if (a.faces.parted[i] == 2) {
                to[q * a.stride] = static_cast<Real>(static_cast<double>(to[q * a.stride]) + (q == kSlot[axis] ? a.shift * a.area[axis] : 0.0) - before[q] * a.area[axis]);
                continue;
            }
            const Real x = static_cast<Real>(static_cast<double>(to[q * a.stride]) + (F[q] - before[q] * a.area[axis]));
            to[q * a.stride] = x;
            F[q] = static_cast<double>(x) + (q == kSlot[axis] ? a.shift * a.area[axis] : 0.0);
        }
    } else {   // (a cell beside the band reads the flux from F: the same number for both)
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            const double p = q == kSlot[axis] ? a.shift * a.area[axis] : 0.0;
            const Real x = static_cast<Real>(F[q] - p);
            to[q * a.stride] = x;
            F[q] = static_cast<double>(x) + p;
        }
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.made[q * count + i] = F[q];
}
inline void item(const WallFaceArgs& a, int i) {
    if (a.faces.axis[i] == 0) wall_face_item<0>(a, i);
    else if (a.faces.axis[i] == 1) wall_face_item<1>(a, i);
    else wall_face_item<2>(a, i);
}

// The balance of a band cell: fluxes and viscous of CutWall3 and CutWall2, for a cell the wall does not cross the plain sum of CellFluxEngine::leaf_balance; then body
// force and source.
struct WallBalanceArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallBalance;
    static constexpr bool kInSingle = kSingle;
    WallFaceTable faces;
    WallTable t;
    one_double::WallFields f;
    const int* leaf;             // of the zone
    const double *U, *source;    // U: as the stencils see it; source: null, none
    const Real *F, *Fv;
    const double* made;
    Real* speed;
    long long stride, leaves;
    double shift, area[3], inv_volume, g[3];
    GasLaw gas;
    double mu, heat, reach;      // heat: k_cond (gamma - 1); reach: 2 L sum(1/h^2)
    bool body, reconstructed, lowmach;
    double blend;
    // with the SST model (null: without): the wall law of the cut cells (SstWallLawArgs::law), the eddy viscosity of the band cells
    const double *law, *eddy;
    double k_cond, turbulent_heat, gm1, length;   // turbulent_heat: the conductivity of a unit eddy viscosity; length: L
};
template <int dim>
inline void wall_balance_item(const WallBalanceArgs& a, int k) {
    namespace d = one_double;
    const WallTable& t = a.t;
    const long long n = t.bands, count = a.faces.count;
    const int slot = t.cell[k], c = a.leaf[slot];
    const bool cut = t.is_cut[k] != 0;
    double flux[6][5], kept[6][4] = {}, wet[6];   // kept: the viscous fluxes of the flow that count
    FV_UNROLL
    for (int s = 0; s < 2 * dim; ++s) {
        const int face = a.faces.of[s * n + k], owner = face >= 0 ? a.faces.left[face] : -1 - face, axis = s >> 1;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            if (kSingle && face >= 0) flux[s][q] = a.made[q * count + face];
            else flux[s][q] = static_cast<double>(a.F[(5ll * axis + q) * a.stride + owner]) + (kSingle && q == kSlot[axis] ? a.shift * a.area[axis] : 0.0);
        }
        if (!kSingle && a.Fv && !(face >= 0 && a.faces.parted[face] == 1))
            FV_UNROLL
            for (int q = 0; q < 4; ++q) kept[s][q] = static_cast<double>(a.Fv[(4ll * axis + q) * a.stride + owner]);
        if (kSingle && face >= 0 && a.faces.parted[face] == 2)
            FV_UNROLL
            for (int q = 0; q < 4; ++q) kept[s][q] = -static_cast<double>(a.F[(5ll * axis + kSlot[q]) * a.stride + owner]);
        wet[s] = t.wet[s * n + k];
    }
    const d::VEos E(a.gas);
    const d::Numbers<5> w = d::numbers<5>(a.f.zone, t.zone, slot);
    const d::Numbers<3> wall = d::numbers<3>(t.wall_vector, n, k);
    const auto sound = [&](const d::Numbers<5>& x) { return E.sound_speed(d::number(x.q[3]), d::number(x.q[0])).x; };
    double r[5], speed = 0.0;
    if (cut) {
        d::Numbers<5> at = w;
        if (a.reconstructed) at = d::wall_value(t, a.f, k, d::numbers<3>(t.wall_point, n, k));
        const double L = dim == 2 ? t.wall_length[k] : sqrt(wall.q[0] * wall.q[0] + wall.q[1] * wall.q[1] + wall.q[2] * wall.q[2]);
        double pw = at.q[3];
        if (L > 0.0) {
            const double nf[3] = {wall.q[0] / L, wall.q[1] / L, wall.q[2] / L};
            const double un = at.q[1] * nf[0] + at.q[2] * nf[1] + at.q[4] * nf[2];
            const double v[3] = {at.q[1] - un * nf[0], at.q[2] - un * nf[1], at.q[4] - un * nf[2]};
            const double ut = dim == 2 ? -at.q[1] * nf[1] + at.q[2] * nf[0] : sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            const auto state = [&](double normal) {
                const double x[5] = {at.q[0], normal, ut, at.q[3], 0.0};
                d::Vec5 y;
                FV_UNROLL
                for (int q = 0; q < 5; ++q) y.q[q] = d::number(x[q]);
                return E.prim_to_cons(y);
            };
            d::Face4 f;
            f.UL = state(un);
            f.UR = state(-un);
            d::entry_cons4(E, f);
            d::Vec5 star;
            speed = larger_of(speed, d::solve(E, f, a.lowmach, a.blend, 0, star).x);
            const double pstar = star.q[1].x;
            double phi = 1.0;
            const double tb = t.blend, p_inf = a.gas.p_inf;
            if (tb > 0.0) {
                const double pc = w.q[3] + p_inf;
                double sv = fabs(pstar - at.q[3]) / smaller_of(pstar + p_inf, at.q[3] + p_inf);
                FV_UNROLL
                for (int s = 0; s < 2 * dim; ++s) {
                    const int other = t.across[s * n + k];
                    if (other < 0 || !(wet[s] > 0.0)) continue;
                    const double pn = a.f.zone[3ll * t.zone + other] + p_inf;
                    sv = larger_of(sv, fabs(pn - pc) / smaller_of(pn, pc));
                }
                phi = sv > tb ? smaller_of((sv - tb) / tb, 1.0) : 0.0;
            }
            pw = at.q[3] + phi * (pstar - at.q[3]);
        }
        double out[5] = {};
        FV_UNROLL
        for (int x = 0; x < dim; ++x) {
            const double low = kSingle ? wet[2 * x] : wet[2 * x] * t.area[x], high = kSingle ? wet[2 * x + 1] : wet[2 * x + 1] * t.area[x];
            FV_UNROLL
            for (int q = 0; q < 5; ++q) out[q] += flux[2 * x + 1][q] * high - flux[2 * x][q] * low;
        }
        FV_UNROLL
        for (int x = 0; x < 3; ++x) out[kSlot[x]] += pw * wall.q[x];
        const double volume = t.fluid_cut[k] * t.volume;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) r[q] = -out[q] / volume;
        if (t.bound[k] > 0.0) speed = larger_of(speed, (sqrt(w.q[1] * w.q[1] + w.q[2] * w.q[2] + w.q[4] * w.q[4]) + sound(w)) / t.bound[k]);
    } else {
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            double s = 0.0;
            FV_UNROLL
            for (int x = 0; x < dim; ++x) {
                const double measure = kSingle ? 1.0 : a.area[x];
                s = s - (flux[2 * x + 1][q] * measure - flux[2 * x][q] * measure);
            }
            r[q] = s * a.inv_volume;
        }
    }
    if (t.viscous) {
        double own[5] = {}, sweep[5] = {};
        FV_UNROLL
        for (int e = 0; e < 6; ++e) {
            const int code = t.band_faces[e * n + k];
            if (dim == 2 && code < -1) {   // the flux of the flow, in its place
                const int s = -2 - code;
                FV_UNROLL
                for (int q = 0; q < 4; ++q) own[kSlot[q]] = s & 1 ? own[kSlot[q]] + kept[s][q] : own[kSlot[q]] - kept[s][q];
            }
            if (code < 0) {
                if (dim == 2) continue;
                break;
            }
            const int face = code >> 1;
            const double area = t.face_area[face];
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                const double x = a.f.visc[q * static_cast<long long>(t.faces) + face] * area;
                own[q] = code & 1 ? own[q] - x : own[q] + x;
            }
        }
        if (cut) {   // the stress of the no-slip fit at the middle of the wall on the wall's vector
            const d::Numbers<3> off = d::numbers<3>(t.wall_point, n, k);
            double G[9], traction[3] = {};
            FV_UNROLL
            for (int u = 0; u < 3; ++u) {
                const d::Numbers<6> H = d::numbers<6>(a.f.H + 6 * u * n, n, k);
                double g[3];
                FV_UNROLL
                for (int x = 0; x < 3; ++x) g[x] = a.f.slope[(5 * x + kSlot[u]) * n + k];
                d::bend(t, H.q, off.q, g);
                FV_UNROLL
                for (int x = 0; x < 3; ++x) G[3 * u + x] = g[x];
            }
            FV_UNROLL
            for (int x = 0; x < 3; ++x) {
                double tau[3];
                d::wall_stress(G, x, a.mu, tau);
                FV_UNROLL
                for (int u = 0; u < 3; ++u) traction[u] += tau[u] * wall.q[x];
            }
            double drag = 0.0, mu = a.mu, heat = a.heat;
            if (a.law) {   // the wall law's shear on the wall's area, against the velocity it was read from
                const d::Numbers<5> law = d::numbers<5>(a.law, n, k);
                const double along = sqrt(law.q[2] * law.q[2] + law.q[3] * law.q[3] + law.q[4] * law.q[4]);
                const double area = sqrt(wall.q[0] * wall.q[0] + wall.q[1] * wall.q[1] + wall.q[2] * wall.q[2]);
                drag = along > 0.0 ? law.q[0] / along * area : 0.0;
                FV_UNROLL
                for (int u = 0; u < 3; ++u) traction[u] = -drag * law.q[2 + u];
                if (law.q[0] >= kNoWallLaw) speed = kNoWallSpeed;
                mu = a.mu + a.eddy[k];
                heat = (a.k_cond + a.turbulent_heat * a.eddy[k]) * a.gm1;
            }
            FV_UNROLL
            for (int u = 0; u < 3; ++u) own[kSlot[u]] += traction[u];
            if (t.bound_viscous[k] > 0.0) {
                const d::Numbers<5> x = d::numbers<5>(a.f.W, n, k);
                const double rho = x.q[0], nu = larger_of((4.0 / 3.0) * (mu / rho), heat / rho) + 1e-12;
                const double v = larger_of(larger_of(fabs(x.q[1]), fabs(x.q[2])), fabs(x.q[4]));
                double fast = (v + sound(x) + a.reach * nu) / t.bound_viscous[k];
                if (a.law) fast += 2.0 * a.length * drag / (rho * t.bound_viscous[k] * t.volume);
                speed = larger_of(speed, fast);
            }
        }
        FV_UNROLL
        for (int q = 0; dim == 3 && q < 4; ++q) {
            double s = 0.0;
            FV_UNROLL
            for (int x = 0; x < 3; ++x) s = s + (kept[2 * x + 1][q] - kept[2 * x][q]);
            sweep[kSlot[q]] = s * a.inv_volume;
        }
        const double volume = t.fluid[k] * t.volume;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) r[q] = dim == 2 ? r[q] + own[q] / volume : r[q] + sweep[q] / t.fluid[k] + own[q] / volume;
    }
    if (a.body) {
        double u[5];
        FV_UNROLL
        for (int q = 0; q < 5; ++q) u[q] = a.U[q * a.stride + c];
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
        for (int q = 0; q < 5; ++q) r[q] += a.source[q * a.leaves + c];
    a.speed[k] = static_cast<Real>(speed);
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.f.rate[q * n + k] = r[q];
}
inline void item(const WallBalanceArgs& a, int k) {
    if (a.t.dim == 2) wall_balance_item<2>(a, k);
    else wall_balance_item<3>(a, k);
}

// The arguments of a precision, for DeviceFlow.
struct FlowKernels {
    using Number = Real;
    using Primitives = PrimitivesArgs;
    using Flux = FluxArgs;
    using RefinedFlux = RefinedFluxArgs;
    using WalledFlux = WalledFluxArgs;
    using WalledRefinedFlux = WalledRefinedFluxArgs;
    using Gradient = GradientArgs;
    using Beside = BesideArgs;
    using Mean = MeanArgs;
    using Jump = JumpArgs;
    using Ghost = GhostArgs;
    using SideFlux = SideFluxArgs;
    using GasOfSides = SideGas;
    using Largest = LargestArgs;
    using Register = RegisterArgs;
    using Update = UpdateArgs;
    using RefinedUpdate = RefinedUpdateArgs;
    using WalledUpdate = WalledUpdateArgs;
    using BesideWall = BesideWallArgs;
    using Force = ForceArgs;
    using GhostLeaf = GhostLeafArgs;
    using Reset = ResetArgs;
    using WallFace = WallFaceArgs;
    using WallBalance = WallBalanceArgs;
    using Keep = KeepArgs;
    using Extrapolate = ExtrapolateArgs;
    using TurbulentFlux = TurbulentFluxArgs;
    using SstLimit = SstLimitArgs;
    using SstWallLaw = SstWallLawArgs;
    using SstNearWall = SstNearWallArgs;
    using SstValue = SstValueArgs;
    using SstMean = SstMeanArgs;
    using SstJump = SstJumpArgs;
    using SstBandSlope = SstBandSlopeArgs;
    using SstBandEddy = SstBandEddyArgs;
    using SstCell = SstCellArgs;
    using SstFlux = SstFluxArgs;
    using SstBandFlux = SstBandFluxArgs;
    using SstRegister = SstRegisterArgs;
    using SstUpdate = SstUpdateArgs;
    using SstBeside = SstBesideArgs;
    using SstBandRate = SstBandRateArgs;
    using SstWallStep = SstWallStepArgs;
    using SstShare = SstShared;
    using SstWallAverage = SstWallAverageArgs;
    using SstWallIncline = SstWallInclineArgs;
    using SstWallWrite = SstWallWriteArgs;
    using SstExtrapolate = SstExtrapolateArgs;
    using SideEntries = WallLawEntries;
    using SstSideOmega = SstSideOmegaArgs;
    using SideWall = WallLawSide;
    using SstSideSlope = SstSideSlopeArgs;
    using SstSideFlux = SstSideFluxArgs;
    using Law = Viscosity;
    using Gas = VEos;
};
