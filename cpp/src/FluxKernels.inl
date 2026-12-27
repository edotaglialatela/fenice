// The kernels of the convective fluxes: equation of state, HLLC with the shock blend, low-Mach states, limiters, WENO values. This is a
// piece of text, not a header: whoever includes it (SchemesSimd.cpp, DeviceKernels.hpp) does so inside a namespace of its own that has
// the type V and its operations (SimdOps.hpp: four doubles; LaneOps.inl: one number, double or single). It may use nothing else than those
// operations and KernelTypes.hpp, no standard header: the compiler of the graphics card reads it too.
// FV_FLUX_KERNEL, the includer's: `inline` for a header, nothing for the one file of the vector kernels (it would change what the compiler inlines).
// The scalar twins are in Core.hpp and Schemes.cpp; the operations and their order are the same.

struct Vec5 {
    V q[5];
};

// Equation of state with its constants broadcast
struct VEos {
    bool ideal;
    V gamma, gm1, gpinf, pinf, eps, half;
    // What the pressures are counted from (kSmallDifferences; else 0). A gas with p - shift in the place of p and p_inf + shift in the place of
    // p_inf has the same sound speed and, but for a constant in the energy, the same fluxes; the momentum flux is less by the constant shift.
    V shift = set1(0.0);
    explicit VEos(const GasLaw& e)
        : ideal(e.ideal), gamma(set1(e.gamma)), gm1(set1(e.gamma - 1.0)), gpinf(set1(e.gamma * e.p_inf)),
          pinf(set1(e.p_inf)), eps(set1(kEosEps)), half(set1(0.5)) {}

    // The law of a gas whose pressures are counted from `shift`.
    static VEos counted_from(const GasLaw& e, double shift) {
        VEos E(shift == 0.0 ? e : GasLaw{false, e.gamma, (e.ideal ? 0.0 : e.p_inf) + shift});
        E.shift = set1(shift);
        return E;
    }

    // EOS::cons_to_prim, [rho, u, v, p, w]; `inv_rho` receives 1 / rho
    Vec5 cons_to_prim(const Vec5& U, V* inv_rho = nullptr) const {
        Vec5 W;
        const V rho = vmax(U.q[0], eps);
        const V inv = dv(set1(1.0), rho);
        if (inv_rho) *inv_rho = inv;
        const V u = mul(U.q[1], inv), v = mul(U.q[2], inv), w = mul(U.q[4], inv);
        const V ke = mul(mul(half, rho), add(add(mul(u, u), mul(v, v)), mul(w, w)));
        V p;
        if (ideal)
            p = mul(gm1, sub(U.q[3], ke));
        else
            p = sub(mul(gm1, sub(U.q[3], ke)), gpinf);
        W.q[0] = rho;
        W.q[1] = u;
        W.q[2] = v;
        W.q[3] = vmax(p, eps);
        W.q[4] = w;
        return W;
    }
    // EOS::prim_to_cons
    Vec5 prim_to_cons(const Vec5& W) const {
        const V rho = W.q[0], u = W.q[1], v = W.q[2], p = W.q[3], w = W.q[4];
        const V ke = mul(mul(half, rho), add(add(mul(u, u), mul(v, v)), mul(w, w)));
        const V e = ideal ? dv(p, gm1) : dv(add(p, gpinf), gm1);
        Vec5 U;
        U.q[0] = rho;
        U.q[1] = mul(rho, u);
        U.q[2] = mul(rho, v);
        U.q[3] = add(e, ke);
        U.q[4] = mul(rho, w);
        return U;
    }
    // EOS::sound_speed_inv
    V sound_speed_inv(V p, V inv_rho) const {
        if (ideal) return vsqrt(mul(mul(gamma, vmax(p, eps)), inv_rho));
        return vsqrt(mul(mul(gamma, add(p, pinf)), inv_rho));
    }
    // EOS::sound_speed
    V sound_speed(V p, V rho) const {
        if (ideal) return vsqrt(dv(mul(gamma, vmax(p, eps)), vmax(rho, eps)));
        return vsqrt(dv(mul(gamma, add(p, pinf)), vmax(rho, eps)));
    }
};

inline V safe_denom(V x) { return vcopysign(vmax(vabs(x), set1(kDenomEps)), x); }

struct AxisMasks {
    V m1, m2;   // lanes whose normal axis is 1 (y) / 2 (z); axis 0 is neither
    V select(V a0, V a1, V a2) const { return blend(blend(a0, a1, m1), a2, m2); }
};

// The two sides of four faces as the HLLC core reads them: primitive and conservative states (primitive floored as by cons_to_prim),
// 1 / rho and the sound speed
struct Face4 {
    Vec5 WL, WR, UL, UR;
    V inv_L, inv_R, c_L, c_R;
};

// RiemannSolver::hllc_core for four faces
FV_FLUX_KERNEL void hllc4([[maybe_unused]] const VEos& E, double sb, const AxisMasks& ax, const Face4& f, Vec5& F, V& smax) {
    const Vec5 &UL = f.UL, &UR = f.UR, &WL = f.WL, &WR = f.WR;
    const V inv_L = f.inv_L, inv_R = f.inv_R;
    const V rho_L = WL.q[0], p_L = WL.q[3], rho_R = WR.q[0], p_R = WR.q[3];
    const V velL[3] = {WL.q[1], WL.q[2], WL.q[4]}, velR[3] = {WR.q[1], WR.q[2], WR.q[4]};
    const V E_L = mul(UL.q[3], inv_L), E_R = mul(UR.q[3], inv_R);
    const V Vn_L = ax.select(velL[0], velL[1], velL[2]), Vn_R = ax.select(velR[0], velR[1], velR[2]);
    // lanes whose normal axis is a (axis 0 is neither 1 nor 2)
    const V is_axis[3] = {andnot(bor(ax.m1, ax.m2), mask_all(true)), ax.m1, ax.m2};
    static const int kSlot[3] = {1, 2, 4};

    Vec5 FL, FR;
    FL.q[0] = mul(rho_L, Vn_L);
    FR.q[0] = mul(rho_R, Vn_R);
    FV_UNROLL
    for (int a = 0; a < 3; ++a) {
        const V fl = mul(mul(rho_L, velL[a]), Vn_L), fr = mul(mul(rho_R, velR[a]), Vn_R);
        FL.q[kSlot[a]] = blend(fl, add(fl, p_L), is_axis[a]);
        FR.q[kSlot[a]] = blend(fr, add(fr, p_R), is_axis[a]);
    }
    FL.q[3] = mul(Vn_L, add(mul(rho_L, E_L), p_L));
    FR.q[3] = mul(Vn_R, add(mul(rho_R, E_R), p_R));

    const V c_L = f.c_L, c_R = f.c_R;
    const V S_L = vmin(sub(Vn_L, c_L), sub(Vn_R, c_R));
    const V S_R = vmax(add(Vn_L, c_L), add(Vn_R, c_R));

    // num = rho_R*Vn_R*(S_R - Vn_R) - rho_L*Vn_L*(S_L - Vn_L) + p_L - p_R   (left to right)
    const V numer = sub(add(sub(mul(mul(rho_R, Vn_R), sub(S_R, Vn_R)), mul(mul(rho_L, Vn_L), sub(S_L, Vn_L))), p_L), p_R);
    const V denom = sub(mul(rho_R, sub(S_R, Vn_R)), mul(rho_L, sub(S_L, Vn_L)));
    const V S_M = dv(numer, safe_denom(denom));

    const V den_star_L = safe_denom(sub(S_L, S_M)), den_star_R = safe_denom(sub(S_R, S_M));
    const V den_pL = safe_denom(sub(S_L, Vn_L)), den_pR = safe_denom(sub(S_R, Vn_R));
    const V fL = dv(mul(rho_L, sub(S_L, Vn_L)), den_star_L), fR = dv(mul(rho_R, sub(S_R, Vn_R)), den_star_R);
    Vec5 UsL, UsR;
    UsL.q[0] = fL;
    UsR.q[0] = fR;
    FV_UNROLL
    for (int a = 0; a < 3; ++a) {
        UsL.q[kSlot[a]] = mul(fL, blend(velL[a], S_M, is_axis[a]));
        UsR.q[kSlot[a]] = mul(fR, blend(velR[a], S_M, is_axis[a]));
    }
    UsL.q[3] = mul(fL, add(E_L, mul(sub(S_M, Vn_L), add(S_M, dv(p_L, mul(rho_L, den_pL))))));
    UsR.q[3] = mul(fR, add(E_R, mul(sub(S_M, Vn_R), add(S_M, dv(p_R, mul(rho_R, den_pR))))));
    Vec5 dL, dR;   // U* - U
    if constexpr (kSmallDifferences) {
        const V aL = sub(S_M, Vn_L), aR = sub(S_M, Vn_R);
        const V gL = mul(rho_L, dv(aL, den_star_L)), gR = mul(rho_R, dv(aR, den_star_R));   // rho* - rho
        dL.q[0] = gL;
        dR.q[0] = gR;
        FV_UNROLL
        for (int a = 0; a < 3; ++a) {
            const V tl = mul(gL, velL[a]), tr = mul(gR, velR[a]);
            dL.q[kSlot[a]] = blend(tl, add(tl, mul(fL, aL)), is_axis[a]);
            dR.q[kSlot[a]] = blend(tr, add(tr, mul(fR, aR)), is_axis[a]);
        }
        dL.q[3] = add(mul(gL, E_L), mul(mul(fL, aL), add(S_M, dv(p_L, mul(rho_L, den_pL)))));
        dR.q[3] = add(mul(gR, E_R), mul(mul(fR, aR), add(S_M, dv(p_R, mul(rho_R, den_pR)))));
    } else {
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            dL.q[q] = sub(UsL.q[q], UL.q[q]);
            dR.q[q] = sub(UsR.q[q], UR.q[q]);
        }
    }

    const V zero = set1(0.0);
    const V c1 = ge(S_L, zero);
    const V c2 = band(lt(S_L, zero), ge(S_M, zero));
    const V c3 = band(lt(S_M, zero), ge(S_R, zero));
    const V c4 = lt(S_R, zero);
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        V f = zero;
        f = blend(f, FL.q[q], c1);
        f = blend(f, add(FL.q[q], mul(S_L, dL.q[q])), c2);
        f = blend(f, add(FR.q[q], mul(S_R, dR.q[q])), c3);
        f = blend(f, FR.q[q], c4);
        F.q[q] = f;
    }
    // Shock-face dissipation, as in RiemannSolver::hllc (same operations, same order)
    if (sb > 0.0) {
        const V vsb = set1(sb), one = set1(1.0);
        V least = vmin(p_L, p_R);
        if constexpr (kSmallDifferences) least = add(least, E.shift);
        const V s = dv(vabs(sub(p_R, p_L)), least);
        const V on = lt(vsb, s);
        const V phi = vmin(dv(sub(s, vsb), vsb), one);
        const V inv = dv(one, sub(S_R, S_L));
        const V hl = ge(S_L, zero), hr = le(S_R, zero);
        const V SLR = mul(S_L, S_R);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            const V hll = mul(add(sub(mul(S_R, FL.q[q]), mul(S_L, FR.q[q])), mul(SLR, sub(UR.q[q], UL.q[q]))), inv);
            const V Fh = blend(blend(hll, FR.q[q], hr), FL.q[q], hl);
            const V Fn = add(mul(sub(one, phi), F.q[q]), mul(phi, Fh));
            F.q[q] = blend(F.q[q], Fn, on);
        }
    }
    smax = vmax(vabs(S_L), vabs(S_R));
}

// Entry of the Riemann solver from conservative states f.UL, f.UR (RiemannSolver::hllc / face_flux): primitive states, 1 / rho, sound speed
FV_FLUX_KERNEL void entry_cons4(const VEos& E, Face4& f) {
    f.WL = E.cons_to_prim(f.UL, &f.inv_L);
    f.WR = E.cons_to_prim(f.UR, &f.inv_R);
    f.c_L = E.sound_speed_inv(f.WL.q[3], f.inv_L);
    f.c_R = E.sound_speed_inv(f.WR.q[3], f.inv_R);
}

// RiemannSolver::lowmach_flux before the HLLC core: Thornber scaling of the velocity jump of the primitive states, conservative states
// from the scaled ones (density, pressure, 1 / rho and the sound speed are not touched)
FV_FLUX_KERNEL void lowmach4(const VEos& E, Face4& f) {
    Vec5 &WL = f.WL, &WR = f.WR;
    const V meps = set1(kMachEps);
    const V M_L = dv(vsqrt(add(add(mul(WL.q[1], WL.q[1]), mul(WL.q[2], WL.q[2])), mul(WL.q[4], WL.q[4]))), add(f.c_L, meps));
    const V M_R = dv(vsqrt(add(add(mul(WR.q[1], WR.q[1]), mul(WR.q[2], WR.q[2])), mul(WR.q[4], WR.q[4]))), add(f.c_R, meps));
    const V z = vmin(vmax(vmax(M_L, M_R), set1(1e-4)), set1(1.0));
    const V half = set1(0.5);
    static const int kSlot[3] = {1, 2, 4};
    FV_UNROLL
    for (int a = 0; a < 3; ++a) {
        const int m = kSlot[a];
        const V avg = mul(half, add(WL.q[m], WR.q[m]));
        const V hf = mul(half, sub(WL.q[m], WR.q[m]));
        WL.q[m] = add(avg, mul(z, hf));
        WR.q[m] = sub(avg, mul(z, hf));
    }
    f.UL = E.prim_to_cons(WL);
    f.UR = E.prim_to_cons(WR);
}

// sgn(x) of Schemes.hpp: 1 for x > 0, -1 for x < 0, 0 otherwise
inline V vsgn(V x) {
    const V zero = set1(0.0);
    return blend(blend(zero, set1(-1.0), lt(x, zero)), set1(1.0), lt(zero, x));
}

// apply_limiter of Schemes.hpp
inline V vlimiter(Limiter l, V a, V b) {
    const V zero = set1(0.0), two = set1(2.0), half = set1(0.5);
    switch (l) {
    case Limiter::Minmod: return mul(mul(half, add(vsgn(a), vsgn(b))), vmin(vabs(a), vabs(b)));
    case Limiter::VanLeer: {
        const V ab = mul(a, b);
        return blend(zero, dv(mul(two, ab), add(a, b)), lt(zero, ab));
    }
    case Limiter::MC: {
        const V ab = mul(a, b);
        const V v = mul(vmin(vmin(mul(two, vabs(a)), mul(half, vabs(add(a, b)))), mul(two, vabs(b))), vsgn(a));
        return blend(zero, v, lt(zero, ab));
    }
    case Limiter::Superbee: {
        const V x = vabs(a), y = vabs(b);
        return mul(mul(half, add(vsgn(a), vsgn(b))), vmin(mul(two, vmin(x, y)), vmax(x, y)));
    }
    default: {   // Koren; fmin of positive finite numbers is the smaller of the two
        const V ab = mul(a, b);
        const V v = mul(vmin(vmin(mul(two, vabs(a)), dv(vabs(add(mul(two, a), b)), set1(3.0))), mul(two, vabs(b))), vsgn(a));
        return blend(zero, v, lt(zero, ab));
    }
    }
}

// WENO5-Z and WENO3-Z values at a face (scalar twins: weno5z, weno3z in Schemes.cpp).
inline V weno5z_eps(V c0, V c1, V c2, V c3, V c4, V eps_rel) {
    return add(mul(mul(eps_rel, add(add(add(add(mul(c0, c0), mul(c1, c1)), mul(c2, c2)), mul(c3, c3)), mul(c4, c4))), set1(0.2)), tiny());
}
inline V weno5z_of(V c0, V c1, V c2, V c3, V c4, V eps) {
    const V m1 = set1(-1.0);
    const V six = set1(6.0);
    const V p0 = dv(add(sub(mul(set1(2.0), c0), mul(set1(7.0), c1)), mul(set1(11.0), c2)), six);
    const V p1 = dv(add(add(mul(c1, m1), mul(set1(5.0), c2)), mul(set1(2.0), c3)), six);
    const V p2 = dv(sub(add(mul(set1(2.0), c2), mul(set1(5.0), c3)), c4), six);
    const V s0 = add(sub(c0, mul(set1(2.0), c1)), c2), t0 = add(sub(c0, mul(set1(4.0), c1)), mul(set1(3.0), c2));
    const V s1 = add(sub(c1, mul(set1(2.0), c2)), c3), t1 = sub(c1, c3);
    const V s2 = add(sub(c2, mul(set1(2.0), c3)), c4), t2 = add(sub(mul(set1(3.0), c2), mul(set1(4.0), c3)), c4);
    const V k13 = set1(13.0 / 12.0), q = set1(0.25);
    const V b0 = add(mul(mul(k13, s0), s0), mul(mul(q, t0), t0));
    const V b1 = add(mul(mul(k13, s1), s1), mul(mul(q, t1), t1));
    const V b2 = add(mul(mul(k13, s2), s2), mul(mul(q, t2), t2));
    const V tau = vabs(sub(b0, b2));
    const V one = set1(1.0);
    const V a0 = mul(set1(0.1), add(one, dv(tau, add(b0, eps))));
    const V a1 = mul(set1(0.6), add(one, dv(tau, add(b1, eps))));
    const V a2 = mul(set1(0.3), add(one, dv(tau, add(b2, eps))));
    return dv(add(add(mul(a0, p0), mul(a1, p1)), mul(a2, p2)), add(add(a0, a1), a2));
}

inline V weno5z_v(V c0, V c1, V c2, V c3, V c4, V eps_rel) { return weno5z_of(c0, c1, c2, c3, c4, weno5z_eps(c0, c1, c2, c3, c4, eps_rel)); }

inline V weno3z_eps(V c0, V c1, V c2, V eps_rel) {
    return add(mul(mul(eps_rel, add(add(mul(c0, c0), mul(c1, c1)), mul(c2, c2))), set1(1.0 / 3.0)), tiny());
}
inline V weno3z_of(V c0, V c1, V c2, V eps) {
    const V v0 = add(mul(set1(-0.5), c0), mul(set1(1.5), c1)), v1 = add(mul(set1(0.5), c1), mul(set1(0.5), c2));
    const V d0 = sub(c1, c0), d1 = sub(c2, c1);
    const V b0 = mul(d0, d0), b1 = mul(d1, d1);
    const V tau = vabs(sub(b0, b1));
    const V one = set1(1.0);
    const V a0 = mul(set1(1.0 / 3.0), add(one, dv(tau, add(b0, eps))));
    const V a1 = mul(set1(2.0 / 3.0), add(one, dv(tau, add(b1, eps))));
    return dv(add(mul(a0, v0), mul(a1, v1)), add(a0, a1));
}
inline V weno3z_v(V c0, V c1, V c2, V eps_rel) { return weno3z_of(c0, c1, c2, weno3z_eps(c0, c1, c2, eps_rel)); }

// The twin of keep_positive (Schemes.hpp) on four faces: a face state below the floor of its cell takes the cell's primitive state.
inline void keep_positive_v(const VEos& E, Vec5& w, const V* own) {
    const V fl = set1(kFaceFloor);
    const V ok = band(ge(w.q[0], mul(fl, own[0])), ge(add(w.q[3], E.pinf), mul(fl, add(own[3], E.pinf))));
    const V bad = andnot(ok, mask_all(true));
    FV_UNROLL
    for (int q = 0; q < 5; ++q) w.q[q] = blend(w.q[q], own[q], bad);
}
