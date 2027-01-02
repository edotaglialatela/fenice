// The cut-cell wall on the graphics card: what each kernel does for one band cell, face or neighbourhood, always in double. A piece of text after
// FlowKernels.inl in the namespace one_double alone; the kernels that read or write the fluxes of the flow are in WallFlow.inl. The expressions and
// their order are those of CutWall3.cpp for a body at rest, and of CutWall.cpp where a table is 2-D, so the bits are the CPU's.

// Sums of `len` numbers per entry of a list in which an entry with the mark 1 is added to the next one first (pair_sum).
template <int len>
struct PairSum {
    double sum[len] = {}, first[len] = {};
    bool open = false;
    void add(const double* x, bool pair) {
        if (open) {
            FV_UNROLL
            for (int q = 0; q < len; ++q) sum[q] += first[q] + x[q];
            open = false;
        } else if (pair) {
            FV_UNROLL
            for (int q = 0; q < len; ++q) first[q] = x[q];
            open = true;
        } else {
            FV_UNROLL
            for (int q = 0; q < len; ++q) sum[q] += x[q];
        }
    }
};
inline void apply_sym(const double* s, const double* x, double* y) {
    y[0] = s[0] * x[0] + s[1] * x[1] + s[2] * x[2];
    y[1] = s[1] * x[0] + s[3] * x[1] + s[4] * x[2];
    y[2] = s[2] * x[0] + s[4] * x[1] + s[5] * x[2];
}
template <int len>
struct Numbers {
    double q[len];
};
// The `len` numbers of item k of n items.
template <int len>
inline Numbers<len> numbers(const double* a, long long n, long long k) {
    Numbers<len> r;
    FV_UNROLL
    for (int q = 0; q < len; ++q) r.q[q] = a[q * n + k];
    return r;
}
// The velocity, or momentum, of a mirror image along `axes` (kMirrorY, kMirrorZ).
inline void mirror(Numbers<5>& u, int axes) {
    if (axes & kMirrorY) u.q[2] = -u.q[2];
    if (axes & kMirrorZ) u.q[4] = -u.q[4];
}

// The part of a state's energy that is pressure: p + p_inf over gamma - 1.
inline double energy_of_pressure(const double* u, double p_inf) { return u[3] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / u[0] - p_inf; }

// The fields of the wall's last pass (the arrays of CutWall3::Cut3), per band cell or neighbourhood.
struct WallFields {
    double *zone;            // the primitive states of the zone
    double *W, *slope, *limited, *H, *point;   // slope: variable q along axis a at 5 a + q; H: 6 per velocity (null without a quadratic fit, WallTable::quadratic); point: T, its gradient, u, v, w at the position
    double *visc;            // the fluxes of the viscous faces
    double *rate;            // the balances of the band cells
    double *moved;           // the states of the zone after the flux step, before the redistribution
    double *average, *incline;                 // of the small cells' neighbourhoods, from `moved`; the slopes only of those that are `low`
    // the redistribution takes the change of the stage alone (CutWall2::redistribute_change)
    double *change;          // `moved` less the states the stage began with, of the zone
    double *change_average, *change_incline;
    double *given;           // the states of the written cells with it, in the zone
    unsigned char *low;      // of a neighbourhood: this leaves one of its cells nearly empty, so it exchanges the whole states instead
};

// The primitive states of listed cells.
struct WallZoneArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallZone;
    static constexpr bool kInSingle = false;
    const int* leaf;         // of the zone
    const double* U;
    double* zone;
    long long stride, count;
    GasLaw gas;
};
inline void item(const WallZoneArgs& a, int i) {
    double u[5];
    const int c = a.leaf[i];
    FV_UNROLL
    for (int q = 0; q < 5; ++q) u[q] = a.U[q * a.stride + c];
    store_primitives(a.gas, 0.0, u, a.zone, a.count, i);
}

// The offset from the position `own` of a band cell (from its centre) of the point whose place number `at` is from the centre of the cell that
// `step` leads to (CutWall3::setup's own arithmetic).
inline Numbers<3> fit_offset(const WallTable& t, const double* place, long long at, int step, const Numbers<3>& own) {
    Numbers<3> r = {{place[3 * at], place[3 * at + 1], place[3 * at + 2]}};
    if (step & 64) r.q[1] = -r.q[1];
    if (step & 128) r.q[2] = -r.q[2];
    FV_UNROLL
    for (int a = 0; a < 3; ++a) {
        const int d = step >> 2 * a & 3;   // (chosen, not multiplied: the card is slow in double)
        r.q[a] = (r.q[a] - own.q[a]) + (d == 1 ? 0.0 : d == 2 ? t.side[a] : -t.side[a]);
    }
    return r;
}

// CutWall3::fit and the limiter of CutWall3::reconstruct.
struct WallFitArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallFit;
    static constexpr bool kInSingle = false;
    WallTable t;
    WallFields f;
    GasLaw gas;
    double bend_from;        // kCutCurvAlpha
    double road;             // the speed of a y side that moves (WallTable::road)
};
inline void item(const WallFitArgs& a, int k) {
    const WallTable& t = a.t;
    const long long n = t.bands, z = t.zone;
    const int b = t.fit_of[k];
    const bool walled = t.kind[b] & 1, quad = t.kind[b] & 2;
    const Numbers<5> W = numbers<5>(a.f.zone, z, t.cell[b]);
    Numbers<5> lo = W, hi = W;
    PairSum<15> g;           // without a quadratic fit: variable q along axis a at 5 a + q; with one only density and pressure
    PairSum<27> velocity;    // the nine coefficients of each velocity
    const int count = t.neighbours[b];
    const Numbers<3> own = t.dim == 3 ? numbers<3>(t.position + 3ll * t.cell[b], 1, 0) : Numbers<3>{};
    for (int e = 0; e < count; ++e) {
        const long long at = e * n + b;
        const int mark = t.mark[at];
        Numbers<5> x = numbers<5>(a.f.zone, z, t.neighbour[at]);
        mirror(x, mark >> 1);
        if (mark & 2 * kRoad) x.q[1] = 2.0 * a.road - x.q[1];
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            lo.q[q] = smaller_of(lo.q[q], x.q[q]);
            hi.q[q] = larger_of(hi.q[q], x.q[q]);
            x.q[q] = x.q[q] - W.q[q];
        }
        double o[15];
        Numbers<3> pulls;
        if (t.dim == 3) {
            pulls = fit_offset(t, t.position, t.neighbour[at], t.step[at], own);
            const double weight = t.weight[at];
            FV_UNROLL
            for (int d = 0; d < 3; ++d) pulls.q[d] = weight * pulls.q[d];
        } else {
            pulls = numbers<3>(t.pull + 3 * e * n, n, b);
        }
        FV_UNROLL
        for (int d = 0; d < 3; ++d) {
            const double pull = pulls.q[d];
            FV_UNROLL
            for (int q = 0; q < 5; ++q) o[5 * d + q] = pull * x.q[q];
        }
        g.add(o, mark & 1);
        if (quad) {
            double c[27];
            FV_UNROLL
            for (int p = 0; p < 9; ++p) {
                const double w = t.quad[(9 * e + p) * n + b];
                FV_UNROLL
                for (int u = 0; u < 3; ++u) c[9 * u + p] = w * x.q[kSlot[u]];
            }
            velocity.add(c, mark & 1);
        }
    }
    double s[15] = {}, H[18] = {};
    if (walled) {
        double rv[9];
        FV_UNROLL
        for (int u = 0; u < 3; ++u)
            FV_UNROLL
            for (int d = 0; d < 3; ++d) rv[3 * u + d] = g.sum[5 * d + kSlot[u]];
        if (t.dim == 2) {   // (row by row on the sums: CutWall2::fit)
            const int nw = quad ? 0 : t.walls[b];
            for (int e = 0; e < nw; ++e) {
                const double weight = t.wall_weight[e * n + b];
                const double off[2] = {t.wall_offset[3 * e * n + b], t.wall_offset[(3 * e + 1) * n + b]};
                if (t.no_slip) {
                    FV_UNROLL
                    for (int u = 0; u < 2; ++u)
                        FV_UNROLL
                        for (int d = 0; d < 2; ++d) rv[3 * u + d] -= weight * W.q[1 + u] * off[d];
                    continue;
                }
                const long long at = t.wall[e * n + b], cuts = t.cuts;
                const double nf[2] = {t.wall_normal[at], t.wall_normal[cuts + at]};
                const double un = W.q[1] * nf[0] + W.q[2] * nf[1], tx = W.q[1] - un * nf[0], ty = W.q[2] - un * nf[1];
                const double rhs = -weight * un;
                FV_UNROLL
                for (int u = 0; u < 2; ++u)
                    FV_UNROLL
                    for (int d = 0; d < 2; ++d) rv[3 * u + d] += rhs * nf[u] * off[d];
                const double ut = sqrt(tx * tx + ty * ty);
                const double wgt = larger_of(0.0, 1.0 - fabs(un) / (a.bend_from * ut + 1e-300));
                const double dpdn = wgt * W.q[0] * t.wall_bend[at] * (tx * tx + ty * ty);
                const double cs = VEos(a.gas).sound_speed(number(W.q[3]), number(W.q[0])).x;
                FV_UNROLL
                for (int d = 0; d < 2; ++d) {
                    g.sum[5 * d + 3] += nf[d] * dpdn;
                    g.sum[5 * d] += nf[d] * dpdn / (cs * cs);
                }
            }
        } else if (!quad || !t.no_slip) {
            PairSum<15> rows;   // (velocity rows 0-8, the balance of the curvature for p 9-11 and for rho 12-14)
            const int nw = t.walls[b];
            const double cs = t.no_slip ? 0.0 : VEos(a.gas).sound_speed(number(W.q[3]), number(W.q[0])).x, cs2 = cs * cs;
            for (int e = 0; e < nw; ++e) {
                const double weight = t.wall_weight[e * n + b];
                const long long at = t.wall[e * n + b], cuts = t.cuts;
                const Numbers<3> from = fit_offset(t, t.wall_place, at, t.wall_step[e * n + b], own);
                const double* const off = from.q;
                double o[15] = {};
                if (t.no_slip) {
                    FV_UNROLL
                    for (int u = 0; u < 3; ++u)
                        FV_UNROLL
                        for (int d = 0; d < 3; ++d) o[3 * u + d] = -(weight * W.q[kSlot[u]] * off[d]);
                    if (t.wall_mark[e * n + b] & 2 * kRoad)
                        FV_UNROLL
                        for (int d = 0; d < 3; ++d) o[d] = -(weight * (W.q[1] - 2.0 * a.road) * off[d]);
                } else {
                    double nf[3], K[6], Kt[3];
                    FV_UNROLL
                    for (int d = 0; d < 3; ++d) nf[d] = t.wall_normal[d * cuts + at];
                    FV_UNROLL
                    for (int q = 0; q < 6; ++q) K[q] = t.wall_bend[q * cuts + at];
                    const int axes = t.wall_mark[e * n + b] >> 1;
                    const bool y = axes & kMirrorY, z_axis = axes & kMirrorZ;   // (mirror_moments)
                    if (y) nf[1] = -nf[1];
                    if (z_axis) nf[2] = -nf[2];
                    if (y) K[1] = -K[1];
                    if (z_axis) K[2] = -K[2];
                    if (y != z_axis) K[4] = -K[4];
                    const double un = W.q[1] * nf[0] + W.q[2] * nf[1] + W.q[4] * nf[2];
                    const double v[3] = {W.q[1] - un * nf[0], W.q[2] - un * nf[1], W.q[4] - un * nf[2]};
                    const double rhs = -weight * un;
                    FV_UNROLL
                    for (int u = 0; u < 3; ++u)
                        FV_UNROLL
                        for (int d = 0; d < 3; ++d) o[3 * u + d] = rhs * nf[u] * off[d];
                    const double ut = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    const double wgt = larger_of(0.0, 1.0 - fabs(un) / (a.bend_from * ut + 1e-300));
                    apply_sym(K, v, Kt);
                    const double dpdn = wgt * W.q[0] * (v[0] * Kt[0] + v[1] * Kt[1] + v[2] * Kt[2]);
                    FV_UNROLL
                    for (int d = 0; d < 3; ++d) o[9 + d] = o[12 + d] = nf[d] * dpdn;
                    if (dpdn != 0.0 || !(cs2 > 0.0))   // (a zero stays what it is: a flat wall, a stream into it)
                        FV_UNROLL
                        for (int d = 0; d < 3; ++d) o[12 + d] = o[12 + d] / cs2;
                }
                rows.add(o, t.wall_mark[e * n + b] & 1);
            }
            FV_UNROLL
            for (int q = 0; q < 9; ++q) rv[q] += rows.sum[q];
            FV_UNROLL
            for (int d = 0; d < 3; ++d) {
                g.sum[5 * d + 3] += rows.sum[9 + d];
                g.sum[5 * d] += rows.sum[12 + d];
            }
        } else {
            FV_UNROLL
            for (int d = 0; d < 3; ++d) {   // (as the sum without rows)
                g.sum[5 * d + 3] += 0.0;
                g.sum[5 * d] += 0.0;
            }
        }
        const Numbers<6> inv = numbers<6>(t.inv_scalar, n, b);
        FV_UNROLL
        for (int q = 0; q < 4; q += 3) {
            const double r[3] = {g.sum[q], g.sum[5 + q], g.sum[10 + q]};
            double y[3];
            apply_sym(inv.q, r, y);
            FV_UNROLL
            for (int d = 0; d < 3; ++d) s[5 * d + q] = y[d];
        }
        if (!quad) {
            FV_UNROLL
            for (int p = 0; p < 9; ++p) {
                double y = 0.0;
                FV_UNROLL
                for (int r = 0; r < 9; ++r) y += t.inv_velocity[(9 * p + r) * n + b] * rv[r];
                s[5 * (p % 3) + kSlot[p / 3]] = y;
            }
        } else {
            FV_UNROLL
            for (int u = 0; u < 3; ++u) {
                double x[9];
                FV_UNROLL
                for (int p = 0; p < 9; ++p) x[p] = velocity.sum[9 * u + p] - W.q[kSlot[u]] * t.quad_self[p * n + b];
                if (u == 0 && (t.road[0] || t.road[1]))
                    FV_UNROLL
                    for (int p = 0; p < 9; ++p) x[p] += 2.0 * a.road * t.quad_road[p * n + b];
                FV_UNROLL
                for (int d = 0; d < 3; ++d) s[5 * d + kSlot[u]] = x[d] / t.h;
                FV_UNROLL
                for (int q = 0; q < 6; ++q) H[6 * u + q] = x[3 + q] / (t.h * t.h);
            }
        }
    } else {
        const Numbers<6> inv = numbers<6>(t.inv, n, b);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            const double r[3] = {g.sum[q], g.sum[5 + q], g.sum[10 + q]};
            double y[3];
            apply_sym(inv.q, r, y);
            FV_UNROLL
            for (int d = 0; d < 3; ++d) s[5 * d + q] = y[d];
        }
    }
    // no value at a wetted point of a face or at the wall leaves the range of the neighbours
    Numbers<5> phi;
    FV_UNROLL
    for (int q = 0; q < 5; ++q) phi.q[q] = 1.0;
    for (int p = 0; p < 7; ++p) {
        if (p < 6 ? !(t.wet[p * n + b] > 0.0) : !t.is_cut[b]) continue;
        const Numbers<3> off = p < 6 ? numbers<3>(t.face_offset + 3 * p * n, n, b) : numbers<3>(t.wall_point, n, b);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            double dq = 0.0;
            FV_UNROLL
            for (int d = 0; d < 3; ++d) dq += s[5 * d + q] * off.q[d];
            if (dq == 0.0) continue;
            const double room = (dq > 0.0 ? hi.q[q] : lo.q[q]) - W.q[q], used = phi.q[q] * dq * (1.0 + 1e-9);
            if (dq > 0.0 ? room > used : room < used) continue;   // (surely no smaller factor: a division saved, which the card is slow at)
            if (dq > 0.0 || dq < 0.0) phi.q[q] = smaller_of(phi.q[q], room / dq);
        }
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.f.W[q * n + k] = W.q[q];
    FV_UNROLL
    for (int d = 0; d < 3; ++d)
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            a.f.slope[(5 * d + q) * n + k] = s[5 * d + q];
            a.f.limited[(5 * d + q) * n + k] = s[5 * d + q] * phi.q[q];
        }
    if (!t.viscous) return;
    if (t.quadratic)
        FV_UNROLL
        for (int q = 0; q < 18; ++q) a.f.H[q * n + k] = H[q];
    // what the viscous faces read: the temperature with its gradient, the velocity the fit gives at the position
    const double T = W.q[3] / W.q[0];
    const Numbers<6> M = numbers<6>(t.moment, n, k);
    a.f.point[k] = T;
    FV_UNROLL
    for (int d = 0; d < 3; ++d) {
        a.f.point[(1 + d) * n + k] = (s[5 * d + 3] - T * s[5 * d]) / W.q[0];
        double v = W.q[kSlot[d]];
        FV_UNROLL
        for (int e = 0; e < 3; ++e) v += s[5 * e + kSlot[d]] * 0.0;
        const double* const h = H + 6 * d;
        a.f.point[(4 + d) * n + k] = v + 0.5 * (h[0] * (0.0 - M.q[0]) + 2.0 * h[1] * (0.0 - M.q[1]) + 2.0 * h[2] * (0.0 - M.q[2]) + h[3] * (0.0 - M.q[3]) +
                                                2.0 * h[4] * (0.0 - M.q[4]) + h[5] * (0.0 - M.q[5]));
    }
}

// The primitive state of band cell k's limited fit at an offset from its position (CutWall3::value); `at_once`: the change is summed first, as
// CutWall2::reconstruct does at a face.
inline Numbers<5> wall_value(const WallTable& t, const WallFields& f, long long k, const Numbers<3>& off, bool at_once = false) {
    const Numbers<5> own = numbers<5>(f.W, t.bands, k);
    Numbers<5> w = own;
    if (at_once) {
        const long long n = t.bands;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) w.q[q] += f.limited[q * n + k] * off.q[0] + f.limited[(5 + q) * n + k] * off.q[1];
        return w.q[0] > 0.0 && w.q[3] > 0.0 ? w : own;
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q)
        FV_UNROLL
        for (int d = 0; d < 3; ++d) w.q[q] += f.limited[(5 * d + q) * static_cast<long long>(t.bands) + k] * off.q[d];
    return w.q[0] > 0.0 && w.q[3] > 0.0 ? w : own;
}

// The stress on a face normal to axis d of the velocity gradient G (du_a / dx_b at 3 a + b).
inline void wall_stress(const double* G, int d, double mu, double* tau) {
    FV_UNROLL
    for (int a = 0; a < 3; ++a) {
        double others = 0.0;
        FV_UNROLL
        for (int o = 0; o < 3; ++o)
            if (o != d) others += G[4 * o];
        const double along = mu * (kMuDiag * G[4 * a] - kMuOff * others);
        FV_UNROLL
        for (int e = 0; e < 3; ++e)
            if (e == d) tau[a] = a == e ? along : mu * (G[3 * a + e] + G[3 * e + a]);
    }
}

// The second derivatives of velocity component u in the fit of band cell k (none without a quadratic fit).
inline Numbers<6> second_derivatives(const WallTable& t, const WallFields& f, long long k, int u) {
    return t.quadratic ? numbers<6>(f.H + 6 * u * static_cast<long long>(t.bands), t.bands, k) : Numbers<6>{};
}

// The gradient g of a quadratic fit with its second derivatives H, at x from its position.
inline void bend(const WallTable& t, const double* H, const double* x, double* g) {
    if (t.dim == 2) {
        g[0] = g[0] + H[0] * x[0] + H[1] * x[1];
        g[1] = g[1] + H[1] * x[0] + H[3] * x[1];
        return;
    }
    double Hx[3];
    apply_sym(H, x, Hx);
    FV_UNROLL
    for (int c = 0; c < 3; ++c) g[c] = g[c] + Hx[c];
}

// Velocity component u of band cell k's quadratic fit (gradient g, second derivatives H, second moments M of the cell) at an offset from its position.
inline double bent_value(const WallTable& t, const WallFields& f, long long k, int u, const double* g, const Numbers<6>& H, const Numbers<6>& M, const Numbers<3>& off) {
    const double* const r = off.q;
    double v = f.W[kSlot[u] * static_cast<long long>(t.bands) + k];
    FV_UNROLL
    for (int c = 0; c < 3; ++c) v += g[c] * r[c];
    return v + 0.5 * (H.q[0] * (r[0] * r[0] - M.q[0]) + 2.0 * H.q[1] * (r[0] * r[1] - M.q[1]) + 2.0 * H.q[2] * (r[0] * r[2] - M.q[2]) +
                      H.q[3] * (r[1] * r[1] - M.q[3]) + 2.0 * H.q[4] * (r[1] * r[2] - M.q[4]) + H.q[5] * (r[2] * r[2] - M.q[5]));
}

// The viscous flux of a face between two band cells (band_flux of CutWall3::viscous).
struct WallViscousArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallViscous;
    static constexpr bool kInSingle = false;
    WallTable t;
    WallFields f;
    double mu, k_cond;
    const double* eddy;      // with the SST model (null: without): the eddy viscosity of each band cell and the conductivity of a unit of it
    double turbulent_heat;
};
inline void item(const WallViscousArgs& a, int i) {
    const double mu_t = a.eddy ? 0.5 * (a.eddy[a.t.lower[i]] + a.eddy[a.t.upper[i]]) : 0.0;
    const WallTable& t = a.t;
    const long long n = t.bands;
    const int ka = t.lower[i], kb = t.upper[i], d = t.face_axis[i];
    const Numbers<3> oa = numbers<3>(t.face_offset + 3 * (2 * d + 1) * n, n, ka), ob = numbers<3>(t.face_offset + 3 * (2 * d) * n, n, kb);
    double e0[3], sa[3] = {}, sb[3] = {}, ps[3] = {}, ex[3] = {}, len;
    if (t.dim == 2) {
        const long long v = t.faces;
        FV_UNROLL
        for (int c = 0; c < 2; ++c) {
            sa[c] = t.between[c * v + i];
            sb[c] = t.between[(2 + c) * v + i];
            ps[c] = t.between[(4 + c) * v + i];
            ex[c] = t.between[(6 + c) * v + i];
        }
        len = t.between[8 * v + i];
    } else {
        FV_UNROLL
        for (int c = 0; c < 3; ++c) {
            e0[c] = oa.q[c] - ob.q[c];
            sa[c] = 0.5 * e0[c];
            sb[c] = -0.5 * e0[c];
            ps[c] = 0.5 * (oa.q[c] + ob.q[c]);
        }
        len = sqrt(e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2]);
        FV_UNROLL
        for (int c = 0; c < 3; ++c) ex[c] = e0[c] / len;
    }
    const Numbers<6> Ma = numbers<6>(t.moment, n, ka), Mb = numbers<6>(t.moment, n, kb);
    double vf[3], G[9], dT[3];
    FV_UNROLL
    for (int u = 0; u < 3; ++u) {
        const Numbers<6> Ha = second_derivatives(t, a.f, ka, u), Hb = second_derivatives(t, a.f, kb, u);
        double ga[3], gb[3], gm[3], Hr[3], Hm[6];
        FV_UNROLL
        for (int c = 0; c < 3; ++c) {
            ga[c] = a.f.slope[(5 * c + kSlot[u]) * n + ka];
            gb[c] = a.f.slope[(5 * c + kSlot[u]) * n + kb];
        }
        vf[u] = 0.5 * (bent_value(t, a.f, ka, u, ga, Ha, Ma, oa) + bent_value(t, a.f, kb, u, gb, Hb, Mb, ob));
        bend(t, Ha.q, sa, ga);
        bend(t, Hb.q, sb, gb);
        FV_UNROLL
        for (int c = 0; c < 3; ++c) gm[c] = 0.5 * (ga[c] + gb[c]);
        const double corr = (a.f.point[(4 + u) * n + kb] - a.f.point[(4 + u) * n + ka]) / len - (gm[0] * ex[0] + gm[1] * ex[1] + gm[2] * ex[2]);
        FV_UNROLL
        for (int c = 0; c < 6; ++c) Hm[c] = 0.5 * (Ha.q[c] + Hb.q[c]);
        apply_sym(Hm, ps, Hr);
        FV_UNROLL
        for (int c = 0; c < 3; ++c) {
            G[3 * u + c] = gm[c] + corr * ex[c];
            G[3 * u + c] += Hr[c];
        }
    }
    {
        double gm[3];
        FV_UNROLL
        for (int c = 0; c < 3; ++c) gm[c] = 0.5 * (a.f.point[(1 + c) * n + ka] + a.f.point[(1 + c) * n + kb]);
        const double corr = (a.f.point[kb] - a.f.point[ka]) / len - (gm[0] * ex[0] + gm[1] * ex[1] + gm[2] * ex[2]);
        FV_UNROLL
        for (int c = 0; c < 3; ++c) dT[c] = gm[c] + corr * ex[c];
    }
    double tau[3] = {};
    wall_stress(G, d, a.mu + mu_t, tau);
    const double dTd = d == 0 ? dT[0] : (d == 1 ? dT[1] : dT[2]);
    const double F[5] = {0.0, tau[0], tau[1], vf[0] * tau[0] + vf[1] * tau[1] + vf[2] * tau[2] + (a.k_cond + a.turbulent_heat * mu_t) * dTd, tau[2]};
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.f.visc[q * static_cast<long long>(t.faces) + i] = F[q];
}

// The viscous flux of a face on a plane of symmetry, between a band cell and its mirror image (mirror_flux of CutWall3::viscous): the velocity in the plane
// keeps its gradients there, of that of the velocity along the axis only the part along it is left, and no heat crosses. On a road (WallTable::road) the velocity is
// that of the side.
struct WallMirrorArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallMirror;
    static constexpr bool kInSingle = false;
    WallTable t;
    WallFields f;
    double mu, k_cond;
    double road;             // as in WallFitArgs
    const double* eddy;      // as in WallViscousArgs
    double turbulent_heat;
};
template <int d>
inline void wall_mirror_item(const WallMirrorArgs& a, int face) {
    const WallTable& t = a.t;
    const long long n = t.bands;
    constexpr int e0 = d == 0 ? 1 : 0, e1 = d == 2 ? 1 : 2;   // the axes in the plane
    const bool below = t.lower[face] >= 0;
    const int k = below ? t.lower[face] : t.upper[face];
    const double mu_t = a.eddy ? 0.5 * (a.eddy[k] + a.eddy[k]) : 0.0;
    const Numbers<3> o = numbers<3>(t.face_offset + 3 * (2 * d + (below ? 1 : 0)) * n, n, k);
    const Numbers<6> M = numbers<6>(t.moment, n, k);
    double mid[3] = {0.0, 0.0, 0.0}, G[9] = {}, vf[3] = {0.0, 0.0, 0.0};
    mid[d] = o.q[d];
    const bool road = d == 1 && t.road[below ? 1 : 0];
    FV_UNROLL
    for (int u = 0; u < 3; ++u) {
        const Numbers<6> H = second_derivatives(t, a.f, k, u);
        const double h[9] = {H.q[0], H.q[1], H.q[2], H.q[1], H.q[3], H.q[4], H.q[2], H.q[4], H.q[5]};
        if (u == d) {
            G[4 * d] = -a.f.point[(4 + d) * n + k] / o.q[d] + (h[3 * d + e0] * o.q[e0] + h[3 * d + e1] * o.q[e1]);
            continue;
        }
        if (road) {
            vf[u] = u == 0 ? a.road : 0.0;
            G[3 * u + d] = (vf[u] - a.f.point[(4 + u) * n + k]) / o.q[d] + (h[3 * d + e0] * o.q[e0] + h[3 * d + e1] * o.q[e1]);
            continue;
        }
        double g[3];
        FV_UNROLL
        for (int c = 0; c < 3; ++c) g[c] = a.f.slope[(5 * c + kSlot[u]) * n + k];
        vf[u] = bent_value(t, a.f, k, u, g, H, M, o);
        bend(t, H.q, mid, g);
        G[3 * u + e0] = g[e0] + (h[3 * e0 + e0] * o.q[e0] + h[3 * e0 + e1] * o.q[e1]);
        G[3 * u + e1] = g[e1] + (h[3 * e1 + e0] * o.q[e0] + h[3 * e1 + e1] * o.q[e1]);
    }
    double tau[3] = {};
    wall_stress(G, d, a.mu + mu_t, tau);
    const double F[5] = {0.0, tau[0], tau[1], vf[0] * tau[0] + vf[1] * tau[1] + vf[2] * tau[2] + (a.k_cond + a.turbulent_heat * mu_t) * 0.0, tau[2]};
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.f.visc[q * static_cast<long long>(t.faces) + face] = F[q];
}
inline void item(const WallMirrorArgs& a, int i) {
    const int face = a.t.pairs + i;
    if (a.t.face_axis[face] == 1) wall_mirror_item<1>(a, face);
    else wall_mirror_item<2>(a, face);
}

// A band cell at the end of a stage: the balance averaged over its link group, the implicit factor of a small cell, U + dt r.
struct WallStepArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallStep;
    static constexpr bool kInSingle = false;
    WallTable t;
    WallFields f;
    const int* leaf;         // of the zone
    const double* U;
    long long stride;
    double dt;
    bool implicit;
};
inline void item(const WallStepArgs& a, int k) {
    const WallTable& t = a.t;
    const long long n = t.bands;
    Numbers<5> r = numbers<5>(a.f.rate, n, k);
    if (t.group_size > 0 && t.group[k] >= 0) {
        double volume = 0.0;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) r.q[q] = 0.0;
        for (int e = 0; e < t.group_size; ++e) {
            const int m = t.group[e * n + k];
            if (m < 0) break;
            const double v = t.group_volume[e * n + k];
            FV_UNROLL
            for (int q = 0; q < 5; ++q) r.q[q] += a.f.rate[q * n + m] * v;
            volume += v;
        }
        FV_UNROLL
        for (int q = 0; q < 5; ++q) r.q[q] /= volume;
    }
    const int slot = t.cell[k];
    const Numbers<5> u = numbers<5>(a.U, a.stride, a.leaf[slot]);
    if (a.implicit) {
        const double inv_rho = 1.0 / u.q[0];
        FV_UNROLL
        for (int d = 0; d < 3; ++d) {
            const double own = t.implicit[d * n + k];
            if (own != 0.0) r.q[kSlot[d]] /= (1.0 - a.dt * own * inv_rho);
        }
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.f.moved[q * static_cast<long long>(t.zone) + slot] = u.q[q] + a.dt * r.q[q];
}

// The change of a cell of the zone over the stage, which began with the states the stencils see.
struct WallChangeArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallChange;
    static constexpr bool kInSingle = false;
    WallTable t;
    WallFields f;
    const int* leaf;         // of the zone
    const double* seen;
    long long stride;
};
inline void item(const WallChangeArgs& a, int i) {
    FV_UNROLL
    for (int q = 0; q < 5; ++q) {
        const long long at = q * static_cast<long long>(a.t.zone) + i;
        a.f.change[at] = a.f.moved[at] - a.seen[q * a.stride + a.leaf[i]];
    }
}

// The average of a small cell's neighbourhood.
struct WallAverageArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallAverage;
    static constexpr bool kInSingle = false;
    WallTable t;
    const double* from;      // WallFields::moved or change
    double* average;
};
inline void item(const WallAverageArgs& a, int i) {
    const WallTable& t = a.t;
    const long long s = t.smalls, z = t.zone;
    Numbers<5> sum = numbers<5>(a.from, z, t.small_cell[i]);
    FV_UNROLL
    for (int q = 0; q < 5; ++q) sum.q[q] = t.share_self[i] * sum.q[q];
    const int m = t.members[i];
    for (int e = 0; e < m; ++e) {
        const double v = t.share[e * s + i];
        Numbers<5> u = numbers<5>(a.from, z, t.member[e * s + i]);
        mirror(u, t.member_mark[e * s + i]);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) sum.q[q] += v * u.q[q];
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.average[q * s + i] = sum.q[q] / t.total[i];
}

// Its limited gradient (CutWall3::srd_linear, cut_positive_scale).
struct WallInclineArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallIncline;
    static constexpr bool kInSingle = false;
    WallTable t;
    const double *from, *average;   // as in WallAverageArgs
    double* incline;
    const unsigned char* only;      // of the whole states: the neighbourhoods wanted (WallFields::low); null: of the change, all, and nothing to keep positive
    double margin;           // kCutPositiveMargin
    double p_inf;            // of a stiffened gas
};
inline void item(const WallInclineArgs& a, int i) {
    const WallTable& t = a.t;
    const long long s = t.smalls, z = t.zone;
    if (a.only && !a.only[i]) return;
    double g[15] = {};
    if (t.sloped[i]) {
        const Numbers<5> Q = numbers<5>(a.average, s, i);
        Numbers<5> lo = Q, hi = Q;
        if (t.viscous)       // the momentum of the gas at a no-slip wall (with a wall law its layer slows down towards it)
            FV_UNROLL
            for (int d = 0; d < 3; ++d) {
                const double at_wall = Q.q[0] * 0.0;
                lo.q[kSlot[d]] = smaller_of(lo.q[kSlot[d]], at_wall);
                hi.q[kSlot[d]] = larger_of(hi.q[kSlot[d]], at_wall);
            }
        PairSum<15> sum;
        const int count = t.around[i];
        for (int e = 0; e < count; ++e) {
            const long long at = e * s + i;
            const int from = t.nearby[at], mark = t.nearby_mark[at];
            Numbers<5> u = from >= 0 ? numbers<5>(a.from, z, from) : numbers<5>(a.average, s, -1 - from);
            mirror(u, mark >> 1);
            double o[15], wd[3];
            FV_UNROLL
            for (int d = 0; d < 3; ++d) wd[d] = t.nearby_pull[(3 * e + d) * s + i];
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                const double dq = u.q[q] - Q.q[q];
                FV_UNROLL
                for (int d = 0; d < 3; ++d) o[5 * d + q] = wd[d] * dq;
                lo.q[q] = smaller_of(lo.q[q], u.q[q]);
                hi.q[q] = larger_of(hi.q[q], u.q[q]);
            }
            sum.add(o, mark & 1);
        }
        const Numbers<6> inv = numbers<6>(t.inv_small, s, i);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) {
            const double r[3] = {sum.sum[q], sum.sum[5 + q], sum.sum[10 + q]};
            double y[3];
            apply_sym(inv.q, r, y);
            FV_UNROLL
            for (int d = 0; d < 3; ++d) g[5 * d + q] = y[d];
        }
        const int m = t.members[i];
        const auto offset = [&](int e) { return e == 0 ? numbers<3>(t.self_offset, s, i) : numbers<3>(t.member_offset + 3ll * (e - 1) * s, s, i); };
        const auto change = [&](const Numbers<3>& off, int q) {
            double dq = 0.0;
            FV_UNROLL
            for (int d = 0; d < 3; ++d) dq += g[5 * d + q] * off.q[d];
            return dq;
        };
        Numbers<5> phi;
        FV_UNROLL
        for (int q = 0; q < 5; ++q) phi.q[q] = 1.0;
        for (int e = 0; e <= m; ++e) {
            const Numbers<3> off = offset(e);
            FV_UNROLL
            for (int q = 0; q < 5; ++q) {
                const double dq = change(off, q);
                if (dq > 0.0) phi.q[q] = smaller_of(phi.q[q], (hi.q[q] - Q.q[q]) / dq);
                else if (dq < 0.0) phi.q[q] = smaller_of(phi.q[q], (lo.q[q] - Q.q[q]) / dq);
            }
        }
        FV_UNROLL
        for (int d = 0; d < 3; ++d)
            FV_UNROLL
            for (int q = 0; q < 5; ++q) g[5 * d + q] = g[5 * d + q] * phi.q[q];
        if (a.only) {        // density and pressure stay above a part of the average's
            double scale = 0.0;
            const double e0 = Q.q[0] > 0.0 ? energy_of_pressure(Q.q, a.p_inf) : 0.0;
            if (e0 > 0.0) {
                double mass = 1.0, pressure = 1.0;
                for (int e = 0; e <= m; ++e) {
                    const double c = change(offset(e), 0);
                    if (Q.q[0] + c < a.margin * Q.q[0]) mass = smaller_of(mass, (1.0 - a.margin) * Q.q[0] / -c);
                }
                for (int e = 0; e <= m; ++e) {
                    const Numbers<3> off = offset(e);
                    double v[5];
                    FV_UNROLL
                    for (int q = 0; q < 5; ++q) v[q] = Q.q[q] + mass * change(off, q);
                    const double x = energy_of_pressure(v, a.p_inf);
                    if (x < a.margin * e0) pressure = smaller_of(pressure, (1.0 - a.margin) * e0 / (e0 - x));
                }
                scale = mass * pressure;
            }
            FV_UNROLL
            for (int q = 0; q < 15; ++q) g[q] *= scale;
        }
    }
    FV_UNROLL
    for (int q = 0; q < 15; ++q) a.incline[q * s + i] = g[q];
}

// A neighbourhood's linear state at an offset from its centroid.
inline Numbers<5> linear_state(const WallTable& t, const double* average, const double* incline, int n, const Numbers<3>& off) {
    const long long s = t.smalls;
    Numbers<5> v = numbers<5>(average, s, n);
    FV_UNROLL
    for (int q = 0; q < 5; ++q)
        FV_UNROLL
        for (int d = 0; d < 3; ++d) v.q[q] += incline[(5 * d + q) * s + n] * off.q[d];
    return v;
}
// f(n, weight, offset, axes a member is mirrored along) for every neighbourhood n that the source of written cell i is in, in their order: its own (`own_first`:
// before all others) with the weight `keep`.
template <bool own_first, class F>
inline void each_share(const WallTable& t, int i, F&& f) {
    const int own = t.own[i];
    bool open = own >= 0;
    const auto its_own = [&] {
        f(own, t.keep[i], numbers<3>(t.self_offset, t.smalls, own), 0);
        open = false;
    };
    if (own_first && open) its_own();
    for (int e = t.share_begin[i]; e < t.share_begin[i + 1]; ++e) {
        const int n = t.share_of[e];
        if (!own_first && open && own <= n) its_own();
        f(n, t.share_weight[e], numbers<3>(t.share_offset, t.shares, e), static_cast<int>(t.share_mark[e]));
    }
    if (open) its_own();
}

// The state of a written cell with the redistributed change of the stage (CutWall3::srd_sums).
struct WallGiveArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallGive;
    static constexpr bool kInSingle = false;
    WallTable t;
    WallFields f;
    const int* leaf;         // of the zone
    const double* seen;      // as in WallChangeArgs
    long long stride;
};
inline void item(const WallGiveArgs& a, int i) {
    const WallTable& t = a.t;
    const long long z = t.zone;
    const int from = t.source[i];
    Numbers<5> u = numbers<5>(a.f.moved, z, from);
    if (t.touched[i]) {
        const Numbers<5> start = numbers<5>(a.seen, a.stride, a.leaf[from]), change = numbers<5>(a.f.change, z, from);
        FV_UNROLL
        for (int q = 0; q < 5; ++q) u.q[q] = t.keep[i] * change.q[q];
        bool first = t.own[i] >= 0;   // (then its own neighbourhood's value stands in the place of its change)
        each_share<true>(t, i, [&](int n, double weight, const Numbers<3>& off, int axes) {
            Numbers<5> v = linear_state(t, a.f.change_average, a.f.change_incline, n, off);
            mirror(v, axes);
            FV_UNROLL
            for (int q = 0; q < 5; ++q) u.q[q] = first ? weight * v.q[q] : u.q[q] + weight * v.q[q];
            first = false;
        });
        FV_UNROLL
        for (int q = 0; q < 5; ++q) u.q[q] = start.q[q] + u.q[q];
    }
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.f.given[q * z + t.write[i]] = u.q[q];
}

// Whether that leaves a cell of a neighbourhood nearly empty (CutWall3::redistribute_change).
struct WallGuardArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallGuard;
    static constexpr bool kInSingle = false;
    WallTable t;
    WallFields f;
    double margin, p_inf;    // as in WallInclineArgs
};
inline void item(const WallGuardArgs& a, int i) {
    const WallTable& t = a.t;
    const long long s = t.smalls, z = t.zone;
    const Numbers<5> Q = numbers<5>(a.f.average, s, i);
    const double least_rho = a.margin * Q.q[0], least_p = a.margin * energy_of_pressure(Q.q, a.p_inf);
    bool low = false;
    const int m = t.members[i];
    for (int e = -1; e < m; ++e) {
        const Numbers<5> u = numbers<5>(a.f.given, z, e < 0 ? t.small_cell[i] : t.member[e * s + i]);
        if (!(u.q[0] > least_rho) || !(energy_of_pressure(u.q, a.p_inf) > least_p)) low = true;
    }
    a.f.low[i] = low ? 1 : 0;
}

// The end of a stage for a cell of the wall, after the flow's own update of it: the redistributed state, or a u0 + b times it (TimeScheme.cpp). Of the
// neighbourhoods that are low the exchange of the change is taken back, that of the whole states put in its place.
struct WallWriteArgs {
    static constexpr DeviceKernel kKernel = DeviceKernel::WallWrite;
    static constexpr bool kInSingle = false;
    WallTable t;
    WallFields f;
    const int* leaf;         // of the zone
    double* U;
    const double* u0;        // null: the first stage
    long long stride;
    double a, b;
};
inline void item(const WallWriteArgs& a, int i) {
    const WallTable& t = a.t;
    const long long z = t.zone;
    const int from = t.source[i], c = a.leaf[t.write[i]];
    Numbers<5> u = numbers<5>(a.f.given, z, t.write[i]);
    if (t.touched[i])
        each_share<false>(t, i, [&](int n, double weight, const Numbers<3>& off, int axes) {
            if (!a.f.low[n]) return;
            Numbers<5> whole = linear_state(t, a.f.average, a.f.incline, n, off), change = linear_state(t, a.f.change_average, a.f.change_incline, n, off);
            mirror(whole, axes);
            mirror(change, axes);
            FV_UNROLL
            for (int q = 0; q < 5; ++q) u.q[q] += weight * (whole.q[q] - a.f.moved[q * z + from]) - weight * (change.q[q] - a.f.change[q * z + from]);
        });
    FV_UNROLL
    for (int q = 0; q < 5; ++q) a.U[q * a.stride + c] = a.u0 ? a.a * a.u0[q * a.stride + c] + a.b * u.q[q] : u.q[q];
}
