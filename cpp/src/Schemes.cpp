#include "fv/Switches.hpp"
#include "fv/Schemes.hpp"

#include "SchemesSimd.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef FV_SIMD_BACKEND_AVX2
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace fv {

#ifdef FV_SIMD
namespace detail {

// Here, not in SchemesSimd.cpp: on x86-64 that file is compiled for AVX2, and the check must run on CPUs without it.
bool simd_available() {
    static const bool ok = []() {
        if (switch_on("FENICE_NO_SIMD")) return false;
#if !defined(FV_SIMD_BACKEND_AVX2)
        return true;   // NEON is part of every ARM64 processor
#elif defined(_MSC_VER)
        int r[4];
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuid(r, 1);
        if (!((r[2] >> 27) & 1) || !((r[2] >> 28) & 1)) return false;   // OSXSAVE and AVX
        if ((_xgetbv(0) & 6) != 6) return false;                         // the OS saves the XMM and YMM state
        __cpuidex(r, 7, 0);
        return ((r[1] >> 5) & 1) != 0;
#else
        unsigned a, b, c, d;
        if (!__get_cpuid(0, &a, &b, &c, &d) || a < 7) return false;
        __get_cpuid(1, &a, &b, &c, &d);
        if (!((c >> 27) & 1) || !((c >> 28) & 1)) return false;
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        if ((lo & 6) != 6) return false;
        __cpuid_count(7, 0, a, b, c, d);
        return ((b >> 5) & 1) != 0;
#endif
    }();
    return ok;
}

}   // namespace detail
#endif

namespace {

// Guard against near-zero denominators in wave-speed / starred-state formulas.
constexpr double kDenomEps = 1e-14;
// Floor for the Mach-number speed (LowMachHLLC).
constexpr double kMachEps = 1e-12;

inline double safe_denom(double x) { return std::copysign(std::max(std::abs(x), kDenomEps), x); }

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}   // namespace

RiemannType parse_riemann(const std::string& s_in) {
    const std::string s = lower(s_in);
    if (s == "hllc") return RiemannType::HLLC;
    if (s == "hllc (low-mach thornber)" || s == "lowmach" || s == "lowmachhllc" || s == "low-mach")
        return RiemannType::LowMachHLLC;
    if (s == "hllc (preconditioned)" || s == "preconditioned" || s == "preconditionedhllc")
        throw std::invalid_argument("The preconditioned Riemann solver was removed: use 'HLLC (Low-Mach Thornber)' (or 'HLLC')");
    throw std::invalid_argument("Unknown Riemann solver: '" + s_in + "'");
}

Limiter parse_limiter(const std::string& s_in) {
    const std::string s = lower(s_in);
    if (s == "minmod") return Limiter::Minmod;
    if (s == "van leer" || s == "vanleer") return Limiter::VanLeer;
    if (s == "mc") return Limiter::MC;
    if (s == "koren") return Limiter::Koren;
    if (s == "superbee") return Limiter::Superbee;
    throw std::invalid_argument("Unknown MUSCL limiter: '" + s_in + "' (use Minmod, Van Leer, MC, Koren or Superbee)");
}

Reconstruction parse_reconstruction(const std::string& s_in) {
    const std::string s = lower(s_in);
    if (s == "muscl") return Reconstruction::Muscl;
    if (s == "weno5") return Reconstruction::Weno5;
    throw std::invalid_argument("Unknown reconstruction: '" + s_in + "' (use muscl or weno5)");
}

// ---------------------------------------------------------------------------
// HLLC (Toro et al., 1994) with Einfeldt wave-speed bounds
// ---------------------------------------------------------------------------

State RiemannSolver::hllc(const State& UL, const State& UR, int axis, double& smax) const {
    double inv_L, inv_R;
    const State WL = eos_.cons_to_prim(UL, &inv_L);
    const State WR = eos_.cons_to_prim(UR, &inv_R);
    return hllc_core(WL, WR, UL, UR, inv_L, inv_R, eos_.sound_speed_inv(WL[3], inv_L), eos_.sound_speed_inv(WR[3], inv_R), axis, smax);
}

// HLLC from the primitive and conservative states of both sides (WL, WR floored as by cons_to_prim, inv_* = 1 / rho, c_* = sound speed).
State RiemannSolver::hllc_core(const State& WL, const State& WR, const State& UL, const State& UR, double inv_L, double inv_R,
                               double c_L, double c_R, int axis, double& smax) const {
    const double rho_L = WL[0], p_L = WL[3];
    const double rho_R = WR[0], p_R = WR[3];
    const double vel_L[3] = {WL[1], WL[2], WL[4]};
    const double vel_R[3] = {WR[1], WR[2], WR[4]};
    const double E_L = UL[3] * inv_L, E_R = UR[3] * inv_R;

    // Axis-aligned face: the normal velocity is the `axis` component, the other two are tangential
    const double Vn_L = vel_L[axis];
    const double Vn_R = vel_R[axis];
    const int mn = kMom[axis];

    State FL, FR;
    FL[0] = rho_L * Vn_L;
    FR[0] = rho_R * Vn_R;
    for (int a = 0; a < 3; ++a) {
        FL[kMom[a]] = rho_L * vel_L[a] * Vn_L;
        FR[kMom[a]] = rho_R * vel_R[a] * Vn_R;
    }
    FL[mn] = FL[mn] + p_L;
    FR[mn] = FR[mn] + p_R;
    FL[3] = Vn_L * (rho_L * E_L + p_L);
    FR[3] = Vn_R * (rho_R * E_R + p_R);

    // Einfeldt bounds
    const double S_L = std::min(Vn_L - c_L, Vn_R - c_R);
    const double S_R = std::max(Vn_L + c_L, Vn_R + c_R);

    // Contact wave speed (Toro 2009, eq. 10.37)
    const double num = rho_R * Vn_R * (S_R - Vn_R) - rho_L * Vn_L * (S_L - Vn_L) + p_L - p_R;
    const double den = rho_R * (S_R - Vn_R) - rho_L * (S_L - Vn_L);
    const double S_M = num / safe_denom(den);

    const double den_star_L = safe_denom(S_L - S_M);
    const double den_star_R = safe_denom(S_R - S_M);
    const double den_pL = safe_denom(S_L - Vn_L);
    const double den_pR = safe_denom(S_R - Vn_R);

    // Starred states: normal momentum f*S_M, tangential momenta f*u_t
    const double fL = rho_L * (S_L - Vn_L) / den_star_L;
    const double fR = rho_R * (S_R - Vn_R) / den_star_R;
    State UsL, UsR;
    UsL[0] = fL;
    UsR[0] = fR;
    for (int a = 0; a < 3; ++a) {
        UsL[kMom[a]] = fL * (a == axis ? S_M : vel_L[a]);
        UsR[kMom[a]] = fR * (a == axis ? S_M : vel_R[a]);
    }
    UsL[3] = fL * (E_L + (S_M - Vn_L) * (S_M + p_L / (rho_L * den_pL)));
    UsR[3] = fR * (E_R + (S_M - Vn_R) * (S_M + p_R / (rho_R * den_pR)));

    // Flux selection by wave ordering
    State F = {0, 0, 0, 0, 0};
    if (S_L >= 0) F = FL;
    if (S_L < 0 && S_M >= 0)
        for (int q = 0; q < kNVar; ++q) F[q] = FL[q] + S_L * (UsL[q] - UL[q]);
    if (S_M < 0 && S_R >= 0)
        for (int q = 0; q < kNVar; ++q) F[q] = FR[q] + S_R * (UsR[q] - UR[q]);
    if (S_R < 0) F = FR;

    // Shock-face dissipation (carbuncle / odd-even cure): on a face with a strong pressure jump the contact and shear
    // restoration of HLLC is blended out toward HLL, which has no middle wave. The sensor reads this face's two states only
    // (no neighbour faces), so the flux stays a function of (UL, UR): no new halo, same stencil in the AMR face list.
    if (shock_blend_ > 0.0) {
        const double s = std::abs(p_R - p_L) / std::min(p_L, p_R);
        if (s > shock_blend_) {
            const double phi = std::min((s - shock_blend_) / shock_blend_, 1.0);
            State Fh;
            if (S_L >= 0) {
                Fh = FL;
            } else if (S_R <= 0) {
                Fh = FR;
            } else {
                const double inv = 1.0 / (S_R - S_L);
                for (int q = 0; q < kNVar; ++q)
                    Fh[q] = (S_R * FL[q] - S_L * FR[q] + S_L * S_R * (UR[q] - UL[q])) * inv;
            }
            for (int q = 0; q < kNVar; ++q) F[q] = (1.0 - phi) * F[q] + phi * Fh[q];
        }
    }

    smax = std::max(std::abs(S_L), std::abs(S_R));
    return F;
}

State RiemannSolver::face_flux(const State& UL, const State& UR, int axis, double& smax) const {
    if (type_ != RiemannType::LowMachHLLC) return hllc(UL, UR, axis, smax);
    double inv_L, inv_R;
    const State WL = eos_.cons_to_prim(UL, &inv_L);
    const State WR = eos_.cons_to_prim(UR, &inv_R);
    return lowmach_flux(WL, WR, inv_L, inv_R, axis, smax);
}

// Thornber (2008) low-Mach velocity-jump scaling, then standard HLLC, from the primitive states of both sides (floored as by
// cons_to_prim; inv_* = 1 / rho). The scaling changes the velocities only: the density, the pressure and so 1 / rho and the sound
// speed are those of the entry states, and the conservative states are built once from the scaled ones.
State RiemannSolver::lowmach_flux(const State& W0L, const State& W0R, double inv_L, double inv_R, int axis, double& smax) const {
    State WL = W0L, WR = W0R;
    const double c_L = eos_.sound_speed_inv(WL[3], inv_L);
    const double c_R = eos_.sound_speed_inv(WR[3], inv_R);
    const double M_L = std::sqrt(WL[1] * WL[1] + WL[2] * WL[2] + WL[4] * WL[4]) / (c_L + kMachEps);
    const double M_R = std::sqrt(WR[1] * WR[1] + WR[2] * WR[2] + WR[4] * WR[4]) / (c_R + kMachEps);
    const double z = std::min(std::max(std::max(M_L, M_R), 1e-4), 1.0);

    for (int a = 0; a < 3; ++a) {
        const int m = kMom[a];
        const double avg = 0.5 * (WL[m] + WR[m]);
        const double half = 0.5 * (WL[m] - WR[m]);
        WL[m] = avg + z * half;
        WR[m] = avg - z * half;
    }
    return hllc_core(WL, WR, eos_.prim_to_cons(WL), eos_.prim_to_cons(WR), inv_L, inv_R, c_L, c_R, axis, smax);
}

void RiemannSolver::face_flux_batch(const State* UL, const State* UR, const int* axis, int n, State* F, double* smax) const {
    int done = 0;
#ifdef FV_SIMD
    if (detail::simd_available()) {
        done = n & ~3;
        if (done > 0) detail::riemann_batch_simd(eos_, type_, shock_blend_, UL, UR, axis, done, F, smax);
        if (done > 0 && done < n) {   // the last faces with a full vector: the ones it repeats get the same bits
            const int k = n - 4;
            detail::riemann_batch_simd(eos_, type_, shock_blend_, UL + k, UR + k, axis + k, 4, F + k, smax + k);
            done = n;
        }
    }
#endif
    for (int k = done; k < n; ++k) F[k] = face_flux(UL[k], UR[k], axis[k], smax[k]);
}

void RiemannSolver::muscl_face_flux_batch(Limiter lim, const State* W, const int* st, const int* axis, int n, State* F,
                                          double* smax, bool planar) const {
    int done = 0;
#ifdef FV_SIMD
    if (detail::simd_available()) {
        done = n & ~3;
        if (done > 0) detail::muscl_riemann_batch_simd(eos_, type_, shock_blend_, lim, W, st, axis, done, F, smax, planar);
    }
#endif
    for (int k = done; k < n; ++k) {
        const State &w0 = W[st[4 * k]], &w1 = W[st[4 * k + 1]], &w2 = W[st[4 * k + 2]], &w3 = W[st[4 * k + 3]];
        State wl, wr;
        for (int q = 0; q < kNVar; ++q) {
            if (planar && q == 4) {   // rho w = 0 in 2-D: the limited reconstruction of +0 is +0
                wl[q] = wr[q] = 0.0;
                continue;
            }
            const double c0 = w0[q], c1 = w1[q], c2 = w2[q], c3 = w3[q];
            const double bq = c2 - c1;
            wl[q] = c1 + 0.5 * apply_limiter(lim, c1 - c0, bq);
            wr[q] = c2 - 0.5 * apply_limiter(lim, c3 - c2, bq);
        }
        F[k] = face_flux(eos_.prim_to_cons(wl), eos_.prim_to_cons(wr), axis[k], smax[k]);
    }
}

namespace {
// The primitive MUSCL states on both sides of the face whose stencil starts at W[q * plane + at] (cells at + p * stride, p = 0..3).
inline void muscl_face_states(Limiter lim, const double* W, size_t plane, size_t at, size_t stride, bool planar, State& wl, State& wr) {
    for (int q = 0; q < kNVar; ++q) {
        if (planar && q == 4) {   // rho w = 0 in 2-D: the limited reconstruction of +0 is +0
            wl[q] = wr[q] = 0.0;
            continue;
        }
        const double* p = W + q * plane + at;
        const double c0 = p[0], c1 = p[stride], c2 = p[2 * stride], c3 = p[3 * stride];
        const double bq = c2 - c1;
        wl[q] = c1 + 0.5 * apply_limiter(lim, c1 - c0, bq);
        wr[q] = c2 - 0.5 * apply_limiter(lim, c3 - c2, bq);
    }
}
}   // namespace

void RiemannSolver::muscl_line_flux_batch(Limiter lim, const double* W, size_t plane, size_t base, size_t stride, int axis, int n,
                                          State* F, double* smax, bool planar) const {
    int done = 0;
#ifdef FV_SIMD
    if (detail::simd_available()) {
        done = n & ~3;
        if (done > 0) detail::muscl_riemann_line_simd(eos_, type_, shock_blend_, lim, W, plane, base, stride, axis, done, F, smax, planar);
        if (done > 0 && done < n) {   // the last faces with a full vector: the ones it repeats get the same bits
            const int k = n - 4;
            detail::muscl_riemann_line_simd(eos_, type_, shock_blend_, lim, W, plane, base + static_cast<size_t>(k), stride, axis, 4, F + k, smax + k, planar);
            done = n;
        }
    }
#endif
    for (int k = done; k < n; ++k) {
        State wl, wr;
        muscl_face_states(lim, W, plane, base + static_cast<size_t>(k), stride, planar, wl, wr);
        F[k] = face_flux(eos_.prim_to_cons(wl), eos_.prim_to_cons(wr), axis, smax[k]);
    }
}

double RiemannSolver::compute_flux(const FaceField& UL, const FaceField& UR, const Mesh& mesh, Field& F, const SpeedBox* box) const {
    const int nf = mesh.num_faces();
    const int nxf = mesh.num_xfaces(), nxyf = nxf + mesh.num_yfaces();
    F.resize(nf);
    double smax_all = 0.0;
    constexpr int kChunk = 512;
    const int nchunk = (nf + kChunk - 1) / kChunk;
#pragma omp parallel if (nf >= kOmpMinWork)
    {
        double local = 0.0;
        int ax[kChunk];
        double sm[kChunk];
#pragma omp for schedule(static) nowait
        for (int c = 0; c < nchunk; ++c) {
            const int f0 = c * kChunk, n = std::min(kChunk, nf - f0);
            for (int k = 0; k < n; ++k) ax[k] = f0 + k < nxf ? 0 : (f0 + k < nxyf ? 1 : 2);
            face_flux_batch(&UL[f0], &UR[f0], ax, n, &F[f0], sm);
            for (int k = 0; k < n; ++k) {
                if (!(sm[k] > local)) continue;
                if (box) {   // the face's own axis and indices
                    const int f = f0 + k, a = ax[k];
                    const int g = f - (a == 0 ? 0 : (a == 1 ? nxf : nxyf));
                    const int ex = mesh.nx + (a == 0), ey = mesh.ny + (a == 1);
                    if (!box->counts(a, g % ex, (g / ex) % ey, g / (ex * ey))) continue;
                }
                local = sm[k];
            }
        }
#pragma omp critical(fv_riemann_max)
        if (local > smax_all) smax_all = local;
    }
    return smax_all;
}
// ---------------------------------------------------------------------------
// MUSCL
// ---------------------------------------------------------------------------

namespace {
// WENO-Z with two 2-point stencils (Borges et al. 2008): the value at the face on the right of c1, from the cells
// (c0, c1, c2). The right-hand state of the same face is weno3z(c3, c2, c1). The regularisation of the smoothness
// indicators is relative to the size of the data of the stencil, eps = eps_rel * mean(c^2) (+ a floor): a fixed
// absolute eps lowers the order at smooth extrema to about 2.5 whatever the units of the variable.
inline double weno3z(double c0, double c1, double c2, double eps_rel) {
    const double eps = eps_rel * (c0 * c0 + c1 * c1 + c2 * c2) * (1.0 / 3.0) + 1e-300;
    const double v0 = -0.5 * c0 + 1.5 * c1, v1 = 0.5 * c1 + 0.5 * c2;
    const double b0 = (c1 - c0) * (c1 - c0), b1 = (c2 - c1) * (c2 - c1);
    const double tau = std::abs(b0 - b1);
    const double a0 = (1.0 / 3.0) * (1.0 + tau / (b0 + eps)), a1 = (2.0 / 3.0) * (1.0 + tau / (b1 + eps));
    return (a0 * v0 + a1 * v1) / (a0 + a1);
}
// WENO5-Z (Borges et al. 2008): the value at the face on the right of c2, from the cells (c0 .. c4) = (i-2 .. i+2); the
// right-hand state of the same face is weno5z(c5, c4, c3, c2, c1) of the six cells c0 .. c5. Same relative regularisation
// as weno3z.
inline double weno5z(double c0, double c1, double c2, double c3, double c4, double eps_rel) {
    const double eps = eps_rel * (c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4) * 0.2 + 1e-300;
    const double p0 = (2.0 * c0 - 7.0 * c1 + 11.0 * c2) / 6.0;
    const double p1 = (-c1 + 5.0 * c2 + 2.0 * c3) / 6.0;
    const double p2 = (2.0 * c2 + 5.0 * c3 - c4) / 6.0;
    const double s0 = c0 - 2.0 * c1 + c2, t0 = c0 - 4.0 * c1 + 3.0 * c2;
    const double s1 = c1 - 2.0 * c2 + c3, t1 = c1 - c3;
    const double s2 = c2 - 2.0 * c3 + c4, t2 = 3.0 * c2 - 4.0 * c3 + c4;
    const double b0 = (13.0 / 12.0) * s0 * s0 + 0.25 * t0 * t0;
    const double b1 = (13.0 / 12.0) * s1 * s1 + 0.25 * t1 * t1;
    const double b2 = (13.0 / 12.0) * s2 * s2 + 0.25 * t2 * t2;
    const double tau = std::abs(b0 - b2);
    const double a0 = 0.1 * (1.0 + tau / (b0 + eps)), a1 = 0.6 * (1.0 + tau / (b1 + eps)), a2 = 0.3 * (1.0 + tau / (b2 + eps));
    return (a0 * p0 + a1 * p1 + a2 * p2) / (a0 + a1 + a2);
}
}   // namespace

namespace {
// The solid flag (0 / 1) of cell (i, j, k), one axis outside the domain, when it lies in the halo of an MPI interface (Halos::narrow_*), else -1
// (the cell is replicated, wrapped or a corner: the caller reads the mask).
int solid_in_halo(const Halos& h, int nx, int ny, int nz, int i, int j, int k) {
    const int out = (i < 0 || i >= nx) + (j < 0 || j >= ny) + (k < 0 || k >= nz);
    if (out != 1) return -1;
    const int dh = h.depth;
    if (i < 0 && h.narrow_l) return (*h.narrow_l)[(static_cast<size_t>(k) * ny + j) * dh + dh + i] != 0;
    if (i >= nx && h.narrow_r) return (*h.narrow_r)[(static_cast<size_t>(k) * ny + j) * dh + i - nx] != 0;
    if (j < 0 && h.narrow_b) return (*h.narrow_b)[(static_cast<size_t>(dh + j) * nz + k) * nx + i] != 0;
    if (j >= ny && h.narrow_t) return (*h.narrow_t)[(static_cast<size_t>(j - ny) * nz + k) * nx + i] != 0;
    return -1;
}
}   // namespace

double MusclReconstruction::weno3_value(double c0, double c1, double c2) const { return weno3z(c0, c1, c2, weno_eps_); }

double MusclReconstruction::weno5_value(double c0, double c1, double c2, double c3, double c4) const {
    return weno5z(c0, c1, c2, c3, c4, weno_eps_);
}

void MusclReconstruction::weno_face_states(bool five, const State* W, const int* st, int n, State* UL, State* UR, bool conserved) const {
    const int ns = five ? 6 : 4;
    int done = 0;
#ifdef FV_SIMD
    if (detail::simd_available()) {
        done = n & ~3;
        if (done > 0) detail::weno_gather_simd(eos_, weno_eps_, five, W, st, done, UL, UR, conserved);
    }
#endif
    for (int k = done; k < n; ++k) {
        const int* s = st + static_cast<size_t>(ns) * k;
        State wl, wr;
        for (int q = 0; q < kNVar; ++q) {
            if (five) {
                wl[q] = weno5z(W[s[0]][q], W[s[1]][q], W[s[2]][q], W[s[3]][q], W[s[4]][q], weno_eps_);
                wr[q] = weno5z(W[s[5]][q], W[s[4]][q], W[s[3]][q], W[s[2]][q], W[s[1]][q], weno_eps_);
            } else {
                wl[q] = weno3z(W[s[0]][q], W[s[1]][q], W[s[2]][q], weno_eps_);
                wr[q] = weno3z(W[s[3]][q], W[s[2]][q], W[s[1]][q], weno_eps_);
            }
        }
        if (conserved) {
            UL[k] = wl;
            UR[k] = wr;
            continue;
        }
        keep_positive(wl, W[s[five ? 2 : 1]], eos_.p_inf);
        keep_positive(wr, W[s[five ? 3 : 2]], eos_.p_inf);
        UL[k] = eos_.prim_to_cons(wl);
        UR[k] = eos_.prim_to_cons(wr);
    }
}

void MusclReconstruction::reconstruct_weno(FaceField& UL, FaceField& UR, const Field& U, int nx, int ny, int nz, const Halos& h) const {
    const int pad = 3;   // cells read on each side of the two of a face (the stencil is 2 pad cells wide)
    const int padz = nz > 1 ? pad : 0;
    const int PX = nx + 2 * pad, PY = ny + 2 * pad, PZ = nz + 2 * padz;
    Mesh m;
    m.nx = nx;
    m.ny = ny;
    m.nz = nz;
    // a side with a halo (periodic wrap or ghost layers of a physical boundary) reads it, the others replicate the edge cell
    if ((h.l || h.r || h.b || h.t || h.f || h.bk) && h.depth < pad)
        throw std::logic_error("WENO5-Z needs halos three cells deep");
    const int dh = h.depth;
    const auto clampi = [](int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); };
    // conservative state of cell (i, j, k), one axis possibly outside the domain
    const auto cell_state = [&](int i, int j, int k) -> const State& {
        if (i < 0 && h.l) return (*h.l)[(static_cast<size_t>(k) * ny + j) * dh + dh + i];
        if (i >= nx && h.r) return (*h.r)[(static_cast<size_t>(k) * ny + j) * dh + i - nx];
        if (j < 0 && h.b) return (*h.b)[(static_cast<size_t>(dh + j) * nz + k) * nx + i];
        if (j >= ny && h.t) return (*h.t)[(static_cast<size_t>(j - ny) * nz + k) * nx + i];
        if (k < 0 && h.f) return (*h.f)[(static_cast<size_t>(dh + k) * ny + j) * nx + i];
        if (k >= nz && h.bk) return (*h.bk)[(static_cast<size_t>(k - nz) * ny + j) * nx + i];
        return U[m.cell(clampi(i, nx), clampi(j, ny), clampi(k, nz))];
    };
    const size_t padded_cells = static_cast<size_t>(PZ) * PY * PX;
    const auto P = [&](int ii, int jj, int kk) -> size_t { return (static_cast<size_t>(kk) * PY + jj) * PX + ii; };
    // the primitive state of the padded cells, one plane per variable (the vector kernel reads four neighbouring faces along a line)
#ifdef FV_SIMD
    const bool vec = detail::simd_available();
#else
    const bool vec = false;
#endif
    thread_local std::vector<double> planes_scratch[kNVar];
    std::vector<double>(&planes_)[kNVar] = planes_scratch;   // the master's buffers: the worker threads write through this name
    for (int q = 0; q < kNVar; ++q) planes_[q].resize(padded_cells);
    double* const wplane[kNVar] = {planes_[0].data(), planes_[1].data(), planes_[2].data(), planes_[3].data(), planes_[4].data()};
#pragma omp parallel for schedule(static) if (nx * ny * nz >= kOmpMinWork)
    for (int kk = 0; kk < PZ; ++kk) {
        const int k = kk - padz;
        for (int jj = 0; jj < PY; ++jj) {
            const int j = jj - pad;
            int iv = 0;   // the cells of the row of the domain that the vector kernel converts
#ifdef FV_SIMD
            if (vec && j >= 0 && j < ny && k >= 0 && k < nz) {
                iv = nx & ~3;
                double* o[kNVar];
                for (int q = 0; q < kNVar; ++q) o[q] = wplane[q] + P(pad, jj, kk);
                detail::cons_to_prim_planes_simd(eos_, &U[m.cell(0, j, k)], iv, o);
            }
#endif
            for (int ii = 0; ii < PX; ++ii) {
                const int i = ii - pad;
                if (i >= 0 && i < iv) continue;
                // a cell outside the domain along two axes (a corner) is not on any stencil: edge replication
                const int out = (i < 0 || i >= nx) + (j < 0 || j >= ny) + (k < 0 || k >= nz);
                const State w = eos_.cons_to_prim(out > 1 ? U[m.cell(clampi(i, nx), clampi(j, ny), clampi(k, nz))] : cell_state(i, j, k));
                for (int q = 0; q < kNVar; ++q) wplane[q][P(ii, jj, kk)] = w[q];
            }
        }
    }
    // immersed body: the solid cells on the same padded layout (a cell outside the domain is solid if the cell it replicates or the
    // cell a periodic wrap puts there is)
    thread_local std::vector<char> S_pad;
    const std::vector<char>* solid = h.narrow;
    if (solid) {
        if (solid->size() != static_cast<size_t>(nx) * ny * nz) throw std::logic_error("WENO5-Z: the solid mask is not that of the mesh");
        S_pad.resize(padded_cells);
        // (an axis cut into MPI strips is not wrapped: the other end of the strip is not the other side of the domain)
        const bool cut_x = h.narrow_l || h.narrow_r, cut_y = h.narrow_b || h.narrow_t;
        const auto wrapi = [](int i, int n) { return ((i % n) + n) % n; };
        for (int kk = 0; kk < PZ; ++kk)
            for (int jj = 0; jj < PY; ++jj)
                for (int ii = 0; ii < PX; ++ii) {
                    const int i = ii - pad, j = jj - pad, k = kk - padz;
                    const int hs = solid_in_halo(h, nx, ny, nz, i, j, k);
                    S_pad[P(ii, jj, kk)] = hs >= 0 ? static_cast<char>(hs)
                                                   : (((*solid)[m.cell(clampi(i, nx), clampi(j, ny), clampi(k, nz))] != 0 ||
                                                       (*solid)[m.cell(cut_x ? clampi(i, nx) : wrapi(i, nx), cut_y ? clampi(j, ny) : wrapi(j, ny), wrapi(k, nz))] != 0)
                                                          ? 1 : 0);
                }
    }
    const std::vector<char>& Sp = S_pad;
    const EOS& eos = eos_;
    const double we = weno_eps_;
    const auto roundtrip = [&](State& u) { u = eos.prim_to_cons(eos.cons_to_prim(u)); };
    // Faces normal to `axis`: face t lies between cells t-1 and t; its six cells are padded positions t .. t+5.
    const auto sweep = [&](int axis, bool has_lo, bool has_hi) {
        const int n_a = axis == 0 ? nx : (axis == 1 ? ny : nz);
        const size_t stride = axis == 0 ? 1 : (axis == 1 ? static_cast<size_t>(PX) : static_cast<size_t>(PX) * PY);
        const int ni = axis == 0 ? nx + 1 : nx, nj = axis == 1 ? ny + 1 : ny, nk = axis == 2 ? nz + 1 : nz;
        const double* const pl[kNVar] = {wplane[0], wplane[1], wplane[2], wplane[3], wplane[4]};
#pragma omp parallel if (nx * ny * nz >= kOmpMinWork)
        {
#pragma omp for schedule(static)
        for (int kj = 0; kj < nk * nj; ++kj) {
            const int j = kj % nj, k = kj / nj;
            // faces vs .. vs+nv-1 of the line (a multiple of four, all with a full stencil) take the vector kernel, which writes their
            // conservative states; a face with a solid cell among its six is overwritten below, the others are left as they are
            int vs = 0, nv = 0;
#ifdef FV_SIMD
            if (vec) {
                if (axis == 0) {
                    vs = has_lo ? 0 : 1;
                    nv = ((has_hi ? nx : nx - 1) - vs + 1) & ~3;
                } else {
                    const int t = axis == 1 ? j : k;
                    nv = ((t > 0 && t < n_a) || (t == 0 && has_lo) || (t == n_a && has_hi)) ? (ni & ~3) : 0;
                }
                if (nv > 0) {
                    // the six cells of face i of the line are at b0 + i + s * stride, whatever the axis
                    const size_t b0 = axis == 0 ? P(vs, j + pad, k + padz) : (axis == 1 ? P(pad, j, k + padz) : P(pad, j + pad, k));
                    const int f0 = axis == 0 ? m.xface(vs, j, k) : (axis == 1 ? m.yface(0, j, k) : m.zface(0, j, k));
                    detail::weno5_line_simd(eos, we, pl, b0, stride, nv, &UL[f0], &UR[f0]);
                }
            }
#endif
            for (int i = 0; i < ni; ++i) {
                const int t = axis == 0 ? i : (axis == 1 ? j : k);
                const int f = axis == 0 ? m.xface(i, j, k) : (axis == 1 ? m.yface(i, j, k) : m.zface(i, j, k));
                if (!((t > 0 && t < n_a) || (t == 0 && has_lo) || (t == n_a && has_hi))) {
                    roundtrip(UL[f]);
                    roundtrip(UR[f]);
                    continue;
                }
                const size_t base = axis == 0 ? P(t, j + pad, k + padz)
                                              : (axis == 1 ? P(i + pad, t, k + padz) : P(i + pad, j + pad, t));
                State wl, wr, ol, orr;
                bool four = false;   // a solid cell among the six: the four-cell stencil (as the adaptive engine does)
                if (solid)
                    for (int s = 0; s < 6; ++s) four = four || Sp[base + s * stride] != 0;
                if (!four && i >= vs && i < vs + nv) continue;
                for (int q = 0; q < kNVar; ++q) {
                    const double* c = pl[q] + base;
                    const double c0 = c[0], c1 = c[stride], c2 = c[2 * stride], c3 = c[3 * stride], c4 = c[4 * stride], c5 = c[5 * stride];
                    ol[q] = c2;
                    orr[q] = c3;
                    if (four) {
                        wl[q] = weno3z(c1, c2, c3, we);
                        wr[q] = weno3z(c4, c3, c2, we);
                        continue;
                    }
                    wl[q] = weno5z(c0, c1, c2, c3, c4, we);
                    wr[q] = weno5z(c5, c4, c3, c2, c1, we);
                }
                keep_positive(wl, ol, eos.p_inf);
                keep_positive(wr, orr, eos.p_inf);
                UL[f] = eos.prim_to_cons(wl);
                UR[f] = eos.prim_to_cons(wr);
            }
        }
        }
    };
    sweep(0, h.l, h.r);
    sweep(1, h.b, h.t);
    if (nz > 1) sweep(2, h.f, h.bk);
    if (h.fallback) {
        // positivity_fallback: a face next to a flagged cell takes the cell values (the faces of a boundary without halo keep their ghost
        // states). The pass is serial: the flagged set is small.
        const std::vector<char>& fb = *h.fallback;
        if (fb.size() != static_cast<size_t>(nx) * ny * nz) throw std::logic_error("positivity_fallback: the flagged set is not that of the mesh");
        const auto flagged = [&](int i, int j, int k) {
            // outside the domain along one axis: the other side of a periodic seam (wrap), the flag of the halo cell of an MPI interface
            // (same layout as the state halos in cell_state), or none (a physical ghost layer, a boundary without halo)
            if (i < 0 && !h.fallback_wrap[0]) return h.fallback_l && (*h.fallback_l)[(static_cast<size_t>(k) * ny + j) * dh + dh + i][0] != 0;
            if (i >= nx && !h.fallback_wrap[0]) return h.fallback_r && (*h.fallback_r)[(static_cast<size_t>(k) * ny + j) * dh + i - nx][0] != 0;
            if (j < 0 && !h.fallback_wrap[1]) return h.fallback_b && (*h.fallback_b)[(static_cast<size_t>(dh + j) * nz + k) * nx + i][0] != 0;
            if (j >= ny && !h.fallback_wrap[1]) return h.fallback_t && (*h.fallback_t)[(static_cast<size_t>(j - ny) * nz + k) * nx + i][0] != 0;
            if ((k < 0 || k >= nz) && !h.fallback_wrap[2]) return false;
            const auto fold = [](int c, int n) { return c < 0 ? c + n : (c >= n ? c - n : c); };
            return fb[m.cell(fold(i, nx), fold(j, ny), fold(k, nz))] != 0;
        };
        for (int axis = 0; axis < (nz > 1 ? 3 : 2); ++axis) {
            const bool lo = axis == 0 ? h.l != nullptr : (axis == 1 ? h.b != nullptr : h.f != nullptr);
            const bool hi = axis == 0 ? h.r != nullptr : (axis == 1 ? h.t != nullptr : h.bk != nullptr);
            const int n_a = axis == 0 ? nx : (axis == 1 ? ny : nz);
            const int ni = axis == 0 ? nx + 1 : nx, nj = axis == 1 ? ny + 1 : ny, nk = axis == 2 ? nz + 1 : nz;
            for (int k = 0; k < nk; ++k)
                for (int j = 0; j < nj; ++j)
                    for (int i = 0; i < ni; ++i) {
                        const int t = axis == 0 ? i : (axis == 1 ? j : k);
                        if (!((t > 0 && t < n_a) || (t == 0 && lo) || (t == n_a && hi))) continue;
                        const int ia = i - (axis == 0), ja = j - (axis == 1), ka = k - (axis == 2);
                        if (!flagged(ia, ja, ka) && !flagged(i, j, k)) continue;
                        const int f = axis == 0 ? m.xface(i, j, k) : (axis == 1 ? m.yface(i, j, k) : m.zface(i, j, k));
                        UL[f] = cell_state(ia, ja, ka);
                        UR[f] = cell_state(i, j, k);
                    }
        }
    }
}

void MusclReconstruction::reconstruct(FaceField& UL, FaceField& UR, const Field& U, int nx, int ny, const Halos& h) const {
    if (scheme_ != Reconstruction::Muscl) return reconstruct_weno(UL, UR, U, nx, ny, 1, h);
    constexpr int pad = kHaloDepth;
    const int PW = nx + 2 * pad;   // padded row width
    thread_local Field W_pad;      // scratch buffer, per thread
    W_pad.resize(static_cast<size_t>(ny + 2 * pad) * PW);
    Field& Wp = W_pad;

    // Primitive state padded by edge replication
#pragma omp parallel for schedule(static) if (nx * ny >= kOmpMinWork)
    for (int jj = 0; jj < ny + 2 * pad; ++jj) {
        const int j = std::min(std::max(jj - pad, 0), ny - 1);
        for (int ii = 0; ii < PW; ++ii) {
            const int i = std::min(std::max(ii - pad, 0), nx - 1);
            Wp[jj * PW + ii] = eos_.cons_to_prim(U[j * nx + i]);
        }
    }
    // MPI halos replace the edge padding
    if (h.b)
        for (int d = 0; d < pad; ++d)
            for (int i = 0; i < nx; ++i) Wp[d * PW + pad + i] = eos_.cons_to_prim((*h.b)[d * nx + i]);
    if (h.t)
        for (int d = 0; d < pad; ++d)
            for (int i = 0; i < nx; ++i) Wp[(ny + pad + d) * PW + pad + i] = eos_.cons_to_prim((*h.t)[d * nx + i]);
    if (h.l)
        for (int j = 0; j < ny; ++j)
            for (int d = 0; d < pad; ++d) Wp[(j + pad) * PW + d] = eos_.cons_to_prim((*h.l)[j * pad + d]);
    if (h.r)
        for (int j = 0; j < ny; ++j)
            for (int d = 0; d < pad; ++d) Wp[(j + pad) * PW + nx + pad + d] = eos_.cons_to_prim((*h.r)[j * pad + d]);

    const Limiter lim = lim_;
    const EOS& eos = eos_;
    auto roundtrip = [&](State& u) { u = eos.prim_to_cons(eos.cons_to_prim(u)); };

    // X-direction: face i of row j sits between cells i-1 and i (padded cols i+1, i+2)
#pragma omp parallel for schedule(static) if (nx * ny >= kOmpMinWork)
    for (int j = 0; j < ny; ++j) {
        const State* row = &Wp[(j + pad) * PW];
        for (int i = 0; i <= nx; ++i) {
            const int f = j * (nx + 1) + i;
            const bool upgrade = (i > 0 && i < nx) || (i == 0 && h.l) || (i == nx && h.r);
            if (!upgrade) {
                roundtrip(UL[f]);
                roundtrip(UR[f]);
                continue;
            }
            State wl, wr;
            for (int q = 0; q < kNVar; ++q) {
                const double c0 = row[i][q], c1 = row[i + 1][q], c2 = row[i + 2][q], c3 = row[i + 3][q];
                const double b = c2 - c1;
                wl[q] = c1 + 0.5 * apply_limiter(lim, c1 - c0, b);
                wr[q] = c2 - 0.5 * apply_limiter(lim, c3 - c2, b);
            }
            UL[f] = eos.prim_to_cons(wl);
            UR[f] = eos.prim_to_cons(wr);
        }
    }

    // Y-direction: face j of column i sits between cells j-1 and j (padded rows j+1, j+2)
    const int nxf = (nx + 1) * ny;
#pragma omp parallel for schedule(static) if (nx * ny >= kOmpMinWork)
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int f = nxf + j * nx + i;
            const bool upgrade = (j > 0 && j < ny) || (j == 0 && h.b) || (j == ny && h.t);
            if (!upgrade) {
                roundtrip(UL[f]);
                roundtrip(UR[f]);
                continue;
            }
            const int col = i + pad;
            State wl, wr;
            for (int q = 0; q < kNVar; ++q) {
                const double r0 = Wp[j * PW + col][q], r1 = Wp[(j + 1) * PW + col][q];
                const double r2 = Wp[(j + 2) * PW + col][q], r3 = Wp[(j + 3) * PW + col][q];
                const double b = r2 - r1;
                wl[q] = r1 + 0.5 * apply_limiter(lim, r1 - r0, b);
                wr[q] = r2 - 0.5 * apply_limiter(lim, r3 - r2, b);
            }
            UL[f] = eos.prim_to_cons(wl);
            UR[f] = eos.prim_to_cons(wr);
        }
    }
}

// 3-D MUSCL: the same limited reconstruction along x, y and z on a primitive
// state padded by 2 cells in every direction.  Halos (MPI or periodic) replace
// the padding on their side; layouts as documented in Halos.
void MusclReconstruction::reconstruct_3d(FaceField& UL, FaceField& UR, const Field& U, const Mesh& m, const Halos& h) const {
    if (scheme_ != Reconstruction::Muscl) return reconstruct_weno(UL, UR, U, m.nx, m.ny, m.nz, h);
    constexpr int pad = kHaloDepth;
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    const int PX = nx + 2 * pad, PY = ny + 2 * pad, PZ = nz + 2 * pad;
    thread_local Field W_pad;
    W_pad.resize(static_cast<size_t>(PZ) * PY * PX);
    Field& Wp = W_pad;
    auto P = [&](int ii, int jj, int kk) -> size_t { return (static_cast<size_t>(kk) * PY + jj) * PX + ii; };

#pragma omp parallel for schedule(static) if (nx * ny * nz >= kOmpMinWork)
    for (int kk = 0; kk < PZ; ++kk) {
        const int k = std::min(std::max(kk - pad, 0), nz - 1);
        for (int jj = 0; jj < PY; ++jj) {
            const int j = std::min(std::max(jj - pad, 0), ny - 1);
            for (int ii = 0; ii < PX; ++ii)
                Wp[P(ii, jj, kk)] = eos_.cons_to_prim(U[m.cell(std::min(std::max(ii - pad, 0), nx - 1), j, k)]);
        }
    }
    for (int k = 0; k < nz; ++k)
        for (int d = 0; d < pad; ++d) {
            if (h.b)
                for (int i = 0; i < nx; ++i)
                    Wp[P(i + pad, d, k + pad)] = eos_.cons_to_prim((*h.b)[(d * nz + k) * nx + i]);
            if (h.t)
                for (int i = 0; i < nx; ++i)
                    Wp[P(i + pad, ny + pad + d, k + pad)] = eos_.cons_to_prim((*h.t)[(d * nz + k) * nx + i]);
            if (h.l)
                for (int j = 0; j < ny; ++j)
                    Wp[P(d, j + pad, k + pad)] = eos_.cons_to_prim((*h.l)[(k * ny + j) * pad + d]);
            if (h.r)
                for (int j = 0; j < ny; ++j)
                    Wp[P(nx + pad + d, j + pad, k + pad)] = eos_.cons_to_prim((*h.r)[(k * ny + j) * pad + d]);
        }
    for (int d = 0; d < pad; ++d)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                if (h.f) Wp[P(i + pad, j + pad, d)] = eos_.cons_to_prim((*h.f)[(d * ny + j) * nx + i]);
                if (h.bk) Wp[P(i + pad, j + pad, nz + pad + d)] = eos_.cons_to_prim((*h.bk)[(d * ny + j) * nx + i]);
            }

    const Limiter lim = lim_;
    const EOS& eos = eos_;
    auto roundtrip = [&](State& u) { u = eos.prim_to_cons(eos.cons_to_prim(u)); };
    // Faces normal to `axis`: face t along the axis lies between cells t-1 and t,
    // i.e. padded positions t+1 and t+2 (stencil t .. t+3).
    auto sweep = [&](int axis, const Field* lo, const Field* hi) {
        const int n_a = axis == 0 ? nx : (axis == 1 ? ny : nz);
        const size_t stride = axis == 0 ? 1 : (axis == 1 ? static_cast<size_t>(PX) : static_cast<size_t>(PX) * PY);
        const int ni = axis == 0 ? nx + 1 : nx, nj = axis == 1 ? ny + 1 : ny, nk = axis == 2 ? nz + 1 : nz;
#pragma omp parallel for schedule(static) if (nx * ny * nz >= kOmpMinWork)
        for (int kj = 0; kj < nk * nj; ++kj) {
            const int j = kj % nj, k = kj / nj;
            for (int i = 0; i < ni; ++i) {
                const int t = axis == 0 ? i : (axis == 1 ? j : k);
                const int f = axis == 0 ? m.xface(i, j, k) : (axis == 1 ? m.yface(i, j, k) : m.zface(i, j, k));
                const bool upgrade = (t > 0 && t < n_a) || (t == 0 && lo) || (t == n_a && hi);
                if (!upgrade) {
                    roundtrip(UL[f]);
                    roundtrip(UR[f]);
                    continue;
                }
                const size_t base =
                    axis == 0 ? P(t, j + pad, k + pad) : (axis == 1 ? P(i + pad, t, k + pad) : P(i + pad, j + pad, t));
                State wl, wr;
                for (int q = 0; q < kNVar; ++q) {
                    const double c0 = Wp[base][q], c1 = Wp[base + stride][q];
                    const double c2 = Wp[base + 2 * stride][q], c3 = Wp[base + 3 * stride][q];
                    const double b = c2 - c1;
                    wl[q] = c1 + 0.5 * apply_limiter(lim, c1 - c0, b);
                    wr[q] = c2 - 0.5 * apply_limiter(lim, c3 - c2, b);
                }
                UL[f] = eos.prim_to_cons(wl);
                UR[f] = eos.prim_to_cons(wr);
            }
        }
    };
    sweep(0, h.l, h.r);
    sweep(1, h.b, h.t);
    sweep(2, h.f, h.bk);
}

// ---------------------------------------------------------------------------
// Fused reconstruction + Riemann solver on the uniform mesh (2-D when nz = 1, else 3-D)
// ---------------------------------------------------------------------------

namespace {

// What the line routine reads: the padded primitive state, the first-order states of the sides, the halos present. The grid is a tile of
// the mesh `m` (or all of it): nx, ny, nz are the tile's cells, `o` the mesh indices of its first one, and the padded arrays are the tile's.
struct FusedGrid {
    const RiemannSolver* riemann;
    const EOS* eos;
    Limiter lim;
    const double* Wp;      // padded primitive state, one plane per variable (MUSCL); null for the first-order scheme
    size_t plane;          // size of a plane of Wp
    const Field* U;        // cell states (first order)
    const FaceField* UL;
    const FaceField* UR;
    const Mesh* m;
    int nx, ny, nz, PX, PY, pad, zp;
    int o[3];
    bool inner_lo[3];              // the low side of the axis lies inside the mesh (another tile, which keeps the fluxes there)
    bool halo_lo[3], halo_hi[3];   // cells on the low / high side of the axis: a halo, or the mesh beyond the tile
    int weno;                // 0 MUSCL (or first order), 5 WENO5-Z (the states come from weno_line_states)
    double weno_eps;         // relative regularisation of the WENO smoothness indicators
    const char* solid;       // WENO5-Z with an immersed body: the solid cells on the padded layout (null: none)
    const unsigned char* ovr;   // the cut-cell wall (FaceOverride): per face, its given sides (bits 0, 1) and whether its flux is kept (bit 2)
    State* Fkeep;               // ... where the kept fluxes go
    const char* keep;           // per cell of the mesh: its residual is wanted; the speed of a face between two others does not count (null: all are)
    size_t P(int ii, int jj, int kk) const { return (static_cast<size_t>(kk) * PY + jj) * PX + ii; }
};

constexpr int kFusedChunk = 256;
struct FusedScratch {
    int ax[kFusedChunk];
    double sm[kFusedChunk];
    State ul[kFusedChunk], ur[kFusedChunk];   // first order: the states on both sides of the faces of a chunk
};

// The conservative WENO5-Z states of cnt consecutive faces of a line (the cells of face k at base + k + s * stride of the padded
// planes): the vector kernels for runs of four, the scalar functions for the rest and for the faces with a solid cell among their six (the
// four-cell stencil), exactly what MusclReconstruction::reconstruct_weno does.
void weno_line_states(const FusedGrid& g, size_t base, size_t stride, int cnt, State* UL, State* UR) {
    int done = 0;
#ifdef FV_SIMD
    if (detail::simd_available()) {
        const double* pl[kNVar];
        for (int q = 0; q < kNVar; ++q) pl[q] = g.Wp + q * g.plane;
        done = cnt & ~3;
        if (done > 0) detail::weno5_line_simd(*g.eos, g.weno_eps, pl, base, stride, done, UL, UR);
        if (done > 0 && done < cnt) {   // the last faces with a full vector: the ones it repeats get the same bits
            const int k = cnt - 4;
            detail::weno5_line_simd(*g.eos, g.weno_eps, pl, base + static_cast<size_t>(k), stride, 4, UL + k, UR + k);
            done = cnt;
        }
    }
#endif
    for (int k = 0; k < cnt; ++k) {
        const size_t b = base + static_cast<size_t>(k);
        bool four = false;
        if (g.solid)
            for (int s = 0; s < 6; ++s) four = four || g.solid[b + s * stride] != 0;
        if (!four && k < done) continue;
        State wl, wr, ol, orr;
        for (int q = 0; q < kNVar; ++q) {
            const double* c = g.Wp + q * g.plane + b;
            const double c0 = c[0], c1 = c[stride], c2 = c[2 * stride], c3 = c[3 * stride], c4 = c[4 * stride], c5 = c[5 * stride];
            ol[q] = c2;
            orr[q] = c3;
            if (four) {
                wl[q] = weno3z(c1, c2, c3, g.weno_eps);
                wr[q] = weno3z(c4, c3, c2, g.weno_eps);
                continue;
            }
            wl[q] = weno5z(c0, c1, c2, c3, c4, g.weno_eps);
            wr[q] = weno5z(c5, c4, c3, c2, c1, g.weno_eps);
        }
        keep_positive(wl, ol, g.eos->p_inf);
        keep_positive(wr, orr, g.eos->p_inf);
        UL[k] = g.eos->prim_to_cons(wl);
        UR[k] = g.eos->prim_to_cons(wr);
    }
}

// The fluxes of the faces of one line normal to `axis`, written to F_line[i]; `local` receives the largest wave speed.
// A line is: for axis 0 the x faces i = 0..nx of row (j, k); for axis 1 the y faces i = 0..nx-1 at face index j along y of plane
// k; for axis 2 the z faces i = 0..nx-1 of row j at face index k along z. Faces with a full four-cell stencil are reconstructed
// and solved together; the faces of a side without a halo take the first-order states through the conservative-primitive round
// trip. Face t along the axis lies between the cells t-1 and t, padded positions t+1 and t+2 (stencil t .. t+3).
void fused_line(const FusedGrid& g, int axis, int j, int k, State* F_line, double& local, FusedScratch& s, bool keep = true) {
    const int nx = g.nx, ny = g.ny, nz = g.nz, pad = g.pad, zp = g.zp;
    const int mi = g.o[0], mj = g.o[1] + j, mk = g.o[2] + k;   // the mesh indices of the line
    const int f0 = axis == 0 ? g.m->xface(mi, mj, mk) : (axis == 1 ? g.m->yface(mi, mj, mk) : g.m->zface(mi, mj, mk));
    // the cut-cell wall's states of the faces of a chunk, in place of the computed ones
    const auto given = [&](int i0, int cnt) {
        for (int c = 0; c < cnt; ++c) {
            const unsigned char b = g.ovr[f0 + i0 + c];
            if (b & 1) s.ul[c] = (*g.UL)[static_cast<size_t>(f0 + i0 + c)];
            if (b & 2) s.ur[c] = (*g.UR)[static_cast<size_t>(f0 + i0 + c)];
        }
    };
    // the speed of a face between two cells whose residual is dropped does not count
    const auto wanted = [&](int i0, int cnt) {
        if (!g.keep) return;
        const char* const right = g.keep + g.m->cell(mi + i0, mj, mk);
        const char* const left = right - (axis == 0 ? 1 : (axis == 1 ? g.m->nx : g.m->nx * g.m->ny));
        for (int c = 0; c < cnt; ++c)
            if (!left[c] && !right[c]) s.sm[c] = 0.0;
    };
    const int n_a = axis == 0 ? nx : (axis == 1 ? ny : nz);
    const size_t stride = axis == 0 ? 1 : (axis == 1 ? static_cast<size_t>(g.PX) : static_cast<size_t>(g.PX) * g.PY);
    const int ni = axis == 0 ? nx + 1 : nx;
    const int t_line = axis == 0 ? -1 : (axis == 1 ? j : k);
    int first = 0, last = ni - 1;   // faces of the line that have a full stencil
    if (axis == 0) {
        first = g.halo_lo[0] ? 0 : 1;
        last = g.halo_hi[0] ? nx : nx - 1;
    } else if (!((t_line > 0 && t_line < n_a) || (t_line == 0 && g.halo_lo[axis]) || (t_line == n_a && g.halo_hi[axis]))) {
        first = 1;
        last = 0;   // the whole line is a side
    }
    for (int i0 = first; g.Wp == nullptr && i0 <= last; i0 += kFusedChunk) {
        const int cnt = std::min(kFusedChunk, last - i0 + 1);
        const Field& Uc = *g.U;
        for (int c = 0; c < cnt; ++c) {
            const int cr = g.m->cell(mi + i0 + c, mj, mk);
            const int cl = axis == 0 ? cr - 1 : (axis == 1 ? cr - g.m->nx : cr - g.m->nx * g.m->ny);
            s.ul[c] = Uc[cl];
            s.ur[c] = Uc[cr];
            s.ax[c] = axis;
        }
        if (g.ovr) given(i0, cnt);
        g.riemann->face_flux_batch(s.ul, s.ur, s.ax, cnt, F_line + i0, s.sm);
        wanted(i0, cnt);
        for (int c = 0; c < cnt; ++c)
            if (s.sm[c] > local) local = s.sm[c];
    }
    for (int i0 = first; g.Wp != nullptr && i0 <= last; i0 += kFusedChunk) {
        const int cnt = std::min(kFusedChunk, last - i0 + 1);
        // face i of the line has its stencil at base + i + p * stride: the faces of a chunk are consecutive in memory
        const size_t base = axis == 0 ? g.P(i0, j + pad, k + zp)
                                      : (axis == 1 ? g.P(i0 + pad, t_line, k + zp) : g.P(i0 + pad, j + pad, t_line));
        if (g.weno) {
            weno_line_states(g, base, stride, cnt, s.ul, s.ur);
            for (int c = 0; c < cnt; ++c) s.ax[c] = axis;
            if (g.ovr) given(i0, cnt);
            g.riemann->face_flux_batch(s.ul, s.ur, s.ax, cnt, F_line + i0, s.sm);
        } else {
            g.riemann->muscl_line_flux_batch(g.lim, g.Wp, g.plane, base, stride, axis, cnt, F_line + i0, s.sm, nz == 1);
            for (int c = 0; g.ovr && c < cnt; ++c) {   // a face with a given side: solved again from its states (its speed too)
                const unsigned char b = g.ovr[f0 + i0 + c];
                if (!(b & 3)) continue;
                State wl, wr;
                muscl_face_states(g.lim, g.Wp, g.plane, base + static_cast<size_t>(c), stride, nz == 1, wl, wr);
                const State ul = (b & 1) ? (*g.UL)[static_cast<size_t>(f0 + i0 + c)] : g.eos->prim_to_cons(wl);
                const State ur = (b & 2) ? (*g.UR)[static_cast<size_t>(f0 + i0 + c)] : g.eos->prim_to_cons(wr);
                F_line[i0 + c] = g.riemann->face_flux(ul, ur, axis, s.sm[c]);
            }
        }
        wanted(i0, cnt);
        for (int c = 0; c < cnt; ++c)
            if (s.sm[c] > local) local = s.sm[c];
    }
    // the faces of the sides: first-order ghost states through the round trip, then the Riemann solver (a side the cut-cell wall gives is
    // taken as it is, as the two passes take it after the reconstruction)
    for (int i = 0; i < ni; ++i) {
        if (i >= first && i <= last) {
            i = last;   // skip the reconstructed run
            continue;
        }
        State ul = (*g.UL)[f0 + i], ur = (*g.UR)[f0 + i];
        const unsigned char b = g.ovr ? g.ovr[f0 + i] : 0;
        if (g.Wp != nullptr) {
            if (!(b & 1)) ul = g.eos->prim_to_cons(g.eos->cons_to_prim(ul));
            if (!(b & 2)) ur = g.eos->prim_to_cons(g.eos->cons_to_prim(ur));
        }
        double sp = 0.0;
        F_line[i] = g.riemann->face_flux(ul, ur, axis, sp);
        if (sp > local) local = sp;
    }
    if (g.ovr && keep)   // the fluxes the wall reads (the first x face of a tile inside the mesh: the tile on its left keeps it)
        for (int i = axis == 0 && g.inner_lo[0] ? 1 : 0; i < ni; ++i)
            if (g.ovr[f0 + i] & 4) g.Fkeep[f0 + i] = F_line[i];
}

// The primitive state padded by `pad` cells (edge replication; halos, `pad` deep, replace it where present). The layouts of Halos reduce to
// the 2-D ones when nz = 1. The cells of the rows of the domain are converted by the vector kernel where the CPU has it.
void pad_primitives(const EOS& eos, const Field& U, const Mesh& m, const Halos& h, std::vector<double>& Wp, int& PX, int& PY, int& zp,
                    int pad, bool prim = true) {
    const auto conv = [&](const State& u) { return prim ? eos.cons_to_prim(u) : u; };
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    const bool three_d = nz > 1;
    zp = three_d ? pad : 0;   // padding along z (none in 2-D)
    PX = nx + 2 * pad;
    PY = ny + 2 * pad;
    const int PZ = nz + 2 * zp;
    const size_t plane = static_cast<size_t>(PZ) * PY * PX;
    Wp.resize(5 * plane);
    const auto put = [&](size_t idx, const State& w) {
        for (int q = 0; q < kNVar; ++q) Wp[q * plane + idx] = w[q];
    };
    const auto P = [&](int ii, int jj, int kk) -> size_t { return (static_cast<size_t>(kk) * PY + jj) * PX + ii; };
#pragma omp parallel for schedule(static) if (nx * ny * nz >= kOmpMinWork)
    for (int kj = 0; kj < PZ * PY; ++kj) {   // rows of the padded array (in 2-D, PZ = 1: the rows themselves)
        const int kk = kj / PY, jj = kj % PY;
        const int k = std::min(std::max(kk - zp, 0), nz - 1);
        const int j = std::min(std::max(jj - pad, 0), ny - 1);
        int iv = 0;   // the cells of the row that the vector kernel converts
#ifdef FV_SIMD
        if (prim && detail::simd_available() && jj >= pad && jj < pad + ny && kk >= zp && kk < zp + nz) {
            iv = nx & ~3;
            double* o[kNVar];
            for (int q = 0; q < kNVar; ++q) o[q] = Wp.data() + q * plane + P(pad, jj, kk);
            detail::cons_to_prim_planes_simd(eos, &U[m.cell(0, j, k)], iv, o);
        }
#endif
        for (int ii = 0; ii < PX; ++ii) {
            if (ii >= pad && ii < pad + iv) continue;
            put(P(ii, jj, kk), conv(U[m.cell(std::min(std::max(ii - pad, 0), nx - 1), j, k)]));
        }
    }
    for (int k = 0; k < nz; ++k)
        for (int d = 0; d < pad; ++d) {
            if (h.b)
                for (int i = 0; i < nx; ++i) put(P(i + pad, d, k + zp), conv((*h.b)[(d * nz + k) * nx + i]));
            if (h.t)
                for (int i = 0; i < nx; ++i)
                    put(P(i + pad, ny + pad + d, k + zp), conv((*h.t)[(d * nz + k) * nx + i]));
            if (h.l)
                for (int j = 0; j < ny; ++j) put(P(d, j + pad, k + zp), conv((*h.l)[(k * ny + j) * pad + d]));
            if (h.r)
                for (int j = 0; j < ny; ++j)
                    put(P(nx + pad + d, j + pad, k + zp), conv((*h.r)[(k * ny + j) * pad + d]));
        }
    if (three_d)
        for (int d = 0; d < pad; ++d)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    if (h.f) put(P(i + pad, j + pad, d), conv((*h.f)[(d * ny + j) * nx + i]));
                    if (h.bk) put(P(i + pad, j + pad, nz + pad + d), conv((*h.bk)[(d * ny + j) * nx + i]));
                }
}

// The flag of cell (i, j, k), which may lie outside the mesh, for WENO5-Z with an immersed body (Halos::narrow): a cell outside is solid if
// the cell it replicates or the cell a periodic wrap puts there is, as reconstruct_weno has it.
struct SolidCells {
    const Halos& h;
    const Mesh& m;
    SolidCells(const Halos& halos, const Mesh& mesh) : h(halos), m(mesh) {
        if (h.narrow->size() != static_cast<size_t>(m.num_cells())) throw std::logic_error("WENO5-Z: the solid mask is not that of the mesh");
    }
    char operator()(int i, int j, int k) const {
        const int nx = m.nx, ny = m.ny, nz = m.nz;
        const std::vector<char>& solid = *h.narrow;
        if (i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz) return solid[m.cell(i, j, k)] != 0;
        const int hs = solid_in_halo(h, nx, ny, nz, i, j, k);
        if (hs >= 0) return static_cast<char>(hs);
        const auto clampi = [](int c, int n) { return c < 0 ? 0 : (c >= n ? n - 1 : c); };
        const auto wrapi = [](int c, int n) { return ((c % n) + n) % n; };
        const bool cut_x = h.narrow_l || h.narrow_r, cut_y = h.narrow_b || h.narrow_t;   // (strips are not wrapped, as in reconstruct_weno)
        return solid[m.cell(clampi(i, nx), clampi(j, ny), clampi(k, nz))] != 0 ||
               solid[m.cell(cut_x ? clampi(i, nx) : wrapi(i, nx), cut_y ? clampi(j, ny) : wrapi(j, ny), wrapi(k, nz))] != 0;
    }
};

// The grid of the whole mesh for a reconstruction `scheme` (3 cells of padding for WENO5-Z, else 2), without its padded arrays.
FusedGrid make_grid(const RiemannSolver& riemann, const EOS& eos, Limiter lim, Reconstruction scheme, double weno_eps, const FaceField& UL,
                    const FaceField& UR, const Mesh& m, const Halos& h) {
    FusedGrid g{};
    g.weno = scheme == Reconstruction::Weno5 ? 5 : 0;
    g.pad = g.weno ? 3 : kHaloDepth;
    if ((h.l || h.r || h.b || h.t || h.f || h.bk) && h.depth < g.pad)
        throw std::logic_error(g.pad == 3 ? "WENO5-Z needs halos three cells deep" : "the reconstruction needs halos two cells deep");
    g.weno_eps = weno_eps;
    g.riemann = &riemann;
    g.eos = &eos;
    g.lim = lim;
    g.UL = &UL;
    g.UR = &UR;
    g.m = &m;
    g.nx = m.nx;
    g.ny = m.ny;
    g.nz = m.nz;
    const bool lo[3] = {h.l != nullptr, h.b != nullptr, h.f != nullptr}, hi[3] = {h.r != nullptr, h.t != nullptr, h.bk != nullptr};
    std::copy(lo, lo + 3, g.halo_lo);
    std::copy(hi, hi + 3, g.halo_hi);
    return g;
}

// A tile of the mesh: the cells [lo, hi) of each axis.
struct TileBox {
    int lo[3], hi[3];
};

// The grid of the tile `b` of the grid `g` of the whole mesh.
FusedGrid tile_grid(const FusedGrid& g, const TileBox& b) {
    FusedGrid t = g;
    const int n[3] = {g.m->nx, g.m->ny, g.m->nz};
    t.nx = b.hi[0] - b.lo[0];
    t.ny = b.hi[1] - b.lo[1];
    t.nz = b.hi[2] - b.lo[2];
    for (int d = 0; d < 3; ++d) {
        t.o[d] = b.lo[d];
        t.inner_lo[d] = b.lo[d] > 0;
        t.halo_lo[d] = t.inner_lo[d] || g.halo_lo[d];
        t.halo_hi[d] = b.hi[d] < n[d] || g.halo_hi[d];
    }
    return t;
}

// The primitive state of a tile and of the `pad` cells beyond each of its faces, read from U and the halos; past a side without a halo the
// last cell is repeated (as pad_primitives does for the whole mesh). The edges and corners of the padding are not set: no line reads them.
void pad_tile(FusedGrid& g, const Field& U, const Halos& h, const SolidCells* solid, std::vector<double>& Wp, std::vector<char>& Sp) {
    const Mesh& m = *g.m;
    const EOS& eos = *g.eos;
    const int pad = g.pad, nx = m.nx, ny = m.ny, nz = m.nz;
    g.zp = nz > 1 ? pad : 0;
    g.PX = g.nx + 2 * pad;
    g.PY = g.ny + 2 * pad;
    g.plane = static_cast<size_t>(g.nz + 2 * g.zp) * g.PY * g.PX;
    Wp.resize(5 * g.plane);
    if (solid) Sp.resize(g.plane);
    g.Wp = Wp.data();
    g.solid = solid ? Sp.data() : nullptr;
    const auto put = [&](size_t at, const State& u) {
        const State w = eos.cons_to_prim(u);
        for (int q = 0; q < kNVar; ++q) Wp[q * g.plane + at] = w[q];
    };
    // n cells from `u` on, to the padded positions from `at` on
    const auto run = [&](const State* u, int n, size_t at) {
#ifdef FV_SIMD
        if (n >= 4 && detail::simd_available()) {
            const auto cells = [&](int first, int count) {
                double* out[kNVar];
                for (int q = 0; q < kNVar; ++q) out[q] = Wp.data() + q * g.plane + at + first;
                detail::cons_to_prim_planes_simd(eos, u + first, count, out);
            };
            cells(0, n & ~3);
            if (n & 3) cells(n - 4, 4);
            return;
        }
#endif
        for (int c = 0; c < n; ++c) put(at + static_cast<size_t>(c), u[c]);
    };
    for (int kt = -g.zp; kt < g.nz + g.zp; ++kt)
        for (int jt = -pad; jt < g.ny + pad; ++jt) {
            const bool beside = jt < 0 || jt >= g.ny, over = kt < 0 || kt >= g.nz;
            if (beside && over) continue;
            const int j = g.o[1] + jt, k = g.o[2] + kt, ex = beside || over ? 0 : pad;   // (rows beyond the tile: only its own columns are read)
            const int i0 = g.o[0] - ex, i1 = g.o[0] + g.nx + ex;
            const size_t row = g.P(pad - ex, jt + pad, kt + g.zp);   // the position of cell i0
            if (solid)
                for (int i = i0; i < i1; ++i) Sp[row + static_cast<size_t>(i - i0)] = (*solid)(i, j, k);
            const State* src;
            if (j < 0 && h.b) src = &(*h.b)[(static_cast<size_t>(j + pad) * nz + k) * nx];
            else if (j >= ny && h.t) src = &(*h.t)[(static_cast<size_t>(j - ny) * nz + k) * nx];
            else if (k < 0 && h.f) src = &(*h.f)[(static_cast<size_t>(k + pad) * ny + j) * nx];
            else if (k >= nz && h.bk) src = &(*h.bk)[(static_cast<size_t>(k - nz) * ny + j) * nx];
            else src = &U[m.cell(0, std::min(std::max(j, 0), ny - 1), std::min(std::max(k, 0), nz - 1))];
            const int a = std::max(i0, 0), b = std::min(i1, nx);
            for (int i = i0; i < a; ++i) put(row + static_cast<size_t>(i - i0), h.l ? (*h.l)[(static_cast<size_t>(k) * ny + j) * pad + i + pad] : src[0]);
            run(src + a, b - a, row + static_cast<size_t>(a - i0));
            for (int i = b; i < i1; ++i) put(row + static_cast<size_t>(i - i0), h.r ? (*h.r)[(static_cast<size_t>(k) * ny + j) * pad + i - nx] : src[nx - 1]);
        }
}

// The tiles of a mesh, in the order of its rows. Edge: the largest of 64, 32, 16, 8 cells (3-D: 32, 16, 8, 4) that shares out evenly, the
// fullest thread at most a tenth above the mean, else the one that comes closest. A remainder of less than half an edge goes to the last
// tile. `edge` > 0 fixes it (tests).
std::vector<TileBox> mesh_tiles(const Mesh& m, int threads, int edge) {
    const int n[3] = {m.nx, m.ny, m.nz};
    const auto along = [&](int d, int e) { return std::max(1, (n[d] + e / 2) / e); };
    if (edge <= 0) {
        double best = 0.0;
        for (int e = m.is3d() ? 32 : 64, t = 0; t < 4; ++t, e /= 2) {
            const long long count = static_cast<long long>(along(0, e)) * along(1, e) * along(2, e);
            const double excess = static_cast<double>((count + threads - 1) / threads * threads) / static_cast<double>(count);
            if (edge <= 0 || excess < best) {
                best = excess;
                edge = e;
            }
            if (excess <= 1.1) break;
        }
    }
    const int c[3] = {along(0, edge), along(1, edge), along(2, edge)};
    std::vector<TileBox> tiles;
    tiles.reserve(static_cast<size_t>(c[0]) * c[1] * c[2]);
    for (int k = 0; k < c[2]; ++k)
        for (int j = 0; j < c[1]; ++j)
            for (int i = 0; i < c[0]; ++i) {
                const int at[3] = {i, j, k};
                TileBox b;
                for (int d = 0; d < 3; ++d) {
                    b.lo[d] = at[d] * edge;
                    b.hi[d] = at[d] + 1 == c[d] ? n[d] : b.lo[d] + edge;
                }
                tiles.push_back(b);
            }
    return tiles;
}

int sweep_threads(const Mesh& m) {
#ifdef _OPENMP
    if (m.num_cells() >= kOmpMinWork) return omp_get_max_threads();
#endif
    (void)m;
    return 1;
}
}   // namespace

double MusclReconstruction::muscl_fluxes(const RiemannSolver& riemann, const FaceField& UL, const FaceField& UR, const Field& U,
                                         const Mesh& m, const Halos& h, Field& F) const {
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    thread_local std::vector<double> W_pad;
    thread_local std::vector<char> S_pad;
    int PX, PY, zp;
    FusedGrid g = make_grid(riemann, eos_, lim_, scheme_, weno_eps_, UL, UR, m, h);
    pad_primitives(eos_, U, m, h, W_pad, PX, PY, zp, g.pad);
    F.resize(m.num_faces());
    g.Wp = W_pad.data();
    g.plane = W_pad.size() / 5;
    g.PX = PX;
    g.PY = PY;
    g.zp = zp;
    if (g.weno && h.narrow) {
        const SolidCells solid(h, m);
        S_pad.resize(g.plane);
        for (int kk = 0; kk < nz + 2 * zp; ++kk)
            for (int jj = 0; jj < PY; ++jj)
                for (int ii = 0; ii < PX; ++ii) S_pad[g.P(ii, jj, kk)] = solid(ii - g.pad, jj - g.pad, kk - zp);
        g.solid = S_pad.data();
    }
    double smax_all = 0.0;
#pragma omp parallel if (nx * ny * nz >= kOmpMinWork)
    {
        double local = 0.0;
        FusedScratch scratch;
#pragma omp for schedule(static) nowait
        for (int kj = 0; kj < ny * nz; ++kj) {   // x lines
            const int j = kj % ny, k = kj / ny;
            fused_line(g, 0, j, k, &F[m.xface(0, j, k)], local, scratch);
        }
#pragma omp for schedule(static) nowait
        for (int kj = 0; kj < (ny + 1) * nz; ++kj) {   // y lines
            const int j = kj % (ny + 1), k = kj / (ny + 1);
            fused_line(g, 1, j, k, &F[m.yface(0, j, k)], local, scratch);
        }
        if (nz > 1) {
#pragma omp for schedule(static) nowait
            for (int kj = 0; kj < ny * (nz + 1); ++kj) {   // z lines
                const int j = kj % ny, k = kj / ny;
                fused_line(g, 2, j, k, &F[m.zface(0, j, k)], local, scratch);
            }
        }
#pragma omp critical(fv_muscl_fluxes_max)
        if (local > smax_all) smax_all = local;
    }
    return smax_all;
}

namespace {

// The cut-cell wall's overrides on a grid: the face bits, and the kept fluxes' field sized to the mesh's faces.
void set_override(FusedGrid& g, const FaceOverride* ov, const Mesh& m) {
    if (!ov || !ov->bits) return;
    if (ov->bits->size() != static_cast<size_t>(m.num_faces()) || !ov->F) throw std::logic_error("FaceOverride: not the mesh's faces");
    ov->F->resize(static_cast<size_t>(m.num_faces()));
    g.ovr = ov->bits->data();
    g.Fkeep = ov->F->data();
}

// The convective residual of the cells of a tile. The faces between two cells are solved once in the tile: the fluxes of the upper faces of
// a row (3-D: of a plane too) are the lower ones of the next; a face shared by two tiles is solved by both (the same bits). `local`
// receives the largest wave speed.
void fused_tile(const FusedGrid& g, Field& R, double& local, FusedScratch& scratch) {
    const Mesh& m = *g.m;
    const int nx = g.nx, ny = g.ny, nz = g.nz;
    thread_local std::vector<State> fx, below, above, zlow, zhigh;   // kept between calls (every line is written before it is read)
    fx.resize(static_cast<size_t>(nx) + 1);
    below.resize(static_cast<size_t>(nx));
    above.resize(static_cast<size_t>(nx));
    if (!m.is3d()) {
        const double inv_area = 1.0 / m.cell_area(), dxl = m.dx, dyl = m.dy;
        fused_line(g, 1, 0, 0, below.data(), local, scratch, !g.inner_lo[1]);
        for (int j = 0; j < ny; ++j) {
            fused_line(g, 0, j, 0, fx.data(), local, scratch);
            fused_line(g, 1, j + 1, 0, above.data(), local, scratch);
            State* const row = &R[m.cell(g.o[0], g.o[1] + j, 0)];
            for (int i = 0; i < nx; ++i) {
                const State &fl = fx[i], &fr = fx[i + 1], &fb = below[i], &ft = above[i];
                for (int q = 0; q < kNVar; ++q)
                    row[i][q] = ((0.0 - (fr[q] * dyl - fl[q] * dyl)) - (ft[q] * dxl - fb[q] * dxl)) * inv_area;
            }
            below.swap(above);
        }
        return;
    }
    const double Ax = m.face_area(0), Ay = m.face_area(1), Az = m.face_area(2), inv_vol = 1.0 / m.cell_volume();
    zlow.resize(static_cast<size_t>(nx) * ny);
    zhigh.resize(zlow.size());
    for (int j = 0; j < ny; ++j) fused_line(g, 2, j, 0, &zlow[static_cast<size_t>(j) * nx], local, scratch, !g.inner_lo[2]);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) fused_line(g, 2, j, k + 1, &zhigh[static_cast<size_t>(j) * nx], local, scratch);
        fused_line(g, 1, 0, k, below.data(), local, scratch, !g.inner_lo[1]);
        for (int j = 0; j < ny; ++j) {
            fused_line(g, 0, j, k, fx.data(), local, scratch);
            fused_line(g, 1, j + 1, k, above.data(), local, scratch);
            State* const row = &R[m.cell(g.o[0], g.o[1] + j, g.o[2] + k)];
            const State *front = &zlow[static_cast<size_t>(j) * nx], *back = &zhigh[static_cast<size_t>(j) * nx];
            for (int i = 0; i < nx; ++i) {
                const State &fl = fx[i], &fr = fx[i + 1], &fb = below[i], &ft = above[i], &ff = front[i], &fk = back[i];
                for (int q = 0; q < kNVar; ++q)
                    row[i][q] = (((0.0 - (fr[q] * Ax - fl[q] * Ax)) - (ft[q] * Ay - fb[q] * Ay)) - (fk[q] * Az - ff[q] * Az)) * inv_vol;
            }
            below.swap(above);
        }
        zlow.swap(zhigh);
    }
}

// The residual of the whole mesh over `tiles`; `h`: the halos of a reconstruction, null for the first-order scheme.
double fused_residual(const FusedGrid& g, const std::vector<TileBox>& tiles, int threads, const Field& U, const Halos* h, Field& R) {
    R.resize(U.size());
    std::unique_ptr<SolidCells> solid;
    if (h && g.weno && h->narrow) solid = std::make_unique<SolidCells>(*h, *g.m);
    double smax_all = 0.0;
#pragma omp parallel if (threads > 1)
    {
        double local = 0.0;
        FusedScratch scratch;
        thread_local std::vector<double> W;
        thread_local std::vector<char> S;
#pragma omp for schedule(static) nowait
        for (int t = 0; t < static_cast<int>(tiles.size()); ++t) {
            FusedGrid tile = tile_grid(g, tiles[static_cast<size_t>(t)]);
            if (h) pad_tile(tile, U, *h, solid.get(), W, S);
            fused_tile(tile, R, local, scratch);
        }
#pragma omp critical(fv_fused_residual_max)
        if (local > smax_all) smax_all = local;
    }
    return smax_all;
}

}   // namespace

double MusclReconstruction::muscl_residual(const RiemannSolver& riemann, const FaceField& UL, const FaceField& UR, const Field& U, const Mesh& m,
                                           const Halos& h, Field& R, const FaceOverride* ov, int tile) const {
    FusedGrid g = make_grid(riemann, eos_, lim_, scheme_, weno_eps_, UL, UR, m, h);
    set_override(g, ov, m);
    const int threads = sweep_threads(m);
    return fused_residual(g, mesh_tiles(m, threads, tile), threads, U, &h, R);
}

double MusclReconstruction::block_residual(const RiemannSolver& riemann, const Field& U, const Mesh& m, Field& R, const char* keep) const {
    static const FaceField no_sides;   // (no face of the tile lies on a side)
    FusedGrid g = make_grid(riemann, eos_, lim_, scheme_, weno_eps_, no_sides, no_sides, m, Halos{});
    g.keep = keep;
    const int p = g.pad, pz = m.is3d() ? p : 0;
    FusedGrid tile = tile_grid(g, {{p, p, pz}, {m.nx - p, m.ny - p, m.nz - pz}});
    thread_local std::vector<double> W;
    thread_local std::vector<char> S;
    FusedScratch scratch;
    pad_tile(tile, U, Halos{}, nullptr, W, S);
    double local = 0.0;
    fused_tile(tile, R, local, scratch);
    return local;
}

double RiemannSolver::block_residual(const Field& U, const Mesh& m, Field& R, const char* keep) const {
    static const FaceField no_sides;
    FusedGrid g = make_grid(*this, eos_, Limiter::Minmod, Reconstruction::Muscl, 0.0, no_sides, no_sides, m, Halos{});
    g.U = &U;
    g.keep = keep;
    const int p = g.pad, pz = m.is3d() ? p : 0;
    const FusedGrid tile = tile_grid(g, {{p, p, pz}, {m.nx - p, m.ny - p, m.nz - pz}});
    FusedScratch scratch;
    double local = 0.0;
    fused_tile(tile, R, local, scratch);
    return local;
}

double RiemannSolver::first_order_residual_2d(const FaceField& UL, const FaceField& UR, const Field& U, const Mesh& m, Field& R,
                                              const FaceOverride* ov) const {
    FusedGrid g = make_grid(*this, eos_, Limiter::Minmod, Reconstruction::Muscl, 0.0, UL, UR, m, Halos{});
    g.U = &U;
    set_override(g, ov, m);
    // no padded state to keep in the caches: a block of whole rows per thread
    const int threads = sweep_threads(m), blocks = std::min(threads, m.ny);
    std::vector<TileBox> rows;
    for (int b = 0; b < blocks; ++b)
        rows.push_back({{0, static_cast<int>(static_cast<long long>(m.ny) * b / blocks), 0}, {m.nx, static_cast<int>(static_cast<long long>(m.ny) * (b + 1) / blocks), 1}});
    return fused_residual(g, rows, threads, U, nullptr, R);
}

namespace {
std::vector<double>& conserved_scratch() {
    thread_local std::vector<double> w;
    return w;
}

// The WENO5-Z reconstruction of the conserved cell averages, one line of faces at a time (shared by reconstruct_conserved, which fills
// UL / UR, and the fused fourth-order residual, which keeps a few lines). The padded primitive copy is made once, by the thread that builds this.
struct ConservedLines {
    int pad, PX, PY, zp, nx, ny, nz;
    int beyond = 0;   // the lines across the y and z faces go this many cells beyond the first and the last (a block)
    double we, g1, gp;
    const double* pl[kNVar];
    const double* cell_p = nullptr;   // the pressures of the cells (for the vector kernel)
    bool vec;

    ConservedLines(const EOS& eos, Reconstruction scheme, double weno_eps, const Field& U, const Mesh& m, const Halos& h)
        : pad(3), nx(m.nx), ny(m.ny), nz(m.nz), we(weno_eps) {
        (void)scheme;
        if ((h.l || h.r || h.b || h.t || h.f || h.bk) && h.depth < pad)
            throw std::logic_error("WENO5-Z needs halos three cells deep");
        std::vector<double>& Wp = conserved_scratch();
        pad_primitives(eos, U, m, h, Wp, PX, PY, zp, pad, false);
        start(eos, Wp);
    }

    // A block of the adaptive mesh, whose outer three cells are the padding of the others.
    ConservedLines(const EOS& eos, double weno_eps, const Field& U, const Mesh& block)
        : pad(3), PX(block.nx), PY(block.ny), zp(block.is3d() ? 3 : 0), nx(block.nx - 6), ny(block.ny - 6), nz(block.nz - 2 * zp), beyond(2), we(weno_eps) {
        std::vector<double>& Wp = conserved_scratch();
        const size_t cells = static_cast<size_t>(block.num_cells());
        Wp.resize(5 * cells);
        for (int q = 0; q < kNVar; ++q) {
            double* const out = Wp.data() + static_cast<size_t>(q) * cells;
            for (size_t i = 0; i < cells; ++i) out[i] = U[i][static_cast<size_t>(q)];
        }
        start(eos, Wp);
    }

    void start(const EOS& eos, const std::vector<double>& Wp) {
        const size_t plane = Wp.size() / 5;
        const double* const W = Wp.data();
        for (int q = 0; q < kNVar; ++q) pl[q] = W + static_cast<size_t>(q) * plane;
#ifdef FV_SIMD
        vec = detail::simd_available();
#else
        vec = false;   // (read only by the vector branch below)
#endif
        // conserved reconstruction can give a negative pressure (or density) where the primitive one cannot: such a face takes the first-order states,
        // the two cells next to it (positive by induction)
        g1 = eos.gamma - 1.0;
        gp = eos.type == EOS::Type::IdealGas ? 0.0 : eos.gamma * eos.p_inf;
        if (!vec) return;
        thread_local std::vector<double> scratch;
        scratch.resize(plane);
        double* const p = scratch.data();
        const int cells = static_cast<int>(plane);
#pragma omp parallel for schedule(static) if (beyond == 0 && cells >= kOmpMinWork)
        for (int c = 0; c < cells; ++c)
            p[c] = g1 * (pl[3][c] - 0.5 * (pl[1][c] * pl[1][c] + pl[2][c] * pl[2][c] + pl[4][c] * pl[4][c]) / pl[0][c]) - gp;
        cell_p = p;
    }

    bool positive(const State& u) const {
        return u[0] > 0.0 && g1 * (u[3] * u[0] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4])) > gp * u[0];
    }

    // The faces of the line (axis, j, k) with a full stencil go to ul / ur (the first face of the line); returns false, and writes nothing, when the
    // line has none (a physical side without a ghost layer).
    bool line(int axis, int j, int k, bool has_lo, bool has_hi, State* ul, State* ur) const {
        const int n_a = axis == 0 ? nx : (axis == 1 ? ny : nz);
        const size_t stride = axis == 0 ? 1 : (axis == 1 ? static_cast<size_t>(PX) : static_cast<size_t>(PX) * PY);
        const int t_line = axis == 1 ? j : k;
        int first, last;   // the faces of the line with a full stencil
        if (axis == 0) {
            first = has_lo ? 0 : 1;
            last = has_hi ? nx : nx - 1;
        } else if ((t_line > 0 && t_line < n_a) || (t_line == 0 && has_lo) || (t_line == n_a && has_hi)) {
            first = -beyond;
            last = nx - 1 + beyond;
        } else {
            return false;
        }
        const auto base_of = [&](int i) {
            return (static_cast<size_t>(axis == 2 ? k : k + zp) * PY + (axis == 1 ? j : j + pad)) * PX + (axis == 0 ? i : i + pad);
        };
        int done = 0;
        [[maybe_unused]] const int cnt = last - first + 1;
#ifdef FV_SIMD
        if (vec) {
            done = cnt & ~3;
            if (done > 0) detail::weno5_line_cons_simd(we, pl, cell_p, g1, gp, base_of(first), stride, done, &ul[first], &ur[first]);
            if (done > 0 && done < cnt) {   // the leftovers with the faces before them, whose states come out the same
                detail::weno5_line_cons_simd(we, pl, cell_p, g1, gp, base_of(last - 3), stride, 4, &ul[last - 3], &ur[last - 3]);
                done = cnt;
            }
        }
#endif
        for (int i = first + done; i <= last; ++i) {
            const size_t base = base_of(i);
            State wl, wr;
            for (int q = 0; q < kNVar; ++q) {
                const double* c = pl[q] + base;
                wl[q] = weno5z(c[0], c[stride], c[2 * stride], c[3 * stride], c[4 * stride], we);
                wr[q] = weno5z(c[5 * stride], c[4 * stride], c[3 * stride], c[2 * stride], c[stride], we);
            }
            ul[i] = wl;
            ur[i] = wr;
        }
        // the faces of the line whose states are not admissible: the cells on both sides (padded positions 2 and 3 of the six)
        const FourthEos eos4{g1, gp};
        for (int i = first + done; i <= last; ++i) {   // (the vector kernel makes this test itself)
            const size_t base = base_of(i);
            fourth_admissible(eos4, [&](int c) {
                State u;
                for (int q = 0; q < kNVar; ++q) u[q] = pl[q][base + c * stride];
                return u;
            }, ul[i], ur[i]);
        }
        return true;
    }
};
}   // namespace

void MusclReconstruction::reconstruct_conserved(FaceField& UL, FaceField& UR, const Field& U, const Mesh& m, const Halos& h) const {
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    const ConservedLines lines(eos_, scheme_, weno_eps_, U, m, h);
    UL.resize(m.num_faces());
    UR.resize(m.num_faces());
    const auto sweep = [&](int axis, bool has_lo, bool has_hi) {
        const int nj = axis == 1 ? ny + 1 : ny, nk = axis == 2 ? nz + 1 : nz;
        const bool par = nx * ny * nz >= kOmpMinWork;
#pragma omp parallel for schedule(static) if (par)
        for (int kj = 0; kj < nk * nj; ++kj) {
            const int j = kj % nj, k = kj / nj;
            const int f0 = axis == 0 ? m.xface(0, j, k) : (axis == 1 ? m.yface(0, j, k) : m.zface(0, j, k));
            lines.line(axis, j, k, has_lo, has_hi, &UL[f0], &UR[f0]);
        }
    };
    sweep(0, h.l != nullptr, h.r != nullptr);
    sweep(1, h.b != nullptr, h.t != nullptr);
    if (nz > 1) sweep(2, h.f != nullptr, h.bk != nullptr);
}

namespace {
// The rows a thread keeps in the fused fourth-order residual (reused between calls).
struct FourthScratch {
    std::vector<State> xUL, xUR, xAL, xAR, xFp, xF;           // x faces: 5 rows of reconstructed states, 3 rows of point values / fluxes, one flux row
    std::vector<unsigned char> xgood, xpt;                      // 5 rows of flags, 3 rows of flags
    std::vector<State> yUL, yUR, yAL, yAR, yFp, yF;            // y faces: one row at a time, two rows of fluxes
    std::vector<unsigned char> ygood, ypt;
    std::vector<int> ax, ones;
    std::vector<double> sm;
};

// Whether the speed of face (i, j, k) of an axis counts in the bound of a block: a face of an inner cell whose residual is wanted (`keep`, null: all).
bool block_face_counts(const Mesh& block, const char* keep, int axis, int i, int j, int k) {
    const int c[3] = {i, j, k}, n[3] = {block.nx - 6, block.ny - 6, block.is3d() ? block.nz - 6 : 1}, zp = block.is3d() ? 3 : 0;
    for (int d = 0; d < 3; ++d)
        if (c[d] < 0 || c[d] >= n[d] + (d == axis ? 1 : 0)) return false;
    if (!keep) return true;
    const int right = block.cell(i + 3, j + 3, k + zp), left = right - (axis == 0 ? 1 : (axis == 1 ? block.nx : block.nx * block.ny));
    return keep[left] || keep[right];
}

// MusclReconstruction::fourth_order_residual_2d on the lines of a mesh (UL, UR: the faces of its sides), or `block`: of a block of the adaptive mesh
// (m: with its frame; the rows and columns next to the inner cells take the place of the periodic ones, no face is a side).
double fourth_sweep_2d(const RiemannSolver& riemann, const EOS& eos_, const ConservedLines& lines, const FaceField& UL, const FaceField& UR, const Mesh& m,
                       const bool lo[2], const bool hi[2], const bool periodic[2], Field& R, const SpeedBox* box, bool block, const char* keep) {
    const int nx = lines.nx, ny = lines.ny, more = lines.beyond, frame = block ? lines.pad : 0;
    const bool per_x = periodic[0], per_y = periodic[1];
    const auto counts = [&](int axis, int i, int j) { return block ? block_face_counts(m, keep, axis, i, j, 0) : !box || box->counts(axis, i, j, 0); };
    const double sb = riemann.shock_blend();
    const double g1 = eos_.gamma - 1.0, gpi = eos_.type == EOS::Type::IdealGas ? 0.0 : eos_.gamma * eos_.p_inf;
    const auto m2 = [](const State& u) { return u[1] * u[1] + u[2] * u[2] + u[4] * u[4]; };
    // the same tests as fourth_order_fluxes
    const auto positive = [&](const State& u) { return u[0] > 0.0 && g1 * (u[3] * u[0] - 0.5 * m2(u)) > gpi * u[0]; };
    const auto pressure = [&](const State& u) { return g1 * (u[3] - 0.5 * m2(u) / u[0]) - gpi; };
    // good: positive states, the shock sensor quiet (the position tests are made by the caller)
    const auto quiet = [&](const State& l, const State& r) {
        if (!positive(l) || !positive(r)) return false;
        if (sb > 0.0) {
            const double pL = pressure(l), pR = pressure(r);
            if (std::abs(pR - pL) > sb * std::min(pL, pR)) return false;
        }
        return true;
    };
    const double inv_area = 1.0 / m.cell_area(), dxl = m.dx, dyl = m.dy;
    const int nxf = nx + 1;
    // a row index of the x faces (c[1] in fourth_order_fluxes) as the row that holds its data, -1 when it is outside and not periodic
    const auto phys = [&](int r) {
        if (block) return r + frame;   // (only asked whether there is one)
        if (r >= 0 && r < ny) return r;
        if (!per_y) return -1;
        return ((r % ny) + ny) % ny;
    };
    constexpr int kNone = -1000000;   // no such column
    const auto slot5 = [](int r) { return ((r % 5) + 5) % 5; };
    const auto slot3 = [](int r) { return ((r % 3) + 3) % 3; };
    double smax_all = 0.0;
    // one block of consecutive rows per thread (at least 16 rows: every block repeats the four rows around its seams)
    const bool par = !block && nx * ny >= kOmpMinWork;
#pragma omp parallel if (par)
    {
        double local = 0.0;
        thread_local FourthScratch sc;
        int nthreads = 1, tid = 0;
#ifdef _OPENMP
        nthreads = omp_get_num_threads();
        tid = omp_get_thread_num();
#endif
        const int nblocks = std::max(1, std::min(nthreads, ny / 16));
        if (tid < nblocks) {
            const int J0 = static_cast<int>(static_cast<long long>(ny) * tid / nblocks);
            const int J1 = static_cast<int>(static_cast<long long>(ny) * (tid + 1) / nblocks);
            const size_t W = static_cast<size_t>(nxf);
            sc.xUL.resize(5 * W);
            sc.xUR.resize(5 * W);
            sc.xgood.resize(5 * W);
            sc.xAL.resize(3 * W);
            sc.xAR.resize(3 * W);
            sc.xFp.resize(3 * W);
            sc.xpt.resize(3 * W);
            sc.xF.resize(W);
            const size_t Wy = static_cast<size_t>(nx) + 2 * static_cast<size_t>(more);   // a line of y faces, from column -more on
            for (std::vector<State>* a : {&sc.yUL, &sc.yUR, &sc.yAL, &sc.yAR, &sc.yFp}) a->resize(Wy);
            sc.yF.resize(2 * Wy);
            sc.ygood.resize(Wy);
            sc.ypt.resize(Wy);
            sc.ax.assign(W, 0);
            sc.ones.assign(Wy, 1);
            sc.sm.resize(std::max(W, Wy));

            // the states of the faces of row r (unwrapped index) and their flags
            const auto recon_x = [&](int r) {
                if (phys(r) < 0) return;
                const int pr = block ? r : phys(r);
                State* ul = &sc.xUL[slot5(r) * W];
                State* ur = &sc.xUR[slot5(r) * W];
                unsigned char* gd = &sc.xgood[slot5(r) * W];
                lines.line(0, pr, 0, lo[0], hi[0], ul, ur);
                const int first = lo[0] ? 0 : 1, last = hi[0] ? nx : nx - 1;
                for (int i = 0; i < first; ++i) {
                    ul[i] = UL[m.xface(i, pr, 0)];
                    ur[i] = UR[m.xface(i, pr, 0)];
                }
                for (int i = last + 1; i <= nx; ++i) {
                    ul[i] = UL[m.xface(i, pr, 0)];
                    ur[i] = UR[m.xface(i, pr, 0)];
                }
                for (int i = 0; i <= nx; ++i) {
                    gd[i] = 0;
                    if (!((i > 0 && i < nx) || (i == 0 && lo[0]) || (i == nx && hi[0]))) continue;
                    gd[i] = quiet(ul[i], ur[i]) ? 1 : 0;
                }
            };
            // the point values of row r, and the flux of the point values (or of the averages where there are none)
            const auto point_x = [&](int r) {
                const int s5 = slot5(r), s3 = slot3(r);
                const State *ul = &sc.xUL[s5 * W], *ur = &sc.xUR[s5 * W];
                const unsigned char* gd = &sc.xgood[s5 * W];
                State *al = &sc.xAL[s3 * W], *ar = &sc.xAR[s3 * W], *fp = &sc.xFp[s3 * W];
                unsigned char* pt = &sc.xpt[s3 * W];
                const bool nb = phys(r - 1) >= 0 && phys(r + 1) >= 0;
                const State *ulm = nb ? &sc.xUL[slot5(r - 1) * W] : nullptr, *ulp = nb ? &sc.xUL[slot5(r + 1) * W] : nullptr;
                const State *urm = nb ? &sc.xUR[slot5(r - 1) * W] : nullptr, *urp = nb ? &sc.xUR[slot5(r + 1) * W] : nullptr;
                const unsigned char *gm = nb ? &sc.xgood[slot5(r - 1) * W] : nullptr, *gq = nb ? &sc.xgood[slot5(r + 1) * W] : nullptr;
                for (int i = 0; i <= nx; ++i) {
                    al[i] = ul[i];
                    ar[i] = ur[i];
                    pt[i] = 0;
                    if (!nb || !gd[i] || !gm[i] || !gq[i]) continue;
                    State pl = ul[i], pr_ = ur[i];
                    for (int q = 0; q < kNVar; ++q) {
                        double dl = 0.0, dr = 0.0;
                        dl += ulp[i][q] - 2.0 * ul[i][q] + ulm[i][q];
                        dr += urp[i][q] - 2.0 * ur[i][q] + urm[i][q];
                        pl[q] -= dl / 24.0;
                        pr_[q] -= dr / 24.0;
                    }
                    if (!positive(pl) || !positive(pr_)) continue;
                    al[i] = pl;
                    ar[i] = pr_;
                    pt[i] = 1;
                }
                riemann.face_flux_batch(al, ar, sc.ax.data(), nxf, fp, sc.sm.data());
                for (int i = 0; i <= nx; ++i)
                    if (sc.sm[i] > local && counts(0, i, r)) local = sc.sm[i];
            };
            // the flux of the x faces of row j into sc.xF
            const auto flux_x = [&](int j) {
                const int s5 = slot5(j), s3 = slot3(j);
                const State *ul = &sc.xUL[s5 * W], *ur = &sc.xUR[s5 * W];
                const State* fp = &sc.xFp[s3 * W];
                const unsigned char* pt = &sc.xpt[s3 * W];
                const bool nb = phys(j - 1) >= 0 && phys(j + 1) >= 0;
                const State *fpm = nb ? &sc.xFp[slot3(j - 1) * W] : nullptr, *fpp = nb ? &sc.xFp[slot3(j + 1) * W] : nullptr;
                const unsigned char *ptm = nb ? &sc.xpt[slot3(j - 1) * W] : nullptr, *ptp = nb ? &sc.xpt[slot3(j + 1) * W] : nullptr;
                for (int i = 0; i <= nx; ++i) {
                    if (pt[i] && nb && ptm[i] && ptp[i]) {
                        for (int q = 0; q < kNVar; ++q) {
                            double d = 0.0;
                            d += fpp[i][q] - 2.0 * fp[i][q] + fpm[i][q];
                            sc.xF[i][q] = fp[i][q] + d / 24.0;
                        }
                    } else if (pt[i]) {   // a point value without the full correction: back to the flux of the averaged states
                        double sm = 0.0;
                        sc.xF[i] = riemann.face_flux(ul[i], ur[i], 0, sm);
                    } else {
                        sc.xF[i] = fp[i];
                    }
                }
            };
            // the fluxes of the y faces of row ry (all of it: the transverse neighbours are in the row) into slot ry mod 2 of sc.yF
            const auto row_y = [&](int ry) {
                State *ul = sc.yUL.data() + more, *ur = sc.yUR.data() + more, *al = sc.yAL.data() + more, *ar = sc.yAR.data() + more, *fp = sc.yFp.data() + more;
                State* fo = &sc.yF[(ry & 1) * Wy] + more;
                unsigned char *gd = sc.ygood.data() + more, *pt = sc.ypt.data() + more;
                double* const sm = sc.sm.data() + more;
                const int first = -more, end = nx + more;
                if (!lines.line(1, ry, 0, lo[1], hi[1], ul, ur))
                    for (int i = 0; i < nx; ++i) {
                        ul[i] = UL[m.yface(i, ry, 0)];
                        ur[i] = UR[m.yface(i, ry, 0)];
                    }
                const bool row_in = (ry > 0 && ry < ny) || (ry == 0 && lo[1]) || (ry == ny && hi[1]);
                for (int i = first; i < end; ++i) gd[i] = row_in && quiet(ul[i], ur[i]) ? 1 : 0;
                const auto left = [&](int i) { return i > first ? i - 1 : (per_x ? nx - 1 : kNone); };
                const auto right = [&](int i) { return i + 1 < end ? i + 1 : (per_x ? 0 : kNone); };
                for (int i = first; i < end; ++i) {
                    al[i] = ul[i];
                    ar[i] = ur[i];
                    pt[i] = 0;
                    if (!gd[i]) continue;
                    const int a = left(i), b = right(i);
                    if (a == kNone || b == kNone || !gd[a] || !gd[b]) continue;
                    State pl = ul[i], pr_ = ur[i];
                    for (int q = 0; q < kNVar; ++q) {
                        double dl = 0.0, dr = 0.0;
                        dl += ul[b][q] - 2.0 * ul[i][q] + ul[a][q];
                        dr += ur[b][q] - 2.0 * ur[i][q] + ur[a][q];
                        pl[q] -= dl / 24.0;
                        pr_[q] -= dr / 24.0;
                    }
                    if (!positive(pl) || !positive(pr_)) continue;
                    al[i] = pl;
                    ar[i] = pr_;
                    pt[i] = 1;
                }
                riemann.face_flux_batch(al + first, ar + first, sc.ones.data(), end - first, fp + first, sm + first);
                for (int i = 0; i < nx; ++i)
                    if (sm[i] > local && counts(1, i, ry)) local = sm[i];
                for (int i = 0; i < nx; ++i) {
                    const int a = left(i), b = right(i);
                    if (pt[i] && a != kNone && b != kNone && pt[a] && pt[b]) {
                        for (int q = 0; q < kNVar; ++q) {
                            double d = 0.0;
                            d += fp[b][q] - 2.0 * fp[i][q] + fp[a][q];
                            fo[i][q] = fp[i][q] + d / 24.0;
                        }
                    } else if (pt[i]) {
                        double speed = 0.0;
                        fo[i] = riemann.face_flux(ul[i], ur[i], 1, speed);
                    } else {
                        fo[i] = fp[i];
                    }
                }
            };

            int xr = J0 - 3, xp = J0 - 2, yr = J0 - 1;   // the last row of each stage done
            for (int j = J0; j < J1; ++j) {
                while (xr < j + 2) recon_x(++xr);
                while (xp < j + 1) {
                    ++xp;
                    if (phys(xp) >= 0) point_x(xp);
                }
                while (yr < j + 1) row_y(++yr);
                flux_x(j);
                const State* fb = &sc.yF[(j & 1) * Wy] + more;
                const State* ft = &sc.yF[((j + 1) & 1) * Wy] + more;
                State* const row = &R[static_cast<size_t>(j + frame) * m.nx + frame];
                for (int i = 0; i < nx; ++i) {
                    const State &fl = sc.xF[i], &fr = sc.xF[i + 1];
                    State& r = row[i];
                    for (int q = 0; q < kNVar; ++q)
                        r[q] = ((0.0 - (fr[q] * dyl - fl[q] * dyl)) - (ft[i][q] * dxl - fb[i][q] * dxl)) * inv_area;
                }
            }
        }
#pragma omp critical(fv_fourth_residual_max)
        if (local > smax_all) smax_all = local;
    }
    return smax_all;
}

}   // namespace

double MusclReconstruction::fourth_order_residual_2d(const RiemannSolver& riemann, const FaceField& UL, const FaceField& UR, const Field& U, const Mesh& m,
                                                     const Halos& h, const bool periodic[2], Field& R, const SpeedBox* box) const {
    const ConservedLines lines(eos_, scheme_, weno_eps_, U, m, h);
    R.resize(U.size());
    const bool lo[2] = {h.l != nullptr, h.b != nullptr}, hi[2] = {h.r != nullptr, h.t != nullptr};
    return fourth_sweep_2d(riemann, eos_, lines, UL, UR, m, lo, hi, periodic, R, box, false, nullptr);
}

namespace {
// What the fused 3-D fourth-order residual shares between its tiles (read only).
struct Fourth3Shared {
    const RiemannSolver& riemann;
    const ConservedLines& lines;
    const Mesh& m;
    const FaceField &UL, &UR;   // the faces of the sides, from the boundary condition
    int n[3];
    bool lo[3], hi[3], per[3];
    double sb, g1, gpi;
    const SpeedBox* box = nullptr;
    bool block = false;           // a block of the adaptive mesh (m: with its frame of three cells): see fourth_sweep_2d
    const char* keep = nullptr;

    bool counts(int a, int i, int j, int k) const { return block ? block_face_counts(m, keep, a, i, j, k) : !box || box->counts(a, i, j, k); }
    bool positive(const State& u) const {
        return u[0] > 0.0 && g1 * (u[3] * u[0] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4])) > gpi * u[0];
    }
    double pressure(const State& u) const { return g1 * (u[3] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / u[0]) - gpi; }
    bool quiet(const State& l, const State& r) const {
        if (!positive(l) || !positive(r)) return false;
        if (sb > 0.0) {
            const double pL = pressure(l), pR = pressure(r);
            if (std::abs(pR - pL) > sb * std::min(pL, pR)) return false;
        }
        return true;
    }
    // the row (or plane) index that holds the data of an index along `axis`, kNone when it is outside and the axis is not periodic
    static constexpr int kNone = -1000000;
    int phys(int axis, int r) const {
        if (block) return r;
        if (r >= 0 && r < n[axis]) return r;
        if (!per[axis]) return kNone;
        return ((r % n[axis]) + n[axis]) % n[axis];
    }
};

// The storage of one face family in a tile: rows r (global, unwrapped index) of faces i, planes kp in a ring.
struct Fourth3Fam {
    int a = 0, L = 0, S5 = 1, S3 = 1, rb = 0, R = 0, H = 0;
    int e = 0;   // a line of L faces starts at face -e
    std::vector<State> UL, UR, Fp, F;
    std::vector<unsigned char> good, pt;
    std::vector<int> ax;
    size_t i5(int kp, int r, int i) const { return (static_cast<size_t>(((kp % S5) + S5) % S5) * R + (r - rb)) * L + (i + e); }
    size_t i3(int kp, int r, int i) const { return (static_cast<size_t>(((kp % S3) + S3) % S3) * R + (r - rb)) * L + (i + e); }
};

struct Fourth3Scratch {
    Fourth3Fam f[3];
    std::vector<State> al, ar;
    std::vector<double> sm;
};

// One tile: the cell rows [jlo, jhi) of the cell planes [K0, K1), streamed plane by plane.
struct Fourth3Tile {
    const Fourth3Shared& S;
    Fourth3Scratch& sc;
    double& smax;
    int jlo, jhi, K0, K1;

    // The rows of plane kp. (A flux reads the point values one row or plane beside it, these the states one further: none reads a corner.)
    void rows(int a, int stage, int kp, int& r0, int& r1) const {   // stage 0: states and flags, 1: point values and Fp, 2: flux
        const int out = a == 2 ? 0 : std::max({K0 - kp, kp - (K1 - 1), 0});   // planes outside the tile
        if (a == 1) {
            r0 = jlo;
            r1 = jhi + 1;
        } else if (stage == 0) {
            r0 = jlo - 2 + out;
            r1 = jhi + 2 - out;
        } else if (stage == 1) {
            r0 = jlo - 1 + out;
            r1 = jhi + 1 - out;
        } else {
            r0 = jlo;
            r1 = jhi;
        }
    }

    // the faces of a line whose point values (stage 1) or flux (stage 2) are read: a block's lines go `e` faces beyond its cells for the states
    void columns(const Fourth3Fam& B, int stage, int& i0, int& i1) const {
        const int less = std::min(stage, B.e);
        i0 = -B.e + less;
        i1 = B.L - B.e - less;
    }

    // the states of the faces of plane kp and their flags
    void recon(int a, int kp) {
        Fourth3Fam& B = sc.f[a];
        const int pk = a == 2 ? kp : S.phys(2, kp);
        if (pk == Fourth3Shared::kNone) return;
        int r0, r1;
        rows(a, 0, kp, r0, r1);
        const int nx = S.n[0];
        for (int r = r0; r < r1; ++r) {
            const int pr = a == 1 ? r : S.phys(1, r);
            if (pr == Fourth3Shared::kNone) continue;
            State* ul = &B.UL[B.i5(kp, r, 0)];
            State* ur = &B.UR[B.i5(kp, r, 0)];
            unsigned char* gd = &B.good[B.i5(kp, r, 0)];
            const bool wrote = S.lines.line(a, pr, pk, S.lo[a], S.hi[a], ul, ur);
            const auto gface = [&](int i) { return a == 0 ? S.m.xface(i, pr, pk) : (a == 1 ? S.m.yface(i, pr, pk) : S.m.zface(i, pr, pk)); };
            if (a == 0) {
                const int first = S.lo[0] ? 0 : 1, last = S.hi[0] ? nx : nx - 1;
                for (int i = 0; i < first; ++i) {
                    ul[i] = S.UL[gface(i)];
                    ur[i] = S.UR[gface(i)];
                }
                for (int i = last + 1; i <= nx; ++i) {
                    ul[i] = S.UL[gface(i)];
                    ur[i] = S.UR[gface(i)];
                }
            } else if (!wrote) {
                for (int i = 0; i < nx; ++i) {
                    ul[i] = S.UL[gface(i)];
                    ur[i] = S.UR[gface(i)];
                }
            }
            int from = -B.e;
#ifdef FV_SIMD
            const int cr = a == 1 ? pr : pk;
            if (S.lines.vec && B.L >= 4 && (a == 0 ? S.lo[0] && S.hi[0] : ((cr > 0 && cr < S.n[a]) || (cr == 0 && S.lo[a]) || (cr == S.n[a] && S.hi[a])))) {
                double* const ok = sc.sm.data();   // (every face of the line has its states)
                const int run = B.L & ~3;
                detail::fourth_quiet_simd(ul - B.e, ur - B.e, run, S.g1, S.gpi, S.sb, ok);
                for (int i = 0; i < run; ++i) gd[i - B.e] = ok[i] != 0.0 ? 1 : 0;
                from += run;
            }
#endif
            for (int i = from; i < B.L - B.e; ++i) {
                gd[i] = 0;
                const int ca = a == 0 ? i : (a == 1 ? pr : pk);
                if (!((ca > 0 && ca < S.n[a]) || (ca == 0 && S.lo[a]) || (ca == S.n[a] && S.hi[a]))) continue;
                gd[i] = S.quiet(ul[i], ur[i]) ? 1 : 0;
            }
        }
    }

    void axes(int a, int& t0, int& t1) const {
        t0 = a == 0 ? 1 : 0;
        t1 = a == 2 ? 1 : 2;
    }

    // the point values of plane kp and the flux of the point values (the averaged states where there are none)
    void point(int a, int kp) {
        Fourth3Fam& B = sc.f[a];
        const int pk = a == 2 ? kp : S.phys(2, kp);
        if (pk == Fourth3Shared::kNone) return;
        int r0, r1;
        rows(a, 1, kp, r0, r1);
        int i0, i1, tax[2];
        columns(B, 1, i0, i1);
        axes(a, tax[0], tax[1]);
        const int nx = S.n[0];
        const bool per0 = S.per[0];
        for (int r = r0; r < r1; ++r) {
            const int pr = a == 1 ? r : S.phys(1, r);
            if (pr == Fourth3Shared::kNone) continue;
            const State* ul = &B.UL[B.i5(kp, r, 0)];
            const State* ur = &B.UR[B.i5(kp, r, 0)];
            const unsigned char* gd = &B.good[B.i5(kp, r, 0)];
            unsigned char* pt = &B.pt[B.i3(kp, r, 0)];
            State *al = sc.al.data() + B.e, *ar = sc.ar.data() + B.e;
            double* const sm = sc.sm.data() + B.e;
            bool inrow[2], rowok = true;
            const State *nul[2][2], *nur[2][2];
            const unsigned char* ng[2][2];
            for (int u = 0; u < 2; ++u) {
                inrow[u] = tax[u] == 0;
                for (int sg = 0; sg < 2; ++sg) {
                    const int d = sg == 0 ? -1 : 1;
                    nul[u][sg] = ul;
                    nur[u][sg] = ur;
                    ng[u][sg] = gd;
                    if (inrow[u]) continue;
                    const int rr = tax[u] == 1 ? r + d : r, kk = tax[u] == 2 ? kp + d : kp;
                    if (S.phys(tax[u] == 1 ? 1 : 2, tax[u] == 1 ? rr : kk) == Fourth3Shared::kNone) {
                        rowok = false;
                        continue;
                    }
                    nul[u][sg] = &B.UL[B.i5(kk, rr, 0)];
                    nur[u][sg] = &B.UR[B.i5(kk, rr, 0)];
                    ng[u][sg] = &B.good[B.i5(kk, rr, 0)];
                }
            }
            // the corrected states of the faces with a face on either side in the row (those that turn out to have none take the average back)
            int v0 = 0, v1 = 0;
#ifdef FV_SIMD
            if (S.lines.vec && rowok) {
                v0 = inrow[0] ? std::max(i0, 1 - B.e) : i0;
                v1 = inrow[0] ? std::min(i1, B.L - B.e - 1) : i1;
                if (v1 - v0 < 4) v1 = v0;
            }
            if (v1 > v0) {
                const int shift = inrow[0] ? 1 : 0;
                const State *const ulu[2] = {nul[0][1] + v0 + shift, nul[1][1] + v0}, *const uld[2] = {nul[0][0] + v0 - shift, nul[1][0] + v0};
                const State *const uru[2] = {nur[0][1] + v0 + shift, nur[1][1] + v0}, *const urd[2] = {nur[0][0] + v0 - shift, nur[1][0] + v0};
                detail::fourth_correct_simd(ul + v0, ulu, uld, v1 - v0, -1.0, al + v0);
                detail::fourth_correct_simd(ur + v0, uru, urd, v1 - v0, -1.0, ar + v0);
                const int run = (v1 - v0) & ~3;
                detail::fourth_quiet_simd(al + v0, ar + v0, run, S.g1, S.gpi, 0.0, sm + v0);
                if (v0 + run < v1) detail::fourth_quiet_simd(al + v1 - 4, ar + v1 - 4, 4, S.g1, S.gpi, 0.0, sm + v1 - 4);
            }
#endif
            for (int i = i0; i < i1; ++i) {
                const bool made = i >= v0 && i < v1;
                if (made) {
                    pt[i] = gd[i] && sm[i] != 0.0 && (inrow[0] ? gd[i - 1] && gd[i + 1] : ng[0][0][i] && ng[0][1][i]) && ng[1][0][i] && ng[1][1][i];
                    if (!pt[i]) {
                        al[i] = ul[i];
                        ar[i] = ur[i];
                    }
                    continue;
                }
                al[i] = ul[i];
                ar[i] = ur[i];
                pt[i] = 0;
                if (!gd[i] || !rowok) continue;
                int ia[2], ib[2];
                bool ok = true;
                for (int u = 0; u < 2 && ok; ++u) {
                    if (inrow[u]) {
                        ia[u] = i > -B.e ? i - 1 : (per0 ? nx - 1 : Fourth3Shared::kNone);
                        ib[u] = i + 1 < nx + B.e ? i + 1 : (per0 ? 0 : Fourth3Shared::kNone);
                        ok = ia[u] != Fourth3Shared::kNone && ib[u] != Fourth3Shared::kNone && gd[ia[u]] && gd[ib[u]];
                    } else {
                        ia[u] = ib[u] = i;
                        ok = ng[u][0][i] && ng[u][1][i];
                    }
                }
                if (!ok) continue;
                State pl = ul[i], pr_ = ur[i];
                for (int q = 0; q < kNVar; ++q) {
                    double dl = 0.0, dr = 0.0;
                    for (int u = 0; u < 2; ++u) {
                        dl += nul[u][1][ib[u]][q] - 2.0 * ul[i][q] + nul[u][0][ia[u]][q];
                        dr += nur[u][1][ib[u]][q] - 2.0 * ur[i][q] + nur[u][0][ia[u]][q];
                    }
                    pl[q] -= dl / 24.0;
                    pr_[q] -= dr / 24.0;
                }
                if (!S.positive(pl) || !S.positive(pr_)) continue;
                al[i] = pl;
                ar[i] = pr_;
                pt[i] = 1;
            }
            S.riemann.face_flux_batch(al + i0, ar + i0, B.ax.data(), i1 - i0, &B.Fp[B.i3(kp, r, i0)], sm + i0);
            for (int i = i0; i < i1; ++i)
                if (sm[i] > smax && S.counts(a, i, pr, pk)) smax = sm[i];
        }
    }

    // the flux of the faces of plane kp (rows of the balance) into B.F
    void flux(int a, int kp) {
        Fourth3Fam& B = sc.f[a];
        int r0, r1;
        rows(a, 2, kp, r0, r1);
        int i0, i1, tax[2];
        columns(B, 2, i0, i1);
        axes(a, tax[0], tax[1]);
        const int nx = S.n[0];
        const bool per0 = S.per[0];
        for (int r = r0; r < r1; ++r) {
            const int pr = a == 1 ? r : S.phys(1, r);
            if (pr == Fourth3Shared::kNone) continue;
            State* fo = &B.F[(a == 2 ? static_cast<size_t>(kp & 1) * B.H * B.L : 0) + static_cast<size_t>(r - jlo) * B.L] + B.e;
            const State* ul = &B.UL[B.i5(kp, r, 0)];
            const State* ur = &B.UR[B.i5(kp, r, 0)];
            const unsigned char* pt = &B.pt[B.i3(kp, r, 0)];
            const State* fp = &B.Fp[B.i3(kp, r, 0)];
            bool inrow[2], rowok = true;
            const State* nfp[2][2];
            const unsigned char* npt[2][2];
            for (int u = 0; u < 2; ++u) {
                inrow[u] = tax[u] == 0;
                for (int sg = 0; sg < 2; ++sg) {
                    const int d = sg == 0 ? -1 : 1;
                    nfp[u][sg] = fp;
                    npt[u][sg] = pt;
                    if (inrow[u]) continue;
                    const int rr = tax[u] == 1 ? r + d : r, kk = tax[u] == 2 ? kp + d : kp;
                    if (S.phys(tax[u] == 1 ? 1 : 2, tax[u] == 1 ? rr : kk) == Fourth3Shared::kNone) {
                        rowok = false;
                        continue;
                    }
                    nfp[u][sg] = &B.Fp[B.i3(kk, rr, 0)];
                    npt[u][sg] = &B.pt[B.i3(kk, rr, 0)];
                }
            }
            int v0 = 0, v1 = 0;   // (as for the point values)
#ifdef FV_SIMD
            if (S.lines.vec && rowok) {
                v0 = inrow[0] ? std::max(i0, 1 - B.e) : i0;
                v1 = std::max(v0, inrow[0] ? std::min(i1, B.L - B.e - 1) : i1);
            }
            if (v1 > v0) {
                const int shift = inrow[0] ? 1 : 0;
                const State *const u[2] = {nfp[0][1] + v0 + shift, nfp[1][1] + v0}, *const d[2] = {nfp[0][0] + v0 - shift, nfp[1][0] + v0};
                detail::fourth_correct_simd(fp + v0, u, d, v1 - v0, 1.0, fo + v0);
            }
#endif
            for (int i = i0; i < i1; ++i) {
                if (!pt[i]) {
                    fo[i] = fp[i];
                    continue;
                }
                if (i >= v0 && i < v1 && (inrow[0] ? pt[i - 1] && pt[i + 1] : npt[0][0][i] && npt[0][1][i]) && npt[1][0][i] && npt[1][1][i]) continue;
                int ia[2], ib[2];
                bool ok = rowok;
                for (int u = 0; u < 2 && ok; ++u) {
                    if (inrow[u]) {
                        ia[u] = i > -B.e ? i - 1 : (per0 ? nx - 1 : Fourth3Shared::kNone);
                        ib[u] = i + 1 < nx + B.e ? i + 1 : (per0 ? 0 : Fourth3Shared::kNone);
                        ok = ia[u] != Fourth3Shared::kNone && ib[u] != Fourth3Shared::kNone && pt[ia[u]] && pt[ib[u]];
                    } else {
                        ia[u] = ib[u] = i;
                        ok = npt[u][0][i] && npt[u][1][i];
                    }
                }
                if (ok) {
                    for (int q = 0; q < kNVar; ++q) {
                        double d = 0.0;
                        for (int u = 0; u < 2; ++u) d += nfp[u][1][ib[u]][q] - 2.0 * fp[i][q] + nfp[u][0][ia[u]][q];
                        fo[i][q] = fp[i][q] + d / 24.0;
                    }
                } else {   // a point value without the full correction: back to the flux of the averaged states
                    double sm = 0.0;
                    fo[i] = S.riemann.face_flux(ul[i], ur[i], a, sm);
                }
            }
        }
    }
};
// The residual of the cell rows [jlo, jhi) of the planes [K0, K1).
void fourth_tile_3d(const Fourth3Shared& S, int jlo, int jhi, int K0, int K1, Fourth3Scratch& sc, Field& R, double& local) {
    const int Hs = jhi - jlo, nx = S.n[0], more = S.lines.beyond, frame = S.block ? 3 : 0;
    const double Ax = S.m.face_area(0), Ay = S.m.face_area(1), Az = S.m.face_area(2), inv_vol = 1.0 / S.m.cell_volume();
    const int Ls[3] = {nx + 1, nx + 2 * more, nx + 2 * more};
    const int Rs[3] = {Hs + 4, Hs + 1, Hs + 4};
    const int rbs[3] = {jlo - 2, jlo, jlo - 2};
    const int S5[3] = {5, 5, 1}, S3[3] = {3, 3, 1};
    int maxL = 0;
    for (int a = 0; a < 3; ++a) {
        Fourth3Fam& B = sc.f[a];
        B.a = a;
        B.L = Ls[a];
        B.e = a == 0 ? 0 : more;
        B.R = Rs[a];
        B.rb = rbs[a];
        B.S5 = S5[a];
        B.S3 = S3[a];
        B.H = Hs + (a == 1 ? 1 : 0);
        const size_t n5 = static_cast<size_t>(B.S5) * B.R * B.L, n3 = static_cast<size_t>(B.S3) * B.R * B.L;
        B.UL.resize(n5);
        B.UR.resize(n5);
        B.good.resize(n5);
        B.Fp.resize(n3);
        B.pt.resize(n3);
        B.F.resize(static_cast<size_t>(a == 2 ? 2 : 1) * B.H * B.L);
        B.ax.assign(static_cast<size_t>(B.L), a);
        maxL = std::max(maxL, B.L);
    }
    sc.al.resize(maxL);
    sc.ar.resize(maxL);
    sc.sm.resize(maxL);
    Fourth3Tile T{S, sc, local, jlo, jhi, K0, K1};
    int xr = K0 - 3, xp = K0 - 2;   // the last plane of the state / point value stages done (x and y faces)
    T.recon(2, K0);
    T.point(2, K0);
    T.flux(2, K0);
    for (int k = K0; k < K1; ++k) {
        while (xr < k + 2) {
            ++xr;
            T.recon(0, xr);
            T.recon(1, xr);
        }
        while (xp < k + 1) {
            ++xp;
            T.point(0, xp);
            T.point(1, xp);
        }
        T.flux(0, k);
        T.flux(1, k);
        T.recon(2, k + 1);
        T.point(2, k + 1);
        T.flux(2, k + 1);
        const Fourth3Fam &Fx = sc.f[0], &Fy = sc.f[1], &Fz = sc.f[2];
        const size_t zk = static_cast<size_t>(k & 1) * Fz.H * Fz.L, zk1 = static_cast<size_t>((k + 1) & 1) * Fz.H * Fz.L;
        for (int j = jlo; j < jhi; ++j)
            for (int i = 0; i < nx; ++i) {
                const State& fl = Fx.F[static_cast<size_t>(j - jlo) * Fx.L + i];
                const State& fr = Fx.F[static_cast<size_t>(j - jlo) * Fx.L + i + 1];
                const State& fb = Fy.F[static_cast<size_t>(j - jlo) * Fy.L + i + more];
                const State& ft = Fy.F[static_cast<size_t>(j - jlo + 1) * Fy.L + i + more];
                const State& ff = Fz.F[zk + static_cast<size_t>(j - jlo) * Fz.L + i + more];
                const State& fk = Fz.F[zk1 + static_cast<size_t>(j - jlo) * Fz.L + i + more];
                State& r = R[S.m.cell(i + frame, j + frame, k + frame)];
                for (int q = 0; q < kNVar; ++q)
                    r[q] = (((0.0 - (fr[q] * Ax - fl[q] * Ax)) - (ft[q] * Ay - fb[q] * Ay)) - (fk[q] * Az - ff[q] * Az)) * inv_vol;
            }
    }
}
}   // namespace

double MusclReconstruction::fourth_order_residual_3d(const RiemannSolver& riemann, const FaceField& UL, const FaceField& UR, const Field& U, const Mesh& m,
                                                     const Halos& h, const bool periodic[3], Field& R, const SpeedBox* box) const {
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    const ConservedLines lines(eos_, scheme_, weno_eps_, U, m, h);
    R.resize(U.size());
    Fourth3Shared S{riemann, lines, m, UL, UR, {nx, ny, nz},
                    {h.l != nullptr, h.b != nullptr, h.f != nullptr}, {h.r != nullptr, h.t != nullptr, h.bk != nullptr},
                    {periodic[0], periodic[1], periodic[2]}, riemann.shock_blend(), eos_.gamma - 1.0,
                    eos_.type == EOS::Type::IdealGas ? 0.0 : eos_.gamma * eos_.p_inf};
    S.box = box;
    // tiles: strips of about 24 rows times blocks of planes (every tile repeats the rows and planes around its seams)
    const int nstrips = std::max(1, ny / 24);
    int nthreads_max = 1;
#ifdef _OPENMP
    nthreads_max = omp_get_max_threads();
#endif
    const bool par = nx * ny * nz >= kOmpMinWork;
    const int zblocks = std::max(1, std::min((3 * nthreads_max + nstrips - 1) / nstrips, nz / 16));
    const int ntiles = nstrips * zblocks;
    double smax_all = 0.0;
#pragma omp parallel if (par)
    {
        double local = 0.0;
        thread_local Fourth3Scratch sc;
#pragma omp for schedule(dynamic, 1) nowait
        for (int tile = 0; tile < ntiles; ++tile) {
            const int s = tile % nstrips, b = tile / nstrips;
            const int jlo = static_cast<int>(static_cast<long long>(ny) * s / nstrips), jhi = static_cast<int>(static_cast<long long>(ny) * (s + 1) / nstrips);
            const int K0 = static_cast<int>(static_cast<long long>(nz) * b / zblocks), K1 = static_cast<int>(static_cast<long long>(nz) * (b + 1) / zblocks);
            fourth_tile_3d(S, jlo, jhi, K0, K1, sc, R, local);
        }
#pragma omp critical(fv_fourth_residual_max)
        if (local > smax_all) smax_all = local;
    }
    return smax_all;
}

double MusclReconstruction::fourth_block_residual(const RiemannSolver& riemann, const Field& U, const Mesh& m, Field& R, const char* keep) const {
    static const FaceField no_sides;
    const ConservedLines lines(eos_, weno_eps_, U, m);
    if (!m.is3d()) {
        const bool yes[2] = {true, true}, no[2] = {false, false};
        return fourth_sweep_2d(riemann, eos_, lines, no_sides, no_sides, m, yes, yes, no, R, nullptr, true, keep);
    }
    Fourth3Shared S{riemann, lines, m, no_sides, no_sides, {lines.nx, lines.ny, lines.nz}, {true, true, true}, {true, true, true}, {false, false, false},
                    riemann.shock_blend(), eos_.gamma - 1.0, eos_.type == EOS::Type::IdealGas ? 0.0 : eos_.gamma * eos_.p_inf};
    S.block = true;
    S.keep = keep;
    thread_local Fourth3Scratch sc;
    double local = 0.0;
    fourth_tile_3d(S, 0, lines.ny, 0, lines.nz, sc, R, local);
    return local;
}

double fourth_order_fluxes(const RiemannSolver& riemann, const EOS& eos, const FaceField& UL, const FaceField& UR, const Mesh& m, const Halos& h,
                           const bool periodic[3], Field& F, const SpeedBox* box) {
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    const int dims[3] = {nx, ny, nz};
    const int nax = nz > 1 ? 3 : 2;
    const bool lo[3] = {h.l != nullptr, h.b != nullptr, h.f != nullptr}, hi[3] = {h.r != nullptr, h.t != nullptr, h.bk != nullptr};
    const int nf = m.num_faces();
    const double sb = riemann.shock_blend();
    // p = g1 * rho e - gp
    const FourthEos eos4{eos.gamma - 1.0, eos.type == EOS::Type::IdealGas ? 0.0 : eos.gamma * eos.p_inf};
    thread_local FaceField a_l, a_r;
    thread_local Field f_p;
    thread_local std::vector<unsigned char> st_good, st_pt, st_full;
    FaceField &AL = a_l, &AR = a_r;
    Field &Fp = f_p;
    std::vector<unsigned char> &good = st_good, &pt = st_pt, &full = st_full;
    // The work arrays keep their size between calls and every face of every family is written below, inside the parallel loops (copy of the
    // averaged states, flags cleared): a serial assign here was a fifth of the time of a 16-thread run and placed the pages on one thread.
    if (AL.size() != static_cast<size_t>(nf)) AL.resize(static_cast<size_t>(nf));
    if (AR.size() != static_cast<size_t>(nf)) AR.resize(static_cast<size_t>(nf));
    good.resize(static_cast<size_t>(nf));
    pt.resize(static_cast<size_t>(nf));
    full.resize(static_cast<size_t>(nf));
    // Every face of every family, one line at a time: fn(a, f0, e0, c) is called per line (f0 the first face, c[1], c[2] its lattice position)
    // and the line loop runs over c0 = 0 .. e0 - 1. Neighbours along the transverse axis t are f -+ stride, wrapped when periodic.
    for (int a = 0; a < nax; ++a) {
        const int e[3] = {nx + (a == 0), ny + (a == 1), nz + (a == 2)};
        const int fbase = a == 0 ? m.xface(0, 0, 0) : (a == 1 ? m.yface(0, 0, 0) : m.zface(0, 0, 0));
        const int nlines = e[1] * e[2];
        const auto lattice = [&](int line, int i, int* c) { c[0] = i; c[1] = line % e[1]; c[2] = line / e[1]; };
        // good: a full stencil, positive states, the shock sensor quiet
#pragma omp parallel for schedule(static) if (nf >= kOmpMinWork)
        for (int line = 0; line < nlines; ++line) {
            int c[3];
            for (int i = 0; i < e[0]; ++i) {
                lattice(line, i, c);
                const int f = fbase + line * e[0] + i;
                good[f] = 0;
                const int ca = c[a], n_a = dims[a];
                if (!((ca > 0 && ca < n_a) || (ca == 0 && lo[a]) || (ca == n_a && hi[a]))) continue;
                if (!eos4.quiet(UL[f], UR[f], sb)) continue;
                good[f] = 1;
            }
        }
    }
    for (int a = 0; a < nax; ++a) {
        const int e[3] = {nx + (a == 0), ny + (a == 1), nz + (a == 2)};
        const long long st[3] = {1, e[0], static_cast<long long>(e[0]) * e[1]};
        const int fbase = a == 0 ? m.xface(0, 0, 0) : (a == 1 ? m.yface(0, 0, 0) : m.zface(0, 0, 0));
        const int nlines = e[1] * e[2];
        const auto nbr = [&](int f, const int* c, int t, int s) -> int {
            const int ct = c[t] + s;
            if (ct >= 0 && ct < dims[t]) return f + s * static_cast<int>(st[t]);
            if (!periodic[t]) return -1;
            return f - s * (dims[t] - 1) * static_cast<int>(st[t]);
        };
        // point values where the faces at +-1 along every transverse axis are good too
#pragma omp parallel for schedule(static) if (nf >= kOmpMinWork)
        for (int line = 0; line < nlines; ++line) {
            int c[3];
            c[1] = line % e[1];
            c[2] = line / e[1];
            for (int i = 0; i < e[0]; ++i) {
                const int f = fbase + line * e[0] + i;
                AL[f] = UL[f];
                AR[f] = UR[f];
                pt[f] = 0;
                if (!good[f]) continue;
                c[0] = i;
                int nb[2][2];
                int cnt = 0;
                bool ok = true;
                for (int t = 0; t < nax && ok; ++t) {
                    if (t == a) continue;
                    nb[cnt][0] = nbr(f, c, t, -1);
                    nb[cnt][1] = nbr(f, c, t, 1);
                    ok = nb[cnt][0] >= 0 && nb[cnt][1] >= 0 && good[nb[cnt][0]] && good[nb[cnt][1]];
                    ++cnt;
                }
                if (!ok) continue;
                const State *nl[2][2], *nr[2][2];
                for (int u = 0; u < cnt; ++u)
                    for (int s = 0; s < 2; ++s) {
                        nl[u][s] = &UL[nb[u][s]];
                        nr[u][s] = &UR[nb[u][s]];
                    }
                State pl, pr;
                if (!fourth_point_values(eos4, UL[f], UR[f], cnt, nl, nr, pl, pr)) continue;
                AL[f] = pl;
                AR[f] = pr;
                pt[f] = 1;
            }
        }
    }
    for (int a = 0; a < nax; ++a) {
        const int e[3] = {nx + (a == 0), ny + (a == 1), nz + (a == 2)};
        const long long st[3] = {1, e[0], static_cast<long long>(e[0]) * e[1]};
        const int fbase = a == 0 ? m.xface(0, 0, 0) : (a == 1 ? m.yface(0, 0, 0) : m.zface(0, 0, 0));
        const int nlines = e[1] * e[2];
        const auto nbr = [&](int f, const int* c, int t, int s) -> int {
            const int ct = c[t] + s;
            if (ct >= 0 && ct < dims[t]) return f + s * static_cast<int>(st[t]);
            if (!periodic[t]) return -1;
            return f - s * (dims[t] - 1) * static_cast<int>(st[t]);
        };
#pragma omp parallel for schedule(static) if (nf >= kOmpMinWork)
        for (int line = 0; line < nlines; ++line) {
            int c[3];
            c[1] = line % e[1];
            c[2] = line / e[1];
            for (int i = 0; i < e[0]; ++i) {
                const int f = fbase + line * e[0] + i;
                full[f] = 0;
                if (!pt[f]) continue;
                c[0] = i;
                bool ok = true;
                for (int t = 0; t < nax && ok; ++t) {
                    if (t == a) continue;
                    const int g0 = nbr(f, c, t, -1), g1n = nbr(f, c, t, 1);
                    ok = g0 >= 0 && g1n >= 0 && pt[g0] && pt[g1n];
                }
                full[f] = ok ? 1 : 0;
            }
        }
    }
    const double smax = riemann.compute_flux(AL, AR, m, Fp, box);   // the flux of the point values where there are any, else of the averages
    F.resize(static_cast<size_t>(nf));
    for (int a = 0; a < nax; ++a) {
        const int e[3] = {nx + (a == 0), ny + (a == 1), nz + (a == 2)};
        const long long st[3] = {1, e[0], static_cast<long long>(e[0]) * e[1]};
        const int fbase = a == 0 ? m.xface(0, 0, 0) : (a == 1 ? m.yface(0, 0, 0) : m.zface(0, 0, 0));
        const int nlines = e[1] * e[2];
        const auto nbr = [&](int f, const int* c, int t, int s) -> int {
            const int ct = c[t] + s;
            if (ct >= 0 && ct < dims[t]) return f + s * static_cast<int>(st[t]);
            if (!periodic[t]) return -1;
            return f - s * (dims[t] - 1) * static_cast<int>(st[t]);
        };
#pragma omp parallel for schedule(static) if (nf >= kOmpMinWork)
        for (int line = 0; line < nlines; ++line) {
            int c[3];
            c[1] = line % e[1];
            c[2] = line / e[1];
            for (int i = 0; i < e[0]; ++i) {
                const int f = fbase + line * e[0] + i;
                c[0] = i;
                if (full[f]) {
                    int nb[2][2];
                    int cnt = 0;
                    for (int t = 0; t < nax; ++t) {
                        if (t == a) continue;
                        nb[cnt][0] = nbr(f, c, t, -1);
                        nb[cnt][1] = nbr(f, c, t, 1);
                        ++cnt;
                    }
                    const State* nf[2][2];
                    for (int u = 0; u < cnt; ++u)
                        for (int s = 0; s < 2; ++s) nf[u][s] = &Fp[nb[u][s]];
                    F[f] = fourth_corrected_flux(Fp[f], cnt, nf);
                } else if (pt[f]) {   // a point value without the full correction: back to the flux of the averaged states
                    double sm = 0.0;
                    F[f] = riemann.face_flux(UL[f], UR[f], a, sm);
                } else {
                    F[f] = Fp[f];
                }
            }
        }
    }
    return smax;
}

}   // namespace fv
