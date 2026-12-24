// Spatial schemes: HLLC-family Riemann solvers, TVD limiters, MUSCL reconstruction.
#pragma once

#include <functional>

#include "fv/Core.hpp"

namespace fv {

// ---------------------------------------------------------------------------
// Riemann solvers
// ---------------------------------------------------------------------------

// Approximate Riemann solver variants.
enum class RiemannType { HLLC, LowMachHLLC };

// Accepts GUI labels ("HLLC (Low-Mach Thornber)") and short aliases ("lowmach").
RiemannType parse_riemann(const std::string& s);

enum class Limiter;   // defined below

// The cut-cell wall's part of a fused 2-D pass: per face of the mesh, bit 0 / 1: the left / right state is the one in UL / UR (it replaces
// the reconstruction, as the wall's states replace it in the two-pass path); bit 2: the face's flux is also written to `F` (the wall reads it).
struct FaceOverride {
    const std::vector<unsigned char>* bits = nullptr;
    Field* F = nullptr;
};

// HLLC-family face-flux solver (stateless, thread-safe).
// The faces whose wave speed counts in the maximum a flux routine returns: the faces of the cells i0 <= i < i1, j0 <= j < j1, k0 <= k < k1
// (x faces i0 .. i1, y faces j0 .. j1, z faces k0 .. k1 along their own axis). An MPI strip that computes the flux balance on its cells and the
// halo layers around them counts only its own faces: the others are partly reconstructed and are the neighbour's.
struct SpeedBox {
    int i0 = 0, i1 = 0, j0 = 0, j1 = 0, k0 = 0, k1 = 1;
    bool counts(int axis, int i, int j, int k) const {
        return i >= i0 && i < i1 + (axis == 0) && j >= j0 && j < j1 + (axis == 1) && k >= k0 && k < k1 + (axis == 2);
    }
};

class RiemannSolver {
public:
    RiemannSolver() = default;
    // Solver of the given type. `shock_blend` > 0 switches on the shock-face dissipation (see face_flux).
    RiemannSolver(const EOS& eos, RiemannType type, double shock_blend = 0.0) : eos_(eos), type_(type), shock_blend_(shock_blend) {}

    // Numerical flux at every face of `mesh`; returns the maximum wave speed.
    // `box` (optional): only the faces of the box count in the returned speed.
    double compute_flux(const FaceField& UL, const FaceField& UR, const Mesh& mesh, Field& F, const SpeedBox* box = nullptr) const;

    // Flux through one face normal to xis (0 = x, 1 = y, 2 = z); smax receives max(|S_L|, |S_R|).
    State face_flux(const State& UL, const State& UR, int axis, double& smax) const;

    // Fluxes of n faces: face k lies between UL[k] and UR[k] and is normal to axis[k] (0, 1, 2); F[k] and smax[k] get
    // what face_flux gives, bit for bit (four faces at a time with AVX2 where the CPU has it, else one by one).
    void face_flux_batch(const State* UL, const State* UR, const int* axis, int n, State* F, double* smax) const;

    // First-order scheme on a 2-D mesh (nz = 1) in one pass over rows of faces: R gets the flux balance of the cells,
    // ((0 - (Fr dy - Fl dy)) - (Ft dx - Fb dx)) / area, of the fluxes between the cell states U; the faces of the sides take UL / UR
    // (BoundaryManager::apply_boundary_conditions; the faces between two cells need not be set) and the face fluxes are never
    // stored. Same values as compute_flux followed by the divergence. Returns the maximum wave speed. `ov`: the faces whose states are given and
    // whose fluxes are kept (the cut-cell wall).
    double first_order_residual_2d(const FaceField& UL, const FaceField& UR, const Field& U, const Mesh& m, Field& R,
                                   const FaceOverride* ov = nullptr) const;
    // The first-order scheme for a block of the adaptive mesh, as MusclReconstruction::block_residual: the cells two or more inside the sides of `m`.
    double block_residual(const Field& U, const Mesh& m, Field& R, const char* keep = nullptr) const;

    // Like face_flux_batch for faces whose left / right states are the MUSCL reconstruction from the primitive states
    // W[st[4k]] .. W[st[4k+3]] (two cells each side of face k) with limiter `lim`: wl = c1 + 0.5 phi(c1 - c0, c2 - c1),
    // wr = c2 - 0.5 phi(c3 - c2, c2 - c1) per variable, converted to conservative form. Bit-identical to doing so one face at a time.
    // `planar`: a 2-D run (rho w = 0 everywhere): the fifth variable is not reconstructed, its face states are +0 (the same bits).
    void muscl_face_flux_batch(Limiter lim, const State* W, const int* st, const int* axis, int n, State* F, double* smax,
                               bool planar = false) const;

    // The same for the faces of one line of the uniform mesh, normal to `axis`: the primitive state is stored per variable (plane q
    // at W + q * plane) and face k of the batch has its four stencil points at base + k + p * stride, p = 0 .. 3.
    void muscl_line_flux_batch(Limiter lim, const double* W, size_t plane, size_t base, size_t stride, int axis, int n, State* F,
                               double* smax, bool planar) const;

    // Solver variant.
    RiemannType type() const { return type_; }
    // The shock-face dissipation threshold (0: off).
    double shock_blend() const { return shock_blend_; }

private:
    State hllc(const State& UL, const State& UR, int axis, double& smax) const;
    State hllc_core(const State& WL, const State& WR, const State& UL, const State& UR, double inv_L, double inv_R, double c_L,
                    double c_R, int axis, double& smax) const;
    State lowmach_flux(const State& WL, const State& WR, double inv_L, double inv_R, int axis, double& smax) const;

    EOS eos_;
    RiemannType type_ = RiemannType::HLLC;
    double shock_blend_ = 0.0;
};

// ---------------------------------------------------------------------------
// TVD limiters  phi(a, b): a = upwind delta, b = downwind delta
// ---------------------------------------------------------------------------

// TVD slope limiters for MUSCL reconstruction.
enum class Limiter { Minmod = 0, VanLeer = 1, MC = 2, Koren = 3, Superbee = 4 };

// Limiter from its name (case-insensitive); unknown names throw std::invalid_argument.
Limiter parse_limiter(const std::string& s);

// Face reconstruction of the second-order path: the limited linear MUSCL profile, or a WENO reconstruction (3 or 5 point
// stencil per side).
enum class Reconstruction { Muscl, Weno5 };
// Scheme from its parameter value ("muscl", "weno5"; case-insensitive).
Reconstruction parse_reconstruction(const std::string& s);

// Sign of x (0 for 0).
inline double sgn(double x) { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); }

// Minmod: 0.5 (sgn a + sgn b) min(|a|, |b|).
inline double lim_minmod(double a, double b) { return 0.5 * (sgn(a) + sgn(b)) * std::min(std::abs(a), std::abs(b)); }
// Van Leer: harmonic mean 2ab/(a+b) when ab > 0, else 0.
inline double lim_vanleer(double a, double b) {
    const double ab = a * b;
    return (ab > 0) ? 2.0 * ab / (a + b) : 0.0;
}
// Monotonized central: minmod(2a, (a+b)/2, 2b).
inline double lim_mc(double a, double b) {
    if (!(a * b > 0)) return 0.0;
    return std::min(std::min(2.0 * std::abs(a), 0.5 * std::abs(a + b)), 2.0 * std::abs(b)) * sgn(a);
}
// Koren: minmod(2a, (2a+b)/3, 2b), third order in smooth regions.
inline double lim_koren(double a, double b) {
    if (!(a * b > 0)) return 0.0;
    return std::fmin(std::fmin(2.0 * std::abs(a), std::abs(2.0 * a + b) / 3.0), 2.0 * std::abs(b)) * sgn(a);
}
// Superbee: maxmod(minmod(2a, b), minmod(a, 2b)).
inline double lim_superbee(double a, double b) {
    const double x = std::abs(a), y = std::abs(b);
    return 0.5 * (sgn(a) + sgn(b)) * std::min(2.0 * std::min(x, y), std::max(x, y));
}
// Dispatch phi(a, b) to the chosen limiter.
inline double apply_limiter(Limiter l, double a, double b) {
    switch (l) {
    case Limiter::Minmod: return lim_minmod(a, b);
    case Limiter::VanLeer: return lim_vanleer(a, b);
    case Limiter::MC: return lim_mc(a, b);
    case Limiter::Superbee: return lim_superbee(a, b);
    default: return lim_koren(a, b);
    }
}

// ---------------------------------------------------------------------------
// MUSCL reconstruction
// ---------------------------------------------------------------------------

// Ghost-cell depth required by the MUSCL stencil (== MPI halo depth).
constexpr int kHaloDepth = 2;

// Optional halos (MPI neighbours or periodic wrap-around) in *conservative* variables,
// kHaloDepth slices deep (d = 0 is the slice farthest from the interface):
//   b / t  : below / above  [ (d*nz + k)*nx + i ]
//   l / r  : left / right   [ (k*ny + j)*kHaloDepth + d ]
//   f / bk : front / back   [ (d*ny + j)*nx + i ]          (3-D only)
// With nz = 1 these reduce to the 2-D layouts [d*nx + i] and [j*kHaloDepth + d]. `depth` is the number of slices of
// every halo supplied (kHaloDepth for MUSCL and WENO3-Z, 3 for WENO5-Z, which reads its ghost cells from them).
struct Halos {
    int depth = kHaloDepth;
    const Field* b = nullptr;    // below
    const Field* t = nullptr;    // above
    const Field* l = nullptr;    // left
    const Field* r = nullptr;    // right
    const Field* f = nullptr;    // front (z-min)
    const Field* bk = nullptr;   // back (z-max)
    // WENO5-Z only: cells (row-major, 1 = solid cell of an immersed body). A face with such a cell among its six takes the
    // four-cell WENO3-Z stencil: the wall's ghost cells are two deep, the third cell would be a cell at rest inside the body.
    const std::vector<char>* narrow = nullptr;
    // The same flags (1 = solid) for the cells of the MPI halos l, r, b, t, in the layout of the state halos: a face at a strip interface
    // reads three cells across it. Null on a side without such a halo.
    const std::vector<char>* narrow_l = nullptr;
    const std::vector<char>* narrow_r = nullptr;
    const std::vector<char>* narrow_b = nullptr;
    const std::vector<char>* narrow_t = nullptr;
    // WENO only, two-pass path (positivity_fallback): cells (row-major, 1 = flagged) whose update left the admissible set. Every face with
    // a flagged cell on one side takes the two cell values as its states (first order). Null: nothing is overridden.
    const std::vector<char>* fallback = nullptr;
    // Per axis (x, y, z): the halo of that axis is the wrap-around of a periodic axis, so a flagged cell counts on the other side of the
    // seam too (both copies of a seam face must agree). A side without it (physical ghost layer) has no flags beyond the domain.
    bool fallback_wrap[3] = {false, false, false};
    // The flags of the cells in the halos of an MPI interface, in the layout of the state halos l, r, b, t (slot 0 of each State: 0 or 1).
    const Field* fallback_l = nullptr;
    const Field* fallback_r = nullptr;
    const Field* fallback_b = nullptr;
    const Field* fallback_t = nullptr;
};

// Face states by MUSCL (limited slopes) or WENO3-Z / WENO5-Z, and the fused residuals built on them.
// Face-state positivity of the WENO reconstructions (primitive variables): a face state whose density, or whose pressure plus p_inf, falls
// below kFaceFloor times that of the cell it belongs to (or is not a number) is replaced by the cell's own primitive state. Where the
// reconstruction keeps a face near its cell it changes nothing; at the edge of a vacuum it stops a face from reaching the floor of
// cons_to_prim, whose velocity (momentum over the floored density) would set the time step.
constexpr double kFaceFloor = 1e-2;
inline void keep_positive(State& w, const State& own, double p_inf) {
    if (!(w[0] >= kFaceFloor * own[0]) || !(w[3] + p_inf >= kFaceFloor * (own[3] + p_inf))) w = own;
}

// flux_quadrature = fourth: the arithmetic of one face, shared by the uniform two-pass path and the adaptive engine (the same bits).
// `g1` = gamma - 1 and `gp` = gamma p_inf (0 for an ideal gas): positive density and pressure without a division, the pressure, and the shock
// sensor of the Riemann solver on the two states of a face.
struct FourthEos {
    double g1 = 0.0, gp = 0.0;
    bool positive(const State& u) const {
        return u[0] > 0.0 && g1 * (u[3] * u[0] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4])) > gp * u[0];
    }
    double pressure(const State& u) const { return g1 * (u[3] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / u[0]) - gp; }
    // a face whose states are positive and, with the shock blend sb > 0, whose pressure jump is below sb times the smaller pressure
    bool quiet(const State& l, const State& r, double sb) const {
        if (!positive(l) || !positive(r)) return false;
        if (sb > 0.0) {
            const double pL = pressure(l), pR = pressure(r);
            if (std::abs(pR - pL) > sb * std::min(pL, pR)) return false;
        }
        return true;
    }
};
// The point values of a face from its averaged states ul / ur and those of its two neighbours along each of the `cnt` transverse axes
// (n[u][0] below, n[u][1] above): U - (1/24) sum_t d2_t U. False (pl, pr undefined) when a point value is not positive.
inline bool fourth_point_values(const FourthEos& e, const State& ul, const State& ur, int cnt, const State* const nl[2][2],
                                const State* const nr[2][2], State& pl, State& pr) {
    pl = ul;
    pr = ur;
    for (int q = 0; q < kNVar; ++q) {
        double dl = 0.0, dr = 0.0;
        for (int u = 0; u < cnt; ++u) {
            dl += (*nl[u][1])[q] - 2.0 * ul[q] + (*nl[u][0])[q];
            dr += (*nr[u][1])[q] - 2.0 * ur[q] + (*nr[u][0])[q];
        }
        pl[q] -= dl / 24.0;
        pr[q] -= dr / 24.0;
    }
    return e.positive(pl) && e.positive(pr);
}
// The flux of a face average from the flux of its point values fp and those of its neighbours: F + (1/24) sum_t d2_t F.
inline State fourth_corrected_flux(const State& fp, int cnt, const State* const nf[2][2]) {
    State out;
    for (int q = 0; q < kNVar; ++q) {
        double d = 0.0;
        for (int u = 0; u < cnt; ++u) d += (*nf[u][1])[q] - 2.0 * fp[q] + (*nf[u][0])[q];
        out[q] = fp[q] + d / 24.0;
    }
    return out;
}
// The conserved WENO5-Z face states ul, ur (from the cells 2 | 3 of the six cells cell(0) .. cell(5)) as reconstruct_conserved gives them, once the six-cell
// WENO5-Z values are in ul / ur: where a state is not admissible (not positive, or density or pressure beyond the range of the six cells widened
// by its own width) both take the states of the two cells next to the face.
template <class Cell>
inline void fourth_admissible(const FourthEos& e, Cell cell, State& ul, State& ur) {
    bool ok = e.positive(ul) && e.positive(ur);
    if (ok) {
        double rlo = 1e300, rhi = -1e300, plo = 1e300, phi = -1e300;
        for (int k = 0; k < 6; ++k) {
            const State u = cell(k);
            const double pc = e.g1 * (u[3] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / u[0]) - e.gp;
            rlo = std::min(rlo, u[0]);
            rhi = std::max(rhi, u[0]);
            plo = std::min(plo, pc);
            phi = std::max(phi, pc);
        }
        // a smooth extremum puts the face value a little beyond the cell averages: the range is widened by its own width
        const double rw = rhi - rlo, pw = phi - plo;
        rlo -= rw;
        rhi += rw;
        plo -= pw;
        phi += pw;
        for (const State* st : {&ul, &ur}) {
            const double pf = e.g1 * ((*st)[3] - 0.5 * ((*st)[1] * (*st)[1] + (*st)[2] * (*st)[2] + (*st)[4] * (*st)[4]) / (*st)[0]) - e.gp;
            ok = ok && (*st)[0] >= rlo && (*st)[0] <= rhi && pf >= plo && pf <= phi;
        }
    }
    if (ok) return;
    ul = cell(2);
    ur = cell(3);
}

class MusclReconstruction {
public:
    // Reconstruction with limiter `lim`.
    // `weno_eps`: relative regularisation of the WENO smoothness indicators (WENO only).
    MusclReconstruction(const EOS& eos, Limiter lim, Reconstruction scheme = Reconstruction::Muscl, double weno_eps = 1e-6)
        : eos_(eos), lim_(lim), scheme_(scheme), weno_eps_(weno_eps) {}

    // Upgrade first-order face states (in place) to 2nd-order MUSCL states.
    // Physical-boundary faces keep their 1st-order ghost states; MPI-interface
    // faces are upgraded when the matching halo is supplied.
    void reconstruct(FaceField& UL, FaceField& UR, const Field& U, int nx, int ny, const Halos& h = {}) const;
    // 3-D version (z-sweep added); m gives nx, ny, nz.
    void reconstruct_3d(FaceField& UL, FaceField& UR, const Field& U, const Mesh& m, const Halos& h = {}) const;

    // The fluxes of every face of `m` in one pass, for any reconstruction: faces with a full stencil are reconstructed and
    // sent to the Riemann solver together (the vector kernels), without storing their left / right states.
    // The other faces (physical sides without a ghost layer) take the first-order states in UL / UR, which must hold the
    // faces of the sides (BoundaryManager::apply_boundary_conditions), through the conservative-primitive round trip.
    // F gets what reconstruct (or reconstruct_3d) followed by RiemannSolver::compute_flux gives, bit for bit; returns the
    // maximum wave speed. With WENO5-Z the halos are three cells deep and `h.narrow` marks the solid cells (four-cell stencil).
    double muscl_fluxes(const RiemannSolver& riemann, const FaceField& UL, const FaceField& UR, const Field& U, const Mesh& m,
                        const Halos& h, Field& F) const;

    // The same with the flux balance of the cells taken in the same pass, over tiles of the mesh: a tile keeps the primitive state of its
    // cells and of the two or three beyond its faces, and the fluxes of a row (3-D: of a plane) of faces, so nothing of the size of the
    // mesh is stored. R gets what muscl_fluxes and the divergence of the face fluxes give, bit for bit: ((0 - (Fr dy - Fl dy)) -
    // (Ft dx - Fb dx)) / area in 2-D, (((0 - (Fr Ax - Fl Ax)) - (Ft Ay - Fb Ay)) - (Fk Az - Ff Az)) / volume in 3-D. Returns the maximum
    // wave speed. `ov`: the faces whose states are given (they replace the reconstructed ones) and whose fluxes are kept (the cut-cell
    // wall); the same bits as the two passes with those states. `tile`: the edge of the tiles in cells (tests; 0: from the mesh and the
    // number of threads).
    double muscl_residual(const RiemannSolver& riemann, const FaceField& UL, const FaceField& UR, const Field& U, const Mesh& m, const Halos& h,
                          Field& R, const FaceOverride* ov = nullptr, int tile = 0) const;

    // The same for one tile that comes as a block of its own (the adaptive mesh): the residual of the cells of `m` that lie two or more cells
    // (WENO5-Z: three) inside its sides, on the calling thread. The cells beyond the inner ones are read straight across each side only: the edges
    // and corners of the block need no value. R has one entry per cell of the block at least; only the inner ones are written.
    // `keep`: per cell of the block, whether its residual is wanted (null: all): the speed of a face between two others does not count.
    double block_residual(const RiemannSolver& riemann, const Field& U, const Mesh& m, Field& R, const char* keep = nullptr) const;

    // WENO3-Z / WENO5-Z of the CONSERVED cell averages (not the primitives) on the faces with a full stencil of a uniform mesh (2-D when nz = 1): the
    // face-averaged states of the fourth-order flux (flux_quadrature = fourth). The other faces keep what UL / UR hold. Halos as for the other
    // reconstructions (three cells deep with WENO5-Z). Scalar.
    void reconstruct_conserved(FaceField& UL, FaceField& UR, const Field& U, const Mesh& m, const Halos& h) const;

    // The flux balance of a 2-D mesh with flux_quadrature = fourth in one pass over rows (a block of rows per thread): the conserved reconstruction, the
    // point values, the Riemann solves and the transverse correction of fourth_order_fluxes, then the divergence, with the face states and fluxes kept
    // for a few rows only. R gets what reconstruct_conserved, fourth_order_fluxes and the divergence of the face fluxes give, bit for bit; returns the
    // maximum wave speed. UL / UR must hold the faces of the sides (BoundaryManager::apply_boundary_conditions); `periodic` flags the x and y axes.
    double fourth_order_residual_2d(const RiemannSolver& riemann, const FaceField& UL, const FaceField& UR, const Field& U, const Mesh& m, const Halos& h,
                                    const bool periodic[2], Field& R, const SpeedBox* box = nullptr) const;
    // The same for a 3-D mesh (nz > 1), in tiles (a strip of rows times a block of planes, streamed plane by plane, with a ring of planes for the
    // transverse correction along z); the balance is ((0 - (Fr Ax - Fl Ax)) - (Ft Ay - Fb Ay)) - (Fk Az - Ff Az)) * (1 / volume). `periodic` flags x, y, z.
    double fourth_order_residual_3d(const RiemannSolver& riemann, const FaceField& UL, const FaceField& UR, const Field& U, const Mesh& m, const Halos& h,
                                    const bool periodic[3], Field& R, const SpeedBox* box = nullptr) const;
    // Both for a block of the adaptive mesh (block_residual): the cells three or more inside the sides of `m`. Read beyond the inner cells: up to three
    // cells across a side, at most two beyond it (3-D: along both other axes together) beside the inner ones.
    double fourth_block_residual(const RiemannSolver& riemann, const Field& U, const Mesh& m, Field& R, const char* keep = nullptr) const;

    // The WENO3-Z value (the four-cell fallback stencil of WENO5-Z) at the face on the right of c1 from the cells (c0, c1, c2) (the
    // right-hand state of the same face is weno3_value(c3, c2, c1)): the very function the uniform reconstruction calls, so another
    // engine (the adaptive face list) gets the same bits. `weno_eps`: the relative regularisation of the scheme.
    double weno3_value(double c0, double c1, double c2) const;
    // The WENO5-Z value at the face on the right of c2 from the cells (c0 .. c4); the right-hand state of the same face is
    // weno5_value(c5, c4, c3, c2, c1) of the six cells c0 .. c5. The function the uniform reconstruction calls, as weno3_value.
    double weno5_value(double c0, double c1, double c2, double c3, double c4) const;
    // The conservative WENO3-Z (`five` false: the four primitive cells W[st[4k .. 4k+3]] of face k) or WENO5-Z (`five`: the six cells
    // W[st[6k .. 6k+5]]) states of n faces of the adaptive engine, in order along the normal: UL[k] = prim_to_cons of weno3_value(c0, c1, c2)
    // (weno5_value(c0 .. c4)) of every variable, UR[k] that of weno3_value(c3, c2, c1) (weno5_value(c5, c4, c3, c2, c1)). Vector kernels
    // where the CPU has them; the same bits as one scalar call per face.
    // With conserved input the outputs are the raw interpolants. The caller applies fourth_admissible to the pair.
    void weno_face_states(bool five, const State* W, const int* st, int n, State* UL, State* UR, bool conserved = false) const;
    // Active limiter.
    Limiter limiter() const { return lim_; }
    // Active face reconstruction.
    Reconstruction scheme() const { return scheme_; }

private:
    // WENO3-Z (`five` false: four cells per face, a primitive state padded by 2 cells) and WENO5-Z (six cells, padded by 3) on the
    // uniform mesh: a side with a halo (periodic wrap, physical ghost layers or an MPI neighbour) reads it and its boundary faces
    // are reconstructed, a side without one replicates the edge cell (first-order boundary face). With MPI the halo is
    // three cells deep for WENO5-Z. Faces of the 2-D layout when nz = 1. Vector kernels (SchemesSimd.cpp) where the CPU has them.
    void reconstruct_weno(FaceField& UL, FaceField& UR, const Field& U, int nx, int ny, int nz, const Halos& h) const;

    EOS eos_;
    Limiter lim_;
    Reconstruction scheme_;
    double weno_eps_;
};

// The fluxes of the faces of a uniform mesh from the face-averaged left / right states UL / UR (conserved), with the fourth-order transverse
// correction: point values U - (1/24) sum_t d2_t U, the Riemann solver on them, F + (1/24) sum_t d2_t F (d2_t: second difference over the
// neighbouring faces of the same family along the transverse axis t; periodic[t] wraps). A face keeps the flux of the averaged states where its
// full correction cannot be made: a face that is not reconstructed (no full stencil), a transverse neighbour or neighbour of it that does not exist,
// the shock sensor of the Riemann solver firing on it or on them, or a non-positive density or pressure of a point value. Returns the maximum wave
// speed. `h` tells which sides have a halo (their boundary faces are reconstructed).
double fourth_order_fluxes(const RiemannSolver& riemann, const EOS& eos, const FaceField& UL, const FaceField& UR, const Mesh& m, const Halos& h,
                           const bool periodic[3], Field& F, const SpeedBox* box = nullptr);

}   // namespace fv
