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
class RiemannSolver {
public:
    RiemannSolver() = default;
    // Solver of the given type. `shock_blend` > 0 switches on the shock-face dissipation (see face_flux).
    RiemannSolver(const EOS& eos, RiemannType type, double shock_blend = 0.0) : eos_(eos), type_(type), shock_blend_(shock_blend) {}

    // Numerical flux at every face of `mesh`; returns the maximum wave speed.
    double compute_flux(const Field& UL, const Field& UR, const Mesh& mesh, Field& F) const;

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
    double first_order_residual_2d(const Field& UL, const Field& UR, const Field& U, const Mesh& m, Field& R,
                                   const FaceOverride* ov = nullptr) const;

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

// TVD slope limiters, from most diffusive (Minmod) to most compressive (MC).
enum class Limiter { Minmod = 0, VanLeer = 1, MC = 2, Koren = 3 };

// Limiter from its name (case-insensitive); unknown names throw std::invalid_argument.
Limiter parse_limiter(const std::string& s);

// Face reconstruction of the second-order path: the limited linear MUSCL profile, or a WENO reconstruction (3 or 5 point
// stencil per side).
enum class Reconstruction { Muscl, Weno3, Weno5 };
// Scheme from its parameter value ("muscl", "weno3", "weno5"; case-insensitive).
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
// Dispatch phi(a, b) to the chosen limiter.
inline double apply_limiter(Limiter l, double a, double b) {
    switch (l) {
    case Limiter::Minmod: return lim_minmod(a, b);
    case Limiter::VanLeer: return lim_vanleer(a, b);
    case Limiter::MC: return lim_mc(a, b);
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
// MUSCL-Hancock under MPI (strips along y or x): the two ranks of an interface each predict their own cells, so the rank hands the predicted
// states of its two edge rows (columns) to the neighbours: `to_lo` = the states on the low side of the faces of its first row (one State per
// column; along x, of its first column, one per row), `to_hi` = those on the high side of the faces of its last row (column); `from_lo` / `from_hi` receive the neighbours' states across its lower /
// upper interface (empty where there is no neighbour). Called once per residual by every rank.
using FaceExchange = std::function<void(const Field& to_lo, const Field& to_hi, Field& from_lo, Field& from_hi)>;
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
    // MUSCL-Hancock only: cells (row-major, 1 = solid cell of an immersed body, ghost cells included) whose face states are not predicted: the
    // flux difference of a cell inside the body says nothing about the flow, so its states stay as reconstructed. Null: every cell is predicted.
    const std::vector<char>* solid = nullptr;
    // MUSCL-Hancock only: per cell, the sides (bit s of Face order: left, right, bottom, top, front, back) whose neighbour is a solid cell
    // (solid_side_mask). A state of a cell on such a side is not predicted: the flux through a wall face is then made of two states of the
    // time level of the ghost cells (which are filled from the state at the start of the step). Null: none.
    const std::vector<unsigned char>* solid_sides = nullptr;
    // MUSCL-Hancock only, MPI strips: the exchange of the predicted states across the interfaces (empty: none) and the axis the strips are cut
    // along: 'y' swaps the edge rows (index i, or k * nx + i in 3-D), 'x' the edge columns (index j, or k * ny + j)
    FaceExchange exchange_faces{};
    char exchange_axis = 'y';
    // MUSCL-Hancock only: the sides (Face order: left, right, bottom, top, front, back) that are a reflecting wall of this (sub)domain, and the ghost
    // state the wall condition makes of a cell state. The cell next to such a side is predicted, so its ghost is built from the predicted state: the
    // flux through the wall is then the wall's pressure alone, and a closed box keeps its mass and energy.
    bool wall_side[6] = {false, false, false, false, false, false};
    std::function<State(int side, const State& inner)> wall_ghost;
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
class MusclReconstruction {
public:
    // Reconstruction with limiter `lim`.
    // `weno_eps`: relative regularisation of the WENO smoothness indicators (WENO only).
    MusclReconstruction(const EOS& eos, Limiter lim, Reconstruction scheme = Reconstruction::Muscl, double weno_eps = 1e-6)
        : eos_(eos), lim_(lim), scheme_(scheme), weno_eps_(weno_eps) {}

    // Upgrade first-order face states (in place) to 2nd-order MUSCL states.
    // Physical-boundary faces keep their 1st-order ghost states; MPI-interface
    // faces are upgraded when the matching halo is supplied.
    void reconstruct(Field& UL, Field& UR, const Field& U, int nx, int ny, const Halos& h = {}) const;
    // 3-D version (z-sweep added); m gives nx, ny, nz.
    void reconstruct_3d(Field& UL, Field& UR, const Field& U, const Mesh& m, const Halos& h = {}) const;

    // The fluxes of every face of `m` in one pass, for any reconstruction: faces with a full stencil are reconstructed and
    // sent to the Riemann solver together (the vector kernels), without storing their left / right states.
    // The other faces (physical sides without a ghost layer) take the first-order states in UL / UR, which must hold the
    // faces of the sides (BoundaryManager::apply_boundary_conditions), through the conservative-primitive round trip.
    // F gets what reconstruct (or reconstruct_3d) followed by RiemannSolver::compute_flux gives, bit for bit; returns the
    // maximum wave speed. With WENO5-Z the halos are three cells deep and `h.narrow` marks the solid cells (four-cell stencil).
    double muscl_fluxes(const RiemannSolver& riemann, const Field& UL, const Field& UR, const Field& U, const Mesh& m,
                        const Halos& h, Field& F) const;

    // The same for a 2-D mesh (nz = 1), with the flux balance of the cells taken in the same pass: R gets what muscl_fluxes
    // followed by the divergence of the face fluxes, ((0 - (Fr dy - Fl dy)) - (Ft dx - Fb dx)) / area, gives, but the face
    // fluxes never go to memory (a row of them at a time). Returns the maximum wave speed. `ov`: the faces whose states are given (they
    // replace the reconstructed ones) and whose fluxes are kept (the cut-cell wall); the same bits as the two passes with those states.
    double muscl_residual_2d(const RiemannSolver& riemann, const Field& UL, const Field& UR, const Field& U, const Mesh& m,
                             const Halos& h, Field& R, const FaceOverride* ov = nullptr) const;

    // The same for a 3-D mesh (nz > 1): the balance ((0 - (Fr Ax - Fl Ax)) - (Ft Ay - Fb Ay)) - (Fk Az - Ff Az)) * (1 / volume) in the
    // same pass, a plane of cells at a time (the face fluxes of a plane are kept, not the whole face array). `ov`: as in 2-D.
    double muscl_residual_3d(const RiemannSolver& riemann, const Field& UL, const Field& UR, const Field& U, const Mesh& m,
                             const Halos& h, Field& R, const FaceOverride* ov = nullptr) const;

    // MUSCL-Hancock predictor of a 2-D mesh (nz = 1) on the face states that `reconstruct` left in UL / UR: the four states of every cell
    // (its side of the two x faces and the two y faces) are advanced by `half_dt` with the cell's own flux difference,
    // U -= half_dt * ((F(right) - F(left)) / dx + (F(top) - F(bottom)) / dy). A state that would leave the admissible set (density or pressure
    // not positive) stays as it was. The ghost side of a boundary face is not predicted; `periodic_x` / `periodic_y` (wrap-around halos in
    // use) copy the predicted state to the second copy of the seam face. The cells of `solid` (Halos::solid; null: none) are not predicted.
    // `source` (null: none) is the cell field dU/dt of the body force and the sources (not the viscous term, which only the corrector sees): the states
    // also move by half_dt * source, so a steady balance of flux divergence and source leaves them where they were. Returns the number of
    // states left as they were.
    // `exchange` (null: none) swaps the predicted states of the edge rows ('y' strips) or columns ('x' strips, `exchange_axis`) with the
    // neighbours (Halos::exchange_faces) and puts the received ones on the faces of the interfaces.
    int hancock_predict(Field& UL, Field& UR, const Mesh& m, double half_dt, bool periodic_x, bool periodic_y,
                        const std::vector<char>* solid = nullptr, const Field* source = nullptr, const FaceExchange* exchange = nullptr,
                        const std::vector<unsigned char>* solid_sides = nullptr, char exchange_axis = 'y') const;
    // After hancock_predict / hancock_predict_3d: the ghost side of the faces on the sides h.wall_side marks is made again from the predicted state of
    // the cell next to it (h.wall_ghost).
    void hancock_wall_ghosts(Field& UL, Field& UR, const Mesh& m, const Halos& h) const;
    // The same for a cell of a 3-D mesh: the six limited states (low / high side along x, y, z) and the flux differences added as (x + y) + z.
    static int hancock_cell_3d(const EOS& eos, double hx, double hy, double hz, double half_dt, const State* src, State& xl, State& xr, State& yb,
                               State& yt, State& zf, State& zk);
    // The predictor of one cell of a 2-D mesh: its limited states on the low / high side along x and along y (conservative), each advanced by
    // half_dt times the cell's own flux difference (the expression hancock_predict uses, with hx = half_dt / dx, hy = half_dt / dy) and by
    // half_dt * src (the cell's body force and sources dU/dt; null: none). A state that would leave the admissible set stays as it was.
    // Returns how many stayed. The cell-based AMR calls it per leaf, so a level-0 mesh gets the bits of the uniform solver.
    static int hancock_cell_2d(const EOS& eos, double hx, double hy, double half_dt, const State* src, State& xl, State& xr, State& yb, State& yt);
    // The same on a 3-D mesh (a flux difference per axis, the sum taken as (x + y) + z); `periodic` per axis x, y, z. The exchange swaps planes
    // of nx * nz states (index k * nx + i) across the interfaces of strips along y, or of ny * nz states (index k * ny + j) along x.
    int hancock_predict_3d(Field& UL, Field& UR, const Mesh& m, double half_dt, const bool periodic[3], const std::vector<char>* solid = nullptr,
                           const Field* source = nullptr, const FaceExchange* exchange = nullptr,
                           const std::vector<unsigned char>* solid_sides = nullptr, char exchange_axis = 'y') const;

    // MUSCL-Hancock residual of a 2-D mesh in one pass over rows (a block of rows per thread), the face states and fluxes kept for a few
    // rows only: R gets what reconstruct, hancock_predict, RiemannSolver::compute_flux and the divergence of the face fluxes give, bit for
    // bit (the face states of a cell come from the vector kernels where the CPU has them). UL / UR must hold the faces of the sides
    // (BoundaryManager::apply_boundary_conditions) and `h` the halos as for muscl_residual_2d; `periodic_x` / `periodic_y` as for
    // hancock_predict, with the same `source`. `reverted` (if not null) receives the number of states hancock_predict would have left
    // unpredicted. Returns the maximum wave speed.
    double hancock_residual_2d(const RiemannSolver& riemann, const Field& UL, const Field& UR, const Field& U, const Mesh& m, const Halos& h,
                               double half_dt, bool periodic_x, bool periodic_y, Field& R, long long* reverted = nullptr,
                               const Field* source = nullptr) const;

    // The 3-D twin of hancock_residual_2d (plane-pipelined; `periodic` as for hancock_predict_3d, `source` the cell source dU/dt): bit for bit
    // what reconstruct_3d, hancock_predict_3d, hancock_wall_ghosts, the Riemann solver and the divergence give. With `h.exchange_faces`
    // the interface y faces take the neighbours' predicted states (index k * nx + i).
    double hancock_residual_3d(const RiemannSolver& riemann, const Field& UL, const Field& UR, const Field& U, const Mesh& m, const Halos& h,
                               double half_dt, const bool periodic[3], Field& R, long long* reverted = nullptr,
                               const Field* source = nullptr) const;

    // WENO3-Z / WENO5-Z of the CONSERVED cell averages (not the primitives) on the faces with a full stencil of a uniform mesh (2-D when nz = 1): the
    // face-averaged states of the fourth-order flux (flux_quadrature = fourth). The other faces keep what UL / UR hold. Halos as for the other
    // reconstructions (three cells deep with WENO5-Z). Scalar.
    void reconstruct_conserved(Field& UL, Field& UR, const Field& U, const Mesh& m, const Halos& h) const;

    // The flux balance of a 2-D mesh with flux_quadrature = fourth in one pass over rows (a block of rows per thread): the conserved reconstruction, the
    // point values, the Riemann solves and the transverse correction of fourth_order_fluxes, then the divergence, with the face states and fluxes kept
    // for a few rows only. R gets what reconstruct_conserved, fourth_order_fluxes and the divergence of the face fluxes give, bit for bit; returns the
    // maximum wave speed. UL / UR must hold the faces of the sides (BoundaryManager::apply_boundary_conditions); `periodic` flags the x and y axes.
    double fourth_order_residual_2d(const RiemannSolver& riemann, const Field& UL, const Field& UR, const Field& U, const Mesh& m, const Halos& h,
                                    const bool periodic[2], Field& R) const;
    // The same for a 3-D mesh (nz > 1), in tiles (a strip of rows times a block of planes, streamed plane by plane, with a ring of planes for the
    // transverse correction along z); the balance is ((0 - (Fr Ax - Fl Ax)) - (Ft Ay - Fb Ay)) - (Fk Az - Ff Az)) * (1 / volume). `periodic` flags x, y, z.
    double fourth_order_residual_3d(const RiemannSolver& riemann, const Field& UL, const Field& UR, const Field& U, const Mesh& m, const Halos& h,
                                    const bool periodic[3], Field& R) const;

    // The WENO3-Z value at the face on the right of c1 from the cells (c0, c1, c2) (the right-hand state of the same face is
    // weno3_value(c3, c2, c1)): the very function the uniform reconstruction calls, so another engine (the adaptive face
    // list) gets the same bits. `weno_eps`: the relative regularisation of the scheme.
    double weno3_value(double c0, double c1, double c2) const;
    // The WENO5-Z value at the face on the right of c2 from the cells (c0 .. c4); the right-hand state of the same face is
    // weno5_value(c5, c4, c3, c2, c1) of the six cells c0 .. c5. The function the uniform reconstruction calls, as weno3_value.
    double weno5_value(double c0, double c1, double c2, double c3, double c4) const;
    // The conservative WENO3-Z (`five` false: the four primitive cells W[st[4k .. 4k+3]] of face k) or WENO5-Z (`five`: the six cells
    // W[st[6k .. 6k+5]]) states of n faces of the adaptive engine, in order along the normal: UL[k] = prim_to_cons of weno3_value(c0, c1, c2)
    // (weno5_value(c0 .. c4)) of every variable, UR[k] that of weno3_value(c3, c2, c1) (weno5_value(c5, c4, c3, c2, c1)). Vector kernels
    // where the CPU has them; the same bits as one scalar call per face.
    void weno_face_states(bool five, const State* W, const int* st, int n, State* UL, State* UR) const;
    // Active limiter.
    Limiter limiter() const { return lim_; }
    // Active face reconstruction.
    Reconstruction scheme() const { return scheme_; }

private:
    // WENO3-Z (`five` false: four cells per face, a primitive state padded by 2 cells) and WENO5-Z (six cells, padded by 3) on the
    // uniform mesh: a side with a halo (periodic wrap, physical ghost layers or an MPI neighbour) reads it and its boundary faces
    // are reconstructed, a side without one replicates the edge cell (first-order boundary face). WENO5-Z is serial only: an MPI
    // halo is two cells deep. Faces of the 2-D layout when nz = 1. Vector kernels (SchemesSimd.cpp) where the CPU has them.
    void reconstruct_weno(Field& UL, Field& UR, const Field& U, int nx, int ny, int nz, const Halos& h, bool five) const;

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
double fourth_order_fluxes(const RiemannSolver& riemann, const EOS& eos, const Field& UL, const Field& UR, const Mesh& m, const Halos& h,
                           const bool periodic[3], Field& F);

// MUSCL-Hancock with an immersed body: for the cells of the rows [j0, j1) and columns [i0, i1) (all by default; a strip of a decomposition along
// y or x) of the mesh `m`, laid out (k, j, i) over that range,
// the sides whose neighbour is a solid cell of `solid` (the mask of the whole mesh; no wrap-around), as the bits of Halos::solid_sides.
std::vector<unsigned char> solid_side_mask(const Mesh& m, const std::vector<char>& solid, int j0 = 0, int j1 = -1, int i0 = 0, int i1 = -1);

}   // namespace fv
