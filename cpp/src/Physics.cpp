#include "fv/Physics.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "fv/CutCell.hpp"
#include "fv/MemoryBytes.hpp"
#include "fv/Profile.hpp"
#include "fv/ViscousBound.hpp"
#include "SchemesSimd.hpp"

namespace fv {

// ---------------------------------------------------------------------------
// Gradients
// ---------------------------------------------------------------------------

void compute_gradients(const Field& P, int nx, int ny, double dx, double dy, Field& gx, Field& gy) {
    const int W = nx + 2;
    gx.resize(static_cast<size_t>(nx) * ny);
    gy.resize(static_cast<size_t>(nx) * ny);
#pragma omp parallel for schedule(static) if (nx * ny >= kOmpMinWork)
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const int c = j * nx + i;
            for (int q = 0; q < kNVar; ++q) {
                gx[c][q] = (P[(j + 1) * W + i + 2][q] - P[(j + 1) * W + i][q]) / (2.0 * dx);
                gy[c][q] = (P[(j + 2) * W + i + 1][q] - P[j * W + i + 1][q]) / (2.0 * dy);
            }
        }
}

// ---------------------------------------------------------------------------
// Navier-Stokes viscous residual
// ---------------------------------------------------------------------------

double NavierStokes::viscous_residual(const Field& /*U*/, const Field& gX, const Field& gY, const Mesh& mesh,
                                      const Field& U_pad, Field& Rv, const CrossGhosts* cg, bool accumulate) const {
    constexpr double MU_DIAG = 4.0 / 3.0;
    constexpr double MU_OFF = 2.0 / 3.0;

    const int nx = mesh.nx, ny = mesh.ny, n = nx * ny;
    const double dx = mesh.dx, dy = mesh.dy;
    const double gamma = eos_.gamma;
    const double k_cond = eos_.transport_law().thermal_conductivity(mu_, Pr_);

    // The primitive state of the padded array; the interior of U_pad is a copy of U, so a cell's primitive state is its entry there.
    {
        ProfileScope profile(Section::ViscousConversion);
        cons_to_prim(eos_, U_pad, W_pad_);
    }
    ProfileScope sweep_profile(Section::ViscousSweep);
    const Field& Wp = W_pad_;
    const int PW = nx + 2;
    const auto W = [&](int j, int i) -> const State& { return Wp[(j + 1) * PW + i + 1]; };

    // Per-cell scalars: u, v, T, du/dx, du/dy, dv/dx, dv/dy
    scratch_.resize(static_cast<size_t>(7) * n);
    double* su = scratch_.data();
    double* sv = su + n;
    double* sT = sv + n;
    double* dudx = sT + n;
    double* dudy = dudx + n;
    double* dvdx = dudy + n;
    double* dvdy = dvdx + n;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const int c = j * nx + i;
            const State& w = W(j, i);
            const double rho = w[0], u = w[1], v = w[2];
            su[c] = u;
            sv[c] = v;
            sT[c] = w[3] / rho;
            const double drx = gX[c][0], dry = gY[c][0];
            dudx[c] = (gX[c][1] - u * drx) / rho;
            dudy[c] = (gY[c][1] - u * dry) / rho;
            dvdx[c] = (gX[c][2] - v * drx) / rho;
            dvdy[c] = (gY[c][2] - v * dry) / rho;
        }

    // Ghost values from the padded state (wall BCs); temperature is adiabatic
    auto gU = [&](int jj, int ii) { return Wp[jj * PW + ii][1]; };
    auto gV = [&](int jj, int ii) { return Wp[jj * PW + ii][2]; };
    auto gT = [&](int jj, int ii) { return Wp[jj * PW + ii][3] / Wp[jj * PW + ii][0]; };

    if (!accumulate) Rv.assign(n, State{0, 0, 0, 0});

    // X-faces: F(j, i) for i = 0..nx; left cell i-1, right cell i
    auto xflux = [&](int j, int i) -> State {
        const bool lo = (i == 0), hi = (i == nx);
        const int cL = j * nx + (lo ? 0 : i - 1);
        const int cR = j * nx + (hi ? nx - 1 : i);
        const double uL = lo ? gU(j + 1, 0) : su[cL], uR = hi ? gU(j + 1, nx + 1) : su[cR];
        const double vL = lo ? gV(j + 1, 0) : sv[cL], vR = hi ? gV(j + 1, nx + 1) : sv[cR];
        const double TL = lo ? gT(j + 1, 0) : sT[cL], TR = hi ? gT(j + 1, nx + 1) : sT[cR];
        const double u_f = 0.5 * (uL + uR);
        const double v_f = 0.5 * (vL + vR);
        const double du_dx = (uR - uL) / dx;
        const double dv_dx = (vR - vL) / dx;
        const double dT_dx = (TR - TL) / dx;
        // Cross terms: neighbour values across MPI interfaces, the opposite edge cell on a
        // periodic axis, zero gradient at other physical boundaries
        const bool gl = lo && cg && cg->dir == 'x' && cg->lo_a, gr = hi && cg && cg->dir == 'x' && cg->hi_a;
        const bool px = cg && cg->periodic_x;
        const int xL = (lo && px) ? j * nx + nx - 1 : cL, xR = (hi && px) ? j * nx : cR;
        double du_dy = 0.5 * ((gl ? cg->lo_a[j] : dudy[xL]) +
                              (gr ? cg->hi_a[j] : dudy[xR]));
        double dv_dy = 0.5 * ((gl ? cg->lo_b[j] : dvdy[xL]) +
                              (gr ? cg->hi_b[j] : dvdy[xR]));
        if (bface2_ && ((lo && !gl && !px) || (hi && !gr && !px))) {
            // physical boundary: d/dy of the face values (ghost and cell average), second order at the wall
            const int ig = lo ? 0 : nx + 1, ic = lo ? 1 : nx;
            auto face = [&](int jj, int q) { return 0.5 * (Wp[jj * PW + ig][q] + Wp[jj * PW + ic][q]); };
            du_dy = (face(j + 2, 1) - face(j, 1)) / (2.0 * dy);
            dv_dy = (face(j + 2, 2) - face(j, 2)) / (2.0 * dy);
        }
        const double tau_xx = mu_ * (MU_DIAG * du_dx - MU_OFF * dv_dy);
        const double tau_xy = mu_ * (du_dy + dv_dx);
        const double q_x = -k_cond * dT_dx;
        return {0.0, tau_xx * dy, tau_xy * dy, (u_f * tau_xx + v_f * tau_xy - q_x) * dy};
    };
    // Y-faces: G(j, i) for j = 0..ny; bottom cell j-1, top cell j
    auto yflux = [&](int j, int i) -> State {
        const bool lo = (j == 0), hi = (j == ny);
        const int cB = (lo ? 0 : j - 1) * nx + i;
        const int cT = (hi ? ny - 1 : j) * nx + i;
        const double uB = lo ? gU(0, i + 1) : su[cB], uT = hi ? gU(ny + 1, i + 1) : su[cT];
        const double vB = lo ? gV(0, i + 1) : sv[cB], vT = hi ? gV(ny + 1, i + 1) : sv[cT];
        const double TB = lo ? gT(0, i + 1) : sT[cB], TT = hi ? gT(ny + 1, i + 1) : sT[cT];
        const double u_f = 0.5 * (uB + uT);
        const double v_f = 0.5 * (vB + vT);
        const double dv_dy = (vT - vB) / dy;
        const double du_dy = (uT - uB) / dy;
        const double dT_dy = (TT - TB) / dy;
        const bool gb = lo && cg && cg->dir == 'y' && cg->lo_a, gt = hi && cg && cg->dir == 'y' && cg->hi_a;
        const bool py = cg && cg->periodic_y;
        const int yB = (lo && py) ? (ny - 1) * nx + i : cB, yT = (hi && py) ? i : cT;
        double du_dx = 0.5 * ((gb ? cg->lo_a[i] : dudx[yB]) +
                              (gt ? cg->hi_a[i] : dudx[yT]));
        double dv_dx = 0.5 * ((gb ? cg->lo_b[i] : dvdx[yB]) +
                              (gt ? cg->hi_b[i] : dvdx[yT]));
        if (bface2_ && ((lo && !gb && !py) || (hi && !gt && !py))) {
            const int jg = lo ? 0 : ny + 1, jc = lo ? 1 : ny;
            auto face = [&](int ii, int q) { return 0.5 * (Wp[jg * PW + ii][q] + Wp[jc * PW + ii][q]); };
            du_dx = (face(i + 2, 1) - face(i, 1)) / (2.0 * dx);
            dv_dx = (face(i + 2, 2) - face(i, 2)) / (2.0 * dx);
        }
        const double tau_yy = mu_ * (MU_DIAG * dv_dy - MU_OFF * du_dx);
        const double tau_yx = mu_ * (du_dy + dv_dx);
        const double q_y = -k_cond * dT_dy;
        return {0.0, tau_yx * dx, tau_yy * dx, (u_f * tau_yx + v_f * tau_yy - q_y) * dx};
    };

    const double inv_area = 1.0 / mesh.cell_area();
    // Every face flux is evaluated once: a thread owns a block of consecutive rows, evaluates the lower y-fluxes of
    // its first row, and the upper y-fluxes of a row are the lower ones of the next (the values do not depend on how
    // the rows are shared out, so the result is the same on any number of threads).
#pragma omp parallel if (n >= kOmpMinWork)
    {
        int nthreads = 1, tid = 0;
#ifdef _OPENMP
        nthreads = omp_get_num_threads();
        tid = omp_get_thread_num();
#endif
        const int j0 = static_cast<int>(static_cast<long long>(ny) * tid / nthreads);
        const int j1 = static_cast<int>(static_cast<long long>(ny) * (tid + 1) / nthreads);
        std::vector<State> below(j0 < j1 ? nx : 0), above(j0 < j1 ? nx : 0);
        for (int i = 0; j0 < j1 && i < nx; ++i) below[i] = yflux(j0, i);
        for (int j = j0; j < j1; ++j) {
            State Fl = xflux(j, 0);
            for (int i = 0; i < nx; ++i) {
                const State Fr = xflux(j, i + 1);
                const State& Gb = below[i];
                const State Gt = yflux(j + 1, i);
                above[i] = Gt;
                State& r = Rv[j * nx + i];
                if (accumulate)
                    for (int q = 0; q < kNVar; ++q) r[q] += ((0.0 + (Fr[q] - Fl[q])) + (Gt[q] - Gb[q])) * inv_area;
                else
                    for (int q = 0; q < kNVar; ++q) r[q] = ((0.0 + (Fr[q] - Fl[q])) + (Gt[q] - Gb[q])) * inv_area;
                Fl = Fr;
            }
            below.swap(above);
        }
    }

    // Speed that bounds the explicit time step. The convective eigenvalue (2 S / L) and the viscous one share one
    // stability budget. The viscous decay rate of the stencil (Fourier bound, frozen coefficients, uniform mesh) is
    // 4 D (1/dx^2 + 1/dy^2) with D = max(4/3 nu, kappa / (rho c_v)): the longitudinal stress mode and the energy mode
    // (c_v = 1 / (gamma - 1) in the units of T = p / rho). The viscous
    // eigenvalue counts twice (a manufactured solution with mu = 0.02 is unstable at CFL 0.5 with the plain sum):
    // dt (2 S / L + 4 D sum 1/h^2) <= 2 CFL, so the solver divides CFL L by S = (|u| + c) + 2 L D sum 1/h^2 of the
    // worst cell. A maximum over cells is the same on any partition
    // (MPI strips, adaptive-mesh levels), and it stays below the face wave speed as the viscosity goes to zero.
    const double L = step_length_2d(dx, dy), inv_h2 = inv_h2_2d(dx, dy);
    double s_max = 0.0;
#pragma omp parallel if (n >= kOmpMinWork)
    {
        double local = 0.0;   // thread-local maximum (OpenMP 2.0 has no max reduction); a max is order independent
#pragma omp for schedule(static) nowait
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const State& w = W(j, i);
                const double rho = w[0];
                const double nu_eff = viscous_nu_eff(mu_, k_cond, gamma, rho);
                const double s = viscous_speed_bound(std::max(std::abs(w[1]), std::abs(w[2])), eos_.sound_speed(w[3], rho), L, inv_h2, nu_eff);
                local = std::max(local, s);
            }
#pragma omp critical(fv_viscous_speed)
        s_max = std::max(s_max, local);
    }
    return s_max;
}

// The same residual, bit for bit, in one sweep over rows (no gradient field, no per-cell arrays): a thread keeps the cell
// quantities (u, v, T and the four velocity derivatives, exactly the expressions of viscous_residual) of the row it works on and
// of the row above in two small buffers, so they stay in cache. A row that lies across a thread block is computed by both
// threads (same bits). The rows a y-face reads are the ones of viscous_residual: the cell below / above, or on a periodic y axis
// the opposite edge row; at a physical or MPI boundary the first / last row, whose velocity and temperature are replaced by the
// ghost values there. The wave-speed maximum is taken in the same sweep.
double NavierStokes::viscous_residual_rows(const Field& U, const PaddedFrame& F, const Mesh& mesh, Field& Rv,
                                           const CrossGhosts* cg, bool accumulate) const {
    constexpr double MU_DIAG = 4.0 / 3.0;
    constexpr double MU_OFF = 2.0 / 3.0;

    const int nx = mesh.nx, ny = mesh.ny, n = nx * ny;
    const double dx = mesh.dx, dy = mesh.dy;
    const double gamma = eos_.gamma;
    const double k_cond = eos_.transport_law().thermal_conductivity(mu_, Pr_);

    ProfileScope sweep_profile(Section::ViscousSweep);
    // Primitive state of the ghost ring (O(nx + ny)); a cell's own primitive state is computed with its row.
    Field Wb(F.bottom.size()), Wt(F.top.size()), Wl(F.left.size()), Wr(F.right.size());
    for (size_t k = 0; k < Wb.size(); ++k) {
        Wb[k] = eos_.cons_to_prim(F.bottom[k]);
        Wt[k] = eos_.cons_to_prim(F.top[k]);
    }
    for (size_t k = 0; k < Wl.size(); ++k) {
        Wl[k] = eos_.cons_to_prim(F.left[k]);
        Wr[k] = eos_.cons_to_prim(F.right[k]);
    }
    // the primitive state at padded (jj, ii) of the (ny+2) x (nx+2) array (by value; used on boundary faces only)
    const auto Wp = [&](int jj, int ii) -> State {
        if (jj == 0) return Wb[ii];
        if (jj == ny + 1) return Wt[ii];
        if (ii == 0) return Wl[jj - 1];
        if (ii == nx + 1) return Wr[jj - 1];
        return eos_.cons_to_prim(U[(jj - 1) * nx + ii - 1]);
    };

    if (!accumulate) Rv.assign(n, State{0, 0, 0, 0});

    auto gU = [&](int jj, int ii) { return Wp(jj, ii)[1]; };
    auto gV = [&](int jj, int ii) { return Wp(jj, ii)[2]; };
    auto gT = [&](int jj, int ii) {
        const State w = Wp(jj, ii);
        return w[3] / w[0];
    };

    // Cell quantities of one row: u, v, T, du/dx, du/dy, dv/dx, dv/dy (as viscous_residual; the gradients of
    // the conserved variables are the central differences of compute_gradients)
    struct Row {
        double *u, *v, *T, *dudx, *dudy, *dvdx, *dvdy;
    };
    // Speed that bounds the explicit time step (see viscous_residual): the cells of a row are visited with their quantities
    const double L = step_length_2d(dx, dy), inv_h2 = inv_h2_2d(dx, dy);
#ifdef FV_SIMD
    const bool simd = detail::simd_available() && nx >= 6;
#endif
    // `local` receives the largest wave-speed bound of the cells of the row (a maximum is order independent)
    auto fill = [&](int j, const Row& r, double& local) {
        const State* cur = &U[static_cast<size_t>(j) * nx];
        const State* north = j + 1 < ny ? cur + nx : &F.top[1];
        const State* south = j > 0 ? cur - nx : &F.bottom[1];
        // twin of detail::viscous_row_cells_simd (change them together)
        const auto scalar_cells = [&](int ib, int ie) {
            for (int i = ib; i < ie; ++i) {
                const State w = eos_.cons_to_prim(cur[i]);
                const double rho = w[0], u = w[1], v = w[2];
                r.u[i] = u;
                r.v[i] = v;
                r.T[i] = w[3] / rho;
                const State& pe = i + 1 < nx ? cur[i + 1] : F.right[j];
                const State& pw = i > 0 ? cur[i - 1] : F.left[j];
                const State& pn = north[i];
                const State& ps = south[i];
                const double drx = (pe[0] - pw[0]) / (2.0 * dx), dry = (pn[0] - ps[0]) / (2.0 * dy);
                const double gx1 = (pe[1] - pw[1]) / (2.0 * dx), gy1 = (pn[1] - ps[1]) / (2.0 * dy);
                const double gx2 = (pe[2] - pw[2]) / (2.0 * dx), gy2 = (pn[2] - ps[2]) / (2.0 * dy);
                r.dudx[i] = (gx1 - u * drx) / rho;
                r.dudy[i] = (gy1 - u * dry) / rho;
                r.dvdx[i] = (gx2 - v * drx) / rho;
                r.dvdy[i] = (gy2 - v * dry) / rho;
                const double nu_eff = viscous_nu_eff(mu_, k_cond, gamma, rho);
                const double s = viscous_speed_bound(std::max(std::abs(w[1]), std::abs(w[2])), eos_.sound_speed(w[3], rho), L, inv_h2, nu_eff);
                local = std::max(local, s);
            }
        };
#ifdef FV_SIMD
        if (simd) {
            // the columns 1 .. nx-2 have both neighbours in the row: four at a time; the ends and the leftovers are scalar
            const int nv = ((nx - 2) / 4) * 4;
            double* const out[7] = {r.u, r.v, r.T, r.dudx, r.dudy, r.dvdx, r.dvdy};
            scalar_cells(0, 1);
            local = std::max(local, detail::viscous_row_cells_simd(eos_, mu_, k_cond, L, inv_h2, dx, dy, cur, north, south, 1, nv, out));
            scalar_cells(1 + nv, nx);
            return;
        }
#endif
        scalar_cells(0, nx);
    };

    const bool px = cg && cg->periodic_x, py = cg && cg->periodic_y;

    // X-faces of row j (cells in `c`): F(j, i), i = 0..nx
    auto xflux = [&](int j, int i, const Row& c) -> State {
        const bool lo = (i == 0), hi = (i == nx);
        const int cL = lo ? 0 : i - 1;
        const int cR = hi ? nx - 1 : i;
        const double uL = lo ? gU(j + 1, 0) : c.u[cL], uR = hi ? gU(j + 1, nx + 1) : c.u[cR];
        const double vL = lo ? gV(j + 1, 0) : c.v[cL], vR = hi ? gV(j + 1, nx + 1) : c.v[cR];
        const double TL = lo ? gT(j + 1, 0) : c.T[cL], TR = hi ? gT(j + 1, nx + 1) : c.T[cR];
        const double u_f = 0.5 * (uL + uR);
        const double v_f = 0.5 * (vL + vR);
        const double du_dx = (uR - uL) / dx;
        const double dv_dx = (vR - vL) / dx;
        const double dT_dx = (TR - TL) / dx;
        const bool gl = lo && cg && cg->dir == 'x' && cg->lo_a, gr = hi && cg && cg->dir == 'x' && cg->hi_a;
        const int xL = (lo && px) ? nx - 1 : cL, xR = (hi && px) ? 0 : cR;
        double du_dy = 0.5 * ((gl ? cg->lo_a[j] : c.dudy[xL]) + (gr ? cg->hi_a[j] : c.dudy[xR]));
        double dv_dy = 0.5 * ((gl ? cg->lo_b[j] : c.dvdy[xL]) + (gr ? cg->hi_b[j] : c.dvdy[xR]));
        if (bface2_ && ((lo && !gl && !px) || (hi && !gr && !px))) {
            const int ig = lo ? 0 : nx + 1, ic = lo ? 1 : nx;
            auto face = [&](int jj, int q) { return 0.5 * (Wp(jj, ig)[q] + Wp(jj, ic)[q]); };
            du_dy = (face(j + 2, 1) - face(j, 1)) / (2.0 * dy);
            dv_dy = (face(j + 2, 2) - face(j, 2)) / (2.0 * dy);
        }
        const double tau_xx = mu_ * (MU_DIAG * du_dx - MU_OFF * dv_dy);
        const double tau_xy = mu_ * (du_dy + dv_dx);
        const double q_x = -k_cond * dT_dx;
        return {0.0, tau_xx * dy, tau_xy * dy, (u_f * tau_xx + v_f * tau_xy - q_x) * dy};
    };
    // Y-face j at column i; B / T are the rows viscous_residual reads below / above it (see the comment above the function)
    auto yflux = [&](int j, int i, const Row& B, const Row& T) -> State {
        const bool lo = (j == 0), hi = (j == ny);
        const double uB = lo ? gU(0, i + 1) : B.u[i], uT = hi ? gU(ny + 1, i + 1) : T.u[i];
        const double vB = lo ? gV(0, i + 1) : B.v[i], vT = hi ? gV(ny + 1, i + 1) : T.v[i];
        const double TB = lo ? gT(0, i + 1) : B.T[i], TT = hi ? gT(ny + 1, i + 1) : T.T[i];
        const double u_f = 0.5 * (uB + uT);
        const double v_f = 0.5 * (vB + vT);
        const double dv_dy = (vT - vB) / dy;
        const double du_dy = (uT - uB) / dy;
        const double dT_dy = (TT - TB) / dy;
        const bool gb = lo && cg && cg->dir == 'y' && cg->lo_a, gt = hi && cg && cg->dir == 'y' && cg->hi_a;
        double du_dx = 0.5 * ((gb ? cg->lo_a[i] : B.dudx[i]) + (gt ? cg->hi_a[i] : T.dudx[i]));
        double dv_dx = 0.5 * ((gb ? cg->lo_b[i] : B.dvdx[i]) + (gt ? cg->hi_b[i] : T.dvdx[i]));
        if (bface2_ && ((lo && !gb && !py) || (hi && !gt && !py))) {
            const int jg = lo ? 0 : ny + 1, jc = lo ? 1 : ny;
            auto face = [&](int ii, int q) { return 0.5 * (Wp(jg, ii)[q] + Wp(jc, ii)[q]); };
            du_dx = (face(i + 2, 1) - face(i, 1)) / (2.0 * dx);
            dv_dx = (face(i + 2, 2) - face(i, 2)) / (2.0 * dx);
        }
        const double tau_yy = mu_ * (MU_DIAG * dv_dy - MU_OFF * du_dx);
        const double tau_yx = mu_ * (du_dy + dv_dx);
        const double q_y = -k_cond * dT_dy;
        return {0.0, tau_yx * dx, tau_yy * dx, (u_f * tau_yx + v_f * tau_yy - q_y) * dx};
    };

    const double inv_area = 1.0 / mesh.cell_area();
    double s_max = 0.0;
#pragma omp parallel if (n >= kOmpMinWork)
    {
        int nthreads = 1, tid = 0;
#ifdef _OPENMP
        nthreads = omp_get_num_threads();
        tid = omp_get_thread_num();
#endif
        const int j0 = static_cast<int>(static_cast<long long>(ny) * tid / nthreads);
        const int j1 = static_cast<int>(static_cast<long long>(ny) * (tid + 1) / nthreads);
        double local = 0.0;   // thread-local maximum (OpenMP 2.0 has no max reduction); a max is order independent
        if (j0 < j1) {
            std::vector<double> store(static_cast<size_t>(4) * 7 * nx);
            auto row_at = [&](int k) {
                double* b = store.data() + static_cast<size_t>(k) * 7 * nx;
                return Row{b, b + nx, b + 2 * nx, b + 3 * nx, b + 4 * nx, b + 5 * nx, b + 6 * nx};
            };
            Row cur = row_at(0), nxt = row_at(1);
            const Row first_below = row_at(2), top_wrap = row_at(3);
            // The face fluxes of the row, components 1..3 (0 and 4 are zero): x faces 0..nx, the y faces below and above the row.
            // The interior faces come from the vector kernels, the faces at the ends of the row and at the domain boundary
            // (ghost values, periodic seams, ...) from the lambdas above.
            std::vector<double> fstore(static_cast<size_t>(3) * (nx + 1) + static_cast<size_t>(6) * nx);
            double* fx[3] = {fstore.data(), fstore.data() + (nx + 1), fstore.data() + 2 * (nx + 1)};
            double* gbuf = fstore.data() + static_cast<size_t>(3) * (nx + 1);
            double* gb[3] = {gbuf, gbuf + nx, gbuf + 2 * nx};
            double* gt[3] = {gbuf + 3 * nx, gbuf + 4 * nx, gbuf + 5 * nx};
            const auto put_x = [&](int i, const State& f) {
                for (int q = 0; q < 3; ++q) fx[q][i] = f[q + 1];
            };
            const auto put_y = [&](double* const* g, int i, const State& f) {
                for (int q = 0; q < 3; ++q) g[q][i] = f[q + 1];
            };
#ifdef FV_SIMD
            const int nvx = ((nx - 1) / 4) * 4;   // x faces 1 .. nx-1
            const int nvy = (nx / 4) * 4;         // y faces 0 .. nx-1
#endif
            // the y faces under row j+1 .. (rows B below, T above); `interior`: the face is neither at the bottom nor at the top of the domain
            const auto y_faces = [&](int jface, const Row& B, const Row& T, double* const* g) {
                int i0 = 0;
#ifdef FV_SIMD
                if (simd && jface > 0 && jface < ny) {
                    const double* const bq[5] = {B.u, B.v, B.T, B.dudx, B.dvdx};
                    const double* const tq[5] = {T.u, T.v, T.T, T.dudx, T.dvdx};
                    detail::viscous_row_yfaces_simd(mu_, k_cond, dx, dy, bq, tq, 0, nvy, g[0], g[1], g[2]);
                    i0 = nvy;
                }
#endif
                for (int i = i0; i < nx; ++i) put_y(g, i, yflux(jface, i, B, T));
            };
            const double zero_slot = ((0.0 + (0.0 - 0.0)) + (0.0 - 0.0)) * inv_area;   // slots 0 and 4 of the balance (all fluxes zero there)
            // the y-faces under the first row: the row below, or at the bottom of the domain the first row (the opposite
            // edge row on a periodic axis)
            fill(j0, cur, local);
            fill(j0 == 0 ? (py ? ny - 1 : 0) : j0 - 1, first_below, local);
            y_faces(j0, first_below, cur, gb);
            for (int j = j0; j < j1; ++j) {
                // the row above (or, at the top of the domain, the last row, the first one on a periodic axis)
                const Row* top = &cur;
                if (j + 1 < ny) {
                    fill(j + 1, nxt, local);
                    top = &nxt;
                } else if (py) {
                    fill(0, top_wrap, local);
                    top = &top_wrap;
                }
                put_x(0, xflux(j, 0, cur));
                put_x(nx, xflux(j, nx, cur));
                int i0 = 1;
#ifdef FV_SIMD
                if (simd) {
                    detail::viscous_row_xfaces_simd(mu_, k_cond, dx, dy, cur.u, cur.v, cur.T, cur.dudy, cur.dvdy, 1, nvx, fx[0], fx[1], fx[2]);
                    i0 = 1 + nvx;
                }
#endif
                for (int i = i0; i < nx; ++i) put_x(i, xflux(j, i, cur));
                y_faces(j + 1, cur, *top, gt);
                for (int i = 0; i < nx; ++i) {
                    State& r = Rv[j * nx + i];
                    double bal[3];
                    for (int q = 0; q < 3; ++q) bal[q] = ((0.0 + (fx[q][i + 1] - fx[q][i])) + (gt[q][i] - gb[q][i])) * inv_area;
                    if (accumulate) {
                        r[0] += zero_slot;
                        for (int q = 0; q < 3; ++q) r[q + 1] += bal[q];
                        r[4] += zero_slot;
                    } else {
                        r[0] = zero_slot;
                        for (int q = 0; q < 3; ++q) r[q + 1] = bal[q];
                        r[4] = zero_slot;
                    }
                }
                std::swap(gb[0], gt[0]);
                std::swap(gb[1], gt[1]);
                std::swap(gb[2], gt[2]);
                if (j + 1 < ny) std::swap(cur, nxt);
            }
        }
#pragma omp critical(fv_viscous_speed_rows)
        s_max = std::max(s_max, local);
    }
    return s_max;
}

// 3-D viscous residual.  For a face normal to axis d the velocity-gradient tensor
// G[a][b] = du_a/dx_b uses compact differences across the face for b == d and
// face averages of the cell-centre gradients otherwise (the "cross" terms).
double NavierStokes::viscous_residual_3d(const Field& /*U*/, const Mesh& m, const Field& U_pad, Field& Rv, const CrossGhosts* cg,
                                         double length, bool accumulate, const std::array<std::vector<std::vector<int>>, 3>* skip) const {
    constexpr double MU_DIAG = 4.0 / 3.0;
    constexpr double MU_OFF = 2.0 / 3.0;
    const int nx = m.nx, ny = m.ny, nz = m.nz, n = nx * ny * nz;
    const double h[3] = {m.dx, m.dy, m.dz};
    const double gamma = eos_.gamma;
    const double k_cond = eos_.transport_law().thermal_conductivity(mu_, Pr_);
    const int PX = nx + 2, PY = ny + 2;

    // The interior of U_pad is a copy of U: the primitive state of a cell is its entry in the padded one.
    {
        ProfileScope profile(Section::ViscousConversion);
        cons_to_prim(eos_, U_pad, W_pad_);
    }
    ProfileScope sweep_profile(Section::ViscousSweep);
    const Field& Wp = W_pad_;
    const auto W = [&](int i, int j, int k) -> const State& {
        return Wp[(static_cast<size_t>(k + 1) * PY + j + 1) * PX + i + 1];
    };

    // Per cell: velocity (3), T, and G[a][b] (9)
    scratch_.resize(static_cast<size_t>(13) * n);
    double* vel[3] = {scratch_.data(), scratch_.data() + n, scratch_.data() + 2 * n};
    double* sT = scratch_.data() + 3 * n;
    double* G[3][3];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) G[a][b] = scratch_.data() + (4 + 3 * a + b) * static_cast<size_t>(n);
    // Cell quantities: the central differences of the conservative state (the padded array U_pad, as compute_gradients of the
    // 2-D sweep) feed G[a][b] = (d(rho u_a)/dx_b - u_a d(rho)/dx_b) / rho. The energy gradient is not needed.
    const auto cons_at = [&](int ii, int jj, int kk) -> const State& {
        return U_pad[(static_cast<size_t>(kk) * PY + jj) * PX + ii];
    };
#ifdef FV_SIMD
    const bool simd_cells = detail::simd_available();
#endif
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int kj = 0; kj < ny * nz; ++kj) {
        const int j = kj % ny, k = kj / ny;
        int i0 = 0;
#ifdef FV_SIMD
        if (simd_cells && nx >= 4) {
            const size_t cc0 = (static_cast<size_t>(k) * ny + j) * nx;
            double* gp[9];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) gp[3 * a + b] = G[a][b] + cc0;
            double* const op[4] = {vel[0] + cc0, vel[1] + cc0, vel[2] + cc0, sT + cc0};
            const int nv = (nx / 4) * 4;
            detail::viscous_cells3d_simd(m.dx, m.dy, m.dz, &W(0, j, k), &cons_at(0, j + 1, k + 1), &cons_at(2, j + 1, k + 1),
                                         &cons_at(1, j, k + 1), &cons_at(1, j + 2, k + 1), &cons_at(1, j + 1, k),
                                         &cons_at(1, j + 1, k + 2), nv, op, gp);
            i0 = nv;
        }
#endif
        for (int i = i0; i < nx; ++i) {
            const int cc = (k * ny + j) * nx + i;
            const State& w = W(i, j, k);
            const double rho = w[0];
            sT[cc] = w[3] / rho;
            const State* nb[3][2] = {{&cons_at(i, j + 1, k + 1), &cons_at(i + 2, j + 1, k + 1)},
                                     {&cons_at(i + 1, j, k + 1), &cons_at(i + 1, j + 2, k + 1)},
                                     {&cons_at(i + 1, j + 1, k), &cons_at(i + 1, j + 1, k + 2)}};
            double grad[3][5];   // grad[b][slot]: slots 0, 1, 2, 4
            for (int b = 0; b < 3; ++b)
                for (int q : {0, 1, 2, 4}) grad[b][q] = ((*nb[b][1])[q] - (*nb[b][0])[q]) / (2.0 * h[b]);
            for (int a = 0; a < 3; ++a) {
                const double ua = w[kMom[a]];
                vel[a][cc] = ua;
                for (int b = 0; b < 3; ++b) G[a][b][cc] = (grad[b][kMom[a]] - ua * grad[b][0]) / rho;
            }
        }
    }
    auto padded = [&](int ii, int jj, int kk) -> const State& {
        return Wp[(static_cast<size_t>(kk) * PY + jj) * PX + ii];
    };
    const bool periodic[3] = {cg && cg->periodic_x, cg && cg->periodic_y, cg && cg->periodic_z};
#ifdef FV_SIMD
    const bool simd3 = detail::simd_available();
#endif

    // The viscous fluxes of one row of faces normal to axis d: out[i], i = 0 .. ni - 1, for the faces (i, j, k) of the face grid of
    // axis d (x faces: ni = nx + 1, j < ny, k < nz; y faces: ni = nx, j <= ny, k < nz; z faces: ni = nx, j < ny, k <= nz), from the
    // cell quantities above. Both sweeps below (all faces first, or a plane at a time) call this: the same bits.
    const auto face_row = [&](int d, int j, int k, State* out) {
        const int ni = nx + (d == 0);
        const int n_d = d == 0 ? nx : (d == 1 ? ny : nz);
        const double area = m.face_area(d);
        {
            const auto face = [&](int i) {
                const int idx[3] = {i, j, k};
                const int t = idx[d];
                const bool lo = (t == 0), hi = (t == n_d);
                auto cell_at = [&](int tt) {
                    int c3[3] = {i, j, k};
                    c3[d] = tt;
                    return m.cell(c3[0], c3[1], c3[2]);
                };
                const int cL = cell_at(lo ? 0 : t - 1), cR = cell_at(hi ? n_d - 1 : t);
                // Values on each side (ghost from the padded state on boundary faces)
                double vL[3], vR[3], TL, TR;
                auto ghost = [&](bool high) -> const State& {
                    int p3[3] = {i + 1, j + 1, k + 1};
                    p3[d] = high ? n_d + 1 : 0;
                    return padded(p3[0], p3[1], p3[2]);
                };
                if (lo) {
                    const State& g = ghost(false);
                    for (int a = 0; a < 3; ++a) vL[a] = g[kMom[a]];
                    TL = g[3] / g[0];
                } else {
                    for (int a = 0; a < 3; ++a) vL[a] = vel[a][cL];
                    TL = sT[cL];
                }
                if (hi) {
                    const State& g = ghost(true);
                    for (int a = 0; a < 3; ++a) vR[a] = g[kMom[a]];
                    TR = g[3] / g[0];
                } else {
                    for (int a = 0; a < 3; ++a) vR[a] = vel[a][cR];
                    TR = sT[cR];
                }

                // Cross-term cells: MPI ghost value, periodic opposite cell, or own cell
                const int xL = (lo && periodic[d]) ? cell_at(n_d - 1) : cL;
                const int xR = (hi && periodic[d]) ? cell_at(0) : cR;
                const bool mpi_ax = cg && ((cg->dir == 'x' && d == 0) || (cg->dir == 'y' && d == 1));
                const int slab = d == 0 ? k * ny + j : k * nx + i;
                // physical boundary face: d u_a / d x_b from the tangential difference of the face values
                const bool phys = bface2_ && !periodic[d] && ((lo && !(mpi_ax && cg->lo_a)) || (hi && !(mpi_ax && cg->hi_a)));
                auto cross = [&](int a, int b, int which) {   // which: index into CrossGhosts a/b/c/d
                    if (phys) {
                        int pg[3] = {i + 1, j + 1, k + 1}, pc[3] = {i + 1, j + 1, k + 1};
                        pg[d] = lo ? 0 : n_d + 1;
                        pc[d] = lo ? 1 : n_d;
                        auto face = [&](int off) {
                            int g3[3] = {pg[0], pg[1], pg[2]}, c3[3] = {pc[0], pc[1], pc[2]};
                            g3[b] += off;
                            c3[b] += off;
                            return 0.5 * (padded(g3[0], g3[1], g3[2])[kMom[a]] + padded(c3[0], c3[1], c3[2])[kMom[a]]);
                        };
                        return (face(1) - face(-1)) / (2.0 * h[b]);
                    }
                    double l = G[a][b][xL], r = G[a][b][xR];
                    if (mpi_ax) {
                        const double* gl[4] = {cg->lo_a, cg->lo_b, cg->lo_c, cg->lo_d};
                        const double* gr[4] = {cg->hi_a, cg->hi_b, cg->hi_c, cg->hi_d};
                        if (lo && gl[which]) l = gl[which][slab];
                        if (hi && gr[which]) r = gr[which][slab];
                    }
                    return 0.5 * (l + r);
                };
                // Normal derivatives (compact) and face-averaged velocities
                double Gn[3], vf[3];
                for (int a = 0; a < 3; ++a) {
                    Gn[a] = (vR[a] - vL[a]) / h[d];
                    vf[a] = 0.5 * (vL[a] + vR[a]);
                }
                const double dT = (TR - TL) / h[d];
                // Cross terms: G[d][a] (a != d) and G[o][o] (o != d); CrossGhosts order
                //   d = 0 (x-faces): a = du/dy, b = dv/dy, c = dw/dz, d = du/dz
                //   d = 1 (y-faces): a = du/dx, b = dv/dx, c = dw/dz, d = dv/dz
                double Gc[3][3] = {};
                if (d == 0) {
                    Gc[0][1] = cross(0, 1, 0);
                    Gc[1][1] = cross(1, 1, 1);
                    Gc[2][2] = cross(2, 2, 2);
                    Gc[0][2] = cross(0, 2, 3);
                } else if (d == 1) {
                    Gc[0][0] = cross(0, 0, 0);
                    Gc[1][0] = cross(1, 0, 1);
                    Gc[2][2] = cross(2, 2, 2);
                    Gc[1][2] = cross(1, 2, 3);
                } else {
                    Gc[0][0] = cross(0, 0, 0);
                    Gc[1][1] = cross(1, 1, 1);
                    Gc[2][0] = cross(2, 0, 2);
                    Gc[2][1] = cross(2, 1, 3);
                }
                double tau[3];
                for (int a = 0; a < 3; ++a) {
                    if (a == d) {
                        double others = 0.0;
                        for (int o = 0; o < 3; ++o)
                            if (o != d) others += Gc[o][o];
                        tau[a] = mu_ * (MU_DIAG * Gn[d] - MU_OFF * others);
                    } else {
                        tau[a] = mu_ * (Gn[a] + Gc[d][a]);   // du_a/dx_d + du_d/dx_a
                    }
                }
                const double q_d = -k_cond * dT;
                out[i] = {0.0, tau[0] * area, tau[1] * area,
                          (vf[0] * tau[0] + vf[1] * tau[1] + vf[2] * tau[2] - q_d) * area, tau[2] * area};
            };
            // faces with a cell on both sides and no boundary rule: four at a time (detail::viscous_faces3d_simd, the arithmetic of
            // `face` for such a face); the others (ends of an x row, the first and last y / z row, leftovers) go through `face`
            int v0 = 0, vn = 0;
#ifdef FV_SIMD
            if (simd3) {
                const int t_row = d == 1 ? j : (d == 2 ? k : -1);
                if (d == 0) {
                    v0 = 1;
                    vn = ((nx - 1) / 4) * 4;
                } else if (t_row > 0 && t_row < n_d) {
                    vn = (nx / 4) * 4;
                }
                if (vn > 0) {
                    const long delta = d == 0 ? 1 : (d == 1 ? nx : static_cast<long>(nx) * ny);
                    const size_t cc0 = d == 0 ? (static_cast<size_t>(k) * ny + j) * nx + v0 - 1
                                              : (d == 1 ? (static_cast<size_t>(k) * ny + j - 1) * nx + v0
                                                        : (static_cast<size_t>(k - 1) * ny + j) * nx + v0);
                    // cross-derivative arrays in CrossGhosts order (a, b, c, d) of this axis
                    static const int kGa[3][4] = {{0, 1, 2, 0}, {0, 1, 2, 1}, {0, 1, 2, 2}};
                    static const int kGb[3][4] = {{1, 1, 2, 2}, {0, 0, 2, 2}, {0, 1, 0, 1}};
                    const double* vp[3] = {vel[0] + cc0, vel[1] + cc0, vel[2] + cc0};
                    const double* gp[4];
                    for (int q = 0; q < 4; ++q) gp[q] = G[kGa[d][q]][kGb[d][q]] + cc0;
                    detail::viscous_faces3d_simd(d, mu_, k_cond, h[d], area, vp, sT + cc0, gp, delta, vn, out + v0);
                }
            }
#endif
            for (int i = 0; i < v0; ++i) face(i);
            for (int i = v0 + vn; i < ni; ++i) face(i);
        }
        if (skip) {   // the faces left out
            const size_t row = static_cast<size_t>(d == 1 ? k * (ny + 1) + j : k * ny + j);
            const std::vector<std::vector<int>>& rows = (*skip)[static_cast<size_t>(d)];
            if (row < rows.size())
                for (const int i : rows[row]) out[i] = State{};
        }
    };

    if (!accumulate) Rv.assign(n, State{});
    const double inv_vol = 1.0 / m.cell_volume();
    // Speed that bounds the explicit time step, as in the 2-D version: D = max(4/3 nu, kappa / (rho c_v)), the
    // convective length is L = 2 / sum(1/h), and the viscous part of the speed is 2 L D sum 1/h^2.
    const double inv_h2 = inv_h2_3d(m.dx, m.dy, m.dz);
    const double L = length > 0.0 ? length : step_length_3d(m.dx, m.dy, m.dz);
    const auto cell_speed = [&](int i, int j, int k) {
        const State& w = W(i, j, k);
        const double rho = w[0];
        const double nu_eff = viscous_nu_eff(mu_, k_cond, gamma, rho);
        return viscous_speed_bound(std::max({std::abs(w[1]), std::abs(w[2]), std::abs(w[4])}), eos_.sound_speed(w[3], rho), L, inv_h2, nu_eff);
    };
    // The balance of a cell from the fluxes on its six faces (left / right in x, bottom / top in y, back / front in z)
    const auto balance = [&](const State& fl, const State& fr, const State& fb, const State& ft, const State& ff, const State& fk,
                             State& r) {
        if (accumulate)
            for (int q = 0; q < kNVar; ++q) r[q] += (((0.0 + (fr[q] - fl[q])) + (ft[q] - fb[q])) + (fk[q] - ff[q])) * inv_vol;
        else
            for (int q = 0; q < kNVar; ++q) r[q] = (((0.0 + (fr[q] - fl[q])) + (ft[q] - fb[q])) + (fk[q] - ff[q])) * inv_vol;
    };
    double s_max = 0.0;

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    // A thread takes a block of planes: with fewer planes than threads the fluxes of the whole mesh go through arrays, one pass per axis
    if (fused3d_ && (n < kOmpMinWork || nz >= max_threads)) {
        // The plane-pipelined sweep (as fused_residual_3d): for each plane the x faces of every row, the y faces below and above the
        // rows and the z faces below and above the plane (the upper ones are the lower ones of the next plane) are computed into small
        // per-thread rows and planes, and the cells are balanced at once; the speed bound is taken in the same loop. The planes at the
        // seam of two blocks are solved by both threads (the same bits). No face array of the whole mesh is stored.
#pragma omp parallel if (n >= kOmpMinWork)
        {
            double local = 0.0;
            int nthreads = 1, tid = 0;
#ifdef _OPENMP
            nthreads = omp_get_num_threads();
            tid = omp_get_thread_num();
#endif
            const int k0 = static_cast<int>(static_cast<long long>(nz) * tid / nthreads);
            const int k1 = static_cast<int>(static_cast<long long>(nz) * (tid + 1) / nthreads);
            if (k0 < k1) {
                // kept between calls (a plane of a large mesh is past the size the allocator keeps); every entry is written before it is read
                thread_local std::vector<State> zlow, zhigh, fx, below, above;
                zlow.resize(static_cast<size_t>(nx) * ny);
                zhigh.resize(zlow.size());
                fx.resize(static_cast<size_t>(nx) + 1);
                below.resize(static_cast<size_t>(nx));
                above.resize(static_cast<size_t>(nx));
                for (int j = 0; j < ny; ++j) face_row(2, j, k0, &zlow[static_cast<size_t>(j) * nx]);
                for (int k = k0; k < k1; ++k) {
                    for (int j = 0; j < ny; ++j) face_row(2, j, k + 1, &zhigh[static_cast<size_t>(j) * nx]);
                    face_row(1, 0, k, below.data());
                    for (int j = 0; j < ny; ++j) {
                        face_row(0, j, k, fx.data());
                        face_row(1, j + 1, k, above.data());
                        for (int i = 0; i < nx; ++i) {
                            balance(fx[static_cast<size_t>(i)], fx[static_cast<size_t>(i) + 1], below[static_cast<size_t>(i)],
                                    above[static_cast<size_t>(i)], zlow[static_cast<size_t>(j) * nx + i],
                                    zhigh[static_cast<size_t>(j) * nx + i], Rv[m.cell(i, j, k)]);
                            local = std::max(local, cell_speed(i, j, k));
                        }
                        below.swap(above);
                    }
                    zlow.swap(zhigh);
                }
            }
#pragma omp critical(fv_viscous_speed)
            s_max = std::max(s_max, local);
        }
        return s_max;
    }

    // Face fluxes, one array per axis: F[d][face (i, j, k) with index t along d]
    const int nfx = (nx + 1) * ny * nz, nfy = nx * (ny + 1) * nz, nfz = nx * ny * (nz + 1);
    thread_local Field Fax[3];
    Fax[0].resize(nfx);
    Fax[1].resize(nfy);
    Fax[2].resize(nfz);
    for (int d = 0; d < 3; ++d) {
        const int nj = ny + (d == 1), nk = nz + (d == 2);
        Field& F = Fax[d];
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int kj = 0; kj < nj * nk; ++kj) {
            const int j = kj % nj, k = kj / nj;
            const size_t row = d == 0 ? (static_cast<size_t>(k) * ny + j) * (nx + 1)
                                      : (d == 1 ? (static_cast<size_t>(k) * (ny + 1) + j) * nx : (static_cast<size_t>(k) * ny + j) * nx);
            face_row(d, j, k, &F[row]);
        }
    }

    // Bind the thread_local arrays here: inside the parallel region each thread would see its own (empty) copy
    const Field& F0 = Fax[0];
    const Field& F1 = Fax[1];
    const Field& F2 = Fax[2];
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int kj = 0; kj < ny * nz; ++kj) {
        const int j = kj % ny, k = kj / ny;
        for (int i = 0; i < nx; ++i)
            balance(F0[(k * ny + j) * (nx + 1) + i], F0[(k * ny + j) * (nx + 1) + i + 1], F1[(k * (ny + 1) + j) * nx + i],
                    F1[(k * (ny + 1) + j + 1) * nx + i], F2[(k * ny + j) * nx + i], F2[((k + 1) * ny + j) * nx + i],
                    Rv[m.cell(i, j, k)]);
    }

#pragma omp parallel if (n >= kOmpMinWork)
    {
        double local = 0.0;
#pragma omp for schedule(static) nowait
        for (int kj = 0; kj < ny * nz; ++kj) {
            const int j = kj % ny, k = kj / ny;
            for (int i = 0; i < nx; ++i) local = std::max(local, cell_speed(i, j, k));
        }
#pragma omp critical(fv_viscous_speed)
        s_max = std::max(s_max, local);
    }
    return s_max;
}

// ---------------------------------------------------------------------------
// Body force
// ---------------------------------------------------------------------------

void ConstantBodyForce::add_to(const Field& U, Field& R) const {
    const int n = static_cast<int>(U.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) {
        R[c][1] += U[c][0] * gx;
        R[c][2] += U[c][0] * gy;
        R[c][3] += U[c][1] * gx + U[c][2] * gy;
        if (gz != 0.0) {
            R[c][3] += U[c][4] * gz;
            R[c][4] += U[c][0] * gz;
        }
    }
}

// ---------------------------------------------------------------------------
// Immersed boundary
// ---------------------------------------------------------------------------

ImmersedBoundary::ImmersedBoundary(const Mesh& mesh, const std::string& shape, double radius, double cx, double cy,
                                   double rho_ref, double p_ref, double cz)
    : nx_(mesh.nx), ny_(mesh.ny), nz_(mesh.nz), rho_ref_(rho_ref), p_ref_(p_ref),
      mask_(static_cast<size_t>(mesh.num_cells()), 0) {
    std::string s = shape;
    for (auto& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s != "cylinder" && s != "sphere")
        throw std::invalid_argument("Unknown IBM shape: '" + shape + "' (use Cylinder or Sphere)");
    const bool sphere = mesh.is3d() && s == "sphere";
    shape_ = sphere ? Shape::Ball : Shape::Circle;
    cx_ = cx;
    cy_ = cy;
    cz_ = cz;
    r_ = radius;
    for (int k = 0; k < nz_; ++k)
        for (int j = 0; j < ny_; ++j)
            for (int i = 0; i < nx_; ++i) mask_[mesh.cell(i, j, k)] = solid_at(mesh.xc(i), mesh.yc(j), mesh.zc(k));
}

ImmersedBoundary::ImmersedBoundary(const Mesh& mesh, const Polygon2D& section, double rho_ref, double p_ref)
    : nx_(mesh.nx), ny_(mesh.ny), nz_(mesh.nz), rho_ref_(rho_ref), p_ref_(p_ref),
      mask_(static_cast<size_t>(mesh.num_cells()), 0) {
    shape_ = Shape::Polygon;
    poly_ = section;
    double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;   // bounding box: skip the far cells
    for (const auto& p : section.pts) {
        x0 = std::min(x0, p[0]);
        x1 = std::max(x1, p[0]);
        y0 = std::min(y0, p[1]);
        y1 = std::max(y1, p[1]);
    }
    px0_ = x0;
    px1_ = x1;
    py0_ = y0;
    py1_ = y1;
    for (int j = 0; j < ny_; ++j)
        for (int i = 0; i < nx_; ++i) {
            if (!solid_at(mesh.xc(i), mesh.yc(j), 0.0)) continue;
            for (int k = 0; k < nz_; ++k) mask_[mesh.cell(i, j, k)] = 1;
        }
}

bool ImmersedBoundary::solid_at(double x, double y, double z) const {
    switch (shape_) {
    case Shape::Ball: {
        const double dxc = x - cx_, dyc = y - cy_;
        const double r2 = dxc * dxc + dyc * dyc + (z - cz_) * (z - cz_);
        return std::sqrt(r2) <= r_;
    }
    case Shape::Circle: {
        const double dxc = x - cx_, dyc = y - cy_;
        const double r2 = dxc * dxc + dyc * dyc;
        return std::sqrt(r2) <= r_;
    }
    case Shape::Polygon: return !(x < px0_ || x > px1_ || y < py0_ || y > py1_ || !poly_.contains(x, y));
    default: throw std::logic_error("ImmersedBoundary::solid_at: the body has no geometry (a mask only)");
    }
}

bool ImmersedBoundary::bounds(double& x0, double& x1, double& y0, double& y1) const {
    if (shape_ == Shape::Circle) {
        x0 = cx_ - r_;
        x1 = cx_ + r_;
        y0 = cy_ - r_;
        y1 = cy_ + r_;
        return true;
    }
    if (shape_ == Shape::Polygon) {
        x0 = px0_;
        x1 = px1_;
        y0 = py0_;
        y1 = py1_;
        return true;
    }
    return false;
}

std::vector<int> ImmersedBoundary::solid_cells_near(const Mesh& fine) const {
    if (fine.is3d() && shape_ == Shape::Ball) {   // a sphere: the cells of its bounding box
        const auto lo = [](double a, double o, double h) { return std::max(0, static_cast<int>(std::floor((a - o) / h)) - 1); };
        const auto hi = [](double a, double o, double h, int n) { return std::min(n - 1, static_cast<int>(std::floor((a - o) / h)) + 1); };
        std::vector<int> cells;
        for (int k = lo(cz_ - r_, fine.z0, fine.dz); k <= hi(cz_ + r_, fine.z0, fine.dz, fine.nz); ++k)
            for (int j = lo(cy_ - r_, fine.y0, fine.dy); j <= hi(cy_ + r_, fine.y0, fine.dy, fine.ny); ++j)
                for (int i = lo(cx_ - r_, fine.x0, fine.dx); i <= hi(cx_ + r_, fine.x0, fine.dx, fine.nx); ++i)
                    if (solid_at(fine.xc(i), fine.yc(j), fine.zc(k))) cells.push_back(fine.cell(i, j, k));
        return cells;
    }
    double x0, x1, y0, y1;
    if (fine.is3d() || !bounds(x0, x1, y0, y1)) throw std::logic_error("ImmersedBoundary::solid_cells_near: a 2-D body built from its geometry only");
    const int i0 = std::max(0, static_cast<int>(std::floor((x0 - fine.x0) / fine.dx)) - 1),
              i1 = std::min(fine.nx - 1, static_cast<int>(std::floor((x1 - fine.x0) / fine.dx)) + 1);
    const int j0 = std::max(0, static_cast<int>(std::floor((y0 - fine.y0) / fine.dy)) - 1),
              j1 = std::min(fine.ny - 1, static_cast<int>(std::floor((y1 - fine.y0) / fine.dy)) + 1);
    std::vector<int> cells;
    for (int j = j0; j <= j1; ++j)
        for (int i = i0; i <= i1; ++i)
            if (solid_at(fine.xc(i), fine.yc(j), 0.0)) cells.push_back(fine.cell(i, j, 0));
    return cells;
}

int ImmersedBoundary::solid_count() const {
    int n = 0;
    for (char m : mask_) n += m ? 1 : 0;
    return n;
}

void ImmersedBoundary::set_mask(const std::vector<char>& mask) {
    if (ghost_on_) throw std::logic_error("ImmersedBoundary::set_mask: call it before enable_ghost_cells");
    if (sparse_ || mask.size() != mask_.size()) throw std::invalid_argument("ImmersedBoundary::set_mask: a dense mask of the same mesh");
    mask_ = mask;
}

void ImmersedBoundary::rebuild_with_mask(const Mesh& m, const std::vector<char>& mask) {
    if (!ghost_on_ || sparse_ || mask.size() != mask_.size())
        throw std::logic_error("ImmersedBoundary::rebuild_with_mask: a dense ghost-cell wall of the same mesh");
    mask_ = mask;
    build_ghosts(m, slip_, curvature_, nullptr);
}

void ImmersedBoundary::rebuild_with_solid_cells(const Mesh& m, const std::vector<int>& clear, const std::vector<int>& solid) {
    if (!ghost_on_ || sparse_ || mask_.size() != static_cast<size_t>(m.num_cells()))
        throw std::logic_error("ImmersedBoundary::rebuild_with_solid_cells: a dense ghost-cell wall of the same mesh");
    for (const int c : clear) mask_[static_cast<size_t>(c)] = 0;
    for (const int c : solid) mask_[static_cast<size_t>(c)] = 1;
    // the dense table visits the cells in ascending order and only solid cells become ghost cells: the same table from the solid cells alone
    build_ghosts(m, slip_, curvature_, &solid);
}

Polygon2D ImmersedBoundary::boundary_polygon() const {
    if (shape_ == Shape::Circle) return circle_polygon(cx_, cy_, r_);
    if (shape_ == Shape::Polygon) return poly_;
    throw std::logic_error("ImmersedBoundary::boundary_polygon: a 2-D body built from its geometry (circle or polygon)");
}

void ImmersedBoundary::apply_forcing(Field& U, const EOS& eos) const {
    if (!ghost_on_) throw std::logic_error("ImmersedBoundary::apply_forcing: enable_ghost_cells first");
    fill_ghosts_part([](int c) { return c; }, [&U](int c) -> const State& { return U[c]; }, U, eos, false);
}

void ImmersedBoundary::force_in_place(Field& U, const EOS& eos, std::vector<State>& saved) const {
    if (!forced_built_) {
        forced_cells_.clear();
        for (const Ghost& g : ghost_) forced_cells_.push_back(g.cell);
        for (int c = 0; c < static_cast<int>(mask_.size()); ++c)
            if (mask_[c] && !ghost_mask_[c]) forced_cells_.push_back(c);
        forced_built_ = true;
    }
    saved.resize(forced_cells_.size());
    for (size_t k = 0; k < forced_cells_.size(); ++k) saved[k] = U[static_cast<size_t>(forced_cells_[k])];
    apply_forcing(U, eos);
}

void ImmersedBoundary::restore_forced(Field& U, const std::vector<State>& saved) const {
    for (size_t k = 0; k < forced_cells_.size(); ++k) U[static_cast<size_t>(forced_cells_[k])] = saved[k];
}

void ImmersedBoundary::apply_solid_reset(Field& U, const EOS& eos) const {
    // ghost states from the fluid, the deeper solid cells at rest at the reference state
    if (!ghost_on_) throw std::logic_error("ImmersedBoundary::apply_solid_reset: enable_ghost_cells first");
    fill_ghosts_part([](int c) { return c; }, [&U](int c) -> const State& { return U[c]; }, U, eos, true);
}

// ---------------------------------------------------------------------------
// Ghost-cell (sharp-interface) wall
// ---------------------------------------------------------------------------

void ImmersedBoundary::closest_wall_point(double x, double y, double& wx, double& wy, double& nx, double& ny) const {
    if (shape_ == Shape::Circle) {
        const double dx = x - cx_, dy = y - cy_, d = std::sqrt(dx * dx + dy * dy);
        nx = d > 0.0 ? dx / d : 1.0;
        ny = d > 0.0 ? dy / d : 0.0;
        wx = cx_ + r_ * nx;
        wy = cy_ + r_ * ny;
        return;
    }
    if (shape_ != Shape::Polygon) throw std::logic_error("ImmersedBoundary: no 2-D geometry for the ghost-cell wall");
    const auto& pts = poly_.pts;
    const size_t n = pts.size();
    double best = 1e300;
    size_t seg = 0;
    for (size_t k = 0; k < n; ++k) {
        const auto &a = pts[k], &b = pts[(k + 1) % n];
        const double gx = std::max(std::max(std::min(a[0], b[0]) - x, x - std::max(a[0], b[0])), 0.0);
        const double gy = std::max(std::max(std::min(a[1], b[1]) - y, y - std::max(a[1], b[1])), 0.0);
        if (gx * gx + gy * gy > best * (1.0 + 1e-9)) continue;   // cannot win (a margin far above the rounding of d2)
        const double ex = b[0] - a[0], ey = b[1] - a[1], l2 = ex * ex + ey * ey;
        double t = l2 > 0.0 ? ((x - a[0]) * ex + (y - a[1]) * ey) / l2 : 0.0;
        t = std::min(1.0, std::max(0.0, t));
        const double px = a[0] + t * ex, py = a[1] + t * ey, d2 = (x - px) * (x - px) + (y - py) * (y - py);
        if (d2 < best) {
            best = d2;
            wx = px;
            wy = py;
            seg = k;
        }
    }
    const double d = std::sqrt(best);
    const bool inside = poly_.contains(x, y);
    if (d > 1e-12) {   // outward: from the point to the wall if it is inside, from the wall to the point if outside
        nx = (inside ? wx - x : x - wx) / d;
        ny = (inside ? wy - y : y - wy) / d;
        return;
    }
    const auto &a = pts[seg], &b = pts[(seg + 1) % n];   // on the wall: the segment normal, pointing out
    const double ex = b[0] - a[0], ey = b[1] - a[1], l = std::sqrt(ex * ex + ey * ey);
    nx = ey / l;
    ny = -ex / l;
    if (poly_.contains(wx + 1e-6 * l * nx, wy + 1e-6 * l * ny)) {
        nx = -nx;
        ny = -ny;
    }
}

void ImmersedBoundary::closest_wall_point3(double x, double y, double z, double& wx, double& wy, double& wz, double& nx, double& ny,
                                           double& nz) const {
    if (shape_ == Shape::Ball) {
        const double dx = x - cx_, dy = y - cy_, dz = z - cz_, d = std::sqrt(dx * dx + dy * dy + dz * dz);
        nx = d > 0.0 ? dx / d : 1.0;
        ny = d > 0.0 ? dy / d : 0.0;
        nz = d > 0.0 ? dz / d : 0.0;
        wx = cx_ + r_ * nx;
        wy = cy_ + r_ * ny;
        wz = cz_ + r_ * nz;
        return;
    }
    closest_wall_point(x, y, wx, wy, nx, ny);   // cylinder / section extruded along z
    wz = z;
    nz = 0.0;
}

State ImmersedBoundary::Probe::at(const CellState& in, const EOS& eos) const {
    State r{};
    for (int k = 0; k < 8; ++k) {
        if (w[k] == 0.0) continue;
        const State W = eos.cons_to_prim(in(cell[k]));
        for (int q = 0; q < kNVar; ++q) r[q] += w[k] * W[q];
    }
    return r;
}

bool ImmersedBoundary::make_probe3(const Mesh& m, double x, double y, double z, Probe& pr) const {
    // trilinear in the eight cell centres around (x, y, z); solid cells are left out and the weights renormalised
    const double fx = (x - m.x0) / m.dx - 0.5, fy = (y - m.y0) / m.dy - 0.5, fz = (z - m.z0) / m.dz - 0.5;
    int i0 = static_cast<int>(std::floor(fx)), j0 = static_cast<int>(std::floor(fy)), k0 = static_cast<int>(std::floor(fz));
    i0 = std::min(std::max(i0, 0), m.nx - 2);
    j0 = std::min(std::max(j0, 0), m.ny - 2);
    k0 = std::min(std::max(k0, 0), m.nz - 2);
    const double tx = std::min(1.0, std::max(0.0, fx - i0)), ty = std::min(1.0, std::max(0.0, fy - j0)),
                 tz = std::min(1.0, std::max(0.0, fz - k0));
    double sum = 0.0;
    for (int q = 0; q < 8; ++q) {
        const int di = q & 1, dj = (q >> 1) & 1, dk = (q >> 2) & 1;
        const double w = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty) * (dk ? tz : 1 - tz);
        pr.cell[q] = m.cell(i0 + di, j0 + dj, k0 + dk);
        pr.w[q] = is_solid(m, i0 + di, j0 + dj, k0 + dk) ? 0.0 : w;
        sum += pr.w[q];
    }
    if (sum < 1e-6) return false;
    for (double& v : pr.w) v /= sum;
    return true;
}

bool ImmersedBoundary::make_probe(const Mesh& m, double x, double y, Probe& pr, int layer) const {
    // bilinear in the four cell centres around (x, y); solid cells are left out and the weights renormalised
    double fx = (x - m.x0) / m.dx - 0.5, fy = (y - m.y0) / m.dy - 0.5;
    int i0 = static_cast<int>(std::floor(fx)), j0 = static_cast<int>(std::floor(fy));
    i0 = std::min(std::max(i0, 0), m.nx - 2);
    j0 = std::min(std::max(j0, 0), m.ny - 2);
    const double tx = std::min(1.0, std::max(0.0, fx - i0)), ty = std::min(1.0, std::max(0.0, fy - j0));
    const int ci[4] = {i0, i0 + 1, i0, i0 + 1}, cj[4] = {j0, j0, j0 + 1, j0 + 1};
    const double w[4] = {(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty};
    double sum = 0.0;
    for (int k = 0; k < 4; ++k) {
        pr.cell[k] = m.cell(ci[k], cj[k], layer);
        pr.w[k] = is_solid(m, ci[k], cj[k], layer) ? 0.0 : w[k];
        sum += pr.w[k];
    }
    if (sum < 1e-6) return false;
    for (double& v : pr.w) v /= sum;
    return true;
}

double ImmersedBoundary::wall_curvature(double wx, double wy, double nx, double ny, double w) const {
    if (shape_ == Shape::Circle) return 1.0 / r_;
    // polygon: turning of the outward normal between the wall points nearest to the two points w away along the tangent, over
    // the wall arc between them (a corner is smeared over 2 w, a straight edge gives zero)
    double ax, ay, an_x, an_y, bx, by, bn_x, bn_y;
    closest_wall_point(wx - w * ny, wy + w * nx, ax, ay, an_x, an_y);   // a: ahead along the counter-clockwise tangent (-ny, nx)
    closest_wall_point(wx + w * ny, wy - w * nx, bx, by, bn_x, bn_y);   // b: behind
    const double arc = std::sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by));
    if (!(arc > 0.0)) return 0.0;
    // a convex wall turns the outward normal counter-clockwise from b to a
    return std::atan2(bn_x * an_y - bn_y * an_x, bn_x * an_x + bn_y * an_y) / arc;
}

bool ImmersedBoundary::is_solid(const Mesh& m, int i, int j, int k) const {
    if (!sparse_) return mask_[static_cast<size_t>(m.cell(i, j, k))] != 0;
    if (!fresh_solid_.empty() && fresh_solid_.count(m.cell(i, j, k))) return true;
    if (sbox_on_) {
        const int a = i - sb_i0_, b = j - sb_j0_, e = k - sb_k0_;
        if (a >= 0 && a < sb_w_ && b >= 0 && b < sb_h_ && e >= 0 && e < sb_d_)
            return sbox_[(static_cast<size_t>(e) * sb_h_ + b) * sb_w_ + a] != 0;
    }
    return solid_at(m.xc(i), m.yc(j), m.zc(k));
}

void ImmersedBoundary::body_velocity(double x, double y, double z, double& bu, double& bv, double& bw) const {
    const double px = pivot_x_ + built_.x, py = pivot_y_ + built_.y;   // the pivot where the geometry was built, the velocities of the pose
    bu = pose_.u - pose_.omega * (y - py);
    bv = pose_.v + pose_.omega * (x - px);
    bw = pose_.w;
    if (pose_.omega_x != 0.0 || pose_.omega_y != 0.0) {   // a sphere spinning about x or y: the velocity of the rigid rotation about its centre
        const double pz = ref_cz_ + built_.z, rx = x - px, ry = y - py, rz = z - pz;
        bu += pose_.omega_y * rz;
        bv -= pose_.omega_x * rz;
        bw += pose_.omega_x * ry - pose_.omega_y * rx;
    }
}

void ImmersedBoundary::refresh_wall_velocity() {
    for (Ghost& g : ghost_) body_velocity(g.wx, g.wy, g.wz, g.wu, g.wv, g.ww);
}

void ImmersedBoundary::enable_motion(double px, double py) {
    if (sparse_) throw std::logic_error("ImmersedBoundary::enable_motion: needs the dense ghost-cell wall");
    if (shape_ == Shape::None) throw std::invalid_argument("a moving body is built from its geometry");
    if (curvature_) throw std::invalid_argument("ibm_curvature is not available for a moving body");
    moving_ = true;
    ref_cx_ = cx_;
    ref_cy_ = cy_;
    ref_cz_ = cz_;
    ref_poly_ = poly_;
    pivot_x_ = px;
    pivot_y_ = py;
    pose_ = BodyPose{};
    built_ = BodyPose{};
    reach_ = 0.0;
    for (const auto& q : ref_poly_.pts) reach_ = std::max(reach_, std::hypot(q[0] - px, q[1] - py));
}

void ImmersedBoundary::place_geometry(const Mesh& m, const BodyPose& pose, bool mask) {
    if (shape_ == Shape::Polygon) {
        const double ca = std::cos(pose.angle), sa = std::sin(pose.angle);
        poly_.pts.resize(ref_poly_.pts.size());
        double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
        for (size_t q = 0; q < ref_poly_.pts.size(); ++q) {
            const double rx = ref_poly_.pts[q][0] - pivot_x_, ry = ref_poly_.pts[q][1] - pivot_y_;
            const double x = pivot_x_ + pose.x + ca * rx - sa * ry, y = pivot_y_ + pose.y + sa * rx + ca * ry;
            poly_.pts[q] = {x, y};
            x0 = std::min(x0, x);
            x1 = std::max(x1, x);
            y0 = std::min(y0, y);
            y1 = std::max(y1, y);
        }
        px0_ = x0;
        px1_ = x1;
        py0_ = y0;
        py1_ = y1;
        if (!mask) return;
        std::fill(mask_.begin(), mask_.end(), 0);
        for (int j = 0; j < ny_; ++j)
            for (int i = 0; i < nx_; ++i) {
                if (!solid_at(m.xc(i), m.yc(j), 0.0)) continue;
                for (int k = 0; k < nz_; ++k) mask_[m.cell(i, j, k)] = 1;
            }
    } else {   // a circle is its centre; rotation does not move it
        cx_ = ref_cx_ + pose.x;
        cy_ = ref_cy_ + pose.y;
        cz_ = ref_cz_ + pose.z;
        if (!mask) return;
        for (int k = 0; k < nz_; ++k)
            for (int j = 0; j < ny_; ++j)
                for (int i = 0; i < nx_; ++i) mask_[m.cell(i, j, k)] = solid_at(m.xc(i), m.yc(j), m.zc(k));
    }
}

void ImmersedBoundary::set_pose(const Mesh& m, const BodyPose& pose, bool mask) {
    if (!moving_) throw std::logic_error("ImmersedBoundary::set_pose: enable_motion first");
    mesh_ = m;
    pose_ = pose;
    built_ = pose;
    place_geometry(m, pose, mask);
}

void ImmersedBoundary::restore_geometry(const Mesh& m, const BodyPose& built) {
    if (!moving_) throw std::logic_error("ImmersedBoundary::restore_geometry: enable_motion first");
    mesh_ = m;
    pose_ = built;
    built_ = built;
    place_geometry(m, built);
    build_ghosts(m, slip_, curvature_, nullptr);
    fresh_.clear();
}

void ImmersedBoundary::set_velocity(double u, double v, double w) {
    if (!moving_) throw std::logic_error("ImmersedBoundary::set_velocity: enable_motion first");
    pose_.u = u;
    pose_.v = v;
    pose_.w = w;
    refresh_wall_velocity();
}

void ImmersedBoundary::set_angular_velocity(double omega, double omega_x, double omega_y) {
    if (!moving_) throw std::logic_error("ImmersedBoundary::set_angular_velocity: enable_motion first");
    pose_.omega = omega;
    pose_.omega_x = omega_x;
    pose_.omega_y = omega_y;
    refresh_wall_velocity();
}

void ImmersedBoundary::build_fresh(const Mesh& m, const std::vector<int>& cells) {
    // Their probes read settled fluid only, so the fresh cells count as solid while they are made.
    fresh_.clear();
    fresh_fallback_ = 0;
    for (const int c : cells) {
        if (sparse_) fresh_solid_.insert(c);
        else mask_[static_cast<size_t>(c)] = 1;
    }
    const bool d3 = m.is3d();
    const double hh = d3 ? std::max(std::max(m.dx, m.dy), m.dz) : std::max(m.dx, m.dy);
    for (const int c : cells) {
        const int i = c % m.nx, j = (c / m.nx) % m.ny, k = c / (m.nx * m.ny);   // of the mesh given (a sparse wall is built on a coarse mesh: nx_ is not the finest level's)
        FreshCell f;
        f.cell = c;
        double wx, wy, wz = 0.0, nxw, nyw, nzw = 0.0;
        double dg;
        if (d3) {
            closest_wall_point3(m.xc(i), m.yc(j), m.zc(k), wx, wy, wz, nxw, nyw, nzw);
            dg = std::sqrt((m.xc(i) - wx) * (m.xc(i) - wx) + (m.yc(j) - wy) * (m.yc(j) - wy) + (m.zc(k) - wz) * (m.zc(k) - wz));
        } else {
            closest_wall_point(m.xc(i), m.yc(j), wx, wy, nxw, nyw);
            dg = std::hypot(m.xc(i) - wx, m.yc(j) - wy);
        }
        body_velocity(wx, wy, wz, f.wu, f.wv, f.ww);
        bool found = false;
        double d = 0.0;
        for (d = std::max(dg + hh, 1.5 * hh); d <= 4.0 * hh + dg + 1e-12; d += 0.5 * hh)
            if (d3 ? make_probe3(m, wx + d * nxw, wy + d * nyw, wz + d * nzw, f.image) : make_probe(m, wx + d * nxw, wy + d * nyw, f.image, k)) {
                found = true;
                break;
            }
        if (found) {
            f.ratio = dg / d;
        } else {   // no settled fluid around any image point: the nearest settled fluid cell of the two-cell neighbourhood, at the wall velocity
            double best = 1e300;
            int cn = c;
            for (int dk = d3 ? -2 : 0; dk <= (d3 ? 2 : 0); ++dk)
                for (int dj = -2; dj <= 2; ++dj)
                    for (int di = -2; di <= 2; ++di) {
                        const int ii = i + di, jj = j + dj, kk = k + dk;
                        if (ii < 0 || ii >= m.nx || jj < 0 || jj >= m.ny || kk < 0 || kk >= m.nz || is_solid(m, ii, jj, kk)) continue;
                        const double d2 = static_cast<double>(di * di + dj * dj + dk * dk);
                        if (d2 < best) {
                            best = d2;
                            cn = m.cell(ii, jj, kk);
                        }
                    }
            for (int q = 0; q < 8; ++q) {
                f.image.cell[q] = cn;
                f.image.w[q] = q == 0 ? 1.0 : 0.0;
            }
            f.ratio = 0.0;
            ++fresh_fallback_;
        }
        fresh_.push_back(f);
    }
    for (const int c : cells) {
        if (sparse_) fresh_solid_.erase(c);
        else mask_[static_cast<size_t>(c)] = 0;
    }
}

std::vector<std::pair<int, int>> ImmersedBoundary::fresh_reads() const {
    std::vector<std::pair<int, int>> v;
    for (const FreshCell& f : fresh_) {
        v.push_back({f.cell, f.cell});
        for (int k = 0; k < 8; ++k)
            if (f.image.w[k] != 0.0) v.push_back({f.cell, f.image.cell[k]});
    }
    return v;
}

void ImmersedBoundary::make_fresh_sparse(const ImmersedBoundary& previous, const Mesh& fine) {
    if (!sparse_) throw std::logic_error("ImmersedBoundary::make_fresh_sparse: a sparse ghost-cell wall");
    std::vector<int> cells;
    for (const int c : previous.solid_cells_near(fine))
        if (!is_solid(fine, c % fine.nx, (c / fine.nx) % fine.ny, c / (fine.nx * fine.ny))) cells.push_back(c);
    build_fresh(fine, cells);
}

bool ImmersedBoundary::move_to(const Mesh& m, const BodyPose& pose) {
    if (!moving_) throw std::logic_error("ImmersedBoundary::move_to: enable_motion first");
    if (m.is3d() && shape_ != Shape::Ball) throw std::logic_error("ImmersedBoundary::move_to: in 3-D only a sphere moves");
    mesh_ = m;
    pose_ = pose;
    // the geometry follows the pose in steps of a quarter cell; in between only the velocities of the wall are refreshed
    const double h = m.is3d() ? std::min(std::min(m.dx, m.dy), m.dz) : std::min(m.dx, m.dy);
    const double shift = std::max(std::max(std::max(std::abs(pose.x - built_.x), std::abs(pose.y - built_.y)), std::abs(pose.z - built_.z)),
                                  shape_ == Shape::Polygon ? std::abs(pose.angle - built_.angle) * reach_ : 0.0);
    if (shift <= 0.25 * h) {
        refresh_wall_velocity();
        return false;
    }
    const std::vector<char> old_mask = mask_;
    built_ = pose;
    place_geometry(m, pose);
    build_ghosts(m, slip_, curvature_, nullptr);

    // fresh cells: solid before, fluid now
    std::vector<int> cells;
    for (int c = 0; c < static_cast<int>(mask_.size()); ++c)
        if (old_mask[static_cast<size_t>(c)] && !mask_[static_cast<size_t>(c)]) cells.push_back(c);
    build_fresh(m, cells);
    return true;
}

void ImmersedBoundary::fill_fresh(Field& U, const EOS& eos) {
    fill_fresh_part([](int c) { return c; }, [&U](int c) -> const State& { return U[static_cast<size_t>(c)]; }, U, eos);
}

void ImmersedBoundary::fill_fresh_part(const CellIndex& local, const CellState& in, Field& U_part, const EOS& eos) {
    std::vector<State> val(fresh_.size());
    for (size_t q = 0; q < fresh_.size(); ++q) {   // from settled cells only: the order does not matter
        const FreshCell& f = fresh_[q];
        if (local(f.cell) < 0) continue;
        const State W = f.image.at(in, eos);
        val[q] = eos.prim_to_cons({W[0], f.wu + f.ratio * (W[1] - f.wu), f.wv + f.ratio * (W[2] - f.wv), W[3],
                                   nz_ > 1 ? f.ww + f.ratio * (W[4] - f.ww) : 0.0});
    }
    for (size_t q = 0; q < fresh_.size(); ++q) {
        const int l = local(fresh_[q].cell);
        if (l >= 0) U_part[static_cast<size_t>(l)] = val[q];
    }
    fresh_.clear();
}

std::vector<int> ImmersedBoundary::fresh_inputs(const CellIndex& local) const {
    std::vector<int> v;
    for (const FreshCell& f : fresh_)
        if (local(f.cell) >= 0)
            for (int k = 0; k < 8; ++k)
                if (f.image.w[k] != 0.0) v.push_back(f.image.cell[k]);
    return v;
}
void ImmersedBoundary::enable_ghost_cells(const Mesh& m, bool slip, bool curvature) {
    sparse_ = false;
    sbox_on_ = false;
    build_ghosts(m, slip, curvature, nullptr);
}

void ImmersedBoundary::enable_ghost_cells_sparse(const Mesh& fine, bool slip, bool curvature, const std::vector<int>& candidates) {
    if (shape_ == Shape::None) throw std::invalid_argument("ImmersedBoundary: a sparse ghost-cell wall needs the body's geometry");
    if (static_cast<long long>(fine.nx) * fine.ny * fine.nz > 2147483647LL)
        throw std::invalid_argument("ibm_method = ghost: the finest level of the adaptive mesh has more than 2^31 cells");
    sparse_ = true;
    sbox_on_ = false;
    if (shape_ == Shape::Polygon && !fine.is3d() && !candidates.empty()) {   // the cells within ten of the candidates, tested once
        int lo_i = fine.nx, hi_i = -1, lo_j = fine.ny, hi_j = -1;
        for (const int c : candidates) {
            lo_i = std::min(lo_i, c % fine.nx);
            hi_i = std::max(hi_i, c % fine.nx);
            lo_j = std::min(lo_j, c / fine.nx);
            hi_j = std::max(hi_j, c / fine.nx);
        }
        sb_i0_ = std::max(0, lo_i - 10);
        sb_j0_ = std::max(0, lo_j - 10);
        sb_w_ = std::min(fine.nx - 1, hi_i + 10) - sb_i0_ + 1;
        sb_h_ = std::min(fine.ny - 1, hi_j + 10) - sb_j0_ + 1;
        sb_k0_ = 0;
        sb_d_ = 1;
        sbox_.assign(static_cast<size_t>(sb_w_) * sb_h_, 0);
        for (int j = 0; j < sb_h_; ++j)
            for (int i = 0; i < sb_w_; ++i)
                sbox_[static_cast<size_t>(j) * sb_w_ + i] = solid_at(fine.xc(sb_i0_ + i), fine.yc(sb_j0_ + j), fine.zc(0));
        sbox_on_ = true;
    }
    build_ghosts(fine, slip, curvature, &candidates);
}

void ImmersedBoundary::enable_ghost_cells_sparse_box(const Mesh& fine, bool slip, bool curvature, const std::vector<int>& candidates, int i0,
                                                     int j0, int w, int h, const std::vector<char>& solid) {
    if (shape_ == Shape::None || fine.is3d()) throw std::invalid_argument("ImmersedBoundary: a sparse ghost-cell wall with a solidity box needs a 2-D body's geometry");
    if (static_cast<long long>(fine.nx) * fine.ny > 2147483647LL)
        throw std::invalid_argument("ibm_method = ghost: the finest level of the adaptive mesh has more than 2^31 cells");
    if (solid.size() != static_cast<size_t>(w) * static_cast<size_t>(h)) throw std::invalid_argument("enable_ghost_cells_sparse_box: the box's solidity has the wrong size");
    sparse_ = true;
    sb_i0_ = i0;
    sb_j0_ = j0;
    sb_w_ = w;
    sb_h_ = h;
    sb_k0_ = 0;
    sb_d_ = 1;
    sbox_ = solid;
    sbox_on_ = true;
    build_ghosts(fine, slip, curvature, &candidates);
}

void ImmersedBoundary::enable_ghost_cells_sparse_box3(const Mesh& fine, bool slip, const std::vector<int>& candidates, const std::array<int, 6>& box,
                                                      const std::vector<char>& solid) {
    if (shape_ == Shape::None || !fine.is3d())
        throw std::invalid_argument("ImmersedBoundary: a 3-D solidity box needs a body built from its geometry (a sphere, or a section extruded along z) on a 3-D mesh");
    if (static_cast<long long>(fine.nx) * fine.ny * fine.nz > 2147483647LL)
        throw std::invalid_argument("ibm_method = ghost: the finest level of the adaptive mesh has more than 2^31 cells");
    if (solid.size() != static_cast<size_t>(box[3]) * static_cast<size_t>(box[4]) * static_cast<size_t>(box[5]))
        throw std::invalid_argument("enable_ghost_cells_sparse_box3: the box's solidity has the wrong size");
    sparse_ = true;
    sb_i0_ = box[0];
    sb_j0_ = box[1];
    sb_k0_ = box[2];
    sb_w_ = box[3];
    sb_h_ = box[4];
    sb_d_ = box[5];
    sbox_ = solid;
    sbox_on_ = true;
    build_ghosts(fine, slip, false, &candidates);
}

void ImmersedBoundary::build_ghosts(const Mesh& m, bool slip, bool curvature, const std::vector<int>* candidates) {
    if (shape_ == Shape::None || (shape_ == Shape::Ball && !m.is3d()))
        throw std::invalid_argument("ibm_method = ghost: cylinder, airfoil (2-D, or extruded in 3-D) or sphere bodies only");
    const bool d3 = m.is3d(), ball = shape_ == Shape::Ball;
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    const double h = ball ? std::max({m.dx, m.dy, m.dz}) : std::max(m.dx, m.dy);   // an extruded body: the in-plane cell size (dz can be huge)
    slip_ = slip;
    curvature_ = curvature;
    ghost_.clear();
    fallback_ = 0;
    forced_built_ = false;   // the list of force_in_place follows the ghost table
    surface_.clear();
    if (sparse_)
        ghost_mask_.clear();   // no array over the mesh: the ghost cells are ghost_cell_list()
    else
        ghost_mask_.assign(mask_.size(), 0);
    // the image (resp. probe) point lies at least 1.5 cells into the fluid, so its four interpolation cells are fluid cells
    // on a flat or convex wall; further out where they are not (concave corners, thin trailing edges)
    const auto probe_out = [&](double wx, double wy, double nxw, double nyw, double d0, double& d, Probe& pr, int layer) {
        for (d = std::max(d0, 1.5 * h); d <= 4.0 * h + 1e-12; d += 0.5 * h)
            if (make_probe(m, wx + d * nxw, wy + d * nyw, pr, layer)) return true;
        return false;
    };
    // a sphere: the image point lies between layers (trilinear over eight cells); the other bodies are the same in every layer,
    // so the image point is that of the 2-D run, taken in the ghost cell's own layer (the same bits per layer)
    const auto probe_out3 = [&](double wx, double wy, double wz, double nxw, double nyw, double nzw, double d0, double& d, Probe& pr) {
        for (d = std::max(d0, 1.5 * h); d <= 4.0 * h + 1e-12; d += 0.5 * h)
            if (make_probe3(m, wx + d * nxw, wy + d * nyw, wz + d * nzw, pr)) return true;
        return false;
    };
    const int dkmax = d3 ? 2 : 0;
    // one cell (i, j, k): a ghost cell if it is solid with a fluid cell within two cells; the dense path visits every cell, the
    // sparse one the candidates (in cell order: the same table where they include every ghost cell)
    const auto visit = [&](int i, int j, int k) {
                const int c = m.cell(i, j, k);
                if (!is_solid(m, i, j, k)) return;
                bool near = false;   // a fluid cell within two cells (MUSCL stencils, viscous gradients) reads this one
                for (int dk = -dkmax; dk <= dkmax && !near; ++dk)
                    for (int dj = -2; dj <= 2 && !near; ++dj)
                        for (int di = -2; di <= 2 && !near; ++di) {
                            const int ii = i + di, jj = j + dj, kk = k + dk;
                            if (ii >= 0 && ii < nx && jj >= 0 && jj < ny && kk >= 0 && kk < nz && !is_solid(m, ii, jj, kk)) near = true;
                        }
                if (!near) return;
                Ghost g;
                g.cell = c;
                double wx, wy, wz = 0.0;
                if (ball)
                    closest_wall_point3(m.xc(i), m.yc(j), m.zc(k), wx, wy, wz, g.nx, g.ny, g.nz);
                else
                    closest_wall_point(m.xc(i), m.yc(j), wx, wy, g.nx, g.ny);
                g.wx = wx;
                g.wy = wy;
                g.wz = wz;
                if (moving_) body_velocity(wx, wy, wz, g.wu, g.wv, g.ww);
                const double ez = ball ? m.zc(k) - wz : 0.0;
                const double dg = std::sqrt((m.xc(i) - wx) * (m.xc(i) - wx) + (m.yc(j) - wy) * (m.yc(j) - wy) + ez * ez);
                double di;
                const bool found = ball ? probe_out3(wx, wy, wz, g.nx, g.ny, g.nz, dg, di, g.image)
                                        : probe_out(wx, wy, g.nx, g.ny, dg, di, g.image, k);
                if (!found) {
                    // no fluid around any image point (a slot or a part of the body thinner than the stencil): the nearest fluid
                    // cell of the two-cell neighbourhood gives density and pressure, and the ratio zero leaves the ghost cell at rest
                    // (no-slip) or with that cell's tangential velocity (slip); first order there, counted in ghost_fallback_count
                    double best = 1e300;
                    int cn = -1;
                    for (int dk = -dkmax; dk <= dkmax; ++dk)
                        for (int dj = -2; dj <= 2; ++dj)
                            for (int dii = -2; dii <= 2; ++dii) {
                                const int ii = i + dii, jj = j + dj, kk = k + dk;
                                if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz || is_solid(m, ii, jj, kk)) continue;
                                const double ex = dii * m.dx, ey = dj * m.dy, ezz = d3 ? dk * m.dz : 0.0;
                                const double d2 = ex * ex + ey * ey + ezz * ezz;
                                if (d2 < best) {
                                    best = d2;
                                    cn = m.cell(ii, jj, kk);
                                }
                            }
                    for (int q = 0; q < 8; ++q) {
                        g.image.cell[q] = cn;
                        g.image.w[q] = q == 0 ? 1.0 : 0.0;
                    }
                    g.ratio = 0.0;
                    g.span = 0.0;
                    ++fallback_;
                } else {
                    g.ratio = dg / di;
                    g.span = dg + di;
                    if (curvature_ && slip_) g.kappa = wall_curvature(wx, wy, g.nx, g.ny, 1.5 * h);
                }
                ghost_.push_back(g);
                if (!sparse_) ghost_mask_[c] = 1;
    };
    if (candidates) {
        for (const int c : *candidates) visit(c % nx, (c / nx) % ny, c / (nx * ny));
    } else {
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) visit(i, j, k);
    }
    // surface samples for the loads, at most half a cell apart
    const auto add_point = [&](double wx, double wy, double nxw, double nyw, double ds) {
        SurfacePoint sp;
        sp.x = wx;
        sp.y = wy;
        sp.nx = nxw;
        sp.ny = nyw;
        sp.ds = ds;
        if (!probe_out(wx, wy, nxw, nyw, 0.0, sp.d, sp.probe, 0)) return;
        if (make_probe(m, wx + 2.0 * sp.d * nxw, wy + 2.0 * sp.d * nyw, sp.probe2)) surface_.push_back(sp);
    };
    if (d3) {
        // no surface samples in 3-D: the monitor loads are the momentum flux into the solid cells
    } else if (shape_ == Shape::Circle) {
        const double pi = std::acos(-1.0);
        const int n = std::max(64, static_cast<int>(std::ceil(2.0 * pi * r_ / (0.5 * h))));
        for (int k = 0; k < n; ++k) {
            const double th = 2.0 * pi * (k + 0.5) / n;
            add_point(cx_ + r_ * std::cos(th), cy_ + r_ * std::sin(th), std::cos(th), std::sin(th), 2.0 * pi * r_ / n);
        }
    } else {
        const auto& pts = poly_.pts;
        for (size_t k = 0; k < pts.size(); ++k) {
            const auto &a = pts[k], &b = pts[(k + 1) % pts.size()];
            const double ex = b[0] - a[0], ey = b[1] - a[1], l = std::sqrt(ex * ex + ey * ey);
            if (l <= 0.0) continue;
            double nxs = ey / l, nys = -ex / l;
            const double mx = 0.5 * (a[0] + b[0]), my = 0.5 * (a[1] + b[1]);
            if (poly_.contains(mx + 1e-6 * l * nxs, my + 1e-6 * l * nys)) {
                nxs = -nxs;
                nys = -nys;
            }
            const int ns = std::max(1, static_cast<int>(std::ceil(l / (0.5 * h))));
            for (int q = 0; q < ns; ++q) {
                const double t = (q + 0.5) / ns;
                add_point(a[0] + t * ex, a[1] + t * ey, nxs, nys, l / ns);
            }
        }
    }
    ghost_on_ = true;
}

void ImmersedBoundary::fill_ghosts_part(const CellIndex& local, const CellState& in, Field& U, const EOS& eos, bool reset) const {
    fill_ghost_cells(local, in, U, eos);
    // deeper solid cells: at rest, or (reset) at the reference state
    const State deep = eos.prim_to_cons({rho_ref_, 0.0, 0.0, p_ref_, 0.0});
    const int n = static_cast<int>(mask_.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) {
        if (!mask_[c] || ghost_mask_[c]) continue;
        const int l = local(c);
        if (l < 0) continue;
        if (moving_) {   // the deep cells ride with the body
            double bu, bv, bw;
            body_velocity(mesh_.xc(c % nx_), mesh_.yc((c / nx_) % ny_), nz_ > 1 ? mesh_.zc(c / (nx_ * ny_)) : 0.0, bu, bv, bw);
            if (reset) {
                U[static_cast<size_t>(l)] = eos.prim_to_cons({rho_ref_, bu, bv, p_ref_, bw});
            } else {
                State W = eos.cons_to_prim(U[static_cast<size_t>(l)]);
                W[1] = bu;
                W[2] = bv;
                W[4] = bw;
                U[static_cast<size_t>(l)] = eos.prim_to_cons(W);
            }
            continue;
        }
        if (reset) {
            U[static_cast<size_t>(l)] = deep;
            continue;
        }
        State W = eos.cons_to_prim(U[static_cast<size_t>(l)]);
        W[1] = W[2] = W[4] = 0.0;
        U[static_cast<size_t>(l)] = eos.prim_to_cons(W);
    }
}

// The curvature correction may change a ghost pressure (p + p_inf) by a factor within [kCurvLow, kCurvHigh] only: the normal momentum
// balance holds in equilibrium, and an impulsive start (free stream sliding along a wall that has not yet got its pressure field)
// would otherwise draw a suction of several times the pressure on the wall.
static const double kCurvLow = 0.5, kCurvHigh = 2.0;
// Weight of the correction: 1 for a normal velocity of zero at the image point, 0 at |u_n| = kCurvAlpha |u_t|. Without it an impulsively
// started blunt body (Mach 2 cylinder from a uniform state) keeps its bow shock pinned to the wall; with 0.1 to 0.3 it detaches, 1 pins it.
static const double kCurvAlpha = 0.2;

void ImmersedBoundary::fill_ghost_cells(const CellIndex& local, const CellState& in, Field& U, const EOS& eos) const {
    // every ghost state is computed from fluid cells only, then written: the result does not depend on the order
    const int ng = static_cast<int>(ghost_.size());
    std::vector<State> val(static_cast<size_t>(ng));
    std::vector<int> dst(static_cast<size_t>(ng));
#pragma omp parallel for schedule(static) if (ng >= kOmpMinWork)
    for (int k = 0; k < ng; ++k) {
        const Ghost& g = ghost_[static_cast<size_t>(k)];
        dst[static_cast<size_t>(k)] = local(g.cell);
        if (dst[static_cast<size_t>(k)] < 0) continue;
        State W = g.image.at(in, eos);
        if (hydro_) W[3] -= W[0] * g.span * (gx_ * g.nx + gy_ * g.ny + (nz_ > 1 ? gz_ * g.nz : 0.0));   // hydrostatic pressure from the image point to the ghost cell
        const bool d3 = nz_ > 1;   // the 2-D lines stay as they were (no extra zero terms: the bits of the 2-D run are fixed)
        if (moving_) {   // the wall condition in the frame of the wall point: relative velocity through zero (no-slip) or reflected (slip)
            const double ru = W[1] - g.wu, rv = W[2] - g.wv, rw = d3 ? W[4] - g.ww : 0.0;
            const double rn = d3 ? ru * g.nx + rv * g.ny + rw * g.nz : ru * g.nx + rv * g.ny;
            double ux, uy, uz = 0.0;
            if (slip_) {
                ux = g.wu + ru - rn * g.nx - g.ratio * rn * g.nx;
                uy = g.wv + rv - rn * g.ny - g.ratio * rn * g.ny;
                if (d3) uz = g.ww + rw - rn * g.nz - g.ratio * rn * g.nz;
            } else {
                ux = g.wu - g.ratio * ru;
                uy = g.wv - g.ratio * rv;
                if (d3) uz = g.ww - g.ratio * rw;
            }
            val[static_cast<size_t>(k)] = eos.prim_to_cons({W[0], ux, uy, W[3], uz});
            continue;
        }
        const double un = d3 ? W[1] * g.nx + W[2] * g.ny + W[4] * g.nz : W[1] * g.nx + W[2] * g.ny;
        if (curvature_ && slip_ && g.kappa != 0.0) {   // normal momentum at the wall: p grows outwards by rho kappa u_t^2
            const double tx = W[1] - un * g.nx, ty = W[2] - un * g.ny;
            const double pi = W[3], pinf = eos.p_inf;
            // the balance holds where the flow follows the wall: weight 1 for a normal velocity of zero at the image point, 0 from
            // |u_n| = kCurvAlpha |u_t| on (the free stream of an impulsive start hits the wall, and there it must not act)
            const double ut = std::sqrt(tx * tx + ty * ty);
            const double wgt = std::max(0.0, 1.0 - std::abs(un) / (kCurvAlpha * ut + 1e-300));
            const double dp = wgt * W[0] * g.kappa * (tx * tx + ty * ty) * g.span;
            const double pg = std::min(std::max(pi - dp, kCurvLow * (pi + pinf) - pinf), kCurvHigh * (pi + pinf) - pinf);
            W[0] *= std::pow((pg + pinf) / (pi + pinf), 1.0 / eos.gamma);   // constant entropy along the normal
            W[3] = pg;
        }
        double ux, uy, uz = 0.0;
        if (slip_) {   // tangential velocity kept, normal velocity reflected through zero at the wall
            ux = W[1] - un * g.nx - g.ratio * un * g.nx;
            uy = W[2] - un * g.ny - g.ratio * un * g.ny;
            if (d3) uz = W[4] - un * g.nz - g.ratio * un * g.nz;
        } else {   // whole velocity through zero at the wall
            ux = -g.ratio * W[1];
            uy = -g.ratio * W[2];
            if (d3) uz = -g.ratio * W[4];
        }
        val[static_cast<size_t>(k)] = eos.prim_to_cons({W[0], ux, uy, W[3], uz});
    }
    for (int k = 0; k < ng; ++k)
        if (dst[static_cast<size_t>(k)] >= 0) U[static_cast<size_t>(dst[static_cast<size_t>(k)])] = val[static_cast<size_t>(k)];
}

double ImmersedBoundary::memory_bytes() const {
    return container_bytes(mask_) + container_bytes(ghost_) + container_bytes(surface_) + container_bytes(ghost_mask_);
}

std::vector<std::pair<int, int>> ImmersedBoundary::ghost_reads() const {
    std::vector<std::pair<int, int>> v;
    for (const Ghost& g : ghost_)
        for (int k = 0; k < 8; ++k)
            if (g.image.w[k] != 0.0) v.push_back({g.cell, g.image.cell[k]});
    return v;
}

std::vector<int> ImmersedBoundary::ghost_cell_list() const {
    std::vector<int> v;
    for (const Ghost& g : ghost_) v.push_back(g.cell);
    return v;
}

std::vector<double> ImmersedBoundary::ghost_ratios() const {
    std::vector<double> v;
    for (const Ghost& g : ghost_) v.push_back(g.ratio);
    return v;
}

std::vector<int> ImmersedBoundary::referenced_cells() const {
    std::vector<int> v = ghost_cell_list();
    for (const auto& pr : ghost_reads()) v.push_back(pr.second);
    const std::vector<int> s = surface_inputs(0, 1);
    v.insert(v.end(), s.begin(), s.end());
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

int ImmersedBoundary::ghost_reach() const {
    const auto cheb = [&](int a, int b) { return std::max(std::abs(a % nx_ - b % nx_), std::abs(a / nx_ - b / nx_)); };
    int r = 0;
    for (const auto& pr : ghost_reads()) r = std::max(r, cheb(pr.first, pr.second));
    // surface probes: from the nearest ghost cell (inside the body) to the probe cells
    const std::vector<int> ghosts = ghost_cell_list();
    for (const int c : surface_inputs(0, 1)) {
        int best = 1 << 30;
        for (const int g : ghosts) best = std::min(best, cheb(g, c));
        r = std::max(r, best);
    }
    return r + 1;
}

std::vector<int> ImmersedBoundary::ghost_inputs(const CellIndex& local) const {
    std::vector<int> v;
    for (const Ghost& g : ghost_)
        if (local(g.cell) >= 0)
            for (int k = 0; k < 8; ++k)
                if (g.image.w[k] != 0.0) v.push_back(g.image.cell[k]);
    return v;
}

std::vector<int> ImmersedBoundary::surface_inputs(int part, int parts) const {
    std::vector<int> v;
    for (size_t k = static_cast<size_t>(part); k < surface_.size(); k += static_cast<size_t>(parts))
        for (const Probe* pr : {&surface_[k].probe, &surface_[k].probe2})
            for (int q = 0; q < 8; ++q)
                if (pr->w[q] != 0.0) v.push_back(pr->cell[q]);
    return v;
}

std::array<double, 3> ImmersedBoundary::surface_loads(const Field& U, const EOS& eos, double mu, double cx, double cy) const {
    return surface_loads_part(0, 1, [&U](int c) -> const State& { return U[c]; }, eos, mu, cx, cy);
}

std::array<double, 3> ImmersedBoundary::surface_loads_part(int part, int parts, const CellState& in, const EOS& eos, double mu,
                                                           double cx, double cy) const {
    double fx = 0.0, fy = 0.0, mz = 0.0;
    for (size_t k = static_cast<size_t>(part); k < surface_.size(); k += static_cast<size_t>(parts)) {
        const SurfacePoint& sp = surface_[k];
        const State W1 = sp.probe.at(in, eos), W2 = sp.probe2.at(in, eos);
        const double pw = 2.0 * W1[3] - W2[3];   // wall pressure, linear extrapolation from d and 2 d
        double tx = -pw * sp.nx, ty = -pw * sp.ny;
        if (mu > 0.0) {   // wall shear: slope at the wall of the quadratic through 0 (no-slip), u_t(d), u_t(2 d)
            const double un1 = W1[1] * sp.nx + W1[2] * sp.ny, un2 = W2[1] * sp.nx + W2[2] * sp.ny;
            tx += mu * (4.0 * (W1[1] - un1 * sp.nx) - (W2[1] - un2 * sp.nx)) / (2.0 * sp.d);
            ty += mu * (4.0 * (W1[2] - un1 * sp.ny) - (W2[2] - un2 * sp.ny)) / (2.0 * sp.d);
        }
        const double ex = tx * sp.ds, ey = ty * sp.ds;
        fx += ex;
        fy += ey;
        mz += (sp.x - cx) * ey - (sp.y - cy) * ex;
    }
    return {fx, fy, mz};
}

}   // namespace fv
