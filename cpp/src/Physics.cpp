#include "fv/Physics.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <string>
#include <optional>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "fv/CutCell.hpp"
#include "fv/CutWall.hpp"
#include "fv/MemoryBytes.hpp"
#include "fv/Profile.hpp"
#include "fv/Surface.hpp"
#include "fv/ViscousBound.hpp"
#include "SchemesSimd.hpp"
#include "DynamicLES.hpp"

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
                                      const Field& U_pad, Field& Rv, const PeriodicAxes* cg, bool accumulate) const {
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
        // Cross terms: the opposite edge cell on a periodic axis, zero gradient at the other sides
        const bool px = cg && cg->periodic_x;
        const int xL = (lo && px) ? j * nx + nx - 1 : cL, xR = (hi && px) ? j * nx : cR;
        double du_dy = 0.5 * (dudy[xL] + dudy[xR]);
        double dv_dy = 0.5 * (dvdy[xL] + dvdy[xR]);
        if (bface2_ && (lo || hi) && !px) {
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
        const bool py = cg && cg->periodic_y;
        const int yB = (lo && py) ? (ny - 1) * nx + i : cB, yT = (hi && py) ? i : cT;
        double du_dx = 0.5 * (dudx[yB] + dudx[yT]);
        double dv_dx = 0.5 * (dvdx[yB] + dvdx[yT]);
        if (bface2_ && (lo || hi) && !py) {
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
    // (the shares of the ranks, the levels of the mesh), and it stays below the face wave speed as the viscosity goes to zero.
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
                                           const PeriodicAxes* cg, bool accumulate, const SweepBox* box) const {
    constexpr double MU_DIAG = 4.0 / 3.0;
    constexpr double MU_OFF = 2.0 / 3.0;

    const int nx = mesh.nx, ny = mesh.ny, n = nx * ny;
    const double dx = mesh.dx, dy = mesh.dy;
    const double gamma = eos_.gamma;
    const double k_cond = eos_.transport_law().thermal_conductivity(mu_, Pr_);

    std::optional<ProfileScope> sweep_profile;   // (a box is a small part of a section of its caller)
    if (!box) sweep_profile.emplace(Section::ViscousSweep);
    const int ca = box ? box->lo[0] : 0, cb = box ? box->hi[0] : nx;   // the columns of the residual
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
    const double* const eddy = box ? box->eddy : nullptr;
    const double k_turb = box ? box->eddy_heat : 0.0;
#ifdef FV_SIMD
    const bool simd = detail::simd_available() && nx >= 6;
#endif
    // `local` receives the largest wave-speed bound of the cells of the row (a maximum is order independent)
    // `beside`: a box needs the cells beside its columns too (the rows of the residual, whose x faces read them)
    auto fill = [&](int j, const Row& r, double& local, bool beside) {
        const int c0 = box && beside ? ca - 1 : ca, c1 = box && beside ? cb + 1 : cb;
        const State* cur = &U[static_cast<size_t>(j) * nx];
        const State* north = j + 1 < ny ? cur + nx : &F.top[1];
        const State* south = j > 0 ? cur - nx : &F.bottom[1];
        const double* const row_eddy = eddy ? eddy + static_cast<size_t>(j) * nx : nullptr;
        const char* const row_counted = box && box->counted ? box->counted + static_cast<size_t>(j) * nx : nullptr;
        // twin of detail::viscous_row_cells_simd (change them together)
        double beyond = 0.0;   // (the cells beside a box count nowhere: they may be ghost states)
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
                const double mu_t = row_eddy ? row_eddy[i] : 0.0;
                const double nu_eff = viscous_nu_eff(row_eddy ? mu_ + mu_t : mu_, row_eddy ? k_cond + mu_t * k_turb : k_cond, gamma, rho);
                const double s = viscous_speed_bound(std::max(std::abs(w[1]), std::abs(w[2])), eos_.sound_speed(w[3], rho), L, inv_h2, nu_eff);
                double& most = i >= ca && i < cb && !(row_counted && !row_counted[i]) ? local : beyond;
                most = std::max(most, s);
            }
        };
#ifdef FV_SIMD
        if (simd) {
            // the columns 1 .. nx-2 have both neighbours in the row: four at a time; the ends and the leftovers are scalar
            const int v0 = box ? ca : std::max(c0, 1), nv = ((std::min(box ? cb : c1, nx - 1) - v0) / 4) * 4;
            double* const out[7] = {r.u, r.v, r.T, r.dudx, r.dudy, r.dvdx, r.dvdy};
            scalar_cells(c0, v0);
            local = std::max(local, detail::viscous_row_cells_simd(eos_, mu_, k_cond, L, inv_h2, dx, dy, cur, north, south, v0, nv, out, row_eddy, k_turb, row_counted));
            scalar_cells(v0 + nv, c1);
            return;
        }
#endif
        scalar_cells(c0, c1);
    };

    const bool px = cg && cg->periodic_x, py = cg && cg->periodic_y;

    // the viscosity and the conductivity of the face between two cells
    const auto coefficients = [&](int left, int right) {
        if (!eddy) return std::pair<double, double>{mu_, k_cond};
        const double mu_t = 0.5 * (eddy[left] + eddy[right]);
        return std::pair<double, double>{mu_ + mu_t, k_cond + mu_t * k_turb};
    };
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
        const int xL = (lo && px) ? nx - 1 : cL, xR = (hi && px) ? 0 : cR;
        double du_dy = 0.5 * (c.dudy[xL] + c.dudy[xR]);
        double dv_dy = 0.5 * (c.dvdy[xL] + c.dvdy[xR]);
        if (bface2_ && (lo || hi) && !px) {
            const int ig = lo ? 0 : nx + 1, ic = lo ? 1 : nx;
            auto face = [&](int jj, int q) { return 0.5 * (Wp(jj, ig)[q] + Wp(jj, ic)[q]); };
            du_dy = (face(j + 2, 1) - face(j, 1)) / (2.0 * dy);
            dv_dy = (face(j + 2, 2) - face(j, 2)) / (2.0 * dy);
        }
        const auto [mu, k_face] = coefficients(j * nx + cL, j * nx + cR);
        const double tau_xx = mu * (MU_DIAG * du_dx - MU_OFF * dv_dy);
        const double tau_xy = mu * (du_dy + dv_dx);
        const double q_x = -k_face * dT_dx;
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
        double du_dx = 0.5 * (B.dudx[i] + T.dudx[i]);
        double dv_dx = 0.5 * (B.dvdx[i] + T.dvdx[i]);
        if (bface2_ && (lo || hi) && !py) {
            const int jg = lo ? 0 : ny + 1, jc = lo ? 1 : ny;
            auto face = [&](int ii, int q) { return 0.5 * (Wp(jg, ii)[q] + Wp(jc, ii)[q]); };
            du_dx = (face(i + 2, 1) - face(i, 1)) / (2.0 * dx);
            dv_dx = (face(i + 2, 2) - face(i, 2)) / (2.0 * dx);
        }
        const auto [mu, k_face] = coefficients((lo ? j : j - 1) * nx + i, (hi ? j - 1 : j) * nx + i);
        const double tau_yy = mu * (MU_DIAG * dv_dy - MU_OFF * du_dx);
        const double tau_yx = mu * (du_dy + dv_dx);
        const double q_y = -k_face * dT_dy;
        return {0.0, tau_yx * dx, tau_yy * dx, (u_f * tau_yx + v_f * tau_yy - q_y) * dx};
    };

    const double inv_area = 1.0 / mesh.cell_area();
    // the rows j0 .. j1 - 1 of the residual
    const auto sweep = [&](int j0, int j1, double& local) {
        thread_local std::vector<double> store, fstore;
        store.resize(static_cast<size_t>(4) * 7 * nx);
        auto row_at = [&](int k) {
            double* b = store.data() + static_cast<size_t>(k) * 7 * nx;
            return Row{b, b + nx, b + 2 * nx, b + 3 * nx, b + 4 * nx, b + 5 * nx, b + 6 * nx};
        };
        Row cur = row_at(0), nxt = row_at(1);
        const Row first_below = row_at(2), top_wrap = row_at(3);
        // The face fluxes of the row, components 1..3 (0 and 4 are zero): x faces 0..nx, the y faces below and above the row.
        // The interior faces come from the vector kernels, the faces at the ends of the row and at the domain boundary
        // (ghost values, periodic seams, ...) from the lambdas above.
        fstore.resize(static_cast<size_t>(3) * (nx + 1) + static_cast<size_t>(6) * nx);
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
        const int f0 = std::max(ca, 1), f1 = box ? cb + 1 : nx;   // the x faces between two cells of the mesh
#ifdef FV_SIMD
        const int nvx = ((f1 - f0) / 4) * 4;
        const int nvy = ((cb - ca) / 4) * 4;   // y faces ca .. cb-1
#endif
        // the y faces under row j+1 .. (rows B below, T above); `interior`: the face is neither at the bottom nor at the top of the domain
        const auto y_faces = [&](int jface, const Row& B, const Row& T, double* const* g) {
            int i0 = ca;
#ifdef FV_SIMD
            if (simd && jface > 0 && jface < ny) {
                const double* const bq[5] = {B.u, B.v, B.T, B.dudx, B.dvdx};
                const double* const tq[5] = {T.u, T.v, T.T, T.dudx, T.dvdx};
                const double* const up = eddy ? eddy + static_cast<size_t>(jface) * nx : nullptr;
                detail::viscous_row_yfaces_simd(mu_, k_cond, dx, dy, bq, tq, ca, nvy, g[0], g[1], g[2], up ? up - nx : nullptr, up, k_turb);
                i0 = ca + nvy;
            }
#endif
            for (int i = i0; i < cb; ++i) put_y(g, i, yflux(jface, i, B, T));
        };
        const double zero_slot = ((0.0 + (0.0 - 0.0)) + (0.0 - 0.0)) * inv_area;   // slots 0 and 4 of the balance (all fluxes zero there)
        // the y-faces under the first row: the row below, or at the bottom of the domain the first row (the opposite
        // edge row on a periodic axis)
        double seam = 0.0;
        fill(j0, cur, local, true);
        fill(j0 == 0 ? (py ? ny - 1 : 0) : j0 - 1, first_below, box ? seam : local, false);
        y_faces(j0, first_below, cur, gb);
        const auto wall_y = [&](int side, double* const* g) {
            if (!box || !box->wall[side]) return;
            for (int i = ca; i < cb; ++i) put_y(g, i, box->wall[side][i - ca]);
        };
        wall_y(2, gb);
        for (int j = j0; j < j1; ++j) {
            // the row above (or, at the top of the domain, the last row, the first one on a periodic axis)
            const Row* top = &cur;
            if (j + 1 < ny) {
                fill(j + 1, nxt, box && j + 1 == j1 ? seam : local, j + 1 < j1);
                top = &nxt;
            } else if (py) {
                fill(0, top_wrap, local, false);
                top = &top_wrap;
            }
            if (!box) {
                put_x(0, xflux(j, 0, cur));
                put_x(nx, xflux(j, nx, cur));
            }
            int i0 = f0;
#ifdef FV_SIMD
            if (simd) {
                detail::viscous_row_xfaces_simd(mu_, k_cond, dx, dy, cur.u, cur.v, cur.T, cur.dudy, cur.dvdy, f0, nvx, fx[0], fx[1], fx[2], eddy ? eddy + static_cast<size_t>(j) * nx : nullptr, k_turb);
                i0 = f0 + nvx;
            }
#endif
            for (int i = i0; i < f1; ++i) put_x(i, xflux(j, i, cur));
            if (box && box->wall[0]) put_x(ca, box->wall[0][j - j0]);
            if (box && box->wall[1]) put_x(cb, box->wall[1][j - j0]);
            y_faces(j + 1, cur, *top, gt);
            if (j + 1 == j1) wall_y(3, gt);
            for (int i = ca; i < cb; ++i) {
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
    };
    double s_max = 0.0;
    if (box) {
        sweep(box->lo[1], box->hi[1], s_max);
        return s_max;
    }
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
        if (j0 < j1) sweep(j0, j1, local);
#pragma omp critical(fv_viscous_speed_rows)
        s_max = std::max(s_max, local);
    }
    return s_max;
}

// Wall-adapting local eddy viscosity: with Sd the traceless symmetric part of G G, (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4)).
double NavierStokes::wale_rate(const double (*G)[3]) {
    double g2[3][3];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) g2[a][b] = G[a][0] * G[0][b] + G[a][1] * G[1][b] + G[a][2] * G[2][b];
    const double third = (g2[0][0] + g2[1][1] + g2[2][2]) / 3.0;
    double ss = 0.0, dd = 0.0;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            const double s = 0.5 * (G[a][b] + G[b][a]), sd = 0.5 * (g2[a][b] + g2[b][a]) - (a == b ? third : 0.0);
            ss += s * s;
            dd += sd * sd;
        }
    const double below = ss * ss * std::sqrt(ss) + dd * std::sqrt(std::sqrt(dd));
    return below > 0.0 ? dd * std::sqrt(dd) / below : 0.0;
}

// Compressible Smagorinsky model, DLES Eqs. (2)-(3), or WALE. Add -tau_sgs and
// -Cp Q - J/2 to the diffusive flux. Return the dynamic eddy viscosity for the CFL estimate.
// (WALE carries no isotropic part: the model of it grows with |S|, also in a laminar shear layer.)
double NavierStokes::add_closure_flux(State& flux, int d, double area, double rho, double delta2, double cp_over_prt, double s2,
                                      const double (*G)[3], const double dev[3], const double vf[3], double dT) const {
    constexpr double Cs = kSmagorinskyCs, Cw = kWaleCw, Ci = 0.09;
    const double mu_t = wale_ ? rho * (Cw * Cw * delta2) * wale_rate(G) : rho * (Cs * Cs * delta2) * std::sqrt(s2);
    const double trace = wale_ ? 0.0 : Ci * rho * delta2 * s2;
    double work = 0.0;
    for (int a = 0; a < 3; ++a) {
        const double stress = mu_t * dev[a] - (a == d ? trace / 3.0 : 0.0);
        flux[kMom[a]] += stress * area;
        work += vf[a] * stress;
    }
    flux[3] += (0.5 * work + mu_t * cp_over_prt * dT) * area;
    return mu_t;
}

void NavierStokes::set_channel_wall_model(bool on) {
    channel_wall_ = on;
    if (on) CutWall3::equilibrium_shear(1.0, 1.0, 1.0, 1.0, 1e-3, 1.0, 0.7);
}

double NavierStokes::channel_wall_flux(State& flux, const State& w, double dy, double signed_area) const {
    const auto wall = CutWall3::channel_sample(w, channel_sample_height(dy), mu_, eos_.transport_law().thermal_conductivity(1.0, 1.0), Pr_);
    const double u = std::hypot(w[1], w[4]);
    const double drag = u > 0 ? wall.tau / u : mu_ / wall.h;
    const double scale = signed_area * drag;
    flux[1] = scale * w[1];
    flux[4] = scale * w[4];
    flux[3] = 0.0;
    return std::max(mu_, drag * wall.h);
}

// 3-D viscous residual.  For a face normal to axis d the velocity-gradient tensor
// G[a][b] = du_a/dx_b uses compact differences across the face for b == d and
// face averages of the cell-centre gradients otherwise (the "cross" terms).
double NavierStokes::viscous_residual_3d(const Field& U, const Mesh& m, const PaddedFrame3& ghosts, Field& Rv, const PeriodicAxes* cg,
                                         double length, bool accumulate, const std::array<std::vector<std::vector<int>>, 3>* skip,
                                         const SweepBox* box) const {
    constexpr double MU_DIAG = 4.0 / 3.0;
    constexpr double MU_OFF = 2.0 / 3.0;
    const int nx = m.nx, ny = m.ny, nz = m.nz, n = nx * ny * nz;
    const double h[3] = {m.dx, m.dy, m.dz};
    const double gamma = eos_.gamma;
    const double k_cond = eos_.transport_law().thermal_conductivity(mu_, Pr_);

    std::optional<ProfileScope> sweep_profile;   // (a box is a small part of a section of its caller)
    if (!box) sweep_profile.emplace(Section::ViscousSweep);
    const int ca = box ? box->lo[0] : 0, cb = box ? box->hi[0] : nx;   // the columns of the residual
    // The primitive state at padded (ii, jj, kk), by value: the boundary faces only
    const auto padded = [&](int ii, int jj, int kk) -> State {
        const bool inside = ii > 0 && ii <= nx && jj > 0 && jj <= ny && kk > 0 && kk <= nz;
        return eos_.cons_to_prim(inside ? U[m.cell(ii - 1, jj - 1, kk - 1)] : ghosts.at(ii, jj, kk));
    };
    const bool periodic[3] = {cg && cg->periodic_x, cg && cg->periodic_y, cg && cg->periodic_z};
#ifdef FV_SIMD
    const bool simd3 = !les_ && detail::simd_available();   // (the vector face kernel has no closure)
#endif
    const double* const eddy = box ? box->eddy : nullptr;
    const double k_turb = box ? box->eddy_heat : 0.0;
    if (eddy && les_) throw std::logic_error("NavierStokes: an eddy viscosity beside a closure of the viscous terms");

    // Speed that bounds the explicit time step, as in the 2-D version: D = max(4/3 nu, kappa / (rho c_v)), the
    // convective length is L = 2 / sum(1/h), and the viscous part of the speed is 2 L D sum 1/h^2.
    const double inv_h2 = inv_h2_3d(m.dx, m.dy, m.dz);
    const double L = length > 0.0 ? length : step_length_3d(m.dx, m.dy, m.dz);
    const auto speed = [&](const State& w, double mu, double conductivity) {
        const double rho = w[0];
        const double nu_eff = viscous_nu_eff(mu, conductivity, gamma, rho);
        return viscous_speed_bound(std::max({std::abs(w[1]), std::abs(w[2]), std::abs(w[4])}), eos_.sound_speed(w[3], rho), L, inv_h2, nu_eff);
    };

    // The cell quantities of a row of cells: arrays q = 0 .. nq - 1 of nx entries, array q at row + q * Q: u, v, w, T, the nine
    // G[a][b] (4 + 3 a + b) and, for the eddy viscosity, rho and p. The central differences of the conservative state (the padded state)
    // feed G[a][b] = (d(rho u_a)/dx_b - u_a d(rho)/dx_b) / rho. Without a model the speed bound of the cells is taken here too.
    const int nq = les_ ? 15 : 13;
    const auto grad_at = [](int a, int b) { return static_cast<size_t>(4 + 3 * a + b); };
#ifdef FV_SIMD
    const bool simd_cells = detail::simd_available();
#endif
    // `beside`: a box needs the cells beside its columns too (the rows of the residual, whose x faces read them).
    const auto fill_row = [&](int j, int k, double* row, size_t Q, double& local, bool beside) {
        const int c0 = box && beside ? ca - 1 : ca, c1 = box && beside ? cb + 1 : cb;
        thread_local std::vector<State> wrow;
        wrow.resize(static_cast<size_t>(nx));
        State* const w = wrow.data();
        const State* cur = &U[m.cell(0, j, k)];
        const size_t plane = static_cast<size_t>(nx) * ny;
        // the rows on the four sides across the row, and the ghost entries at its two ends
        const State* const side[4] = {j > 0 ? cur - nx : &ghosts.at(1, 0, k + 1), j + 1 < ny ? cur + nx : &ghosts.at(1, ny + 1, k + 1),
                                      k > 0 ? cur - plane : &ghosts.at(1, j + 1, 0), k + 1 < nz ? cur + plane : &ghosts.at(1, j + 1, nz + 1)};
        for (int i = c0; i < c1; ++i) w[i] = eos_.cons_to_prim(cur[i]);
        const auto cells = [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) {
                const double rho = w[i][0];
                row[3 * Q + i] = w[i][3] / rho;
                const State* nb[3][2] = {{i > 0 ? cur + i - 1 : &ghosts.at(0, j + 1, k + 1), i + 1 < nx ? cur + i + 1 : &ghosts.at(nx + 1, j + 1, k + 1)},
                                         {side[0] + i, side[1] + i},
                                         {side[2] + i, side[3] + i}};
                double grad[3][5];   // grad[b][slot]: slots 0, 1, 2, 4
                for (int b = 0; b < 3; ++b)
                    for (int q : {0, 1, 2, 4}) grad[b][q] = ((*nb[b][1])[q] - (*nb[b][0])[q]) / (2.0 * h[b]);
                for (int a = 0; a < 3; ++a) {
                    const double ua = w[i][kMom[a]];
                    row[a * Q + i] = ua;
                    for (int b = 0; b < 3; ++b) row[grad_at(a, b) * Q + i] = (grad[b][kMom[a]] - ua * grad[b][0]) / rho;
                }
            }
        };
        int i0 = c0;
#ifdef FV_SIMD
        // the cells 1 .. nx - 2 have both neighbours in the row: four at a time
        const int v0 = std::max(c0, 1), nv = std::min(c1, nx - 1) > v0 ? ((std::min(c1, nx - 1) - v0) / 4) * 4 : 0;
        if (simd_cells && nv > 0) {
            double *op[4], *gp[9];
            for (size_t q = 0; q < 4; ++q) op[q] = row + q * Q + v0;
            for (size_t q = 0; q < 9; ++q) gp[q] = row + (4 + q) * Q + v0;
            cells(c0, v0);
            detail::viscous_cells3d_simd(m.dx, m.dy, m.dz, w + v0, cur + v0 - 1, cur + v0 + 1, side[0] + v0, side[1] + v0, side[2] + v0, side[3] + v0, nv, op, gp);
            i0 = v0 + nv;
        }
#endif
        cells(i0, c1);
        if (les_)
            for (int i = c0; i < c1; ++i) {
                row[13 * Q + i] = w[i][0];
                row[14 * Q + i] = w[i][3];
            }
        else   // (not the cells beside a box: they may be ghost states)
        {
            const double* const row_eddy = eddy ? eddy + (cur - U.data()) : nullptr;
            const char* const counted = box && box->counted ? box->counted + (cur - U.data()) : nullptr;
            int i1 = ca;
#ifdef FV_SIMD
            if (const int four = (cb - ca) & ~3; simd_cells && four > 0) {
                local = std::max(local, detail::viscous_speed3d_simd(eos_, mu_, k_cond, L, inv_h2, w + ca, four, row_eddy ? row_eddy + ca : nullptr, k_turb, counted ? counted + ca : nullptr));
                i1 += four;
            }
#endif
            for (int i = i1; i < cb; ++i) {
                if (counted && !counted[i]) continue;
                local = std::max(local, row_eddy ? speed(w[i], mu_ + row_eddy[i], k_cond + row_eddy[i] * k_turb) : speed(w[i], mu_, k_cond));
            }
        }
    };

    double s_max = 0.0;
    // The quantities of the whole mesh are stored for the dynamic model, which filters them, and for the passes below (the reference of the
    // tests); the sweep keeps two planes of a tile.
    const bool whole = !box && (dmm_ || !fused3d_);
    if (whole) {
        scratch_.resize(static_cast<size_t>(nq) * n);
#pragma omp parallel if (n >= kOmpMinWork)
        {
            double local = 0.0;
#pragma omp for schedule(static) nowait
            for (int kj = 0; kj < ny * nz; ++kj) fill_row(kj % ny, kj / ny, &scratch_[static_cast<size_t>(kj) * nx], static_cast<size_t>(n), local, true);
#pragma omp critical(fv_viscous_speed)
            s_max = std::max(s_max, local);
        }
    }
    const double filter_width = les_ ? std::cbrt(m.cell_volume()) : 0.0;
    if (dmm_ && !box) {
        {
            ProfileScope profile(Section::ViscousConversion);
            W_.resize(static_cast<size_t>(n));
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
            for (int c = 0; c < n; ++c) W_[c] = eos_.cons_to_prim(U[c]);
        }
        double* G[3][3];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) G[a][b] = scratch_.data() + grad_at(a, b) * n;
        if (!dynamic_) dynamic_ = std::make_shared<detail::DynamicLES>();
        dynamic_->compute(m, W_.data(), G, filter_width * filter_width, nullptr);
    }
    const detail::DynamicLES* model = box ? box->model : dynamic_.get();
    const double cp = dmm_ ? eos_.transport_law().thermal_conductivity(1.0, 1.0) : 0.0;
    const double cp_over_prt = turbulent_heat_factor();

    // The viscous fluxes of one row of faces normal to axis d: out[i], i = 0 .. ni - 1, for the faces (i, j, k) of the face grid of
    // axis d (x faces: ni = nx + 1, j < ny, k < nz; y faces: ni = nx, j <= ny, k < nz; z faces: ni = nx, j < ny, k <= nz). A and B: the
    // cell quantities (fill_row) of the rows of the left and right cells, the same row for x faces. On the first and last y or z face the
    // row outside is the opposite one of a periodic axis, else the row inside: only its cross derivatives are read, the ghost entry gives
    // the values.
    const auto face_row = [&](int d, int j, int k, const double* A, const double* B, size_t Q, State* out, double& local) {
        const int first = ca, ni = cb + (d == 0);   // the faces first .. ni - 1
        const int n_d = d == 0 ? nx : (d == 1 ? ny : nz);
        const double area = m.face_area(d);
        const size_t row = static_cast<size_t>(d == 1 ? k * (ny + 1) + j : k * ny + j);
        const auto* omitted = skip && row < (*skip)[d].size() ? &(*skip)[d][row] : nullptr;
        {
            const auto face = [&](int i) {
                const int idx[3] = {i, j, k};
                const int t = idx[d];
                const bool lo = (t == 0), hi = (t == n_d);
                // the entries of the two cells in their rows; past the end of a row the opposite cell of a periodic axis or the own cell
                const int cL = d != 0 ? i : (lo ? (periodic[0] ? nx - 1 : 0) : i - 1);
                const int cR = d != 0 ? i : (hi ? (periodic[0] ? 0 : nx - 1) : i);
                // Values on each side (ghost from the padded state on boundary faces)
                double vL[3], vR[3], TL, TR;
                auto ghost = [&](bool high) -> State {
                    int p3[3] = {i + 1, j + 1, k + 1};
                    p3[d] = high ? n_d + 1 : 0;
                    return padded(p3[0], p3[1], p3[2]);
                };
                if (lo) {
                    const State g = ghost(false);
                    for (int a = 0; a < 3; ++a) vL[a] = g[kMom[a]];
                    TL = g[3] / g[0];
                } else {
                    for (int a = 0; a < 3; ++a) vL[a] = A[a * Q + cL];
                    TL = A[3 * Q + cL];
                }
                if (hi) {
                    const State g = ghost(true);
                    for (int a = 0; a < 3; ++a) vR[a] = g[kMom[a]];
                    TR = g[3] / g[0];
                } else {
                    for (int a = 0; a < 3; ++a) vR[a] = B[a * Q + cR];
                    TR = B[3 * Q + cR];
                }

                // physical boundary face: d u_a / d x_b from the tangential difference of the face values
                const bool phys = bface2_ && !periodic[d] && (lo || hi);
                auto cross = [&](int a, int b) {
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
                    return 0.5 * (A[grad_at(a, b) * Q + cL] + B[grad_at(a, b) * Q + cR]);
                };
                // Normal derivatives (compact) and face-averaged velocities
                double Gn[3], vf[3];
                for (int a = 0; a < 3; ++a) {
                    Gn[a] = (vR[a] - vL[a]) / h[d];
                    vf[a] = 0.5 * (vL[a] + vR[a]);
                }
                const double dT = (TR - TL) / h[d];
                // Cross terms: G[d][a] (a != d) and G[o][o] (o != d)
                double Gc[3][3] = {};
                if (d == 0) {
                    Gc[0][1] = cross(0, 1);
                    Gc[1][1] = cross(1, 1);
                    Gc[2][2] = cross(2, 2);
                    Gc[0][2] = cross(0, 2);
                } else if (d == 1) {
                    Gc[0][0] = cross(0, 0);
                    Gc[1][0] = cross(1, 0);
                    Gc[2][2] = cross(2, 2);
                    Gc[1][2] = cross(1, 2);
                } else {
                    Gc[0][0] = cross(0, 0);
                    Gc[1][1] = cross(1, 1);
                    Gc[2][0] = cross(2, 0);
                    Gc[2][1] = cross(2, 1);
                }
                double mu_face = mu_, k_face = k_cond;
                if (eddy) {   // (of a box: the two cells are cells of the mesh)
                    const int right_cell = m.cell(i, j, k);
                    const double mu_t = 0.5 * (eddy[right_cell - (d == 0 ? 1 : (d == 1 ? nx : nx * ny))] + eddy[right_cell]);
                    mu_face += mu_t;
                    k_face += mu_t * k_turb;
                }
                double dev[3], tau[3];   // shared column of 2 dev(S) and molecular traction
                for (int a = 0; a < 3; ++a) {
                    if (a == d) {
                        double others = 0.0;
                        for (int o = 0; o < 3; ++o)
                            if (o != d) others += Gc[o][o];
                        dev[a] = MU_DIAG * Gn[d] - MU_OFF * others;
                    } else {
                        dev[a] = Gn[a] + Gc[d][a];   // du_a/dx_d + du_d/dx_a
                    }
                    tau[a] = mu_face * dev[a];
                }
                const double q_d = -k_face * dT;
                out[i] = {0.0, tau[0] * area, tau[1] * area,
                          (vf[0] * tau[0] + vf[1] * tau[1] + vf[2] * tau[2] - q_d) * area, tau[2] * area};
                if (les_) {
                    // On the physical channel walls keep normal molecular stress. The
                    // stationary adiabatic surface does no work and transports no heat.
                    if (channel_wall_ && d == 1 && (lo || hi)) {
                        // The model's shear for the sampled cell's velocity, along that velocity.
                        const State w = padded(i + 1, (lo ? kChannelSampleCell : ny - 1 - kChannelSampleCell) + 1, k + 1);
                        const double mu_wall = channel_wall_flux(out[i], w, m.dy, lo ? area : -area);
                        local = std::max(local, speed(padded(i + 1, lo ? 1 : ny, k + 1), mu_wall, k_cond));
                        return;
                    }
                    // Only the shear in the tangential plane is missing from 2 S:S.
                    const int b = d == 0 ? 1 : 0, c = d == 2 ? 1 : 2;
                    Gc[c][b] = cross(c, b);
                    Gc[b][c] = cross(b, c);
                    for (int a = 0; a < 3; ++a) Gc[a][d] = Gn[a];
                    const double shear = Gc[c][b] + Gc[b][c];
                    const auto sq = [](double x) { return x * x; };
                    const double s2 = 2.0 * (sq(Gn[d]) + sq(Gc[b][b]) + sq(Gc[c][c]))
                                    + sq(dev[b]) + sq(dev[c]) + sq(shear);
                    const auto stored = [Q](const double* row, int c) -> State { return {row[13 * Q + c], row[c], row[Q + c], row[14 * Q + c], row[2 * Q + c]}; };
                    const State left = lo ? ghost(false) : stored(A, cL), right = hi ? ghost(true) : stored(B, cR);
                    const double rho = 0.5 * (left[0] + right[0]);
                    double mu_t, conductivity;
                    if (dmm_) {
                        const double scale = rho * filter_width * filter_width * std::sqrt(s2);
                        const detail::Similarity *sL, *sR;
                        if (box) {
                            sR = box->similar + m.cell(i, j, k);
                            sL = sR - (d == 0 ? 1 : (d == 1 ? nx : nx * ny));
                        } else {
                            sL = &model->cells[static_cast<int>(A - scratch_.data()) + cL];
                            sR = &model->cells[static_cast<int>(B - scratch_.data()) + cR];
                        }
                        model->add_flux(out[i], d, area, cp, scale, dev, vf, dT, *sL, *sR);
                        mu_t = model->viscosity * scale;
                        conductivity = k_cond + cp * model->diffusivity * scale;
                    } else {
                        mu_t = add_closure_flux(out[i], d, area, rho, filter_width * filter_width, cp_over_prt, s2, Gc, dev, vf, dT);
                        conductivity = k_cond + mu_t * cp_over_prt;
                    }
                    // Each cell uses the largest diffusivity of its six faces, including across rank boundaries.
                    if (box && ((idx[d] == box->lo[d] && box->wall[2 * d]) || (idx[d] == box->hi[d] && box->wall[2 * d + 1]))) return;   // (its flux and bound are the caller's)
                    if (box && box->keep) {
                        const int right_cell = m.cell(i, j, k);
                        if (!box->keep[right_cell] && !box->keep[right_cell - (d == 0 ? 1 : (d == 1 ? nx : nx * ny))]) return;
                    }
                    if (!lo) local = std::max(local, speed(left, mu_ + mu_t, conductivity));
                    if (!hi) local = std::max(local, speed(right, mu_ + mu_t, conductivity));
                }
            };
            // faces with a cell on both sides and no boundary rule: four at a time (detail::viscous_faces3d_simd, the arithmetic of
            // `face` for such a face); the others (ends of an x row, the first and last y / z row, leftovers) go through `face`
            int v0 = first, vn = 0;
#ifdef FV_SIMD
            if (simd3) {
                const int t_row = d == 1 ? j : (d == 2 ? k : -1);
                if (d == 0) {
                    v0 = std::max(first, 1);
                    vn = (((box ? ni : nx) - v0) / 4) * 4;   // (the last face of a row of the mesh has a ghost entry)
                } else if (t_row > 0 && t_row < n_d) {
                    vn = ((ni - v0) / 4) * 4;
                }
                if (vn > 0) {
                    const long delta = d == 0 ? 1 : static_cast<long>(B - A);   // the two rows lie in the same arrays
                    const double* const left = A + (d == 0 ? v0 - 1 : v0);
                    // the four cross-derivative arrays of this axis, in the order above
                    static const int kGa[3][4] = {{0, 1, 2, 0}, {0, 1, 2, 1}, {0, 1, 2, 2}};
                    static const int kGb[3][4] = {{1, 1, 2, 2}, {0, 0, 2, 2}, {0, 1, 0, 1}};
                    const double* vp[3] = {left, left + Q, left + 2 * Q};
                    const double* gp[4];
                    for (int q = 0; q < 4; ++q) gp[q] = left + grad_at(kGa[d][q], kGb[d][q]) * Q;
                    const double* const right = eddy ? eddy + m.cell(v0, j, k) : nullptr;
                    detail::viscous_faces3d_simd(d, mu_, k_cond, h[d], area, vp, left + 3 * Q, gp, delta, vn, out + v0, right ? right - (d == 0 ? 1 : (d == 1 ? nx : nx * ny)) : nullptr, right, k_turb);
                }
            }
#endif
            for (int i = first; i < v0; ++i) face(i);
            if (omitted && les_) {
                // A discarded Cartesian face must not contribute a ghost-state CFL bound.
                int next = 0;
                for (int end : *omitted) {
                    for (int i = next; i < end; ++i) face(i);
                    next = end + 1;
                }
                for (int i = next; i < ni; ++i) face(i);
            } else {
                for (int i = v0 + vn; i < ni; ++i) face(i);
            }
        }
        if (omitted)
            for (const int i : *omitted) out[i] = State{};
    };

    if (!accumulate) Rv.assign(n, State{});
    const double inv_vol = 1.0 / m.cell_volume();
    // The balance of a cell from the fluxes on its six faces (left / right in x, bottom / top in y, back / front in z)
    const auto balance = [&](const State& fl, const State& fr, const State& fb, const State& ft, const State& ff, const State& fk,
                             State& r) {
        if (accumulate)
            for (int q = 0; q < kNVar; ++q) r[q] += (((0.0 + (fr[q] - fl[q])) + (ft[q] - fb[q])) + (fk[q] - ff[q])) * inv_vol;
        else
            for (int q = 0; q < kNVar; ++q) r[q] = (((0.0 + (fr[q] - fl[q])) + (ft[q] - fb[q])) + (fk[q] - ff[q])) * inv_vol;
    };
    // the row outside the first / last cell row or plane: the opposite one of a periodic axis, else the row inside
    const auto wrap = [&periodic](int c, int nc, int axis) { return c < 0 ? (periodic[axis] ? nc - 1 : 0) : (c >= nc ? (periodic[axis] ? 0 : nc - 1) : c); };

    if (fused3d_ || box) {
        // The sweep: a thread takes a block of planes and goes through it in tiles of a few rows, plane by plane. It keeps the cell
        // quantities of two planes of the tile (the plane it works on and the next one, with the rows next to the tile) and the z
        // fluxes below and above the plane; the x and y fluxes live in rows, and a cell is balanced at once. What lies on the seam of two
        // tiles or blocks is computed on both sides (the same bits). No array of the whole mesh is stored.
        constexpr int kRows = 16;   // two planes of a tile stay in a core's own cache up to some hundred cells along x
        const auto sweep = [&](int j0, int j1, int k0, int k1, double& local) {
            thread_local std::vector<double> store;
            thread_local std::vector<State> zlow, zhigh, fx, below, above;
            double seam = 0.0;
            const int rows = j1 - j0;
            const size_t slot = static_cast<size_t>(rows + 2) * nx, Q = whole ? static_cast<size_t>(n) : 2 * slot;
            if (!whole) store.resize(static_cast<size_t>(nq) * Q);
            zlow.resize(static_cast<size_t>(rows) * nx);
            zhigh.resize(zlow.size());
            fx.resize(static_cast<size_t>(nx) + 1);
            below.resize(static_cast<size_t>(nx));
            above.resize(static_cast<size_t>(nx));
            // plane k (wrapped) in slot s: the rows of the tile and, for the plane of x and y faces (`own`), the row on each side
            const auto load = [&](int k, int s, bool own) {
                if (whole) return;
                for (int r = own ? 0 : 1; r < rows + (own ? 2 : 1); ++r)
                    fill_row(wrap(j0 + r - 1, ny, 1), wrap(k, nz, 2), &store[s * slot + static_cast<size_t>(r) * nx], Q, own && (!box || (r > 0 && r <= rows)) ? local : seam, r > 0 && r <= rows && own);
            };
            // the quantities of row j0 + r - 1 of plane k
            const auto row_of = [&](int k, int s, int r) -> const double* {
                return whole ? &scratch_[m.cell(0, wrap(j0 + r - 1, ny, 1), wrap(k, nz, 2))] : &store[s * slot + static_cast<size_t>(r) * nx];
            };
            int s = 0;   // the slot of plane k; the other one holds plane k + 1
            load(k0 - 1, 1, false);
            load(k0, 0, true);
            for (int r = 1; r <= rows; ++r)
                face_row(2, j0 + r - 1, k0, row_of(k0 - 1, 1, r), row_of(k0, 0, r), Q, &zlow[static_cast<size_t>(r - 1) * nx], local);
            const int wide = cb - ca;
            const auto wall_z = [&](int side, std::vector<State>& f) {
                for (int r = 0; box && box->wall[side] && r < rows; ++r) std::copy_n(box->wall[side] + r * wide, wide, &f[static_cast<size_t>(r) * nx + ca]);
            };
            const auto wall_y = [&](int side, int k, std::vector<State>& f) {
                if (box && box->wall[side]) std::copy_n(box->wall[side] + (k - k0) * wide, wide, &f[static_cast<size_t>(ca)]);
            };
            wall_z(4, zlow);
            for (int k = k0; k < k1; ++k) {
                load(k + 1, 1 - s, k + 1 < k1);
                for (int r = 1; r <= rows; ++r)
                    face_row(2, j0 + r - 1, k + 1, row_of(k, s, r), row_of(k + 1, 1 - s, r), Q, &zhigh[static_cast<size_t>(r - 1) * nx], local);
                if (k + 1 == k1) wall_z(5, zhigh);
                face_row(1, j0, k, row_of(k, s, 0), row_of(k, s, 1), Q, below.data(), local);
                wall_y(2, k, below);
                for (int r = 1; r <= rows; ++r) {
                    const int j = j0 + r - 1;
                    const double* row = row_of(k, s, r);
                    face_row(0, j, k, row, row, Q, fx.data(), local);
                    face_row(1, j + 1, k, row, row_of(k, s, r + 1), Q, above.data(), local);
                    if (box && box->wall[0]) fx[static_cast<size_t>(ca)] = box->wall[0][(k - k0) * rows + r - 1];
                    if (box && box->wall[1]) fx[static_cast<size_t>(cb)] = box->wall[1][(k - k0) * rows + r - 1];
                    if (r == rows) wall_y(3, k, above);
                    const State *zl = &zlow[static_cast<size_t>(r - 1) * nx], *zh = &zhigh[static_cast<size_t>(r - 1) * nx];
                    State* res = &Rv[m.cell(0, j, k)];
                    for (int i = ca; i < cb; ++i) balance(fx[i], fx[static_cast<size_t>(i) + 1], below[i], above[i], zl[i], zh[i], res[i]);
                    below.swap(above);
                }
                zlow.swap(zhigh);
                s = 1 - s;
            }
        };
        if (box) {
            sweep(box->lo[1], box->hi[1], box->lo[2], box->hi[2], s_max);
            return s_max;
        }
#pragma omp parallel if (n >= kOmpMinWork)
        {
            double local = 0.0;
            int threads = 1;
#ifdef _OPENMP
            threads = omp_get_num_threads();
#endif
            // a block of planes per thread; with fewer planes than threads, tiles over all planes, as many for every thread
            const int blocks = nz >= threads ? threads : 1;
            int tiles = (ny + kRows - 1) / kRows;
            if (blocks == 1) tiles = std::min(ny, (tiles + threads - 1) / threads * threads);
            const int items = blocks * tiles;
#pragma omp for schedule(static) nowait
            for (int item = 0; item < items; ++item) {
                const int block = item / tiles, tile = item % tiles;
                const int k0 = static_cast<int>(static_cast<long long>(nz) * block / blocks), k1 = static_cast<int>(static_cast<long long>(nz) * (block + 1) / blocks);
                const int j0 = static_cast<int>(static_cast<long long>(ny) * tile / tiles), j1 = static_cast<int>(static_cast<long long>(ny) * (tile + 1) / tiles);
                sweep(j0, j1, k0, k1, local);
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
#pragma omp parallel if (n >= kOmpMinWork)
        {
            double local = 0.0;
#pragma omp for schedule(static) nowait
            for (int kj = 0; kj < nj * nk; ++kj) {
                const int j = kj % nj, k = kj / nj;
                const size_t row = d == 0 ? (static_cast<size_t>(k) * ny + j) * (nx + 1)
                                          : (d == 1 ? (static_cast<size_t>(k) * (ny + 1) + j) * nx : (static_cast<size_t>(k) * ny + j) * nx);
                const auto cells = [&](int jj, int kk) { return &scratch_[m.cell(0, wrap(jj, ny, 1), wrap(kk, nz, 2))]; };
                face_row(d, j, k, cells(j - (d == 1), k - (d == 2)), cells(j, k), static_cast<size_t>(n), &F[row], local);
            }
#pragma omp critical(fv_viscous_speed)
            s_max = std::max(s_max, local);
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
    return s_max;
}

double NavierStokes::viscous_residual_box(const Field& U, const Mesh& m, const SweepBox& box, Field& R) const {
    if (dmm_ && !(box.model && box.similar)) throw std::logic_error("NavierStokes::viscous_residual_box: the dynamic model needs its terms");
    static const PaddedFrame no_frame;
    static const PaddedFrame3 no_ghosts;
    return m.is3d() ? viscous_residual_3d(U, m, no_ghosts, R, nullptr, 0.0, true, nullptr, &box) : viscous_residual_rows(U, no_frame, m, R, nullptr, true, &box);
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
    group_sides();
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

ImmersedBoundary::ImmersedBoundary(const Mesh& mesh, std::shared_ptr<const Surface> surface, double rho_ref, double p_ref)
    : nx_(mesh.nx), ny_(mesh.ny), nz_(mesh.nz), rho_ref_(rho_ref), p_ref_(p_ref),
      mask_(static_cast<size_t>(mesh.num_cells()), 0) {
    if (!mesh.is3d()) throw std::invalid_argument("a body given by its surface needs a 3-D mesh (nz > 1)");
    shape_ = Shape::Surface;
    surface_ = std::move(surface);
    const int n = mesh.num_cells();
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) mask_[static_cast<size_t>(c)] = solid_at(mesh.xc(c % nx_), mesh.yc((c / nx_) % ny_), mesh.zc(c / (nx_ * ny_)));
}

bool ImmersedBoundary::solid_at(double x, double y, double z) const {
    switch (shape_) {
    case Shape::Surface: {
        if (!moving_) return surface_->contains(x, y, z);
        const std::array<double, 3> r = to_reference(x, y, z);
        return surface_->contains(r[0], r[1], r[2]);
    }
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
        throw std::logic_error("ImmersedBoundary::rebuild_with_mask: a dense ghost table of the same mesh");
    mask_ = mask;
    build_ghosts(m, slip_, curvature_, nullptr);
}

Polygon2D ImmersedBoundary::boundary_polygon(double h) const {
    if (shape_ == Shape::Circle) return circle_polygon(cx_, cy_, r_, circle_sides(r_, h));
    if (shape_ == Shape::Polygon) return poly_;
    throw std::logic_error("ImmersedBoundary::boundary_polygon: a 2-D body built from its geometry (circle or polygon)");
}

void ImmersedBoundary::apply_forcing(Field& U, const EOS& eos) const {
    if (!ghost_on_) throw std::logic_error("ImmersedBoundary::apply_forcing: enable_ghost_cells first");
    fill_solid(U, eos, false);
}

void ImmersedBoundary::apply_solid_reset(Field& U, const EOS& eos) const {
    // ghost states from the fluid, the deeper solid cells at rest at the reference state
    if (!ghost_on_) throw std::logic_error("ImmersedBoundary::apply_solid_reset: enable_ghost_cells first");
    fill_solid(U, eos, true);
}

// ---------------------------------------------------------------------------
// Ghost-cell (sharp-interface) wall
// ---------------------------------------------------------------------------

void ImmersedBoundary::group_sides() {
    const auto& pts = poly_.pts;
    const size_t n = pts.size();
    poly_boxes_.assign((n + kPolyGroup - 1) / kPolyGroup, {1e300, -1e300, 1e300, -1e300});
    for (size_t k = 0; k < n; ++k)
        for (const auto& q : {pts[k], pts[(k + 1) % n]}) {
            std::array<double, 4>& b = poly_boxes_[k / kPolyGroup];
            b = {std::min(b[0], q[0]), std::max(b[1], q[0]), std::min(b[2], q[1]), std::max(b[3], q[1])};
        }
}

size_t ImmersedBoundary::closest_side(double x, double y, double& wx, double& wy, double& d2) const {
    const auto& pts = poly_.pts;
    const size_t n = pts.size();
    double best = 1e300, limit = 1e300;   // of the distance squared
    size_t side = 0;
    const auto gap = [&](double x0, double x1, double y0, double y1) {
        const double gx = std::max(std::max(x0 - x, x - x1), 0.0), gy = std::max(std::max(y0 - y, y - y1), 0.0);
        return gx * gx + gy * gy;
    };
    const auto point = [&](size_t k, double& px, double& py) {
        const auto &a = pts[k], &b = pts[(k + 1) % n];
        const double ex = b[0] - a[0], ey = b[1] - a[1], l2 = ex * ex + ey * ey;
        double t = l2 > 0.0 ? ((x - a[0]) * ex + (y - a[1]) * ey) / l2 : 0.0;
        t = std::min(1.0, std::max(0.0, t));
        px = a[0] + t * ex;
        py = a[1] + t * ey;
        return (x - px) * (x - px) + (y - py) * (y - py);
    };
    // the closest side of the nearest group bounds the distance; then every side that can be as close, in order: the first of equal ones wins
    size_t g0 = 0;
    double g_least = 1e300, size = std::abs(x) + std::abs(y);
    for (size_t g = 0; g < poly_boxes_.size(); ++g) {
        const std::array<double, 4>& b = poly_boxes_[g];
        const double e = gap(b[0], b[1], b[2], b[3]);
        if (e < g_least) {
            g_least = e;
            g0 = g;
        }
        size = std::max(size, std::max(std::max(std::abs(b[0]), std::abs(b[1])), std::max(std::abs(b[2]), std::abs(b[3]))));
    }
    double px, py;
    for (size_t k = g0 * kPolyGroup; k < std::min(n, (g0 + 1) * kPolyGroup); ++k) limit = std::min(limit, point(k, px, py));
    const double far = std::sqrt(limit) + 64.0 * std::numeric_limits<double>::epsilon() * size;
    limit = far * far * (1.0 + 1e-9);   // (margins above the rounding of the distances)
    for (size_t g = 0; g < poly_boxes_.size(); ++g) {
        const std::array<double, 4>& c = poly_boxes_[g];
        if (gap(c[0], c[1], c[2], c[3]) > limit) continue;
        for (size_t k = g * kPolyGroup; k < std::min(n, (g + 1) * kPolyGroup); ++k) {
            const auto &a = pts[k], &b = pts[(k + 1) % n];
            if (gap(std::min(a[0], b[0]), std::max(a[0], b[0]), std::min(a[1], b[1]), std::max(a[1], b[1])) > std::min(limit, best * (1.0 + 1e-9))) continue;   // cannot win
            const double e = point(k, px, py);
            if (e < best) {
                best = e;
                wx = px;
                wy = py;
                side = k;
            }
        }
    }
    d2 = best;
    return side;
}

void ImmersedBoundary::closest_wall_point(double x, double y, double& wx, double& wy) const {
    double nx, ny;
    if (shape_ == Shape::Polygon) closest_side(x, y, wx, wy, nx);
    else closest_wall_point(x, y, wx, wy, nx, ny);
}

void ImmersedBoundary::closest_wall_point(double x, double y, double& wx, double& wy, double& nx, double& ny) const {
    if (shape_ == Shape::Circle) {
        const double dx = x - cx_, dy = y - cy_, d = std::sqrt(dx * dx + dy * dy);
        nx = d > 0.0 ? dx / d : 1.0;
        ny = d > 0.0 ? dy / d : 0.0;
        wx = cx_ + r_ * nx;
        wy = cy_ + r_ * ny;
        return;
    }
    if (shape_ != Shape::Polygon) throw std::logic_error("ImmersedBoundary: no 2-D geometry for the ghost table");
    const auto& pts = poly_.pts;
    const size_t n = pts.size();
    double best;
    const size_t seg = closest_side(x, y, wx, wy, best);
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
    if (shape_ == Shape::Surface) {
        std::array<double, 3> w, n;
        if (moving_) {
            surface_->closest(to_reference(x, y, z), w, n);
            w = rot_.turn({w[0] - pivot_x_, w[1] - pivot_y_, w[2] - ref_cz_});
            w = {pivot_x_ + built_.x + w[0], pivot_y_ + built_.y + w[1], ref_cz_ + built_.z + w[2]};
            n = rot_.turn(n);
        } else {
            surface_->closest({x, y, z}, w, n);
        }
        wx = w[0];
        wy = w[1];
        wz = w[2];
        nx = n[0];
        ny = n[1];
        nz = n[2];
        return;
    }
    closest_wall_point(x, y, wx, wy, nx, ny);   // cylinder / section extruded along z
    wz = z;
    nz = 0.0;
}

template <class In> State ImmersedBoundary::Probe::at(const In& in, const EOS& eos) const {
    State r{};
    for (int k = 0; k < 8; ++k) {
        if (w[k] == 0.0) continue;
        const State W = eos.cons_to_prim(in(k));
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
    if (pose_.omega_x != 0.0 || pose_.omega_y != 0.0) {   // a sphere or a surface turning about x or y: the rigid rotation about its centre or pivot
        const double pz = ref_cz_ + built_.z, rx = x - px, ry = y - py, rz = z - pz;
        bu += pose_.omega_y * rz;
        bv -= pose_.omega_x * rz;
        bw += pose_.omega_x * ry - pose_.omega_y * rx;
    }
}

void ImmersedBoundary::refresh_wall_velocity() {
    for (Ghost& g : ghost_) body_velocity(g.wx, g.wy, g.wz, g.wu, g.wv, g.ww);
}

void ImmersedBoundary::enable_motion(double px, double py, double pz) {
    if (sparse_) throw std::logic_error("ImmersedBoundary::enable_motion: needs the dense ghost table");
    if (shape_ == Shape::None) throw std::invalid_argument("a moving body is built from its geometry");
    if (curvature_) throw std::invalid_argument("the curved-wall ghost values are not available for a moving body");
    moving_ = true;
    ref_cx_ = cx_;
    ref_cy_ = cy_;
    ref_cz_ = shape_ == Shape::Surface ? pz : cz_;
    ref_poly_ = poly_;
    pivot_x_ = px;
    pivot_y_ = py;
    pose_ = BodyPose{};
    built_ = BodyPose{};
    reach_ = 0.0;
    for (const auto& q : ref_poly_.pts) reach_ = std::max(reach_, std::hypot(q[0] - px, q[1] - py));
    rot_ = RotationMatrix();
    if (shape_ == Shape::Surface)
        for (const auto& v : surface_->mesh().v) reach_ = std::max(reach_, std::hypot(v[0] - px, v[1] - py, v[2] - pz));
}

std::array<double, 3> ImmersedBoundary::to_reference(double x, double y, double z) const {
    const std::array<double, 3> r = rot_.back({x - (pivot_x_ + built_.x), y - (pivot_y_ + built_.y), z - (ref_cz_ + built_.z)});
    return {pivot_x_ + r[0], pivot_y_ + r[1], ref_cz_ + r[2]};
}

TriMesh ImmersedBoundary::surface_mesh(const BodyPose& pose) const {
    if (shape_ != Shape::Surface || !moving_) throw std::logic_error("ImmersedBoundary::surface_mesh: a moving body given by its surface");
    const RotationMatrix rot(pose.q);
    TriMesh b = surface_->mesh();
    for (std::array<double, 3>& v : b.v) {
        const std::array<double, 3> r = rot.turn({v[0] - pivot_x_, v[1] - pivot_y_, v[2] - ref_cz_});
        v = {pivot_x_ + pose.x + r[0], pivot_y_ + pose.y + r[1], ref_cz_ + pose.z + r[2]};
    }
    return b;
}

double ImmersedBoundary::surface_travel(const BodyPose& from, const BodyPose& to, double hx, double hy, double hz) const {
    const TriMesh a = surface_mesh(from), b = surface_mesh(to);
    double t = 0.0;
    for (size_t k = 0; k < a.v.size(); ++k)
        t = std::max({t, std::abs(b.v[k][0] - a.v[k][0]) / hx, std::abs(b.v[k][1] - a.v[k][1]) / hy, std::abs(b.v[k][2] - a.v[k][2]) / hz});
    return t;
}

ImmersedBoundary::BodyPose ImmersedBoundary::between(const BodyPose& from, const BodyPose& to, double s) {
    if (s == 1.0) return to;
    BodyPose p = from;
    p.x += s * (to.x - from.x);
    p.y += s * (to.y - from.y);
    p.z += s * (to.z - from.z);
    std::array<double, 3> v = rotation_vector(compose(to.q, inverse(from.q)));
    for (double& a : v) a *= s;
    p.q = compose(rotation_by(v), from.q);
    return p;
}

double ImmersedBoundary::spin_speed(const BodyPose& pose) const {
    if (shape_ != Shape::Surface) return std::abs(pose.omega) * reach_;
    const std::array<double, 3> w = RotationMatrix(pose.q).back({pose.omega_x, pose.omega_y, pose.omega});   // (seen by the reference body)
    if (w[0] == 0.0 && w[1] == 0.0 && w[2] == 0.0) return 0.0;
    double s = 0.0;
    for (const auto& v : surface_->mesh().v) {
        const double rx = v[0] - pivot_x_, ry = v[1] - pivot_y_, rz = v[2] - ref_cz_;
        s = std::max(s, std::hypot(w[1] * rz - w[2] * ry, w[2] * rx - w[0] * rz, w[0] * ry - w[1] * rx));
    }
    return s;
}

void ImmersedBoundary::surface_curvature(const std::array<double, 3>& w, const std::array<double, 3>& n, double s, double (&K)[6]) const {
    if (!moving_) {
        surface_->curvature(w, n, s, K);
        return;
    }
    double R[6];
    surface_->curvature(to_reference(w[0], w[1], w[2]), rot_.back(n), s, R);
    // K = rot R rot^T
    const double S[3][3] = {{R[0], R[1], R[2]}, {R[1], R[3], R[4]}, {R[2], R[4], R[5]}};
    const int ia[6] = {0, 0, 0, 1, 1, 2}, ib[6] = {0, 1, 2, 1, 2, 2};
    for (int q = 0; q < 6; ++q) {
        K[q] = 0.0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) K[q] += rot_.m[ia[q]][a] * S[a][b] * rot_.m[ib[q]][b];
    }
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
        group_sides();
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
    } else if (shape_ == Shape::Surface) {
        rot_ = RotationMatrix(pose.q);
        const TriMesh b = surface_mesh(pose);
        std::array<double, 3> lo = b.v.front(), hi = lo;
        for (const auto& v : b.v)
            for (size_t d = 0; d < 3; ++d) {
                lo[d] = std::min(lo[d], v[d]);
                hi[d] = std::max(hi[d], v[d]);
            }
        if (!(lo[0] > m.x0 && lo[1] > m.y0 && lo[2] > m.z0 && hi[0] < m.x0 + m.Lx && hi[1] < m.y0 + m.Ly && hi[2] < m.z0 + m.Lz))
            throw std::runtime_error("the moving body's surface has reached a side of the domain");
        if (!mask) return;
        const int n = m.num_cells();
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = 0; c < n; ++c) {
            const double x = m.xc(c % nx_), y = m.yc((c / nx_) % ny_), z = m.zc(c / (nx_ * ny_));
            mask_[static_cast<size_t>(c)] = x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2] && solid_at(x, y, z);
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
    if (mask && mask_.size() != static_cast<size_t>(m.num_cells())) throw std::logic_error("ImmersedBoundary::set_pose: the body's mask is not one of this mesh");
    mesh_ = m;
    pose_ = pose;
    built_ = pose;
    place_geometry(m, pose, mask);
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

void ImmersedBoundary::enable_ghost_cells(const Mesh& m, bool slip, bool curvature) {
    sparse_ = false;
    sbox_on_ = false;
    build_ghosts(m, slip, curvature, nullptr);
}

void ImmersedBoundary::enable_ghost_cells_sparse(const Mesh& fine, bool slip, bool curvature, const std::vector<int>& candidates) {
    if (shape_ == Shape::None) throw std::invalid_argument("ImmersedBoundary: a sparse ghost table needs the body's geometry");
    if (static_cast<long long>(fine.nx) * fine.ny * fine.nz > 2147483647LL)
        throw std::invalid_argument("the immersed body: the finest level of the adaptive mesh has more than 2^31 cells");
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
    if (shape_ == Shape::None || fine.is3d()) throw std::invalid_argument("ImmersedBoundary: a sparse ghost table with a solidity box needs a 2-D body's geometry");
    if (static_cast<long long>(fine.nx) * fine.ny > 2147483647LL)
        throw std::invalid_argument("the immersed body: the finest level of the adaptive mesh has more than 2^31 cells");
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
        throw std::invalid_argument("the immersed body: the finest level of the adaptive mesh has more than 2^31 cells");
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
    if (shape_ == Shape::None || ((shape_ == Shape::Ball || shape_ == Shape::Surface) && !m.is3d()))
        throw std::invalid_argument("the immersed body: cylinder, airfoil (2-D, or extruded in 3-D), sphere or surface bodies only");
    const bool d3 = m.is3d(), ball = shape_ == Shape::Ball || shape_ == Shape::Surface;   // ball: a wall that also turns along z
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    const double h = ball ? std::max({m.dx, m.dy, m.dz}) : std::max(m.dx, m.dy);   // an extruded body: the in-plane cell size (dz can be huge)
    slip_ = slip;
    curvature_ = curvature;
    ghost_.clear();
    static std::atomic<unsigned long long> tables{0};
    ghost_table_ = ++tables;
    fallback_ = 0;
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
    // a sphere or a surface: the image point lies between layers (trilinear over eight cells); the other bodies are the same in every layer,
    // so the image point is that of the 2-D run, taken in the ghost cell's own layer (the same bits per layer)
    const auto probe_out3 = [&](double wx, double wy, double wz, double nxw, double nyw, double nzw, double d0, double& d, Probe& pr) {
        for (d = std::max(d0, 1.5 * h); d <= 4.0 * h + 1e-12; d += 0.5 * h)
            if (make_probe3(m, wx + d * nxw, wy + d * nyw, wz + d * nzw, pr)) return true;
        return false;
    };
    const int dkmax = d3 ? 2 : 0;
    // one cell (i, j, k): a ghost cell if it is solid with a fluid cell within two cells; the dense path visits every cell, the
    // sparse one the candidates (in cell order: the same table where they include every ghost cell). What a cell gives does not depend on the others.
    constexpr int kRun = 32;   // candidates a thread takes at a time
    // Consecutive candidates share most of their five by five by five neighbourhood. Keep solid
    // cell numbers for one run only. A collision simply repeats the surface test.
    using SolidCells = std::array<int, kRun * 5 * 5>;
    const auto visit = [&](int i, int j, int k, std::vector<Ghost>& ghosts, int& fallback, SolidCells* known) {
                const int c = m.cell(i, j, k);
                if (!is_solid(m, i, j, k)) return;
                bool near = false;   // a fluid cell within two cells (MUSCL stencils, viscous gradients) reads this one
                for (int dk = -dkmax; dk <= dkmax && !near; ++dk)
                    for (int dj = -2; dj <= 2 && !near; ++dj)
                        for (int di = -2; di <= 2 && !near; ++di) {
                            const int ii = i + di, jj = j + dj, kk = k + dk;
                            if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz) continue;
                            if (known) {
                                int& cell = (*known)[static_cast<size_t>((kk % 5 * 5 + jj % 5) * kRun + ii % kRun)];
                                const int key = m.cell(ii, jj, kk);
                                if (cell == key) continue;
                                if (is_solid(m, ii, jj, kk)) cell = key;
                                else near = true;
                            } else if (!is_solid(m, ii, jj, kk)) near = true;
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
                    ++fallback;
                } else {
                    g.ratio = dg / di;
                    g.span = dg + di;
                    if (curvature_ && slip_) g.kappa = wall_curvature(wx, wy, g.nx, g.ny, 1.5 * h);
                }
                ghosts.push_back(g);
                if (!sparse_) ghost_mask_[c] = 1;
    };
    if (candidates && !sparse_) throw std::logic_error("ImmersedBoundary: a list of candidates belongs to the sparse table");
    if (candidates) {
        const bool cache = shape_ == Shape::Surface && !sbox_on_;
        const int n = static_cast<int>(candidates->size()), runs = (n + kRun - 1) / kRun;
        std::vector<std::vector<Ghost>> made(static_cast<size_t>(runs));
        std::vector<int> fallback(static_cast<size_t>(runs), 0);
#pragma omp parallel for schedule(dynamic) if (n >= kOmpMinHeavyWork)
        for (int r = 0; r < runs; ++r) {
            SolidCells known;
            if (cache) known.fill(-1);
            for (int q = r * kRun; q < std::min(n, (r + 1) * kRun); ++q) {
                const int c = (*candidates)[static_cast<size_t>(q)];
                visit(c % nx, (c / nx) % ny, c / (nx * ny), made[static_cast<size_t>(r)], fallback[static_cast<size_t>(r)], cache ? &known : nullptr);
            }
        }
        for (int r = 0; r < runs; ++r) {
            ghost_.insert(ghost_.end(), made[static_cast<size_t>(r)].begin(), made[static_cast<size_t>(r)].end());
            fallback_ += fallback[static_cast<size_t>(r)];
        }
    } else {
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) visit(i, j, k, ghost_, fallback_, nullptr);
    }
    ghost_on_ = true;
}

void ImmersedBoundary::fill_solid(Field& U, const EOS& eos, bool reset) const {
    fill_ghost_cells([](int c) { return c; }, [&U](int c) -> const State& { return U[c]; }, U, eos);
    // deeper solid cells: at rest, or (reset) at the reference state
    const State deep = eos.prim_to_cons({rho_ref_, 0.0, 0.0, p_ref_, 0.0});
    const int n = static_cast<int>(mask_.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) {
        if (!mask_[c] || ghost_mask_[c]) continue;
        if (moving_) {   // the deep cells ride with the body
            double bu, bv, bw;
            body_velocity(mesh_.xc(c % nx_), mesh_.yc((c / nx_) % ny_), nz_ > 1 ? mesh_.zc(c / (nx_ * ny_)) : 0.0, bu, bv, bw);
            if (reset) {
                U[static_cast<size_t>(c)] = eos.prim_to_cons({rho_ref_, bu, bv, p_ref_, bw});
            } else {
                State W = eos.cons_to_prim(U[static_cast<size_t>(c)]);
                W[1] = bu;
                W[2] = bv;
                W[4] = bw;
                U[static_cast<size_t>(c)] = eos.prim_to_cons(W);
            }
            continue;
        }
        if (reset) {
            U[static_cast<size_t>(c)] = deep;
            continue;
        }
        State W = eos.cons_to_prim(U[static_cast<size_t>(c)]);
        W[1] = W[2] = W[4] = 0.0;
        U[static_cast<size_t>(c)] = eos.prim_to_cons(W);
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
    fill_ghosts([&](size_t k) { return local(ghost_[k].cell); }, [&](size_t k, int s) -> const State& { return in(ghost_[k].image.cell[s]); }, U, eos);
}

std::vector<int> ImmersedBoundary::ghost_slots(const CellIndex& local) const {
    std::vector<int> v;
    v.reserve(9 * ghost_.size());
    for (const Ghost& g : ghost_) {
        v.push_back(local(g.cell));
        for (int s = 0; s < 8; ++s) v.push_back(g.image.w[s] == 0.0 ? -1 : local(g.image.cell[s]));
    }
    return v;
}

std::vector<double> ImmersedBoundary::ghost_numbers() const {
    const size_t n = ghost_.size();
    std::vector<double> v(14 * n);
    for (size_t k = 0; k < n; ++k) {
        const Ghost& g = ghost_[k];
        for (size_t s = 0; s < 8; ++s) v[s * n + k] = g.image.w[s];
        const double rest[6] = {g.nx, g.ny, g.nz, g.ratio, g.kappa, g.span};
        for (size_t s = 0; s < 6; ++s) v[(8 + s) * n + k] = rest[s];
    }
    return v;
}

void ImmersedBoundary::fill_ghost_cells(const std::vector<int>& slots, const Field& in, const State& missing, const std::vector<char>* only, Field& U, const EOS& eos) const {
    if (slots.size() != 9 * ghost_.size()) throw std::logic_error("ImmersedBoundary::fill_ghost_cells: not the cells of this ghost table");
    fill_ghosts(
        [&](size_t k) {
            const int c = slots[9 * k];
            return c >= 0 && only && !(*only)[static_cast<size_t>(c)] ? -1 : c;
        },
        [&](size_t k, int s) -> const State& {
            const int c = slots[9 * k + 1 + static_cast<size_t>(s)];
            return c < 0 ? missing : in[static_cast<size_t>(c)];
        },
        U, eos);
}

template <class Local, class In> void ImmersedBoundary::fill_ghosts(const Local& local, const In& in, Field& U, const EOS& eos) const {
    // every ghost state is computed from fluid cells only, then written: the result does not depend on the order
    const int ng = static_cast<int>(ghost_.size());
    std::vector<State> val(static_cast<size_t>(ng));
    std::vector<int> dst(static_cast<size_t>(ng));
#pragma omp parallel for schedule(static) if (ng >= kOmpMinHeavyWork)
    for (int k = 0; k < ng; ++k) {
        const Ghost& g = ghost_[static_cast<size_t>(k)];
        dst[static_cast<size_t>(k)] = local(static_cast<size_t>(k));
        if (dst[static_cast<size_t>(k)] < 0) continue;
        State W = g.image.at([&](int s) -> const State& { return in(static_cast<size_t>(k), s); }, eos);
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
    return container_bytes(mask_) + container_bytes(ghost_) + container_bytes(ghost_mask_);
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
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

int ImmersedBoundary::ghost_reach() const {
    const auto cheb = [&](int a, int b) { return std::max(std::abs(a % nx_ - b % nx_), std::abs(a / nx_ - b / nx_)); };
    int r = 0;
    for (const auto& pr : ghost_reads()) r = std::max(r, cheb(pr.first, pr.second));
    return r + 1;
}

}   // namespace fv
