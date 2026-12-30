// The 2-D cut-cell wall on a window of a uniform mesh (see CutWall.hpp).
#include "fv/CutWall.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

#include "fv/Physics.hpp"
#include "fv/Schemes.hpp"
#include "fv/Switches.hpp"
#include "fv/ViscousBound.hpp"

namespace fv {

Mesh cut_window(const Mesh& m, const Polygon2D& body, int& i0, int& j0) {
    if (m.is3d()) throw std::invalid_argument("cut_window: 2-D meshes only");
    if (body.pts.empty()) throw std::invalid_argument("cut_window: no body");
    double bx0 = body.pts[0][0], bx1 = bx0, by0 = body.pts[0][1], by1 = by0;
    for (const auto& q : body.pts) {
        bx0 = std::min(bx0, q[0]);
        bx1 = std::max(bx1, q[0]);
        by0 = std::min(by0, q[1]);
        by1 = std::max(by1, q[1]);
    }
    // the body's box of cells (as build_cut_geometry finds it) and the margin, inside the mesh
    const int ci0 = static_cast<int>(std::floor((bx0 - m.x0) / m.dx)) - 1, ci1 = static_cast<int>(std::floor((bx1 - m.x0) / m.dx)) + 1;
    const int cj0 = static_cast<int>(std::floor((by0 - m.y0) / m.dy)) - 1, cj1 = static_cast<int>(std::floor((by1 - m.y0) / m.dy)) + 1;
    i0 = std::max(0, ci0 - kCutWindowMargin);
    j0 = std::max(0, cj0 - kCutWindowMargin);
    const int i1 = std::min(m.nx - 1, ci1 + kCutWindowMargin), j1 = std::min(m.ny - 1, cj1 + kCutWindowMargin);
    Mesh w = m;   // the mesh's origin, spacing and extent: positions are x0 + (i0 + i) dx, as on the whole mesh
    w.nx = i1 - i0 + 1;
    w.ny = j1 - j0 + 1;
    return w;
}

double cut_positive_scale(const EOS& fluid, const State& Q, const State* change, int n) {
    const double p_inf = fluid.type == EOS::Type::StiffenedGas ? fluid.p_inf : 0.0;
    // (gamma - 1) times this is p + p_inf; concave in the conserved state, so between two states it lies above the line joining them
    const auto energy = [p_inf](const State& U) { return U[3] - 0.5 * (U[1] * U[1] + U[2] * U[2] + U[4] * U[4]) / U[0] - p_inf; };
    if (!(Q[0] > 0.0)) return 0.0;
    const double e0 = energy(Q);
    if (!(e0 > 0.0)) return 0.0;
    double a = 1.0;   // the density
    for (int t = 0; t < n; ++t)
        if (Q[0] + change[t][0] < kCutPositiveMargin * Q[0]) a = std::min(a, (1.0 - kCutPositiveMargin) * Q[0] / -change[t][0]);
    double b = 1.0;   // the pressure, along the changes the density's factor leaves
    for (int t = 0; t < n; ++t) {
        State v;
        for (int q = 0; q < kNVar; ++q) v[q] = Q[q] + a * change[t][q];
        const double e = energy(v);
        if (e < kCutPositiveMargin * e0) b = std::min(b, (1.0 - kCutPositiveMargin) * e0 / (e0 - e));
    }
    return a * b;
}

Mesh cut_move_window(const Mesh& m, const Polygon2D& body, int& i0, int& j0) {
    int a0 = 0, b0 = 0;
    Mesh w = cut_window(m, body, a0, b0);
    // kCutMoveSlack cells more on every side (inside the mesh): the wall's geometry does not depend on its window, so the window is taken
    // again only when the body has moved on that far
    i0 = std::max(0, a0 - kCutMoveSlack);
    j0 = std::max(0, b0 - kCutMoveSlack);
    w.nx = std::min(m.nx - 1, a0 + w.nx - 1 + kCutMoveSlack) - i0 + 1;
    w.ny = std::min(m.ny - 1, b0 + w.ny - 1 + kCutMoveSlack) - j0 + 1;
    return w;
}


// The wall-constrained fit of the cut band (fixed constants, not parameters): the zero-normal-velocity row of a wall counts with weight
// 1 / d^2, d the distance from the centroid to the wall midpoint but at least kCutWallMinDistance cells (a wall through the centroid
// must not swamp the neighbours); a block whose fluid neighbours do not span the plane (relative determinant below kCutWellPosed)
// keeps the ghost-value stencil; the curvature balance is weighted as in the curved-wall ghost rule (0 from |u_n| = kCutCurvAlpha |u_t|).
// (The constants are in CutCell.hpp.)

// Inverse of the symmetric positive 4 x 4 matrix M (row major) by Gauss-Jordan with partial pivoting; false if it is singular.
static bool invert4(const double* M, double* out) {
    double A[4][8];
    for (int r = 0; r < 4; ++r)
        for (int col = 0; col < 8; ++col) A[r][col] = col < 4 ? M[r * 4 + col] : (col - 4 == r ? 1.0 : 0.0);
    double scale = 0.0;
    for (int r = 0; r < 4; ++r) scale = std::max(scale, std::abs(A[r][r]));
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r)
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        if (!(std::abs(A[piv][col]) > 1e-12 * scale)) return false;
        if (piv != col)
            for (int k = 0; k < 8; ++k) std::swap(A[piv][k], A[col][k]);
        const double d = A[col][col];
        for (int k = 0; k < 8; ++k) A[col][k] /= d;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            for (int k = 0; k < 8; ++k) A[r][k] -= f * A[col][k];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int col = 0; col < 4; ++col) out[r * 4 + col] = A[r][col + 4];
    return true;
}

// The quadratic velocity fit of a band cell (use_viscous) is well posed when every pivot of its system (unknowns scaled by the cell size)
// is at least this fraction of the largest one; otherwise the cell keeps the linear fit (a fixed constant, not a parameter).

// Inverse of the n x n matrix M (row major, n <= 6) by Gauss-Jordan with partial pivoting; false if a pivot is below `rel` times the
// largest one (singular or ill-posed).
static bool invert_n(int n, const double* M, double* out, double rel) {
    double A[6][12];
    for (int r = 0; r < n; ++r)
        for (int col = 0; col < 2 * n; ++col) A[r][col] = col < n ? M[r * n + col] : (col - n == r ? 1.0 : 0.0);
    double big = 0.0, small = std::numeric_limits<double>::infinity();
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r)
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        const double d = A[piv][col];
        big = std::max(big, std::abs(d));
        small = std::min(small, std::abs(d));
        if (!(std::abs(d) > 0.0)) return false;
        if (piv != col)
            for (int k = 0; k < 2 * n; ++k) std::swap(A[piv][k], A[col][k]);
        for (int k = 0; k < 2 * n; ++k) A[col][k] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            for (int k = 0; k < 2 * n; ++k) A[r][k] -= f * A[col][k];
        }
    }
    if (!(small > rel * big)) return false;
    for (int r = 0; r < n; ++r)
        for (int col = 0; col < n; ++col) out[r * n + col] = A[r][col + n];
    return true;
}

void CutWall2::fluxes(bool reconstructed, const Held& held, const FaceFlux& face_flux, const CellWrite& set_R, double& S) {
    const CutGeometry& g = *g_;
    const Mesh& m = m_;
    const Field& U = Ug_;
    const int nx = m.nx, ny = m.ny;
    const double dx = m.dx, dy = m.dy, area = m.cell_area();
    double fx = 0.0, fy = 0.0, mz = 0.0, power = 0.0;
    if (opt_.moving) conv_.assign(g.cut.size(), State{});
    // per cut cell: its wall pressure, its wall's volume rate and its speed bound (a rank's share: those of the cut cells it holds, the
    // others gathered), then the loads, the power and the speed bound summed in the cut cells' order
    const bool share = !active_.empty();
    std::vector<double> pws(g.cut.size(), 0.0), qws(g.cut.size(), 0.0), sms(g.cut.size(), 0.0);
    const int ncut = static_cast<int>(g.cut.size());
#pragma omp parallel for schedule(static) if (ncut >= kOmpMinHeavyWork)
    for (int ic = 0; ic < ncut; ++ic) {
        const size_t k = static_cast<size_t>(ic);
        const int c = g.cut[k], i = c % nx, j = c / nx;
        if (share && !held(c)) continue;
        const int xl = m.xface(i, j), xr = m.xface(i + 1, j), yb = m.yface(i, j), yt = m.yface(i, j + 1);
        const double bl = g.beta[xl] * dy, br = g.beta[xr] * dy, bb = g.beta[yb] * dx, bt = g.beta[yt] * dx;
        // the state at the wall: the cell's primitive state, with a reconstruction its limited slopes to the midpoint of the wall
        const State Wc = fluid_.cons_to_prim(U[c]);
        State Ww = Wc;
        const double xm = g.wall_mid[k][0], ym = g.wall_mid[k][1];
        if (reconstructed && grad_) {   // the band gradient, from the fluid centroid to the midpoint of the wall
            const int b = band_of_[c];
            State W = Wc;
            for (int q = 0; q < kNVar; ++q) W[q] = W_[b][q] + gx_[b][q] * (xm - band_[b].x) + gy_[b][q] * (ym - band_[b].y);
            if (W[0] > 0.0 && W[3] > 0.0) Ww = W;   // the cell's own state where the extrapolation would leave the physical states
            if (!fo_.empty() && fo_[static_cast<size_t>(b)]) Ww = Wc;   // positivity_fallback: a flagged cell's own state
        }
        // the wall: the reflective Riemann problem along its normal (out of the fluid); its normal momentum flux is the wall pressure,
        // no mass crosses the wall; a static wall does no work (a moving one: the pressure times the wall velocity on the wall vector)
        const double wx = g.wall_vec[k][0], wy = g.wall_vec[k][1], L = std::hypot(wx, wy);
        double pw = Ww[3];
        double uw = 0.0, vw = 0.0;   // a moving wall: its velocity at the wall midpoint
        if (opt_.round) {   // a circle: its rotation moves the wall along itself, only the translation moves it along its normal
            uw = body_.pose().u;
            vw = body_.pose().v;
        } else if (opt_.moving) {
            double ww;
            body_.rigid_velocity(xm, ym, 0.0, uw, vw, ww);
        }
        if (L > 0.0) {
            const double nxw = wx / L, nyw = wy / L;
            double un = Ww[1] * nxw + Ww[2] * nyw;
            const double ut = -Ww[1] * nyw + Ww[2] * nxw;
            if (opt_.moving) un -= uw * nxw + vw * nyw;   // the normal velocity relative to the wall
            const State in = fluid_.prim_to_cons({Ww[0], un, ut, Ww[3], 0.0}), mirror = fluid_.prim_to_cons({Ww[0], -un, ut, Ww[3], 0.0});
            double smax = 0.0;
            const double pstar = riemann_.face_flux(in, mirror, 0, smax)[1];
            sms[k] = std::max(sms[k], smax);
            // the wall pressure: the star pressure of the reflective problem where a shock reaches the wall, the reconstructed wall
            // pressure elsewhere (the star pressure's acoustic term rho c u_n turns the small normal velocity of a smooth flow at the wall
            // into entropy). The sensor and its threshold are the shock-face blend's: the largest relative pressure jump across the cell's
            // wetted faces and across the wall itself (|p* - p_w|, an impact before the faces see it); shock_blend = 0: always the star pressure
            double phi = 1.0;
            const double t = opt_.shock_blend;
            if (t > 0.0) {
                const double pc = Wc[3] + fluid_.p_inf;
                double s = std::abs(pstar - Ww[3]) / std::min(pstar + fluid_.p_inf, Ww[3] + fluid_.p_inf);
                const int nbs[4] = {i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1};
                const double bs[4] = {bl, br, bb, bt};
                for (int e = 0; e < 4; ++e) {
                    if (nbs[e] < 0 || !(bs[e] > 0.0)) continue;
                    const double pn = fluid_.cons_to_prim(U[nbs[e]])[3] + fluid_.p_inf;
                    s = std::max(s, std::abs(pn - pc) / std::min(pn, pc));
                }
                phi = s > t ? std::min((s - t) / t, 1.0) : 0.0;
            }
            pw = Ww[3] + phi * (pstar - Ww[3]);
        }
        // a moving wall, frozen for the step: through the wall's place the gas moves with the wall's normal velocity, so the wall also carries
        // the cell's own state at that velocity (transpiration): a uniform state moving with the body has a zero residual. The convected
        // part, that state times the volume rate qw, is given back to the cell when the wall moves on (the remap): mass is not lost, and the
        // energy changes by the pressure's work alone. The cell's OWN state, never a wall state: taking out a fraction of a cell's state
        // leaves its velocity and its pressure over density, while taking out gas of another velocity can use up all its internal energy
        State tr{};
        double qw = 0.0;
        if (opt_.moving && L > 0.0) {
            qw = wx * uw + wy * vw;
            for (int qq = 0; qq < kNVar; ++qq) tr[qq] = U[c][qq] * qw;
            conv_[k] = tr;
        }
        // the cell's balance: its wetted faces and the wall (MPI: the rank that owns it, which holds its faces' fluxes)
        if (held(c)) {
            const State &Fl = *face_flux(xl), &Fr = *face_flux(xr), &Fb = *face_flux(yb), &Ft = *face_flux(yt);
            State out, r;
            for (int q = 0; q < kNVar; ++q)
                out[q] = (Fr[q] * br - Fl[q] * bl) + (Ft[q] * bt - Fb[q] * bb);
            out[1] += pw * wx;
            out[2] += pw * wy;
            if (opt_.moving) {   // the transpiration, and the work of the wall's pressure on the fluid
                for (int qq = 0; qq < kNVar; ++qq) out[qq] += tr[qq];
                out[3] += pw * qw;
            }
            const double vol = g.alpha[c] * area;
            for (int q = 0; q < kNVar; ++q) r[q] = -out[q] / vol;
            set_R(c, r);
        }
        pws[k] = pw;
        qws[k] = qw;
        // the time step: a cut cell that is not redistributed has a smaller area (at least half a cell); a small one takes the step of
        // its neighbourhood (state redistribution). Beside a moving wall the speed relative to the wall counts too, the wall velocity being the
        // one the transpiration takes: with the speed of the grid's frame alone a wall running through slow gas had too long a step
        if (g_->root[c] == c && g.alpha[c] < 1.0) {
            double v = std::sqrt(Wc[1] * Wc[1] + Wc[2] * Wc[2]);
            if (opt_.moving) {
                const double ru = Wc[1] - uw, rv = Wc[2] - vw;
                v = std::max(v, std::sqrt(ru * ru + rv * rv));
            }
            const double a = v + fluid_.sound_speed(Wc[3], Wc[0]);
            sms[k] = std::max(sms[k], a / g.alpha[c]);
        }
    }
    if (share) {   // every cut cell's results from the rank that holds it
        const size_t w = opt_.moving ? 4 + kNVar : 4;
        std::vector<double> mine, all;
        for (size_t k = 0; k < g.cut.size(); ++k) {
            if (!held(g.cut[k])) continue;
            mine.insert(mine.end(), {static_cast<double>(k), pws[k], qws[k], sms[k]});
            if (opt_.moving) mine.insert(mine.end(), conv_[k].begin(), conv_[k].end());
        }
        gather_(mine, all);
        if (all.size() != w * g.cut.size()) throw std::logic_error("cut-cell wall: the ranks do not hold every cut cell once");
        for (size_t r = 0; r < all.size(); r += w) {
            const size_t k = static_cast<size_t>(all[r]);
            pws[k] = all[r + 1];
            qws[k] = all[r + 2];
            sms[k] = all[r + 3];
            if (opt_.moving)
                for (int q = 0; q < kNVar; ++q) conv_[k][q] = all[r + 4 + static_cast<size_t>(q)];
        }
    }
    for (size_t k = 0; k < g.cut.size(); ++k) {
        // the force of the fluid on the body (into the body along the wall vector) and its moment about the body's centre
        const double pw = pws[k], wx = g.wall_vec[k][0], wy = g.wall_vec[k][1], xm = g.wall_mid[k][0], ym = g.wall_mid[k][1];
        fx += pw * wx;
        fy += pw * wy;
        mz += (xm - opt_.cx) * pw * wy - (ym - opt_.cy) * pw * wx;
        if (opt_.moving) power -= pw * qws[k];
        S = std::max(S, sms[k]);
    }
    loads_ = {fx, fy, mz};
    power_ = power;
}

void CutWall2::band_setup() {
    const CutGeometry& g = *g_;
    const Mesh& m = m_;
    const int nx = m.nx, ny = m.ny;
    const auto pos = [&](int c, double& x, double& y) {
        const int k = g.cut_index(c);
        x = k >= 0 ? g.centroid[k][0] : m.xc(c % nx + g.i0);
        y = k >= 0 ? g.centroid[k][1] : m.yc(c / nx + g.j0);
    };
    band_of_.assign(static_cast<size_t>(m.num_cells()), -1);
    std::vector<int> cells;
    for (const int c : g.cut) {
        cells.push_back(c);
        const int i = c % nx, j = c / nx;
        const int nbs[4] = {i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1};
        for (const int n : nbs)
            if (n >= 0 && g.alpha[n] > 0.0) cells.push_back(n);
    }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    // the viscous pass copies the sweep's flux on the faces a band cell shares with an ordinary cell, from the cells' central
    // differences: they must not reach the domain sides (their ghost ring)
    for (const int c : cells) {
        const int i = c % nx, j = c / nx;
        if (opt_.viscous && (i < 2 || i > nx - 3 || j < 2 || j > ny - 3))
            throw std::invalid_argument("the cut-cell wall with use_viscous: the body must stay three cells away from the domain sides");
    }
    const int nb = static_cast<int>(cells.size());
    band_.assign(cells.size(), BandCell());
    const double h = std::min(m.dx, m.dy);
    // the curvature of the wall at each cut cell's wall midpoint: every band cell round it reads it
    const int ncut = static_cast<int>(g.cut.size());
    std::vector<double> curvature(g.cut.size(), 0.0);
#pragma omp parallel for schedule(static) if (ncut >= kOmpMinHeavyWork)
    for (int k = 0; k < ncut; ++k) {
        const size_t kc = static_cast<size_t>(k);
        if (!(std::hypot(g.wall_vec[kc][0], g.wall_vec[kc][1]) > 0.0)) continue;
        double wx, wy, bnx, bny;
        body_.closest_wall_point(g.wall_mid[kc][0], g.wall_mid[kc][1], wx, wy, bnx, bny);
        curvature[kc] = body_.wall_curvature(wx, wy, bnx, bny, 1.5 * h);
    }
    int fallback = 0, linear = 0;
    // each cell's fit reads the geometry only
#pragma omp parallel for schedule(static) reduction(+ : fallback, linear) if (nb >= kOmpMinHeavyWork)
    for (int at = 0; at < nb; ++at) {
        const int c = cells[static_cast<size_t>(at)];
        BandCell& b = band_[static_cast<size_t>(at)];
        b.cell = c;
        pos(c, b.x, b.y);
        const int i = c % nx, j = c / nx;
        // the neighbours of the 3 x 3 block (fluid only: the wall rows replace the ghost values), and their normal matrix
        const auto gather = [&](bool fluid_only, double& a, double& bb, double& cc) {
            b.n = 0;
            a = bb = cc = 0.0;
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    if (di == 0 && dj == 0) continue;
                    const int ii = i + di, jj = j + dj;
                    if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
                    const int n = m.cell(ii, jj);
                    if (fluid_only && g.alpha[n] == 0.0) continue;
                    if (link_[n] >= 0) continue;   // a linked sliver: its state is its master's, not an average at its own centroid
                    double x, y;
                    pos(n, x, y);   // a solid neighbour is a ghost cell, its value sits at its centre
                    const double ddx = x - b.x, ddy = y - b.y, w = 1.0 / (ddx * ddx + ddy * ddy);
                    b.nb[b.n] = n;
                    b.dx[b.n] = ddx;
                    b.dy[b.n] = ddy;
                    b.w[b.n] = w;
                    ++b.n;
                    a += w * ddx * ddx;
                    bb += w * ddx * ddy;
                    cc += w * ddy * ddy;
                }
        };
        double a, bb, cc;
        gather(true, a, bb, cc);
        // the walls of the cut cells of the block (the cell's own included: `own`)
        b.nw = 0;
        int own = -1;
        bool mine[9] = {};
        double wl[9] = {};
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di) {
                const int ii = i + di, jj = j + dj;
                if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
                const int k = g.cut_index(m.cell(ii, jj));
                if (k < 0) continue;
                const double L = std::hypot(g.wall_vec[k][0], g.wall_vec[k][1]);
                if (!(L > 0.0)) continue;
                const double nxf = -g.wall_vec[k][0] / L, nyf = -g.wall_vec[k][1] / L;   // into the fluid
                const double ddx = g.wall_mid[k][0] - b.x, ddy = g.wall_mid[k][1] - b.y;
                const double d = std::max(std::hypot(ddx, ddy), kCutWallMinDistance * h);
                b.wnx[b.nw] = nxf;
                b.wny[b.nw] = nyf;
                b.wdx[b.nw] = ddx;
                b.wdy[b.nw] = ddy;
                b.wv[b.nw] = 1.0 / (d * d);
                b.wk[b.nw] = curvature[static_cast<size_t>(k)];
                // the walls of the cell's own control volume: its own and its linked slivers'
                if ((di == 0 && dj == 0) || link_[m.cell(ii, jj)] == c) {
                    if (own < 0) own = b.nw;
                    mine[b.nw] = true;
                    wl[b.nw] = g.wall_len[k];
                }
                ++b.nw;
            }
        // density and pressure: one normal-gradient row per wall (weight 1, the weight of a neighbour one gradient length away)
        double sa = a, sb = bb, sc = cc;
        for (int e = 0; e < b.nw; ++e) {
            sa += b.wnx[e] * b.wnx[e];
            sb += b.wnx[e] * b.wny[e];
            sc += b.wny[e] * b.wny[e];
        }
        // velocity: the four gradient components, coupled by u.n = 0 at each wall midpoint
        double M[16] = {};
        M[0] = M[10] = a;
        M[1] = M[4] = M[11] = M[14] = bb;
        M[5] = M[15] = cc;
        for (int e = 0; e < b.nw; ++e) {
            if (no_slip()) {   // u = 0 and v = 0 at the wall midpoint, one value row per component
                const double ru[4] = {b.wdx[e], b.wdy[e], 0.0, 0.0}, rv[4] = {0.0, 0.0, b.wdx[e], b.wdy[e]};
                for (int p0 = 0; p0 < 4; ++p0)
                    for (int p1 = 0; p1 < 4; ++p1) M[p0 * 4 + p1] += b.wv[e] * (ru[p0] * ru[p1] + rv[p0] * rv[p1]);
                continue;
            }
            const double r[4] = {b.wnx[e] * b.wdx[e], b.wnx[e] * b.wdy[e], b.wny[e] * b.wdx[e], b.wny[e] * b.wdy[e]};
            for (int p0 = 0; p0 < 4; ++p0)
                for (int p1 = 0; p1 < 4; ++p1) M[p0 * 4 + p1] += b.wv[e] * r[p0] * r[p1];
        }
        const double det = a * cc - bb * bb, sdet = sa * sc - sb * sb;
        // the fluid-only fit needs neighbours that span the plane; where they do not (a sliver at a sharp edge) the cell keeps the
        // ghost-value stencil
        b.walled = b.nw > 0 && det > kCutWellPosed * (a + cc) * (a + cc) && invert4(M, b.invv);
        if (b.walled) {
            b.inv[0] = cc / det;
            b.inv[1] = -bb / det;
            b.inv[2] = a / det;
            b.invs[0] = sc / sdet;
            b.invs[1] = -sb / sdet;
            b.invs[2] = sa / sdet;
        } else {
            ++fallback;
            b.nw = 0;
            gather(false, a, bb, cc);
            const double d0 = a * cc - bb * bb;
            b.inv[0] = cc / d0;
            b.inv[1] = -bb / d0;
            b.inv[2] = a / d0;
        }
        // the cell's second moments about its position (per unit area)
        {
            const int kc = g.cut_index(c);
            if (kc >= 0) {
                b.M[0] = g.moment[kc][0];
                b.M[1] = g.moment[kc][1];
                b.M[2] = g.moment[kc][2];
            } else {
                b.M[0] = m.dx * m.dx / 12.0;
                b.M[2] = m.dy * m.dy / 12.0;
            }
        }
        // use_viscous: the quadratic velocity fit, in units of h. A neighbour's row matches its average (its own second moments), a wall
        // row the value u = 0 at the wall midpoint; the cell's own wall is an exact constraint, except in a small cell (its centroid may
        // be a sliver's width from the wall: an exact u = 0 there makes a wall shear that does not shrink with the cell)
        if (b.walled && no_slip()) {
            const auto moments_of = [&](int n, double* mn) {
                const int kn = g.cut_index(n);
                mn[0] = kn >= 0 ? g.moment[kn][0] : m.dx * m.dx / 12.0;
                mn[1] = kn >= 0 ? g.moment[kn][1] : 0.0;
                mn[2] = kn >= 0 ? g.moment[kn][2] : m.dy * m.dy / 12.0;
            };
            const double h2 = h * h, mc[3] = {b.M[0] / h2, b.M[1] / h2, b.M[2] / h2};
            // the row of a point (dx, dy) / h from the position, whose own second moments are mp (scaled)
            const auto row = [&](double ddx, double ddy, const double* mp, double* r) {
                const double ex = ddx / h, ey = ddy / h;
                r[0] = ex;
                r[1] = ey;
                r[2] = 0.5 * (ex * ex + mp[0] - mc[0]);
                r[3] = ex * ey + mp[1] - mc[1];
                r[4] = 0.5 * (ey * ey + mp[2] - mc[2]);
            };
            const bool constrained = own >= 0 && g.root[c] == c;
            double N[25] = {}, rn[8][5], rw[9][5], ww[9];
            const double zero[3] = {0.0, 0.0, 0.0};
            for (int e = 0; e < b.n; ++e) {
                double mn[3];
                moments_of(b.nb[e], mn);
                for (double& v : mn) v /= h2;
                row(b.dx[e], b.dy[e], mn, rn[e]);
                const double w = b.w[e] * h2;
                for (int p0 = 0; p0 < 5; ++p0)
                    for (int p1 = 0; p1 < 5; ++p1) N[p0 * 5 + p1] += w * rn[e][p0] * rn[e][p1];
            }
            for (int e = 0; e < b.nw; ++e) {
                row(b.wdx[e], b.wdy[e], zero, rw[e]);
                ww[e] = mine[e] && constrained ? 0.0 : b.wv[e] * h2;
                for (int p0 = 0; p0 < 5; ++p0)
                    for (int p1 = 0; p1 < 5; ++p1) N[p0 * 5 + p1] += ww[e] * rw[e][p0] * rw[e][p1];
            }
            // the constraint: u = 0 at the length-weighted midpoint of the control volume's walls (its own and its linked slivers')
            double rcon[5] = {};
            if (constrained) {
                double sl = 0.0, sx = 0.0, sy = 0.0;
                for (int e = 0; e < b.nw; ++e)
                    if (mine[e]) {
                        sl += wl[e];
                        sx += wl[e] * b.wdx[e];
                        sy += wl[e] * b.wdy[e];
                    }
                row(sx / sl, sy / sl, zero, rcon);
            }
            const int nk = constrained ? 6 : 5;
            double K[36] = {}, Ki[36];
            for (int p0 = 0; p0 < 5; ++p0)
                for (int p1 = 0; p1 < 5; ++p1) K[p0 * nk + p1] = N[p0 * 5 + p1];
            if (constrained)
                for (int p0 = 0; p0 < 5; ++p0) K[p0 * nk + 5] = K[5 * nk + p0] = rcon[p0];
            b.quad = invert_n(nk, K, Ki, kCutQuadWellPosed);
            if (b.quad) {
                for (int e = 0; e < b.n; ++e) {
                    const double w = b.w[e] * h2;
                    for (int p0 = 0; p0 < 5; ++p0) {
                        double s = 0.0;
                        for (int p1 = 0; p1 < 5; ++p1) s += Ki[p0 * nk + p1] * w * rn[e][p1];
                        b.qn[e][p0] = s;
                    }
                }
                // the wall rows' and the constraint's right-hand sides are all -u_avg
                for (int p0 = 0; p0 < 5; ++p0) {
                    double s = constrained ? Ki[p0 * nk + 5] : 0.0;
                    for (int e = 0; e < b.nw; ++e)
                        for (int p1 = 0; p1 < 5; ++p1) s += Ki[p0 * nk + p1] * ww[e] * rw[e][p1];
                    b.qs[p0] = s;
                }
            } else {
                ++linear;
            }
        }
        band_of_[static_cast<size_t>(c)] = at;
    }
    fallback_ = fallback;
    linear_ += linear;
    // a linked sliver evaluates its master's fit: the same position and second moments (fit and reconstruct copy the rest)
    for (BandCell& b : band_) {
        const int r = link_[b.cell];
        if (r < 0) continue;
        const BandCell& mb = band_[band_of_[r]];
        b.x = mb.x;
        b.y = mb.y;
        for (int q = 0; q < 3; ++q) b.M[q] = mb.M[q];
    }
}

void CutWall2::fit() {
    const Mesh& m = m_;
    const Field& U = Ug_;
    const int nb = static_cast<int>(band_.size());
    const double h = std::min(m.dx, m.dy);
    W_.resize(band_.size());
    ugx_.resize(band_.size());
    ugy_.resize(band_.size());
    lo_.resize(band_.size());
    hi_.resize(band_.size());
    H_.assign(band_.size(), std::array<double, 6>{});
    if (!active_.empty() && active_.size() != band_.size()) throw std::logic_error("cut-cell wall: its share is not of this band");
    // (each band cell its own fit: the cells in parallel, the same bits)
#pragma omp parallel for schedule(static) if (nb >= kOmpMinHeavyWork)
    for (int k = 0; k < nb; ++k) {
        if (!on(k)) {   // another rank's band cell (FENICE_CHECK_HALO: NaN, so a read of it shows)
            if (poison_) {
                const double nan = std::numeric_limits<double>::quiet_NaN();
                W_[k].fill(nan);
                ugx_[k].fill(nan);
                ugy_[k].fill(nan);
                H_[k].fill(nan);
            }
            continue;
        }
        const BandCell& b = band_[k];
        const State W = fluid_.cons_to_prim(U[b.cell]);
        // a moving wall: a walled fit works on the velocity relative to the body's rigid motion u_b + omega x (x - pivot), which is zero at
        // the walls (slip: its normal part); the rigid field is linear, so a cell average of it is its value at the centroid and its gradient
        // (du/dy = -omega, dv/dx = omega) is added back after the fit
        const bool rel = opt_.moving && b.walled;
        const double om = rel ? body_.pose().omega : 0.0;
        State Wr = W;   // the walls' rows read the cell's velocity relative to the wall motion at its position
        if (rel) {
            double ur, vr, wr;
            body_.rigid_velocity(b.x, b.y, 0.0, ur, vr, wr);
            Wr[1] -= ur;
            Wr[2] -= vr;
        }
        State gx{}, gy{}, lo = W, hi = W, near[8];   // near: the neighbours
        for (int e = 0; e < b.n; ++e) {
            const State& Wn = near[e] = fluid_.cons_to_prim(U[b.nb[e]]);
            for (int q = 0; q < kNVar; ++q) {
                lo[q] = std::min(lo[q], Wn[q]);
                hi[q] = std::max(hi[q], Wn[q]);
                double d = Wn[q] - W[q];
                if (rel && q == 1) d += om * b.dy[e];
                if (rel && q == 2) d -= om * b.dx[e];
                gx[q] += b.w[e] * b.dx[e] * d;
                gy[q] += b.w[e] * b.dy[e] * d;
            }
        }
        lo_[k] = lo;
        hi_[k] = hi;
        if (b.walled && no_slip()) {
            // the no-slip adiabatic wall in the fit: u = 0 and v = 0 at each wall midpoint, zero normal gradients of pressure and
            // density there (so of the temperature too); no curvature term (the tangential velocity is zero at the wall)
            for (const int q : {0, 3}) {
                const double rx = gx[q], ry = gy[q];
                gx[q] = b.invs[0] * rx + b.invs[1] * ry;
                gy[q] = b.invs[1] * rx + b.invs[2] * ry;
            }
            if (!b.quad) {   // (else the velocity takes the quadratic fit below)
                double rv[4] = {gx[1], gy[1], gx[2], gy[2]};
                for (int e = 0; e < b.nw; ++e) {
                    rv[0] -= b.wv[e] * Wr[1] * b.wdx[e];
                    rv[1] -= b.wv[e] * Wr[1] * b.wdy[e];
                    rv[2] -= b.wv[e] * Wr[2] * b.wdx[e];
                    rv[3] -= b.wv[e] * Wr[2] * b.wdy[e];
                }
                double z[4] = {};
                for (int p0 = 0; p0 < 4; ++p0)
                    for (int p1 = 0; p1 < 4; ++p1) z[p0] += b.invv[p0 * 4 + p1] * rv[p1];
                gx[1] = z[0];
                gy[1] = z[1];
                gx[2] = z[2];
                gy[2] = z[3];
            }
            const double rx = gx[4], ry = gy[4];
            gx[4] = b.inv[0] * rx + b.inv[1] * ry;
            gy[4] = b.inv[1] * rx + b.inv[2] * ry;
            if (b.quad) {   // the velocity's quadratic fit replaces the linear one: gradient at the position and H
                double x[2][5] = {};
                for (int e = 0; e < b.n; ++e) {
                    const State& Wn = near[e];
                    for (int q = 0; q < 2; ++q) {
                        double d = Wn[q + 1] - W[q + 1];
                        if (rel) d += q == 0 ? om * b.dy[e] : -om * b.dx[e];
                        for (int p0 = 0; p0 < 5; ++p0) x[q][p0] += b.qn[e][p0] * d;
                    }
                }
                for (int q = 0; q < 2; ++q) {
                    for (int p0 = 0; p0 < 5; ++p0) x[q][p0] -= Wr[q + 1] * b.qs[p0];
                    gx[q + 1] = x[q][0] / h;
                    gy[q + 1] = x[q][1] / h;
                    for (int p0 = 0; p0 < 3; ++p0) H_[k][3 * q + p0] = x[q][2 + p0] / (h * h);
                }
            }
        } else if (b.walled) {
            // the slip wall in the fit: zero normal velocity at each wall midpoint, and the normal momentum balance
            // dp/dn = rho kappa u_t^2 (the density at constant entropy along the normal), weighted as in the curved-wall ghost rule
            double rv[4] = {gx[1], gy[1], gx[2], gy[2]};
            for (int e = 0; e < b.nw; ++e) {
                const double nxf = b.wnx[e], nyf = b.wny[e];
                double un = Wr[1] * nxf + Wr[2] * nyf, tx = Wr[1] - un * nxf, ty = Wr[2] - un * nyf;
                if (rel) {   // a moving wall: the row's target, and the curvature balance on the velocity relative to the translation (an inertial frame)
                    const double ub = body_.pose().u, vb = body_.pose().v;
                    if (opt_.round) {   // a circle: zero normal velocity relative to the translation, i.e. u~ . n = -(rotation's velocity) . n
                        double ur, vr, wr;
                        body_.rigid_velocity(b.x + b.wdx[e], b.y + b.wdy[e], 0.0, ur, vr, wr);
                        un += (ur - ub) * nxf + (vr - vb) * nyf;
                    }
                    const double vx = W[1] - ub, vy = W[2] - vb, vn = vx * nxf + vy * nyf;
                    tx = vx - vn * nxf;
                    ty = vy - vn * nyf;
                }
                const double rhs = -b.wv[e] * un;
                rv[0] += rhs * nxf * b.wdx[e];
                rv[1] += rhs * nxf * b.wdy[e];
                rv[2] += rhs * nyf * b.wdx[e];
                rv[3] += rhs * nyf * b.wdy[e];
                const double ut = std::sqrt(tx * tx + ty * ty);
                const double wgt = std::max(0.0, 1.0 - std::abs(un) / (kCutCurvAlpha * ut + 1e-300));
                const double dpdn = wgt * W[0] * b.wk[e] * (tx * tx + ty * ty);
                const double cs = fluid_.sound_speed(W[3], W[0]);
                gx[3] += nxf * dpdn;
                gy[3] += nyf * dpdn;
                gx[0] += nxf * dpdn / (cs * cs);
                gy[0] += nyf * dpdn / (cs * cs);
            }
            for (const int q : {0, 3}) {
                const double rx = gx[q], ry = gy[q];
                gx[q] = b.invs[0] * rx + b.invs[1] * ry;
                gy[q] = b.invs[1] * rx + b.invs[2] * ry;
            }
            double z[4] = {};
            for (int p0 = 0; p0 < 4; ++p0)
                for (int p1 = 0; p1 < 4; ++p1) z[p0] += b.invv[p0 * 4 + p1] * rv[p1];
            gx[1] = z[0];
            gy[1] = z[1];
            gx[2] = z[2];
            gy[2] = z[3];
            const double rx = gx[4], ry = gy[4];
            gx[4] = b.inv[0] * rx + b.inv[1] * ry;
            gy[4] = b.inv[1] * rx + b.inv[2] * ry;
        } else {
            for (int q = 0; q < kNVar; ++q) {
                const double rx = gx[q], ry = gy[q];
                gx[q] = b.inv[0] * rx + b.inv[1] * ry;
                gy[q] = b.inv[1] * rx + b.inv[2] * ry;
            }
        }
        if (rel) {   // the rigid motion's gradient
            gy[1] -= om;
            gx[2] += om;
        }
        W_[k] = W;
        ugx_[k] = gx;
        ugy_[k] = gy;
    }
    // a linked sliver: its master's fit (one control volume, one fit)
    for (int k = 0; k < nb; ++k) {
        const int r = link_[band_[k].cell];
        if (r < 0 || !on(k)) continue;
        const int km = band_of_[r];
        W_[k] = W_[km];
        ugx_[k] = ugx_[km];
        ugy_[k] = ugy_[km];
        H_[k] = H_[km];
    }
}

void CutWall2::reconstruct(const FaceState& set_face_state, const std::vector<char>* first_order, bool fitted) {
    const CutGeometry& g = *g_;
    const Mesh& m = m_;
    const Field& U = Ug_;
    const int nx = m.nx, ny = m.ny, nb = static_cast<int>(band_.size());
    if (!fitted) fit();
    gx_.resize(band_.size());
    gy_.resize(band_.size());
    // the points where a band cell's state is needed: its faces' wetted midpoints (and, for a cut cell, its wall midpoint)
    const auto face_point = [&](int f, double& x, double& y) {
        if (f < m.num_xfaces()) {
            const int i = f % (nx + 1), j = f / (nx + 1);
            x = m.x0 + (i + g.i0) * m.dx;
            y = m.y0 + (j + g.j0 + g.face_mid[f]) * m.dy;
        } else {
            const int r = f - m.num_xfaces(), i = r % nx, j = r / nx;
            x = m.x0 + (i + g.i0 + g.face_mid[f]) * m.dx;
            y = m.y0 + (j + g.j0) * m.dy;
        }
    };
#pragma omp parallel for schedule(static) if (nb >= kOmpMinHeavyWork)
    for (int k = 0; k < nb; ++k) {
        if (!on(k)) {
            if (poison_) {
                gx_[k].fill(std::numeric_limits<double>::quiet_NaN());
                gy_[k].fill(std::numeric_limits<double>::quiet_NaN());
            }
            continue;
        }
        const BandCell& b = band_[k];
        const State& W = W_[k];
        const State &lo = lo_[k], &hi = hi_[k];
        State gx = ugx_[k], gy = ugy_[k];
        // Barth-Jespersen: no value at a face or wall point leaves the range of the neighbours
        const int c = b.cell, i = c % nx, j = c / nx;
        const int fs[4] = {m.xface(i, j), m.xface(i + 1, j), m.yface(i, j), m.yface(i, j + 1)};
        double px[5], py[5];
        int np = 0;
        for (const int f : fs) {
            if (g.beta[f] <= 0.0) continue;
            face_point(f, px[np], py[np]);
            ++np;
        }
        const int kc = g.cut_index(c);
        if (kc >= 0) {
            px[np] = g.wall_mid[kc][0];
            py[np] = g.wall_mid[kc][1];
            ++np;
        }
        for (int q = 0; q < kNVar; ++q) {
            double phi = 1.0;
            for (int t = 0; t < np; ++t) {
                const double d = gx[q] * (px[t] - b.x) + gy[q] * (py[t] - b.y);
                if (d > 0.0) phi = std::min(phi, (hi[q] - W[q]) / d);
                else if (d < 0.0) phi = std::min(phi, (lo[q] - W[q]) / d);
            }
            gx[q] *= phi;
            gy[q] *= phi;
        }
        gx_[k] = gx;
        gy_[k] = gy;
    }
    for (int k = 0; k < nb; ++k) {   // a linked sliver: its master's limited gradient
        const int r = link_[band_[k].cell];
        if (r < 0 || !on(k)) continue;
        gx_[k] = gx_[band_of_[r]];
        gy_[k] = gy_[band_of_[r]];
    }
    // the face states of the faces of band cells: each side that is a band cell, from its centroid to the face's wetted midpoint (MPI: every
    // face the rank holds, those beside other ranks' cells too, which both compute)
    const auto value_at = [&](int bi, double x, double y) {
        State W = W_[bi];
        for (int q = 0; q < kNVar; ++q) W[q] += gx_[bi][q] * (x - band_[bi].x) + gy_[bi][q] * (y - band_[bi].y);
        if (!(W[0] > 0.0 && W[3] > 0.0)) W = W_[bi];
        return point_state(W);
    };
    fo_.clear();
    if (first_order) {
        fo_.resize(band_.size());
        for (int k = 0; k < nb; ++k) fo_[static_cast<size_t>(k)] = (*first_order)[static_cast<size_t>(band_[k].cell)];
        for (int k = 0; k < nb; ++k) first_order_ += fo_[static_cast<size_t>(k)] && on(k) ? 1 : 0;   // (a rank's share: its active cells)
    }
    // (each side of a face is written by one band cell: the cells in parallel)
#pragma omp parallel for schedule(static) if (nb >= kOmpMinHeavyWork)
    for (int k = 0; k < nb; ++k) {
        if (!on(k)) continue;
        const int c = band_[k].cell, i = c % nx, j = c / nx;
        const int fs[4] = {m.xface(i, j), m.xface(i + 1, j), m.yface(i, j), m.yface(i, j + 1)};
        const int across[4] = {c - 1, c + 1, c - nx, c + nx};
        const bool right_side[4] = {true, false, true, false};   // the cell is on the right (upper) side of its left (bottom) face
        for (int s = 0; s < 4; ++s) {
            const int f = fs[s];
            if (g.beta[f] <= 0.0) continue;
            if ((s == 0 && i == 0) || (s == 1 && i == nx - 1) || (s == 2 && j == 0) || (s == 3 && j == ny - 1)) continue;   // domain sides keep theirs
            if (first_order && (fo_[static_cast<size_t>(k)] || (*first_order)[static_cast<size_t>(across[s])])) {
                set_face_state(f, right_side[s], U[static_cast<size_t>(c)]);   // positivity_fallback: the face is first order
                continue;
            }
            double x, y;
            face_point(f, x, y);
            set_face_state(f, right_side[s], value_at(k, x, y));
        }
    }
    grad_ = true;
}

void CutWall2::link_setup() {
    const CutGeometry& g = *g_;
    const int n = m_.num_cells();
    link_.assign(static_cast<size_t>(n), -1);
    link_alpha_ = g.alpha;
    link_groups_.clear();
    std::vector<int> group_of(static_cast<size_t>(n), -1);
    for (const int c : g.cut) {
        if (!(g.alpha[c] < kCutLinkFraction)) continue;
        const int r = g.root[c];   // not small (at least half a cell), so never a sliver
        link_[c] = r;
        link_alpha_[r] += g.alpha[c];
        if (group_of[r] < 0) {
            group_of[r] = static_cast<int>(link_groups_.size());
            link_groups_.push_back({r});
        }
        link_groups_[group_of[r]].push_back(c);
    }
}

void CutWall2::link_residuals(const Held& held, const CellRead& residual_of, const CellWrite& set_R) const {
    const double area = m_.cell_area();
    for (const std::vector<int>& grp : link_groups_) {
        if (std::none_of(grp.begin(), grp.end(), [&](int c) { return held(c); })) continue;
        State sum{};
        double vol = 0.0;
        for (const int c : grp) {
            const double v = g_->alpha[c] * area;
            const State& r = residual_of(c);
            for (int q = 0; q < kNVar; ++q) sum[q] += r[q] * v;
            vol += v;
        }
        for (int q = 0; q < kNVar; ++q) sum[q] /= vol;
        for (const int c : grp)
            if (held(c)) set_R(c, sum);
    }
}

void CutWall2::zone_setup() {
    const CutGeometry& g = *g_;
    const Mesh& m = m_;
    const int nx = m.nx, ny = m.ny, n = m.num_cells(), reach = 3;
    std::vector<char> in(static_cast<size_t>(n), 0);
    for (const int c : g.cut) {
        const int i = c % nx, j = c / nx;
        for (int jj = std::max(0, j - reach); jj <= std::min(ny - 1, j + reach); ++jj)
            for (int ii = std::max(0, i - reach); ii <= std::min(nx - 1, i + reach); ++ii) in[static_cast<size_t>(m.cell(ii, jj))] = 1;
    }
    zone_.clear();
    for (int c = 0; c < n; ++c)
        if (in[static_cast<size_t>(c)]) zone_.push_back(c);
    // every cell the operations read lies in it: the band fits' neighbours, the viscous pass's central differences (the band cells' and
    // their neighbours'), the redistribution's neighbourhoods and gradient cells, the link groups
    const auto need = [&](int c) {
        if (c < 0 || c >= n || !in[static_cast<size_t>(c)]) throw std::logic_error("cut-cell wall: a cell its operations read lies outside its zone");
    };
    for (const BandCell& b : band_) {
        for (int e = 0; e < b.n; ++e) need(b.nb[e]);
        if (!opt_.viscous) continue;
        for (const int a : {b.cell, b.cell - 1, b.cell + 1, b.cell - nx, b.cell + nx})
            for (const int d : {a, a - 1, a + 1, a - nx, a + nx}) need(d);
    }
    for (const Srd& e : srd_) {
        need(e.cell);
        for (int t = 0; t < e.nm; ++t) need(e.mem[t]);
        for (int t = 0; t < e.nk; ++t) {
            need(e.k[t]);
            const int sk = srd_of_[e.k[t]];
            if (sk >= 0)
                for (int u = 0; u < srd_[sk].nm; ++u) need(srd_[sk].mem[u]);
        }
    }
    for (const std::vector<int>& grp : link_groups_)
        for (const int c : grp) need(c);
    for (const auto& s : samples_)
        if (s.first >= 0) need(s.first);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Ug_.assign(static_cast<size_t>(n), State{nan, nan, nan, nan, nan});
}

void CutWall2::post_stage(const Held& keep, Field* scalars, const Field* start, const Field* start_scalars) {
    if (start) redistribute_change(*start, keep, scalars, start_scalars);
    else redistribute(Ug_, keep, scalars);
    link_states(Ug_, true);
    if (scalars) link_states(*scalars, true);
}

std::array<double, 2> CutWall2::position(int cell) const {
    const int r = link_[static_cast<size_t>(cell)], c = r >= 0 ? r : cell, k = g_->cut_index(c);
    if (k >= 0) return {g_->centroid[static_cast<size_t>(k)][0], g_->centroid[static_cast<size_t>(k)][1]};
    return {m_.xc(c % m_.nx + g_->i0), m_.yc(c / m_.nx + g_->j0)};
}

void CutWall2::sample_setup() {
    const CutGeometry& g = *g_;
    const Mesh& m = m_;
    samples_.assign(g.cut.size(), {-1, 0.0});
    for (size_t kc = 0; kc < g.cut.size(); ++kc) {
        const double L = std::hypot(g.wall_vec[kc][0], g.wall_vec[kc][1]);
        if (!(L > 0.0)) continue;
        const double nxf = -g.wall_vec[kc][0] / L, nyf = -g.wall_vec[kc][1] / L, target = kWallSampleCells * std::hypot(nxf * m.dx, nyf * m.dy);
        const int i = g.cut[kc] % m.nx, j = g.cut[kc] / m.nx;
        double best = std::numeric_limits<double>::infinity();
        for (int jj = std::max(0, j - 3); jj <= std::min(m.ny - 1, j + 3); ++jj)
            for (int ii = std::max(0, i - 3); ii <= std::min(m.nx - 1, i + 3); ++ii) {
                const int c = m.cell(ii, jj);
                if (!(g.alpha[c] > 0.0) || g.cut_index(c) >= 0) continue;   // whole fluid cells
                const double rx = m.xc(ii + g.i0) - g.wall_mid[kc][0], ry = m.yc(jj + g.j0) - g.wall_mid[kc][1];
                const double ex = rx - target * nxf, ey = ry - target * nyf, d2 = ex * ex + ey * ey, h = rx * nxf + ry * nyf;
                if (!(h > 0.0) || d2 >= best) continue;
                best = d2;
                samples_[kc] = {c, h};
            }
        if (samples_[kc].first < 0) throw std::invalid_argument("the wall model finds no fluid cell to read within three cells of the body's wall");
    }
}

void CutWall2::set_shear(std::function<Shear(int kc)> shear, std::function<double(int cell)> eddy, double heat_factor) {
    shear_ = std::move(shear);
    eddy_ = std::move(eddy);
    eddy_heat_ = heat_factor;
}

void CutWall2::srd_closure(const Held& keep, std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const {
    const int ns = static_cast<int>(srd_.size());
    const size_t nt = srd_touched_.size();
    // every touched cell and neighbourhood, or with `keep` the touched cells kept (and the masters of kept slivers), the neighbourhoods
    // they take a share of (`grad_on`), and those whose averages these neighbourhoods' gradients read (`avg_on`)
    cell_on.assign(nt, keep ? 0 : 1);
    grad_on.assign(static_cast<size_t>(ns), keep ? 0 : 1);
    avg_on.assign(static_cast<size_t>(ns), keep ? 0 : 1);
    if (!keep || ns == 0) return;
    for (size_t t = 0; t < nt; ++t)
        if (keep(srd_touched_[t])) cell_on[t] = 1;
    for (const std::vector<int>& grp : link_groups_) {
        bool kept = false;
        for (size_t t = 1; t < grp.size(); ++t) kept = kept || keep(grp[t]);
        const int tm = srd_slot_[static_cast<size_t>(grp[0])];
        if (kept && tm >= 0) cell_on[static_cast<size_t>(tm)] = 1;
    }
    srd_sources(cell_on, grad_on, avg_on);
}

void CutWall2::srd_sources(const std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const {
    for (size_t t = 0; t < srd_touched_.size(); ++t) {
        if (!cell_on[t]) continue;
        const int sc = srd_of_[static_cast<size_t>(srd_touched_[t])];
        if (sc >= 0) grad_on[static_cast<size_t>(sc)] = 1;
    }
    for (size_t s = 0; s < srd_.size(); ++s) {
        const Srd& e = srd_[s];
        for (int t = 0; t < e.nm && !grad_on[s]; ++t) {
            const int tm = srd_slot_[static_cast<size_t>(e.mem[t])];
            if (tm >= 0 && cell_on[static_cast<size_t>(tm)]) grad_on[s] = 1;
        }
    }
    srd_averages(grad_on, avg_on);
}

void CutWall2::srd_averages(const std::vector<char>& grad_on, std::vector<char>& avg_on) const {
    for (size_t s = 0; s < srd_.size(); ++s) {
        if (!grad_on[s]) continue;
        avg_on[s] = 1;
        const Srd& e = srd_[s];
        if (!e.grad) continue;
        for (int t = 0; t < e.nk; ++t) {
            const int sk = srd_of_[static_cast<size_t>(e.k[t])];
            if (sk >= 0) avg_on[static_cast<size_t>(sk)] = 1;
        }
    }
}

void CutWall2::srd_widen(std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const {
    for (size_t s = 0; s < srd_.size(); ++s) {
        if (!grad_on[s]) continue;
        cell_on[static_cast<size_t>(srd_slot_[static_cast<size_t>(srd_[s].cell)])] = 1;
        for (int t = 0; t < srd_[s].nm; ++t) cell_on[static_cast<size_t>(srd_slot_[static_cast<size_t>(srd_[s].mem[t])])] = 1;
    }
    srd_sources(cell_on, grad_on, avg_on);
}

std::vector<char> CutWall2::needed_slots(const Held& held) const {
    if (active_.empty()) return {};
    const Mesh& m = m_;
    const int nx = m.nx, ny = m.ny;
    std::vector<int> pos(static_cast<size_t>(m.num_cells()), -1);   // window cell -> zone position
    for (size_t t = 0; t < zone_.size(); ++t) pos[static_cast<size_t>(zone_[t])] = static_cast<int>(t);
    std::vector<char> need(zone_.size(), 0);
    const auto mark = [&](int c) {
        if (c < 0) return;
        const int t = pos[static_cast<size_t>(c)];
        if (t < 0) throw std::logic_error("cut-cell wall: a cell its share reads lies outside its zone");
        need[static_cast<size_t>(t)] = 1;
    };
    // the fits of the active band cells and the cut cells held here (the cell, its fit's neighbours, the cells across its wetted faces: the
    // first-order fallback and the shock sensor, and a sliver's master)
    for (size_t k = 0; k < band_.size(); ++k) {
        const BandCell& b = band_[k];
        if (!active_[k] && !held(b.cell)) continue;
        mark(b.cell);
        for (int e = 0; e < b.n; ++e) mark(b.nb[e]);
        const int c = b.cell, i = c % nx, j = c / nx;
        const int fs[4] = {m.xface(i, j), m.xface(i + 1, j), m.yface(i, j), m.yface(i, j + 1)};
        const int nbs[4] = {i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1};
        for (int s = 0; s < 4; ++s)
            if (nbs[s] >= 0 && g_->beta[static_cast<size_t>(fs[s])] > 0.0) mark(nbs[s]);
        mark(link_[static_cast<size_t>(c)]);
        if (!samples_.empty() && held(c) && g_->cut_index(c) >= 0) mark(samples_[static_cast<size_t>(g_->cut_index(c))].first);   // its wall law
    }
    // the redistribution of the held cells (post_stage(held)): the averages it takes and the touched cells it writes
    std::vector<char> cell_on, grad_on, avg_on;
    srd_closure(held, cell_on, grad_on, avg_on);
    srd_widen(cell_on, grad_on, avg_on);   // (the guard reads the cells of the neighbourhoods round the held ones)
    for (size_t t = 0; t < srd_touched_.size(); ++t)
        if (cell_on[t]) mark(srd_touched_[t]);
    for (size_t s = 0; s < srd_.size(); ++s) {
        const Srd& e = srd_[s];
        if (avg_on[s]) {
            mark(e.cell);
            for (int t = 0; t < e.nm; ++t) mark(e.mem[t]);
        }
        if (grad_on[s] && e.grad)
            for (int t = 0; t < e.nk; ++t) mark(e.k[t]);
    }
    // the link groups with a held cell (link_states, and a held sliver's master after the redistribution)
    for (const std::vector<int>& grp : link_groups_) {
        bool any = false;
        for (const int c : grp) any = any || held(c);
        if (any)
            for (const int c : grp) mark(c);
    }
    for (size_t t = 0; t < zone_.size(); ++t)
        if (held(zone_[t])) need[t] = 1;
    return need;
}

void CutWall2::link_states(Field& U, bool from_master) const {
    const double area = m_.cell_area();
    for (const std::vector<int>& grp : link_groups_) {
        if (from_master) {   // after the redistribution, which gave the master the volume of the whole control volume
            for (size_t t = 1; t < grp.size(); ++t) U[grp[t]] = U[grp[0]];
            continue;
        }
        State sum{};
        double vol = 0.0;
        for (const int c : grp) {
            const double v = g_->alpha[c] * area;
            for (int q = 0; q < kNVar; ++q) sum[q] += U[c][q] * v;
            vol += v;
        }
        for (int q = 0; q < kNVar; ++q) sum[q] /= vol;
        for (const int c : grp) U[c] = sum;
    }
}

void CutWall2::srd_setup() {
    const CutGeometry& g = *g_;
    const Mesh& m = m_;
    const int nx = m.nx, ny = m.ny, n = m.num_cells();
    const double area = m.cell_area(), vt = kCutMergeFraction * area;
    const auto pos = [&](int c, double& x, double& y) {
        const int k = g.cut_index(c);
        x = k >= 0 ? g.centroid[k][0] : m.xc(c % nx + g.i0);
        y = k >= 0 ? g.centroid[k][1] : m.yc(c / nx + g.j0);
    };
    // a fluid cell that is not a linked sliver (a sliver's state is its master's)
    const auto fluid_at = [&](int ii, int jj) {
        return ii >= 0 && ii < nx && jj >= 0 && jj < ny && g.alpha[m.cell(ii, jj)] > 0.0 && link_[m.cell(ii, jj)] < 0;
    };
    srd_.clear();
    srd_of_.assign(static_cast<size_t>(n), -1);
    srd_count_.assign(static_cast<size_t>(n), 1);   // every cell is in its own neighbourhood
    srd_alpha_.assign(static_cast<size_t>(n), 1.0);
    // the neighbourhoods: along the wall normal toward the fluid (the nearer direction, then the other and the diagonal), else the 3 x 3 block
    for (size_t kc = 0; kc < g.cut.size(); ++kc) {
        const int c = g.cut[kc];
        if (!(link_alpha_[c] * area < vt) || link_[c] >= 0) continue;
        Srd e;
        e.cell = c;
        e.wp[0] = g.wall_mid[kc][0];
        e.wp[1] = g.wall_mid[kc][1];
        const int i = c % nx, j = c / nx;
        const double L = std::hypot(g.wall_vec[kc][0], g.wall_vec[kc][1]);
        const double nfx = L > 0.0 ? -g.wall_vec[kc][0] / L : 0.0, nfy = L > 0.0 ? -g.wall_vec[kc][1] / L : 0.0;
        const int sx = nfx >= 0.0 ? 1 : -1, sy = nfy >= 0.0 ? 1 : -1;
        // (a normal within roundoff of a diagonal ties: x first, so a cell and its mirror about an axis choose alike)
        const bool xfirst = std::abs(nfx) >= std::abs(nfy) * (1.0 - kCutTie);
        double vol = link_alpha_[c] * area;
        const auto add = [&](int ii, int jj) {
            const int k = m.cell(ii, jj);
            e.mem[e.nm++] = k;
            vol += link_alpha_[k] * area;
        };
        const int fi = xfirst ? i + sx : i, fj = xfirst ? j : j + sy, si = xfirst ? i : i + sx, sj = xfirst ? j + sy : j;
        const bool first = fluid_at(fi, fj), second = fluid_at(si, sj);
        if (first) add(fi, fj);
        if (vol < vt && second) {
            add(si, sj);
            if (first && fluid_at(i + sx, j + sy)) add(i + sx, j + sy);   // the 2 x 2 block, not an L
        }
        if (vol < vt) {   // the 3 x 3 block
            e.nm = 0;
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di)
                    if ((di != 0 || dj != 0) && fluid_at(i + di, j + dj)) e.mem[e.nm++] = m.cell(i + di, j + dj);
        }
        srd_of_[c] = static_cast<int>(srd_.size());
        srd_.push_back(e);
    }
    for (const Srd& e : srd_)
        for (int t = 0; t < e.nm; ++t) ++srd_count_[e.mem[t]];
    // the weights: beta brings the neighbourhood to half a cell (at most 1); alpha keeps every cell's total weight 1 (conservation)
    for (Srd& e : srd_) {
        double vo = 0.0;
        for (int t = 0; t < e.nm; ++t) vo += link_alpha_[e.mem[t]] * area / srd_count_[e.mem[t]];
        e.beta = vo > 0.0 ? std::min(1.0, (vt - link_alpha_[e.cell] * area) / vo) : 0.0;
        for (int t = 0; t < e.nm; ++t) srd_alpha_[e.mem[t]] -= e.beta / srd_count_[e.mem[t]];
    }
    for (Srd& e : srd_) {
        double xc, yc;
        pos(e.cell, xc, yc);
        const double vc = srd_alpha_[e.cell] * link_alpha_[e.cell] * area;
        e.vhat = vc;
        double sx = vc * xc, sy = vc * yc;
        for (int t = 0; t < e.nm; ++t) {
            const double v = e.beta * link_alpha_[e.mem[t]] * area / srd_count_[e.mem[t]];
            double x, y;
            pos(e.mem[t], x, y);
            e.vhat += v;
            sx += v * x;
            sy += v * y;
        }
        e.x = sx / e.vhat;
        e.y = sy / e.vhat;
    }
    // the gradient of a neighbourhood: least squares over the neighbourhoods of the fluid cells of the 3 x 3 block round the small cell,
    // about the weighted centroids; where they do not reach kCutFitReach cells from it in a direction the block is widened to five cells
    // in that direction, and the gradient is dropped (first order) if they do not reach half a cell then
    for (Srd& e : srd_) {
        const int i = e.cell % nx, j = e.cell / nx;
        double a = 0.0, b = 0.0, cc = 0.0, ex = 0.0, ey = 0.0;
        for (int rx = 1, ry = 1, pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            if (ex > kCutFitReach * m.dx && ey > kCutFitReach * m.dy) break;
            rx = ex > kCutFitReach * m.dx ? 1 : 2;
            ry = ey > kCutFitReach * m.dy ? 1 : 2;
            e.nk = 0;
            a = b = cc = ex = ey = 0.0;
        }
        for (int dj = -ry; dj <= ry; ++dj)
            for (int di = -rx; di <= rx; ++di) {
                if ((di == 0 && dj == 0) || !fluid_at(i + di, j + dj)) continue;
                const int k = m.cell(i + di, j + dj);
                double x, y;
                const int sk = srd_of_[k];
                if (sk >= 0) {
                    x = srd_[sk].x;
                    y = srd_[sk].y;
                } else {
                    pos(k, x, y);
                }
                const double ddx = x - e.x, ddy = y - e.y, d2 = ddx * ddx + ddy * ddy;
                if (!(d2 > kCutSamePlace * area)) continue;   // (two small cells sharing with each other: one neighbourhood, seen twice)
                e.k[e.nk] = k;
                e.dx[e.nk] = ddx;
                e.dy[e.nk] = ddy;
                e.w[e.nk] = 1.0 / d2;
                a += e.w[e.nk] * ddx * ddx;
                b += e.w[e.nk] * ddx * ddy;
                cc += e.w[e.nk] * ddy * ddy;
                ex = std::max(ex, std::abs(ddx));
                ey = std::max(ey, std::abs(ddy));
                ++e.nk;
            }
        }
        const double det = a * cc - b * b;
        e.grad = ex > 0.5 * m.dx && ey > 0.5 * m.dy && det > kCutWellPosed * (a + cc) * (a + cc);
        if (e.grad) {
            e.inv[0] = cc / det;
            e.inv[1] = -b / det;
            e.inv[2] = a / det;
        }
    }
    // the cells the redistribution writes
    srd_touched_.clear();
    srd_slot_.assign(static_cast<size_t>(n), -1);
    const auto touch = [&](int c) {
        if (srd_slot_[c] >= 0) return;
        srd_slot_[c] = static_cast<int>(srd_touched_.size());
        srd_touched_.push_back(c);
    };
    for (const Srd& e : srd_) {
        touch(e.cell);
        for (int t = 0; t < e.nm; ++t) touch(e.mem[t]);
    }
}

std::array<double, 2> CutWall2::srd_place(int c) const {
    const int k = g_->cut_index(c);
    if (k >= 0) return {g_->centroid[static_cast<size_t>(k)][0], g_->centroid[static_cast<size_t>(k)][1]};
    return {m_.xc(c % m_.nx + g_->i0), m_.yc(c / m_.nx + g_->j0)};
}

void CutWall2::srd_linear(SrdOf of, const Field& U, const Field* scalars, const std::vector<char>& grad_on, const std::vector<char>& avg_on, SrdLinear& L) const {
    const int ns = static_cast<int>(srd_.size());
    const double area = m_.cell_area();
    const auto pos = [&](int c, double& x, double& y) {
        const std::array<double, 2> at = srd_place(c);
        x = at[0];
        y = at[1];
    };
    // the neighbourhood averages, from the states before the redistribution
    L.Q.resize(srd_.size());
    L.gx.resize(srd_.size());
    L.gy.resize(srd_.size());
    L.mean.resize(scalars ? srd_.size() : 0);   // per unit mass
#pragma omp parallel for schedule(static) if (ns >= kOmpMinHeavyWork)
    for (int s = 0; s < ns; ++s) {
        if (!avg_on[static_cast<size_t>(s)]) continue;
        const Srd& e = srd_[s];
        const double vc = srd_alpha_[e.cell] * link_alpha_[e.cell] * area;
        State sum;
        for (int q = 0; q < kNVar; ++q) sum[q] = vc * U[e.cell][q];
        for (int t = 0; t < e.nm; ++t) {
            const double v = e.beta * link_alpha_[e.mem[t]] * area / srd_count_[e.mem[t]];
            for (int q = 0; q < kNVar; ++q) sum[q] += v * U[e.mem[t]][q];
        }
        for (size_t q = 0; q < (scalars ? 2u : 0u); ++q) {
            double a = vc * (*scalars)[static_cast<size_t>(e.cell)][q];
            for (int t = 0; t < e.nm; ++t) a += e.beta * link_alpha_[e.mem[t]] * area / srd_count_[e.mem[t]] * (*scalars)[static_cast<size_t>(e.mem[t])][q];
            L.mean[static_cast<size_t>(s)][q] = a / sum[0];
        }
        for (int q = 0; q < kNVar; ++q) L.Q[s][q] = sum[q] / e.vhat;
    }
    const auto nb_value = [&](int k) -> const State& {
        const int sk = srd_of_[k];
        return sk >= 0 ? L.Q[sk] : U[k];
    };
    // their limited gradients: no value at the members' positions leaves the range of the neighbourhoods round
#pragma omp parallel for schedule(static) if (ns >= kOmpMinHeavyWork)
    for (int s = 0; s < ns; ++s) {
        if (!grad_on[static_cast<size_t>(s)]) continue;
        const Srd& e = srd_[s];
        const State& Q = L.Q[s];
        State gx{}, gy{}, lo = Q, hi = Q;
        if (e.grad) {
            // a no-slip wall's momentum (the density of the neighbourhood times the rigid velocity at the wall point; zero for a fixed body) is
            // a value of the range: the cells' states alone gave the wall-side extremum a zero slope, a first-order cut
            // (not on a slip wall: the gas slides along it, and the wall's velocity is not the gas's there; with a wall law the gas slides too, but
            // its layer slows down towards the wall's velocity)
            if (of != SrdOf::Scalars && (no_slip() || opt_.slide)) {
                double uw[3] = {0.0, 0.0, 0.0};
                if (opt_.moving) body_.rigid_velocity(e.wp[0], e.wp[1], 0.0, uw[0], uw[1], uw[2]);
                for (int a = 0; a < 2; ++a) {
                    const double mw = Q[0] * uw[a];
                    lo[kMom[a]] = std::min(lo[kMom[a]], mw);
                    hi[kMom[a]] = std::max(hi[kMom[a]], mw);
                }
            }
            for (int t = 0; t < e.nk; ++t) {
                const State& Vk = nb_value(e.k[t]);
                for (int q = 0; q < kNVar; ++q) {
                    const double d = Vk[q] - Q[q];
                    gx[q] += e.w[t] * e.dx[t] * d;
                    gy[q] += e.w[t] * e.dy[t] * d;
                    lo[q] = std::min(lo[q], Vk[q]);
                    hi[q] = std::max(hi[q], Vk[q]);
                }
            }
            double px[9], py[9];
            pos(e.cell, px[0], py[0]);
            for (int t = 0; t < e.nm; ++t) pos(e.mem[t], px[t + 1], py[t + 1]);
            for (int q = 0; q < kNVar; ++q) {
                const double rx = gx[q], ry = gy[q];
                gx[q] = e.inv[0] * rx + e.inv[1] * ry;
                gy[q] = e.inv[1] * rx + e.inv[2] * ry;
                double phi = 1.0;
                for (int t = 0; t <= e.nm; ++t) {
                    const double d = gx[q] * (px[t] - e.x) + gy[q] * (py[t] - e.y);
                    if (d > 0.0) phi = std::min(phi, (hi[q] - Q[q]) / d);
                    else if (d < 0.0) phi = std::min(phi, (lo[q] - Q[q]) / d);
                }
                gx[q] *= phi;
                gy[q] *= phi;
            }
            if (of == SrdOf::States) {
                State change[9];
                for (int t = 0; t <= e.nm; ++t)
                    for (int q = 0; q < kNVar; ++q) change[t][q] = gx[q] * (px[t] - e.x) + gy[q] * (py[t] - e.y);
                const double scale = cut_positive_scale(fluid_, Q, change, e.nm + 1);
                for (int q = 0; q < kNVar; ++q) {
                    gx[q] *= scale;
                    gy[q] *= scale;
                }
            }
        }
        L.gx[s] = gx;
        L.gy[s] = gy;
    }
}

void CutWall2::srd_sums(const SrdLinear& L, const Field& U, const Field* scalars, const std::vector<char>& cell_on, const std::vector<char>& grad_on, std::vector<State>& sums,
                        std::vector<std::array<double, 2>>& carried) const {
    const int ns = static_cast<int>(srd_.size());
    const auto pos = [&](int c, double& x, double& y) {
        const std::array<double, 2> at = srd_place(c);
        x = at[0];
        y = at[1];
    };
    // every touched cell: alpha times its own neighbourhood's state at its position, plus beta / N times each other one's
    sums.resize(srd_touched_.size());
    carried.assign(scalars ? srd_touched_.size() : 0, {});
    const int nt = static_cast<int>(srd_touched_.size());
#pragma omp parallel for schedule(static) if (nt >= kOmpMinHeavyWork)
    for (int it = 0; it < nt; ++it) {
        const size_t t = static_cast<size_t>(it);
        if (!cell_on[t]) continue;
        const int c = srd_touched_[t];
        const int sc = srd_of_[c];
        State own = U[c];
        if (sc >= 0) {
            double x, y;
            pos(c, x, y);
            for (int q = 0; q < kNVar; ++q)
                own[q] = L.Q[sc][q] + L.gx[sc][q] * (x - srd_[sc].x) + L.gy[sc][q] * (y - srd_[sc].y);
        }
        for (int q = 0; q < kNVar; ++q) sums[t][q] = srd_alpha_[c] * own[q];
        for (size_t q = 0; q < (scalars ? 2u : 0u); ++q)
            carried[t][q] = srd_alpha_[c] * (sc >= 0 ? own[0] * L.mean[static_cast<size_t>(sc)][q] : (*scalars)[static_cast<size_t>(c)][q]);
    }
    // (what each neighbourhood gives in parallel, then the sums in their order: the same bits on any thread count)
    std::vector<size_t> first(static_cast<size_t>(ns) + 1, 0);
    for (int s = 0; s < ns; ++s) first[static_cast<size_t>(s) + 1] = first[static_cast<size_t>(s)] + static_cast<size_t>(srd_[s].nm);
    struct Share {
        State u;
        std::array<double, 2> t;
    };
    std::vector<Share> given(first.back());
#pragma omp parallel for schedule(static) if (ns >= kOmpMinHeavyWork)
    for (int s = 0; s < ns; ++s) {
        if (!grad_on[static_cast<size_t>(s)]) continue;
        const Srd& e = srd_[s];
        for (int t = 0; t < e.nm; ++t) {
            const int c = e.mem[t];
            if (!cell_on[static_cast<size_t>(srd_slot_[c])]) continue;
            double x, y;
            pos(c, x, y);
            const double wgt = e.beta / srd_count_[c];
            Share& to = given[first[static_cast<size_t>(s)] + static_cast<size_t>(t)];
            for (int q = 0; q < kNVar; ++q) to.u[q] = wgt * (L.Q[s][q] + L.gx[s][q] * (x - e.x) + L.gy[s][q] * (y - e.y));
            for (size_t q = 0; q < (scalars ? 2u : 0u); ++q)
                to.t[q] = wgt * (L.Q[s][0] + L.gx[s][0] * (x - e.x) + L.gy[s][0] * (y - e.y)) * L.mean[static_cast<size_t>(s)][q];
        }
    }
    for (int s = 0; s < ns; ++s) {
        if (!grad_on[static_cast<size_t>(s)]) continue;
        for (int t = 0; t < srd_[s].nm; ++t) {
            const size_t slot = static_cast<size_t>(srd_slot_[srd_[s].mem[t]]);
            if (!cell_on[slot]) continue;
            const Share& from = given[first[static_cast<size_t>(s)] + static_cast<size_t>(t)];
            for (int q = 0; q < kNVar; ++q) sums[slot][q] += from.u[q];
            for (size_t q = 0; q < (scalars ? 2u : 0u); ++q) carried[slot][q] += from.t[q];
        }
    }
}

void CutWall2::redistribute(Field& U, const Held& keep, Field* scalars) {
    if (srd_.empty()) return;
    std::vector<char> cell_on, grad_on, avg_on;
    srd_closure(keep, cell_on, grad_on, avg_on);
    srd_linear(SrdOf::States, U, scalars, grad_on, avg_on, srd_states_);
    std::vector<std::array<double, 2>> carried;
    srd_sums(srd_states_, U, scalars, cell_on, grad_on, srd_acc_, carried);
    for (size_t t = 0; t < srd_touched_.size(); ++t)
        if (cell_on[t]) U[srd_touched_[t]] = srd_acc_[t];
    if (scalars)
        for (size_t t = 0; t < srd_touched_.size(); ++t)
            if (cell_on[t]) std::copy(carried[t].begin(), carried[t].end(), (*scalars)[static_cast<size_t>(srd_touched_[t])].begin());
}

void CutWall2::redistribute_change(const Field& start, const Held& keep, Field* scalars, const Field* start_scalars) {
    if (srd_.empty()) return;
    if (start.size() != Ug_.size() || (scalars && (!start_scalars || start_scalars->size() != scalars->size())))
        throw std::logic_error("cut-cell wall: the states the stage began with are not those of its zone");
    const int ns = static_cast<int>(srd_.size()), nz = static_cast<int>(zone_.size());
    const double area = m_.cell_area(), p_inf = fluid_.type == EOS::Type::StiffenedGas ? fluid_.p_inf : 0.0;
    const auto pressure = [p_inf](const State& u) { return u[3] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / u[0] - p_inf; };   // (p + p_inf over gamma - 1)
    std::vector<char> cell_on, grad_on, avg_on;
    srd_closure(keep, cell_on, grad_on, avg_on);
    std::vector<char> cells = cell_on, grads = grad_on, avgs = avg_on;
    srd_widen(cells, grads, avgs);
    // the change of the stage, and the start with its redistributed change
    srd_D_.resize(Ug_.size());
#pragma omp parallel for schedule(static) if (nz >= kOmpMinCellWork)
    for (int t = 0; t < nz; ++t) {
        const size_t c = static_cast<size_t>(zone_[static_cast<size_t>(t)]);
        for (int q = 0; q < kNVar; ++q) srd_D_[c][q] = Ug_[c][q] - start[c][q];
    }
    std::vector<std::array<double, 2>> none;
    srd_linear(SrdOf::Change, srd_D_, nullptr, grads, avgs, srd_change_);
    srd_sums(srd_change_, srd_D_, nullptr, cells, grads, srd_acc_, none);
    for (size_t t = 0; t < srd_touched_.size(); ++t)
        if (cells[t])
            for (int q = 0; q < kNVar; ++q) srd_acc_[t][q] = start[static_cast<size_t>(srd_touched_[t])][q] + srd_acc_[t][q];
    std::vector<State> turb;   // rho k and rho omega of the touched cells
    if (scalars) {
        srd_DT_.resize(scalars->size());   // (its other variables stay zero)
#pragma omp parallel for schedule(static) if (nz >= kOmpMinCellWork)
        for (int t = 0; t < nz; ++t) {
            const size_t c = static_cast<size_t>(zone_[static_cast<size_t>(t)]);
            for (size_t q = 0; q < 2; ++q) srd_DT_[c][q] = (*scalars)[c][q] - (*start_scalars)[c][q];
        }
        srd_linear(SrdOf::Scalars, srd_DT_, nullptr, grad_on, avg_on, srd_scalars_);
        srd_sums(srd_scalars_, srd_DT_, nullptr, cell_on, grad_on, turb, none);
        for (size_t t = 0; t < srd_touched_.size(); ++t)
            if (cell_on[t])
                for (size_t q = 0; q < 2; ++q) turb[t][q] = (*start_scalars)[static_cast<size_t>(srd_touched_[t])][q] + turb[t][q];
    }
    // the neighbourhoods it leaves with a nearly empty cell
    std::vector<char> low(static_cast<size_t>(ns), 0);
#pragma omp parallel for schedule(static) if (ns >= kOmpMinHeavyWork)
    for (int s = 0; s < ns; ++s) {
        if (!grad_on[static_cast<size_t>(s)]) continue;
        const Srd& e = srd_[static_cast<size_t>(s)];
        State Q;
        const double vc = srd_alpha_[e.cell] * link_alpha_[e.cell] * area;
        for (int q = 0; q < kNVar; ++q) Q[q] = vc * Ug_[static_cast<size_t>(e.cell)][q];
        for (int t = 0; t < e.nm; ++t) {
            const double v = e.beta * link_alpha_[e.mem[t]] * area / srd_count_[e.mem[t]];
            for (int q = 0; q < kNVar; ++q) Q[q] += v * Ug_[static_cast<size_t>(e.mem[t])][q];
        }
        for (int q = 0; q < kNVar; ++q) Q[q] /= e.vhat;
        const double least_rho = kCutPositiveMargin * Q[0], least_p = kCutPositiveMargin * pressure(Q);
        for (int t = -1; t < e.nm; ++t) {
            const State& u = srd_acc_[static_cast<size_t>(srd_slot_[static_cast<size_t>(t < 0 ? e.cell : e.mem[t])])];
            if (!(u[0] > least_rho) || !(pressure(u) > least_p)) low[static_cast<size_t>(s)] = 1;
        }
    }
    num_whole_ = static_cast<int>(std::count(low.begin(), low.end(), 1));
    if (num_whole_ > 0) {   // their exchange of the change taken back, that of the whole states in its place
        std::vector<char> low_avg(static_cast<size_t>(ns), 0);
        srd_averages(low, low_avg);
        srd_linear(SrdOf::States, Ug_, scalars, low, low_avg, srd_states_);
        for (int s = 0; s < ns; ++s) {
            if (!low[static_cast<size_t>(s)]) continue;
            const Srd& e = srd_[static_cast<size_t>(s)];
            for (int t = -1; t < e.nm; ++t) {
                const int c = t < 0 ? e.cell : e.mem[t];
                const size_t slot = static_cast<size_t>(srd_slot_[static_cast<size_t>(c)]);
                if (!cell_on[slot]) continue;
                const double w = t < 0 ? srd_alpha_[c] : e.beta / srd_count_[c];
                const std::array<double, 2> x = srd_place(c);
                const auto value = [&](const SrdLinear& L, int q) {
                    return L.Q[static_cast<size_t>(s)][q] + L.gx[static_cast<size_t>(s)][q] * (x[0] - e.x) + L.gy[static_cast<size_t>(s)][q] * (x[1] - e.y);
                };
                for (int q = 0; q < kNVar; ++q)
                    srd_acc_[slot][q] += w * (value(srd_states_, q) - Ug_[static_cast<size_t>(c)][q]) - w * (value(srd_change_, q) - srd_D_[static_cast<size_t>(c)][q]);
                for (int q = 0; q < (scalars ? 2 : 0); ++q)
                    turb[slot][q] += w * (value(srd_states_, 0) * srd_states_.mean[static_cast<size_t>(s)][static_cast<size_t>(q)] - (*scalars)[static_cast<size_t>(c)][q]) -
                                     w * (value(srd_scalars_, q) - srd_DT_[static_cast<size_t>(c)][q]);
            }
        }
    }
    for (size_t t = 0; t < srd_touched_.size(); ++t) {
        if (!cell_on[t]) continue;
        const size_t c = static_cast<size_t>(srd_touched_[t]);
        Ug_[c] = srd_acc_[t];
        if (scalars) std::copy_n(turb[t].begin(), 2, (*scalars)[c].begin());
    }
}

void CutWall2::keep_residuals(const Held& held, const CellRead& R_of) {
    Rpre_.resize(band_.size());
    for (size_t k = 0; k < band_.size(); ++k)
        if (held(band_[k].cell)) Rpre_[k] = R_of(band_[k].cell);
}

double CutWall2::viscous(const NavierStokes& ns, const OrdinaryViscous& ordinary, const Held& held, const CellWrite& set_R) {
    const CutGeometry& g = *g_;
    const Mesh& m = m_;
    const Field& U = Ug_;
    const int nx = m.nx, nb = static_cast<int>(band_.size());
    const double dx = m.dx, dy = m.dy, area = m.cell_area();
    const double mu = ns.mu(), k_cond = fluid_.transport_law().thermal_conductivity(mu, ns.prandtl());
    Rv_.assign(band_.size(), State{});
    // the sweep's cell quantities (NavierStokes::viscous_residual_rows, scalar cells, the same operations): u, v, T and the velocity
    // gradients from the central differences of the conserved states
    struct Kq {
        double u, v, T, dudx, dudy, dvdx, dvdy;
    };
    const auto kq = [&](int c) {
        const State w = fluid_.cons_to_prim(U[c]);
        const double rho = w[0], u = w[1], v = w[2];
        const State &pe = U[c + 1], &pw = U[c - 1], &pn = U[c + nx], &ps = U[c - nx];
        const double drx = (pe[0] - pw[0]) / (2.0 * dx), dry = (pn[0] - ps[0]) / (2.0 * dy);
        const double gx1 = (pe[1] - pw[1]) / (2.0 * dx), gy1 = (pn[1] - ps[1]) / (2.0 * dy);
        const double gx2 = (pe[2] - pw[2]) / (2.0 * dx), gy2 = (pn[2] - ps[2]) / (2.0 * dy);
        return Kq{u, v, w[3] / rho, (gx1 - u * drx) / rho, (gy1 - u * dry) / rho, (gx2 - v * drx) / rho, (gy2 - v * dry) / rho};
    };
    // the sweep's flux of an interior x-face (left cell a, right cell b) or y-face (bottom a, top b), as the sweep computes it
    const auto sweep_flux = [&](int a, int b, bool xface) -> State {
        const Kq A = kq(a), B = kq(b);
        const double u_f = 0.5 * (A.u + B.u), v_f = 0.5 * (A.v + B.v);
        if (xface) {
            const double du_dx = (B.u - A.u) / dx, dv_dx = (B.v - A.v) / dx, dT_dx = (B.T - A.T) / dx;
            const double du_dy = 0.5 * (A.dudy + B.dudy), dv_dy = 0.5 * (A.dvdy + B.dvdy);
            const double tau_xx = mu * (kMuDiag * du_dx - kMuOff * dv_dy), tau_xy = mu * (du_dy + dv_dx), q_x = -k_cond * dT_dx;
            return {0.0, tau_xx * dy, tau_xy * dy, (u_f * tau_xx + v_f * tau_xy - q_x) * dy, 0.0};
        }
        const double dv_dy = (B.v - A.v) / dy, du_dy = (B.u - A.u) / dy, dT_dy = (B.T - A.T) / dy;
        const double du_dx = 0.5 * (A.dudx + B.dudx), dv_dx = 0.5 * (A.dvdx + B.dvdx);
        const double tau_yy = mu * (kMuDiag * dv_dy - kMuOff * du_dx), tau_yx = mu * (du_dy + dv_dx), q_y = -k_cond * dT_dy;
        return {0.0, tau_yx * dx, tau_yy * dx, (u_f * tau_yx + v_f * tau_yy - q_y) * dx, 0.0};
    };
    // a band cell's fit of u, v (0, 1: quadratic where the cell has one, H = 0 otherwise): the value at a point, and with T = p / rho (2:
    // linear) the gradient. The fit preserves the cell's average, so its value at the position is the average minus H:M / 2.
    const auto value = [&](int k, int q, double x, double y) {
        const BandCell& b = band_[k];
        const State& W = W_[k];
        const double rx = x - b.x, ry = y - b.y;
        const double* H = &H_[k][3 * q];
        return W[q + 1] + ugx_[k][q + 1] * rx + ugy_[k][q + 1] * ry +
               0.5 * (H[0] * (rx * rx - b.M[0]) + 2.0 * H[1] * (rx * ry - b.M[1]) + H[2] * (ry * ry - b.M[2]));
    };
    const auto gradient = [&](int k, int q, double x, double y, double& gx, double& gy) {
        const BandCell& b = band_[k];
        if (q == 2) {
            gx = vp_[k].Tx;
            gy = vp_[k].Ty;
            return;
        }
        const double* H = &H_[k][3 * q];
        const double rx = x - b.x, ry = y - b.y;
        gx = ugx_[k][q + 1] + H[0] * rx + H[1] * ry;
        gy = ugy_[k][q + 1] + H[1] * rx + H[2] * ry;
    };
    // a face between two band cells (a: left / bottom, b: right / top), at its wetted midpoint (x, y), per unit length: the face values
    // are the mean of the two fits there; the face gradient is the mean of the two fits' gradients at the midpoint of the segment between
    // the two positions, its component along the segment replaced by the difference of the two fits' values at their positions (exact for a
    // quadratic), then carried to the face point with the mean H
    if (opt_.slide && (!shear_ || !eddy_)) throw std::logic_error("CutWall2: a sliding wall needs set_shear");
    vp_.resize(band_.size());
#pragma omp parallel for schedule(static) if (nb >= kOmpMinCellWork)
    for (int k = 0; k < nb; ++k) {
        if (!on(k)) {
            constexpr double nan = std::numeric_limits<double>::quiet_NaN();
            if (poison_) vp_[k] = {nan, nan, nan, nan, nan, nan};
            continue;
        }
        const State& W = W_[k];
        const double T = W[3] / W[0];
        vp_[k] = {T, (ugx_[k][3] - T * ugx_[k][0]) / W[0], (ugy_[k][3] - T * ugy_[k][0]) / W[0], value(k, 0, band_[k].x, band_[k].y), value(k, 1, band_[k].x, band_[k].y),
                  opt_.slide ? eddy_(band_[k].cell) : 0.0};
    }
    const double mu_gas = mu, k_gas = k_cond;
    const auto band_flux = [&](int ka, int kb, bool xface, double x, double y) -> State {
        const double mu_t = opt_.slide ? 0.5 * (vp_[ka].mu_t + vp_[kb].mu_t) : 0.0;
        const double mu = opt_.slide ? mu_gas + mu_t : mu_gas, k_cond = opt_.slide ? k_gas + eddy_heat_ * mu_t : k_gas;
        const BandCell &A = band_[ka], &B = band_[kb];
        const double u_f = 0.5 * (value(ka, 0, x, y) + value(kb, 0, x, y));
        const double v_f = 0.5 * (value(ka, 1, x, y) + value(kb, 1, x, y));
        const double ex0 = B.x - A.x, ey0 = B.y - A.y, len = std::hypot(ex0, ey0), ex = ex0 / len, ey = ey0 / len;
        const double sx = 0.5 * (A.x + B.x), sy = 0.5 * (A.y + B.y);
        const auto grad = [&](int q, double& gx, double& gy) {
            double ax, ay, bx, by;
            gradient(ka, q, sx, sy, ax, ay);
            gradient(kb, q, sx, sy, bx, by);
            const double mx = 0.5 * (ax + bx), my = 0.5 * (ay + by);
            const double own = q == 0 ? vp_[kb].u - vp_[ka].u : q == 1 ? vp_[kb].v - vp_[ka].v : vp_[kb].T - vp_[ka].T;
            const double corr = own / len - (mx * ex + my * ey);
            gx = mx + corr * ex;
            gy = my + corr * ey;
            if (q < 2) {
                const double *Ha = &H_[ka][3 * q], *Hb = &H_[kb][3 * q];
                gx += 0.5 * (Ha[0] + Hb[0]) * (x - sx) + 0.5 * (Ha[1] + Hb[1]) * (y - sy);
                gy += 0.5 * (Ha[1] + Hb[1]) * (x - sx) + 0.5 * (Ha[2] + Hb[2]) * (y - sy);
            }
        };
        double ux, uy, vx, vy, Tx, Ty;
        grad(0, ux, uy);
        grad(1, vx, vy);
        grad(2, Tx, Ty);
        if (xface) {
            const double tau_xx = mu * (kMuDiag * ux - kMuOff * vy), tau_xy = mu * (uy + vx);
            return {0.0, tau_xx, tau_xy, u_f * tau_xx + v_f * tau_xy + k_cond * Tx, 0.0};
        }
        const double tau_yy = mu * (kMuDiag * vy - kMuOff * ux), tau_yx = mu * (uy + vx);
        return {0.0, tau_yx, tau_yy, u_f * tau_yx + v_f * tau_yy + k_cond * Ty, 0.0};
    };
    // every face of a band cell: a band-band face once (from the cell on its left / bottom), a face shared with an ordinary cell with
    // the sweep's flux (which the ordinary cell received); each flux enters with + on the left / bottom cell, - on the other. The fluxes
    // first, per band cell and side (the ordinary ones with their sign; a rank's share: the faces of the cells it holds)
    const bool share = !active_.empty();
    vface_.resize(4 * band_.size());
    vface_on_.assign(4 * band_.size(), 0);
#pragma omp parallel for schedule(static) if (nb >= kOmpMinHeavyWork)
    for (int k = 0; k < nb; ++k) {
        const int c = band_[k].cell, i = c % nx, j = c / nx;
        const bool mine = !share || held(c);
        const int fs[4] = {m.xface(i, j), m.xface(i + 1, j), m.yface(i, j), m.yface(i, j + 1)};
        const int ns4[4] = {c - 1, c + 1, c - nx, c + nx};
        for (int s = 0; s < 4; ++s) {
            const int f = fs[s], n = ns4[s];
            if (!(g.beta[f] > 0.0)) continue;
            // inside a sliver's control volume (a sliver and its root, or two slivers of one root): no flux (it would cancel)
            if (link_[c] == n || link_[n] == c || (link_[c] >= 0 && link_[c] == link_[n])) continue;
            const bool xface = s < 2, upper = s == 1 || s == 3;   // upper: the cell is on the left / bottom of the face
            const int kn = band_of_[n];
            const double sign = upper ? 1.0 : -1.0;
            if (kn < 0) {
                if (!mine) continue;
                const State F = ordinary ? (upper ? ordinary(c, n, xface) : ordinary(n, c, xface))
                                         : (upper ? sweep_flux(c, n, xface) : sweep_flux(n, c, xface));
                for (int q = 0; q < kNVar; ++q) vface_[4 * k + s][q] = sign * F[q];
                vface_on_[4 * k + s] = 1;
                continue;
            }
            if (!upper) continue;   // computed from the other cell
            if (!mine && !held(n)) continue;
            double x, y;
            if (xface) {
                x = m.x0 + (i + g.i0 + 1) * dx;
                y = m.y0 + (j + g.j0 + g.face_mid[f]) * dy;
            } else {
                x = m.x0 + (i + g.i0 + g.face_mid[f]) * dx;
                y = m.y0 + (j + g.j0 + 1) * dy;
            }
            const State F = band_flux(k, kn, xface, x, y);
            const double len = g.beta[f] * (xface ? dy : dx);
            for (int q = 0; q < kNVar; ++q) vface_[4 * k + s][q] = F[q] * len;
            vface_on_[4 * k + s] = 1;
        }
    }
    // then each band cell's sum, in the order of the band cells (ascending) and of their sides: the fluxes of the band cells below and on
    // the left come first, its own four sides after them (the same bits on any thread count and any share)
#pragma omp parallel for schedule(static) if (nb >= kOmpMinCellWork)
    for (int k = 0; k < nb; ++k) {
        const int c = band_[k].cell, below = band_of_[c - nx], left = band_of_[c - 1];
        State& r = Rv_[k];
        for (const int t : {below >= 0 ? 4 * below + 3 : -1, left >= 0 ? 4 * left + 1 : -1})
            if (t >= 0 && vface_on_[t])
                for (int q = 0; q < kNVar; ++q) r[q] -= vface_[t][q];
        for (int t = 4 * k; t < 4 * k + 4; ++t)
            if (vface_on_[t])
                for (int q = 0; q < kNVar; ++q) r[q] += vface_[t][q];
    }
    // the wall of each cut cell: the stress of its no-slip fit at the wall midpoint on the wall vector (out of the fluid); an adiabatic wall
    // conducts no heat, and a static one does no work, so the energy is untouched (a moving one: the stress times the wall velocity). The
    // force of the fluid on the body is minus it.
    double fx = 0.0, fy = 0.0, mz = 0.0, S = 0.0;
    const double L = step_length_2d(dx, dy), inv_h2 = inv_h2_2d(dx, dy);
    // per cut cell its wall traction and speed bound (a rank's share: those it holds, the others gathered), then the sums in their order
    std::vector<double> txs(g.cut.size(), 0.0), tys(g.cut.size(), 0.0), vss(g.cut.size(), 0.0);
    const int ncut = static_cast<int>(g.cut.size());
#pragma omp parallel for schedule(static) if (ncut >= (opt_.slide ? kOmpMinHeavyWork : kOmpMinCellWork))   // (the wall law is an iteration)
    for (int ic = 0; ic < ncut; ++ic) {
        const size_t kc = static_cast<size_t>(ic);
        const int c = g.cut[kc], k = band_of_[c];
        if (share && !held(c)) continue;
        double ux, uy, vx, vy;   // the fit's velocity gradient at the wall midpoint
        gradient(k, 0, g.wall_mid[kc][0], g.wall_mid[kc][1], ux, uy);
        gradient(k, 1, g.wall_mid[kc][0], g.wall_mid[kc][1], vx, vy);
        const double wx = g.wall_vec[kc][0], wy = g.wall_vec[kc][1];
        const double tau_xx = mu * (kMuDiag * ux - kMuOff * vy), tau_yy = mu * (kMuDiag * vy - kMuOff * ux), tau_xy = mu * (uy + vx);
        double tx = tau_xx * wx + tau_xy * wy, ty = tau_xy * wx + tau_yy * wy, mu_t = 0.0, drag = 0.0;
        if (opt_.slide) {   // the wall law's shear on the wall's length, against the velocity it was read from
            const Shear s = shear_(ic);
            const double speed = std::hypot(s.u, s.v), len = std::hypot(wx, wy);
            drag = speed > 0.0 ? s.tau / speed * len : 0.0;
            tx = -drag * s.u;
            ty = -drag * s.v;
            mu_t = vp_[k].mu_t;
        }
        Rv_[k][1] += tx;
        Rv_[k][2] += ty;
        if (opt_.moving) {   // a moving wall's shear does work on the fluid (no heat: adiabatic)
            double uw, vw, ww;
            body_.rigid_velocity(g.wall_mid[kc][0], g.wall_mid[kc][1], 0.0, uw, vw, ww);
            Rv_[k][3] += tx * uw + ty * vw;
        }
        txs[kc] = tx;
        tys[kc] = ty;
        // the time step: a cut cell that is not redistributed has a smaller area, its viscous eigenvalue grows as 1 / alpha; a small one
        // takes the step of a whole cell (the weighted state redistribution holds it), a linked sliver that of its control volume (its master's,
        // with the sliver's fluid)
        if (srd_of_[c] < 0 && link_[c] < 0 && link_alpha_[c] < 1.0) {
            const State& W = W_[k];
            double v = std::max(std::abs(W[1]), std::abs(W[2]));
            if (opt_.moving) {   // relative to the wall too, as in the convective bound (a circle: its translation)
                double uw = body_.pose().u, vw = body_.pose().v, ww = 0.0;
                if (!opt_.round) body_.rigid_velocity(g.wall_mid[kc][0], g.wall_mid[kc][1], 0.0, uw, vw, ww);
                v = std::max({v, std::abs(W[1] - uw), std::abs(W[2] - vw)});
            }
            const double s = viscous_speed_bound(v, fluid_.sound_speed(W[3], W[0]), L, inv_h2,
                                                 viscous_nu_eff(opt_.slide ? mu + mu_t : mu, opt_.slide ? k_cond + eddy_heat_ * mu_t : k_cond, fluid_.gamma, W[0]));
            vss[kc] = s / link_alpha_[c];
            if (opt_.slide) vss[kc] += 2.0 * L * drag / (W[0] * link_alpha_[c] * area);
        }
    }
    if (share) {
        std::vector<double> mine, all;
        for (size_t kc = 0; kc < g.cut.size(); ++kc)
            if (held(g.cut[kc])) mine.insert(mine.end(), {static_cast<double>(kc), txs[kc], tys[kc], vss[kc]});
        gather_(mine, all);
        if (all.size() != 4 * g.cut.size()) throw std::logic_error("cut-cell wall: the ranks do not hold every cut cell once");
        for (size_t r = 0; r < all.size(); r += 4) {
            const size_t kc = static_cast<size_t>(all[r]);
            txs[kc] = all[r + 1];
            tys[kc] = all[r + 2];
            vss[kc] = all[r + 3];
        }
    }
    for (size_t kc = 0; kc < g.cut.size(); ++kc) {
        const double tx = txs[kc], ty = tys[kc];
        if (opt_.moving) {
            double uw, vw, ww;
            body_.rigid_velocity(g.wall_mid[kc][0], g.wall_mid[kc][1], 0.0, uw, vw, ww);
            power_ += tx * uw + ty * vw;
        }
        fx -= tx;
        fy -= ty;
        mz -= (g.wall_mid[kc][0] - opt_.cx) * ty - (g.wall_mid[kc][1] - opt_.cy) * tx;
        S = std::max(S, vss[kc]);
    }
#pragma omp parallel for schedule(static) if (nb >= kOmpMinCellWork)
    for (int k = 0; k < nb; ++k) {
        const int c = band_[k].cell;
        if (!held(c)) continue;
        const double vol = g.alpha[c] * area;
        State r;
        for (int q = 0; q < kNVar; ++q) r[q] = Rpre_[k][q] + Rv_[k][q] / vol;
        set_R(c, r);
    }
    loads_[0] += fx;
    loads_[1] += fy;
    loads_[2] += mz;
    return S;
}
void CutWall2::implicit_setup(const NavierStokes& ns, const Held& held_in) {
    imp_.clear();
    imp_ready_ = true;
    if (!no_slip() || srd_.empty()) return;   // (sliding: the shear does not come from the cell itself; srd_ is the same on every rank: all of them leave together)
    const Held held = held_in ? held_in : Held([](int) { return true; });
    const int nx = m_.nx, n = m_.num_cells();
    std::vector<int> cells;
    for (const Srd& e : srd_)
        if (link_alpha_[e.cell] == g_->alpha[e.cell] && band_of_[e.cell] >= 0 && held(e.cell)) cells.push_back(e.cell);
    const std::array<double, 3> saved_loads = loads_;
    const double saved_power = power_;
    const Field saved_states = Ug_;
    const State rest = fluid_.prim_to_cons({1.0, 0.0, 0.0, 1.0, 0.0});
    const State zero{};
    std::vector<State> base(static_cast<size_t>(n)), out(static_cast<size_t>(n));
    // each pass runs for the small cells of one colour (nine colours of cells three apart) with the share of what those cells read; the
    // traction gather returns zeros for the cut cells it does not hold
    const std::vector<char> saved_active = active_;
    const CutGather saved_gather = gather_;
    const bool saved_poison = poison_;
    const size_t ncut = g_->cut.size();
    gather_ = [ncut](const std::vector<double>& mine, std::vector<double>& all) {
        all.assign(4 * ncut, 0.0);
        for (size_t k = 0; k < ncut; ++k) all[4 * k] = static_cast<double>(k);
        for (size_t k = 0; k + 3 < mine.size(); k += 4) {
            const size_t kc = static_cast<size_t>(mine[k]);
            for (size_t q = 0; q < 4; ++q) all[4 * kc + q] = mine[k + q];
        }
    };
    poison_ = false;
    std::vector<std::vector<int>> colour_cells(9), group(9);   // the cells of each colour, and the small cells (index in cells) of each
    for (int c = 0; c < n; ++c) colour_cells[static_cast<size_t>(c / nx % 3 * 3 + c % nx % 3)].push_back(c);
    std::vector<ImplicitCell> found(cells.size());
    std::vector<char> in_group(static_cast<size_t>(n), 0), small(static_cast<size_t>(n), 0);
    for (size_t t = 0; t < cells.size(); ++t) {
        found[t].cell = cells[t];
        small[static_cast<size_t>(cells[t])] = 1;
        group[static_cast<size_t>(cells[t] / nx % 3 * 3 + cells[t] % nx % 3)].push_back(static_cast<int>(t));
    }
    const auto run = [&](const Held& hc, std::vector<State>& res) {
        active_ = share_of(hc, [](int) { return false; });
        fit();
        keep_residuals(hc, [&](int) -> const State& { return zero; });
        viscous(ns, OrdinaryViscous{}, hc, [&](int c, const State& r) { res[static_cast<size_t>(c)] = r; });
    };
    Ug_.assign(static_cast<size_t>(n), rest);
    run([&](int c) { return small[static_cast<size_t>(c)] != 0; }, base);   // (a moving wall's velocity is a constant part of the residual)
    for (int k = 0; k < 9; ++k) {
        if (group[static_cast<size_t>(k)].empty()) continue;
        for (const int t : group[static_cast<size_t>(k)]) in_group[static_cast<size_t>(found[static_cast<size_t>(t)].cell)] = 1;
        const Held hc = [&](int c) { return in_group[static_cast<size_t>(c)] != 0; };
        for (int a = 0; a < 2; ++a) {
            for (const int c : colour_cells[static_cast<size_t>(k)]) Ug_[static_cast<size_t>(c)][static_cast<size_t>(1 + a)] = 1.0;
            run(hc, out);
            for (const int c : colour_cells[static_cast<size_t>(k)]) Ug_[static_cast<size_t>(c)][static_cast<size_t>(1 + a)] = 0.0;
            for (const int t : group[static_cast<size_t>(k)]) {
                const int c = found[static_cast<size_t>(t)].cell;
                found[static_cast<size_t>(t)].d[a] = std::min(0.0, out[static_cast<size_t>(c)][static_cast<size_t>(1 + a)] - base[static_cast<size_t>(c)][static_cast<size_t>(1 + a)]);
            }
        }
        for (const int t : group[static_cast<size_t>(k)]) in_group[static_cast<size_t>(found[static_cast<size_t>(t)].cell)] = 0;
    }
    active_ = saved_active;
    gather_ = saved_gather;
    poison_ = saved_poison;
    for (const ImplicitCell& e : found)
        if (e.d[0] < 0.0 || e.d[1] < 0.0) imp_.push_back(e);
    loads_ = saved_loads;
    power_ = saved_power;
    Ug_ = saved_states;
}

CutRemapCount cut_remap(const Mesh& m, const CutGeometry& a, const CutGeometry& b, Field& U, const std::vector<std::pair<int, State>>* extra,
                        const std::vector<CutOrphanVolume>* orphans) {
    const int nx = m.nx, ny = m.ny, n = m.num_cells();
    if (static_cast<int>(a.alpha.size()) != n || static_cast<int>(b.alpha.size()) != n || a.i0 != b.i0 || a.j0 != b.j0)
        throw std::invalid_argument("cut_remap: the two geometries are not on the same window");
    const double area = m.cell_area();
    CutRemapCount cnt;
    // the amount of every cell involved: its old fluid volume times its state, plus what it receives (ascending cell order throughout)
    std::map<int, State> amount;
    const auto amt = [&](int c) -> State& {
        auto it = amount.find(c);
        if (it == amount.end()) {
            State s{};
            const double v = a.alpha[static_cast<size_t>(c)] * area;
            if (v > 0.0)   // (a cell of the body holds no amount, whatever its state)
                for (int q = 0; q < kNVar; ++q) s[q] = v * U[static_cast<size_t>(c)][q];
            it = amount.emplace(c, s).first;
        }
        return it->second;
    };
    // the four neighbours across a face (left, right, bottom, top) and their faces, and the four diagonal ones
    const auto across = [&](int c, int e, int& f) {
        const int i = c % nx, j = c / nx;
        switch (e) {
        case 0: f = m.xface(i, j); return i > 0 ? c - 1 : -1;
        case 1: f = m.xface(i + 1, j); return i < nx - 1 ? c + 1 : -1;
        case 2: f = m.yface(i, j); return j > 0 ? c - nx : -1;
        default: f = m.yface(i, j + 1); return j < ny - 1 ? c + nx : -1;
        }
    };
    const auto diagonal = [&](int c, int e) {
        const int i = c % nx + (e & 1 ? 1 : -1), j = c / nx + (e & 2 ? 1 : -1);
        return i >= 0 && i < nx && j >= 0 && j < ny ? m.cell(i, j) : -1;
    };
    // the partner of a cell: across its most wetted face (apertures of `ga`) a cell with fluid at `to` (old_fluid: and at `from` too), else
    // the diagonal neighbour with the most fluid in `gd`
    const auto partner = [&](int c, const CutGeometry& ga, const CutGeometry& gd, bool old_fluid) {
        int best = -1;
        double bb = -1.0;
        for (int e = 0; e < 4; ++e) {
            int f = 0;
            const int nb = across(c, e, f);
            if (nb < 0 || !(b.alpha[static_cast<size_t>(nb)] > 0.0) || (old_fluid && !(a.alpha[static_cast<size_t>(nb)] > 0.0))) continue;
            if (ga.beta[static_cast<size_t>(f)] > bb) {
                bb = ga.beta[static_cast<size_t>(f)];
                best = nb;
            }
        }
        if (best >= 0) return best;
        double ba = 0.0;
        for (int e = 0; e < 4; ++e) {
            const int nb = diagonal(c, e);
            if (nb < 0 || !(b.alpha[static_cast<size_t>(nb)] > 0.0) || (old_fluid && !(a.alpha[static_cast<size_t>(nb)] > 0.0))) continue;
            if (gd.alpha[static_cast<size_t>(nb)] > ba) {
                ba = gd.alpha[static_cast<size_t>(nb)];
                best = nb;
            }
        }
        return best;
    };
    std::vector<int> changed;
    for (int c = 0; c < n; ++c)
        if (a.alpha[static_cast<size_t>(c)] != b.alpha[static_cast<size_t>(c)]) changed.push_back(c);
    cnt.changed = static_cast<int>(changed.size());
    std::vector<char> receives(static_cast<size_t>(n), 0);
    if (extra)
        for (const auto& e : *extra) {
            State& s = amt(e.first);
            for (int q = 0; q < kNVar; ++q) s[q] += e.second[q];
            receives[static_cast<size_t>(e.first)] = 1;
        }
    // uncovered cells: pooled with a donor that had fluid
    std::map<int, std::vector<int>> pools;
    std::vector<char> pooled(static_cast<size_t>(n), 0);
    for (const int c : changed) {
        if (a.alpha[static_cast<size_t>(c)] > 0.0 || !(b.alpha[static_cast<size_t>(c)] > 0.0)) continue;
        const int d = partner(c, b, a, true);
        if (d < 0) throw std::runtime_error("the cut-cell wall: a cell the moving body uncovered has no fluid neighbour (the body travelled too far in a step)");
        pools[d].push_back(c);
        pooled[static_cast<size_t>(c)] = 1;
        ++cnt.uncovered;
    }
    // the swept volumes between two cells without fluid at `from`: exchanged with the state of a donor (the pools depend on the geometries only)
    if (orphans) {
        std::map<int, int> donor;
        for (const auto& pl : pools)
            for (const int c : pl.second) donor[c] = pl.first;
        for (const CutOrphanVolume& o : *orphans) {
            auto it = donor.find(o.give);
            if (it == donor.end()) it = donor.find(o.gain);
            if (it == donor.end()) continue;   // (neither cell is fluid at `to`: the volume only passed through)
            const State& src = U[static_cast<size_t>(it->second)];
            State& gain = amt(o.gain);
            State& give = amt(o.give);   // (references into a map stay valid)
            for (int q = 0; q < kNVar; ++q) {
                const double t = src[q] * o.volume;
                gain[q] += t;
                give[q] -= t;
            }
            receives[static_cast<size_t>(o.gain)] = 1;
            receives[static_cast<size_t>(o.give)] = 1;
        }
    }
    // covered cells (and a cell without fluid that was given an amount) give their amount to a cell that stays fluid
    std::vector<int> givers;
    for (const auto& kv : amount)
        if (!(b.alpha[static_cast<size_t>(kv.first)] > 0.0)) givers.push_back(kv.first);
    for (const int c : changed)
        if (a.alpha[static_cast<size_t>(c)] > 0.0 && !(b.alpha[static_cast<size_t>(c)] > 0.0) && !amount.count(c)) givers.push_back(c);
    std::sort(givers.begin(), givers.end());
    for (const int c : givers) {
        const int r = partner(c, a, b, false);
        if (r < 0) throw std::runtime_error("the cut-cell wall: a cell the moving body covered has no fluid neighbour (the body travelled too far in a step)");
        const State give = amt(c);
        State& to = amt(r);
        for (int q = 0; q < kNVar; ++q) to[q] += give[q];
        amt(c) = State{};
        receives[static_cast<size_t>(r)] = 1;
        if (a.alpha[static_cast<size_t>(c)] > 0.0) ++cnt.covered;
    }
    for (const int c : changed)   // every cell whose fluid changed has an amount (in ascending order: the map's)
        if (b.alpha[static_cast<size_t>(c)] > 0.0) amt(c);
    // the new states: the pools, then every other cell whose fluid changed or that received an amount
    for (const auto& pl : pools) {
        State tot = amt(pl.first);
        double vol = b.alpha[static_cast<size_t>(pl.first)];
        for (const int c : pl.second) {
            const State& s = amt(c);
            for (int q = 0; q < kNVar; ++q) tot[q] += s[q];
            vol += b.alpha[static_cast<size_t>(c)];
        }
        const double inv = 1.0 / (vol * area);
        State st;
        for (int q = 0; q < kNVar; ++q) st[q] = tot[q] * inv;
        U[static_cast<size_t>(pl.first)] = st;
        for (const int c : pl.second) U[static_cast<size_t>(c)] = st;
    }
    for (const auto& kv : amount) {
        const int c = kv.first;
        if (!(b.alpha[static_cast<size_t>(c)] > 0.0) || pooled[static_cast<size_t>(c)] || pools.count(c)) continue;
        if (a.alpha[static_cast<size_t>(c)] == b.alpha[static_cast<size_t>(c)] && !receives[static_cast<size_t>(c)]) continue;
        const double vol = b.alpha[static_cast<size_t>(c)] * area;
        for (int q = 0; q < kNVar; ++q) U[static_cast<size_t>(c)][q] = kv.second[q] / vol;
    }
    return cnt;
}

CutWall2::CutWall2(const Mesh& wm, std::shared_ptr<const CutGeometry> g, const ImmersedBoundary& body, const EOS& fluid,
                   const RiemannSolver& riemann, const Options& opt)
    : m_(wm), g_(std::move(g)), body_(body), fluid_(fluid), riemann_(riemann), opt_(opt) {
    if (static_cast<int>(g_->alpha.size()) != m_.num_cells()) throw std::invalid_argument("CutWall2: the geometry is not the window's");
    link_setup();
    band_setup();
    srd_setup();
    if (opt_.slide) sample_setup();
    zone_setup();
}

std::vector<char> CutWall2::share_of(const Held& held, const std::function<bool(int face)>& needed) const {
    const CutGeometry& g = *g_;
    const Mesh& m = m_;
    const int nx = m.nx, ny = m.ny, nb = static_cast<int>(band_.size());
    std::vector<char> on(band_.size(), 0);
    for (int k = 0; k < nb; ++k) {
        const int c = band_[k].cell, i = c % nx, j = c / nx;
        if (held(c)) on[static_cast<size_t>(k)] = 1;
        const int fs[4] = {m.xface(i, j), m.xface(i + 1, j), m.yface(i, j), m.yface(i, j + 1)};
        const int nbs[4] = {i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1};
        for (int s = 0; s < 4; ++s) {
            if (!(g.beta[fs[s]] > 0.0) || nbs[s] < 0) continue;
            if (needed(fs[s])) on[static_cast<size_t>(k)] = 1;   // reconstruct writes its side of a face this rank computes
            // the viscous faces between two band cells: a held cell's partner
            const int kn = band_of_[nbs[s]];
            if (kn >= 0 && held(band_[kn].cell)) on[static_cast<size_t>(k)] = 1;
        }
    }
    for (int k = 0; k < nb; ++k) {   // a sliver takes its master's fit
        const int r = link_[band_[k].cell];
        if (on[static_cast<size_t>(k)] && r >= 0) on[static_cast<size_t>(band_of_[r])] = 1;
    }
    return on;
}

void CutWall2::set_share(std::vector<char> active, CutGather gather) {
    if (!active.empty() && active.size() != band_.size()) throw std::invalid_argument("CutWall2::set_share: one flag per band cell");
    active_ = std::move(active);
    gather_ = active_.empty() ? CutGather() : std::move(gather);
    poison_ = !active_.empty() && switch_on("FENICE_CHECK_HALO");
    share_epoch_ = cut_next_share_epoch();
}

long long cut_next_share_epoch() {
    static std::atomic<long long> next{0};
    return ++next;
}

std::vector<int> CutWall2::band_cells() const {
    std::vector<int> out;
    out.reserve(band_.size());
    for (const BandCell& b : band_) out.push_back(b.cell);
    return out;
}

size_t CutWall2::num_linked() const {
    return static_cast<size_t>(std::count_if(link_.begin(), link_.end(), [](int v) { return v >= 0; }));
}

}  // namespace fv
