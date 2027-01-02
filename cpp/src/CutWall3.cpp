// The 3-D cut-cell wall on a window of a uniform mesh (see CutWall.hpp): the operations of the 2-D wall with a 3 x 3 x 3 block, on tables stored
// per zone cell. The zone is every cell within three cells of a cut cell (all that the wall's operations read); the host loads its states before
// each residual and each stage, every operation runs on the whole wall in one order, and the host writes only its own cells and faces, so any
// partition gives the serial bits.
#include "CutWall3Data.hpp"
#include "WallTables.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "fv/Physics.hpp"
#include "fv/Schemes.hpp"
#include "fv/Surface.hpp"
#include "fv/Switches.hpp"
#include "fv/ViscousBound.hpp"

namespace fv {

namespace {

constexpr int kVel[3] = {1, 2, 4};   // the momentum / velocity slot of each axis

// Inverse of the n x n matrix M (row major, n <= 10) by Gauss-Jordan with partial pivoting; false if a pivot is below `rel` times the
// largest one (singular or ill-posed).
bool invert_nn(int n, const double* M, double* out, double rel) {
    double A[10][20];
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

// The symmetric 3 x 3 matrix (xx, xy, xz, yy, yz, zz): its determinant, and its inverse in the same storage.
double det_sym3(const double* a) {
    return a[0] * (a[3] * a[5] - a[4] * a[4]) - a[1] * (a[1] * a[5] - a[4] * a[2]) + a[2] * (a[1] * a[4] - a[3] * a[2]);
}
void inverse_sym3(const double* a, double det, double* out) {
    out[0] = (a[3] * a[5] - a[4] * a[4]) / det;
    out[1] = (a[2] * a[4] - a[1] * a[5]) / det;
    out[2] = (a[1] * a[4] - a[2] * a[3]) / det;
    out[3] = (a[0] * a[5] - a[2] * a[2]) / det;
    out[4] = (a[1] * a[2] - a[0] * a[4]) / det;
    out[5] = (a[0] * a[3] - a[1] * a[1]) / det;
}
// y = S x for the symmetric S in that storage
void apply_sym3(const double* s, const double* x, double* y) {
    y[0] = s[0] * x[0] + s[1] * x[1] + s[2] * x[2];
    y[1] = s[1] * x[0] + s[3] * x[1] + s[4] * x[2];
    y[2] = s[2] * x[0] + s[4] * x[1] + s[5] * x[2];
}

// The sum over the entries e < n of a contribution of `len` doubles (f(e, out) writes all of out), where a pair (pr[e]: entries e and e + 1,
// the two images of one offset across the layer, -dz and +dz) is added together first: equal and opposite parts cancel exactly, so a
// flow that does not vary along z gets no z slope from the fits (every layer of an extruded body does the same arithmetic).
template <class F>
void pair_sum(int n, const bool* pr, int len, double* acc, F f) {
    double t1[81], t2[81];
    for (int e = 0; e < n; ++e) {
        f(e, t1);
        if (pr[e]) {
            f(e + 1, t2);
            for (int q = 0; q < len; ++q) acc[q] += t1[q] + t2[q];
            ++e;
        } else {
            for (int q = 0; q < len; ++q) acc[q] += t1[q];
        }
    }
}
void outer6(double w, const double* d, double* o) {
    o[0] = w * d[0] * d[0];
    o[1] = w * d[0] * d[1];
    o[2] = w * d[0] * d[2];
    o[3] = w * d[1] * d[1];
    o[4] = w * d[1] * d[2];
    o[5] = w * d[2] * d[2];
}
// the offsets along z of a stencil of reach r, in pair order: 0, -1, +1, -2, +2, ...
int z_order(int r, int* out) {
    int n = 0;
    out[n++] = 0;
    for (int t = 1; t <= r; ++t) {
        out[n++] = -t;
        out[n++] = t;
    }
    return n;
}

}  // namespace

void CutWall3::setup() {
    Cut3& C = *c_;
    const Mesh& m = m_;
    const int nx = m.nx, ny = m.ny, nz = m.nz, n = m.num_cells(), nxy = nx * ny;
    const bool sphere = opt_.sphere, closed = sphere || opt_.surface;   // closed: not extruded through the z sides
    const CutGeometry3& g = C.g;
    // the window's place in the mesh: its offsets, and whether it spans the mesh along z (then its z sides are the domain's)
    const int off[3] = {g.i0, g.j0, g.k0};
    const bool full_z = g.k0 == 0 && nz == opt_.domain[2];
    // a cell index outside the window must be outside the domain (a side of it): the window holds every cell the wall reads
    const auto domain_side = [&](int i, int j, int k) {
        const int gi[3] = {i + off[0], j + off[1], k + off[2]};
        for (int a = 0; a < 3; ++a)
            if (gi[a] < 0 || gi[a] >= opt_.domain[a]) return true;
        return false;
    };
    const double V = m.cell_volume(), h = std::min({m.dx, m.dy, m.dz});
    const double hd[3] = {m.dx, m.dy, m.dz};
    const auto ijk = [&](int c, int& i, int& j, int& k) {
        i = c % nx;
        j = (c / nx) % ny;
        k = c / nxy;
    };
    const auto inside = [&](int i, int j, int k) {
        const bool in = i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz;
        if (!in && !domain_side(i, j, k)) throw std::logic_error("cut-cell wall (3-D): a stencil reaches the side of its window");
        return in;
    };
    // A cell beyond a z side of the domain, as the fit stencils see it (as the solver's own ghost layers): the periodic image (z shifted by
    // Lz) or the mirror image (z reflected in the side; on a wall its z velocity reversed). A y side that is a plane of symmetry has mirror images too;
    // the other x and y sides clip the stencils.
    const bool zper = opt_.zper, wall_lo = opt_.wall_lo, wall_hi = opt_.wall_hi;
    struct Img {
        int cell = -1;
        bool shifted = false;                 // the periodic image
        unsigned char mirror = 0, flip = 0;   // the axes it is mirrored along, and those whose velocity is reversed
        bool plane = true;                    // mirrored in planes of symmetry only: the wall models and the redistribution read it too
        bool road = false;                    // beyond a side that moves (Options::road), with a no-slip fit
        bool beyond = false;                  // the same with a wall law: the gas slides along a road, the fits see a plane, the wall law reads the road
        unsigned char seen() const { return road ? static_cast<unsigned char>(kRoad | kMirrorY | (flip & kMirrorZ ? 0 : kMirrorZ)) : flip; }   // by the fits: all of the velocity reversed there, w not twice
        bool self() const { return !shifted && !mirror; }
    };
    const auto image = [&](int ii, int jj, int kk) {
        Img r;
        if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) {
            if (!domain_side(ii, jj, 0)) throw std::logic_error("cut-cell wall (3-D): a stencil reaches the side of its window");
            const int r_side = jj < 0 ? 2 : 3;
            if (ii < 0 || ii >= nx || !opt_.mirror[r_side]) return r;
            jj = jj < 0 ? -1 - jj : 2 * ny - 1 - jj;   // (the window ends at this side of the domain)
            if (jj < 0 || jj >= ny) return r;
            r.mirror = r.flip = kMirrorY;
            r.road = opt_.road[r_side] && !opt_.slide;
            r.beyond = opt_.road[r_side] && opt_.slide;
        }
        if (kk >= 0 && kk < nz) {
            r.cell = m.cell(ii, jj, kk);
            return r;
        }
        if (!full_z) throw std::logic_error("cut-cell wall (3-D): a stencil reaches a z side of its window");
        if (zper) {
            r.cell = m.cell(ii, jj, (kk % nz + nz) % nz);
            r.shifted = true;
            return r;
        }
        const bool lo = kk < 0;
        const int kw = lo ? -1 - kk : 2 * nz - 1 - kk;
        if (kw < 0 || kw >= nz) return r;
        r.cell = m.cell(ii, jj, kw);
        r.mirror |= kMirrorZ;
        if (lo ? wall_lo : wall_hi) r.flip |= kMirrorZ;
        r.plane = opt_.mirror[lo ? 4 : 5];
        return r;
    };
    // the offset of a point at `rel` from the centre of cell (ii, jj, kk) (indices of the stencil: an image beyond a side keeps its
    // stencil index; a mirror image reflects rel) from a point at `rel_a` from the centre of cell (i, j, k)
    const auto offset = [&](const double* rel, const Img& im, int ii, int jj, int kk, int i, int j, int k, const double* rel_a, double* out) {
        const int dI[3] = {ii - i, jj - j, kk - k};
        const double r[3] = {rel[0], im.mirror & kMirrorY ? -rel[1] : rel[1], im.mirror & kMirrorZ ? -rel[2] : rel[2]};
        for (int a = 0; a < 3; ++a) out[a] = (r[a] - rel_a[a]) + dI[a] * hd[a];
    };
    const Img here;   // a point of a cell inside the mesh (no image)
    // the zone: every cell within three of a cut cell
    {
        std::vector<char> in_zone(static_cast<size_t>(n), 0);
        const int reach = 3;
        for (const int c : g.cut) {
            int i, j, k;
            ijk(c, i, j, k);
            for (int kk = k - reach; kk <= k + reach; ++kk)
                for (int jj = std::max(0, j - reach); jj <= std::min(ny - 1, j + reach); ++jj)
                    for (int ii = std::max(0, i - reach); ii <= std::min(nx - 1, i + reach); ++ii) {
                        const Img im = image(ii, jj, kk);
                        if (im.cell >= 0) in_zone[static_cast<size_t>(im.cell)] = 1;
                    }
        }
        C.zone.clear();   // (ascending)
        for (int c = 0; c < n; ++c)
            if (in_zone[static_cast<size_t>(c)]) C.zone.push_back(c);
    }
    const size_t nzone = C.zone.size();
    C.slot.assign(static_cast<size_t>(n), -1);
    for (size_t t = 0; t < nzone; ++t) C.slot[static_cast<size_t>(C.zone[t])] = static_cast<int>(t);
    C.Uz.assign(nzone, State{});
    C.alpha.resize(nzone);
    C.cutk.resize(nzone);
    C.rel.resize(nzone);
    for (size_t t = 0; t < nzone; ++t) {
        const int c = C.zone[t];
        const int kc = g.cut_index(c);
        C.cutk[t] = kc;
        C.alpha[t] = kc >= 0 ? g.alpha[static_cast<size_t>(kc)] : (g.solid[static_cast<size_t>(c)] ? 0.0 : 1.0);
        int i, j, k;
        ijk(c, i, j, k);
        C.rel[t] = {0.0, 0.0, 0.0};
        if (kc >= 0)
            C.rel[t] = {g.centroid[static_cast<size_t>(kc)][0] - m.xc(i + off[0]), g.centroid[static_cast<size_t>(kc)][1] - m.yc(j + off[1]),
                        g.centroid[static_cast<size_t>(kc)][2] - m.zc(k + off[2])};
    }
    // links: a sliver (fluid fraction below kCutLinkFraction) and its root, one control volume
    C.link.assign(nzone, -1);
    C.lalpha = C.alpha;
    {
        std::unordered_map<int, int> group_of;
        for (size_t kc = 0; kc < g.cut.size(); ++kc) {
            if (!(g.alpha[kc] < kCutLinkFraction)) continue;
            const int c = g.cut[kc], r = g.root[kc];
            const int sc = C.s(c), sr = C.s(r);
            C.link[static_cast<size_t>(sc)] = sr;
            C.lalpha[static_cast<size_t>(sr)] += g.alpha[kc];
            auto it = group_of.find(r);
            if (it == group_of.end()) {
                it = group_of.emplace(r, static_cast<int>(C.groups.size())).first;
                C.groups.push_back({r});
            }
            C.groups[static_cast<size_t>(it->second)].push_back(c);
        }
    }
    // the band: the cut cells and their fluid neighbours across a face
    std::vector<int> cells;
    for (const int c : g.cut) {
        cells.push_back(c);
        int i, j, k;
        ijk(c, i, j, k);
        const int off[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
        for (const auto& o : off)
            if (inside(i + o[0], j + o[1], k + o[2])) {
                const int nn = m.cell(i + o[0], j + o[1], k + o[2]);
                if (g.alpha_of(nn) > 0.0) cells.push_back(nn);
            }
    }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    C.band_of.assign(nzone, -1);
    for (size_t b = 0; b < cells.size(); ++b) C.band_of[static_cast<size_t>(C.s(cells[b]))] = static_cast<int>(b);
    C.band.resize(cells.size());
    C.quad.assign(no_slip() ? C.band.size() : 0, {});
    // the curvature of the wall of every cut cell (read by the slip wall's pressure balance only)
    C.bend.assign(no_slip() ? 0 : g.cut.size(), {});
    const int nbend = static_cast<int>(C.bend.size());
#pragma omp parallel for schedule(dynamic, 16) if (nbend >= kOmpMinHeavyWork)
    for (int k = 0; k < nbend; ++k) {
        const auto& wm = g.wall_mid[static_cast<size_t>(k)];
        std::array<double, 6>& to = C.bend[static_cast<size_t>(k)];
        if (sphere) {   // the sphere's exact curvature: 1 / r in every tangential direction
            to[0] = to[3] = to[5] = 1.0 / opt_.radius;
            continue;
        }
        if (!opt_.surface) {   // of an extruded wall: in the layer, along its tangent (none along z)
            double wx, wy, bnx, bny;
            body_.closest_wall_point(wm[0], wm[1], wx, wy, bnx, bny);
            const double kap = body_.wall_curvature(wx, wy, bnx, bny, 1.5 * h);
            const double tx = -bny, ty = bnx;
            to[0] = kap * tx * tx;
            to[1] = kap * tx * ty;
            to[3] = kap * ty * ty;
            continue;
        }
        std::array<double, 3> w, nw;
        double K[6];
        body_.closest_wall_point3(wm[0], wm[1], wm[2], w[0], w[1], w[2], nw[0], nw[1], nw[2]);
        body_.surface_curvature(w, nw, 1.5 * h, K);
        std::copy(K, K + 6, to.begin());
    }
    // the fit of each band cell (one cell per task: it writes only its own entry, the same bits whatever the thread count)
    const auto fit = [&](size_t bi, int& fallback, int& linear) {
        Band3& b = C.band[bi];
        const int c = cells[bi];
        b.cell = c;
        b.slot = C.s(c);
        b.cutk = g.cut_index(c);
        const double* rc = C.rel[static_cast<size_t>(b.slot)].data();
        int i, j, k;
        ijk(c, i, j, k);
        if (opt_.viscous && (i + off[0] < 2 || i + off[0] > opt_.domain[0] - 3 || (j + off[1] < 2 && !opt_.mirror[2]) || (j + off[1] > opt_.domain[1] - 3 && !opt_.mirror[3]) ||
                             (closed && ((k + off[2] < 2 && !opt_.mirror[4]) || (k + off[2] > opt_.domain[2] - 3 && !opt_.mirror[5])))))
            throw std::invalid_argument(closed ? "the cut-cell wall with use_viscous: the body must stay three cells away from the domain sides "
                                                 "(a body at rest may reach a y or z side of type wall with no body force across it, its plane of symmetry, or a moving_wall y side with v_in = 0)"
                                               : "the cut-cell wall with use_viscous: the body must stay three cells away from the x and y sides");
        // the neighbours of the 3 x 3 x 3 block (fluid only: the wall rows replace the ghost values) and their normal matrix
        double A[6];
        int zo[5];
        const int nzo = z_order(1, zo);
        const auto gather = [&](bool fluid_only) {
            b.n = 0;
            for (double& v : A) v = 0.0;
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di)
                    for (int tz = 0, last = -1; tz < nzo; ++tz) {
                        const int dk = zo[tz];
                        if (di == 0 && dj == 0 && dk == 0) continue;
                        if (dk < 0) last = -1;
                        const Img im = image(i + di, j + dj, k + dk);
                        if (im.cell < 0) continue;
                        const int sn = C.s(im.cell);
                        if (fluid_only && C.alpha[static_cast<size_t>(sn)] == 0.0) continue;
                        if (C.link[static_cast<size_t>(sn)] >= 0) continue;   // a linked sliver: its state is its master's
                        double dd[3];
                        offset(C.rel[static_cast<size_t>(sn)].data(), im, i + di, j + dj, k + dk, i, j, k, rc, dd);
                        b.nf[b.n] = im.seen();
                        b.nm[b.n] = im.mirror;
                        b.ns[b.n] = packed_steps(di, dj, dk, im.mirror);
                        const double ww = 1.0 / (dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2]);
                        b.nb[b.n] = sn;
                        for (int a = 0; a < 3; ++a) b.d[b.n][a] = dd[a];
                        b.w[b.n] = ww;
                        b.pr[b.n] = false;
                        if (dk > 0 && last == b.n - 1 && last >= 0) b.pr[last] = true;
                        if (dk < 0) last = b.n;
                        ++b.n;
                    }
            pair_sum(b.n, b.pr, 6, A, [&](int e, double* o) { outer6(b.w[e], b.d[e], o); });
        };
        gather(true);
        // the walls of the cut cells of the block (the cell's own and its linked slivers': `mine`)
        b.nw = 0;
        int own = -1;
        bool mine[27] = {};
        double wa[27] = {};
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di)
                for (int tz = 0, last = -1; tz < nzo; ++tz) {
                    const int dk = zo[tz];
                    if (dk < 0) last = -1;
                    const Img im = image(i + di, j + dj, k + dk);
                    if (im.cell < 0) continue;
                    const int nn = im.cell;
                    const int kn = g.cut_index(nn);
                    if (kn < 0) continue;
                    const auto& wvn = g.wall_vec[static_cast<size_t>(kn)];
                    const double L = std::sqrt(wvn[0] * wvn[0] + wvn[1] * wvn[1] + wvn[2] * wvn[2]);
                    if (!(L > 0.0)) continue;
                    const auto& wmn = g.wall_mid[static_cast<size_t>(kn)];
                    const int ni = nn % nx, nj = (nn / nx) % ny, nk = nn / nxy;
                    const double wr[3] = {wmn[0] - m.xc(ni + off[0]), wmn[1] - m.yc(nj + off[1]), wmn[2] - m.zc(nk + off[2])};
                    double dd[3];
                    offset(wr, im, i + di, j + dj, k + dk, i, j, k, rc, dd);
                    for (int a = 0; a < 3; ++a) {
                        b.wn[b.nw][a] = -wvn[static_cast<size_t>(a)] / L;   // into the fluid
                        b.wd[b.nw][a] = dd[a];
                    }
                    for (int a = 1; a < 3; ++a)
                        if (im.mirror >> a & 1) b.wn[b.nw][a] = -b.wn[b.nw][a];
                    const double dist = std::max(std::sqrt(dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2]), kCutWallMinDistance * h);
                    b.wv[b.nw] = 1.0 / (dist * dist);
                    b.wc[b.nw] = kn;
                    b.wm[b.nw] = im.mirror;
                    b.ws[b.nw] = packed_steps(di, dj, dk, im.mirror);
                    const int snn = C.s(nn);
                    if (im.self() && (nn == c || C.link[static_cast<size_t>(snn)] == b.slot)) {
                        if (own < 0) own = b.nw;
                        mine[b.nw] = true;
                        wa[b.nw] = g.wall_area[static_cast<size_t>(kn)];
                    }
                    b.wr[b.nw] = im.road;
                    b.wpr[b.nw] = false;
                    if (dk > 0 && last == b.nw - 1 && last >= 0) b.wpr[last] = true;
                    if (dk < 0) last = b.nw;
                    ++b.nw;
                }
        // density and pressure: one normal-gradient row per wall; velocity: the nine gradient components (unknown 3 a + b = du_a/dx_b)
        double As[6];
        for (int q = 0; q < 6; ++q) As[q] = A[q];
        pair_sum(b.nw, b.wpr, 6, As, [&](int e, double* o) { outer6(1.0, b.wn[e], o); });
        double Mv[81] = {};
        const int sym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
        for (int a = 0; a < 3; ++a)
            for (int p0 = 0; p0 < 3; ++p0)
                for (int p1 = 0; p1 < 3; ++p1) Mv[(3 * a + p0) * 9 + 3 * a + p1] = A[sym[p0][p1]];
        pair_sum(b.nw, b.wpr, 81, Mv, [&](int e, double* o) {
            for (int q = 0; q < 81; ++q) o[q] = 0.0;
            if (no_slip()) {   // u_a = 0 at the wall midpoint, one value row per component
                for (int a = 0; a < 3; ++a)
                    for (int p0 = 0; p0 < 3; ++p0)
                        for (int p1 = 0; p1 < 3; ++p1) o[(3 * a + p0) * 9 + 3 * a + p1] = b.wv[e] * b.wd[e][p0] * b.wd[e][p1];
                return;
            }
            double r[9];   // slip: u . n = 0 at the wall midpoint
            for (int a = 0; a < 3; ++a)
                for (int bb = 0; bb < 3; ++bb) r[3 * a + bb] = b.wn[e][a] * b.wd[e][bb];
            for (int p0 = 0; p0 < 9; ++p0)
                for (int p1 = 0; p1 < 9; ++p1) o[p0 * 9 + p1] = b.wv[e] * r[p0] * r[p1];
        });
        const double tr = A[0] + A[3] + A[5], det = det_sym3(A), sdet = det_sym3(As);
        b.walled = b.nw > 0 && det > kCutWellPosed * tr * tr * tr && invert_nn(9, Mv, b.invv, 0.0);
        if (b.walled) {
            inverse_sym3(A, det, b.inv);
            inverse_sym3(As, sdet, b.invs);
        } else {
            ++fallback;
            b.nw = 0;
            gather(false);
            inverse_sym3(A, det_sym3(A), b.inv);
        }
        if (b.cutk >= 0)
            for (int q = 0; q < 6; ++q) b.M[q] = g.moment[static_cast<size_t>(b.cutk)][static_cast<size_t>(q)];
        else {
            b.M[0] = m.dx * m.dx / 12.0;
            b.M[3] = m.dy * m.dy / 12.0;
            b.M[5] = m.dz * m.dz / 12.0;
        }
        // use_viscous: the quadratic velocity fit (mean preserving, in units of h), as in 2-D
        if (b.walled && no_slip()) {
            const double h2 = h * h;
            double mc[6];
            for (int q = 0; q < 6; ++q) mc[q] = b.M[q] / h2;
            const auto row = [&](const double* dd, const double* mp, double* r) {
                const double ex = dd[0] / h, ey = dd[1] / h, ez = dd[2] / h;
                r[0] = ex;
                r[1] = ey;
                r[2] = ez;
                r[3] = 0.5 * (ex * ex + mp[0] - mc[0]);
                r[4] = ex * ey + mp[1] - mc[1];
                r[5] = ex * ez + mp[2] - mc[2];
                r[6] = 0.5 * (ey * ey + mp[3] - mc[3]);
                r[7] = ey * ez + mp[4] - mc[4];
                r[8] = 0.5 * (ez * ez + mp[5] - mc[5]);
            };
            const bool constrained = own >= 0 && b.cutk >= 0 && g.root[static_cast<size_t>(b.cutk)] == c;
            double N[81] = {}, rn[26][9], rw[27][9], ww[27];
            const double zero[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int e = 0; e < b.n; ++e) {
                const int kn = C.cutk[static_cast<size_t>(b.nb[e])];
                double mn[6] = {m.dx * m.dx / 12.0, 0.0, 0.0, m.dy * m.dy / 12.0, 0.0, m.dz * m.dz / 12.0};
                if (kn >= 0)
                    for (int q = 0; q < 6; ++q) mn[q] = g.moment[static_cast<size_t>(kn)][static_cast<size_t>(q)];
                mirror_moments(mn, b.nm[e]);
                for (double& v : mn) v /= h2;
                row(b.d[e], mn, rn[e]);
            }
            pair_sum(b.n, b.pr, 81, N, [&](int e, double* o) {
                const double wq = b.w[e] * h2;
                for (int p0 = 0; p0 < 9; ++p0)
                    for (int p1 = 0; p1 < 9; ++p1) o[p0 * 9 + p1] = wq * rn[e][p0] * rn[e][p1];
            });
            for (int e = 0; e < b.nw; ++e) {
                row(b.wd[e], zero, rw[e]);
                ww[e] = mine[e] && constrained ? 0.0 : b.wv[e] * h2;
            }
            pair_sum(b.nw, b.wpr, 81, N, [&](int e, double* o) {
                for (int p0 = 0; p0 < 9; ++p0)
                    for (int p1 = 0; p1 < 9; ++p1) o[p0 * 9 + p1] = ww[e] * rw[e][p0] * rw[e][p1];
            });
            double rcon[9] = {};
            if (constrained) {   // u = 0 at the area-weighted midpoint of the control volume's walls
                double sa = 0.0, sd[3] = {0.0, 0.0, 0.0};
                for (int e = 0; e < b.nw; ++e)
                    if (mine[e]) {
                        sa += wa[e];
                        for (int a = 0; a < 3; ++a) sd[a] += wa[e] * b.wd[e][a];
                    }
                for (double& v : sd) v /= sa;
                row(sd, zero, rcon);
            }
            const int nk = constrained ? 10 : 9;
            double K[100] = {}, Ki[100];
            for (int p0 = 0; p0 < 9; ++p0)
                for (int p1 = 0; p1 < 9; ++p1) K[p0 * nk + p1] = N[p0 * 9 + p1];
            if (constrained)
                for (int p0 = 0; p0 < 9; ++p0) K[p0 * nk + 9] = K[9 * nk + p0] = rcon[p0];
            b.quad = invert_nn(nk, K, Ki, kCutQuadWellPosed);
            if (b.quad) {
                Quad3& q3 = C.quad[bi];
                for (int e = 0; e < b.n; ++e) {
                    const double wq = b.w[e] * h2;
                    for (int p0 = 0; p0 < 9; ++p0) {
                        double sum = 0.0;
                        for (int p1 = 0; p1 < 9; ++p1) sum += Ki[p0 * nk + p1] * wq * rn[e][p1];
                        q3.qn[e][p0] = sum;
                    }
                }
                double sq[9] = {};
                pair_sum(b.nw, b.wpr, 9, sq, [&](int e, double* o) {
                    for (int p0 = 0; p0 < 9; ++p0) {
                        double sum = 0.0;
                        for (int p1 = 0; p1 < 9; ++p1) sum += Ki[p0 * nk + p1] * ww[e] * rw[e][p1];
                        o[p0] = sum;
                    }
                });
                for (int p0 = 0; p0 < 9; ++p0) q3.qs[p0] = (constrained ? Ki[p0 * nk + 9] : 0.0) + sq[p0];
                for (int e = 0; e < b.nw; ++e)
                    for (int p0 = 0; p0 < 9 && b.wr[e]; ++p0)
                        for (int p1 = 0; p1 < 9; ++p1) q3.qr[p0] += Ki[p0 * nk + p1] * ww[e] * rw[e][p1];
            } else {
                ++linear;
            }
        }
        // the six faces
        for (int sd = 0; sd < 6; ++sd) {
            const int dax = sd / 2, up = sd % 2;
            int idx[3] = {i, j, k};
            const int nd[3] = {nx, ny, nz};
            int fi[3] = {i, j, k};
            if (up) fi[dax] += 1;
            b.fg[sd] = dax == 0 ? m.xface(fi[0], fi[1], fi[2]) : (dax == 1 ? m.yface(fi[0], fi[1], fi[2]) : m.zface(fi[0], fi[1], fi[2]));
            idx[dax] += up ? 1 : -1;
            const bool side = idx[dax] < 0 || idx[dax] >= nd[dax];
            if (side && !domain_side(idx[0], idx[1], idx[2])) throw std::logic_error("cut-cell wall (3-D): a band cell at the side of its window");
            b.fn[sd] = side ? -1 : m.cell(idx[0], idx[1], idx[2]);
            b.fk[sd] = side ? -1 : C.band_of[static_cast<size_t>(C.s(b.fn[sd]))];
            b.fb[sd] = g.face_beta(m, c, sd);
            // the wetted part's centroid: from the cut cell on either side, else the face's centre
            const int owner = b.cutk >= 0 ? b.cutk : (side ? -1 : g.cut_index(b.fn[sd]));
            const int os = b.cutk >= 0 ? sd : (sd ^ 1);
            double fr[2] = {0.5, 0.5};
            if (owner >= 0) {
                fr[0] = g.face_mid[static_cast<size_t>(owner)][static_cast<size_t>(2 * os)];
                fr[1] = g.face_mid[static_cast<size_t>(owner)][static_cast<size_t>(2 * os + 1)];
            }
            int t = 0;
            for (int a = 0; a < 3; ++a) {
                const double r = a == dax ? (up ? 0.5 : -0.5) * hd[a] : (fr[t++] - 0.5) * hd[a];
                b.fd[sd][a] = r - rc[a];
            }
        }
        if (b.cutk >= 0) {
            const auto& wm = g.wall_mid[static_cast<size_t>(b.cutk)];
            const double wr[3] = {wm[0] - m.xc(i + off[0]), wm[1] - m.yc(j + off[1]), wm[2] - m.zc(k + off[2])};
            for (int a = 0; a < 3; ++a) b.wdo[a] = wr[a] - rc[a];
            if (opt_.equilibrium) {
                const auto& wv = g.wall_vec[static_cast<size_t>(b.cutk)];
                const double area = std::sqrt(wv[0]*wv[0] + wv[1]*wv[1] + wv[2]*wv[2]);
                if (area > 0.0) {
                    const double normal[3] = {-wv[0]/area, -wv[1]/area, -wv[2]/area};
                    const double hn = std::sqrt(normal[0]*normal[0]*m.dx*m.dx + normal[1]*normal[1]*m.dy*m.dy + normal[2]*normal[2]*m.dz*m.dz);
                    const double target = NavierStokes::channel_sample_height(hn);
                    // Search the existing three-cell zone for a fluid point within one spacing of the target.
                    // Offsets keep the arithmetic identical across seam images and extruded layers.
                    double best = hn * hn;
                    const int reach = 3;
                    for (int dj = -reach; dj <= reach; ++dj)
                        for (int di = -reach; di <= reach; ++di)
                            for (int dk = -reach; dk <= reach; ++dk) {
                                const Img im = image(i + di, j + dj, k + dk);
                                if (im.cell < 0 || !im.plane || im.road) continue;
                                const int slot = C.s(im.cell);
                                if (C.alpha[slot] < 0.5 || C.link[slot] >= 0) continue;
                                double r[3];
                                offset(C.rel[slot].data(), im, i + di, j + dj, k + dk, i, j, k, wr, r);
                                double error = 0.0;
                                for (int a = 0; a < 3; ++a) {
                                    const double dr = r[a] - target * normal[a];
                                    error += dr * dr;
                                }
                                if (error >= best) continue;
                                best = error;
                                b.wall_sample = slot;
                                b.wall_sample_flip = im.mirror;
                                b.wall_sample_h = r[0]*normal[0] + r[1]*normal[1] + r[2]*normal[2];
                                for (int a = 0; a < 3; ++a) b.wall_sample_offset[a] = r[a];
                            }
                }
            }
        }
    };
    {
        int fallback = 0, linear = 0;
        const int nband = static_cast<int>(cells.size());
        std::vector<std::exception_ptr> error(cells.size());
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : fallback, linear)
        for (int bq = 0; bq < nband; ++bq) {
            try {
                fit(static_cast<size_t>(bq), fallback, linear);
            } catch (...) {
                error[static_cast<size_t>(bq)] = std::current_exception();
            }
        }
        for (const auto& e : error)   // the error the serial order meets first
            if (e) std::rethrow_exception(e);
        C.fallback += fallback;
        C.linear += linear;
    }
    // a linked sliver evaluates its master's fit: the same position and second moments
    for (Band3& b : C.band) {
        const int r = C.link[static_cast<size_t>(b.slot)];
        if (r < 0) continue;
        const Band3& mb = C.band[static_cast<size_t>(C.band_of[static_cast<size_t>(r)])];
        int i, j, k, mi, mj, mk;
        ijk(b.cell, i, j, k);
        ijk(mb.cell, mi, mj, mk);
        double delta[3];   // from the master's position to the sliver's
        offset(C.rel[static_cast<size_t>(b.slot)].data(), here, i, j, k, mi, mj, mk, C.rel[static_cast<size_t>(mb.slot)].data(), delta);
        for (int sd = 0; sd < 6; ++sd)
            for (int a = 0; a < 3; ++a) b.fd[sd][a] += delta[a];
        for (int a = 0; a < 3; ++a) b.wdo[a] += delta[a];
        for (int q = 0; q < 6; ++q) b.M[q] = mb.M[q];
    }
    // weighted state redistribution of the small cells (control volume below half a cell)
    {
        const double vt = kCutMergeFraction * V;
        const auto fluid_at = [&](int ii, int jj, int kk) {
            const Img im = image(ii, jj, kk);   // (a mirror image in planes of symmetry: its slot + its axes times the number of slots)
            if (im.cell < 0 || im.shifted || !im.plane) return -1;
            const int sn = C.s(im.cell);
            return C.alpha[static_cast<size_t>(sn)] > 0.0 && C.link[static_cast<size_t>(sn)] < 0 ? sn + im.mirror * static_cast<int>(nzone) : -1;
        };
        C.srd_of.assign(nzone, -1);
        C.srd_count.assign(nzone, 1);
        C.srd_alpha.assign(nzone, 1.0);
        for (size_t kc = 0; kc < g.cut.size(); ++kc) {
            const int c = g.cut[kc], sc = C.s(c);
            if (!(C.lalpha[static_cast<size_t>(sc)] * V < vt) || C.link[static_cast<size_t>(sc)] >= 0) continue;
            Srd3 e;
            e.slot = sc;
            for (int a = 0; a < 3; ++a) e.wp[a] = g.wall_mid[kc][static_cast<size_t>(a)];
            int i, j, k;
            ijk(c, i, j, k);
            const auto& wvk = g.wall_vec[kc];
            const double L = std::sqrt(wvk[0] * wvk[0] + wvk[1] * wvk[1] + wvk[2] * wvk[2]);
            double nf[3];
            for (int a = 0; a < 3; ++a) nf[a] = L > 0.0 ? -wvk[static_cast<size_t>(a)] / L : 0.0;
            int order[3] = {0, 1, 2};
            // (components within roundoff of each other tie and keep the order x, y, z: a cell and its mirror about an axis choose alike)
            std::stable_sort(order, order + 3, [&](int a, int bb) { return std::abs(nf[a]) > std::abs(nf[bb]) * (1.0 + kCutTie); });
            int sg[3];
            for (int a = 0; a < 3; ++a) sg[a] = nf[a] >= 0.0 ? 1 : -1;
            double vol = C.lalpha[static_cast<size_t>(sc)] * V;
            const auto step = [&](bool a0, bool a1, bool a2) {
                int o[3] = {i, j, k};
                if (a0) o[order[0]] += sg[order[0]];
                if (a1) o[order[1]] += sg[order[1]];
                if (a2) o[order[2]] += sg[order[2]];
                return fluid_at(o[0], o[1], o[2]);
            };
            const auto put = [&](int code) {
                e.mem[e.nm] = code % static_cast<int>(nzone);
                e.mf[e.nm] = static_cast<unsigned char>(code / static_cast<int>(nzone));
                return e.mem[e.nm++];
            };
            const auto add = [&](int code) {
                const int sn = put(code);
                vol += C.lalpha[static_cast<size_t>(sn)] * V;
            };
            // along the normal: the nearer direction, then the second (and the diagonal of the two), then the third (closing the 2 x 2 x 2 block)
            const int f1 = step(true, false, false), f2 = step(false, true, false), f3 = step(false, false, true);
            if (f1 >= 0) add(f1);
            if (vol < vt && f2 >= 0) {
                add(f2);
                if (f1 >= 0 && step(true, true, false) >= 0) add(step(true, true, false));
            }
            const bool third = nf[order[2]] != 0.0;   // a wall with no part along the third axis (extruded) is not redistributed along it
            if (vol < vt && f3 >= 0 && third) {
                add(f3);
                if (f1 >= 0 && step(true, false, true) >= 0) add(step(true, false, true));
                if (f2 >= 0 && step(false, true, true) >= 0) add(step(false, true, true));
                if (f1 >= 0 && f2 >= 0 && step(true, true, true) >= 0) add(step(true, true, true));
            }
            if (vol < vt) {   // the 3 x 3 x 3 block (3 x 3 across the two leading axes where the normal has no third part)
                e.nm = 0;
                int r3[3] = {1, 1, 1};
                if (!third) r3[order[2]] = 0;
                for (int dk = -r3[2]; dk <= r3[2]; ++dk)
                    for (int dj = -r3[1]; dj <= r3[1]; ++dj)
                        for (int di = -r3[0]; di <= r3[0]; ++di) {
                            if (di == 0 && dj == 0 && dk == 0) continue;
                            const int sn = fluid_at(i + di, j + dj, k + dk);
                            if (sn >= 0) put(sn);
                        }
            }
            C.srd_of[static_cast<size_t>(sc)] = static_cast<int>(C.srd.size());
            C.srd.push_back(e);
        }
        for (const Srd3& e : C.srd)
            for (int t = 0; t < e.nm; ++t) ++C.srd_count[static_cast<size_t>(e.mem[t])];
        for (Srd3& e : C.srd) {
            double vo = 0.0;
            for (int t = 0; t < e.nm; ++t) vo += C.lalpha[static_cast<size_t>(e.mem[t])] * V / C.srd_count[static_cast<size_t>(e.mem[t])];
            e.beta = vo > 0.0 ? std::min(1.0, (vt - C.lalpha[static_cast<size_t>(e.slot)] * V) / vo) : 0.0;
            for (int t = 0; t < e.nm; ++t) C.srd_alpha[static_cast<size_t>(e.mem[t])] -= e.beta / C.srd_count[static_cast<size_t>(e.mem[t])];
        }
        for (Srd3& e : C.srd) {
            const double vc = C.srd_alpha[static_cast<size_t>(e.slot)] * C.lalpha[static_cast<size_t>(e.slot)] * V;
            e.vhat = vc;
            int i, j, k;
            ijk(C.zone[static_cast<size_t>(e.slot)], i, j, k);
            const double zero[3] = {0.0, 0.0, 0.0};
            const double* rs = C.rel[static_cast<size_t>(e.slot)].data();
            double sx[3], om[26][3];
            for (int a = 0; a < 3; ++a) sx[a] = vc * rs[a];
            for (int t = 0; t < e.nm; ++t) {
                const double v = e.beta * C.lalpha[static_cast<size_t>(e.mem[t])] * V / C.srd_count[static_cast<size_t>(e.mem[t])];
                e.vhat += v;
                int mi, mj, mk;
                ijk(C.zone[static_cast<size_t>(e.mem[t])], mi, mj, mk);
                const auto beyond = [](int at, int cell, int cells) { return at + cell < cells ? -1 - cell : 2 * cells - 1 - cell; };   // (the image's place, at the side near `at`)
                if (e.mf[t] & kMirrorY) mj = beyond(j, mj, ny);
                if (e.mf[t] & kMirrorZ) mk = beyond(k, mk, nz);
                offset(C.rel[static_cast<size_t>(e.mem[t])].data(), e.mf[t] ? image(mi, mj, mk) : here, mi, mj, mk, i, j, k, zero, om[t]);
                for (int a = 0; a < 3; ++a) sx[a] += v * om[t][a];
            }
            for (int a = 0; a < 3; ++a) {
                e.xr[a] = sx[a] / e.vhat;
                e.d0[a] = rs[a] - e.xr[a];
                for (int t = 0; t < e.nm; ++t) e.dm[t][a] = om[t][a] - e.xr[a];
            }
        }
        // the gradient of a neighbourhood: least squares over the neighbourhoods of the fluid cells of the 3 x 3 x 3 block, widened to five
        // cells in a direction they do not reach kCutFitReach cells in; dropped (first order) if they do not reach half a cell then
        for (Srd3& e : C.srd) {
            int i, j, k;
            ijk(C.zone[static_cast<size_t>(e.slot)], i, j, k);
            double A[6] = {}, ext[3] = {0.0, 0.0, 0.0};
            for (int pass = 0, r3[3] = {1, 1, 1}; pass < 2; ++pass) {
                if (pass == 1) {
                    if (ext[0] > kCutFitReach * m.dx && ext[1] > kCutFitReach * m.dy && ext[2] > kCutFitReach * m.dz) break;
                    for (int a = 0; a < 3; ++a) r3[a] = ext[a] > kCutFitReach * hd[a] ? 1 : 2;
                    e.nk = 0;
                    for (double& v : A) v = 0.0;
                    ext[0] = ext[1] = ext[2] = 0.0;
                }
                int zs[5];
                const int nzs = z_order(r3[2], zs);
                for (int dj = -r3[1]; dj <= r3[1]; ++dj)
                    for (int di = -r3[0]; di <= r3[0]; ++di)
                        for (int tz = 0, last = -1; tz < nzs; ++tz) {
                            const int dk = zs[tz];
                            if (di == 0 && dj == 0 && dk == 0) continue;
                            if (dk < 0) last = -1;
                            const Img im = image(i + di, j + dj, k + dk);
                            if (im.cell < 0) continue;
                            const int sn = C.s(im.cell);
                            if (!(C.alpha[static_cast<size_t>(sn)] > 0.0) || C.link[static_cast<size_t>(sn)] >= 0) continue;
                            const int sk = C.srd_of[static_cast<size_t>(sn)];
                            const double* xs = sk >= 0 ? C.srd[static_cast<size_t>(sk)].xr : C.rel[static_cast<size_t>(sn)].data();
                            double dd[3];
                            offset(xs, im, i + di, j + dj, k + dk, i, j, k, e.xr, dd);
                            e.kf[e.nk] = im.flip;
                            const double d2 = dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2];
                            if (!(d2 > kCutSamePlace * h * h)) continue;   // (two small cells sharing with each other: one neighbourhood, seen twice)
                            e.k[e.nk] = sn;
                            for (int a = 0; a < 3; ++a) {
                                e.d[e.nk][a] = dd[a];
                                ext[a] = std::max(ext[a], std::abs(dd[a]));
                            }
                            e.w[e.nk] = 1.0 / d2;
                            e.kpr[e.nk] = false;
                            if (dk > 0 && last == e.nk - 1 && last >= 0 && zs[tz - 1] == -dk) e.kpr[last] = true;
                            if (dk < 0) last = e.nk;
                            ++e.nk;
                        }
                for (double& v : A) v = 0.0;
                pair_sum(e.nk, e.kpr, 6, A, [&](int t, double* o) { outer6(e.w[t], e.d[t], o); });
            }
            const double det = det_sym3(A), tr = A[0] + A[3] + A[5];
            e.grad = ext[0] > 0.5 * m.dx && ext[1] > 0.5 * m.dy && ext[2] > 0.5 * m.dz && det > kCutWellPosed * tr * tr * tr;
            if (e.grad) inverse_sym3(A, det, e.inv);
        }
        C.touched_slot.assign(nzone, -1);
        const auto touch = [&](int sn) {
            if (C.touched_slot[static_cast<size_t>(sn)] >= 0) return;
            C.touched_slot[static_cast<size_t>(sn)] = static_cast<int>(C.touched.size());
            C.touched.push_back(sn);
        };
        for (const Srd3& e : C.srd) {
            touch(e.slot);
            for (int t = 0; t < e.nm; ++t) touch(e.mem[t]);
        }
    }
    C.zper = zper;
    (void)n;
    samples_.assign(opt_.slide ? g.cut.size() : 0, {-1, 0.0});
    sample_flip_.assign(samples_.size(), 0);
    for (size_t kc = 0; kc < samples_.size(); ++kc) {   // the fluid cell each wall law reads: as CutWall2::sample_setup
        const auto& wv = g.wall_vec[kc];
        const double area = std::sqrt(wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2]);
        if (!(area > 0.0)) continue;
        const double nf[3] = {-wv[0] / area, -wv[1] / area, -wv[2] / area};
        const double target = CutWall2::kWallSampleCells * std::sqrt(nf[0] * nf[0] * m.dx * m.dx + nf[1] * nf[1] * m.dy * m.dy + nf[2] * nf[2] * m.dz * m.dz);
        int i, j, k;
        ijk(g.cut[kc], i, j, k);
        const auto& wp = g.wall_mid[kc];
        const double wr[3] = {wp[0] - m.xc(i + off[0]), wp[1] - m.yc(j + off[1]), wp[2] - m.zc(k + off[2])}, centre[3] = {0.0, 0.0, 0.0};
        double best = std::numeric_limits<double>::infinity();
        for (int dk = -3; dk <= 3; ++dk)
            for (int dj = -3; dj <= 3; ++dj)
                for (int di = -3; di <= 3; ++di) {
                    const Img im = image(i + di, j + dj, k + dk);
                    if (im.cell < 0 || !im.plane || im.road) continue;
                    const size_t sn = static_cast<size_t>(C.s(im.cell));
                    if (C.cutk[sn] >= 0 || !(C.alpha[sn] > 0.0)) continue;   // whole fluid cells
                    double r[3], d2 = 0.0;
                    offset(centre, im, i + di, j + dj, k + dk, i, j, k, wr, r);
                    for (int a = 0; a < 3; ++a) d2 += (r[a] - target * nf[a]) * (r[a] - target * nf[a]);
                    const double hn = r[0] * nf[0] + r[1] * nf[1] + r[2] * nf[2];
                    if (!(hn > 0.0) || d2 >= best) continue;
                    best = d2;
                    samples_[kc] = {im.cell, hn};
                    // (beyond a road, which only a wall law reads here: all of the velocity reversed about the road's, as by the fits without one)
                    sample_flip_[kc] = im.beyond ? static_cast<unsigned char>(kRoad | kMirrorY | (im.mirror & kMirrorZ ? 0 : kMirrorZ)) : im.mirror;
                }
        if (samples_[kc].first < 0) throw std::invalid_argument("the wall model finds no fluid cell to read within three cells of the body's wall");
    }
}

void CutWall3::set_shear(std::function<Shear(int kc)> shear, std::function<double(int cell)> eddy, double heat_factor) {
    shear_ = std::move(shear);
    eddy_ = std::move(eddy);
    eddy_heat_ = heat_factor;
}

std::array<State, 3> CutWall3::band_gradient(int cell) const { return c_->ug[static_cast<size_t>(c_->band_of[static_cast<size_t>(c_->s(cell))])]; }

bool CutWall3::fitted(int cell) const {
    const int kb = c_->band_of[static_cast<size_t>(c_->s(cell))];
    return kb >= 0 && on(kb);
}

std::array<double, 3> CutWall3::position(int cell) const {
    const Cut3& C = *c_;
    const int own = C.s(cell), master = C.link[static_cast<size_t>(own)];
    const size_t sn = static_cast<size_t>(master >= 0 ? master : own);
    const int c = C.zone[sn];
    return {m_.xc(c % m_.nx + C.g.i0) + C.rel[sn][0], m_.yc((c / m_.nx) % m_.ny + C.g.j0) + C.rel[sn][1], m_.zc(c / (m_.nx * m_.ny) + C.g.k0) + C.rel[sn][2]};
}

// the band fit: per band cell the primitive state, the unlimited gradient (with the wall rows) and, with use_viscous, the quadratic
// velocity fit's H
// a band cell's neighbour e, primitive (a mirror image beyond a wall: its velocity across it reversed)
State CutWall3::neighbour(const Band3& b, int e) const {
    State Wn = fluid_.cons_to_prim(c_->Uz[static_cast<size_t>(b.nb[e])]);
    mirror_state(Wn, b.nf[e]);
    if (b.nf[e] & kRoad) Wn[1] = 2.0 * road_speed_ - Wn[1];
    return Wn;
}

void CutWall3::rigid(const double* x, double* u) const { body_.rigid_velocity(x[0], x[1], x[2], u[0], u[1], u[2]); }

void CutWall3::position(int kb, double* x) const {
    const Cut3& C = *c_;
    const Band3& b = C.band[static_cast<size_t>(kb)];
    const int i = b.cell % m_.nx, j = (b.cell / m_.nx) % m_.ny, k = b.cell / (m_.nx * m_.ny);
    const auto& r = C.rel[static_cast<size_t>(b.slot)];
    x[0] = m_.xc(i + C.g.i0) + r[0];
    x[1] = m_.yc(j + C.g.j0) + r[1];
    x[2] = m_.zc(k + C.g.k0) + r[2];
}

void CutWall3::release_work() {
    Cut3& C = *c_;
    const auto drop = [](auto&... a) { (std::remove_reference_t<decltype(a)>().swap(a), ...); };
    drop(C.W, C.ug, C.lg, C.lo, C.hi, C.H, C.vp, C.Rpre, C.Rvx, C.D, C.DT);
    for (SrdLinear* a : {&C.of_states, &C.of_change, &C.of_scalars}) *a = SrdLinear();
}

void CutWall3::fit() {
    Cut3& C = *c_;
    if (!active_.empty() && active_.size() != C.band.size()) throw std::logic_error("cut-cell wall: its share is not of this band");
    const bool viscous = no_slip();
    const double h = std::min({m_.dx, m_.dy, m_.dz});
    const int nb = static_cast<int>(C.band.size());
    C.W.resize(C.band.size());
    C.ug.resize(C.band.size());
    C.lo.resize(C.band.size());
    C.hi.resize(C.band.size());
    C.H.resize(C.band.size());
    // a moving sphere: a walled fit works on the velocity relative to the rigid motion (zero at the walls; slip: its normal part, the spin's
    // normal part taken out as the spin moves the wall along itself); the rigid field is linear, its differences across an offset d are
    // omega x d, and its gradient is added back after the fit
    const ImmersedBoundary::BodyPose& ps = body_.pose();
    const double om[3] = {ps.omega_x, ps.omega_y, ps.omega}, ub[3] = {ps.u, ps.v, ps.w};
    const auto cross = [&om](const double* d, int a) {
        return a == 0 ? om[1] * d[2] - om[2] * d[1] : a == 1 ? om[2] * d[0] - om[0] * d[2] : om[0] * d[1] - om[1] * d[0];
    };
    for (int kb = 0; kb < nb && poison_; ++kb) {   // another rank's band cell (FENICE_CHECK_HALO: NaN, so a read of it shows)
        if (on(kb)) continue;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        C.W[static_cast<size_t>(kb)].fill(nan);
        for (State& g : C.ug[static_cast<size_t>(kb)]) g.fill(nan);
        C.H[static_cast<size_t>(kb)].fill(nan);
    }
    // (each band cell its own fit: the cells in parallel, the same bits)
    const std::vector<int>& mine = share_band();
    const int nmine = static_cast<int>(mine.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (int t = 0; t < nmine; ++t) {
        const int kb = mine[static_cast<size_t>(t)];
        C.H[static_cast<size_t>(kb)].fill(0.0);
        const Band3& b = C.band[static_cast<size_t>(kb)];
        const State W = fluid_.cons_to_prim(C.Uz[static_cast<size_t>(b.slot)]);
        const bool rel = opt_.moving && b.walled;
        double xb[3] = {0.0, 0.0, 0.0}, Wr[3] = {W[1], W[2], W[4]};   // the cell's velocity relative to the rigid motion at its position
        if (rel) {
            position(kb, xb);
            double ur[3];
            rigid(xb, ur);
            for (int a = 0; a < 3; ++a) Wr[a] = W[kVel[a]] - ur[a];
        }
        double g[3][kNVar] = {}, diff[26][kNVar];   // diff: the neighbours' differences from the cell
        State lo = W, hi = W;
        for (int e = 0; e < b.n; ++e) {
            const State Wn = neighbour(b, e);
            for (int q = 0; q < kNVar; ++q) {
                lo[q] = std::min(lo[q], Wn[q]);
                hi[q] = std::max(hi[q], Wn[q]);
                diff[e][q] = Wn[q] - W[q];
            }
            for (int a = 0; a < 3 && rel; ++a) diff[e][kVel[a]] -= cross(b.d[e], a);
        }
        C.lo[static_cast<size_t>(kb)] = lo;
        C.hi[static_cast<size_t>(kb)] = hi;
        const bool quad = b.walled && b.quad;
        if (quad) {   // the velocity takes the quadratic fit below
            double t[6] = {};
            pair_sum(b.n, b.pr, 6, t, [&](int e, double* o) {
                for (int a = 0; a < 3; ++a) {
                    o[2 * a] = b.w[e] * b.d[e][a] * diff[e][0];
                    o[2 * a + 1] = b.w[e] * b.d[e][a] * diff[e][3];
                }
            });
            for (int a = 0; a < 3; ++a) {
                g[a][0] = t[2 * a];
                g[a][3] = t[2 * a + 1];
            }
        } else {
            pair_sum(b.n, b.pr, 3 * kNVar, &g[0][0], [&](int e, double* o) {
                for (int a = 0; a < 3; ++a)
                    for (int q = 0; q < kNVar; ++q) o[a * kNVar + q] = b.w[e] * b.d[e][a] * diff[e][q];
            });
        }
        std::array<State, 3> out{};
        if (b.walled) {
            double rv[9];
            for (int a = 0; a < 3; ++a)
                for (int bb = 0; bb < 3; ++bb) rv[3 * a + bb] = g[bb][kVel[a]];
            // the wall rows' parts (velocity rows 0-8, the curvature balance of p 9-11 and of rho 12-14), summed by pairs
            double wt[15] = {};
            if (!quad || !viscous) pair_sum(b.nw, b.wpr, 15, wt, [&](int e, double* o) {
                for (int q = 0; q < 15; ++q) o[q] = 0.0;
                if (viscous) {
                    for (int a = 0; a < 3; ++a)
                        for (int bb = 0; bb < 3; ++bb) o[3 * a + bb] = -(b.wv[e] * (rel ? Wr[a] : W[kVel[a]]) * b.wd[e][bb]);
                    for (int bb = 0; bb < 3 && b.wr[e]; ++bb) o[bb] = -(b.wv[e] * (W[1] - 2.0 * road_speed_) * b.wd[e][bb]);
                    return;
                }
                const double* nf = b.wn[e];
                double un = W[1] * nf[0] + W[2] * nf[1] + W[4] * nf[2];
                double t[3] = {W[1] - un * nf[0], W[2] - un * nf[1], W[4] - un * nf[2]};
                if (rel) {   // the row: u~ . n = -(spin's velocity) . n at the wall point (round; else u~ . n = 0: the wall moves with the
                             // rigid velocity there); the curvature balance relative to the translation
                    un = 0.0;
                    if (opt_.round) {
                        double xw[3], uw[3];
                        for (int a = 0; a < 3; ++a) xw[a] = xb[a] + b.wd[e][a];
                        rigid(xw, uw);
                        for (int a = 0; a < 3; ++a) un += (Wr[a] + uw[a] - ub[a]) * nf[a];
                    } else {
                        for (int a = 0; a < 3; ++a) un += Wr[a] * nf[a];
                    }
                    double vn = 0.0;
                    for (int a = 0; a < 3; ++a) vn += (W[kVel[a]] - ub[a]) * nf[a];
                    for (int a = 0; a < 3; ++a) t[a] = W[kVel[a]] - ub[a] - vn * nf[a];
                }
                const double rhs = -b.wv[e] * un;
                for (int a = 0; a < 3; ++a)
                    for (int bb = 0; bb < 3; ++bb) o[3 * a + bb] = rhs * nf[a] * b.wd[e][bb];
                const double ut = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
                const double wgt = std::max(0.0, 1.0 - std::abs(un) / (kCutCurvAlpha * ut + 1e-300));
                double Kt[3];
                std::array<double, 6> K = C.bend[static_cast<size_t>(b.wc[e])];
                mirror_moments(K.data(), b.wm[e]);
                apply_sym3(K.data(), t, Kt);
                const double dpdn = wgt * W[0] * (t[0] * Kt[0] + t[1] * Kt[1] + t[2] * Kt[2]);
                const double cs = fluid_.sound_speed(W[3], W[0]);
                for (int a = 0; a < 3; ++a) {
                    o[9 + a] = nf[a] * dpdn;
                    o[12 + a] = nf[a] * dpdn / (cs * cs);
                }
            });
            for (int q = 0; q < 9; ++q) rv[q] += wt[q];
            for (int a = 0; a < 3; ++a) {
                g[a][3] += wt[9 + a];
                g[a][0] += wt[12 + a];
            }
            for (const int q : {0, 3}) {
                const double r[3] = {g[0][q], g[1][q], g[2][q]};
                double y[3];
                apply_sym3(b.invs, r, y);
                for (int a = 0; a < 3; ++a) out[static_cast<size_t>(a)][static_cast<size_t>(q)] = y[a];
            }
            for (int p0 = 0; p0 < 9 && !quad; ++p0) {
                double z = 0.0;
                for (int p1 = 0; p1 < 9; ++p1) z += b.invv[p0 * 9 + p1] * rv[p1];
                out[static_cast<size_t>(p0 % 3)][static_cast<size_t>(kVel[p0 / 3])] = z;
            }
            if (b.quad) {   // the velocity's quadratic fit replaces the linear one: gradient at the position and H
                const Quad3& q3 = C.quad[static_cast<size_t>(kb)];
                double all[27] = {};   // per component its nine coefficients
                pair_sum(b.n, b.pr, 27, all, [&](int e, double* o) {
                    for (int a = 0; a < 3; ++a)
                        for (int p0 = 0; p0 < 9; ++p0) o[9 * a + p0] = q3.qn[e][p0] * diff[e][kVel[a]];
                });
                for (int a = 0; a < 3; ++a) {
                    double* const x = all + 9 * a;
                    for (int p0 = 0; p0 < 9; ++p0) x[p0] -= (rel ? Wr[a] : W[kVel[a]]) * q3.qs[p0];
                    for (int p0 = 0; p0 < 9 && a == 0 && (opt_.road[2] || opt_.road[3]); ++p0) x[p0] += 2.0 * road_speed_ * q3.qr[p0];
                    for (int bb = 0; bb < 3; ++bb) out[static_cast<size_t>(bb)][static_cast<size_t>(kVel[a])] = x[bb] / h;
                    for (int q = 0; q < 6; ++q) C.H[static_cast<size_t>(kb)][static_cast<size_t>(6 * a + q)] = x[3 + q] / (h * h);
                }
            }
        } else {
            for (int q = 0; q < kNVar; ++q) {
                const double r[3] = {g[0][q], g[1][q], g[2][q]};
                double y[3];
                apply_sym3(b.inv, r, y);
                for (int a = 0; a < 3; ++a) out[static_cast<size_t>(a)][static_cast<size_t>(q)] = y[a];
            }
        }
        if (rel)   // the rigid motion's gradient, d u_a / d x_bb = (omega x)_{a bb}
            for (int a = 0; a < 3; ++a)
                for (int bb = 0; bb < 3; ++bb) {
                    double e[3] = {0.0, 0.0, 0.0};
                    e[bb] = 1.0;
                    out[static_cast<size_t>(bb)][static_cast<size_t>(kVel[a])] += cross(e, a);
                }
        C.W[static_cast<size_t>(kb)] = W;
        C.ug[static_cast<size_t>(kb)] = out;
    }
    for (const int kb : mine) {   // a linked sliver: its master's fit
        const int r = C.link[static_cast<size_t>(C.band[static_cast<size_t>(kb)].slot)];
        if (r < 0) continue;
        const size_t km = static_cast<size_t>(C.band_of[static_cast<size_t>(r)]);
        C.W[static_cast<size_t>(kb)] = C.W[km];
        C.ug[static_cast<size_t>(kb)] = C.ug[km];
        C.H[static_cast<size_t>(kb)] = C.H[km];
    }
}

// the limited value of band cell kb at point x (its own state where the extrapolation would leave the physical states)
State CutWall3::value(int kb, const double* off) const {
    const Cut3& C = *c_;
    State W = C.W[static_cast<size_t>(kb)];
    for (int q = 0; q < kNVar; ++q)
        for (int a = 0; a < 3; ++a) W[q] += C.lg[static_cast<size_t>(kb)][static_cast<size_t>(a)][q] * off[a];
    if (!(W[0] > 0.0 && W[3] > 0.0)) W = C.W[static_cast<size_t>(kb)];
    return W;
}

void CutWall3::reconstruct(const FaceState& set_face_state, const Ghost& ghost, const std::vector<char>* first_order, bool fits_made) {
    Cut3& C = *c_;
    if (!fits_made) fit();
    const int nb = static_cast<int>(C.band.size());
    C.lg.resize(C.band.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (int kb = 0; kb < nb; ++kb) {
        if (!on(kb)) {
            if (poison_)
                for (State& g : C.lg[static_cast<size_t>(kb)]) g.fill(std::numeric_limits<double>::quiet_NaN());
            continue;
        }
        const Band3& b = C.band[static_cast<size_t>(kb)];
        const State& W = C.W[static_cast<size_t>(kb)];
        std::array<State, 3> gr = C.ug[static_cast<size_t>(kb)];
        const State &lo = C.lo[static_cast<size_t>(kb)], &hi = C.hi[static_cast<size_t>(kb)];
        // Barth-Jespersen: no value at a wetted face point or the wall point leaves the range of the neighbours
        double px[7][3];
        int np = 0;
        for (int sd = 0; sd < 6; ++sd) {
            if (!(b.fb[sd] > 0.0)) continue;
            for (int a = 0; a < 3; ++a) px[np][a] = b.fd[sd][a];
            ++np;
        }
        if (b.cutk >= 0) {
            for (int a = 0; a < 3; ++a) px[np][a] = b.wdo[a];
            ++np;
        }
        for (int q = 0; q < kNVar; ++q) {
            double phi = 1.0;
            for (int t = 0; t < np; ++t) {
                double dq = 0.0;
                for (int a = 0; a < 3; ++a) dq += gr[static_cast<size_t>(a)][q] * px[t][a];
                if (dq > 0.0) phi = std::min(phi, (hi[q] - W[q]) / dq);
                else if (dq < 0.0) phi = std::min(phi, (lo[q] - W[q]) / dq);
            }
            for (int a = 0; a < 3; ++a) gr[static_cast<size_t>(a)][q] *= phi;
        }
        C.lg[static_cast<size_t>(kb)] = gr;
    }
    for (int kb = 0; kb < nb; ++kb) {   // a linked sliver: its master's limited gradient
        const int r = C.link[static_cast<size_t>(C.band[static_cast<size_t>(kb)].slot)];
        if (r < 0 || !on(kb)) continue;
        C.lg[static_cast<size_t>(kb)] = C.lg[static_cast<size_t>(C.band_of[static_cast<size_t>(r)])];
    }
    // the face states of the band's faces (each side that is a band cell, at the wetted point). The sides of the domain keep theirs, except those of
    // gives_side: a face there takes the fit's value too, with periodic z also its twin across the seam, otherwise
    // the side's ghost of it on the outer side, so that every layer sees the same face states
    const bool zper = opt_.zper;
    fo_.clear();
    if (first_order) {
        fo_.resize(C.band.size());
        for (int kb = 0; kb < nb; ++kb) fo_[static_cast<size_t>(kb)] = (*first_order)[static_cast<size_t>(C.band[static_cast<size_t>(kb)].slot)];
        for (const char f : fo_) first_order_ += f ? 1 : 0;
    }
    // (each side of a face is written by one band cell: the cells in parallel)
    std::vector<std::exception_ptr> error(C.band.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (int kb = 0; kb < nb; ++kb) {
        if (!on(kb)) continue;
        try {
        const Band3& b = C.band[static_cast<size_t>(kb)];
        for (int sd = 0; sd < 6; ++sd) {
            if (!(b.fb[sd] > 0.0) || (b.fn[sd] < 0 && !gives_side(sd))) continue;
            // positivity_fallback: a face next to a flagged cell is first order (the cell value)
            const bool fo = first_order && (fo_[static_cast<size_t>(kb)] || (b.fn[sd] >= 0 && (*first_order)[static_cast<size_t>(C.s(b.fn[sd]))]));
            const State V = fo ? C.Uz[static_cast<size_t>(b.slot)] : point_state(value(kb, b.fd[sd]));
            set_face_state(b.fg[sd], sd % 2 == 0, V);
            if (b.fn[sd] >= 0) continue;
            if (sd >= 4 && zper) {   // the same face seen from the other end of the mesh
                const int c = b.cell, i = c % m_.nx, j = (c / m_.nx) % m_.ny;
                set_face_state(m_.zface(i, j, sd == 4 ? m_.nz : 0), sd == 4, V);
            } else {
                set_face_state(b.fg[sd], sd % 2 != 0, ghost(sd, V));
            }
        }
        } catch (...) {
            error[static_cast<size_t>(kb)] = std::current_exception();
        }
    }
    for (const std::exception_ptr& e : error)
        if (e) std::rethrow_exception(e);
    C.grad = true;
}

void CutWall3::fluxes(bool reconstructed, const Held& held, const FaceFlux& face_flux, const CellWrite& set_R, double& S) {
    Cut3& C = *c_;
    const CutGeometry3& g = C.g;
    const Mesh& m = m_;
    const double A[3] = {m.dy * m.dz, m.dx * m.dz, m.dx * m.dy}, V = m.cell_volume();
    double fx = 0.0, fy = 0.0, mz = 0.0, power = 0.0;
    std::array<double, 6> l6{};
    // a moving body: the wall moves along its normal with the translation (round: its spin moves it along itself), else with the rigid velocity
    // at the wall point
    const double ub0[3] = {body_.pose().u, body_.pose().v, body_.pose().w};
    if (opt_.moving) conv_.assign(g.cut.size(), State{});
    // (each cut cell's wall in parallel; the loads, the power and the speed bound summed after it in the cells' order: the same bits)
    const int ncut = static_cast<int>(g.cut.size());
    std::vector<double> pws(g.cut.size(), 0.0), qws(g.cut.size(), 0.0), sms(g.cut.size(), 0.0);
    std::vector<std::exception_ptr> error(g.cut.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (int ic = 0; ic < ncut; ++ic) {
        try {
        const size_t kc = static_cast<size_t>(ic);
        double sk = 0.0;
        const int c = g.cut[kc];
        if (!active_.empty() && !held(c)) continue;   // a rank's share: another rank's cut cell (its results gathered below)
        const int sc = C.s(c), kb = C.band_of[static_cast<size_t>(sc)];
        const Band3& b = C.band[static_cast<size_t>(kb)];
        const State Wc = fluid_.cons_to_prim(C.Uz[static_cast<size_t>(sc)]);
        State Ww = Wc;
        if (reconstructed && C.grad) Ww = value(kb, b.wdo);
        if (reconstructed && C.grad && !fo_.empty() && fo_[static_cast<size_t>(kb)]) Ww = Wc;   // positivity_fallback: a flagged cell's own state
        const auto& wv = g.wall_vec[kc];
        const double L = std::sqrt(wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2]);
        double ub[3] = {ub0[0], ub0[1], ub0[2]};
        if (opt_.moving && !opt_.round) rigid(g.wall_mid[kc].data(), ub);
        double pw = Ww[3];
        if (L > 0.0) {
            const double nf[3] = {wv[0] / L, wv[1] / L, wv[2] / L};
            double un = Ww[1] * nf[0] + Ww[2] * nf[1] + Ww[4] * nf[2];
            const double t[3] = {Ww[1] - un * nf[0], Ww[2] - un * nf[1], Ww[4] - un * nf[2]};
            const double ut = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
            if (opt_.moving) un -= ub[0] * nf[0] + ub[1] * nf[1] + ub[2] * nf[2];   // relative to the wall
            const State in = fluid_.prim_to_cons({Ww[0], un, ut, Ww[3], 0.0}), mirror = fluid_.prim_to_cons({Ww[0], -un, ut, Ww[3], 0.0});
            double smax = 0.0;
            const double pstar = riemann_.face_flux(in, mirror, 0, smax)[1];
            sk = std::max(sk, smax);
            // the shock-face sensor across the wetted faces and the wall itself (as in 2-D)
            double phi = 1.0;
            const double tb = opt_.shock_blend;
            if (tb > 0.0) {
                const double pc = Wc[3] + fluid_.p_inf;
                double sv = std::abs(pstar - Ww[3]) / std::min(pstar + fluid_.p_inf, Ww[3] + fluid_.p_inf);
                for (int sd = 0; sd < 6; ++sd) {
                    if (b.fn[sd] < 0 || !(b.fb[sd] > 0.0)) continue;
                    const double pn = fluid_.cons_to_prim(C.Uz[static_cast<size_t>(C.s(b.fn[sd]))])[3] + fluid_.p_inf;
                    sv = std::max(sv, std::abs(pn - pc) / std::min(pn, pc));
                }
                phi = sv > tb ? std::min((sv - tb) / tb, 1.0) : 0.0;
            }
            pw = Ww[3] + phi * (pstar - Ww[3]);
        }
        // a moving sphere, its wall frozen for the step: the transpiration (the cell's own state at the wall's normal velocity, given back
        // at the remap) and the work of the pressure, as in 2-D
        State tr{};
        double qw = 0.0;
        if (opt_.moving && L > 0.0) {
            qw = wv[0] * ub[0] + wv[1] * ub[1] + wv[2] * ub[2];
            const State& own = C.Uz[static_cast<size_t>(sc)];
            for (int q = 0; q < kNVar; ++q) tr[q] = own[q] * qw;
            conv_[kc] = tr;
        }
        if (held(c)) {
            State out{};
            for (int dax = 0; dax < 3; ++dax) {
                const State& Flo = *face_flux(b.fg[2 * dax]);
                const State& Fhi = *face_flux(b.fg[2 * dax + 1]);
                const double blo = b.fb[2 * dax] * A[dax], bhi = b.fb[2 * dax + 1] * A[dax];
                for (int q = 0; q < kNVar; ++q) out[q] += Fhi[q] * bhi - Flo[q] * blo;
            }
            for (int a = 0; a < 3; ++a) out[kVel[a]] += pw * wv[static_cast<size_t>(a)];
            if (opt_.moving) {
                for (int q = 0; q < kNVar; ++q) out[q] += tr[q];
                out[3] += pw * qw;
            }
            const double vol = g.alpha[kc] * V;
            State r;
            for (int q = 0; q < kNVar; ++q) r[q] = -out[q] / vol;
            set_R(c, r);
        }
        pws[kc] = pw;
        qws[kc] = qw;
        if (g.root[kc] == c && g.alpha[kc] < 1.0) {   // (a moving wall: the speed relative to it counts too, as in 2-D)
            double v = std::sqrt(Wc[1] * Wc[1] + Wc[2] * Wc[2] + Wc[4] * Wc[4]);
            if (opt_.moving) {
                const double ru = Wc[1] - ub[0], rv = Wc[2] - ub[1], rw = Wc[4] - ub[2];
                v = std::max(v, std::sqrt(ru * ru + rv * rv + rw * rw));
            }
            const double a = v + fluid_.sound_speed(Wc[3], Wc[0]);
            sk = std::max(sk, a / g.alpha[kc]);
        }
        sms[kc] = sk;
        } catch (...) {
            error[static_cast<size_t>(ic)] = std::current_exception();
        }
    }
    for (const std::exception_ptr& e : error)
        if (e) std::rethrow_exception(e);
    if (!active_.empty()) {   // a rank's share: every cut cell's results from the rank that holds it, then the sums in the serial order
        const size_t w = opt_.moving ? 4 + kNVar : 4;
        std::vector<double> mine, all;
        for (size_t kc = 0; kc < g.cut.size(); ++kc) {
            if (!held(g.cut[kc])) continue;
            mine.insert(mine.end(), {static_cast<double>(kc), pws[kc], qws[kc], sms[kc]});
            if (opt_.moving) mine.insert(mine.end(), conv_[kc].begin(), conv_[kc].end());
        }
        gather_(mine, all);
        if (all.size() != w * g.cut.size()) throw std::logic_error("cut-cell wall: the ranks do not hold every cut cell once");
        for (size_t k = 0; k < all.size(); k += w) {
            const size_t kc = static_cast<size_t>(all[k]);
            pws[kc] = all[k + 1];
            qws[kc] = all[k + 2];
            sms[kc] = all[k + 3];
            if (opt_.moving)
                for (int q = 0; q < kNVar; ++q) conv_[kc][q] = all[k + 4 + static_cast<size_t>(q)];
        }
    }
    for (size_t kc = 0; kc < g.cut.size(); ++kc) {
        S = std::max(S, sms[kc]);
        const double pw = pws[kc], qw = qws[kc];
        const auto& wv = g.wall_vec[kc];
        const double pl = pw - opt_.load_pressure;
        fx += pl * wv[0];
        fy += pl * wv[1];
        mz += (g.wall_mid[kc][0] - opt_.cx) * pl * wv[1] - (g.wall_mid[kc][1] - opt_.cy) * pl * wv[0];
        if (opt_.moving) {   // the whole force and moment about the centre, and the wall's power
            const double F[3] = {pw * wv[0], pw * wv[1], pw * wv[2]};
            const double r[3] = {g.wall_mid[kc][0] - opt_.cx, g.wall_mid[kc][1] - opt_.cy, g.wall_mid[kc][2] - opt_.cz};
            l6[0] += F[0];
            l6[1] += F[1];
            l6[2] += F[2];
            l6[3] += r[1] * F[2] - r[2] * F[1];
            l6[4] += r[2] * F[0] - r[0] * F[2];
            l6[5] += r[0] * F[1] - r[1] * F[0];
            power -= pw * qw;
        }
    }
    loads_ = {fx, fy, mz};
    loads6_ = l6;
    power_ = power;
}

void CutWall3::link_residuals(const Held& held, const CellRead& residual_of, const CellWrite& set_R) const {
    const Cut3& C = *c_;
    const double V = m_.cell_volume();
    for (const std::vector<int>& grp : C.groups) {
        if (std::none_of(grp.begin(), grp.end(), [&](int c) { return held(c); })) continue;
        State sum{};
        double vol = 0.0;
        for (const int c : grp) {
            const double v = C.alpha[static_cast<size_t>(C.s(c))] * V;
            const State& r = residual_of(c);
            for (int q = 0; q < kNVar; ++q) sum[q] += r[q] * v;
            vol += v;
        }
        for (int q = 0; q < kNVar; ++q) sum[q] /= vol;
        for (const int c : grp)
            if (held(c)) set_R(c, sum);
    }
}

void CutWall3::link_states() {
    Cut3& C = *c_;
    const double V = m_.cell_volume();
    for (const std::vector<int>& grp : C.groups) {
        State sum{};
        double vol = 0.0;
        for (const int c : grp) {
            const double v = C.alpha[static_cast<size_t>(C.s(c))] * V;
            for (int q = 0; q < kNVar; ++q) sum[q] += C.Uz[static_cast<size_t>(C.s(c))][q] * v;
            vol += v;
        }
        for (int q = 0; q < kNVar; ++q) sum[q] /= vol;
        for (const int c : grp) C.Uz[static_cast<size_t>(C.s(c))] = sum;
    }
}

void CutWall3::srd_closure(const Held& keep, std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const {
    const Cut3& C = *c_;
    const int ns = static_cast<int>(C.srd.size());
    const size_t nt = C.touched.size();
    // every touched cell and neighbourhood, or with `keep` the touched cells kept (and the masters of kept slivers), the neighbourhoods
    // they take a share of (`grad_on`), and those whose averages these neighbourhoods' gradients read (`avg_on`)
    cell_on.assign(nt, keep ? 0 : 1);
    grad_on.assign(static_cast<size_t>(ns), keep ? 0 : 1);
    avg_on.assign(static_cast<size_t>(ns), keep ? 0 : 1);
    if (keep && ns > 0) {
        for (size_t t = 0; t < nt; ++t)
            if (keep(C.zone[static_cast<size_t>(C.touched[t])])) cell_on[t] = 1;
        for (const std::vector<int>& grp : C.groups) {
            bool kept = false;
            for (size_t t = 1; t < grp.size(); ++t) kept = kept || keep(grp[t]);
            const int tm = C.touched_slot[static_cast<size_t>(C.s(grp[0]))];
            if (kept && tm >= 0) cell_on[static_cast<size_t>(tm)] = 1;
        }
        srd_sources(cell_on, grad_on, avg_on);
    }
}

void CutWall3::srd_sources(const std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const {
    const Cut3& C = *c_;
    for (size_t t = 0; t < C.touched.size(); ++t) {
        if (!cell_on[t]) continue;
        const int sc = C.srd_of[static_cast<size_t>(C.touched[t])];
        if (sc >= 0) grad_on[static_cast<size_t>(sc)] = 1;
    }
    for (size_t si = 0; si < C.srd.size(); ++si) {
        const Srd3& e = C.srd[si];
        for (int t = 0; t < e.nm && !grad_on[si]; ++t) {
            const int tm = C.touched_slot[static_cast<size_t>(e.mem[t])];
            if (tm >= 0 && cell_on[static_cast<size_t>(tm)]) grad_on[si] = 1;
        }
    }
    srd_averages(grad_on, avg_on);
}

void CutWall3::srd_averages(const std::vector<char>& grad_on, std::vector<char>& avg_on) const {
    const Cut3& C = *c_;
    for (size_t si = 0; si < C.srd.size(); ++si) {
        if (!grad_on[si]) continue;
        avg_on[si] = 1;
        const Srd3& e = C.srd[si];
        if (!e.grad) continue;
        for (int t = 0; t < e.nk; ++t) {
            const int sk = C.srd_of[static_cast<size_t>(e.k[t])];
            if (sk >= 0) avg_on[static_cast<size_t>(sk)] = 1;
        }
    }
}

void CutWall3::srd_widen(std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const {
    const Cut3& C = *c_;
    for (size_t si = 0; si < C.srd.size(); ++si) {
        if (!grad_on[si]) continue;
        const Srd3& e = C.srd[si];
        cell_on[static_cast<size_t>(C.touched_slot[static_cast<size_t>(e.slot)])] = 1;
        for (int t = 0; t < e.nm; ++t) cell_on[static_cast<size_t>(C.touched_slot[static_cast<size_t>(e.mem[t])])] = 1;
    }
    srd_sources(cell_on, grad_on, avg_on);
}

std::vector<char> CutWall3::needed_slots(const Held& held) const {
    const Cut3& C = *c_;
    if (active_.empty()) return {};
    std::vector<char> need(C.zone.size(), 0);
    const auto mark = [&](int sn) {
        if (sn >= 0) need[static_cast<size_t>(sn)] = 1;
    };
    // the fits of the active band cells (the cell, its fit's neighbours, the cells across its wetted faces: the first-order fallback and
    // the shock sensor, and a sliver's master)
    for (size_t kb = 0; kb < C.band.size(); ++kb) {
        const Band3& b = C.band[kb];
        if (!active_[kb] && !held(b.cell)) continue;
        mark(b.slot);
        mark(b.wall_sample);
        if (!samples_.empty() && b.cutk >= 0 && held(b.cell) && samples_[static_cast<size_t>(b.cutk)].first >= 0) mark(C.s(samples_[static_cast<size_t>(b.cutk)].first));   // its wall law
        for (int e = 0; e < b.n; ++e) mark(b.nb[e]);
        for (int sd = 0; sd < 6; ++sd)
            if (b.fn[sd] >= 0) mark(C.s(b.fn[sd]));
        mark(C.link[static_cast<size_t>(b.slot)]);
    }
    // the redistribution of the held cells (post_stage(held)): the averages it takes and the touched cells it writes
    std::vector<char> cell_on, grad_on, avg_on;
    srd_closure(held, cell_on, grad_on, avg_on);
    srd_widen(cell_on, grad_on, avg_on);   // (the guard reads the cells of the neighbourhoods round the held ones)
    for (size_t t = 0; t < C.touched.size(); ++t)
        if (cell_on[t]) mark(C.touched[t]);
    for (size_t si = 0; si < C.srd.size(); ++si) {
        const Srd3& e = C.srd[si];
        if (avg_on[si]) {
            mark(e.slot);
            for (int t = 0; t < e.nm; ++t) mark(e.mem[t]);
        }
        if (grad_on[si] && e.grad)
            for (int t = 0; t < e.nk; ++t) mark(e.k[t]);
    }
    // the link groups with a held cell (link_states, and a held sliver's master after the redistribution)
    for (const std::vector<int>& grp : C.groups) {
        bool any = false;
        for (const int c : grp) any = any || held(c);
        if (any)
            for (const int c : grp) mark(C.s(c));
    }
    for (size_t t = 0; t < C.zone.size(); ++t)
        if (held(C.zone[t])) need[t] = 1;
    return need;
}

void CutWall3::srd_linear(SrdOf of, const Field& U, const Field* scalars, const std::vector<char>& grad_on, const std::vector<char>& avg_on, SrdLinear& L) const {
    const Cut3& C = *c_;
    const double V = m_.cell_volume();
    const int ns = static_cast<int>(C.srd.size());
    // the neighbourhood averages, from the states before the redistribution
    L.Q.resize(C.srd.size());
    L.g.resize(C.srd.size());
    const size_t ncarried = scalars ? 2 : 0;
    L.mean.resize(scalars ? C.srd.size() : 0);   // per unit mass
    // (each neighbourhood its own average and gradient: in parallel, the same bits)
#pragma omp parallel for schedule(static) if (ns >= kOmpMinHeavyWork)
    for (int si = 0; si < ns; ++si) {
        if (!avg_on[static_cast<size_t>(si)]) continue;
        const Srd3& e = C.srd[static_cast<size_t>(si)];
        const double vc = C.srd_alpha[static_cast<size_t>(e.slot)] * C.lalpha[static_cast<size_t>(e.slot)] * V;
        State sum;
        for (int q = 0; q < kNVar; ++q) sum[q] = vc * U[static_cast<size_t>(e.slot)][q];
        for (int t = 0; t < e.nm; ++t) {
            const double v = e.beta * C.lalpha[static_cast<size_t>(e.mem[t])] * V / C.srd_count[static_cast<size_t>(e.mem[t])];
            State Um = U[static_cast<size_t>(e.mem[t])];
            mirror_state(Um, e.mf[t]);
            for (int q = 0; q < kNVar; ++q) sum[q] += v * Um[q];
        }
        for (size_t q = 0; q < ncarried; ++q) {
            double a = vc * (*scalars)[static_cast<size_t>(e.slot)][q];
            for (int t = 0; t < e.nm; ++t)
                a += e.beta * C.lalpha[static_cast<size_t>(e.mem[t])] * V / C.srd_count[static_cast<size_t>(e.mem[t])] * (*scalars)[static_cast<size_t>(e.mem[t])][q];
            L.mean[static_cast<size_t>(si)][q] = a / sum[0];
        }
        for (int q = 0; q < kNVar; ++q) L.Q[static_cast<size_t>(si)][q] = sum[q] / e.vhat;
    }
    const auto nb_value = [&](int sn) -> const State& {
        const int sk = C.srd_of[static_cast<size_t>(sn)];
        return sk >= 0 ? L.Q[static_cast<size_t>(sk)] : U[static_cast<size_t>(sn)];
    };
    // their limited gradients: no value at the members' positions leaves the range of the neighbourhoods round
#pragma omp parallel for schedule(static) if (ns >= kOmpMinHeavyWork)
    for (int si = 0; si < ns; ++si) {
        if (!grad_on[static_cast<size_t>(si)]) continue;
        const Srd3& e = C.srd[static_cast<size_t>(si)];
        const State& Qs = L.Q[static_cast<size_t>(si)];
        std::array<State, 3> gr{};
        State lo = Qs, hi = Qs;
        if (e.grad) {
            // a no-slip wall's momentum (the density of the neighbourhood times the rigid velocity at the wall point; zero for a fixed body) is
            // a value of the range: the cells' states alone gave the wall-side extremum a zero slope, a first-order cut
            // (not on a slip wall: the gas slides along it, and the wall's velocity is not the gas's there; with a wall law the gas slides too, but
            // its layer slows down towards the wall's velocity)
            if (of != SrdOf::Scalars && opt_.viscous) {
                double uw[3] = {0.0, 0.0, 0.0};
                if (opt_.moving) rigid(e.wp, uw);
                for (int a = 0; a < 3; ++a) {
                    const double mw = Qs[0] * uw[a];
                    lo[kMom[a]] = std::min(lo[kMom[a]], mw);
                    hi[kMom[a]] = std::max(hi[kMom[a]], mw);
                }
            }
            double gs[3 * kNVar] = {};
            pair_sum(e.nk, e.kpr, 3 * kNVar, gs, [&](int t, double* o) {
                State Vk = nb_value(e.k[t]);
                mirror_state(Vk, e.kf[t]);
                for (int q = 0; q < kNVar; ++q) {
                    const double dq = Vk[q] - Qs[q];
                    for (int a = 0; a < 3; ++a) o[a * kNVar + q] = e.w[t] * e.d[t][a] * dq;
                    lo[q] = std::min(lo[q], Vk[q]);
                    hi[q] = std::max(hi[q], Vk[q]);
                }
            });
            for (int a = 0; a < 3; ++a)
                for (int q = 0; q < kNVar; ++q) gr[static_cast<size_t>(a)][q] = gs[a * kNVar + q];
            for (int q = 0; q < kNVar; ++q) {
                const double r[3] = {gr[0][q], gr[1][q], gr[2][q]};
                double y[3];
                apply_sym3(e.inv, r, y);
                double phi = 1.0;
                for (int t = 0; t <= e.nm; ++t) {
                    const double* od = t == 0 ? e.d0 : e.dm[t - 1];
                    double dq = 0.0;
                    for (int a = 0; a < 3; ++a) dq += y[a] * od[a];
                    if (dq > 0.0) phi = std::min(phi, (hi[q] - Qs[q]) / dq);
                    else if (dq < 0.0) phi = std::min(phi, (lo[q] - Qs[q]) / dq);
                }
                for (int a = 0; a < 3; ++a) gr[static_cast<size_t>(a)][q] = y[a] * phi;
            }
            if (of == SrdOf::States) {
                State change[27];
                for (int t = 0; t <= e.nm; ++t) {
                    const double* od = t == 0 ? e.d0 : e.dm[t - 1];
                    for (int q = 0; q < kNVar; ++q) {
                        double dq = 0.0;
                        for (int a = 0; a < 3; ++a) dq += gr[static_cast<size_t>(a)][q] * od[a];
                        change[t][q] = dq;
                    }
                }
                const double scale = cut_positive_scale(fluid_, Qs, change, e.nm + 1);
                for (int a = 0; a < 3; ++a)
                    for (int q = 0; q < kNVar; ++q) gr[static_cast<size_t>(a)][q] *= scale;
            }
        }
        L.g[static_cast<size_t>(si)] = gr;
    }
}

void CutWall3::srd_sums(const SrdLinear& L, const Field& U, const Field* scalars, const std::vector<char>& cell_on, const std::vector<char>& grad_on, std::vector<State>& sums,
                        std::vector<std::array<double, 2>>& carried) const {
    const Cut3& C = *c_;
    const int ns = static_cast<int>(C.srd.size());
    // every touched cell: alpha times its own neighbourhood's state at its position, plus beta / N times each other one's
    const size_t ncarried = scalars ? 2 : 0;
    sums.resize(C.touched.size());
    carried.assign(scalars ? C.touched.size() : 0, {});
    for (size_t t = 0; t < C.touched.size(); ++t) {
        if (!cell_on[t]) continue;
        const int sn = C.touched[t], sc = C.srd_of[static_cast<size_t>(sn)];
        for (int q = 0; q < kNVar; ++q)
            sums[t][q] = C.srd_alpha[static_cast<size_t>(sn)] * (sc >= 0 ? L.at(static_cast<size_t>(sc), C.srd[static_cast<size_t>(sc)].d0, q) : U[static_cast<size_t>(sn)][q]);
        for (size_t q = 0; q < ncarried; ++q)
            carried[t][q] = C.srd_alpha[static_cast<size_t>(sn)] * (sc >= 0 ? L.at(static_cast<size_t>(sc), C.srd[static_cast<size_t>(sc)].d0, 0) * L.mean[static_cast<size_t>(sc)][q] : (*scalars)[static_cast<size_t>(sn)][q]);
    }
    for (int si = 0; si < ns; ++si) {
        if (!grad_on[static_cast<size_t>(si)]) continue;
        const Srd3& e = C.srd[static_cast<size_t>(si)];
        for (int t = 0; t < e.nm; ++t) {
            const int sn = e.mem[t];
            if (!cell_on[static_cast<size_t>(C.touched_slot[static_cast<size_t>(sn)])]) continue;
            const double wgt = e.beta / C.srd_count[static_cast<size_t>(sn)];
            State& a = sums[static_cast<size_t>(C.touched_slot[static_cast<size_t>(sn)])];
            for (int q = 0; q < kNVar; ++q) a[q] += mirror_odd(q, e.mf[t]) ? -wgt * L.at(static_cast<size_t>(si), e.dm[t], q) : wgt * L.at(static_cast<size_t>(si), e.dm[t], q);
            for (size_t q = 0; q < ncarried; ++q)
                carried[static_cast<size_t>(C.touched_slot[static_cast<size_t>(sn)])][q] += wgt * L.at(static_cast<size_t>(si), e.dm[t], 0) * L.mean[static_cast<size_t>(si)][q];
        }
    }
}

void CutWall3::post_stage(const Held& keep, Field* scalars, const Field* start, const Field* start_scalars) {
    Cut3& C = *c_;
    if (start) {
        redistribute_change(*start, keep, scalars, start_scalars);
    } else if (!C.srd.empty()) {
        std::vector<char> cell_on, grad_on, avg_on;
        srd_closure(keep, cell_on, grad_on, avg_on);
        srd_linear(SrdOf::States, C.Uz, scalars, grad_on, avg_on, C.of_states);
        std::vector<std::array<double, 2>> carried;
        srd_sums(C.of_states, C.Uz, scalars, cell_on, grad_on, C.acc, carried);
        for (size_t t = 0; t < C.touched.size(); ++t)
            if (cell_on[t]) {
                C.Uz[static_cast<size_t>(C.touched[t])] = C.acc[t];
                if (scalars) std::copy(carried[t].begin(), carried[t].end(), (*scalars)[static_cast<size_t>(C.touched[t])].begin());
            }
    }
    // a sliver's state: its master's (after the redistribution, which gave the master the volume of the whole control volume)
    for (const std::vector<int>& grp : C.groups)
        for (size_t t = 1; t < grp.size(); ++t) {
            C.Uz[static_cast<size_t>(C.s(grp[t]))] = C.Uz[static_cast<size_t>(C.s(grp[0]))];
            if (scalars) (*scalars)[static_cast<size_t>(C.s(grp[t]))] = (*scalars)[static_cast<size_t>(C.s(grp[0]))];
        }
}

void CutWall3::redistribute_change(const Field& start, const Held& keep, Field* scalars, const Field* start_scalars) {   // (CutWall2::redistribute_change)
    Cut3& C = *c_;
    if (C.srd.empty()) return;
    if (start.size() != C.Uz.size() || (scalars && (!start_scalars || start_scalars->size() != scalars->size())))
        throw std::logic_error("cut-cell wall: the states the stage began with are not those of its zone");
    const int ns = static_cast<int>(C.srd.size()), nz = static_cast<int>(C.Uz.size());
    const double V = m_.cell_volume(), p_inf = fluid_.type == EOS::Type::StiffenedGas ? fluid_.p_inf : 0.0;
    const auto pressure = [p_inf](const State& u) { return u[3] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / u[0] - p_inf; };   // (p + p_inf over gamma - 1)
    const auto slot_of = [](const Srd3& e, int t) { return static_cast<size_t>(t < 0 ? e.slot : e.mem[t]); };
    std::vector<char> cell_on, grad_on, avg_on;
    srd_closure(keep, cell_on, grad_on, avg_on);
    std::vector<char> cells = cell_on, grads = grad_on, avgs = avg_on;
    srd_widen(cells, grads, avgs);
    // the change of the stage, and the start with its redistributed change
    C.D.resize(C.Uz.size());
#pragma omp parallel for schedule(static) if (nz >= kOmpMinCellWork)
    for (int t = 0; t < nz; ++t)
        for (int q = 0; q < kNVar; ++q) C.D[static_cast<size_t>(t)][q] = C.Uz[static_cast<size_t>(t)][q] - start[static_cast<size_t>(t)][q];
    std::vector<std::array<double, 2>> none;
    srd_linear(SrdOf::Change, C.D, nullptr, grads, avgs, C.of_change);
    srd_sums(C.of_change, C.D, nullptr, cells, grads, C.acc, none);
    for (size_t t = 0; t < C.touched.size(); ++t)
        if (cells[t])
            for (int q = 0; q < kNVar; ++q) C.acc[t][q] = start[static_cast<size_t>(C.touched[t])][q] + C.acc[t][q];
    std::vector<State> turb;   // rho k and rho omega of the touched cells
    if (scalars) {
        C.DT.resize(scalars->size());   // (its other variables stay zero)
#pragma omp parallel for schedule(static) if (nz >= kOmpMinCellWork)
        for (int t = 0; t < nz; ++t)
            for (size_t q = 0; q < 2; ++q) C.DT[static_cast<size_t>(t)][q] = (*scalars)[static_cast<size_t>(t)][q] - (*start_scalars)[static_cast<size_t>(t)][q];
        srd_linear(SrdOf::Scalars, C.DT, nullptr, grad_on, avg_on, C.of_scalars);
        srd_sums(C.of_scalars, C.DT, nullptr, cell_on, grad_on, turb, none);
        for (size_t t = 0; t < C.touched.size(); ++t)
            if (cell_on[t])
                for (size_t q = 0; q < 2; ++q) turb[t][q] = (*start_scalars)[static_cast<size_t>(C.touched[t])][q] + turb[t][q];
    }
    // the neighbourhoods it leaves with a nearly empty cell
    std::vector<char> low(static_cast<size_t>(ns), 0);
#pragma omp parallel for schedule(static) if (ns >= kOmpMinHeavyWork)
    for (int si = 0; si < ns; ++si) {
        if (!grad_on[static_cast<size_t>(si)]) continue;
        const Srd3& e = C.srd[static_cast<size_t>(si)];
        State Q;
        const size_t own = slot_of(e, -1);
        for (int q = 0; q < kNVar; ++q) Q[q] = C.srd_alpha[own] * C.lalpha[own] * V * C.Uz[own][q];
        for (int t = 0; t < e.nm; ++t) {
            const size_t c = slot_of(e, t);
            const double v = e.beta * C.lalpha[c] * V / C.srd_count[c];
            State u = C.Uz[c];
            mirror_state(u, e.mf[t]);
            for (int q = 0; q < kNVar; ++q) Q[q] += v * u[q];
        }
        for (int q = 0; q < kNVar; ++q) Q[q] /= e.vhat;
        const double least_rho = kCutPositiveMargin * Q[0], least_p = kCutPositiveMargin * pressure(Q);
        for (int t = -1; t < e.nm; ++t) {
            const State& u = C.acc[static_cast<size_t>(C.touched_slot[slot_of(e, t)])];
            if (!(u[0] > least_rho) || !(pressure(u) > least_p)) low[static_cast<size_t>(si)] = 1;
        }
    }
    num_whole_ = static_cast<int>(std::count(low.begin(), low.end(), 1));
    if (num_whole_ > 0) {   // their exchange of the change taken back, that of the whole states in its place
        std::vector<char> low_avg(static_cast<size_t>(ns), 0);
        srd_averages(low, low_avg);
        srd_linear(SrdOf::States, C.Uz, scalars, low, low_avg, C.of_states);
        for (size_t si = 0; si < C.srd.size(); ++si) {
            if (!low[si]) continue;
            const Srd3& e = C.srd[si];
            for (int t = -1; t < e.nm; ++t) {
                const size_t c = slot_of(e, t), to = static_cast<size_t>(C.touched_slot[c]);
                if (!cell_on[to]) continue;
                const double w = t < 0 ? C.srd_alpha[c] : e.beta / C.srd_count[c];
                const double* od = t < 0 ? e.d0 : e.dm[t];
                const auto value = [&](const SrdLinear& L, int q) { return t >= 0 && mirror_odd(q, e.mf[t]) ? -L.at(si, od, q) : L.at(si, od, q); };
                for (int q = 0; q < kNVar; ++q) C.acc[to][q] += w * (value(C.of_states, q) - C.Uz[c][q]) - w * (value(C.of_change, q) - C.D[c][q]);
                for (int q = 0; q < (scalars ? 2 : 0); ++q)
                    turb[to][q] += w * (value(C.of_states, 0) * C.of_states.mean[si][static_cast<size_t>(q)] - (*scalars)[c][q]) - w * (C.of_scalars.at(si, od, q) - C.DT[c][q]);
            }
        }
    }
    for (size_t t = 0; t < C.touched.size(); ++t) {
        if (!cell_on[t]) continue;
        C.Uz[static_cast<size_t>(C.touched[t])] = C.acc[t];
        if (scalars) std::copy_n(turb[t].begin(), 2, (*scalars)[static_cast<size_t>(C.touched[t])].begin());
    }
}

void CutWall3::keep_residuals(const Held& held, const CellRead& R_of) {
    Cut3& C = *c_;
    C.Rpre.resize(C.band.size());
    check_share(held);
    for (const int kb : share_band())
        if (held(C.band[static_cast<size_t>(kb)].cell)) C.Rpre[static_cast<size_t>(kb)] = R_of(C.band[static_cast<size_t>(kb)].cell);
}

std::vector<int> CutWall3::skipped_faces() const {
    // the faces between two band cells and the closed faces (the wall computes them), with periodic z also the two faces of the seam
    // when the cell across it is a band cell too, and the faces on a plane of symmetry (the cell across it is the band cell's mirror image)
    const Cut3& C = *c_;
    std::vector<int> out;
    for (const Band3& b : C.band) {
        const int i = b.cell % m_.nx, j = (b.cell / m_.nx) % m_.ny;
        for (int sd = 0; sd < 6; ++sd) {
            if (b.fn[sd] >= 0) {
                if (!(b.fb[sd] > 0.0) || b.fk[sd] >= 0) out.push_back(b.fg[sd]);
            } else if (sd >= 4 && C.zper) {
                const int st = C.slot[static_cast<size_t>(m_.cell(i, j, sd == 4 ? m_.nz - 1 : 0))];
                if (st < 0 || C.band_of[static_cast<size_t>(st)] < 0) continue;
                out.push_back(b.fg[sd]);
                out.push_back(m_.zface(i, j, sd == 4 ? m_.nz : 0));
            } else if (mirrored(b, sd)) {
                out.push_back(b.fg[sd]);
            }
        }
    }
    return out;
}

namespace {

// Griffin, Fu & Moin (2023), inverse transformation (2.2), constant dynamic viscosity.
// The adiabatic recovery relation
// gives T/Tw = 1 - beta x^2 for x = U/U_match at constant pressure.
// The shooting solve for f = u_tau / U_match at the matching Reynolds number re = rho_w U_match h / mu. `converged` false: f is the
// middle of the bracket after the last iteration.
struct WallRatio {
    double f;
    bool converged;
};
WallRatio shoot_wall_ratio(double re, double beta) {
    const auto mismatch = [&](double f) {   // f = u_tau / U_match
        // Integrate log(1+y+) against x. The matching point then lies exactly
        // on the last node even for a steep velocity gradient near the sample.
        const double target = std::log1p(re * f);
        const auto slope = [&](double x, double q) {
            const double y = std::expm1(std::min(q, target + 1.0));
            const double theta = 1.0 - beta * x * x;
            const double damp = 1.0 - std::exp(-y / (17.0 * std::sqrt(theta)));
            // z = dy+/dU+ satisfies (z-1)(z+b) = a z after differentiating rho/rho_w.
            const double a = 0.41 * y * damp * damp, b = y * f * beta * x / theta;
            const double c = 1.0 + a - b, root = std::sqrt(c * c + 4.0 * b);
            const double z = c >= 0.0 ? (c + root) / 2.0 : 2.0 * b / (root - c);
            return z / (f * (1.0 + y));
        };
        constexpr int steps = 64;
        constexpr double dx = 1.0 / steps;
        double q = 0.0;
        for (int i = 0; i < steps; ++i) {
            const double x = i * dx;
            const double k1 = dx * slope(x, q);
            const double k2 = dx * slope(x + dx / 2, q + k1 / 2);
            const double k3 = dx * slope(x + dx / 2, q + k2 / 2);
            const double k4 = dx * slope(x + dx, q + k3);
            q += (k1 + 2 * (k2 + k3) + k4) / 6;
            if (q > target + 1.0) return -1.0;
        }
        return target - q;
    };
    // Bracket the shooting solution, then use the Illinois variant of false position.
    double lo = 0.0, hi = std::max(0.1, 2.0 / std::sqrt(re));
    double left = -1.0, right = mismatch(hi);
    while (right < 0.0) {
        hi *= 2.0;
        right = mismatch(hi);
    }
    int side = 0;
    for (int i = 0; i < 40; ++i) {
        const double f = (lo * right - hi * left) / (right - left);
        const double r = mismatch(f);
        if (std::abs(r) < 1.e-9) return {f, true};
        if (r > 0.0) {
            hi = f;
            right = r;
            if (side == 1) left *= 0.5;
            side = 1;
        } else {
            lo = f;
            left = r;
            if (side == -1) right *= 0.5;
            side = -1;
        }
    }
    return {(lo + hi) / 2, false};
}

double lagrange4(const double* p, double t) {   // the nodes -1, 0, 1, 2
    return p[0] * (-t * (t - 1) * (t - 2) / 6) + p[1] * ((t + 1) * (t - 1) * (t - 2) / 2)
         + p[2] * (-(t + 1) * t * (t - 2) / 2) + p[3] * ((t + 1) * t * (t - 1) / 6);
}

}  // namespace

// ln f at fixed nodes in (ln re, beta), built once from the shooting solve and read with four-point Lagrange weights in each direction.
// The shear differs from the solve's by less than 2e-5 anywhere in the range.
const std::vector<double>& CutWall3::wall_ratios() {
    static const double span = std::log(kWallReMax / kWallReMin);
    static const std::vector<double> table = [] {
        std::vector<double> v(static_cast<size_t>(kWallReNodes) * kWallBetaNodes);
        for (int j = 0; j < kWallBetaNodes; ++j)
            for (int i = 0; i < kWallReNodes; ++i)
                v[static_cast<size_t>(j) * kWallReNodes + i] =
                    std::log(shoot_wall_ratio(kWallReMin * std::exp(span * i / (kWallReNodes - 1)),
                                              kWallBetaMax * j / (kWallBetaNodes - 1)).f);
        return v;
    }();
    return table;
}

namespace {

double tabulated_wall_ratio(double re, double beta) {
    static const double span = std::log(kWallReMax / kWallReMin);
    static const std::vector<double>& table = CutWall3::wall_ratios();
    const double a = std::log(re / kWallReMin) / span * (kWallReNodes - 1), b = beta / kWallBetaMax * (kWallBetaNodes - 1);
    const int i = std::min(std::max(static_cast<int>(a), 1), kWallReNodes - 3);
    const int j = std::min(std::max(static_cast<int>(b), 1), kWallBetaNodes - 3);
    double column[4];
    for (int k = 0; k < 4; ++k) column[k] = lagrange4(&table[static_cast<size_t>(j - 1 + k) * kWallReNodes + i - 1], a - i);
    return std::exp(lagrange4(column, b - j));
}

}  // namespace

double CutWall3::equilibrium_shear_direct(double speed, double h, double rho, double T, double mu, double cp, double pr) {
    if (speed == 0.0) return 0.0;
    const double rise = std::cbrt(pr) * speed * speed / (2.0 * cp);
    const double beta = rise / (T + rise), rw = rho * T / (T + rise);
    const double re = rw * speed * h / mu;
    if (re < kWallReMin) return mu * speed / h;
    const WallRatio r = shoot_wall_ratio(re, beta);
    if (r.converged) return rw * speed * speed * r.f * r.f;
    const double ut = speed * r.f;
    return rw * ut * ut;
}

double CutWall3::equilibrium_shear(double speed, double h, double rho, double T, double mu, double cp, double pr) {
    const double rise = std::cbrt(pr) * speed * speed / (2.0 * cp);
    const double beta = rise / (T + rise), rw = rho * T / (T + rise);
    const double re = rw * speed * h / mu;
    if (!(re >= kWallReMin && re <= kWallReMax && beta >= 0.0 && beta <= kWallBetaMax))
        return equilibrium_shear_direct(speed, h, rho, T, mu, cp, pr);
    const double f = tabulated_wall_ratio(re, beta);
    return rw * speed * speed * f * f;
}

CutWall3::WallSample CutWall3::channel_sample(const State& w, double h, double mu, double cp, double pr) {
    const double u = std::hypot(w[1], w[4]);
    const double tau = equilibrium_shear(u, h, w[0], w[3] / w[0], mu, cp, pr);
    const double rho = w[3] / (w[3] / w[0] + std::cbrt(pr) * u * u / (2 * cp));
    return {tau, u > 0 ? -tau * w[1] / u : 0.0, rho, h, false};
}

double CutWall3::viscous(const NavierStokes& ns, const CellRead& sweep, const Held& held, const CellWrite& set_R,
                         std::vector<WallSample>* snapshot) {
    Cut3& C = *c_;
    const CutGeometry3& g = C.g;
    const Mesh& m = m_;
    const double A[3] = {m.dy * m.dz, m.dx * m.dz, m.dx * m.dy}, V = m.cell_volume();
    const double mu = ns.mu(), k_cond = fluid_.transport_law().thermal_conductivity(mu, ns.prandtl());
    const bool les = ns.eddy_viscosity();
    const double delta = les ? std::cbrt(V) : 0.0, heat = les ? ns.turbulent_heat_factor() : 0.0;
    const double L = step_length_3d(m.dx, m.dy, m.dz), inv_h2 = inv_h2_3d(m.dx, m.dy, m.dz);
    if (opt_.slide && (!shear_ || !eddy_)) throw std::logic_error("CutWall3: a sliding wall needs set_shear");
    // the cut cells it takes: all of them, or those of implicit_setup's pass
    const std::vector<int>* const only = pass_cut_;
    const int ncut = static_cast<int>(only ? only->size() : g.cut.size());
    const auto cut_at = [only](int t) { return only ? (*only)[static_cast<size_t>(t)] : t; };
    if (only) {
        C.Rvx.resize(C.band.size());
        for (const int kb : share_band()) C.Rvx[static_cast<size_t>(kb)] = State{};
    } else {
        C.Rvx.assign(C.band.size(), State{});
    }
    // a band cell's fit of u, v, w (0, 1, 2: quadratic where the cell has one) at offset r from its position; the gradient of T = p / rho (3: linear) too
    const auto value = [&](int kb, int q, const double* r) {
        const Band3& b = C.band[static_cast<size_t>(kb)];
        const State& W = C.W[static_cast<size_t>(kb)];
        const auto& ug = C.ug[static_cast<size_t>(kb)];
        const double* H = &C.H[static_cast<size_t>(kb)][static_cast<size_t>(6 * q)];
        double v = W[kVel[q]];
        for (int a = 0; a < 3; ++a) v += ug[static_cast<size_t>(a)][kVel[q]] * r[a];
        return v + 0.5 * (H[0] * (r[0] * r[0] - b.M[0]) + 2.0 * H[1] * (r[0] * r[1] - b.M[1]) + 2.0 * H[2] * (r[0] * r[2] - b.M[2]) +
                          H[3] * (r[1] * r[1] - b.M[3]) + 2.0 * H[4] * (r[1] * r[2] - b.M[4]) + H[5] * (r[2] * r[2] - b.M[5]));
    };
    const auto gradient = [&](int kb, int q, const double* r, double* gr) {
        const auto& ug = C.ug[static_cast<size_t>(kb)];
        if (q == 3) {
            for (int a = 0; a < 3; ++a) gr[a] = C.vp[static_cast<size_t>(kb)].gT[a];
            return;
        }
        const double* H = &C.H[static_cast<size_t>(kb)][static_cast<size_t>(6 * q)];
        double Hr[3];
        apply_sym3(H, r, Hr);
        for (int a = 0; a < 3; ++a) gr[a] = ug[static_cast<size_t>(a)][kVel[q]] + Hr[a];
    };
    const std::vector<int>& mine = share_band();
    const int nmine = static_cast<int>(mine.size());
    C.vp.resize(C.band.size());
#pragma omp parallel for schedule(static) if (nmine >= kOmpMinCellWork)
    for (int t = 0; t < nmine; ++t) {
        const int kb = mine[static_cast<size_t>(t)];
        const State& W = C.W[static_cast<size_t>(kb)];
        const auto& ug = C.ug[static_cast<size_t>(kb)];
        const double T = W[3] / W[0], zero[3] = {0.0, 0.0, 0.0};
        Cut3::ViscousPoint& p = C.vp[static_cast<size_t>(kb)];
        p.T = T;
        for (int a = 0; a < 3; ++a) p.gT[a] = (ug[static_cast<size_t>(a)][3] - T * ug[static_cast<size_t>(a)][0]) / W[0];
        for (int a = 0; a < 3; ++a) p.u[a] = value(kb, a, zero);
        p.mu_t = opt_.slide ? eddy_(C.band[static_cast<size_t>(kb)].cell) : 0.0;
    }
    // the stress of a velocity gradient G[a][b] = du_a/dx_b on the axis d (the sweep's expressions)
    const auto stress = [&](const double (*G)[3], int d, double viscosity, double* tau) {
        for (int a = 0; a < 3; ++a) {
            if (a == d) {
                double others = 0.0;
                for (int o = 0; o < 3; ++o)
                    if (o != d) others += G[o][o];
                tau[a] = viscosity * (kMuDiag * G[d][d] - kMuOff * others);
            } else {
                tau[a] = viscosity * (G[a][d] + G[d][a]);
            }
        }
    };
    // the largest velocity component of a cell for the time step; the cut cell kc of a moving wall (kc < 0: none) also counts it relative to the
    // wall, with the wall velocity its transpiration takes (a sphere: its translation)
    const auto largest_speed = [&](const State& w, int kc) {
        double v = std::max({std::abs(w[1]), std::abs(w[2]), std::abs(w[4])});
        if (opt_.moving && kc >= 0) {
            double ub[3] = {body_.pose().u, body_.pose().v, body_.pose().w};
            if (!opt_.round) rigid(g.wall_mid[static_cast<size_t>(kc)].data(), ub);
            v = std::max({v, std::abs(w[1] - ub[0]), std::abs(w[2] - ub[1]), std::abs(w[4] - ub[2])});
        }
        return v;
    };
    // the flux of the gradients G (du_a/dx_b) and dT and of the velocity vf at a face between band cells ka and kb normal to axis d
    const auto closing = [&](int ka, int kb, int d, const double (*G)[3], const double* dT, const double* vf, double& bound) -> State {
        const Cut3::ViscousPoint &pa = C.vp[static_cast<size_t>(ka)], &pb = C.vp[static_cast<size_t>(kb)];
        double tau[3];
        const double mu_t = opt_.slide ? 0.5 * (pa.mu_t + pb.mu_t) : 0.0;
        stress(G, d, mu + mu_t, tau);
        State flux{0.0, tau[0], tau[1], vf[0] * tau[0] + vf[1] * tau[1] + vf[2] * tau[2] + (k_cond + eddy_heat_ * mu_t) * dT[d], tau[2]};
        if (les) {
            double dev[3];
            stress(G, d, 1.0, dev);
            const int b = d == 0 ? 1 : 0, c = d == 2 ? 1 : 2;
            const auto sq = [](double x) { return x * x; };
            const double s2 = 2.0 * (sq(G[d][d]) + sq(G[b][b]) + sq(G[c][c]))
                            + sq(dev[b]) + sq(dev[c]) + sq(G[c][b] + G[b][c]);
            const double rho = 0.5 * (C.W[ka][0] + C.W[kb][0]);
            const double mut = ns.add_closure_flux(flux, d, 1.0, rho, delta * delta, heat, s2, G, dev, vf, dT[d]);
            for (int side : {ka, kb}) {
                const State& w = C.W[side];
                const int slot = C.band[side].slot;
                const double fraction = C.srd_of[slot] < 0 && C.link[slot] < 0 ? C.lalpha[slot] : 1.0;
                const double nu = viscous_nu_eff(mu + mut, k_cond + mut * heat, fluid_.gamma, w[0]);
                const double speed = viscous_speed_bound(largest_speed(w, fraction < 1.0 ? C.cutk[slot] : -1), fluid_.sound_speed(w[3], w[0]), L,
                                                         inv_h2, nu);
                bound = std::max(bound, speed / fraction);
            }
        }
        return flux;
    };
    // a face between band cells ka (lower) and kb (upper) normal to axis d, per unit area: the face point is at offset oa from ka's position
    // and ob from kb's; the values are the mean of the two fits there, the gradient the mean of the two fits' at the midpoint of the segment
    // between the positions, its part along the segment replaced by the difference of the values at the positions, carried to the face
    // point with the mean H (as in 2-D)
    const auto band_flux = [&](int ka, int kb, int d, const double* oa, const double* ob, double& bound) -> State {
        double e0[3], sa[3], sb[3], ps[3];
        for (int a = 0; a < 3; ++a) {
            e0[a] = oa[a] - ob[a];
            sa[a] = 0.5 * e0[a];
            sb[a] = -0.5 * e0[a];
            ps[a] = 0.5 * (oa[a] + ob[a]);
        }
        const double len = std::sqrt(e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2]);
        const double ex[3] = {e0[0] / len, e0[1] / len, e0[2] / len};
        const Cut3::ViscousPoint &pa = C.vp[static_cast<size_t>(ka)], &pb = C.vp[static_cast<size_t>(kb)];
        double vf[3], G[3][3], dT[3];
        for (int q = 0; q < 4; ++q) {
            if (q < 3) vf[q] = 0.5 * (value(ka, q, oa) + value(kb, q, ob));
            double ga[3], gb[3], gm[3];
            gradient(ka, q, sa, ga);
            gradient(kb, q, sb, gb);
            for (int a = 0; a < 3; ++a) gm[a] = 0.5 * (ga[a] + gb[a]);
            const double corr = (q < 3 ? pb.u[q] - pa.u[q] : pb.T - pa.T) / len - (gm[0] * ex[0] + gm[1] * ex[1] + gm[2] * ex[2]);
            double* out = q < 3 ? G[q] : dT;
            for (int a = 0; a < 3; ++a) out[a] = gm[a] + corr * ex[a];
            if (q < 3) {
                const double* Ha = &C.H[static_cast<size_t>(ka)][static_cast<size_t>(6 * q)];
                const double* Hb = &C.H[static_cast<size_t>(kb)][static_cast<size_t>(6 * q)];
                double Hm[6], Hp[3];
                for (int t = 0; t < 6; ++t) Hm[t] = 0.5 * (Ha[t] + Hb[t]);
                apply_sym3(Hm, ps, Hp);
                for (int a = 0; a < 3; ++a) out[a] += Hp[a];
            }
        }
        return closing(ka, kb, d, G, dT, vf, bound);
    };
    // a face of band cell k on a plane of symmetry normal to axis d, at offset o from its position: band_flux between the cell and its mirror image. The
    // even quantities (the velocity in the plane, T) have no difference along d and keep their gradients in the plane, the velocity along d is odd: of its
    // gradient only the part along d is left
    const auto mirror_flux = [&](int k, int d, const double* o, double& bound) -> State {
        const int sym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}}, in[2] = {d == 0 ? 1 : 0, d == 2 ? 1 : 2};   // (in: the axes in the plane)
        double mid[3] = {0.0, 0.0, 0.0};
        mid[d] = o[d];
        const double* const H = C.H[static_cast<size_t>(k)].data();
        double G[3][3] = {}, vf[3] = {0.0, 0.0, 0.0};
        const bool road = opt_.road[2 * d + (o[d] > 0.0 ? 1 : 0)];
        for (const int q : in) {
            const double* const Hq = H + 6 * q;
            if (road) {   // (all of the velocity is odd, about the side's)
                vf[q] = q == 0 ? road_speed_ : 0.0;
                G[q][d] = (vf[q] - C.vp[static_cast<size_t>(k)].u[q]) / o[d] + (Hq[sym[d][in[0]]] * o[in[0]] + Hq[sym[d][in[1]]] * o[in[1]]);
                continue;
            }
            double g[3];
            vf[q] = value(k, q, o);
            gradient(k, q, mid, g);
            for (const int a : in) G[q][a] = g[a] + (Hq[sym[a][in[0]]] * o[in[0]] + Hq[sym[a][in[1]]] * o[in[1]]);
        }
        const double* const Hd = H + 6 * d;
        G[d][d] = -C.vp[static_cast<size_t>(k)].u[d] / o[d] + (Hd[sym[d][in[0]]] * o[in[0]] + Hd[sym[d][in[1]]] * o[in[1]]);
        const double dT[3] = {};   // (along d; nothing else is read)
        return closing(k, k, d, G, dT, vf, bound);
    };
    // the left-out faces, once each (from the band cell below / left of it): two band cells, not inside a sliver's control volume
    // (listed in order, their fluxes in parallel, then added in the listed order: the same bits)
    struct VFace {
        int ka, kb, d, sd;   // (ka or kb -1: the mirror image of the other)
    };
    std::vector<VFace> vfaces;
    if (snapshot) snapshot->assign(g.cut.size(), WallSample{});
    else check_share(held);
    if (!snapshot) for (const int ka : share_band()) {   // (a pair with a held cell has its lower cell in the share: share_of)
        const Band3& b = C.band[static_cast<size_t>(ka)];
        for (int d = 0; d < 3; ++d) {
            const int sd = 2 * d + 1;
            const int kb = pair_above(ka, d);
            if (kb < 0) continue;
            const Band3& bb = C.band[static_cast<size_t>(kb)];
            const int la = C.link[static_cast<size_t>(b.slot)], lb = C.link[static_cast<size_t>(bb.slot)];
            if (la == bb.slot || lb == b.slot || (la >= 0 && la == lb)) continue;   // inside one control volume, two slivers of a root too
            if (!active_.empty() && !held(b.cell) && !held(bb.cell)) continue;   // a rank's share: faces of its cells only (the order kept)
            vfaces.push_back({ka, kb, d, sd});
        }
        for (int sd = 0; sd < 6; ++sd)   // on a plane of symmetry: the cell alone
            if (mirrored(b, sd) && b.fb[sd] > 0.0 && (active_.empty() || held(b.cell))) vfaces.push_back({sd % 2 ? ka : -1, sd % 2 ? -1 : ka, sd / 2, sd | 1});
    }
    const int nvf = static_cast<int>(vfaces.size());
    std::vector<State> vflux(vfaces.size());
    std::vector<double> bounds(vfaces.size(), 0.0);
#pragma omp parallel for schedule(dynamic, 16)
    for (int t = 0; t < nvf; ++t) {
        const VFace& vf = vfaces[static_cast<size_t>(t)];
        if (vf.ka < 0 || vf.kb < 0) {
            const int k = std::max(vf.ka, vf.kb);
            vflux[static_cast<size_t>(t)] = mirror_flux(k, vf.d, C.band[static_cast<size_t>(k)].fd[vf.ka < 0 ? vf.sd - 1 : vf.sd], bounds[t]);
            continue;
        }
        vflux[static_cast<size_t>(t)] =
            band_flux(vf.ka, vf.kb, vf.d, C.band[static_cast<size_t>(vf.ka)].fd[vf.sd], C.band[static_cast<size_t>(vf.kb)].fd[vf.sd - 1], bounds[t]);
    }
    for (int t = 0; t < nvf; ++t) {
        const VFace& vf = vfaces[static_cast<size_t>(t)];
        const State& F = vflux[static_cast<size_t>(t)];
        const double ar = (vf.ka < 0 ? C.band[static_cast<size_t>(vf.kb)].fb[vf.sd - 1] : C.band[static_cast<size_t>(vf.ka)].fb[vf.sd]) * A[vf.d];
        for (int q = 0; q < kNVar; ++q) {
            if (vf.ka >= 0) C.Rvx[static_cast<size_t>(vf.ka)][q] += F[q] * ar;
            if (vf.kb >= 0) C.Rvx[static_cast<size_t>(vf.kb)][q] -= F[q] * ar;
        }
    }
    // the wall of each cut cell: the stress of its no-slip fit at the wall midpoint on the wall vector; no work and no heat (static, adiabatic)
    double fx = 0.0, fy = 0.0, mz = 0.0, S = 0.0;
    if (les && !bounds.empty()) S = *std::max_element(bounds.begin(), bounds.end());
    std::vector<std::array<double, 3>> trac(g.cut.size());
    std::vector<double> vsp(g.cut.size(), 0.0);   // the cut cells' viscous speeds (0: none)
#pragma omp parallel for schedule(static) if (ncut >= kOmpMinWork / 8)
    for (int t0 = 0; t0 < ncut; ++t0) {
        const int ic = cut_at(t0);
        const size_t kc = static_cast<size_t>(ic);
        if (!active_.empty() && !held(g.cut[kc])) continue;   // a rank's share: another rank's cut cell (gathered below)
        const int sc = C.s(g.cut[kc]), kb = C.band_of[static_cast<size_t>(sc)];
        if (C.srd_of[static_cast<size_t>(sc)] < 0 && C.link[static_cast<size_t>(sc)] < 0 && C.lalpha[static_cast<size_t>(sc)] < 1.0) {
            const State& W = C.W[static_cast<size_t>(kb)];
            const double mu_t = C.vp[static_cast<size_t>(kb)].mu_t;
            const double sp = viscous_speed_bound(largest_speed(W, static_cast<int>(kc)), fluid_.sound_speed(W[3], W[0]), L, inv_h2,
                                                  viscous_nu_eff(mu + mu_t, k_cond + eddy_heat_ * mu_t, fluid_.gamma, W[0]));
            vsp[kc] = sp / C.lalpha[static_cast<size_t>(sc)];
        }
        double G[3][3];
        for (int q = 0; q < 3; ++q) gradient(kb, q, C.band[static_cast<size_t>(kb)].wdo, G[q]);
        const auto& wv = g.wall_vec[kc];
        std::array<double, 3> t{0.0, 0.0, 0.0};
        for (int d = 0; d < 3; ++d) {
            double tau[3];
            stress(G, d, mu, tau);   // the row d of the stress tensor (symmetric)
            for (int a = 0; a < 3; ++a) t[static_cast<size_t>(a)] += tau[a] * wv[static_cast<size_t>(d)];
        }
        if (opt_.slide) {   // the wall law's shear on the wall's area, against the velocity it was read from
            const Shear s = shear_(ic);
            const double speed = std::sqrt(s.u[0] * s.u[0] + s.u[1] * s.u[1] + s.u[2] * s.u[2]), area = std::sqrt(wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2]);
            const double drag = speed > 0.0 ? s.tau / speed * area : 0.0;
            for (size_t a = 0; a < 3; ++a) t[a] = -drag * s.u[a];
            if (vsp[kc] > 0.0) vsp[kc] += 2.0 * L * drag / (C.W[static_cast<size_t>(kb)][0] * C.lalpha[static_cast<size_t>(sc)] * V);
        }
        WallSample sample_data;
        sample_data.rho = C.W[kb][0];
        sample_data.fallback = opt_.equilibrium;
        const Band3& band = C.band[kb];
        if (band.wall_sample >= 0) {
            const auto dot = [](const auto& a, const auto& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
            const double area = std::sqrt(dot(wv, wv));
            const double n[3] = {wv[0]/area, wv[1]/area, wv[2]/area};
            const double h = band.wall_sample_h;
            State w = fluid_.cons_to_prim(C.Uz[band.wall_sample]);
            mirror_state(w, band.wall_sample_flip);
            double uw[3] = {}, v[3];
            if (opt_.moving) {
                double point[3];
                for (int a = 0; a < 3; ++a) point[a] = g.wall_mid[kc][a] + band.wall_sample_offset[a];
                rigid(point, uw);
            }
            for (int a = 0; a < 3; ++a) v[a] = w[kVel[a]] - uw[a];
            const double vn = dot(v, n), normal = dot(t, n);
            for (int a = 0; a < 3; ++a) v[a] -= vn * n[a];
            const double u = std::sqrt(dot(v, v));
            const double cp = fluid_.transport_law().thermal_conductivity(1.0, 1.0);
            const double tau = equilibrium_shear(u, h, w[0], w[3]/w[0], mu, cp, ns.prandtl());
            if (snapshot) {
                sample_data.h = h;
                sample_data.rho = w[3] / (w[3] / w[0] + std::cbrt(ns.prandtl()) * u * u / (2 * cp));
                sample_data.fallback = false;
            }
            const double drag = u > 0.0 ? tau / u : mu / h;
            for (int a = 0; a < 3; ++a) t[a] = normal * n[a] - area * drag * v[a];
            const double fraction = C.srd_of[sc] < 0 && C.link[sc] < 0 ? C.lalpha[sc] : 1.0;
            vsp[kc] += 2.0 * L * area * drag / (C.W[kb][0] * fraction * V);
        }
        trac[kc] = t;
        if (snapshot) {
            double area2 = 0, normal = 0;
            for (int a = 0; a < 3; ++a) {
                area2 += wv[a] * wv[a];
                normal += wv[a] * t[a];
            }
            if (area2 > 0) {
                for (int a = 0; a < 3; ++a) {
                    const double shear = (t[a] - normal * wv[a] / area2) / std::sqrt(area2);
                    sample_data.tau += shear * shear;
                    if (a == 0) sample_data.tx = shear;
                }
                sample_data.tau = std::sqrt(sample_data.tau);
            }
            (*snapshot)[kc] = sample_data;
        }
    }
    if (snapshot) return 0.0;
    if (!active_.empty() && !only) {   // a rank's share: every cut cell's traction and speed from the rank that holds it
        std::vector<double> mine, all;
        for (size_t kc = 0; kc < g.cut.size(); ++kc)
            if (held(g.cut[kc])) mine.insert(mine.end(), {static_cast<double>(kc), trac[kc][0], trac[kc][1], trac[kc][2], vsp[kc]});
        gather_(mine, all);
        if (all.size() != 5 * g.cut.size()) throw std::logic_error("cut-cell wall: the ranks do not hold every cut cell once");
        for (size_t k = 0; k < all.size(); k += 5) {
            const size_t kc = static_cast<size_t>(all[k]);
            trac[kc] = {all[k + 1], all[k + 2], all[k + 3]};
            vsp[kc] = all[k + 4];
        }
    }
    for (int t0 = 0; t0 < ncut; ++t0) {
        const size_t kc = static_cast<size_t>(cut_at(t0));
        const int sc = C.s(g.cut[kc]), kb = C.band_of[static_cast<size_t>(sc)];
        const double* t = trac[kc].data();
        for (int a = 0; a < 3; ++a) C.Rvx[static_cast<size_t>(kb)][kVel[a]] += t[a];
        fx -= t[0];
        fy -= t[1];
        mz -= (g.wall_mid[kc][0] - opt_.cx) * t[1] - (g.wall_mid[kc][1] - opt_.cy) * t[0];
        if (opt_.moving) {   // a moving wall's shear does work on the fluid (the rigid velocity at the wall point); its force and moment on the body
            double uw[3];
            rigid(g.wall_mid[kc].data(), uw);
            const double wk = t[0] * uw[0] + t[1] * uw[1] + t[2] * uw[2];
            C.Rvx[static_cast<size_t>(kb)][3] += wk;
            power_ += wk;
            const double r[3] = {g.wall_mid[kc][0] - opt_.cx, g.wall_mid[kc][1] - opt_.cy, g.wall_mid[kc][2] - opt_.cz};
            loads6_[0] -= t[0];
            loads6_[1] -= t[1];
            loads6_[2] -= t[2];
            loads6_[3] -= r[1] * t[2] - r[2] * t[1];
            loads6_[4] -= r[2] * t[0] - r[0] * t[2];
            loads6_[5] -= r[0] * t[1] - r[1] * t[0];
        }
        S = std::max(S, vsp[kc]);
    }
    // the band's viscous residual: the sweep's part (its faces kept, on the cell's own fluid volume), the fits' faces and the wall
    const std::vector<int>& sb = share_band();
    const int nsb = static_cast<int>(sb.size());
#pragma omp parallel for schedule(static) if (nsb >= kOmpMinWork)
    for (int t = 0; t < nsb; ++t) {
        const int kb = sb[static_cast<size_t>(t)];
        const Band3& b = C.band[static_cast<size_t>(kb)];
        if (!held(b.cell)) continue;
        const State& rv = sweep(b.cell);
        const double a = C.alpha[static_cast<size_t>(b.slot)], vol = a * V;
        State r;
        for (int q = 0; q < kNVar; ++q) r[q] = C.Rpre[static_cast<size_t>(kb)][q] + rv[q] / a + C.Rvx[static_cast<size_t>(kb)][q] / vol;
        set_R(b.cell, r);
    }
    loads_[0] += fx;
    loads_[1] += fy;
    loads_[2] += mz;
    return S;
}

void CutWall3::implicit_setup(const NavierStokes& ns, const Held& held_in) {
    Cut3& C = *c_;
    imp_.clear();
    imp_ready_ = true;
    if (!no_slip() || opt_.equilibrium || C.srd.empty()) return;   // (sliding: the shear does not come from the cell itself)
    const Held held = held_in ? held_in : Held([](int) { return true; });
    const int nx = m_.nx, ny = m_.ny, nz = m_.nz;
    const double mu = ns.mu(), h[3] = {m_.dx, m_.dy, m_.dz}, V = m_.cell_volume();
    (void)V;
    // the cells: a small cell under redistribution with no sliver of its own (its own fit, its own residual)
    std::vector<int> kbs;
    for (size_t kb = 0; kb < C.band.size(); ++kb) {
        const Band3& b = C.band[kb];
        const int sc = b.slot;
        if (C.srd_of[static_cast<size_t>(sc)] >= 0 && C.link[static_cast<size_t>(sc)] < 0 && held(b.cell)) kbs.push_back(static_cast<int>(kb));
    }
    // the unit responses: nine colours of cells three apart; along a periodic z that three does not divide, the layers past the last whole
    // triple take a colour each (the same colour is then at least three layers apart across the seam too)
    const int nz3 = 3 * (nz / 3);
    const bool lone = opt_.zper && nz % 3 != 0;
    const auto zcol = [&](int k) { return !lone || k < nz3 ? k % 3 : 3 + (k - nz3); };
    const int cz = lone ? 3 + nz % 3 : 3;
    const State rest = fluid_.prim_to_cons({1.0, 0.0, 0.0, 1.0, 0.0});
    const State zero{};
    const std::array<double, 3> saved_loads = loads_;
    const std::array<double, 6> saved_loads6 = loads6_;
    const double saved_power = power_;
    const std::vector<State> saved_conv = conv_;
    const Field saved_states = C.Uz;
    std::vector<State> base(C.band.size()), out(C.band.size());
    // each pass runs for the small cells of one colour only and visits nothing else of the band: the wall's share is set to what those cells
    // read (what share_of gives: their own fits, the partners across a viscous face, a sliver's master), the cut cells to those among them
    const std::vector<char> saved_active = active_;
    const std::vector<int> saved_share_kb = share_kb_;
    const bool saved_poison = poison_;
    poison_ = false;
    const int ncol = 9 * cz;
    const auto colour = [&](int c) { return (zcol(c / (nx * ny)) * 3 + c / nx % ny % 3) * 3 + c % nx % 3; };
    std::vector<std::vector<int>> colour_slots(static_cast<size_t>(ncol));   // the zone slots of each colour
    for (size_t t = 0; t < C.zone.size(); ++t) colour_slots[static_cast<size_t>(colour(C.zone[t]))].push_back(static_cast<int>(t));
    std::vector<std::vector<size_t>> group(static_cast<size_t>(ncol));       // the small cells (index in kbs) of each colour
    std::vector<char> small(static_cast<size_t>(m_.num_cells()), 0), in_group(static_cast<size_t>(m_.num_cells()), 0);
    std::vector<ImplicitCell> found(kbs.size());
    for (size_t t = 0; t < kbs.size(); ++t) {
        found[t].cell = C.band[static_cast<size_t>(kbs[t])].cell;
        small[static_cast<size_t>(found[t].cell)] = 1;
        group[static_cast<size_t>(colour(found[t].cell))].push_back(t);
    }
    std::vector<std::vector<int>> partners(kbs.size());   // per small cell the band cells across its viscous faces
    std::vector<int> small_of(C.band.size(), -1);
    for (size_t t = 0; t < kbs.size(); ++t) small_of[static_cast<size_t>(kbs[t])] = static_cast<int>(t);
    for (int ka = 0; ka < static_cast<int>(C.band.size()); ++ka)
        for (int d = 0; d < 3; ++d) {
            const int kb = pair_above(ka, d);
            if (kb < 0) continue;
            if (const int t = small_of[static_cast<size_t>(ka)]; t >= 0) partners[static_cast<size_t>(t)].push_back(kb);
            if (const int t = small_of[static_cast<size_t>(kb)]; t >= 0) partners[static_cast<size_t>(t)].push_back(ka);
        }
    active_.assign(C.band.size(), 0);
    share_kb_.clear();
    std::vector<int> cuts;   // the cut cells of a pass
    pass_cut_ = &cuts;
    const auto use_share = [&](const std::vector<size_t>& cells) {
        for (const int kb : share_kb_) active_[static_cast<size_t>(kb)] = 0;
        share_kb_.clear();
        cuts.clear();
        const auto add = [&](int kb) {
            if (active_[static_cast<size_t>(kb)]) return;
            active_[static_cast<size_t>(kb)] = 1;
            share_kb_.push_back(kb);
        };
        for (const size_t t : cells) {
            add(kbs[t]);
            for (const int kb : partners[t]) add(kb);
            if (const int kc = C.g.cut_index(found[t].cell); kc >= 0) cuts.push_back(kc);
        }
        for (size_t k = 0; k < share_kb_.size(); ++k)   // a sliver takes its master's fit
            if (const int r = C.link[static_cast<size_t>(C.band[static_cast<size_t>(share_kb_[k])].slot)]; r >= 0) add(C.band_of[static_cast<size_t>(r)]);
        std::sort(share_kb_.begin(), share_kb_.end());
        std::sort(cuts.begin(), cuts.end());
    };
    const auto run = [&](const Held& hc, std::vector<State>& res) {
        fit();
        keep_residuals(hc, [&](int) -> const State& { return zero; });
        viscous(ns, [&](int) -> const State& { return zero; }, hc, [&](int c, const State& r) { res[static_cast<size_t>(C.band_of[static_cast<size_t>(C.s(c))])] = r; });
    };
    const double saved_road = road_speed_;   // (a road at rest: its speed drops out of the difference but for the last bit, and the terms are made at any time)
    road_speed_ = 0.0;
    for (State& u : C.Uz) u = rest;
    std::vector<size_t> every(kbs.size());
    for (size_t t = 0; t < every.size(); ++t) every[t] = t;
    use_share(every);
    run([&](int c) { return small[static_cast<size_t>(c)] != 0; }, base);   // (a moving wall's velocity is a constant part of the residual)
    for (int k = 0; k < ncol; ++k) {
        if (group[static_cast<size_t>(k)].empty()) continue;
        for (const size_t t : group[static_cast<size_t>(k)]) in_group[static_cast<size_t>(found[t].cell)] = 1;
        const Held hc = [&](int c) { return in_group[static_cast<size_t>(c)] != 0; };
        use_share(group[static_cast<size_t>(k)]);
        for (int a = 0; a < 3; ++a) {
            for (const int t : colour_slots[static_cast<size_t>(k)]) C.Uz[static_cast<size_t>(t)][kVel[a]] = 1.0;
            run(hc, out);
            for (const int t : colour_slots[static_cast<size_t>(k)]) C.Uz[static_cast<size_t>(t)][kVel[a]] = 0.0;
            for (const size_t t : group[static_cast<size_t>(k)]) {
                const size_t kb = static_cast<size_t>(kbs[t]);
                found[t].d[a] = out[kb][kVel[a]] - base[kb][kVel[a]];
            }
        }
        for (const size_t t : group[static_cast<size_t>(k)]) in_group[static_cast<size_t>(found[t].cell)] = 0;
    }
    pass_cut_ = nullptr;
    active_ = saved_active;
    share_kb_ = saved_share_kb;
    poison_ = saved_poison;
    // the faces the host's sweep keeps (a neighbour that is not a band cell, the periodic seam twin included): its own-cell diagonal
    // -mu k / h^2 per face, per unit fluid volume (the sweep's residual is per volume of the whole cell, divided by the fluid fraction)
    for (size_t t = 0; t < kbs.size(); ++t) {
        const Band3& b = C.band[static_cast<size_t>(kbs[t])];
        const double a = C.alpha[static_cast<size_t>(b.slot)];
        const int i = b.cell % nx, j = (b.cell / nx) % ny;
        for (int sd = 0; sd < 6; ++sd) {
            const int d = sd / 2;
            if (!(b.fb[sd] > 0.0)) continue;
            bool kept = false;
            if (b.fn[sd] >= 0) kept = b.fk[sd] < 0;
            else if (sd >= 4 && opt_.zper) {
                const int st = C.slot[static_cast<size_t>(m_.cell(i, j, sd == 4 ? nz - 1 : 0))];
                kept = st < 0 || C.band_of[static_cast<size_t>(st)] < 0;
            }
            if (!kept) continue;
            for (int q = 0; q < 3; ++q) found[t].d[q] -= mu * (q == d ? kMuDiag : 1.0) / (h[d] * h[d]) / a;
        }
    }
    for (ImplicitCell& e : found) {
        bool any = false;
        for (double& x : e.d) {
            x = std::min(0.0, x);
            any = any || x < 0.0;
        }
        if (any) imp_.push_back(e);
    }
    loads_ = saved_loads;
    loads6_ = saved_loads6;
    power_ = saved_power;
    road_speed_ = saved_road;
    conv_ = saved_conv;
    C.Uz = saved_states;
}

Mesh cut_window3(const Mesh& m, const double* lo, const double* hi, bool extruded, std::array<int, 6>& win) {
    if (!m.is3d()) throw std::invalid_argument("cut_window3: 3-D meshes only");
    const int n[3] = {m.nx, m.ny, m.nz};
    const double o[3] = {m.x0, m.y0, m.z0}, h[3] = {m.dx, m.dy, m.dz};
    for (int d = 0; d < 3; ++d) {
        const int c0 = static_cast<int>(std::floor((lo[d] - o[d]) / h[d])) - 1, c1 = static_cast<int>(std::floor((hi[d] - o[d]) / h[d])) + 1;
        int a = std::max(0, c0 - kCutWindowMargin), b = std::min(n[d] - 1, c1 + kCutWindowMargin);
        if (d == 2 && (extruded || a == 0 || b == n[2] - 1)) {   // the whole of z: the z images and the periodic seam are the mesh's
            a = 0;
            b = n[2] - 1;
        }
        win[static_cast<size_t>(d)] = a;
        win[static_cast<size_t>(d + 3)] = b - a + 1;
    }
    Mesh w = m;   // the mesh's origin, spacing and extent: positions are x0 + (i0 + i) dx, as on the whole mesh
    w.nx = win[3];
    w.ny = win[4];
    w.nz = win[5];
    return w;
}

CutWall3::CutWall3(const Mesh& wm, CutGeometry3 g, const ImmersedBoundary& body, const EOS& fluid, const RiemannSolver& riemann, const Options& opt)
    : m_(wm), body_(body), fluid_(fluid), riemann_(riemann), opt_(opt), c_(std::make_unique<Cut3>()) {
    if (static_cast<int>(g.solid.size()) != m_.num_cells()) throw std::invalid_argument("CutWall3: the geometry is not the window's");
    for (int a = 0; a < 3; ++a)
        if (opt_.domain[a] <= 0) throw std::invalid_argument("CutWall3: the domain's cell counts are not given");
    c_->g = std::move(g);
    setup();
}

CutWall3::~CutWall3() = default;

const CutGeometry3& CutWall3::geometry() const { return c_->g; }
const std::vector<int>& CutWall3::zone() const { return c_->zone; }
Field& CutWall3::states() { return c_->Uz; }
const std::vector<std::vector<int>>& CutWall3::link_groups() const { return c_->groups; }
int CutWall3::slot(int c) const { return c_->s(c); }
bool CutWall3::is_cut(int c) const { return c_->g.cut_index(c) >= 0; }
size_t CutWall3::num_cut() const { return c_->g.cut.size(); }
size_t CutWall3::num_small() const { return c_->srd.size(); }
size_t CutWall3::num_band() const { return c_->band.size(); }
int CutWall3::num_fallback() const { return c_->fallback; }
int CutWall3::num_linear() const { return c_->linear; }

std::vector<int> CutWall3::touched_cells() const {
    std::vector<int> out;
    for (const int sn : c_->touched) out.push_back(c_->zone[static_cast<size_t>(sn)]);
    return out;
}

std::vector<int> CutWall3::band_cells() const {
    std::vector<int> out;
    for (const Band3& b : c_->band) out.push_back(b.cell);
    return out;
}

void CutWall3::mirror_sample(int kc, State& W, double road) const {
    const unsigned char flip = sample_flip_[static_cast<size_t>(kc)];
    mirror_state(W, flip);
    if (flip & kRoad) W[1] = 2.0 * road - W[1];
}

double CutWall3::speed_fraction(int cell) const {
    const Cut3& C = *c_;
    const size_t slot = static_cast<size_t>(C.s(cell));
    return C.srd_of[slot] < 0 && C.link[slot] < 0 && C.lalpha[slot] < 1.0 ? C.lalpha[slot] : 1.0;
}

bool CutWall3::mirrored(const Band3& b, int side) const {
    // (a road under a wall law is not the wall's: the engine gives the law's shear there, CellFluxEngine::sst_wall_fluxes)
    return b.fn[side] < 0 && opt_.mirror[side] && !(opt_.slide && opt_.road[side]);
}

int CutWall3::pair_above(int ka, int d) const {
    const Cut3& C = *c_;
    const Band3& b = C.band[static_cast<size_t>(ka)];
    const int sd = 2 * d + 1;
    if (!(b.fb[sd] > 0.0)) return -1;
    if (b.fn[sd] >= 0) return b.fk[sd];
    if (!(d == 2 && C.zper)) return -1;   // the periodic seam: the twin at the bottom layer
    const int i = b.cell % m_.nx, j = (b.cell / m_.nx) % m_.ny;
    const int st = C.slot[static_cast<size_t>(m_.cell(i, j, 0))];
    return st < 0 ? -1 : C.band_of[static_cast<size_t>(st)];
}

std::vector<char> CutWall3::share_of(const Held& held, const std::function<bool(int face)>& needed) const {
    const Cut3& C = *c_;
    const int nb = static_cast<int>(C.band.size());
    std::vector<char> on(C.band.size(), 0);
    for (int kb = 0; kb < nb; ++kb) {
        const Band3& b = C.band[static_cast<size_t>(kb)];
        if (held(b.cell)) on[static_cast<size_t>(kb)] = 1;
        for (int sd = 0; sd < 6 && !on[static_cast<size_t>(kb)]; ++sd) {   // the faces reconstruct() writes from this cell
            if (!(b.fb[sd] > 0.0) || (b.fn[sd] < 0 && !gives_side(sd))) continue;
            if (needed(b.fg[sd])) on[static_cast<size_t>(kb)] = 1;
            else if (sd >= 4 && b.fn[sd] < 0 && C.zper) {
                const int i = b.cell % m_.nx, j = (b.cell / m_.nx) % m_.ny;
                if (needed(m_.zface(i, j, sd == 4 ? m_.nz : 0))) on[static_cast<size_t>(kb)] = 1;
            }
        }
    }
    // the viscous faces between two band cells (the pairs viscous() makes): a held cell's partner
    for (int ka = 0; ka < nb; ++ka) {
        const Band3& b = C.band[static_cast<size_t>(ka)];
        for (int d = 0; d < 3; ++d) {
            const int kb = pair_above(ka, d);
            if (kb < 0) continue;
            if (held(b.cell)) on[static_cast<size_t>(kb)] = 1;
            if (held(C.band[static_cast<size_t>(kb)].cell)) on[static_cast<size_t>(ka)] = 1;
        }
    }
    for (int kb = 0; kb < nb; ++kb) {   // a sliver takes its master's fit
        const int r = C.link[static_cast<size_t>(C.band[static_cast<size_t>(kb)].slot)];
        if (on[static_cast<size_t>(kb)] && r >= 0) on[static_cast<size_t>(C.band_of[static_cast<size_t>(r)])] = 1;
    }
    return on;
}

void CutWall3::set_share(std::vector<char> active, CutGather gather) {
    if (!active.empty() && active.size() != c_->band.size()) throw std::invalid_argument("CutWall3::set_share: one flag per band cell");
    active_ = std::move(active);
    gather_ = active_.empty() ? CutGather() : std::move(gather);
    poison_ = !active_.empty() && switch_on("FENICE_CHECK_HALO");
    share_epoch_ = cut_next_share_epoch();
    share_kb_.clear();
    for (size_t kb = 0; kb < active_.size(); ++kb)
        if (active_[kb]) share_kb_.push_back(static_cast<int>(kb));
}

const std::vector<int>& CutWall3::share_band() const {
    if (!active_.empty()) return share_kb_;
    if (all_kb_.size() != c_->band.size()) {
        all_kb_.resize(c_->band.size());
        for (size_t kb = 0; kb < all_kb_.size(); ++kb) all_kb_[kb] = static_cast<int>(kb);
    }
    return all_kb_;
}

std::vector<int> CutWall3::share_band_cells() const {
    std::vector<int> out;
    for (const int kb : share_band()) out.push_back(c_->band[static_cast<size_t>(kb)].cell);
    return out;
}

void CutWall3::check_share(const Held& held) const {
    if (!poison_) return;
    for (size_t kb = 0; kb < c_->band.size(); ++kb)
        if (!active_[kb] && held(c_->band[kb].cell)) throw std::logic_error("cut-cell wall: a held band cell outside the rank's share");
}

CutRemapCount cut_remap3(const Mesh& m, const CutGeometry3& a, const CutGeometry3& b, Field& U, const std::vector<std::pair<int, State>>* extra,
                         const std::vector<CutOrphanVolume>* orphans) {
    const int nx = m.nx, ny = m.ny, nz = m.nz, n = m.num_cells();
    if (static_cast<int>(a.solid.size()) != n || static_cast<int>(b.solid.size()) != n || a.i0 != b.i0 || a.j0 != b.j0 || a.k0 != b.k0)
        throw std::invalid_argument("cut_remap3: the two geometries are not on the same mesh");
    const double vcell = m.cell_volume();
    CutRemapCount cnt;
    std::map<int, State> amount;   // the amount of every cell involved (ascending cell order throughout)
    const auto amt = [&](int c) -> State& {
        auto it = amount.find(c);
        if (it == amount.end()) {
            State s{};
            const double v = a.alpha_of(c) * vcell;
            if (v > 0.0)
                for (int q = 0; q < kNVar; ++q) s[q] = v * U[static_cast<size_t>(c)][q];
            it = amount.emplace(c, s).first;
        }
        return it->second;
    };
    const auto across = [&](int c, int s) {   // the neighbour across side s (x-, x+, y-, y+, z-, z+), or -1
        int idx[3] = {c % nx, (c / nx) % ny, c / (nx * ny)};
        const int nd[3] = {nx, ny, nz}, d = s / 2;
        idx[d] += s % 2 ? 1 : -1;
        return idx[d] < 0 || idx[d] >= nd[d] ? -1 : m.cell(idx[0], idx[1], idx[2]);
    };
    // the partner: across its most wetted side (apertures of ga) a cell with fluid at `to` (old_fluid: and at `from`), else the cell of its
    // 3 x 3 x 3 block with the most fluid in gd
    const auto partner = [&](int c, const CutGeometry3& ga, const CutGeometry3& gd, bool old_fluid) {
        int best = -1;
        double bb = -1.0;
        for (int s = 0; s < 6; ++s) {
            const int nb = across(c, s);
            if (nb < 0 || !(b.alpha_of(nb) > 0.0) || (old_fluid && !(a.alpha_of(nb) > 0.0))) continue;
            const double be = ga.face_beta(m, c, s);
            if (be > bb) {
                bb = be;
                best = nb;
            }
        }
        if (best >= 0) return best;
        double ba = 0.0;
        const int i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
        for (int dk = -1; dk <= 1; ++dk)
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    const int ii = i + di, jj = j + dj, kk = k + dk;
                    if ((di == 0 && dj == 0 && dk == 0) || ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz) continue;
                    const int nb = m.cell(ii, jj, kk);
                    if (!(b.alpha_of(nb) > 0.0) || (old_fluid && !(a.alpha_of(nb) > 0.0))) continue;
                    if (gd.alpha_of(nb) > ba) {
                        ba = gd.alpha_of(nb);
                        best = nb;
                    }
                }
        return best;
    };
    // the cells whose fluid changed: among the cut cells of either geometry and the cells whose solidity changed
    std::vector<int> cand(a.cut.begin(), a.cut.end());
    cand.insert(cand.end(), b.cut.begin(), b.cut.end());
    for (int c = 0; c < n; ++c)
        if (a.solid[static_cast<size_t>(c)] != b.solid[static_cast<size_t>(c)]) cand.push_back(c);
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    std::vector<int> changed;
    for (const int c : cand)
        if (a.alpha_of(c) != b.alpha_of(c)) changed.push_back(c);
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
        if (a.alpha_of(c) > 0.0 || !(b.alpha_of(c) > 0.0)) continue;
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
        if (!(b.alpha_of(kv.first) > 0.0)) givers.push_back(kv.first);
    for (const int c : changed)
        if (a.alpha_of(c) > 0.0 && !(b.alpha_of(c) > 0.0) && !amount.count(c)) givers.push_back(c);
    std::sort(givers.begin(), givers.end());
    for (const int c : givers) {
        const int r = partner(c, a, b, false);
        if (r < 0) throw std::runtime_error("the cut-cell wall: a cell the moving body covered has no fluid neighbour (the body travelled too far in a step)");
        const State give = amt(c);
        State& to = amt(r);
        for (int q = 0; q < kNVar; ++q) to[q] += give[q];
        amt(c) = State{};
        receives[static_cast<size_t>(r)] = 1;
        if (a.alpha_of(c) > 0.0) ++cnt.covered;
    }
    for (const int c : changed)
        if (b.alpha_of(c) > 0.0) amt(c);
    for (const auto& pl : pools) {
        State tot = amt(pl.first);
        double vol = b.alpha_of(pl.first);
        for (const int c : pl.second) {
            const State& s = amt(c);
            for (int q = 0; q < kNVar; ++q) tot[q] += s[q];
            vol += b.alpha_of(c);
        }
        const double inv = 1.0 / (vol * vcell);
        State st;
        for (int q = 0; q < kNVar; ++q) st[q] = tot[q] * inv;
        U[static_cast<size_t>(pl.first)] = st;
        for (const int c : pl.second) U[static_cast<size_t>(c)] = st;
    }
    for (const auto& kv : amount) {
        const int c = kv.first;
        const double an = b.alpha_of(c);
        if (!(an > 0.0) || pooled[static_cast<size_t>(c)] || pools.count(c)) continue;
        if (a.alpha_of(c) == an && !receives[static_cast<size_t>(c)]) continue;
        const double vol = an * vcell;
        for (int q = 0; q < kNVar; ++q) U[static_cast<size_t>(c)][q] = kv.second[q] / vol;
    }
    return cnt;
}

}  // namespace fv
