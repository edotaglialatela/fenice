// Cut-cell geometry of a 2-D body on the uniform mesh (see CutCell.hpp).
#include "fv/CutCell.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <deque>
#include <stdexcept>
#include <string>

namespace fv {

namespace {

using P = std::array<double, 2>;

double signed_area(const std::vector<P>& pts) {
    double a = 0.0;
    const size_t n = pts.size();
    for (size_t k = 0; k < n; ++k) {
        const P& p = pts[k];
        const P& q = pts[(k + 1) % n];
        a += p[0] * q[1] - q[0] * p[1];
    }
    return 0.5 * a;
}

// Sutherland-Hodgman: the part of polygon `in` on the side  s * (coord - c) <= 0  of an axis-aligned line (axis 0: x, 1: y).
std::vector<P> clip_half(const std::vector<P>& in, int axis, double c, double s) {
    std::vector<P> out;
    const size_t n = in.size();
    if (n == 0) return out;
    for (size_t k = 0; k < n; ++k) {
        const P& a = in[k];
        const P& b = in[(k + 1) % n];
        const double da = s * (a[axis] - c), db = s * (b[axis] - c);
        const bool ina = da <= 0.0, inb = db <= 0.0;
        if (ina) out.push_back(a);
        if (ina != inb) {
            const double t = da / (da - db);
            P x = {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])};
            x[axis] = c;   // exactly on the line
            out.push_back(x);
        }
    }
    return out;
}

// The part of a polygon between two lines across `axis` (non-convex polygons are fine: the clip window is convex). The part inside a box is
// this along x, then along y: a column's part serves all its cells.
std::vector<P> clip_between(const std::vector<P>& poly, int axis, double c0, double c1) {
    return clip_half(clip_half(poly, axis, c0, -1.0), axis, c1, 1.0);
}

// Area of the body's part `p` inside the box [x0, x1] x [y0, y1], and its centroid (cx, cy; the box centre when the area is zero).
double area_in_box(const std::vector<P>& p, double x0, double x1, double y0, double y1, double& cx, double& cy) {
    double a2 = 0.0, sx = 0.0, sy = 0.0;
    const size_t n = p.size();
    for (size_t k = 0; k < n; ++k) {   // from the box's lower corner: a cell is small next to its position
        const P u = {p[k][0] - x0, p[k][1] - y0};
        const P v = {p[(k + 1) % n][0] - x0, p[(k + 1) % n][1] - y0};
        const double cr = u[0] * v[1] - v[0] * u[1];
        a2 += cr;
        sx += (u[0] + v[0]) * cr;
        sy += (u[1] + v[1]) * cr;
    }
    if (a2 == 0.0) {
        cx = 0.5 * (x1 - x0);
        cy = 0.5 * (y1 - y0);
        return 0.0;
    }
    cx = sx / (3.0 * a2);
    cy = sy / (3.0 * a2);
    return std::abs(0.5 * a2);
}

// The raw second moments (integrals of x^2, x y, y^2) of the body's part `p` inside a box, in coordinates relative to the box's lower
// corner (x0, y0): a cell's moments are small next to its position, so they are taken locally.
std::array<double, 3> moments_in_box(const std::vector<P>& p, double x0, double y0) {
    double ixx = 0.0, ixy = 0.0, iyy = 0.0, a2 = 0.0;
    const size_t n = p.size();
    for (size_t k = 0; k < n; ++k) {
        const double ux = p[k][0] - x0, uy = p[k][1] - y0, vx = p[(k + 1) % n][0] - x0, vy = p[(k + 1) % n][1] - y0;
        const double cr = ux * vy - vx * uy;
        a2 += cr;
        ixx += cr * (ux * ux + ux * vx + vx * vx);
        iyy += cr * (uy * uy + uy * vy + vy * vy);
        ixy += cr * (ux * vy + 2.0 * ux * uy + 2.0 * vx * vy + vx * uy);
    }
    const double s = a2 < 0.0 ? -1.0 : 1.0;   // either orientation
    return {s * ixx / 12.0, s * ixy / 24.0, s * iyy / 12.0};
}

// Liang-Barsky: the part [t0, t1] of segment a + t (b - a), t in [0, 1], inside the box; false if none (or a single point).
bool clip_segment(const P& a, const P& b, double x0, double x1, double y0, double y1, double& t0, double& t1) {
    t0 = 0.0;
    t1 = 1.0;
    const double d[2] = {b[0] - a[0], b[1] - a[1]};
    const double lo[2] = {x0, y0}, hi[2] = {x1, y1};
    for (int ax = 0; ax < 2; ++ax) {
        if (d[ax] == 0.0) {
            if (a[ax] < lo[ax] || a[ax] > hi[ax]) return false;
            continue;
        }
        double ta = (lo[ax] - a[ax]) / d[ax], tb = (hi[ax] - a[ax]) / d[ax];
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
        if (t0 >= t1) return false;
    }
    return true;
}

// The edges of a polygon sorted into the rows (or columns) of a mesh they touch, in the poses `from` and `to` and any translation between them
// (its vertices lie between their two ends: a sum and a product round in order). An edge that meets the line `q` across `axis` is in the bin
// of q for certain, roundings included: the bin number does not decrease with the coordinate, and q lies between the edge's ends.
class EdgeBins {
public:
    void build(const std::vector<P>& from, const std::vector<P>& to, int axis, double origin, double h) {
        origin_ = origin;
        h_ = h;
        const size_t n = from.size();
        double lo = from[0][axis], hi = lo;
        for (size_t k = 0; k < n; ++k) {
            lo = std::min(lo, std::min(from[k][axis], to[k][axis]));
            hi = std::max(hi, std::max(from[k][axis], to[k][axis]));
        }
        first_ = bin(lo);
        start_.assign(static_cast<size_t>(bin(hi) - first_ + 2), 0);
        const auto range = [&](size_t k, int& b0, int& b1) {
            const size_t l = k + 1 == n ? 0 : k + 1;
            const double a = from[k][axis], b = from[l][axis], c = to[k][axis], d = to[l][axis];
            b0 = bin(std::min(std::min(a, b), std::min(c, d))) - first_;
            b1 = bin(std::max(std::max(a, b), std::max(c, d))) - first_;
        };
        int b0, b1;
        for (size_t k = 0; k < n; ++k) {
            range(k, b0, b1);
            for (int b = b0; b <= b1; ++b) ++start_[static_cast<size_t>(b + 1)];
        }
        for (size_t b = 1; b < start_.size(); ++b) start_[b] += start_[b - 1];
        edges_.resize(static_cast<size_t>(start_.back()));
        std::vector<int> at(start_.begin(), start_.end() - 1);
        for (size_t k = 0; k < n; ++k) {
            range(k, b0, b1);
            for (int b = b0; b <= b1; ++b) edges_[static_cast<size_t>(at[static_cast<size_t>(b)]++)] = static_cast<int>(k);
        }
    }
    // The edges (k: from vertex k to the next) that may meet the line `q`, ascending: [begin, end).
    void at(double q, const int*& begin, const int*& end) const {
        const int b = bin(q) - first_;
        const bool in = b >= 0 && b + 1 < static_cast<int>(start_.size());
        begin = in ? edges_.data() + start_[static_cast<size_t>(b)] : nullptr;
        end = in ? edges_.data() + start_[static_cast<size_t>(b + 1)] : nullptr;
    }

private:
    int bin(double q) const { return static_cast<int>(std::floor((q - origin_) / h_)); }
    double origin_ = 0.0, h_ = 1.0;
    int first_ = 0;
    std::vector<int> start_, edges_;
};

// The edges sorted by the columns and by the rows of a mesh.
struct SortedEdges {
    EdgeBins by[2];   // by x, by y
    void sort(const std::vector<P>& from, const std::vector<P>& to, const Mesh& m) {
        by[0].build(from, to, 0, m.x0, m.dx);
        by[1].build(from, to, 1, m.y0, m.dy);
    }
};

// A polygon and its sorted edges, so a query reads the few edges near it.
struct SortedPolygon {
    const std::vector<P>& pts;
    const SortedEdges& edges;
    // Polygon2D::contains with the edges of the row of y only (the others do not cross it): keep the two expressions the same.
    bool contains(double x, double y) const {
        bool in = false;
        const int *k, *end;
        for (edges.by[1].at(y, k, end); k != end; ++k) {
            const P& pj = pts[static_cast<size_t>(*k)];
            const P& pi = pts[static_cast<size_t>(*k) + 1 == pts.size() ? 0 : static_cast<size_t>(*k) + 1];
            const double xi = pi[0], yi = pi[1], xj = pj[0], yj = pj[1];
            if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) in = !in;
        }
        return in;
    }
};

// The work arrays of outside_length, kept from call to call.
struct SegmentWork {
    std::vector<double> ts;
    std::vector<std::array<double, 2>> along_edges;   // body edges lying on the segment's line: their span (in t)
};

// Length of the axis-aligned segment from (x, y) of length `len` along `axis` that lies outside the body (even-odd rule).
double outside_length(const SortedPolygon& body, int axis, double x, double y, double len, double& tmid, SegmentWork& work) {
    const std::vector<P>& pts = body.pts;
    const size_t n = pts.size();
    std::vector<double>& ts = work.ts;
    ts.assign({0.0, 1.0});
    const double fixed = axis == 0 ? y : x, start = axis == 0 ? x : y;
    const int fa = 1 - axis;   // the coordinate that is constant along the segment
    std::vector<std::array<double, 2>>& along_edges = work.along_edges;
    along_edges.clear();
    const int *e, *end;
    for (body.edges.by[fa].at(fixed, e, end); e != end; ++e) {
        const size_t k = static_cast<size_t>(*e);
        const P& a = pts[k];
        const P& b = pts[k + 1 == n ? 0 : k + 1];
        const double da = a[fa] - fixed, db = b[fa] - fixed;
        if (da == 0.0 && db == 0.0) {   // collinear with the face: the overlap is wall, closed on both sides
            const double ta = (a[axis] - start) / len, tb = (b[axis] - start) / len;
            along_edges.push_back({std::min(ta, tb), std::max(ta, tb)});
            for (const double t : {ta, tb})
                if (t > 0.0 && t < 1.0) ts.push_back(t);
            continue;
        }
        if ((da > 0.0) == (db > 0.0) || da == db) continue;   // the edge does not cross the line of the segment
        const double s = da / (da - db);
        const double along = a[axis] + s * (b[axis] - a[axis]);
        const double t = (along - start) / len;
        if (t > 0.0 && t < 1.0) ts.push_back(t);
    }
    std::sort(ts.begin(), ts.end());
    double out = 0.0, mom = 0.0;
    for (size_t k = 0; k + 1 < ts.size(); ++k) {
        const double t0 = ts[k], t1 = ts[k + 1];
        if (t1 <= t0) continue;
        const double tm = 0.5 * (t0 + t1);
        bool on_wall = false;
        for (const auto& w : along_edges) on_wall = on_wall || (tm > w[0] && tm < w[1]);
        if (on_wall) continue;
        const double px = axis == 0 ? x + tm * len : x, py = axis == 0 ? y : y + tm * len;
        if (!body.contains(px, py)) {
            out += (t1 - t0);
            mom += (t1 - t0) * tm;
        }
    }
    tmid = out > 0.0 ? mom / out : 0.5;
    return out;
}

}  // namespace

int CutGeometry::cut_index(int c) const {
    const auto it = std::lower_bound(cut.begin(), cut.end(), c);
    return (it != cut.end() && *it == c) ? static_cast<int>(it - cut.begin()) : -1;
}

int circle_sides(double r, double h) {
    if (!(r > 0.0) || !(h > 0.0)) throw std::invalid_argument("circle_sides: the radius and the cell size must be positive");
    int n = kCutCircleSides;
    while (2.0 * std::acos(-1.0) * r > n * h && n < (1 << 24)) n *= 2;
    return n;
}

Polygon2D circle_polygon(double cx, double cy, double r, int sides) {
    Polygon2D p;
    p.pts.reserve(static_cast<size_t>(sides));
    const double pi = std::acos(-1.0);
    for (int k = 0; k < sides; ++k) {
        const double a = 2.0 * pi * k / sides;
        p.pts.push_back({cx + r * std::cos(a), cy + r * std::sin(a)});
    }
    return p;
}

namespace {

constexpr double kCutRounding = 64.0 * std::numeric_limits<double>::epsilon();   // relative to the largest coordinate; fixed

// The coordinate `x`, or the grid line x0 + k h it differs from by less than the roundings of the mesh's coordinates.
double on_grid_line(double x, double x0, double L, double h) {
    const double line = x0 + std::floor((x - x0) / h + 0.5) * h;
    return std::abs(x - line) <= kCutRounding * std::max(std::abs(x0), std::abs(x0 + L)) ? line : x;
}

}   // namespace

double cut_min_fraction(const Mesh& m) {
    const auto roundings = [](double x0, double L, double h) { return std::max(std::abs(x0), std::abs(x0 + L)) / h; };
    double r = std::max(roundings(m.x0, m.Lx, m.dx), roundings(m.y0, m.Ly, m.dy));
    if (m.is3d()) r = std::max(r, roundings(m.z0, m.Lz, m.dz));
    return std::max(kCutMinFraction, kCutRounding * r);
}

CutGeometry build_cut_geometry(const Mesh& m, const Polygon2D& body_in, int i0w, int j0w) {
    if (m.is3d()) throw std::invalid_argument("build_cut_geometry: 2-D meshes only");
    if (body_in.pts.size() < 3) throw std::invalid_argument("build_cut_geometry: the body needs at least three vertices");
    std::vector<P> pts = body_in.pts;
    if (signed_area(pts) < 0.0) std::reverse(pts.begin(), pts.end());   // counter-clockwise: the right normal points out
    // a vertex within the roundings of its coordinates of a grid line lies on it (a circle whose extreme point touches a line, a side on
    // a line): on which side the roundings leave it would otherwise decide which cells are cut
    for (P& q : pts) {
        q[0] = on_grid_line(q[0], m.x0, m.Lx, m.dx);
        q[1] = on_grid_line(q[1], m.y0, m.Ly, m.dy);
    }
    SortedEdges edges;
    edges.sort(pts, pts, m);
    const SortedPolygon body{pts, edges};
    SegmentWork work;
    const size_t nv = pts.size();
    const int nx = m.nx, ny = m.ny;
    const double dx = m.dx, dy = m.dy, min_fraction = cut_min_fraction(m);

    CutGeometry g;
    g.i0 = i0w;
    g.j0 = j0w;
    g.alpha.assign(static_cast<size_t>(m.num_cells()), 1.0);
    g.beta.assign(static_cast<size_t>(m.num_faces()), 1.0);
    g.face_mid.assign(static_cast<size_t>(m.num_faces()), 0.5);

    double bx0 = pts[0][0], bx1 = bx0, by0 = pts[0][1], by1 = by0;   // the body's box
    for (size_t k = 0; k < nv; ++k) {
        bx0 = std::min(bx0, pts[k][0]);
        bx1 = std::max(bx1, pts[k][0]);
        by0 = std::min(by0, pts[k][1]);
        by1 = std::max(by1, pts[k][1]);
    }
    // the cells the body's box covers, and one more round (the cells that can be cut, solid or next to a sliver)
    const int ci0 = std::max(0, static_cast<int>(std::floor((bx0 - m.x0) / dx)) - 1 - i0w);
    const int ci1 = std::min(nx - 1, static_cast<int>(std::floor((bx1 - m.x0) / dx)) + 1 - i0w);
    const int cj0 = std::max(0, static_cast<int>(std::floor((by0 - m.y0) / dy)) - 1 - j0w);
    const int cj1 = std::min(ny - 1, static_cast<int>(std::floor((by1 - m.y0) / dy)) + 1 - j0w);
    // the work arrays over those cells only (a moving body builds its geometry every step: no array of the whole mesh but the results)
    const int ki0 = std::max(0, ci0 - 1), kj0 = std::max(0, cj0 - 1);
    const int knx = std::max(0, std::min(nx - 1, ci1 + 1) - ki0 + 1), kny = std::max(0, std::min(ny - 1, cj1 + 1) - kj0 + 1);
    const size_t nk = static_cast<size_t>(knx) * static_cast<size_t>(kny);
    const auto K = [&](int c) {   // a cell's slot (only cells of the box are stored)
        return static_cast<size_t>(c / nx - kj0) * static_cast<size_t>(knx) + static_cast<size_t>(c % nx - ki0);
    };
    const auto in_box = [&](int c) {
        const int i = c % nx - ki0, j = c / nx - kj0;
        return i >= 0 && i < knx && j >= 0 && j < kny;
    };
    std::vector<std::array<double, 2>> wvec(nk, {0.0, 0.0});
    std::vector<std::array<double, 2>> wmid(nk, {0.0, 0.0});
    std::vector<double> wlen(nk, 0.0);
    std::vector<char> crossed(nk, 0);
    std::vector<char> thin(nk, 0), incut(nk, 0);
    std::vector<std::array<double, 2>> fcen(nk, {0.0, 0.0});
    std::vector<std::array<double, 3>> fmom(nk, {0.0, 0.0, 0.0});
    // the cells each edge crosses: walk the edge's bounding box of cells and clip (exact topology: a cell is cut iff an edge crosses it)
    for (size_t k = 0; k < nv; ++k) {
        const P& a = pts[k];
        const P& b = pts[(k + 1) % nv];
        const int i0 = std::max(0, static_cast<int>(std::floor((std::min(a[0], b[0]) - m.x0) / dx)) - 1 - i0w);
        const int i1 = std::min(nx - 1, static_cast<int>(std::floor((std::max(a[0], b[0]) - m.x0) / dx)) + 1 - i0w);
        const int j0 = std::max(0, static_cast<int>(std::floor((std::min(a[1], b[1]) - m.y0) / dy)) - 1 - j0w);
        const int j1 = std::min(ny - 1, static_cast<int>(std::floor((std::max(a[1], b[1]) - m.y0) / dy)) + 1 - j0w);
        const double ex = b[0] - a[0], ey = b[1] - a[1];
        for (int j = j0; j <= j1; ++j)
            for (int i = i0; i <= i1; ++i) {
                // (a grid line is the same number for the cells on both its sides)
                const double x0 = m.x0 + (i + i0w) * dx, y0 = m.y0 + (j + j0w) * dy, x1 = m.x0 + (i + i0w + 1) * dx, y1 = m.y0 + (j + j0w + 1) * dy;
                double t0, t1;
                if (!clip_segment(a, b, x0, x1, y0, y1, t0, t1)) continue;
                // an edge on a face of the cell (grid-aligned) is the wall of the cell its outward normal (ey, -ex) points into
                if (ex == 0.0 && (a[0] == x0 || a[0] == x1) && (a[0] == x0 ? ey <= 0.0 : ey >= 0.0)) continue;
                if (ey == 0.0 && (a[1] == y0 || a[1] == y1) && (a[1] == y0 ? ex >= 0.0 : ex <= 0.0)) continue;
                const size_t c = K(m.cell(i, j));
                const double s = t1 - t0;
                // out of the fluid = into the body = minus the outward normal (ey, -ex) of a counter-clockwise edge
                wvec[c][0] += -ey * s;
                wvec[c][1] += ex * s;
                const double L = s * std::hypot(ex, ey);
                const double tm = 0.5 * (t0 + t1);
                wmid[c][0] += L * (a[0] + tm * ex);
                wmid[c][1] += L * (a[1] + tm * ey);
                wlen[c] += L;
                crossed[c] = 1;
            }
    }
    if (bx0 < m.x0 || bx1 > m.x0 + m.Lx || by0 < m.y0 || by1 > m.y0 + m.Ly)
        throw std::invalid_argument("build_cut_geometry: the body must lie inside the domain");

    // fractions: cut cells by area, the others fluid or solid by their centre (only cells inside the body's box can be solid)
    std::vector<std::vector<P>> column(static_cast<size_t>(std::max(0, ci1 - ci0 + 1)));   // the body between the sides of a column, made when first asked for
    std::vector<char> clipped(column.size(), 0);
    for (int j = cj0; j <= cj1; ++j)
        for (int i = ci0; i <= ci1; ++i) {
            const int c = m.cell(i, j);
            const size_t kc = K(c);
            const double x0 = m.x0 + (i + i0w) * dx, y0 = m.y0 + (j + j0w) * dy;
            if (crossed[kc] && wlen[kc] > 0.0) {
                double bcx, bcy;
                const double x1 = m.x0 + (i + i0w + 1) * dx, y1 = m.y0 + (j + j0w + 1) * dy, box = (x1 - x0) * (y1 - y0);
                const size_t col = static_cast<size_t>(i - ci0);
                if (!clipped[col]) {
                    column[col] = clip_between(pts, 0, x0, x1);
                    clipped[col] = 1;
                }
                const std::vector<P> part = clip_between(column[col], 1, y0, y1);
                const double solid = area_in_box(part, x0, x1, y0, y1, bcx, bcy);   // (bcx, bcy from the lower corner)
                const double a = 1.0 - solid / box;
                if (a > min_fraction) {
                    g.alpha[c] = a;
                    g.cut.push_back(c);
                    incut[kc] = 1;
                    // the fluid part's centroid: the square's minus the body part's, weighted by their areas
                    const double fa = box - solid;
                    const double lx = (0.5 * (x1 - x0) * box - bcx * solid) / fa, ly = (0.5 * (y1 - y0) * box - bcy * solid) / fa;
                    fcen[kc] = {x0 + lx, y0 + ly};
                    // its second moments about the centroid: the square's minus the body part's (local coordinates)
                    const std::array<double, 3> bm = moments_in_box(part, x0, y0);
                    fmom[kc] = {(dx * dx * dx * dy / 3.0 - bm[0]) / fa - lx * lx, (dx * dx * dy * dy / 4.0 - bm[1]) / fa - lx * ly,
                               (dx * dy * dy * dy / 3.0 - bm[2]) / fa - ly * ly};
                } else {
                    // crossed with too little fluid (a sliver under a wall that runs along a grid line, an edge through a corner): solid;
                    // its fluid goes with it, and its wetted faces become the wall of the cells beyond them (below)
                    g.alpha[c] = 0.0;
                    thin[kc] = 1;
                    g.removed.push_back(c);
                    const double fa = box - solid;
                    if (fa > 0.0) {
                        g.removed_area += fa;
                        g.removed_moment[0] += (x0 + 0.5 * dx) * box - (x0 + bcx) * solid;
                        g.removed_moment[1] += (y0 + 0.5 * dy) * box - (y0 + bcy) * solid;
                    }
                }
            } else if (body.contains(m.xc(i + i0w), m.yc(j + j0w))) {
                g.alpha[c] = 0.0;
            }
        }
    // the wall of the fluid cells next to a sliver made solid: the wetted part of their face toward it (a whole cell next to one becomes a
    // cut cell with fluid fraction 1), so every cell still closes and the wall keeps its pressure there
    for (int j = std::max(0, cj0 - 1); j <= std::min(ny - 1, cj1 + 1); ++j)
        for (int i = std::max(0, ci0 - 1); i <= std::min(nx - 1, ci1 + 1); ++i) {
            const int c = m.cell(i, j);
            if (!(g.alpha[c] > 0.0)) continue;
            const size_t kc = K(c);
            const double x0 = m.x0 + (i + i0w) * dx, y0 = m.y0 + (j + j0w) * dy;
            bool walled = false;
            // the four faces: (neighbour, axis of the face's segment (1: along y), its lower end, its length, outward normal)
            const int nbs[4] = {i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1};
            const double fx0[4] = {x0, m.x0 + (i + i0w + 1) * dx, x0, x0}, fy0[4] = {y0, y0, y0, m.y0 + (j + j0w + 1) * dy};
            const double nxo[4] = {-1.0, 1.0, 0.0, 0.0}, nyo[4] = {0.0, 0.0, -1.0, 1.0};
            for (int s = 0; s < 4; ++s) {
                if (nbs[s] < 0 || !in_box(nbs[s]) || !thin[K(nbs[s])]) continue;
                const bool xf = s < 2;
                double mid = 0.5;
                const double w = outside_length(body, xf ? 1 : 0, fx0[s], fy0[s], xf ? dy : dx, mid, work) * (xf ? dy : dx);
                if (!(w > 0.0)) continue;
                const double px = xf ? fx0[s] : fx0[s] + mid * dx, py = xf ? fy0[s] + mid * dy : fy0[s];
                wvec[kc][0] += nxo[s] * w;
                wvec[kc][1] += nyo[s] * w;
                wmid[kc][0] += w * px;
                wmid[kc][1] += w * py;
                wlen[kc] += w;
                walled = true;
            }
            if (walled && !incut[kc]) {
                g.cut.push_back(c);
                incut[kc] = 1;
                fcen[kc] = {m.xc(i + i0w), m.yc(j + j0w)};
                fmom[kc] = {dx * dx / 12.0, 0.0, dy * dy / 12.0};
            }
        }
    std::sort(g.cut.begin(), g.cut.end());
    for (const int c0 : g.cut) {
        const size_t c = K(c0);
        g.wall_vec_edges.push_back(wvec[c]);
        g.centroid.push_back(fcen[c]);
        g.moment.push_back(fmom[c]);
        g.wall_len.push_back(wlen[c]);
        g.wall_mid.push_back({wmid[c][0] / wlen[c], wmid[c][1] / wlen[c]});
    }

    // apertures: faces of cut cells by intersection with the body; faces between two uncut cells open unless a side is solid
    for (int j = cj0; j <= cj1; ++j)
        for (int i = ci0; i <= ci1 + 1 && i <= nx; ++i) {   // x-faces
            const int l = i > 0 ? m.cell(i - 1, j) : -1, r = i < nx ? m.cell(i, j) : -1;
            const bool cutside = (l >= 0 && g.cut_index(l) >= 0) || (r >= 0 && g.cut_index(r) >= 0);
            const int f = m.xface(i, j);
            if ((l >= 0 && g.alpha[l] == 0.0) || (r >= 0 && g.alpha[r] == 0.0))
                g.beta[f] = 0.0;   // a face of a solid cell is closed (the cut neighbour's wall vector takes the rest)
            else if (cutside)
                g.beta[f] = outside_length(body, 1, m.x0 + (i + i0w) * dx, m.y0 + (j + j0w) * dy, dy, g.face_mid[f], work);
        }
    for (int j = cj0; j <= cj1 + 1 && j <= ny; ++j)
        for (int i = ci0; i <= ci1; ++i) {   // y-faces
            const int b = j > 0 ? m.cell(i, j - 1) : -1, t = j < ny ? m.cell(i, j) : -1;
            const bool cutside = (b >= 0 && g.cut_index(b) >= 0) || (t >= 0 && g.cut_index(t) >= 0);
            const int f = m.yface(i, j);
            if ((b >= 0 && g.alpha[b] == 0.0) || (t >= 0 && g.alpha[t] == 0.0))
                g.beta[f] = 0.0;   // a face of a solid cell is closed (the cut neighbour's wall vector takes the rest)
            else if (cutside)
                g.beta[f] = outside_length(body, 0, m.x0 + (i + i0w) * dx, m.y0 + (j + j0w) * dy, dx, g.face_mid[f], work);
        }

    // the wall vector of each cut cell closes its faces (minus their sum): one rounding, whatever the number of edges inside it
    for (const int c : g.cut) {
        const int i = c % nx, j = c / nx;
        g.wall_vec.push_back({-(g.beta[m.xface(i + 1, j)] * dy - g.beta[m.xface(i, j)] * dy),
                              -(g.beta[m.yface(i, j + 1)] * dx - g.beta[m.yface(i, j)] * dx)});
    }

    // merge groups: a small cut cell joins the neighbour across its most wetted face that is not small; failing that, the nearest
    // cell that is not small reachable through wetted faces (breadth first)
    g.root.resize(static_cast<size_t>(m.num_cells()));
    for (int c = 0; c < m.num_cells(); ++c) g.root[c] = c;
    const auto small = [&](int c) { return g.alpha[c] > 0.0 && g.alpha[c] < kCutMergeFraction; };
    const auto wetted = [&](int c, std::vector<std::pair<int, double>>& nb) {   // (neighbour, wetted length) with fluid in it
        nb.clear();
        const int i = c % nx, j = c / nx;
        const int fs[4] = {m.xface(i, j), m.xface(i + 1, j), m.yface(i, j), m.yface(i, j + 1)};
        const int ns[4] = {i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1};
        const double ls[4] = {dy, dy, dx, dx};
        for (int s = 0; s < 4; ++s)
            if (ns[s] >= 0 && g.beta[fs[s]] > 0.0 && g.alpha[ns[s]] > 0.0) nb.push_back({ns[s], g.beta[fs[s]] * ls[s]});
    };
    std::vector<std::pair<int, double>> nb;
    for (const int c : g.cut) {
        if (!small(c)) continue;
        wetted(c, nb);
        int best = -1;
        double bw = -1.0;
        // a wetted length within roundoff of the best is a tie, kept by the first face (left, right, bottom, top): a body symmetric
        // about a diagonal through grid nodes has equal lengths there, and roundoff alone must not pick a cell and its mirror differently
        for (const auto& [n, w] : nb)
            if (!small(n) && w > bw * (1.0 + kCutTie)) {
                best = n;
                bw = w;
            }
        if (best < 0) {   // breadth first through wetted (small) cells
            std::deque<int> q = {c};
            std::vector<int> seen = {c};
            while (!q.empty() && best < 0) {
                const int u = q.front();
                q.pop_front();
                wetted(u, nb);
                std::sort(nb.begin(), nb.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                for (const auto& [n, w] : nb) {
                    if (std::find(seen.begin(), seen.end(), n) != seen.end()) continue;
                    if (!small(n)) {
                        best = n;
                        break;
                    }
                    seen.push_back(n);
                    q.push_back(n);
                }
            }
        }
        if (best < 0)
            throw std::runtime_error("build_cut_geometry: a small cut cell (cell " + std::to_string(c) +
                                     ") is cut off from every cell that is not small");
        g.root[c] = best;
    }
    return g;
}

std::vector<double> cut_closure_defects(const Mesh& m, const CutGeometry& g, bool edges) {
    std::vector<double> out;
    out.reserve(g.cut.size());
    for (size_t k = 0; k < g.cut.size(); ++k) {
        const int c = g.cut[k], i = c % m.nx, j = c / m.nx;
        const std::array<double, 2>& v = edges ? g.wall_vec_edges[k] : g.wall_vec[k];
        const double sx = g.beta[m.xface(i + 1, j)] * m.dy - g.beta[m.xface(i, j)] * m.dy + v[0];
        const double sy = g.beta[m.yface(i, j + 1)] * m.dx - g.beta[m.yface(i, j)] * m.dx + v[1];
        out.push_back(std::hypot(sx, sy) / (2.0 * (m.dx + m.dy)));
    }
    return out;
}

std::vector<double> swept_apertures(const Mesh& m, const Polygon2D& body, double tx, double ty, double turn, double px, double py,
                                    const std::vector<SweptFace>& faces, int i0, int j0) {
    const std::vector<P>& v = body.pts;
    const size_t nv = v.size();
    if (nv < 3) throw std::invalid_argument("swept_apertures: the body needs at least three vertices");
    // the polygon at s: a translation alone moves every vertex by s t (no rounding of a rotation by zero)
    const auto placed = [&](double s, std::vector<P>& q) {
        q.resize(nv);
        if (turn == 0.0) {
            for (size_t k = 0; k < nv; ++k) q[k] = {v[k][0] + s * tx, v[k][1] + s * ty};
            return;
        }
        const double ca = std::cos(s * turn), sa = std::sin(s * turn);
        for (size_t k = 0; k < nv; ++k) {
            const double ex = v[k][0] - px, ey = v[k][1] - py;
            q[k] = {px + ca * ex - sa * ey + s * tx, py + sa * ex + ca * ey + s * ty};
        }
    };
    const int n = static_cast<int>(faces.size());
    std::vector<double> out(faces.size(), 0.0);
    // a turn samples every face at the same poses: placed and sorted once. A translation has its own poses at every face (the events), but one
    // sort of the edges by all they sweep
    std::vector<std::vector<P>> pose(turn == 0.0 ? 1 : kCutSweepSamples + 1);
    std::vector<SortedEdges> edges(pose.size());
    if (turn == 0.0) {
        placed(1.0, pose[0]);
        edges[0].sort(v, pose[0], m);
    } else {
        for (size_t k = 0; k < pose.size(); ++k) {
            placed(static_cast<double>(k) / kCutSweepSamples, pose[k]);
            edges[k].sort(pose[k], pose[k], m);
        }
    }
#pragma omp parallel for schedule(dynamic, 8)
    for (int fi = 0; fi < n; ++fi) {
        const SweptFace& f = faces[static_cast<size_t>(fi)];
        // the face's segment: an x-face runs along y from its lower end, a y-face along x; `fa` is the coordinate constant along it
        const int along = f.axis == 0 ? 1 : 0, fa = 1 - along;
        const double x = m.x0 + (i0 + f.i) * m.dx, y = m.y0 + (j0 + f.j) * m.dy, len = f.axis == 0 ? m.dy : m.dx;
        const P e0 = {x, y}, e1 = {f.axis == 0 ? x : x + len, f.axis == 0 ? y + len : y};
        std::vector<double> ss;
        SegmentWork work;
        if (turn == 0.0) {
            // the events of a translation: a vertex crosses the face's line, an edge passes an end of the face
            const double d[2] = {tx, ty};
            if (d[fa] != 0.0)
                for (size_t k = 0; k < nv; ++k) {
                    const double s = ((fa == 0 ? x : y) - v[k][static_cast<size_t>(fa)]) / d[fa];
                    if (s > 0.0 && s < 1.0) ss.push_back(s);
                }
            for (size_t k = 0; k < nv; ++k) {
                const P& a = v[k];
                const P& b = v[(k + 1) % nv];
                const double ex = b[0] - a[0], ey = b[1] - a[1], den = tx * ey - ty * ex, ee = ex * ex + ey * ey;
                if (den == 0.0 || !(ee > 0.0)) continue;
                for (const P& e : {e0, e1}) {
                    const double s = ((e[0] - a[0]) * ey - (e[1] - a[1]) * ex) / den;
                    if (!(s > 0.0 && s < 1.0)) continue;
                    const double lam = ((e[0] - a[0] - s * tx) * ex + (e[1] - a[1] - s * ty) * ey) / ee;
                    if (lam >= -1e-12 && lam <= 1.0 + 1e-12) ss.push_back(s);
                }
            }
            std::sort(ss.begin(), ss.end());
            ss.erase(std::unique(ss.begin(), ss.end()), ss.end());
        }
        double mid = 0.5;
        if (turn == 0.0) {   // linear between the events: the middle of each interval, never an event itself (the aperture jumps when a side of
                             // the body parallel to the face crosses its line)
            double from = 0.0, sum = 0.0;
            std::vector<P> q;
            ss.push_back(1.0);
            for (const double s : ss) {
                placed(0.5 * (from + s), q);
                sum += (s - from) * outside_length({q, edges[0]}, along, x, y, len, mid, work);
                from = s;
            }
            out[static_cast<size_t>(fi)] = sum;
            continue;
        }
        // a turn: the trapezoid rule from s = 0 to 1 through the inner points. A face the
        // geometry closed takes the body's own aperture at that end: a crossed cell with less than kCutMinFraction fluid is solid there and
        // its faces closed, while the fluid cell beyond keeps its whole fluid fraction (with the closed value its swept volume would miss
        // the face's share of the step's sweep)
        double s0 = 0.0, b0 = f.b0, sum = 0.0;
        if (b0 == 0.0) b0 = outside_length({pose.front(), edges.front()}, along, x, y, len, mid, work);
        double b1 = f.b1;
        if (b1 == 0.0) b1 = outside_length({pose.back(), edges.back()}, along, x, y, len, mid, work);
        for (int k = 1; k < kCutSweepSamples; ++k) {
            const double s = static_cast<double>(k) / kCutSweepSamples;
            const double b = outside_length({pose[static_cast<size_t>(k)], edges[static_cast<size_t>(k)]}, along, x, y, len, mid, work);
            sum += 0.5 * (s - s0) * (b0 + b);
            s0 = s;
            b0 = b;
        }
        sum += 0.5 * (1.0 - s0) * (b0 + b1);
        out[static_cast<size_t>(fi)] = sum;
    }
    return out;
}

int CutGeometry3::cut_index(int c) const {
    const auto it = std::lower_bound(cut.begin(), cut.end(), c);
    return (it != cut.end() && *it == c) ? static_cast<int>(it - cut.begin()) : -1;
}

double CutGeometry3::alpha_of(int c) const {
    const int k = cut_index(c);
    return k >= 0 ? alpha[static_cast<size_t>(k)] : (solid[static_cast<size_t>(c)] ? 0.0 : 1.0);
}

double CutGeometry3::face_beta(const Mesh& m, int c, int s) const {
    const int k = cut_index(c);
    if (k >= 0) return beta[static_cast<size_t>(k)][static_cast<size_t>(s)];
    const int i = c % m.nx, j = (c / m.nx) % m.ny, kk = c / (m.nx * m.ny), d = s / 2, up = s % 2;
    int idx[3] = {i, j, kk};
    const int nd[3] = {m.nx, m.ny, m.nz};
    idx[d] += up ? 1 : -1;
    const bool own_solid = solid[static_cast<size_t>(c)] != 0;
    if (idx[d] < 0 || idx[d] >= nd[d]) return own_solid ? 0.0 : 1.0;   // a side of the domain
    const int n = m.cell(idx[0], idx[1], idx[2]);
    const int kn = cut_index(n);
    if (kn >= 0) return beta[static_cast<size_t>(kn)][static_cast<size_t>(s ^ 1)];
    return own_solid || solid[static_cast<size_t>(n)] ? 0.0 : 1.0;
}

CutGeometry3 extrude_cut_geometry(const Mesh& m, const CutGeometry& layer) {
    if (!m.is3d()) throw std::invalid_argument("extrude_cut_geometry: 3-D meshes only");
    const int nx = m.nx, ny = m.ny, nz = m.nz, nxy = nx * ny;
    if (static_cast<int>(layer.alpha.size()) != nxy) throw std::invalid_argument("extrude_cut_geometry: the layer is not the mesh's");
    const Mesh l2 = generate_cartesian_mesh(m.Lx, m.Ly, nx, ny, m.x0, m.y0);
    CutGeometry3 g;
    g.i0 = layer.i0;   // (a window of the mesh: its layers are the layer's window, every layer of the mesh)
    g.j0 = layer.j0;
    g.solid.assign(static_cast<size_t>(m.num_cells()), 0);
    for (int k = 0; k < nz; ++k)
        for (int c2 = 0; c2 < nxy; ++c2) g.solid[static_cast<size_t>(k * nxy + c2)] = layer.alpha[static_cast<size_t>(c2)] == 0.0 ? 1 : 0;
    const size_t n2 = layer.cut.size(), n3 = n2 * static_cast<size_t>(nz);
    g.cut.resize(n3);
    g.alpha.resize(n3);
    g.beta.resize(n3);
    g.face_mid.resize(n3);
    g.wall_vec.resize(n3);
    g.wall_area.resize(n3);
    g.wall_mid.resize(n3);
    g.centroid.resize(n3);
    g.moment.resize(n3);
    g.root.resize(n3);
    const double dx = m.dx, dy = m.dy, dz = m.dz;
    for (int k = 0; k < nz; ++k) {
        const double zc = m.z0 + (k + 0.5) * dz;
        for (size_t q = 0; q < n2; ++q) {
            const int c2 = layer.cut[q], i = c2 % nx, j = c2 / nx;
            const size_t t = static_cast<size_t>(k) * n2 + q;
            g.cut[t] = k * nxy + c2;
            const double a = layer.alpha[static_cast<size_t>(c2)];
            g.alpha[t] = a;
            const int fx0 = l2.xface(i, j), fx1 = l2.xface(i + 1, j), fy0 = l2.yface(i, j), fy1 = l2.yface(i, j + 1);
            g.beta[t] = {layer.beta[static_cast<size_t>(fx0)], layer.beta[static_cast<size_t>(fx1)], layer.beta[static_cast<size_t>(fy0)],
                         layer.beta[static_cast<size_t>(fy1)], a, a};
            const double cx = layer.centroid[q][0], cy = layer.centroid[q][1];
            const double fxc = (cx - (m.x0 + (i + layer.i0) * dx)) / dx, fyc = (cy - (m.y0 + (j + layer.j0) * dy)) / dy;
            // x faces: (y, z); y faces: (x, z); z faces: (x, y), the layer's fluid centroid
            g.face_mid[t] = {layer.face_mid[static_cast<size_t>(fx0)], 0.5, layer.face_mid[static_cast<size_t>(fx1)], 0.5,
                             layer.face_mid[static_cast<size_t>(fy0)], 0.5, layer.face_mid[static_cast<size_t>(fy1)], 0.5, fxc, fyc, fxc, fyc};
            g.wall_vec[t] = {layer.wall_vec[q][0] * dz, layer.wall_vec[q][1] * dz, 0.0};
            g.wall_area[t] = layer.wall_len[q] * dz;
            g.wall_mid[t] = {layer.wall_mid[q][0], layer.wall_mid[q][1], zc};
            g.centroid[t] = {cx, cy, zc};
            g.moment[t] = {layer.moment[q][0], layer.moment[q][1], 0.0, layer.moment[q][2], 0.0, dz * dz / 12.0};
            g.root[t] = k * nxy + layer.root[static_cast<size_t>(c2)];
        }
    }
    return g;
}

int cut_thin_cells3(const CutGeometry3& g) {
    int n = 0;
    for (size_t k = 0; k < g.cut.size(); ++k) {
        const auto& v = g.wall_vec[k];
        if (std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) < 0.25 * g.wall_area[k]) ++n;
    }
    return n;
}

std::vector<double> cut_closure_defects3(const Mesh& m, const CutGeometry3& g) {
    std::vector<double> out(g.cut.size());
    const double A[3] = {m.dy * m.dz, m.dx * m.dz, m.dx * m.dy};
    for (size_t k = 0; k < g.cut.size(); ++k) {
        double v[3] = {g.wall_vec[k][0], g.wall_vec[k][1], g.wall_vec[k][2]};
        for (int s = 0; s < 6; ++s) v[s / 2] += (s % 2 ? 1.0 : -1.0) * g.beta[k][static_cast<size_t>(s)] * A[s / 2];
        out[k] = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    return out;
}

}  // namespace fv
