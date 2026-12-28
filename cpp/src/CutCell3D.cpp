// Cut-cell geometry of a closed triangulated body on the uniform 3-D mesh (see CutCell.hpp).
//
// One predicate decides every side test: a point on the plane x_d = X counts as being on its + side (x_d >= X), so the geometry is that of
// the planes moved a hair toward -x_d; the slices of the body by the grid planes and the pieces of its triangles inside the cell boxes then
// bound the same solid. A slice is chained by the mesh's edges (each edge's crossing point computed once), never by matching coordinates.
// Per cell (coordinates from its centre): the solid volume and its moments come from the divergence theorem over the triangle pieces in the
// box and the solid parts of the box faces; the fluid's are the box's minus those.
#include "fv/CutCell.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fv {

namespace {

using V3 = std::array<double, 3>;
using P2 = std::array<double, 2>;

// Sutherland-Hodgman in 2-D: keep the side x_axis >= c (lower) or x_axis < c (upper, i.e. not >= c); orientation kept.
void clip2(const std::vector<P2>& in, int axis, double c, bool lower, std::vector<P2>& out) {
    out.clear();
    const size_t n = in.size();
    for (size_t k = 0; k < n; ++k) {
        const P2& a = in[k];
        const P2& b = in[(k + 1) % n];
        const bool ia = (a[static_cast<size_t>(axis)] >= c) == lower, ib = (b[static_cast<size_t>(axis)] >= c) == lower;
        if (ia) out.push_back(a);
        if (ia != ib) {
            const double t = (c - a[static_cast<size_t>(axis)]) / (b[static_cast<size_t>(axis)] - a[static_cast<size_t>(axis)]);
            P2 x = {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])};
            x[static_cast<size_t>(axis)] = c;
            out.push_back(x);
        }
    }
}

// A triangle clipped by the six sides of a cell box, on the stack: a clip adds at most one point per two of its points (the in/out changes),
// so 3 points never grow past 28.
struct Poly3 {
    V3 p[32];
    size_t n = 0;
};

// the same in 3-D for a planar polygon (the clip of a triangle by the cell box)
void clip3(const Poly3& in, int axis, double c, bool lower, Poly3& out) {
    out.n = 0;
    const size_t n = in.n;
    for (size_t k = 0; k < n; ++k) {
        const V3& a = in.p[k];
        const V3& b = in.p[(k + 1) % n];
        const bool ia = (a[static_cast<size_t>(axis)] >= c) == lower, ib = (b[static_cast<size_t>(axis)] >= c) == lower;
        if (ia) out.p[out.n++] = a;
        if (ia != ib) {
            const double t = (c - a[static_cast<size_t>(axis)]) / (b[static_cast<size_t>(axis)] - a[static_cast<size_t>(axis)]);
            V3 x = {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])};
            x[static_cast<size_t>(axis)] = c;
            out.p[out.n++] = x;
        }
    }
}

// signed area and first moments (integrals of u, v) of a polygon in the plane, in coordinates relative to (u0, v0)
void poly_area2(const std::vector<P2>& p, double u0, double v0, double& a, double& mu, double& mv) {
    double a2 = 0.0, su = 0.0, sv = 0.0;
    const size_t n = p.size();
    for (size_t k = 0; k < n; ++k) {
        const double ux = p[k][0] - u0, uy = p[k][1] - v0, vx = p[(k + 1) % n][0] - u0, vy = p[(k + 1) % n][1] - v0;
        const double cr = ux * vy - vx * uy;
        a2 += cr;
        su += (ux + vx) * cr;
        sv += (uy + vy) * cr;
    }
    a = 0.5 * a2;
    mu = su / 6.0;
    mv = sv / 6.0;
}

// Integrals over a planar polygon (3-D, coordinates X relative to the box centre, fan triangulation, exact for polynomials up to degree 3):
// the ones the divergence theorem of a cell reads: area, int X_a, int X_a^2, int X_a^3, and int X^2 Y, X^2 Z, Y^2 Z.
struct PolyInt {
    double area = 0.0;
    double m1[3] = {0.0, 0.0, 0.0};
    double m2[3] = {0.0, 0.0, 0.0};    // int X_a^2
    double m3[3] = {0.0, 0.0, 0.0};    // int X_a^3
    double m3o[3] = {0.0, 0.0, 0.0};   // int X^2 Y, int X^2 Z, int Y^2 Z
};
void integrate(const Poly3& poly, const V3& xc, PolyInt& r) {
    const V3* p = poly.p;
    const size_t n = poly.n;
    if (n < 3) return;
    V3 x0;
    for (int a = 0; a < 3; ++a) x0[static_cast<size_t>(a)] = p[0][static_cast<size_t>(a)] - xc[static_cast<size_t>(a)];
    for (size_t k = 1; k + 1 < n; ++k) {
        V3 x1, x2;
        for (int a = 0; a < 3; ++a) {
            x1[static_cast<size_t>(a)] = p[k][static_cast<size_t>(a)] - xc[static_cast<size_t>(a)];
            x2[static_cast<size_t>(a)] = p[k + 1][static_cast<size_t>(a)] - xc[static_cast<size_t>(a)];
        }
        const double e1[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]}, e2[3] = {x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2]};
        const double cr[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double A = 0.5 * std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
        if (!(A > 0.0)) continue;
        const V3* v[3] = {&x0, &x1, &x2};
        r.area += A;
        for (int a = 0; a < 3; ++a) r.m1[a] += A / 3.0 * ((*v[0])[static_cast<size_t>(a)] + (*v[1])[static_cast<size_t>(a)] + (*v[2])[static_cast<size_t>(a)]);
        for (int a = 0; a < 3; ++a) {
            double s = 0.0, sa = 0.0, sb = 0.0;
            for (int i = 0; i < 3; ++i) {
                s += (*v[i])[static_cast<size_t>(a)] * (*v[i])[static_cast<size_t>(a)];
                sa += (*v[i])[static_cast<size_t>(a)];
                sb += (*v[i])[static_cast<size_t>(a)];
            }
            r.m2[a] += A / 12.0 * (s + sa * sb);
        }
        // int X_a X_b X_c: int lambda_i lambda_j lambda_k = A / 10 (i = j = k), A / 30 (two equal), A / 60 (all different)
        const auto third = [&](int a, int b, int c) {
            double s = 0.0;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 3; ++k) {
                        const double w = (i == j && j == k) ? 1.0 / 10.0 : ((i == j || j == k || i == k) ? 1.0 / 30.0 : 1.0 / 60.0);
                        s += w * (*v[i])[static_cast<size_t>(a)] * (*v[j])[static_cast<size_t>(b)] * (*v[k])[static_cast<size_t>(c)];
                    }
            return A * s;
        };
        for (int a = 0; a < 3; ++a) r.m3[a] += third(a, a, a);
        r.m3o[0] += third(0, 0, 1);
        r.m3o[1] += third(0, 0, 2);
        r.m3o[2] += third(1, 1, 2);
    }
}

// the slice of the body by the plane x_d = X, as closed loops in the plane's coordinates (u, v) = (x_{d+1}, x_{d+2}) (cyclic: the same
// handedness for every d), the solid on the left of each loop
std::vector<std::vector<P2>> slice(const TriMesh& b, const std::vector<int>& tris, int d, double X) {
    const int du = (d + 1) % 3, dv = (d + 2) % 3;
    const auto plus = [&](int vi) { return b.v[static_cast<size_t>(vi)][static_cast<size_t>(d)] >= X; };
    std::unordered_map<unsigned long long, P2> pt;                  // edge -> its crossing point
    std::unordered_map<unsigned long long, unsigned long long> next;   // a segment: from the crossing of one edge to that of another
    const auto key = [](int a, int c) {
        const unsigned long long lo = static_cast<unsigned long long>(std::min(a, c)), hi = static_cast<unsigned long long>(std::max(a, c));
        return (lo << 32) | hi;
    };
    const auto crossing = [&](int a, int c) {
        const unsigned long long k = key(a, c);
        if (!pt.count(k)) {
            const V3& p0 = b.v[static_cast<size_t>(std::min(a, c))];
            const V3& p1 = b.v[static_cast<size_t>(std::max(a, c))];
            const double t = (X - p0[static_cast<size_t>(d)]) / (p1[static_cast<size_t>(d)] - p0[static_cast<size_t>(d)]);
            pt[k] = {p0[static_cast<size_t>(du)] + t * (p1[static_cast<size_t>(du)] - p0[static_cast<size_t>(du)]),
                     p0[static_cast<size_t>(dv)] + t * (p1[static_cast<size_t>(dv)] - p0[static_cast<size_t>(dv)])};
        }
        return k;
    };
    for (const int ti : tris) {
        const auto& t = b.t[static_cast<size_t>(ti)];
        const bool s[3] = {plus(t[0]), plus(t[1]), plus(t[2])};
        if (s[0] == s[1] && s[1] == s[2]) continue;
        unsigned long long from = 0, to = 0;   // from the edge where + turns -, to the edge where - turns +, going round the triangle
        for (int e = 0; e < 3; ++e) {
            const int a = t[static_cast<size_t>(e)], c = t[static_cast<size_t>((e + 1) % 3)];
            if (s[e] && !s[(e + 1) % 3]) from = crossing(a, c);
            if (!s[e] && s[(e + 1) % 3]) to = crossing(a, c);
        }
        if (next.count(from)) throw std::runtime_error("build_cut_geometry3: the body is not a closed, consistently oriented surface");
        next[from] = to;
    }
    // each loop from its smallest edge: the areas add up in an order (and round to bits) that no hash table chooses
    std::vector<unsigned long long> starts;
    starts.reserve(next.size());
    for (const auto& e : next) starts.push_back(e.first);
    std::sort(starts.begin(), starts.end());
    std::vector<std::vector<P2>> loops;
    for (const unsigned long long start : starts) {
        if (!next.count(start)) continue;   // (in a loop already)
        std::vector<P2> loop;
        unsigned long long k = start;
        do {
            const auto it = next.find(k);
            if (it == next.end()) throw std::runtime_error("build_cut_geometry3: a slice of the body does not close (the surface has a hole)");
            loop.push_back(pt[k]);
            k = it->second;
            next.erase(it);
        } while (k != start);
        loops.push_back(std::move(loop));
    }
    return loops;
}

// The part of minus the integral of clamp(v, v0, v1) - v0 du over u0 <= u <= u1 that the side a -> c of a slice contributes (its solid on the
// left): summed over the sides it is the solid area inside the box [u0, u1] x [v0, v1], as a vertical line meets the loops in pairs
double strip_area(const P2& a, const P2& c, double u0, double u1, double v0, double v1) {
    if (a[0] == c[0]) return 0.0;
    const double lo = std::max(std::min(a[0], c[0]), u0), hi = std::min(std::max(a[0], c[0]), u1);
    if (!(hi > lo)) return 0.0;
    const double k = (c[1] - a[1]) / (c[0] - a[0]);
    const auto v_at = [&](double u) { return a[1] + k * (u - a[0]); };
    const auto f = [&](double u) { return std::min(std::max(v_at(u), v0), v1) - v0; };
    double cuts[4] = {lo, 0.0, 0.0, hi};   // the pieces between the crossings of v = v0 and v = v1 (f linear on each)
    int nc = 1;
    if (k != 0.0)
        for (const double vl : {v0, v1}) {
            const double uc = a[0] + (vl - a[1]) / k;
            if (uc > lo && uc < hi) cuts[nc++] = uc;
        }
    cuts[nc++] = hi;
    // at most four values: an insertion sort (the order std::sort gives; the compiler cannot bound std::sort's range here)
    for (int a1 = 1; a1 < nc; ++a1)
        for (int b1 = a1; b1 > 0 && cuts[b1] < cuts[b1 - 1]; --b1) std::swap(cuts[b1], cuts[b1 - 1]);
    double in = 0.0;
    for (int q = 0; q + 1 < nc; ++q) in += 0.5 * (cuts[q + 1] - cuts[q]) * (f(cuts[q]) + f(cuts[q + 1]));
    return c[0] > a[0] ? -in : in;
}

}  // namespace

namespace {
// The unit sphere of sphere_tri_mesh for one radius and edge bound (only the subdivision count depends on them).
void unit_sphere(double r, double max_edge, std::vector<V3>& v, std::vector<std::array<int, 3>>& t) {
    const double g = (1.0 + std::sqrt(5.0)) / 2.0;
    v = {{-1, g, 0}, {1, g, 0}, {-1, -g, 0}, {1, -g, 0}, {0, -1, g}, {0, 1, g}, {0, -1, -g}, {0, 1, -g},
         {g, 0, -1}, {g, 0, 1}, {-g, 0, -1}, {-g, 0, 1}};
    t = {{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                                         {11, 10, 2}, {10, 7, 6}, {7, 1, 8},  {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
                                         {3, 8, 9},  {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},   {9, 8, 1}};
    const auto unit = [](V3 p) {
        const double l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        return V3{p[0] / l, p[1] / l, p[2] / l};
    };
    for (V3& p : v) p = unit(p);
    // halve the edges until they are at most max_edge on the sphere (the icosahedron's edge is 1.0515 r; projected ones grow a little)
    double edge = 1.0515 * r;
    while (edge * 1.05 > max_edge) {
        std::map<std::pair<int, int>, int> mid;
        const auto midpoint = [&](int a, int c) {
            const std::pair<int, int> k = {std::min(a, c), std::max(a, c)};
            const auto it = mid.find(k);
            if (it != mid.end()) return it->second;
            const V3 p = unit({0.5 * (v[static_cast<size_t>(a)][0] + v[static_cast<size_t>(c)][0]), 0.5 * (v[static_cast<size_t>(a)][1] + v[static_cast<size_t>(c)][1]),
                               0.5 * (v[static_cast<size_t>(a)][2] + v[static_cast<size_t>(c)][2])});
            v.push_back(p);
            mid[k] = static_cast<int>(v.size()) - 1;
            return static_cast<int>(v.size()) - 1;
        };
        std::vector<std::array<int, 3>> nt;
        nt.reserve(t.size() * 4);
        for (const auto& f : t) {
            const int a = midpoint(f[0], f[1]), b = midpoint(f[1], f[2]), c = midpoint(f[2], f[0]);
            nt.push_back({f[0], a, c});
            nt.push_back({f[1], b, a});
            nt.push_back({f[2], c, b});
            nt.push_back({a, b, c});
        }
        t = std::move(nt);
        edge *= 0.5;
    }
}
}   // namespace

TriMesh sphere_tri_mesh(double cx, double cy, double cz, double r, double max_edge) {
    // a moving sphere asks for the same unit sphere at every pose: the last one is kept (the vertices below are computed as before)
    static std::mutex lock;
    static double key_r = -1.0, key_e = -1.0;
    static std::vector<V3> v;
    static std::vector<std::array<int, 3>> t;
    std::lock_guard<std::mutex> hold(lock);
    if (!(r == key_r && max_edge == key_e)) {
        unit_sphere(r, max_edge, v, t);
        key_r = r;
        key_e = max_edge;
    }
    TriMesh m;
    m.v.reserve(v.size());
    for (const V3& p : v) m.v.push_back({cx + r * p[0], cy + r * p[1], cz + r * p[2]});
    m.t = t;
    return m;
}

double tri_mesh_volume(const TriMesh& b) {
    // the divergence theorem about the first vertex (one tetrahedron per triangle)
    const V3& o = b.v[0];
    double s = 0.0;
    for (const auto& t : b.t) {
        V3 a, c, d;
        for (int q = 0; q < 3; ++q) {
            a[static_cast<size_t>(q)] = b.v[static_cast<size_t>(t[0])][static_cast<size_t>(q)] - o[static_cast<size_t>(q)];
            c[static_cast<size_t>(q)] = b.v[static_cast<size_t>(t[1])][static_cast<size_t>(q)] - o[static_cast<size_t>(q)];
            d[static_cast<size_t>(q)] = b.v[static_cast<size_t>(t[2])][static_cast<size_t>(q)] - o[static_cast<size_t>(q)];
        }
        s += a[0] * (c[1] * d[2] - c[2] * d[1]) - a[1] * (c[0] * d[2] - c[2] * d[0]) + a[2] * (c[0] * d[1] - c[1] * d[0]);
    }
    return s / 6.0;
}

double tri_mesh_slice_area(const TriMesh& b, int d, double X) {
    std::vector<int> all(b.t.size());
    for (size_t k = 0; k < all.size(); ++k) all[k] = static_cast<int>(k);
    double area = 0.0;
    for (const auto& loop : slice(b, all, d, X)) {
        double a, mu, mv;
        poly_area2(loop, 0.0, 0.0, a, mu, mv);
        area += a;
    }
    return area;
}

CutGeometry3 build_cut_geometry3(const Mesh& m, const TriMesh& body, const std::array<int, 6>* window, const CutGather* gather, int part,
                                 int parts) {
    if (!m.is3d()) throw std::invalid_argument("build_cut_geometry3: 3-D meshes only");
    if (body.t.empty()) throw std::invalid_argument("build_cut_geometry3: an empty body");
    const int n3[3] = {m.nx, m.ny, m.nz};
    const double o3[3] = {m.x0, m.y0, m.z0}, h3[3] = {m.dx, m.dy, m.dz};
    const double V = m.cell_volume(), A3[3] = {m.dy * m.dz, m.dx * m.dz, m.dx * m.dy};
    // the cell index of a coordinate (the predicate: a point on a plane belongs to the cell above it), clipped to the mesh
    const auto index = [&](int d, double x) {
        int i = static_cast<int>(std::floor((x - o3[d]) / h3[d]));
        if (x >= o3[d] + (i + 1) * h3[d]) ++i;   // the quotient is rounded: the planes themselves decide, as in the clips below
        else if (x < o3[d] + i * h3[d]) --i;
        return std::min(std::max(i, 0), n3[d] - 1);
    };
    // the region: the cells round the body's bounding box (one more on each side)
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (const V3& p : body.v)
        for (int d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], p[static_cast<size_t>(d)]);
            hi[d] = std::max(hi[d], p[static_cast<size_t>(d)]);
        }
    // a body that reaches beyond a side of the mesh is cut there, as by any grid plane
    bool beyond[3][2];
    for (int d = 0; d < 3; ++d) {
        beyond[d][0] = lo[d] < o3[d];
        beyond[d][1] = hi[d] > o3[d] + n3[d] * h3[d];
    }
    int r0[3], r1[3];
    for (int d = 0; d < 3; ++d) {
        r0[d] = std::max(0, index(d, lo[d]) - 1);
        r1[d] = std::min(n3[d] - 1, index(d, hi[d]) + 1);
    }
    const int rn[3] = {r1[0] - r0[0] + 1, r1[1] - r0[1] + 1, r1[2] - r0[2] + 1};
    const auto rc = [&](int i, int j, int k) { return (static_cast<size_t>(k - r0[2]) * rn[1] + (j - r0[1])) * rn[0] + (i - r0[0]); };
    const size_t ncell = static_cast<size_t>(rn[0]) * rn[1] * rn[2];
    // the faces of the region (axis d, the face below cell (i, j, k) along d; index up to r1 + 1): the solid area and its first moments
    // (int over the solid part of the coordinates along u = d + 1, v = d + 2 from the face's centre)
    struct FaceSolid {
        double a = 0.0, mu = 0.0, mv = 0.0;
    };
    std::vector<FaceSolid> fs[3];
    int fn[3][3];
    for (int d = 0; d < 3; ++d) {
        for (int e = 0; e < 3; ++e) fn[d][e] = rn[e] + (e == d ? 1 : 0);
        fs[d].assign(static_cast<size_t>(fn[d][0]) * fn[d][1] * fn[d][2], {});
    }
    const auto fidx = [&](int d, int i, int j, int k) {
        return (static_cast<size_t>(k - r0[2]) * fn[d][1] + (j - r0[1])) * fn[d][0] + (i - r0[0]);
    };
    // the triangles straddling each grid plane of the region: planes X with a < X <= c (a vertex on X is on the + side: a triangle with all
    // vertices >= X does not cross it); X_p grows with p, so they are a run of planes, found from a guess and the predicate itself
    std::vector<std::vector<int>> at[3];
    for (int d = 0; d < 3; ++d) {
        at[d].resize(static_cast<size_t>(rn[d] + 1));
        const int pmin = r0[d], pmax = r1[d] + 1;
        const auto X = [&](int p) { return o3[d] + p * h3[d]; };
        const auto guess = [&](double x) {
            const double g = std::floor((x - o3[d]) / h3[d]);
            return g < pmin ? pmin : (g > pmax ? pmax : static_cast<int>(g));
        };
        const int ntri = static_cast<int>(body.t.size());
        std::vector<std::array<int, 2>> run(body.t.size());   // (the triangles' runs in parallel, the lists filled in triangle order)
#pragma omp parallel for schedule(static) if (ntri >= kOmpMinWork)
        for (int ti = 0; ti < ntri; ++ti) {
            double a = 1e300, c = -1e300;
            for (const int vi : body.t[static_cast<size_t>(ti)]) {
                a = std::min(a, body.v[static_cast<size_t>(vi)][static_cast<size_t>(d)]);
                c = std::max(c, body.v[static_cast<size_t>(vi)][static_cast<size_t>(d)]);
            }
            int p0 = guess(a);   // the first plane with X > a
            while (p0 > pmin && X(p0 - 1) > a) --p0;
            while (p0 <= pmax && !(X(p0) > a)) ++p0;
            int p1 = guess(c);   // the last plane with X <= c
            while (p1 < pmax && X(p1 + 1) <= c) ++p1;
            while (p1 >= pmin && !(X(p1) <= c)) --p1;
            run[static_cast<size_t>(ti)] = {p0, p1};
        }
        for (int ti = 0; ti < ntri; ++ti)
            for (int p = run[static_cast<size_t>(ti)][0]; p <= run[static_cast<size_t>(ti)][1]; ++p)
                at[d][static_cast<size_t>(p - pmin)].push_back(ti);
    }
    // the slices, one plane per task (a plane writes only its own faces); each loop is clipped to a column of faces once, then to the faces
    // of the column: the same polygons, in the same order per face, as clipping it to each face
    const int nplane = (rn[0] + 1) + (rn[1] + 1) + (rn[2] + 1);
    std::vector<std::exception_ptr> plane_error(static_cast<size_t>(nplane));
#pragma omp parallel for schedule(dynamic, 1)
    for (int task = 0; task < nplane; ++task) {
        try {
            int d = 0, pr = task;
            while (pr > rn[d]) pr -= rn[d++] + 1;
            const int p = r0[d] + pr, du = (d + 1) % 3, dv = (d + 2) % 3;
            const auto& tris = at[d][static_cast<size_t>(pr)];
            if (tris.empty()) continue;
            const double X = o3[d] + p * h3[d];
            std::vector<P2> half, strip, q;   // (buffers kept across the clips)
            for (const auto& loop : slice(body, tris, d, X)) {
                double ulo = 1e300, uhi = -1e300, vlo = 1e300, vhi = -1e300;
                for (const P2& q : loop) {
                    ulo = std::min(ulo, q[0]);
                    uhi = std::max(uhi, q[0]);
                    vlo = std::min(vlo, q[1]);
                    vhi = std::max(vhi, q[1]);
                }
                const int iu0 = std::max(r0[du], index(du, ulo)), iu1 = std::min(r1[du], index(du, uhi));
                const int iv0 = std::max(r0[dv], index(dv, vlo)), iv1 = std::min(r1[dv], index(dv, vhi));
                for (int iu = iu0; iu <= iu1; ++iu) {
                    const double u0 = o3[du] + iu * h3[du], u1 = o3[du] + (iu + 1) * h3[du];
                    clip2(loop, 0, u0, true, half);
                    clip2(half, 0, u1, false, strip);
                    if (strip.empty()) continue;
                    for (int iv = iv0; iv <= iv1; ++iv) {
                        const double v0 = o3[dv] + iv * h3[dv], v1 = o3[dv] + (iv + 1) * h3[dv];
                        clip2(strip, 1, v0, true, half);
                        clip2(half, 1, v1, false, q);
                        if (q.size() < 3) continue;
                        double a, mu, mv;
                        poly_area2(q, u0 + 0.5 * h3[du], v0 + 0.5 * h3[dv], a, mu, mv);
                        int c3[3];
                        c3[d] = p;
                        c3[du] = iu;
                        c3[dv] = iv;
                        FaceSolid& f = fs[d][fidx(d, c3[0], c3[1], c3[2])];
                        f.a += a;
                        f.mu += mu;
                        f.mv += mv;
                    }
                }
            }
        } catch (...) {
            plane_error[static_cast<size_t>(task)] = std::current_exception();
        }
    }
    for (const auto& e : plane_error)   // the error the serial order meets first
        if (e) std::rethrow_exception(e);
    // the pieces of the triangles in each cell box: the divergence-theorem sums of the solid (coordinates from the box centre), the wall
    struct CellSum {
        double vol3 = 0.0;          // 3 x solid volume, from the pieces
        double m1[3] = {0.0, 0.0, 0.0};   // 2 x first moments, from the pieces
        double m2d[3] = {0.0, 0.0, 0.0};  // 3 x diagonal second moments, from the pieces
        double m2o[3] = {0.0, 0.0, 0.0};  // 2 x off-diagonal second moments (xy, xz, yz), from the pieces (n_a int X_a^2 X_b)
        double wa = 0.0, wm[3] = {0.0, 0.0, 0.0};   // wall area and its first moment (absolute coordinates)
        bool pieces = false;
    };
    // The triangles listed per cell of their bounding boxes (ascending, as the sums below add them), then one cell per task: each cell adds
    // its pieces in triangle order whatever the thread count.
    std::vector<V3> unit_normal(body.t.size());
    std::vector<std::array<int, 6>> tbox(body.t.size());   // i0, j0, k0, i1, j1, k1; i0 > i1 for a triangle of no area
    std::vector<int> start(ncell + 1, 0);
    const int ntri = static_cast<int>(body.t.size());
#pragma omp parallel for schedule(static) if (ntri >= kOmpMinWork)
    for (int tq = 0; tq < ntri; ++tq) {
        const size_t ti = static_cast<size_t>(tq);
        const auto& t = body.t[ti];
        const V3 &a = body.v[static_cast<size_t>(t[0])], &b = body.v[static_cast<size_t>(t[1])], &c = body.v[static_cast<size_t>(t[2])];
        const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        double nv[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double nl = std::sqrt(nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);
        std::array<int, 6>& bx = tbox[ti];
        if (!(nl > 0.0)) {
            bx = {1, 0, 0, 0, 0, 0};
            continue;
        }
        for (double& q : nv) q /= nl;
        unit_normal[ti] = {nv[0], nv[1], nv[2]};
        for (int d = 0; d < 3; ++d) {
            bx[static_cast<size_t>(d)] = index(d, std::min({a[static_cast<size_t>(d)], b[static_cast<size_t>(d)], c[static_cast<size_t>(d)]}));
            bx[static_cast<size_t>(d + 3)] = index(d, std::max({a[static_cast<size_t>(d)], b[static_cast<size_t>(d)], c[static_cast<size_t>(d)]}));
        }
    }
    // consecutive chunks of triangles: each counts its triangles per cell, then fills its part of each cell's list (chunk after chunk:
    // ascending, as one pass in triangle order)
    int nchunk = 1;
#ifdef _OPENMP
    if (ntri >= kOmpMinWork) nchunk = std::max(1, std::min(omp_get_max_threads(), ntri / 1024));
#endif
    std::vector<std::vector<int>> cnt(static_cast<size_t>(nchunk), std::vector<int>(ncell, 0));
    const auto chunk_of = [&](int ch, int& t0, int& t1) {
        t0 = static_cast<int>(static_cast<long long>(ntri) * ch / nchunk);
        t1 = static_cast<int>(static_cast<long long>(ntri) * (ch + 1) / nchunk);
    };
#pragma omp parallel for schedule(static, 1) if (nchunk > 1)
    for (int ch = 0; ch < nchunk; ++ch) {
        int t0, t1;
        chunk_of(ch, t0, t1);
        std::vector<int>& cc = cnt[static_cast<size_t>(ch)];
        for (int ti = t0; ti < t1; ++ti) {
            const std::array<int, 6>& bx = tbox[static_cast<size_t>(ti)];
            for (int k = bx[2]; k <= bx[5]; ++k)
                for (int j = bx[1]; j <= bx[4]; ++j)
                    for (int i = bx[0]; i <= bx[3]; ++i) ++cc[rc(i, j, k)];
        }
    }
    for (size_t q = 0; q < ncell; ++q) {   // the lists' starts; cnt becomes each chunk's first position in each list
        int at_q = start[q];
        for (int ch = 0; ch < nchunk; ++ch) {
            const int c = cnt[static_cast<size_t>(ch)][q];
            cnt[static_cast<size_t>(ch)][q] = at_q;
            at_q += c;
        }
        start[q + 1] = at_q;
    }
    std::vector<int> cell_tris(static_cast<size_t>(start[ncell]));
#pragma omp parallel for schedule(static, 1) if (nchunk > 1)
    for (int ch = 0; ch < nchunk; ++ch) {
        int t0, t1;
        chunk_of(ch, t0, t1);
        std::vector<int>& fill = cnt[static_cast<size_t>(ch)];
        for (int ti = t0; ti < t1; ++ti) {
            const std::array<int, 6>& bx = tbox[static_cast<size_t>(ti)];
            for (int k = bx[2]; k <= bx[5]; ++k)
                for (int j = bx[1]; j <= bx[4]; ++j)
                    for (int i = bx[0]; i <= bx[3]; ++i) cell_tris[static_cast<size_t>(fill[rc(i, j, k)]++)] = ti;
        }
    }
    std::vector<CellSum> cs(ncell);
    // the cells this rank sums: every cell, or (several ranks) every parts-th cell holding triangles
    const bool shared = gather && *gather && parts > 1;
    std::vector<int> mine_cells;
    if (shared) {
        int busy = 0;
        for (size_t q = 0; q < ncell; ++q)
            if (start[q + 1] > start[q] && busy++ % parts == part) mine_cells.push_back(static_cast<int>(q));
    }
    const int ntask = shared ? static_cast<int>(mine_cells.size()) : static_cast<int>(ncell);
#pragma omp parallel for schedule(dynamic, 16)
    for (int task = 0; task < ntask; ++task) {
        const int qc = shared ? mine_cells[static_cast<size_t>(task)] : task;
        const size_t q = static_cast<size_t>(qc);
        const int ijk[3] = {r0[0] + qc % rn[0], r0[1] + (qc / rn[0]) % rn[1], r0[2] + qc / (rn[0] * rn[1])};
        CellSum& s = cs[q];
        Poly3 buf[2];
        for (int e = start[q]; e < start[q + 1]; ++e) {
            const size_t ti = static_cast<size_t>(cell_tris[static_cast<size_t>(e)]);
            const auto& t = body.t[ti];
            Poly3* poly = &buf[0];
            Poly3* spare = &buf[1];
            poly->n = 3;
            for (size_t v = 0; v < 3; ++v) poly->p[v] = body.v[static_cast<size_t>(t[v])];
            V3 xc;
            for (int d = 0; d < 3 && poly->n >= 3; ++d) {
                // (both planes as the neighbour across them computes them: a side of the body on a grid plane belongs to one cell)
                const double X0 = o3[d] + ijk[d] * h3[d], X1 = o3[d] + (ijk[d] + 1) * h3[d];
                xc[static_cast<size_t>(d)] = X0 + 0.5 * h3[d];
                if (ijk[d] > 0 || beyond[d][0]) {
                    clip3(*poly, d, X0, true, *spare);
                    std::swap(poly, spare);
                }
                if (ijk[d] < n3[d] - 1 || beyond[d][1]) {
                    clip3(*poly, d, X1, false, *spare);
                    std::swap(poly, spare);
                }
            }
            if (poly->n < 3) continue;
            PolyInt pi;
            integrate(*poly, xc, pi);
            if (!(pi.area > 0.0)) continue;
            const V3& nv = unit_normal[ti];
            s.pieces = true;
            s.vol3 += nv[0] * pi.m1[0] + nv[1] * pi.m1[1] + nv[2] * pi.m1[2];
            for (int a = 0; a < 3; ++a) {
                s.m1[a] += nv[static_cast<size_t>(a)] * pi.m2[a];
                s.m2d[a] += nv[static_cast<size_t>(a)] * pi.m3[a];
            }
            s.m2o[0] += nv[0] * pi.m3o[0];   // xy: n_x int X^2 Y
            s.m2o[1] += nv[0] * pi.m3o[1];   // xz: n_x int X^2 Z
            s.m2o[2] += nv[1] * pi.m3o[2];   // yz: n_y int Y^2 Z
            s.wa += pi.area;
            for (int a = 0; a < 3; ++a) s.wm[a] += pi.m1[a] + pi.area * xc[static_cast<size_t>(a)];
        }
    }
    if (shared) {   // every rank's sums: (cell, the 14 sums) of the cells with pieces
        std::vector<double> mine, all;
        for (const int qc : mine_cells) {
            const CellSum& s = cs[static_cast<size_t>(qc)];
            if (!s.pieces) continue;
            mine.push_back(static_cast<double>(qc));
            mine.push_back(s.vol3);
            mine.insert(mine.end(), {s.m1[0], s.m1[1], s.m1[2], s.m2d[0], s.m2d[1], s.m2d[2], s.m2o[0], s.m2o[1], s.m2o[2], s.wa, s.wm[0],
                                     s.wm[1], s.wm[2]});
        }
        (*gather)(mine, all);
        for (size_t k = 0; k + 15 <= all.size(); k += 15) {
            CellSum& s = cs[static_cast<size_t>(all[k])];
            const double* v = &all[k + 1];
            s.pieces = true;
            s.vol3 = v[0];
            for (int a = 0; a < 3; ++a) {
                s.m1[a] = v[1 + a];
                s.m2d[a] = v[4 + a];
                s.m2o[a] = v[7 + a];
                s.wm[a] = v[11 + a];
            }
            s.wa = v[10];
        }
    }
    // per cell: the fluid fraction, centroid and second moments (the box minus the solid)
    std::vector<double> alpha(ncell, 1.0);
    std::vector<V3> cen(ncell);
    std::vector<std::array<double, 6>> mom(ncell);
    for (int k = r0[2]; k <= r1[2]; ++k)
        for (int j = r0[1]; j <= r1[1]; ++j)
            for (int i = r0[0]; i <= r1[0]; ++i) {
                const CellSum& s = cs[rc(i, j, k)];
                const int ijk[3] = {i, j, k};
                double vol3 = s.vol3, m1[3], m2d[3], m2o[3];
                for (int q = 0; q < 3; ++q) {
                    m1[q] = s.m1[q];
                    m2d[q] = s.m2d[q];
                    m2o[q] = s.m2o[q];
                }
                for (int d = 0; d < 3; ++d) {
                    int lo3[3] = {i, j, k}, hi3[3] = {i, j, k};
                    hi3[d] += 1;
                    const FaceSolid& fl = fs[d][fidx(d, lo3[0], lo3[1], lo3[2])];
                    const FaceSolid& fh = fs[d][fidx(d, hi3[0], hi3[1], hi3[2])];
                    const double hh = 0.5 * h3[d];
                    vol3 += hh * (fl.a + fh.a);
                    m1[d] += hh * hh * (fh.a - fl.a);
                    m2d[d] += hh * hh * hh * (fh.a + fl.a);
                    // off-diagonal: (h_d / 2)^2 (Q_b(+) - Q_b(-)) for the pairs (d, b), b > d: xy (b = y, its u for d = x), xz, yz
                    const double qu = fh.mu - fl.mu, qv = fh.mv - fl.mv;   // the face's u = d + 1, v = d + 2
                    if (d == 0) {
                        m2o[0] += hh * hh * qu;   // xy: u = y
                        m2o[1] += hh * hh * qv;   // xz: v = z
                    } else if (d == 1) {
                        m2o[2] += hh * hh * qu;   // yz: u = z
                    }
                    (void)ijk;
                }
                double vs = vol3 / 3.0;
                vs = std::min(std::max(vs, 0.0), V);
                const double vf = V - vs;
                alpha[rc(i, j, k)] = vf / V;
                const V3 xc = {m.xc(i), m.yc(j), m.zc(k)};
                if (!(vf > 0.0)) {
                    cen[rc(i, j, k)] = xc;
                    continue;
                }
                // solid moments: M = m1 / 2; S_aa = m2d / 3; S_ab = m2o / 2; the fluid's: the box's minus those, about the fluid centroid
                double c3[3], S[6];
                for (int q = 0; q < 3; ++q) c3[q] = -0.5 * m1[q] / vf;
                const double box[3] = {V * h3[0] * h3[0] / 12.0, V * h3[1] * h3[1] / 12.0, V * h3[2] * h3[2] / 12.0};
                S[0] = box[0] - m2d[0] / 3.0;
                S[3] = box[1] - m2d[1] / 3.0;
                S[5] = box[2] - m2d[2] / 3.0;
                S[1] = -0.5 * m2o[0];
                S[2] = -0.5 * m2o[1];
                S[4] = -0.5 * m2o[2];
                cen[rc(i, j, k)] = {xc[0] + c3[0], xc[1] + c3[1], xc[2] + c3[2]};
                mom[rc(i, j, k)] = {S[0] / vf - c3[0] * c3[0], S[1] / vf - c3[0] * c3[1], S[2] / vf - c3[0] * c3[2],
                                    S[3] / vf - c3[1] * c3[1], S[4] / vf - c3[1] * c3[2], S[5] / vf - c3[2] * c3[2]};
            }
    // crossed cells with (almost) no fluid are solid: their wetted faces become the wall of the fluid cells beyond (as in 2-D)
    const double min_fraction = cut_min_fraction(m);
    for (size_t q = 0; q < ncell; ++q)
        if (alpha[q] < min_fraction) alpha[q] = 0.0;
    const auto in_region = [&](int i, int j, int k) { return i >= r0[0] && i <= r1[0] && j >= r0[1] && j <= r1[1] && k >= r0[2] && k <= r1[2]; };
    const auto alpha_at = [&](int i, int j, int k) {
        if (i < 0 || i >= m.nx || j < 0 || j >= m.ny || k < 0 || k >= m.nz) return -1.0;   // outside the mesh
        return in_region(i, j, k) ? alpha[rc(i, j, k)] : 1.0;
    };
    // the cells are numbered in the window (the whole mesh without one): every cell the geometry keeps must lie in it
    const std::array<int, 6> win = window ? *window : std::array<int, 6>{0, 0, 0, m.nx, m.ny, m.nz};
    Mesh wm = m;   // the window as a mesh: its cell counts (positions stay the whole mesh's)
    wm.nx = win[3];
    wm.ny = win[4];
    wm.nz = win[5];
    const auto wcell = [&](int i, int j, int k) {
        if (i < win[0] || i >= win[0] + win[3] || j < win[1] || j >= win[1] + win[4] || k < win[2] || k >= win[2] + win[5])
            throw std::invalid_argument("build_cut_geometry3: the window does not hold the body's cells");
        return wm.cell(i - win[0], j - win[1], k - win[2]);
    };
    CutGeometry3 g;
    g.i0 = win[0];
    g.j0 = win[1];
    g.k0 = win[2];
    g.solid.assign(static_cast<size_t>(wm.num_cells()), 0);
    for (int k = r0[2]; k <= r1[2]; ++k)
        for (int j = r0[1]; j <= r1[1]; ++j)
            for (int i = r0[0]; i <= r1[0]; ++i)
                if (alpha[rc(i, j, k)] == 0.0) g.solid[static_cast<size_t>(wcell(i, j, k))] = 1;
    // the cut cells: fluid with a face that is not wholly open, or a piece of the wall. The clipped loops of a hollow slice cancel to a few
    // roundings only on the faces of the air in the hollow: without a piece of the wall a cell needs a face closed by more than that
    for (int k = r0[2]; k <= r1[2]; ++k)
        for (int j = r0[1]; j <= r1[1]; ++j)
            for (int i = r0[0]; i <= r1[0]; ++i) {
                const size_t q = rc(i, j, k);
                if (!(alpha[q] > 0.0)) continue;
                std::array<double, 6> beta{};
                std::array<double, 12> fmid{};
                double wa = cs[q].wa, wm[3] = {cs[q].wm[0], cs[q].wm[1], cs[q].wm[2]};
                bool partial = false;
                const double open = cs[q].pieces ? 1.0 : 1.0 - min_fraction;
                for (int sd = 0; sd < 6; ++sd) {
                    const int d = sd / 2, up = sd % 2, du = (d + 1) % 3, dv = (d + 2) % 3;
                    int f3[3] = {i, j, k}, n3c[3] = {i, j, k};
                    if (up) f3[d] += 1;
                    n3c[d] += up ? 1 : -1;
                    const FaceSolid& f = fs[d][fidx(d, f3[0], f3[1], f3[2])];
                    const double A = A3[d];
                    double b = std::min(std::max(1.0 - f.a / A, 0.0), 1.0);
                    // the wetted part's centroid, from the face centre, in the face's (u, v)
                    double cu = 0.0, cv = 0.0;
                    if (b > 0.0 && f.a > 0.0) {
                        cu = -f.mu / (A - f.a);
                        cv = -f.mv / (A - f.a);
                    }
                    const double na = alpha_at(n3c[0], n3c[1], n3c[2]);
                    if (na == 0.0 && b > 0.0) {   // a face of a solid cell is closed: its wetted part is this cell's wall
                        V3 pnt;
                        pnt[static_cast<size_t>(d)] = o3[d] + f3[d] * h3[d];
                        pnt[static_cast<size_t>(du)] = o3[du] + (f3[du] + 0.5) * h3[du] + cu;
                        pnt[static_cast<size_t>(dv)] = o3[dv] + (f3[dv] + 0.5) * h3[dv] + cv;
                        const double w = b * A;
                        wa += w;
                        for (int a = 0; a < 3; ++a) wm[a] += w * pnt[static_cast<size_t>(a)];
                        b = 0.0;
                    }
                    beta[static_cast<size_t>(sd)] = b;
                    if (b < open) partial = true;
                    // fractions along the face's two other axes in ascending order
                    const double fu = 0.5 + cu / h3[du], fv = 0.5 + cv / h3[dv];
                    fmid[static_cast<size_t>(2 * sd)] = du < dv ? fu : fv;
                    fmid[static_cast<size_t>(2 * sd + 1)] = du < dv ? fv : fu;
                }
                if (!partial && !(cs[q].pieces && wa > 0.0)) continue;
                const int c = wcell(i, j, k);
                g.cut.push_back(c);
                g.alpha.push_back(alpha[q]);
                g.beta.push_back(beta);
                g.face_mid.push_back(fmid);
                g.centroid.push_back(cen[q]);
                g.moment.push_back(mom[q]);
                g.wall_area.push_back(wa);
                g.wall_mid.push_back(wa > 0.0 ? V3{wm[0] / wa, wm[1] / wa, wm[2] / wa} : cen[q]);
                // the wall vector closes the cell: minus the sum of its faces' wetted areas times their outward normals
                g.wall_vec.push_back({-(beta[1] * A3[0] - beta[0] * A3[0]), -(beta[3] * A3[1] - beta[2] * A3[1]), -(beta[5] * A3[2] - beta[4] * A3[2])});
                g.root.push_back(c);
            }
    // small cells: the neighbour across the most wetted face that is not small, else the nearest one through wetted faces (as in 2-D)
    const auto small = [&](int c) {
        const double a = g.alpha_of(c);
        return a > 0.0 && a < kCutMergeFraction;
    };
    const auto wetted = [&](int c, std::vector<std::pair<int, double>>& nb) {
        nb.clear();
        const int i = c % wm.nx + win[0], j = (c / wm.nx) % wm.ny + win[1], k = c / (wm.nx * wm.ny) + win[2];
        for (int sd = 0; sd < 6; ++sd) {
            int n3c[3] = {i, j, k};
            n3c[sd / 2] += sd % 2 ? 1 : -1;
            if (n3c[sd / 2] < 0 || n3c[sd / 2] >= n3[sd / 2]) continue;
            const int nc = wcell(n3c[0], n3c[1], n3c[2]);
            const double b = g.face_beta(wm, c, sd);
            if (b > 0.0 && g.alpha_of(nc) > 0.0) nb.push_back({nc, b * A3[sd / 2]});
        }
    };
    std::vector<std::pair<int, double>> nb;
    for (size_t kc = 0; kc < g.cut.size(); ++kc) {
        const int c = g.cut[kc];
        if (!small(c)) continue;
        wetted(c, nb);
        int best = -1;
        double bw = -1.0;
        for (const auto& [n, w] : nb)
            if (!small(n) && w > bw) {
                best = n;
                bw = w;
            }
        if (best < 0) {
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
            throw std::runtime_error("build_cut_geometry3: a small cut cell (cell " + std::to_string(c) + ") is cut off from every cell that is not small");
        g.root[kc] = best;
    }
    return g;
}

std::vector<double> swept_apertures3(const Mesh& m, const TriMesh& body, const std::array<double, 3>& t, const std::vector<SweptFace>& faces,
                                     int i0, int j0, int k0, int part, int parts) {
    const double o3[3] = {m.x0, m.y0, m.z0}, h3[3] = {m.dx, m.dy, m.dz};
    const int off[3] = {i0, j0, k0};
    // the faces by plane (axis, plane index of the whole mesh), ascending
    std::map<std::pair<int, int>, std::vector<size_t>> by_plane;
    for (size_t fi = 0; fi < faces.size(); ++fi) {
        const SweptFace& f = faces[fi];
        const int idx[3] = {f.i, f.j, f.k};
        by_plane[{f.axis, off[f.axis] + idx[f.axis]}].push_back(fi);
    }
    std::vector<std::pair<std::pair<int, int>, const std::vector<size_t>*>> planes, all_planes;
    for (const auto& e : by_plane) all_planes.push_back({e.first, &e.second});
    for (size_t p = 0; p < all_planes.size(); ++p)
        if (static_cast<int>(p % static_cast<size_t>(parts)) == part) planes.push_back(all_planes[p]);
    std::vector<double> inner(faces.size(), 0.0);
    std::vector<std::exception_ptr> plane_error(planes.size());
    const int np = static_cast<int>(planes.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int task = 0; task < np; ++task) {
        try {
            const int d = planes[static_cast<size_t>(task)].first.first, p = planes[static_cast<size_t>(task)].first.second;
            const int du = (d + 1) % 3, dv = (d + 2) % 3;
            const std::vector<size_t>& list = *planes[static_cast<size_t>(task)].second;
            const double X = o3[d] + p * h3[d], A = h3[du] * h3[dv];
            // the triangles the plane can meet during the step (the body at s is the body at 0 shifted by s t: its slice by X is the slice
            // of the body at 0 by X - s t_d, shifted by s (t_du, t_dv))
            const double xlo = std::min(X, X - t[static_cast<size_t>(d)]), xhi = std::max(X, X - t[static_cast<size_t>(d)]);
            std::vector<int> near;
            for (size_t ti = 0; ti < body.t.size(); ++ti) {
                double a = 1e300, c = -1e300;
                for (const int vi : body.t[ti]) {
                    a = std::min(a, body.v[static_cast<size_t>(vi)][static_cast<size_t>(d)]);
                    c = std::max(c, body.v[static_cast<size_t>(vi)][static_cast<size_t>(d)]);
                }
                if (c >= xlo && a <= xhi) near.push_back(static_cast<int>(ti));
            }
            const double td = t[static_cast<size_t>(d)], tu = t[static_cast<size_t>(du)], tv = t[static_cast<size_t>(dv)];
            // the open fraction of a face at s from the body's slice at s, segment by segment: with the solid on the left of the slice's
            // loops, the solid area inside the face is -sum over the segments of the integral of clamp(v, v0, v1) - v0 du over the face's
            // column u0 <= u <= u1 (a vertical line through the column meets the loops in pairs), so only the triangles that reach the
            // column take part
            const auto open_at = [&](double s, const std::vector<int>& col, double u0, double v0) {
                const double Xs = X - s * td, u1 = u0 + h3[du], v1 = v0 + h3[dv];
                double a = 0.0;
                for (const int ti : col) {
                    const auto& tri = body.t[static_cast<size_t>(ti)];
                    bool up[3];
                    for (int e = 0; e < 3; ++e) up[e] = body.v[static_cast<size_t>(tri[static_cast<size_t>(e)])][static_cast<size_t>(d)] >= Xs;
                    if (up[0] == up[1] && up[1] == up[2]) continue;
                    P2 from{}, to{};   // as slice(): from the edge where + turns -, to the edge where - turns +, round the triangle
                    for (int e = 0; e < 3; ++e) {
                        if (up[e] == up[(e + 1) % 3]) continue;
                        const int ia = tri[static_cast<size_t>(e)], ic = tri[static_cast<size_t>((e + 1) % 3)];
                        const V3& p0 = body.v[static_cast<size_t>(std::min(ia, ic))];
                        const V3& p1 = body.v[static_cast<size_t>(std::max(ia, ic))];
                        const double w = (Xs - p0[static_cast<size_t>(d)]) / (p1[static_cast<size_t>(d)] - p0[static_cast<size_t>(d)]);
                        const P2 pt = {p0[static_cast<size_t>(du)] + w * (p1[static_cast<size_t>(du)] - p0[static_cast<size_t>(du)]) + s * tu,
                                       p0[static_cast<size_t>(dv)] + w * (p1[static_cast<size_t>(dv)] - p0[static_cast<size_t>(dv)]) + s * tv};
                        (up[e] ? from : to) = pt;
                    }
                    a += strip_area(from, to, u0, u1, v0, v1);
                }
                return std::min(std::max(1.0 - a / A, 0.0), 1.0);
            };
            // the triangles of each column of faces: those whose u extent over the step reaches it
            const double mg = 1e-6 * std::max(h3[du], h3[dv]);   // generous: an extra event costs time only, a missed one exactness
            std::map<int, std::vector<int>> columns;
            std::vector<int> local;
            std::vector<double> ev;
            for (const size_t fi : list) {
                const SweptFace& f = faces[fi];
                const int idx[3] = {off[0] + f.i, off[1] + f.j, off[2] + f.k};
                const double u0 = o3[du] + idx[du] * h3[du], v0 = o3[dv] + idx[dv] * h3[dv], u1 = u0 + h3[du], v1 = v0 + h3[dv];
                auto colit = columns.find(idx[du]);
                if (colit == columns.end()) {
                    std::vector<int> col;
                    for (const int ti : near) {
                        double lo = 1e300, hi = -1e300;
                        for (const int vi : body.t[static_cast<size_t>(ti)]) {
                            lo = std::min(lo, body.v[static_cast<size_t>(vi)][static_cast<size_t>(du)]);
                            hi = std::max(hi, body.v[static_cast<size_t>(vi)][static_cast<size_t>(du)]);
                        }
                        if (hi + std::max(tu, 0.0) >= u0 - mg && lo + std::min(tu, 0.0) <= u1 + mg) col.push_back(ti);
                    }
                    colit = columns.emplace(idx[du], std::move(col)).first;
                }
                const std::vector<int>& col = colit->second;
                local.clear();   // the column's triangles that reach the face (its events)
                for (const int ti : col) {
                    double lo = 1e300, hi = -1e300;
                    for (const int vi : body.t[static_cast<size_t>(ti)]) {
                        lo = std::min(lo, body.v[static_cast<size_t>(vi)][static_cast<size_t>(dv)]);
                        hi = std::max(hi, body.v[static_cast<size_t>(vi)][static_cast<size_t>(dv)]);
                    }
                    if (hi + std::max(tv, 0.0) >= v0 - mg && lo + std::min(tv, 0.0) <= v1 + mg) local.push_back(ti);
                }
                const auto inside = [&](double u, double v) { return u >= u0 - mg && u <= u1 + mg && v >= v0 - mg && v <= v1 + mg; };
                const auto keep = [&](double sv) {
                    if (sv > 0.0 && sv < 1.0) ev.push_back(sv);
                };
                // the events of the translation, between which the clipped slice's corners move linearly (its area is quadratic in s)
                ev.clear();
                for (const int ti : local) {
                    const auto& tri = body.t[static_cast<size_t>(ti)];
                    for (int e = 0; e < 3; ++e) {
                        const V3& P = body.v[static_cast<size_t>(tri[static_cast<size_t>(e)])];
                        const V3& Q = body.v[static_cast<size_t>(tri[static_cast<size_t>((e + 1) % 3)])];
                        // a vertex crosses the moving plane (the slice changes its corners), also outside the face: an edge or a side of the
                        // body parallel to the plane crosses it at once, over its whole length
                        if (td != 0.0) keep((X - P[static_cast<size_t>(d)]) / td);
                        // a corner of the slice (the crossing of edge PQ) crosses a line of the face's sides
                        const double ed = Q[static_cast<size_t>(d)] - P[static_cast<size_t>(d)];
                        if (ed == 0.0) continue;
                        const double l0 = (X - P[static_cast<size_t>(d)]) / ed, l1 = -td / ed;   // lambda(s) = l0 + l1 s
                        const double cu0 = P[static_cast<size_t>(du)] + l0 * (Q[static_cast<size_t>(du)] - P[static_cast<size_t>(du)]);
                        const double cu1 = l1 * (Q[static_cast<size_t>(du)] - P[static_cast<size_t>(du)]) + tu;
                        const double cv0 = P[static_cast<size_t>(dv)] + l0 * (Q[static_cast<size_t>(dv)] - P[static_cast<size_t>(dv)]);
                        const double cv1 = l1 * (Q[static_cast<size_t>(dv)] - P[static_cast<size_t>(dv)]) + tv;
                        const auto cross = [&](double c0, double c1, double line) {
                            if (c1 == 0.0) return;
                            const double sv = (line - c0) / c1, lam = l0 + l1 * sv;
                            if (lam >= -1e-9 && lam <= 1.0 + 1e-9 && inside(cu0 + cu1 * sv, cv0 + cv1 * sv)) keep(sv);
                        };
                        cross(cu0, cu1, u0);
                        cross(cu0, cu1, u1);
                        cross(cv0, cv1, v0);
                        cross(cv0, cv1, v1);
                    }
                    // a side of the slice (the triangle's plane) passes a corner of the face
                    const V3& A0 = body.v[static_cast<size_t>(tri[0])];
                    const V3& B0 = body.v[static_cast<size_t>(tri[1])];
                    const V3& C0 = body.v[static_cast<size_t>(tri[2])];
                    const double e1[3] = {B0[0] - A0[0], B0[1] - A0[1], B0[2] - A0[2]}, e2[3] = {C0[0] - A0[0], C0[1] - A0[1], C0[2] - A0[2]};
                    const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
                    const double den = n[d] * td + n[du] * tu + n[dv] * tv;
                    if (den == 0.0) continue;
                    const double cn = n[0] * A0[0] + n[1] * A0[1] + n[2] * A0[2];
                    double lo[3], hi[3];
                    for (int a3 = 0; a3 < 3; ++a3) {
                        lo[a3] = std::min({A0[static_cast<size_t>(a3)], B0[static_cast<size_t>(a3)], C0[static_cast<size_t>(a3)]}) - mg;
                        hi[a3] = std::max({A0[static_cast<size_t>(a3)], B0[static_cast<size_t>(a3)], C0[static_cast<size_t>(a3)]}) + mg;
                    }
                    for (const double cu : {u0, u1})
                        for (const double cv : {v0, v1}) {
                            const double sv = (n[d] * X + n[du] * cu + n[dv] * cv - cn) / den;
                            const double pu = cu - sv * tu, pv = cv - sv * tv;   // the corner in the body's frame at s
                            if (pu >= lo[du] && pu <= hi[du] && pv >= lo[dv] && pv <= hi[dv]) keep(sv);
                        }
                }
                std::sort(ev.begin(), ev.end());
                ev.erase(std::unique(ev.begin(), ev.end()), ev.end());
                // two Gauss points on each interval (exact for the quadratic pieces, and never at an event, where the open fraction jumps when
                // a side of the body parallel to the plane crosses it); the fractions are the body's own, also where a crossed cell below
                // kCutMinFraction was made solid and its faces closed
                const double gauss = 0.5 / std::sqrt(3.0);
                double s0 = 0.0, sum = 0.0;
                ev.push_back(1.0);
                for (const double sv : ev) {
                    const double mid = 0.5 * (s0 + sv), off2 = gauss * (sv - s0);
                    sum += 0.5 * (sv - s0) * (open_at(mid - off2, col, u0, v0) + open_at(mid + off2, col, u0, v0));
                    s0 = sv;
                }
                inner[fi] = sum;
            }
        } catch (...) {
            plane_error[static_cast<size_t>(task)] = std::current_exception();
        }
    }
    for (const auto& e : plane_error)
        if (e) std::rethrow_exception(e);
    std::vector<double> out(faces.size(), std::numeric_limits<double>::quiet_NaN());
    for (const auto& pl : planes)
        for (const size_t fi : *pl.second) out[fi] = inner[fi];
    return out;
}

double swept_face_velocity(const Mesh& m, const CutGeometry3& a, const CutGeometry3& b, int lo, int d, const double* ub, const double* om,
                           const double* pivot) {
    if (om[0] == 0.0 && om[1] == 0.0 && om[2] == 0.0) return ub[d];
    const int stride[3] = {1, m.nx, m.nx * m.ny}, idx[3] = {a.i0 + lo % m.nx, a.j0 + (lo / m.nx) % m.ny, a.k0 + lo / (m.nx * m.ny)};
    const double o[3] = {m.x0, m.y0, m.z0}, h[3] = {m.dx, m.dy, m.dz};
    const int e[2] = {d == 0 ? 1 : 0, d == 2 ? 1 : 2};   // the face's two axes, ascending
    double mid[2] = {0.0, 0.0};                          // the centroid in cells; a closed face has none: the other geometry's counts alone
    int open = 0;
    for (const CutGeometry3* g : {&a, &b}) {
        if (!(g->face_beta(m, lo, 2 * d + 1) > 0.0)) continue;
        const int kl = g->cut_index(lo), kh = kl < 0 ? g->cut_index(lo + stride[d]) : -1;
        ++open;
        for (size_t t = 0; t < 2; ++t) {
            const double f = kl >= 0 ? g->face_mid[static_cast<size_t>(kl)][static_cast<size_t>(2 * (2 * d + 1)) + t]
                             : kh >= 0 ? g->face_mid[static_cast<size_t>(kh)][static_cast<size_t>(2 * (2 * d)) + t] : 0.5;
            mid[t] += std::min(std::max(f, 0.0), 1.0);   // (a face closed to rounding: its centroid is rounding too)
        }
    }
    double r[3] = {0.0, 0.0, 0.0};   // the point from the pivot (its component along d is not read)
    for (int t = 0; t < 2; ++t) r[e[t]] = o[e[t]] + (idx[e[t]] + (open > 0 ? mid[t] / open : 0.5)) * h[e[t]] - pivot[e[t]];
    return ub[d] + (d == 0 ? om[1] * r[2] - om[2] * r[1] : d == 1 ? om[2] * r[0] - om[0] * r[2] : om[0] * r[1] - om[1] * r[0]);
}

std::vector<double> swept_apertures3(const Mesh& m, const std::function<TriMesh(double)>& body_at, const std::vector<SweptFace>& faces, int i0, int j0,
                                     int k0, int part, int parts) {
    const double o3[3] = {m.x0, m.y0, m.z0}, h3[3] = {m.dx, m.dy, m.dz};
    const int off[3] = {i0, j0, k0};
    // this part's planes, ascending (axis, plane index of the whole mesh), each with its faces by column (the index along u = axis + 1)
    std::map<std::pair<int, int>, std::map<int, std::vector<size_t>>> by_plane;
    for (size_t fi = 0; fi < faces.size(); ++fi) {
        const int idx[3] = {off[0] + faces[fi].i, off[1] + faces[fi].j, off[2] + faces[fi].k}, d = faces[fi].axis;
        by_plane[{d, idx[d]}][idx[(d + 1) % 3]].push_back(fi);
    }
    struct Plane {
        int d, p;
        const std::map<int, std::vector<size_t>>* columns;
        std::vector<int> tris;   // the triangles that cross it (ascending)
    };
    std::vector<Plane> planes;
    int number = 0;
    for (const auto& e : by_plane)
        if (number++ % parts == part) planes.push_back({e.first.first, e.first.second, &e.second, {}});
    const int np = static_cast<int>(planes.size());
    std::vector<double> out(faces.size(), std::numeric_limits<double>::quiet_NaN());
    for (const Plane& pl : planes)
        for (const auto& col : *pl.columns)
            for (const size_t fi : col.second) out[fi] = 0.0;
    std::vector<double> solid(faces.size());
    for (int q = 0; q <= kCutSweepSamples; ++q) {
        const TriMesh b = body_at(static_cast<double>(q) / kCutSweepSamples);
        const double weight = (q == 0 || q == kCutSweepSamples ? 0.5 : 1.0) / kCutSweepSamples;
        // the triangles of each plane X: a vertex below it and one not below it (the predicate of slice); the planes of an axis ascend
        for (Plane& pl : planes) pl.tris.clear();
        for (int d = 0; d < 3; ++d) {
            const auto begin = std::lower_bound(planes.begin(), planes.end(), d, [](const Plane& pl, int dd) { return pl.d < dd; });
            const auto end = std::upper_bound(planes.begin(), planes.end(), d, [](int dd, const Plane& pl) { return dd < pl.d; });
            if (begin == end) continue;
            const auto X = [&](const Plane& pl) { return o3[d] + pl.p * h3[d]; };
            for (size_t ti = 0; ti < b.t.size(); ++ti) {
                const double x[3] = {b.v[static_cast<size_t>(b.t[ti][0])][static_cast<size_t>(d)], b.v[static_cast<size_t>(b.t[ti][1])][static_cast<size_t>(d)],
                                     b.v[static_cast<size_t>(b.t[ti][2])][static_cast<size_t>(d)]};
                const double lo = std::min({x[0], x[1], x[2]}), hi = std::max({x[0], x[1], x[2]});
                for (auto it = std::upper_bound(begin, end, lo, [&](double v, const Plane& pl) { return v < X(pl); }); it != end && X(*it) <= hi; ++it)
                    it->tris.push_back(static_cast<int>(ti));
            }
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (int task = 0; task < np; ++task) {   // (a plane writes only its own faces)
            const Plane& pl = planes[static_cast<size_t>(task)];
            const size_t d = static_cast<size_t>(pl.d), du = (d + 1) % 3, dv = (d + 2) % 3;
            const double X = o3[d] + pl.p * h3[d], A = h3[du] * h3[dv];
            for (const auto& col : *pl.columns)
                for (const size_t fi : col.second) solid[fi] = 0.0;
            for (const int ti : pl.tris) {
                const auto& tri = b.t[static_cast<size_t>(ti)];
                bool up[3];
                for (size_t e = 0; e < 3; ++e) up[e] = b.v[static_cast<size_t>(tri[e])][d] >= X;
                P2 from{}, to{};   // as slice(): from the edge where + turns -, to the edge where - turns +, round the triangle
                for (size_t e = 0; e < 3; ++e) {
                    const size_t f = (e + 1) % 3;
                    if (up[e] == up[f]) continue;
                    const V3& p0 = b.v[static_cast<size_t>(std::min(tri[e], tri[f]))];
                    const V3& p1 = b.v[static_cast<size_t>(std::max(tri[e], tri[f]))];
                    const double w = (X - p0[d]) / (p1[d] - p0[d]);
                    (up[e] ? from : to) = P2{p0[du] + w * (p1[du] - p0[du]), p0[dv] + w * (p1[dv] - p0[dv])};
                }
                const int c0 = static_cast<int>(std::floor((std::min(from[0], to[0]) - o3[du]) / h3[du])) - 1;   // (one more on each side: rounding)
                const int c1 = static_cast<int>(std::floor((std::max(from[0], to[0]) - o3[du]) / h3[du])) + 1;
                for (auto col = pl.columns->lower_bound(c0); col != pl.columns->end() && col->first <= c1; ++col) {
                    const double u0 = o3[du] + col->first * h3[du];
                    for (const size_t fi : col->second) {
                        const int idx[3] = {off[0] + faces[fi].i, off[1] + faces[fi].j, off[2] + faces[fi].k};
                        const double v0 = o3[dv] + idx[dv] * h3[dv];
                        solid[fi] += strip_area(from, to, u0, u0 + h3[du], v0, v0 + h3[dv]);
                    }
                }
            }
            for (const auto& col : *pl.columns)
                for (const size_t fi : col.second) out[fi] += weight * std::min(std::max(1.0 - solid[fi] / A, 0.0), 1.0);
        }
    }
    return out;
}

}  // namespace fv
