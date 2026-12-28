#include "fv/Surface.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace fv {

namespace {

using V3 = std::array<double, 3>;

V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
V3 along(const V3& a, double s, const V3& d) { return {a[0] + s * d[0], a[1] + s * d[1], a[2] + s * d[2]}; }

std::string place_text(const V3& p) {
    std::ostringstream s;
    s << "(" << p[0] << ", " << p[1] << ", " << p[2] << ")";
    return s.str();
}

// The point of the triangle a, b, c closest to p, by the region of the plane p projects to (a corner, an edge or the inside).
V3 closest_on_triangle(const V3& p, const V3& a, const V3& b, const V3& c) {
    const V3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    const V3 bp = sub(p, b);
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return along(a, d1 / (d1 - d3), ab);
    const V3 cp = sub(p, c);
    const double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return along(a, d2 / (d2 - d6), ac);
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) return along(b, (d4 - d3) / ((d4 - d3) + (d5 - d6)), sub(c, b));
    const double s = 1.0 / (va + vb + vc);
    return along(along(a, vb * s, ab), vc * s, ac);
}

}  // namespace

TriMesh load_stl(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Surface file '" + path + "' cannot be opened");
    const std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<V3> corner;   // three per triangle
    std::uint32_t count = 0;
    if (data.size() >= 84) std::memcpy(&count, data.data() + 80, 4);
    if (data.size() >= 84 && data.size() == 84 + static_cast<size_t>(count) * 50) {   // binary: 80 bytes, the count, 50 bytes per triangle
        corner.reserve(static_cast<size_t>(count) * 3);
        for (size_t t = 0; t < count; ++t) {
            float v[9];
            std::memcpy(v, data.data() + 84 + 50 * t + 12, sizeof(v));   // (the stored normal is not read)
            for (int q = 0; q < 3; ++q) corner.push_back({v[3 * q], v[3 * q + 1], v[3 * q + 2]});
        }
    } else {   // text: every "vertex x y z"
        std::istringstream in(data);
        std::string line, word;
        for (int number = 1; std::getline(in, line); ++number) {
            std::istringstream ls(line);
            if (!(ls >> word) || word != "vertex") continue;
            V3 p{};
            for (double& x : p) {
                char* end = nullptr;
                if (ls >> word) x = std::strtod(word.c_str(), &end);
                if (!end || *end != '\0') throw std::runtime_error(path + ":" + std::to_string(number) + ": expected 'vertex x y z'");
            }
            corner.push_back(p);
        }
        if (corner.empty() || corner.size() % 3 != 0)
            throw std::runtime_error("'" + path + "' is not a complete STL file (neither text with three vertices per facet nor binary of the size its header says)");
    }
    TriMesh b;
    std::map<V3, int> number;
    std::array<int, 3> t{};
    for (size_t k = 0; k < corner.size(); ++k) {
        V3 p = corner[k];
        for (double& x : p) {
            if (!std::isfinite(x)) throw std::runtime_error("'" + path + "': a vertex of triangle " + std::to_string(k / 3 + 1) + " is not finite");
            x += 0.0;   // (-0 and 0 are one coordinate)
        }
        const auto it = number.emplace(p, static_cast<int>(b.v.size()));
        if (it.second) b.v.push_back(p);
        t[k % 3] = it.first->second;
        if (k % 3 == 2 && t[0] != t[1] && t[1] != t[2] && t[2] != t[0]) b.t.push_back(t);
    }
    return b;
}

TriMesh place_surface(const TriMesh& b, double scale, double aoa_deg, const std::array<double, 3>& at) {
    const double a = aoa_deg * std::acos(-1.0) / 180.0, ca = std::cos(a), sa = std::sin(a);
    TriMesh r = b;
    for (V3& p : r.v) {
        const double x = scale * p[0], y = scale * p[1];
        p = {at[0] + x * ca + y * sa, at[1] - x * sa + y * ca, at[2] + scale * p[2]};
    }
    return r;
}

TriMesh mirrored_body(const TriMesh& b, int axis, double at, bool above) {
    const size_t ax = static_cast<size_t>(axis);
    V3 lo = {1e300, 1e300, 1e300}, hi = {-1e300, -1e300, -1e300};
    for (const V3& v : b.v)
        for (size_t d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], v[d]);
            hi[d] = std::max(hi[d], v[d]);
        }
    const V3 size = sub(hi, lo);
    const double snap = kMirrorSnap * std::sqrt(dot(size, size));
    const int n = static_cast<int>(b.v.size());
    std::vector<V3> v = b.v;
    std::vector<int> side(b.v.size());   // 1: kept, 0: on the plane, -1: beyond it
    for (size_t k = 0; k < v.size(); ++k) {
        const double x = above ? v[k][ax] - at : at - v[k][ax];
        side[k] = x > snap ? 1 : (x < -snap ? -1 : 0);
        if (side[k] == 0) v[k][ax] = at;
    }
    std::map<std::pair<int, int>, int> crossing;   // the edges the plane cuts, each once: the triangles of an edge share its point
    const auto cut = [&](int p, int q) {
        const std::pair<int, int> e = {std::min(p, q), std::max(p, q)};
        const auto it = crossing.find(e);
        if (it != crossing.end()) return it->second;
        const V3 &x = b.v[static_cast<size_t>(e.first)], &y = b.v[static_cast<size_t>(e.second)];
        V3 at_plane = along(x, (at - x[ax]) / (y[ax] - x[ax]), sub(y, x));
        at_plane[ax] = at;
        v.push_back(at_plane);
        return crossing[e] = static_cast<int>(v.size()) - 1;
    };
    std::vector<std::array<int, 3>> kept;
    for (const auto& t : b.t) {
        const int s[3] = {side[static_cast<size_t>(t[0])], side[static_cast<size_t>(t[1])], side[static_cast<size_t>(t[2])]};
        if (std::max({s[0], s[1], s[2]}) <= 0) continue;   // beyond the plane, or a cap on it
        int poly[4], m = 0;
        for (size_t q = 0; q < 3; ++q) {
            const size_t r = (q + 1) % 3;
            if (s[q] >= 0) poly[m++] = t[q];
            if (s[q] * s[r] < 0) poly[m++] = cut(t[q], t[r]);
        }
        for (int q = 2; q < m; ++q) kept.push_back({poly[0], poly[q - 1], poly[q]});
    }
    // the vertices in use, the points on the plane shared by the two halves
    TriMesh r;
    std::vector<int> here(v.size(), -1), image(v.size(), -1);
    const auto name = [&](int k, bool mirror) {
        const size_t q = static_cast<size_t>(k);
        const bool on = k >= n || side[q] == 0;
        int& id = mirror && !on ? image[q] : here[q];
        if (id < 0) {
            V3 p = v[q];
            if (mirror && !on) p[ax] = at - (p[ax] - at);
            r.v.push_back(p);
            id = static_cast<int>(r.v.size()) - 1;
        }
        return id;
    };
    for (const auto& t : kept) r.t.push_back({name(t[0], false), name(t[1], false), name(t[2], false)});
    for (const auto& t : kept) r.t.push_back({name(t[0], true), name(t[2], true), name(t[1], true)});
    return r;
}

MassProperties mass_properties(const TriMesh& b) {
    // from the middle of the vertices' box: a body is small next to its position
    V3 lo = {1e300, 1e300, 1e300}, hi = {-1e300, -1e300, -1e300}, o;
    for (const V3& v : b.v)
        for (size_t d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], v[d]);
            hi[d] = std::max(hi[d], v[d]);
        }
    for (size_t d = 0; d < 3; ++d) o[d] = 0.5 * (lo[d] + hi[d]);
    double v6 = 0.0;                 // 6 x volume
    V3 m1 = {0.0, 0.0, 0.0};         // 24 x first moments
    double m2[3][3] = {};            // 120 x second moments
    for (const auto& t : b.t) {
        const V3 p[3] = {sub(b.v[static_cast<size_t>(t[0])], o), sub(b.v[static_cast<size_t>(t[1])], o), sub(b.v[static_cast<size_t>(t[2])], o)};
        const double det = p[0][0] * (p[1][1] * p[2][2] - p[1][2] * p[2][1]) + p[0][1] * (p[1][2] * p[2][0] - p[1][0] * p[2][2]) +
                           p[0][2] * (p[1][0] * p[2][1] - p[1][1] * p[2][0]);
        const V3 s = {p[0][0] + p[1][0] + p[2][0], p[0][1] + p[1][1] + p[2][1], p[0][2] + p[1][2] + p[2][2]};
        v6 += det;
        for (size_t i = 0; i < 3; ++i) {
            m1[i] += det * s[i];
            for (size_t j = i; j < 3; ++j) m2[i][j] += det * (s[i] * s[j] + p[0][i] * p[0][j] + p[1][i] * p[1][j] + p[2][i] * p[2][j]);
        }
    }
    MassProperties r;
    r.volume = v6 / 6.0;
    const V3 c = {m1[0] / (4.0 * v6), m1[1] / (4.0 * v6), m1[2] / (4.0 * v6)};
    double s2[3][3];   // the second moments about the centre of mass
    for (size_t i = 0; i < 3; ++i) {
        r.centre[i] = o[i] + c[i];
        for (size_t j = i; j < 3; ++j) s2[i][j] = m2[i][j] / 120.0 - r.volume * c[i] * c[j];
    }
    const double trace = s2[0][0] + s2[1][1] + s2[2][2];
    for (size_t i = 0; i < 3; ++i) {
        r.inertia[i][i] = trace - s2[i][i];
        for (size_t j = i + 1; j < 3; ++j) r.inertia[i][j] = r.inertia[j][i] = -s2[i][j];
    }
    return r;
}

Surface::Surface(TriMesh mesh) : b_(std::move(mesh)) {
    if (b_.t.empty()) throw std::runtime_error("the body's surface has no triangles");
    const int n = static_cast<int>(b_.t.size());
    lo_ = {1e300, 1e300, 1e300};
    hi_ = {-1e300, -1e300, -1e300};
    for (const auto& t : b_.t)
        for (const int v : t)
            for (size_t d = 0; d < 3; ++d) {
                lo_[d] = std::min(lo_[d], b_.v[static_cast<size_t>(v)][d]);
                hi_[d] = std::max(hi_[d], b_.v[static_cast<size_t>(v)][d]);
            }
    const V3 size = sub(hi_, lo_);
    const double length = std::sqrt(dot(size, size));
    tiny_ = 1e-12 * length;
    std::vector<int> part;
    check_edges(part);
    centre_.resize(static_cast<size_t>(n));
    for (size_t k = 0; k < centre_.size(); ++k)
        for (size_t d = 0; d < 3; ++d) {
            const double x[3] = {b_.v[static_cast<size_t>(b_.t[k][0])][d], b_.v[static_cast<size_t>(b_.t[k][1])][d], b_.v[static_cast<size_t>(b_.t[k][2])][d]};
            centre_[k][d] = 0.5 * (std::min({x[0], x[1], x[2]}) + std::max({x[0], x[1], x[2]}));
        }
    order_.resize(static_cast<size_t>(n));
    std::iota(order_.begin(), order_.end(), 0);
    nodes_.reserve(static_cast<size_t>(n));
    build(0, n);
    centre_ = {};
    // each part's largest triangle: the body must be on one side of it only, the inner one
    std::map<int, std::pair<double, int>> largest;
    for (int k = 0; k < n; ++k) {
        const auto& t = b_.t[static_cast<size_t>(k)];
        const V3 c = cross(sub(b_.v[static_cast<size_t>(t[1])], b_.v[static_cast<size_t>(t[0])]), sub(b_.v[static_cast<size_t>(t[2])], b_.v[static_cast<size_t>(t[0])]));
        auto& best = largest.emplace(part[static_cast<size_t>(k)], std::make_pair(-1.0, 0)).first->second;
        if (dot(c, c) > best.first) best = {dot(c, c), k};
    }
    std::vector<char> turn(static_cast<size_t>(n), 0);
    for (const auto& [id, best] : largest) {
        const auto& t = b_.t[static_cast<size_t>(best.second)];
        const V3 nv = face_normal(best.second);
        V3 mid{};
        for (const int v : t) mid = along(mid, 1.0 / 3.0, b_.v[static_cast<size_t>(v)]);
        const V3 out = along(mid, 1e-7 * length, nv), in = along(mid, -1e-7 * length, nv);
        const bool so = contains(out[0], out[1], out[2]), si = contains(in[0], in[1], in[2]);
        if (so == si) throw std::runtime_error("the body's surface has parts that lie on one another, near " + place_text(mid));
        if (so) turn[static_cast<size_t>(id)] = 1;
    }
    for (size_t k = 0; k < b_.t.size(); ++k)
        if (turn[static_cast<size_t>(part[k])]) std::swap(b_.t[k][1], b_.t[k][2]);
}

void Surface::check_edges(std::vector<int>& part) const {
    struct Edge {
        int a, b, t;   // from vertex a to vertex b in triangle t
    };
    std::vector<Edge> e;
    e.reserve(b_.t.size() * 3);
    for (size_t k = 0; k < b_.t.size(); ++k)
        for (size_t q = 0; q < 3; ++q) e.push_back({b_.t[k][q], b_.t[k][(q + 1) % 3], static_cast<int>(k)});
    const auto low = [](const Edge& x) { return std::min(x.a, x.b); };
    const auto high = [](const Edge& x) { return std::max(x.a, x.b); };
    std::sort(e.begin(), e.end(), [&](const Edge& x, const Edge& y) {
        if (low(x) != low(y)) return low(x) < low(y);
        if (high(x) != high(y)) return high(x) < high(y);
        return x.t < y.t;
    });
    // the parts: triangles joined across edges (each part named by its first triangle)
    part.resize(b_.t.size());
    std::iota(part.begin(), part.end(), 0);
    const auto root = [&](int k) {
        while (part[static_cast<size_t>(k)] != k) k = part[static_cast<size_t>(k)] = part[static_cast<size_t>(part[static_cast<size_t>(k)])];
        return k;
    };
    size_t open = 0, crowded = 0, turned = 0;
    V3 where{};
    for (size_t k = 0; k < e.size();) {
        size_t end = k + 1;
        while (end < e.size() && low(e[end]) == low(e[k]) && high(e[end]) == high(e[k])) ++end;
        const V3 mid = along(along({0.0, 0.0, 0.0}, 0.5, b_.v[static_cast<size_t>(e[k].a)]), 0.5, b_.v[static_cast<size_t>(e[k].b)]);
        if (end - k != 2 || e[k].a == e[k + 1].a) {
            if (open + crowded + turned == 0) where = mid;
            ++(end - k == 1 ? open : (end - k > 2 ? crowded : turned));
        } else {
            const int r0 = root(e[k].t), r1 = root(e[k + 1].t);
            part[static_cast<size_t>(std::max(r0, r1))] = std::min(r0, r1);
        }
        k = end;
    }
    if (open + crowded + turned > 0)
        throw std::runtime_error("the body's surface is not closed and consistently oriented: " + std::to_string(open) + " edges with one triangle (a hole), " +
                                 std::to_string(crowded) + " with more than two, " + std::to_string(turned) + " between triangles of opposite orientation; the first near " + place_text(where));
    for (int k = 0; k < static_cast<int>(part.size()); ++k) part[static_cast<size_t>(k)] = root(k);
}

int Surface::build(int first, int count) {
    const int id = static_cast<int>(nodes_.size());
    nodes_.push_back({});
    Node nd;
    nd.lo = {1e300, 1e300, 1e300};
    nd.hi = {-1e300, -1e300, -1e300};
    V3 clo = nd.lo, chi = nd.hi;
    for (int k = first; k < first + count; ++k) {
        const size_t t = static_cast<size_t>(order_[static_cast<size_t>(k)]);
        for (size_t d = 0; d < 3; ++d) {
            for (const int v : b_.t[t]) {   // (a hair wider: the rounding of a point on the triangle)
                nd.lo[d] = std::min(nd.lo[d], b_.v[static_cast<size_t>(v)][d] - tiny_);
                nd.hi[d] = std::max(nd.hi[d], b_.v[static_cast<size_t>(v)][d] + tiny_);
            }
            clo[d] = std::min(clo[d], centre_[t][d]);
            chi[d] = std::max(chi[d], centre_[t][d]);
        }
    }
    if (count <= 4) {
        nd.first = first;
        nd.count = count;
    } else {   // half of the triangles on each side along the longest axis of their centres (equal centres in the triangles' order)
        size_t ax = 0;
        for (size_t d = 1; d < 3; ++d)
            if (chi[d] - clo[d] > chi[ax] - clo[ax]) ax = d;
        std::sort(order_.begin() + first, order_.begin() + first + count, [&](int x, int y) {
            const double cx = centre_[static_cast<size_t>(x)][ax], cy = centre_[static_cast<size_t>(y)][ax];
            return cx != cy ? cx < cy : x < y;
        });
        build(first, count / 2);
        nd.right = build(first + count / 2, count - count / 2);
    }
    nodes_[static_cast<size_t>(id)] = nd;
    return id;
}

std::array<double, 3> Surface::face_normal(int t) const {
    const auto& q = b_.t[static_cast<size_t>(t)];
    const V3 &a = b_.v[static_cast<size_t>(q[0])], &b = b_.v[static_cast<size_t>(q[1])], &c = b_.v[static_cast<size_t>(q[2])];
    const V3 n = cross(sub(b, a), sub(c, a));
    const double l = std::sqrt(dot(n, n));
    return l > 0.0 ? V3{n[0] / l, n[1] / l, n[2] / l} : V3{1.0, 0.0, 0.0};
}

bool Surface::contains(double x, double y, double z) const {
    if (x < lo_[0] || x > hi_[0] || y < lo_[1] || y > hi_[1] || z < lo_[2] || z > hi_[2]) return false;
    bool in = false;
    int stack[64], top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const int id = stack[--top];
        const Node& nd = nodes_[static_cast<size_t>(id)];
        if (x > nd.hi[0] || y < nd.lo[1] || y > nd.hi[1] || z < nd.lo[2] || z > nd.hi[2]) continue;
        if (nd.count == 0) {
            stack[top++] = nd.right;
            stack[top++] = id + 1;
            continue;
        }
        for (int k = nd.first; k < nd.first + nd.count; ++k) {
            // the triangle's section by the plane of constant z through the point: between the crossings of two of its edges (none or two cross)
            const auto& t = b_.t[static_cast<size_t>(order_[static_cast<size_t>(k)])];
            double cy[3], cx[3];
            int n = 0;
            for (size_t q = 0; q < 3; ++q) {
                const int i = std::min(t[q], t[(q + 1) % 3]), j = std::max(t[q], t[(q + 1) % 3]);   // one order for both triangles of the edge
                const V3 &a = b_.v[static_cast<size_t>(i)], &b = b_.v[static_cast<size_t>(j)];
                if ((a[2] > z) == (b[2] > z)) continue;
                const double s = (z - a[2]) / (b[2] - a[2]);
                cy[n] = a[1] + s * (b[1] - a[1]);
                cx[n++] = a[0] + s * (b[0] - a[0]);
            }
            if (n != 2 || (cy[0] > y) == (cy[1] > y)) continue;
            if (cx[0] + (y - cy[0]) / (cy[1] - cy[0]) * (cx[1] - cx[0]) > x) in = !in;
        }
    }
    return in;
}

void Surface::closest(const std::array<double, 3>& p, std::array<double, 3>& w, std::array<double, 3>& n) const {
    const auto box = [&](const Node& nd) {   // the squared distance to the node's box
        double s = 0.0;
        for (size_t d = 0; d < 3; ++d) {
            const double g = std::max(std::max(nd.lo[d] - p[d], p[d] - nd.hi[d]), 0.0);
            s += g * g;
        }
        return s;
    };
    double best = 1e300;
    int tri = -1;
    int stack[64], top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const int id = stack[--top];
        const Node& nd = nodes_[static_cast<size_t>(id)];
        if (box(nd) > best * (1.0 + 1e-9)) continue;   // cannot win (a margin far above the rounding)
        if (nd.count == 0) {   // the nearer child first
            const bool left = box(nodes_[static_cast<size_t>(id + 1)]) <= box(nodes_[static_cast<size_t>(nd.right)]);
            stack[top++] = left ? nd.right : id + 1;
            stack[top++] = left ? id + 1 : nd.right;
            continue;
        }
        for (int k = nd.first; k < nd.first + nd.count; ++k) {
            const int t = order_[static_cast<size_t>(k)];
            const auto& q = b_.t[static_cast<size_t>(t)];
            const V3 c = closest_on_triangle(p, b_.v[static_cast<size_t>(q[0])], b_.v[static_cast<size_t>(q[1])], b_.v[static_cast<size_t>(q[2])]);
            const V3 e = sub(p, c);
            const double d2 = dot(e, e);
            if (d2 < best || (d2 == best && t < tri)) {   // (whatever the order of the visit)
                best = d2;
                tri = t;
                w = c;
            }
        }
    }
    const double d = std::sqrt(best);
    if (d <= tiny_) {
        n = face_normal(tri);
        return;
    }
    const double s = contains(p[0], p[1], p[2]) ? -1.0 / d : 1.0 / d;
    n = {s * (p[0] - w[0]), s * (p[1] - w[1]), s * (p[2] - w[2])};
}

void Surface::curvature(const std::array<double, 3>& w, const std::array<double, 3>& n, double s, double (&K)[6]) const {
    size_t ax = 0;   // two tangents: from the axis most across the normal
    for (size_t d = 1; d < 3; ++d)
        if (std::abs(n[d]) < std::abs(n[ax])) ax = d;
    V3 e{};
    e[ax] = 1.0;
    V3 t[2];
    t[0] = cross(n, e);
    const double l = std::sqrt(dot(t[0], t[0]));
    for (double& x : t[0]) x /= l;
    t[1] = cross(n, t[0]);
    double S[2][2];
    for (int i = 0; i < 2; ++i) {
        V3 wa, wb, na, nb;
        closest(along(w, s, t[i]), wa, na);
        closest(along(w, -s, t[i]), wb, nb);
        const V3 arc = sub(wa, wb), dn = sub(na, nb);
        const double len = std::max(std::sqrt(dot(arc, arc)), s);   // (both points fall on one spot of a thin edge or in a corner: not less than s)
        for (int j = 0; j < 2; ++j) S[i][j] = dot(dn, t[j]) / len;
    }
    const double off = 0.5 * (S[0][1] + S[1][0]);
    const int ia[6] = {0, 0, 0, 1, 1, 2}, ib[6] = {0, 1, 2, 1, 2, 2};
    for (int q = 0; q < 6; ++q) {
        const size_t a = static_cast<size_t>(ia[q]), b = static_cast<size_t>(ib[q]);
        K[q] = S[0][0] * t[0][a] * t[0][b] + S[1][1] * t[1][a] * t[1][b] + off * (t[0][a] * t[1][b] + t[1][a] * t[0][b]);
    }
}

}  // namespace fv
