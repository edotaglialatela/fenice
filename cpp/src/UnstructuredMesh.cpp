#include "fv/UnstructuredMesh.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace fv {
namespace {
using Tag = long long;
using Key = std::pair<int, int>;
// Sorted node indices of a face (a line pads with -1, a triangle too).
using FaceKey = std::array<int, 4>;

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error("MSH: " + reason);
}

struct Reader {
    std::ifstream in;
    template<class T = int> T get() {
        T value{};
        if (!(in >> value)) throw std::runtime_error("MSH: missing or invalid field");
        return value;
    }
    int count() {
        int n = get();
        require(n >= 0, "negative count");
        return n;
    }
    Tag tag() {
        Tag n = get<Tag>();
        require(n > 0, "invalid tag");
        return n;
    }
    double real() {
        double x = get<double>();
        require(std::isfinite(x), "nonfinite coordinate");
        return x;
    }
};

// An element of dimension 1 to 3 as read, with the physical groups of its entity.
struct Element {
    int kind;
    std::vector<int> v;
    const std::vector<int>* group;
};

int node_count(int kind) {
    switch (kind) {
    case 15: return 1;
    case 1: return 2;
    case 2: return 3;
    case 3: case 4: return 4;
    case 5: return 8;
    case 6: return 6;
    case 7: return 5;
    default: return 0;
    }
}

struct Polygon {
    std::vector<int> v;
    double x = 0, y = 0, volume = 0;
    uint64_t key = 0;

    void measure(const Coordinates& p) {
        const double x0 = p.x[v[0]], y0 = p.y[v[0]];
        double sign = 0;
        for (int i = 0, n = static_cast<int>(v.size()); i < n; ++i) {
            int a = v[i], b = v[(i+1)%n], c = v[(i+2)%n];
            double turn = (p.x[b]-p.x[a])*(p.y[c]-p.y[a]) - (p.y[b]-p.y[a])*(p.x[c]-p.x[a]);
            if (!i) sign = turn;
            require(turn != 0 && (turn > 0) == (sign > 0), "degenerate or nonconvex cell");
            double ax = p.x[a]-x0, ay = p.y[a]-y0, bx = p.x[b]-x0, by = p.y[b]-y0;
            double cross = ax*by - ay*bx;
            volume += cross;
            x += cross*(ax+bx);
            y += cross*(ay+by);
        }
        x = x0 + x/(3*volume);
        y = y0 + y/(3*volume);
        if (volume < 0) std::reverse(v.begin(), v.end());
        volume = std::abs(volume)*0.5;
        require(std::isfinite(x) && std::isfinite(y) && std::isfinite(1/volume), "invalid area");
    }
};

uint64_t spread(double x, double lo, double hi) {
    unsigned q = hi == lo ? 0 : static_cast<unsigned>((x-lo)/(hi-lo)*2147483647.);
    uint64_t bits = 0;
    for (int i = 0; i < 31; ++i) bits |= uint64_t((q >> i) & 1) << (2*i);
    return bits;
}

// --- 3-D ---------------------------------------------------------------------------------------------------------------

struct Vec {
    double x = 0, y = 0, z = 0;
};
Vec operator+(Vec a, Vec b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
Vec operator-(Vec a, Vec b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
Vec operator*(double s, Vec a) { return {s*a.x, s*a.y, s*a.z}; }
double dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
Vec cross(Vec a, Vec b) { return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x}; }
Vec node(const Coordinates& p, int i) { return {p.x[i], p.y[i], p.z[i]}; }

Vec mean(const Coordinates& p, const std::vector<int>& v) {
    Vec sum;
    for (int i : v) sum = sum + node(p, i);
    return (1./static_cast<double>(v.size()))*sum;
}

// Vector area of the triangles fanned from the vertex mean: fixed by the boundary alone, also for a warped quadrangle.
Vec area_vector(const Coordinates& p, const std::vector<int>& v) {
    const Vec c = mean(p, v);
    Vec sum;
    for (size_t i = 0; i < v.size(); ++i)
        sum = sum + cross(node(p, v[i]) - c, node(p, v[(i+1)%v.size()]) - c);
    return 0.5*sum;
}

// The faces of the four cell types, as positions in the element's node list (orientation is taken from the geometry).
const std::vector<std::vector<int>>& cell_faces(int kind) {
    static const std::vector<std::vector<int>> tet{{0,2,1},{0,1,3},{1,2,3},{2,0,3}};
    static const std::vector<std::vector<int>> hex{{0,3,2,1},{4,5,6,7},{0,1,5,4},{1,2,6,5},{2,3,7,6},{3,0,4,7}};
    static const std::vector<std::vector<int>> prism{{0,2,1},{3,4,5},{0,1,4,3},{1,2,5,4},{2,0,3,5}};
    static const std::vector<std::vector<int>> pyramid{{0,3,2,1},{0,1,4},{1,2,4},{2,3,4},{3,0,4}};
    return kind == 4 ? tet : kind == 5 ? hex : kind == 6 ? prism : pyramid;
}

struct Solid {
    int kind = 0;
    std::vector<int> v;
    Vec centre;
    double volume = 0;
    uint64_t key = 0;
    // Faces as node indices, each oriented so that its area vector leaves the cell.
    std::vector<std::vector<int>> face;

    void measure(const Coordinates& p) {
        // Mirrored elements are turned round first, so that the written connectivity is always right-handed.
        double handed;
        const auto at = [&](int i) { return node(p, v[i]); };
        if (kind == 4) handed = dot(cross(at(1)-at(0), at(2)-at(0)), at(3)-at(0));
        else {
            const int base = kind == 6 ? 3 : 4;
            const std::vector<int> bottom(v.begin(), v.begin()+base), top(v.begin()+base, v.end());
            handed = dot(area_vector(p, bottom), mean(p, top) - mean(p, bottom));
        }
        require(handed != 0, "degenerate cell");
        if (handed < 0) {
            if (kind == 4) std::swap(v[1], v[2]);
            else if (kind == 5) { std::swap(v[1], v[3]); std::swap(v[5], v[7]); }
            else if (kind == 6) { std::swap(v[1], v[2]); std::swap(v[4], v[5]); }
            else std::swap(v[1], v[3]);
        }
        const Vec inside = mean(p, v);
        Vec moment;
        double six = 0;   // the volume, summed over tetrahedra from the vertex mean
        for (const auto& local : cell_faces(kind)) {
            std::vector<int> f;
            for (int i : local) f.push_back(v[i]);
            const Vec c = mean(p, f);
            if (dot(area_vector(p, f), c - inside) < 0) std::reverse(f.begin(), f.end());
            for (size_t i = 0; i < f.size(); ++i) {
                const Vec a = node(p, f[i]), b = node(p, f[(i+1)%f.size()]);
                const double part = dot(cross(a - c, b - c), c - inside)/6.;
                require(part > 0, "degenerate or inverted cell");
                six += part;
                moment = moment + (part/4.)*(inside + c + a + b);
            }
            face.push_back(std::move(f));
        }
        volume = six;
        centre = (1./six)*moment;
        require(std::isfinite(centre.x) && std::isfinite(centre.y) && std::isfinite(centre.z) && std::isfinite(1/volume),
                "invalid volume");
    }
};

uint64_t spread3(double x, double lo, double hi) {
    const uint64_t q = hi == lo ? 0 : static_cast<uint64_t>((x-lo)/(hi-lo)*2097151.);
    uint64_t bits = 0;
    for (int i = 0; i < 21; ++i) bits |= ((q >> i) & 1) << (3*i);
    return bits;
}

FaceKey face_key(const std::vector<int>& v) {
    FaceKey k{-1,-1,-1,-1};
    std::copy(v.begin(), v.end(), k.begin());
    std::sort(k.begin(), k.end());
    return k;
}

// Name the exterior faces from the boundary elements, in face order; `key` gives the sorted nodes of an exterior face.
template<class K, class GetKey>
void name_patches(UnstructuredMesh& m, std::map<K,int>& boundary, const std::map<Key, std::string>& labels, int dim, GetKey&& key) {
    for (int f = 0; f < static_cast<int>(m.area.size()); ++f) {
        if (m.neighbour[f] >= 0) continue;
        auto it = boundary.find(key(f));
        require(it != boundary.end(), "missing boundary element");
        auto name = labels.find({dim-1,it->second});
        require(name != labels.end(), "missing boundary physical name");
        auto pos = std::find(m.names.begin(),m.names.end(),name->second);
        m.patch[f] = static_cast<int>(pos-m.names.begin());
        if (pos == m.names.end()) m.names.push_back(name->second);
        boundary.erase(it);
    }
    require(boundary.empty(), "boundary element away from the boundary");
}

void build_plane(UnstructuredMesh& m, std::vector<Polygon>& cells, const std::vector<Element>& lines,
                 const std::map<Key, std::string>& labels) {
    auto& p = m.nodes;
    for (double z : p.z) require(z == p.z.front(), "expected constant z");
    std::map<Key, int> boundary;
    for (const auto& line : lines)
        require(line.group->size() == 1 &&
                boundary.emplace(std::minmax(line.v[0], line.v[1]), line.group->front()).second,
                "boundary needs one physical group and one line per edge");
    auto x = std::minmax_element(p.x.begin(), p.x.end());
    auto y = std::minmax_element(p.y.begin(), p.y.end());
    for (auto& c : cells)
        c.key = spread(c.x,*x.first,*x.second) | (spread(c.y,*y.first,*y.second) << 1);
    std::stable_sort(cells.begin(), cells.end(), [](const Polygon& a, const Polygon& b){ return a.key < b.key; });

    std::map<Key,int> edges;
    std::vector<Key> ends;
    for (const auto& c : cells) {
        int id = static_cast<int>(m.volume.size()), n = static_cast<int>(c.v.size());
        m.centre.add(c.x, c.y, p.z.front());
        m.volume.push_back(c.volume);
        m.inverse.push_back(1/c.volume);
        m.type.push_back(n == 3 ? 5 : 9);
        double perimeter = 0;
        for (int i = 0; i < n; ++i) {
            int a = c.v[i], b = c.v[(i+1)%n];
            auto entry = edges.emplace(std::minmax(a,b), static_cast<int>(m.area.size()));
            int f = entry.first->second;
            double dx = p.x[b]-p.x[a], dy = p.y[b]-p.y[a];
            if (entry.second) {
                ends.push_back(entry.first->first);
                m.owner.push_back(id);
                m.neighbour.push_back(-1);
                m.patch.push_back(-1);
                double length = std::hypot(dx,dy);
                m.area.push_back(length);
                m.normal.add(dy/length,-dx/length);
                m.midpoint.add(p.x[a]+dx/2,p.y[a]+dy/2,p.z.front());
            } else {
                require(m.neighbour[f] < 0 && dy*m.normal.x[f]-dx*m.normal.y[f] < 0, "nonmanifold edge");
                m.neighbour[f] = id;
            }
            m.vertices.push_back(a);
            m.faces.push_back(f);
            perimeter += m.area[f];
        }
        m.offsets.push_back(static_cast<int>(m.faces.size()));
        m.vertex_offsets.push_back(static_cast<int>(m.vertices.size()));
        m.inv_h.push_back(perimeter/(4*c.volume));
    }
    name_patches(m, boundary, labels, 2, [&](int f) { return ends[f]; });
    for (size_t f = 0; f < m.area.size(); ++f) {
        int a = m.owner[f], b = m.neighbour[f];
        m.delta.add(b < 0 ? 2*(m.midpoint.x[f]-m.centre.x[a]) : m.centre.x[b]-m.centre.x[a],
                    b < 0 ? 2*(m.midpoint.y[f]-m.centre.y[a]) : m.centre.y[b]-m.centre.y[a]);
    }
}

void build_volume(UnstructuredMesh& m, std::vector<Solid>& cells, const std::vector<Element>& surfaces,
                  const std::map<Key, std::string>& labels) {
    auto& p = m.nodes;
    m.dim = 3;
    std::map<FaceKey, int> boundary;
    for (const auto& s : surfaces)
        require(s.group->size() == 1 && boundary.emplace(face_key(s.v), s.group->front()).second,
                "boundary needs one physical group and one surface element per face");
    auto x = std::minmax_element(p.x.begin(), p.x.end());
    auto y = std::minmax_element(p.y.begin(), p.y.end());
    auto z = std::minmax_element(p.z.begin(), p.z.end());
    for (auto& c : cells)
        c.key = spread3(c.centre.x,*x.first,*x.second) | (spread3(c.centre.y,*y.first,*y.second) << 1)
              | (spread3(c.centre.z,*z.first,*z.second) << 2);
    std::stable_sort(cells.begin(), cells.end(), [](const Solid& a, const Solid& b){ return a.key < b.key; });

    std::map<FaceKey,int> matched;
    std::vector<FaceKey> keys;
    for (const auto& c : cells) {
        const int id = static_cast<int>(m.volume.size());
        m.centre.add(c.centre.x, c.centre.y, c.centre.z);
        m.volume.push_back(c.volume);
        m.inverse.push_back(1/c.volume);
        m.type.push_back(c.kind == 4 ? 10 : c.kind == 5 ? 12 : c.kind == 6 ? 13 : 14);
        double total = 0;
        for (const auto& face : c.face) {
            const auto entry = matched.emplace(face_key(face), static_cast<int>(m.area.size()));
            const int f = entry.first->second;
            const Vec s = area_vector(p, face);
            if (entry.second) {
                keys.push_back(entry.first->first);
                const double area = std::sqrt(dot(s,s));
                require(area > 0, "degenerate face");
                const Vec n = (1./area)*s;
                // Centroid: the fan triangles weighted by their area along the face normal.
                const Vec mid = mean(p, face);
                Vec sum;
                double weight = 0;
                for (size_t i = 0; i < face.size(); ++i) {
                    const Vec a = node(p, face[i]), b = node(p, face[(i+1)%face.size()]);
                    const double w = 0.5*dot(cross(a - mid, b - mid), n);
                    sum = sum + (w/3.)*(mid + a + b);
                    weight += w;
                }
                const Vec centroid = (1./weight)*sum;
                // Tangents: the coordinate axis farthest from the normal, made orthogonal to it.
                const double ax = std::abs(n.x), ay = std::abs(n.y), az = std::abs(n.z);
                const Vec axis = ax <= ay && ax <= az ? Vec{1,0,0} : ay <= az ? Vec{0,1,0} : Vec{0,0,1};
                Vec t1 = axis - dot(axis,n)*n;
                t1 = (1./std::sqrt(dot(t1,t1)))*t1;
                const Vec t2 = cross(n,t1);
                m.owner.push_back(id);
                m.neighbour.push_back(-1);
                m.patch.push_back(-1);
                m.area.push_back(area);
                m.normal.add(n.x,n.y,n.z);
                m.tangent1.add(t1.x,t1.y,t1.z);
                m.tangent2.add(t2.x,t2.y,t2.z);
                m.midpoint.add(centroid.x,centroid.y,centroid.z);
            } else {
                require(m.neighbour[f] < 0 &&
                        s.x*m.normal.x[f] + s.y*m.normal.y[f] + s.z*m.normal.z[f] < 0, "nonmanifold face");
                m.neighbour[f] = id;
            }
            m.faces.push_back(f);
            total += m.area[f];
        }
        m.offsets.push_back(static_cast<int>(m.faces.size()));
        m.vertices.insert(m.vertices.end(), c.v.begin(), c.v.end());
        m.vertex_offsets.push_back(static_cast<int>(m.vertices.size()));
        // On a box, 4 V / surface area gives the Cartesian length 2 / (1/dx + 1/dy + 1/dz).
        m.inv_h.push_back(total/(4*c.volume));
    }
    name_patches(m, boundary, labels, 3, [&](int f) { return keys[f]; });
    for (size_t f = 0; f < m.area.size(); ++f) {
        int a = m.owner[f], b = m.neighbour[f];
        m.delta.add(b < 0 ? 2*(m.midpoint.x[f]-m.centre.x[a]) : m.centre.x[b]-m.centre.x[a],
                    b < 0 ? 2*(m.midpoint.y[f]-m.centre.y[a]) : m.centre.y[b]-m.centre.y[a],
                    b < 0 ? 2*(m.midpoint.z[f]-m.centre.z[a]) : m.centre.z[b]-m.centre.z[a]);
    }
}
}

UnstructuredMesh UnstructuredMesh::read(const std::string& path) {
    Reader r{std::ifstream(path)};
    require(r.in.good(), "cannot open " + path);
    require(r.get<std::string>() == "$MeshFormat" && r.get<std::string>() == "4.1" &&
            r.get() == 0, "expected MSH 4.1 ASCII");
    int width = r.get();
    require((width == 4 || width == 8) && r.get<std::string>() == "$EndMeshFormat", "invalid header");
    UnstructuredMesh m;
    auto& p = m.nodes;
    std::map<Key, std::string> labels;
    std::map<Key, std::vector<int>> groups;
    std::unordered_map<Tag, int> index;
    std::unordered_set<Tag> elements;
    std::vector<Element> read_elements[4];
    std::string section;
    while (r.in >> section) {
        require(section.front() == '$', "expected section");
        std::string end = "$End" + section.substr(1);
        if (section == "$PhysicalNames") {
            for (int i = r.count(); i; --i) {
                Key id{r.get(), r.get()};
                std::string name;
                r.in >> std::quoted(name);
                require(!name.empty() && labels.emplace(id, name).second, "invalid physical name");
            }
        } else if (section == "$Entities") {
            int counts[] = {r.count(), r.count(), r.count(), r.count()};
            for (int d = 0; d < 4; ++d) for (int i = counts[d]; i; --i) {
                auto& g = groups[{d, r.get()}];
                for (int k = d ? 6 : 3; k; --k) r.real();
                for (int k = r.count(); k; --k) g.push_back(r.get());
                if (d) for (int k = r.count(); k; --k) r.get();
            }
        } else if (section == "$Nodes" || section == "$Elements") {
            int blocks = r.count(), remaining = r.count();
            r.get<Tag>();
            r.get<Tag>();
            while (blocks--) {
                int d = r.get(), entity = r.get(), kind = r.get(), n = r.count();
                require(d >= 0 && d <= 3 && n <= remaining, "invalid block or unsupported dimension");
                remaining -= n;
                if (section == "$Nodes") {
                    require(kind == 0 || kind == 1, "invalid parametric flag");
                    for (int i = 0; i < n; ++i) {
                        int id = static_cast<int>(index.size());
                        require(index.emplace(r.tag(), id).second, "duplicate node");
                    }
                    for (int i = 0; i < n; ++i) {
                        double x = r.real(), y = r.real(), z = r.real();
                        p.add(x, y, z);
                        for (int k = 0; k < d*kind; ++k) r.real();
                    }
                    continue;
                }
                require((d == 0 && kind == 15) || (d == 1 && kind == 1) || (d == 2 && (kind == 2 || kind == 3)) ||
                        (d == 3 && kind >= 4 && kind <= 7), "unsupported element type " + std::to_string(kind));
                const auto& g = groups[{d, entity}];
                for (int i = 0; i < n; ++i) {
                    require(elements.insert(r.tag()).second, "duplicate element");
                    Element e{kind, {}, &g};
                    for (int k = node_count(kind); k; --k) {
                        auto it = index.find(r.tag());
                        require(it != index.end(), "unknown node in element");
                        e.v.push_back(it->second);
                    }
                    if (d) read_elements[d].push_back(std::move(e));
                }
            }
            require(!remaining, "incorrect block totals");
        } else {
            while (r.get<std::string>() != end) {}
            continue;
        }
        require(r.get<std::string>() == end, "expected " + end);
    }
    // The dimension of the mesh is that of its highest elements; the cells are those, the boundary one lower.
    const bool volume = !read_elements[3].empty();
    const auto& inside = read_elements[volume ? 3 : 2];
    require(!inside.empty(), "no 2-D or 3-D cells");
    if (std::any_of(inside.begin(), inside.end(), [](const Element& e) { return e.group->empty(); }))
        std::cerr << "Warning: MSH cells without physical group\n";
    if (volume) {
        std::vector<Solid> cells;
        cells.reserve(inside.size());
        for (const auto& e : inside) {
            Solid cell;
            cell.kind = e.kind;
            cell.v = e.v;
            cell.measure(p);
            cells.push_back(std::move(cell));
        }
        build_volume(m, cells, read_elements[2], labels);
    } else {
        std::vector<Polygon> cells;
        cells.reserve(inside.size());
        for (const auto& e : inside) {
            Polygon cell;
            cell.v = e.v;
            cell.measure(p);
            cells.push_back(std::move(cell));
        }
        build_plane(m, cells, read_elements[1], labels);
    }
    return m;
}

int block_begin(int cells, int rank, int size) {
    return static_cast<int>(static_cast<long long>(cells)*rank/size);
}

namespace {
// Collect successive layers of face neighbours in ascending order around the block [begin, end).
std::vector<std::vector<int>> halo_layers(const UnstructuredMesh& m, int begin, int end, std::vector<char>& seen, bool wide) {
    std::vector<std::vector<int>> layer(wide ? 3 : 2);
    std::vector<int> front(static_cast<size_t>(end - begin));
    std::iota(front.begin(), front.end(), begin);
    for (int c : front) seen[c] = 1;
    for (auto& next : layer) {
        for (int c : front)
            for (int j = m.offsets[c]; j < m.offsets[c+1]; ++j) {
                const int f = m.faces[j], k = m.owner[f] == c ? m.neighbour[f] : m.owner[f];
                if (k >= 0 && !seen[k]) {
                    seen[k] = 1;
                    next.push_back(k);
                }
            }
        std::sort(next.begin(), next.end());
        front = next;
    }
    for (int c = begin; c < end; ++c) seen[c] = 0;
    for (const auto& next : layer)
        for (int c : next) seen[c] = 0;
    return layer;
}
}

MeshPart partition(const UnstructuredMesh& m, int rank, int size, bool wide) {
    const int n = static_cast<int>(m.volume.size());
    if (size < 1 || rank < 0 || rank >= size || n < size)
        throw std::invalid_argument("a file mesh needs at least one cell per rank");
    MeshPart part;
    std::vector<char> seen(static_cast<size_t>(n), 0);
    const int begin = block_begin(n, rank, size), end = block_begin(n, rank+1, size);
    const auto layers = halo_layers(m, begin, end, seen, wide);
    part.owned = end - begin;
    part.inner = part.owned + static_cast<int>(layers[0].size());
    part.global.resize(static_cast<size_t>(part.owned));
    std::iota(part.global.begin(), part.global.end(), begin);
    for (const auto& layer : layers) part.global.insert(part.global.end(), layer.begin(), layer.end());
    std::vector<int> local(static_cast<size_t>(n), -1);
    for (int i = 0; i < static_cast<int>(part.global.size()); ++i) local[part.global[i]] = i;

    // Exchange lists: what this rank needs from each owner, and what each other rank needs from this one.
    part.send.resize(static_cast<size_t>(size));
    part.receive.resize(static_cast<size_t>(size));
    std::vector<int> wanted(part.global.begin() + part.owned, part.global.end());
    std::sort(wanted.begin(), wanted.end());
    int r = 0;
    for (int c : wanted) {
        while (c >= block_begin(n, r+1, size)) ++r;
        part.receive[r].push_back(local[c]);
    }
    for (int q = 0; q < size; ++q) {
        if (q == rank) continue;
        const auto theirs = halo_layers(m, block_begin(n, q, size), block_begin(n, q+1, size), seen, wide);
        std::vector<int> mine;
        for (const auto& layer : theirs)
            for (int c : layer)
                if (c >= begin && c < end) mine.push_back(c);
        std::sort(mine.begin(), mine.end());
        for (int c : mine) part.send[q].push_back(local[c]);
    }

    // Owned faces first, then the remaining stencil faces, preserving whole-mesh order within each group.
    const int adjacent = part.inner + (wide ? static_cast<int>(layers[1].size()) : 0);
    std::vector<char> group(m.area.size(), 0);
    for (int i = 0; i < adjacent; ++i) {
        const int c = part.global[i];
        for (int j = m.offsets[c]; j < m.offsets[c+1]; ++j) {
            char& g = group[m.faces[j]];
            if (i < part.owned) g = 1;
            else if (g != 1) g = 2;
        }
    }
    auto& s = part.mesh;
    s.dim = m.dim;
    s.names = m.names;
    std::vector<int> face(m.area.size(), -1);
    const auto copy = [](const Coordinates& from, Coordinates& to, size_t i) {
        if (!from.x.empty()) to.add(from.x[i], from.y[i], from.z[i]);
    };
    for (char wave : {char(1), char(2)}) {
        for (size_t f = 0; f < m.area.size(); ++f) {
            if (group[f] != wave) continue;
            face[f] = static_cast<int>(s.area.size());
            s.area.push_back(m.area[f]);
            s.owner.push_back(local[m.owner[f]]);
            s.neighbour.push_back(m.neighbour[f] < 0 ? -1 : local[m.neighbour[f]]);
            s.patch.push_back(m.patch[f]);
            copy(m.normal, s.normal, f);
            copy(m.tangent1, s.tangent1, f);
            copy(m.tangent2, s.tangent2, f);
            copy(m.midpoint, s.midpoint, f);
            copy(m.delta, s.delta, f);
        }
        if (wave == 1) part.flux = static_cast<int>(s.area.size());
    }
    for (int i = 0; i < static_cast<int>(part.global.size()); ++i) {
        const int c = part.global[i];
        copy(m.centre, s.centre, c);
        s.volume.push_back(m.volume[c]);
        s.inverse.push_back(m.inverse[c]);
        s.inv_h.push_back(m.inv_h[c]);
        s.type.push_back(m.type[c]);
        if (i < adjacent)
            for (int j = m.offsets[c]; j < m.offsets[c+1]; ++j) s.faces.push_back(face[m.faces[j]]);
        s.offsets.push_back(static_cast<int>(s.faces.size()));
    }
    return part;
}
}
