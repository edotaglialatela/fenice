#include "fv/UnstructuredMesh.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace fv {
namespace {
using Tag = long long;
using Key = std::pair<int, int>;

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
    std::map<Key, int> boundary;
    std::vector<Polygon> cells;
    bool ungrouped = false;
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
                require(d >= 0 && d <= 2 && n <= remaining, "invalid block or unsupported dimension");
                remaining -= n;
                if (section == "$Nodes") {
                    require(kind == 0 || kind == 1, "invalid parametric flag");
                    for (int i = 0; i < n; ++i) {
                        int id = static_cast<int>(index.size());
                        require(index.emplace(r.tag(), id).second, "duplicate node");
                    }
                    for (int i = 0; i < n; ++i) {
                        double x = r.real(), y = r.real(), z = r.real();
                        require(p.z.empty() || z == p.z.front(), "expected constant z");
                        p.add(x, y, z);
                        for (int k = 0; k < d*kind; ++k) r.real();
                    }
                    continue;
                }
                require((d == 0 && kind == 15) || (d == 1 && kind == 1) ||
                        (d == 2 && (kind == 2 || kind == 3)), "unsupported element type " + std::to_string(kind));
                auto& g = groups[{d, entity}];
                if (d == 2 && g.empty()) ungrouped = true;
                for (int i = 0; i < n; ++i) {
                    require(elements.insert(r.tag()).second, "duplicate element");
                    Polygon cell;
                    for (int k = kind == 15 ? 1 : kind+1; k; --k) {
                        auto it = index.find(r.tag());
                        require(it != index.end(), "unknown node in element");
                        cell.v.push_back(it->second);
                    }
                    if (d == 1) {
                        require(g.size() == 1 && boundary.emplace(std::minmax(cell.v[0], cell.v[1]), g.front()).second,
                                "boundary needs one physical group and one line per edge");
                    } else if (d == 2) {
                        cell.measure(p);
                        cells.push_back(std::move(cell));
                    }
                }
            }
            require(!remaining, "incorrect block totals");
        } else {
            while (r.get<std::string>() != end) {}
            continue;
        }
        require(r.get<std::string>() == end, "expected " + end);
    }
    require(!cells.empty(), "no 2-D cells");
    if (ungrouped) std::cerr << "Warning: MSH cells without physical group\n";
    auto x = std::minmax_element(p.x.begin(), p.x.end());
    auto y = std::minmax_element(p.y.begin(), p.y.end());
    for (auto& c : cells)
        c.key = spread(c.x,*x.first,*x.second) | (spread(c.y,*y.first,*y.second) << 1);
    std::stable_sort(cells.begin(), cells.end(), [](const Polygon& a, const Polygon& b){ return a.key < b.key; });

    std::map<Key,int> edges;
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
        m.inv_h.push_back(perimeter/(4*c.volume));
    }
    for (auto& e : edges) {
        int f = e.second;
        if (m.neighbour[f] >= 0) continue;
        auto it = boundary.find(e.first);
        require(it != boundary.end(), "missing boundary line");
        auto name = labels.find({1,it->second});
        require(name != labels.end(), "missing boundary physical name");
        auto pos = std::find(m.names.begin(),m.names.end(),name->second);
        m.patch[f] = static_cast<int>(pos-m.names.begin());
        if (pos == m.names.end()) m.names.push_back(name->second);
        boundary.erase(it);
    }
    require(boundary.empty(), "line outside boundary");
    for (size_t f = 0; f < m.area.size(); ++f) {
        int a = m.owner[f], b = m.neighbour[f];
        m.delta.add(b < 0 ? 2*(m.midpoint.x[f]-m.centre.x[a]) : m.centre.x[b]-m.centre.x[a],
                    b < 0 ? 2*(m.midpoint.y[f]-m.centre.y[a]) : m.centre.y[b]-m.centre.y[a]);
    }
    return m;
}
}
