// Tiles: blocks of 2^k leaves a side whose convective and viscous terms the sweeps over a uniform mesh compute, gathered
// into a small row-major block and scattered back. The leaves are sorted by Morton key, so the leaves of a tile are one run of the list.
//
// A leaf is regular when every cell its fluxes read is a leaf of its own level (across a periodic side too), when neither it nor
// a leaf beside it is a band cell of the cut-cell wall (the wall replaces the fluxes of its faces), and with WENO5-Z when none of those cells is
// solid (fourth-order fluxes: no body). A tile holds leaves this rank owns, at most a few of them irregular: the sweep passes over those as well, but their residual and the
// speeds of the faces between two of them are dropped. All irregular leaves, in a tile or not, stay on the face list, which keeps every face one
// of them reads: a face between a leaf kept by a tile and such a leaf is solved by both, with the same bits, so the scheme stays conservative.
//
// Where the mesh has found the blocks (CellMesh::BlockRule) it holds no face inside them, and the tiles are cut from those. A body's wall is kept
// out of them by mark_wall (CellCut.cpp), and a wall that comes to one all the same is an error here.
#include "fv/CellFlux.hpp"
#include "DynamicLES.hpp"
#include "SchemesSimd.hpp"
#include "fv/CellKey.hpp"
#include "fv/ParallelScan.hpp"
#include "fv/Profile.hpp"
#include "fv/Switches.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fv {

namespace {

// The edges of a tile are those of the blocks (CellMesh::kMinBlock .. max_block): below, the cells beyond the sides cost what the face list costs
// (measured).
constexpr int kTilesPerThread = 4;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr State kBad = {kNaN, kNaN, kNaN, kNaN, kNaN};
const char* const kWallInBlocks = "The wall of the body came to leaves without faces, inside a regular block of the mesh: it travelled more than one finest cell in a step (lower the CFL number), or the blocks were not found again after it moved";

// The block a tile is gathered into: its cells and `pad` more on each side of every axis.
struct BlockShape {
    int edge = 0, n = 0;       // cells of the tile and of the block along an axis
    std::vector<int> inner;    // the block position of the tile's leaves, in their order
    std::vector<int> ghost;    // the block position of the cells beyond its sides, in the order of the tile's ghost list
    std::vector<std::array<int, 4>> way;   // fourth-order fluxes: a ghost cell as the tile's leaf nearest to it and the steps from there along x, y, z
};

// The cells of a tile along its edges (in 2-D its corners): f(cell, axis a, side of a, axis b > a, side of b); an edge cell of two edges twice.
template <class F>
void each_edge_cell(int dim, int edge, const F& f) {
    for (int a = 0; a < dim; ++a)
        for (int b = a + 1; b < dim; ++b)
            for (int s = 0; s < 4; ++s)
                for (int u = 0; u < (dim == 3 ? edge : 1); ++u) {
                    int c[3] = {0, 0, 0};
                    c[a] = (s & 1) ? edge - 1 : 0;
                    c[b] = (s & 2) ? edge - 1 : 0;
                    if (dim == 3) c[3 - a - b] = u;
                    f(c, a, s & 1, b, s >> 1);
                }
}

// What the flux of a leaf reads beside its own faces' lines of cells: nothing, the cells next to those beside it (viscous terms), or up to three cells
// along an axis at two in all along the others (fourth-order fluxes: the faces next to each face twice over; the viscous terms read less).
enum Reads { kStraight = 0, kDiagonal = 1, kFourth = 2 };

// Whether the fourth-order fluxes of a cell read the cell at (x, y, z) from it.
bool fourth_reads(int x, int y, int z) {
    const int d[3] = {std::abs(x), std::abs(y), std::abs(z)}, all = d[0] + d[1] + d[2];
    for (int a = 0; a < 3; ++a)
        if (d[a] <= 3 && all - d[a] <= 2) return true;
    return false;
}

// The same cells as steps from one to the next: {position in this list of the cell before, side}; entry 0 is the cell itself.
const std::vector<std::array<int, 2>>& fourth_steps(int dim) {
    static const auto make = [](int d) {
        std::vector<std::array<int, 2>> v{{0, 0}};
        std::vector<std::array<int, 3>> at{{0, 0, 0}};
        for (size_t k = 0; k < at.size(); ++k)
            for (int s = 0; s < 2 * d; ++s) {
                std::array<int, 3> n = at[k];
                n[static_cast<size_t>(s / 2)] += s % 2 ? 1 : -1;
                if (!fourth_reads(n[0], n[1], n[2]) || std::find(at.begin(), at.end(), n) != at.end()) continue;
                at.push_back(n);
                v.push_back({static_cast<int>(k), s});
            }
        return v;
    };
    static const std::vector<std::array<int, 2>> two = make(2), three = make(3);
    return dim == 3 ? three : two;
}

BlockShape make_shape(int dim, int edge, int pad, int reads) {
    BlockShape s;
    s.edge = edge;
    s.n = edge + 2 * pad;
    const auto at = [&](int i, int j, int k) { return ((dim == 3 ? k + pad : 0) * s.n + j + pad) * s.n + i + pad; };
    const int count = dim == 3 ? edge * edge * edge : edge * edge;
    for (int q = 0; q < count; ++q) {
        int i, j, k;
        cell_of_key(dim, static_cast<uint64_t>(q), i, j, k);
        s.inner.push_back(at(i, j, k));
    }
    if (reads == kFourth) {
        const int kz = dim == 3 ? pad : 0;
        const auto off = [&](int c) { return c < 0 ? c : std::max(c - (edge - 1), 0); };
        for (int k = -kz; k < (dim == 3 ? edge : 1) + kz; ++k)
            for (int j = -pad; j < edge + pad; ++j)
                for (int i = -pad; i < edge + pad; ++i) {
                    const int x = off(i), y = off(j), z = dim == 3 ? off(k) : 0;
                    if ((x == 0 && y == 0 && z == 0) || !fourth_reads(x, y, z)) continue;
                    s.ghost.push_back(at(i, j, k));
                    s.way.push_back({static_cast<int>(cell_key(dim, i - x, j - y, k - z)), x, y, z});
                }
        return s;
    }
    for (int a = 0; a < dim; ++a)
        for (int side = 0; side < 2; ++side)
            for (int v = 0; v < (dim == 3 ? edge : 1); ++v)
                for (int u = 0; u < edge; ++u)
                    for (int d = 1; d <= pad; ++d) {
                        int c[3] = {0, 0, 0};
                        c[a == 0 ? 1 : 0] = u;
                        if (dim == 3) c[a == 2 ? 1 : 2] = v;
                        c[a] = side == 0 ? -d : edge - 1 + d;
                        s.ghost.push_back(at(c[0], c[1], c[2]));
                    }
    if (reads == kDiagonal) each_edge_cell(dim, edge, [&](const int (&c)[3], int a, int sa, int b, int sb) {
        int g[3] = {c[0], c[1], c[2]};
        g[a] += sa ? 1 : -1;
        g[b] += sb ? 1 : -1;
        s.ghost.push_back(at(g[0], g[1], g[2]));
    });
    return s;
}

// The shapes of every edge, largest first.
const std::vector<BlockShape>& shapes(int dim, int pad, int reads) {
    static const auto make = [](int d, int p, int r) {
        std::vector<BlockShape> v;
        for (int e = CellMesh::max_block(d); e >= CellMesh::kMinBlock; e /= 2) v.push_back(make_shape(d, e, p, r));
        return v;
    };
    static std::vector<BlockShape> all[2][2][3];   // built when first asked for
    static std::once_flag once[2][2][3];
    const int a = dim - 2, p = pad - 2;
    std::call_once(once[a][p][reads], [&] { all[a][p][reads] = make(dim, pad, reads); });
    return all[a][p][reads];
}

}   // namespace

int CellFluxEngine::swept_sides(const BoundaryManager& bc, const MusclReconstruction* muscl) {
    int sides = 0;
    for (int s = 0; s < 6; ++s) {
        const BCType t = bc.type(static_cast<Face>(s));
        if (t != BCType::Periodic && t != BCType::NonReflecting && (!muscl || bc.params().boundary_order == 2)) sides |= 1 << s;
    }
    return sides;
}

int CellFluxEngine::plain_sides(const BoundaryManager& bc, const RiemannSolver& riemann) {
    int sides = 0;
    if (riemann.type() == RiemannType::LowMachHLLC)
        for (int s = 0; s < 6; ++s)
            if (bc.type(static_cast<Face>(s)) == BCType::NonReflecting) sides |= 1 << s;
    return sides;
}

int CellFluxEngine::apart_sides(const BoundaryManager& bc, const RiemannSolver& riemann, bool sst) {
    int sides = plain_sides(bc, riemann);
    for (int s = 0; s < 6 && sst; ++s)
        if (bc.type(static_cast<Face>(s)) != BCType::Periodic) sides |= 1 << s;
    return sides;
}

bool CellFluxEngine::plain_face(const CellMesh& m, const CellFace& f, int sides) const {
    for (const int c : {f.left, f.right}) {
        if (c < 0) continue;
        const size_t i = static_cast<size_t>(c);
        const int l = m.level[i], at[3] = {m.ci[i], m.cj[i], dim_ == 3 ? m.ck[i] : 0}, n[3] = {m.nx_at(l), m.ny_at(l), dim_ == 3 ? m.nz_at(l) : 1};
        for (int s = 0; s < ns_; ++s)
            if ((sides >> s & 1) && at[s / 2] == ((s & 1) ? n[s / 2] - 1 : 0)) return true;
    }
    return false;
}

bool CellFluxEngine::tiles_allowed() const {
    static const bool off = switch_on("FENICE_NO_FUSED");
    return use_tiles && !off && !fallback_on && !(phys_.sst && fourth_flux);
}

int CellFluxEngine::tiled_leaves(const CellMesh& m, int l) { return tiles_allowed() ? level_tiles(m, l).leaves : 0; }

int CellFluxEngine::partial_tiles(const CellMesh& m, int l) {
    if (!tiles_allowed()) return 0;
    const std::vector<LevelTiles::Tile>& tiles = level_tiles(m, l).tiles;
    return static_cast<int>(std::count_if(tiles.begin(), tiles.end(), [](const LevelTiles::Tile& t) { return t.partial; }));
}

int CellFluxEngine::side_tiles(const CellMesh& m, int l) {
    if (!tiles_allowed()) return 0;
    const std::vector<LevelTiles::Tile>& tiles = level_tiles(m, l).tiles;
    return static_cast<int>(std::count_if(tiles.begin(), tiles.end(), [](const LevelTiles::Tile& t) { return t.beyond; }));
}

CellFluxEngine::LevelTiles& CellFluxEngine::level_tiles(const CellMesh& m, int l) {
    if (tiles_.size() != static_cast<size_t>(m.max_level) + 1) tiles_.assign(static_cast<size_t>(m.max_level) + 1, {});
    LevelTiles& T = tiles_[static_cast<size_t>(l)];
    if (T.found && T.wall_moved && T.leaves > 0 && !leaf_cut_.empty()) {
        // the wall moved over the same leaves: the tiles hold unless its band came next to one
        const int b = T.begin, n = static_cast<int>(T.in.size());
        for (int c = m.level_begin[l]; c < m.level_begin[l + 1] && T.found; ++c) {
            if (leaf_cut_[static_cast<size_t>(c)] < 0) continue;
            const auto tiled = [&](int leaf) { return leaf >= b && leaf < b + n && T.in[static_cast<size_t>(leaf - b)]; };
            bool hit = tiled(c);
            for (int s = 0; s < ns_; ++s) hit = hit || tiled(nbr_[static_cast<size_t>(ns_) * c + s]);
            if (hit && m.block_rule.on()) throw std::runtime_error(kWallInBlocks);
            if (hit) T.found = false;
        }
    }
    T.wall_moved = false;
    if (!T.found) {
        ProfileScope profile(Section::AmrTiles);
        find_tiles(m, l, T);
    }
    return T;
}

void CellFluxEngine::find_tiles(const CellMesh& m, int l, LevelTiles& T) {
    T.outside.found = false;
    T.tiles.clear();
    T.in.clear();
    T.rest.clear();
    T.faces.clear();
    T.need.clear();
    T.cells.clear();
    T.model.clear();
    T.leaves = 0;
    T.cost = 0;
    T.found = true;
    const int b = lown_b_[static_cast<size_t>(l)], e = lown_e_[static_cast<size_t>(l)], n = e - b;
    T.begin = b;
    T.level = l;
    const int pad = six_cell_stencil() ? 3 : 2;
    const bool fourth = fourth_flux && !tnb_.empty();
    const std::vector<BlockShape>& shape = shapes(dim_, pad, fourth ? kFourth : (phys_.ns ? kDiagonal : kStraight));
    if (n < static_cast<int>(shape.back().inner.size())) return;
    const int lb = m.level_begin[l], le = m.level_begin[l + 1];
    const auto beside = [&](int c, int s) { return nbr_[static_cast<size_t>(ns_) * c + s]; };
    // Tiles no larger than a quarter of a thread's leaves, so that the threads finish together. What the tiles are does not show in the results.
    int threads = 1;
#ifdef _OPENMP
    if (n >= kOmpMinCellWork) threads = omp_get_max_threads();
#endif
    size_t largest = 0;
    while (largest + 1 < shape.size() && static_cast<long long>(shape[largest].inner.size()) * kTilesPerThread * threads > n) ++largest;
    T.in.resize(static_cast<size_t>(n));
    std::vector<CellBlock> found;
    const CellBlock *first = nullptr, *last = nullptr;
    const bool no_solid = pad == 3 && !solid_.empty();
    const int swept = swept_sides(), apart = apart_sides(bc_, riemann_, phys_.sst != nullptr);
    const auto band = [&](int c) { return !leaf_cut_.empty() && leaf_cut_[static_cast<size_t>(c)] >= 0; };
    const auto solid = [&](int c) { return no_solid && solid_[static_cast<size_t>(c)]; };
    if (m.block_rule.on()) {   // the mesh has found the blocks, and has no face inside them
        if (fourth || m.block_rule.reach < pad || (phys_.ns && !m.block_rule.diagonal)) throw std::logic_error("CellFluxEngine: the blocks of the mesh do not suit the reconstruction or the viscous terms");
        if (apart & ~m.block_rule.apart) throw std::logic_error("CellFluxEngine: the blocks of the mesh reach the leaves beside a side they should keep clear of");
        if (m.block_rule.sides & ~swept) throw std::logic_error("CellFluxEngine: the blocks of the mesh reach sides of the domain the sweeps cannot take");
        if (m.inner.size() != static_cast<size_t>(m.num_leaves())) throw std::logic_error("CellFluxEngine: the blocks of the mesh were not looked for after its rule was set");
        if (!leaf_cut_.empty() || no_solid) {   // the blocks must know the wall of the body as it is now (BlockRule::marks)
            int bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad) if (n >= kOmpMinCellWork)
            for (int c = b; c < e; ++c) {
                if (!m.inner[static_cast<size_t>(c)]) continue;
                bool ok = !band(c) && !solid(c);
                for (int s = 0; s < ns_ && ok; ++s)
                    for (int d = 1, g = c; d <= (no_solid ? pad : 1) && ok; ++d) {
                        g = beside(g, s);
                        if (g == -1) break;   // (a side of the domain)
                        ok = !solid(g) && !(d == 1 && band(g));
                    }
                bad += !ok;
            }
            if (bad > 0) throw std::runtime_error(kWallInBlocks);
        }
        first = m.blocks.data() + m.block_begin[static_cast<size_t>(l)];
        last = m.blocks.data() + m.block_begin[static_cast<size_t>(l) + 1];
        std::copy(m.inner.begin() + b, m.inner.begin() + e, T.in.begin());
    } else {
        std::vector<char>& regular = tile_read_;
        regular.resize(static_cast<size_t>(n));
        const std::vector<std::array<int, 2>>& steps = fourth_steps(dim_);
        if (fourth && (!leaf_cut_.empty() || no_solid)) throw std::logic_error("CellFluxEngine: no tiles with fourth-order fluxes and a body");
        // (a level that is whole: a leaf three cells from every side that is not periodic reads leaves alone)
        const int nl[3] = {m.nx_at(l), m.ny_at(l), dim_ == 3 ? m.nz_at(l) : 1};
        const bool full = fourth && static_cast<long long>(le - lb) == static_cast<long long>(nl[0]) * nl[1] * nl[2];
        const bool free[3] = {m.periodic_x, m.periodic_y, dim_ == 2 || m.periodic_z};
        const auto inside = [&](int c) {
            const int x[3] = {m.ci[static_cast<size_t>(c)], m.cj[static_cast<size_t>(c)], dim_ == 3 ? m.ck[static_cast<size_t>(c)] : 0};
            for (int a = 0; a < 3; ++a)
                if (!free[a] && (x[a] < 3 || x[a] >= nl[a] - 3)) return false;
            return true;
        };
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
        for (int c = b; c < e; ++c) {
            if (full && inside(c)) {
                regular[static_cast<size_t>(c - b)] = 1;
                continue;
            }
            if (fourth) {
                std::array<int, 256> at;   // (45 cells in 2-D, 171 in 3-D)
                at[0] = c;
                bool all = true;
                for (size_t q = 1; q < steps.size() && all; ++q) {
                    at[q] = beside(at[static_cast<size_t>(steps[q][0])], steps[q][1]);
                    all = at[q] >= lb && at[q] < le;
                }
                regular[static_cast<size_t>(c - b)] = all ? 1 : 0;
                continue;
            }
            bool ok = !band(c) && !solid(c);
            for (int s = 0; s < ns_ && ok; ++s) {
                int g = c;
                for (int d = 1; d <= pad && ok; ++d) {
                    g = beside(g, s);
                    if (g == -1 && !(apart >> s & 1) && d > ((swept >> s & 1) ? 0 : 1)) break;   // beyond a side of the domain: its ghost layers, the mirror of the leaves passed
                    ok = g >= lb && g < le && !solid(g) && !(d == 1 && band(g));
                }
            }
            if (phys_.ns)   // the velocity gradients of a cell beside the tile read the cells beside that one
                for (int s = 0; s < ns_ && ok; ++s)
                    for (int t = (s / 2 + 1) * 2; t < ns_ && ok && beside(c, s) != -1; ++t) {
                        const int g = beside(beside(c, s), t);
                        ok = g == -1 || (g >= lb && g < le);
                    }
            regular[static_cast<size_t>(c - b)] = ok ? 1 : 0;
        }
        m.choose_blocks(b, e, shape[largest].edge, regular, found, T.in.data());
        first = found.data();
        last = first + found.size();
    }
    if (first == last) {
        T.in.clear();
        return;
    }
    // (a block of the mesh larger than that is cut into tiles, runs of the leaf list too)
    for (const CellBlock* k = first; k != last; ++k) {
        size_t s = largest;
        while (shape[s].edge > k->edge) ++s;
        const int count = static_cast<int>(shape[s].inner.size());
        const int parts = (dim_ == 3 ? k->edge * k->edge * k->edge : k->edge * k->edge) / count;
        for (int q = 0; q < parts; ++q) {
            const int c = k->first + q * count;
            const char* const in = T.in.data() + (c - b);
            const int kept = static_cast<int>(std::count(in, in + count, char(1)));
            if (kept == 0) continue;
            T.tiles.push_back({c, static_cast<int>(s), 0, static_cast<size_t>(0), kept < count});
            T.leaves += kept;
        }
    }
    size_t total = 0;
    for (LevelTiles::Tile& t : T.tiles) {
        const BlockShape& s = shape[static_cast<size_t>(t.shape)];
        t.ghosts = total;
        total += s.ghost.size();
        long long cost = static_cast<long long>(2 * s.inner.size() + s.ghost.size());   // (measured: a cell beyond the sides costs half a cell)
        if (outside_body(T, t.first, static_cast<int>(s.inner.size())) == 0) cost = 1;   // (not swept)
        t.middle = T.cost + cost / 2;
        T.cost += cost;
    }
    T.ghosts.resize(total);
    const int nt = static_cast<int>(T.tiles.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int t = 0; t < nt; ++t) {
        const LevelTiles::Tile& tile = T.tiles[static_cast<size_t>(t)];
        const int edge = shape[static_cast<size_t>(tile.shape)].edge;
        size_t g = tile.ghosts;
        const auto leaf_here = [&](int code) { return code >= lb && code < le; };
        // the ghost layers 1 .. pad beyond the side `s` of the domain, which leaf `last` touches: the leaves inwards from it, or that leaf again
        // where the reconstruction replicates it (as the faces of the face list)
        const auto wall_code = [&](int last, int s, int layer) {
            if (!(swept >> s & 1)) return last;
            int leaf = last;
            for (int d = 1; d < layer; ++d) {
                leaf = beside(leaf, s ^ 1);
                if (!leaf_here(leaf)) return ~last;
            }
            return nleaf_ + 6 * leaf + s;
        };
        if (fourth) {   // (every cell on the way to one that a leaf kept by the tile reads is read by it too)
            for (const std::array<int, 4>& w : shape[static_cast<size_t>(tile.shape)].way) {
                int leaf = tile.first + w[0];
                for (int a = 0; a < dim_; ++a)
                    for (int d = std::abs(w[static_cast<size_t>(a) + 1]); d > 0 && leaf >= 0; --d) {
                        const int next = beside(leaf, 2 * a + (w[static_cast<size_t>(a) + 1] > 0 ? 1 : 0));
                        leaf = leaf_here(next) ? next : ~leaf;
                    }
                T.ghosts[g++] = leaf;
            }
            continue;
        }
        for (int a = 0; a < dim_; ++a)   // the order of make_shape
            for (int side = 0; side < 2; ++side)
                for (int v = 0; v < (dim_ == 3 ? edge : 1); ++v)
                    for (int u = 0; u < edge; ++u) {
                        int c[3] = {0, 0, 0};
                        c[a == 0 ? 1 : 0] = u;
                        if (dim_ == 3) c[a == 2 ? 1 : 2] = v;
                        c[a] = side == 0 ? 0 : edge - 1;
                        int leaf = tile.first + static_cast<int>(cell_key(dim_, c[0], c[1], c[2]));
                        for (int d = 1; d <= pad; ++d) {
                            const int next = leaf >= 0 ? beside(leaf, 2 * a + side) : leaf;
                            if (next == -1 && leaf >= 0) {
                                for (int layer = 1; d <= pad; ++d, ++layer) T.ghosts[g++] = wall_code(leaf, 2 * a + side, layer);
                                break;
                            }
                            leaf = leaf < 0 || leaf_here(next) ? next : ~leaf;
                            T.ghosts[g++] = leaf;
                        }
                    }
        if (phys_.ns) each_edge_cell(dim_, edge, [&](const int (&c)[3], int a, int sa, int o, int so) {
            const int leaf = tile.first + static_cast<int>(cell_key(dim_, c[0], c[1], c[2])), one = beside(leaf, 2 * a + sa), other = beside(leaf, 2 * o + so);
            const int two = leaf_here(one) ? beside(one, 2 * o + so) : kOutside;
            int code = leaf_here(two) ? two : ~leaf;
            // beyond a side of the domain, next to the tile along the other axis: the viscous ghost state of that leaf
            if (two == -1 && (swept >> (2 * o + so) & 1)) code = nleaf_ + 6 * one + 2 * o + so;
            else if (one == -1 && leaf_here(other) && (swept >> (2 * a + sa) & 1)) code = nleaf_ + 6 * other + 2 * a + sa;
            T.ghosts[g++] = code;
        });
    }
    T.wall_faces_of.clear();
    T.wall_faces.clear();
    T.wall_cells.clear();
    for (LevelTiles::Tile& tile : T.tiles) {
        const BlockShape& s = shape[static_cast<size_t>(tile.shape)];
        const int edge = s.edge;
        for (size_t q = 0; q < s.ghost.size() && !tile.beyond; ++q) tile.beyond = T.ghosts[tile.ghosts + q] >= nleaf_;
        if (!phys_.ns || !tile.beyond) continue;
        for (int side = 0; side < ns_; ++side) {
            const int a = side / 2;
            int c[3] = {0, 0, 0};
            c[a] = side % 2 ? edge - 1 : 0;
            if (!(swept >> side & 1) || beside(tile.first + static_cast<int>(cell_key(dim_, c[0], c[1], c[2])), side) != -1) continue;   // (the whole side is one of the domain, or none of it)
            tile.wall[static_cast<size_t>(side)] = static_cast<int>(T.wall_faces_of.size());
            for (int v = 0; v < (dim_ == 3 ? edge : 1); ++v)
                for (int u = 0; u < edge; ++u) {
                    c[a == 0 ? 1 : 0] = u;
                    if (dim_ == 3) c[a == 2 ? 1 : 2] = v;
                    const int leaf = tile.first + static_cast<int>(cell_key(dim_, c[0], c[1], c[2]));
                    const bool kept = T.in[static_cast<size_t>(leaf - b)] != 0;
                    const int f = kept ? m.side_face[static_cast<size_t>(m.side_ptr[static_cast<size_t>(ns_) * leaf + side])] : -1;
                    T.wall_faces_of.push_back(f);
                    if (!kept) continue;
                    T.wall_faces.push_back(f);
                    T.wall_cells.push_back(leaf);
                }
        }
    }
    std::sort(T.wall_cells.begin(), T.wall_cells.end());
    T.wall_cells.erase(std::unique(T.wall_cells.begin(), T.wall_cells.end()), T.wall_cells.end());
    collect_indices(b, e, [&](int c) { return !T.in[static_cast<size_t>(c - b)]; }, T.rest);
    // the faces left to the face list: those a leaf this rank advances outside the tiles reads
    const auto free = [&](int c) { return c >= b && c < e && !T.in[static_cast<size_t>(c - b)]; };
    for (const int f : lface_[static_cast<size_t>(l)]) {
        const CellFace& face = m.faces[static_cast<size_t>(f)];
        if (face.kind == CellFaceKind::CoarseFine || free(face.left) || free(face.right)) T.faces.push_back(f);
    }
    if (phys_.ns) {   // the cells whose gradients those faces read
        std::vector<char>& read = tile_read_;
        read.assign(static_cast<size_t>(nleaf_), 0);
        for (const int f : T.faces) {
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            if (face.left >= 0) read[static_cast<size_t>(face.left)] = 1;
            if (face.right >= 0) read[static_cast<size_t>(face.right)] = 1;
        }
        for (const int c : vcells_[static_cast<size_t>(l)]) {
            const bool model = phys_.sst && !(c >= b && c < e && T.in[static_cast<size_t>(c - b)]);
            if (read[static_cast<size_t>(c)] || model) T.cells.push_back(c);
            if (model) T.model.push_back(c);
        }
    }
    tile_read_.assign(static_cast<size_t>(nleaf_) + vroot_.size() + interp_.size() + 1, 0);
    level_need(m, T.faces, T.need, tile_read_);
}

// How many of the leaves first .. first + count - 1 that the tiles keep lie outside the body.
int CellFluxEngine::outside_body(const LevelTiles& T, int first, int count) const {
    const char* const in = T.in.data() + (first - T.begin);
    int n = 0;
    for (int q = 0; q < count; ++q) n += in[q] && !inside_body(first + q);
    return n;
}

// The residuals of rho k and rho omega in a block from the mass fluxes of its faces, as sst_fluxes and sst_gather make them.
namespace {
void sst_line(Limiter lim, bool second, const double* value, const double* g, const double* mass, int stride, double h, double area, int n, double* F) {
#ifdef FV_SIMD
    if (n >= 4 && detail::simd_available()) {
        detail::sst_line_simd(lim, second, value, g, mass, stride, h, area, n, F);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) {
        const double a = value[i - stride], b = value[i];
        double carried = mass[i] > 0.0 ? a : b;
        if (second) carried = mass[i] > 0.0 ? a + 0.5 * apply_limiter(lim, a - value[i - 2 * stride], b - a) : b - 0.5 * apply_limiter(lim, value[i + stride] - b, b - a);
        F[i] = (mass[i] * carried - 0.5 * (g[i - stride] + g[i]) * (b - a) / h) * area;
    }
}

void sst_block(Limiter lim, bool second, const Mesh& m, int pad, int edge, const double* const* value, const double* const* g, const double* const* mass, double* const* R) {
    const bool three = m.is3d();
    const size_t e = static_cast<size_t>(edge), planes = three ? e : 1;
    const double inv = 1.0 / m.cell_volume(), area[3] = {m.face_area(0), m.face_area(1), m.face_area(2)};
    const int row = m.nx, plane = m.nx * m.ny;
    thread_local std::vector<double> work;
    work.resize(e + 1 + 2 * e + 2 * e * e);
    for (int q = 0; q < 2; ++q) {
        double *fx = work.data(), *below = fx + e + 1, *above = below + e, *front = above + e, *back = front + e * e;
        const auto at = [&](size_t j, size_t k) { return m.cell(pad, pad + static_cast<int>(j), three ? pad + static_cast<int>(k) : 0); };
        const auto z_faces = [&](size_t k, double* F) {
            for (size_t j = 0; j < e; ++j) sst_line(lim, second, value[q] + at(j, k), g[q] + at(j, k), mass[2] + (k * e + j) * e, plane, m.dz, area[2], edge, F + j * e);
        };
        if (three) z_faces(0, front);
        for (size_t k = 0; k < planes; ++k) {
            if (three) z_faces(k + 1, back);
            const auto y_faces = [&](size_t j, double* F) { sst_line(lim, second, value[q] + at(j, k), g[q] + at(j, k), mass[1] + (k * (e + 1) + j) * e, row, m.dy, area[1], edge, F); };
            y_faces(0, below);
            for (size_t j = 0; j < e; ++j) {
                sst_line(lim, second, value[q] + at(j, k), g[q] + at(j, k), mass[0] + (k * e + j) * (e + 1), 1, m.dx, area[0], edge + 1, fx);
                y_faces(j + 1, above);
                double* const out = R[q] + at(j, k);
                if (three)
                    for (size_t i = 0; i < e; ++i) out[i] = (((0.0 - (fx[i + 1] - fx[i])) - (above[i] - below[i])) - (back[j * e + i] - front[j * e + i])) * inv;
                else
                    for (size_t i = 0; i < e; ++i) out[i] = ((0.0 - (fx[i + 1] - fx[i])) - (above[i] - below[i])) * inv;
                std::swap(below, above);
            }
            std::swap(front, back);
        }
    }
}
}   // namespace

double CellFluxEngine::tile_fluxes(const CellMesh& m, const LevelTiles& T, int first, int last, const double* u_target, Field* R) {
    const Field& U = *us_;
    const int pad = six_cell_stencil() ? 3 : 2;
    const bool fourth = fourth_flux && !tnb_.empty();
    const std::vector<BlockShape>& shape = shapes(dim_, pad, fourth ? kFourth : (phys_.ns ? kDiagonal : kStraight));
    static const bool check = switch_on("FENICE_CHECK_HALO");
    thread_local Field Ub, Rb;
    const bool dynamic = phys_.ns && phys_.ns->dynamic_model();
    thread_local std::vector<detail::Similarity> Sb;   // its similarity terms in the block
    thread_local std::vector<char> keep_cells;
    thread_local Field wall_flux;
    const bool sst = phys_.sst != nullptr;
    thread_local std::vector<double> scalars, mass, balance;   // the SST model: k, omega, mu_t and the two diffusivities in the block; the mass fluxes; the residuals
    double s_max = 0.0;
    for (int t = first; t < last; ++t) {
        const LevelTiles::Tile& tile = T.tiles[static_cast<size_t>(t)];
        const BlockShape& s = shape[static_cast<size_t>(tile.shape)];
        const int count = static_cast<int>(s.inner.size()), ng = static_cast<int>(s.ghost.size());
        State* const out = R ? R->data() + (tile.first - (residual_by_leaf ? 0 : T.begin)) : nullptr;
        // the body: a tile inside it has no fluxes, and of one with leaves on both sides of a wall those inside are dropped
        const int outside = has_body() || tile.partial ? outside_body(T, tile.first, count) : count;
        if (outside == 0) {
            if (out) std::fill(out, out + count, State{});
            for (int q = 0; q < count && sst; ++q) sst_R_[static_cast<size_t>(tile.first + q)] = {0.0, 0.0, 0.0};
            continue;
        }
        const bool some = outside < count;   // (the others: inside the body or left to the face list)
        Mesh block;
        block.nx = block.ny = s.n;
        block.nz = dim_ == 3 ? s.n : 1;
        block.dx = m.dx(T.level);
        block.dy = m.dy(T.level);
        if (dim_ == 3) block.dz = m.dz(T.level);
        const size_t cells = static_cast<size_t>(block.num_cells());
        if (Ub.size() < cells) {
            Ub.resize(cells);
            Rb.resize(cells);
        }
        if (check) std::fill(Ub.begin(), Ub.begin() + static_cast<std::ptrdiff_t>(cells), kBad);   // (a read of a cell the block does not hold shows)
        const State* const leaf = U.data() + tile.first;
        for (int q = 0; q < count; ++q) Ub[static_cast<size_t>(s.inner[static_cast<size_t>(q)])] = leaf[q];
        const int* const from = T.ghosts.data() + tile.ghosts;
        const char* keep = nullptr;
        const auto beyond = [&](int code) -> State {   // a leaf, or a ghost layer beyond a side of the domain (find_tiles)
            if (code < nleaf_) return U[static_cast<size_t>(code)];
            const int side = (code - nleaf_) % 6;
            return bc_.ghost_state(static_cast<Face>(side), U[static_cast<size_t>((code - nleaf_) / 6)], u_target[side]);
        };
        if (some) {
            keep_cells.assign(cells, 0);
            const char* const in = T.in.data() + (tile.first - T.begin);
            for (int q = 0; q < count; ++q) keep_cells[static_cast<size_t>(s.inner[static_cast<size_t>(q)])] = in[q] && !inside_body(tile.first + q);
            keep = keep_cells.data();
        }
        if (tile.partial || tile.beyond) {
            for (int q = 0; q < ng; ++q) {
                State& u = Ub[static_cast<size_t>(s.ghost[static_cast<size_t>(q)])];
                if (from[q] >= 0) u = beyond(from[q]);
                else if (!check) u = U[static_cast<size_t>(~from[q])];   // (nothing kept reads it)
            }
        } else {
            for (int q = 0; q < ng; ++q) Ub[static_cast<size_t>(s.ghost[static_cast<size_t>(q)])] = U[static_cast<size_t>(from[q])];
        }
        double* mass_of[3] = {nullptr, nullptr, nullptr};
        if (sst) {
            const size_t e = static_cast<size_t>(s.edge), faces = (e + 1) * e * (dim_ == 3 ? e : 1);
            mass.resize(3 * faces);
            for (size_t a = 0; a < 3; ++a) mass_of[a] = mass.data() + a * faces;
            scalars.resize(5 * cells);
            if (check) std::fill(scalars.begin(), scalars.end(), kNaN);
            const auto put = [&](int at, int c) {
                const std::array<double, 2>& kw = sst_kw_[static_cast<size_t>(c - sst_b_)];
                const std::array<double, 4>& eddy = sst_eddy_[static_cast<size_t>(c)];
                double* const v = scalars.data() + at;
                v[0] = kw[0];
                v[cells] = kw[1];
                v[2 * cells] = eddy[0];
                v[3 * cells] = eddy[1];
                v[4 * cells] = eddy[2];
            };
            for (int q = 0; q < count; ++q) put(s.inner[static_cast<size_t>(q)], tile.first + q);
            for (int q = 0; q < ng; ++q) put(s.ghost[static_cast<size_t>(q)], from[q] < 0 ? ~from[q] : from[q] >= nleaf_ ? (from[q] - nleaf_) / 6 : from[q]);   // (beyond a side: nothing kept reads it)
        }
        s_max = std::max(s_max, fourth ? muscl_->fourth_block_residual(riemann_, Ub, block, Rb, keep) : muscl_ ? muscl_->block_residual(riemann_, Ub, block, Rb, keep, sst ? mass_of : nullptr) : riemann_.block_residual(Ub, block, Rb, keep, sst ? mass_of : nullptr));
        if (phys_.ns) {
            const int e = pad + s.edge;
            SweepBox box{{pad, pad, dim_ == 3 ? pad : 0}, {e, e, dim_ == 3 ? e : 1}, keep};
            if (some) box.counted = keep;   // (the others' speed is viscous_speed's or sst_speed's, that inside the body counts nowhere)
            if (tile.beyond) {   // the sides of the domain: the diffusive ghost states, and the fluxes of its faces
                for (int q = 0; q < ng; ++q) {
                    if (from[q] < nleaf_) continue;
                    const Face side = static_cast<Face>((from[q] - nleaf_) % 6);
                    const State& u = U[static_cast<size_t>((from[q] - nleaf_) / 6)];
                    Ub[static_cast<size_t>(s.ghost[static_cast<size_t>(q)])] = dim_ == 3 ? bc_.viscous_ghost_3d(side, u) : bc_.viscous_ghost(side, u);
                }
                const size_t faces = static_cast<size_t>(dim_ == 3 ? s.edge * s.edge : s.edge);
                wall_flux.resize(6 * faces);
                for (size_t side = 0; side < 6; ++side) {
                    if (tile.wall[side] < 0) continue;
                    State* const f = wall_flux.data() + side * faces;
                    for (size_t q = 0; q < faces; ++q) {
                        const int face = T.wall_faces_of[static_cast<size_t>(tile.wall[side]) + q];
                        f[q] = face >= 0 ? Fv_[static_cast<size_t>(face)] : State{};
                    }
                    box.wall[side] = f;
                }
            }
            if (dynamic) {
                Sb.resize(cells);
                const detail::Similarity* const own = dynamic_->leaves.data();
                for (int q = 0; q < count; ++q) Sb[static_cast<size_t>(s.inner[static_cast<size_t>(q)])] = own[tile.first + q];
                for (int q = 0; q < ng; ++q) Sb[static_cast<size_t>(s.ghost[static_cast<size_t>(q)])] = own[from[q] >= 0 ? from[q] : ~from[q]];
                box.model = &dynamic_->model;
                box.similar = Sb.data();
            }
            if (sst) {
                box.eddy = scalars.data() + 2 * cells;
                box.eddy_heat = eos_.transport_law().thermal_conductivity(1.0, SstModel::kPrandtl);
            }
            s_max = std::max(s_max, phys_.ns->viscous_residual_box(Ub, block, box, Rb));
        }
        if (!out) continue;
        for (int q = 0; q < count; ++q) out[q] = some && inside_body(tile.first + q) ? State{} : Rb[static_cast<size_t>(s.inner[static_cast<size_t>(q)])];
        if (!sst) continue;
        balance.resize(2 * cells);
        double* const kw_out[2] = {balance.data(), balance.data() + cells};
        const double* const v = scalars.data();
        const double *const value[2] = {v, v + cells}, *const g[2] = {v + 3 * cells, v + 4 * cells};
        sst_block(muscl_ ? muscl_->limiter() : Limiter::Minmod, muscl_ != nullptr, block, pad, s.edge, value, g, mass_of, kw_out);
        for (int q = 0; q < count; ++q) {
            const int c = tile.first + q;
            const size_t at = static_cast<size_t>(s.inner[static_cast<size_t>(q)]);
            if (sst_solid(c)) sst_R_[static_cast<size_t>(c)] = {0.0, 0.0, 0.0};
            else sst_R_[static_cast<size_t>(c)] = {kw_out[0][at], kw_out[1][at], out[q][0]};
        }
    }
    return s_max;
}

void CellFluxEngine::poison_fluxes(const CellMesh& m, int l) {
    resize_work(F_, m.faces.size());
    for (const int f : lface_[static_cast<size_t>(l)]) F_[static_cast<size_t>(f)] = kBad;
    if (!phys_.ns) return;
    resize_work(Fv_, m.faces.size());
    for (const int f : lface_[static_cast<size_t>(l)]) Fv_[static_cast<size_t>(f)] = kBad;
    if (phys_.sst) {
        sst_setup(m);
        sst_flux_.resize(m.faces.size());
        for (const int f : lface_[static_cast<size_t>(l)]) sst_flux_[static_cast<size_t>(f)] = {kNaN, kNaN};
        std::fill(sst_eddy_.begin() + m.level_begin[l], sst_eddy_.begin() + m.level_begin[l + 1], std::array<double, 4>{kNaN, kNaN, kNaN, kNaN});
    }
    for (CellArray* a : {&su_, &sv_, &sw_, &sT_, &dudx_, &dudy_, &dudz_, &dvdx_, &dvdy_, &dvdz_, &dwdx_, &dwdy_, &dwdz_})
        if (!a->empty()) {
            for (const int c : vcells_[static_cast<size_t>(l)]) (*a)[static_cast<size_t>(c)] = kBad[0];
            std::fill(a->begin() + m.level_begin[l], a->begin() + m.level_begin[l + 1], kBad[0]);
        }
}

}   // namespace fv
