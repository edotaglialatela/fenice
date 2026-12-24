// Tiles of the adaptive engine: blocks of 2^k leaves a side whose convective and viscous terms the uniform solver's sweeps compute, gathered
// into a small row-major block and scattered back. The leaves are sorted by Morton key, so the leaves of a tile are one run of the list.
//
// A leaf is regular when every cell its fluxes read is a leaf of its own level (across a periodic side too), when neither it nor
// a leaf beside it is a band cell of the cut-cell wall (the wall replaces the fluxes of its faces), and with WENO5-Z when none of those cells is
// solid. A tile holds leaves this rank owns, at most a few of them irregular: the sweep passes over those as well, but their residual and the
// speeds of the faces between two of them are dropped. All irregular leaves, in a tile or not, stay on the face list, which keeps every face one
// of them reads: a face between a leaf kept by a tile and such a leaf is solved by both, with the same bits, so the scheme stays conservative.
#include "fv/CellFlux.hpp"
#include "fv/CellKey.hpp"
#include "fv/ParallelScan.hpp"
#include "fv/Profile.hpp"
#include "fv/Switches.hpp"

#include <algorithm>
#include <limits>
#include <mutex>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fv {

namespace {

// The edges of a tile, in cells: below these the cells beyond the sides cost what the face list costs (measured).
constexpr int kMaxEdge2 = 64, kMinEdge2 = 8;
constexpr int kMaxEdge3 = 32, kMinEdge3 = 8;
constexpr int kTilesPerThread = 4;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr State kBad = {kNaN, kNaN, kNaN, kNaN, kNaN};
constexpr int kMinRegular = 8;  // a tile may hold irregular leaves, less than 1 / 8 of it: the face list solves them again
constexpr int kMinShare = 10;   // no tiles on a level where they hold less than this fraction (1 / 10) of the leaves

// The block a tile is gathered into: its cells and `pad` more on each side of every axis.
struct BlockShape {
    int edge = 0, n = 0;       // cells of the tile and of the block along an axis
    std::vector<int> inner;    // the block position of the tile's leaves, in their order
    std::vector<int> ghost;    // the block position of the cells beyond its sides, in the order of the tile's ghost list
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

BlockShape make_shape(int dim, int edge, int pad, bool diagonal) {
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
    if (diagonal) each_edge_cell(dim, edge, [&](const int (&c)[3], int a, int sa, int b, int sb) {
        int g[3] = {c[0], c[1], c[2]};
        g[a] += sa ? 1 : -1;
        g[b] += sb ? 1 : -1;
        s.ghost.push_back(at(g[0], g[1], g[2]));
    });
    return s;
}

// The shapes of every edge, largest first. `diagonal`: with the cells next to the edges (viscous terms).
const std::vector<BlockShape>& shapes(int dim, int pad, bool diagonal) {
    static const auto make = [](int d, int p, bool diag) {
        std::vector<BlockShape> v;
        for (int e = d == 3 ? kMaxEdge3 : kMaxEdge2; e >= (d == 3 ? kMinEdge3 : kMinEdge2); e /= 2) v.push_back(make_shape(d, e, p, diag));
        return v;
    };
    static std::vector<BlockShape> all[2][2][2];   // built when first asked for
    static std::once_flag once[2][2][2];
    const int a = dim - 2, p = pad - 2, d = diagonal ? 1 : 0;
    std::call_once(once[a][p][d], [&] { all[a][p][d] = make(dim, pad, diagonal); });
    return all[a][p][d];
}

}   // namespace

bool CellFluxEngine::tiles_allowed() const {
    static const bool off = switch_on("FENICE_NO_FUSED");
    return use_tiles && !off && muscl_ && !fourth_flux && !fallback_on;
}

int CellFluxEngine::tiled_leaves(const CellMesh& m, int l) { return tiles_allowed() ? level_tiles(m, l).leaves : 0; }

int CellFluxEngine::partial_tiles(const CellMesh& m, int l) {
    if (!tiles_allowed()) return 0;
    const std::vector<LevelTiles::Tile>& tiles = level_tiles(m, l).tiles;
    return static_cast<int>(std::count_if(tiles.begin(), tiles.end(), [](const LevelTiles::Tile& t) { return t.partial; }));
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
    T.tiles.clear();
    T.in.clear();
    T.rest.clear();
    T.faces.clear();
    T.need.clear();
    T.cells.clear();
    T.leaves = 0;
    T.cost = 0;
    T.found = true;
    const int b = lown_b_[static_cast<size_t>(l)], e = lown_e_[static_cast<size_t>(l)], n = e - b;
    T.begin = b;
    T.level = l;
    const int pad = six_cell_stencil() ? 3 : 2;
    const std::vector<BlockShape>& shape = shapes(dim_, pad, phys_.ns != nullptr);
    if (n < static_cast<int>(shape.back().inner.size())) return;
    const int lb = m.level_begin[l], le = m.level_begin[l + 1];
    const bool no_solid = pad == 3 && !solid_.empty();
    const auto band = [&](int c) { return !leaf_cut_.empty() && leaf_cut_[static_cast<size_t>(c)] >= 0; };
    const auto solid = [&](int c) { return no_solid && solid_[static_cast<size_t>(c)]; };
    const auto beside = [&](int c, int s) { return nbr_[static_cast<size_t>(ns_) * c + s]; };
    std::vector<int>& run = tile_run_;   // the number of regular leaves before this one
    run.resize(static_cast<size_t>(n) + 1);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = b; c < e; ++c) {
        bool ok = !band(c) && !solid(c);
        for (int s = 0; s < ns_ && ok; ++s) {
            int g = c;
            for (int d = 1; d <= pad && ok; ++d) {
                g = beside(g, s);
                ok = g >= lb && g < le && !solid(g) && !(d == 1 && band(g));
            }
        }
        if (phys_.ns)   // the velocity gradients of a cell beside the tile read the cells beside that one
            for (int s = 0; s < ns_ && ok; ++s)
                for (int t = (s / 2 + 1) * 2; t < ns_ && ok; ++t) {
                    const int g = beside(beside(c, s), t);
                    ok = g >= lb && g < le;
                }
        run[static_cast<size_t>(c - b)] = ok ? 1 : 0;
    }
    for (int c = 0, sum = 0; c <= n; ++c) {
        const int one = c < n ? run[static_cast<size_t>(c)] : 0;
        run[static_cast<size_t>(c)] = sum;
        sum += one;
    }
    const auto regular = [&](int c, int count) { return run[static_cast<size_t>(c - b + count)] - run[static_cast<size_t>(c - b)]; };
    T.in.assign(static_cast<size_t>(n), 0);
    // no tile larger than a quarter of a thread's leaves, so that the threads finish together
    int threads = 1;
#ifdef _OPENMP
    if (n >= kOmpMinWork) threads = omp_get_max_threads();
#endif
    size_t largest = 0;
    while (largest + 1 < shape.size() && static_cast<long long>(shape[largest].inner.size()) * kTilesPerThread * threads > n) ++largest;
    for (int c = b; c < e;) {
        size_t s = largest;
        for (; s < shape.size(); ++s) {
            const int mask = shape[s].edge - 1, count = static_cast<int>(shape[s].inner.size());
            if (c + count > e || (m.ci[c] & mask) || (m.cj[c] & mask) || (dim_ == 3 && (m.ck[c] & mask))) continue;
            const int z = c + count - 1;   // (sorted distinct keys: the block is whole when its last cell is where it should be)
            if (m.ci[z] == m.ci[c] + mask && m.cj[z] == m.cj[c] + mask && (dim_ == 2 || m.ck[z] == m.ck[c] + mask) &&
                (count - regular(c, count)) * kMinRegular < count) break;
        }
        if (s == shape.size()) {
            ++c;
            continue;
        }
        const int count = static_cast<int>(shape[s].inner.size());
        const int kept = regular(c, count);
        T.tiles.push_back({c, static_cast<int>(s), 0, static_cast<size_t>(0), kept < count});
        for (int q = c; q < c + count; ++q) T.in[static_cast<size_t>(q - b)] = static_cast<char>(regular(q, 1));
        T.leaves += kept;
        c += count;
    }
    if (static_cast<long long>(T.leaves) * kMinShare < n) {   // too few to pay for the lists below
        T.tiles.clear();
        T.leaves = 0;
        T.in.clear();
        return;
    }
    size_t total = 0;
    for (LevelTiles::Tile& t : T.tiles) {
        const BlockShape& s = shape[static_cast<size_t>(t.shape)];
        t.ghosts = total;
        total += s.ghost.size();
        const long long cost = static_cast<long long>(2 * s.inner.size() + s.ghost.size());   // (measured: a cell beyond the sides costs half a cell)
        t.middle = T.cost + cost / 2;
        T.cost += cost;
    }
    T.ghosts.resize(total);
    const int nt = static_cast<int>(T.tiles.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int t = 0; t < nt; ++t) {
        const LevelTiles::Tile& tile = T.tiles[static_cast<size_t>(t)];
        const int edge = shape[static_cast<size_t>(tile.shape)].edge;
        size_t g = tile.ghosts;
        const auto leaf_here = [&](int code) { return code >= lb && code < le; };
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
                            leaf = leaf < 0 || leaf_here(next) ? next : ~leaf;
                            T.ghosts[g++] = leaf;
                        }
                    }
        if (phys_.ns) each_edge_cell(dim_, edge, [&](const int (&c)[3], int a, int sa, int o, int so) {
            const int leaf = tile.first + static_cast<int>(cell_key(dim_, c[0], c[1], c[2])), one = beside(leaf, 2 * a + sa);
            const int two = leaf_here(one) ? beside(one, 2 * o + so) : -1;
            T.ghosts[g++] = leaf_here(two) ? two : ~leaf;
        });
    }
    collect_indices(b, e, [&](int c) { return !T.in[static_cast<size_t>(c - b)]; }, T.rest);
    // the faces left to the face list: those a leaf this rank advances outside the tiles reads
    const auto free = [&](int c) { return c >= b && c < e && !T.in[static_cast<size_t>(c - b)]; };
    for (const int f : lface_[static_cast<size_t>(l)]) {
        const CellFace& face = m.faces[static_cast<size_t>(f)];
        if (face.kind != CellFaceKind::Interior || free(face.left) || free(face.right)) T.faces.push_back(f);
    }
    if (phys_.ns) {   // the cells whose gradients those faces read
        std::vector<char>& read = tile_read_;
        read.assign(static_cast<size_t>(nleaf_), 0);
        for (const int f : T.faces) {
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            if (face.left >= 0) read[static_cast<size_t>(face.left)] = 1;
            if (face.right >= 0) read[static_cast<size_t>(face.right)] = 1;
        }
        for (const int c : vcells_[static_cast<size_t>(l)])
            if (read[static_cast<size_t>(c)]) T.cells.push_back(c);
    }
    tile_read_.assign(static_cast<size_t>(nleaf_) + vroot_.size() + interp_.size() + 1, 0);
    level_need(m, T.faces, T.need, tile_read_);
}

double CellFluxEngine::tile_fluxes(const CellMesh& m, const LevelTiles& T, int first, int last, Field* R) const {
    const Field& U = *us_;
    const int pad = six_cell_stencil() ? 3 : 2;
    const std::vector<BlockShape>& shape = shapes(dim_, pad, phys_.ns != nullptr);
    static const bool check = switch_on("FENICE_CHECK_HALO");
    thread_local Field Ub, Rb;
    thread_local std::vector<char> keep_cells;
    double s_max = 0.0;
    for (int t = first; t < last; ++t) {
        const LevelTiles::Tile& tile = T.tiles[static_cast<size_t>(t)];
        const BlockShape& s = shape[static_cast<size_t>(tile.shape)];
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
        const int count = static_cast<int>(s.inner.size()), ng = static_cast<int>(s.ghost.size());
        const State* const leaf = U.data() + tile.first;
        for (int q = 0; q < count; ++q) Ub[static_cast<size_t>(s.inner[static_cast<size_t>(q)])] = leaf[q];
        const int* const from = T.ghosts.data() + tile.ghosts;
        const char* keep = nullptr;
        if (tile.partial) {
            keep_cells.assign(cells, 0);
            const char* const in = T.in.data() + (tile.first - T.begin);
            for (int q = 0; q < count; ++q) keep_cells[static_cast<size_t>(s.inner[static_cast<size_t>(q)])] = in[q];
            keep = keep_cells.data();
            for (int q = 0; q < ng; ++q) {
                State& u = Ub[static_cast<size_t>(s.ghost[static_cast<size_t>(q)])];
                if (from[q] >= 0) u = U[static_cast<size_t>(from[q])];
                else if (!check) u = U[static_cast<size_t>(~from[q])];
            }
        } else {
            for (int q = 0; q < ng; ++q) Ub[static_cast<size_t>(s.ghost[static_cast<size_t>(q)])] = U[static_cast<size_t>(from[q])];
        }
        s_max = std::max(s_max, muscl_->block_residual(riemann_, Ub, block, Rb, keep));
        if (phys_.ns) {
            const int e = pad + s.edge;
            s_max = std::max(s_max, phys_.ns->viscous_residual_box(Ub, block, {{pad, pad, dim_ == 3 ? pad : 0}, {e, e, dim_ == 3 ? e : 1}, keep}, Rb));
        }
        if (!R) continue;
        State* const out = R->data() + (tile.first - T.begin);
        for (int q = 0; q < count; ++q) out[q] = Rb[static_cast<size_t>(s.inner[static_cast<size_t>(q)])];
    }
    return s_max;
}

void CellFluxEngine::poison_fluxes(const CellMesh& m, int l) {
    resize_work(F_, m.faces.size());
    for (const int f : lface_[static_cast<size_t>(l)]) F_[static_cast<size_t>(f)] = kBad;
    if (!phys_.ns) return;
    resize_work(Fv_, m.faces.size());
    for (const int f : lface_[static_cast<size_t>(l)]) Fv_[static_cast<size_t>(f)] = kBad;
    for (CellArray* a : {&su_, &sv_, &sw_, &sT_, &dudx_, &dudy_, &dudz_, &dvdx_, &dvdy_, &dvdz_, &dwdx_, &dwdy_, &dwdz_})
        for (const int c : vcells_[static_cast<size_t>(l)])
            if (!a->empty()) (*a)[static_cast<size_t>(c)] = kBad[0];
}

}   // namespace fv
