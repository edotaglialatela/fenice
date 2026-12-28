#include "fv/CellRemesh.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "fv/MemoryBytes.hpp"
#include "fv/ParallelScan.hpp"

namespace fv {

namespace {

// A vector whose resize leaves the new elements uninitialised: the scratch arrays below are written completely by the parallel loops
// that follow, so the threads touch the pages instead of one thread clearing them first.
template <class T>
struct UninitAlloc : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = UninitAlloc<U>;
    };
    using std::allocator<T>::allocator;
    template <class U>
    void construct(U* p) const noexcept {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) const {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};
template <class T>
using UVec = std::vector<T, UninitAlloc<T>>;

// The cells of one level of the hierarchy: the leaves of that level and the split ancestors of the deeper leaves (whose
// value is the mean of their 2^D children), sorted by Morton key. A cell at level l exists wherever a leaf of level >= l
// lies; coarser leaves are not cells of this level. A level without split cells is read from the mesh itself (`leaves`).
struct LevelCells {
    int n = 0;
    const uint64_t* key = nullptr;   // morton_key(i, j) (3-D: morton_key3(i, j, k)), ascending
    const int *ci = nullptr, *cj = nullptr, *ck = nullptr;   // ck: 3-D only
    const State* val = nullptr;      // conservative state
    const CellMesh* leaves = nullptr;   // set: the cells are the leaves of level l from `first` on, and the mesh finds them
    int l = 0, first = 0;
    UVec<int> leaf;                  // otherwise: leaf index, -1 for a split cell
    // the arrays of a level with split cells
    UVec<uint64_t> own_key;
    UVec<int> own_i, own_j, own_k;
    UVec<State> own_val;
    // dense table over the bounding box of the cells (i0, j0, k0, w, h, d) -> cell (-1: none), when the box is small enough; else empty
    UVec<int> grid;
    int box[6] = {0, 0, 0, 0, 0, 0};
    int dim = 2;
    // the quantities the tests look at, per cell (the same cons_to_prim as the pair test would do)
    UVec<double> rho, p, speed;

    int find(int i, int j, int kk = 0) const {
        if (leaves) {
            const int c = leaves->find(l, i, j, kk);
            return c < 0 ? -1 : c - first;
        }
        if (!grid.empty()) {
            const int a = i - box[0], b = j - box[1], c = kk - box[2];
            if (a < 0 || a >= box[3] || b < 0 || b >= box[4] || c < 0 || c >= box[5]) return -1;
            return grid[(static_cast<size_t>(c) * box[4] + b) * box[3] + a];
        }
        const uint64_t k = dim == 3 ? morton_key3(static_cast<uint32_t>(i), static_cast<uint32_t>(j), static_cast<uint32_t>(kk))
                                    : morton_key(static_cast<uint32_t>(i), static_cast<uint32_t>(j));
        const auto it = std::lower_bound(key, key + n, k);
        return (it != key + n && *it == k) ? static_cast<int>(it - key) : -1;
    }
    int leaf_of(int c) const { return leaves ? first + c : leaf[static_cast<size_t>(c)]; }
    void read_own() {
        key = own_key.data();
        ci = own_i.data();
        cj = own_j.data();
        ck = own_k.data();
        val = own_val.data();
    }
};

// The dense table of the cells of a level with split cells.
void table_of(LevelCells& L) {
    const int n = L.n;
    const bool d3 = L.dim == 3;
    // the bounding box of the level's cells (a rank's region covers a part of the domain only)
    int lo[3] = {0, 0, 0}, hi[3] = {-1, -1, -1};
#pragma omp parallel if (n >= kOmpMinWork)
    {   // (thread-local extremes, merged in a critical section: MSVC's OpenMP 2.0 has no min / max reductions)
        int tlo[3] = {1 << 30, 1 << 30, 1 << 30}, thi[3] = {-1, -1, -1};
#pragma omp for schedule(static)
        for (int c = 0; c < n; ++c) {
            const int x[3] = {L.ci[c], L.cj[c], d3 ? L.ck[c] : 0};
            for (int a = 0; a < 3; ++a) {
                tlo[a] = std::min(tlo[a], x[a]);
                thi[a] = std::max(thi[a], x[a]);
            }
        }
#pragma omp critical(indicator_bbox)
        for (int a = 0; a < 3; ++a) {
            if (tlo[a] <= thi[a]) {
                lo[a] = hi[a] < 0 ? tlo[a] : std::min(lo[a], tlo[a]);
                hi[a] = std::max(hi[a], thi[a]);
            }
        }
    }
    const int bw = hi[0] - lo[0] + 1, bh = hi[1] - lo[1] + 1, bd = hi[2] - lo[2] + 1;
    const long long cells = static_cast<long long>(bw) * bh * bd;
    if (n > 0 && cells <= 4ll * n + 65536) {
        const int ncell = static_cast<int>(cells);
        const int bx[6] = {lo[0], lo[1], lo[2], bw, bh, bd};
        for (int a = 0; a < 6; ++a) L.box[a] = bx[a];
        L.grid.resize(static_cast<size_t>(ncell));
#pragma omp parallel for schedule(static) if (ncell >= kOmpMinWork)
        for (int k = 0; k < ncell; ++k) L.grid[k] = -1;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = 0; c < n; ++c)
            L.grid[(static_cast<size_t>((d3 ? L.ck[c] : 0) - lo[2]) * bh + (L.cj[c] - lo[1])) * bw + (L.ci[c] - lo[0])] = c;
    }
}

}   // namespace

void CellIndicator::diffuse(std::vector<double>& xi, const std::vector<std::array<int, 2>>& interfaces) const {
    std::vector<double> add(xi.size());
    for (int it = 0; it < diffusion; ++it) {
        std::fill(add.begin(), add.end(), 0.0);
        for (const std::array<int, 2>& f : interfaces) {
            const int a = f[0], b = f[1];
            if (b < 0) {   // one cell of this level against a coarser leaf: the cell decides, only it receives
                if (xi[a] > diffusion_trigger) add[a] += diffusion_coeff;
            } else if (xi[a] > diffusion_trigger || xi[b] > diffusion_trigger) {
                add[a] += diffusion_coeff;
                add[b] += diffusion_coeff;
            }
        }
        for (size_t c = 0; c < xi.size(); ++c) xi[c] += add[c];
    }
}

void CellIndicator::diffuse_cells(std::vector<double>& xi, const int* nbr, int sides) const {
    const int n = static_cast<int>(xi.size());
    std::vector<double> add(xi.size());
    for (int it = 0; it < diffusion; ++it) {
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
        for (int c = 0; c < n; ++c) {
            double a = 0.0;
            for (int s = 0; s < sides; ++s) {
                const int b = nbr[static_cast<size_t>(sides) * c + s];
                if (b == -2) continue;
                // a same-level pair counts for both cells if either is above the trigger; a cell against a coarser leaf only
                // for itself. Every addend is the same number, so the order of the sum cannot change its value.
                if (b == -1 ? xi[c] > diffusion_trigger : (xi[c] > diffusion_trigger || xi[b] > diffusion_trigger))
                    a += diffusion_coeff;
            }
            add[c] = a;
        }
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = 0; c < n; ++c) xi[c] += add[c];
    }
}

CellIndicator::Result CellIndicator::evaluate(const CellMesh& m, const Field& U, const EOS& eos) const {
    const int N = m.num_leaves(), M = m.max_level;
    const bool d3 = m.dim == 3;
    const int nch = d3 ? 8 : 4, shift = d3 ? 3 : 2, ns = d3 ? 6 : 4;
    if (static_cast<int>(m.leaf_keys().size()) != N || static_cast<int>(U.size()) != N) throw std::invalid_argument("CellIndicator::evaluate: a mesh with its lookups and one state per leaf");
    // 1) the cells of every level, finest first
    std::vector<LevelCells> lev(static_cast<size_t>(M) + 1);
    for (int l = M; l >= 0; --l) {
        LevelCells& L = lev[static_cast<size_t>(l)];
        // parents of the cells one level down (sorted, each preceded by its four children there)
        UVec<uint64_t> pkey;
        UVec<State> pval;
        UVec<int> pi, pj, pk;
        if (l < M) {
            const LevelCells& D = lev[static_cast<size_t>(l) + 1];
            // On a whole mesh the cells one level down come in groups of 2^D consecutive siblings. On a partial one (the leaves
            // a rank needs for its own indicator) a group may be incomplete at the edge: it makes no parent.
            bool whole = D.n % nch == 0;
            for (int q = 0; whole && q < D.n / nch; ++q) whole = (D.key[nch * q] >> shift) == (D.key[nch * q + nch - 1] >> shift);
            std::vector<int> first;   // first cell of every complete group (partial mesh only)
            if (!whole)
                for (int c = 0; c < D.n;) {
                    int e = c + 1;
                    while (e < D.n && (D.key[e] >> shift) == (D.key[c] >> shift)) ++e;
                    if (e - c == nch) first.push_back(c);
                    c = e;
                }
            const int np = whole ? D.n / nch : static_cast<int>(first.size());
            pkey.resize(static_cast<size_t>(np));
            pi.resize(static_cast<size_t>(np));
            pj.resize(static_cast<size_t>(np));
            if (d3) pk.resize(static_cast<size_t>(np));
            pval.resize(static_cast<size_t>(np));
#pragma omp parallel for schedule(static) if (np >= kOmpMinCellWork)
            for (int q = 0; q < np; ++q) {   // 2^D consecutive children share a parent
                const int c = whole ? nch * q : first[static_cast<size_t>(q)];
                pkey[q] = D.key[c] >> shift;
                pi[q] = D.ci[c] >> 1;
                pj[q] = D.cj[c] >> 1;
                State s;
                if (!d3) {
                    for (int k = 0; k < kNVar; ++k)
                        s[k] = ((D.val[c][k] + D.val[c + 1][k]) + (D.val[c + 2][k] + D.val[c + 3][k])) * 0.25;
                } else {   // each z-plane as in 2-D, then the two planes (the order of CellMesh's merge)
                    pk[q] = D.ck[c] >> 1;
                    for (int k = 0; k < kNVar; ++k)
                        s[k] = (((D.val[c][k] + D.val[c + 1][k]) + (D.val[c + 2][k] + D.val[c + 3][k])) +
                                ((D.val[c + 4][k] + D.val[c + 5][k]) + (D.val[c + 6][k] + D.val[c + 7][k]))) *
                               0.125;
                }
                pval[q] = s;
            }
        }
        const int la = m.level_begin[l], na = m.level_begin[l + 1] - la, nb = static_cast<int>(pkey.size()), n = na + nb;
        L.n = n;
        L.l = l;
        L.dim = m.dim;
        const uint64_t* lkey = m.leaf_keys().data() + la;
        if (nb == 0) {   // the leaves of the level are its cells
            L.leaves = &m;
            L.first = la;
            L.key = lkey;
            L.ci = m.ci.data() + la;
            L.cj = m.cj.data() + la;
            L.ck = d3 ? m.ck.data() + la : nullptr;
            L.val = U.data() + la;
        } else {
            // merge with the leaves of level l (already in Morton order in the leaf arrays): the sources of the cells in order,
            // leaf a >= 0 or parent -1 - b (distinct keys)
            UVec<int> sa(static_cast<size_t>(na)), sb(static_cast<size_t>(nb)), src(static_cast<size_t>(n));
#pragma omp parallel for schedule(static) if (na >= kOmpMinWork)
            for (int a = 0; a < na; ++a) sa[a] = a;
#pragma omp parallel for schedule(static) if (nb >= kOmpMinWork)
            for (int b = 0; b < nb; ++b) sb[b] = -1 - b;
            const auto key_of = [&](int x) { return x >= 0 ? lkey[x] : pkey[-1 - x]; };
            parallel_merge(sa.data(), na, sb.data(), nb, src.data(), [&](int x, int y) { return key_of(x) < key_of(y); });
            L.own_key.resize(static_cast<size_t>(n));
            L.own_i.resize(static_cast<size_t>(n));
            L.own_j.resize(static_cast<size_t>(n));
            if (d3) L.own_k.resize(static_cast<size_t>(n));
            L.own_val.resize(static_cast<size_t>(n));
            L.leaf.resize(static_cast<size_t>(n));
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
            for (int k = 0; k < n; ++k) {
                const int x = src[k];
                L.own_key[k] = key_of(x);
                if (x >= 0) {
                    L.own_i[k] = m.ci[la + x];
                    L.own_j[k] = m.cj[la + x];
                    if (d3) L.own_k[k] = m.ck[la + x];
                    L.own_val[k] = U[la + x];
                    L.leaf[k] = la + x;
                } else {
                    L.own_i[k] = pi[-1 - x];
                    L.own_j[k] = pj[-1 - x];
                    if (d3) L.own_k[k] = pk[-1 - x];
                    L.own_val[k] = pval[-1 - x];
                    L.leaf[k] = -1;
                }
            }
            L.read_own();
            table_of(L);
        }
        L.rho.resize(static_cast<size_t>(n));
        L.p.resize(static_cast<size_t>(n));
        L.speed.resize(static_cast<size_t>(n));
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
        for (int c = 0; c < n; ++c) {
            L.rho[c] = L.val[c][0];
            if (use_pressure || use_velocity) {
                const State w = eos.cons_to_prim(L.val[c]);
                L.p[c] = w[3];
                L.speed[c] = std::sqrt(w[1] * w[1] + w[2] * w[2] + w[4] * w[4]);
            }
        }
    }
    // the cell of a coarser leaf covering a position of level l: (level, cell index), or level -1
    const auto coarser_leaf = [&](int l, int i, int j, int z, int& kl) {
        for (int k = l - 1; k >= 0; --k) {
            i >>= 1;
            j >>= 1;
            z >>= 1;
            const LevelCells& K = lev[static_cast<size_t>(k)];
            const int idx = K.find(i, j, z);
            if (idx >= 0 && K.leaf_of(idx) >= 0) {
                kl = k;
                return idx;
            }
        }
        kl = -1;
        return -1;
    };
    // 2) xi of every level
    // the cell of level l across side s of cell c: false at an edge of the domain that is not periodic
    const auto across = [&](const LevelCells& L, int l, int c, int s, int& i, int& j, int& z) {
        const int NX = m.nx_at(l), NY = m.ny_at(l), NZ = m.nz_at(l);
        i = L.ci[c] + (s == 1 ? 1 : (s == 0 ? -1 : 0));
        j = L.cj[c] + (s == 3 ? 1 : (s == 2 ? -1 : 0));
        z = d3 ? L.ck[c] + (s == 5 ? 1 : (s == 4 ? -1 : 0)) : 0;
        if (i < 0 || i >= NX) {
            if (!m.periodic_x) return false;
            i = (i + NX) % NX;
        }
        if (j < 0 || j >= NY) {
            if (!m.periodic_y) return false;
            j = (j + NY) % NY;
        }
        if (z < 0 || z >= NZ) {
            if (!m.periodic_z) return false;
            z = (z + NZ) % NZ;
        }
        return true;
    };
    // The join test reads the parent xi with a criterion join_band times smaller (a dead band against the refine test: a flow whose
    // variation sits at the criterion would otherwise be joined and refined again every few remeshes): both xi come from one pass over the faces.
    std::vector<std::vector<double>> xi(static_cast<size_t>(M) + 1), xij(static_cast<size_t>(M));   // parents live at levels 0..M-1
    const double join_criterion = criterion * join_band;
    for (int l = 0; l <= M; ++l) {
        const LevelCells& L = lev[static_cast<size_t>(l)];
        const int n = L.n;
        const bool joins = l < M;
        std::vector<double>& x = xi[static_cast<size_t>(l)];
        x.assign(static_cast<size_t>(n), 0.0);
        if (joins) xij[static_cast<size_t>(l)].assign(static_cast<size_t>(n), 0.0);
        double* xj = joins ? xij[static_cast<size_t>(l)].data() : nullptr;
        // per cell and side: the same-level cell across it (>= 0), -1 against a coarser leaf, -2 at an edge
        UVec<int> nbr(static_cast<size_t>(ns) * n);   // (set to -2 in the loop below)
        const auto test = [&](double ca, double cb, double floor_value, bool& refine, bool& keep) {
            double vmin = std::min(std::abs(ca), std::abs(cb));
            if (vmin < value_floor) vmin = floor_value;
            const double variation = std::abs(cb - ca) / vmin;
            refine = refine || variation >= criterion;
            keep = keep || variation >= join_criterion;
        };
        const auto flag = [&](const LevelCells& A, int ia, const LevelCells& B, int ib, bool& refine, bool& keep) {
            if (use_density) test(A.rho[ia], B.rho[ib], value_floor, refine, keep);
            if (use_pressure) test(A.p[ia], B.p[ib], value_floor, refine, keep);
            if (use_velocity) test(A.speed[ia], B.speed[ib], velocity_floor, refine, keep);
        };
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
        for (int c = 0; c < n; ++c) {
            bool refine = false, keep = !joins;   // (keep: against joining the children of a parent; not asked for at the finest level)
            for (int s = 0; s < ns; ++s) {
                int& across_side = nbr[static_cast<size_t>(ns) * c + s];
                across_side = -2;
                int i, j, z;
                if (!across(L, l, c, s, i, j, z)) continue;
                const int nb = L.find(i, j, z);
                if (nb >= 0) {
                    across_side = nb;
                    if (!refine || !keep) flag(L, c, L, nb, refine, keep);
                } else {
                    int kl;
                    const int idx = coarser_leaf(l, i, j, z, kl);
                    if (idx < 0) continue;   // cannot happen in a complete tree
                    across_side = -1;
                    if (!refine || !keep) flag(L, c, lev[static_cast<size_t>(kl)], idx, refine, keep);
                }
            }
            if (refine) x[static_cast<size_t>(c)] = 1.0;
            if (joins && keep) xj[c] = 1.0;
        }
        diffuse_cells(x, nbr.data(), ns);
        if (joins) diffuse_cells(xij[static_cast<size_t>(l)], nbr.data(), ns);
    }
    // 3) per leaf: its own xi, and the xi of its parent at the parent level
    Result r;
    r.xi.assign(static_cast<size_t>(N), 0.0);
    r.xi_parent.assign(static_cast<size_t>(N), 1e300);
#pragma omp parallel for schedule(static) if (N >= kOmpMinWork)
    for (int c = 0; c < N; ++c) {
        const int l = m.level[c];
        const LevelCells& L = lev[static_cast<size_t>(l)];
        // (a leaf at the edge of a partial mesh may have no parent cell: its values are not used)
        const int own = L.find(m.ci[c], m.cj[c], d3 ? m.ck[c] : 0);
        r.xi[c] = own >= 0 ? xi[static_cast<size_t>(l)][static_cast<size_t>(own)] : 0.0;
        if (l > 0) {
            const LevelCells& P = lev[static_cast<size_t>(l) - 1];
            const int par = P.find(m.ci[c] >> 1, m.cj[c] >> 1, d3 ? m.ck[c] >> 1 : 0);
            if (par >= 0) r.xi_parent[c] = xij[static_cast<size_t>(l) - 1][static_cast<size_t>(par)];
        }
    }
    return r;
}

std::vector<double> CellIndicator::xi(const CellMesh& m, const Field& U, const EOS& eos) const {
    return evaluate(m, U, eos).xi;
}

namespace {

// every leaf under the cell (t, i, j) of the whole mesh m (the leaf covering it, or the leaves of the cells it is split into)
void mark_cell(const CellMesh& m, int t, int i, int j, std::vector<char>& need) {
    const int c = m.covering(t, i, j);
    if (c >= 0) {
        need[static_cast<size_t>(c)] = 1;
        return;
    }
    for (int q = 0; q < 4; ++q) mark_cell(m, t + 1, 2 * i + (q & 1), 2 * j + (q >> 1), need);
}

// One line of a box (n cells, `st` apart) dilated by r: out = 1 where a set cell of `in` lies within r (around the line when it wraps),
// by the distances to the nearest set cell before and after each cell (two passes, whatever r)
void dilate_line(const char* in, char* out, int n, size_t st, int r, bool wrap, std::vector<long long>& before) {
    constexpr long long kFar = 1LL << 40;
    before.resize(static_cast<size_t>(n));
    long long last = -kFar;
    if (wrap)
        for (int i = n - 1; i >= 0; --i)
            if (in[static_cast<size_t>(i) * st]) {
                last = static_cast<long long>(i) - n;
                break;
            }
    for (int i = 0; i < n; ++i) {
        if (in[static_cast<size_t>(i) * st]) last = i;
        before[static_cast<size_t>(i)] = i - last;
    }
    long long next = kFar;
    if (wrap)
        for (int i = 0; i < n; ++i)
            if (in[static_cast<size_t>(i) * st]) {
                next = static_cast<long long>(i) + n;
                break;
            }
    for (int i = n - 1; i >= 0; --i) {
        if (in[static_cast<size_t>(i) * st]) next = i;
        out[static_cast<size_t>(i) * st] = std::min(before[static_cast<size_t>(i)], next - i) <= r ? 1 : 0;
    }
}

}   // namespace

CellBox dilate_cells(const std::vector<std::array<int, 2>>& seeds, int NX, int NY, int r, bool px, bool py) {
    int lo[2] = {NX, NY}, hi[2] = {-1, -1};
    for (const std::array<int, 2>& s : seeds)
        for (int a = 0; a < 2; ++a) {
            lo[a] = std::min(lo[a], s[static_cast<size_t>(a)]);
            hi[a] = std::max(hi[a], s[static_cast<size_t>(a)]);
        }
    const int N[2] = {NX, NY};
    const bool per[2] = {px, py};
    for (int a = 0; a < 2; ++a) {
        lo[a] -= r;
        hi[a] += r;
        if (per[a] && (lo[a] < 0 || hi[a] >= N[a])) {
            lo[a] = 0;
            hi[a] = N[a] - 1;
        }
        lo[a] = std::max(lo[a], 0);
        hi[a] = std::min(hi[a], N[a] - 1);
    }
    CellBox b;
    b.i0 = lo[0];
    b.j0 = lo[1];
    b.w = hi[0] - lo[0] + 1;
    b.h = hi[1] - lo[1] + 1;
    const int w = b.w, h = b.h;
    const bool wrap_x = px && w == NX, wrap_y = py && h == NY;
    std::vector<char> tmp(static_cast<size_t>(w) * h, 0);
    b.g.assign(tmp.size(), 0);
    for (const std::array<int, 2>& s : seeds) b.g[static_cast<size_t>(s[1] - b.j0) * w + (s[0] - b.i0)] = 1;
    // dilate along x (every row), then along y (every column)
    std::vector<long long> scratch;
    for (int j = 0; j < h; ++j) dilate_line(&b.g[static_cast<size_t>(j) * w], &tmp[static_cast<size_t>(j) * w], w, 1, r, wrap_x, scratch);
    for (int i = 0; i < w; ++i) dilate_line(&tmp[static_cast<size_t>(i)], &b.g[static_cast<size_t>(i)], h, static_cast<size_t>(w), r, wrap_y, scratch);
    return b;
}

CellBox dilate_cells3(const std::vector<std::array<int, 3>>& seeds, int NX, int NY, int NZ, int r, bool px, bool py, bool pz) {
    int lo[3] = {NX, NY, NZ}, hi[3] = {-1, -1, -1};
    for (const std::array<int, 3>& s : seeds)
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], s[static_cast<size_t>(a)]);
            hi[a] = std::max(hi[a], s[static_cast<size_t>(a)]);
        }
    const int N[3] = {NX, NY, NZ};
    const bool per[3] = {px, py, pz};
    for (int a = 0; a < 3; ++a) {
        lo[a] -= r;
        hi[a] += r;
        if (per[a] && (lo[a] < 0 || hi[a] >= N[a])) {
            lo[a] = 0;
            hi[a] = N[a] - 1;
        }
        lo[a] = std::max(lo[a], 0);
        hi[a] = std::min(hi[a], N[a] - 1);
    }
    CellBox b;
    b.i0 = lo[0];
    b.j0 = lo[1];
    b.k0 = lo[2];
    b.w = hi[0] - lo[0] + 1;
    b.h = hi[1] - lo[1] + 1;
    b.d = hi[2] - lo[2] + 1;
    const int ext[3] = {b.w, b.h, b.d};
    const bool wrap[3] = {px && b.w == NX, py && b.h == NY, pz && b.d == NZ};
    const size_t n = static_cast<size_t>(b.w) * b.h * b.d;
    b.g.assign(n, 0);
    const auto at = [&](int i, int j, int k) { return (static_cast<size_t>(k) * b.h + j) * b.w + i; };
    for (const std::array<int, 3>& s : seeds) b.g[at(s[0] - b.i0, s[1] - b.j0, s[2] - b.k0)] = 1;
    // a separable dilation (the box of half-width r around every seed): along x, then y, then z, line by line
    std::vector<char> tmp(n, 0);
    std::vector<long long> scratch;
    const size_t stride[3] = {1, static_cast<size_t>(b.w), static_cast<size_t>(b.w) * b.h};
    for (int a = 0; a < 3; ++a) {
        const int u = a == 0 ? 1 : 0, v = a == 2 ? 1 : 2;   // the two other axes
        for (int y = 0; y < ext[v]; ++y)
            for (int x = 0; x < ext[u]; ++x) {
                const size_t s0 = static_cast<size_t>(x) * stride[u] + static_cast<size_t>(y) * stride[v];
                dilate_line(&b.g[s0], &tmp[s0], ext[a], stride[a], r, wrap[a], scratch);
            }
        b.g.swap(tmp);
    }
    return b;
}

void CellIndicator::region(const CellMesh& m, const std::vector<int>& leaves, std::vector<char>& need) const {
    if (m.dim == 3) throw std::logic_error("CellIndicator::region: the distributed remesh is 2-D only");
    const int M = m.max_level, r = diffusion + 1;
    // per level t the cells whose neighbourhood matters: the leaves of level t and the parents of the leaves of level t + 1
    std::vector<std::vector<std::array<int, 2>>> seeds(static_cast<size_t>(M) + 1);
    for (const int c : leaves) {
        const int l = m.level[static_cast<size_t>(c)];
        seeds[static_cast<size_t>(l)].push_back({m.ci[static_cast<size_t>(c)], m.cj[static_cast<size_t>(c)]});
        if (l > 0) seeds[static_cast<size_t>(l) - 1].push_back({m.ci[static_cast<size_t>(c)] >> 1, m.cj[static_cast<size_t>(c)] >> 1});
    }
    for (int t = 0; t <= M; ++t) {
        const std::vector<std::array<int, 2>>& sd = seeds[static_cast<size_t>(t)];
        if (sd.empty()) continue;
        const CellBox b = dilate_cells(sd, m.nx_at(t), m.ny_at(t), r, m.periodic_x, m.periodic_y);
        for (int j = 0; j < b.h; ++j)
            for (int i = 0; i < b.w; ++i)
                if (b.g[static_cast<size_t>(j) * b.w + i]) mark_cell(m, t, b.i0 + i, b.j0 + j, need);
    }
}

double CellAdaptor::band_bytes() const { return container_bytes(band_); }

double CellAdaptor::xi_bytes() const { return container_bytes(last_xi); }

void CellAdaptor::set_body(std::function<ImmersedBoundary(const Mesh&)> factory, int margin) {
    body_ = std::move(factory);
    margin_ = margin;
    band_.clear();
    band_w_ = band_h_ = 0;
    band_ready_ = false;
    band_geo_.reset();
}

// Leave of a body's cells (a mask of w x h cells) those with a neighbour outside it: the band is made round these, so that the inside of the
// body may be coarse. The cells beyond the edges of the mask count as the body's.
static void keep_rim(std::vector<char>& mask, int w, int h) {
    const std::vector<char> body = mask;
#pragma omp parallel for schedule(static) if (body.size() >= static_cast<size_t>(kOmpMinWork))
    for (int j = 0; j < h; ++j)
        for (int i = 0; i < w; ++i) {
            if (!body[static_cast<size_t>(j) * w + i]) continue;
            bool rim = false;
            for (int b = std::max(0, j - 1); b <= std::min(h - 1, j + 1) && !rim; ++b)
                for (int a = std::max(0, i - 1); a <= std::min(w - 1, i + 1) && !rim; ++a) rim = !body[static_cast<size_t>(b) * w + a];
            if (!rim) mask[static_cast<size_t>(j) * w + i] = 0;
        }
}

void CellAdaptor::build_band() {
    if (mesh_.dim == 3) {   // no array over the finest level: the body's geometry, built once on the base mesh
        if (!band_geo_) {
            band_geo_ = std::make_shared<ImmersedBoundary>(body_(generate_cartesian_mesh_3d(
                mesh_.Lx, mesh_.Ly, mesh_.Lz, mesh_.nx, mesh_.ny, std::max(mesh_.nz, 2), mesh_.x0, mesh_.y0, mesh_.z0)));   // nz >= 2: a 3-D shape
            if (!band_geo_->has_geometry())
                throw std::invalid_argument("CellAdaptor: a 3-D adaptive mesh needs a body built from its geometry (a mask-only body)");
        }
        return;
    }
    const int M = mesh_.max_level, NX = mesh_.nx_at(M), NY = mesh_.ny_at(M);
    {   // a moving body: its geometry on a two-by-two mesh, the solid finest cells from the bounding box, the band as a box around them
        const ImmersedBoundary geo = body_(generate_cartesian_mesh(mesh_.Lx, mesh_.Ly, 2, 2, mesh_.x0, mesh_.y0));
        double bx0, bx1, by0, by1;
        if (geo.moving() && geo.bounds(bx0, bx1, by0, by1)) {
            std::vector<int> cells = geo.solid_cells_near(generate_cartesian_mesh(mesh_.Lx, mesh_.Ly, NX, NY, mesh_.x0, mesh_.y0));
            if (engine_.cut_wall())   // the cut-cell wall: its cut cells too (a part of the body thinner than a cell has no solid centre)
                for (const int c : engine_.cut_fine_cells(mesh_)) cells.push_back(c);
            int lo_i = NX, hi_i = -1, lo_j = NY, hi_j = -1;
            for (const int c : cells) {
                lo_i = std::min(lo_i, c % NX);
                hi_i = std::max(hi_i, c % NX);
                lo_j = std::min(lo_j, c / NX);
                hi_j = std::max(hi_j, c / NX);
            }
            band_.clear();
            band_w_ = band_h_ = 0;
            band_ready_ = true;
            if (cells.empty()) return;
            band_i0_ = std::max(0, lo_i - margin_);
            band_j0_ = std::max(0, lo_j - margin_);
            band_w_ = std::min(NX - 1, hi_i + margin_) - band_i0_ + 1;
            band_h_ = std::min(NY - 1, hi_j + margin_) - band_j0_ + 1;
            std::vector<char> sol(static_cast<size_t>(band_w_) * band_h_, 0), tmp(sol.size(), 0);
            for (const int c : cells) sol[static_cast<size_t>(c / NX - band_j0_) * band_w_ + (c % NX - band_i0_)] = 1;
            keep_rim(sol, band_w_, band_h_);
            band_.assign(sol.size(), 0);
            for (int j = 0; j < band_h_; ++j)   // the dilation of the dense band, inside the box
                for (int i = 0; i < band_w_; ++i)
                    if (sol[static_cast<size_t>(j) * band_w_ + i])
                        for (int d = -margin_; d <= margin_; ++d)
                            if (i + d >= 0 && i + d < band_w_) tmp[static_cast<size_t>(j) * band_w_ + i + d] = 1;
            for (int j = 0; j < band_h_; ++j)
                for (int i = 0; i < band_w_; ++i)
                    if (tmp[static_cast<size_t>(j) * band_w_ + i])
                        for (int d = -margin_; d <= margin_; ++d)
                            if (j + d >= 0 && j + d < band_h_) band_[static_cast<size_t>(j + d) * band_w_ + i] = 1;
            return;
        }
    }
    const ImmersedBoundary ib = body_(generate_cartesian_mesh(mesh_.Lx, mesh_.Ly, NX, NY, mesh_.x0, mesh_.y0));
    // the cut-cell wall: its cut cells too (a part of the body thinner than a cell has cut cells with no solid centre near them)
    std::vector<char> mk = ib.mask();
    if (engine_.cut_wall())
        for (const int c : engine_.cut_fine_cells(mesh_)) mk[static_cast<size_t>(c)] = 1;
    keep_rim(mk, NX, NY);
    band_i0_ = band_j0_ = 0;
    band_w_ = NX;
    band_h_ = NY;
    band_ready_ = true;
    // dilation by `margin_` cells, separably
    std::vector<char> tmp(mk.size(), 0);
    band_.assign(mk.size(), 0);
    for (int j = 0; j < NY; ++j)
        for (int i = 0; i < NX; ++i)
            if (mk[static_cast<size_t>(j) * NX + i])
                for (int d = -margin_; d <= margin_; ++d)
                    if (i + d >= 0 && i + d < NX) tmp[static_cast<size_t>(j) * NX + i + d] = 1;
    for (int j = 0; j < NY; ++j)
        for (int i = 0; i < NX; ++i)
            if (tmp[static_cast<size_t>(j) * NX + i])
                for (int d = -margin_; d <= margin_; ++d)
                    if (j + d >= 0 && j + d < NY) band_[static_cast<size_t>(j + d) * NX + i] = 1;
}

bool CellAdaptor::in_body_band(int c) { return in_body_band(mesh_.level[c], mesh_.ci[c], mesh_.cj[c], mesh_.ck[c]); }

bool CellAdaptor::in_body_band(int level, int ci, int cj, int ck) {
    if (!body_) return false;
    if (mesh_.dim == 3) {
        if (!band_geo_) build_band();
        // a finest cell inside within `margin` finest widths of the surface (consistent across levels: a parent is in the band iff a
        // child is, so a join never undoes a refinement of the band)
        const int M = mesh_.max_level;
        return near_body_surface(*band_geo_, mesh_, level, ci, cj, ck, margin_ * std::max({mesh_.dx(M), mesh_.dy(M), mesh_.dz(M)}));
    }
    if (!band_ready_) build_band();
    const int M = mesh_.max_level, r = 1 << (M - level);
    const int ja = std::max(cj * r, band_j0_), jb = std::min((cj + 1) * r, band_j0_ + band_h_);
    const int ia = std::max(ci * r, band_i0_), ib = std::min((ci + 1) * r, band_i0_ + band_w_);
    for (int j = ja; j < jb; ++j)
        for (int i = ia; i < ib; ++i)
            if (band_[static_cast<size_t>(j - band_j0_) * band_w_ + (i - band_i0_)]) return true;
    return false;
}

void CellAdaptor::decide(int max_level, int level, int i, int j, int k, double xi, double xi_parent, char& refine, char& coarsen, char* known) {
    refine = flow_ && level < max_level && xi >= ind_.split;
    // a group is joined on the xi of its parent cell at the parent level (the children's own xi with parent_join off)
    coarsen = flow_ && level > 0 && (ind_.parent_join ? xi_parent : xi) < ind_.join;
    if (body_ && (level < max_level || coarsen)) {   // (a finest leaf that is not joined: the band changes nothing)
        char in = known ? *known : char(kNotAsked);
        if (in == kNotAsked) in = in_body_band(level, i, j, k) ? kInBand : kOutOfBand;
        if (known) *known = in;
        if (in == kInBand) {
            refine = level < max_level;
            coarsen = 0;
        }
    }
    if (wall_cells_ > 0) {   // in the layer beside a wall of the domain (indices of the finest level)
        const int r = 1 << (max_level - level), at[3] = {i * r, j * r, k * r},
                  n[3] = {mesh_.nx_at(max_level), mesh_.ny_at(max_level), mesh_.dim == 3 ? mesh_.nz_at(max_level) : 1};
        for (int s = 0; s < 2 * mesh_.dim; ++s)
            if (wall_sides_[static_cast<size_t>(s)] && (s % 2 ? n[s / 2] - at[s / 2] - r : at[s / 2]) < wall_cells_) {
                refine = level < max_level;
                coarsen = 0;
            }
    }
    if (has_box_) {   // the leaf (level, i, j) overlaps the forced box
        // The edges come from finest-level indices: a leaf and its children share them bit for bit, so a leaf is forced exactly when one of
        // its children is (never refined and joined in turn). A box edge on a cell face, to rounding, does not reach the cell beyond it.
        const int r = 1 << (max_level - level);
        const auto meets = [r](int c, double origin, double h, double lo, double hi) {   // h: the finest width along the axis
            return origin + (c + 1) * r * h > lo + 1e-9 * h && origin + c * r * h < hi - 1e-9 * h;
        };
        if (meets(i, mesh_.x0, mesh_.dx(max_level), box_[0], box_[1]) && meets(j, mesh_.y0, mesh_.dy(max_level), box_[2], box_[3]) &&
            (mesh_.dim != 3 || meets(k, mesh_.z0, mesh_.dz(max_level), box_[4], box_[5]))) {
            refine = level < max_level;
            coarsen = 0;
        }
    }
}

void CellAdaptor::flags(const CellMesh& m, const Field& U, const std::vector<int>& which, std::vector<char>& refine,
                        std::vector<char>& coarsen) {
    CellIndicator::Result ev;
    if (flow_) {
        ev = ind_.evaluate(m, U, eos_);
    } else {   // only the band decides: no indicator
        ev.xi.assign(static_cast<size_t>(m.num_leaves()), 0.0);
        ev.xi_parent.assign(static_cast<size_t>(m.num_leaves()), 0.0);
    }
    if (body_ && !band_ready_ && !band_geo_) build_band();   // decide only reads it in the loop
    const int n = static_cast<int>(which.size());
    refine.assign(static_cast<size_t>(n), 0);
    coarsen.assign(static_cast<size_t>(n), 0);
    for (int k = 0; k < n; ++k) {
        const int c = which[static_cast<size_t>(k)];
        decide(m.max_level, m.level[static_cast<size_t>(c)], m.ci[static_cast<size_t>(c)], m.cj[static_cast<size_t>(c)],
               m.ck[static_cast<size_t>(c)], ev.xi[static_cast<size_t>(c)], ev.xi_parent[static_cast<size_t>(c)], refine[static_cast<size_t>(k)],
               coarsen[static_cast<size_t>(k)]);
    }
}

bool CellAdaptor::remesh(bool rebuild, bool flow) {
    using Clock = std::chrono::steady_clock;
    const auto sec = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t0 = Clock::now();
    const int N = mesh_.num_leaves();
    flow_ = flow;
    CellIndicator::Result ev;
    if (flow) {
        ev = ind_.evaluate(mesh_, mesh_.U, eos_);
    } else {   // only the band decides: no indicator
        ev.xi.assign(static_cast<size_t>(N), 0.0);
        ev.xi_parent.assign(static_cast<size_t>(N), 0.0);
    }
    last_xi.swap(ev.xi);
    std::vector<char> refine(static_cast<size_t>(N), 0), coarsen(static_cast<size_t>(N), 0);
    if (body_ && !band_ready_ && !band_geo_) build_band();   // in_body_band only reads it in the loop
    if (body_ && (leaf_band_version_ != mesh_.version || static_cast<int>(leaf_band_.size()) != N)) {
        leaf_band_.assign(static_cast<size_t>(N), kNotAsked);
        leaf_band_version_ = mesh_.version;
    }
    long long nr = 0;
#pragma omp parallel for schedule(static) reduction(+ : nr) if (N >= kOmpMinWork)
    for (int c = 0; c < N; ++c) {
        decide(mesh_.max_level, mesh_.level[c], mesh_.ci[c], mesh_.cj[c], mesh_.ck[c], last_xi[c], ev.xi_parent[c], refine[c], coarsen[c], body_ ? &leaf_band_[static_cast<size_t>(c)] : nullptr);
        nr += refine[c];
    }
    const auto t1 = Clock::now();
    const int before = mesh_.num_leaves();
    mesh_.fill = child_fill();
    const bool changed = mesh_.adapt(refine, coarsen);
    if (body_ && changed) follow_leaves();
    n_refined += nr;
    const int extra = mesh_.children() - 1;   // each refined leaf adds 3 (7 in 3-D); each join removes as many
    n_joined += std::max(0, before + extra * static_cast<int>(nr) - mesh_.num_leaves()) / extra;
    const auto t2 = Clock::now();
    if (changed || rebuild) engine_.build(mesh_);
    const auto t3 = Clock::now();
    t_indicator += sec(t0, t1);
    t_adapt += sec(t1, t2);
    t_build += sec(t2, t3);
    flow_ = true;
    return changed;
}

// What was found of the leaves that the adapt has kept, for the leaves of the mesh as it is now.
void CellAdaptor::follow_leaves() {
    const int n = static_cast<int>(mesh_.prev_leaf.size());   // (0 with FENICE_FULL_REBUILD=1: every leaf is asked again)
    std::vector<char> band(static_cast<size_t>(n));
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) {
        const int o = mesh_.prev_leaf[static_cast<size_t>(c)];
        band[static_cast<size_t>(c)] = o >= 0 ? leaf_band_[static_cast<size_t>(o)] : char(kNotAsked);
    }
    leaf_band_.swap(band);
    leaf_band_version_ = mesh_.version;
}

bool CellAdaptor::follow_body() {
    if (engine_.wall_clears_blocks(mesh_)) return false;
    mesh_.refind_blocks();   // (another version of the same leaves: leaf_band_ is asked for again)
    engine_.build(mesh_);
    if (!engine_.wall_clears_blocks(mesh_)) throw std::logic_error("CellAdaptor::follow_body: the new blocks of the mesh do not clear the wall");
    return true;
}

CellMesh::ChildFill CellAdaptor::child_fill() const {
    CellMesh::ChildFill fill{engine_.reconstructs() && engine_.interpolate_jumps, eos_.gamma - 1.0, eos_.type == EOS::Type::IdealGas ? 0.0 : eos_.gamma * eos_.p_inf, {}};
    for (int s = 0; s < mesh_.sides(); ++s) fill.mirror[s] = engine_.mirror_side(s);
    return fill;
}

int CellAdaptor::init_adapt(const std::function<void(CellMesh&)>& initial) {
    int passes = 0;
    for (; passes < mesh_.max_level + 1; ++passes) {
        initial(mesh_);
        if (!remesh()) {
            ++passes;
            break;
        }
    }
    initial(mesh_);
    return passes;
}

}   // namespace fv
