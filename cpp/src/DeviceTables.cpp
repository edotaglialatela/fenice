#include "DeviceTables.hpp"

#include <algorithm>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "fv/CellKey.hpp"

namespace fv {

namespace {

constexpr int kLayers = 3;   // of ghost cells beyond a side: what the widest stencil reads

struct SideOf {   // a leaf and a side of it
    int leaf, side;
};

// The entries of `parts`, in that order, sorted by key(entry) (0 .. keys - 1; equal ones stay in order); begin[k]: the first of key k.
template <class Key>
std::vector<SideOf> by_key(const std::vector<std::vector<SideOf>>& parts, int keys, const Key& key, std::vector<int>& begin) {
    begin.assign(static_cast<size_t>(keys) + 1, 0);
    for (const auto& part : parts)
        for (const SideOf& x : part) ++begin[static_cast<size_t>(key(x)) + 1];
    for (int k = 0; k < keys; ++k) begin[static_cast<size_t>(k) + 1] += begin[static_cast<size_t>(k)];
    std::vector<int> at(begin.begin(), begin.end() - 1);
    std::vector<SideOf> out(static_cast<size_t>(begin.back()));
    for (const auto& part : parts)
        for (const SideOf& x : part) out[static_cast<size_t>(at[static_cast<size_t>(key(x))]++)] = x;
    return out;
}

}   // namespace

void DeviceTables::build(const CellMesh& m, const CellFluxEngine& engine, const BoundaryManager& bc, bool layers, int plain_sides) {
    dim = m.dim;
    sides = m.sides();
    per_slot = 1 << (dim - 1);
    leaves = m.num_leaves();
    const int N = leaves, S = sides, levels = m.max_level + 1;
    const size_t n = static_cast<size_t>(N), ns = static_cast<size_t>(S);
    const std::vector<int>&nbr = engine.neighbour_codes(), &raw = engine.raw_codes(), &roots = engine.mean_roots();
    const std::vector<std::array<int, 8>>& nodes = engine.mean_nodes();
    if (nbr.size() != ns * n || raw.size() != ns * n) throw std::logic_error("DeviceTables: the engine is not built for this mesh");
    const int V = static_cast<int>(roots.size());
    const auto is_mean = [&](int code) { return code >= N && code < N + V; };
    level.assign(static_cast<size_t>(levels), Level{});
    top = 0;
    for (int l = 0; l < levels; ++l) {
        Level& L = level[static_cast<size_t>(l)];
        L.first = m.level_begin[l];
        L.count = m.level_begin[l + 1] - L.first;
        if (L.count > 0) top = l;
    }
    for (int s = 0; s < 6; ++s) {
        const BCType type = s < S ? bc.type(static_cast<Face>(s)) : BCType::Periodic;
        layered[s] = layers && type != BCType::Periodic && type != BCType::NonReflecting;
    }

    // 1) the neighbours that are leaves of the same level; the other sides are noted for 3) and 4)
    neighbour.resize(ns * n);
    finer.assign(n, 0);
    int threads = 1;
#ifdef _OPENMP
    if (N >= kOmpMinWork) threads = omp_get_max_threads();
#endif
    std::vector<std::vector<SideOf>> to_finer(static_cast<size_t>(threads)), to_ghost(static_cast<size_t>(threads));
#pragma omp parallel for schedule(static, 1) num_threads(threads) if (threads > 1)
    for (int t = 0; t < threads; ++t) {
        std::vector<SideOf>&finer_sides = to_finer[static_cast<size_t>(t)], &ghost_sides = to_ghost[static_cast<size_t>(t)];
        const int b = static_cast<int>(static_cast<long long>(N) * t / threads), e = static_cast<int>(static_cast<long long>(N) * (t + 1) / threads);
        for (int c = b; c < e; ++c)
            for (int s = 0; s < S; ++s) {
                const int code = nbr[ns * static_cast<size_t>(c) + static_cast<size_t>(s)];
                neighbour[static_cast<size_t>(s) * n + static_cast<size_t>(c)] = code;
                if (code >= 0 && code < N) continue;
                if (code == kOutside) throw std::logic_error("DeviceTables: a partial mesh");
                if (code < 0) ghost_sides.push_back({c, s});
                else if (is_mean(code)) {
                    finer_sides.push_back({c, s});
                    finer[static_cast<size_t>(c)] = static_cast<unsigned char>(finer[static_cast<size_t>(c)] | 1 << s);
                }
            }
    }

    // 2) the mean cells: the nodes of the engine's trees by level (a node's children stand before it)
    means = static_cast<int>(nodes.size());
    std::vector<int> node_level(nodes.size()), place(nodes.size());
    for (size_t k = 0; k < nodes.size(); ++k) {
        const int code = nodes[k][0];
        node_level[k] = (code >= 0 ? m.level[static_cast<size_t>(code)] : node_level[static_cast<size_t>(-1 - code)]) - 1;
        ++level[static_cast<size_t>(node_level[k])].means;
    }
    for (int l = 1; l < levels; ++l) level[static_cast<size_t>(l)].first_mean = level[static_cast<size_t>(l) - 1].first_mean + level[static_cast<size_t>(l) - 1].means;
    {
        std::vector<int> at;
        for (const Level& L : level) at.push_back(L.first_mean);
        for (size_t k = 0; k < nodes.size(); ++k) place[k] = at[static_cast<size_t>(node_level[k])]++;
    }

    // 3) the slots: a side of a leaf with finer leaves beyond it, by their level and the side of theirs it is
    std::vector<int> begin;
    const std::vector<SideOf> slot = by_key(to_finer, 6 * levels, [&](const SideOf& x) { return 6 * (m.level[static_cast<size_t>(x.leaf)] + 1) + (x.side ^ 1); }, begin);
    slots = static_cast<int>(slot.size());
    jumps = slots * per_slot;
    const int jump0 = first_jump(), mean0 = first_mean(), ghost0 = first_ghost();
    const auto mean_of = [&](int code) { return place[static_cast<size_t>(-1 - roots[static_cast<size_t>(code - N)])]; };
    const auto cell_of = [&](int code) { return code < 0 ? -1 : (is_mean(code) ? mean0 + mean_of(code) : code); };
    for (int l = 0; l < levels; ++l) {
        Level& L = level[static_cast<size_t>(l)];
        L.first_slot = begin[static_cast<size_t>(6 * l)];
        L.slots = begin[static_cast<size_t>(6 * l + 6)] - L.first_slot;
        for (int d = 0; d < dim; ++d) {
            const size_t key = static_cast<size_t>(6 * l + 2 * d);
            L.low_jump[d] = jump0 + begin[key] * per_slot;
            L.low_jumps[d] = (begin[key + 1] - begin[key]) * per_slot;
        }
    }
    child.resize(static_cast<size_t>(m.children()) * nodes.size());
    for (size_t k = 0; k < nodes.size(); ++k)
        for (int q = 0; q < m.children(); ++q) {
            const int code = nodes[k][static_cast<size_t>(q)];
            child[static_cast<size_t>(q) * nodes.size() + static_cast<size_t>(place[k])] = code >= 0 ? code : mean0 + place[static_cast<size_t>(-1 - code)];
        }

    // 4) the ghost cells, their sides sorted by level and side
    const std::vector<SideOf> open = by_key(to_ghost, 6 * levels, [&](const SideOf& x) { return 6 * m.level[static_cast<size_t>(x.leaf)] + x.side; }, begin);
    ghosts = 0;
    for (int l = 0; l < levels; ++l) {
        Level& L = level[static_cast<size_t>(l)];
        L.first_ghost = ghosts;
        for (int s = 0; s < S; ++s) {
            const size_t key = static_cast<size_t>(6 * l + s);
            L.beside[s] = begin[key + 1] - begin[key];
            L.side_ghost[s] = ghost0 + ghosts;
            ghosts += L.beside[s] * (layered[s] ? kLayers : 1);
        }
        L.ghosts = ghosts - L.first_ghost;
    }
    stands_for.assign(static_cast<size_t>(jumps + means + ghosts), 0);
    ghost_kind.resize(static_cast<size_t>(ghosts));
    plain.assign(plain_sides ? n : 0, 0);

    // 5) the jump cells, and the sides of the leaves that see them
    fine.resize(static_cast<size_t>(jumps));
    slot_of.assign(6 * nodes.size(), -1);
#pragma omp parallel for schedule(static) if (slots >= kOmpMinWork)
    for (int k = 0; k < slots; ++k) {
        const SideOf& x = slot[static_cast<size_t>(k)];
        const size_t c = static_cast<size_t>(x.leaf);
        const int code = nbr[ns * c + static_cast<size_t>(x.side)], v = mean_of(code), axis = x.side / 2;
        neighbour[static_cast<size_t>(x.side) * n + c] = mean0 + v;
        slot_of[static_cast<size_t>(6 * v + x.side)] = k;
        for (int q = 0; q < m.children(); ++q) {   // the children of the block next to the leaf
            int o[3];
            child_offset(q, o);
            if (o[axis] != (x.side & 1 ? 0 : 1)) continue;
            const int p = o[transverse1(axis)] + (dim == 3 ? 2 * o[transverse2(axis)] : 0), j = k * per_slot + p;
            const int f = child[static_cast<size_t>(q) * nodes.size() + static_cast<size_t>(v)];
            fine[static_cast<size_t>(j)] = f;
            stands_for[static_cast<size_t>(j)] = x.leaf;
            neighbour[static_cast<size_t>(x.side ^ 1) * n + static_cast<size_t>(f)] = jump0 + j;
        }
    }
    for (int l = 0; l < levels; ++l)
        for (int s = 0; s < S; ++s) {
            const int first = begin[static_cast<size_t>(6 * l + s)], count = level[static_cast<size_t>(l)].beside[s], at = level[static_cast<size_t>(l)].side_ghost[s];
            for (int k = 0; k < count; ++k) {
                int c = open[static_cast<size_t>(first + k)].leaf;
                neighbour[static_cast<size_t>(s) * n + static_cast<size_t>(c)] = at + k;
                if (plain_sides >> s & 1) plain[static_cast<size_t>(c)] = 1;
                for (int layer = 0; layer < (layered[s] ? kLayers : 1); ++layer) {
                    const int g = at + layer * count + k;
                    stands_for[static_cast<size_t>(g - N)] = c;
                    ghost_kind[static_cast<size_t>(g - ghost0)] = static_cast<unsigned char>(s + 8 * layer);
                }
            }
        }
    // (the layers farther out mirror the cells behind the leaf, whose neighbours are all known now)
    for (int g = 0; g < ghosts; ++g) {
        const int s = ghost_kind[static_cast<size_t>(g)] & 7, layer = ghost_kind[static_cast<size_t>(g)] >> 3;
        int& c = stands_for[static_cast<size_t>(jumps + means + g)];
        for (int k = 0; k < layer && c < N; ++k) c = neighbour[static_cast<size_t>(s ^ 1) * n + static_cast<size_t>(c)];
    }

    // 6) round the coarse leaves of the slots (CellFluxEngine::jump_quadratic)
    const int A = around_count(dim);
    around.assign(static_cast<size_t>(A + 1) * static_cast<size_t>(slots), -1);
#pragma omp parallel for schedule(static) if (slots >= kOmpMinWork)
    for (int k = 0; k < slots; ++k) {
        const auto put = [&](int e, int cell) { around[static_cast<size_t>(e) * static_cast<size_t>(slots) + static_cast<size_t>(k)] = cell; };
        const int C = slot[static_cast<size_t>(k)].leaf, lc = m.level[static_cast<size_t>(C)];
        put(A, slot[static_cast<size_t>(k)].side ^ 1);
        const auto across = [&](int c, int s) { return raw[ns * static_cast<size_t>(c) + static_cast<size_t>(s)]; };
        const auto of_level = [&](int code) { return code >= 0 && code < N && m.level[static_cast<size_t>(code)] == lc; };
        const auto valid = [&](int code) { return of_level(code) || is_mean(code); };
        bool whole = true, image[6] = {};   // image: beyond this side lies the mirror image of the leaf (its entry stays -1)
        for (int s = 0; s < S; ++s) {
            put(s, cell_of(across(C, s)));
            image[s] = across(C, s) == -1 && engine.mirror_side(s);
            whole = whole && (image[s] || valid(across(C, s)));
        }
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        int corner[12];
        for (int p = 0; whole && p < (dim == 3 ? 3 : 1); ++p)
            for (int e = 0; whole && e < 4; ++e) {
                const int a = 2 * pairs[p][0] + (e >> 1), b = 2 * pairs[p][1] + (e & 1), via_b = across(C, b), via_a = across(C, a);
                if (image[a] || image[b]) {   // the image of the neighbour along the side, or of the leaf in a corner: the kernel turns its velocity
                    corner[4 * p + e] = image[a] && image[b] ? C : (image[a] ? via_b : via_a);
                    continue;
                }
                int d = of_level(via_b) ? across(via_b, a) : -1;
                if (!valid(d)) d = of_level(via_a) ? across(via_a, b) : -1;
                whole = valid(d);
                corner[4 * p + e] = d;
            }
        for (int e = 0; whole && e < A - S; ++e) put(S + e, cell_of(corner[e]));
    }

    // 7) the lists: the coarse leaves of the slots of a level, the sides with an average, the leaves finer levels read
    coarse_list.clear();
    for (Level& L : level) {
        L.first_coarse = static_cast<int>(coarse_list.size());
        for (int k = L.first_slot; k < L.first_slot + L.slots; ++k) coarse_list.push_back(slot[static_cast<size_t>(k)].leaf);
        std::sort(coarse_list.begin() + L.first_coarse, coarse_list.end());
        coarse_list.erase(std::unique(coarse_list.begin() + L.first_coarse, coarse_list.end()), coarse_list.end());
        L.coarse = static_cast<int>(coarse_list.size()) - L.first_coarse;
    }
    averaged.clear();
    average_list.clear();
    average_weight.clear();
    for (int s = 0; s < S; ++s) {
        const std::vector<int>& faces = engine.averaged_faces(s);
        if (faces.empty()) continue;
        averaged.push_back({s, average_list.size(), faces.size()});
        for (const int f : faces) average_list.push_back(m.faces[static_cast<size_t>(f)].left >= 0 ? m.faces[static_cast<size_t>(f)].left : m.faces[static_cast<size_t>(f)].right);
        average_weight.insert(average_weight.end(), engine.averaged_weights(s).begin(), engine.averaged_weights(s).end());
    }
    const int coarser = level[static_cast<size_t>(top)].first;   // the leaves of the levels below the finest
    std::vector<char> read(static_cast<size_t>(coarser), 0);
    const auto mark = [&](int c) {
        if (c >= 0 && c < coarser) read[static_cast<size_t>(c)] = 1;
    };
    for (const int c : coarse_list) mark(c);
    for (size_t k = 0; k < static_cast<size_t>(A) * static_cast<size_t>(slots); ++k) mark(around[k]);
    for (const int c : child) mark(c);
    for (const int c : average_list) mark(c);
    band_list.clear();
    for (int l = 0; l < top; ++l) {
        Level& L = level[static_cast<size_t>(l)];
        L.first_band = static_cast<int>(band_list.size());
        for (int c = L.first; c < L.first + L.count; ++c)
            if (read[static_cast<size_t>(c)]) band_list.push_back(c);
        L.band = static_cast<int>(band_list.size()) - L.first_band;
    }
}

}   // namespace fv
