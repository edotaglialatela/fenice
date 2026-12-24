// Regular blocks of leaves (CellMesh::BlockRule): the leaves whose fluxes the uniform solver's sweeps can take, found from the leaves alone.
// They depend on the mesh only, never on the number of threads. Two leaves of such blocks have no face between them.
#include "fv/CellMesh.hpp"
#include "fv/ParallelScan.hpp"

#include <algorithm>

namespace fv {

namespace {

constexpr int kMinRegular = 8;  // a block may hold irregular leaves, less than 1 / 8 of it: the face list solves them again
constexpr int kMinShare = 10;   // no blocks on a level where they hold less than this fraction (1 / 10) of its leaves

}   // namespace

bool CellMesh::whole_block(int c, int end, int edge) const {
    const int mask = edge - 1, z = c + (dim == 3 ? edge * edge * edge : edge * edge) - 1;
    if ((ci[c] & mask) || (cj[c] & mask) || (dim == 3 && (ck[c] & mask)) || z >= end) return false;
    // (sorted distinct keys: the block is whole when its last cell is where it should be)
    return ci[z] == ci[c] + mask && cj[z] == cj[c] + mask && (dim == 2 || ck[z] == ck[c] + mask);
}

int CellMesh::choose_blocks(int b, int e, int largest, const std::vector<char>& regular, std::vector<CellBlock>& blocks, char* in) const {
    const int n = e - b, least = dim == 3 ? kMinBlock * kMinBlock * kMinBlock : kMinBlock * kMinBlock;
    const size_t first = blocks.size();
    std::vector<int> before(static_cast<size_t>(n) + 1);   // the regular leaves before each one
    before[0] = 0;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) before[static_cast<size_t>(c) + 1] = regular[static_cast<size_t>(c)];
    inclusive_scan_inplace(before.data(), n + 1);
    int leaves = 0;
    for (int c = b; c < e;) {
        int edge = largest, count = 0;
        for (; edge >= kMinBlock; edge /= 2) {
            count = dim == 3 ? edge * edge * edge : edge * edge;
            if (whole_block(c, e, edge) && (count - (before[static_cast<size_t>(c - b + count)] - before[static_cast<size_t>(c - b)])) * kMinRegular < count) break;
        }
        if (edge < kMinBlock) {   // (a block starts at a multiple of the smallest one only)
            c += whole_block(c, e, kMinBlock) ? least : 1;
            continue;
        }
        blocks.push_back({c, edge});
        leaves += before[static_cast<size_t>(c - b + count)] - before[static_cast<size_t>(c - b)];
        c += count;
    }
    if (static_cast<long long>(leaves) * kMinShare < n) {   // too few to pay for their lists
        blocks.resize(first);
        leaves = 0;
    }
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) in[c] = 0;
    for (size_t k = first; k < blocks.size(); ++k) {
        const int c = blocks[k].first - b, count = dim == 3 ? blocks[k].edge * blocks[k].edge * blocks[k].edge : blocks[k].edge * blocks[k].edge;
        std::copy(regular.begin() + c, regular.begin() + c + count, in + c);
    }
    return leaves;
}

void CellMesh::find_blocks() {
    blocks.clear();
    block_begin.clear();
    inner.clear();
    if (!block_rule.on()) return;
    const int reach = block_rule.reach, least = dim == 3 ? kMinBlock * kMinBlock * kMinBlock : kMinBlock * kMinBlock;
    inner.resize(static_cast<size_t>(num_leaves()));
    std::vector<char> whole, regular;
    for (int l = 0; l <= max_level; ++l) {
        block_begin.push_back(static_cast<int>(blocks.size()));
        const int b = level_begin[l], e = level_begin[l + 1], n = e - b;
        whole.assign(static_cast<size_t>(n), 0);
        regular.assign(static_cast<size_t>(n), 0);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = b; c < e; ++c) whole[static_cast<size_t>(c - b)] = whole_block(c, e, kMinBlock);
        // d: a step from the cell (or block) x; false: no leaf (whole block) of this level there
        const auto leaf_at = [&](const int* x, int di, int dj, int dk) {
            int i = x[0] + di, j = x[1] + dj, k = x[2] + dk;
            return wrap(l, i, j, k) ? find(l, i, j, k) : -1;
        };
        const auto block_at = [&](const int* x, int di, int dj, int dk) {
            const int c = leaf_at(x, di * kMinBlock, dj * kMinBlock, dk * kMinBlock);
            return c >= 0 && whole[static_cast<size_t>(c - b)];
        };
        // f(di, dj, dk) for the unit steps across the sides and, with `diagonal`, across the edges (the corners in 2-D), while it holds
        const auto around = [&](const auto& f) {
            for (int a = 0; a < dim; ++a)
                for (int s = -1; s <= 1; s += 2) {
                    int d[3] = {0, 0, 0};
                    d[a] = s;
                    if (!f(d)) return false;
                    if (!block_rule.diagonal) continue;
                    for (int o = a + 1; o < dim; ++o)
                        for (int t = -1; t <= 1; t += 2) {
                            d[o] = t;
                            if (!f(d)) return false;
                            d[o] = 0;
                        }
                }
            return true;
        };
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = b; c < e; ++c) {
            if (!whole[static_cast<size_t>(c - b)]) continue;
            const int x[3] = {ci[c], cj[c], ck[c]};
            char* const r = regular.data() + (c - b);
            if (around([&](const int(&d)[3]) { return block_at(x, d[0], d[1], d[2]); })) {
                std::fill(r, r + least, char(1));
                continue;
            }
            for (int q = 0; q < least; ++q) {
                const int y[3] = {ci[c + q], cj[c + q], ck[c + q]};
                r[q] = around([&](const int(&d)[3]) {
                    const int straight = std::abs(d[0]) + std::abs(d[1]) + std::abs(d[2]) == 1 ? reach : 1;
                    for (int t = 1; t <= straight; ++t)
                        if (leaf_at(y, t * d[0], t * d[1], t * d[2]) < 0) return false;
                    return true;
                });
            }
        }
        choose_blocks(b, e, max_block(dim), regular, blocks, inner.data() + b);
    }
    block_begin.push_back(static_cast<int>(blocks.size()));
}

}   // namespace fv
