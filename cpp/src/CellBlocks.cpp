// Regular blocks of leaves (CellMesh::BlockRule): the leaves whose fluxes the sweeps over a uniform mesh can take, found from the leaves and the
// marks of the rule (a body's wall). They never depend on the number of threads. Two leaves of such blocks have no face between them.
#include "fv/CellMesh.hpp"
#include "fv/ParallelScan.hpp"

#include <algorithm>
#include <stdexcept>

namespace fv {

namespace {

constexpr int kMaxIrregular = 3; // a block may hold irregular leaves, less than 1 / 3 of it: the face list solves them again (in 3-D a block of 16 in a
                                 // corner of the domain holds 0.33 of them; 1 / 8 left most of a mesh with walls to the face list, more than 1 / 3 gains nothing)
constexpr int kPart = 16;        // ... and less than 1 / 2 of every part of this edge: threads cut a block into tiles, and one with a body's wall across it is work lost
constexpr int kMinShare = 10;    // no blocks on a level where they hold less than this fraction (1 / 10) of its leaves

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
    const auto held = [&](int c, int count) { return before[static_cast<size_t>(c - b + count)] - before[static_cast<size_t>(c - b)]; };
    const auto cells = [&](int edge) { return dim == 3 ? edge * edge * edge : edge * edge; };
    const auto mostly_regular = [&](int c, int edge) {
        const int count = cells(edge), part = cells(std::min(edge, kPart));   // (the parts are runs of the leaf list)
        if ((count - held(c, count)) * kMaxIrregular >= count) return false;
        for (int q = c; q < c + count; q += part)
            if ((part - held(q, part)) * 2 >= part) return false;
        return true;
    };
    int leaves = 0;
    for (int c = b; c < e;) {
        int edge = largest;
        while (edge >= kMinBlock && !(whole_block(c, e, edge) && mostly_regular(c, edge))) edge /= 2;
        if (edge < kMinBlock) {   // (a block starts at a multiple of the smallest one only)
            c += whole_block(c, e, kMinBlock) ? least : 1;
            continue;
        }
        blocks.push_back({c, edge});
        leaves += held(c, cells(edge));
        c += cells(edge);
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
    if (partial && block_span.empty()) throw std::logic_error("CellMesh: the regular blocks of a partial mesh need the leaves they may take (block_span)");
    if (!block_span.empty() && block_span.size() != static_cast<size_t>(max_level) + 1) throw std::logic_error("CellMesh: block_span is not one run per level");
    if (block_rule.reach >= kMinBlock) throw std::logic_error("CellMesh: the reach of the block rule is larger than the smallest block");
    const int reach = block_rule.reach, least = dim == 3 ? kMinBlock * kMinBlock * kMinBlock : kMinBlock * kMinBlock;
    inner.resize(static_cast<size_t>(num_leaves()));
    std::vector<BlockMark> marks;
    if (block_rule.marks) block_rule.marks(*this, marks);
    if (!marks.empty() && marks.size() != inner.size()) throw std::logic_error("CellMesh: the marks of the block rule are not one per leaf");
    const auto mark = [&](int c) { return marks.empty() ? BlockMark::None : marks[static_cast<size_t>(c)]; };
    std::vector<char> whole, plain, regular;   // per leaf that starts a smallest block: a whole one; one without a mark
    for (int l = 0; l <= max_level; ++l) {
        block_begin.push_back(static_cast<int>(blocks.size()));
        const int b = level_begin[l], e = level_begin[l + 1], n = e - b;
        int ob = b, oe = e;   // the leaves the blocks may take
        if (!block_span.empty()) {
            const auto at = [&](uint64_t key) { return static_cast<int>(std::lower_bound(mkey_.begin() + b, mkey_.begin() + e, key) - mkey_.begin()); };
            ob = at(block_span[static_cast<size_t>(l)][0]);
            oe = std::max(ob, at(block_span[static_cast<size_t>(l)][1]));
        }
        whole.assign(static_cast<size_t>(n), 0);
        plain.assign(static_cast<size_t>(n), 0);
        regular.assign(static_cast<size_t>(oe - ob), 0);
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
        for (int c = b; c < e; ++c) {
            if (!whole_block(c, e, kMinBlock)) continue;
            whole[static_cast<size_t>(c - b)] = 1;
            bool ok = true;
            for (int q = 0; q < least && ok && !marks.empty(); ++q) ok = mark(c + q) == BlockMark::None;
            plain[static_cast<size_t>(c - b)] = ok;
        }
        // d: a step from the cell (or block) x; -1, false: no leaf (whole block without a mark) of this level there
        const auto leaf_at = [&](const int* x, int di, int dj, int dk) {
            int i = x[0] + di, j = x[1] + dj, k = x[2] + dk;
            return wrap(l, i, j, k) ? find(l, i, j, k) : -1;
        };
        const auto outside = [&](const int* x, int di, int dj, int dk) {
            int i = x[0] + di, j = x[1] + dj, k = x[2] + dk;
            return !wrap(l, i, j, k);
        };
        const auto block_at = [&](const int* x, int di, int dj, int dk) {
            const int c = leaf_at(x, di * kMinBlock, dj * kMinBlock, dk * kMinBlock);
            return c >= 0 && plain[static_cast<size_t>(c - b)];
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
#pragma omp parallel for schedule(static) if (oe - ob >= kOmpMinCellWork)
        for (int c = ob; c < oe; ++c) {
            if (!whole[static_cast<size_t>(c - b)] || c + least > oe) continue;
            const int x[3] = {ci[c], cj[c], ck[c]};
            char* const r = regular.data() + (c - ob);
            if (plain[static_cast<size_t>(c - b)] && around([&](const int(&d)[3]) { return block_at(x, d[0], d[1], d[2]); })) {
                std::fill(r, r + least, char(1));
                continue;
            }
            // a step ends in this block or in one of those round it (reach < kMinBlock): where that block is plain it ends in a leaf without a mark
            char plain_at[27] = {};
            for (int g = 0; g < (dim == 3 ? 27 : 9); ++g) plain_at[g] = block_at(x, g % 3 - 1, g / 3 % 3 - 1, dim == 3 ? g / 9 - 1 : 0);
            const auto ends_plain = [&](const int* y, int di, int dj, int dk) {
                const int gi = (y[0] + di - x[0] + kMinBlock) / kMinBlock, gj = (y[1] + dj - x[1] + kMinBlock) / kMinBlock, gk = dim == 3 ? (y[2] + dk - x[2] + kMinBlock) / kMinBlock : 0;
                return plain_at[(gk * 3 + gj) * 3 + gi] != 0;
            };
            for (int q = 0; q < least; ++q) {
                const int y[3] = {ci[c + q], cj[c + q], ck[c + q]};
                r[q] = mark(c + q) == BlockMark::None && around([&](const int(&d)[3]) {
                    const bool across = std::abs(d[0]) + std::abs(d[1]) + std::abs(d[2]) == 1;
                    int side = 0;   // (of a step across a side)
                    while (d[side / 2] != (side % 2 ? 1 : -1)) ++side;
                    for (int t = 1; t <= (across ? reach : 1); ++t) {
                        if (ends_plain(y, t * d[0], t * d[1], t * d[2])) continue;
                        const int o = leaf_at(y, t * d[0], t * d[1], t * d[2]);
                        // the ghost layers of a side of the domain (across an edge: the steps across its two sides decide)
                        if (o < 0 && (!across || (!(block_rule.apart >> side & 1) && t > ((block_rule.sides >> side & 1) ? 0 : 1))) && outside(y, t * d[0], t * d[1], t * d[2])) break;
                        if (o < 0 || (across && (mark(o) == BlockMark::Reach || (t == 1 && mark(o) == BlockMark::Beside)))) return false;
                    }
                    return true;
                });
            }
        }
        choose_blocks(ob, oe, max_block(dim), regular, blocks, inner.data() + ob);
    }
    block_begin.push_back(static_cast<int>(blocks.size()));
}

}   // namespace fv
