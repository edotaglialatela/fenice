// The state each leaf had at the start of its level's previous step (CellAdvance: the time extrapolation at the level jumps),
// held by leaf key so that it follows the leaf through a remesh and, with ranks, to its new owner (CellParallel).
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "fv/CellKey.hpp"
#include "fv/CellMesh.hpp"

namespace fv {

// Previous states of the leaves of each level. A leaf that was made since (a child, a parent) has none: the zero state (rho = 0).
struct LeafHistory {
    struct Level {
        bool have = false;           // the level has a history: the same on every rank
        std::vector<uint64_t> key;   // the leaves P belongs to
        Field P;                     // one state per key
    };
    std::vector<Level> level;

    static constexpr size_t kRecord = 4 + static_cast<size_t>(kNVar);   // a message record: level, i, j, k, state

    bool any() const {
        return std::any_of(level.begin(), level.end(), [](const Level& h) { return h.have; });
    }

    // Level l in the order of the leaves [b, e) of `m`: a leaf that stayed keeps its state, any other gets the zero state.
    void align(const CellMesh& m, int l, int b, int e) {
        Level& h = level[static_cast<size_t>(l)];
        const size_t n = static_cast<size_t>(e - b);
        std::vector<uint64_t> now(n);
        for (size_t c = 0; c < n; ++c) {
            const size_t q = static_cast<size_t>(b) + c;
            now[c] = m.key_of(m.ci[q], m.cj[q], m.dim == 3 ? m.ck[q] : 0);
        }
        if (now == h.key && h.P.size() == n) return;
        std::vector<std::pair<uint64_t, size_t>> old(h.key.size());
        for (size_t c = 0; c < h.key.size(); ++c) old[c] = {h.key[c], c};
        std::sort(old.begin(), old.end());
        Field P(n, State{});
        for (size_t c = 0; c < n; ++c) {
            const auto it = std::lower_bound(old.begin(), old.end(), std::make_pair(now[c], size_t(0)));
            if (it != old.end() && it->first == now[c]) P[c] = h.P[it->second];
        }
        h.key.swap(now);
        h.P.swap(P);
    }

    static void pack(std::vector<double>& to, int l, int i, int j, int k, const State& s) {
        to.push_back(l);
        to.push_back(i);
        to.push_back(j);
        to.push_back(k);
        to.insert(to.end(), s.begin(), s.end());
    }

    // The levels that have a history hold the records of `parts` from now on (in any order: align sorts them out).
    void unpack(int dim, const std::vector<std::vector<double>>& parts) {
        for (Level& h : level)
            if (h.have) {
                h.key.clear();
                h.P.clear();
            }
        for (const std::vector<double>& a : parts)
            for (size_t e = 0; e + kRecord <= a.size(); e += kRecord) {
                Level& h = level[static_cast<size_t>(a[e])];
                h.key.push_back(cell_key(dim, static_cast<int>(a[e + 1]), static_cast<int>(a[e + 2]), static_cast<int>(a[e + 3])));
                State s;
                for (size_t q = 0; q < static_cast<size_t>(kNVar); ++q) s[q] = a[e + 4 + q];
                h.P.push_back(s);
            }
    }
};

}   // namespace fv
