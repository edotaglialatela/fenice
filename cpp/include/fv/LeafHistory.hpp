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
        long long version = -1;      // key and P are those of the leaves [b, e) of this version of the mesh (-1: not known)
        int b = 0, e = 0;
    };
    std::vector<Level> level;

    static constexpr size_t kRun = 512;   // leaves a thread aligns at a time
    static constexpr size_t kRecord = 4 + static_cast<size_t>(kNVar);   // a message record: level, i, j, k, state

    bool any() const {
        return std::any_of(level.begin(), level.end(), [](const Level& h) { return h.have; });
    }

    // Level l in the order of the leaves [b, e) of `m`: a leaf that stayed keeps its state, any other gets the zero state.
    void align(const CellMesh& m, int l, int b, int e) {
        Level& h = level[static_cast<size_t>(l)];
        const size_t n = static_cast<size_t>(e - b);
        if (h.version == m.version && h.b == b && h.e == e && h.P.size() == n) return;   // (every step between two remeshes)
        h.version = m.version;
        h.b = b;
        h.e = e;
        std::vector<uint64_t> now(m.leaf_keys().begin() + b, m.leaf_keys().begin() + e);
        if (now == h.key && h.P.size() == n) return;   // the remesh left the level as it was
        if (!std::is_sorted(h.key.begin(), h.key.end())) sort(h);   // records from several ranks
        // the leaves of a level are in key order, so one pass over the old keys finds them all (each run of leaves from its first key on)
        Field P(n, State{});
        const int runs = static_cast<int>((n + kRun - 1) / kRun);
#pragma omp parallel for schedule(static) if (runs > 1)
        for (int r = 0; r < runs; ++r) {
            const size_t c0 = static_cast<size_t>(r) * kRun, c1 = std::min(n, c0 + kRun);
            size_t o = static_cast<size_t>(std::lower_bound(h.key.begin(), h.key.end(), now[c0]) - h.key.begin());
            for (size_t c = c0; c < c1; ++c) {
                while (o < h.key.size() && h.key[o] < now[c]) ++o;
                if (o < h.key.size() && h.key[o] == now[c]) P[c] = h.P[o];
            }
        }
        h.key.swap(now);
        h.P.swap(P);
    }

    static void sort(Level& h) {   // key and P in key order
        std::vector<std::pair<uint64_t, size_t>> order(h.key.size());
        for (size_t c = 0; c < h.key.size(); ++c) order[c] = {h.key[c], c};
        std::sort(order.begin(), order.end());
        Field P(h.P.size());
        for (size_t c = 0; c < order.size(); ++c) {
            h.key[c] = order[c].first;
            P[c] = h.P[order[c].second];
        }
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
                h.version = -1;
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
