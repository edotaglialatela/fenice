#include "fv/CellParallel.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "CellParallelDetail.hpp"
#include "fv/CellFlux.hpp"
#include "fv/CellRemesh.hpp"

namespace fv {

using detail::cell_morton;
using detail::kNoKey;
using detail::leaf_key;

int CellParallel::owner_of(int level, uint64_t key) const {
    const std::vector<uint64_t>& sp = split_[static_cast<size_t>(level)];
    // the last rank whose first key is <= key (ranks with an empty block share the first key of the next one)
    return static_cast<int>(std::upper_bound(sp.begin(), sp.end() - 1, key) - sp.begin()) - 1;
}

std::vector<long long> CellParallel::block_starts(const std::vector<long long>& w, int R) {
    const long long n = static_cast<long long>(w.size());
    std::vector<long long> st(static_cast<size_t>(R) + 1, n);
    long long W = 0;
    for (const long long x : w) W += x;
    long long p = 0, through = n > 0 ? w[0] : 0;   // `through`: the weight of the leaves up to p, p included
    for (int r = 0; r < R; ++r) {
        if (W == 0) {
            st[static_cast<size_t>(r)] = 0;
            continue;
        }
        const long long T = W / R * r + W % R * r / R;   // floor(W r / R) without the product W r
        while (through <= T) through += w[static_cast<size_t>(++p)];
        st[static_cast<size_t>(r)] = p;
    }
    return st;
}

long long CellParallel::leaf_weight(int level, int i, int j, int k) const {
    if (weight_override) return weight_override(level, i, j, k);
    return engine_.partition_weight(mesh_, level, i, j, k);
}

std::vector<long long> CellParallel::level_blocks(const CellMesh& g, int l) const {
    const int b = g.level_begin[static_cast<size_t>(l)], e = g.level_begin[static_cast<size_t>(l) + 1];
    std::vector<long long> w(static_cast<size_t>(e - b));
    for (int c = b; c < e; ++c) w[static_cast<size_t>(c - b)] = leaf_weight(l, g.ci[static_cast<size_t>(c)], g.cj[static_cast<size_t>(c)], g.ck[static_cast<size_t>(c)]);
    return block_starts(w, comm_.size);
}

void CellParallel::partition(const CellMesh* whole, const GlobalFacts* facts) {
    if (!partition_local(whole, facts))
        throw std::logic_error("CellParallel::partition: the leaves this rank keeps do not cover what its faces read");
    partition_exchange();
}

bool CellParallel::partition_local(const CellMesh* whole, const GlobalFacts* facts) {
    if (localized_) throw std::logic_error("CellParallel::partition: the mesh is localized (globalize() first)");
    // `whole`: the mesh is a partial one (CellMesh::build_from) and the splitters, the levels present and the global indices of the
    // blocks are those of the whole mesh; a face that reads what the rank does not keep makes this return false (nothing
    // communicated yet), on a whole mesh it is an error
    const CellMesh& g = whole ? *whole : mesh_;
    const int N = mesh_.num_leaves(), R = comm_.size, M = mesh_.max_level, me = comm_.rank;
    // splitters: each level cut into contiguous blocks of equal count along its Morton order; rank r owns at level l the keys
    // [split[l][r], split[l][r + 1])
    level_present_.assign(static_cast<size_t>(M) + 1, 0);
    split_.assign(static_cast<size_t>(M) + 1, std::vector<uint64_t>(static_cast<size_t>(R) + 1, kNoKey));
    ob_.assign(static_cast<size_t>(R), std::vector<int>(static_cast<size_t>(M) + 1, 0));
    oe_ = ob_;
    long long b = 0;   // the index of the first leaf of the level in the whole mesh
    for (int l = 0; l <= M; ++l) {
        const long long n = facts ? facts->count[static_cast<size_t>(l)] : g.level_begin[l + 1] - g.level_begin[l];
        level_present_[static_cast<size_t>(l)] = n > 0;
        // blocks of equal weight (the facts carry the positions the bisection found; the whole mesh gives them by its prefix sums)
        const std::vector<long long> st = facts ? facts->pos[static_cast<size_t>(l)] : level_blocks(g, l);
        for (int r = 0; r < R; ++r) {
            const int s0 = static_cast<int>(b + st[static_cast<size_t>(r)]), s1 = static_cast<int>(b + st[static_cast<size_t>(r) + 1]);
            ob_[static_cast<size_t>(r)][static_cast<size_t>(l)] = s0;
            oe_[static_cast<size_t>(r)][static_cast<size_t>(l)] = s1;
            if (facts) split_[static_cast<size_t>(l)][static_cast<size_t>(r)] = facts->split[static_cast<size_t>(l)][static_cast<size_t>(r)];
            else if (s0 < b + n) split_[static_cast<size_t>(l)][static_cast<size_t>(r)] = leaf_key(g, s0);
        }
        b += n;
    }
    owner_.resize(static_cast<size_t>(N));
#pragma omp parallel for schedule(static) if (N >= kOmpMinWork)
    for (int c = 0; c < N; ++c) owner_[static_cast<size_t>(c)] = owner_of(mesh_.level[static_cast<size_t>(c)], leaf_key(mesh_, c));

    try {
        // what this rank computes and reads: `held` every leaf it reads, `stage` those read in a stage of their own level (by the
        // faces of that level, the ghost fill, the mass-flow averages)
        stage_mask_.assign(static_cast<size_t>(N), 0);
        std::vector<char>& stage = stage_mask_;
        std::vector<char> held(static_cast<size_t>(N), 0);
        CellFluxEngine::Partition part;
        part.face_active.assign(mesh_.faces.size(), 0);
        part.leaf_owned.assign(static_cast<size_t>(N), 0);
        for (int c = 0; c < N; ++c)
            if (owner_[static_cast<size_t>(c)] == me) part.leaf_owned[static_cast<size_t>(c)] = held[static_cast<size_t>(c)] = 1;
        if (whole) {   // the owned leaves must see every side: a partial mesh that is too small shows here, before anything is sent
            for (int c = 0; c < N; ++c)
                if (owner_[static_cast<size_t>(c)] == me)
                    for (int s = 0; s < mesh_.sides(); ++s)
                        if (mesh_.neighbour(c, static_cast<Face>(s)).kind == CellNeighbour::Kind::Outside) return false;
        }
        std::vector<int> reads;
        for (size_t f = 0; f < mesh_.faces.size(); ++f) {
            const CellFace& face = mesh_.faces[f];
            bool mine;
            if (face.kind == CellFaceKind::Boundary) {
                mine = owner_[static_cast<size_t>(face.left >= 0 ? face.left : face.right)] == me;
            } else if (face.left == kOutside || face.right == kOutside) {
                // a face at the edge of what the rank keeps: it must not be one the rank computes
                const int in = face.left == kOutside ? face.right : face.left;
                if (in == kOutside) continue;
                // (a coarse-fine face is computed by the owner of its finer leaf only)
                if (owner_[static_cast<size_t>(in)] == me && (face.kind == CellFaceKind::Interior || mesh_.level[static_cast<size_t>(in)] >= face.level))
                    return false;
                continue;
            } else if (face.kind == CellFaceKind::CoarseFine) {   // the owner of the finer leaf
                mine = owner_[static_cast<size_t>(mesh_.level[face.left] > mesh_.level[face.right] ? face.left : face.right)] == me;
            } else {   // both owners
                mine = owner_[static_cast<size_t>(face.left)] == me || owner_[static_cast<size_t>(face.right)] == me;
            }
            if (!mine) continue;
            part.face_active[f] = 1;
            reads.clear();
            engine_.face_dependencies(mesh_, static_cast<int>(f), reads);
            for (const int c : reads) {
                held[static_cast<size_t>(c)] = 1;
                if (mesh_.level[static_cast<size_t>(c)] == face.level) stage[static_cast<size_t>(c)] = 1;
            }
        }
        // the ghost-cell wall: a rank filling a ghost leaf (finest level) reads the fluid leaves of its image point
        for (const auto& gr : engine_.ghost_reads())
            if (stage[static_cast<size_t>(gr.first)]) stage[static_cast<size_t>(gr.second)] = held[static_cast<size_t>(gr.second)] = 1;
        for (int c = 0; c < N; ++c)   // (a ghost leaf with an image leaf this rank does not keep: the images are not complete)
            if (engine_.ghost_incomplete(c) && (stage[static_cast<size_t>(c)] || owner_[static_cast<size_t>(c)] == me)) return false;
        // the mass-flow averages read their side leaves on every rank, at every stage
        std::vector<char> mf(static_cast<size_t>(N), 0);
        engine_.mass_flow_dependencies(mesh_, mf);
        for (int c = 0; c < N; ++c)
            if (mf[static_cast<size_t>(c)]) stage[static_cast<size_t>(c)] = held[static_cast<size_t>(c)] = 1;
        // the solid reset reads the neighbours of the solid leaves it updates (ghost-cell wall: the image leaves of the ghost leaves)
        for (const auto& gr : engine_.ghost_reads())
            if (owner_[static_cast<size_t>(gr.first)] == me) held[static_cast<size_t>(gr.second)] = 1;
        if (engine_.has_body())
            for (int c = 0; c < N; ++c)
                if (owner_[static_cast<size_t>(c)] == me && engine_.solid()[static_cast<size_t>(c)])
                    for (int s = 0; s < mesh_.sides(); ++s) {
                        const CellNeighbour nb = mesh_.neighbour(c, static_cast<Face>(s));
                        for (const int n : {nb.a, nb.b, nb.c, nb.d})   // (c, d: the 3-D finer leaves; -1 otherwise)
                            if (n >= 0) held[static_cast<size_t>(n)] = 1;
                    }
        part.leaf_held = held;
        face_active_ = part.face_active;
        held_.swap(held);
        engine_.set_partition(mesh_, part);
    } catch (const std::logic_error&) {
        if (!whole) throw;
        return false;
    }

    // receive lists (in the order of the leaves, which is the order of (level, key)) and the requests to the owners: (2 level +
    // stage, i, j[, k]) per leaf
    const std::vector<char> no_body;
    const std::vector<char>& solid = engine_.has_body() ? engine_.solid() : no_body;
    stage_.assign(static_cast<size_t>(M) + 1, {});
    final_.assign(static_cast<size_t>(M) + 1, {});
    reg_.assign(static_cast<size_t>(M) + 1, {});
    const auto size_lists = [R](Lists& li) {
        li.send.assign(static_cast<size_t>(R), {});
        li.recv.assign(static_cast<size_t>(R), {});
    };
    for (int l = 0; l <= M; ++l) {
        size_lists(stage_[static_cast<size_t>(l)]);
        size_lists(final_[static_cast<size_t>(l)]);
        size_lists(reg_[static_cast<size_t>(l)]);
    }
    same_.assign(static_cast<size_t>(M) + 1, {});
    for (int l = 0; l <= M; ++l) size_lists(same_[static_cast<size_t>(l)]);
    size_lists(solid_);
    req_.assign(static_cast<size_t>(R), {});
    for (int c = 0; c < N; ++c) {
        const int o = owner_[static_cast<size_t>(c)];
        if (!held_[static_cast<size_t>(c)] || o == me) continue;
        const int l = mesh_.level[static_cast<size_t>(c)];
        const bool st = stage_mask_[static_cast<size_t>(c)] != 0;
        final_[static_cast<size_t>(l)].recv[static_cast<size_t>(o)].push_back(c);
        if (st) stage_[static_cast<size_t>(l)].recv[static_cast<size_t>(o)].push_back(c);
        if (!solid.empty() && solid[static_cast<size_t>(c)]) solid_.recv[static_cast<size_t>(o)].push_back(c);
        std::vector<double>& q = req_[static_cast<size_t>(o)];
        q.push_back(2.0 * l + (st ? 1.0 : 0.0));
        q.push_back(static_cast<double>(mesh_.ci[static_cast<size_t>(c)]));
        q.push_back(static_cast<double>(mesh_.cj[static_cast<size_t>(c)]));
        if (mesh_.dim == 3) q.push_back(static_cast<double>(mesh_.ck[static_cast<size_t>(c)]));
    }
    return true;
}

void CellParallel::partition_exchange() {
    const int N = mesh_.num_leaves(), R = comm_.size, M = mesh_.max_level, me = comm_.rank;
    const std::vector<char> no_body;
    const std::vector<char>& solid = engine_.has_body() ? engine_.solid() : no_body;
    if (R > 1) {
        // the number of requests each rank sends to each other rank, then the requests
        std::vector<std::vector<double>> cnt_send(static_cast<size_t>(R)), cnt_recv(static_cast<size_t>(R));
        for (int r = 0; r < R; ++r)
            if (r != me) {
                cnt_send[static_cast<size_t>(r)].assign(1, static_cast<double>(req_[static_cast<size_t>(r)].size()));
                cnt_recv[static_cast<size_t>(r)].assign(1, 0.0);
            }
        comm_.exchange(cnt_send, cnt_recv);
        std::vector<std::vector<double>> got(static_cast<size_t>(R));
        for (int r = 0; r < R; ++r)
            if (r != me) got[static_cast<size_t>(r)].resize(static_cast<size_t>(cnt_recv[static_cast<size_t>(r)][0]));
        comm_.exchange(req_, got);
        for (int r = 0; r < R; ++r) {
            const std::vector<double>& q = got[static_cast<size_t>(r)];
            const size_t rec = mesh_.dim == 3 ? 4 : 3;
            for (size_t k = 0; k + rec <= q.size(); k += rec) {
                const int code = static_cast<int>(q[k]), l = code / 2;
                const int c = mesh_.find(l, static_cast<int>(q[k + 1]), static_cast<int>(q[k + 2]), rec == 4 ? static_cast<int>(q[k + 3]) : 0);
                if (c < 0 || owner_[static_cast<size_t>(c)] != me) throw std::logic_error("CellParallel: a request for a leaf this rank does not own");
                final_[static_cast<size_t>(l)].send[static_cast<size_t>(r)].push_back(c);
                if (code & 1) stage_[static_cast<size_t>(l)].send[static_cast<size_t>(r)].push_back(c);
                if (!solid.empty() && solid[static_cast<size_t>(c)]) solid_.send[static_cast<size_t>(r)].push_back(c);
            }
        }
    }
    std::vector<std::vector<double>>().swap(req_);
    std::vector<char>().swap(stage_mask_);

    // registers of the coarse-fine faces whose two leaves have different owners, listed by (fine leaf, its side) on both ranks
    std::vector<int> ob(static_cast<size_t>(M) + 1, 0), oe(static_cast<size_t>(M) + 1, 0);   // this rank's owned leaves of each level
    for (int l = 0; l <= M; ++l) {
        ob[static_cast<size_t>(l)] = oe[static_cast<size_t>(l)] = mesh_.level_begin[l];
        bool first = true;
        for (int c = mesh_.level_begin[l]; c < mesh_.level_begin[l + 1]; ++c)
            if (owner_[static_cast<size_t>(c)] == me) {
                if (first) ob[static_cast<size_t>(l)] = c;
                first = false;
                oe[static_cast<size_t>(l)] = c + 1;
            }
    }
    for (int l = 1; l <= M; ++l) {
        Lists& rl = reg_[static_cast<size_t>(l)];
        const int ns = mesh_.sides();
        for (int c = ob[static_cast<size_t>(l)]; c < oe[static_cast<size_t>(l)]; ++c)
            for (int s = 0; s < ns; ++s) {   // owned fine leaves: send to the owner of a coarser neighbour
                const CellNeighbour nb = mesh_.neighbour(c, static_cast<Face>(s));
                if (nb.kind != CellNeighbour::Kind::Coarser) continue;
                const int oc = owner_[static_cast<size_t>(nb.a)];
                if (oc != me) rl.send[static_cast<size_t>(oc)].push_back(mesh_.side_face[static_cast<size_t>(mesh_.side_ptr[static_cast<size_t>(ns) * c + s])]);
            }
        std::vector<std::vector<std::array<int, 3>>> in(static_cast<size_t>(R));   // (fine leaf, side, face) per fine owner
        for (int C = ob[static_cast<size_t>(l) - 1]; C < oe[static_cast<size_t>(l) - 1]; ++C)
            for (int s = 0; s < ns; ++s) {   // owned coarse leaves: receive from the owners of the finer neighbours
                const CellNeighbour nb = mesh_.neighbour(C, static_cast<Face>(s));
                if (nb.kind != CellNeighbour::Kind::Finer) continue;
                const int fs = static_cast<int>(opposite(static_cast<Face>(s)));
                for (const int fl : {nb.a, nb.b, nb.c, nb.d}) {   // (2 finer leaves in 2-D, 4 in 3-D)
                    if (fl < 0) continue;
                    const int of = owner_[static_cast<size_t>(fl)];
                    if (of != me)
                        in[static_cast<size_t>(of)].push_back({fl, fs, mesh_.side_face[static_cast<size_t>(mesh_.side_ptr[static_cast<size_t>(ns) * fl + fs])]});
                }
            }
        for (int r = 0; r < R; ++r) {
            std::vector<std::array<int, 3>>& v = in[static_cast<size_t>(r)];
            std::sort(v.begin(), v.end());
            for (const std::array<int, 3>& e : v) rl.recv[static_cast<size_t>(r)].push_back(e[2]);
        }
    }

    // same-level faces between leaves of two owners (MUSCL-Hancock hands the predicted side states of the leaf a rank owns to the other
    // owner, who computes the face too): the faces by (the sender's leaf, its side), the order both ranks can work out alone
    for (int l = 0; l <= M; ++l) {
        Lists& sl = same_[static_cast<size_t>(l)];
        const int ns = mesh_.sides();
        std::vector<std::vector<std::array<int, 3>>> in(static_cast<size_t>(R));   // (sender's leaf, its side, face) per sender
        for (int c = ob[static_cast<size_t>(l)]; c < oe[static_cast<size_t>(l)]; ++c)
            for (int s = 0; s < ns; ++s) {
                const CellNeighbour nb = mesh_.neighbour(c, static_cast<Face>(s));
                if (nb.kind != CellNeighbour::Kind::Same) continue;
                const int o = owner_[static_cast<size_t>(nb.a)];
                if (o == me) continue;
                const int f = mesh_.side_face[static_cast<size_t>(mesh_.side_ptr[static_cast<size_t>(ns) * c + s])];
                sl.send[static_cast<size_t>(o)].push_back(f);
                in[static_cast<size_t>(o)].push_back({nb.a, static_cast<int>(opposite(static_cast<Face>(s))), f});
            }
        for (int r = 0; r < R; ++r) {
            std::vector<std::array<int, 3>>& v = in[static_cast<size_t>(r)];
            std::sort(v.begin(), v.end());
            for (const std::array<int, 3>& e : v) sl.recv[static_cast<size_t>(r)].push_back(e[2]);
        }
    }

    if (poison)
        for (int c = 0; c < N; ++c)
            if (!held_[static_cast<size_t>(c)]) mesh_.U[static_cast<size_t>(c)].fill(std::numeric_limits<double>::quiet_NaN());
}

void CellParallel::push_leaves(const Lists& lists) {
    if (comm_.size <= 1) return;
    std::vector<std::vector<double>> send(static_cast<size_t>(comm_.size)), recv(static_cast<size_t>(comm_.size));
    for (int r = 0; r < comm_.size; ++r) {
        for (const int c : lists.send[static_cast<size_t>(r)])
            send[static_cast<size_t>(r)].insert(send[static_cast<size_t>(r)].end(), mesh_.U[static_cast<size_t>(c)].begin(),
                                                mesh_.U[static_cast<size_t>(c)].end());
        recv[static_cast<size_t>(r)].resize(lists.recv[static_cast<size_t>(r)].size() * kNVar);
    }
    comm_.exchange(send, recv);
    for (int r = 0; r < comm_.size; ++r) {
        size_t k = 0;
        for (const int c : lists.recv[static_cast<size_t>(r)])
            for (int q = 0; q < kNVar; ++q) mesh_.U[static_cast<size_t>(c)][static_cast<size_t>(q)] = recv[static_cast<size_t>(r)][k++];
    }
}

void CellParallel::exchange_stage(int level) { push_leaves(stage_[static_cast<size_t>(level)]); }

void CellParallel::exchange_flags(int level, std::vector<char>& flags) {
    if (comm_.size <= 1) return;
    const Lists& lists = stage_[static_cast<size_t>(level)];
    std::vector<std::vector<double>> send(static_cast<size_t>(comm_.size)), recv(static_cast<size_t>(comm_.size));
    for (int r = 0; r < comm_.size; ++r) {
        for (const int c : lists.send[static_cast<size_t>(r)]) send[static_cast<size_t>(r)].push_back(flags[static_cast<size_t>(c)] ? 1.0 : 0.0);
        recv[static_cast<size_t>(r)].resize(lists.recv[static_cast<size_t>(r)].size());
    }
    comm_.exchange(send, recv);
    for (int r = 0; r < comm_.size; ++r) {
        size_t k = 0;
        for (const int c : lists.recv[static_cast<size_t>(r)]) flags[static_cast<size_t>(c)] = recv[static_cast<size_t>(r)][k++] != 0.0 ? 1 : 0;
    }
}

void CellParallel::exchange_final(int level) { push_leaves(final_[static_cast<size_t>(level)]); }

void CellParallel::exchange_solid() {
    push_leaves(solid_);
    for (int l = 0; l <= mesh_.max_level; ++l) engine_.force_level(mesh_, mesh_.U, l);
}

void CellParallel::exchange_registers(int level) {
    if (comm_.size <= 1) return;
    const Lists& rl = reg_[static_cast<size_t>(level)];
    std::vector<std::vector<double>> send(static_cast<size_t>(comm_.size)), recv(static_cast<size_t>(comm_.size));
    for (int r = 0; r < comm_.size; ++r) {
        for (const int f : rl.send[static_cast<size_t>(r)]) {
            State conv, visc;
            engine_.get_register(f, conv, visc);
            send[static_cast<size_t>(r)].insert(send[static_cast<size_t>(r)].end(), conv.begin(), conv.end());
            send[static_cast<size_t>(r)].insert(send[static_cast<size_t>(r)].end(), visc.begin(), visc.end());
        }
        recv[static_cast<size_t>(r)].resize(rl.recv[static_cast<size_t>(r)].size() * 2 * kNVar);
    }
    comm_.exchange(send, recv);
    for (int r = 0; r < comm_.size; ++r) {
        size_t k = 0;
        for (const int f : rl.recv[static_cast<size_t>(r)]) {
            State conv, visc;
            for (int q = 0; q < kNVar; ++q) conv[static_cast<size_t>(q)] = recv[static_cast<size_t>(r)][k++];
            for (int q = 0; q < kNVar; ++q) visc[static_cast<size_t>(q)] = recv[static_cast<size_t>(r)][k++];
            engine_.set_register(f, conv, visc);
        }
    }
}

namespace {
// The side of a coarse-fine face that belongs to its coarse leaf (true: the right one)
// (a localized mesh does not keep a fine leaf that only another rank touches: its side of the face is kOutside)
bool coarse_is_right(const CellMesh& m, int f) {
    const CellFace& face = m.faces[static_cast<size_t>(f)];
    if (face.left < 0) return true;
    if (face.right < 0) return false;
    return m.level[static_cast<size_t>(face.left)] > m.level[static_cast<size_t>(face.right)];
}
}   // namespace

void CellParallel::exchange_limited(int level) {
    if (comm_.size <= 1 || level + 1 > mesh_.max_level) return;
    const Lists& rl = reg_[static_cast<size_t>(level) + 1];
    std::vector<std::vector<double>> send(static_cast<size_t>(comm_.size)), recv(static_cast<size_t>(comm_.size));
    for (int r = 0; r < comm_.size; ++r) {
        for (const int f : rl.send[static_cast<size_t>(r)]) {   // the fine owner computed the face: the coarse side's limited state
            const State& s = engine_.side_state(f, coarse_is_right(mesh_, f));
            send[static_cast<size_t>(r)].insert(send[static_cast<size_t>(r)].end(), s.begin(), s.end());
        }
        recv[static_cast<size_t>(r)].resize(rl.recv[static_cast<size_t>(r)].size() * kNVar);
    }
    comm_.exchange(send, recv);
    for (int r = 0; r < comm_.size; ++r) {
        size_t k = 0;
        for (const int f : rl.recv[static_cast<size_t>(r)]) {
            State s;
            for (int q = 0; q < kNVar; ++q) s[static_cast<size_t>(q)] = recv[static_cast<size_t>(r)][k++];
            engine_.set_side_state(f, coarse_is_right(mesh_, f), s);
        }
    }
}

void CellParallel::exchange_predicted(int level) {
    if (comm_.size <= 1) return;
    const Lists& sl = same_[static_cast<size_t>(level)];
    const bool jump = level + 1 <= mesh_.max_level;
    const Lists* rl = jump ? &reg_[static_cast<size_t>(level) + 1] : nullptr;
    const int me = comm_.rank;
    // the entry of a same-level face that belongs to the leaf this rank owns (to send) or does not (to receive)
    const auto own_right = [&](int f) {
        const int right = mesh_.faces[static_cast<size_t>(f)].right;
        return right >= 0 && owner_[static_cast<size_t>(right)] == me;
    };
    std::vector<std::vector<double>> send(static_cast<size_t>(comm_.size)), recv(static_cast<size_t>(comm_.size));
    for (int r = 0; r < comm_.size; ++r) {
        std::vector<double>& out = send[static_cast<size_t>(r)];
        for (const int f : sl.send[static_cast<size_t>(r)]) {
            const State& s = engine_.side_state(f, own_right(f));
            out.insert(out.end(), s.begin(), s.end());
        }
        size_t n = sl.recv[static_cast<size_t>(r)].size();
        if (rl) {
            for (const int f : rl->recv[static_cast<size_t>(r)]) {   // the coarse owner: its predicted side, to the owners of the fine leaves
                const State& s = engine_.side_state(f, coarse_is_right(mesh_, f));
                out.insert(out.end(), s.begin(), s.end());
            }
            n += rl->send[static_cast<size_t>(r)].size();
        }
        recv[static_cast<size_t>(r)].resize(n * kNVar);
    }
    comm_.exchange(send, recv);
    for (int r = 0; r < comm_.size; ++r) {
        size_t k = 0;
        const auto take = [&]() {
            State s;
            for (int q = 0; q < kNVar; ++q) s[static_cast<size_t>(q)] = recv[static_cast<size_t>(r)][k++];
            return s;
        };
        for (const int f : sl.recv[static_cast<size_t>(r)]) engine_.set_side_state(f, !own_right(f), take());
        if (rl)
            for (const int f : rl->send[static_cast<size_t>(r)]) engine_.set_side_state(f, coarse_is_right(mesh_, f), take());
    }
}

void CellParallel::localize() {
    if (localized_) throw std::logic_error("CellParallel::localize: already localized");
    if (face_active_.size() != mesh_.faces.size() || held_.size() != static_cast<size_t>(mesh_.num_leaves()))
        throw std::logic_error("CellParallel::localize: partition() was not called for this mesh");
    const int me = comm_.rank;
    // the faces to keep: those this rank computes, every face of an owned leaf (the gather of its residual, the registers) and
    // the faces of the mass-flow inlets
    std::vector<char> keep_face = face_active_;
    for (size_t f = 0; f < keep_face.size(); ++f) {
        const CellFace& face = mesh_.faces[f];
        if ((face.left >= 0 && owner_[static_cast<size_t>(face.left)] == me) || (face.right >= 0 && owner_[static_cast<size_t>(face.right)] == me))
            keep_face[f] = 1;
    }
    engine_.mass_flow_faces(keep_face);
    std::vector<int> leaf_map, face_map;
    mesh_.keep_partial(held_, keep_face, leaf_map, face_map);
    engine_.localize(mesh_, leaf_map, face_map);
    // this object's lists: leaf indices (stage, final, solid) and face indices (registers)
    const auto remap = [](std::vector<std::vector<int>>& v, const std::vector<int>& map) {
        for (std::vector<int>& row : v)
            for (int& k : row) {
                k = map[static_cast<size_t>(k)];
                if (k < 0) throw std::logic_error("CellParallel::localize: a listed leaf or face is not kept");
            }
    };
    for (std::vector<Lists>* ls : {&stage_, &final_})
        for (Lists& li : *ls) {
            remap(li.send, leaf_map);
            remap(li.recv, leaf_map);
        }
    remap(solid_.send, leaf_map);
    remap(solid_.recv, leaf_map);
    for (Lists& li : reg_) {
        remap(li.send, face_map);
        remap(li.recv, face_map);
    }    for (Lists& li : same_) {
        remap(li.send, face_map);
        remap(li.recv, face_map);
    }
    std::vector<int> owner(static_cast<size_t>(mesh_.num_leaves()));
    for (size_t c = 0; c < leaf_map.size(); ++c)
        if (leaf_map[c] >= 0) owner[static_cast<size_t>(leaf_map[c])] = owner_[c];
    owner_.swap(owner);
    held_.assign(static_cast<size_t>(mesh_.num_leaves()), 1);
    for (std::vector<int>& row : ob_) row.assign(row.size(), 0);
    oe_ = ob_;
    for (int l = 0; l <= mesh_.max_level; ++l) {   // this rank's own owned runs (the other ranks' are not known any more)
        ob_[static_cast<size_t>(me)][static_cast<size_t>(l)] = engine_.owned_begin(l);
        oe_[static_cast<size_t>(me)][static_cast<size_t>(l)] = engine_.owned_end(l);
    }
    std::vector<char>().swap(face_active_);
    localized_ = true;
}

bool CellParallel::same_lists(const CellParallel& o) const {
    const auto same = [](const std::vector<Lists>& a, const std::vector<Lists>& b) {
        if (a.size() != b.size()) return false;
        for (size_t l = 0; l < a.size(); ++l)
            if (a[l].send != b[l].send || a[l].recv != b[l].recv) return false;
        return true;
    };
    return same(stage_, o.stage_) && same(final_, o.final_) && same(reg_, o.reg_) && same(same_, o.same_) && solid_.send == o.solid_.send &&
           solid_.recv == o.solid_.recv && owner_ == o.owner_ && held_ == o.held_ && split_ == o.split_ &&
           level_present_ == o.level_present_ && ob_ == o.ob_ && oe_ == o.oe_;
}

void CellParallel::gather_owned(std::vector<double>& all, bool root_only, const Field* values) const {
    const int R = comm_.size, M = mesh_.max_level;
    std::vector<double> send;
    for (int l = 0; l <= M; ++l)
        for (int c = engine_.owned_begin(l); c < engine_.owned_end(l); ++c) {
            send.push_back(l);
            send.push_back(mesh_.ci[static_cast<size_t>(c)]);
            send.push_back(mesh_.cj[static_cast<size_t>(c)]);
            if (mesh_.dim == 3) send.push_back(mesh_.ck[static_cast<size_t>(c)]);
            const State& value = values ? (*values)[static_cast<size_t>(c)] : mesh_.U[static_cast<size_t>(c)];
            send.insert(send.end(), value.begin(), value.end());
        }
    std::vector<int> counts(static_cast<size_t>(R), 1), displs(static_cast<size_t>(R));
    std::vector<double> mine(1, static_cast<double>(send.size())), sizes(static_cast<size_t>(R));
    for (int r = 0; r < R; ++r) displs[static_cast<size_t>(r)] = r;
    if (R > 1) comm_.allgatherv(mine.data(), 1, sizes.data(), counts.data(), displs.data());
    else sizes[0] = mine[0];
    long long total = 0;
    for (int r = 0; r < R; ++r) {
        counts[static_cast<size_t>(r)] = static_cast<int>(sizes[static_cast<size_t>(r)]);
        displs[static_cast<size_t>(r)] = static_cast<int>(total);
        total += counts[static_cast<size_t>(r)];
    }
    if (R > 1 && root_only) {   // every rank sends its records to rank 0
        const int me = comm_.rank;
        std::vector<std::vector<double>> out(static_cast<size_t>(R)), in(static_cast<size_t>(R));
        if (me != 0) out[0].swap(send);
        else
            for (int r = 1; r < R; ++r) in[static_cast<size_t>(r)].resize(static_cast<size_t>(counts[static_cast<size_t>(r)]));
        comm_.exchange(out, in);
        all.clear();
        if (me == 0) {
            all.reserve(static_cast<size_t>(total));
            all.insert(all.end(), send.begin(), send.end());
            for (int r = 1; r < R; ++r) {
                all.insert(all.end(), in[static_cast<size_t>(r)].begin(), in[static_cast<size_t>(r)].end());
                std::vector<double>().swap(in[static_cast<size_t>(r)]);
            }
        }
        return;
    }
    all.resize(static_cast<size_t>(total));
    if (R > 1) comm_.allgatherv(send.data(), static_cast<int>(send.size()), all.data(), counts.data(), displs.data());
    else all = send;
}

void CellParallel::allgather_records(const std::vector<double>& mine, std::vector<double>& all) const {
    const int R = comm_.size;
    if (R <= 1) {
        all = mine;
        return;
    }
    std::vector<int> counts(static_cast<size_t>(R), 1), displs(static_cast<size_t>(R));
    std::vector<double> n(1, static_cast<double>(mine.size())), sizes(static_cast<size_t>(R));
    for (int r = 0; r < R; ++r) displs[static_cast<size_t>(r)] = r;
    comm_.allgatherv(n.data(), 1, sizes.data(), counts.data(), displs.data());
    long long total = 0;
    for (int r = 0; r < R; ++r) {
        counts[static_cast<size_t>(r)] = static_cast<int>(sizes[static_cast<size_t>(r)]);
        displs[static_cast<size_t>(r)] = static_cast<int>(total);
        total += counts[static_cast<size_t>(r)];
    }
    all.resize(static_cast<size_t>(total));
    comm_.allgatherv(mine.data(), static_cast<int>(mine.size()), all.data(), counts.data(), displs.data());
}

void CellParallel::collect(std::vector<int>& level, std::vector<int>& ci, std::vector<int>& cj, Field& U, bool root_only) const {
    if (mesh_.dim == 3) throw std::logic_error("CellParallel::collect: a 3-D mesh needs the k coordinates (the overload with ck)");
    std::vector<int> ck;
    collect(level, ci, cj, ck, U, root_only);
}

void CellParallel::collect(std::vector<int>& level, std::vector<int>& ci, std::vector<int>& cj, std::vector<int>& ck, Field& U,
                           bool root_only) const {
    const int d3 = mesh_.dim == 3 ? 1 : 0;
    const size_t rec = 3 + d3 + kNVar;
    std::vector<double> all;
    gather_owned(all, root_only);
    const size_t n = all.size() / rec;
    std::vector<size_t> order(n);
    for (size_t k = 0; k < n; ++k) order[k] = k;
    std::vector<uint64_t> key(n);
    for (size_t k = 0; k < n; ++k)
        key[k] = cell_morton(mesh_.dim, static_cast<int>(all[rec * k + 1]), static_cast<int>(all[rec * k + 2]),
                             d3 ? static_cast<int>(all[rec * k + 3]) : 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const int la = static_cast<int>(all[rec * a]), lb = static_cast<int>(all[rec * b]);
        return la != lb ? la < lb : key[a] < key[b];
    });
    level.resize(n);
    ci.resize(n);
    cj.resize(n);
    ck.assign(d3 ? n : 0, 0);
    U.resize(n);
    for (size_t k = 0; k < n; ++k) {
        const double* r = &all[rec * order[k]];
        level[k] = static_cast<int>(r[0]);
        ci[k] = static_cast<int>(r[1]);
        cj[k] = static_cast<int>(r[2]);
        if (d3) ck[k] = static_cast<int>(r[3]);
        for (int q = 0; q < kNVar; ++q) U[k][static_cast<size_t>(q)] = r[3 + d3 + q];
    }
}

void CellParallel::collect_field(const Field& values, Field& out, bool root_only) const {
    if (values.size() != mesh_.U.size())
        throw std::invalid_argument("CellParallel::collect_field: the field must match the local mesh");
    const int d3 = mesh_.dim == 3 ? 1 : 0;
    const size_t rec = 3 + d3 + kNVar;
    std::vector<double> all;
    gather_owned(all, root_only, &values);
    const size_t n = all.size() / rec;
    std::vector<size_t> order(n);
    std::vector<uint64_t> key(n);
    for (size_t k = 0; k < n; ++k) {
        order[k] = k;
        key[k] = cell_morton(mesh_.dim, static_cast<int>(all[rec * k + 1]), static_cast<int>(all[rec * k + 2]),
                             d3 ? static_cast<int>(all[rec * k + 3]) : 0);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const int la = static_cast<int>(all[rec * a]), lb = static_cast<int>(all[rec * b]);
        return la != lb ? la < lb : key[a] < key[b];
    });
    out.resize(n);
    for (size_t k = 0; k < n; ++k) {
        const double* r = &all[rec * order[k]];
        for (int q = 0; q < kNVar; ++q) out[k][static_cast<size_t>(q)] = r[3 + d3 + q];
    }
}

void CellParallel::stream_owned(const std::function<void(const std::vector<std::vector<long long>>& counts)>& plan,
                                const std::function<void(int r, const std::vector<double>& records)>& visit) const {
    const int R = comm_.size, M = mesh_.max_level, me = comm_.rank;
    const size_t rec = static_cast<size_t>(3 + (mesh_.dim == 3 ? 1 : 0) + kNVar), NL = static_cast<size_t>(M) + 1;
    // the leaves each rank owns at each level
    std::vector<double> mine(NL), all(NL * static_cast<size_t>(R));
    for (int l = 0; l <= M; ++l) mine[static_cast<size_t>(l)] = engine_.owned_end(l) - engine_.owned_begin(l);
    if (R > 1) {
        std::vector<int> counts(static_cast<size_t>(R), static_cast<int>(NL)), displs(static_cast<size_t>(R));
        for (int r = 0; r < R; ++r) displs[static_cast<size_t>(r)] = r * static_cast<int>(NL);
        comm_.allgatherv(mine.data(), static_cast<int>(NL), all.data(), counts.data(), displs.data());
    } else {
        all = mine;
    }
    std::vector<std::vector<long long>> counts(static_cast<size_t>(R), std::vector<long long>(NL));
    std::vector<size_t> leaves_of(static_cast<size_t>(R), 0);
    for (int r = 0; r < R; ++r)
        for (size_t l = 0; l < NL; ++l) {
            counts[static_cast<size_t>(r)][l] = static_cast<long long>(all[static_cast<size_t>(r) * NL + l]);
            leaves_of[static_cast<size_t>(r)] += static_cast<size_t>(counts[static_cast<size_t>(r)][l]);
        }
    if (me == 0) plan(counts);

    std::vector<double> records;
    records.reserve(leaves_of[static_cast<size_t>(me)] * rec);
    for (int l = 0; l <= M; ++l)
        for (int c = engine_.owned_begin(l); c < engine_.owned_end(l); ++c) {
            records.push_back(l);
            records.push_back(mesh_.ci[static_cast<size_t>(c)]);
            records.push_back(mesh_.cj[static_cast<size_t>(c)]);
            if (mesh_.dim == 3) records.push_back(mesh_.ck[static_cast<size_t>(c)]);
            const State& u = mesh_.U[static_cast<size_t>(c)];
            records.insert(records.end(), u.begin(), u.end());
        }
    if (me == 0) {
        visit(0, records);
        std::vector<double>().swap(records);
    }
    // one round per rank: rank r sends, rank 0 receives; the others only take part
    for (int r = 1; r < R; ++r) {
        std::vector<std::vector<double>> out(static_cast<size_t>(R)), in(static_cast<size_t>(R));
        if (me == r) out[0].swap(records);
        if (me == 0) in[static_cast<size_t>(r)].resize(leaves_of[static_cast<size_t>(r)] * rec);
        comm_.exchange(out, in);
        if (me == 0) visit(r, in[static_cast<size_t>(r)]);
    }
}

void CellParallel::globalize() {
    if (!localized_) return;
    const int d3 = mesh_.dim == 3 ? 1 : 0;
    const size_t rec = 3 + d3 + kNVar;
    std::vector<double> all;
    gather_owned(all);
    const size_t n = all.size() / rec;
    std::vector<int> lv(n), ii(n), jj(n), kk(d3 ? n : 0);
    Field U(n);
    for (size_t k = 0; k < n; ++k) {
        const double* r = &all[rec * k];
        lv[k] = static_cast<int>(r[0]);
        ii[k] = static_cast<int>(r[1]);
        jj[k] = static_cast<int>(r[2]);
        if (d3) kk[k] = static_cast<int>(r[3]);
        for (int q = 0; q < kNVar; ++q) U[k][static_cast<size_t>(q)] = r[3 + d3 + q];
    }
    if (d3)
        mesh_.assign_leaves(lv, ii, jj, kk, &U);
    else
        mesh_.assign_leaves(lv, ii, jj, &U);   // sorts by (level, key) and rebuilds the faces; the engine and the partition are stale
    owner_.clear();
    held_.clear();
    for (std::vector<Lists>* ls : {&stage_, &final_, &reg_}) ls->clear();
    solid_ = Lists();
    localized_ = false;
}

void CellParallel::gather_state() {
    if (localized_) throw std::logic_error("CellParallel::gather_state: the mesh is localized (use collect() or globalize())");
    if (comm_.size <= 1) return;
    const int R = comm_.size, M = mesh_.max_level;
    std::vector<int> counts(static_cast<size_t>(R), 0), displs(static_cast<size_t>(R), 0);
    for (int r = 0; r < R; ++r) {
        for (int l = 0; l <= M; ++l) counts[static_cast<size_t>(r)] += (oe_[static_cast<size_t>(r)][static_cast<size_t>(l)] - ob_[static_cast<size_t>(r)][static_cast<size_t>(l)]) * kNVar;
        if (r > 0) displs[static_cast<size_t>(r)] = displs[static_cast<size_t>(r) - 1] + counts[static_cast<size_t>(r) - 1];
    }
    std::vector<double> send, recv(static_cast<size_t>(displs.back() + counts.back()));
    send.reserve(static_cast<size_t>(counts[static_cast<size_t>(comm_.rank)]));
    for (int l = 0; l <= M; ++l)
        for (int c = ob_[static_cast<size_t>(comm_.rank)][static_cast<size_t>(l)]; c < oe_[static_cast<size_t>(comm_.rank)][static_cast<size_t>(l)]; ++c)
            send.insert(send.end(), mesh_.U[static_cast<size_t>(c)].begin(), mesh_.U[static_cast<size_t>(c)].end());
    comm_.allgatherv(send.data(), static_cast<int>(send.size()), recv.data(), counts.data(), displs.data());
    for (int r = 0; r < R; ++r) {
        size_t k = static_cast<size_t>(displs[static_cast<size_t>(r)]);
        for (int l = 0; l <= M; ++l)
            for (int c = ob_[static_cast<size_t>(r)][static_cast<size_t>(l)]; c < oe_[static_cast<size_t>(r)][static_cast<size_t>(l)]; ++c)
                for (int q = 0; q < kNVar; ++q) mesh_.U[static_cast<size_t>(c)][static_cast<size_t>(q)] = recv[k++];
    }
}

int CellParallel::held_count() const {
    int n = 0;
    for (const char h : held_) n += h != 0;
    return n;
}

int CellParallel::halo_count() const {
    int n = 0;
    for (size_t c = 0; c < held_.size(); ++c) n += held_[c] && owner_[c] != comm_.rank;
    return n;
}

int CellParallel::HaloReach::max(int kind) const {
    int r = 0;
    for (const int k : ring[kind]) r = std::max(r, k);
    return r;
}

int CellParallel::HaloReach::max() const {
    int r = 0;
    for (int k = 0; k < NumKinds; ++k) r = std::max(r, max(k));
    return r;
}

int CellParallel::ring(const CellMesh& m, int a, int b) {
    if (a == b) return 0;
    const int M = m.max_level, sa = 1 << (M - m.level[a]), sb = 1 << (M - m.level[b]);
    // gap between the two squares along one axis, in finest-level cells (0: they touch or overlap), wrapped if periodic
    const auto gap = [](long long a0, long long a1, long long b0, long long b1, long long period) {
        long long g = std::max(0ll, std::max(b0 - a1, a0 - b1));
        if (period > 0) {
            g = std::min(g, std::max(0ll, std::max(b0 - period - a1, a0 - (b1 - period))));
            g = std::min(g, std::max(0ll, std::max(b0 + period - a1, a0 - (b1 + period))));
        }
        return g;
    };
    const long long ax = static_cast<long long>(m.ci[a]) * sa, ay = static_cast<long long>(m.cj[a]) * sa;
    const long long bx = static_cast<long long>(m.ci[b]) * sb, by = static_cast<long long>(m.cj[b]) * sb;
    long long g = std::max(gap(ax, ax + sa, bx, bx + sb, m.periodic_x ? m.nx_at(M) : 0),
                           gap(ay, ay + sa, by, by + sb, m.periodic_y ? m.ny_at(M) : 0));
    if (m.dim == 3) {
        const long long az = static_cast<long long>(m.ck[a]) * sa, bz = static_cast<long long>(m.ck[b]) * sb;
        g = std::max(g, gap(az, az + sa, bz, bz + sb, m.periodic_z ? m.nz_at(M) : 0));
    }
    return static_cast<int>(g / sa) + 1;
}

CellParallel::HaloReach CellParallel::halo_reach(const CellMesh& m, const CellFluxEngine& eng) {
    HaloReach hr;
    for (std::vector<int>& r : hr.ring) r.assign(static_cast<size_t>(2 * m.max_level) + 1, -1);
    const auto note = [&](int kind, int driver, int read) {
        const int k = ring(m, driver, read);
        if (static_cast<int>(hr.reads.size()) <= k) hr.reads.resize(static_cast<size_t>(k) + 1, 0);
        ++hr.reads[static_cast<size_t>(k)];
        int& slot = hr.ring[kind][static_cast<size_t>(m.max_level + m.level[driver] - m.level[read])];
        slot = std::max(slot, k);
    };
    // the image leaves of every ghost leaf
    std::vector<std::vector<int>> images(static_cast<size_t>(m.num_leaves()));
    for (const auto& gr : eng.ghost_reads()) images[static_cast<size_t>(gr.first)].push_back(gr.second);
    std::vector<int> reads;
    for (int f = 0; f < static_cast<int>(m.faces.size()); ++f) {
        const CellFace& face = m.faces[static_cast<size_t>(f)];
        int drivers[2] = {-1, -1};
        int kind = HaloReach::Interior;
        if (face.kind == CellFaceKind::Boundary) {
            drivers[0] = face.left >= 0 ? face.left : face.right;
            kind = HaloReach::Boundary;
        } else if (face.kind == CellFaceKind::CoarseFine) {
            drivers[0] = m.level[face.left] > m.level[face.right] ? face.left : face.right;
            kind = HaloReach::CoarseFine;
        } else {
            drivers[0] = face.left;
            drivers[1] = face.right;
        }
        reads.clear();
        eng.face_dependencies(m, f, reads);
        for (const int d : drivers) {
            if (d < 0) continue;
            for (const int c : reads) {
                note(kind, d, c);
                if (face.level == m.max_level)   // a rank holding a ghost leaf at the finest level fills it from its images
                    for (const int g : images[static_cast<size_t>(c)]) note(HaloReach::GhostImage, d, g);
            }
        }
    }
    for (const auto& gr : eng.ghost_reads()) note(HaloReach::SolidReset, gr.first, gr.second);
    if (eng.has_body())
        for (int c = 0; c < m.num_leaves(); ++c)
            if (eng.solid()[static_cast<size_t>(c)])
                for (int s = 0; s < m.sides(); ++s) {
                    const CellNeighbour nb = m.neighbour(c, static_cast<Face>(s));
                    for (const int n : {nb.a, nb.b, nb.c, nb.d})
                        if (n >= 0) note(HaloReach::SolidReset, c, n);
                }
    return hr;
}

}   // namespace fv
