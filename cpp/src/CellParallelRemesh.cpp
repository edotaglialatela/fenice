// CellParallel: the remesh of a localized run, with no rank holding the topology of the whole mesh.
#include "fv/CellParallel.hpp"
#include "fv/Profile.hpp"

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

using detail::kNoKey;
using detail::leaf_key;

bool CellParallel::remesh(CellAdaptor& ad, bool rebuild, bool flow) {
    struct FlowGuard {
        CellAdaptor& a;
        ~FlowGuard() { a.set_flow(true); }
    } flow_guard{ad};
    ad.set_flow(flow);
    if (!localized_) throw std::logic_error("CellParallel::remesh: the mesh is not localized");
    using Clock = std::chrono::steady_clock;
    const auto sec = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const int R = comm_.size, me = comm_.rank, M = mesh_.max_level, dim = mesh_.dim;
    const auto t0 = Clock::now();
    mesh_.fill = ad.child_fill();   // (W and the meshes built below are empty_like(mesh_): they take it)
    // 1) the owned leaves, and the region the indicator and the decisions read, with its state, from the owners
    std::vector<int> owned;
    for (int l = 0; l <= M; ++l)
        for (int c = engine_.owned_begin(l); c < engine_.owned_end(l); ++c) owned.push_back(c);
    std::vector<RegionItem> items;
    {
        std::vector<std::vector<std::array<int, 3>>> seeds(static_cast<size_t>(M) + 1), leaves(static_cast<size_t>(M) + 1);
        for (const int c : owned) {
            const int l = mesh_.level[static_cast<size_t>(c)], i = mesh_.ci[static_cast<size_t>(c)], j = mesh_.cj[static_cast<size_t>(c)],
                      k = mesh_.ck[static_cast<size_t>(c)];
            seeds[static_cast<size_t>(l)].push_back({i, j, k});
            leaves[static_cast<size_t>(l)].push_back({i, j, k});
            // the parent; with the quadratic fill of new children every ancestor (a coarser neighbour is read through its own)
            for (int up = 1; up <= (mesh_.fill.quadratic ? l : std::min(l, 1)); ++up)
                seeds[static_cast<size_t>(l - up)].push_back({i >> up, j >> up, k >> up});
        }
        for (int t = 0; t <= M; ++t) {   // (the cells CellIndicator::region marks: the ring of the smoothing, which holds the one of the ripple)
            if (seeds[static_cast<size_t>(t)].empty()) continue;
            RegionItem it;
            it.level = t;
            // (the quadratic fill reads two rings of a level: the parent's neighbours and a coarser neighbour's)
            const int ring = std::max(ad.indicator().diffusion + 1, mesh_.fill.quadratic ? 2 : 0);
            it.box = detail::dilate_seeds(mesh_, t, seeds[static_cast<size_t>(t)], ring + region_shrink);
            detail::clear_cells(it.box, leaves[static_cast<size_t>(t)]);   // (the owned leaves are given to the fetch directly)
            it.tmin = 0;
            it.tmax = M;
            items.push_back(std::move(it));
        }
    }
    CellMesh W = detail::empty_like(mesh_);
    FetchPlan plan;
    {
        ProfileScope ps(Section::Fetch);
        fetch_leaves(split_, mesh_, &mesh_.U, items, W, &plan, &owned);
    }
    const int NW = W.num_leaves();
    std::vector<int> owned_w(owned.size());
    for (size_t k = 0; k < owned.size(); ++k) {
        const int c = owned[k];
        owned_w[k] = W.find(mesh_.level[static_cast<size_t>(c)], mesh_.ci[static_cast<size_t>(c)], mesh_.cj[static_cast<size_t>(c)],
                            mesh_.ck[static_cast<size_t>(c)]);
        if (owned_w[k] < 0) throw std::logic_error("CellParallel::remesh: an owned leaf is not in the region fetched");
    }
    const auto t1 = Clock::now();
    // 2) the decisions of the owned leaves (code: refine + 2 coarsen), and the mirror lists to exchange them with the halo
    std::vector<char> rf, cf;
    if (flag_hook) flag_hook(W, owned_w, rf, cf);
    else ad.flags(W, W.U, owned_w, rf, cf);
    std::vector<char> code(static_cast<size_t>(NW), 0);
    long long nr_local = 0;
    for (size_t k = 0; k < owned.size(); ++k) {
        code[static_cast<size_t>(owned_w[k])] = static_cast<char>(rf[k] + 2 * cf[k]);
        nr_local += rf[k];
    }
    std::vector<std::vector<int>> send_w(static_cast<size_t>(R)), recv_w(static_cast<size_t>(R));
    for (int r = 0; r < R; ++r) {
        if (r == me) continue;
        for (const int c : plan.served[static_cast<size_t>(r)])
            send_w[static_cast<size_t>(r)].push_back(W.find(mesh_.level[static_cast<size_t>(c)], mesh_.ci[static_cast<size_t>(c)],
                                                            mesh_.cj[static_cast<size_t>(c)], mesh_.ck[static_cast<size_t>(c)]));
        for (const std::array<int, 4>& t : plan.from[static_cast<size_t>(r)]) recv_w[static_cast<size_t>(r)].push_back(W.find(t[0], t[1], t[2], t[3]));
    }
    const auto exchange_codes = [&]() {
        std::vector<std::vector<double>> snd(static_cast<size_t>(R)), rcv;
        for (int r = 0; r < R; ++r)
            for (const int w : send_w[static_cast<size_t>(r)]) snd[static_cast<size_t>(r)].push_back(static_cast<double>(code[static_cast<size_t>(w)]));
        exchange_sized(snd, rcv);
        for (int r = 0; r < R; ++r)
            for (size_t k = 0; k < recv_w[static_cast<size_t>(r)].size(); ++k)
                code[static_cast<size_t>(recv_w[static_cast<size_t>(r)][k])] = static_cast<char>(rcv[static_cast<size_t>(r)][k]);
    };
    std::vector<char> Rf(static_cast<size_t>(NW), 0), Cf(static_cast<size_t>(NW), 0);
    const auto split_codes = [&]() {
        for (int w = 0; w < NW; ++w) {
            Rf[static_cast<size_t>(w)] = code[static_cast<size_t>(w)] & 1;
            Cf[static_cast<size_t>(w)] = code[static_cast<size_t>(w)] >> 1;
        }
    };
    exchange_codes();
    split_codes();
    const auto t2 = Clock::now();
    // 3) the ripple: a leaf with a refined finer leaf around it is refined too; rounds of (own pass, exchange) until no rank changes.
    // A rank that fails (a region too small) says so in the same reduction, so that all stop together.
    std::string failure;
    for (int round = 0;; ++round) {
        double flag = 0.0;
        try {
            for (size_t k = 0; k < owned.size(); ++k) {
                const int w = owned_w[k];
                if (!Rf[static_cast<size_t>(w)] && W.forced_by_finer(w, Rf, true)) {
                    Rf[static_cast<size_t>(w)] = 1;
                    code[static_cast<size_t>(w)] |= 1;
                    flag = 1.0;
                }
            }
        } catch (const std::logic_error& e) {
            failure = e.what();
            flag = 2.0;
        }
        const double any = reduce_max(flag);
        if (any == 2.0) throw std::logic_error(failure.empty() ? "CellParallel::remesh: another rank's region was too small" : failure);
        if (any == 0.0) break;
        if (round > 4 * (M + 2)) throw std::logic_error("CellParallel::remesh: the ripple does not converge");
        exchange_codes();
        split_codes();
    }
    // 4) the merges: every owner of a member of a group evaluates it on the same flags; the owner of the anchor makes the parent
    enum Role { Keep = 0, Refine = 1, Absorbed = 2, Anchor = 3 };
    std::vector<char> role(owned.size(), Keep);
    double any_change = 0.0;
    std::vector<State> kid_states;   // the children of the refined leaves, in the order of the owned leaves
    try {
        std::map<int, bool> group;   // by anchor (index in W)
        for (size_t k = 0; k < owned.size(); ++k) {
            const int w = owned_w[k], l = W.level[static_cast<size_t>(w)];
            if (Rf[static_cast<size_t>(w)]) {
                role[k] = Refine;
                any_change = 1.0;
                continue;
            }
            if (l == 0) continue;
            const int ai = W.ci[static_cast<size_t>(w)] & ~1, aj = W.cj[static_cast<size_t>(w)] & ~1, ak = W.ck[static_cast<size_t>(w)] & ~1;
            const int a = W.find(l, ai, aj, ak);
            if (a < 0) {
                if (!W.has_leaf_under(l, ai, aj, ak)) throw std::logic_error("CellParallel::remesh: the anchor cell of a group is not in the region fetched");
                continue;
            }
            auto it = group.find(a);
            if (it == group.end()) it = group.emplace(a, W.merge_ok(a, Cf, Rf, true)).first;
            if (!it->second) continue;
            role[k] = a == w ? Anchor : Absorbed;
            if (a == w) any_change = 1.0;
        }
        // the children's states of the refined leaves (CellMesh::fill; the same values on every rank), here so that a rank that
        // fails says so in the reduction below
        if (W.fill.quadratic) {
            for (size_t k = 0; k < owned.size(); ++k)
                if (role[k] == Refine) {
                    State kids[8] = {};
                    W.child_states(owned_w[k], kids, true);
                    kid_states.insert(kid_states.end(), kids, kids + W.children());
                }
        }
    } catch (const std::logic_error& e) {
        failure = e.what();
        any_change = 2.0;
    }
    {
        const double any = reduce_max(any_change);
        if (any == 2.0) throw std::logic_error(failure.empty() ? "CellParallel::remesh: another rank's region was too small" : failure);
        if (any == 0.0 && !rebuild) {
            t_topo += sec(t2, Clock::now());
            profile_add(Section::RemeshTopology, sec(t2, Clock::now()));
            t_region += sec(t0, t1);
            profile_add(Section::RemeshRegion, sec(t0, t1));
            t_flags += sec(t1, t2);
            profile_add(Section::RemeshFlags, sec(t1, t2));
            ad.t_indicator += sec(t0, t2);
            return false;
        }
    }
    // 5) the new leaves this rank makes, with their state: the children of its refined leaves (as CellMesh::fill says), the parents of the groups
    // it anchors (mean of the 2^D, as CellMesh::adapt makes it), the leaves that stay
    NewLeaves nl(M);
    const bool sst = engine_.sst_on();   // k and omega go with the state: a leaf's own ones, or those of its owned parent or children
    const auto push = [&](int l, int i, int j, int z, const State& u, const State& T) {
        nl.add(dim, l, i, j, z, u);
        if (sst) nl.T.push_back(T);
    };
    const int nch = W.children();
    size_t next_kid = 0;
    for (size_t k = 0; k < owned.size(); ++k) {
        const int w = owned_w[k], l = W.level[static_cast<size_t>(w)], i = W.ci[static_cast<size_t>(w)], j = W.cj[static_cast<size_t>(w)],
                  z = W.ck[static_cast<size_t>(w)];
        const State T = sst ? mesh_.T[static_cast<size_t>(owned[k])] : State{};
        switch (role[k]) {
        case Keep: push(l, i, j, z, W.U[static_cast<size_t>(w)], T); break;
        case Refine:
            for (int q = 0; q < nch; ++q) {
                int o[3];
                child_offset(q, o);
                const State& u = W.fill.quadratic ? kid_states[next_kid++] : W.U[static_cast<size_t>(w)];
                push(l + 1, 2 * i + o[0], 2 * j + o[1], dim == 3 ? 2 * z + o[2] : 0, u,
                     sst ? child_turbulence(T, W.U[static_cast<size_t>(w)][0], u[0]) : State{});
            }
            break;
        case Anchor: {
            State m;
            if (nch == 4) {
                const State &a = W.U[static_cast<size_t>(w)], &b = W.U[static_cast<size_t>(W.find(l, i + 1, j))],
                            &c = W.U[static_cast<size_t>(W.find(l, i, j + 1))], &d = W.U[static_cast<size_t>(W.find(l, i + 1, j + 1))];
                for (size_t q = 0; q < static_cast<size_t>(kNVar); ++q) m[q] = ((a[q] + b[q]) + (c[q] + d[q])) * 0.25;
            } else {   // the siblings in child order, each z-plane as in 2-D, then the two planes (CellMesh::adapt)
                int g[8];
                for (int q = 0; q < 8; ++q) {
                    int o[3];
                    child_offset(q, o);
                    g[q] = W.find(l, i + o[0], j + o[1], z + o[2]);
                }
                for (size_t q = 0; q < static_cast<size_t>(kNVar); ++q) {
                    const double p0 = (W.U[static_cast<size_t>(g[0])][q] + W.U[static_cast<size_t>(g[1])][q]) +
                                      (W.U[static_cast<size_t>(g[2])][q] + W.U[static_cast<size_t>(g[3])][q]);
                    const double p1 = (W.U[static_cast<size_t>(g[4])][q] + W.U[static_cast<size_t>(g[5])][q]) +
                                      (W.U[static_cast<size_t>(g[6])][q] + W.U[static_cast<size_t>(g[7])][q]);
                    m[q] = (p0 + p1) * 0.125;
                }
            }
            State mT{};
            if (sst) {   // (the siblings are in the halo: CellFluxEngine::source_dependencies)
                const auto at = [&](int di, int dj, int dk = 0) -> const State& {
                    const int c = mesh_.find(l, i + di, j + dj, z + dk);
                    if (c < 0) throw std::logic_error("CellParallel::remesh: k and omega of a joined leaf are not at hand");
                    return mesh_.T[static_cast<size_t>(c)];
                };
                if (nch == 4) mT = mean_turbulence(T, at(1, 0), at(0, 1), at(1, 1));
                else mT = mean_turbulence_3d([&](int q) -> const State& {
                    int o[3];
                    child_offset(q, o);
                    return at(o[0], o[1], o[2]);
                });
            }
            push(l - 1, i >> 1, j >> 1, z >> 1, m, mT);
            break;
        }
        default: break;   // absorbed into the parent of its anchor
        }
    }
    std::vector<char> stays(owned.size());
    for (size_t k = 0; k < owned.size(); ++k) stays[k] = role[k] == Keep;
    const GlobalFacts gf = settle(nl, owned, stays);
    const long long nr = static_cast<long long>(reduce_sum(static_cast<double>(nr_local)));
    const long long before = static_cast<long long>(reduce_sum(static_cast<double>(owned.size())));
    long long after = 0;
    for (const long long n : gf.count) after += n;
    ad.n_refined += nr;
    const long long extra = nch - 1;   // leaves added by a refinement (removed by a merge)
    ad.n_joined += std::max(0LL, before + extra * nr - after) / extra;
    const auto t3 = Clock::now();
    const auto t4 = rebuild_share(nl, gf);
    const auto t5 = Clock::now();
    t_topo += sec(t2, t3);
    profile_add(Section::RemeshTopology, sec(t2, t3));
    t_region += sec(t0, t1);
    profile_add(Section::RemeshRegion, sec(t0, t1));
    t_flags += sec(t1, t2);
    profile_add(Section::RemeshFlags, sec(t1, t2));
    t_migrate += sec(t2, t3);
    profile_add(Section::RemeshMigrate, sec(t2, t3));
    t_rebuild += sec(t3, t4);
    profile_add(Section::RemeshRebuild, sec(t3, t4));
    t_repartition += sec(t4, t5);
    profile_add(Section::RemeshPartition, sec(t4, t5));
    ad.t_indicator += sec(t0, t2);
    ad.t_adapt += sec(t2, t3);
    ad.t_build += sec(t3, t4);
    if (shadow) check_against_whole_build();
    return true;
}

void CellParallel::NewLeaves::add(int dim, int l, int i, int j, int z, const State& u) {
    lv.push_back(l);
    ii.push_back(i);
    jj.push_back(j);
    kk.push_back(z);
    U.push_back(u);
    keys[static_cast<size_t>(l)].push_back(detail::cell_morton(dim, i, j, z));
}

GlobalFacts CellParallel::settle(NewLeaves& nl, const std::vector<int>& owned, const std::vector<char>& stays) {
    const int R = comm_.size, me = comm_.rank, M = mesh_.max_level, dim = mesh_.dim;
    for (std::vector<uint64_t>& kl : nl.keys) std::sort(kl.begin(), kl.end());
    // the facts of the new mesh (counts and splitters), then every new leaf goes to its owner
    const GlobalFacts gf = global_facts(nl.keys);
    if (history && history->any()) {   // (the same on every rank) the previous states of the leaves that stay, to their new owners
        for (int l = 0; l <= M; ++l)
            if (history->level[static_cast<size_t>(l)].have) history->align(mesh_, l, engine_.owned_begin(l), engine_.owned_end(l));
        std::vector<std::vector<double>> hs(static_cast<size_t>(R)), hr;
        std::vector<double> kept;
        for (size_t k = 0; k < owned.size(); ++k) {
            const int c = owned[k], l = mesh_.level[static_cast<size_t>(c)];
            const LeafHistory::Level& H = history->level[static_cast<size_t>(l)];
            if (!stays[k] || !H.have) continue;
            const State& P = H.P[static_cast<size_t>(c - engine_.owned_begin(l))];
            if (!(P[0] > 0.0)) continue;
            const int i = mesh_.ci[static_cast<size_t>(c)], j = mesh_.cj[static_cast<size_t>(c)], z = dim == 3 ? mesh_.ck[static_cast<size_t>(c)] : 0;
            const int o = owner_in(gf.split, l, detail::cell_morton(dim, i, j, z));
            LeafHistory::pack(o == me ? kept : hs[static_cast<size_t>(o)], l, i, j, z, P);
        }
        exchange_sized(hs, hr);
        hr[static_cast<size_t>(me)] = std::move(kept);
        history->unpack(dim, hr);
    }
    const bool sst = engine_.sst_on();
    const size_t d3 = dim == 3 ? 1 : 0, rec = 3 + d3 + static_cast<size_t>(kNVar) + (sst ? 2 : 0);
    std::vector<std::vector<double>> out(static_cast<size_t>(R)), in;
    std::vector<int> ml, mi, mj, mk;
    Field mu, mt;
    for (size_t k = 0; k < nl.lv.size(); ++k) {
        const int o = owner_in(gf.split, nl.lv[k], detail::cell_morton(dim, nl.ii[k], nl.jj[k], nl.kk[k]));
        if (o == me) {
            ml.push_back(nl.lv[k]);
            mi.push_back(nl.ii[k]);
            mj.push_back(nl.jj[k]);
            mk.push_back(nl.kk[k]);
            mu.push_back(nl.U[k]);
            if (sst) mt.push_back(nl.T[k]);
        } else {
            std::vector<double>& s = out[static_cast<size_t>(o)];
            s.push_back(nl.lv[k]);
            s.push_back(nl.ii[k]);
            s.push_back(nl.jj[k]);
            if (d3) s.push_back(nl.kk[k]);
            s.insert(s.end(), nl.U[k].begin(), nl.U[k].end());
            if (sst) s.insert(s.end(), nl.T[k].begin(), nl.T[k].begin() + 2);
        }
    }
    exchange_sized(out, in);
    for (int r = 0; r < R; ++r) {
        const std::vector<double>& a = in[static_cast<size_t>(r)];
        for (size_t k = 0; k + rec <= a.size(); k += rec) {
            ml.push_back(static_cast<int>(a[k]));
            mi.push_back(static_cast<int>(a[k + 1]));
            mj.push_back(static_cast<int>(a[k + 2]));
            mk.push_back(d3 ? static_cast<int>(a[k + 3]) : 0);
            State u;
            for (size_t q = 0; q < static_cast<size_t>(kNVar); ++q) u[q] = a[k + 3 + d3 + q];
            mu.push_back(u);
            if (sst) mt.push_back({a[k + 3 + d3 + static_cast<size_t>(kNVar)], a[k + 4 + d3 + static_cast<size_t>(kNVar)], 0.0, 0.0, 0.0});
        }
    }
    {   // the share must be the block the facts give
        double bad = 0.0;
        std::vector<long long> got(static_cast<size_t>(M) + 1, 0);
        for (const int l : ml) ++got[static_cast<size_t>(l)];
        for (int l = 0; l <= M; ++l) {
            const std::vector<long long>& pos = gf.pos[static_cast<size_t>(l)];
            if (got[static_cast<size_t>(l)] != pos[static_cast<size_t>(me) + 1] - pos[static_cast<size_t>(me)]) bad = 1.0;
        }
        if (reduce_max(bad) != 0.0) throw std::logic_error("CellParallel::remesh: the new leaves are not spread as the splitters say");
    }
    nl.lv.swap(ml);
    nl.ii.swap(mi);
    nl.jj.swap(mj);
    nl.kk.swap(mk);
    nl.U.swap(mu);
    nl.T.swap(mt);
    return gf;
}

std::chrono::steady_clock::time_point CellParallel::rebuild_share(NewLeaves& nl, const GlobalFacts& gf) {
    // the mesh and the engine of the new share, the partition, the halo
    localized_ = false;
    auto built = std::chrono::steady_clock::now();
    if (mesh_.dim != 3) nl.kk.clear();
    build_share_fetched(nl.lv, nl.ii, nl.jj, nl.kk, nl.U, gf, &built);
    for (int l = 0; l <= mesh_.max_level; ++l) exchange_final(l);
    if (engine_.sst_on()) {
        mesh_.T.assign(static_cast<size_t>(mesh_.num_leaves()), State{});
        for (size_t k = 0; k < nl.lv.size(); ++k) mesh_.T[static_cast<size_t>(mesh_.find(nl.lv[k], nl.ii[k], nl.jj[k], nl.kk.empty() ? 0 : nl.kk[k]))] = nl.T[k];
        for (int l = 0; l <= mesh_.max_level; ++l) exchange_final(l, mesh_.T);
    }
    return built;
}

bool CellParallel::follow_body() {
    if (!localized_) throw std::logic_error("CellParallel::follow_body: the mesh is not localized");
    // (every rank decides from its own blocks, and all of them rebuild together)
    const auto clear = [&] { return reduce_max(engine_.wall_clears_blocks(mesh_) ? 0.0 : 1.0) == 0.0; };
    if (clear()) return false;
    std::vector<int> owned;
    NewLeaves nl(mesh_.max_level);
    for (int l = 0; l <= mesh_.max_level; ++l)
        for (int c = engine_.owned_begin(l); c < engine_.owned_end(l); ++c) {
            const size_t q = static_cast<size_t>(c);
            owned.push_back(c);
            nl.add(mesh_.dim, l, mesh_.ci[q], mesh_.cj[q], mesh_.ck[q], mesh_.U[q]);
            if (engine_.sst_on()) nl.T.push_back(mesh_.T[q]);
        }
    const GlobalFacts gf = settle(nl, owned, std::vector<char>(owned.size(), 1));   // (the weights follow the body, so leaves may change hands)
    rebuild_share(nl, gf);
    if (shadow) check_against_whole_build();
    if (!clear()) throw std::logic_error("CellParallel::follow_body: the new blocks of the mesh do not clear the wall");
    return true;
}

void CellParallel::check_against_whole_build() {
    // the whole new mesh and its engine, the way a run with the topology on every rank makes them, and the share cut from them
    std::vector<int> lv, ci, cj, ck;
    Field U;
    collect(lv, ci, cj, ck, U, false);
    bool sm = true, se = true, sl = true, sh = true;
    const auto check = [&](const BlockRule& rule) {
        CellMesh whole = detail::empty_like(mesh_);
        CellFluxEngine eng(engine_);
        whole.block_rule = rule;   // (the same leaves for the blocks, the wall as the copy of the engine marks it)
        if (rule.on()) whole.block_span = mesh_.block_span;
        if (rule.marks) whole.block_rule.marks = [&eng](const CellMesh& m, std::vector<BlockMark>& marks) { eng.mark_wall(m, marks); };
        if (mesh_.dim == 3)
            whole.assign_leaves(lv, ci, cj, ck, &U);
        else
            whole.assign_leaves(lv, ci, cj, &U);
        eng.build(whole);
        CellParallel ref(whole, eng, comm_);
        // (the weights of this object: a fresh engine knows the body only at the pose of its factory)
        ref.weight_override = [this](int l, int i, int j, int k) { return static_cast<int>(leaf_weight(l, i, j, k)); };
        ref.partition();
        ref.localize();
        for (int l = 0; l <= mesh_.max_level; ++l) ref.exchange_final(l);
        if (rule.on() == mesh_.block_rule.on()) {
            sm = mesh_.same_arrays(whole);
            se = engine_.same_tables(eng, &mesh_);
            sl = same_lists(ref);
        }
        sh = sh && same_halo(ref);
    };
    check(mesh_.block_rule);
    if (mesh_.block_rule.on()) check(BlockRule{});   // the regular blocks leave the halo as it is with all faces
    engine_.cut_refresh_share(mesh_);   // (the copy shares the cut-cell wall, and its partition set the wall's share)
    if (!sm || !se || !sl || !sh) std::fprintf(stderr, "shadow rank %d: mesh %d engine %d lists %d halo %d\n", comm_.rank, sm, se, sl, sh);
    // every rank throws together (a rank that threw alone would leave the others waiting in a collective)
    if (reduce_max(sm && se && sl && sh ? 0.0 : 1.0) != 0.0)
        throw std::logic_error("CellParallel::remesh: the directly built share differs from the one cut from the whole mesh");
}

}   // namespace fv
