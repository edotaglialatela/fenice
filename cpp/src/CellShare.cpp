// CellParallel: the share of the mesh a rank keeps, built from the topology it holds or from fetched leaves; the first adaptation.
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
#include "fv/Profile.hpp"
#include "fv/CellRemesh.hpp"

namespace fv {

using detail::cell_morton;
using detail::kNoKey;
using detail::leaf_key;

namespace {

// Rings of the owned leaf's level within which a leaf of another level is read, by level difference d = owner level - level read
// (2-D: a ring more than the airfoil needs; 3-D: halo_reach measured on octrees of three and four levels with every physics, a ring
// more; guarded by cellparallel3d_halo_reach_lies_within_the_region_rings; d = 2: 13 since the quadratic level jump reads the diagonal
// neighbours of a coarse leaf, measured 12). WENO5-Z adds one ring along the normal. For fourth-order fluxes
// allow two more rings for the same-level transverse neighbours. The partition keeps only the actual reads.
int reach_rings(int dim, int d, const CellFluxEngine& engine) {
    const int more = (engine.six_cell_stencil() ? 1 : 0) + (engine.fourth_flux ? 2 : 0);
    if (dim == 3) return more + (d < 0 ? 8 : (d == 0 ? 11 : (d == 1 ? 10 : (d == 2 ? 13 : 11))));
    return more + (d < 0 ? 4 : (d == 0 ? 6 : (d == 1 ? 8 : (d == 2 ? 9 : 11))));
}

// Is leaf c of `m` on the side s (Face) of the domain?
bool on_side(const CellMesh& m, int c, int s) {
    const int l = m.level[static_cast<size_t>(c)];
    switch (s) {
    case 0: return m.ci[static_cast<size_t>(c)] == 0;
    case 1: return m.ci[static_cast<size_t>(c)] == m.nx_at(l) - 1;
    case 2: return m.cj[static_cast<size_t>(c)] == 0;
    case 3: return m.cj[static_cast<size_t>(c)] == m.ny_at(l) - 1;
    case 4: return m.ck[static_cast<size_t>(c)] == 0;
    default: return m.ck[static_cast<size_t>(c)] == m.nz_at(l) - 1;
    }
}

}   // namespace

void CellParallel::region_mask(const CellMesh& topo, const std::vector<int>& owned, int extra, std::vector<char>& keep) const {
    const int N = topo.num_leaves(), M = topo.max_level;
    keep.assign(static_cast<size_t>(N), 0);
    std::vector<std::vector<std::array<int, 3>>> seeds(static_cast<size_t>(M) + 1);
    for (const int c : owned) {
        keep[static_cast<size_t>(c)] = 1;
        seeds[static_cast<size_t>(topo.level[static_cast<size_t>(c)])].push_back(
            {topo.ci[static_cast<size_t>(c)], topo.cj[static_cast<size_t>(c)], topo.ck[static_cast<size_t>(c)]});
    }
    // rings of the owned leaf's level within which a leaf of another level is read (`extra` more rings on a retry)
    const int dim = topo.dim;
    const bool body = engine_.has_body();
    for (int o = 0; o <= M; ++o) {
        if (seeds[static_cast<size_t>(o)].empty()) continue;
        for (int t = 0; t <= M; ++t) {
            if (topo.level_begin[t + 1] == topo.level_begin[t]) continue;
            int r = std::max(0, reach_rings(dim, o - t, engine_) + extra);
            if (body && t == o && o == M) r = std::max(r, 8 + extra);   // the images of the ghost cells (7 rings)
            CellBox b = detail::dilate_seeds(topo, o, seeds[static_cast<size_t>(o)], r);
            // an owned leaf's own cell holds no leaf of another level, above or below it, and the leaf is kept already: only the
            // margin around the owned leaves is looked up
            detail::clear_cells(b, seeds[static_cast<size_t>(o)]);
            detail::for_box(b, [&](int ci, int cj, int ck) {
                if (t <= o) {
                    const int c = topo.find(t, ci >> (o - t), cj >> (o - t), ck >> (o - t));
                    if (c >= 0) keep[static_cast<size_t>(c)] = 1;
                } else {   // the leaves of level t under this cell
                    const int n = 1 << (t - o), nk = dim == 3 ? n : 1;
                    for (int qk = 0; qk < nk; ++qk)
                        for (int qj = 0; qj < n; ++qj)
                            for (int qi = 0; qi < n; ++qi) {
                                const int c = topo.find(t, ci * n + qi, cj * n + qj, dim == 3 ? ck * n + qk : 0);
                                if (c >= 0) keep[static_cast<size_t>(c)] = 1;
                            }
                }
            });
        }
    }
    // the leaves along a mass-flow inlet (its average reads them on every rank)
    for (int s = 0; s < topo.sides(); ++s) {
        if (!engine_.mass_flow_side(s)) continue;
        for (int c = 0; c < N; ++c)
            if (on_side(topo, c, s)) keep[static_cast<size_t>(c)] = 1;
    }
}

void CellParallel::span_blocks(CellMesh& to, const CellMesh& of, const std::vector<int>& owned) const {
    to.block_span.clear();
    if (!to.block_rule.on()) return;
    to.block_span.assign(static_cast<size_t>(to.max_level) + 1, {0, 0});   // (a level this rank owns nothing of: an empty run)
    for (const int c : owned) {   // (in the order of the leaves)
        std::array<uint64_t, 2>& run = to.block_span[static_cast<size_t>(of.level[static_cast<size_t>(c)])];
        const uint64_t key = leaf_key(of, c);
        if (run[1] == 0) run[0] = key;
        run[1] = key + 1;
    }
}

void CellParallel::build_share_fetched(const std::vector<int>& lv, const std::vector<int>& ii, const std::vector<int>& jj,
                                         const std::vector<int>& kk, const Field& U, const GlobalFacts& gf,
                                         std::chrono::steady_clock::time_point* built) {
    const int M = mesh_.max_level, me = comm_.rank, dim = mesh_.dim;
    Field own_u = U;
    CellMesh own = detail::empty_like(mesh_);
    if (dim == 3)
        own.assign_partial_leaves(lv, ii, jj, kk, &own_u);   // what this rank answers from
    else
        own.assign_partial_leaves(lv, ii, jj, &own_u);
    std::vector<int> own_all(static_cast<size_t>(own.num_leaves()));
    for (int c = 0; c < own.num_leaves(); ++c) own_all[static_cast<size_t>(c)] = c;
    span_blocks(mesh_, own, own_all);
    std::vector<std::vector<std::array<int, 3>>> seeds(static_cast<size_t>(M) + 1);
    for (int c = 0; c < own.num_leaves(); ++c)
        seeds[static_cast<size_t>(own.level[static_cast<size_t>(c)])].push_back(
            {own.ci[static_cast<size_t>(c)], own.cj[static_cast<size_t>(c)], own.ck[static_cast<size_t>(c)]});
    // the ghost table is active if the cells it reads are all finest-level leaves of the whole mesh (a collective fact: 2-D a count
    // of the cells found, 3-D that no leaf coarser than the finest level lies near the surface, tested on the owned leaves)
    int ghost_hint = -1;
    if (engine_.ghost_enabled() && dim == 3) {
        ghost_hint = reduce_max(engine_.ghost_band_violated(own) ? 1.0 : 0.0) == 0.0 ? 1 : 0;
    } else if (engine_.ghost_enabled()) {
        const std::vector<int> cells = engine_.ghost_referenced_cells(mesh_);
        const int NX = mesh_.nx_at(M);
        double found = 0.0;
        for (const int fc : cells) {
            const int i = fc % NX, j = fc / NX;
            if (owner_in(gf.split, M, morton_key(static_cast<uint32_t>(i), static_cast<uint32_t>(j))) == me && own.find(M, i, j) >= 0) found += 1.0;
        }
        ghost_hint = reduce_sum(found) == static_cast<double>(cells.size()) ? 1 : 0;
    }
    // rings of the owned leaf's level within which a leaf of another level is read (see region_mask), by level difference
    bool reuse = true;   // the first try is built over the share as it was: the tables of the leaves it keeps are copied
    for (int extra = first_extra;; extra += 2) {
        std::vector<RegionItem> items;
        for (int o = 0; o <= M; ++o) {   // one item per level of the owned leaves, with the widest of the rings of the levels read (a superset of what region_mask keeps)
            if (seeds[static_cast<size_t>(o)].empty()) continue;
            int r = 0;
            for (int t = 0; t <= M; ++t) {
                if (gf.count[static_cast<size_t>(t)] == 0) continue;
                int rt = std::max(0, reach_rings(dim, o - t, engine_) + extra);
                if (engine_.has_body() && t == o && o == M) rt = std::max(rt, 8 + extra);   // the images of the ghost cells
                // one cell more than region_mask reads, in the units of the seeds' level, so that the leaves at the border of the
                // share have the neighbours that make their faces: one cell of the leaf's level, or of the next coarser
                r = std::max(r, rt + (t >= o ? 1 : 2 * (1 << (o - t))));
            }
            RegionItem it;
            it.level = o;
            it.box = detail::dilate_seeds(mesh_, o, seeds[static_cast<size_t>(o)], r);
            detail::clear_cells(it.box, seeds[static_cast<size_t>(o)]);   // (the owned leaves are given to the fetch directly)
            it.tmin = 0;
            it.tmax = M;
            items.push_back(std::move(it));
        }
        for (int s = 0; s < mesh_.sides(); ++s) {   // the leaves along a mass-flow inlet (its average reads them on every rank)
            if (!engine_.mass_flow_side(s)) continue;
            for (int t = 0; t <= M; ++t) {
                if (gf.count[static_cast<size_t>(t)] == 0) continue;
                const int n3[3] = {mesh_.nx_at(t), mesh_.ny_at(t), mesh_.nz_at(t)};
                const int a = s / 2;   // the side's normal axis: a slab two cells thick along it
                int lo[3] = {0, 0, 0}, ext[3] = {n3[0], n3[1], n3[2]};
                lo[a] = (s & 1) ? std::max(0, n3[a] - 2) : 0;
                ext[a] = std::min(2, n3[a]);
                RegionItem it;
                it.level = t;
                it.tmin = it.tmax = t;
                it.box.i0 = lo[0];
                it.box.j0 = lo[1];
                it.box.k0 = lo[2];
                it.box.w = ext[0];
                it.box.h = ext[1];
                it.box.d = ext[2];
                it.box.g.assign(static_cast<size_t>(it.box.w) * it.box.h * it.box.d, 1);
                items.push_back(std::move(it));
            }
        }
        // (one cell more around the region than region_mask reads, in the units of the seeds' level, so that the leaves at the border of
        // the share have the neighbours that make their faces: one cell of the leaf's level, or of the next coarser)
        CellMesh T = detail::empty_like(mesh_);
        {
            ProfileScope ps(Section::Fetch);
            fetch_leaves(gf.split, own, nullptr, items, T, nullptr, &own_all);   // (no state: the halo is filled by exchange_final)
        }
        std::vector<int> owned_t;
        for (int c = 0; c < own.num_leaves(); ++c)
            owned_t.push_back(T.find(own.level[static_cast<size_t>(c)], own.ci[static_cast<size_t>(c)], own.cj[static_cast<size_t>(c)],
                                     own.ck[static_cast<size_t>(c)]));
        std::vector<char> keep;
        {
            ProfileScope ps(Section::ShareRegion);
            region_mask(T, owned_t, extra, keep);
        }
        bool ok = true;
        try {
            {
                ProfileScope ps(Section::ShareMesh);
                mesh_.build_from(T, keep, nullptr, reuse);
                reuse = false;
            }
            for (int c = 0; c < own.num_leaves(); ++c)   // the state of the owned leaves
                mesh_.U[static_cast<size_t>(mesh_.find(own.level[static_cast<size_t>(c)], own.ci[static_cast<size_t>(c)], own.cj[static_cast<size_t>(c)],
                                                       own.ck[static_cast<size_t>(c)]))] = own.U[static_cast<size_t>(c)];
            engine_.set_ghost_whole_ready(ghost_hint);
            {
                ProfileScope ps(Section::ShareEngine);
                engine_.build(mesh_, &T);
            }
            engine_.set_ghost_whole_ready(-1);
            {
                ProfileScope ps(Section::SharePartition);
                ok = partition_local(&T, &gf);
            }
        } catch (const std::logic_error&) {
            ok = false;
        }
        if (reduce_max(ok ? 0.0 : 1.0) == 0.0) break;
        ++region_retries;
        if (extra > 15) throw std::logic_error("CellParallel: no reach of the leaves covers what the faces read");
    }
    if (built) *built = std::chrono::steady_clock::now();
    {
        ProfileScope ps(Section::SharePartition);
        partition_exchange();
    }
    {
        ProfileScope ps(Section::ShareLocalize);
        localize();
    }
}

void CellParallel::owned_leaves(const CellMesh& topo, std::vector<int>& out) const {
    const int me = comm_.rank;
    out.clear();
    for (int l = 0; l <= topo.max_level; ++l) {
        const long long lb = topo.level_begin[static_cast<size_t>(l)];
        const std::vector<long long> st = level_blocks(topo, l);
        for (long long c = lb + st[static_cast<size_t>(me)]; c < lb + st[static_cast<size_t>(me) + 1]; ++c) out.push_back(static_cast<int>(c));
    }
}

void CellParallel::build_share(const CellMesh& topo, const std::vector<int>& mine) {
    {   // the mesh the topology was taken from, with its state, is not needed any more: the share is made in its place
        const BlockRule rule = mesh_.block_rule;
        const long long version = mesh_.version;
        mesh_ = CellMesh::make_empty(topo);
        mesh_.block_rule = rule;
        mesh_.version = version;
    }
    // the leaves within the reach of the owned ones: a partial mesh, its engine tables, the partition; a rank whose share does
    // not cover what its faces read (before anything is sent) makes every rank try again with a wider reach
    span_blocks(mesh_, topo, mine);
    for (int extra = first_extra;; extra += 2) {
        bool ok = true;
        std::vector<char> keep;
        {
            ProfileScope ps(Section::ShareRegion);
            region_mask(topo, mine, extra, keep);
        }
        try {
            {
                ProfileScope ps(Section::ShareMesh);
                mesh_.build_from(topo, keep, nullptr);
            }
            {
                ProfileScope ps(Section::ShareEngine);
                engine_.build(mesh_, &topo);
            }
            {
                ProfileScope ps(Section::SharePartition);
                ok = partition_local(&topo);
            }
        } catch (const std::logic_error&) {
            ok = false;
        }
        if (reduce_max(ok ? 0.0 : 1.0) == 0.0) break;
        ++region_retries;
        if (extra > 15) throw std::logic_error("CellParallel: no reach of the leaves covers what the faces read");
    }
    {
        ProfileScope ps(Section::SharePartition);
        partition_exchange();
    }
    {
        ProfileScope ps(Section::ShareLocalize);
        localize();
    }
}

void CellParallel::resume_share(const CellMesh& topo, const std::function<void(CellMesh&)>& fill) {
    localized_ = false;
    std::vector<int> mine;
    owned_leaves(topo, mine);
    build_share(topo, mine);
    fill(mesh_);
}

int CellParallel::init_adapt(CellMesh& topo, CellAdaptor& ad, const std::function<void(CellMesh&)>& fill) {
    localized_ = false;
    std::vector<int> mine;
    owned_leaves(topo, mine);
    build_share(topo, mine);
    topo = CellMesh::make_empty(topo);   // (no rank holds the whole mesh through the passes)
    int passes = 0;
    for (; passes < topo.max_level + 1; ++passes) {
        fill(mesh_);
        if (!remesh(ad)) {
            ++passes;
            break;
        }
    }
    fill(mesh_);
    return passes;
}

}   // namespace fv
