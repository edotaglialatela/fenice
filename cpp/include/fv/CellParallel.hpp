// Distributed run of a CellMesh: each rank stores its share of the leaves (the owned ones and the halo) with their faces and
// stencils, and no rank holds the whole mesh or its topology after the setup (FENICE_REPLICATED_REMESH=1 keeps the whole mesh on
// every rank, for comparison). The state of a leaf is valid only on the rank that owns it and on the ranks that read it (the halo).
//  * Ownership: each level is cut into contiguous blocks of equal weight along its Morton order (block_starts; the weight of a leaf
//    is CellFluxEngine::partition_weight: the wall's band costs more), described by per-level splitters (the first key of each rank's
//    block), so the owner of a leaf follows from its (level, key).
//  * Work: a rank advances its owned leaves and computes every face it needs for them: a same-level face is computed by the
//    owners of both its leaves (redundantly, with identical inputs, hence identical bits), a coarse-fine face and a boundary
//    face by the owner of the finer leaf. The coarse owner receives the time-averaged registers of its coarse-fine faces
//    from the fine owners once per coarse step.
//  * Halo = exactly the leaves the engine reads for those faces (CellFluxEngine::face_dependencies; the leaves of
//    the regular blocks, without faces between them, read no other). Per stage of a level the
//    owners push the stage state of the leaves other ranks read at that level; after a level has advanced they push its final
//    state to every rank that reads it. Each rank works out only its own reads and sends them to the owners as (level, i, j)
//    requests; nothing that crosses ranks is a leaf index, and no rank works out what the others read.
//  * Results are bit-identical to the serial run for any number of ranks: the arithmetic of a face and of a cell does not
//    depend on the rank, the maxima are order independent, and nothing is summed across ranks.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "fv/CellFlux.hpp"
#include "fv/CellMesh.hpp"
#include "fv/LeafHistory.hpp"

namespace fv {

class CellAdaptor;

// Communication hooks (the same shape as for MPI; tests provide an in-process version).
struct CellComm {
    int rank = 0, size = 1;
    // Gather the `n` doubles of every rank into `recv` (rank r's block has counts[r], at displs[r]).
    std::function<void(const double* send, int n, double* recv, const int* counts, const int* displs)> allgatherv;
    std::function<double(double)> allreduce_max;   // max over the ranks
    std::function<double(double)> allreduce_sum;   // sum over the ranks (in rank order: every rank gets the same value)
    // Sparse all-to-all: send[r] goes to rank r, recv[r] (pre-sized by the caller) is filled from rank r; an empty buffer means
    // no message. Every rank must call it at the same points.
    std::function<void(const std::vector<std::vector<double>>& send, std::vector<std::vector<double>>& recv)> exchange;
};

// What every rank knows about the whole mesh without holding it: the number of leaves of each level, the splitters (rank r owns at
// level l the keys [split[l][r], split[l][r + 1])) and the positions in the level of the blocks' first leaves (pos[l][r], R + 1 entries,
// the last = count[l]), as partition() cuts the level (CellParallel::block_starts).
struct GlobalFacts {
    std::vector<long long> count;
    std::vector<std::vector<uint64_t>> split;
    std::vector<std::vector<long long>> pos;
};

// A part of the mesh asked of the owners: the leaves with a level in [tmin, tmax] that intersect the cells of `box` (cells of `level`).
struct RegionItem {
    int level = 0;
    CellBox box;
    int tmin = 0, tmax = 0;
};

// What fetch_leaves exchanged with each rank, in the same order on both sides: the leaves received from rank r, and the indices
// (in the responder's mesh) of the leaves sent to it.
struct FetchPlan {
    std::vector<std::vector<std::array<int, 4>>> from;   // (level, i, j, k), k = 0 in 2-D
    std::vector<std::vector<int>> served;
};

// The distributed run of a CellMesh described in the file header.
class CellParallel {
public:
    // The mesh (with its state U) and the engine (built for the mesh) must outlive the object.
    CellParallel(CellMesh& mesh, CellFluxEngine& engine, CellComm comm) : mesh_(mesh), engine_(engine), comm_(std::move(comm)) {
        // the cut-cell wall: the ranks share it out and gather its per-cut-cell results (CellFluxEngine::cut_allgather, cut_exchange)
        if (comm_.size > 1) {
            engine_.cut_allgather = [this](const std::vector<double>& mine, std::vector<double>& all) { allgather_records(mine, all); };
            engine_.cut_rank = comm_.rank;
            engine_.cut_ranks = comm_.size;
            if (comm_.exchange) engine_.cut_exchange = comm_.exchange;
        }
    }
    // Every rank's doubles gathered on every rank, in rank order (collective).
    void allgather_records(const std::vector<double>& mine, std::vector<double>& all) const;

    // Owners, the engine's partition, and the send / receive lists: call after every CellFluxEngine::build (that is, after
    // every adapt) and once at the start; the state of every leaf must be valid on every rank at that point. Collective (two
    // exchanges: the request counts, then the requests).
    // With `whole` (the remesh of a localized run) the mesh is a partial one made by CellMesh::build_from and `whole` supplies the
    // whole mesh's splitters and levels.
    void partition(const CellMesh* whole = nullptr, const GlobalFacts* facts = nullptr);
    // The facts of the whole mesh from the leaves each rank has (`keys[level]`: the Morton keys of this rank's leaves of the level,
    // sorted; the leaves of all ranks tile the mesh once, wherever they are). The splitters are found by a bisection on the key, all
    // levels and boundaries together (collective): the k-th smallest key of a level, exactly.
    GlobalFacts global_facts(const std::vector<std::vector<uint64_t>>& keys) const;

    // Keep only what this rank holds (call right after partition()): the mesh becomes a partial mesh of the held leaves (owned and
    // halo) and the faces it needs, the engine's tables and the lists of this object are re-indexed to it, and everything else is
    // freed. Nothing is recomputed, so the results are bit for bit those of the replicated run. A leaf index is local from then on
    // (the leaves keep their (level, key) order); until globalize() only the time stepping, the exchanges and the monitor sums
    // may be used: not partition(), gather_state() or an adapt.
    void localize();
    // Undo localize() (collective): every rank gets the whole mesh back from the owned leaves of all ranks (assign_leaves, so
    // the engine must be built again, then partition() and localize()) with the state of every leaf.
    void globalize();
    bool localized() const { return localized_; }
    // The remesh of a localized run (collective), with no rank holding the topology of the whole mesh: each rank
    // fetches from the owners the leaves around its own (with their state, fetch_leaves), takes the indicator and the decisions of its
    // owned leaves from them, settles the ripple with the ranks around it (rounds of an exchange of the flags and a reduction), judges
    // the merges of the groups it owns a member of, makes the new leaves of its old ones, finds the new splitters (global_facts), sends
    // every new leaf to its owner, and builds the share from a fetched region. Same decisions, leaves and state as CellAdaptor::remesh
    // on the whole mesh, bit for bit; returns whether the leaves changed (if not, nothing was touched). Collective.
    // rebuild: the shares are built again (the engine, the halo) even if no leaf changes (the body moved); returns true then.
    bool remesh(CellAdaptor& ad, bool rebuild = false, bool flow = true);
    // CellAdaptor::follow_body on a localized run (collective; before every step of a moving body with regular blocks): if the wall could come to
    // a block of any rank, every rank builds its share again over the same leaves, with new blocks. Returns whether it did.
    bool follow_body();
    // Per-leaf data of the stepper that follows the leaves to their owners (CellAdvance sets it): remesh() sends the entries of the
    // leaves that stay, and partition() gives every rank the entries of all (the whole mesh on every rank).
    LeafHistory* history = nullptr;
    // Test switches of remesh(ad): `flag_hook` replaces the indicator (it gets the fetched region, the indices of the owned leaves in it,
    // and fills their refine / coarsen flags); `region_shrink` adds that many rings to the region (a negative one must make it fail).
    std::function<void(const CellMesh&, const std::vector<int>&, std::vector<char>&, std::vector<char>&)> flag_hook;
    int region_shrink = 0;
    // The adaptation of a fresh start without a whole mesh on any rank: `topo` is the faceless topology of the base mesh (already
    // refined to the initial levels); every rank builds its share of it directly, then the passes of CellAdaptor::init_adapt run
    // through remesh(), `fill` giving the initial condition on the share (all its leaves). `topo` is empty afterwards. Returns the number of passes.
    int init_adapt(CellMesh& topo, CellAdaptor& ad, const std::function<void(CellMesh&)>& fill);
    // A resume without a whole mesh on any rank: `topo` is the faceless topology of the checkpoint's leaves; every rank builds its share
    // of it (as init_adapt does) and `fill` sets the state of all the leaves of the share. No adaptation pass. Collective.
    void resume_share(const CellMesh& topo, const std::function<void(CellMesh&)>& fill);
    // Test switches of remesh(): `shadow` makes the mesh and the engine of the whole new mesh after every remesh, cuts the share from
    // them and throws if the share built directly differs (mesh, tables, lists): O(N) per rank, for the tests only.
    // `first_extra`: rings added to the first reach tried (a negative one makes the retry run); `region_retries` counts the retries.
    bool shadow = false;
    int first_extra = 1, region_retries = 0;
    // The leaves of the mesh that intersect the region `items` (collective). The requests go to the ranks that own the leaves under
    // the splitters `split` (split[level][rank] = first key of the rank, then the end); each answers from `responder`, a mesh that holds
    // at least its own leaves (with their state `resp_state`, or none: then the result has no state). `out` gets the leaves found,
    // the rank's own among them, as a partial mesh. Level by level, coarse to fine; a cell inside a leaf already found is not asked.
    // `direct`: leaves of `responder` this rank owns that go into `out` as they are (the owned leaves a region is grown from); their
    // cells may then be left out of the boxes, so that only the margin around them is walked.
    void fetch_leaves(const std::vector<std::vector<uint64_t>>& split, const CellMesh& responder, const Field* resp_state,
                      const std::vector<RegionItem>& items, CellMesh& out, FetchPlan* plan = nullptr,
                      const std::vector<int>* direct = nullptr) const;
    // The cut of a level into R blocks of equal weight along its Morton order: `w` the weights of its leaves in that order (integers >= 1),
    // the result the position of each block's first leaf (R + 1 entries, the last = w.size()). Block r starts at the leaf whose weight
    // interval [before, before + w) holds floor(W r / R), W the level's total; with every weight 1 that is floor(n r / R). A leaf heavier
    // than a block leaves the blocks before it empty.
    static std::vector<long long> block_starts(const std::vector<long long>& w, int R);
    // The weight of the leaf (level, i, j, k) in the cut (CellFluxEngine::partition_weight, or `weight_override` when set: a test hook).
    long long leaf_weight(int level, int i, int j, int k) const;
    std::function<int(int level, int i, int j, int k)> weight_override;
    // The rank that owns the cell (level, key) under the splitters `split`.
    static int owner_in(const std::vector<std::vector<uint64_t>>& split, int level, uint64_t key);
    const std::vector<std::vector<uint64_t>>& splitters() const { return split_; }
    // True if the lists and the ownership of the two objects are the same (the shadow check).
    bool same_lists(const CellParallel& other) const;
    // True if the two objects own, hold and exchange the same leaves; the numbers of the faces may differ (a mesh with regular blocks has fewer).
    bool same_halo(const CellParallel& other) const;
    // Accumulated wall time [s] of remesh(): region + fetch + indicator, flags + adapt of topo, state migration, engine build,
    // partition + localize + halo.
    // The timers of the remesh since the last reset (the initial passes are reset out of them).
    void reset_timers() { t_topo = t_region = t_flags = t_migrate = t_rebuild = t_repartition = 0.0; region_retries = 0; }
    double t_topo = 0.0, t_region = 0.0, t_flags = 0.0, t_migrate = 0.0, t_rebuild = 0.0, t_repartition = 0.0;
    // True if the whole mesh (not only this rank's share) has leaves at `level`. Every rank must run the collective calls of a level
    // that exists anywhere, also when it holds no leaf of it (a localized mesh may have an empty level that others do not).
    bool level_present(int level) const { return level_present_[static_cast<size_t>(level)] != 0; }
    // Every rank gets the leaves of all ranks, in (level, key) order: the arrays of a whole mesh and its state (collective; the
    // mesh may be localized or not). For the checkpoint and the dump. With `root_only` only rank 0 gets them (the other ranks' arrays
    // are empty): the other ranks never hold a copy of the whole state.
    void collect(std::vector<int>& level, std::vector<int>& ci, std::vector<int>& cj, Field& U, bool root_only = false) const;
    // The same with the k coordinates (a 3-D mesh; ck is empty for a 2-D one).
    void collect(std::vector<int>& level, std::vector<int>& ci, std::vector<int>& cj, std::vector<int>& ck, Field& U,
                 bool root_only = false) const;
    // Gather another per-leaf field in the same global order (e.g. residual contributions for deterministic post-processing).
    void collect_field(const Field& values, Field& out, bool root_only = false) const;
    // The owned leaves of every rank reach rank 0 one rank after the other (collective), so that rank 0 never holds more than its
    // own leaves and those of one other rank: what a checkpoint of a mesh too large for one rank is written from. Both functions
    // are called on rank 0 only. `plan(counts)` comes first, with counts[r][l] = the leaves of level l that rank r owns; then
    // `visit(r, records)` for r = 0, 1, ..., with the records (level, i, j, [k,] the state: 3 + kNVar doubles, one more in 3-D)
    // of rank r's leaves, level after level, each level in key order. The whole mesh in (level, key) order is, level by level,
    // the blocks of the ranks 0, 1, ... Every record is followed by the states extra(c) of its leaf c (kNVar more doubles each).
    void stream_owned(const std::function<void(const std::vector<std::vector<long long>>& counts)>& plan,
                      const std::function<void(int r, const std::vector<double>& records)>& visit,
                      const std::vector<std::function<State(int c)>>& extra = {}) const;

    // Test switch: after partition() the state of the leaves this rank does not hold is set to NaN, so that a missing halo
    // cell cannot go unnoticed.
    bool poison = false;

    // This rank and the number of ranks.
    int rank() const { return comm_.rank; }
    int size() const { return comm_.size; }
    // Rank that owns a leaf.
    int owner(int leaf) const { return owner_[static_cast<size_t>(leaf)]; }
    // Rank that owns the leaf (level, Morton key) of the current partition (a binary search of the level's splitters).
    int owner_of(int level, uint64_t key) const;
    bool holds(int leaf) const { return held_[static_cast<size_t>(leaf)] != 0; }

    // Push the stage state of the owned leaves of `level` that other ranks read in the faces of that level.
    void exchange_stage(int level) { exchange_stage(level, mesh_.U); }
    void exchange_stage(int level, Field& U);   // a state of the leaves of the share kept elsewhere
    // positivity_fallback: the flags (one entry per leaf of the share) of the owned leaves of `level` to the ranks that hold them as
    // halo, along the lists of exchange_stage; the halo entries are overwritten.
    void exchange_flags(int level, std::vector<char>& flags);
    // Push the final state of the owned leaves of `level` to every rank that reads them.
    void exchange_final(int level) { exchange_final(level, mesh_.U); }
    void exchange_final(int level, Field& U);   // another field of the leaves of the share
    // Push the owned solid leaves (after the solid reset).
    void exchange_solid();
    // Fine owners send the registers of the coarse-fine faces of `level` (level >= 1) to the owners of the coarse leaves.
    void exchange_registers(int level);
    // Every rank gets the state of every leaf (before the indicator, and to write results).
    void gather_state();
    double reduce_max(double v) const { return comm_.size > 1 ? comm_.allreduce_max(v) : v; }
    // Sum of the ranks' values (collective). Across rank counts it agrees to roundoff only (the partial sums are added in another order).
    double reduce_sum(double v) const { return comm_.size > 1 ? comm_.allreduce_sum(v) : v; }

    // How far the reads of a distributed run reach, independent of the partition: every
    // read is measured from the leaf whose owner makes it (the driver), in rings of the driver's level (see ring()).
    struct HaloReach {
        enum Kind { Interior, CoarseFine, Boundary, GhostImage, SolidReset, NumKinds };
        // Interior: reads of a same-level face, from either of its leaves (both owners compute it); CoarseFine: of a
        // coarse-fine face, from its fine leaf; Boundary: of a boundary face, from its leaf; GhostImage: the image leaves of a
        // ghost leaf that a finest-level face reads, from that face's driver; SolidReset: the reads of the solid reset
        // (neighbours, ghost images), from the solid leaf.
        // Largest ring per kind and level difference: ring[kind][max_level + level(driver) - level(read)] (max_level: the same
        // level, one more: the read leaf one level coarser, one less: one level finer); -1 where no such read was seen.
        std::vector<int> ring[NumKinds];
        std::vector<long long> reads;   // number of reads (with repetitions) per ring, all kinds together
        int max(int kind) const;        // largest ring of a kind (0 if none)
        int max() const;                // of all kinds
    };
    // The reach of every read the engine's faces make on `mesh`, measured over all of its leaves.
    static HaloReach halo_reach(const CellMesh& mesh, const CellFluxEngine& engine);
    // Ring of leaf b seen from leaf a: 0 if b == a, else the smallest k >= 1 such that b overlaps the square of a dilated by k
    // cells of a's level (1: b touches a, even at a corner only); periodic axes wrap.
    static int ring(const CellMesh& mesh, int a, int b);

    // Leaves of level l owned by rank r: [owned_begin, owned_end).
    int owned_begin(int r, int l) const { return ob_[static_cast<size_t>(r)][static_cast<size_t>(l)]; }
    int owned_end(int r, int l) const { return oe_[static_cast<size_t>(r)][static_cast<size_t>(l)]; }
    // Number of leaves held (owned + halo) on this rank.
    int held_count() const;
    // Number of leaves read by this rank but owned elsewhere (the halo).
    int halo_count() const;

private:
    struct Lists {
        // per rank: leaf indices in increasing order, i.e. by (level, key); face indices of the registers ordered by their
        // (fine leaf, side)
        std::vector<std::vector<int>> send, recv;
    };
    void push_leaves(const Lists& lists, Field& U);
    std::vector<std::vector<double>> push_send_, push_recv_;   // (kept between the exchanges)
    // partition() in two halves: the first communicates nothing and, with `whole`, returns false if the partial mesh does not
    // cover what this rank's faces read (the caller then makes a larger one on every rank before going on); the second is the
    // exchange of the requests and the lists that need the other ranks.
    bool partition_local(const CellMesh* whole, const GlobalFacts* facts = nullptr);
    // The block starts (positions in the level) of level l of the whole mesh `g` (block_starts of its leaves' weights).
    std::vector<long long> level_blocks(const CellMesh& g, int l) const;
    void partition_exchange();
    // The share of the leaves `mine` (indices in `topo`, without state): the reach of region_mask with retries, then
    // partition_exchange and localize.
    void build_share(const CellMesh& topo, const std::vector<int>& mine);
    // The run of keys of each level that `owned` (leaves of `of`, in order) covers, as the leaves the regular blocks of `to` may take.
    void span_blocks(CellMesh& to, const CellMesh& of, const std::vector<int>& owned) const;
    // The second half of a remesh. The leaves this rank brings to the new mesh, with their state and, per level, their keys:
    struct NewLeaves {
        std::vector<int> lv, ii, jj, kk;
        Field U, T;   // T: rho k and rho omega with the SST model, else empty
        std::vector<std::vector<uint64_t>> keys;
        explicit NewLeaves(int max_level) : keys(static_cast<size_t>(max_level) + 1) {}
        void add(int dim, int l, int i, int j, int k, const State& u);
    };
    // the facts of the new mesh; every leaf goes to its owner (`nl` then holds the leaves this rank owns), and with it the history of the old
    // leaves that stay (stays[k] for the leaf owned[k]);
    GlobalFacts settle(NewLeaves& nl, const std::vector<int>& owned, const std::vector<char>& stays);
    // the share of those leaves, its partition and its halo. Returns when the mesh and the engine were built.
    std::chrono::steady_clock::time_point rebuild_share(NewLeaves& nl, const GlobalFacts& gf);
    // The shadow check of remesh(): the share just built against the one cut from the mesh and engine of the whole new mesh.
    void check_against_whole_build();
    // The share of the new owned leaves (arrays, state, the facts of the new mesh): the region around them is fetched from the other
    // owners (fetch_leaves), the partial mesh, the engine tables and the partition are made from it, retrying with a wider reach if a
    // face reads what the share lacks; then partition_exchange and localize.
    void build_share_fetched(const std::vector<int>& lv, const std::vector<int>& ii, const std::vector<int>& jj, const std::vector<int>& kk,
                             const Field& U, const GlobalFacts& gf, std::chrono::steady_clock::time_point* built);
    // The leaves of `topo` this rank owns under the equal-weight split of each level (level_blocks).
    void owned_leaves(const CellMesh& topo, std::vector<int>& out) const;
    // The leaves a rank keeps to build its share directly: those within the reach of its owned leaves of `topo` (the whole mesh
    // after the adapt), `extra` rings more than the measured reach, and the leaves along the mass-flow inlets.
    void region_mask(const CellMesh& topo, const std::vector<int>& owned, int extra, std::vector<char>& keep) const;
    // Sparse all-to-all of vectors of any length: the sizes first, then the data (recv is sized here). send[own rank] must be empty.
    void exchange_sized(const std::vector<std::vector<double>>& send, std::vector<std::vector<double>>& recv) const;
    // The owned leaves of all ranks as records (level, ci, cj, state), 3 + kNVar doubles each, in rank order
    // (with `root_only`, on rank 0 only).
    void gather_owned(std::vector<double>& all, bool root_only = false, const Field* values = nullptr) const;

    bool localized_ = false;
    std::vector<char> level_present_;   // per level: the whole mesh has leaves there (set by partition())
    std::vector<char> face_keep_;   // faces this rank computes or reads for the transverse correction, until localize()
    CellMesh& mesh_;
    CellFluxEngine& engine_;
    CellComm comm_;
    std::vector<std::vector<uint64_t>> split_;   // [level][rank]: first Morton key of each rank's block (R + 1 entries)
    std::vector<int> owner_;
    std::vector<char> held_;
    std::vector<std::vector<int>> ob_, oe_;   // [rank][level]
    std::vector<std::vector<double>> req_;    // between the two halves of partition(): the requests to each owner
    std::vector<char> stage_mask_;            // ... the leaves read in a stage of their own level
    std::vector<Lists> stage_, final_, reg_;  // per level
    Lists solid_;
};

}   // namespace fv
