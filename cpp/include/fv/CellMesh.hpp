// Cell-based adaptive mesh: a flat list of leaf cells (level, i, j[, k]) sorted by (level, Morton key), the face list
// between them and a cell -> face gather list, in two dimensions (quadtree leaves) or three (octree leaves, CellMesh::make_3d).
// Topology and data transfer; no physics.
//
// Level l has (nx << l) x (ny << l) [x (nz << l)] cells of size (Lx / nx / 2^l, Ly / ny / 2^l[, Lz / nz / 2^l]); level 0 is the
// user's base mesh, so a mesh with level-0 leaves only carries exactly the geometry of `Mesh` (same expressions, bit for bit).
// Vertex 2:1 balance: two leaves that touch, even at a single corner (or edge), differ by at most one level.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "fv/CellKey.hpp"
#include "fv/Core.hpp"

namespace fv {

// What a face separates.
enum class CellFaceKind : uint8_t {
    Interior,     // two leaves of the same level
    CoarseFine,   // a fine leaf and a leaf one level coarser (the coarse side is covered by 2 such faces in 2-D, 4 in 3-D)
    Boundary,     // one leaf and the edge of the domain
};

// A leaf that is not in a partial mesh (a face end, a neighbour); never -1, which is the missing side of a boundary face.
constexpr int kOutside = -2;

// rho k and rho omega (CellMesh::T) through a remesh: a child has its parent's k and omega with its own density; a parent the mean of its four children.
inline State child_turbulence(const State& T, double rho, double rho_child) { return {T[0] / rho * rho_child, T[1] / rho * rho_child, 0.0, 0.0, 0.0}; }
inline State mean_turbulence(const State& a, const State& b, const State& c, const State& d) {
    return {((a[0] + b[0]) + (c[0] + d[0])) * 0.25, ((a[1] + b[1]) + (c[1] + d[1])) * 0.25, 0.0, 0.0, 0.0};
}
// The same of the eight children of a 3-D leaf, at(0) .. at(7) in child order: each z-plane as in 2-D, then the two planes (as the state).
template <class At>
inline State mean_turbulence_3d(const At& at) {
    State m{};
    for (size_t q = 0; q < 2; ++q)
        m[q] = (((at(0)[q] + at(1)[q]) + (at(2)[q] + at(3)[q])) + ((at(4)[q] + at(5)[q]) + (at(6)[q] + at(7)[q]))) * 0.125;
    return m;
}

// One face between two leaves, or between a leaf and a domain edge.  `left` / `right` are the leaves on the
// lower / higher side along `axis` (-1 on the missing side of a boundary face, kOutside in a partial mesh for a leaf that is not
// kept); across a periodic wrap `left` is the last column (row, layer) and `right` the first.  The face belongs to the level of
// the finer of its two cells.
struct CellFace {
    int left = -1, right = -1;
    int level = 0;                          // level of the finer cell
    int tpos = 0;                           // index, at `level`, of the finer cell along the first transverse axis (transverse1)
    int tpos2 = 0;                          // 3-D: the same along the second transverse axis (transverse2); 0 in 2-D
    uint8_t axis = 0;                       // 0: normal to x, 1: normal to y, 2: normal to z (3-D)
    CellFaceKind kind = CellFaceKind::Interior;
    Face side = Face::Left;                 // boundary faces only: the domain edge
    double length = 0.0;                    // measure of the finer cell's side: a length in 2-D, an area in 3-D (Mesh::face_area)
};
static_assert(sizeof(CellFace) == 32, "CellFace is read by every face loop of the engine: keep it at 32 bytes");

// A leaf's neighbourhood across one side (a summary of the face list).
struct CellNeighbour {
    // Outside: a partial mesh does not know this side (a leaf across it, or one of the finer ones, is not kept)
    enum class Kind { Boundary, Same, Coarser, Finer, Outside } kind = Kind::Boundary;
    int a = -1;   // the neighbour leaf; for Finer the one at the lowest transverse position(s)
    int b = -1;   // Finer only: the next one along the first transverse axis (the upper one in 2-D)
    int c = -1;   // Finer in 3-D only: the next ones along the second transverse axis, (t1, t2 + 1) ...
    int d = -1;   // ... and (t1 + 1, t2 + 1)
};

// A box of cells of one level: a bitmap over [i0, i0 + w) x [j0, j0 + h) (see dilate_cells in CellRemesh.hpp). 2-D.
struct CellBox {
    int i0 = 0, j0 = 0, w = 0, h = 0;
    int k0 = 0, d = 1;     // 3-D: the z range [k0, k0 + d) (2-D: one layer)
    std::vector<char> g;   // g[((k - k0) * h + (j - j0)) * w + (i - i0)]
};

class CellMesh;

// What BlockRule::marks says of a leaf.
enum class BlockMark : char {
    None,
    Beside,   // neither it nor a leaf beside it is regular (a band cell of a body's wall)
    Reach,    // nor any leaf that has it within BlockRule::reach straight across a side (a solid leaf)
};

// Which leaves form regular blocks (CellMesh::blocks): those with every cell within `reach` straight across each side, and with `diagonal` the
// cells across its edges (the corners in 2-D), a leaf of their own level or beyond a side of the domain (its ghost layers): any side for
// a leaf that is not beside it, one of `sides` (bit 2 axis + upper) for a leaf beside it too. reach = 0: no blocks, a face between any two leaves.
struct BlockRule {
    int reach = 0;
    bool diagonal = false;
    // What the leaves alone do not show, asked for whenever the blocks are looked for (one mark per leaf; left empty: none). Without a body: not set.
    std::function<void(const CellMesh&, std::vector<BlockMark>&)> marks = {};
    int sides = 0;
    int apart = 0;   // the sides (bits as above) that a leaf of a block has `reach` leaves or more away: it reads no ghost layer of them
    bool on() const { return reach > 0; }
};

// A block of edge^dim leaves of one level, consecutive in the leaf list from `first` on.
struct CellBlock {
    int first, edge;
};

// Leaf cells of an adaptive mesh, their faces and the gather lists; see the file header.
class CellMesh {
public:
    // 2-D base mesh nx x ny on [x0, x0+Lx] x [y0, y0+Ly]; levels 0..max_level.  A periodic axis wraps its two edges.
    // Throws if the finest level does not fit the keys (nx << max_level must stay below 2^29).
    CellMesh(double Lx, double Ly, int nx, int ny, int max_level = 0, bool periodic_x = false,
             bool periodic_y = false, double x0 = 0.0, double y0 = 0.0, BlockRule rule = {});
    // 3-D base mesh nx x ny x nz on [x0, x0+Lx] x [y0, y0+Ly] x [z0, z0+Lz] (octree leaves). The finest level must have fewer than
    // 2^21 cells per axis.
    static CellMesh make_3d(double Lx, double Ly, double Lz, int nx, int ny, int nz, int max_level = 0, bool periodic_x = false,
                            bool periodic_y = false, bool periodic_z = false, double x0 = 0.0, double y0 = 0.0, double z0 = 0.0,
                            BlockRule rule = {});
    // A mesh with the geometry of `like` (2-D or 3-D) and no leaf, to be filled by assign_leaves / assign_partial_leaves: the base
    // mesh is not built (its sort and its faces cost as much as a remesh of a share).
    static CellMesh make_empty(const CellMesh& like);

    // --- leaves (parallel arrays, sorted by (level, Morton key) of (ci, cj[, ck])) ---
    // Number of leaves.
    int num_leaves() const { return static_cast<int>(level.size()); }
    // First leaf of level l (level_begin[max_level + 1] == num_leaves()); each level is one contiguous run.
    std::vector<int> level_begin;
    std::vector<int> level, ci, cj;   // level and integer coordinates (at that level) of every leaf
    std::vector<int> ck;              // the z coordinate: 0 for every leaf of a 2-D mesh
    // Conservative state of every leaf; empty = no state (adapt then skips the transfer).
    Field U;
    // rho k and rho omega of every leaf in slots 0 and 1 (a run with turbulence_model = sst; else empty).
    Field T;

    // Dimension: 2 or 3.
    int dim = 2;
    // Sides of a leaf (4 or 6, in Face order): the gather lists are indexed sides() * c + s.
    int sides() const { return 2 * dim; }
    // Children of a cell (4 or 8).
    int children() const { return 1 << dim; }
    // Faces on a side towards finer leaves (2 or 4).
    int fine_faces() const { return 1 << (dim - 1); }

    // Cell size in x at level l (exact halving of the base size).
    double dx(int l) const { return dx0_ / static_cast<double>(1 << l); }
    // Cell size in y at level l.
    double dy(int l) const { return dy0_ / static_cast<double>(1 << l); }
    // Cell size in z at level l (3-D).
    double dz(int l) const { return dz0_ / static_cast<double>(1 << l); }
    // Area of a leaf (2-D; the cell measure of a 2-D mesh).
    double area(int leaf) const { return dx(level[leaf]) * dy(level[leaf]); }
    // Volume of a leaf: dx dy dz in 3-D, the area in 2-D (as Mesh::cell_volume).
    double volume(int leaf) const {
        return dim == 3 ? dx(level[leaf]) * dy(level[leaf]) * dz(level[leaf]) : area(leaf);
    }
    // Global x of the centre of a leaf; at level 0 equal to Mesh::xc.
    double xc(int leaf) const { return (ci[leaf] + 0.5) * dx(level[leaf]) + x0; }
    // Same for y.
    double yc(int leaf) const { return (cj[leaf] + 0.5) * dy(level[leaf]) + y0; }
    // Same for z (3-D).
    double zc(int leaf) const { return (ck[leaf] + 0.5) * dz(level[leaf]) + z0; }
    // Cells in x at level l.
    int nx_at(int l) const { return nx << l; }
    // Cells in y at level l.
    int ny_at(int l) const { return ny << l; }
    // Cells in z at level l (1 in 2-D).
    int nz_at(int l) const { return dim == 3 ? nz << l : 1; }
    // Morton key of the cell (i, j, k) of a level (k ignored in 2-D).
    uint64_t key_of(int i, int j, int k = 0) const { return cell_key(dim, i, j, k); }

    // Leaf with exactly these coordinates, or -1.  (A lookup, never used in a time loop.)
    int find(int l, int i, int j, int k = 0) const;
    // Leaf equal to or containing cell (l, i, j[, k]) (coordinates inside the domain), or -1 if that cell is subdivided.
    int covering(int l, int i, int j, int k = 0) const;
    // The Morton keys of the leaves, ascending within a level.
    const std::vector<uint64_t>& leaf_keys() const { return mkey_; }

    // --- regular blocks (found again after every adapt; empty without a rule) ---
    // A run whose engine takes the fluxes of the blocks' leaves from the sweeps over a uniform mesh (CellTiles.cpp) sets the rule: two `inner`
    // leaves then have no face between them, and neither has any table numbered by face.
    BlockRule block_rule;
    // The leaves the blocks may take, one run of Morton keys [first, end) per level: those a rank advances (a run may be empty). Not set (no
    // entry): every leaf. The share of a rank (build_from) needs it, since the leaves of its halo are in no block.
    std::vector<std::array<uint64_t, 2>> block_span;
    // Look for the blocks again over the same leaves, after the rule or its marks changed, and make the faces to suit: like an adapt that kept
    // every leaf (version, prev_leaf, prev_face), so the engine has to be built again. A whole mesh only (a share: CellParallel::follow_body).
    void refind_blocks();
    // The blocks, level by level: those of level l are blocks[block_begin[l] .. block_begin[l + 1]). They do not depend on the number of threads.
    std::vector<CellBlock> blocks;
    std::vector<int> block_begin;
    // Per leaf: a regular leaf of a block (a block may hold a few irregular ones).
    std::vector<char> inner;
    // The edges of a block, in leaves.
    static constexpr int kMinBlock = 8;
    static constexpr int max_block(int d) { return d == 3 ? 32 : 64; }
    // The blocks among the leaves b .. e-1 of one level, the largest first (no larger than `largest`), given which of them are
    // regular; appended to `blocks`. in[c - b]: a regular leaf of one of them. Returns the number of those.
    int choose_blocks(int b, int e, int largest, const std::vector<char>& regular, std::vector<CellBlock>& blocks, char* in) const;

    // --- faces (rebuilt after every adapt) ---
    // All faces but those between two `inner` leaves, non-decreasing in level; face_level_begin[l] is the first of level l (size max_level + 2).
    std::vector<CellFace> faces;
    // First face of each level.
    std::vector<int> face_level_begin;
    // Cell -> faces gather list: the faces on side s (Face::Left..Top, ..Back in 3-D) of leaf c are
    // side_face[side_ptr[sides() c + s] .. side_ptr[sides() c + s + 1]): one, or fine_faces() (finer neighbours) ordered by the
    // transverse position (tpos2 major, tpos minor); the single entry of a boundary side is the boundary face.
    // Empty between two `inner` leaves; any other empty side is one of a partial mesh, looking outside it.
    std::vector<int> side_ptr, side_face;
    // Neighbourhood of a leaf across a side.
    CellNeighbour neighbour(int leaf, Face side) const;

    // --- adaptation ---
    // How adapt fills the children of a refined leaf. quadratic = false: each gets the parent's state. True (a run with a
    // reconstruction, set by the remesh driver): the parent's quadratic, child_states. gm1 = gamma - 1 and gp = gamma p_inf are
    // the gas of its positivity guard.
    struct ChildFill {
        bool quadratic = false;
        double gm1 = 0.4, gp = 0.0;
        bool mirror[6] = {};   // sides of the domain (Face) beyond which lies the mirror image of the flow (CellFluxEngine::mirror_side)
    };
    ChildFill fill;
    // The states of the children() children of a leaf, in child order (child_offset), from the state U: the averages of the
    // quadratic of the parent and its neighbours of the same size (a subdivided one: its mean; a coarser one: its own children,
    // by the same rule). The curvature terms average out over a child, so a child is u + central slopes at +-1/4 + cross terms:
    // exact for a quadratic, and the children's mean is the parent's state. Beyond a side of `fill.mirror` lies the
    // mirror image of the cells inside; beyond any other side of the domain nothing: the one-sided difference. A child not positive or outside the range of the states read: limited linear slopes, else
    // the parent's state. check: a partial mesh, a needed cell that is not there throws std::logic_error.
    void child_states(int leaf, State* kids, bool check = false) const;
    // Split the leaves with refine[c] != 0 (not at max_level) into children() children (states: see fill), then
    // refine more leaves, as far as needed, until the vertex 2:1 balance holds.  Merge the children() sibling leaves into
    // their parent (their mean) when all have coarsen[c] != 0, none is refined, and the parent would keep the balance with every
    // neighbour as it is after this call's refinements; a merge that would not is skipped (conservative: decided on the state
    // before the call, so the outcome does not depend on the order of the groups).  Empty vectors mean "none".  Rebuilds the
    // faces (only if something changed) and returns whether the leaves changed.
    bool adapt(const std::vector<char>& refine, const std::vector<char>& coarsen = {});

    // Replace the leaves by the given ones (a restart): level and integer coordinates of every leaf, in any order; `state`,
    // if given, holds the state in the same order and is reordered with them. Throws if the leaves do not tile the domain or
    // break the vertex 2:1 balance. Rebuilds the faces. `ks` is empty for a 2-D mesh.
    void assign_leaves(const std::vector<int>& levels, const std::vector<int>& is, const std::vector<int>& js,
                       Field* state = nullptr);
    void assign_leaves(const std::vector<int>& levels, const std::vector<int>& is, const std::vector<int>& js,
                       const std::vector<int>& ks, Field* state = nullptr);

    // --- partial mesh (one rank's share of a distributed run, CellParallel::localize) ---
    // Keep only the leaves with keep_leaf != 0 and the faces with keep_face != 0 (call on a whole mesh), in the same order: the
    // leaf and face indices become local ones, leaf_map / face_map give the new index of every old leaf / face (-1: dropped).
    // A face keeps its end as kOutside if that leaf is dropped; a side whose faces are not all kept has an empty gather list
    // (neighbour() says Outside). The state U goes with the leaves, and so do the regular blocks, whose leaves must all be kept, with
    // all the faces of their inner leaves. Frees the incremental bookkeeping.
    void keep_partial(const std::vector<char>& keep_leaf, const std::vector<char>& keep_face, std::vector<int>& leaf_map,
                      std::vector<int>& face_map);
    // The same kind of partial mesh built directly from the whole mesh `whole` (same geometry) and the leaves to keep, without
    // a face list of the whole mesh: the kept leaves in their order, the faces they make (a leaf that is not kept is kOutside
    // at the other end of a face), a side whose faces are not all there empty. The state of a leaf comes from whole_state (one
    // entry per leaf of `whole`) if given. With a block rule the regular blocks are looked for among the leaves of block_span (which must
    // be set) and no face is made inside them; a leaf whose reach is not among the leaves kept is not regular.
    // `reuse`: this mesh is the partial mesh the share was before (the same rank's share before a remesh). The bookkeeping of an
    // adapt is then filled against it, so that dependent tables are updated instead of rebuilt: prev_leaf (the index the leaf had,
    // -1 if it was not there), topo_dirty (a leaf that was not there, or one with a leaf that came or went in a square of its size
    // across a side) and prev_face (the face the leaf had on that side, -1 if it was not kept). FENICE_FULL_REBUILD turns it off.
    void build_from(const CellMesh& whole, const std::vector<char>& keep_leaf, const Field* whole_state = nullptr, bool reuse = false);
    // The leaves given (any subset of a mesh, in any order) as a partial mesh without faces: sorted by (level, key), with the lookups
    // (find, covering). The state, if given, follows the leaves. For a fetched region (CellParallel::fetch_leaves). `ks` empty in 2-D.
    void assign_partial_leaves(const std::vector<int>& levels, const std::vector<int>& is, const std::vector<int>& js, Field* state);
    void assign_partial_leaves(const std::vector<int>& levels, const std::vector<int>& is, const std::vector<int>& js,
                               const std::vector<int>& ks, Field* state);
    // True if the leaves, faces, gather lists and level runs are the same as those of `other` (tests).
    bool same_arrays(const CellMesh& other) const;
    // A faceless mesh keeps the leaves and the lookups (find, covering, the level runs) but no face list or side lists, so adapt()
    // costs no face work: the topology a rank keeps next to its share (CellParallel::remesh). Turning it off rebuilds the faces.
    void set_faceless(bool on);
    // True after keep_partial / build_from (until the leaves are assigned again).
    bool partial = false;

    // --- last change of the leaves (lets dependent tables be updated instead of rebuilt) ---
    // Counter of the changes of the leaves (construction, adapt, assign_leaves).
    long long version = 0;
    // After an adapt that changed the leaves (empty after any other change, or with FENICE_FULL_REBUILD set): for every leaf
    // its index before the call (-1: a new leaf, a child or a parent)...
    std::vector<int> prev_leaf;
    // ... whether its neighbourhood may have changed: a new leaf, or one of the squares (cubes) of its size across its sides holds
    // a new leaf. The faces, neighbours and stencils of a clean leaf are its old ones with the indices renumbered...
    std::vector<char> topo_dirty;
    // ... and for every face its index before the call (-1: made anew; the faces a clean leaf makes are copied).
    std::vector<int> prev_face;
    // With record_sources set (a distributed run, which moves the state by itself), an adapt that changed the leaves also sets, for
    // every leaf, where its state comes from: {c, -1, ...}: the state of the old leaf c (a leaf that stayed, or the injection
    // into a child of a refined leaf); {a, b, c, d[, e, f, g, h]}: the mean of the old leaves of a merged group, in child order
    // (child_offset: x fastest, then y, then z); the unused entries are -1.
    // The decisions of adapt on any mesh with lookups: a whole mesh, or the partial mesh of a fetched region (CellParallel::remesh).
    // forced_by_finer: leaf b, not flagged itself, must be refined because a finer leaf around its block is (R: one flag per leaf).
    // merge_ok: the sibling group anchored at the leaf a (even coordinates) can be merged (coarsen, R: one flag per leaf). With
    // `check`, a cell that holds no leaf at all (a region that was fetched too small) throws std::logic_error instead of counting
    // as subdivided.
    bool forced_by_finer(int b, const std::vector<char>& R, bool check) const;
    bool merge_ok(int a, const std::vector<char>& coarsen, const std::vector<char>& R, bool check) const;
    // True if the cell (l, i, j[, k]) is covered by a leaf or holds leaves.
    bool has_leaf_under(int l, int i, int j, int k = 0) const;
    bool record_sources = false;
    std::vector<std::array<int, 8>> source;

    // Bytes of the leaf arrays, the state, the faces, the gather lists, the lookup tables and the incremental bookkeeping.
    double memory_bytes() const;

    // --- mesh data ---
    double Lx = 0.0, Ly = 0.0, Lz = 1.0;
    int nx = 1, ny = 1, nz = 1, max_level = 0;
    bool periodic_x = false, periodic_y = false, periodic_z = false;
    double x0 = 0.0, y0 = 0.0, z0 = 0.0;

private:
    CellMesh() = default;   // make_3d fills the fields
    double dx0_ = 0.0, dy0_ = 0.0, dz0_ = 1.0;
    // Lookup (position -> leaf): a dense table per level over the bounding box of the level's leaves (gbox_: i0, j0, k0, w, h, d)
    // where the box's cell count is small compared with the leaf count, else a binary search of the Morton keys of the level's
    // leaves (mkey_, parallel to the leaf arrays). The box, not the whole level: a rank's share covers a part of the domain only.
    std::vector<std::vector<int>> grid_;
    std::vector<std::array<int, 6>> gbox_;
    std::vector<uint64_t> mkey_;

    std::vector<int> face_off_;   // faces made by leaf c: faces[face_off_[c] .. face_off_[c + 1])
    bool faceless_ = false;
    // the work arrays of adapt, kept from one to the next (new ones cost their first touch every time); a copy of the mesh starts without
    struct NewLeaf {
        uint64_t key;
        int src;     // >= 0: the leaf it is (kept) or a child of; < 0: the parent of the group anchored at leaf -1 - src
        bool kept;
    };
    struct AdaptWork {
        std::vector<NewLeaf> streams, merged, order;
        AdaptWork() = default;
        AdaptWork(const AdaptWork&) {}
        AdaptWork(AdaptWork&&) = default;
        AdaptWork& operator=(const AdaptWork&) { return *this; }
        AdaptWork& operator=(AdaptWork&&) = default;
    };
    AdaptWork work_;
    std::vector<CellFace> face_spare_;   // the face list before last, reused as the buffer of the next rebuild

    // True if the leaves from c on, before `end`, are a whole aligned block.
    bool whole_block(int c, int end, int edge) const;
    // Fill blocks and inner from the leaves and the lookups.
    void find_blocks();
    // Leaves of the base mesh in Morton order, then rebuild (both constructors).
    void init_base();
    // Lookup tables, faces and gather lists of the current leaves. `incremental`: prev_leaf is set (adapt), the faces of the clean
    // leaves are copied from the old ones.
    void rebuild(bool incremental = false);
    // Level runs and the position -> leaf lookup of the current leaves.
    void build_lookups();
    // Set topo_dirty of the leaves whose square (cube) of their size across a side holds the cell (ln, i, j, k): the leaves of
    // level ln - 2 .. ln next to the block of their level that holds it, and the finer leaves on its sides (as rebuild marks them
    // around a new leaf).
    void mark_around(int ln, int i, int j, int k);
    // Wrap (i, j, k) of level l into the domain on periodic axes; false if it falls outside a non-periodic edge.
    bool wrap(int l, int& i, int& j, int& k) const;
    // The state of the cell (l, i, j, k) from the leaves (a leaf, the mean of its finer leaves, or a child of a coarser leaf as
    // child_states makes it), beyond a side of fill.mirror of its mirror image; false elsewhere outside the domain.
    bool cell_value(int l, int i, int j, int k, State& v, bool check) const;
    // The children of the cell (l, i, j, k) with state u0 (child_states).
    void children_of(int l, int i, int j, int k, const State& u0, State* kids, bool check) const;
    // Face that leaf c makes on side s, looked up in `in` (this mesh, or the whole mesh of build_from with the leaf's coordinates
    // given): 0 none (a finer neighbour, or the same-level neighbour makes it), 1 a face (f filled; its leaf ends are indices of
    // `in`), -1 the side faces finer leaves (none made).
    int face_of(const CellMesh& in, int c, int l, int i, int j, int k, int s, CellFace& f) const;
    // Leaves sorted by (level, key) from the given arrays (assign_leaves / assign_partial_leaves).
    void set_sorted_leaves(const std::vector<int>& lv, const std::vector<int>& ii, const std::vector<int>& jj,
                           const std::vector<int>& kk, Field* state, const char* who);
};

}   // namespace fv
