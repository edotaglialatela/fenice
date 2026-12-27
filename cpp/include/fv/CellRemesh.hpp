// Adaptation of a CellMesh from the solution: the face-variation indicator, the flags it gives, the
// finest-level band around an immersed body, and the remesh / initial adaptation drivers.
//
// Indicator:
// It is evaluated level by level on the cells of each level (the leaves of that level and the split ancestors of the deeper
// leaves, a split cell holding the mean of its children: 4 in 2-D, 8 in 3-D, which has 6 sides and a periodic z), so a parent has
// its own xi at the parent level:
//   1. xi = 0 in every cell of the level.
//   2. For every interface of the level (two cells of the level, or a cell and a coarser leaf) and every enabled variable
//      (density, pressure, velocity magnitude), with c_l, c_r the values on its two sides: m = max(min(|c_l|, |c_r|), floor),
//      variation = |c_r - c_l| / m; if variation >= criterion, the cells of the level on both sides get xi = 1.
//   3. `diffusion` iterations: every interface of two cells with one of them above `diffusion_trigger`, or of a cell above it
//      against a coarser leaf, adds `diffusion_coeff` to the cell(s) of the level; after all interfaces xi += added.
//   4. A leaf is refined if its xi >= split; four sibling leaves are joined if the xi of their PARENT cell is < join, where that
//      xi is computed (steps 2-3) with criterion * join_band, so a join needs a variation clearly below the refine trigger.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "fv/CellFlux.hpp"
#include "fv/CellMesh.hpp"

namespace fv {

// The cells of a level (NX x NY, periodic axes wrap) within r cells, along each axis, of the `seeds` (i, j): a bitmap over the box
// [i0, i0 + w) x [j0, j0 + h) that holds the seeds and the margin (the whole axis where the margin wraps a periodic one).
CellBox dilate_cells(const std::vector<std::array<int, 2>>& seeds, int NX, int NY, int r, bool periodic_x, bool periodic_y);
// The same in 3-D (Chebyshev distance r along each of the three axes): a bitmap over [i0, i0 + w) x [j0, j0 + h) x [k0, k0 + d).
CellBox dilate_cells3(const std::vector<std::array<int, 3>>& seeds, int NX, int NY, int NZ, int r, bool periodic_x, bool periodic_y,
                      bool periodic_z);

// Parameters of the indicator.  The defaults are a starting point for the user to fix (section 11).
struct CellIndicator {
    bool use_density = true, use_pressure = false, use_velocity = false;   // variables whose variation is tested
    double criterion = 0.1;          // relative variation across a face that flags both leaves
    double value_floor = 1e-2;       // floor of min(|c_l|, |c_r|); the velocity magnitude uses velocity_floor
    double velocity_floor = 0.1;
    int diffusion = 2;               // iterations of the smoothing
    double diffusion_coeff = 0.1;    // added to both leaves of a face per iteration
    double diffusion_trigger = 0.05; // a face spreads only if a leaf has xi above this
    double split = 0.15;             // refine at xi >= split
    double join = 0.10;              // join siblings when all have xi < join
    // The parent xi of the join test is evaluated with criterion * join_band (a dead band against the refine test: a flow whose
    // variation sits at the criterion would otherwise be joined and refined again every few remeshes). Fixed, not a parameter.
    static constexpr double join_band = 0.9;

    // Test switch: false joins four siblings when all four have xi < join at their own level (the rule of the first
    // version, which flickers at the edge of a refined region) instead of testing the parent's xi.
    bool parent_join = true;

    // The smoothing of step 3: interfaces {a, b} between two cells of the level, or {a, -1} between a cell and a coarser leaf.
    void diffuse(std::vector<double>& xi, const std::vector<std::array<int, 2>>& interfaces) const;
    // The same smoothing gathered per cell (and parallel): nbr[sides c + s] is the cell across side s of cell c in the same level,
    // -1 if a coarser leaf lies there, -2 if nothing does (sides: 4 in 2-D, 6 in 3-D). Gives the same bits as diffuse() on the
    // interfaces of that table.
    void diffuse_cells(std::vector<double>& xi, const int* nbr, int sides = 4) const;
    // Per leaf of `mesh`: its xi at its own level, and the xi of its parent cell at the parent level (1e300 at level 0).
    struct Result {
        std::vector<double> xi, xi_parent;
    };
    // On a partial mesh (a rank's region: whole sibling groups are not required) the values of a leaf are right as long as every
    // leaf listed by region() for it is present with its state; the others are not to be used.
    Result evaluate(const CellMesh& mesh, const Field& U, const EOS& eos) const;
    // The leaves of the whole mesh `mesh` that xi and xi_parent of the leaves `leaves` read: the leaves of the cells within
    // diffusion + 1 cells of the leaf (at its level) and of its parent (at the parent level), with the leaves under a split cell.
    // Sets need[c] = 1 for them (need has one entry per leaf; entries already set stay).
    void region(const CellMesh& mesh, const std::vector<int>& leaves, std::vector<char>& need) const;
    // xi of every leaf (evaluate(...).xi).
    std::vector<double> xi(const CellMesh& mesh, const Field& U, const EOS& eos) const;
};

// Remesh driver: indicator -> flags -> CellMesh::adapt -> CellFluxEngine::build.
class CellAdaptor {
public:
    // The mesh (with its state U) and engine must outlive the object.
    CellAdaptor(CellMesh& mesh, CellFluxEngine& engine, const EOS& eos, const CellIndicator& ind)
        : mesh_(mesh), engine_(engine), eos_(eos), ind_(ind) {}

    // Keep the surface of the immersed body, and `margin` finest-level cells on both sides of it (the ghost cells of the wall and the cells they
    // read), on the finest level: `factory` gives the body mask on any uniform mesh. In 2-D the band is every finest cell within `margin` of the
    // body's outermost cells (solid and cut ones); deeper inside, the indicator decides. Call before remesh / init_adapt.
    // 3-D: no mask of the finest level; a leaf is in the band when a finest cell inside it has its centre within `margin` finest widths
    // (the largest of dx, dy, dz) of the body's surface (near_body_surface). The ghost table is ready with margin 6 (its own rule).
    void set_body(std::function<ImmersedBoundary(const Mesh&)> factory, int margin = 2);
    // Keep every leaf that overlaps the box [x0, x1] x [y0, y1] at the finest level, whatever the indicator says (a static refined
    // region, `amr_force_box`). Call before remesh / init_adapt.
    void set_force_box(double x0, double x1, double y0, double y1) {
        box_ = {x0, x1, y0, y1, -1e300, 1e300};
        has_box_ = true;
    }
    // The same in 3-D with the z range [z0, z1].
    void set_force_box3(double x0, double x1, double y0, double y1, double z0, double z1) {
        box_ = {x0, x1, y0, y1, z0, z1};
        has_box_ = true;
    }

    // Keep every leaf within `cells` finest cells of the given sides of the domain (left, right, bottom, top) at the finest level. Call before
    // remesh / init_adapt.
    void set_wall_sides(const std::array<bool, 6>& sides, int cells) {
        wall_sides_ = sides;
        wall_cells_ = cells;
    }

    // One adaptation of the leaves from the current state; the engine is rebuilt when the leaves changed.
    // Returns whether they did.  xi of the call is kept in last_xi (per leaf of the mesh BEFORE the call).
    // rebuild: the engine is built again even if the topology did not change (the body moved: CellFluxEngine::body_changed).
    // flow = false: the indicator is not evaluated and only the body band (and the forced box) decides: leaves are refined near the body, none is joined;
    // the geometry update of a moving body, between the scheduled remeshes that look at the flow.
    bool remesh(bool rebuild = false, bool flow = true);
    // How the children of a refined leaf are filled (CellMesh::fill): from the parent's quadratic when the engine reconstructs.
    CellMesh::ChildFill child_fill() const;
    // The same switch for the flags of a distributed remesh (CellParallel::remesh sets it).
    void set_flow(bool flow) { flow_ = flow; }
    // The body of the factory moved: the band is made again from it at the next remesh.
    void body_changed() {
        band_.clear();
        band_w_ = band_h_ = 0;
        band_ready_ = false;
        band_geo_.reset();
        leaf_band_.clear();
    }

    // Before every step of a run with a moving body: where its wall could come to the regular blocks of the mesh in that step (the body travelled over
    // leaves that did not change), the blocks and the faces are made again over the same leaves, and the engine with them. The leaves, their
    // states and the results stay the same. Returns whether it did (the version of the mesh has changed then).
    bool follow_body();

    // Initial adaptation: `initial(mesh)` fills mesh.U at the leaf centres (each leaf at its own level); repeat
    // indicator + adapt until nothing changes (at most max_level + 1 passes), then fill once more. Returns the passes made.
    int init_adapt(const std::function<void(CellMesh&)>& initial);

    // The refinement indicator (its values of the last remesh).
    const CellIndicator& indicator() const { return ind_; }

    // True if the leaf lies in the finest-level band of the body.
    bool in_body_band(int leaf);
    // What the remeshes have kept of it: 1 in the band, 0 outside, -1 not asked for.
    int kept_band(int leaf) const { return leaf_band_.empty() || leaf_band_[static_cast<size_t>(leaf)] == kNotAsked ? -1 : leaf_band_[static_cast<size_t>(leaf)] == kInBand; }

    // The decisions of remesh() (before the ripple and the merge test of CellMesh::adapt) for the leaves `which` of `m`, from
    // the state U of `m`: refine[k] / coarsen[k] for leaf which[k]. `m` may be a partial mesh (see CellIndicator::evaluate).
    void flags(const CellMesh& m, const Field& U, const std::vector<int>& which, std::vector<char>& refine,
               std::vector<char>& coarsen);

    std::vector<double> last_xi;
    // Bytes of the body band (finest uniform mesh) and of last_xi.
    double band_bytes() const;
    double xi_bytes() const;
    // Accumulated wall time [s] of the three parts of remesh(): indicator + flags, CellMesh::adapt, CellFluxEngine::build.
    double t_indicator = 0.0, t_adapt = 0.0, t_build = 0.0;
    // Leaves flagged for refinement and the leaves removed by joins, accumulated over the remeshes (churn of the mesh).
    long long n_refined = 0, n_joined = 0;

private:
    void build_band();
    void follow_leaves();
    bool in_body_band(int level, int i, int j, int k);
    // refine / coarsen of one leaf from its indicator values and the body band. `known`: whether the leaf is in the band (InBand), written when it is asked for (null: not kept)
    void decide(int max_level, int level, int i, int j, int k, double xi, double xi_parent, char& refine, char& coarsen, char* known = nullptr);

    CellMesh& mesh_;
    CellFluxEngine& engine_;
    EOS eos_;
    CellIndicator ind_;
    std::function<ImmersedBoundary(const Mesh&)> body_;
    int margin_ = 2;
    std::array<double, 6> box_ = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool has_box_ = false;
    std::array<bool, 6> wall_sides_ = {};
    int wall_cells_ = 0;
    // the body's outermost cells + margin on the uniform mesh of the finest level (2-D): the box [band_i0_, band_i0_ + band_w_) x [band_j0_, band_j0_ + band_h_) of it (the
    // whole level for a body that is not moving; a moving body is made from its bounding box, with no array over the level)
    std::vector<char> band_;
    int band_i0_ = 0, band_j0_ = 0, band_w_ = 0, band_h_ = 0;
    bool flow_ = true;
    bool band_ready_ = false;   // the 2-D band has been made for the present pose
    std::shared_ptr<ImmersedBoundary> band_geo_;   // 3-D: the body built once on the base mesh (its geometry)
    // Per leaf of the mesh of version leaf_band_version_: is it in the band? It depends on the leaf and the body alone, so a leaf kept by a remesh keeps it.
    enum InBand : char { kNotAsked = 0, kOutOfBand, kInBand };
    std::vector<char> leaf_band_;
    long long leaf_band_version_ = -1;
};

}   // namespace fv
