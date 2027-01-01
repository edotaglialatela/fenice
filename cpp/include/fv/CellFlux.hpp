// Residual of a CellMesh: one flux per face (convective and viscous), gathered by the cells.
//
// The stencil of every face is fixed when the mesh changes (build), so the residual reads index arrays only.
// A stencil is (c0, c1, c2, c3) along the face normal: c1 / c2 are the leaves left / right of the face, c0 / c3
// the cells beyond them.  A cell beyond that is coarser is read by injection (its value), a cell beyond that is
// finer by the mean of the leaves under it (a "virtual cell", built as ((a+b)+(c+d))*0.25 in 2-D and
// (((a+b)+(c+d)) + ((e+f)+(g+h)))*0.125 in 3-D, recursively), the edge of the domain by replication of c1 / c2 and a periodic
// wrap by the cell on the other side.  At a coarse-fine face the fine side is reconstructed against the coarse value
// averaged over the fine cell that would sit there (interpolate_jumps: the coarse leaf's quadratic, else its limited slopes) and the
// coarse side is reconstructed against the fine leaves (coarse_side_second_order), so a uniform flow is preserved exactly across level jumps.
// On a 3-D mesh (CellMesh::make_3d) the residual runs on six sides (a side towards finer leaves has four faces) with the convective
// and viscous terms (the expressions of NavierStokes::viscous_residual_3d, scalar), the body force, the sources, mass-flow inlets,
// non-reflecting outlets and the immersed body (a leaf is solid by ImmersedBoundary::solid_at of its centre; the ghost values of its solid leaves from a
// sparse table of the finest level).
// The viscous terms use the same neighbour codes: the cell-centre gradients (central differences of the four
// neighbouring values, virtual cells across a jump, the diffusive ghost at a physical edge) feed the cross
// derivatives, the normal derivative of a face is the two-point difference over the distance of its two cell centres (at a
// coarse-fine face the coarse side is the fine leaf's interpolated virtual cell, one fine width away on the normal through the fine centre).
// With leaves of one level only the residual has the bits of the sweeps over a uniform mesh (Schemes.hpp, Physics.hpp).
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "fv/Boundaries.hpp"
#include "fv/CaseFile.hpp"
#include "fv/CellMesh.hpp"
#include "fv/CutWall.hpp"
#include "fv/Physics.hpp"
#include "fv/Schemes.hpp"
#include "fv/Sst.hpp"

namespace fv {

namespace detail {
struct LeafDynamicLES;
}

// Optional physics of the residual (all pointers / functions must outlive the engine).
struct CellPhysics {
    const NavierStokes* ns = nullptr;          // viscous terms (needs the cell sizes of the leaves)
    const SstModel* sst = nullptr;             // k-omega SST (with ns): rho k and rho omega in CellMesh::T
    const ConstantBodyForce* body = nullptr;   // body force
    const RhsSourceTerms* rhs_sources = nullptr;   // ordered contributions, applied after convective and viscous residuals
    const Params* source = nullptr;            // source_* expressions (null: none)
    bool source_unsteady = false;              // the expressions use t: evaluated at CellFluxEngine::stage_time
    const Mesh* source_mesh = nullptr;         // base mesh the expression variables (Lx, nx, ...) come from
    // Immersed body: the body on a uniform mesh; the solid leaves of each level are cut from it (empty: no body)
    std::function<ImmersedBoundary(const Mesh&)> ibm_factory;
    // The ghost values of its solid cells live on the finest level (ImmersedBoundary::enable_ghost_cells), slip or no-slip; they need the cells around
    // the body at the finest level (a body band at least ImmersedBoundary::ghost_reach wide). Until then (ghost_ready false) the
    // solid leaves are only kept at rest at the reference state, with no wall condition: a run requires the wall.
    bool ibm_slip = false;
    // A moving body: its velocity at a point (x, y, z) of the solid, for the deep solid leaves (empty: they rest; z is 0 in 2-D and w is then 0).
    // Constant between body_changed calls.
    std::function<void(double, double, double, double&, double&, double&)> ibm_velocity;
    // A body has the cut-cell wall at the finest level (CutWall2 on a window of it round the body) with these options. The finest level's
    // solid leaves are the cells with no fluid, and the ghost table (the values the stencils read inside the body) is built from them with
    // the curved-wall rule.
    CutWall2::Options cut_options;
    // a moving cut-cell wall (2-D, with ibm_velocity): the body is a circle (its rotation moves the wall along itself)
    bool cut_round = false;
    // the 3-D wall (an octree): its options (the domain's cell counts are the finest level's, set by the engine) and a sphere's centre z
    CutWall3::Options cut_options3;
    double cut_cz = 0.0;
};

// Viscous cell kernels of the engine.  The range functions run four cells at a time with AVX2 where the CPU has it
// and are bit-identical to the one-element functions (FENICE_NO_SIMD=1 or a non-x86 build runs the scalar code only).
// Sizes come from tables per level: dx_of_level[l] == CellMesh::dx(l), dy_of_level[l] == CellMesh::dy(l).
//
// Viscous cell quantities per leaf: u, v, T = p / rho and the gradients du/dx, du/dy, dv/dx, dv/dy.
struct ViscousCellArrays {
    double *u, *v, *T, *dudx, *dudy, *dvdx, *dvdy;
};
// Viscous cell quantities of leaf c from its conservative state Ui, the conservative states n0..n3 across its left, right, bottom
// and top sides and its size dx x dy, written to entry c of `out`.
void viscous_cell_quantities(const EOS& eos, const State& Ui, const State& n0, const State& n1, const State& n2, const State& n3,
                             double dx, double dy, const ViscousCellArrays& out, int c);
// The same for the leaves c0 .. c0+n-1, whose four neighbours (nbr[4c .. 4c+3]: left, right, bottom, top) are all leaves of U.
void viscous_cell_quantities_run(const EOS& eos, const State* U, const int* nbr, const int* level, const double* dx_of_level,
                                 const double* dy_of_level, int c0, int n, const ViscousCellArrays& out);
// Viscous time-step speed of a leaf (max |u_d| + c + 2 L D sum 1/h^2, D = max(4/3 nu, kappa / (rho c_v)), L = min(dx, dy)).
double viscous_cell_speed(const EOS& eos, double mu, double k_cond, const State& U, double dx, double dy);
// The same in 3-D (the time-step length and the sum of 1/h^2 of the leaf's own sizes).
double viscous_cell_speed_3d(const EOS& eos, double mu, double k_cond, const State& U, double dx, double dy, double dz);
// Maximum of viscous_cell_speed over the leaves cb .. ce-1 (0 for none; NaN speeds are ignored, like std::max(s_max, s)). mu_t: null, or per leaf from cb
// on an eddy viscosity, which adds itself to mu and k_turb times itself to k_cond.
double viscous_speed_range(const EOS& eos, double mu, double k_cond, const State* U, const int* level, const double* dx_of_level,
                           const double* dy_of_level, int cb, int ce, const double* mu_t = nullptr, double k_turb = 0.0);

// 3-D immersed body: true if a cell of the finest level of `m` inside the cell (level, i, j, k) has its centre within `reach` of the
// body's surface (the distance to ImmersedBoundary::closest_wall_point3). A parent is near iff one of its children is, so the rule is
// consistent across levels; the recursion is pruned with the distance's Lipschitz bound (only cells near the surface are visited).
// The body band of the remesh (CellAdaptor) and the readiness of the ghost table use it with the same reach.
bool near_body_surface(const ImmersedBoundary& body, const CellMesh& m, int level, int i, int j, int k, double reach);

// Stencils, boundary closure and face fluxes of a CellMesh; see the file header.
class CellFluxEngine {
public:
    // `muscl` = nullptr: first-order Godunov.  `bc` supplies the boundary types, their parameters and the ghost
    // states.  The referenced objects must outlive the engine.
    CellFluxEngine(const EOS& eos, const RiemannSolver& riemann, const MusclReconstruction* muscl,
                   const BoundaryManager& bc)
        : eos_(eos), riemann_(riemann), muscl_(muscl), bc_(bc) {}

    // Viscous terms, forces, sources and the immersed body; call before build().
    void set_physics(const CellPhysics& p) { phys_ = p; }

    // Stencils, virtual cells, solid masks and steady sources of `mesh`; call again after every CellMesh::adapt.
    // Throws if the periodic flags of the mesh and the boundary types disagree. Right after an adapt of the mesh this engine was
    // last built for, only the tables of the leaves and faces the adapt touched (CellMesh::topo_dirty) are computed, the rest is
    // copied with the indices renumbered; the tables are the same as those of a full build (FENICE_FULL_REBUILD=1 forces one).
    //
    // A rank's partial mesh (CellMesh::build_from, `whole` = the whole mesh): the tables are computed for the leaves and faces it
    // has; a code that leads to a leaf it does not have is kOutside, a virtual cell with a leaf missing is dropped, and the facts about
    // the whole mesh (the ghost table) are taken from `whole`. The lists of a partition are not made (set_partition does).
    void build(const CellMesh& mesh, const CellMesh* whole = nullptr);
    // The ghost table of a partial mesh when the whole mesh is not at hand (CellParallel with fetched shares): the cells the table
    // reads, and whether all of them are finest-level leaves of the whole mesh (set before build: 1 yes, 0 no, -1 look in `whole`).
    bool ghost_enabled() const { return has_body(); }
    std::vector<int> ghost_referenced_cells(const CellMesh& mesh);
    // A moving body's geometry (made once per pose, on a two-by-two mesh): the centre test of the leaf classification and the ghost table.
    const ImmersedBoundary& moving_geometry(const CellMesh& mesh);
    void set_ghost_whole_ready(int v) { ghost_whole_ready_ = v; }
    // 3-D: some leaf of `mesh` coarser than the finest level lies near the surface (the readiness rule of the wall): a rank tests its
    // own leaves and the ranks reduce the answer.
    bool ghost_band_violated(const CellMesh& mesh);
    // True if the ghost of the side s (Face) reads an average over the side: the density at a mass-flow inlet, the velocity at a
    // non-reflecting outlet.
    bool averaged_side(int s) const {
        const BCType t = bc_.type(static_cast<Face>(s));
        return t == BCType::MassflowInlet || (t == BCType::NonReflecting && bc_.nrbc_averages());
    }
    // True if every table of the build (virtual cells, neighbour codes, stencils, per-level lists, solid mask, steady sources,
    // faces of the side averages) equals that of `other`, bit for bit (tests: an incremental build against a full one).
    // With `edge_mesh` (this engine's partial mesh) the special_ flag of a leaf with an unknown side may differ.
    bool same_tables(const CellFluxEngine& other, const CellMesh* edge_mesh = nullptr) const;
    bool same_special(const CellFluxEngine& other, const CellMesh* edge_mesh) const;
    // True with WENO5-Z: the faces whose six cells are fluid leaves of their level read one more cell on each side.
    bool six_cell_stencil() const { return muscl_ && muscl_->scheme() == Reconstruction::Weno5; }
    // Per leaf and side the code of its neighbour: a leaf, or -1 beyond a side of the domain (refined meshes: also virtual cells).
    const std::vector<int>& neighbour_codes() const { return nbr_; }
    // The same with the coarser neighbour itself in the place of the interpolated cell (what the quadratic of a coarse leaf reads).
    const std::vector<int>& raw_codes() const { return nbr_raw_; }
    // Whether the flow beyond a side of the domain is taken as the mirror image of the flow inside, where a level jump or the children of a new
    // leaf read cells there: a slip wall, without a body force across it (the pressure is not even then).
    bool mirror_side(int side) const;
    // The means of finer leaves that codes from the number of leaves on stand for: the tree of each, and the nodes of the trees (the code of
    // node k is -1 - k), a node's children before it.
    const std::vector<int>& mean_roots() const { return vroot_; }
    const std::vector<std::array<int, 8>>& mean_nodes() const { return vnode_; }
    // The boundary faces of a side with an average in the order of its sum, and the weight of each.
    const std::vector<int>& averaged_faces(int s) const { return avg_face_[s]; }
    const std::vector<double>& averaged_weights(int s) const { return avg_weight_[s]; }
    // The steady source terms per leaf (empty: none).
    const Field& source() const { return src_; }
    // The faces of level l this rank computes.
    const std::vector<int>& level_faces(int l) const { return lface_[static_cast<size_t>(l)]; }
    // True with a reconstruction (MUSCL or WENO): the level jumps are quadratic and CellAdvance extrapolates the coarse state in time there.
    bool reconstructs() const { return muscl_ != nullptr; }
    // WENO5-Z: true if face f takes the six-cell stencil (false for every face with another scheme), and its two outer cells.
    bool wide_face(int f) const { return !wide_.empty() && wide_[static_cast<size_t>(f)] != 0; }
    std::array<int, 2> far_cells_of(int f) const { return far_.empty() ? std::array<int, 2>{-1, -1} : far_[static_cast<size_t>(f)]; }
    // Convective flux of face f (per unit length) as of the last residual / level pass.
    const State& face_flux(int f) const { return F_[static_cast<size_t>(f)]; }
    // Viscous flux of face f (times its length or area) of the last residual or level pass; only with viscous terms.
    const State& viscous_face_flux(int f) const { return Fv_[static_cast<size_t>(f)]; }

    // R = dU/dt for the state U (one entry per leaf); returns the largest wave speed (convective, or the viscous
    // bound of the explicit time step when larger).
    double residual(const CellMesh& mesh, const Field& U, Field& R);

    // The same largest wave speed as residual() gives, without the residual: the level by level flux pass of the time loop,
    // so only the faces and leaves of the current partition (all of them without one) are visited.  Under a partition
    // this is the rank's value; the caller takes the maximum over the ranks.
    double wave_speed(const CellMesh& mesh, const Field& U);

    // Gives back what the residual and the wall's fits write and read within one pass (a run whose steps are taken on the graphics card needs
    // it at the start only); the next pass makes it again.
    void release_work();

    // --- per-level pieces for the subcycled advance (CellAdvance) ---
    // Fluxes of the faces of level l (all of them: interior, coarse-fine whose fine side is level l, boundary), read
    // from U, the state of every leaf (the other levels as they are); returns their largest wave speed.
    // With `R` the leaves in tiles (CellTiles.cpp) are left out of the face list: the sweeps over a uniform mesh write their convective and
    // viscous residual into R (sized to the leaves of the level this rank advances), and gather_level has to be given the same R. The same bits.
    double compute_level_fluxes(const CellMesh& mesh, const Field& U, int l, Field* R = nullptr);
    // False: every leaf on the face list (tests).
    bool use_tiles = true;
    // A mesh with one level: the forced values of the solid leaves go into the state a flux pass is given, for the time of the pass, instead of a
    // forced copy of every leaf's state (kept for the passes of the other levels; its fluid leaves are rounded through the primitive variables).
    bool forced_in_place = false;
    // The residual of a level has an entry for every leaf of the mesh, not for the owned leaves of the level alone (a rank's share with one level:
    // CellAdvance then works on the state of the share where it is). The entries of the other leaves are not set.
    bool residual_by_leaf = false;
    // The leaves of level l in tiles (0 for a scheme without them: first order, the fourth-order flux, a repeated stage).
    int tiled_leaves(const CellMesh& mesh, int l);
    // The tiles of level l that hold irregular leaves too, left to the face list (tests).
    int partial_tiles(const CellMesh& mesh, int l);
    // Those that read ghost layers beyond a side of the domain.
    int side_tiles(const CellMesh& mesh, int l);
    // R of the leaves of level l (Rl[k] is leaf level_begin[l] + k).  A face of level l + 1 on a side of such a leaf
    // is a coarse-fine face seen from its coarse side: with `replace` it contributes the time-averaged flux of the
    // register, without it the flux of the last compute_level_fluxes (test hook: breaks conservation).
    void gather_level(const CellMesh& mesh, int l, bool replace, Field& Rl);
    // Zero the registers of the faces of level l.
    void clear_registers(const CellMesh& mesh, int l);
    // reg += w * F for the coarse-fine faces of level l (call after compute_level_fluxes of that level).
    void accumulate_registers(const CellMesh& mesh, int l, double w);
    // positivity_fallback: copy the registers of the faces of level l aside / back, so a repeated stage replaces its contribution
    // instead of adding it twice.
    void save_registers(int l, Field& conv, Field& visc) const;
    void restore_registers(int l, const Field& conv, const Field& visc);
    // positivity_fallback: while `fallback_on`, every face next to a leaf with a nonzero entry of `fallback_flags` (one entry per
    // leaf of the mesh, the halo leaves included) takes the two leaf values as its states (the first-order flux); the caller
    // (CellAdvance) sets and clears them around a repeated stage. Off: the face kernels are not touched.
    bool fallback_on = false;
    std::vector<char> fallback_flags;
    // Fourth-order quadrature (WENO5-Z, set before build): reconstruct conserved averages with six cells
    // or an upwind quadratic at level jumps. Correct the point states and flux where the transverse
    // stencil is complete and admissible. At level 0 the bits of fourth_order_residual_2d / _3d.
    bool fourth_flux = false;

    // --- the SST model (CellPhysics::sst; CellSst.cpp) ---
    bool sst_on() const { return phys_.sst != nullptr; }
    // The stages of level l, by CellAdvance: a step starts (its first stage keeps rho k and rho omega of the leaves this rank owns), ...
    void sst_begin(const CellMesh& mesh, int l);
    // ... after a stage of the flow, T = a T_start + b (T + dt R), R the residual of its last pass with the destruction point-implicit, ...
    void sst_update(CellMesh& mesh, int l, double a, double b, double dt);
    // A body has moved during the coarse step that ends: the distances to it of the coarser leaves at the next use (cut_move renews the finest level's).
    void sst_follow_body() { sst_coarse_ = true; }
    // Its two parts, for a stage with the cut-cell wall: T + dt (residual) of level l, and a T_start + b T.
    void sst_euler(CellMesh& mesh, int l, double dt);
    void sst_combine(CellMesh& mesh, int l, double a, double b);
    // ... and, U being the new state of the flow, its halo included: k and omega limited, omega set beside the no-slip sides.
    void sst_limit(CellMesh& mesh, const Field& U, int l);
    // True if the distances to the walls and the lists of the leaves and faces beside them equal those of `other`, bit for bit (tests: kept through
    // remeshes against made at once; both after sst_limit).
    bool same_wall_distances(const CellFluxEngine& other) const;
    // The model at leaf c as of the last pass.
    SstModel::Point sst_point(int c) const {
        const std::array<double, 4>&e = sst_eddy_[static_cast<size_t>(c)], &r = sst_rate_[static_cast<size_t>(c)];
        return {e[0], e[1], e[2], r[0], r[1], r[2], r[3], e[3]};
    }
    // The residual of rho k and rho omega (slots 0 and 1, one entry per leaf; slot 2: the density's) without their sources, as of the last pass and gather.
    const std::vector<std::array<double, 3>>& sst_residual() const { return sst_R_; }
    // The distances to the walls and the tables beside them, made for the leaves of the mesh where they are not yet.
    void sst_prepare(const CellMesh& mesh) { sst_setup(mesh); }
    // What the graphics card needs of the model besides the wall (DeviceFlow), after sst_prepare: the distances to the walls per leaf; the leaves
    // near a body whose omega the wall law sets, with the cut cell (index in the geometry's list) and the distance it is made with; the faces of the
    // wall's band by the wall's index of them (3-D: 6 cell + side), with their wetted fraction and the distance across them; the leaves at the sides.
    struct SstTables {
        struct Near {
            int leaf, cut;
            double distance;
            bool road;   // below the samples of a road too: the larger omega of the two
        };
        struct BandFace {
            int index;
            double wet, h;
        };
        // A leaf below the sample of a no-slip side or a road (`from` cells from it, their distance `distance`): the `n` leaves whose mean state its wall law
        // reads at the height `height`. By leaf.
        struct Side {
            int leaf, side, from, n;
            std::array<int, 4> at;
            double height, distance;
            double open = 1.0, share = 1.0;   // the part of the side's face a body leaves open, and what the leaf's time-step speed is divided by
        };
        const std::vector<double>* distance;
        std::vector<Near> beside;
        std::vector<BandFace> faces;
        std::vector<Side> sides;
    };
    SstTables sst_tables(const CellMesh& mesh) const;
    // The wall model at the no-slip sides for the states U: one sample per leaf beside them that this rank owns.
    std::vector<std::pair<int, CutWall3::WallSample>> sst_wall_samples(const CellMesh& mesh, const Field& U);

    // --- immersed body (no-ops without one) ---
    // Take the body forcing of the whole state U (solid leaves stopped, ghost leaves filled from the fluid); the level pieces read
    // the forced copy, so call it before the first level pass and again for a level whose state was just updated.
    void force_state(const CellMesh& mesh, const Field& U);
    void force_level(const CellMesh& mesh, const Field& U, int l);
    // Once per complete step: the ghost leaves from the fluid and the deeper solid leaves reset to the reference state, in place.
    void solid_reset(const CellMesh& mesh, Field& U) const;
    // True with an immersed body.
    bool has_body() const { return static_cast<bool>(phys_.ibm_factory); }
    void stop_solid(const CellMesh& m, int c, State& W) const;
    // Solid flag of every leaf (valid after build; empty without a body).
    const std::vector<char>& solid() const { return solid_; }
    // Ghost table active on this mesh (every ghost cell and the cells it reads are finest-level leaves).
    bool ghost_ready() const { return ghost_ready_; }
    // Partial mesh: the ghost leaf has an image leaf that is not in the mesh (its fill would read a missing cell).
    bool ghost_incomplete(int leaf) const { return !ghost_incomplete_.empty() && ghost_incomplete_[static_cast<size_t>(leaf)] != 0; }
    // (ghost leaf, leaf it reads) pairs: the reads of the ghost fill, for the MPI halo.
    const std::vector<std::pair<int, int>>& ghost_reads() const { return ghost_reads_leaf_; }

    // --- the cut-cell wall (every body) ---
    // Ready when every cell the wall's operations read is a finest-level leaf (and none of the band's faces is coarse-fine). Then the
    // finest level's flux pass (and residual()) takes the faces of the band cells from the wall's fits, the band leaves' residuals from the
    // wall (gather_level and residual() use them, and make a sliver's residual its control volume's), and the small cells' time-step speed.
    bool cut_wall() const { return has_body(); }
    // The cost weight of the leaf (level, i, j, k) in the partition of the ranks (CellParallel): a finest-level leaf of the wall's band
    // (its centre within half a cell diagonal of the body's surface, or on the fluid side within two finest cells of it) costs
    // kCutBandWeight2 / kCutBandWeight3 ordinary leaves, every other leaf 1. Geometry only (the body at its current pose, else at the
    // pose of the factory), so every rank gives the same number for a leaf, with or without the wall built.
    int partition_weight(const CellMesh& mesh, int level, int i, int j, int k);
    bool cut_ready() const { return cut_ready_; }
    // The cut cells as cells of the finest level (j NX + i): the body band of the remesh starts from them and the solid leaves.
    std::vector<int> cut_fine_cells(const CellMesh& mesh);
    // After every stage of the finest level (TimeScheme::post_stage on the leaves it advances, Ul[k] = leaf b + k): the small cells'
    // states redistributed, a sliver's its master's.
    // `scalars`: rho k and rho omega (one entry per leaf) redistributed with the mass.
    // Only the change since the stage began is redistributed (CutWall2::post_stage): the finest level's last pass kept the states it was made of; without a
    // pass since the last call (a state put there from outside) the whole states are. cut_keep_turbulence keeps `T` (rho k, rho omega) before sst_euler changes it.
    void cut_post_stage(const CellMesh& mesh, Field& Ul, int b, Field* scalars = nullptr);
    void cut_keep_turbulence(const Field& T);
    bool cut_start_kept() const { return cut_start_kept_; }
    // The point-implicit treatment of the viscous cut wall's small cells (TimeScheme::scale_residual): the finest level's stage residual Rl
    // (leaves b ..) of the small cells this rank owns divided by 1 - dt d / rho; d from CutWall2 / CutWall3::implicit_setup, which runs once
    // per wall (cut_implicit: at its creation, and at each pose of a moving body).
    void cut_scale_residual(const CellMesh& mesh, Field& Rl, double dt, int b) const;
    void cut_implicit();
    // A fresh start: every sliver's control volume one state (the volume average), in U (one entry per leaf).
    void cut_link_states(const CellMesh& mesh, Field& U);
    // The wall's force (x, y) and moment on the body from the last finest-level pass.
    const std::array<double, 3>& cut_loads() const { return cut_loads_; }
    // The octree's wall: force (x, y, z) and moment (x, y, z) about the sphere's centre, from the last finest-level pass.
    const std::array<double, 6>& cut_loads6() const { return cut_loads6_; }
    // A moving wall, while cut_record is on: the loads of the first stage of the finest substep (2-D: force x, y and moment; the octree: the six of
    // cut_loads6), what the law of a body driven by the flow is advanced with over that substep.
    const std::array<double, 6>& cut_substep_loads() const { return cut_sub_loads_; }
    // The fluid fraction of a leaf: 0 for a solid leaf, the cut cell's fraction, 1 otherwise (the monitor's inventory).
    double fluid_fraction(const CellMesh& mesh, int leaf) const;
    // A moving body with the cut-cell wall (CellPhysics::ibm_velocity; a sphere on the octree): the wall follows the body after every substep of the finest level
    // (CellAdvance::finest_moved). Its geometry is the body's at the pose of the factory (moving_geometry) on a window of the finest level that
    // covers the pose and kCutMoveSlack cells more; a finest leaf of the window is solid when it has no fluid, the ghost table (the values the
    // fits read inside the body) is built from those leaves with the plain rule.
    bool cut_moving() const { return cut_wall() && static_cast<bool>(phys_.ibm_velocity); }
    // While on, every finest-level pass keeps the wall's power and transpiration (CellAdvance turns it on for the stages of a finest substep).
    void cut_record(bool on);
    // After a finest substep of length dt (stage weights `weights`, U one entry per leaf): the wall rebuilt at the body's present pose (the host
    // has moved the factory's body), the states of the leaves remapped conservatively (the substep's transpiration given back, its swept volume
    // exchanged across the faces whose aperture changed, the slivers linked, the small cells redistributed), then the solid leaves, the ghost
    // table and the wall's leaves of the new pose. Throws if the body travelled more than half a finest cell, or if the cells the new wall reads
    // are not all finest leaves (the band did not follow the body). `turbulence`: rho k and rho omega of the leaves (the SST model), carried with the
    // mass: a uniform k or omega stays uniform; CellAdvance limits them and sets omega beside the wall's new place.
    void cut_move(const CellMesh& mesh, Field& U, double dt, const std::vector<double>& weights, Field* turbulence = nullptr);
    // The work of the moving wall's pressure and shear on the fluid since the start (the stage powers weighted over every substep).
    double cut_work() const { return cut_work_; }
    // The remesh trigger of a moving cut-cell wall: true if every finest cell the wall and its ghost table read, dilated by one finest cell (the
    // travel of a coarse step), is a finest leaf of `mesh` (a function of the leaves and the pose alone).
    bool cut_band_holds(const CellMesh& mesh);
    // The sides of the domain (bit 2 axis + upper) whose faces the uniform sweeps give the fluxes of the face list, from the ghost layers beyond
    // (BlockRule::sides): every reconstructed one with boundary_order = 2, the first-order faces without a reconstruction; not a non-reflecting one.
    static int swept_sides(const BoundaryManager& bc, const MusclReconstruction* muscl);
    // The non-reflecting sides of a run with the low-Mach correction, as bits: the faces of the leaves beside them take the flux without it.
    // The correction leaves the velocity jumps between these leaves and the next ones undamped, and the transverse terms of the outlet then
    // feed waves of some cells along the side.
    static int plain_sides(const BoundaryManager& bc, const RiemannSolver& riemann);
    // The sides the leaves of a tile keep clear of (BlockRule::apart): the plain ones and, with the SST model, every side that is not
    // periodic (its wall law, the values of its inlets and the gradients beside it are the face list's).
    static int apart_sides(const BoundaryManager& bc, const RiemannSolver& riemann, bool sst);
    // The marks of a run with a body (BlockRule::marks): the leaves whose faces the wall computes and, with WENO5-Z, the solid leaves; round a
    // moving wall kCutMoveSlack finest cells more. A mesh with regular blocks and a body needs them.
    void mark_wall(const CellMesh& mesh, std::vector<BlockMark>& marks);
    // True if the regular blocks of the mesh stay clear of a moving wall for the coming step (at most one finest cell of travel). They are found
    // when the leaves change, and a body can travel far over leaves that do not: CellAdaptor::follow_body.
    bool wall_clears_blocks(const CellMesh& mesh) const;
    // The 2-D wall and the finest level's ghost table as they are (null: none); tests.
    const CutWall2* cut_wall2() const { return cut_wall_.get(); }
    const CutWall3* cut_wall3() const { return cut_wall3_.get(); }
    // What the graphics card keeps of the body (DeviceFlow.cpp): the wall, the leaf of each cell of its window (-1: none), per leaf 1 for a solid one
    // plus 2 for one inside the body (without fluxes), the entries of the ghost table as leaves (ImmersedBoundary::ghost_slots), the state of the
    // deeper solid leaves after a step.
    std::shared_ptr<const CutWall3> shared_wall3() const { return cut_wall3_; }
    std::shared_ptr<const CutWall2> shared_wall2() const { return cut_wall_; }
    const std::vector<int>& wall_leaves() const { return cut_leaf_; }
    std::vector<unsigned char> body_marks() const;
    const std::vector<int>& ghost_leaves() const;
    State deep_solid_state() const { return eos_.prim_to_cons({ibm_rho_ref_, 0.0, 0.0, ibm_p_ref_, 0.0}); }
    // The no-slip wall of an octree sampled on the leaves' states U: one (leaf, sample) per cut leaf this rank owns, in the cut cells' order.
    // Collective on several ranks. It overwrites the wall's working states, which every residual fills again.
    std::vector<std::pair<int, CutWall3::WallSample>> wall_samples(const Field& U);
    // Whether the body is a triangulated surface.
    bool surface_body() const { return phys_.cut_options3.surface; }
    const ImmersedBoundary* ghost_table() const { return ghost_ib_.get(); }
    // Several ranks (set by CellParallel): every rank's records gathered on every rank, in rank order. The wall's passes are then
    // collective: every rank runs them at the same points (the finest level's flux pass runs on every rank, holding leaves of it or not).
    std::function<void(const std::vector<double>& mine, std::vector<double>& all)> cut_allgather;
    // this rank and the rank count of cut_allgather (a moving wall's ranks share the swept apertures of a move)
    int cut_rank = 0, cut_ranks = 1;
    // The wall's share of this rank set again from this engine's lists (a copy of the engine shares the wall object: after a copy set
    // its own partition, the wall must take this engine's share and gather back).
    void cut_refresh_share(const CellMesh& m);
    // Several ranks: the sparse exchange of CellComm (send[r] to rank r, recv[r] pre-sized). With it the wall's zone states come only from
    // the ranks that hold what this rank's share reads (CutWall2 / CutWall3::needed_slots), not from every rank.
    std::function<void(const std::vector<std::vector<double>>& send, std::vector<std::vector<double>>& recv)> cut_exchange;

    // --- distributed runs (see CellParallel) ---
    // What this rank does: without a partition the engine computes every face and advances every leaf.
    struct Partition {
        std::vector<char> face_active;   // faces whose flux this rank computes (one entry per face)
        std::vector<char> leaf_owned;    // leaves this rank advances: a contiguous range of every level (one entry per leaf)
        std::vector<char> leaf_held;     // leaves whose state is valid on this rank: owned and halo
    };
    // Restrict the level pieces to a partition (call after build).
    void set_partition(const CellMesh& mesh, const Partition& p);
    // Mark in `mask` (one entry per leaf) every leaf whose state is read when the flux of `face`, with the viscous cell
    // quantities of its two cells, is computed.
    void face_dependencies(const CellMesh& mesh, int face, std::vector<char>& mask) const;
    // Append the leaves to out. A partition can mark the faces already visited in a zeroed mask so that
    // overlapping transverse stencils add each face's reads once. All faces of a stencil have the same level.
    void face_dependencies(const CellMesh& mesh, int face, std::vector<int>& out, std::vector<char>* visited = nullptr) const;
    // Append the leaves the sources of the SST model read for leaf c (none without the model): those round it.
    void source_dependencies(const CellMesh& m, int c, std::vector<int>& out) const;
    // The leaves along the sides with an average (averaged_side; it is summed in position order on every rank).
    void average_dependencies(const CellMesh& mesh, std::vector<char>& mask) const;
    // Mark in `mask` (one entry per face) the boundary faces of the sides with an average.
    void average_faces(std::vector<char>& mask) const;
    // A rank's share of the mesh (CellParallel::localize): the engine was built for the whole mesh and has a partition set; `m` is
    // that mesh after CellMesh::keep_partial, leaf_map / face_map its maps. Re-indexes every table to the kept leaves and faces
    // (the numbers are the same as a build would give for them, only renumbered), keeps the virtual cells whose leaves are all
    // kept (a code that points at anything else is kOutside), and frees the rest. Throws if a face this rank computes or a
    // mass-flow face is not kept, or if a row its faces read is not; with FENICE_CHECK_HALO=1 it also walks the dependencies of
    // every face this rank computes (face_dependencies) and throws if one of them is not a kept leaf.
    void localize(const CellMesh& m, const std::vector<int>& leaf_map, const std::vector<int>& face_map);
    // Owned range [begin, end) of level l (the whole level without a partition).
    int owned_begin(int l) const { return lown_b_[static_cast<size_t>(l)]; }
    int owned_end(int l) const { return lown_e_[static_cast<size_t>(l)]; }
    // The time-averaged registers (convective per unit length, viscous times length) of a coarse-fine face.
    void get_register(int face, State& conv, State& visc) const {
        conv = reg_[static_cast<size_t>(reg_slot_[static_cast<size_t>(face)])];
        visc = regv_[static_cast<size_t>(reg_slot_[static_cast<size_t>(face)])];
    }
    void set_register(int face, const State& conv, const State& visc) {
        reg_[static_cast<size_t>(reg_slot_[static_cast<size_t>(face)])] = conv;
        regv_[static_cast<size_t>(reg_slot_[static_cast<size_t>(face)])] = visc;
    }
    // The same register of rho k and rho omega (times length) with the SST model.
    std::array<double, 2>& sst_register(int face) { return sst_reg_[static_cast<size_t>(reg_slot_[static_cast<size_t>(face)])]; }

    // Time the unsteady sources are evaluated at (CellAdvance sets it from the scheme's stage time).
    double stage_time = 0.0;

    // Bytes of the engine's tables and work arrays: `uniform` = what is sized by the uniform mesh of a level (the IBM masks of
    // the levels and the ghost-cell table of the finest level), `per_leaf` = the rest.
    void memory_bytes(double& per_leaf, double& uniform) const;

    // Number of virtual cells (coarse averages over finer neighbours, and the interpolated coarse values) of the stencils.
    int num_virtual() const { return static_cast<int>(vroot_.size() + interp_.size()); }

    // With a reconstruction: the cell a fine leaf sees across a side towards a coarser leaf is the coarse leaf's quadratic (jump_quadratic)
    // averaged over the fine cell that would sit there, or where that quadratic is not available or leaves the range of the cells it
    // reads, the coarse value interpolated by its limited slopes (primitive variables) to that cell's centre, instead of the injected
    // coarse value. False (set before build) restores the injection (the test control; the first-order scheme always injects).
    bool interpolate_jumps = true;
    // The coarse side of a coarse-fine face is reconstructed too (set before build; default on): the standard limited MUSCL
    // formula on the coarse leaf (WENO3-Z with WENO5-Z), its neighbour across the face being the mean of the fine leaves there,
    // moved to the centre of each fine face by the coarse leaf's limited tangential slopes, so both sides of a jump are second
    // order. Where the coarse leaf's quadratic is available, the coarse side is instead the fine-side formula on two virtual fine
    // cells of the coarse leaf (its quadratic averaged over them) and the fine leaf. False keeps the coarse leaf's cell state there
    // (first order, the test control).
    bool coarse_side_second_order = true;
    // One interpolated virtual cell: the fine leaf, the side of it facing the coarser leaf, and the coarse leaf.
    struct InterpVirtual {
        int fine = -1, coarse = -1;
        Face side = Face::Left;
        double dn = 0.0, dt = 0.0;   // offsets of the virtual centre from the coarse centre, in coarse widths, along the
        int axis = 0;                // normal axis `axis` (of `side`) and the first transverse one (transverse1(axis))
        double dt2 = 0.0;            // 3-D: the offset along the second transverse axis (transverse2(axis)); 0 in 2-D
    };
    // The interpolated virtual cells of the last build.
    const std::vector<InterpVirtual>& interpolated() const { return interp_; }
    // Primitive state of interpolated virtual cell k as of the last residual / level pass.
    const State& interpolated_state(int k) const { return Wint_[static_cast<size_t>(k)]; }

private:
    // What a pass evaluates one by one, without the inside of the body (inside_body): of the faces, the viscous cells and the W entries of a
    // level, or of those its tiles leave, the ones that a leaf outside the body needs.
    struct Outside {
        std::vector<int> faces, cells, need;
        std::vector<int> wall_faces;   // the same of LevelTiles::wall_faces
        bool found = false, all = true;   // all: no leaf of the level lies inside, the whole lists serve
    };
    // The tiles of a level (CellTiles.cpp), found at the first pass after a change of the lists.
    struct LevelTiles {
        struct Tile {
            int first, shape;   // its first leaf and its size (an index)
            long long middle;   // the cost of the tiles before it and half its own
            size_t ghosts;      // where its part of the list below begins
            bool partial;       // some of its leaves are left to the face list
            bool beyond = false;   // it reads ghost layers beyond a side of the domain
            std::array<int, 6> wall = {-1, -1, -1, -1, -1, -1};   // per side that is one of the domain: where its faces begin in wall_faces_of
        };
        std::vector<Tile> tiles;
        // the leaves beyond the sides of the tiles, a ghost layer beyond a side of the domain as the number of leaves + 6 (the leaf it mirrors)
        // + the side; of a partial tile ~leaf, the leaf inside, where there is none of its level (never read for a kept leaf)
        std::vector<int> ghosts;
        std::vector<char> in;           // per leaf from `begin` on: its residual comes from a tile
        std::vector<int> rest;          // the leaves this rank advances outside the tiles
        // viscous terms: the faces of the tiles on the sides of the domain (-1: of a leaf not kept), their fluxes made by the face list before the
        // sweeps; the same without the -1, and their leaves
        std::vector<int> wall_faces_of, wall_faces, wall_cells;
        std::vector<int> faces, need, cells;   // the faces left to the face list, the W entries and the viscous cell quantities they read
        std::vector<int> model;                // the SST model: the leaves of the level's viscous cells outside the tiles (sst_cells)
        int level = 0, begin = 0, leaves = 0;
        long long cost = 0;             // of all tiles
        bool found = false, wall_moved = false;
        Outside outside;
    };
    // The lists of a pass over level l, T: over what its tiles leave.
    struct PassLists {
        const std::vector<int>&faces, &cells, &need;
        const std::vector<int>* wall_faces;
        bool all;
    };
    std::vector<Outside> outside_;   // per level, without tiles
    PassLists pass_lists(const CellMesh& m, int l, LevelTiles* T);
    void find_outside(const CellMesh& m, int l, const PassLists& whole, Outside& out);
    void drop_outside() {   // to be found again: the leaves, the solid ones or the wall changed
        for (Outside& o : outside_) o.found = false;
        for (LevelTiles& t : tiles_) t.outside.found = false;
    }
    // Leaf c lies inside the body: it holds no fluid and is no cell of the wall's band. Its state is made again from the fluid beside the wall
    // (ghost values) or reset after the step, so it has no fluxes of its own, a zero residual and no say in the time step.
    bool inside_body(int c) const { return ghost_ready_ && cut_ready_ && solid_[static_cast<size_t>(c)] && leaf_cut_[static_cast<size_t>(c)] < 0; }
    State eval(const Field& U, int code) const;
    State cell_state(int code) const;   // conservative state of a leaf or virtual cell (of the forced state)
    // level < 0: everything; `need`: the primitive states to evaluate instead of the level's list
    void prepare(const CellMesh& m, const Field& U, int level, const std::vector<int>* need = nullptr);
    void refresh_all(int N);
    void refresh_some(int N, const std::vector<int>& idx);
    // Per side what its ghosts read of the average: the velocity of a mass-flow inlet (u_target), the motion of a non-reflecting outlet (outlet_mean_).
    void side_averages(const CellMesh& m, double* u_target);
    // True if a leaf of the face lies beside one of `sides` (plain_sides).
    bool plain_face(const CellMesh& m, const CellFace& f, int sides) const;
    // `tiles`: the tiles of the level too, their residual (with the viscous terms) into *R (null: not kept), by the same threads
    double fluxes(const CellMesh& m, const std::vector<int>& faces, const double* u_target, const LevelTiles* tiles = nullptr, Field* R = nullptr);
    void cell_quantities(const CellMesh& m, const std::vector<int>& cells);
    // Returns the time-step bound of the leaves at these faces with the eddy viscosity (use_les; 0 without a closure, see viscous_speed)
    double viscous_fluxes(const CellMesh& m, const std::vector<int>& faces);
    double viscous_speed(const CellMesh& m, int cb, int ce, const char* in = nullptr) const;
    // 3-D versions (scalar; the expressions of NavierStokes::viscous_residual_3d, so a level-0 octree gives its bits)
    void cell_quantities_3d(const CellMesh& m, const std::vector<int>& cells);
    double viscous_fluxes_3d(const CellMesh& m, const std::vector<int>& faces);
    // les_model = dmm1: the model's coefficients and similarity terms for the states U (an unrefined mesh; collective)
    void update_dynamic_model(const CellMesh& m, const Field& U);
    std::shared_ptr<detail::LeafDynamicLES> dynamic_;
    int channel_sample_leaf(int c, Face side) const { return inward_leaf(c, side, NavierStokes::kChannelSampleCell); }
    int inward_leaf(int c, Face side, int steps) const;
    double viscous_speed_3d(const CellMesh& m, int cb, int ce, const char* in = nullptr) const;
    // `T`: R holds the balance of the fluxes of its tiled leaves already (null: of none)
    void gather(const CellMesh& m, int cb, int ce, bool replace, Field& R, const LevelTiles* T = nullptr);
    void leaf_balance(const CellMesh& m, int c, bool replace, State& r) const;   // (one leaf of it)
    void update_source(const CellMesh& m, int cb, int ce);

    EOS eos_;
    const RiemannSolver& riemann_;
    const MusclReconstruction* muscl_;
    const BoundaryManager& bc_;
    CellPhysics phys_;

    int nleaf_ = 0;
    // Dimension of the mesh of the last build: sides per leaf (4 / 6) and children per node (4 / 8)
    int dim_ = 2, ns_ = 4, nch_ = 4;
    // Per face: indices into the primitive array W_ (a leaf, or nleaf_ + virtual cell); unused for boundary faces
    std::vector<std::array<int, 4>> stencil_;
    // Per leaf and side: the neighbour across it as a leaf index, nleaf_ + virtual cell, or -1 at a physical edge (ns_ per leaf)
    std::vector<int> nbr_;
    // Virtual cells: root code (>= 0 a leaf, < 0 the node -1 - code) and the nodes (children codes in key order: the first nch_)
    std::vector<int> vroot_;
    std::vector<std::array<int, 8>> vnode_;
    std::vector<InterpVirtual> interp_;   // interpolated virtual cells, numbered after the mean-type ones
    Field Wint_;                          // their primitive state
    std::vector<int> nbr_raw_;            // like nbr_ but injecting coarser neighbours (the slopes of the coarse leaves)
    std::vector<int> nbr_raw_spare_, nbr_spare_;    // the tables of the build before last: buffers of the next incremental build
    std::vector<std::array<int, 4>> stencil_spare_;
    // WENO5-Z only (empty otherwise). wide_[f]: the six cells of face f along its normal are fluid leaves of its level (or
    // replications at a physical side), so it takes the six-cell stencil (far_[f][0], stencil_[f][0..3], far_[f][1]); far_ is
    // {-1, -1} for the other faces, which keep the four-cell stencil. On a partial mesh a far cell that is not known is kOutside
    // on a face flagged wide (reading it throws, as for a stencil entry). Recomputed in full at every build (a far cell lies
    // outside the squares the incremental rule covers).
    std::vector<std::array<int, 2>> far_;
    std::vector<char> wide_;
    void far_cells(const CellMesh& m);
    // interior, the four stencil cells leaves of its level (fluid ones unless fluid = false: the halo's test, independent of the body)
    bool wide_candidate(const CellMesh& m, int f, bool fluid = true) const;
    int far_code(int f, int axis, int end) const;          // the cell behind stencil_[f][0] (end 0) / beyond stencil_[f][3] (end 1)
    // flux_quadrature = fourth only (empty otherwise): tnb_[f][2 u + s] is the face of the same axis and level next to face f along its
    // transverse axis u (0: transverse1, 1: transverse2 in 3-D) on side s (0 below, 1 above), -1 where there is none (a physical side, a
    // leaf of another level), kOutside for an incomplete share. Recomputed in full at every build.
    std::vector<std::array<int, 4>> tnb_;
    void transverse_faces(const CellMesh& m);
    // Visit each face whose states enter f's flux. The centre and first ring also need point values.
    // A missing part of the rank's share must trigger a wider fetch, never a change to the midpoint flux.
    template <class Visit> void flux_stencil(int f, const Visit& visit) const {
        visit(f, true);
        if (tnb_.empty()) return;
        const int n = 2 * (dim_ - 1);
        for (int k = 0; k < n; ++k) {
            const int g = tnb_[f][k];
            if (g == kOutside) throw std::logic_error("CellFluxEngine: missing transverse face");
            if (g < 0) continue;
            visit(g, true);
            for (int j = 0; j < n; ++j) {
                const int h = tnb_[g][j];
                if (h == kOutside) throw std::logic_error("CellFluxEngine: missing second transverse face");
                if (h >= 0 && h != f) visit(h, false);
            }
        }
    }
    // fluxes() with flux_quadrature = fourth: the states of the faces of the list and of the two faces next to each along every transverse
    // axis (states_only_ pass), the point values and their Riemann problems for the list and its next faces, the corrected fluxes of the list
    double fluxes_fourth(const CellMesh& m, const std::vector<int>& faces, const double* u_target);
    bool states_only_ = false;   // fluxes(): the face states into S4L_ / S4R_ (rec4_ = 1: conserved reconstruction), no Riemann problem
    Field S4L_, S4R_, Fp4_;
    std::vector<double> sm4_;
    std::vector<char> rec4_, good4_, pt4_, in4_;
    std::vector<int> ring_states_, ring_points_;
    // Keys of the virtual cells in their order: the block (level, i, j, k) of a mean-type one, the fine leaf (level, i, j, k) and
    // its side of an interpolated one (numbered after the mean-type ones); k = 0 in 2-D
    std::vector<std::array<int, 4>> vkey_;
    std::vector<std::array<int, 5>> ikey_;
    void make_virtual_cells(const CellMesh& m);   // vroot_, vnode_, interp_ from the keys
    std::vector<char> special_;                     // leaves with a finer or coarser side
    // the mesh (and its CellMesh::version) and the interpolation setting of the last build: the base of an incremental one
    const CellMesh* built_mesh_ = nullptr;
    long long built_version_ = -1;
    bool built_ip_ = false;
    // Code of the cell across `side` of leaf c (the leaf itself at a physical edge: replication); a coarser neighbour is
    // injected, or with `interpolate` replaced by the interpolated virtual cell; a finer one is the mean-type virtual cell
    int beyond(const CellMesh& m, int c, Face side, bool interpolate) const;
    void leaf_codes(const CellMesh& m, int c);   // nbr_raw_ and nbr_ of leaf c
    // Code of the interpolated virtual cell that the fine leaf of coarse-fine face `face` sees across it (`sides` per leaf: 4 or 6),
    // or -1 without one (no reconstruction: the coarse value is injected)
    int jump_virtual(const CellMesh& m, const CellFace& face, int sides) const {
        const bool fine_left = m.level[face.left] > m.level[face.right];
        const int code = nbr_[static_cast<size_t>(sides) * (fine_left ? face.left : face.right) + 2 * face.axis + (fine_left ? 1 : 0)];
        return code >= nleaf_ + static_cast<int>(vroot_.size()) ? code : -1;
    }
    void face_stencil(const CellMesh& m, int f);   // stencil_ of face f
    // the interpolated virtual cells first .. last - 1; u_target: the mass-flow inlet velocity of each side (boundary_order = 2)
    void eval_interp(const CellMesh& m, const double* u_target, int first, int last);
    // The quadratic level jump (with a reconstruction): the quadratic of a coarse leaf in conserved variables, in coarse widths about its
    // centre, from its own average, its neighbours along every axis (leaves of its level or means of finer leaves) and its diagonal
    // neighbours (reached through a neighbour leaf of its level); false where one of them is missing. Beyond a mirror_side the neighbour is the
    // mirror image of the leaf, and a diagonal one that of the neighbour along the side. lo / hi: the range of the cells
    // read, widened by its own width, and the same for the pressure; a value of the quadratic outside them, or without density or
    // pressure, is not used (the limited linear value stays), as the fourth-order flux does with its point values.
    struct JumpQuad {
        State u0, a1[3], a2[3], cr[3], lo, hi;   // cr: xy, xz, yz
        double plo = 0.0, phi = 0.0;
    };
    bool jump_quadratic(const CellMesh& m, int C, JumpQuad& q) const;
    // The quadratics of a pass, one per coarse leaf that the interpolated virtual cells read (eval_interp makes them, the coarse-fine faces of the
    // level read them again): the leaves in ascending order, per leaf of the mesh its place there (-1: none), and whether it has one
    // (kStale: not made in this pass, marked with FENICE_CHECK_HALO only).
    static constexpr char kStale = 2;
    std::vector<int> jump_leaf_, jump_slot_;
    std::vector<JumpQuad> jump_;
    std::vector<char> jump_ok_;
    void jump_tables();
    const JumpQuad* jump_of(const CellMesh& m, int C, JumpQuad& own) const;   // null: C has none; own: work space
    // the value of the quadratic at x (sub = 0) or its average over the cube of side `sub` centred at x
    static State quad_value(const JumpQuad& q, const double* x, double sub, int dim);
    bool quad_inside(const JumpQuad& q, const State& v) const;
    template <class Mark> void mark_diagonals(int C, const Mark& mark) const;
    void force_all(const CellMesh& m, const Field& U);   // every leaf (the full residual, whatever the partition)
    void size_work_arrays(const CellMesh& m);   // registers, viscous fluxes and cell quantities, sized for the mesh
    // need_[l] from lface_[l] (the W entries its faces' stencils read); refresh_need: every level, after the wide faces changed
    void level_need(const CellMesh& m, size_t sl, std::vector<char>& seen) { level_need(m, lface_[sl], need_[sl], seen); }
    void level_need(const CellMesh& m, const std::vector<int>& faces, std::vector<int>& need, std::vector<char>& seen);
    void refresh_need(const CellMesh& m);
    void rebuild_lists(const CellMesh& m, const Partition* part);
    void rebuild_lists_whole(const CellMesh& m);   // rebuild_lists without a partition (parallel)
    // the leaves read through a code / a tree of a mean-type virtual cell / the flux of a face: mark(leaf) for each
    template <class Mark> void mark_code(int code, const Mark& mark) const;
    template <class Mark> void mark_tree(int code, const Mark& mark) const;
    template <class Mark> void mark_face(const CellMesh& m, int f, const Mark& mark) const;
    std::vector<LevelTiles> tiles_;
    std::vector<char> tile_read_;          // work array of find_tiles
    void drop_tiles() {   // to be found again; the arrays are kept
        for (LevelTiles& t : tiles_) t.found = false;
        drop_outside();
    }
    std::vector<char> tiled_pass_;           // per level: the last flux pass had tiles
    std::vector<const State*> tiled_out_;   // and the residual it wrote (null: none)
    bool tiles_allowed() const;
    LevelTiles& level_tiles(const CellMesh& m, int l);
    void find_tiles(const CellMesh& m, int l, LevelTiles& T);
    int outside_body(const LevelTiles& T, int first, int count) const;
    int swept_sides() const { return fourth_flux && !tnb_.empty() ? 0 : swept_sides(bc_, muscl_); }
    double tile_fluxes(const CellMesh& m, const LevelTiles& T, int first, int last, const double* u_target, Field* R);   // the tiles first .. last - 1
    double tiles_of_thread(const CellMesh& m, const LevelTiles& T, const double* u_target, Field* R);   // in a parallel region: this thread's share of them
    void poison_fluxes(const CellMesh& m, int l);   // FENICE_CHECK_HALO: the fluxes of the level set to NaN before a pass with tiles
    double level_fluxes(const CellMesh& m, const Field& U, int l, bool tiles, Field* R);
    // per level: the faces this rank computes, the leaves whose forced state it keeps, the owned range; all faces
    std::vector<std::vector<int>> lface_, lheld_;
    std::vector<int> lown_b_, lown_e_, all_faces_;
    std::vector<char> owned_mask_;   // owned leaves of the partition (empty: all)
    const Field* us_ = nullptr;   // state the pieces read: the input, or the forced copy
    Field forced_;                // body-forced state (with a body, without forced_in_place)
    std::vector<std::pair<int, State>> unforced_;   // forced_in_place: the solid leaves and their states while a pass runs
    void force_solid(const CellMesh& m, Field& U);
    Field Vc_;                    // conservative state of the virtual cells
    // primitive state of leaves + virtual cells; face fluxes (convective per unit length, viscous times length);
    // coarse-fine time-averaged fluxes (convective, viscous)
    // The face states of each face's two sides (left / right leaf; the ghost side of a boundary face is the ghost state): fluxes() with collect_
    // stores the states of the leaves of level collect_level_ (and the ghost sides) instead of solving the Riemann problems (the cut-cell
    // wall's band faces). Work arrays, never persisted.
    Field PL_, PR_;
    bool collect_ = false;
    int collect_level_ = 0;
    // W_, F_, Fv_ and the viscous cell quantities have room for every leaf and face, but only what the face list writes is ever touched
    // (DefaultInitAllocator): the leaves and faces inside tiles take no memory there.
    FaceField W_, F_, Fv_;   // Fv_ only with viscous terms
    Field reg_, regv_;       // one entry per coarse-fine face (reg_slot_)
    std::vector<int> reg_slot_;          // per face: its register entry (-1 unless coarse-fine)
    std::vector<int> reg_level_begin_;   // register entries of the coarse-fine faces of level l: [l], [l + 1]
    std::vector<std::vector<int>> need_;     // per level: the entries of W_ read by the stencils of its interior faces
    std::vector<std::vector<int>> vcells_;   // per level: its leaves and the coarse cells of its coarse-fine faces
    // viscous cell quantities: u, v, T, du/dx, du/dy, dv/dx, dv/dy
    using CellArray = std::vector<double, DefaultInitAllocator<double>>;
    CellArray su_, sv_, sT_, dudx_, dudy_, dvdx_, dvdy_;
    // 3-D only (empty in 2-D): w and the other five entries of G[a][b] = du_a / dx_b (G00 = dudx_, G01 = dudy_, G10 = dvdx_,
    // G11 = dvdy_ above)
    CellArray sw_, dudz_, dvdz_, dwdx_, dwdy_, dwdz_;
    std::vector<char> solid_;
    double ibm_rho_ref_ = 1.0, ibm_p_ref_ = 1.0;   // deep-solid reset state
    // ghost values of the solid cells: the table on the finest level, its cells -> leaves, ready when all of them are finest-level leaves
    std::shared_ptr<ImmersedBoundary> ghost_ib_;
    // the cells the table names, once each and sorted, and its slots (ImmersedBoundary::ghost_slots) as places in that list: made once per table
    struct GhostCells {
        unsigned long long table = 0;   // ImmersedBoundary::ghost_table()
        std::vector<int> cells, slots;
        int place(int cell) const;      // -1: not among them
    };
    GhostCells ghost_cells_;
    std::vector<int> fine_leaf_;        // per cell of ghost_cells_: its leaf (-1: none here); empty while the wall is not ready
    void find_ghost_cells();
    bool take_ghost_leaves(const CellMesh& m, bool all);
    // the table's cells as leaves, made again after a change of the table or of fine_leaf_ (ghost_slots_of_: 0 then)
    mutable std::vector<int> ghost_slots_;
    mutable unsigned long long ghost_slots_of_ = 0;
    std::vector<std::pair<int, int>> ghost_reads_leaf_;
    std::vector<char> ghost_leaf_mask_, held_mask_, ghost_incomplete_;
    int ghost_whole_ready_ = -1;
    bool ghost_ready_ = false;
    // Octree, a body at rest: what a build may take over from the one before (GhostSource: all the table is made from; ghost_clear_: every
    // coarser leaf of the mesh was found far from the surface). FENICE_FULL_REBUILD=1 takes over nothing.
    struct GhostSource {
        std::shared_ptr<ImmersedBoundary> body;
        std::array<int, 3> cells{};
        bool slip = false;
        std::vector<int> solid;   // the solid finest leaves, as cells of the finest level
    };
    GhostSource ghost_source_;
    bool ghost_clear_ = false;
    bool incremental_ = false;    // the build under way follows an adapt of the mesh of the last one
    void map_ghost_cells(const CellMesh& m, const CellMesh* whole);
    void map_ghost_cells_3d(const CellMesh& m, const CellMesh* whole);   // the sparse table of the finest level from the solid finest leaves
    bool same_fine_leaves(const CellFluxEngine& o) const;
    void fill_ghost_leaves(const Field& U, Field& out, const std::vector<char>* only) const;
    std::vector<std::vector<char>> level_mask_;   // cache: mask of the uniform mesh of each level (2-D)
    // The cut-cell wall: its body (kept alive), geometry and operations on a window of the finest level; per window cell of the zone its
    // leaf, per leaf its window cell if it is a band cell (-1 otherwise); the engine faces of the band cells' sides (window face -> face),
    // those between two leaves (recomputed from the fits); the band cells' residuals of the last pass (per window cell).
    std::shared_ptr<ImmersedBoundary> cut_body_;
    std::shared_ptr<const CutGeometry> cut_geo_;
    std::shared_ptr<CutWall2> cut_wall_;
    std::shared_ptr<CutWall3> cut_wall3_;        // the octree's wall (CellCut3.cpp)
    std::shared_ptr<const CutGeometry> cut3_layer_;   // a moving body extruded along z: the 2-D geometry of a layer of the wall's window
    std::vector<char> cut_skip_;                  // 3-D: the faces the viscous sum of a band leaf leaves out
    FaceField cut_sweep_;                             // 3-D: per window cell, a band leaf's viscous sum over the faces kept   // (an engine copy shares it: the copies of a distributed remesh are made for its tables)
    const std::vector<int>& cut_plain_faces();   // those of cut_bface_ that take an ordinary state on a side: the fits give the others both
    std::vector<int> cut_plain_;
    long long cut_plain_epoch_ = -1;
    std::vector<int> cut_leaf_, leaf_cut_, cut_bface_all_, cut_bface_;   // (the band's faces between two leaves; those this rank computes)
    std::vector<int> cut_wface_;   // window face -> engine face, -1: not a face of a band cell this mesh holds
    FaceField cut_R_;   // per cell of the wall's window, of which only the band's are ever touched
    std::array<double, 3> cut_loads_{};
    std::array<double, 6> cut_loads6_{};
    bool cut_ready_ = false;
    // a moving wall: the records of the substep's stages, the work so far
    bool cut_rec_ = false;
    std::vector<double> cut_powers_;
    std::array<double, 6> cut_sub_loads_{};
    std::vector<std::vector<State>> cut_convs_;
    double cut_work_ = 0.0;
    CutWall2::Options cut_wall_options() const;              // the options, with a moving wall's pose and motion
    Mesh cut_move_window(const CellMesh& m, const Polygon2D& poly, int& i0, int& j0) const;   // the window of a pose, with the slack
    void cut_ghost_table(const CellMesh& m);                 // a moving wall: the sparse ghost table of its solid finest cells
    void cut_classify(const CellMesh& m, std::vector<char>& solid);   // a moving wall: the solid leaves from the geometry of the pose
    // the solid leaves of the mesh; old: those of the build before (the flags of the leaves an adapt kept are copied), null: all looked up
    void classify(const CellMesh& m, const std::vector<char>* old, std::vector<char>& solid);
    // the solid leaves mark_wall has found for the coming build of that version of the mesh
    std::vector<char> ahead_solid_;
    const CellMesh* ahead_mesh_ = nullptr;
    long long ahead_version_ = -1;
    // the wall's band cells, and its solid cells, as cells (i, j, k) of the finest level; the same with every cell within r of one, as a box
    std::vector<std::array<int, 3>> cut_wall_cells(const CellMesh& m, bool with_solid) const;
    CellBox cut_wall_box(const CellMesh& m, bool with_solid, int r) const;
    bool cut_cells_fine(const CellMesh& m, std::vector<int> cells);   // all of these finest cells are finest leaves (collective with a partition)
    void cut_after_move(const CellMesh& m);                  // a moved wall: classification, ghost table, the wall's leaves and faces, readiness
    void cut_setup(const CellMesh& m);                        // the geometry and the wall (once)
    void cut_mask(std::vector<char>& mask, int nx_fine) const;   // the finest level's solid cells: the window's cells with no fluid
    // after every build (and localize): the zone's leaves, the band faces, cut_ready_ (known: the ranks' verdict, -1: look it up)
    void map_cut_cells(const CellMesh& m, const CellMesh* whole, int known);
    const CellMesh* marked_mesh_ = nullptr;   // the mesh whose blocks the wall was marked for last (mark_wall), and the wall's travel since (finest cells)
    double marked_travel_ = 0.0;
    static void clear_band(FaceField& a, const Mesh& window, const std::vector<int>& band);
    void cut_filter_faces(const CellMesh& m);                 // the band faces this rank computes (after every change of the lists)
    template <class Wall>
    void cut_check_faces(const Wall& w) const;                // every face of a band cell this rank owns is mapped, else an error
    bool cut_owns(int c) const;                               // window cell c is a leaf this rank owns
    // the zone's states into the wall from src[k] = leaf b + k (owners: gathered, or with a zone plan exchanged); `into`: into that field
    // instead (window cells)
    void cut_gather_zone(const Field& src, int b, int e, Field* into = nullptr);
    // The finest level's pass: the zone's states gathered right after prepare(), before the ordinary fluxes, so that a rank's leaf fluxes
    // and its share of the wall are one piece of work between the collectives; cut_pass then takes them.
    void cut_gather_inputs();
    bool cut_inputs_ = false;   // cut_gather_inputs ran for the coming cut_pass
    void cut_keep_start();      // the zone's states into cut_start_: those the stage begins with (a rank has the ones its share reads)
    Field cut_start_, cut_start_T_;   // as the wall's states: 2-D by window cell, 3-D by zone slot
    bool cut_start_kept_ = false, cut_start_T_kept_ = false;
    // the wall's zone exchange (cut_zone_plan, either wall): the share it was made for (the wall's share epoch), the zone positions this
    // rank reads (the wall's needed_slots, and every member of a link group with a leaf here: the fallback flags), the positions it sends
    // to each rank and the count it receives from each
    long long zplan_epoch_ = -1;
    std::vector<char> zplan_need_;
    std::vector<std::vector<int>> zplan_send_;
    std::vector<size_t> zplan_recv_;
    bool zplan_poison_ = false;
    bool cut_zone_plan();   // (collective) true: a plan is in force
    // the plan's exchange of src (leaves b..e) into dst: by zone position (3-D), or by window cell (2-D: `by_cell`)
    void cut_zone_exchange(const Field& src, int b, int e, Field& dst, bool by_cell);
    CutGather cut_gather_hook();   // the walls' gather: cut_allgather as it is at the call
    std::vector<int> cut_zone_fine_cells(const CellMesh& m);   // the zone as cells of the finest level (the readiness count)
    // the Riemann problems of the band's faces between the states PL_ / PR_ into F_; s takes the wave speeds
    void cut_solve_faces(const CellMesh& m, double& s);
    // after the finest level's fluxes
    void cut_pass(const CellMesh& m, const double* u_target, double& s);
    // positivity_fallback (before the finest level's fluxes, collective): the flags of the zone's leaves gathered into cut_fo_ (2-D per window
    // cell, 3-D per zone slot), a link group flagged as a whole, its members' leaves flagged on every rank that holds them
    void cut_fallback_flags();
public:
    // positivity_fallback: band cells the wall reconstructed first order so far (0 without a wall)
    long long cut_first_order() const { return cut_first_order_; }
private:
    std::vector<char> cut_fo_;
    Field cut_fo_leaf_, cut_fo_zone_;
    long long cut_first_order_ = 0;
    // a moving wall's records of the pass just made (a repeated stage of positivity_fallback replaces the stage's)
    void cut_record(const std::array<double, 6>& sub_loads, double power, const std::vector<State>& convected);
    void cut_links(Field& R, int cb, int ce) const;
    template <class Wall> void cut_links_of(const Wall& wall, Field& R, int cb, int ce) const;
    // cut_links' received residuals by window cell: zero between the calls (each call clears only the entries it wrote)
    mutable Field cut_links_got_;
    void cut3_setup(const CellMesh& m);
    bool cut3_solid(const CellMesh& m, int leaf, bool fallback) const;   // a finest leaf in the window: no fluid; else `fallback`
    void map_cut_cells3(const CellMesh& m, const CellMesh* whole, int known);
    void cut3_gather_zone(const Field& src, int b, int e, Field* into = nullptr);   // (into: by zone slot)
    void cut3_pass(const CellMesh& m, const double* u_target, double& s);
    void cut3_post_stage(Field& Ul, int b, Field* scalars);
    void cut3_link_states(Field& U);
    CutWall3::Options cut3_wall_options(const CellMesh& m) const;   // the options, with a moving body's pose
    Mesh cut3_move_window(const CellMesh& m, const double* lo, const double* hi, std::array<int, 6>& win) const;   // the window of the body's box, with the slack
    void cut3_classify(const CellMesh& m, std::vector<char>& solid);
    void cut3_ghost_table(const CellMesh& m);
    void cut3_move(const CellMesh& m, Field& U, double dt, const std::vector<double>& weights);
    double cut3_fluid_fraction(const CellMesh& m, int leaf) const;          // R[k] = leaf cb + k: a sliver's control volume one residual
    // 3-D: the body built once on the base mesh; a leaf is solid when ImmersedBoundary::solid_at of its centre says so (no mask
    // of a uniform mesh of a level)
    std::shared_ptr<ImmersedBoundary> ibm_geo_;
    // the SST model: per leaf the wall distance and, from the last pass, the model's values; the leaves below the wall model's
    // samples (`from` cells from the side); per face the fluxes times its length; the residual without sources; the start of the step
    struct SstNear {
        int leaf, side, from;
    };
    std::vector<double> sst_d_;                       // the distance to the wall
    std::vector<double> sst_kept_;                    // after a build: that of the leaves that were there before (-1: a new leaf), with a body at rest; else empty
    std::shared_ptr<ImmersedBoundary> sst_wall_of_;   // the body sst_d_ holds the distances to (null: none)
    std::vector<std::array<double, 4>> sst_eddy_;    // mu_t, the diffusivities of k and omega (what the faces of the leaf read) and F1
    std::vector<std::array<double, 4>> sst_rate_;    // the sources of rho k and rho omega and their destruction rates (what the update reads)
    std::vector<SstNear> sst_near_;
    // The leaves of any level below the samples of a side that moves along itself (moving_wall, a road: it is not refined for the model), in their order: the
    // `n` leaves whose mean state the wall law reads, at the height y over the road (n = 0: this rank does not hold them, nothing of it reads the entry).
    struct SstRoad {
        int leaf = -1, side = 0, from = 0, n = 0;
        std::array<int, 4> at{};
        double y = 0.0;
    };
    std::vector<SstRoad> sst_road_;
    bool sst_slides(Face side) const { return bc_.type(side) == BCType::NoSlip || bc_.type(side) == BCType::MovingWall; }   // (with the model: a wall with the wall law)
    SstRoad sst_road_sample(const CellMesh& m, int c, int side, int from) const;
    CutWall3::WallSample sst_road_law(const SstRoad& r, const Field& U, State& relative) const;   // relative: the sample's velocity seen from the road
    // a body: the leaves below its samples with the cut cell nearest to them (index in the geometry's list) and their distance; per cut cell
    // what the wall law gives from the last limited state, the same on every rank
    struct SstBody {
        int leaf, kc;
        double d;
        bool road;   // the leaf is below the samples of a road too
    };
    struct SstCut {
        double tau = 0.0, rho = 0.0, h = 0.0, u = 0.0, v = 0.0, w = 0.0;   // rho: at the wall; u, v, w: the tangential velocity of the sample
    };
    std::vector<SstBody> sst_body_;
    std::weak_ptr<const void> sst_geometry_;   // the wall whose cut-cell indices sst_body_ holds
    std::vector<SstCut> sst_cut_;
    // the same: its wetted fraction and, between two leaves, the distance of their centroids along its axis
    std::vector<std::array<double, 2>> sst_bgeom_;
    std::vector<std::array<int, 2>> sst_bface_;   // the faces of the wall's band this engine holds, each once: the face and the wall's index of it (3-D: 6 cell + side)
    // a moving wall: per cut cell what its transpiration carries of rho k and rho omega per unit time (zero at the cells of other ranks), in the last
    // pass and in the stages of a finest substep
    std::vector<std::array<double, 2>> sst_conv_;
    std::vector<std::vector<std::array<double, 2>>> sst_convs_;
    // the wall moved, the leaves are the same: the finest level's distances and lists, and the coarser leaves' distances, are to be made again
    bool sst_moved_ = false, sst_coarse_ = false;
    Field sst_zone_;
    void cut_fit() { cut_wall3_ ? cut_wall3_->fit() : cut_wall_->fit(); }
    // the wall's cut cells and the samples of its wall law, 2-D or 3-D
    const std::vector<int>& cut_cells() const { return cut_wall3_ ? cut_wall3_->geometry().cut : cut_geo_->cut; }
    const std::vector<std::pair<int, double>>& cut_samples() const { return cut_wall3_ ? cut_wall3_->samples() : cut_wall_->samples(); }
    std::array<double, 3> sst_position(const CellMesh& m, int c) const;       // the centre of a leaf's fluid (a sliver: its master's)
    std::array<double, 3> sst_wall_point(const std::array<double, 3>& at) const;   // the point of the body nearest to it
    SstCut sst_cut_law(int kc, const State& sampled) const;   // the wall law of a cut cell from the state of its sample
    void sst_cut_samples(const Field& U);
    void sst_cut_fluxes(const CellMesh& m);
    bool sst_solid(int c) const { return !solid_.empty() && solid_[static_cast<size_t>(c)]; }
    // The part of side `side` of leaf c that the body leaves open, and what a shear on it is divided by in the time step (CutWall3::speed_fraction).
    double sst_open(int c, int side) const;
    double sst_share(int c) const;
    double sst_fraction(int c) const;   // the fluid fraction of a leaf beside the wall, 1 elsewhere
    std::vector<std::array<double, 2>> sst_flux_, sst_reg_;   // sst_reg_: the registers of the coarse-fine faces (reg_slot_)
    std::vector<std::array<double, 4>> sst_virtual_;          // per virtual cell k, omega and (interpolated ones) their values at the fine face
    std::vector<std::array<double, 3>> sst_R_;
    void sst_links();   // cut_links of sst_R_
    Field sst_links_;
    std::vector<std::array<double, 2>> sst_T0_;
    bool sst_first_ = false;   // the next stage is the first of its step: it keeps the values it starts from
    template <bool Whole>
    void sst_stage(CellMesh& mesh, int l, double a, double b, double dt);
    // k and omega of the leaves sst_b_ .. sst_b_ + size - 1, those of the level of the pass (each is read by its neighbours' gradients and fluxes)
    std::vector<std::array<double, 2>> sst_kw_;
    int sst_b_ = 0;
    void sst_divide(const CellMesh& m, int level);
    long long sst_version_ = -1;
    void sst_setup(const CellMesh& m);
    void sst_cells(const CellMesh& m, const std::vector<int>& cells, bool with_wall);
    void sst_fluxes(const CellMesh& m, const std::vector<int>& faces);
    double sst_wall_fluxes(const CellMesh& m, const std::vector<int>& faces);
    double sst_speed(const CellMesh& m, int cb, int ce, const char* in = nullptr) const;   // (in: per leaf from cb on, those left out)
    double sst_leaf_speed(const CellMesh& m, int c, double mu, double k_cond) const;
    void sst_gather(const CellMesh& m, int cb, int ce, bool replace, const State* flow, const LevelTiles* T = nullptr);
    void sst_tile_cells(const CellMesh& m, const LevelTiles& T);   // the model's values of the leaves in tiles
    double sst_value(const CellMesh& m, int code, int q) const;
    double sst_behind(const CellMesh& m, int code, int q, double own) const;
    void sst_virtuals(const CellMesh& m, int v0, int v1, int i0, int i1);
    CutWall3::WallSample sst_wall(const State& W, int axis, double y) const;
    Field src_;                                    // source terms per leaf (empty: the run has none)
    // Sides with an average: boundary faces of each side in increasing transverse position, and their weights
    // (1 << (finest level of the side - face level)), so a side with leaves of one size sums as the cells of a uniform mesh do
    std::vector<int> avg_face_[6];
    std::vector<double> avg_weight_[6];
    BoundaryManager::NrbcMean outlet_mean_[6];   // of the state of the latest side_averages
};

}   // namespace fv
