// Simulation orchestrator.
#pragma once

#include <array>
#include <atomic>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <unordered_map>

#include "fv/Boundaries.hpp"
#include "fv/CellAdvance.hpp"
#include "fv/CellFlux.hpp"
#include "fv/CellMesh.hpp"
#include "fv/CellParallel.hpp"
#include "fv/CellRemesh.hpp"
#include "fv/CutCell.hpp"
#include "fv/CutWall.hpp"
#include "fv/IO.hpp"
#include "fv/Params.hpp"
#include "fv/Physics.hpp"
#include "fv/Schemes.hpp"
#include "fv/SolutionMapping.hpp"
#include "fv/TestCases.hpp"
#include "fv/TimeScheme.hpp"
#include "fv/Unstructured.hpp"

#ifdef FV_USE_MPI
#include <mpi.h>
#endif

namespace fv {

// Set by the SIGINT handler; the time loops stop cleanly (checkpoint + .pvd).
extern std::atomic<bool> g_stop_requested;

// MPI-interface halos for one strip (dir 'y': lo=bottom/hi=top, 'x': lo=left/hi=right).
struct StripHalos {
    char dir = 'y';              // decomposition direction
    const Field* lo = nullptr;   // halo from the lower-rank neighbour (nullptr at a physical boundary)
    const Field* hi = nullptr;   // halo from the higher-rank neighbour
    // positivity_fallback: the flags of the cells of those two halos (slot 0 of each State), exchanged like the states; nullptr when off
    const Field* flag_lo = nullptr;
    const Field* flag_hi = nullptr;
    int depth = kHaloDepth;      // slices of every halo above (2; 3 with WENO5-Z)
    // WENO5-Z with an immersed body (the strip has no ImmersedBoundary of its own in the residual): the solid flags (1 = solid) of the
    // strip's cells and of the cells of the two halos, in their layout; nullptr when not needed
    const std::vector<char>* solid = nullptr;
    const std::vector<char>* solid_lo = nullptr;
    const std::vector<char>* solid_hi = nullptr;
    const MPIDecomposition* decomposition = nullptr;
};

// Owns every solver object of a run and drives the time loop (serial, AMR or MPI).
class Simulation {
public:
    // Build mesh, EOS, BCs, schemes and optional physics from `params`.
    void setup(const SimParams& params, bool verbose = true);
    // Initial field: test-case initializer or hot start, IBM forcing, case BCs,
    // AMR seeding, and the checkpoint when resuming.
    void initialize_field();

    // Full spatial residual R(U) on the serial domain; returns S_max.
    double residual(const Field& U, Field& R);
    // positivity_fallback (tests): the flagged set the residual then reads, as a repair sets it (one entry per cell; empty: none)
    void set_positivity_flags(const std::vector<char>& flags) {
        fb_cells_ = flags;
        fb_active_ = !flags.empty();
    }
    // positivity_fallback: how many repair passes the stages needed so far (0: none, or the key is off).
    long long positivity_repairs() const { return fb_repairs_; }
    void solve();   // serial uniform mesh or AMR
#ifdef FV_USE_MPI
    // Full MPI run (all ranks call it): decomposition, scatter, time loop, gather + output on rank 0.
    void run_mpi(MPI_Comm comm);
#endif

    // results/<case>/<case>_restart.npz
    std::string checkpoint_path() const;
    // ibm_file resolved: absolute, else next to the case.toml, else the current folder.
    std::string body_file_path() const;
    // The leaves of the whole AMR mesh and their state, in (level, key) order: the arrays of `cells`, or what a distributed run
    // gathered (CellParallel::collect).
    struct LeafArrays {
        const std::vector<int>* level = nullptr;
        const std::vector<int>* ci = nullptr;
        const std::vector<int>* cj = nullptr;
        const Field* U = nullptr;
        const std::vector<int>* ck = nullptr;   // 3-D adaptive mesh only
    };
    // Atomic checkpoint: U, t, step, nx, ny, Lx, Ly and the .pvd index.
    void save_checkpoint(int step);
    // The same file for an adaptive run on several ranks, written by rank 0 as the leaves of each rank arrive
    // (CellParallel::stream_owned): no rank holds the whole mesh. Collective.
    void save_checkpoint_streamed(int step);
    // Load the checkpoint (if any); returns the step to resume from (0 if missing).
    int load_checkpoint();
    // Bilinear mapping of a checkpoint (any resolution) onto this run's mesh.
    Field load_hot_start(const std::string& path);
    // Write the final state to `dump_state` (if set) for regression checks: U, and with AMR the leaves' bounds and level
    // (`leaf_meta` rows x0, x1, y0, y1, level). With AMR on several ranks the state of every leaf must be valid on rank 0.
    void dump_final_state(int step, const LeafArrays* leaves = nullptr) const;
    // Volume averages of the field: mass, kinetic energy, total energy (all ranks under MPI).
    std::array<double, 3> volume_averages(const Field& U_part, long long n_global) const;
    // Loads of the fluid on the immersed body from the last residual: {Fx, Fy, Mz}, Mz about the pivot (ibm_cx, ibm_cy moved with the body),
    // counter-clockwise positive. The wall's pressure and shear summed over its segments (every MPI rank holds the whole sum, in the serial
    // order). Per unit depth in 2-D, totals over Lz in 3-D.
    std::array<double, 3> ibm_loads() const;
    // Pose of a body with a prescribed motion (ibm_vx, ibm_vy, ibm_omega) at time t: a pure function of t, so every MPI rank holds the same bits.
    ImmersedBoundary::BodyPose prescribed_pose(double t) const;

    // A body driven by the flow (ibm_mass > 0): translation of the body from its placement, its velocity, and what the second-order update needs.
    // Every rank of an MPI run advances the same copy from the same loads, so the poses agree bit for bit.
    struct BodyDynamics {
        double x = 0.0, y = 0.0, u = 0.0, v = 0.0;   // displacement and velocity at the current time
        double z = 0.0, w = 0.0, az = 0.0;           // the same along z (a 3-D body), and the acceleration of the previous step
        double ax = 0.0, ay = 0.0, dt = 0.0;         // acceleration of the previous step and its length (dt = 0: no previous step)
        double fx = 0.0, fy = 0.0, fz = 0.0;         // loads of the first stage of the current step (R of U^n at the pose of the step)
        double th = 0.0, om = 0.0, aom = 0.0;        // a driven rotation: the angle from the placement, the angular velocity, the acceleration of the previous step
        double mx = 0.0, my = 0.0, mz = 0.0;         // the torque of the first stage about the pivot (the centre of the body)
        double omx = 0.0, omy = 0.0, aomx = 0.0, aomy = 0.0;   // a sphere: the angular velocity about x, y (om is the one about z) and the accelerations of the previous step
        // a surface with ibm_density: its turn from the placement, its angular momentum about the centre of mass and the torque of the previous step
        Quaternion q{1.0, 0.0, 0.0, 0.0};
        std::array<double, 3> l{}, torque{};
        bool captured = false;                       // fx, fy hold this step's loads
    };
    BodyDynamics body_;
    Matrix3 body_inertia_{}, body_inv_inertia_{};   // a surface with ibm_density: its inertia about the centre of mass at the placement, and the inverse
    std::array<double, 2> body_cm0_{0.0, 0.0};   // the centre of mass from the pivot at the placement (mesh axes; zero: at the pivot)
    // The accelerations of the pivot {x, y} and of the angle for a body whose centre of mass is off its pivot: Newton and Euler about the centre of
    // mass, from the loads in body_ and the state at the start of the step.
    std::array<double, 3> coupled_accelerations() const { return coupled_accelerations(body_); }
    // The same for the body state `b` (its loads, pose and velocities).
    std::array<double, 3> coupled_accelerations(const BodyDynamics& b) const;
    // The moving body in a checkpoint ("body_pose": the pose the geometry was built at, and for a body driven by the flow its state): written with
    // every checkpoint, read at setup of a resumed run on every rank, before anything is built from the body.
    std::vector<double> body_checkpoint() const;
    void restore_body_from_checkpoint();
    // The pose of the body for the step starting at time t: the state of body_ if the body is driven by the flow, else the prescribed one.
    ImmersedBoundary::BodyPose body_pose(double t) const;
    // Velocity of the body during the step (the pose's).
    std::array<double, 3> body_velocity() const;
    // Advance body_ by dt from the loads it holds (explicit, second order: Adams-Bashforth for the velocity, trapezoid for the position;
    // a first step is Euler). Springs and dampers act on the state at the start of the step; the weight m g acts with a body force.
    void advance_body(double dt);
    // A body with six degrees of freedom (a sphere in 3-D: z and three rotation components); a 2-D body or one extruded along z moves in x, y
    // and turns about z (the 2-D law, z and the other components stay 0).
    bool body_3d() const;

    // Shared residual assembly for a (sub)domain, optionally with MPI halos.
    double assemble(const Mesh& m, const BoundaryManager& bm, const ImmersedBoundary* ib, const MusclReconstruction* mu,
                    const Field& U_in, Field& R, const StripHalos* halos);
    // flux_quadrature = fourth on an MPI strip: the residual of the strip's cells together with the three cell layers of its halos as one
    // serial sub-domain (the corrections of a face next to the interface read faces up to two cells across it), then the owned cells.
    double assemble_fourth_strip(const Mesh& m, const BoundaryManager& bm, const MusclReconstruction* mu, const Field& U_in, Field& R,
                                 const StripHalos& halos);
    struct FourthBox {
        bool on = false;
        SpeedBox box;
    } fourth_box_;   // the faces that count in the wave speed of the strip's extended sub-domain
    // 3-D counterpart (called by assemble when m.is3d()).
    double assemble_3d(const Mesh& m, const BoundaryManager& bm, const ImmersedBoundary* ib,
                       const MusclReconstruction* mu, const Field& U_in, Field& R, const StripHalos* halos);
    // Initial field of the test case (2-D cases are extruded along z on a 3-D mesh).
    Field initial_field() const;

    SimParams p;                                                // run parameters
    // Present only for a file mesh.
    std::unique_ptr<Unstructured> unstructured;
    // Run the first-order face engine.
    void solve_unstructured();
    EOS fluid;                                                  // equation of state
    Mesh mesh;                                                  // global mesh
    double dt_length = 0;                                       // CFL length scale (set by setup)
    BoundaryManager boundaries;                                 // global BCs
    RiemannSolver riemann;                                      // convective flux
    std::unique_ptr<MusclReconstruction> muscl;                 // nullptr: 1st-order Godunov
    std::unique_ptr<NavierStokes> ns;                           // nullptr: Euler
    std::unique_ptr<ConstantBodyForce> body_force;              // optional source term
    RhsSourceTerms rhs_sources;                                  // ordered RHS contribution interface
    // Source terms of the case (source_*), evaluated once per mesh the residual is assembled on (the whole mesh,
    // or an MPI strip, a window of the whole mesh); keyed by its columns and rows (win_i0, win_i1, win_j0, win_j1)
    std::map<std::array<int, 4>, Field> source_cache_;
    // Unsteady sources (a source expression uses t): per mesh, the fields of the two last stage times it was asked for
    // (most recent first); the stages that share a time reuse them (SSP-RK2: the last stage of a step is the first of
    // the next, SSP-RK3: the first stage of a step is its predecessor's second)
    std::map<std::array<int, 4>, std::array<std::pair<double, Field>, 2>> unsteady_source_cache_;
    // The source of the cells of `m`, which is the whole mesh or an MPI strip of it (also with halo layers): the bits of the serial run
    const Field& source_for(const Mesh& m, double stage_time);
    std::map<std::string, std::function<double(double)>> boundary_expressions_;
    std::map<std::string, std::vector<std::pair<double, double>>> boundary_tables_;
    void load_boundary_functions();
    void update_boundary_values(double stage_time, BoundaryManager& manager) const;
    std::unique_ptr<ImmersedBoundary> ibm;                      // optional obstacle
    // The cut-cell wall in 2-D: the cut-cell geometry of the body (null without a body) and the wall's operations (CutWall2), both on
    // a window of the mesh round the body (cut_window: every cell the wall reads, numbered in the window; the cells outside it are whole fluid
    // cells), and the force and moment of the wall on the body from the last residual.
    std::shared_ptr<const CutGeometry> cut_;
    std::unique_ptr<CutWall2> cut_wall_;
    std::array<double, 3> cut_loads_{};
    // The window's cells and faces against the mesh's: a window cell / face -> its mesh cell / face, a mesh cell -> its window cell (-1 outside
    // the window), the fluid fraction of a mesh cell (1 outside the window). The map keeps the order (both are numbered row by row).
    int cut_mcell(int w) const;
    int cut_mface(int w) const;
    int cut_wcell(int c) const;
    double cut_alpha(int c) const;
    // A window cell / face -> its index in this strip (MPI) or in the mesh (serial), -1 for another strip's.
    int cut_wlcell(int w) const { return cut_lcell(cut_mcell(w)); }
    int cut_wlface(int w) const { return cut_lface(cut_mface(w)); }
    // A fresh start on the whole mesh's states U: a linked sliver's control volume one state (CutWall2::link_states on the window).
    void cut_link_states(Field& U) const;
    // The zone's cells and the link groups' cells as mesh cells (ascending), for the MPI fetch plans.
    std::vector<int> cut_zone_mesh_cells() const;
    std::vector<std::vector<int>> cut_groups_mesh_cells() const;
    void cut_link_residuals(Field& R) const;   // a sliver and its master move as one control volume (MPI: the members' residuals fetched)
    // MPI strips (run_mpi): every rank computes the band fits, the wall pressures and shear, the redistribution and the links of the whole
    // wall from the zone's states (the serial operations in the serial order) and writes only the cells and faces of its own strip.
    struct CutStrip {
        int i0 = 0, j0 = 0, nxl = 0, nyl = 0;   // the strip's first global column and row, and its size
        // collective: the states of the zone cells and the residuals of the link-group members other strips own, in ascending global order
        std::function<void(const Field&, std::vector<State>&)> fetch_zone, fetch_links;
        std::vector<int> zone_remote, link_remote;   // the global cells they return
    };
    // The cut-cell wall on a 3-D mesh (SimulationCut3.cpp, the host of CutWall3 on the whole mesh): the geometry, the zone and every table of
    // the wall, stored per zone cell (no whole-mesh arrays besides the body's one byte per cell).
    std::shared_ptr<CutWall3> cut3_;
    std::shared_ptr<const CutGeometry> cut3_layer_;            // a body extruded along z: the 2-D geometry of a layer at the wall's pose
    Field cut3_Rsweep_;                                       // use_viscous: the viscous sweep's residual without the left-out faces
    std::array<std::vector<std::vector<int>>, 3> cut3_skip_;  // the sweep's left-out faces, for the mesh (or strip) they were made for
    int cut3_skip_key_[4] = {-1, -1, -1, -1};
    bool cut_on() const { return cut_ || cut3_; }
    // A moving cut-cell wall works on a view of the whole mesh's states (cut_move, cut3_move): serial, U itself; MPI, a field of the whole
    // mesh's size into which `load` fetches the listed cells (collective, the same list on every rank) and from which `store` writes this
    // rank's cells among them back.
    struct CutView {
        std::function<void(const std::vector<int>& cells, Field& view)> load;
        std::function<void(const std::vector<int>& cells, const Field& view)> store;
    };
    // Builds the 3-D cut-cell wall of the body (a triangulated sphere, or a body extruded along z); `verbose` prints its summary.
    void cut3_setup(bool verbose);
    // Snapshot diagnostics on the assembled global state, including the initial frame.
    SnapshotScalars les_scalars(const Field& state) const;
    // The same from a state in row-major order, the body's cells (null: no body) and the wall's fields, already in `out`.
    void add_les_ratio(SnapshotScalars& out, const Field& state, const std::vector<char>* solid, double& bulk, double& mean_mass) const;
    // The wall's fields of an adaptive LES snapshot, a value per leaf held (collective on several ranks); empty without a body.
    SnapshotScalars les_scalars_leaves(CellFluxEngine& engine, const CellMesh& m) const;
    // Adds the wall's fields (n values each) to `out` and gives the function that writes a sample to a cell; q: the dynamic pressure of the skin friction.
    std::function<void(int, const CutWall3::WallSample&)> wall_fields(SnapshotScalars& out, size_t n, double q) const;
    CutWall3::Options cut3_options() const;   // the 3-D wall's options at the body's current pose
    // A moving sphere on the 3-D uniform mesh: cut_move's operations (the wall rebuilt at the pose, the conservative remap with the step's
    // transpiration and swept volume, the links and the redistribution), on the same view of the whole mesh.
    void cut3_move(const ImmersedBoundary::BodyPose& pose, Field* U, const CutView* io = nullptr);
    void cut3_load_zone(const Field& U);               // the zone's states (as cut_load_zone)
    void cut3_zone_values(const Field& U, Field& out);   // the zone's values of any cell field (by zone slot), as cut3_load_zone
    // the band fit and the face states of the band's faces
    void cut3_reconstruct(const BoundaryManager& bm);
    void cut3_fit();
    // the fused 3-D residual with the wall's face states (as cut_face_override): the band's face states into UL_ / UR_, the bits (cut_ovr_)
    FaceOverride cut3_face_override(const Mesh& m, const BoundaryManager& bm);
    void cut3_fluxes(const MusclReconstruction* mu, Field& R, double& S);   // the cut cells' balances, the wall pressures, the loads
    void cut3_keep_residuals(const Field& R);          // use_viscous: the band's residual before the viscous term
    // use_viscous: the faces the viscous sweep leaves out (per axis and row of faces of the strip / mesh: the faces between two band cells,
    // closed faces), and the band's viscous residual from the sweep's own part `Rv` (the other faces), the fits' fluxes and the wall shear
    const std::array<std::vector<std::vector<int>>, 3>* cut3_viscous_skip(const Mesh& m);
    double cut3_viscous(const Field& Rv, Field& R);
    Field& cut3_sweep_field();   // use_viscous: the field the sweep writes its residual to
    void cut3_link_residuals(Field& R) const;
    void cut3_post_stage(Field& U);
    void cut3_link_states(Field& U) const;             // a fresh start (whole mesh): a linked sliver's control volume one state
    std::array<double, 3> cut3_inventory(const Field& U, const CutStrip* strip) const;   // the fluid-fraction weighted monitor sums
    const CutStrip* cut_monitor_strip_ = nullptr;      // MPI: the strip of the monitor's fields (run_mpi)
    const std::vector<int>& cut3_zone() const;          // the zone's cells and the link groups (global cells), for run_mpi
    const std::vector<std::vector<int>>& cut3_groups() const;
    const CutStrip* cut_strip_ = nullptr;   // set while run_mpi's residual or stage hook runs; null: serial (strip = whole mesh)
    std::vector<double> cut_local_alpha_;   // MPI: the strip's fluid fractions (the monitor's inventory)
    std::vector<State> cut_remote_;
    int cut_lcell(int c) const;   // a global cell / face -> its index in this strip (-1: another strip's); serial: itself
    int cut_lface(int f) const;
    void cut_zone_setup();
    void cut_load_zone(const Field& U);   // the zone's states from U (this strip's cells, and with MPI the other strips')
    // A moving cut wall's records of the residual just evaluated (its power and convected parts); positivity_fallback: a repeated stage's
    // replace the stage's first ones
    void cut_record_stage(double power, const std::vector<State>& convected);
    // positivity_fallback with the cut-cell wall: the flags over the wall's zone into cut_fo_ (2-D per cell, 3-D per zone slot), a link group
    // flagged as a whole (its members also in fb_cells_, so the regular faces next to them are first order too). Collective under MPI.
    void cut_zone_flags();
    long long cut_first_order() const { return cut_first_order_; }   // band cells the cut wall reconstructed first order (over its rebuilds)
    long long cut_first_order_ = 0;
    std::vector<char> cut_fo_;
    std::function<const std::vector<char>*()> fb_solid_;   // positivity_fallback: the solid cells of the field it checks (MPI: the strip's)
    Field cut_fo_local_, cut_fo_zone_;
    void cut_zone_values(const Field& U, Field& out);   // the zone's values of any cell field U into `out` (indexed by window cells), as cut_load_zone
    // 2-D: the fused residual with the wall's face states (FaceOverride): per face of the (strip) mesh its bits, and the faces set in them
    std::vector<unsigned char> cut_ovr_;
    std::vector<int> cut_ovr_set_;
    bool cut_fused_ = true;   // (a test turns it off to compare with the two passes)
    FaceOverride cut_face_override(const Mesh& m, bool reconstructed);   // the wall's face states into UL_ / UR_ (with a reconstruction) and the bits
    void cut_post_stage(Field& U);        // after every stage: the small cells' states redistributed, a sliver's its master's
    // The point-implicit own-cell treatment of the small cells' viscous momentum terms (CutWall2::implicit_setup): after every residual the
    // cells (index in this strip or mesh) and d / rho of their two momentum components; the scheme's scale_residual divides their update.
    std::vector<int> cut_imp_l_;
    std::vector<std::array<double, 3>> cut_imp_D_;
    void cut_store_implicit(const Field& U);
    void cut_scale_residual(Field& R, double dt) const;
    // A moving body (2-D, uniform mesh): the wall at `pose`. The mask, ghost table and cut geometry are built there together; with U the
    // states are remapped conservatively from the previous geometry (cut_remap, with the step's transpiration given back and its swept volume
    // exchanged across the faces), then a sliver's control volume takes one state and the small cells are redistributed. A body that did not
    // move (a circle spinning about its centre) only changes the wall velocity. Throws if the body travelled more than half a cell since the
    // last geometry. U is indexed by global cells: the whole state (serial), or with io a view of the whole mesh into which io loads the
    // cells the move reads (collective, the same list on every rank) and from which it stores this rank's cells among them.
    // The window of a moving body (cut_move_window) is kept while the body's own window lies in it, else taken at the new pose; the mask and
    // the ghost table change only at the solid cells of the two poses (cut_solid_: the mesh cells the wall made solid, ascending).
    void cut_move(const ImmersedBoundary::BodyPose& pose, Field* U, const CutView* io = nullptr);
    std::vector<int> cut_solid_;
    CutWall2::Options cut_options() const;   // the wall's options at the body's current pose
    // A moving cut-cell wall: the wall power of every residual of the current step, and the work of the wall on the fluid since the run
    // started (each step: dt times the stage residuals' powers with the time scheme's stage weights), printed at the end of the run.
    std::vector<double> cut_powers_;
    double cut_work_ = 0.0;
    // ... and per residual the transpiration's convected parts (per cut cell), and after the step their stage-weighted sum times dt per cell
    // and the step's dt: cut_move gives them back to the cells and exchanges the step's swept volume across the faces whose aperture changed.
    std::vector<std::vector<State>> cut_convs_;
    std::vector<std::pair<int, State>> cut_added_;
    double cut_step_dt_ = 0.0;
    std::function<ImmersedBoundary(const Mesh&)> ibm_factory;
    // A prescribed motion on an adaptive mesh: the pose the factory builds the body at (geo, the geometry of the last body update; the engine, the
    // band and every leaf classification follow it) and the pivot. Shared with the factory and the velocity function of the engine.
    struct MovingBodyState {
        ImmersedBoundary::BodyPose geo;
        double px = 0.0, py = 0.0, pz = 0.0;
    };
    std::shared_ptr<MovingBodyState> amr_body_;   // same body on the uniform mesh of any level
    std::unique_ptr<TimeScheme> scheme;                         // time integrator
    // Adaptive mesh (use_amr): the leaves, the engine that computes their residual, the indicator, and on several MPI ranks
    // the distribution of the leaves (CellParallel). `cells` is null without AMR.
    std::unique_ptr<CellMesh> cells;
    std::unique_ptr<CellFluxEngine> cell_engine;
    CellPhysics cell_physics;
    // The immersed body's part of the adaptive engine's physics, from the parameters: the body factory, the slip rule and the options of the
    // cut-cell wall (2-D and the octree's 3-D wall); nothing without use_ibm. Setup uses it, and so may a caller that builds its own engine.
    void fill_body_physics(CellPhysics& ph) const;
    CellIndicator cell_indicator;
    std::unique_ptr<CellAdaptor> cell_adaptor;
    CellComm cell_comm;                       // rank and size (1 without MPI)
    std::unique_ptr<CellParallel> cell_par;   // non-null on several ranks
    VTKExporter exporter;                                       // VTK + .pvd output
    const TestCase* test_case = nullptr;
    std::string file_prefix;   // test case name, lower case with underscores

    // Runs on a uniform mesh go through the leaf engine too, with nothing refined (set before setup(); the command line sets it). Their files
    // are those of a uniform mesh: row-major states, .vtr snapshots. False: the separate uniform loops, which the tests still compare with.
    bool one_engine = false;
    static bool leaf_engine_takes(const SimParams& sp);                      // a uniform run the leaf engine can do
    bool on_leaves() const { return p.use_amr || (one_engine && leaf_engine_takes(p)); }
    bool flat() const { return cells && !p.use_amr; }                          // on leaves, none ever refined

    Field U;              // global conservative state (on leaves: only at the start and for the files of a uniform run)
    double t = 0.0;       // physical time [s]
    int start_step = 0;   // step to resume from

private:
    void solve_amr();
    // The entries of a checkpoint other than the state and the leaves: time, step, mesh size, snapshot index, format version.
    NpzArchive checkpoint_header(int step) const;
    // What an engine (uniform, uniform on MPI strips, adaptive) gives the time loop. run_loop owns what the engines share: the
    // output times, when a snapshot is due, the stop requests, max_steps and the wall time of the loop.
    struct LoopEngine {
        // Step number `step` from time t, not beyond `t_stop` (the next output time): the state, the solid reset, t and the stage
        // time. Returns the time step taken and the largest wave speed.
        std::function<StepResult(int step, double t_stop)> advance;
        // After step `step`: what the engine does every step, in its own order (remesh, monitor row, post-processing outputs).
        std::function<void(int step)> after_step;
        // A step where output is due: snapshot, checkpoint and the progress line; `wall` = seconds since the loop began.
        std::function<void(int step, const StepResult& r, double wall)> save;
        // Whether a stop was asked for (Ctrl+C or the STOP file). Collective on several ranks, so that all of them leave the loop
        // at the same step; empty = the flag of this process.
        std::function<bool()> stop_requested;
        // The state of this process's own cells, scanned (scan_states): run_loop's check that the solution is still a solution.
        std::function<StateScan(bool admissibility)> scan;
        // Section::Step of the profile covers the whole iteration (false: the engine times its own step).
        bool profile_iteration = true;
    };
    // How the time loop ended.
    struct LoopResult {
        int step = 0;                // last step taken
        double wall = 0.0;           // seconds spent in the loop
        bool interrupted = false;    // left on a stop request
        bool snapshot_due = false;   // the last step has no snapshot yet (or the run was interrupted): write one
        // Why the state at t_end is no solution (empty: it is one): the engine writes its snapshot and checkpoint, then throws this
        // instead of writing the final dump.
        std::string failure;
    };
    // The time loop from start_step (whose snapshot the engine wrote if it is step 0) to t_end, a stop request or max_steps.
    LoopResult run_loop(const LoopEngine& e);
    // Looks at the state after step `step`. A value that is not finite throws. A density or pressure that is not positive is a
    // warning while the run is not at t_end; at t_end it is returned as a message, for the engine to end with after its last
    // writes (empty: nothing to report).
    std::string check_state(const LoopEngine& e, int step, bool at_end) const;
    // The run record, <output folder>/run_record/case.toml (run_record_from<step> for a resumed run): the resolved run as a
    // case that runs again, headed by the solver's version, the ranks and threads and the FENICE_* switches. Rank 0, before the
    // time loop; a failure is a warning, never the end of a run.
    void write_run_record(int ranks, int first_step) const;
    // Initial state of the leaves of `m` at their centres: the initial condition of the case evaluated on the uniform mesh of
    // each leaf's level, or the hot-start field interpolated.
    void fill_cells(CellMesh& m) const;
    // {Fx, Fy, Mz} of the immersed body from the residual of the leaves (the definition of ibm_loads).
    std::array<double, 3> cell_loads(const CellMesh& m, const Field& R) const;
    std::unique_ptr<GridInterp2D> hot_interp_;   // hot-start field of an AMR run
    std::unique_ptr<GridInterp3D> hot_interp3_;  // the same on an octree (3-D)
    Field hot_src_;                              // the hot-start source at its own resolution (set by load_hot_start)
    int hot_src_nx_ = 0, hot_src_ny_ = 0, hot_src_nz_ = 1;   // its size (nx 0: none)
    bool share_resumed_ = false;                 // the AMR state came from the checkpoint straight into each rank's share
    // The time history at the level jumps (CellAdvance::time_history) in a checkpoint: the keys t_prev (per level, NaN without one) and
    // U_prev (per leaf, as U). ckpt_adv_: the stepper of the running solve_amr; resume_tp_ / resume_prev_: what load_checkpoint read
    // (per level: the time and the states by leaf key), handed to the stepper by restore_time_history before the first step.
    CellAdvance* ckpt_adv_ = nullptr;
    std::vector<double> resume_tp_;
    std::vector<std::unordered_map<uint64_t, State>> resume_prev_;
    std::vector<double> history_times() const;   // collective: a level's time where every rank has its history, else NaN
    void restore_time_history(CellAdvance& adv);
    double cell_speed_ = 0.0;                    // wave-speed bound the next AMR time step is taken from
    MemoryUsage mem_setup_, mem_init_;           // resident memory after setup and after the initial adaptation (AMR report)
    // FENICE_REPLICATED_REMESH=1: every rank keeps the whole AMR mesh (the storage before the distributed one)
    static bool replicated_storage();
    void print_halo_reach(const char* when) const;   // FENICE_HALO_REACH=1: CellParallel::halo_reach of the AMR mesh
    // Monitor CSV (rank 0): header on open, one row per call.
    std::FILE* open_monitor() const;
    // A file named STOP in the output folder asks for the same clean stop as Ctrl+C (checkpoint + .pvd); this works under MPI,
    // where mpiexec aborts the job on Ctrl+C. arm_stop_file removes a stale one at the start of the time loop, poll_stop_file
    // (once per step) turns a new one into g_stop_requested.
    void arm_stop_file() const;
    void poll_stop_file() const;
    // `loads`: {Fx, Fy, Mz} of the IBM body (adds Fx, Fy, Cd, Cl, Cm), nullptr without IBM.
    // `res`: the residual norms {rho, momentum, energy} (columns res_rho, res_mom, res_E): the root-mean-square over the fluid
    // cells (weighted by cell area / volume) of dU/dt, the right-hand side of the semi-discrete equations, per conserved quantity
    // (momentum: the magnitude of the vector). They tend to zero as a flow becomes steady; the GUI normalises them by the first row.
    void monitor_row(std::FILE* f, int step, const std::array<double, 3>& v, const std::array<double, 3>* loads,
                     const std::array<double, 3>& res) const;

    // Scratch buffers reused across residual evaluations
    FaceField UL_, UR_;   // the face states of the residual (the fused paths read the boundary faces only)
    Field F_;
    std::vector<State> Usaved_;   // states of the body cells while the ghost-wall forcing is applied in place
    struct InPlaceForcing;
    PaddedFrame frame_;     // 2-D viscous sweep: ghost ring of the padded state
    PaddedFrame3 frame3_;   // 3-D viscous sweep: ghost entries of the padded state
    Field perL_, perR_, perB_, perT_, perF_, perK_;   // wrap-around MUSCL halos of periodic axes
    Field ghL_, ghR_, ghB_, ghT_, ghF_, ghK_;         // ghost layers of the physical sides (boundary_order = 2)
    // positivity_fallback: the flagged cells of the stage being repaired (the residual then takes the two-pass path), the guard that
    // fills them (installed in the time scheme) and the totals printed at the end of the run
    std::vector<char> fb_cells_;
    bool fb_active_ = false;
    StageGuard fb_guard_;
    std::function<bool(bool)> fb_reduce_;   // MPI: the OR of the ranks' "the set grew" (every rank repeats the stage together); empty: serial
    long long fb_repairs_ = 0, fb_flagged_ = 0;
};

// "12.3s" or "m:ss".
std::string format_elapsed(double seconds);
// Print cpp/logo.txt. `colors`: 0 plain, 256 (xterm-256 palette) or 24 (24-bit
// colour) for a gold-to-oxblood gradient; see terminal_colors() in the fenice driver.
void print_logo(int colors = 0);

}   // namespace fv
