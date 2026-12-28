// Simulation orchestrator.
#pragma once

#include <array>
#include <atomic>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <optional>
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

class DeviceFlow;

// Why the kernels of the graphics card do not cover this run (empty: they do): the first setting they do not follow.
std::string device_refusal(const SimParams& p);

// Owns every solver object of a run and drives the time loop.
class Simulation {
public:
    // Build mesh, EOS, BCs, schemes and optional physics from `params`.
    void setup(const SimParams& params, bool verbose = true);
    // Initial field: test-case initializer or hot start, IBM forcing, case BCs,
    // AMR seeding, and the checkpoint when resuming.
    void initialize_field();

    // The time loop, to t_end, a stop request or max_steps.
    void solve();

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
        const Field* T = nullptr;               // rho k and rho omega with the SST model (dump_final_state)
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
    bool body_on_y_side_ = false;   // a y side of the domain, its plane of symmetry, cuts the body (its loads: CutWall3::Options::load_pressure)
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
    SstModel sst;                                               // the turbulence model of the run (turbulence_model = sst)
    std::unique_ptr<ConstantBodyForce> body_force;              // optional source term
    RhsSourceTerms rhs_sources;                                  // ordered RHS contribution interface
    std::map<std::string, std::function<double(double)>> boundary_expressions_;
    std::map<std::string, std::vector<std::pair<double, double>>> boundary_tables_;
    void load_boundary_functions();
    void update_boundary_values(double stage_time, BoundaryManager& manager) const;
    std::unique_ptr<ImmersedBoundary> ibm;                      // optional obstacle, at its placement (the engine holds the one that moves)
    // Snapshot fields of a channel with the wall model, from the state row by row (empty without it).
    SnapshotScalars les_scalars(const Field& state) const;
    // The same from a state in row-major order, the body's cells (null: no body) and the wall's fields, already in `out`.
    void add_les_ratio(SnapshotScalars& out, const Field& state, const std::vector<char>* solid, double& bulk, double& mean_mass) const;
    // The wall's fields of an adaptive LES snapshot, a value per leaf held (collective on several ranks); empty without a body.
    SnapshotScalars les_scalars_leaves(CellFluxEngine& engine, const CellMesh& m) const;
    // Adds the wall's fields (n values each) to `out` and gives the function that writes a sample to a cell; q: the dynamic pressure of the skin friction.
    std::function<void(int, const CutWall3::WallSample&)> wall_fields(SnapshotScalars& out, size_t n, double q) const;
    std::function<ImmersedBoundary(const Mesh&)> ibm_factory;
    // A prescribed motion on an adaptive mesh: the pose the factory builds the body at (geo, the geometry of the last body update; the engine, the
    // band and every leaf classification follow it) and the pivot. Shared with the factory and the velocity function of the engine.
    struct MovingBodyState {
        ImmersedBoundary::BodyPose geo;
        double px = 0.0, py = 0.0, pz = 0.0;
    };
    std::shared_ptr<MovingBodyState> amr_body_;   // same body on the uniform mesh of any level
    std::unique_ptr<TimeScheme> scheme;                         // time integrator
    // The mesh of a Cartesian run, uniform or adaptive: its leaves, the engine that computes their residual, the indicator, and on several MPI
    // ranks the distribution of the leaves (CellParallel). `cells` is null for a file mesh.
    std::unique_ptr<CellMesh> cells;
    std::unique_ptr<CellFluxEngine> cell_engine;
    CellPhysics cell_physics;
    // The immersed body's part of the engine's physics, from the parameters: the body factory, the slip rule and the options of the
    // cut-cell wall (2-D and the octree's 3-D wall); nothing without use_ibm. Setup uses it, and so may a caller that builds its own engine.
    void fill_body_physics(CellPhysics& ph) const;
    // Whether a state has a density and a pressure (stiffened gas: p + p_inf) above zero: what positivity_fallback asks of every cell.
    bool admissible(const State& u) const;
    CellIndicator cell_indicator;
    std::unique_ptr<CellAdaptor> cell_adaptor;
    CellComm cell_comm;                       // rank and size (1 without MPI)
    std::unique_ptr<CellParallel> cell_par;   // non-null on several ranks
    VTKExporter exporter;                                       // VTK + .pvd output
    const TestCase* test_case = nullptr;
    std::string file_prefix;   // test case name, lower case with underscores

    // A run on a uniform mesh: leaves of one level, none ever refined; its files are row-major states and .vtr snapshots.
    bool flat() const { return cells && !p.use_amr; }

    Field U;              // global conservative state (a uniform run: only at the start and for the files; a file mesh: the cells of this rank)
    Field turbulence;     // with the SST model: rho k and rho omega (slots 0 and 1) of the same cells as U, for the files
    double t = 0.0;       // physical time [s]
    int start_step = 0;   // step to resume from

private:
    void solve_amr();
    // The entries of a checkpoint other than the state and the leaves: time, step, mesh size, snapshot index, format version.
    NpzArchive checkpoint_header(int step) const;
    // What an engine (Cartesian cells, file mesh) gives the time loop. run_loop owns what the engines share: the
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
    // What the fluxes in single precision count the pressure from: the least pressure at the start of the run, kept in its checkpoints.
    std::optional<double> gpu_pressure_;
    // The time steps of this run on the graphics card (device = gpu), with the state of the leaves at hand there.
    std::unique_ptr<DeviceFlow> device_flow();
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
    // k and omega of the leaves at the start: those of the checkpoint or the hot-start file, else the free stream's.
    void fill_turbulence();
    void free_stream_turbulence(CellMesh& m) const;
    // The SST model's snapshot fields of the leaves this rank holds (collective).
    SnapshotScalars sst_scalars_leaves() const;
    // The flow of the leaves, without the model's k and omega (fill_cells).
    void fill_flow(CellMesh& m) const;
    std::unique_ptr<GridInterp2D> hot_interp_turbulence_;   // rho k and rho omega of a hot-start file, for an adaptive run
    std::unique_ptr<GridInterp3D> hot_interp3_turbulence_;  // the same on an octree
    bool turbulence_read_ = false;                          // the checkpoint of an adaptive run gave them to its leaves
    // The SST model's snapshot fields, from the state and turbulence row by row on rank 0 (collective).
    void add_sst_fields(SnapshotScalars& out, const std::function<void(const Field&, Field&)>& to_rows) const;
    std::unique_ptr<GridInterp2D> hot_interp_;   // hot-start field of an AMR run
    std::unique_ptr<GridInterp3D> hot_interp3_;  // the same on an octree (3-D)
    Field hot_src_;                              // the hot-start source at its own resolution (set by load_hot_start): of a 2-D run its leaves
    std::unique_ptr<LeafIndex2D> hot_leaves_;    // where they lie
    Field hot_turbulence_;                       // rho k and rho omega of the source, on its leaves (hot_leaves_) or on the mesh of this run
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
};

// "12.3s" or "m:ss".
std::string format_elapsed(double seconds);
// Print cpp/logo.txt. `colors`: 0 plain, 256 (xterm-256 palette) or 24 (24-bit
// colour) for a gold-to-oxblood gradient; see terminal_colors() in the fenice driver.
void print_logo(int colors = 0);

}   // namespace fv
