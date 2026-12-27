// Simulation parameters: a string key/value store (config file + CLI
// overrides) and its typed view.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace fv {

// String key/value store: parameters as read from the config file and the command line.
class Params {
public:
    // Set one parameter.
    void set(const std::string& key, const std::string& value) { values_[key] = value; }
    // Copy every entry of `other`, overriding existing keys.
    void merge(const Params& other);
    // True if `key` is set.
    bool has(const std::string& key) const { return values_.count(key) > 0; }

    // String value, or `def` when unset.
    std::string str(const std::string& key, const std::string& def = "") const;
    // Numeric value; throws if the value is not a number.
    double num(const std::string& key, double def = 0.0) const;
    // Integer value ("100" or "100.0").
    int integer(const std::string& key, int def = 0) const;
    // Boolean value: true/false, 1/0, yes/no, on/off (case-insensitive).
    bool flag(const std::string& key, bool def = false) const;

    // "key = value" lines; '#' starts a comment.  Throws on unreadable files.
    void load_file(const std::string& path);
    // "key=value" (CLI --set form).
    void set_assignment(const std::string& kv);

    // Every entry, sorted by key.
    const std::map<std::string, std::string>& values() const { return values_; }

private:
    std::map<std::string, std::string> values_;
};

// Folder that holds cases/ and results/: the nearest folder above the running executable with a cases/ folder and cpp/logo.txt (the
// repository, or an unpacked release), else the repository the solver was built from.
const std::string& project_root();

// The search behind project_root, starting from the path of an executable.
std::string find_project_root(const std::string& executable);

// One parameter: its key, the case-file section it is written in ("" = not in a file) and its baseline default (null = none).
struct ParamSpec {
    const char* key;
    const char* section;
    const char* default_value;
};

// Every parameter, in the order a case file writes them: the single source of the keys, their sections and their defaults.
const std::vector<ParamSpec>& parameter_table();

// Baseline defaults, applied before the test-case defaults (the defaults of `parameter_table`).
Params baseline_defaults();

// Typed view of the parameters.  Field names are the config keys; see the
// parameter reference above for meanings and defaults.
struct SimParams {
    std::string test_case;
    double Lx, Ly, Lz;   // Lz: 3-D only
    int nx, ny, nz;      // nz = 1: 2-D run
    std::string eos_type;
    double gamma, p_inf;
    std::string bc_xmin, bc_xmax, bc_ymin, bc_ymax;
    std::string bc_zmin, bc_zmax;   // z-min / z-max sides (3-D)
    std::string riemann_solver, time_scheme;
    double cfl, t_end;
    int save_interval;
    double write_interval_time;   // > 0: exact-time snapshots; 0: off
    double dt_max;                 // > 0: cap the time step; 0: off
    bool use_viscous;
    bool use_les = false;
    bool use_channel_wall_model = false;
    std::string les_model = "smagorinsky";
    std::string ibm_wall_model = "resolved";
    std::string turbulence_model = "none";   // none or sst
    double turbulence_intensity = 0.00052, turbulence_viscosity_ratio = 0.009;   // the free stream of the turbulence model
    bool sst() const { return turbulence_model == "sst"; }
    double mu, pr;
    double u_in, v_in, rho_in, p_out;
    double nrbc_sigma;   // non-reflecting outlet: relaxation of p towards p_out (0: none)
    double nrbc_beta;    // NRBC transverse weight in [0, 1] (1: LODI only); < 0: Mach number averaged over the side
    bool use_bodyforce;
    double gx, gy, gz;
    bool use_source;   // any of source_rho / source_mx / source_my / source_mz / source_E is not 0 (see SimParams::source)
    bool source_unsteady;   // a source expression uses the time `t`: it is evaluated at every stage time
    bool resume;
    bool use_mpi;
    std::string device, gpu_precision;   // where the time steps run (cpu, gpu); the numbers of the fluxes there (mixed, double)
    int n_cpus;
    bool use_ibm;
    std::string ibm_shape;                       // Cylinder, Sphere, Airfoil (ibm_file), NACA dddd or Surface (ibm_file)
    double ibm_radius, ibm_cx, ibm_cy, ibm_cz;   // (cx, cy): centre, or an airfoil's quarter chord; a surface: where its file's origin goes
    std::string ibm_file;        // Airfoil: Selig / Lednicer coordinate file; Surface: STL file (relative: to the case folder)
    double ibm_chord, ibm_aoa;   // airfoil chord (a surface: its reference length) and angle of attack [deg, nose up]
    double ibm_scale = 1.0, ibm_area = 0.0;   // a surface: metres per unit of its file, reference area of the coefficients (0: ibm_chord squared)
    // Whether the body is a triangulated surface (ibm_shape = Surface).
    bool ibm_surface() const;
    // The length of the Reynolds number and the coefficients: the chord (airfoil, surface) or the diameter.
    double ibm_length() const;
    // Prescribed motion of the body (provisional keys, constant velocities): translation (ibm_vx, ibm_vy) [m/s] and rotation ibm_omega
    // [rad/s] about (ibm_cx, ibm_cy), from the body's placement at t = 0. Zero everywhere: a static body.
    double ibm_vx = 0.0, ibm_vy = 0.0, ibm_vz = 0.0, ibm_omega = 0.0;
    double ibm_omega_x = 0.0, ibm_omega_y = 0.0;   // a sphere in 3-D also spins about x and y (ibm_omega is the z component)
    double ibm_omega_from = 0.0, ibm_omega_until = 0.0;   // the prescribed rotation runs from ibm_omega_from to ibm_omega_until (0: it never stops); the angle is held outside
    // A body driven by the flow (provisional keys): ibm_mass > 0 [kg per unit depth in 2-D] frees its translation; ibm_vx, ibm_vy are then its
    // initial velocity. Springs (stiffness ibm_stiff_*, [N/m per unit depth]) pull it back to its placement, dampers ibm_damp_* oppose its velocity.
    double ibm_mass = 0.0, ibm_stiff_x = 0.0, ibm_stiff_y = 0.0, ibm_stiff_z = 0.0, ibm_damp_x = 0.0, ibm_damp_y = 0.0, ibm_damp_z = 0.0;
    // Driven rotation (provisional keys): ibm_inertia > 0 [kg m^2 per unit depth in 2-D] frees the rotation about the pivot (ibm_cx, ibm_cy); ibm_omega is then
    // its initial angular velocity; ibm_stiff_theta, ibm_damp_theta [N m/rad, N m s/rad per unit depth] are a torsional spring and damper about the placement.
    double ibm_inertia = 0.0, ibm_stiff_theta = 0.0, ibm_damp_theta = 0.0;
    // A surface from a file: ibm_density > 0 [kg/m^3] frees its translation and its rotation; the mass, the centre of mass, about which it then turns,
    // and the inertia tensor follow from the shape.
    double ibm_density = 0.0;
    bool ibm_drives_translation() const { return ibm_mass > 0.0 || ibm_density > 0.0; }
    bool ibm_drives_rotation() const { return ibm_inertia > 0.0 || ibm_density > 0.0; }
    bool ibm_dynamic() const { return ibm_drives_translation() || ibm_drives_rotation(); }
    // The centre of mass of a body driven in translation and rotation, from its pivot (ibm_cx, ibm_cy) [m], in the body frame: for an airfoil x along the
    // chord toward the trailing edge and y normal to it (the frame turns with ibm_aoa), otherwise the axes of the mesh at the placement. ibm_cm_given:
    // both keys are set (2-D); a polygon that translates and turns needs them.
    double ibm_cm_x = 0.0, ibm_cm_y = 0.0;
    bool ibm_cm_given = false;
    bool ibm_cm_offset() const { return ibm_cm_x != 0.0 || ibm_cm_y != 0.0; }
    bool ibm_moving() const { return ibm_dynamic() || ibm_vx != 0.0 || ibm_vy != 0.0 || ibm_vz != 0.0 || ibm_omega != 0.0 || ibm_omega_x != 0.0 || ibm_omega_y != 0.0; }
    bool ibm_cut() const { return use_ibm; }   // an immersed body has the cut-cell wall (the only wall)
    double reynolds;             // > 0: sets mu = rho_in u_in L / reynolds (L: chord or diameter)
    std::string muscl_limiter;   // limiter of reconstruction = muscl
    double weno_epsilon = 1e-6;   // WENO smoothness-indicator regularisation, relative to the stencil data (eps = weno_epsilon * mean(c^2))
    bool positivity_fallback = false;   // WENO only (uniform mesh, serial): a stage that leaves a cell with density or pressure <= 0 is repeated with first-order faces around those cells
    int boundary_order = 2;   // 2 (default): physical-boundary faces are reconstructed through ghost layers; 1: they keep the first-order ghost states (always 1 with a first-order scheme)
    // Face reconstruction: none (default: first order, the cell states), muscl (limited, 2nd order) or weno5 (WENO5-Z)
    std::string reconstruction = "none";
    // True if the input set the retired key use_muscl (read as an alias of reconstruction; Simulation::setup prints a note)
    bool use_muscl_alias = false;
    // File-mesh viscous gradients use a linear or two-ring quadratic fit.
    std::string viscous_gradient = "linear";
    // Flux quadrature of the uniform mesh: midpoint (default: the flux of the face-averaged states) or fourth (point values and a
    // transverse correction, fourth order in space with weno5; reconstructs the conserved averages)
    std::string flux_quadrature = "midpoint";
    bool fourth_flux() const { return flux_quadrature == "fourth"; }
    // A reconstruction is used (anything but none): the second-order path
    bool reconstructs() const { return reconstruction != "none"; }
    double shock_blend = 0.2;   // > 0: faces whose pressure jump |pR - pL| / min(pL, pR) exceeds it blend HLLC toward HLL (0: off)
    bool use_hot_start;
    std::string hot_start_file;
    int hot_start_src_nx, hot_start_src_ny;
    bool use_amr;
    int amr_max_level;
    double amr_criterion = 0.1;             // relative variation of an indicator variable across a face that flags its two cells
    double amr_refine_threshold = 0.15;     // a leaf is refined when its smoothed indicator reaches this
    double amr_derefine_threshold = 0.10;   // four siblings are joined when the indicator of their parent is below this
    int amr_diffusion = 2;                  // smoothing iterations of the indicator
    int amr_refine_every, amr_init_levels;
    std::string amr_force_box;                       // "x0 x1 y0 y1": leaves overlapping this box stay at the finest level (empty: none)
    std::string amr_indicator = "density+velocity";   // variables of the indicator: density, velocity, pressure, joined by '+'

    // C++-only extras
    std::string output_root;   // parent of the per-case results folder
    std::string dump_state;    // optional .npz with the final state (regression tests)
    int max_steps;             // stop after this many steps (<= 0: unlimited)
    int monitor_interval;      // write volume averages to <case>_monitor.csv every N steps (0: off)
    std::string vtk_format;    // "binary" (inline base64, default) or "ascii" VTK data arrays
    Params source;             // the key/value parameters this view was built from (case-file expressions)

    // Parse and validate (positive mesh sizes and domain lengths).
    static SimParams from(const Params& p);
};

}   // namespace fv
