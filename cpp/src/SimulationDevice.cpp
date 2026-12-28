// A run with device = gpu: what the kernels of the graphics card cover, and the start of its time steps (DeviceFlow.cpp).
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

#include "DeviceFlow.hpp"
#include "fv/CellParallel.hpp"
#include "fv/Simulation.hpp"
#include "fv/Switches.hpp"

namespace fv {

namespace {

// Every parameter is in one of the two lists, so that a new one is refused until somebody has looked at it.
// The kernels follow these, or they do nothing to the time steps, or they belong to a switch of the second list.
const char* const kFollowed[] = {
    "test_case", "Lx", "Ly", "Lz", "nx", "ny", "nz", "eos_type", "gamma", "p_inf", "use_viscous", "mu", "reynolds", "pr", "use_bodyforce", "gx", "gy", "gz",
    "source_rho", "source_mx", "source_my", "source_mz", "source_E", "bc_xmin", "bc_xmax", "bc_ymin", "bc_ymax", "bc_zmin", "bc_zmax", "u_in", "v_in",
    "rho_in", "p_out", "u_in_table", "v_in_table", "rho_in_table", "p_out_table", "nrbc_sigma", "nrbc_beta", "riemann_solver", "reconstruction",
    "muscl_limiter", "weno_epsilon", "boundary_order", "time_scheme", "cfl", "shock_blend", "use_muscl", "t_end", "save_interval", "write_interval_time",
    "dt_max", "monitor_interval", "max_steps", "resume", "output_root", "dump_state", "vtk_format", "device", "gpu_precision", "use_hot_start",
    "use_amr", "hot_start_file", "hot_start_src_nx", "hot_start_src_ny", "n_cpus", "les_model", "turbulence_model", "turbulence_intensity", "turbulence_viscosity_ratio",
    // (the shape and the place of a body)
    "use_ibm", "ibm_shape", "ibm_radius", "ibm_cx", "ibm_cy", "ibm_cz", "ibm_file", "ibm_chord", "ibm_aoa", "ibm_scale", "ibm_area", "ibm_method", "ibm_curvature",
    "ibm_wall",
    // (of file meshes alone)
    "p0_in", "T0_in", "viscous_gradient"};
// The only value covered.
const std::pair<const char*, const char*> kFixed[] = {
    {"mesh_file", ""}, {"use_les", "false"}, {"use_channel_wall_model", "false"}, {"ibm_wall_model", "resolved"},
    {"flux_quadrature", "midpoint"}, {"positivity_fallback", "false"}, {"use_mpi", "false"}};
// Numbers that have to be zero, or not given: a body moves.
const char* const kZero[] = {"ibm_vx", "ibm_vy", "ibm_vz", "ibm_omega", "ibm_omega_x", "ibm_omega_y", "ibm_omega_from", "ibm_omega_until", "ibm_mass", "ibm_inertia",
                             "ibm_density", "ibm_cm_x", "ibm_cm_y", "ibm_stiff_x", "ibm_stiff_y", "ibm_stiff_z", "ibm_stiff_theta", "ibm_damp_x", "ibm_damp_y",
                             "ibm_damp_z", "ibm_damp_theta"};

// Below this Mach number the rounding of the fluxes in single precision comes near the error of the mesh (docs: guide/performance.md).
constexpr double kSlowMach = 0.03;

// The largest Mach number of the state and of the velocities given at the sides (0: a flow at rest).
double largest_mach(const Field& U, const EOS& eos, const BoundaryManager& sides, int count) {
    double mach = 0.0, least_c = 1e300;
    for (const State& u : U) {
        const State w = eos.cons_to_prim(u);
        const double c = eos.sound_speed(w[3], w[0]);
        least_c = std::min(least_c, c);
        mach = std::max(mach, std::sqrt(w[1] * w[1] + w[2] * w[2] + w[4] * w[4]) / c);
    }
    for (int s = 0; s < count; ++s) {
        const BCType type = sides.type(static_cast<Face>(s));
        if (type == BCType::MovingWall || type == BCType::VelInlet || type == BCType::MassflowInlet)
            mach = std::max(mach, std::hypot(sides.params().u_in, sides.params().v_in) / least_c);
    }
    return mach;
}

bool starts(const std::string& s, const char* with) { return s.rfind(with, 0) == 0; }

}   // namespace

std::string device_refusal(const SimParams& p) {
    const auto lower_case = [](std::string s) {
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    for (const auto& entry : p.source.values()) {
        const std::string& key = entry.first;
        const auto fixed = std::find_if(std::begin(kFixed), std::end(kFixed), [&](const auto& f) { return key == f.first; });
        if (fixed != std::end(kFixed)) {
            const std::string def = fixed->second;
            const bool flag = def == "false";
            if (flag ? p.source.flag(key) : lower_case(entry.second) != def) return key + " = " + entry.second;
            continue;
        }
        if (starts(key, "amr_") || (starts(key, "ibm_") && !p.use_ibm)) continue;   // (the leaves are chosen on the CPU)
        if (std::any_of(std::begin(kZero), std::end(kZero), [&](const char* k) { return key == k; })) {
            if (!entry.second.empty() && p.source.num(key, 0.0) != 0.0) return key + " = " + entry.second + " (a moving body)";
            continue;
        }
        if (std::none_of(std::begin(kFollowed), std::end(kFollowed), [&](const char* k) { return key == k; })) {
            // (a number a case names for its expressions is no parameter of the solver)
            const auto& table = parameter_table();
            if (std::any_of(table.begin(), table.end(), [&](const ParamSpec& s) { return key == s.key; })) return key;
        }
    }
    if (p.sst()) {
        const std::string model = "turbulence_model = " + p.turbulence_model;
        if (p.use_ibm && p.nz == 1) return model + " with a body in 2-D";
        const std::pair<const char*, const std::string*> sides[] = {{"bc_xmin", &p.bc_xmin}, {"bc_xmax", &p.bc_xmax}, {"bc_ymin", &p.bc_ymin},
                                                                    {"bc_ymax", &p.bc_ymax}, {"bc_zmin", &p.bc_zmin}, {"bc_zmax", &p.bc_zmax}};
        for (int s = 0; s < (p.nz > 1 ? 6 : 4); ++s)
            if (parse_bc(*sides[s].second) == BCType::NoSlip) return model + " with a no_slip side (" + sides[s].first + ")";
    }
    if (p.source_unsteady) return "a source that depends on time";
    if (std::min(p.nx, p.ny) < 3 || (p.nz > 1 && p.nz < 3)) return "a mesh with fewer than three cells along an axis";
    return "";
}

std::unique_ptr<DeviceFlow> Simulation::device_flow() {
    if (cell_comm.size > 1) throw std::invalid_argument("device = gpu runs in one process");
    std::unique_ptr<Device> device;
    if (switch_on("FENICE_GPU_ON_CPU")) {
        device = Device::host();
    } else {
        std::string why;
        device = Device::card(why);
        if (!device) throw std::runtime_error("device = gpu: " + why);
    }
    std::printf("[GPU] Time steps on %s, %s\n", device->name().c_str(),
                p.gpu_precision == "mixed" ? "fluxes in single precision, states and balances in double" : "all in double precision");
    const bool mixed = p.gpu_precision == "mixed";
    if (mixed && !gpu_pressure_) {   // (a resumed run has that of its checkpoint)
        double least = fluid.cons_to_prim(cells->U.front())[3];
        for (const State& u : cells->U) least = std::min(least, fluid.cons_to_prim(u)[3]);
        gpu_pressure_ = least;
    }
    if (const double mach = mixed ? largest_mach(cells->U, fluid, boundaries, cells->sides()) : 0.0; mach > 0.0 && mach < kSlowMach)
        std::printf("[WARNING] A slow flow: its largest Mach number at the start is %.2g. Below %g the rounding of the fluxes in single precision (gpu_precision = mixed)\n"
                    "          can come near the error of the mesh. Recommended: gpu_precision = double, or one run with it to compare.\n", mach, kSlowMach);
    const DeviceFlow::Run run{*cells, *cell_engine, fluid, riemann, muscl.get(), boundaries, ns.get(), body_force.get(),
                              p.use_source ? &cell_engine->source() : nullptr, *scheme, parse_time_scheme(p.time_scheme), mixed ? *gpu_pressure_ : 0.0, p.sst() ? &sst : nullptr};
    if (p.sst()) cell_engine->sst_prepare(*cells);
    auto flow = DeviceFlow::make(std::move(device), run, mixed);
    flow->before_stage = [this](double stage_time) { update_boundary_values(stage_time, boundaries); };
    flow->upload(cells->U);
    if (p.sst()) flow->upload_turbulence(cells->T);
    return flow;
}

}   // namespace fv
