#include "fv/Profile.hpp"
#include "fv/Switches.hpp"
#include "fv/Simulation.hpp"
#include "fv/ViscousBound.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "fv/Geometry.hpp"
#include "fv/SolutionMapping.hpp"

namespace fs = std::filesystem;

#include "DeviceFlow.hpp"
#include "SimulationInternal.hpp"
#include "SimulationPostprocess.hpp"

namespace fv {

using namespace sim_detail;

void Simulation::arm_stop_file() const {
    std::error_code ec;
    fs::remove(fs::path(exporter.output_dir()) / "STOP", ec);
}

void Simulation::poll_stop_file() const {
    std::error_code ec;
    if (!g_stop_requested.load() && fs::exists(fs::path(exporter.output_dir()) / "STOP", ec)) g_stop_requested = true;
}

std::FILE* Simulation::open_monitor() const {
    if (p.monitor_interval <= 0) return nullptr;
    const std::string path = (fs::path(exporter.output_dir()) / (file_prefix + "_monitor.csv")).string();
    std::FILE* f = std::fopen(path.c_str(), start_step > 0 ? "a" : "w");
    if (f && start_step == 0)
        std::fprintf(f, "step,t,mass,kinetic_energy,total_energy%s%s%s%s,res_rho,res_mom,res_E\n", p.use_ibm ? ",Fx,Fy,Cd,Cl,Cm" : "",
                     p.ibm_dynamic() ? (p.nz > 1 ? ",body_x,body_y,body_u,body_v,body_z,body_w" : ",body_x,body_y,body_u,body_v") : "",
                     p.ibm_drives_rotation() ? (body_3d() ? ",body_omega_x,body_omega_y,body_omega_z" : ",body_angle,body_omega") : "", p.ibm_density > 0.0 ? ",body_q0,body_q1,body_q2,body_q3" : "");
    return f;
}

void Simulation::monitor_row(std::FILE* f, int step, const std::array<double, 3>& v, const std::array<double, 3>* loads,
                             const std::array<double, 3>& res) const {
    if (!f) return;
    std::fprintf(f, "%d,%.10e,%.15e,%.15e,%.15e", step, t, v[0], v[1], v[2]);
    if (loads) {
        // Coefficients on q A (2-D: per unit depth, A = L; 3-D: L Lz, pi r^2 for a sphere, ibm_area or L^2 for a surface);
        // L = chord (airfoil, surface) or diameter; Cm about (ibm_cx, ibm_cy), nose-up positive
        const double L = p.ibm_length();
        const double A =
            !mesh.is3d()
                ? L
                : p.ibm_surface() ? (p.ibm_area > 0.0 ? p.ibm_area : L * L)
                : (lower(p.ibm_shape) == "sphere" ? 3.14159265358979323846 * p.ibm_radius * p.ibm_radius : L * mesh.Lz);
        const double qA = 0.5 * p.rho_in * p.u_in * p.u_in * A;
        const double Fx = (*loads)[0], Fy = (*loads)[1], Mz = (*loads)[2];
        std::fprintf(f, ",%.10e,%.10e,%.10e,%.10e,%.10e", Fx, Fy, qA > 0 ? Fx / qA : 0.0, qA > 0 ? Fy / qA : 0.0,
                     qA > 0 ? -Mz / (qA * L) : 0.0);
    }
    if (p.ibm_dynamic()) {   // at the end of the step
        std::fprintf(f, ",%.15e,%.15e,%.15e,%.15e", body_.x, body_.y, body_.u, body_.v);
        if (p.nz > 1) std::fprintf(f, ",%.15e,%.15e", body_.z, body_.w);
        if (p.ibm_drives_rotation()) {
            if (body_3d()) std::fprintf(f, ",%.15e,%.15e,%.15e", body_.omx, body_.omy, body_.om);
            else std::fprintf(f, ",%.15e,%.15e", body_.th, body_.om);
            if (p.ibm_density > 0.0) std::fprintf(f, ",%.15e,%.15e,%.15e,%.15e", body_.q[0], body_.q[1], body_.q[2], body_.q[3]);
        }
    }
    std::fprintf(f, ",%.10e,%.10e,%.10e\n", res[0], res[1], res[2]);
    std::fflush(f);
}

namespace {
// Sums of the squared residual per quantity and of the weights: {rho, momentum, energy, weight}; the norm is sqrt(sum / weight).
using ResSums = std::array<double, 4>;

inline void add_residual(ResSums& s, const State& r, double weight) {
    s[0] += r[0] * r[0] * weight;
    s[1] += (r[1] * r[1] + r[2] * r[2] + r[4] * r[4]) * weight;
    s[2] += r[3] * r[3] * weight;
    s[3] += weight;
}

inline std::array<double, 3> residual_norms(const ResSums& s) {
    if (!(s[3] > 0.0)) return {0.0, 0.0, 0.0};
    return {std::sqrt(s[0] / s[3]), std::sqrt(s[1] / s[3]), std::sqrt(s[2] / s[3])};
}
}   // namespace

// ---------------------------------------------------------------------------
// Time loop shared by the engines
// ---------------------------------------------------------------------------

namespace {
// Steps between two looks at the state. A value that is not finite does not go away, so looking here, before every output
// and at the end finds it; a look reads the whole state, so it is not made every step.
constexpr int kStateScanSteps = 50;
}   // namespace

std::string Simulation::check_state(const LoopEngine& e, int step, bool at_end) const {
    const StateScan s = e.scan(true);
    if (s.nonfinite == 0 && s.inadmissible == 0) return {};
    char msg[320];
    if (s.nonfinite > 0)
        std::snprintf(msg, sizeof msg,
                      "the solution diverged: at step %d (t = %.6g) %lld cell(s) hold a value that is not finite with %s: lower the "
                      "CFL number, or use a more robust scheme (reconstruction, time integrator) for this problem",
                      step, t, s.nonfinite, p.time_scheme.c_str());
    else
        std::snprintf(msg, sizeof msg, "at step %d (t = %.6g) %lld cell(s) have a density or pressure that is not positive with %s", step,
                      t, s.inadmissible, p.time_scheme.c_str());
    if (s.nonfinite > 0) throw std::runtime_error(msg);
    if (at_end) return msg;
    std::printf("[WARNING] %s; the run stopped before t_end\n", msg);
    return {};
}

Simulation::LoopResult Simulation::run_loop(const LoopEngine& e) {
    LoopResult out;
    int step = start_step;
    int last_snapshot_step = step == 0 ? 0 : -1;
    double next_write_time = next_time_output(t, p.write_interval_time);
    const auto t0 = Clock::now();
    while (t < p.t_end) {
        std::optional<ProfileScope> iteration;
        if (e.profile_iteration) iteration.emplace(Section::Step);
        const StepResult r = e.advance(step + 1, next_write_time);
        ++step;
        const bool time_output = reached_time_output(t, next_write_time, p.write_interval_time);
        if (time_output) next_write_time += p.write_interval_time;
        // a value that is not finite ends the run before anything more is written from this state
        if (!(t < p.t_end) || time_output || step % p.save_interval == 0 || step % kStateScanSteps == 0) {
            if (e.scan(false).nonfinite > 0) check_state(e, step, false);
        }
        e.after_step(step);

        if (step % p.save_interval == 0 || time_output) {
            e.save(step, r, seconds_since(t0));
            last_snapshot_step = step;
        }
        poll_stop_file();
        if (e.stop_requested ? e.stop_requested() : g_stop_requested.load()) {
            out.interrupted = true;
            break;
        }
        if (p.max_steps > 0 && step - start_step >= p.max_steps) break;
    }
    // the run is over, also one resumed at t_end with no step to take: is its state a solution?
    out.failure = check_state(e, step, !(t < p.t_end));
    out.wall = seconds_since(t0);
    out.step = step;
    out.snapshot_due = out.interrupted || last_snapshot_step != step;
    return out;
}

ImmersedBoundary::BodyPose Simulation::prescribed_pose(double t) const {
    ImmersedBoundary::BodyPose pose;
    pose.x = p.ibm_vx * t;
    pose.y = p.ibm_vy * t;
    pose.z = p.ibm_vz * t;
    pose.w = p.ibm_vz;
    double turning = t;   // for how long the body has turned
    pose.u = p.ibm_vx;
    pose.v = p.ibm_vy;
    pose.omega = p.ibm_omega;
    pose.omega_x = p.ibm_omega_x;
    pose.omega_y = p.ibm_omega_y;
    if (p.ibm_omega_from > 0.0 || p.ibm_omega_until > 0.0) {   // the rotation runs between two times and the angle is held outside (the pose is fixed during a step)
        const double t_off = p.ibm_omega_until > 0.0 ? p.ibm_omega_until : t;
        turning = std::min(std::max(t, p.ibm_omega_from), std::max(t_off, p.ibm_omega_from)) - p.ibm_omega_from;
        const bool on = t >= p.ibm_omega_from && (p.ibm_omega_until <= 0.0 || t < p.ibm_omega_until);
        pose.omega = on ? p.ibm_omega : 0.0;
        pose.omega_x = on ? p.ibm_omega_x : 0.0;
        pose.omega_y = on ? p.ibm_omega_y : 0.0;
    }
    pose.angle = p.ibm_omega * turning;
    if (p.ibm_surface()) pose.q = rotation_by({p.ibm_omega_x * turning, p.ibm_omega_y * turning, p.ibm_omega * turning});
    return pose;
}

ImmersedBoundary::BodyPose Simulation::body_pose(double t) const {
    if (!p.ibm_dynamic()) return prescribed_pose(t);
    ImmersedBoundary::BodyPose pose;
    pose.x = body_.x;
    pose.y = body_.y;
    pose.u = body_.u;
    pose.v = body_.v;
    pose.z = body_.z;
    pose.w = body_.w;
    pose.angle = body_.th;   // (zero unless the rotation is driven)
    pose.omega = body_.om;
    pose.omega_x = body_.omx;
    pose.omega_y = body_.omy;
    pose.q = body_.q;   // (no turn but for a surface with ibm_density)
    return pose;
}

std::array<double, 3> Simulation::body_velocity() const {
    return p.ibm_dynamic() ? std::array<double, 3>{body_.u, body_.v, body_.w} : std::array<double, 3>{p.ibm_vx, p.ibm_vy, p.ibm_vz};
}

std::array<double, 3> Simulation::coupled_accelerations(const BodyDynamics& b) const {
    const double c = std::cos(b.th), s = std::sin(b.th);
    const double rx = body_cm0_[0] * c - body_cm0_[1] * s, ry = body_cm0_[0] * s + body_cm0_[1] * c;   // pivot to centre of mass, now
    // forces on the body but its weight: the flow, and the springs and dampers at the pivot
    const double fx = b.fx - p.ibm_stiff_x * b.x - p.ibm_damp_x * b.u, fy = b.fy - p.ibm_stiff_y * b.y - p.ibm_damp_y * b.v;
    const double mp = b.mz - p.ibm_stiff_theta * b.th - p.ibm_damp_theta * b.om;   // the couples about the pivot
    const double icm = p.ibm_inertia - p.ibm_mass * (rx * rx + ry * ry);
    const double alpha = (mp - (rx * fy - ry * fx)) / icm;
    const double gx = body_force ? body_force->gx : 0.0, gy = body_force ? body_force->gy : 0.0;
    // a(pivot) = a(centre of mass) - alpha z x r + omega^2 r
    return {fx / p.ibm_mass + gx + alpha * ry + b.om * b.om * rx, fy / p.ibm_mass + gy - alpha * rx + b.om * b.om * ry, alpha};
}

bool Simulation::body_3d() const { return p.nz > 1 && (lower(p.ibm_shape) == "sphere" || p.ibm_surface()); }

void Simulation::advance_body(double dt) {
    BodyDynamics& b = body_;
    const bool coupled = p.ibm_cm_offset();   // (taken here: the rotation below moves th and om on)
    const std::array<double, 3> acc = coupled ? coupled_accelerations() : std::array<double, 3>{0.0, 0.0, 0.0};
    if (p.ibm_drives_rotation()) {   // the same second-order law: Adams-Bashforth for the angular velocity, trapezoid for the angle
        const bool ab = b.dt > 0.0 && dt <= 2.0 * b.dt;
        const double r = ab ? dt / b.dt : 0.0;
        const auto advance = [&](double om, double prev, double a) { return ab ? om + dt * ((1.0 + 0.5 * r) * a - 0.5 * r * prev) : om + dt * a; };
        if (p.ibm_density > 0.0) {   // the angular momentum by the same law, then the turn; the angular velocity follows from the two
            const std::array<double, 3> w = {b.omx, b.omy, b.om}, m = {b.mx, b.my, b.mz}, l0 = b.l;
            for (size_t d = 0; d < 3; ++d) {
                const double a = m[d] - p.ibm_damp_theta * w[d];
                b.l[d] = advance(l0[d], b.torque[d], a);
                b.torque[d] = a;
            }
            b.q = advance_turn(b.q, l0, b.l, dt, body_inv_inertia_);
            const std::array<double, 3> w1 = angular_velocity(b.q, b.l, body_inv_inertia_);
            b.omx = w1[0];
            b.omy = w1[1];
            b.om = w1[2];
        } else {
            const double a = coupled ? acc[2] : (b.mz - p.ibm_stiff_theta * b.th - p.ibm_damp_theta * b.om) / p.ibm_inertia;
            const double om1 = advance(b.om, b.aom, a);
            if (body_3d()) {   // a sphere (isotropic: no gyroscopic term): the three components, and no angle
                const double ax = (b.mx - p.ibm_damp_theta * b.omx) / p.ibm_inertia, ay = (b.my - p.ibm_damp_theta * b.omy) / p.ibm_inertia;
                const double omx1 = advance(b.omx, b.aomx, ax), omy1 = advance(b.omy, b.aomy, ay);
                b.omx = omx1;
                b.omy = omy1;
                b.aomx = ax;
                b.aomy = ay;
            } else {
                b.th += 0.5 * dt * (b.om + om1);
            }
            b.om = om1;
            b.aom = a;
        }
    }
    if (!p.ibm_drives_translation()) {   // a body pinned at its placement turns only
        b.dt = dt;
        b.captured = false;
        return;
    }
    const double gx = body_force ? body_force->gx : 0.0, gy = body_force ? body_force->gy : 0.0;
    const double ax = coupled ? acc[0] : (b.fx - p.ibm_stiff_x * b.x - p.ibm_damp_x * b.u) / p.ibm_mass + gx;
    const double ay = coupled ? acc[1] : (b.fy - p.ibm_stiff_y * b.y - p.ibm_damp_y * b.v) / p.ibm_mass + gy;
    const bool d3 = body_3d();   // the 2-D expressions are not touched (a body extruded along z takes them: x, y and the angle about z)
    const double gz = body_force && d3 ? body_force->gz : 0.0;
    const double az = d3 ? (b.fz - p.ibm_stiff_z * b.z - p.ibm_damp_z * b.w) / p.ibm_mass + gz : 0.0;
    double u1, v1, w1 = 0.0;
    // Adams-Bashforth 2 for a variable step: v1 = v + dt ((1 + r/2) a - r/2 a_prev), r = dt / dt_prev. A step that follows a much shorter one (a step
    // clamped to a time output) would multiply the change of the loads by a large r: it takes an Euler step instead (a smaller r is harmless).
    if (b.dt > 0.0 && dt <= 2.0 * b.dt) {
        const double r = dt / b.dt;
        u1 = b.u + dt * ((1.0 + 0.5 * r) * ax - 0.5 * r * b.ax);
        v1 = b.v + dt * ((1.0 + 0.5 * r) * ay - 0.5 * r * b.ay);
        if (d3) w1 = b.w + dt * ((1.0 + 0.5 * r) * az - 0.5 * r * b.az);
    } else {
        u1 = b.u + dt * ax;
        v1 = b.v + dt * ay;
        if (d3) w1 = b.w + dt * az;
    }
    b.x += 0.5 * dt * (b.u + u1);
    b.y += 0.5 * dt * (b.v + v1);
    b.u = u1;
    b.v = v1;
    b.ax = ax;
    b.ay = ay;
    if (d3) {
        b.z += 0.5 * dt * (b.w + w1);
        b.w = w1;
        b.az = az;
    }
    b.dt = dt;
    b.captured = false;
}

// ---------------------------------------------------------------------------
// Serial time loop
// ---------------------------------------------------------------------------

void Simulation::solve_unstructured() {
    auto& engine = *unstructured;
    const auto& centres = engine.grid.centre;
    const int n = engine.owned;
    const bool root = engine.ranks().rank == 0, distributed = engine.ranks().size > 1;
#ifdef FV_TRACE_CELL
    const int cell = FV_TRACE_CELL;
    if (distributed || cell >= n || p.reconstruction != "muscl" || p.use_viscous || p.use_source)
        throw std::invalid_argument("FV_TRACE_CELL needs a valid cell on one inviscid MUSCL rank without sources");
    std::ofstream stages;
    stages.exceptions(std::ios::badbit | std::ios::failbit);
    stages.open(fs::path(exporter.output_dir()) / "stages.csv");
    stages.precision(17);
    stages << "step,stage,time,cell,face,other,area,volume,p,p_other,p_inside,p_outside";
    for (const char* group : {"phi","adj_phi","U","flux","rhs"})
        for (int q = 0; q < kNVar; ++q) stages << ',' << group << q;
    stages << '\n';
    int trace_step = 0, stage = 0;
#endif
    Field source(p.use_source ? n : 0), all;
    const auto sample_source = [&](double time) {
        evaluate_source_points(mesh, p.source, time, centres.x.data(), centres.y.data(), n, source.data(),
                               engine.grid.dim == 3 ? centres.z.data() : nullptr);
    };
    if (p.use_source && !p.source_unsteady) sample_source(0.);
    const ResidualFn residual = [&](const Field& u, Field& rhs) {
        update_boundary_values(scheme->stage_time, boundaries);
        const double bound = engine.residual(u, rhs, fluid, riemann, boundaries.params());
#ifdef FV_TRACE_CELL
        ++stage;
        const auto& grid = engine.grid;
        for (int slot = grid.offsets[cell]; slot < grid.offsets[cell+1]; ++slot) {
            const int f = grid.faces[slot];
            const bool owner = grid.owner[f] == cell;
            const int other = owner ? grid.neighbour[f] : grid.owner[f];
            const double pl = fluid.cons_to_prim(engine.stage_left[f])[3];
            const double pr = fluid.cons_to_prim(engine.stage_right[f])[3];
            stages << trace_step << ',' << stage << ',' << scheme->stage_time << ',' << cell << ',' << f
                   << ',' << other << ',' << grid.area[f] << ',' << grid.volume[cell]
                   << ',' << fluid.cons_to_prim(u[cell])[3]
                   << ',' << fluid.cons_to_prim(other < 0 ? engine.ghost[f] : u[other])[3]
                   << ',' << (owner ? pl : pr) << ',' << (owner ? pr : pl);
            for (double v : engine.stage_phi[cell]) stages << ',' << v;
            for (double v : other < 0 ? State{} : engine.stage_phi[other]) stages << ',' << v;
            for (double v : u[cell]) stages << ',' << v;
            for (double v : engine.flux[f]) stages << ',' << (owner ? v : -v);
            for (double v : rhs[cell]) stages << ',' << v;
            stages << '\n';
        }
#endif
        if (p.use_source) {
            ProfileScope scope(Section::Source);
            if (p.source_unsteady) sample_source(scheme->stage_time);
#pragma omp parallel for schedule(static) if(n >= kOmpMinWork)
            for (int i = 0; i < n; ++i)
                for (int q = 0; q < kNVar; ++q) rhs[i][q] += source[i][q];
        }
        return bound;
    };
    LoopEngine loop;
    loop.advance = [&](int step, double stop) {
#ifdef FV_TRACE_CELL
        trace_step = step;
        stage = 0;
#endif
        auto result = scheme->step(U, residual, 1., t, std::min(p.t_end, stop), p.dt_max);
        check_progress(t, result.dt, result.s_max, step, p.time_scheme.c_str());
        t += result.dt;
        return result;
    };
    loop.after_step = [](int) {};
    // A stop (STOP file, interrupt) seen by any rank stops all of them at the same step.
    if (distributed)
        loop.stop_requested = [&] { return engine.ranks().allreduce_max(g_stop_requested.load() ? 1.0 : 0.0) > 0.0; };
    // Rank 0 writes the gathered field: the files of a distributed run are those of a serial one.
    std::string mesh_header;
    auto snapshot = [&](int step) {
        ProfileScope scope(Section::Snapshot);
        engine.gather(U, all);
        if (!root) return;
        const auto name = file_prefix + "_" + std::to_string(step) + ".vtu";
        const bool binary = p.vtk_format != "ascii";
        if (mesh_header.empty()) mesh_header = unstructured_header(engine.whole(), binary);
        write_unstructured((fs::path(exporter.output_dir()) / name).string(), mesh_header, all, fluid, binary);
    };
    loop.save = [&](int step, const StepResult&, double) {
        snapshot(step);
        ProfileScope scope(Section::Checkpoint);
        if (!root) return;
        engine.save(checkpoint_path(), all, t, step);
        std::printf("Step %05d | t = %.10g\n", step, t);
    };
    loop.scan = [&](bool admissibility) {   // the cells this rank owns
        StateScan s;
        scan_states(fluid, U.data(), 0, n, admissibility, nullptr, s);
        if (distributed) {   // the counts of the whole mesh: every rank sees the same
            s.nonfinite = static_cast<long long>(engine.ranks().allreduce_sum(static_cast<double>(s.nonfinite)));
            s.inadmissible = static_cast<long long>(engine.ranks().allreduce_sum(static_cast<double>(s.inadmissible)));
        }
        return s;
    };
    if (!start_step) snapshot(0);
    profile_reset();
    const auto result = run_loop(loop);
    if (result.snapshot_due || result.step == 0) loop.save(result.step, StepResult{}, result.wall);
    if (!result.failure.empty()) {
        if (distributed) engine.ranks().allreduce_sum(0.0);   // rank 0 has written: every rank now ends with the error
        throw std::runtime_error(result.failure);
    }
    if (distributed) {   // the dump holds the whole field, written by rank 0
        engine.gather(U, all);
        if (root) {
            U.swap(all);
            dump_final_state(result.step);
            U.swap(all);
        }
    } else {
        dump_final_state(result.step);
    }
    if (profile_enabled() && root) print_profile(stdout, profile_values(), 1);
}

void Simulation::solve() {
    if (unstructured) {
        if (unstructured->ranks().rank == 0) write_run_record(unstructured->ranks().size, start_step);
        return solve_unstructured();
    }
    if (cell_comm.rank == 0) write_run_record(cell_comm.size, start_step);
    std::printf("=== TIME-MARCHING  (t_end = %g s) ===\n", p.t_end);
    std::fflush(stdout);
    solve_amr();
}

void Simulation::solve_amr() {
    CellMesh& cm = *cells;
    CellFluxEngine& eng = *cell_engine;
    const int nranks = cell_comm.size, rank = cell_comm.rank;
    const bool root = rank == 0;
    CellAdvance adv(cm, eng, *scheme);
    if (cell_par) adv.par = cell_par.get();
    // the checkpoints write the stepper's time history at the level jumps (no dangling pointer once solve_amr returns)
    struct HistoryLink {
        CellAdvance*& slot;
        ~HistoryLink() { slot = nullptr; }
    } history_link{ckpt_adv_};
    ckpt_adv_ = &adv;
    if (p.positivity_fallback) {
        adv.enable_positivity_fallback([this](const State& u) { return admissible(u); });
    }
    adv.stage_hook = [this](int, double stage_time) { update_boundary_values(stage_time, boundaries); };
    // each rank keeps only its leaves and their halo (CellParallel::localize), unless FENICE_REPLICATED_REMESH=1
    const bool local_run = cell_par && cell_par->localized();
    eng.forced_in_place = flat();
    eng.residual_by_leaf = flat() && local_run;
    // the leaves of the whole mesh and their state (collective; a localized run gives them to rank 0 only, the one that writes)
    std::vector<int> g_level, g_ci, g_cj, g_ck;
    Field g_U;
    const bool octree = cm.dim == 3;
    // the time steps on the graphics card: the state lives there, and whoever reads the mesh's copy asks for it first
    std::unique_ptr<DeviceFlow> card;
    const bool spoil = p.device == "gpu" && switch_on("FENICE_GPU_ON_CPU");   // (a read of the mesh's copy without to_host shows)
    bool card_ahead = false;   // the card has made steps since the mesh got its copy
    const auto to_host = [&] {
        if (card_ahead) {
            card->download(cm.U);
            if (p.sst()) card->download_turbulence(cm.T);
        }
        card_ahead = false;
    };
    bool history_ahead = false;   // the same of the time history at the level jumps, which only a checkpoint and a change of the leaves read
    const auto history_to_host = [&] {
        if (!history_ahead) return;
        history_ahead = false;
        for (int l = 0; l <= cm.max_level; ++l) {
            double t_prev = 0.0;
            Field P;
            if (card->history(l, t_prev, P)) adv.set_time_history(l, t_prev, std::move(P));
            else adv.forget_time_history(l);
        }
    };
    const auto history_to_card = [&] {
        for (int l = 0; l <= cm.max_level; ++l) {
            double t_prev = 0.0;
            const Field* P = nullptr;
            if (adv.time_history(l, t_prev, P)) card->set_history(l, t_prev, *P);
        }
    };
    size_t lent = 0;   // bytes the card keeps in the computer's memory (said when it begins, and when it has doubled)
    const auto say_lent = [&](int st) {
        const size_t now = card->memory().lent;
        if (now == 0 || now < 2 * lent) return;
        lent = now;
        std::printf("[WARNING] The run does not fit on the graphics card: %.0f MB of it are kept in the computer's memory from step %d on, and the steps take longer\n", now * 1e-6, st);
        std::fflush(stdout);
    };
    const auto leaves = [&]() -> LeafArrays {
        to_host();
        if (local_run) {
            cell_par->collect(g_level, g_ci, g_cj, g_ck, g_U, true);   // rank 0 only: it alone writes
            return {&g_level, &g_ci, &g_cj, &g_U, octree ? &g_ck : nullptr};
        }
        if (cell_par) cell_par->gather_state();
        return {&cm.level, &cm.ci, &cm.cj, &cm.U, octree ? &cm.ck : nullptr};
    };
    // A uniform run (nothing refines): its files hold the cells row by row. `from` = the leaves of the whole mesh in their order (rank 0).
    const bool uniform = flat();
    const auto by_rows = [&](const LeafArrays& lf, const Field& from, Field& to) {
        const int n = mesh.num_cells();
        if (static_cast<int>(from.size()) != n) throw std::logic_error("a uniform run's leaves are not the cells of its mesh");
        to.resize(from.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int q = 0; q < n; ++q) {
            const size_t c = static_cast<size_t>(q);
            to[static_cast<size_t>(mesh.cell((*lf.ci)[c], (*lf.cj)[c], lf.ck ? (*lf.ck)[c] : 0))] = from[c];
        }
    };
    int rows_step = -1;   // the step whose state U holds (rank 0)
    const auto gather_rows = [&](int st) {   // (collective)
        if (rows_step == st) return;
        rows_step = st;
        const LeafArrays lf = leaves();
        if (root) by_rows(lf, *lf.U, U);
        if (p.sst()) {
            Field all;
            if (cell_par) cell_par->collect_field(cm.T, all, true);
            if (root) by_rows(lf, cell_par ? all : cm.T, turbulence);
        }
    };
    std::unique_ptr<PostprocessWriter> post;
    if (root) post = std::make_unique<PostprocessWriter>(*test_case, exporter.output_dir(), file_prefix, start_step);
    const auto post_state = [&](int st, bool force, bool reset_average, bool emit) {
        if ((!force && !amr_postprocess_state_due(*test_case, st)) ||
            (force && test_case->probes.empty() && test_case->samples.empty() && test_case->averages.empty()))
            return;
        if (!emit && test_case->averages.empty()) {
            if (root) post->skip_step(st);
            return;
        }
        if (uniform) {
            gather_rows(st);
            if (!root) return;
            if (emit) post->write_uniform(mesh, fluid, U, st, t, force);
            else post->skip_step(st);
            if (post->has_averages()) post->observe_averages(st, t, volume_primitive_means(fluid, mesh, U), force, emit);
            return;
        }
        const LeafArrays lf = leaves();
        if (!root) return;
        if (emit) post->write_amr(cm, fluid, *lf.level, *lf.ci, *lf.cj, *lf.U, st, t, force, lf.ck);
        else post->skip_step(st);
        if (post->has_averages()) {
            const std::array<double, 5> means = volume_primitive_means(fluid, cm, *lf.level, *lf.U);
            if (reset_average) post->reset_averages(t, means);
            post->observe_averages(st, t, means, force, emit);
        }
    };
    // number of leaves of the whole mesh (collective)
    const auto total_leaves = [&]() {
        double n = 0.0;
        for (int l = 0; l <= cm.max_level; ++l) n += eng.owned_end(l) - eng.owned_begin(l);
        return static_cast<int>(cell_par ? cell_par->reduce_sum(n) : n);
    };
    // largest wave speed of the leaves of the whole mesh (collective), from the forced state of the leaves a rank holds
    const auto wave_speed = [&]() {
        eng.force_state(cm, cm.U);
        const double s = eng.wave_speed(cm, cm.U);
        return cell_par ? cell_par->reduce_max(s) : s;
    };

    Field R;
    // wave-speed bound the time step is taken from, one step old (a restart reads it from the checkpoint)
    // (a uniform run takes each step from that step's own first stage)
    double S = uniform || start_step > 0 ? cell_speed_ : (local_run || !eng.cut_wall() ? wave_speed() : eng.residual(cm, cm.U, R));
    cell_speed_ = S;
    int step = start_step;

    // Every rank writes the leaves it owns (the whole mesh on one rank)
    const auto export_state = [&](int st) {
        if (uniform) {
            SnapshotScalars wall = les_scalars_leaves(eng, cm), out;   // of the leaves this rank holds
            gather_rows(st);
            if (root && p.use_channel_wall_model) out = les_scalars(U);
            if (p.sst())
                add_sst_fields(out, [&](const Field& mine, Field& rows) {
                    Field all;
                    if (cell_par) cell_par->collect_field(mine, all, true);
                    if (root) by_rows({nullptr, local_run ? &g_ci : &cm.ci, local_run ? &g_cj : &cm.cj, nullptr, !octree ? nullptr : local_run ? &g_ck : &cm.ck}, cell_par ? all : mine, rows);
                });
            if (p.use_les && eng.cut_wall3()) {
                std::vector<std::string> names;
                for (const auto& entry : wall) names.push_back(entry.first);
                // five fields at a time, the body's cells first
                std::vector<char> in_body;
                for (size_t first = 0; first < names.size() + 1; first += kNVar) {
                    Field mine(static_cast<size_t>(cm.num_leaves())), all, rows;
                    const size_t count = std::min<size_t>(kNVar, names.size() + 1 - first);
                    for (size_t v = 0; v < count; ++v)
                        for (size_t c = 0; c < mine.size(); ++c)
                            mine[c][v] = first + v == 0 ? static_cast<double>(eng.solid()[c]) : static_cast<double>(wall.at(names[first + v - 1])[c]);
                    if (cell_par) cell_par->collect_field(mine, all, true);
                    else all.swap(mine);
                    if (!root) continue;
                    by_rows({local_run ? &g_level : &cm.level, local_run ? &g_ci : &cm.ci, local_run ? &g_cj : &cm.cj, nullptr, local_run ? &g_ck : &cm.ck}, all, rows);
                    for (size_t v = 0; v < count; ++v) {
                        if (first + v == 0) {
                            for (const State& s : rows) in_body.push_back(s[0] != 0.0 ? 1 : 0);
                            continue;
                        }
                        auto& to = out[names[first + v - 1]];
                        for (const State& s : rows) to.push_back(static_cast<typename std::decay_t<decltype(to)>::value_type>(s[v]));
                    }
                }
                double bulk = 0.0, mean_mass = 0.0;
                if (root) add_les_ratio(out, U, &in_body, bulk, mean_mass);
            }
            if (root) exporter.export_vtr(file_prefix, fluid, U, mesh, t, st, out);
            return;
        }
        to_host();
        std::vector<int> owned;
        for (int l = 0; l <= cm.max_level; ++l)
            for (int c = eng.owned_begin(l); c < eng.owned_end(l); ++c) owned.push_back(c);
        exporter.export_cells(file_prefix, fluid, cm, owned, t, st, rank, nranks, [&] {
            if (cell_par) cell_par->reduce_max(0.0);   // a barrier
        }, p.sst() ? sst_scalars_leaves() : les_scalars_leaves(eng, cm));
    };

    // Monitor: area-weighted means over the leaves and the IBM loads. Every rank sums its owned leaves in leaf order and the
    // partial sums are added over the ranks (collective): one rank gives the serial bits, several agree with it to roundoff.
    std::FILE* mon = root ? open_monitor() : nullptr;
    arm_stop_file();
    const bool monitoring = p.monitor_interval > 0;
    // R of the current state of the leaves this rank owns (collective on several ranks): one evaluation of the whole mesh, no subcycling
    // and its largest wave speed on this rank.
    // (`first`: the leaf of its first entry)
    const auto residual_of_state = [&](Field& Rl, int& first) {
        first = 0;
        if (uniform) {   // one level: a stage of a step
            if (!eng.residual_by_leaf) first = eng.owned_begin(0);
            const double speed = eng.compute_level_fluxes(cm, cm.U, 0, &Rl);
            eng.gather_level(cm, 0, true, Rl);
            return speed;
        }
        if (!cell_par) return eng.residual(cm, cm.U, Rl);
        double speed = 0.0;
        // the partitioned engine: the fluxes of each level, the coarse-fine ones handed to the coarse owners through the
        // registers (set to the flux itself, as a weight 1 gives), then R of the owned leaves
        Field Rown(static_cast<size_t>(cm.num_leaves()));
        std::vector<Field> Rlevel(static_cast<size_t>(cm.max_level) + 1);   // (the residual of the leaves in the blocks, from the flux pass to the gather)
        eng.force_state(cm, cm.U);   // as the first pass of a step does
        for (int l = 0; l <= cm.max_level; ++l) {
            if (!cell_par->level_present(l)) continue;
            speed = std::max(speed, eng.compute_level_fluxes(cm, cm.U, l, &Rlevel[static_cast<size_t>(l)]));
            if (l == 0) continue;
            eng.clear_registers(cm, l);
            eng.accumulate_registers(cm, l, 1.0);
            cell_par->exchange_registers(l);
        }
        for (int l = 0; l <= cm.max_level; ++l) {
            if (!cell_par->level_present(l)) continue;
            Field& Ro = Rlevel[static_cast<size_t>(l)];
            eng.gather_level(cm, l, true, Ro);
            std::copy(Ro.begin(), Ro.end(), Rown.begin() + eng.owned_begin(l));
        }
        Rl.swap(Rown);
        return speed;
    };
    // a uniform run: the residual of the monitor row is the first stage of the next step (not with a moving wall, which is remade before it)
    // (nor with the SST model: k and omega need the engine's own last pass)
    const bool hand_over = uniform && !amr_body_ && !p.sst() && p.device == "cpu";
    const double to_monitor = uniform ? 1.0 : mesh.cell_volume();   // (an adaptive run's averages carry the volume of a base cell: IO.md)
    const bool cut = eng.cut_wall();   // the cut-cell wall: fluid-fraction weighted inventory, the wall's own loads
    Field row_R;   // (kept between the rows)
    const auto row = [&](int st, bool write_monitor, bool write_force, bool force_final) {
        to_host();
        scheme->stage_time = t;
        eng.stage_time = t;
        update_boundary_values(t, boundaries);
        std::array<double, 3> loads{};
        int first = 0;
        double speed = residual_of_state(row_R, first);
        if (cut) loads = eng.cut_loads();   // the wall pressures (and shear) of this residual, summed over the wall (every rank: the whole wall)
        if (write_force && root) post->write_forces(st, t, loads, mesh, force_final);
        // Mass, kinetic energy, total energy, volume, and the squares of the residual: runs of leaves, each with compensated sums (a plain sum of
        // 1e5 nearly equal leaves is off by up to 1e-12, which reads as a drift of a conserved mass), added in their order.
        struct Sums {
            double v[4] = {0.0, 0.0, 0.0, 0.0}, carry[4] = {0.0, 0.0, 0.0, 0.0};
            ResSums res{};
            void add(int q, double x) {
                const double y = x - carry[q], z = v[q] + y;
                carry[q] = (z - v[q]) - y;
                v[q] = z;
            }
        };
        constexpr int run = 4096;
        const std::vector<char>& solid = eng.solid();
        Sums all;
        for (int l = 0; l <= cm.max_level; ++l) {
            const int b = eng.owned_begin(l), e = eng.owned_end(l), runs = (e - b + run - 1) / run;
            std::vector<Sums> part(static_cast<size_t>(runs));
            const double a = e > b ? cm.volume(b) : 0.0;   // (the area in 2-D)
#pragma omp parallel for schedule(static) if (e - b >= kOmpMinWork)
            for (int k = 0; k < runs; ++k) {
                Sums s;
                for (int c = b + k * run; c < std::min(e, b + (k + 1) * run); ++c) {
                    const State& u = cm.U[static_cast<size_t>(c)];
                    s.add(3, a);
                    if (!p.use_ibm || !solid[static_cast<size_t>(c)]) add_residual(s.res, row_R[static_cast<size_t>(c - first)], a);
                    // the cut-cell wall: the inventory it conserves, each leaf weighted by its fluid fraction (the body's leaves count zero)
                    const double af = cut ? a * eng.fluid_fraction(cm, c) : a;
                    if (cut && af == 0.0) continue;
                    s.add(0, u[0] * af);
                    s.add(1, 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / u[0] * af);
                    s.add(2, u[3] * af);
                }
                part[static_cast<size_t>(k)] = s;
            }
            for (const Sums& s : part)
                for (int q = 0; q < 4; ++q) {
                    all.add(q, s.v[q]);
                    all.add(q, -s.carry[q]);
                    all.res[static_cast<size_t>(q)] += s.res[static_cast<size_t>(q)];
                }
        }
        double* const sums = all.v;
        ResSums& rs = all.res;
        if (hand_over) {
            if (cell_par) speed = cell_par->reduce_max(speed);
            adv.offer_first_residual(row_R, speed);
        }
        if (cell_par) {
            for (double& v : all.v) v = cell_par->reduce_sum(v);
            for (double& v : rs) v = cell_par->reduce_sum(v);
        }
        if (write_monitor)
            monitor_row(mon, st, {sums[0] / sums[3] * to_monitor, sums[1] / sums[3] * to_monitor, sums[2] / sums[3] * to_monitor},
                        p.use_ibm ? &loads : nullptr, residual_norms(rs));
    };

    if (step == 0) export_state(step);
    post_state(step, step == 0, false, step == 0);
    if (monitoring && step == 0) row(step, true, postprocess_force_due(*test_case, step), false);
    else if (step == 0 && postprocess_force_due(*test_case, step)) row(step, false, true, false);

    double remesh_wall = 0.0, t_gather = 0.0, t_speed = 0.0, t_partition = 0.0;
    LoopEngine engine;
    engine.profile_iteration = false;   // Section::Step is the advance alone: the remesh and the output have their own sections
    // A prescribed motion: the body is built again at the pose of the moment each time it has moved a quarter of a finest cell (option 2 of the
    // plan): the factory, the engine's classification of the leaves and its ghost table, the band, and a remesh that builds the engine (and, on
    // several ranks, the shares) again whether or not a leaf changes; the indicator is left to the scheduled remeshes (only the band moves with
    // the body). The pose is fixed during a step.
    const bool moving = amr_body_ != nullptr;
    const bool dynamic = moving && p.ibm_dynamic();
    const double h_fine = octree ? std::min(std::min(cm.dx(cm.max_level), cm.dy(cm.max_level)), cm.dz(cm.max_level))
                                 : std::min(cm.dx(cm.max_level), cm.dy(cm.max_level));
    // A moving cut-cell wall: the wall follows the body after every finest substep (CellFluxEngine::cut_move, at the pose of the substep's
    // end); the body band, kCutMoveSlack finest cells wider, is remeshed round the body's pose at the start of a coarse step when the cells the
    // wall reads, dilated by one finest cell (the travel of a coarse step), are not all finest leaves (the leaves and the pose decide: a resume
    // decides the same).
    const bool cut_moving = moving && eng.cut_moving();
    int cut_band_remeshes = 0, block_changes = 0;
    // A body driven by the flow: its law is advanced after every finest substep over that substep, from the cut-cell wall's loads of the substep's
    // first stage (the wall lies wholly on the finest level; every rank holds the same loads), then the wall moves to the new pose: the uniform
    // mesh's coupling at the finest step.
    int cut_sub = 0, cut_nsub = 1;
    if (cut_moving)
        adv.finest_moved = [&](double t_end, double dt_sub) {
            if (dynamic) {
                const std::array<double, 6>& l = eng.cut_substep_loads();
                body_.fx = l[0];
                body_.fy = l[1];
                if (octree) {   // a sphere: the whole force and moment about its centre
                    body_.fz = l[2];
                    body_.mx = l[3];
                    body_.my = l[4];
                    body_.mz = l[5];
                } else {
                    body_.mz = l[2];
                }
                body_.captured = true;
                advance_body(dt_sub);
                ++cut_sub;
            }
            amr_body_->geo = body_pose(t_end);
            eng.cut_move(cm, cm.U, dt_sub, scheme->stage_weights(), p.sst() ? &cm.T : nullptr);
        };
    const auto follow_blocks = [&] { return local_run ? cell_par->follow_body() : cell_adaptor->follow_body(); };   // (collective)
    const auto place_body = [&] {   // the band round the body's pose (the wall moves after every finest substep: finest_moved)
        const auto r0 = Clock::now();
        if (eng.cut_band_holds(cm)) {   // the same leaves: only their regular blocks may have to give way
            if (!follow_blocks()) return;
            ++block_changes;
            adv.follow_mesh();   // (the wave-speed bound stays: it belongs to the leaves and their states)
            remesh_wall += seconds_since(r0);
            profile_add(Section::Remesh, seconds_since(r0));
            return;
        }
        cell_adaptor->body_changed();   // the band round the pose of the moment
        if (local_run) {
            cell_par->remesh(*cell_adaptor, true, false);
        } else {
            if (cell_par) cell_par->gather_state();
            cell_adaptor->remesh(true, false);
            if (cell_par) cell_par->partition();
        }
        if (!eng.cut_band_holds(cm) || !eng.cut_ready()) throw std::runtime_error("The body band of the moving cut-cell wall could not follow the body");
        ++cut_band_remeshes;
        if (follow_blocks()) ++block_changes;   // (the band remesh may leave the leaves as they were)
        adv.follow_mesh();
        S = wave_speed();
        cell_speed_ = S;
        remesh_wall += seconds_since(r0);
        profile_add(Section::Remesh, seconds_since(r0));
    };
    engine.advance = [&](int st, double t_stop) {
        if (moving) place_body();
        // the time-step length of the base mesh: min(dx, dy) in 2-D, 2 / sum 1/h in 3-D (Simulation::dt_length)
        const double h0 = octree ? step_length_3d(cm.dx(0), cm.dy(0), cm.dz(0)) : step_length_2d(cm.dx(0), cm.dy(0));
        double dt = std::min(scheme->cfl * h0 / std::max(S, 1e-10), p.t_end - t);
        if (p.dt_max > 0.0) dt = std::min(dt, p.dt_max);
        dt = std::min(dt, t_stop - t);
        if (cut_moving && dynamic) {   // (the law is advanced by the finest substeps)
            cut_sub = 0;
            cut_nsub = 1 << cm.max_level;
        }
        if (cm.max_level == 0) {   // nothing can refine: the CFL step from its own first stage
            ProfileScope ps(Section::Step);
            const double t_max = std::min(p.t_end, t_stop);
            const StepResult r = card ? card->step(dt_length, t, t_max, p.dt_max) : adv.step_cfl(dt_length, t, t_max, p.dt_max);
            dt = r.dt;
            S = r.s_max;
        } else {
            ProfileScope ps(Section::Step);
            S = card ? card->advance(dt, t) : adv.step(dt, t);
            history_ahead = card != nullptr;
        }
        card_ahead = card != nullptr;
        if (spoil) {
            std::fill(cm.U.begin(), cm.U.end(), State{NAN, NAN, NAN, NAN, NAN});
            std::fill(cm.T.begin(), cm.T.end(), State{NAN, NAN, NAN, NAN, NAN});
            for (int l = 0; l <= cm.max_level; ++l) adv.forget_time_history(l);
        }
        if (cut_moving && dynamic && cut_sub != cut_nsub) throw std::logic_error("the moving cut-cell wall missed a finest substep");
        check_progress(t, dt, S, st, p.time_scheme.c_str());
        cell_speed_ = S;
        if (moving) {
            const std::array<double, 3> w = body_velocity();
            double travel = dt * std::max(std::max(std::abs(w[0]), std::abs(w[1])), octree ? std::abs(w[2]) : 0.0);
            if (cut_moving) travel += dt * ibm->spin_speed(amr_body_->geo);   // (its band allows one finest cell of either; a sphere's spin moves no geometry)
            if (travel > h_fine) throw std::runtime_error("the moving body travelled more than one finest cell in a step (lower the CFL number)");
            if (p.sst()) eng.sst_follow_body();   // (the distances depend on the pose at the end of a step alone: a resume finds the same)
        }
        if (p.use_ibm) {
            if (!eng.ghost_ready() || (eng.cut_wall() && !eng.cut_ready()))
                throw std::runtime_error("The wall of the immersed body is no longer set up: the cells around the body are "
                                         "not all at the finest level after a remesh");
            if (card) card->solid_reset();
            else eng.solid_reset(cm, cm.U);
            if (cell_par) cell_par->exchange_solid();
        }
        t += dt;
        return StepResult{dt, S};
    };
    engine.after_step = [&](int st) {
        bool changed = false;
        if (!uniform && st % p.amr_refine_every == 0) {
            const auto r0 = Clock::now();
            // a moving cut-cell wall: the band round the pose of the moment (a function of the pose alone, so a resume remeshes the same)
            if (cut_moving) cell_adaptor->body_changed();
            if (local_run) {
                // indicator on the owned leaves and their region, flags gathered, state of the new leaves migrated: no whole mesh
                changed = cell_par->remesh(*cell_adaptor);
            } else {
                // the indicator looks at every leaf: the whole mesh and its state on every rank (the replicated remesh)
                if (cell_par) cell_par->gather_state();
                to_host();
                history_to_host();
                t_gather += seconds_since(r0);
                changed = cell_adaptor->remesh();
                if (changed && cell_par) {
                    const auto r2 = Clock::now();
                    cell_par->partition();
                    t_partition += seconds_since(r2);
                }
            }
            if (changed) {
                adv.follow_mesh();
                if (card) {
                    const auto r2 = Clock::now();
                    if (p.sst()) eng.sst_prepare(cm);
                    try {
                        card->follow_mesh();
                    } catch (const DeviceMemoryError& e) {   // (the mesh has the state and its time history: nothing of the run is lost)
                        card.reset();
                        S = cell_speed_ = wave_speed();
                        step = st;
                        save_checkpoint(st);
                        throw std::runtime_error(std::string(e.what()) + ". The mesh has grown to " + std::to_string(cm.num_leaves()) + " cells at step " + std::to_string(st) +
                                                 "; the state is saved in the checkpoint: go on with resume = true and device = cpu");
                    }
                    card->upload(cm.U);
                    if (p.sst()) card->upload_turbulence(cm.T);
                    history_to_card();
                    say_lent(st);
                    t_partition += seconds_since(r2);
                }
                const auto r1 = Clock::now();
                S = card ? card->wave_speed() : wave_speed();   // the wave-speed bound follows the new leaves (each rank's leaves, then the maximum)
                cell_speed_ = S;
                t_speed += seconds_since(r1);
            }
            remesh_wall += seconds_since(r0);
            profile_add(Section::Remesh, seconds_since(r0));
        }
        post_state(st, false, changed, true);
        const bool monitor_due = monitoring && st % p.monitor_interval == 0;
        const bool force_due = postprocess_force_due(*test_case, st);
        if (monitor_due || force_due) row(st, monitor_due, force_due, false);
    };
    // (the wave speed printed is the bound of the next step: S, which a remesh has updated, not the one the step returned)
    engine.save = [&](int st, const StepResult& r, double wall) {
        if (uniform) {
            {
                ProfileScope ps(Section::Snapshot);
                export_state(st);
            }
            if (!root) return;
            ProfileScope ps(Section::Checkpoint);
            save_checkpoint(st);
            std::printf("Step %05d | t = %.5f s | dt = %.3e s | S_max = %.2f m/s | wall = %s | Checkpoint saved\n", st, t, r.dt, r.s_max,
                        format_elapsed(wall).c_str());
            std::fflush(stdout);
            return;
        }
        ProfileScope ps(Section::Output);
        export_state(st);
        history_to_host();
        // (several ranks: rank 0 writes the leaves of each rank as they arrive, the whole mesh is never gathered)
        if (cell_par) save_checkpoint_streamed(st);
        else save_checkpoint(st);
        const int nleaves = total_leaves();
        if (root)
            std::printf("Step %05d | t = %.5f s | dt = %.3e s | S_max = %.2f m/s | leaves = %d | wall = %s%s\n", st, t, r.dt, S, nleaves,
                        format_elapsed(wall).c_str(), " | Checkpoint saved");
        std::fflush(stdout);
    };
    engine.stop_requested = [&] {
        const double stop = g_stop_requested.load() ? 1.0 : 0.0;
        return (cell_par ? cell_par->reduce_max(stop) : stop) > 0.0;
    };
    engine.scan = [&](bool admissibility) {   // the leaves this rank owns, level by level
        to_host();
        StateScan s;
        const char* solid = eng.solid().empty() ? nullptr : eng.solid().data();
        for (int l = 0; l <= cm.max_level; ++l)
        {
            scan_states(fluid, cm.U.data(), eng.owned_begin(l), eng.owned_end(l), admissibility, solid, s);
            if (p.sst())
                for (int c = eng.owned_begin(l); c < eng.owned_end(l); ++c)
                    if (!std::isfinite(cm.T[static_cast<size_t>(c)][0]) || !std::isfinite(cm.T[static_cast<size_t>(c)][1])) ++s.nonfinite;
        }
        if (cell_par) {   // the counts of the whole mesh: every rank sees the same
            s.nonfinite = static_cast<long long>(cell_par->reduce_sum(static_cast<double>(s.nonfinite)));
            s.inadmissible = static_cast<long long>(cell_par->reduce_sum(static_cast<double>(s.inadmissible)));
        }
        return s;
    };
    restore_time_history(adv);   // a resume: the history the checkpoint holds
    if (p.device == "gpu") {
        Field().swap(R);
        eng.release_work();
        card = device_flow();
        say_lent(step);
        history_to_card();
    }
    profile_reset();   // the profile counts the time loop only
    const LoopResult loop = run_loop(engine);
    step = loop.step;
    const double loop_wall = loop.wall;
    const bool interrupted = loop.interrupted;
    if (card && root) {
        const DeviceFlow::Memory m = card->memory();
        std::printf("[GPU] memory: %.1f MB at the end (flow %.1f, wall of the body %.1f), at most %.1f", (m.flow + m.wall) * 1e-6, m.flow * 1e-6, m.wall * 1e-6, m.most * 1e-6);
        if (m.capacity) std::printf(" of the %.0f of the card", m.capacity * 1e-6);
        if (m.lent) std::printf("; and %.1f in the computer's memory", m.lent * 1e-6);
        std::printf("\n");
    }
    if (!uniform) {   // (what the last checkpoint and the final dump read)
        to_host();
        history_to_host();
    }

    if (monitoring || !test_case->forces.empty()) {
        const bool monitor_final = monitoring && step % p.monitor_interval != 0;
        const bool force_final = !test_case->forces.empty() && !postprocess_force_due(*test_case, step);
        if (monitor_final || force_final) row(step, monitor_final, force_final, force_final);
    }
    post_state(step, true, false, true);
    if (monitoring) {
        if (mon) std::fclose(mon);
    }
    if (root && uniform && cut_moving) std::printf("[IBM] Cut-cell wall: work of the moving wall on the fluid in this run %.17e\n", eng.cut_work());
    if (root && !uniform && cut_moving)
        std::printf("[IBM] Cut-cell wall: work of the moving wall on the fluid in this run %.17e (body band remeshed %d times, regular blocks found again %d times)\n",
                    eng.cut_work(), cut_band_remeshes, block_changes);
    if (root && interrupted) std::printf("\n[INTERRUPTED] Stopping the simulation...\n");
    if (loop.snapshot_due) export_state(step);
    if (uniform) {
        gather_rows(step);
        if (root) {
            save_checkpoint(step);
            exporter.write_pvd(file_prefix);
        }
        if (!loop.failure.empty()) {
            if (cell_par) cell_par->reduce_sum(0.0);   // rank 0 has written: every rank now ends with the error
            throw std::runtime_error(loop.failure);
        }
        if (root) dump_final_state(step);
        if (root && p.positivity_fallback)
            std::printf("[POSITIVITY] %lld repair passes%s, %lld cells flagged%s; %lld first-order band cells at the cut-cell wall\n", adv.positivity_repairs(),
                        nranks > 1 ? " (the same on every rank)" : "", adv.positivity_flags(), nranks > 1 ? " on rank 0" : "", eng.cut_first_order());
        std::vector<double> times = profile_values();
        if (!times.empty() && cell_par) {
            const int n = static_cast<int>(times.size());
            std::vector<double> all(times.size() * static_cast<size_t>(nranks));
            std::vector<int> counts(static_cast<size_t>(nranks), n), displs(static_cast<size_t>(nranks));
            for (int k = 0; k < nranks; ++k) displs[static_cast<size_t>(k)] = n * k;
            cell_comm.allgatherv(times.data(), n, all.data(), counts.data(), displs.data());
            times.swap(all);
        }
        if (!root) return;
        if (!times.empty()) print_profile(stdout, times, nranks);
        std::printf("=== DONE  - open '%s.pvd' in ParaView ===  (time loop %.6f s, %d steps)\n", file_prefix.c_str(), loop_wall, step - start_step);
        return;
    }
    // resident memory of every rank (collective), before the whole mesh is gathered for the files
    const MemoryUsage mem_end = memory_usage();
    std::vector<double> mem = {mem_setup_.current, mem_init_.current, mem_end.current, mem_end.peak};
    if (cell_par) {
        std::vector<double> all(static_cast<size_t>(4 * nranks));
        std::vector<int> counts(static_cast<size_t>(nranks), 4), displs(static_cast<size_t>(nranks));
        for (int r = 0; r < nranks; ++r) displs[static_cast<size_t>(r)] = 4 * r;
        cell_comm.allgatherv(mem.data(), 4, all.data(), counts.data(), displs.data());
        mem.swap(all);
    }
    // the profile of every rank (collective; empty, and the same on every rank, when FENICE_PROFILE is off)
    std::vector<double> profile = profile_values();
    if (!profile.empty() && cell_par) {
        const int n = static_cast<int>(profile.size());
        std::vector<double> all(profile.size() * static_cast<size_t>(nranks));
        std::vector<int> counts(static_cast<size_t>(nranks), n), displs(static_cast<size_t>(nranks));
        for (int r = 0; r < nranks; ++r) displs[static_cast<size_t>(r)] = n * r;
        cell_comm.allgatherv(profile.data(), n, all.data(), counts.data(), displs.data());
        profile.swap(all);
    }
    double block_leaves = static_cast<double>(std::count(cm.inner.begin(), cm.inner.end(), char(1)));
    if (cell_par) block_leaves = cell_par->reduce_sum(block_leaves);
    const long long in_blocks = static_cast<long long>(block_leaves);
    // leaves of the whole mesh at each level (collective)
    std::vector<long long> per_level(static_cast<size_t>(cm.max_level) + 1, 0);
    long long leaves_end = 0;
    for (int l = 0; l <= cm.max_level; ++l) {
        const double n = eng.owned_end(l) - eng.owned_begin(l);
        per_level[static_cast<size_t>(l)] = static_cast<long long>(cell_par ? cell_par->reduce_sum(n) : n);
        leaves_end += per_level[static_cast<size_t>(l)];
    }
    // the finest level's blocks (blocks of equal weight: a rank holding the wall's band owns fewer leaves)
    double fine_lo = 0.0, fine_hi = 0.0;
    if (cell_par) {
        const double n = eng.owned_end(cm.max_level) - eng.owned_begin(cm.max_level);
        fine_hi = cell_par->reduce_max(n);
        fine_lo = -cell_par->reduce_max(-n);
    }
    if (cell_par) save_checkpoint_streamed(step);
    else save_checkpoint(step);
    if (!loop.failure.empty()) {
        if (root) exporter.write_pvd(file_prefix);
        if (cell_par) cell_par->reduce_sum(0.0);   // rank 0 has written: every rank now ends with the error
        throw std::runtime_error(loop.failure);
    }
    // on several ranks the whole mesh is gathered (on rank 0) only for the final dump, a test output
    const bool whole = !cell_par || !p.dump_state.empty();
    LeafArrays lf;
    if (whole) lf = leaves();
    Field g_T;
    if (whole && p.sst()) {
        if (cell_par) cell_par->collect_field(cm.T, g_T, true);
        lf.T = cell_par ? &g_T : &cm.T;
    }
    if (!root) return;
    exporter.write_pvd(file_prefix);
    if (whole) dump_final_state(step, &lf);
    if (!local_run) print_halo_reach("final mesh");
    std::printf("[AMR] %lld leaves at the end (", leaves_end);
    for (int l = 0; l <= cm.max_level; ++l) std::printf("%slevel %d: %lld", l ? ", " : "", l, per_level[static_cast<size_t>(l)]);
    std::printf("); remesh %.2f s of the %.2f s time loop\n", remesh_wall, loop_wall);
    if (cm.block_rule.on())
        std::printf("[AMR] %lld of them in regular blocks, without faces between them\n", in_blocks);
    if (cell_par && nranks > 1)
        std::printf("[AMR] finest-level leaves owned per rank at the end, min / max: %.0f / %.0f\n", fine_lo, fine_hi);
    std::printf("[AMR] over the run: %lld leaves refined, %lld groups joined\n", static_cast<long long>(cell_adaptor->n_refined),
                static_cast<long long>(cell_adaptor->n_joined));
    // (a localized run has no gather: the "gather" is the region of the mesh the indicator reads and its state, the "indicator" the
    // flags of the owned leaves and their exchange, the "adapt" the adapt of the topology and the state of the new leaves, the
    // "partition" the partition, localize and halo fill after the engine build)
    if (local_run) {
        std::printf("[AMR] remesh parts: gather %.2f s, indicator %.2f s, adapt %.2f s, engine build %.2f s, wave-speed bound %.2f s, partition %.2f s\n",
                    cell_par->t_region, cell_par->t_flags, cell_par->t_migrate, cell_par->t_rebuild, t_speed, cell_par->t_repartition);
        std::printf("[AMR] of the adapt, the topology: %.2f s\n", cell_par->t_topo);
    } else
        std::printf("[AMR] remesh parts: gather %.2f s, indicator %.2f s, adapt %.2f s, engine build %.2f s, wave-speed bound %.2f s, partition %.2f s\n",
                    t_gather, cell_adaptor->t_indicator, cell_adaptor->t_adapt, cell_adaptor->t_build, t_speed, t_partition);
    if (root && p.positivity_fallback)
        std::printf("[POSITIVITY] %lld repair passes (the same on every rank), %lld leaves flagged on rank 0; %lld first-order band cells at the cut-cell wall\n",
                    adv.positivity_repairs(), adv.positivity_flags(), eng.cut_first_order());
    double lo[4], hi[4];
    for (int q = 0; q < 4; ++q) {
        lo[q] = hi[q] = mem[static_cast<size_t>(q)];
        for (int r = 1; r < nranks; ++r) {
            lo[q] = std::min(lo[q], mem[static_cast<size_t>(4 * r + q)]);
            hi[q] = std::max(hi[q], mem[static_cast<size_t>(4 * r + q)]);
        }
    }
    const double MB = 1024.0 * 1024.0;
    std::printf("[AMR] resident memory per rank [MB], min / max over %d rank%s: after setup %.1f / %.1f, after the initial "
                "adaptation %.1f / %.1f, at the end %.1f / %.1f, peak %.1f / %.1f\n",
                nranks, nranks > 1 ? "s" : "", lo[0] / MB, hi[0] / MB, lo[1] / MB, hi[1] / MB, lo[2] / MB, hi[2] / MB,
                lo[3] / MB, hi[3] / MB);
    double eng_leaf = 0.0, eng_uniform = 0.0;
    eng.memory_bytes(eng_leaf, eng_uniform);
    std::printf("[AMR] tables of rank 0 [MB]: mesh %.1f (leaves, state, faces, lookups), engine %.1f (stencils, work arrays), "
                "engine uniform-mesh %.1f (IBM masks, ghost table), body band %.1f, indicator %.1f\n",
                cm.memory_bytes() / MB, eng_leaf / MB, eng_uniform / MB, cell_adaptor->band_bytes() / MB,
                cell_adaptor->xi_bytes() / MB);
    if (!profile.empty()) print_profile(stdout, profile, nranks);
    std::printf("=== DONE  - open '%s.pvd' in ParaView ===  (time loop %.3f s, %d steps)\n", file_prefix.c_str(), loop_wall,
                step - start_step);
}

}   // namespace fv
