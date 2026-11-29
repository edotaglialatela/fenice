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
#ifdef FV_USE_MPI
#include "fv/MPIDecomposition.hpp"
#endif

#ifndef FV_PROJECT_ROOT
#define FV_PROJECT_ROOT "."
#endif

namespace fs = std::filesystem;

#include "SimulationInternal.hpp"

namespace fv {

static bool fused_enabled();   // FENICE_NO_FUSED (defined with the residual)

using namespace sim_detail;

std::atomic<bool> g_stop_requested{false};


std::string format_elapsed(double s) {
    char buf[32];
    if (s < 60)
        std::snprintf(buf, sizeof(buf), "%.1fs", s);
    else
        std::snprintf(buf, sizeof(buf), "%d:%02d", static_cast<int>(s) / 60, static_cast<int>(s) % 60);
    return buf;
}

namespace {
// ANSI foreground colour: 24-bit, or the nearest entry of the xterm-256 colour cube.
std::string ansi_rgb(int colors, int r, int g, int b) {
    char buf[32];
    if (colors == 24) {
        std::snprintf(buf, sizeof(buf), "\x1b[38;2;%d;%d;%dm", r, g, b);
    } else {
        auto level = [](int v) { return v < 48 ? 0 : v < 115 ? 1 : (v - 35) / 40; };   // 0,95,135,175,215,255
        std::snprintf(buf, sizeof(buf), "\x1b[38;5;%dm", 16 + 36 * level(r) + 6 * level(g) + level(b));
    }
    return buf;
}
}   // namespace

void print_logo(int colors) {
    std::ifstream in(std::string(FV_PROJECT_ROOT) + "/cpp/logo.txt", std::ios::binary);
    if (!in) return;
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
    }
    // Phoenix gradient, top to bottom: halo gold, orange, red, oxblood (the GUI's brand colours)
    static const int stops[][3] = {{0xF2, 0xC6, 0x5C}, {0xE8, 0x8E, 0x3A}, {0xD2, 0x50, 0x3A}, {0xB2, 0x37, 0x44}};
    const int n = static_cast<int>(lines.size()), ns = 4;
    for (int r = 0; r < n; ++r) {
        if (colors) {
            const double t = n > 1 ? static_cast<double>(r) / (n - 1) * (ns - 1) : 0.0;
            const int k = std::min(static_cast<int>(t), ns - 2);
            const double f = t - k;
            int c[3];
            for (int q = 0; q < 3; ++q)
                c[q] = static_cast<int>(stops[k][q] + (stops[k + 1][q] - stops[k][q]) * f + 0.5);
            std::fputs(ansi_rgb(colors, c[0], c[1], c[2]).c_str(), stdout);
        }
        std::fputs(lines[r].c_str(), stdout);
        std::fputs(colors ? "\x1b[0m\n" : "\n", stdout);
    }
    if (colors) {
        const std::string gold = ansi_rgb(colors, stops[0][0], stops[0][1], stops[0][2]);
        std::printf("\n%s\x1b[1m%54s\x1b[0m\n\x1b[2m%67s\x1b[0m\n\n", gold.c_str(), "F E N I C E",
                    "compressible finite-volume solver");
    } else {
        std::printf("\n%54s\n%67s\n\n", "F E N I C E", "compressible finite-volume solver");
    }
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

std::string Simulation::airfoil_file_path() const {
    const fs::path f(p.ibm_file);
    if (f.is_absolute()) return f.string();
    const fs::path in_case = fs::path(test_case->source).parent_path() / f;   // next to the case.toml
    if (fs::exists(in_case)) return in_case.string();
    if (fs::exists(f)) return f.string();
    throw std::runtime_error("Airfoil file '" + p.ibm_file + "' not found (looked in " +
                             in_case.parent_path().string() + " and the current folder)");
}

void Simulation::load_boundary_functions() {
    boundary_expressions_.clear();
    boundary_tables_.clear();
    const std::array<std::string, 4> keys = {"u_in", "v_in", "rho_in", "p_out"};
    for (const std::string& key : keys) {
        const std::string raw = p.source.str(key, key == "rho_in" || key == "p_out" ? "1.0" : "0.0");
        const std::string table_key = key + "_table";
        const std::string table_name = p.source.str(table_key, "");
        char* end = nullptr;
        std::strtod(raw.c_str(), &end);
        const bool numeric = end && end != raw.c_str() && *end == '\0';
        if (!table_name.empty()) {
            if (!numeric) throw std::invalid_argument(key + " expression and " + table_key + " cannot both be set");
            fs::path table_path(table_name);
            if (!table_path.is_absolute()) {
                const fs::path beside_case = fs::path(test_case->source).parent_path() / table_path;
                std::error_code ec;
                if (fs::exists(beside_case, ec)) table_path = beside_case;
                else if (!fs::exists(table_path, ec))
                    throw std::runtime_error("Boundary time table '" + table_name + "' not found next to " + test_case->source +
                                             " or in the current folder");
            }
            boundary_tables_[key] = read_time_table(table_path);
        } else if (!numeric) {
            boundary_expressions_[key] = compile_time_expression(p.source, mesh, raw, key);
        }
    }

    const auto initial = [&](const std::string& key, double fallback) {
        const auto table = boundary_tables_.find(key);
        if (table != boundary_tables_.end()) return table_value(table->second, 0.0);
        const auto expr = boundary_expressions_.find(key);
        return expr != boundary_expressions_.end() ? expr->second(0.0) : fallback;
    };
    p.u_in = initial("u_in", p.u_in);
    p.v_in = initial("v_in", p.v_in);
    p.rho_in = initial("rho_in", p.rho_in);
    p.p_out = initial("p_out", p.p_out);
    if (!(p.rho_in > 0.0) || !(p.p_out > 0.0))
        throw std::invalid_argument("time-dependent rho_in and p_out must be positive at t=0");
    if (p.reynolds > 0.0) {
        if (!(p.rho_in > 0.0) || !(p.u_in > 0.0))
            throw std::invalid_argument("reynolds needs positive u_in and rho_in at t=0 (including boundary tables)");
        const bool airfoil = !naca_digits(p.ibm_shape).empty() || lower(p.ibm_shape) == "airfoil";
        const double length = airfoil ? p.ibm_chord : 2.0 * p.ibm_radius;
        p.mu = p.rho_in * p.u_in * length / p.reynolds;
        char value[32];
        std::snprintf(value, sizeof(value), "%.17g", p.mu);
        p.source.set("mu", value);
    }
}

void Simulation::update_boundary_values(double stage_time, BoundaryManager& manager) const {
    if (boundary_expressions_.empty() && boundary_tables_.empty()) return;
    BCParams values = manager.params();
    const auto evaluate = [&](const std::string& key, double current) {
        const auto table = boundary_tables_.find(key);
        if (table != boundary_tables_.end()) return table_value(table->second, stage_time);
        const auto expression = boundary_expressions_.find(key);
        return expression == boundary_expressions_.end() ? current : expression->second(stage_time);
    };
    values.u_in = evaluate("u_in", values.u_in);
    values.v_in = evaluate("v_in", values.v_in);
    values.rho_in = evaluate("rho_in", values.rho_in);
    values.p_out = evaluate("p_out", values.p_out);
    if (!(values.rho_in > 0.0) || !(values.p_out > 0.0))
        throw std::runtime_error("time-dependent rho_in and p_out must stay positive (at t=" + std::to_string(stage_time) + ")");
    manager.set_params(values);
}

void Simulation::setup(const SimParams& params, bool verbose) {
    p = params;
    test_case = &get_test_case(p.test_case);
    if (!test_case->forces.empty() && !p.use_ibm)
        throw std::invalid_argument("[[force]] outputs need use_ibm = true");

    scheme = make_time_scheme(parse_time_scheme(p.time_scheme), p.cfl);

    file_prefix = to_prefix(test_case->key);   // the case name, also for a case given by path
    // AMR runs go to <case>_amr so they don't overwrite the uniform-mesh run.
    const std::string subdir = p.use_amr ? file_prefix + "_amr" : file_prefix;
    exporter = VTKExporter((fs::path(p.output_root) / subdir).string(), verbose, p.vtk_format != "ascii");

    mesh = generate_cartesian_mesh_3d(p.Lx, p.Ly, p.Lz, p.nx, p.ny, p.nz);
    load_boundary_functions();
    const auto inside_axis = [](double x, double origin, double length) { return x >= origin && x <= origin + length; };
    for (const ProbeSpec& probe : test_case->probes) {
        if (!inside_axis(probe.x, mesh.x0, mesh.Lx) || !inside_axis(probe.y, mesh.y0, mesh.Ly) ||
            (mesh.is3d() && (!probe.has_z || !inside_axis(probe.z, mesh.z0, mesh.Lz))) ||
            (!mesh.is3d() && probe.has_z && probe.z != 0.0))
            throw std::invalid_argument("probe '" + probe.name + "' coordinates must lie inside the simulation domain");
    }
    for (const SampleSpec& sample : test_case->samples) {
        const size_t dimensions = mesh.is3d() ? 3 : 2;
        if (sample.from.size() != dimensions || sample.to.size() != dimensions)
            throw std::invalid_argument("sample '" + sample.name + "' needs " + std::to_string(dimensions) +
                                        " coordinates for this mesh");
        for (size_t d = 0; d < dimensions; ++d) {
            const double origin = d == 0 ? mesh.x0 : (d == 1 ? mesh.y0 : mesh.z0);
            const double length = d == 0 ? mesh.Lx : (d == 1 ? mesh.Ly : mesh.Lz);
            if (!inside_axis(sample.from[d], origin, length) || !inside_axis(sample.to[d], origin, length))
                throw std::invalid_argument("sample '" + sample.name + "' endpoints must lie inside the simulation domain");
        }
    }
    if (verbose && mesh.is3d()) std::printf("[MESH] 3-D: %d x %d x %d cells\n", p.nx, p.ny, p.nz);
    // CFL length: min(dx, dy) in 2-D. In 3-D the unsplit fluxes add three directional Courant
    // numbers; 2 / sum(1/h) bounds that sum by 2 CFL, the same bound min(dx, dy) gives a 2-D square cell.
    dt_length = step_length_2d(mesh.Lx / mesh.nx, mesh.Ly / mesh.ny);
    if (mesh.is3d())
        dt_length = step_length_3d(mesh.Lx / mesh.nx, mesh.Ly / mesh.ny, mesh.Lz / mesh.nz);
#ifdef _OPENMP
    if (verbose) std::printf("[OPENMP] Native kernels on %d thread(s)\n", omp_get_max_threads());
#endif

    if (lower(p.eos_type) == "ideal gas")
        fluid = EOS::ideal(p.gamma);
    else
        fluid = EOS::stiffened(p.gamma, p.p_inf);

    if (p.use_ibm) {
        const std::array<double, 3> grav = p.use_bodyforce ? std::array<double, 3>{p.gx, p.gy, mesh.is3d() ? p.gz : 0.0} : std::array<double, 3>{0.0, 0.0, 0.0};
        const std::string digits = naca_digits(p.ibm_shape);
        if (!digits.empty() || lower(p.ibm_shape) == "airfoil") {
            const Polygon2D unit = digits.empty() ? load_airfoil(airfoil_file_path()) : naca4(digits);
            const Polygon2D placed = place_airfoil(unit, p.ibm_chord, p.ibm_aoa, p.ibm_cx, p.ibm_cy);
            ibm_factory = [placed, rho = p.rho_in, pout = p.p_out, grav](const Mesh& m) {
                ImmersedBoundary body(m, placed, rho, pout);
                body.set_gravity(grav[0], grav[1], grav[2]);
                return body;
            };
            ibm = std::make_unique<ImmersedBoundary>(ibm_factory(mesh));
            if (verbose)
                std::printf("[IBM] %s, chord %g, %g deg, quarter chord at (%g, %g) -> %d solid cells\n",
                            digits.empty() ? airfoil_file_path().c_str() : p.ibm_shape.c_str(), p.ibm_chord, p.ibm_aoa,
                            p.ibm_cx, p.ibm_cy, ibm->solid_count());
        } else {
            ibm_factory = [shape = p.ibm_shape, r = p.ibm_radius, cx = p.ibm_cx, cy = p.ibm_cy, rho = p.rho_in,
                           pout = p.p_out, cz = p.ibm_cz, grav](const Mesh& m) {
                ImmersedBoundary body(m, shape, r, cx, cy, rho, pout, cz);
                body.set_gravity(grav[0], grav[1], grav[2]);
                return body;
            };
            ibm = std::make_unique<ImmersedBoundary>(ibm_factory(mesh));
            if (verbose)
                std::printf("[IBM] %s at (%g, %g) r=%g -> %d solid cells\n", p.ibm_shape.c_str(), p.ibm_cx, p.ibm_cy,
                            p.ibm_radius, ibm->solid_count());
        }
        if (ibm->solid_count() == 0)
            std::printf("[WARNING] The IBM body covers no cell: check its size and position\n");
        if (p.ibm_cut()) {
            // the conservative wall: the cells the wall crosses keep their fluid part; only the cells with no fluid in them are solid,
            // so the ghost fill (the values the reconstruction stencils read inside the body) and the solid reset never touch them
            if (parse_time_scheme(p.time_scheme) == TimeSchemeType::MusclHancock)
                throw std::invalid_argument("ibm_wall = cut is not available with MUSCL-Hancock (for now): time_scheme = SSP Runge-Kutta 2");
            if (mesh.is3d()) {   // the 3-D wall (SimulationCut3.cpp): its own tables, the same operations
                cut3_setup(verbose);
                scheme->post_stage = [this](Field& Us) { cut3_post_stage(Us); };
            } else {
            cut_ = std::make_unique<CutGeometry>(build_cut_geometry(mesh, ibm->boundary_polygon()));
            std::vector<char> solid(static_cast<size_t>(mesh.num_cells()), 0);
            for (int c = 0; c < mesh.num_cells(); ++c) solid[c] = cut_->alpha[c] == 0.0 ? 1 : 0;
            ibm->set_mask(solid);
            cut_link_setup();
            cut_band_setup();
            cut_srd_setup();
            cut_zone_setup();
            // every stage's new state: the small cells' states redistributed over their neighbourhoods, a sliver's state its master's
            scheme->post_stage = [this](Field& Us) { cut_post_stage(Us); };
            if (verbose)
                std::printf("[IBM] Cut-cell wall: %zu cut cells, %zu small ones redistributed, %zu slivers linked, %zu cells reconstructed "
                            "from their centroids with the wall in the fit (%d from the ghost values)\n", cut_->cut.size(), cut_srd_.size(),
                            static_cast<size_t>(std::count_if(cut_link_.begin(), cut_link_.end(), [](int v) { return v >= 0; })),
                            cut_band_.size(), cut_fallback_);
            if (verbose && p.use_viscous)
                std::printf("[IBM] Cut-cell wall: no-slip, quadratic velocity fit (%d cells keep a linear one)\n", cut_linear_);
            }
        }
        // the cut-cell wall always fills its ghost cells (the values its reconstruction reads inside the body) with the curved-wall rule:
        // with a zero normal pressure gradient the band gradients are biased at every curved wall (supersonic vortex: order 1.6 -> 2)
        ibm->enable_ghost_cells(mesh, !p.use_viscous, p.ibm_curvature || (p.ibm_cut() && !mesh.is3d()));
        if (verbose)
            std::printf("[IBM] Ghost-cell wall (%s): %d ghost cells, loads on the true surface\n", p.use_viscous ? "no-slip" : "slip",
                        ibm->ghost_count());
        if (ibm->ghost_fallback_count() > 0)
            std::printf("[WARNING] %d ghost cells have no fluid around their image point (a part of the body thinner than the "
                        "stencil): they take the nearest fluid cell, first order there\n", ibm->ghost_fallback_count());
        if (p.ibm_moving()) {
            ibm->enable_motion(p.ibm_cx, p.ibm_cy);
            if (p.use_amr) {   // the adaptive mesh builds the body again at the pose of the moment (CellFluxEngine::body_changed)
                amr_body_ = std::make_shared<MovingBodyState>();
                amr_body_->px = p.ibm_cx;
                amr_body_->py = p.ibm_cy;
                amr_body_->geo.u = p.ibm_vx;   // the pose at t = 0: no displacement, the velocities of the motion
                amr_body_->geo.v = p.ibm_vy;
                amr_body_->geo.w = p.ibm_vz;
                amr_body_->geo.omega = p.ibm_drives_rotation() ? p.ibm_omega : prescribed_pose(0.0).omega;
                amr_body_->geo.omega_x = prescribed_pose(0.0).omega_x;
                amr_body_->geo.omega_y = prescribed_pose(0.0).omega_y;
                amr_body_->pz = p.ibm_cz;
                ibm_factory = [base = ibm_factory, st = amr_body_](const Mesh& m) {
                    ImmersedBoundary b = base(m);
                    b.enable_motion(st->px, st->py);
                    b.set_pose(m, st->geo);
                    return b;
                };
            }
            body_ = BodyDynamics{};
            body_cm0_ = {0.0, 0.0};
            if (p.ibm_cm_offset()) {   // body frame to mesh axes: an airfoil is placed turned by ibm_aoa, nose up (clockwise), as place_airfoil does
                const bool airfoil = !naca_digits(p.ibm_shape).empty() || lower(p.ibm_shape) == "airfoil";
                const double a = airfoil ? p.ibm_aoa * std::acos(-1.0) / 180.0 : 0.0, ca = std::cos(a), sa = std::sin(a);
                body_cm0_ = {p.ibm_cm_x * ca + p.ibm_cm_y * sa, -p.ibm_cm_x * sa + p.ibm_cm_y * ca};
            }
            if (p.ibm_dynamic()) {   // a body driven by the flow starts at its placement with the velocity given
                if (p.ibm_drives_translation()) {
                    body_.u = p.ibm_vx;
                    body_.v = p.ibm_vy;
                    body_.w = p.ibm_vz;
                }
                if (p.ibm_drives_rotation()) {
                    body_.om = p.ibm_omega;
                    body_.omx = p.ibm_omega_x;
                    body_.omy = p.ibm_omega_y;
                }
            }
            if (p.resume) restore_body_from_checkpoint();
            if (verbose && p.ibm_dynamic())
                std::printf("[IBM] Body driven by the flow: mass %g, springs (%g, %g), dampers (%g, %g), initial velocity (%g, %g)\n", p.ibm_mass,
                            p.ibm_stiff_x, p.ibm_stiff_y, p.ibm_damp_x, p.ibm_damp_y, p.ibm_vx, p.ibm_vy);
            else if (verbose)
                std::printf("[IBM] Prescribed motion: v = (%g, %g), omega = %g about (%g, %g)\n", p.ibm_vx, p.ibm_vy, p.ibm_omega,
                            p.ibm_cx, p.ibm_cy);
        }
        if (verbose && p.reynolds > 0.0) std::printf("[PHYSICS] Re = %g -> mu = %g\n", p.reynolds, p.mu);
    }

    boundaries = BoundaryManager(mesh, fluid);
    boundaries.set_boundary_types(parse_bc(p.bc_xmin), parse_bc(p.bc_xmax), parse_bc(p.bc_ymin), parse_bc(p.bc_ymax));
    boundaries.set_type(Face::Front, parse_bc(p.bc_zmin));
    boundaries.set_type(Face::Back, parse_bc(p.bc_zmax));
    boundaries.set_params(bc_params(p));
    update_boundary_values(0.0, boundaries);

    const RiemannType rt = parse_riemann(p.riemann_solver);
    riemann = RiemannSolver(fluid, rt, p.shock_blend);
    if (verbose && rt == RiemannType::LowMachHLLC) std::printf("[SOLVER] Low-Mach correction active (Thornber 2008)\n");

    if (verbose && p.use_muscl_alias)
        std::printf("[PARAMS] use_muscl is retired: read as reconstruction = %s (set reconstruction alone: none, muscl, weno3 "
                    "or weno5)\n",
                    p.reconstruction.c_str());
    if (p.reconstructs()) {
        muscl = std::make_unique<MusclReconstruction>(fluid, parse_limiter(p.muscl_limiter), parse_reconstruction(p.reconstruction), p.weno_epsilon);
        if (verbose && p.reconstruction == "muscl")
            std::printf("[SOLVER] 2nd-Order MUSCL active (Limiter: %s)\n", p.muscl_limiter.c_str());
        if (verbose && p.reconstruction != "muscl") std::printf("[SOLVER] %s reconstruction active\n", p.reconstruction.c_str());
        if (verbose && parse_time_scheme(p.time_scheme) == TimeSchemeType::ExplicitEuler)
            std::printf("[WARNING] MUSCL with Explicit Euler is unstable for smooth waves (amplitudes grow): "
                        "use SSP Runge-Kutta 2 or 3\n");
    } else {
        muscl.reset();
        if (verbose) std::printf("[SOLVER] 1st-Order Spatial (Godunov) active\n");
    }

    if (p.use_viscous) {
        ns = std::make_unique<NavierStokes>(fluid, p.mu, p.pr);
        ns->set_second_order_boundary(p.boundary_order == 2);
        ns->set_fused_sweep(fused_enabled());
        if (verbose) std::printf("[PHYSICS] Viscous fluxes enabled (Navier-Stokes)\n");
    } else {
        ns.reset();
        if (verbose) std::printf("[PHYSICS] Inviscid flow (Euler)\n");
    }

    if (p.use_bodyforce) {
        body_force = std::make_unique<ConstantBodyForce>(ConstantBodyForce{p.gx, p.gy, mesh.is3d() ? p.gz : 0.0});
        if (verbose && mesh.is3d())
            std::printf("[PHYSICS] Body Forces enabled: gx=%g, gy=%g, gz=%g\n", p.gx, p.gy, p.gz);
        else if (verbose)
            std::printf("[PHYSICS] Body Forces enabled: gx=%g, gy=%g\n", p.gx, p.gy);
    } else {
        body_force.reset();
    }

    rhs_sources.clear();
    if (body_force) {
        RhsSourceTerm term;
        term.uniform = [this](const Mesh&, const Field& Uin, Field& R, double) {
            ProfileScope profile(Section::BodyForce);
            body_force->add_to(Uin, R);
        };
        term.adaptive = [this](const CellMesh&, const Field& Uin, Field& R, int begin, int end, double, const Field*) {
            ProfileScope profile(Section::BodyForce);
            const ConstantBodyForce& body = *body_force;
#pragma omp parallel for schedule(static) if (end - begin >= kOmpMinWork)
            for (int c = begin; c < end; ++c) {
                State& r = R[static_cast<size_t>(c - begin)];
                const State& u = Uin[static_cast<size_t>(c)];
                r[1] += u[0] * body.gx;
                r[2] += u[0] * body.gy;
                r[3] += u[1] * body.gx + u[2] * body.gy;
                if (body.gz != 0.0) {
                    r[3] += u[4] * body.gz;
                    r[4] += u[0] * body.gz;
                }
            }
        };
        rhs_sources.add(std::move(term));
    }
    if (p.use_source) {
        RhsSourceTerm term;
        term.uniform = [this](const Mesh& m, const Field&, Field& R, double stage_time) {
            ProfileScope profile(Section::Source);
            add_source(source_for(m, stage_time), R);
        };
        term.adaptive = [](const CellMesh&, const Field&, Field& R, int begin, int end, double, const Field* cached) {
            ProfileScope profile(Section::Source);
            if (!cached) throw std::logic_error("expression source field is not available");
#pragma omp parallel for schedule(static) if (end - begin >= kOmpMinWork)
            for (int c = begin; c < end; ++c)
                for (int q = 0; q < kNVar; ++q)
                    R[static_cast<size_t>(c - begin)][static_cast<size_t>(q)] +=
                        (*cached)[static_cast<size_t>(c)][static_cast<size_t>(q)];
        };
        rhs_sources.add(std::move(term));
    }

    // AMR: the adaptive mesh and its engine; on several MPI ranks the leaves are distributed over them (CellParallel)
    cells.reset();
    cell_engine.reset();
    cell_adaptor.reset();
    cell_par.reset();
    hot_interp_.reset();
    hot_interp3_.reset();
    cell_comm = CellComm{};
    if (p.use_amr) {
        const bool per_x = boundaries.type(Face::Left) == BCType::Periodic;
        const bool per_y = boundaries.type(Face::Bottom) == BCType::Periodic;
        const bool per_z = boundaries.type(Face::Front) == BCType::Periodic;
        if (mesh.is3d())   // an octree
            cells = std::make_unique<CellMesh>(CellMesh::make_3d(p.Lx, p.Ly, p.Lz, p.nx, p.ny, p.nz, p.amr_max_level, per_x, per_y,
                                                                 per_z, mesh.x0, mesh.y0, mesh.z0));
        else
            cells = std::make_unique<CellMesh>(p.Lx, p.Ly, p.nx, p.ny, p.amr_max_level, per_x, per_y);
        cell_physics = CellPhysics{};
        cell_physics.ns = ns.get();
        cell_physics.body = body_force.get();
        cell_physics.rhs_sources = rhs_sources.empty() ? nullptr : &rhs_sources;
        if (p.use_source) {
            cell_physics.source = &p.source;
            cell_physics.source_unsteady = p.source_unsteady;
            cell_physics.source_mesh = &mesh;
        }
        if (p.use_ibm) {
            cell_physics.ibm_factory = ibm_factory;
            cell_physics.ibm_curvature = p.ibm_curvature;
            cell_physics.ibm_slip = !p.use_viscous;
            if (amr_body_)
                cell_physics.ibm_velocity = [st = amr_body_](double x, double y, double z, double& bu, double& bv, double& bw) {
                    bu = st->geo.u - st->geo.omega * (y - (st->py + st->geo.y));
                    bv = st->geo.v + st->geo.omega * (x - (st->px + st->geo.x));
                    bw = st->geo.w;
                    if (st->geo.omega_x != 0.0 || st->geo.omega_y != 0.0) {   // a sphere spinning about x or y
                        const double rx = x - (st->px + st->geo.x), ry = y - (st->py + st->geo.y), rz = z - (st->pz + st->geo.z);
                        bu += st->geo.omega_y * rz;
                        bv -= st->geo.omega_x * rz;
                        bw += st->geo.omega_x * ry - st->geo.omega_y * rx;
                    }
                };
        }
        cell_engine = std::make_unique<CellFluxEngine>(fluid, riemann, muscl.get(), boundaries);
        cell_engine->set_physics(cell_physics);
        cell_indicator = CellIndicator{};
        cell_indicator.criterion = p.amr_criterion;
        cell_indicator.split = p.amr_refine_threshold;
        cell_indicator.join = p.amr_derefine_threshold;
        cell_indicator.diffusion = p.amr_diffusion;
        cell_indicator.use_density = p.amr_indicator.find("density") != std::string::npos;
        cell_indicator.use_velocity = p.amr_indicator.find("velocity") != std::string::npos;
        cell_indicator.use_pressure = p.amr_indicator.find("pressure") != std::string::npos;
        cell_adaptor = std::make_unique<CellAdaptor>(*cells, *cell_engine, fluid, cell_indicator);
        if (!p.amr_force_box.empty()) {
            double b[6];
            const int got = std::sscanf(p.amr_force_box.c_str(), "%lf%*[ ,]%lf%*[ ,]%lf%*[ ,]%lf%*[ ,]%lf%*[ ,]%lf", &b[0], &b[1], &b[2], &b[3],
                                        &b[4], &b[5]);
            if (mesh.is3d() && got == 6)
                cell_adaptor->set_force_box3(b[0], b[1], b[2], b[3], b[4], b[5]);
            else if (got >= 4)
                cell_adaptor->set_force_box(b[0], b[1], b[2], b[3]);   // (3-D: every z)
            else
                throw std::invalid_argument("amr_force_box needs x0, x1, y0, y1 (and z0, z1 in 3-D)");
        }
        if (p.use_ibm && mesh.is3d()) {
            // 3-D: a shell of finest leaves around the surface (near_body_surface), wide enough for the ghost cells and their images
            const int margin = 6;
            cell_adaptor->set_body(ibm_factory, margin);
            if (verbose) std::printf("[AMR] Body band: %d finest-level cells on both sides of the surface\n", margin);
        } else if (p.use_ibm) {
            // every ghost cell and the cells it reads (and the load probes) at the finest level
            const int M = p.amr_max_level;
            const Mesh fine = generate_cartesian_mesh(p.Lx, p.Ly, p.nx << M, p.ny << M, mesh.x0, mesh.y0);
            ImmersedBoundary ib = ibm_factory(fine);
            ib.enable_ghost_cells(fine, !p.use_viscous, p.ibm_curvature);
            const int margin = std::max(2, ib.ghost_reach());
            if (verbose) std::printf("[AMR] Ghost-cell wall: finest-level band of %d cells around the body\n", margin);
            if (ib.ghost_fallback_count() > 0)
                std::printf("[WARNING] %d ghost cells have no fluid around their image point (a part of the body thinner than the "
                            "stencil): they take the nearest fluid cell, first order there\n", ib.ghost_fallback_count());
            cell_adaptor->set_body(ibm_factory, margin);
        }
        if (verbose)
            std::printf("[AMR] Enabled - %d levels, indicator %s (variation %g, refine at %g, join below %g, %d smoothing "
                        "iterations), subcycling active\n",
                        p.amr_max_level, p.amr_indicator.c_str(), p.amr_criterion, p.amr_refine_threshold,
                        p.amr_derefine_threshold, p.amr_diffusion);
#ifdef FV_USE_MPI
        int init = 0, size = 1;
        MPI_Initialized(&init);
        if (init) MPI_Comm_size(MPI_COMM_WORLD, &size);
        if (size > 1) {
            cell_comm.size = size;
            MPI_Comm_rank(MPI_COMM_WORLD, &cell_comm.rank);
            cell_comm.allgatherv = [](const double* send, int n, double* recv, const int* counts, const int* displs) {
                MPI_Allgatherv(send, n, MPI_DOUBLE, recv, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
            };
            cell_comm.allreduce_max = [](double v) {
                double g = v;
                MPI_Allreduce(&v, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                return g;
            };
            cell_comm.allreduce_sum = [](double v) {
                double g = v;
                MPI_Allreduce(&v, &g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                return g;
            };
            cell_comm.exchange = [](const std::vector<std::vector<double>>& send, std::vector<std::vector<double>>& recv) {
                std::vector<MPI_Request> req;
                req.reserve(send.size() + recv.size());
                for (size_t r = 0; r < recv.size(); ++r)
                    if (!recv[r].empty()) {
                        req.emplace_back();
                        MPI_Irecv(recv[r].data(), static_cast<int>(recv[r].size()), MPI_DOUBLE, static_cast<int>(r), 91,
                                  MPI_COMM_WORLD, &req.back());
                    }
                for (size_t r = 0; r < send.size(); ++r)
                    if (!send[r].empty()) {
                        req.emplace_back();
                        MPI_Isend(send[r].data(), static_cast<int>(send[r].size()), MPI_DOUBLE, static_cast<int>(r), 91,
                                  MPI_COMM_WORLD, &req.back());
                    }
                MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
            };
            cell_par = std::make_unique<CellParallel>(*cells, *cell_engine, cell_comm);
        }
#endif
    }

    if (p.positivity_fallback && !p.use_amr) {
        // opt-in repair of a stage that leaves a cell with density or pressure <= 0: the cell joins the flagged set, the stage is repeated
        // with first-order faces around the set (Halos::fallback), until no new cell turns up. A run without the key never gets here.
        fb_cells_.assign(static_cast<size_t>(mesh.num_cells()), 0);
        fb_active_ = false;
        fb_repairs_ = fb_flagged_ = 0;
        fb_guard_.mark = [this](const Field& U) {
            const int n = static_cast<int>(U.size());
            bool grew = false;
            const double p_inf = fluid.type == EOS::Type::StiffenedGas ? fluid.p_inf : 0.0;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
            for (int c = 0; c < n; ++c) {
                const State& u = U[c];
                const double rho = u[0];
                bool bad = !(rho > 0.0);
                if (!bad) {
                    const double ke = 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / rho;
                    bad = !(fluid.pressure_law().from_internal_energy_density(u[3] - ke) + p_inf > 0.0);
                }
                if (bad && !fb_cells_[c]) {
                    fb_cells_[c] = 1;
#pragma omp critical(fenice_fallback_grew)
                    grew = true;
                }
            }
            if (fb_reduce_) grew = fb_reduce_(grew);   // MPI: every rank takes the same decision, or the collectives of the residual deadlock
            if (grew) {
                fb_active_ = true;
                ++fb_repairs_;
            }
            return grew;
        };
        fb_guard_.clear = [this]() {
            if (!fb_active_) return;
            for (const char c : fb_cells_) fb_flagged_ += c ? 1 : 0;
            std::fill(fb_cells_.begin(), fb_cells_.end(), char(0));
            fb_active_ = false;
        };
        scheme->set_guard(&fb_guard_);
    }

    if (verbose && p.positivity_fallback)
        std::printf("[EXPERIMENTAL] positivity_fallback: a stage that leaves a cell without density or pressure is repeated with first-order faces\n");
    if (verbose)
        std::printf("Mesh: %d cells | Riemann: %s | Time: %s | CFL: %g\n", mesh.num_cells(), p.riemann_solver.c_str(),
                    p.time_scheme.c_str(), p.cfl);
    std::fflush(stdout);
}

// FENICE_MEM_TRACE=1: the resident and peak memory of the process at a step of the setup (stderr)
// The wall of an immersed body on the adaptive mesh: its ghost cells and the cells they read are leaves of the finest level.
static void require_ghost_wall(const CellFluxEngine& engine) {
    if (!engine.ghost_ready())
        throw std::runtime_error("The ghost-cell wall of the immersed body could not be set up on the adaptive mesh: the cells around "
                                 "the body are not all at the finest level, or that level has more than 2^31 cells");
    std::printf("[IBM] Ghost-cell wall active on the finest-level band\n");
}

static void mem_trace(const char* where) {
    if (!switch_on("FENICE_MEM_TRACE")) return;
    const MemoryUsage m = memory_usage();
    std::fprintf(stderr, "MEMTRACE %s: resident %.0f MB, peak %.0f MB\n", where, m.current * 1e-6, m.peak * 1e-6);
}

void Simulation::initialize_field() {
    if (test_case->requires_viscosity && !ns)
        std::printf("[WARNING] This test case requires Navier-Stokes - viscous physics is off!\n");

    mem_setup_ = memory_usage();
    // An adaptive run needs a global field only for a hot start (interpolated onto the leaves)
    const bool global_field = !cells || p.use_hot_start;
    if (global_field) U = p.use_hot_start ? load_hot_start(p.hot_start_file) : initial_field();
    start_step = 0;
    if (p.resume) start_step = load_checkpoint();

    // A fresh start (also resume without a checkpoint) is forced; a restored state already is
    if (p.use_ibm && start_step == 0 && !cells) ibm->apply_forcing(U, fluid);
    if (cut_ && start_step == 0) cut_link_states(U);   // a linked sliver starts from its control volume's average
    if (cut3_ && start_step == 0) cut3_link_states(U);
    if (!cells) return;

    if (p.use_hot_start) {
        // Seed every leaf by sampling the hot-start field at the leaf's cell centre (bilinear, extrapolating at the edges)
        // (a source of another size than the base mesh is sampled at its own resolution)
        const bool own = hot_src_nx_ > 0;
        const int nxs = own ? hot_src_nx_ : mesh.nx, nys = own ? hot_src_ny_ : mesh.ny;
        const double dx_s = mesh.Lx / nxs, dy_s = mesh.Ly / nys;
        if (cells->dim == 3) {
            const int nzs = own ? hot_src_nz_ : mesh.nz;
            const double dz_s = mesh.Lz / nzs;
            hot_interp3_ = std::make_unique<GridInterp3D>(linspace(dx_s / 2.0, mesh.Lx - dx_s / 2.0, nxs),
                                                          linspace(dy_s / 2.0, mesh.Ly - dy_s / 2.0, nys),
                                                          linspace(dz_s / 2.0, mesh.Lz - dz_s / 2.0, nzs), own ? hot_src_ : U);
        } else {
            hot_interp_ = std::make_unique<GridInterp2D>(linspace(dx_s / 2.0, mesh.Lx - dx_s / 2.0, nxs),
                                                         linspace(dy_s / 2.0, mesh.Ly - dy_s / 2.0, nys), own ? hot_src_ : U);
        }
    }
    // Several ranks with the shares kept separately: no rank ever holds the whole mesh (the topology is faceless, the share is built
    // from it, and the initial passes run through CellParallel::remesh with the initial condition filled on the share)
    const bool distributed_init = start_step == 0 && cell_par && !replicated_storage();
    if (distributed_init) {
        {   // the base topology is only needed to cut the first share
            CellMesh topo(*cells);
            topo.U = Field();
            topo.set_faceless(true);
            for (int k = 0; k < p.amr_init_levels; ++k)
                if (!topo.adapt(std::vector<char>(static_cast<size_t>(topo.num_leaves()), 1))) break;
            mem_trace("base topology");
            cell_par->init_adapt(topo, *cell_adaptor, [this](CellMesh& m) { fill_cells(m); });
        }
        if (p.use_ibm) require_ghost_wall(*cell_engine);
        if (p.use_ibm) {
            cell_engine->solid_reset(*cells, cells->U);
            cell_par->exchange_solid();
        }
        mem_trace("init_adapt done");
        cell_par->reset_timers();   // the report of the remesh counts the time loop only
        if (switch_on("FENICE_HALO_REACH") && cell_comm.rank == 0)
            std::printf("[AMR] FENICE_HALO_REACH needs the whole mesh: use a serial run or FENICE_REPLICATED_REMESH=1\n");
    } else if (start_step == 0) {
        // The initial condition is evaluated at each leaf's own resolution, so refined leaves see the exact initial
        // discontinuities rather than their interpolation from the base grid
        fill_cells(*cells);
        cell_engine->build(*cells);
        mem_trace("base built");
        for (int k = 0; k < p.amr_init_levels; ++k) {
            if (!cells->adapt(std::vector<char>(static_cast<size_t>(cells->num_leaves()), 1))) break;
            cell_engine->build(*cells);
            fill_cells(*cells);
        }
        mem_trace("init levels");
        cell_adaptor->init_adapt([this](CellMesh& m) { fill_cells(m); });
        if (p.use_ibm) require_ghost_wall(*cell_engine);
        if (p.use_ibm) cell_engine->solid_reset(*cells, cells->U);
        mem_trace("init_adapt done");
    }
    if (cell_par && !distributed_init && !share_resumed_) {
        cell_par->partition();
        print_halo_reach("initial mesh");
        if (!replicated_storage()) {
            mem_trace("before localize");
            cell_par->localize();   // each rank keeps only its leaves and their halo
            mem_trace("after localize");
        }
    }
    mem_trace("init end");
    mem_init_ = memory_usage();
}

bool Simulation::replicated_storage() {
    return switch_on("FENICE_REPLICATED_REMESH");
}

void Simulation::print_halo_reach(const char* when) const {
    if (!switch_on("FENICE_HALO_REACH") || cell_comm.rank != 0) return;
    const CellParallel::HaloReach hr = CellParallel::halo_reach(*cells, *cell_engine);
    // per kind: the largest ring, and per level difference (level of the driver - level of the leaf read: ring)
    std::printf("[AMR] halo reach (%s), rings of the driver's level [level difference driver - read: ring]:", when);
    const char* names[] = {"interior", "coarse-fine", "boundary", "ghost images", "solid reset"};
    for (int k = 0; k < CellParallel::HaloReach::NumKinds; ++k) {
        std::printf("%s %s %d [", k ? ";" : "", names[k], hr.max(k));
        bool first = true;
        for (size_t d = 0; d < hr.ring[k].size(); ++d)
            if (hr.ring[k][d] >= 0) {
                std::printf("%s%+d: %d", first ? "" : ", ", static_cast<int>(d) - cells->max_level, hr.ring[k][d]);
                first = false;
            }
        std::printf("]");
    }
    std::printf("; reads per ring:");
    for (size_t k = 0; k < hr.reads.size(); ++k) std::printf(" %zu: %lld", k, hr.reads[k]);
    std::printf("\n");
    std::fflush(stdout);
}

void Simulation::fill_cells(CellMesh& m) const {
    m.U.assign(static_cast<size_t>(m.num_leaves()), State{});
    if (hot_interp3_) {
        for (int c = 0; c < m.num_leaves(); ++c) m.U[static_cast<size_t>(c)] = (*hot_interp3_)(m.xc(c), m.yc(c), m.zc(c));
        return;
    }
    if (hot_interp_) {
        for (int c = 0; c < m.num_leaves(); ++c) m.U[static_cast<size_t>(c)] = (*hot_interp_)(m.xc(c), m.yc(c));
        return;
    }
    for (int l = 0; l <= m.max_level; ++l) {
        if (m.level_begin[l + 1] == m.level_begin[l]) continue;
        Mesh ml = m.dim == 3 ? generate_cartesian_mesh_3d(m.Lx, m.Ly, m.Lz, m.nx_at(l), m.ny_at(l), m.nz_at(l), m.x0, m.y0, m.z0)
                             : generate_cartesian_mesh(m.Lx, m.Ly, m.nx_at(l), m.ny_at(l), m.x0, m.y0);
        // only the box of cells that holds this level's leaves (the values are those of the whole level: Mesh window)
        int i0 = ml.nx, i1 = 0, j0 = ml.ny, j1 = 0;
        for (int c = m.level_begin[l]; c < m.level_begin[l + 1]; ++c) {
            i0 = std::min(i0, m.ci[static_cast<size_t>(c)]);
            i1 = std::max(i1, m.ci[static_cast<size_t>(c)] + 1);
            j0 = std::min(j0, m.cj[static_cast<size_t>(c)]);
            j1 = std::max(j1, m.cj[static_cast<size_t>(c)] + 1);
        }
        ml.win_i0 = i0;
        ml.win_i1 = i1;
        ml.win_j0 = j0;
        ml.win_j1 = j1;
        const Field F = test_case->initialize(ml, fluid, p.source);
        for (int c = m.level_begin[l]; c < m.level_begin[l + 1]; ++c)
            m.U[static_cast<size_t>(c)] =
                F[static_cast<size_t>(ml.window_cell(m.ci[static_cast<size_t>(c)], m.cj[static_cast<size_t>(c)], m.ck[static_cast<size_t>(c)]))];
    }
}

std::array<double, 3> Simulation::cell_loads(const CellMesh& m, const Field& R) const {
    const std::vector<char>& solid = cell_engine->solid();
    double fx = 0.0, fy = 0.0, mz = 0.0;
    const double px = p.ibm_cx + (amr_body_ ? amr_body_->geo.x : 0.0), py = p.ibm_cy + (amr_body_ ? amr_body_->geo.y : 0.0);   // the moment centre follows the body
    for (int l = 0; l <= m.max_level; ++l)   // the leaves this rank owns, in leaf order (all of them without a partition)
        for (int c = cell_engine->owned_begin(l); c < cell_engine->owned_end(l); ++c) {
            if (!solid[static_cast<size_t>(c)]) continue;
            double rx = R[static_cast<size_t>(c)][1], ry = R[static_cast<size_t>(c)][2];
            if (body_force) {
                rx -= m.U[static_cast<size_t>(c)][0] * body_force->gx;
                ry -= m.U[static_cast<size_t>(c)][0] * body_force->gy;
            }   // not a load
            const double ex = rx * m.volume(c), ey = ry * m.volume(c);
            fx += ex;
            fy += ey;
            mz += (m.xc(c) - px) * ey - (m.yc(c) - py) * ex;
        }
    return {fx, fy, mz};
}


Field Simulation::initial_field() const {
    if (test_case->three_d) {
        if (!mesh.is3d()) throw std::invalid_argument("Test case '" + test_case->key + "' is 3-D: set nz > 1");
        return test_case->initialize(mesh, fluid, p.source);
    }
    if (!mesh.is3d()) return test_case->initialize(mesh, fluid, p.source);
    // 2-D case on a 3-D mesh: initialise one layer and extrude it along z
    const Mesh m2 = generate_cartesian_mesh(mesh.Lx, mesh.Ly, mesh.nx, mesh.ny);
    const Field layer = test_case->initialize(m2, fluid, p.source);
    Field U3(static_cast<size_t>(mesh.num_cells()));
    for (int k = 0; k < mesh.nz; ++k)
        std::copy(layer.begin(), layer.end(), U3.begin() + static_cast<std::ptrdiff_t>(k) * layer.size());
    return U3;
}

// ---------------------------------------------------------------------------
// Residuals
// ---------------------------------------------------------------------------

// Reconstruction and Riemann solver in one pass (MusclReconstruction::muscl_fluxes): MUSCL, WENO3-Z and WENO5-Z on the vector kernels; the
// results are the same as with the two passes (FENICE_NO_FUSED=1 takes those, for A/B timing).
static bool fused_enabled() {
    static const bool off = switch_on("FENICE_NO_FUSED");
    return !off;
}
static bool fused_recon(const MusclReconstruction&, bool fourth, bool repairing) { return fused_enabled() && !fourth && !repairing; }

// Puts the cells of an in-place forcing back when the residual is done (also when it throws).
struct Simulation::InPlaceForcing {
    const ImmersedBoundary* ib = nullptr;
    Field* U = nullptr;
    const std::vector<State>* saved = nullptr;
    void set(const ImmersedBoundary* b, Field* u, const std::vector<State>* s) { ib = b; U = u; saved = s; }
    ~InPlaceForcing() {
        if (ib) ib->restore_forced(*U, *saved);
    }
};

double Simulation::assemble(const Mesh& m, const BoundaryManager& bm, const ImmersedBoundary* ib,
                            const MusclReconstruction* mu, const Field& U_in, Field& R, const StripHalos* halos) {
    if (m.is3d()) return assemble_3d(m, bm, ib, mu, U_in, R, halos);
    const Field* Uc = &U_in;
    InPlaceForcing guard;
    if (ib) {
        ProfileScope profile(Section::IBMForcing);
        // only the cells of the body change: force U_in itself and put them back at the end (no copy of the field)
        ib->force_in_place(const_cast<Field&>(U_in), fluid, Usaved_);
        guard.set(ib, const_cast<Field*>(&U_in), &Usaved_);
    }
    if (cut_) cut_load_zone(*Uc);   // the cut-cell wall reads the zone's states (the ghost cells filled)
    const int nx = m.nx, ny = m.ny, nxf = m.num_xfaces();
    const bool fused = fused_enabled() && !cut_;   // the cut-cell wall reads the stored face fluxes: the two-pass path (the same bits)
    constexpr int D = kHaloDepth;

    TangentialHalos th;
    if (halos) th = {halos->dir, D, halos->lo, halos->hi};
    // with a reconstruction every face between two cells is overwritten below: only the sides need their first-order states
    {
        ProfileScope ps(Section::Boundary);
        bm.apply_boundary_conditions(*Uc, UL_, UR_, halos ? &th : nullptr, !(mu ? true : fused));
    }

    Halos mh;
    if (halos) {
        // MPI halos override the physical-BC ghost states at interface faces
        if (halos->dir == 'y') {
            if (halos->lo)
                for (int i = 0; i < nx; ++i) UL_[m.boundary_face(Face::Bottom, i)] = (*halos->lo)[(D - 1) * nx + i];
            if (halos->hi)
                for (int i = 0; i < nx; ++i) UR_[m.boundary_face(Face::Top, i)] = (*halos->hi)[i];
            mh.b = halos->lo;
            mh.t = halos->hi;
        } else {
            if (halos->lo)
                for (int j = 0; j < ny; ++j) UL_[m.boundary_face(Face::Left, j)] = (*halos->lo)[j * D + D - 1];
            if (halos->hi)
                for (int j = 0; j < ny; ++j) UR_[m.boundary_face(Face::Right, j)] = (*halos->hi)[j * D];
            mh.l = halos->lo;
            mh.r = halos->hi;
        }
    }
    // WENO5-Z reads three cells: its periodic halos and ghost layers are three deep (serial only)
    const int Dh = (mu && mu->scheme() == Reconstruction::Weno5) ? 3 : D;
    mh.depth = Dh;
    if (ib && Dh == 3) mh.narrow = &ib->mask();   // faces near the body: the four-cell stencil
    if (fb_active_) mh.fallback = &fb_cells_;     // positivity_fallback: first-order faces around the flagged cells
    if (fb_active_ && halos) {                    // the flags of the cells of the MPI halos (the faces of the interface are computed by both ranks)
        if (halos->dir == 'y') {
            mh.fallback_b = halos->flag_lo;
            mh.fallback_t = halos->flag_hi;
        } else {
            mh.fallback_l = halos->flag_lo;
            mh.fallback_r = halos->flag_hi;
        }
    }
    // Periodic axes inside the (sub)domain: wrap-around halos so MUSCL also reconstructs
    // the periodic boundary faces (otherwise they would be a 1st-order seam).
    const bool per_x = bm.type(Face::Left) == BCType::Periodic && bm.type(Face::Right) == BCType::Periodic;
    const bool per_y = bm.type(Face::Bottom) == BCType::Periodic && bm.type(Face::Top) == BCType::Periodic;
    if (mu && per_x && !mh.l && !mh.r && nx >= Dh) {
        perL_.resize(static_cast<size_t>(ny) * Dh);
        perR_.resize(static_cast<size_t>(ny) * Dh);
        for (int j = 0; j < ny; ++j)
            for (int d = 0; d < Dh; ++d) {
                perL_[j * Dh + d] = (*Uc)[j * nx + nx - Dh + d];
                perR_[j * Dh + d] = (*Uc)[j * nx + d];
            }
        mh.l = &perL_;
        mh.r = &perR_;
    }
    if (mu && per_y && !mh.b && !mh.t && ny >= Dh) {
        perB_.assign(Uc->end() - static_cast<std::ptrdiff_t>(Dh) * nx, Uc->end());
        perT_.assign(Uc->begin(), Uc->begin() + static_cast<std::ptrdiff_t>(Dh) * nx);
        mh.b = &perB_;
        mh.t = &perT_;
    }
    if (fb_active_) {   // positivity_fallback: a wrap-around halo is the other side of the seam, flags included
        mh.fallback_wrap[0] = mh.l == &perL_ && mh.r == &perR_;
        mh.fallback_wrap[1] = mh.b == &perB_ && mh.t == &perT_;
    }
    // boundary_order = 2: the physical sides get ghost layers (the BC's own even / odd extension), so that the faces on
    // the boundary are reconstructed like the interior ones. A side that is periodic, an MPI interface (halo already
    // set) or non-reflecting keeps its first-order face states.
    if (mu && p.boundary_order == 2) {
        const auto ghost = [&](Face side, const Field*& slot, Field& buf) {
            if (slot) return;
            const BCType bt = bm.type(side);
            if (bt == BCType::Periodic || bt == BCType::NonReflecting) return;
            if (bm.fill_ghost_slab(*Uc, side, Dh, buf)) slot = &buf;
        };
        ghost(Face::Left, mh.l, ghL_);
        ghost(Face::Right, mh.r, ghR_);
        ghost(Face::Bottom, mh.b, ghB_);
        ghost(Face::Top, mh.t, ghT_);
    }
    double S;
    const bool fourth = mu && p.fourth_flux();   // flux_quadrature = fourth: the two-pass path with the transverse correction
    // MUSCL-Hancock: the face states are advanced by half a step between the reconstruction and the Riemann solves (two-pass path)
    const double predictor_dt = (mu && scheme) ? scheme->predictor_half_dt : 0.0;
    const bool wrap_x = mh.l == &perL_ && mh.r == &perR_, wrap_y = mh.b == &perB_ && mh.t == &perT_;
    if (ib && predictor_dt > 0.0) {   // MUSCL-Hancock: the cells of the body are not predicted, nor the sides that face them
        mh.solid = &ib->mask();
        if (hancock_sides_.size() != ib->mask().size()) hancock_sides_ = solid_side_mask(m, ib->mask());
        mh.solid_sides = &hancock_sides_;
    }
    if (halos && predictor_dt > 0.0) {                      // MPI strips: the body of the strip, and the neighbours' predicted states
        if (halos->solid) mh.solid = halos->solid;
        if (halos->solid_sides) mh.solid_sides = halos->solid_sides;
        mh.exchange_faces = halos->exchange_faces;
        mh.exchange_axis = halos->dir;
    }
    if (mu && predictor_dt > 0.0) {   // the walls of this (sub)domain: their ghost is made of the predicted state of the cell next to them
        const bool iface[4] = {halos && halos->dir == 'x' && halos->lo, halos && halos->dir == 'x' && halos->hi,
                               halos && halos->dir == 'y' && halos->lo, halos && halos->dir == 'y' && halos->hi};
        for (int s = 0; s < 4; ++s) {
            const BCType bt = bm.type(static_cast<Face>(s));
            mh.wall_side[s] = !iface[s] && (bt == BCType::Wall || bt == BCType::NoSlip || bt == BCType::MovingWall);
        }
        mh.wall_ghost = [&bm](int side, const State& inner) { return bm.ghost_state(static_cast<Face>(side), inner, 0.0); };
    }
    // the viscous residual, added to `Rt` (it is the 2-D solver's: rows, padded ring, strip halos)
    const auto viscous_into = [&](Field& Rt) -> double {
        ProfileScope ps(Section::Viscous);
        {
            // the ghost ring of the padded state only: the interior is the cell field, which the viscous sweep reads in place
            ProfileScope profile(Section::PadCopy);
            bm.get_padded_frame(*Uc, frame_);
            if (halos) {
                if (halos->dir == 'y') {
                    if (halos->lo)
                        for (int i = 0; i < nx; ++i) frame_.bottom[i + 1] = (*halos->lo)[(D - 1) * nx + i];
                    if (halos->hi)
                        for (int i = 0; i < nx; ++i) frame_.top[i + 1] = (*halos->hi)[i];
                } else {
                    if (halos->lo)
                        for (int j = 0; j < ny; ++j) frame_.left[j] = (*halos->lo)[j * D + D - 1];
                    if (halos->hi)
                        for (int j = 0; j < ny; ++j) frame_.right[j] = (*halos->hi)[j * D];
                }
            }
            bm.fix_frame_corners(frame_, halos ? (halos->dir == 'x' ? 0 : 1) : -1, halos && halos->lo, halos && halos->hi);
        }
        CrossGhosts cg;
        cg.periodic_x = per_x;
        cg.periodic_y = per_y;
        std::vector<double> lo_a, lo_b, hi_a, hi_b;
        if (halos) {
            cg.dir = halos->dir;
            if (halos->lo) {
                strip_tangential_derivs(fluid, bm, m, halos->dir, adjacent_strip(*halos->lo, halos->dir, true, nx, ny),
                                        lo_a, lo_b);
                cg.lo_a = lo_a.data();
                cg.lo_b = lo_b.data();
            }
            if (halos->hi) {
                strip_tangential_derivs(fluid, bm, m, halos->dir, adjacent_strip(*halos->hi, halos->dir, false, nx, ny),
                                        hi_a, hi_b);
                cg.hi_a = hi_a.data();
                cg.hi_b = hi_b.data();
            }
        }
        return ns->viscous_residual_rows(*Uc, frame_, m, Rt, &cg, true);
    };
    // MUSCL-Hancock: the predictor advances the face states also by the body force and the sources (not the viscous term), so they are computed first
    const Field* hsrc = nullptr;
    if (predictor_dt > 0.0 && !rhs_sources.empty()) {
        hsrc_.assign(Uc->size(), State{});
        rhs_sources.apply_uniform(m, *Uc, hsrc_, scheme->stage_time);
        hsrc = &hsrc_;
    }
    if (mu && predictor_dt > 0.0 && fused && fused_recon(*mu, fourth, fb_active_)) {
        // MUSCL-Hancock in one pass over rows: states, predictor, Riemann solves and flux balance (the two-pass path below gives the same bits)
        ProfileScope ps(Section::Flux);
        long long stayed = 0;
        S = mu->hancock_residual_2d(riemann, UL_, UR_, *Uc, m, mh, predictor_dt, wrap_x, wrap_y, R, &stayed, hsrc);
        hancock_reverted_ += stayed;
    } else if (mu && predictor_dt == 0.0 && fused && fused_recon(*mu, fourth, fb_active_)) {
        // reconstruction, Riemann solver and flux balance in one pass over rows of faces: the face fluxes are not stored
        ProfileScope ps(Section::Flux);
        S = mu->muscl_residual_2d(riemann, UL_, UR_, *Uc, m, mh, R);
    } else if (fourth && fused) {
        // flux_quadrature = fourth: reconstruction, point values, Riemann solves, correction and balance in one pass over rows
        ProfileScope ps(Section::Flux);
        const bool per[2] = {per_x, per_y};
        S = mu->fourth_order_residual_2d(riemann, UL_, UR_, *Uc, m, mh, per, R);
    } else if (!mu && fused) {
        ProfileScope ps(Section::Flux);   // first order: the same pass, the states of the faces are the cells
        S = riemann.first_order_residual_2d(UL_, UR_, *Uc, m, R);
    } else {
        if (fourth) {
            {
                ProfileScope ps(Section::Reconstruct);
                mu->reconstruct_conserved(UL_, UR_, *Uc, m, mh);
            }
            ProfileScope ps(Section::Flux);
            const bool per[3] = {per_x, per_y, false};
            S = fourth_order_fluxes(riemann, fluid, UL_, UR_, m, mh, per, F_);
        } else {
        if (mu) {
            ProfileScope ps(Section::Reconstruct);
            mu->reconstruct(UL_, UR_, *Uc, nx, ny, mh);
            if (cut_) cut_reconstruct();   // the cut band: from where the averages sit
        }
        if (predictor_dt > 0.0) {
            ProfileScope ps(Section::Reconstruct);
            hancock_reverted_ += static_cast<long long>(mu->hancock_predict(UL_, UR_, m, predictor_dt, wrap_x, wrap_y, mh.solid, hsrc, &mh.exchange_faces, mh.solid_sides, mh.exchange_axis));
            mu->hancock_wall_ghosts(UL_, UR_, m, mh);
        }
        {
            ProfileScope ps(Section::Flux);
            S = riemann.compute_flux(UL_, UR_, m, F_);
        }
        }
        ProfileScope ps(Section::Divergence);
        R.resize(Uc->size());
        const double inv_area = 1.0 / m.cell_area(), dxl = m.dx, dyl = m.dy;
#pragma omp parallel for schedule(static) if (nx * ny >= kOmpMinWork)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const State& fl = F_[j * (nx + 1) + i];
                const State& fr = F_[j * (nx + 1) + i + 1];
                const State& fb = F_[nxf + j * nx + i];
                const State& ft = F_[nxf + (j + 1) * nx + i];
                State& r = R[j * nx + i];
                for (int q = 0; q < kNVar; ++q)
                    r[q] = ((0.0 - (fr[q] * dyl - fl[q] * dyl)) - (ft[q] * dxl - fb[q] * dxl)) * inv_area;
            }
        if (cut_) cut_fluxes(mu, R, S);   // the cells the wall crosses: their wetted faces and the wall
    }
    if (ns) {
        if (cut_) {   // the band's residual before the viscous term (cut_viscous rebuilds the band's viscous part), and its fit
            cut_Rpre_.resize(cut_band_.size());
            for (size_t k = 0; k < cut_band_.size(); ++k) {
                const int l = cut_lcell(cut_band_[k].cell);
                if (l >= 0) cut_Rpre_[k] = R[static_cast<size_t>(l)];
            }
            if (!mu) cut_fit();
        }
        const double s_visc = viscous_into(R);
        S = std::max(S, s_visc);
        if (cut_) S = std::max(S, cut_viscous(R));
    }

    if (hsrc) {
        // MUSCL-Hancock: the body-force and source terms were computed before the predictor; they join the balance after the viscous term
#pragma omp parallel for schedule(static) if (nx * ny >= kOmpMinWork)
        for (int c = 0; c < nx * ny; ++c)
            for (int q = 0; q < kNVar; ++q) R[c][q] = R[c][q] + (*hsrc)[c][q];
    } else if (!rhs_sources.empty())
        rhs_sources.apply_uniform(m, *Uc, R, scheme ? scheme->stage_time : 0.0);
    if (cut_) cut_link_residuals(R);   // a sliver and its master move as one control volume
    return S;
}

// ---------------------------------------------------------------------------
// Cut-cell wall (ibm_wall = "cut"): conservative fluxes of the cells the wall crosses
// ---------------------------------------------------------------------------

// The wall-constrained fit of the cut band (fixed constants, not parameters): the zero-normal-velocity row of a wall counts with weight
// 1 / d^2, d the distance from the centroid to the wall midpoint but at least kCutWallMinDistance cells (a wall through the centroid
// must not swamp the neighbours); a block whose fluid neighbours do not span the plane (relative determinant below kCutWellPosed)
// keeps the ghost-value stencil; the curvature balance is weighted as in the curved-wall ghost rule (0 from |u_n| = kCutCurvAlpha |u_t|).
// (The constants are in CutCell.hpp.)

// Inverse of the symmetric positive 4 x 4 matrix M (row major) by Gauss-Jordan with partial pivoting; false if it is singular.
static bool invert4(const double* M, double* out) {
    double A[4][8];
    for (int r = 0; r < 4; ++r)
        for (int col = 0; col < 8; ++col) A[r][col] = col < 4 ? M[r * 4 + col] : (col - 4 == r ? 1.0 : 0.0);
    double scale = 0.0;
    for (int r = 0; r < 4; ++r) scale = std::max(scale, std::abs(A[r][r]));
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r)
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        if (!(std::abs(A[piv][col]) > 1e-12 * scale)) return false;
        if (piv != col)
            for (int k = 0; k < 8; ++k) std::swap(A[piv][k], A[col][k]);
        const double d = A[col][col];
        for (int k = 0; k < 8; ++k) A[col][k] /= d;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            for (int k = 0; k < 8; ++k) A[r][k] -= f * A[col][k];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int col = 0; col < 4; ++col) out[r * 4 + col] = A[r][col + 4];
    return true;
}

// The quadratic velocity fit of a band cell (use_viscous) is well posed when every pivot of its system (unknowns scaled by the cell size)
// is at least this fraction of the largest one; otherwise the cell keeps the linear fit (a fixed constant, not a parameter).

// Inverse of the n x n matrix M (row major, n <= 6) by Gauss-Jordan with partial pivoting; false if a pivot is below `rel` times the
// largest one (singular or ill-posed).
static bool invert_n(int n, const double* M, double* out, double rel) {
    double A[6][12];
    for (int r = 0; r < n; ++r)
        for (int col = 0; col < 2 * n; ++col) A[r][col] = col < n ? M[r * n + col] : (col - n == r ? 1.0 : 0.0);
    double big = 0.0, small = std::numeric_limits<double>::infinity();
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r)
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        const double d = A[piv][col];
        big = std::max(big, std::abs(d));
        small = std::min(small, std::abs(d));
        if (!(std::abs(d) > 0.0)) return false;
        if (piv != col)
            for (int k = 0; k < 2 * n; ++k) std::swap(A[piv][k], A[col][k]);
        for (int k = 0; k < 2 * n; ++k) A[col][k] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            for (int k = 0; k < 2 * n; ++k) A[r][k] -= f * A[col][k];
        }
    }
    if (!(small > rel * big)) return false;
    for (int r = 0; r < n; ++r)
        for (int col = 0; col < n; ++col) out[r * n + col] = A[r][col + n];
    return true;
}

void Simulation::cut_fluxes(const MusclReconstruction* mu, Field& R, double& S) {
    const CutGeometry& g = *cut_;
    const Mesh& m = mesh;
    const Field& U = cut_Ug_;
    const int nx = m.nx, ny = m.ny;
    const double dx = m.dx, dy = m.dy, area = m.cell_area();
    double fx = 0.0, fy = 0.0, mz = 0.0;
    for (size_t k = 0; k < g.cut.size(); ++k) {
        const int c = g.cut[k], i = c % nx, j = c / nx;
        const int xl = m.xface(i, j), xr = m.xface(i + 1, j), yb = m.yface(i, j), yt = m.yface(i, j + 1);
        const double bl = g.beta[xl] * dy, br = g.beta[xr] * dy, bb = g.beta[yb] * dx, bt = g.beta[yt] * dx;
        // the state at the wall: the cell's primitive state, with a reconstruction its limited slopes to the midpoint of the wall
        const State Wc = fluid.cons_to_prim(U[c]);
        State Ww = Wc;
        const double xm = g.wall_mid[k][0], ym = g.wall_mid[k][1];
        if (mu && cut_grad_) {   // the band gradient, from the fluid centroid to the midpoint of the wall
            const int b = cut_band_of_[c];
            State W = Wc;
            for (int q = 0; q < kNVar; ++q) W[q] = cut_W_[b][q] + cut_gx_[b][q] * (xm - cut_band_[b].x) + cut_gy_[b][q] * (ym - cut_band_[b].y);
            if (W[0] > 0.0 && W[3] > 0.0) Ww = W;   // the cell's own state where the extrapolation would leave the physical states
        }
        // the wall: the reflective Riemann problem along its normal (out of the fluid); its normal momentum flux is the wall pressure,
        // the mass and energy through the wall are zero by construction (a static slip wall)
        const double wx = g.wall_vec[k][0], wy = g.wall_vec[k][1], L = std::hypot(wx, wy);
        double pw = Ww[3];
        if (L > 0.0) {
            const double nxw = wx / L, nyw = wy / L;
            const double un = Ww[1] * nxw + Ww[2] * nyw, ut = -Ww[1] * nyw + Ww[2] * nxw;
            const State in = fluid.prim_to_cons({Ww[0], un, ut, Ww[3], 0.0}), mirror = fluid.prim_to_cons({Ww[0], -un, ut, Ww[3], 0.0});
            double smax = 0.0;
            const double pstar = riemann.face_flux(in, mirror, 0, smax)[1];
            S = std::max(S, smax);
            // the wall pressure: the star pressure of the reflective problem where a shock reaches the wall, the reconstructed wall
            // pressure elsewhere (the star pressure's acoustic term rho c u_n turns the small normal velocity of a smooth flow at the wall
            // into entropy). The sensor and its threshold are the shock-face blend's: the largest relative pressure jump across the cell's
            // wetted faces and across the wall itself (|p* - p_w|, an impact before the faces see it); shock_blend = 0: always the star pressure
            double phi = 1.0;
            const double t = p.shock_blend;
            if (t > 0.0) {
                const double pc = Wc[3] + fluid.p_inf;
                double s = std::abs(pstar - Ww[3]) / std::min(pstar + fluid.p_inf, Ww[3] + fluid.p_inf);
                const int nbs[4] = {i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1};
                const double bs[4] = {bl, br, bb, bt};
                for (int e = 0; e < 4; ++e) {
                    if (nbs[e] < 0 || !(bs[e] > 0.0)) continue;
                    const double pn = fluid.cons_to_prim(U[nbs[e]])[3] + fluid.p_inf;
                    s = std::max(s, std::abs(pn - pc) / std::min(pn, pc));
                }
                phi = s > t ? std::min((s - t) / t, 1.0) : 0.0;
            }
            pw = Ww[3] + phi * (pstar - Ww[3]);
        }
        // the cell's balance: its wetted faces and the wall (MPI: the strip that owns it, which holds its faces' fluxes)
        const int lc = cut_lcell(c);
        if (lc >= 0) {
            const State &Fl = F_[cut_lface(xl)], &Fr = F_[cut_lface(xr)], &Fb = F_[cut_lface(yb)], &Ft = F_[cut_lface(yt)];
            State out;
            for (int q = 0; q < kNVar; ++q)
                out[q] = (Fr[q] * br - Fl[q] * bl) + (Ft[q] * bt - Fb[q] * bb);
            out[1] += pw * wx;
            out[2] += pw * wy;
            const double vol = g.alpha[c] * area;
            for (int q = 0; q < kNVar; ++q) R[static_cast<size_t>(lc)][q] = -out[q] / vol;
        }
        // the force of the fluid on the body (into the body along the wall vector) and its moment about the body's centre
        fx += pw * wx;
        fy += pw * wy;
        mz += (xm - p.ibm_cx) * pw * wy - (ym - p.ibm_cy) * pw * wx;
        // the time step: a cut cell that is not redistributed has a smaller area (at least half a cell); a small one takes the step of
        // its neighbourhood (state redistribution)
        if (cut_->root[c] == c && g.alpha[c] < 1.0) {
            const double a = std::sqrt(Wc[1] * Wc[1] + Wc[2] * Wc[2]) + fluid.sound_speed(Wc[3], Wc[0]);
            S = std::max(S, a / g.alpha[c]);
        }
    }
    cut_loads_ = {fx, fy, mz};
}

void Simulation::cut_band_setup() {
    const CutGeometry& g = *cut_;
    const Mesh& m = mesh;
    const int nx = m.nx, ny = m.ny;
    const auto pos = [&](int c, double& x, double& y) {
        const int k = g.cut_index(c);
        x = k >= 0 ? g.centroid[k][0] : m.xc(c % nx);
        y = k >= 0 ? g.centroid[k][1] : m.yc(c / nx);
    };
    cut_band_of_.assign(static_cast<size_t>(m.num_cells()), -1);
    std::vector<int> cells;
    for (const int c : g.cut) {
        cells.push_back(c);
        const int i = c % nx, j = c / nx;
        const int nbs[4] = {i > 0 ? c - 1 : -1, i < nx - 1 ? c + 1 : -1, j > 0 ? c - nx : -1, j < ny - 1 ? c + nx : -1};
        for (const int n : nbs)
            if (n >= 0 && g.alpha[n] > 0.0) cells.push_back(n);
    }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    cut_band_.clear();
    const double h = std::min(m.dx, m.dy);
    int fallback = 0;
    for (const int c : cells) {
        CutBandCell b;
        b.cell = c;
        pos(c, b.x, b.y);
        const int i = c % nx, j = c / nx;
        // the viscous pass copies the sweep's flux on the faces a band cell shares with an ordinary cell, from the cells' central
        // differences: they must not reach the domain sides (their ghost ring)
        if (p.use_viscous && (i < 2 || i > nx - 3 || j < 2 || j > ny - 3))
            throw std::invalid_argument("ibm_wall = cut with use_viscous: the body must stay three cells away from the domain sides");
        // the neighbours of the 3 x 3 block (fluid only: the wall rows replace the ghost values), and their normal matrix
        const auto gather = [&](bool fluid_only, double& a, double& bb, double& cc) {
            b.n = 0;
            a = bb = cc = 0.0;
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    if (di == 0 && dj == 0) continue;
                    const int ii = i + di, jj = j + dj;
                    if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
                    const int n = m.cell(ii, jj);
                    if (fluid_only && g.alpha[n] == 0.0) continue;
                    if (cut_link_[n] >= 0) continue;   // a linked sliver: its state is its master's, not an average at its own centroid
                    double x, y;
                    pos(n, x, y);   // a solid neighbour is a ghost cell, its value sits at its centre
                    const double ddx = x - b.x, ddy = y - b.y, w = 1.0 / (ddx * ddx + ddy * ddy);
                    b.nb[b.n] = n;
                    b.dx[b.n] = ddx;
                    b.dy[b.n] = ddy;
                    b.w[b.n] = w;
                    ++b.n;
                    a += w * ddx * ddx;
                    bb += w * ddx * ddy;
                    cc += w * ddy * ddy;
                }
        };
        double a, bb, cc;
        gather(true, a, bb, cc);
        // the walls of the cut cells of the block (the cell's own included: `own`)
        b.nw = 0;
        int own = -1;
        bool mine[9] = {};
        double wl[9] = {};
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di) {
                const int ii = i + di, jj = j + dj;
                if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
                const int k = g.cut_index(m.cell(ii, jj));
                if (k < 0) continue;
                const double L = std::hypot(g.wall_vec[k][0], g.wall_vec[k][1]);
                if (!(L > 0.0)) continue;
                const double nxf = -g.wall_vec[k][0] / L, nyf = -g.wall_vec[k][1] / L;   // into the fluid
                const double ddx = g.wall_mid[k][0] - b.x, ddy = g.wall_mid[k][1] - b.y;
                const double d = std::max(std::hypot(ddx, ddy), kCutWallMinDistance * h);
                double wx, wy, bnx, bny;
                ibm->closest_wall_point(g.wall_mid[k][0], g.wall_mid[k][1], wx, wy, bnx, bny);
                b.wnx[b.nw] = nxf;
                b.wny[b.nw] = nyf;
                b.wdx[b.nw] = ddx;
                b.wdy[b.nw] = ddy;
                b.wv[b.nw] = 1.0 / (d * d);
                b.wk[b.nw] = ibm->wall_curvature(wx, wy, bnx, bny, 1.5 * h);
                // the walls of the cell's own control volume: its own and its linked slivers'
                if ((di == 0 && dj == 0) || cut_link_[m.cell(ii, jj)] == c) {
                    if (own < 0) own = b.nw;
                    mine[b.nw] = true;
                    wl[b.nw] = g.wall_len[k];
                }
                ++b.nw;
            }
        // density and pressure: one normal-gradient row per wall (weight 1, the weight of a neighbour one gradient length away)
        double sa = a, sb = bb, sc = cc;
        for (int e = 0; e < b.nw; ++e) {
            sa += b.wnx[e] * b.wnx[e];
            sb += b.wnx[e] * b.wny[e];
            sc += b.wny[e] * b.wny[e];
        }
        // velocity: the four gradient components, coupled by u.n = 0 at each wall midpoint
        double M[16] = {};
        M[0] = M[10] = a;
        M[1] = M[4] = M[11] = M[14] = bb;
        M[5] = M[15] = cc;
        for (int e = 0; e < b.nw; ++e) {
            if (p.use_viscous) {   // no-slip: u = 0 and v = 0 at the wall midpoint, one value row per component
                const double ru[4] = {b.wdx[e], b.wdy[e], 0.0, 0.0}, rv[4] = {0.0, 0.0, b.wdx[e], b.wdy[e]};
                for (int p0 = 0; p0 < 4; ++p0)
                    for (int p1 = 0; p1 < 4; ++p1) M[p0 * 4 + p1] += b.wv[e] * (ru[p0] * ru[p1] + rv[p0] * rv[p1]);
                continue;
            }
            const double r[4] = {b.wnx[e] * b.wdx[e], b.wnx[e] * b.wdy[e], b.wny[e] * b.wdx[e], b.wny[e] * b.wdy[e]};
            for (int p0 = 0; p0 < 4; ++p0)
                for (int p1 = 0; p1 < 4; ++p1) M[p0 * 4 + p1] += b.wv[e] * r[p0] * r[p1];
        }
        const double det = a * cc - bb * bb, sdet = sa * sc - sb * sb;
        // the fluid-only fit needs neighbours that span the plane; where they do not (a sliver at a sharp edge) the cell keeps the
        // ghost-value stencil
        b.walled = b.nw > 0 && det > kCutWellPosed * (a + cc) * (a + cc) && invert4(M, b.invv);
        if (b.walled) {
            b.inv[0] = cc / det;
            b.inv[1] = -bb / det;
            b.inv[2] = a / det;
            b.invs[0] = sc / sdet;
            b.invs[1] = -sb / sdet;
            b.invs[2] = sa / sdet;
        } else {
            ++fallback;
            b.nw = 0;
            gather(false, a, bb, cc);
            const double d0 = a * cc - bb * bb;
            b.inv[0] = cc / d0;
            b.inv[1] = -bb / d0;
            b.inv[2] = a / d0;
        }
        // the cell's second moments about its position (per unit area)
        {
            const int kc = g.cut_index(c);
            if (kc >= 0) {
                b.M[0] = g.moment[kc][0];
                b.M[1] = g.moment[kc][1];
                b.M[2] = g.moment[kc][2];
            } else {
                b.M[0] = m.dx * m.dx / 12.0;
                b.M[2] = m.dy * m.dy / 12.0;
            }
        }
        // use_viscous: the quadratic velocity fit, in units of h. A neighbour's row matches its average (its own second moments), a wall
        // row the value u = 0 at the wall midpoint; the cell's own wall is an exact constraint, except in a small cell (its centroid may
        // be a sliver's width from the wall: an exact u = 0 there makes a wall shear that does not shrink with the cell)
        if (b.walled && p.use_viscous) {
            const auto moments_of = [&](int n, double* mn) {
                const int kn = g.cut_index(n);
                mn[0] = kn >= 0 ? g.moment[kn][0] : m.dx * m.dx / 12.0;
                mn[1] = kn >= 0 ? g.moment[kn][1] : 0.0;
                mn[2] = kn >= 0 ? g.moment[kn][2] : m.dy * m.dy / 12.0;
            };
            const double h2 = h * h, mc[3] = {b.M[0] / h2, b.M[1] / h2, b.M[2] / h2};
            // the row of a point (dx, dy) / h from the position, whose own second moments are mp (scaled)
            const auto row = [&](double ddx, double ddy, const double* mp, double* r) {
                const double ex = ddx / h, ey = ddy / h;
                r[0] = ex;
                r[1] = ey;
                r[2] = 0.5 * (ex * ex + mp[0] - mc[0]);
                r[3] = ex * ey + mp[1] - mc[1];
                r[4] = 0.5 * (ey * ey + mp[2] - mc[2]);
            };
            const bool constrained = own >= 0 && g.root[c] == c;
            double N[25] = {}, rn[8][5], rw[9][5], ww[9];
            const double zero[3] = {0.0, 0.0, 0.0};
            for (int e = 0; e < b.n; ++e) {
                double mn[3];
                moments_of(b.nb[e], mn);
                for (double& v : mn) v /= h2;
                row(b.dx[e], b.dy[e], mn, rn[e]);
                const double w = b.w[e] * h2;
                for (int p0 = 0; p0 < 5; ++p0)
                    for (int p1 = 0; p1 < 5; ++p1) N[p0 * 5 + p1] += w * rn[e][p0] * rn[e][p1];
            }
            for (int e = 0; e < b.nw; ++e) {
                row(b.wdx[e], b.wdy[e], zero, rw[e]);
                ww[e] = mine[e] && constrained ? 0.0 : b.wv[e] * h2;
                for (int p0 = 0; p0 < 5; ++p0)
                    for (int p1 = 0; p1 < 5; ++p1) N[p0 * 5 + p1] += ww[e] * rw[e][p0] * rw[e][p1];
            }
            // the constraint: u = 0 at the length-weighted midpoint of the control volume's walls (its own and its linked slivers')
            double rcon[5] = {};
            if (constrained) {
                double sl = 0.0, sx = 0.0, sy = 0.0;
                for (int e = 0; e < b.nw; ++e)
                    if (mine[e]) {
                        sl += wl[e];
                        sx += wl[e] * b.wdx[e];
                        sy += wl[e] * b.wdy[e];
                    }
                row(sx / sl, sy / sl, zero, rcon);
            }
            const int nk = constrained ? 6 : 5;
            double K[36] = {}, Ki[36];
            for (int p0 = 0; p0 < 5; ++p0)
                for (int p1 = 0; p1 < 5; ++p1) K[p0 * nk + p1] = N[p0 * 5 + p1];
            if (constrained)
                for (int p0 = 0; p0 < 5; ++p0) K[p0 * nk + 5] = K[5 * nk + p0] = rcon[p0];
            b.quad = invert_n(nk, K, Ki, kCutQuadWellPosed);
            if (b.quad) {
                for (int e = 0; e < b.n; ++e) {
                    const double w = b.w[e] * h2;
                    for (int p0 = 0; p0 < 5; ++p0) {
                        double s = 0.0;
                        for (int p1 = 0; p1 < 5; ++p1) s += Ki[p0 * nk + p1] * w * rn[e][p1];
                        b.qn[e][p0] = s;
                    }
                }
                // the wall rows' and the constraint's right-hand sides are all -u_avg
                for (int p0 = 0; p0 < 5; ++p0) {
                    double s = constrained ? Ki[p0 * nk + 5] : 0.0;
                    for (int e = 0; e < b.nw; ++e)
                        for (int p1 = 0; p1 < 5; ++p1) s += Ki[p0 * nk + p1] * ww[e] * rw[e][p1];
                    b.qs[p0] = s;
                }
            } else {
                ++cut_linear_;
            }
        }
        cut_band_of_[c] = static_cast<int>(cut_band_.size());
        cut_band_.push_back(b);
    }
    cut_fallback_ = fallback;
    // a linked sliver evaluates its master's fit: the same position and second moments (cut_fit and cut_reconstruct copy the rest)
    for (CutBandCell& b : cut_band_) {
        const int r = cut_link_[b.cell];
        if (r < 0) continue;
        const CutBandCell& mb = cut_band_[cut_band_of_[r]];
        b.x = mb.x;
        b.y = mb.y;
        for (int q = 0; q < 3; ++q) b.M[q] = mb.M[q];
    }
}

void Simulation::cut_fit() {
    const Mesh& m = mesh;
    const Field& U = cut_Ug_;
    const int nb = static_cast<int>(cut_band_.size());
    const double h = std::min(m.dx, m.dy);
    cut_W_.resize(cut_band_.size());
    cut_ugx_.resize(cut_band_.size());
    cut_ugy_.resize(cut_band_.size());
    cut_H_.assign(cut_band_.size(), std::array<double, 6>{});
    for (int k = 0; k < nb; ++k) {
        const CutBandCell& b = cut_band_[k];
        const State W = fluid.cons_to_prim(U[b.cell]);
        State gx{}, gy{};
        for (int e = 0; e < b.n; ++e) {
            const State Wn = fluid.cons_to_prim(U[b.nb[e]]);
            for (int q = 0; q < kNVar; ++q) {
                const double d = Wn[q] - W[q];
                gx[q] += b.w[e] * b.dx[e] * d;
                gy[q] += b.w[e] * b.dy[e] * d;
            }
        }
        if (b.walled && p.use_viscous) {
            // the no-slip adiabatic wall in the fit: u = 0 and v = 0 at each wall midpoint, zero normal gradients of pressure and
            // density there (so of the temperature too); no curvature term (the tangential velocity is zero at the wall)
            double rv[4] = {gx[1], gy[1], gx[2], gy[2]};
            for (int e = 0; e < b.nw; ++e) {
                rv[0] -= b.wv[e] * W[1] * b.wdx[e];
                rv[1] -= b.wv[e] * W[1] * b.wdy[e];
                rv[2] -= b.wv[e] * W[2] * b.wdx[e];
                rv[3] -= b.wv[e] * W[2] * b.wdy[e];
            }
            for (const int q : {0, 3}) {
                const double rx = gx[q], ry = gy[q];
                gx[q] = b.invs[0] * rx + b.invs[1] * ry;
                gy[q] = b.invs[1] * rx + b.invs[2] * ry;
            }
            double z[4] = {};
            for (int p0 = 0; p0 < 4; ++p0)
                for (int p1 = 0; p1 < 4; ++p1) z[p0] += b.invv[p0 * 4 + p1] * rv[p1];
            gx[1] = z[0];
            gy[1] = z[1];
            gx[2] = z[2];
            gy[2] = z[3];
            const double rx = gx[4], ry = gy[4];
            gx[4] = b.inv[0] * rx + b.inv[1] * ry;
            gy[4] = b.inv[1] * rx + b.inv[2] * ry;
            if (b.quad) {   // the velocity's quadratic fit replaces the linear one: gradient at the position and H
                double x[2][5] = {};
                for (int e = 0; e < b.n; ++e) {
                    const State Wn = fluid.cons_to_prim(U[b.nb[e]]);
                    for (int q = 0; q < 2; ++q)
                        for (int p0 = 0; p0 < 5; ++p0) x[q][p0] += b.qn[e][p0] * (Wn[q + 1] - W[q + 1]);
                }
                for (int q = 0; q < 2; ++q) {
                    for (int p0 = 0; p0 < 5; ++p0) x[q][p0] -= W[q + 1] * b.qs[p0];
                    gx[q + 1] = x[q][0] / h;
                    gy[q + 1] = x[q][1] / h;
                    for (int p0 = 0; p0 < 3; ++p0) cut_H_[k][3 * q + p0] = x[q][2 + p0] / (h * h);
                }
            }
        } else if (b.walled) {
            // the slip wall in the fit: zero normal velocity at each wall midpoint, and the normal momentum balance
            // dp/dn = rho kappa u_t^2 (the density at constant entropy along the normal), weighted as in the curved-wall ghost rule
            double rv[4] = {gx[1], gy[1], gx[2], gy[2]};
            for (int e = 0; e < b.nw; ++e) {
                const double nxf = b.wnx[e], nyf = b.wny[e];
                const double un = W[1] * nxf + W[2] * nyf, tx = W[1] - un * nxf, ty = W[2] - un * nyf;
                const double rhs = -b.wv[e] * un;
                rv[0] += rhs * nxf * b.wdx[e];
                rv[1] += rhs * nxf * b.wdy[e];
                rv[2] += rhs * nyf * b.wdx[e];
                rv[3] += rhs * nyf * b.wdy[e];
                const double ut = std::sqrt(tx * tx + ty * ty);
                const double wgt = std::max(0.0, 1.0 - std::abs(un) / (kCutCurvAlpha * ut + 1e-300));
                const double dpdn = wgt * W[0] * b.wk[e] * (tx * tx + ty * ty);
                const double cs = fluid.sound_speed(W[3], W[0]);
                gx[3] += nxf * dpdn;
                gy[3] += nyf * dpdn;
                gx[0] += nxf * dpdn / (cs * cs);
                gy[0] += nyf * dpdn / (cs * cs);
            }
            for (const int q : {0, 3}) {
                const double rx = gx[q], ry = gy[q];
                gx[q] = b.invs[0] * rx + b.invs[1] * ry;
                gy[q] = b.invs[1] * rx + b.invs[2] * ry;
            }
            double z[4] = {};
            for (int p0 = 0; p0 < 4; ++p0)
                for (int p1 = 0; p1 < 4; ++p1) z[p0] += b.invv[p0 * 4 + p1] * rv[p1];
            gx[1] = z[0];
            gy[1] = z[1];
            gx[2] = z[2];
            gy[2] = z[3];
            const double rx = gx[4], ry = gy[4];
            gx[4] = b.inv[0] * rx + b.inv[1] * ry;
            gy[4] = b.inv[1] * rx + b.inv[2] * ry;
        } else {
            for (int q = 0; q < kNVar; ++q) {
                const double rx = gx[q], ry = gy[q];
                gx[q] = b.inv[0] * rx + b.inv[1] * ry;
                gy[q] = b.inv[1] * rx + b.inv[2] * ry;
            }
        }
        cut_W_[k] = W;
        cut_ugx_[k] = gx;
        cut_ugy_[k] = gy;
    }
    // a linked sliver: its master's fit (one control volume, one fit)
    for (int k = 0; k < nb; ++k) {
        const int r = cut_link_[cut_band_[k].cell];
        if (r < 0) continue;
        const int km = cut_band_of_[r];
        cut_W_[k] = cut_W_[km];
        cut_ugx_[k] = cut_ugx_[km];
        cut_ugy_[k] = cut_ugy_[km];
        cut_H_[k] = cut_H_[km];
    }
}

void Simulation::cut_reconstruct() {
    const CutGeometry& g = *cut_;
    const Mesh& m = mesh;
    const Field& U = cut_Ug_;
    const int nx = m.nx, ny = m.ny, nb = static_cast<int>(cut_band_.size());
    cut_fit();
    cut_gx_.resize(cut_band_.size());
    cut_gy_.resize(cut_band_.size());
    // the points where a band cell's state is needed: its faces' wetted midpoints (and, for a cut cell, its wall midpoint)
    const auto face_point = [&](int f, double& x, double& y) {
        if (f < m.num_xfaces()) {
            const int i = f % (nx + 1), j = f / (nx + 1);
            x = m.x0 + i * m.dx;
            y = m.y0 + (j + g.face_mid[f]) * m.dy;
        } else {
            const int r = f - m.num_xfaces(), i = r % nx, j = r / nx;
            x = m.x0 + (i + g.face_mid[f]) * m.dx;
            y = m.y0 + j * m.dy;
        }
    };
    for (int k = 0; k < nb; ++k) {
        const CutBandCell& b = cut_band_[k];
        const State& W = cut_W_[k];
        State gx = cut_ugx_[k], gy = cut_ugy_[k], lo = W, hi = W;
        for (int e = 0; e < b.n; ++e) {
            const State Wn = fluid.cons_to_prim(U[b.nb[e]]);
            for (int q = 0; q < kNVar; ++q) {
                lo[q] = std::min(lo[q], Wn[q]);
                hi[q] = std::max(hi[q], Wn[q]);
            }
        }
        // Barth-Jespersen: no value at a face or wall point leaves the range of the neighbours
        const int c = b.cell, i = c % nx, j = c / nx;
        const int fs[4] = {m.xface(i, j), m.xface(i + 1, j), m.yface(i, j), m.yface(i, j + 1)};
        double px[5], py[5];
        int np = 0;
        for (const int f : fs) {
            if (g.beta[f] <= 0.0) continue;
            face_point(f, px[np], py[np]);
            ++np;
        }
        const int kc = g.cut_index(c);
        if (kc >= 0) {
            px[np] = g.wall_mid[kc][0];
            py[np] = g.wall_mid[kc][1];
            ++np;
        }
        for (int q = 0; q < kNVar; ++q) {
            double phi = 1.0;
            for (int t = 0; t < np; ++t) {
                const double d = gx[q] * (px[t] - b.x) + gy[q] * (py[t] - b.y);
                if (d > 0.0) phi = std::min(phi, (hi[q] - W[q]) / d);
                else if (d < 0.0) phi = std::min(phi, (lo[q] - W[q]) / d);
            }
            gx[q] *= phi;
            gy[q] *= phi;
        }
        cut_gx_[k] = gx;
        cut_gy_[k] = gy;
    }
    for (int k = 0; k < nb; ++k) {   // a linked sliver: its master's limited gradient
        const int r = cut_link_[cut_band_[k].cell];
        if (r < 0) continue;
        cut_gx_[k] = cut_gx_[cut_band_of_[r]];
        cut_gy_[k] = cut_gy_[cut_band_of_[r]];
    }
    // the face states of the faces of band cells: each side that is a band cell, from its centroid to the face's wetted midpoint (MPI: every
    // face the strip holds, those of the strip interfaces too, which both strips compute)
    const auto value_at = [&](int bi, double x, double y) {
        State W = cut_W_[bi];
        for (int q = 0; q < kNVar; ++q) W[q] += cut_gx_[bi][q] * (x - cut_band_[bi].x) + cut_gy_[bi][q] * (y - cut_band_[bi].y);
        if (!(W[0] > 0.0 && W[3] > 0.0)) W = cut_W_[bi];
        return fluid.prim_to_cons(W);
    };
    for (int k = 0; k < nb; ++k) {
        const int c = cut_band_[k].cell, i = c % nx, j = c / nx;
        const int fs[4] = {m.xface(i, j), m.xface(i + 1, j), m.yface(i, j), m.yface(i, j + 1)};
        const bool right_side[4] = {true, false, true, false};   // the cell is on the right (upper) side of its left (bottom) face
        for (int s = 0; s < 4; ++s) {
            const int f = fs[s];
            if (g.beta[f] <= 0.0) continue;
            if ((s == 0 && i == 0) || (s == 1 && i == nx - 1) || (s == 2 && j == 0) || (s == 3 && j == ny - 1)) continue;   // domain sides keep theirs
            const int lf = cut_lface(f);
            if (lf < 0) continue;
            double x, y;
            face_point(f, x, y);
            (right_side[s] ? UR_ : UL_)[static_cast<size_t>(lf)] = value_at(k, x, y);
        }
    }
    cut_grad_ = true;
}

void Simulation::cut_link_setup() {
    const CutGeometry& g = *cut_;
    const int n = mesh.num_cells();
    cut_link_.assign(static_cast<size_t>(n), -1);
    cut_link_alpha_ = g.alpha;
    cut_link_groups_.clear();
    std::vector<int> group_of(static_cast<size_t>(n), -1);
    for (const int c : g.cut) {
        if (!(g.alpha[c] < kCutLinkFraction)) continue;
        const int r = g.root[c];   // not small (at least half a cell), so never a sliver
        cut_link_[c] = r;
        cut_link_alpha_[r] += g.alpha[c];
        if (group_of[r] < 0) {
            group_of[r] = static_cast<int>(cut_link_groups_.size());
            cut_link_groups_.push_back({r});
        }
        cut_link_groups_[group_of[r]].push_back(c);
    }
}

void Simulation::cut_link_residuals(Field& R) const {
    const double area = mesh.cell_area();
    // MPI: the residuals of the members other strips own (a group may straddle a strip interface)
    std::vector<State> remote;
    if (cut_strip_) cut_strip_->fetch_links(R, remote);
    const auto residual_of = [&](int c) -> const State& {
        const int l = cut_lcell(c);
        if (l >= 0) return R[static_cast<size_t>(l)];
        const std::vector<int>& lr = cut_strip_->link_remote;
        const auto it = std::lower_bound(lr.begin(), lr.end(), c);
        if (it == lr.end() || *it != c) throw std::logic_error("cut-cell wall: a linked cell's residual was not fetched");
        return remote[static_cast<size_t>(it - lr.begin())];
    };
    for (const std::vector<int>& grp : cut_link_groups_) {
        if (std::none_of(grp.begin(), grp.end(), [&](int c) { return cut_lcell(c) >= 0; })) continue;
        State sum{};
        double vol = 0.0;
        for (const int c : grp) {
            const double v = cut_->alpha[c] * area;
            const State& r = residual_of(c);
            for (int q = 0; q < kNVar; ++q) sum[q] += r[q] * v;
            vol += v;
        }
        for (int q = 0; q < kNVar; ++q) sum[q] /= vol;
        for (const int c : grp) {
            const int l = cut_lcell(c);
            if (l >= 0) R[static_cast<size_t>(l)] = sum;
        }
    }
}

int Simulation::cut_lcell(int c) const {
    if (!cut_strip_) return c;
    const CutStrip& st = *cut_strip_;
    const int nx = mesh.nx, nxy = nx * mesh.ny, k = c / nxy, r = c % nxy, i = r % nx - st.i0, j = r / nx - st.j0;
    return i >= 0 && i < st.nxl && j >= 0 && j < st.nyl ? (k * st.nyl + j) * st.nxl + i : -1;
}

int Simulation::cut_lface(int f) const {
    if (!cut_strip_) return f;
    const CutStrip& st = *cut_strip_;
    const int nx = mesh.nx, ny = mesh.ny, nz = mesh.nz, nxl = st.nxl, nyl = st.nyl;
    const int nxf = (nx + 1) * ny * nz, nyf = nx * (ny + 1) * nz;
    const int nxf_l = (nxl + 1) * nyl * nz, nyf_l = nxl * (nyl + 1) * nz;
    if (f < nxf) {   // x-face (i, j, k): the strip holds columns i0 .. i0 + nxl (both of its sides) of its rows
        const int k = f / ((nx + 1) * ny), r = f % ((nx + 1) * ny), i = r % (nx + 1) - st.i0, j = r / (nx + 1) - st.j0;
        return i >= 0 && i <= nxl && j >= 0 && j < nyl ? (k * nyl + j) * (nxl + 1) + i : -1;
    }
    if (f < nxf + nyf) {   // y-face: rows j0 .. j0 + nyl
        const int r = f - nxf, k = r / (nx * (ny + 1)), q = r % (nx * (ny + 1)), i = q % nx - st.i0, j = q / nx - st.j0;
        return i >= 0 && i < nxl && j >= 0 && j <= nyl ? nxf_l + (k * (nyl + 1) + j) * nxl + i : -1;
    }
    const int r = f - nxf - nyf, k = r / (nx * ny), q = r % (nx * ny), i = q % nx - st.i0, j = q / nx - st.j0;   // z-face (z never split)
    return i >= 0 && i < nxl && j >= 0 && j < nyl ? nxf_l + nyf_l + (k * nyl + j) * nxl + i : -1;
}

void Simulation::cut_zone_setup() {
    const CutGeometry& g = *cut_;
    const Mesh& m = mesh;
    const int nx = m.nx, ny = m.ny, n = m.num_cells(), reach = 3;
    std::vector<char> in(static_cast<size_t>(n), 0);
    for (const int c : g.cut) {
        const int i = c % nx, j = c / nx;
        for (int jj = std::max(0, j - reach); jj <= std::min(ny - 1, j + reach); ++jj)
            for (int ii = std::max(0, i - reach); ii <= std::min(nx - 1, i + reach); ++ii) in[static_cast<size_t>(m.cell(ii, jj))] = 1;
    }
    cut_zone_.clear();
    for (int c = 0; c < n; ++c)
        if (in[static_cast<size_t>(c)]) cut_zone_.push_back(c);
    // every cell the operations read lies in it: the band fits' neighbours, the viscous pass's central differences (the band cells' and
    // their neighbours'), the redistribution's neighbourhoods and gradient cells, the link groups
    const auto need = [&](int c) {
        if (c < 0 || c >= n || !in[static_cast<size_t>(c)]) throw std::logic_error("cut-cell wall: a cell its operations read lies outside its zone");
    };
    for (const CutBandCell& b : cut_band_) {
        for (int e = 0; e < b.n; ++e) need(b.nb[e]);
        if (!p.use_viscous) continue;
        for (const int a : {b.cell, b.cell - 1, b.cell + 1, b.cell - nx, b.cell + nx})
            for (const int d : {a, a - 1, a + 1, a - nx, a + nx}) need(d);
    }
    for (const CutSrd& e : cut_srd_) {
        need(e.cell);
        for (int t = 0; t < e.nm; ++t) need(e.mem[t]);
        for (int t = 0; t < e.nk; ++t) {
            need(e.k[t]);
            const int sk = cut_srd_of_[e.k[t]];
            if (sk >= 0)
                for (int u = 0; u < cut_srd_[sk].nm; ++u) need(cut_srd_[sk].mem[u]);
        }
    }
    for (const std::vector<int>& grp : cut_link_groups_)
        for (const int c : grp) need(c);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    cut_Ug_.assign(static_cast<size_t>(n), State{nan, nan, nan, nan, nan});
}

void Simulation::cut_load_zone(const Field& U) {
    if (!cut_strip_) {
        for (const int c : cut_zone_) cut_Ug_[static_cast<size_t>(c)] = U[static_cast<size_t>(c)];
        return;
    }
    cut_strip_->fetch_zone(U, cut_remote_);
    size_t r = 0;
    for (const int c : cut_zone_) {
        const int l = cut_lcell(c);
        if (l >= 0) {
            cut_Ug_[static_cast<size_t>(c)] = U[static_cast<size_t>(l)];
            continue;
        }
        if (r >= cut_remote_.size() || cut_strip_->zone_remote[r] != c) throw std::logic_error("cut-cell wall: the zone fetch does not match the zone");
        cut_Ug_[static_cast<size_t>(c)] = cut_remote_[r++];
    }
}

void Simulation::cut_post_stage(Field& U) {
    cut_load_zone(U);
    cut_redistribute(cut_Ug_);
    cut_link_states(cut_Ug_, true);
    for (const int c : cut_srd_touched_) {
        const int l = cut_lcell(c);
        if (l >= 0) U[static_cast<size_t>(l)] = cut_Ug_[static_cast<size_t>(c)];
    }
    for (const std::vector<int>& grp : cut_link_groups_)
        for (size_t t = 1; t < grp.size(); ++t) {
            const int l = cut_lcell(grp[t]);
            if (l >= 0) U[static_cast<size_t>(l)] = cut_Ug_[static_cast<size_t>(grp[t])];
        }
}

void Simulation::cut_link_states(Field& U, bool from_master) const {
    const double area = mesh.cell_area();
    for (const std::vector<int>& grp : cut_link_groups_) {
        if (from_master) {   // after the redistribution, which gave the master the volume of the whole control volume
            for (size_t t = 1; t < grp.size(); ++t) U[grp[t]] = U[grp[0]];
            continue;
        }
        State sum{};
        double vol = 0.0;
        for (const int c : grp) {
            const double v = cut_->alpha[c] * area;
            for (int q = 0; q < kNVar; ++q) sum[q] += U[c][q] * v;
            vol += v;
        }
        for (int q = 0; q < kNVar; ++q) sum[q] /= vol;
        for (const int c : grp) U[c] = sum;
    }
}

void Simulation::cut_srd_setup() {
    const CutGeometry& g = *cut_;
    const Mesh& m = mesh;
    const int nx = m.nx, ny = m.ny, n = m.num_cells();
    const double area = m.cell_area(), vt = kCutMergeFraction * area;
    const auto pos = [&](int c, double& x, double& y) {
        const int k = g.cut_index(c);
        x = k >= 0 ? g.centroid[k][0] : m.xc(c % nx);
        y = k >= 0 ? g.centroid[k][1] : m.yc(c / nx);
    };
    // a fluid cell that is not a linked sliver (a sliver's state is its master's)
    const auto fluid_at = [&](int ii, int jj) {
        return ii >= 0 && ii < nx && jj >= 0 && jj < ny && g.alpha[m.cell(ii, jj)] > 0.0 && cut_link_[m.cell(ii, jj)] < 0;
    };
    cut_srd_.clear();
    cut_srd_of_.assign(static_cast<size_t>(n), -1);
    cut_srd_count_.assign(static_cast<size_t>(n), 1);   // every cell is in its own neighbourhood
    cut_srd_alpha_.assign(static_cast<size_t>(n), 1.0);
    // the neighbourhoods: along the wall normal toward the fluid (the nearer direction, then the other and the diagonal), else the 3 x 3 block
    for (size_t kc = 0; kc < g.cut.size(); ++kc) {
        const int c = g.cut[kc];
        if (!(cut_link_alpha_[c] * area < vt) || cut_link_[c] >= 0) continue;
        CutSrd e;
        e.cell = c;
        const int i = c % nx, j = c / nx;
        const double L = std::hypot(g.wall_vec[kc][0], g.wall_vec[kc][1]);
        const double nfx = L > 0.0 ? -g.wall_vec[kc][0] / L : 0.0, nfy = L > 0.0 ? -g.wall_vec[kc][1] / L : 0.0;
        const int sx = nfx >= 0.0 ? 1 : -1, sy = nfy >= 0.0 ? 1 : -1;
        const bool xfirst = std::abs(nfx) >= std::abs(nfy);
        double vol = cut_link_alpha_[c] * area;
        const auto add = [&](int ii, int jj) {
            const int k = m.cell(ii, jj);
            e.mem[e.nm++] = k;
            vol += cut_link_alpha_[k] * area;
        };
        const int fi = xfirst ? i + sx : i, fj = xfirst ? j : j + sy, si = xfirst ? i : i + sx, sj = xfirst ? j + sy : j;
        const bool first = fluid_at(fi, fj), second = fluid_at(si, sj);
        if (first) add(fi, fj);
        if (vol < vt && second) {
            add(si, sj);
            if (first && fluid_at(i + sx, j + sy)) add(i + sx, j + sy);   // the 2 x 2 block, not an L
        }
        if (vol < vt) {   // the 3 x 3 block
            e.nm = 0;
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di)
                    if ((di != 0 || dj != 0) && fluid_at(i + di, j + dj)) e.mem[e.nm++] = m.cell(i + di, j + dj);
        }
        cut_srd_of_[c] = static_cast<int>(cut_srd_.size());
        cut_srd_.push_back(e);
    }
    for (const CutSrd& e : cut_srd_)
        for (int t = 0; t < e.nm; ++t) ++cut_srd_count_[e.mem[t]];
    // the weights: beta brings the neighbourhood to half a cell (at most 1); alpha keeps every cell's total weight 1 (conservation)
    for (CutSrd& e : cut_srd_) {
        double vo = 0.0;
        for (int t = 0; t < e.nm; ++t) vo += cut_link_alpha_[e.mem[t]] * area / cut_srd_count_[e.mem[t]];
        e.beta = vo > 0.0 ? std::min(1.0, (vt - cut_link_alpha_[e.cell] * area) / vo) : 0.0;
        for (int t = 0; t < e.nm; ++t) cut_srd_alpha_[e.mem[t]] -= e.beta / cut_srd_count_[e.mem[t]];
    }
    for (CutSrd& e : cut_srd_) {
        double xc, yc;
        pos(e.cell, xc, yc);
        const double vc = cut_srd_alpha_[e.cell] * cut_link_alpha_[e.cell] * area;
        e.vhat = vc;
        double sx = vc * xc, sy = vc * yc;
        for (int t = 0; t < e.nm; ++t) {
            const double v = e.beta * cut_link_alpha_[e.mem[t]] * area / cut_srd_count_[e.mem[t]];
            double x, y;
            pos(e.mem[t], x, y);
            e.vhat += v;
            sx += v * x;
            sy += v * y;
        }
        e.x = sx / e.vhat;
        e.y = sy / e.vhat;
    }
    // the gradient of a neighbourhood: least squares over the neighbourhoods of the fluid cells of the 3 x 3 block round the small cell,
    // about the weighted centroids; where they do not reach half a cell from it in a direction the block is widened to five cells in
    // that direction, and the gradient is dropped (first order) if that does not do either
    for (CutSrd& e : cut_srd_) {
        const int i = e.cell % nx, j = e.cell / nx;
        double a = 0.0, b = 0.0, cc = 0.0, ex = 0.0, ey = 0.0;
        for (int rx = 1, ry = 1, pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            if (ex > 0.5 * m.dx && ey > 0.5 * m.dy) break;
            rx = ex > 0.5 * m.dx ? 1 : 2;
            ry = ey > 0.5 * m.dy ? 1 : 2;
            e.nk = 0;
            a = b = cc = ex = ey = 0.0;
        }
        for (int dj = -ry; dj <= ry; ++dj)
            for (int di = -rx; di <= rx; ++di) {
                if ((di == 0 && dj == 0) || !fluid_at(i + di, j + dj)) continue;
                const int k = m.cell(i + di, j + dj);
                double x, y;
                const int sk = cut_srd_of_[k];
                if (sk >= 0) {
                    x = cut_srd_[sk].x;
                    y = cut_srd_[sk].y;
                } else {
                    pos(k, x, y);
                }
                const double ddx = x - e.x, ddy = y - e.y, d2 = ddx * ddx + ddy * ddy;
                if (!(d2 > 0.0)) continue;
                e.k[e.nk] = k;
                e.dx[e.nk] = ddx;
                e.dy[e.nk] = ddy;
                e.w[e.nk] = 1.0 / d2;
                a += e.w[e.nk] * ddx * ddx;
                b += e.w[e.nk] * ddx * ddy;
                cc += e.w[e.nk] * ddy * ddy;
                ex = std::max(ex, std::abs(ddx));
                ey = std::max(ey, std::abs(ddy));
                ++e.nk;
            }
        }
        const double det = a * cc - b * b;
        e.grad = ex > 0.5 * m.dx && ey > 0.5 * m.dy && det > kCutWellPosed * (a + cc) * (a + cc);
        if (e.grad) {
            e.inv[0] = cc / det;
            e.inv[1] = -b / det;
            e.inv[2] = a / det;
        }
    }
    // the cells the redistribution writes
    cut_srd_touched_.clear();
    cut_srd_slot_.assign(static_cast<size_t>(n), -1);
    const auto touch = [&](int c) {
        if (cut_srd_slot_[c] >= 0) return;
        cut_srd_slot_[c] = static_cast<int>(cut_srd_touched_.size());
        cut_srd_touched_.push_back(c);
    };
    for (const CutSrd& e : cut_srd_) {
        touch(e.cell);
        for (int t = 0; t < e.nm; ++t) touch(e.mem[t]);
    }
}

void Simulation::cut_redistribute(Field& U) {
    if (cut_srd_.empty()) return;
    const CutGeometry& g = *cut_;
    const Mesh& m = mesh;
    const int nx = m.nx, ns = static_cast<int>(cut_srd_.size());
    const double area = m.cell_area();
    const auto pos = [&](int c, double& x, double& y) {
        const int k = g.cut_index(c);
        x = k >= 0 ? g.centroid[k][0] : m.xc(c % nx);
        y = k >= 0 ? g.centroid[k][1] : m.yc(c / nx);
    };
    // the neighbourhood averages, from the states before the redistribution
    cut_srd_Q_.resize(cut_srd_.size());
    cut_srd_gx_.resize(cut_srd_.size());
    cut_srd_gy_.resize(cut_srd_.size());
    for (int s = 0; s < ns; ++s) {
        const CutSrd& e = cut_srd_[s];
        const double vc = cut_srd_alpha_[e.cell] * cut_link_alpha_[e.cell] * area;
        State sum;
        for (int q = 0; q < kNVar; ++q) sum[q] = vc * U[e.cell][q];
        for (int t = 0; t < e.nm; ++t) {
            const double v = e.beta * cut_link_alpha_[e.mem[t]] * area / cut_srd_count_[e.mem[t]];
            for (int q = 0; q < kNVar; ++q) sum[q] += v * U[e.mem[t]][q];
        }
        for (int q = 0; q < kNVar; ++q) cut_srd_Q_[s][q] = sum[q] / e.vhat;
    }
    const auto nb_value = [&](int k) -> const State& {
        const int sk = cut_srd_of_[k];
        return sk >= 0 ? cut_srd_Q_[sk] : U[k];
    };
    // their limited gradients: no value at the members' positions leaves the range of the neighbourhoods round
    for (int s = 0; s < ns; ++s) {
        const CutSrd& e = cut_srd_[s];
        const State& Q = cut_srd_Q_[s];
        State gx{}, gy{}, lo = Q, hi = Q;
        if (e.grad) {
            for (int t = 0; t < e.nk; ++t) {
                const State& Vk = nb_value(e.k[t]);
                for (int q = 0; q < kNVar; ++q) {
                    const double d = Vk[q] - Q[q];
                    gx[q] += e.w[t] * e.dx[t] * d;
                    gy[q] += e.w[t] * e.dy[t] * d;
                    lo[q] = std::min(lo[q], Vk[q]);
                    hi[q] = std::max(hi[q], Vk[q]);
                }
            }
            double px[9], py[9];
            pos(e.cell, px[0], py[0]);
            for (int t = 0; t < e.nm; ++t) pos(e.mem[t], px[t + 1], py[t + 1]);
            for (int q = 0; q < kNVar; ++q) {
                const double rx = gx[q], ry = gy[q];
                gx[q] = e.inv[0] * rx + e.inv[1] * ry;
                gy[q] = e.inv[1] * rx + e.inv[2] * ry;
                double phi = 1.0;
                for (int t = 0; t <= e.nm; ++t) {
                    const double d = gx[q] * (px[t] - e.x) + gy[q] * (py[t] - e.y);
                    if (d > 0.0) phi = std::min(phi, (hi[q] - Q[q]) / d);
                    else if (d < 0.0) phi = std::min(phi, (lo[q] - Q[q]) / d);
                }
                gx[q] *= phi;
                gy[q] *= phi;
            }
        }
        cut_srd_gx_[s] = gx;
        cut_srd_gy_[s] = gy;
    }
    // every touched cell: alpha times its own neighbourhood's state at its position, plus beta / N times each other one's
    cut_srd_acc_.resize(cut_srd_touched_.size());
    for (size_t t = 0; t < cut_srd_touched_.size(); ++t) {
        const int c = cut_srd_touched_[t];
        const int sc = cut_srd_of_[c];
        State own = U[c];
        if (sc >= 0) {
            double x, y;
            pos(c, x, y);
            for (int q = 0; q < kNVar; ++q)
                own[q] = cut_srd_Q_[sc][q] + cut_srd_gx_[sc][q] * (x - cut_srd_[sc].x) + cut_srd_gy_[sc][q] * (y - cut_srd_[sc].y);
        }
        for (int q = 0; q < kNVar; ++q) cut_srd_acc_[t][q] = cut_srd_alpha_[c] * own[q];
    }
    for (int s = 0; s < ns; ++s) {
        const CutSrd& e = cut_srd_[s];
        for (int t = 0; t < e.nm; ++t) {
            const int c = e.mem[t];
            double x, y;
            pos(c, x, y);
            const double wgt = e.beta / cut_srd_count_[c];
            State& acc = cut_srd_acc_[cut_srd_slot_[c]];
            for (int q = 0; q < kNVar; ++q) acc[q] += wgt * (cut_srd_Q_[s][q] + cut_srd_gx_[s][q] * (x - e.x) + cut_srd_gy_[s][q] * (y - e.y));
        }
    }
    for (size_t t = 0; t < cut_srd_touched_.size(); ++t) U[cut_srd_touched_[t]] = cut_srd_acc_[t];
}

double Simulation::cut_viscous(Field& R) {
    const CutGeometry& g = *cut_;
    const Mesh& m = mesh;
    const Field& U = cut_Ug_;
    const int nx = m.nx, nb = static_cast<int>(cut_band_.size());
    const double dx = m.dx, dy = m.dy, area = m.cell_area();
    const double mu = ns->mu(), k_cond = fluid.transport_law().thermal_conductivity(mu, ns->prandtl());
    cut_Rv_.assign(cut_band_.size(), State{});
    // the sweep's cell quantities (NavierStokes::viscous_residual_rows, scalar cells, the same operations): u, v, T and the velocity
    // gradients from the central differences of the conserved states
    struct Kq {
        double u, v, T, dudx, dudy, dvdx, dvdy;
    };
    const auto kq = [&](int c) {
        const State w = fluid.cons_to_prim(U[c]);
        const double rho = w[0], u = w[1], v = w[2];
        const State &pe = U[c + 1], &pw = U[c - 1], &pn = U[c + nx], &ps = U[c - nx];
        const double drx = (pe[0] - pw[0]) / (2.0 * dx), dry = (pn[0] - ps[0]) / (2.0 * dy);
        const double gx1 = (pe[1] - pw[1]) / (2.0 * dx), gy1 = (pn[1] - ps[1]) / (2.0 * dy);
        const double gx2 = (pe[2] - pw[2]) / (2.0 * dx), gy2 = (pn[2] - ps[2]) / (2.0 * dy);
        return Kq{u, v, w[3] / rho, (gx1 - u * drx) / rho, (gy1 - u * dry) / rho, (gx2 - v * drx) / rho, (gy2 - v * dry) / rho};
    };
    // the sweep's flux of an interior x-face (left cell a, right cell b) or y-face (bottom a, top b), as the sweep computes it
    const auto sweep_flux = [&](int a, int b, bool xface) -> State {
        const Kq A = kq(a), B = kq(b);
        const double u_f = 0.5 * (A.u + B.u), v_f = 0.5 * (A.v + B.v);
        if (xface) {
            const double du_dx = (B.u - A.u) / dx, dv_dx = (B.v - A.v) / dx, dT_dx = (B.T - A.T) / dx;
            const double du_dy = 0.5 * (A.dudy + B.dudy), dv_dy = 0.5 * (A.dvdy + B.dvdy);
            const double tau_xx = mu * (kMuDiag * du_dx - kMuOff * dv_dy), tau_xy = mu * (du_dy + dv_dx), q_x = -k_cond * dT_dx;
            return {0.0, tau_xx * dy, tau_xy * dy, (u_f * tau_xx + v_f * tau_xy - q_x) * dy, 0.0};
        }
        const double dv_dy = (B.v - A.v) / dy, du_dy = (B.u - A.u) / dy, dT_dy = (B.T - A.T) / dy;
        const double du_dx = 0.5 * (A.dudx + B.dudx), dv_dx = 0.5 * (A.dvdx + B.dvdx);
        const double tau_yy = mu * (kMuDiag * dv_dy - kMuOff * du_dx), tau_yx = mu * (du_dy + dv_dx), q_y = -k_cond * dT_dy;
        return {0.0, tau_yx * dx, tau_yy * dx, (u_f * tau_yx + v_f * tau_yy - q_y) * dx, 0.0};
    };
    // a band cell's fit of u, v (0, 1: quadratic where the cell has one, H = 0 otherwise) and T = p / rho (2: linear): the value and the
    // gradient at a point. The fit preserves the cell's average, so its value at the position is the average minus H:M / 2.
    const auto value = [&](int k, int q, double x, double y) {
        const CutBandCell& b = cut_band_[k];
        const State& W = cut_W_[k];
        const double rx = x - b.x, ry = y - b.y;
        if (q == 2) {
            const double T = W[3] / W[0];
            return T + ((cut_ugx_[k][3] - T * cut_ugx_[k][0]) / W[0]) * rx + ((cut_ugy_[k][3] - T * cut_ugy_[k][0]) / W[0]) * ry;
        }
        const double* H = &cut_H_[k][3 * q];
        return W[q + 1] + cut_ugx_[k][q + 1] * rx + cut_ugy_[k][q + 1] * ry +
               0.5 * (H[0] * (rx * rx - b.M[0]) + 2.0 * H[1] * (rx * ry - b.M[1]) + H[2] * (ry * ry - b.M[2]));
    };
    const auto gradient = [&](int k, int q, double x, double y, double& gx, double& gy) {
        const CutBandCell& b = cut_band_[k];
        const State& W = cut_W_[k];
        if (q == 2) {
            const double T = W[3] / W[0];
            gx = (cut_ugx_[k][3] - T * cut_ugx_[k][0]) / W[0];
            gy = (cut_ugy_[k][3] - T * cut_ugy_[k][0]) / W[0];
            return;
        }
        const double* H = &cut_H_[k][3 * q];
        const double rx = x - b.x, ry = y - b.y;
        gx = cut_ugx_[k][q + 1] + H[0] * rx + H[1] * ry;
        gy = cut_ugy_[k][q + 1] + H[1] * rx + H[2] * ry;
    };
    // a face between two band cells (a: left / bottom, b: right / top), at its wetted midpoint (x, y), per unit length: the face values
    // are the mean of the two fits there; the face gradient is the mean of the two fits' gradients at the midpoint of the segment between
    // the two positions, its component along the segment replaced by the difference of the two fits' values at their positions (exact for a
    // quadratic), then carried to the face point with the mean H
    const auto band_flux = [&](int ka, int kb, bool xface, double x, double y) -> State {
        const CutBandCell &A = cut_band_[ka], &B = cut_band_[kb];
        const double u_f = 0.5 * (value(ka, 0, x, y) + value(kb, 0, x, y));
        const double v_f = 0.5 * (value(ka, 1, x, y) + value(kb, 1, x, y));
        const double ex0 = B.x - A.x, ey0 = B.y - A.y, len = std::hypot(ex0, ey0), ex = ex0 / len, ey = ey0 / len;
        const double sx = 0.5 * (A.x + B.x), sy = 0.5 * (A.y + B.y);
        const auto grad = [&](int q, double& gx, double& gy) {
            double ax, ay, bx, by;
            gradient(ka, q, sx, sy, ax, ay);
            gradient(kb, q, sx, sy, bx, by);
            const double mx = 0.5 * (ax + bx), my = 0.5 * (ay + by);
            const double corr = (value(kb, q, B.x, B.y) - value(ka, q, A.x, A.y)) / len - (mx * ex + my * ey);
            gx = mx + corr * ex;
            gy = my + corr * ey;
            if (q < 2) {
                const double *Ha = &cut_H_[ka][3 * q], *Hb = &cut_H_[kb][3 * q];
                gx += 0.5 * (Ha[0] + Hb[0]) * (x - sx) + 0.5 * (Ha[1] + Hb[1]) * (y - sy);
                gy += 0.5 * (Ha[1] + Hb[1]) * (x - sx) + 0.5 * (Ha[2] + Hb[2]) * (y - sy);
            }
        };
        double ux, uy, vx, vy, Tx, Ty;
        grad(0, ux, uy);
        grad(1, vx, vy);
        grad(2, Tx, Ty);
        if (xface) {
            const double tau_xx = mu * (kMuDiag * ux - kMuOff * vy), tau_xy = mu * (uy + vx);
            return {0.0, tau_xx, tau_xy, u_f * tau_xx + v_f * tau_xy + k_cond * Tx, 0.0};
        }
        const double tau_yy = mu * (kMuDiag * vy - kMuOff * ux), tau_yx = mu * (uy + vx);
        return {0.0, tau_yx, tau_yy, u_f * tau_yx + v_f * tau_yy + k_cond * Ty, 0.0};
    };
    // every face of a band cell: a band-band face once (from the cell on its left / bottom), a face shared with an ordinary cell with
    // the sweep's flux (which the ordinary cell received); each flux enters with + on the left / bottom cell, - on the other
    for (int k = 0; k < nb; ++k) {
        const int c = cut_band_[k].cell, i = c % nx, j = c / nx;
        const int fs[4] = {m.xface(i, j), m.xface(i + 1, j), m.yface(i, j), m.yface(i, j + 1)};
        const int ns4[4] = {c - 1, c + 1, c - nx, c + nx};
        for (int s = 0; s < 4; ++s) {
            const int f = fs[s], n = ns4[s];
            if (!(g.beta[f] > 0.0)) continue;
            if (cut_link_[c] == n || cut_link_[n] == c) continue;   // inside a sliver's control volume: no flux (it would cancel)
            const bool xface = s < 2, upper = s == 1 || s == 3;   // upper: the cell is on the left / bottom of the face
            const int kn = cut_band_of_[n];
            const double sign = upper ? 1.0 : -1.0;
            if (kn < 0) {
                const State F = upper ? sweep_flux(c, n, xface) : sweep_flux(n, c, xface);
                for (int q = 0; q < kNVar; ++q) cut_Rv_[k][q] += sign * F[q];
                continue;
            }
            if (!upper) continue;   // computed from the other cell
            double x, y;
            if (xface) {
                x = m.x0 + (i + 1) * dx;
                y = m.y0 + (j + g.face_mid[f]) * dy;
            } else {
                x = m.x0 + (i + g.face_mid[f]) * dx;
                y = m.y0 + (j + 1) * dy;
            }
            const State F = band_flux(k, kn, xface, x, y);
            const double len = g.beta[f] * (xface ? dy : dx);
            for (int q = 0; q < kNVar; ++q) {
                cut_Rv_[k][q] += F[q] * len;
                cut_Rv_[kn][q] -= F[q] * len;
            }
        }
    }
    // the wall of each cut cell: the stress of its no-slip fit at the wall midpoint on the wall vector (out of the fluid); a static adiabatic wall does no
    // work and conducts no heat, so the energy is untouched. The force of the fluid on the body is minus it.
    double fx = 0.0, fy = 0.0, mz = 0.0, S = 0.0;
    const double L = step_length_2d(dx, dy), inv_h2 = inv_h2_2d(dx, dy);
    for (size_t kc = 0; kc < g.cut.size(); ++kc) {
        const int c = g.cut[kc], k = cut_band_of_[c];
        double ux, uy, vx, vy;   // the fit's velocity gradient at the wall midpoint
        gradient(k, 0, g.wall_mid[kc][0], g.wall_mid[kc][1], ux, uy);
        gradient(k, 1, g.wall_mid[kc][0], g.wall_mid[kc][1], vx, vy);
        const double wx = g.wall_vec[kc][0], wy = g.wall_vec[kc][1];
        const double tau_xx = mu * (kMuDiag * ux - kMuOff * vy), tau_yy = mu * (kMuDiag * vy - kMuOff * ux), tau_xy = mu * (uy + vx);
        const double tx = tau_xx * wx + tau_xy * wy, ty = tau_xy * wx + tau_yy * wy;
        cut_Rv_[k][1] += tx;
        cut_Rv_[k][2] += ty;
        fx -= tx;
        fy -= ty;
        mz -= (g.wall_mid[kc][0] - p.ibm_cx) * ty - (g.wall_mid[kc][1] - p.ibm_cy) * tx;
        // the time step: a cut cell that is not redistributed has a smaller area, its viscous eigenvalue grows as 1 / alpha; a small one
        // takes the step of a whole cell (the weighted state redistribution holds it), a linked sliver that of its control volume (its master's,
        // with the sliver's fluid)
        if (cut_srd_of_[c] < 0 && cut_link_[c] < 0 && cut_link_alpha_[c] < 1.0) {
            const State& W = cut_W_[k];
            const double s = viscous_speed_bound(std::max(std::abs(W[1]), std::abs(W[2])), fluid.sound_speed(W[3], W[0]), L, inv_h2,
                                                 viscous_nu_eff(mu, k_cond, fluid.gamma, W[0]));
            S = std::max(S, s / cut_link_alpha_[c]);
        }
    }
    for (int k = 0; k < nb; ++k) {
        const int c = cut_band_[k].cell, l = cut_lcell(c);
        if (l < 0) continue;
        const double vol = g.alpha[c] * area;
        for (int q = 0; q < kNVar; ++q) R[static_cast<size_t>(l)][q] = cut_Rpre_[k][q] + cut_Rv_[k][q] / vol;
    }
    cut_loads_[0] += fx;
    cut_loads_[1] += fy;
    cut_loads_[2] += mz;
    return S;
}

double Simulation::assemble_3d(const Mesh& m, const BoundaryManager& bm, const ImmersedBoundary* ib,
                               const MusclReconstruction* mu, const Field& U_in, Field& R, const StripHalos* halos) {
    const Field* Uc = &U_in;
    InPlaceForcing guard;
    if (ib) {
        ProfileScope profile(Section::IBMForcing);
        // only the cells of the body change: force U_in itself and put them back at the end (no copy of the field)
        ib->force_in_place(const_cast<Field&>(U_in), fluid, Usaved_);
        guard.set(ib, const_cast<Field*>(&U_in), &Usaved_);
    }
    const Field& Uv = *Uc;
    if (cut3_) cut3_load_zone(Uv);   // the cut-cell wall reads the zone's states (the ghost cells filled)
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    constexpr int D = kHaloDepth;

    TangentialHalos th;
    if (halos) th = {halos->dir, D, halos->lo, halos->hi};
    {
        ProfileScope ps(Section::Boundary);
        bm.apply_boundary_conditions(Uv, UL_, UR_, halos ? &th : nullptr, mu == nullptr);
    }

    // MPI halos (slab layouts, see Halos) override the BC ghosts at interface faces
    Halos mh;
    if (halos) {
        if (halos->dir == 'y') {
            for (int k = 0; k < nz; ++k)
                for (int i = 0; i < nx; ++i) {
                    if (halos->lo)
                        UL_[m.boundary_face(Face::Bottom, k * nx + i)] = (*halos->lo)[((D - 1) * nz + k) * nx + i];
                    if (halos->hi) UR_[m.boundary_face(Face::Top, k * nx + i)] = (*halos->hi)[k * nx + i];
                }
            mh.b = halos->lo;
            mh.t = halos->hi;
        } else {
            for (int s = 0; s < ny * nz; ++s) {
                if (halos->lo) UL_[m.boundary_face(Face::Left, s)] = (*halos->lo)[s * D + D - 1];
                if (halos->hi) UR_[m.boundary_face(Face::Right, s)] = (*halos->hi)[s * D];
            }
            mh.l = halos->lo;
            mh.r = halos->hi;
        }
    }
    const int Dh = (mu && mu->scheme() == Reconstruction::Weno5) ? 3 : D;   // WENO5-Z reads three cells
    mh.depth = Dh;
    if (ib && Dh == 3) mh.narrow = &ib->mask();   // faces near the body: the four-cell stencil
    if (fb_active_) mh.fallback = &fb_cells_;     // positivity_fallback: first-order faces around the flagged cells
    if (fb_active_ && halos) {                    // the flags of the cells of the MPI halos (the faces of the interface are computed by both ranks)
        if (halos->dir == 'y') {
            mh.fallback_b = halos->flag_lo;
            mh.fallback_t = halos->flag_hi;
        } else {
            mh.fallback_l = halos->flag_lo;
            mh.fallback_r = halos->flag_hi;
        }
    }
    // Periodic axes: wrap-around MUSCL halos (the boundary faces are then 2nd order too)
    const bool per[3] = {bm.type(Face::Left) == BCType::Periodic && bm.type(Face::Right) == BCType::Periodic,
                         bm.type(Face::Bottom) == BCType::Periodic && bm.type(Face::Top) == BCType::Periodic,
                         bm.type(Face::Front) == BCType::Periodic && bm.type(Face::Back) == BCType::Periodic};
    if (mu) {
        if (per[0] && !mh.l && !mh.r && nx >= Dh) {
            perL_.resize(static_cast<size_t>(ny) * nz * Dh);
            perR_.resize(perL_.size());
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int d = 0; d < Dh; ++d) {
                        perL_[(k * ny + j) * Dh + d] = Uv[m.cell(nx - Dh + d, j, k)];
                        perR_[(k * ny + j) * Dh + d] = Uv[m.cell(d, j, k)];
                    }
            mh.l = &perL_;
            mh.r = &perR_;
        }
        if (per[1] && !mh.b && !mh.t && ny >= Dh) {
            perB_.resize(static_cast<size_t>(Dh) * nz * nx);
            perT_.resize(perB_.size());
            for (int d = 0; d < Dh; ++d)
                for (int k = 0; k < nz; ++k)
                    for (int i = 0; i < nx; ++i) {
                        perB_[(d * nz + k) * nx + i] = Uv[m.cell(i, ny - Dh + d, k)];
                        perT_[(d * nz + k) * nx + i] = Uv[m.cell(i, d, k)];
                    }
            mh.b = &perB_;
            mh.t = &perT_;
        }
        if (per[2] && nz >= Dh) {
            perF_.resize(static_cast<size_t>(Dh) * ny * nx);
            perK_.resize(perF_.size());
            for (int d = 0; d < Dh; ++d)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        perF_[(d * ny + j) * nx + i] = Uv[m.cell(i, j, nz - Dh + d)];
                        perK_[(d * ny + j) * nx + i] = Uv[m.cell(i, j, d)];
                    }
            mh.f = &perF_;
            mh.bk = &perK_;
        }
        if (fb_active_) {   // positivity_fallback: a wrap-around halo is the other side of the seam, flags included
            mh.fallback_wrap[0] = mh.l == &perL_ && mh.r == &perR_;
            mh.fallback_wrap[1] = mh.b == &perB_ && mh.t == &perT_;
            mh.fallback_wrap[2] = mh.f == &perF_ && mh.bk == &perK_;
        }
        // boundary_order = 2: the physical sides get ghost layers (the BC's own even / odd extension), so that the faces on
        // the boundary are reconstructed like the interior ones. A side that is periodic, an MPI interface (halo already
        // set) or non-reflecting keeps its first-order face states.
        if (mu && p.boundary_order == 2) {
            const auto ghost = [&](Face side, const Field*& slot, Field& buf) {
                if (slot) return;
                const BCType bt = bm.type(side);
                if (bt == BCType::Periodic || bt == BCType::NonReflecting) return;
                if (bm.fill_ghost_slab(Uv, side, Dh, buf)) slot = &buf;
            };
            ghost(Face::Left, mh.l, ghL_);
            ghost(Face::Right, mh.r, ghR_);
            ghost(Face::Bottom, mh.b, ghB_);
            ghost(Face::Top, mh.t, ghT_);
            ghost(Face::Front, mh.f, ghF_);
            ghost(Face::Back, mh.bk, ghK_);
        }
    }

    // MUSCL-Hancock: the face states are advanced by half a step between the reconstruction and the Riemann solves
    const double predictor_dt = (mu && scheme) ? scheme->predictor_half_dt : 0.0;
    if (ib && predictor_dt > 0.0) {   // the cells of the body are not predicted, nor the sides that face them
        mh.solid = &ib->mask();
        if (hancock_sides_.size() != ib->mask().size()) hancock_sides_ = solid_side_mask(m, ib->mask());
        mh.solid_sides = &hancock_sides_;
    }
    if (halos && predictor_dt > 0.0) {                      // MPI strips: the body of the strip, and the neighbours' predicted states
        if (halos->solid) mh.solid = halos->solid;
        if (halos->solid_sides) mh.solid_sides = halos->solid_sides;
        mh.exchange_faces = halos->exchange_faces;
        mh.exchange_axis = halos->dir;
    }
    if (mu && predictor_dt > 0.0) {   // the walls of this (sub)domain: their ghost is made of the predicted state of the cell next to them
        const bool iface[6] = {halos && halos->dir == 'x' && halos->lo, halos && halos->dir == 'x' && halos->hi,
                               halos && halos->dir == 'y' && halos->lo, halos && halos->dir == 'y' && halos->hi, false, false};
        for (int s = 0; s < 6; ++s) {
            const BCType bt = bm.type(static_cast<Face>(s));
            mh.wall_side[s] = !iface[s] && (bt == BCType::Wall || bt == BCType::NoSlip || bt == BCType::MovingWall);
        }
        mh.wall_ghost = [&bm](int side, const State& inner) { return bm.ghost_state(static_cast<Face>(side), inner, 0.0); };
    }
    const bool wrap[3] = {mh.l == &perL_ && mh.r == &perR_, mh.b == &perB_ && mh.t == &perT_, mh.f == &perF_ && mh.bk == &perK_};
    // the viscous residual, added to `Rt`
    const auto viscous_into = [&](Field& Rt) -> double {
        ProfileScope ps(Section::Viscous);
        {
            ProfileScope profile(Section::PadCopy);
            bm.get_padded_U(Uv, Upad_);
        }
        CrossGhosts cg;
        cg.periodic_x = per[0];
        cg.periodic_y = per[1];
        cg.periodic_z = per[2];
        std::vector<double> gh[8];   // MPI cross ghosts: lo a, b, c, d, hi a, b, c, d
        if (halos) {
            const int PX = nx + 2, PY = ny + 2;
            auto P = [&](int ii, int jj, int kk) -> State& {
                return Upad_[(static_cast<size_t>(kk) * PY + jj) * PX + ii];
            };
            if (halos->dir == 'y') {
                for (int k = 0; k < nz; ++k)
                    for (int i = 0; i < nx; ++i) {
                        if (halos->lo) P(i + 1, 0, k + 1) = (*halos->lo)[((D - 1) * nz + k) * nx + i];
                        if (halos->hi) P(i + 1, ny + 1, k + 1) = (*halos->hi)[k * nx + i];
                    }
            } else {
                for (int k = 0; k < nz; ++k)
                    for (int j = 0; j < ny; ++j) {
                        if (halos->lo) P(0, j + 1, k + 1) = (*halos->lo)[(k * ny + j) * D + D - 1];
                        if (halos->hi) P(nx + 1, j + 1, k + 1) = (*halos->hi)[(k * ny + j) * D];
                    }
            }
            cg.dir = halos->dir;
            const double** slots[8] = {&cg.lo_a, &cg.lo_b, &cg.lo_c, &cg.lo_d, &cg.hi_a, &cg.hi_b, &cg.hi_c, &cg.hi_d};
            for (int side = 0; side < 2; ++side) {
                const Field* hal = side == 0 ? halos->lo : halos->hi;
                if (!hal) continue;
                slab_tangential_derivs(fluid, bm, m, halos->dir, adjacent_slab(*hal, halos->dir, side == 0, m),
                                       gh[4 * side], gh[4 * side + 1], gh[4 * side + 2], gh[4 * side + 3]);
                for (int q = 0; q < 4; ++q) *slots[4 * side + q] = gh[4 * side + q].data();
            }
        }
        {
            ProfileScope profile(Section::PadCornerFix);
            bm.fix_padded_corners(Upad_, halos ? (halos->dir == 'x' ? 0 : 1) : -1, halos && halos->lo, halos && halos->hi);
        }
        if (cut3_) {   // the cut-cell wall: the sweep without the band's own faces, into its own field, added here (the same bits as accumulating)
            Field& Rs = cut3_sweep_field();
            const double sv = ns->viscous_residual_3d(Uv, m, Upad_, Rs, &cg, dt_length, false, cut3_viscous_skip(m));
            const int nc = nx * ny * nz;
#pragma omp parallel for schedule(static) if (nc >= kOmpMinWork)
            for (int c = 0; c < nc; ++c)
                for (int q = 0; q < kNVar; ++q) Rt[static_cast<size_t>(c)][q] += Rs[static_cast<size_t>(c)][q];
            return sv;
        }
        return ns->viscous_residual_3d(Uv, m, Upad_, Rt, &cg, dt_length, true);
    };
    const Field* hsrc = nullptr;
    if (predictor_dt > 0.0 && !rhs_sources.empty()) {
        hsrc_.assign(Uv.size(), State{});
        rhs_sources.apply_uniform(m, Uv, hsrc_, scheme->stage_time);
        hsrc = &hsrc_;
    }
    double S;
    const bool fourth = mu && p.fourth_flux();
    // the cut-cell wall reads the stored face fluxes: the two-pass path
    const bool fused_hancock = mu && predictor_dt > 0.0 && fused_recon(*mu, fourth, fb_active_) && !cut3_;
    const bool fused_balance = fused_hancock || (mu && predictor_dt == 0.0 && fused_recon(*mu, fourth, fb_active_) && !cut3_);
    bool fused_balance_4 = false;
    if (fused_hancock) {
        // MUSCL-Hancock in one pass over planes: states, predictor, Riemann solves and flux balance (the two-pass path below gives the same bits)
        ProfileScope ps(Section::Flux);
        long long stayed = 0;
        S = mu->hancock_residual_3d(riemann, UL_, UR_, Uv, m, mh, predictor_dt, wrap, R, &stayed, hsrc);
        hancock_reverted_ += stayed;
    } else if (fused_balance) {
        ProfileScope ps(Section::Flux);   // reconstruction, Riemann solver and flux balance in one pass over planes
        S = mu->muscl_residual_3d(riemann, UL_, UR_, Uv, m, mh, R);
    } else if (fourth && fused_enabled()) {
        ProfileScope ps(Section::Flux);   // flux_quadrature = fourth: the whole step in one pass over tiles
        S = mu->fourth_order_residual_3d(riemann, UL_, UR_, Uv, m, mh, per, R);
        fused_balance_4 = true;
    } else if (fourth) {
        {
            ProfileScope ps(Section::Reconstruct);
            mu->reconstruct_conserved(UL_, UR_, Uv, m, mh);
        }
        ProfileScope ps(Section::Flux);
        S = fourth_order_fluxes(riemann, fluid, UL_, UR_, m, mh, per, F_);
    } else {
        if (mu) {
            ProfileScope ps(Section::Reconstruct);
            mu->reconstruct_3d(UL_, UR_, Uv, m, mh);
            if (cut3_) cut3_reconstruct(bm);   // the cut band: from where the averages sit
        }
        if (predictor_dt > 0.0) {
            ProfileScope ps(Section::Reconstruct);
            hancock_reverted_ += static_cast<long long>(mu->hancock_predict_3d(UL_, UR_, m, predictor_dt, wrap, mh.solid, hsrc, &mh.exchange_faces, mh.solid_sides, mh.exchange_axis));
            mu->hancock_wall_ghosts(UL_, UR_, m, mh);
        }
        ProfileScope ps(Section::Flux);
        S = riemann.compute_flux(UL_, UR_, m, F_);
    }

    ProfileScope divergence_scope(Section::Divergence);
    if (!fused_balance && !fused_balance_4) {
    R.resize(Uv.size());
    const double Ax = m.face_area(0), Ay = m.face_area(1), Az = m.face_area(2), inv_vol = 1.0 / m.cell_volume();
#pragma omp parallel for schedule(static) if (nx * ny * nz >= kOmpMinWork)
    for (int kj = 0; kj < ny * nz; ++kj) {
        const int j = kj % ny, k = kj / ny;
        for (int i = 0; i < nx; ++i) {
            const State& fl = F_[m.xface(i, j, k)];
            const State& fr = F_[m.xface(i + 1, j, k)];
            const State& fb = F_[m.yface(i, j, k)];
            const State& ft = F_[m.yface(i, j + 1, k)];
            const State& ff = F_[m.zface(i, j, k)];
            const State& fk = F_[m.zface(i, j, k + 1)];
            State& r = R[m.cell(i, j, k)];
            for (int q = 0; q < kNVar; ++q)
                r[q] =
                    (((0.0 - (fr[q] * Ax - fl[q] * Ax)) - (ft[q] * Ay - fb[q] * Ay)) - (fk[q] * Az - ff[q] * Az)) * inv_vol;
        }
    }
    if (cut3_) cut3_fluxes(mu, R, S);   // the cells the wall crosses: their wetted faces and the wall
    }

    divergence_scope.stop();
    if (ns) {
        if (cut3_) {   // the band's residual before the viscous term, and its fit (with a reconstruction cut3_reconstruct made it)
            cut3_keep_residuals(R);
            if (!mu) cut3_fit();
        }
        const double s_visc = viscous_into(R);
        S = std::max(S, s_visc);
        if (cut3_) S = std::max(S, cut3_viscous(cut3_sweep_field(), R));
    }

    if (hsrc) {
        // MUSCL-Hancock: the body-force and source terms were computed before the predictor; they join the balance after the viscous term
#pragma omp parallel for schedule(static) if (nx * ny * nz >= kOmpMinWork)
        for (int c = 0; c < nx * ny * nz; ++c)
            for (int q = 0; q < kNVar; ++q) R[c][q] = R[c][q] + (*hsrc)[c][q];
    } else if (!rhs_sources.empty())
        rhs_sources.apply_uniform(m, Uv, R, scheme ? scheme->stage_time : 0.0);
    if (cut3_) cut3_link_residuals(R);   // a sliver and its master move as one control volume
    return S;
}
const Field& Simulation::source_for(const Mesh& m, double stage_time) {
    const std::array<double, 9> key = {static_cast<double>(m.nx), static_cast<double>(m.ny),
                                       static_cast<double>(m.nz), m.dx, m.dy, m.dz, m.x0, m.y0, m.z0};
    if (p.source_unsteady) {
        auto ut = unsteady_source_cache_.find(key);
        if (ut == unsteady_source_cache_.end()) {
            std::array<std::pair<double, Field>, 2> fresh;
            fresh[0].first = fresh[1].first = std::numeric_limits<double>::quiet_NaN();
            ut = unsteady_source_cache_.emplace(key, std::move(fresh)).first;
        }
        auto& slot = ut->second;   // [0] most recent, [1] the one before
        if (slot[0].first == stage_time) return slot[0].second;
        if (slot[1].first == stage_time) {
            std::swap(slot[0], slot[1]);
            return slot[0].second;
        }
        // a miss (also the NaN of a new entry): the older field is replaced
        slot[1].second = evaluate_source(m, p.source, stage_time);
        slot[1].first = stage_time;
        std::swap(slot[0], slot[1]);
        return slot[0].second;
    }
    auto it = source_cache_.find(key);
    if (it == source_cache_.end()) it = source_cache_.emplace(key, evaluate_source(m, p.source)).first;
    return it->second;
}

double Simulation::residual(const Field& Uin, Field& R) {
    update_boundary_values(scheme ? scheme->stage_time : t, boundaries);
    return assemble(mesh, boundaries, p.use_ibm ? ibm.get() : nullptr, muscl.get(), Uin, R, nullptr);
}

// ---------------------------------------------------------------------------
// Checkpoints / hot start
// ---------------------------------------------------------------------------

}   // namespace fv
