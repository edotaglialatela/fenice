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
#include "fv/Surface.hpp"
#ifdef FV_USE_MPI
#include "fv/MPIDecomposition.hpp"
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
    std::ifstream in(project_root() + "/cpp/logo.txt", std::ios::binary);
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

std::string Simulation::body_file_path() const {
    const fs::path f(p.ibm_file);
    if (f.is_absolute()) return f.string();
    const fs::path in_case = fs::path(test_case->source).parent_path() / f;   // next to the case.toml
    if (fs::exists(in_case)) return in_case.string();
    if (fs::exists(f)) return f.string();
    throw std::runtime_error("Body file '" + p.ibm_file + "' not found (looked in " +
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
        p.mu = p.rho_in * p.u_in * p.ibm_length() / p.reynolds;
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

#ifdef FV_USE_MPI
// The communication hooks of a distributed run (AMR leaves or a file mesh) over all ranks.
static CellComm mpi_cell_comm() {
    CellComm comm;
    MPI_Comm_size(MPI_COMM_WORLD, &comm.size);
    MPI_Comm_rank(MPI_COMM_WORLD, &comm.rank);
    comm.allgatherv = [](const double* send, int n, double* recv, const int* counts, const int* displs) {
        MPI_Allgatherv(send, n, MPI_DOUBLE, recv, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
    };
    comm.allreduce_max = [](double v) {
        double g = v;
        MPI_Allreduce(&v, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        return g;
    };
    comm.allreduce_sum = [](double v) {
        double g = v;
        MPI_Allreduce(&v, &g, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        return g;
    };
    comm.exchange = [](const std::vector<std::vector<double>>& send, std::vector<std::vector<double>>& recv) {
        std::vector<MPI_Request> req;
        req.reserve(send.size() + recv.size());
        for (size_t r = 0; r < recv.size(); ++r)
            if (!recv[r].empty()) {
                req.emplace_back();
                MPI_Irecv(recv[r].data(), static_cast<int>(recv[r].size()), MPI_DOUBLE, static_cast<int>(r), 91, MPI_COMM_WORLD,
                          &req.back());
            }
        for (size_t r = 0; r < send.size(); ++r)
            if (!send[r].empty()) {
                req.emplace_back();
                MPI_Isend(send[r].data(), static_cast<int>(send[r].size()), MPI_DOUBLE, static_cast<int>(r), 91, MPI_COMM_WORLD,
                          &req.back());
            }
        MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
    };
    return comm;
}
#endif

bool Simulation::leaf_engine_takes(const SimParams& sp) {
    if (!sp.source.str("mesh_file").empty()) return false;
    if (sp.use_les && sp.les_model == "dmm1") return false;   // (filters on the whole uniform mesh)
    if (sp.use_channel_wall_model) return false;
    if (sp.reconstruction == "weno5")   // (the stencil of the leaves wraps once around a periodic axis)
        for (const auto& [side, n] : {std::pair<std::string, int>{sp.bc_xmin, sp.nx}, {sp.bc_ymin, sp.ny}, {sp.bc_zmin, sp.nz > 1 ? sp.nz : 3}})
            if (lower(side) == "periodic" && n < 3) return false;
    return true;
}

void Simulation::setup(const SimParams& params, bool verbose) {
    p = params;
    if (!p.use_amr && on_leaves()) {   // nothing refines
        p.amr_max_level = p.amr_init_levels = 0;
        p.amr_force_box.clear();
    }
    test_case = &get_test_case(p.test_case);
    if (!test_case->forces.empty() && !p.use_ibm)
        throw std::invalid_argument("[[force]] outputs need use_ibm = true");

    scheme = make_time_scheme(parse_time_scheme(p.time_scheme), p.cfl);

    file_prefix = to_prefix(test_case->key);   // the case name, also for a case given by path
    // AMR runs go to <case>_amr so they don't overwrite the uniform-mesh run.
    const std::string subdir = p.use_amr ? file_prefix + "_amr" : file_prefix;
    exporter = VTKExporter((fs::path(p.output_root) / subdir).string(), verbose, p.vtk_format != "ascii");

    unstructured.reset();
    if (p.source.str("mesh_file").empty())
        for (const auto& entry : p.source.values())
            if (entry.first.rfind("patch.", 0) == 0) throw std::invalid_argument("[[patch]] requires mesh_file");
    if (!p.source.str("mesh_file").empty()) {
        require_file_mesh_case(*test_case);
        fluid = lower(p.eos_type) == "ideal gas" ? EOS::ideal(p.gamma) : EOS::stiffened(p.gamma, p.p_inf);
        riemann = RiemannSolver(fluid, parse_riemann(p.riemann_solver), p.shock_blend);
        mesh = generate_cartesian_mesh(p.Lx, p.Ly, p.nx, p.ny);
        load_boundary_functions();
        boundaries.set_params(bc_params(p));
        CellComm ranks;
#ifdef FV_USE_MPI
        int init = 0, size = 1;
        MPI_Initialized(&init);
        if (init) MPI_Comm_size(MPI_COMM_WORLD, &size);
        if (size > 1) ranks = mpi_cell_comm();
#endif
        unstructured = std::make_unique<Unstructured>(p, test_case->source, std::move(ranks));
        if (verbose)
            std::printf("[MESH] %d-D file mesh: %d cells on %d rank(s), %d on rank 0\n", unstructured->grid.dim, unstructured->cells,
                        unstructured->ranks().size, unstructured->owned);
        if (verbose && p.reconstruction == "muscl")
            std::printf("[SOLVER] Least-squares MUSCL active (Limiter: %s)\n", p.muscl_limiter.c_str());
        // source expressions of a volume mesh see the case's Lz
        if (unstructured->grid.dim == 3) mesh = generate_cartesian_mesh_3d(p.Lx, p.Ly, p.Lz, p.nx, p.ny, 2);
        t = 0;
        return;
    }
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
            const Polygon2D unit = digits.empty() ? load_airfoil(body_file_path()) : naca4(digits);
            const Polygon2D placed = place_airfoil(unit, p.ibm_chord, p.ibm_aoa, p.ibm_cx, p.ibm_cy);
            ibm_factory = [placed, rho = p.rho_in, pout = p.p_out, grav](const Mesh& m) {
                ImmersedBoundary body(m, placed, rho, pout);
                body.set_gravity(grav[0], grav[1], grav[2]);
                return body;
            };
            ibm = std::make_unique<ImmersedBoundary>(ibm_factory(mesh));
            if (verbose)
                std::printf("[IBM] %s, chord %g, %g deg, quarter chord at (%g, %g) -> %d solid cells\n",
                            digits.empty() ? body_file_path().c_str() : p.ibm_shape.c_str(), p.ibm_chord, p.ibm_aoa,
                            p.ibm_cx, p.ibm_cy, ibm->solid_count());
        } else if (p.ibm_surface()) {
            const std::string file = body_file_path();
            const auto surface = std::make_shared<const Surface>(place_surface(load_stl(file), p.ibm_scale, p.ibm_aoa, {p.ibm_cx, p.ibm_cy, p.ibm_cz}));
            const std::array<double, 3>&lo = surface->lo(), &hi = surface->hi();
            if (verbose)
                std::printf("[IBM] %s: %zu triangles, x %g to %g, y %g to %g, z %g to %g, volume %g\n", file.c_str(), surface->mesh().t.size(), lo[0],
                            hi[0], lo[1], hi[1], lo[2], hi[2], tri_mesh_volume(surface->mesh()));
            if (!(lo[0] > mesh.x0 && lo[1] > mesh.y0 && lo[2] > mesh.z0 && hi[0] < mesh.x0 + mesh.Lx && hi[1] < mesh.y0 + mesh.Ly && hi[2] < mesh.z0 + mesh.Lz))
                throw std::invalid_argument("the body's surface must lie inside the domain (see ibm_scale, ibm_cx, ibm_cy, ibm_cz)");
            if (p.ibm_density > 0.0) {   // free to move and turn: from here on (ibm_cx, ibm_cy, ibm_cz), the pivot of the motion and of the moments, is the centre of mass
                const MassProperties mp = mass_properties(surface->mesh());
                p.ibm_mass = p.ibm_density * mp.volume;
                p.ibm_cx = mp.centre[0];
                p.ibm_cy = mp.centre[1];
                p.ibm_cz = mp.centre[2];
                body_inertia_ = mp.inertia;
                for (auto& row : body_inertia_)
                    for (double& v : row) v *= p.ibm_density;
                body_inv_inertia_ = inverse_symmetric(body_inertia_);
                if (verbose)
                    std::printf("[IBM] Density %g: mass %g, centre of mass (%g, %g, %g), inertia about it xx %g yy %g zz %g xy %g xz %g yz %g\n", p.ibm_density,
                                p.ibm_mass, p.ibm_cx, p.ibm_cy, p.ibm_cz, body_inertia_[0][0], body_inertia_[1][1], body_inertia_[2][2],
                                body_inertia_[0][1], body_inertia_[0][2], body_inertia_[1][2]);
            }
            ibm_factory = [surface, rho = p.rho_in, pout = p.p_out, grav](const Mesh& m) {
                ImmersedBoundary body(m, surface, rho, pout);
                body.set_gravity(grav[0], grav[1], grav[2]);
                return body;
            };
            ibm = std::make_unique<ImmersedBoundary>(ibm_factory(mesh));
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
        if (p.ibm_cut() && !on_leaves()) {   // (on the adaptive mesh the engine holds the wall: CellPhysics::ibm_cut)
            // the conservative wall: the cells the wall crosses keep their fluid part; only the cells with no fluid in them are solid,
            // so the ghost fill (the values the reconstruction stencils read inside the body) and the solid reset never touch them
            if (mesh.is3d()) {   // the 3-D wall (SimulationCut3.cpp): its own tables, the same operations
                cut3_setup(verbose);
                scheme->post_stage = [this](Field& Us) { cut3_post_stage(Us); };
                if (p.use_viscous) scheme->scale_residual = [this](Field& R, double dt) { cut_scale_residual(R, dt); };
            } else {
            // the geometry and the wall on a window round the body (the same numbers as on the whole mesh; the cells outside it are fluid)
            const Polygon2D poly = ibm->boundary_polygon();
            int i0 = 0, j0 = 0;
            const Mesh win = cut_window(mesh, poly, i0, j0);
            cut_ = std::make_shared<const CutGeometry>(build_cut_geometry(win, poly, i0, j0));
            std::vector<char> solid(static_cast<size_t>(mesh.num_cells()), 0);
            cut_solid_.clear();
            for (int c = 0; c < win.num_cells(); ++c)
                if (cut_->alpha[static_cast<size_t>(c)] == 0.0) cut_solid_.push_back(mesh.cell(i0 + c % win.nx, j0 + c / win.nx));
            for (const int c : cut_solid_) solid[static_cast<size_t>(c)] = 1;
            ibm->set_mask(solid);
            cut_wall_ = std::make_unique<CutWall2>(win, cut_, *ibm, fluid, riemann, cut_options());
            // every stage's new state: the small cells' states redistributed over their neighbourhoods, a sliver's state its master's
            scheme->post_stage = [this](Field& Us) { cut_post_stage(Us); };
            if (p.use_viscous) scheme->scale_residual = [this](Field& R, double dt) { cut_scale_residual(R, dt); };
            if (verbose)
                std::printf("[IBM] Cut-cell wall: %zu cut cells, %zu small ones redistributed, %zu slivers linked, %zu cells reconstructed "
                            "from their centroids with the wall in the fit (%d from the ghost values)\n", cut_wall_->num_cut(),
                            cut_wall_->num_small(), cut_wall_->num_linked(), cut_wall_->num_band(), cut_wall_->num_fallback());
            if (verbose && p.use_viscous)
                std::printf("[IBM] Cut-cell wall: no-slip, quadratic velocity fit (%d cells keep a linear one)\n", cut_wall_->num_linear());
            }
        }
        // the cut-cell wall always fills its ghost cells (the values its reconstruction reads inside the body) with the curved-wall rule:
        // with a zero normal pressure gradient the band gradients are biased at every curved wall (supersonic vortex: order 1.6 -> 2)
        // (a moving cut wall takes the plain rule: the curved-wall rule assumes a wall at rest)
        ibm->enable_ghost_cells(mesh, !p.use_viscous, !mesh.is3d() && !p.ibm_moving());
        if (verbose)
            std::printf("[IBM] Ghost values (%s) in %d solid cells: the states the stencils read inside the body\n", p.use_viscous ? "no-slip" : "slip",
                        ibm->ghost_count());
        if (ibm->ghost_fallback_count() > 0)
            std::printf("[WARNING] %d ghost cells have no fluid around their image point (a part of the body thinner than the "
                        "stencil): they take the nearest fluid cell, first order there\n", ibm->ghost_fallback_count());
        if (p.ibm_moving()) {
            ibm->enable_motion(p.ibm_cx, p.ibm_cy, p.ibm_cz);
            if (on_leaves()) {   // the leaf engine builds the body again at the pose of the moment (CellFluxEngine::body_changed)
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
                    b.enable_motion(st->px, st->py, st->pz);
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
                    if (p.ibm_density > 0.0) body_.l = times(body_inertia_, {body_.omx, body_.omy, body_.om});
                }
            }
            // the cut-cell wall of a moving body: built at the pose of the start, with the body's motion (mesh, pose and velocities set)
            if (cut_) cut_move(prescribed_pose(0.0), nullptr);
            if (cut3_) cut3_move(prescribed_pose(0.0), nullptr);
            if (p.resume) restore_body_from_checkpoint();
            if (verbose && p.ibm_dynamic())
                std::printf("[IBM] Body driven by the flow: mass %g, springs (%g, %g), dampers (%g, %g), initial velocity (%g, %g)\n", p.ibm_mass,
                            p.ibm_stiff_x, p.ibm_stiff_y, p.ibm_damp_x, p.ibm_damp_y, p.ibm_vx, p.ibm_vy);
            else if (verbose) {
                if (p.ibm_surface())
                    std::printf("[IBM] Prescribed motion: v = (%g, %g, %g), omega = (%g, %g, %g) about (%g, %g, %g)\n", p.ibm_vx, p.ibm_vy, p.ibm_vz,
                                p.ibm_omega_x, p.ibm_omega_y, p.ibm_omega, p.ibm_cx, p.ibm_cy, p.ibm_cz);
                else
                    std::printf("[IBM] Prescribed motion: v = (%g, %g), omega = %g about (%g, %g)\n", p.ibm_vx, p.ibm_vy, p.ibm_omega,
                                p.ibm_cx, p.ibm_cy);
            }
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
        std::printf("[PARAMS] use_muscl is retired: read as reconstruction = %s (set reconstruction alone: none, muscl "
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
        ns = std::make_unique<NavierStokes>(fluid, p.mu, p.pr, p.use_les, p.les_model == "dmm1", p.les_model == "wale");
        ns->set_channel_wall_model(p.use_channel_wall_model);
        ns->set_second_order_boundary(p.boundary_order == 2);
        ns->set_fused_sweep(fused_enabled());
        if (verbose && p.use_les) std::printf("[PHYSICS] Compressible LES enabled (%s)\n", p.les_model.c_str());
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
    if (on_leaves()) {
        const bool per_x = boundaries.type(Face::Left) == BCType::Periodic;
        const bool per_y = boundaries.type(Face::Bottom) == BCType::Periodic;
        const bool per_z = boundaries.type(Face::Front) == BCType::Periodic;
        int size = 1;
#ifdef FV_USE_MPI
        int init = 0;
        MPI_Initialized(&init);
        if (init) MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
        // Regular blocks of leaves without faces between them, where the uniform sweeps always take their fluxes: a reconstruction with midpoint
        // fluxes, no stage repeated on the face list; not where every rank keeps the whole mesh. With a body the blocks keep clear of its wall,
        // which the engine marks: a mesh looks for them only once the engine and the pose of the body are there (initialize_field,
        // load_checkpoint). Several ranks cut their shares from this mesh, which itself is never advanced: its blocks need no marks.
        BlockRule rule;
        if ((size == 1 || !replicated_storage()) && muscl && !p.fourth_flux() && !p.positivity_fallback && !switch_on("FENICE_NO_FUSED") && !switch_on("FENICE_HALO_REACH"))
            rule = {muscl->scheme() == Reconstruction::Weno5 ? 3 : 2, ns != nullptr};
        const BlockRule first = p.use_ibm && size == 1 ? BlockRule{} : rule;
        if (mesh.is3d())   // an octree
            cells = std::make_unique<CellMesh>(CellMesh::make_3d(p.Lx, p.Ly, p.Lz, p.nx, p.ny, p.nz, p.amr_max_level, per_x, per_y,
                                                                 per_z, mesh.x0, mesh.y0, mesh.z0, first));
        else
            cells = std::make_unique<CellMesh>(p.Lx, p.Ly, p.nx, p.ny, p.amr_max_level, per_x, per_y, 0.0, 0.0, first);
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
            fill_body_physics(cell_physics);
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
        cell_engine->fourth_flux = p.fourth_flux();
        cell_engine->set_physics(cell_physics);
        if (p.use_ibm && rule.on()) {
            cells->block_rule = rule;
            cells->block_rule.marks = [e = cell_engine.get()](const CellMesh& m, std::vector<BlockMark>& marks) { e->mark_wall(m, marks); };
        }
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
            // 3-D: a shell of finest leaves around the surface (near_body_surface), wide enough for the ghost cells and their images; the
            // cut-cell wall reads cells up to 6.06 finest widths from the surface (three cells from a cut cell, diagonally): seven
            const int margin = 7 + (p.ibm_moving() ? kCutMoveSlack : 0);   // (as in 2-D)
            cell_adaptor->set_body(ibm_factory, margin);
            if (verbose && p.use_amr) std::printf("[AMR] Body band: %d finest-level cells on both sides of the surface\n", margin);
        } else if (p.use_ibm) {
            // every ghost cell and the cells it reads (and the load probes) at the finest level
            const int M = p.amr_max_level;
            const Mesh fine = generate_cartesian_mesh(p.Lx, p.Ly, p.nx << M, p.ny << M, mesh.x0, mesh.y0);
            // a moving cut-cell wall: the reach of the body at its placement, so the band's width does not depend on the pose a run starts
            // from (a resume builds the same band as the run it continues)
            const bool placed = p.ibm_cut() && p.ibm_moving() && amr_body_;
            const ImmersedBoundary::BodyPose now = placed ? amr_body_->geo : ImmersedBoundary::BodyPose{};
            if (placed) amr_body_->geo.x = amr_body_->geo.y = amr_body_->geo.z = amr_body_->geo.angle = 0.0;
            ImmersedBoundary ib = ibm_factory(fine);
            if (placed) amr_body_->geo = now;
            ib.enable_ghost_cells(fine, !p.use_viscous, true);
            // the cut-cell wall reads up to three cells from a cut cell, and the faces of its band cells read three more (WENO5-Z): a band of
            // at least six cells round the cut cells keeps all of them at the finest level (a fixed width)
            // (a moving cut-cell wall: kCutMoveSlack cells more, so the band is remeshed only after the body has moved on that far)
            const int margin = std::max(6, ib.ghost_reach()) + (p.ibm_moving() ? kCutMoveSlack : 0);
            if (verbose && p.use_amr)
                std::printf("[AMR] Cut-cell wall: finest-level band of %d cells around the body\n", margin);
            if (ib.ghost_fallback_count() > 0)
                std::printf("[WARNING] %d ghost cells have no fluid around their image point (a part of the body thinner than the "
                            "stencil): they take the nearest fluid cell, first order there\n", ib.ghost_fallback_count());
            cell_adaptor->set_body(ibm_factory, margin);
        }
        if (verbose && p.use_amr)
            std::printf("[AMR] Enabled - %d levels, indicator %s (variation %g, refine at %g, join below %g, %d smoothing "
                        "iterations), subcycling active\n",
                        p.amr_max_level, p.amr_indicator.c_str(), p.amr_criterion, p.amr_refine_threshold,
                        p.amr_derefine_threshold, p.amr_diffusion);
#ifdef FV_USE_MPI
        if (size > 1) {
            cell_comm = mpi_cell_comm();
            cell_par = std::make_unique<CellParallel>(*cells, *cell_engine, cell_comm);
        }
#endif
    }

    if (p.positivity_fallback && !on_leaves()) {
        // opt-in repair of a stage that leaves a cell with density or pressure <= 0: the cell joins the flagged set, the stage is repeated
        // with first-order faces around the set (Halos::fallback), until no new cell turns up. A run without the key never gets here.
        fb_cells_.assign(static_cast<size_t>(mesh.num_cells()), 0);
        fb_active_ = false;
        fb_repairs_ = fb_flagged_ = 0;
        fb_solid_ = [this]() -> const std::vector<char>* { return ibm ? &ibm->mask() : nullptr; };
        fb_guard_.mark = [this](const Field& U) {
            const int n = static_cast<int>(U.size());
            bool grew = false;
            const double p_inf = fluid.type == EOS::Type::StiffenedGas ? fluid.p_inf : 0.0;
            // the cut-cell wall: the cells of the body are no part of the solution (their states are never read), so they are not checked
            const std::vector<char>* solid = cut_on() && fb_solid_ ? fb_solid_() : nullptr;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
            for (int c = 0; c < n; ++c) {
                if (solid && (*solid)[static_cast<size_t>(c)]) continue;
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
static void require_ghost_wall(const CellFluxEngine& engine, bool adaptive) {
    if (!engine.ghost_ready())
        throw std::runtime_error("The ghost values of the immersed body could not be set up on the adaptive mesh: the cells around "
                                 "the body are not all at the finest level, or that level has more than 2^31 cells");
    if (engine.cut_wall() && !engine.cut_ready())
        throw std::runtime_error("The cut-cell wall of the immersed body could not be set up on the adaptive mesh: the cells it reads are "
                                 "not all at the finest level");
    std::printf(adaptive ? "[IBM] Cut-cell wall active on the finest-level band\n" : "[IBM] Cut-cell wall active\n");
    if (const CutWall3* wall = engine.cut_wall3(); wall && engine.surface_body()) sim_detail::warn_thin_body(cut_thin_cells3(wall->geometry()));
}

static void mem_trace(const char* where) {
    if (!switch_on("FENICE_MEM_TRACE")) return;
    const MemoryUsage m = memory_usage();
    std::fprintf(stderr, "MEMTRACE %s: resident %.0f MB, peak %.0f MB\n", where, m.current * 1e-6, m.peak * 1e-6);
}

void Simulation::initialize_field() {
    if (unstructured) {
        const auto& c = unstructured->grid.centre;
        U.resize(unstructured->owned);
        start_step = 0;
        if (p.resume && fs::exists(checkpoint_path())) {
            start_step = unstructured->restore(checkpoint_path(), U, t);
            return;
        }
        // Evaluate the case expressions at one centroid at a time with the case domain lengths. The point mesh of a volume
        // run is 3-D (two equal layers), so that regions are tested against z as well.
        const bool volume = unstructured->grid.dim == 3;
        Mesh point = volume ? generate_cartesian_mesh_3d(p.Lx, p.Ly, p.Lz, 1, 1, 2) : generate_cartesian_mesh(p.Lx, p.Ly, 1, 1);
        point.dx = point.dy = 0;
        if (volume) point.dz = 0;
        for (size_t i = 0; i < U.size(); ++i) {
            point.x0 = c.x[i];
            point.y0 = c.y[i];
            if (volume) point.z0 = c.z[i];
            U[i] = test_case->initialize(point, fluid, p.source).front();
        }
        return;
    }
    if (test_case->requires_viscosity && !ns)
        std::printf("[WARNING] This test case requires Navier-Stokes - viscous physics is off!\n");

    mem_setup_ = memory_usage();
    // An adaptive run needs a global field only for a hot start (interpolated onto the leaves)
    const bool uniform = flat();   // a uniform run on the leaves: they take their cells of the whole field, as it is made or read
    const bool global_field = !cells || p.use_hot_start || uniform;
    if (global_field) U = p.use_hot_start ? load_hot_start(p.hot_start_file) : initial_field();
    start_step = 0;
    if (p.resume) start_step = load_checkpoint();

    // A fresh start (also resume without a checkpoint) is forced; a restored state already is
    if (p.use_ibm && start_step == 0 && !cells) ibm->apply_forcing(U, fluid);
    if (cut_ && start_step == 0) cut_link_states(U);   // a linked sliver starts from its control volume's average
    if (cut3_ && start_step == 0) cut3_link_states(U);
    if (!cells) return;

    if (p.use_hot_start && !uniform) {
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
    const bool fresh = start_step == 0, make_leaves = fresh || uniform;   // (the checkpoint of a uniform run has no leaves)
    const bool distributed_init = make_leaves && cell_par && !replicated_storage();
    if (distributed_init) {
        {   // the base topology is only needed to cut the first share
            CellMesh topo(*cells);
            topo.U = Field();
            topo.block_rule = BlockRule{};
            topo.set_faceless(true);
            for (int k = 0; k < p.amr_init_levels; ++k)
                if (!topo.adapt(std::vector<char>(static_cast<size_t>(topo.num_leaves()), 1))) break;
            mem_trace("base topology");
            cell_par->init_adapt(topo, *cell_adaptor, [this](CellMesh& m) { fill_cells(m); });
        }
        if (p.use_ibm) require_ghost_wall(*cell_engine, p.use_amr);
        if (p.use_ibm && fresh) {
            cell_engine->solid_reset(*cells, cells->U);
            cell_par->exchange_solid();
        }
        if (cell_engine->cut_ready() && fresh) cell_engine->cut_link_states(*cells, cells->U);   // (collective) a linked sliver starts from its control volume's average
        mem_trace("init_adapt done");
        cell_par->reset_timers();   // the report of the remesh counts the time loop only
        if (switch_on("FENICE_HALO_REACH") && cell_comm.rank == 0)
            std::printf("[AMR] FENICE_HALO_REACH needs the whole mesh: use a serial run or FENICE_REPLICATED_REMESH=1\n");
    } else if (make_leaves) {
        // The initial condition is evaluated at each leaf's own resolution, so refined leaves see the exact initial
        // discontinuities rather than their interpolation from the base grid
        fill_cells(*cells);
        if (cells->block_rule.marks) cells->refind_blocks();   // (the base mesh was made before the engine knew the body)
        cell_engine->build(*cells);
        mem_trace("base built");
        for (int k = 0; k < p.amr_init_levels; ++k) {
            if (!cells->adapt(std::vector<char>(static_cast<size_t>(cells->num_leaves()), 1))) break;
            cell_engine->build(*cells);
            fill_cells(*cells);
        }
        mem_trace("init levels");
        cell_adaptor->init_adapt([this](CellMesh& m) { fill_cells(m); });
        if (p.use_ibm) require_ghost_wall(*cell_engine, p.use_amr);
        if (p.use_ibm && fresh) cell_engine->solid_reset(*cells, cells->U);
        if (cell_engine->cut_ready() && fresh) cell_engine->cut_link_states(*cells, cells->U);   // a linked sliver starts from its control volume's average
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
    if (uniform) Field().swap(U);   // (the leaves hold the state now)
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
    if (flat()) {
        for (int c = 0; c < m.num_leaves(); ++c) {
            const size_t q = static_cast<size_t>(c);
            m.U[q] = U[static_cast<size_t>(mesh.cell(m.ci[q], m.cj[q], m.dim == 3 ? m.ck[q] : 0))];
        }
        return;
    }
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

// Reconstruction and Riemann solver in one pass (MusclReconstruction::muscl_fluxes, muscl_residual): MUSCL, WENO3-Z and WENO5-Z on the vector kernels; the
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

double Simulation::assemble_fourth_strip(const Mesh& m, const BoundaryManager& bm, const MusclReconstruction* mu, const Field& U_in, Field& R,
                                         const StripHalos& h) {
    constexpr int E = 3;   // the layers of each halo that the owned fluxes read: reconstruction stencil of the interface faces
    if (h.depth < E) throw std::logic_error("flux_quadrature = fourth needs strip halos three cells deep");
    for (Face f : {Face::Left, Face::Right, Face::Bottom, Face::Top, Face::Front, Face::Back})
        if (bm.type(f) == BCType::MassflowInlet || bm.type(f) == BCType::NonReflecting)
            throw std::invalid_argument("flux_quadrature = fourth with MPI does not support the mass-flow inlet or the non-reflecting outlet yet");
    const int D = h.depth, nx = m.nx, ny = m.ny, nz = m.nz;
    const bool ydir = h.dir == 'y';
    const int elo = h.lo ? E : 0, ehi = h.hi ? E : 0;
    Mesh e = m;
    if (ydir) {
        e.ny = ny + elo + ehi;
        e.Ly = e.ny * m.dy;
        e.y0 = m.y0 - elo * m.dy;
    } else {
        e.nx = nx + elo + ehi;
        e.Lx = e.nx * m.dx;
        e.x0 = m.x0 - elo * m.dx;
    }
    Field Ue(static_cast<size_t>(e.num_cells()));
    for (int k = 0; k < nz; ++k)
        for (int je = 0; je < e.ny; ++je)
            for (int ie = 0; ie < e.nx; ++ie) {
                State s;
                if (ydir) {
                    const int j = je - elo;
                    if (j < 0) s = (*h.lo)[(static_cast<size_t>(D + j) * nz + k) * nx + ie];
                    else if (j >= ny) s = (*h.hi)[(static_cast<size_t>(j - ny) * nz + k) * nx + ie];
                    else s = U_in[m.cell(ie, j, k)];
                } else {
                    const int i = ie - elo;
                    if (i < 0) s = (*h.lo)[(static_cast<size_t>(k) * ny + je) * D + (D + i)];
                    else if (i >= nx) s = (*h.hi)[(static_cast<size_t>(k) * ny + je) * D + (i - nx)];
                    else s = U_in[m.cell(i, je, k)];
                }
                Ue[e.cell(ie, je, k)] = s;
            }
    // the sides of the strip's cut axis that face a neighbour are interior to the sub-domain's data: a zero-gradient side there (its faces are
    // not owned and the states are those of real cells, so they cannot raise the wave speed above the real maximum)
    BoundaryManager be(e, fluid);
    be.set_params(bm.params());
    for (Face f : {Face::Left, Face::Right, Face::Bottom, Face::Top, Face::Front, Face::Back}) be.set_type(f, bm.type(f));
    if (ydir) {
        if (h.lo) be.set_type(Face::Bottom, BCType::Transmissive);
        if (h.hi) be.set_type(Face::Top, BCType::Transmissive);
    } else {
        if (h.lo) be.set_type(Face::Left, BCType::Transmissive);
        if (h.hi) be.set_type(Face::Right, BCType::Transmissive);
    }
    Field Re;
    // only the owned faces count in the wave speed
    fourth_box_.on = true;
    fourth_box_.box = SpeedBox{ydir ? 0 : elo, ydir ? nx : elo + nx, ydir ? elo : 0, ydir ? elo + ny : ny, 0, nz};
    double S;
    try {
        S = assemble(e, be, nullptr, mu, Ue, Re, nullptr);
    } catch (...) {
        fourth_box_.on = false;
        throw;
    }
    fourth_box_.on = false;
    R.resize(U_in.size());
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) R[m.cell(i, j, k)] = Re[e.cell(ydir ? i : i + elo, ydir ? j + elo : j, k)];
    return S;
}

double Simulation::assemble(const Mesh& m, const BoundaryManager& bm, const ImmersedBoundary* ib,
                            const MusclReconstruction* mu, const Field& U_in, Field& R, const StripHalos* halos) {
    if (halos && mu && p.fourth_flux()) return assemble_fourth_strip(m, bm, mu, U_in, R, *halos);
    if (m.is3d()) return assemble_3d(m, bm, ib, mu, U_in, R, halos);
    const Field* Uc = &U_in;
    InPlaceForcing guard;
    if (ib) {
        ProfileScope profile(Section::IBMForcing);
        // only the cells of the body change: force U_in itself and put them back at the end (no copy of the field)
        ib->force_in_place(const_cast<Field&>(U_in), fluid, Usaved_);
        guard.set(ib, const_cast<Field*>(&U_in), &Usaved_);
    }
    if (cut_ && ns && !cut_wall_->implicit_ready()) cut_wall_->implicit_setup(*ns, [this](int c) { return cut_wlcell(c) >= 0; });
    if (cut_) cut_load_zone(*Uc);   // the cut-cell wall reads the zone's states (the ghost cells filled)
    const int nx = m.nx, ny = m.ny, nxf = m.num_xfaces();
    // the cut-cell wall: the fused pass takes its face states and keeps the fluxes it reads (cut_face_override); the fourth-order flux and
    // the positivity repairs keep the two passes (the same bits)
    const bool cut_fused = cut_ && cut_fused_ && fused_enabled() && !(mu && p.fourth_flux()) && !fb_active_;
    const bool fused = fused_enabled() && (!cut_ || cut_fused);
    const int D = halos ? halos->depth : kHaloDepth;   // slices of the strip halos (3 with WENO5-Z)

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
    // WENO5-Z reads three cells: its periodic halos and ghost layers are three deep (the strip halos too)
    const int Dh = (mu && mu->scheme() == Reconstruction::Weno5) ? 3 : D;
    mh.depth = Dh;
    if (ib && Dh == 3) mh.narrow = &ib->mask();   // faces near the body: the four-cell stencil
    if (!ib && halos && halos->solid && Dh == 3) {   // (MPI: the strip's cells and those of the halos)
        mh.narrow = halos->solid;
        if (halos->dir == 'y') {
            mh.narrow_b = halos->solid_lo;
            mh.narrow_t = halos->solid_hi;
        } else {
            mh.narrow_l = halos->solid_lo;
            mh.narrow_r = halos->solid_hi;
        }
    }
    if (fb_active_ && cut_on() && !halos) cut_zone_flags();   // (MPI: before the flags' halo exchange)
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
    if (mu && fused && fused_recon(*mu, fourth, fb_active_)) {
        // reconstruction, Riemann solver and flux balance in one pass over tiles: the face fluxes are not stored
        FaceOverride ov;
        if (cut_) ov = cut_face_override(m, true);
        ProfileScope ps(Section::Flux);
        S = mu->muscl_residual(riemann, UL_, UR_, *Uc, m, mh, R, cut_ ? &ov : nullptr);
    } else if (fourth && fused) {
        // flux_quadrature = fourth: reconstruction, point values, Riemann solves, correction and balance in one pass over rows
        ProfileScope ps(Section::Flux);
        const bool per[2] = {per_x, per_y};
        S = mu->fourth_order_residual_2d(riemann, UL_, UR_, *Uc, m, mh, per, R, fourth_box_.on ? &fourth_box_.box : nullptr);
    } else if (!mu && fused) {
        FaceOverride ov;
        if (cut_) ov = cut_face_override(m, false);
        ProfileScope ps(Section::Flux);   // first order: the same pass, the states of the faces are the cells
        S = riemann.first_order_residual_2d(UL_, UR_, *Uc, m, R, cut_ ? &ov : nullptr);
    } else {
        if (fourth) {
            {
                ProfileScope ps(Section::Reconstruct);
                mu->reconstruct_conserved(UL_, UR_, *Uc, m, mh);
            }
            ProfileScope ps(Section::Flux);
            const bool per[3] = {per_x, per_y, false};
            S = fourth_order_fluxes(riemann, fluid, UL_, UR_, m, mh, per, F_, fourth_box_.on ? &fourth_box_.box : nullptr);
        } else {
        if (mu) {
            ProfileScope ps(Section::Reconstruct);
            mu->reconstruct(UL_, UR_, *Uc, nx, ny, mh);
        }
        if (mu && cut_) {   // the cut band: from where the averages sit
            ProfileScope ps(Section::Reconstruct);
            ProfileScope pc(Section::CutResidual);
            {
                const long long f0 = cut_wall_->num_first_order();
                cut_wall_->reconstruct(
                    [this](int f, bool right, const State& st) {
                        const int lf = cut_wlface(f);
                        if (lf >= 0) (right ? UR_ : UL_)[static_cast<size_t>(lf)] = st;
                    },
                    fb_active_ ? &cut_fo_ : nullptr);
                cut_first_order_ += cut_wall_->num_first_order() - f0;
            }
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
    }
    if (cut_) {   // the cells the wall crosses: their wetted faces and the wall
        ProfileScope pc(Section::CutResidual);
        cut_wall_->fluxes(
            mu != nullptr, [this](int c) { return cut_wlcell(c) >= 0; }, [this](int f) { return &F_[static_cast<size_t>(cut_wlface(f))]; },
            [this, &R](int c, const State& r) { R[static_cast<size_t>(cut_wlcell(c))] = r; }, S);
    }
    if (ns) {
        if (cut_) {   // the band's residual before the viscous term (the wall's viscous pass rebuilds the band's viscous part), and its fit
            ProfileScope pc(Section::CutResidual);
            cut_wall_->keep_residuals([this](int c) { return cut_wlcell(c) >= 0; },
                                      [this, &R](int c) -> const State& { return R[static_cast<size_t>(cut_wlcell(c))]; });
            if (!mu) cut_wall_->fit();
        }
        const double s_visc = viscous_into(R);
        S = std::max(S, s_visc);
        if (cut_) {
            ProfileScope pc(Section::CutResidual);
            S = std::max(S, cut_wall_->viscous(*ns, nullptr, [this](int c) { return cut_wlcell(c) >= 0; },
                                               [this, &R](int c, const State& r) { R[static_cast<size_t>(cut_wlcell(c))] = r; }));
            cut_store_implicit(*Uc);
        }
    }

    if (!rhs_sources.empty()) rhs_sources.apply_uniform(m, *Uc, R, scheme ? scheme->stage_time : 0.0);
    if (cut_) {
        cut_link_residuals(R);   // a sliver and its master move as one control volume
        cut_loads_ = cut_wall_->loads();
        if (p.ibm_moving()) cut_record_stage(cut_wall_->wall_power(), cut_wall_->wall_convected());
    }
    return S;
}

// ---------------------------------------------------------------------------
void Simulation::fill_body_physics(CellPhysics& ph) const {
    if (!p.use_ibm) return;
    ph.ibm_factory = ibm_factory;
    ph.ibm_slip = !p.use_viscous;
    ph.cut_options.viscous = p.use_viscous;
    ph.cut_options.shock_blend = p.shock_blend;
    ph.cut_options.cx = p.ibm_cx;
    ph.cut_options.cy = p.ibm_cy;
    ph.cut_round = lower(p.ibm_shape) == "cylinder" || lower(p.ibm_shape) == "sphere";   // (a spin moves no geometry)
    {   // the octree's 3-D wall
        CutWall3::Options& o3 = ph.cut_options3;
        const auto is_wall = [](BCType t) { return t == BCType::Wall || t == BCType::NoSlip || t == BCType::MovingWall; };
        o3.viscous = p.use_viscous;
        o3.equilibrium = p.ibm_wall_model == "equilibrium";
        o3.shock_blend = p.shock_blend;
        o3.cx = p.ibm_cx;
        o3.cy = p.ibm_cy;
        o3.sphere = lower(p.ibm_shape) == "sphere";
        o3.surface = p.ibm_surface();
        o3.round = ph.cut_round;
        o3.radius = p.ibm_radius;
        o3.zper = parse_bc(p.bc_zmin) == BCType::Periodic && parse_bc(p.bc_zmax) == BCType::Periodic;
        o3.wall_lo = is_wall(parse_bc(p.bc_zmin));
        o3.wall_hi = is_wall(parse_bc(p.bc_zmax));
        ph.cut_cz = p.ibm_cz;
    }
}

// Cut-cell wall in 2-D: the host side of CutWall2 (the zone's states, the strip's cells and faces)
// ---------------------------------------------------------------------------

FaceOverride Simulation::cut_face_override(const Mesh& m, bool reconstructed) {
    ProfileScope profile(Section::CutResidual);
    const size_t nf = static_cast<size_t>(m.num_faces());
    if (cut_ovr_.size() != nf) {
        cut_ovr_.assign(nf, 0);
        cut_ovr_set_.clear();
    }
    for (const int f : cut_ovr_set_) cut_ovr_[static_cast<size_t>(f)] = 0;
    cut_ovr_set_.clear();
    const auto mark = [this](int f, unsigned char bit) {
        if (!cut_ovr_[static_cast<size_t>(f)]) cut_ovr_set_.push_back(f);
        cut_ovr_[static_cast<size_t>(f)] |= bit;
    };
    // the fluxes the wall reads: the faces of its zone's cells (those of the cut cells among them)
    for (const int c : cut_wall_->zone()) {
        const int l = cut_wlcell(c);
        if (l < 0) continue;
        const int i = l % m.nx, j = l / m.nx;
        for (const int f : {m.xface(i, j, 0), m.xface(i + 1, j, 0), m.yface(i, j, 0), m.yface(i, j + 1, 0)}) mark(f, 4);
    }
    // with a reconstruction, the band's face states (as the two passes write them after the reconstruction)
    if (reconstructed) {
        const long long f0 = cut_wall_->num_first_order();
        // (the wall writes its face states from several threads; every one of these faces is in cut_ovr_set_ already: a face of a band cell
        // the strip holds is a face of a zone cell it holds, marked above, so a bit is all that is left to add)
        unsigned char* bits = cut_ovr_.data();
        cut_wall_->reconstruct(
            [this, bits](int f, bool right, const State& st) {
                const int lf = cut_wlface(f);
                if (lf < 0) return;
                (right ? UR_ : UL_)[static_cast<size_t>(lf)] = st;
                const unsigned char bit = right ? 2 : 1;
#pragma omp atomic
                bits[lf] |= bit;
            },
            nullptr);
        cut_first_order_ += cut_wall_->num_first_order() - f0;
    }
    FaceOverride ov;
    ov.bits = &cut_ovr_;
    ov.F = &F_;
    return ov;
}

void Simulation::cut_link_residuals(Field& R) const {
    ProfileScope profile(Section::CutResidual);
    // MPI: the residuals of the members other strips own (a group may straddle a strip interface)
    std::vector<State> remote;
    if (cut_strip_) cut_strip_->fetch_links(R, remote);
    const auto residual_of = [&](int c) -> const State& {
        const int l = cut_wlcell(c);
        if (l >= 0) return R[static_cast<size_t>(l)];
        const std::vector<int>& lr = cut_strip_->link_remote;   // (mesh cells)
        const int mc = cut_mcell(c);
        const auto it = std::lower_bound(lr.begin(), lr.end(), mc);
        if (it == lr.end() || *it != mc) throw std::logic_error("cut-cell wall: a linked cell's residual was not fetched");
        return remote[static_cast<size_t>(it - lr.begin())];
    };
    cut_wall_->link_residuals([this](int c) { return cut_wlcell(c) >= 0; }, residual_of,
                              [this, &R](int c, const State& r) { R[static_cast<size_t>(cut_wlcell(c))] = r; });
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

int Simulation::cut_mcell(int w) const {
    const int wnx = cut_wall_->mesh().nx;
    return mesh.cell(cut_->i0 + w % wnx, cut_->j0 + w / wnx);
}

int Simulation::cut_mface(int w) const {
    const Mesh& wm = cut_wall_->mesh();
    const int nxf = (wm.nx + 1) * wm.ny;
    if (w < nxf) return mesh.xface(cut_->i0 + w % (wm.nx + 1), cut_->j0 + w / (wm.nx + 1));
    const int r = w - nxf;
    return mesh.yface(cut_->i0 + r % wm.nx, cut_->j0 + r / wm.nx);
}

int Simulation::cut_wcell(int c) const {
    const Mesh& wm = cut_wall_->mesh();
    const int i = c % mesh.nx - cut_->i0, j = c / mesh.nx - cut_->j0;
    return i >= 0 && i < wm.nx && j >= 0 && j < wm.ny ? wm.cell(i, j) : -1;
}

double Simulation::cut_alpha(int c) const {
    const int w = cut_wcell(c);
    return w < 0 ? 1.0 : cut_->alpha[static_cast<size_t>(w)];
}

void Simulation::cut_link_states(Field& U) const {
    Field Uw(static_cast<size_t>(cut_wall_->mesh().num_cells()), State{});
    for (const std::vector<int>& grp : cut_wall_->link_groups())
        for (const int c : grp) Uw[static_cast<size_t>(c)] = U[static_cast<size_t>(cut_mcell(c))];
    cut_wall_->link_states(Uw);
    for (const std::vector<int>& grp : cut_wall_->link_groups())
        for (const int c : grp) U[static_cast<size_t>(cut_mcell(c))] = Uw[static_cast<size_t>(c)];
}

std::vector<int> Simulation::cut_zone_mesh_cells() const {
    std::vector<int> out;
    out.reserve(cut_wall_->zone().size());
    for (const int c : cut_wall_->zone()) out.push_back(cut_mcell(c));
    return out;
}

std::vector<std::vector<int>> Simulation::cut_groups_mesh_cells() const {
    std::vector<std::vector<int>> out;
    for (const std::vector<int>& grp : cut_wall_->link_groups()) {
        out.emplace_back();
        for (const int c : grp) out.back().push_back(cut_mcell(c));
    }
    return out;
}

void Simulation::cut_record_stage(double power, const std::vector<State>& convected) {
    if (fb_active_ && !cut_powers_.empty()) {   // positivity_fallback: a repeated stage replaces its records
        cut_powers_.back() = power;
        cut_convs_.back() = convected;
        return;
    }
    cut_powers_.push_back(power);
    cut_convs_.push_back(convected);
}

void Simulation::cut_zone_flags() {
    const size_t n = fb_cells_.size();
    cut_fo_local_.assign(n, State{});
    for (size_t c = 0; c < n; ++c) cut_fo_local_[c][0] = fb_cells_[c] ? 1.0 : 0.0;
    if (cut_) {   // 2-D: per cell of the mesh, set over the zone
        cut_zone_values(cut_fo_local_, cut_fo_zone_);
        cut_fo_.assign(cut_fo_zone_.size(), 0);
        for (const int c : cut_wall_->zone()) cut_fo_[static_cast<size_t>(c)] = cut_fo_zone_[static_cast<size_t>(c)][0] != 0.0 ? 1 : 0;
    } else {   // 3-D: per zone slot
        cut3_zone_values(cut_fo_local_, cut_fo_zone_);
        cut_fo_.assign(cut_fo_zone_.size(), 0);
        for (size_t t = 0; t < cut_fo_zone_.size(); ++t) cut_fo_[t] = cut_fo_zone_[t][0] != 0.0 ? 1 : 0;
    }
    const auto at = [this](int c) -> char& { return cut_fo_[static_cast<size_t>(cut_ ? c : cut3_->slot(c))]; };
    for (const std::vector<int>& grp : cut_ ? cut_wall_->link_groups() : cut3_->link_groups()) {
        if (std::none_of(grp.begin(), grp.end(), [&](int c) { return at(c) != 0; })) continue;
        for (const int c : grp) {   // a sliver and its master are one control volume: all of it first order
            at(c) = 1;
            const int l = cut_ ? cut_wlcell(c) : cut_lcell(c);
            if (l >= 0) fb_cells_[static_cast<size_t>(l)] = 1;
        }
    }
}

void Simulation::cut_load_zone(const Field& U) {
    ProfileScope profile(Section::CutResidual);
    cut_zone_values(U, cut_wall_->states());
}

void Simulation::cut_zone_values(const Field& U, Field& Ug) {
    if (Ug.size() != cut_wall_->states().size()) Ug.assign(cut_wall_->states().size(), State{});
    const std::vector<int>& zone = cut_wall_->zone();
    if (!cut_strip_) {
        for (const int c : zone) Ug[static_cast<size_t>(c)] = U[static_cast<size_t>(cut_mcell(c))];
        return;
    }
    cut_strip_->fetch_zone(U, cut_remote_);
    size_t r = 0;
    for (const int c : zone) {
        const int l = cut_wlcell(c);
        if (l >= 0) {
            Ug[static_cast<size_t>(c)] = U[static_cast<size_t>(l)];
            continue;
        }
        if (r >= cut_remote_.size() || cut_strip_->zone_remote[r] != cut_mcell(c))   // (the fetch returns mesh cells, ascending like the zone)
            throw std::logic_error("cut-cell wall: the zone fetch does not match the zone");
        Ug[static_cast<size_t>(c)] = cut_remote_[r++];
    }
}

void Simulation::cut_store_implicit(const Field& U) {
    cut_imp_l_.clear();
    cut_imp_D_.clear();
    const std::vector<CutWall2::ImplicitCell>& cells = cut3_ ? cut3_->implicit_cells() : cut_wall_->implicit_cells();
    for (const CutWall2::ImplicitCell& e : cells) {
        const int l = cut3_ ? cut_lcell(e.cell) : cut_wlcell(e.cell);
        if (l < 0) continue;
        const double inv_rho = 1.0 / U[static_cast<size_t>(l)][0];
        cut_imp_l_.push_back(l);
        cut_imp_D_.push_back({e.d[0] * inv_rho, e.d[1] * inv_rho, e.d[2] * inv_rho});
    }
}

void Simulation::cut_scale_residual(Field& R, double dt) const {
    for (size_t i = 0; i < cut_imp_l_.size(); ++i) {
        State& r = R[static_cast<size_t>(cut_imp_l_[i])];
        for (int a = 0; a < 3; ++a) r[static_cast<size_t>(kMom[a])] /= (1.0 - dt * cut_imp_D_[i][static_cast<size_t>(a)]);
    }
}

void Simulation::cut_post_stage(Field& U) {
    ProfileScope profile(Section::CutStage);
    cut_zone_values(U, cut_wall_->states());
    cut_wall_->post_stage();
    const Field& Ug = cut_wall_->states();
    for (const int c : cut_wall_->touched()) {
        const int l = cut_wlcell(c);
        if (l >= 0) U[static_cast<size_t>(l)] = Ug[static_cast<size_t>(c)];
    }
    for (const std::vector<int>& grp : cut_wall_->link_groups())
        for (size_t t = 1; t < grp.size(); ++t) {
            const int l = cut_wlcell(grp[t]);
            if (l >= 0) U[static_cast<size_t>(l)] = Ug[static_cast<size_t>(grp[t])];
        }
}

CutWall2::Options Simulation::cut_options() const {
    CutWall2::Options opt;
    opt.viscous = p.use_viscous;
    opt.shock_blend = p.shock_blend;
    opt.cx = p.ibm_cx;
    opt.cy = p.ibm_cy;
    if (p.ibm_moving()) {   // the moment about the pivot where it is now, the wall's velocity from the pose
        opt.moving = true;
        opt.round = lower(p.ibm_shape) == "cylinder";   // a circle turns about its centre
        opt.cx += ibm->built_pose().x;
        opt.cy += ibm->built_pose().y;
    }
    return opt;
}

void Simulation::cut_move(const ImmersedBoundary::BodyPose& pose, Field* U, const CutView* io) {
    ProfileScope profile(Section::CutMove);
    const ImmersedBoundary::BodyPose& old = ibm->built_pose();
    const double travel = std::max(std::abs(pose.x - old.x) / mesh.dx, std::abs(pose.y - old.y) / mesh.dy) +
                          std::abs(pose.angle - old.angle) * ibm->rotation_reach() / std::min(mesh.dx, mesh.dy);
    std::vector<std::pair<int, State>> given;   // the step's transpiration, given back (cut_added_: mesh cells)
    given.swap(cut_added_);
    const double dt = cut_step_dt_;
    cut_step_dt_ = 0.0;
    if (U && travel == 0.0) {   // the geometry stays (a circle turns about its centre, a body at rest): the wall's velocity, the amounts back
        std::vector<int> cells;
        for (const auto& e : given) cells.push_back(e.first);
        if (io) io->load(cells, *U);
        const double area = mesh.cell_area();
        for (const auto& e : given) {
            const double vol = cut_alpha(e.first) * area;
            for (int q = 0; q < kNVar; ++q) (*U)[static_cast<size_t>(e.first)][q] += e.second[q] / vol;
        }
        if (io) io->store(cells, *U);
        ibm->set_velocity(pose.u, pose.v);
        ibm->set_angular_velocity(pose.omega);
        return;
    }
    if (travel > 0.5) throw std::runtime_error("the cut-cell wall: the moving body travelled more than half a cell in a step (lower the CFL number)");
    // the velocity of the wall during the step that ends here: the rigid motion of the pose it was built at (copied before the body is placed
    // at the new one); a circle's rotation is along the wall, so only its translation sweeps
    const bool round = lower(p.ibm_shape) == "cylinder";
    const double ub = ibm->pose().u, vb = ibm->pose().v, om = round ? 0.0 : ibm->pose().omega;
    const double px = p.ibm_cx + old.x, py = p.ibm_cy + old.y;
    const auto wall_velocity = [=](double x, double y, double& u, double& v) {
        u = ub - om * (y - py);
        v = vb + om * (x - px);
    };
    const Polygon2D old_poly = ibm->boundary_polygon();   // the body's motion over the step (before `old`, the built pose, moves on)
    const double move_x = pose.x - old.x, move_y = pose.y - old.y, turn = round ? 0.0 : pose.angle - old.angle;
    ibm->set_pose(mesh, pose, false);   // the body at the pose (its geometry; the mask is the wall's, below)
    const Polygon2D poly = ibm->boundary_polygon();
    // the window: with the states, kept while the new pose's window lies in it; else the window of the new pose with its slack
    // (cut_move_window), on which the old geometry is built again (the geometry does not depend on its window)
    const auto inside = [](int a0, int b0, const Mesh& a, int c0, int d0, const Mesh& b) {
        return a0 >= c0 && b0 >= d0 && a0 + a.nx <= c0 + b.nx && b0 + a.ny <= d0 + b.ny;
    };
    int ni0 = 0, nj0 = 0;
    const Mesh need = cut_window(mesh, poly, ni0, nj0);
    Mesh win = cut_wall_->mesh();
    int i0 = cut_->i0, j0 = cut_->j0;
    std::shared_ptr<const CutGeometry> from = cut_;
    if (!U || !inside(ni0, nj0, need, i0, j0, win)) {
        win = cut_move_window(mesh, poly, i0, j0);
        if (U) {
            int oi0 = 0, oj0 = 0;
            const Mesh old_need = cut_window(mesh, old_poly, oi0, oj0);
            if (!inside(oi0, oj0, old_need, i0, j0, win)) throw std::logic_error("cut-cell wall: the new window does not hold the old pose");
            from = std::make_shared<const CutGeometry>(build_cut_geometry(win, old_poly, i0, j0));
        }
    }
    const CutGeometry& a = *from;
    auto g = std::make_shared<const CutGeometry>(build_cut_geometry(win, poly, i0, j0));
    const int nx = win.nx, ny = win.ny, n = win.num_cells();
    const auto mcell = [&](int c) { return mesh.cell(i0 + c % nx, j0 + c / nx); };
    // the wall of the new pose (it does not depend on the states): mask, ghost table, the wall's tables. A move after a step changes the mask
    // only at the solid cells of the two poses; without states (the start, a resume, after the body's mask was made by the centre test) the
    // whole mask is replaced
    std::vector<int> solid;
    for (int c = 0; c < n; ++c)
        if (g->alpha[static_cast<size_t>(c)] == 0.0) solid.push_back(mcell(c));
    if (U) {
        ibm->rebuild_with_solid_cells(mesh, cut_solid_, solid);
    } else {
        std::vector<char> mask(static_cast<size_t>(mesh.num_cells()), 0);
        for (const int c : solid) mask[static_cast<size_t>(c)] = 1;
        ibm->rebuild_with_mask(mesh, mask);
    }
    cut_solid_.swap(solid);
    auto wall = std::make_unique<CutWall2>(win, g, *ibm, fluid, riemann, cut_options());
    if (U) {
        // the apertures of the faces of the cut cells of either pose averaged over the step (swept_apertures: exact for a translation); the
        // other faces keep theirs
        std::vector<double> bbar(a.beta.begin(), a.beta.end());
        {
            std::vector<char> seen(static_cast<size_t>(win.num_faces()), 0);
            std::vector<SweptFace> sf;
            std::vector<int> bfaces;
            const auto add = [&](int f, int axis, int i, int j) {
                if (seen[static_cast<size_t>(f)]) return;
                seen[static_cast<size_t>(f)] = 1;
                bfaces.push_back(f);
                sf.push_back({axis, i, j, 0, a.beta[static_cast<size_t>(f)], g->beta[static_cast<size_t>(f)]});
            };
            for (const CutGeometry* gg : {&a, g.get()})
                for (const int c : gg->cut) {
                    const int i = c % nx, j = c / nx;
                    add(win.xface(i, j), 0, i, j);
                    add(win.xface(i + 1, j), 0, i + 1, j);
                    add(win.yface(i, j), 1, i, j);
                    add(win.yface(i, j + 1), 1, i, j + 1);
                }
            const std::vector<double> avg = swept_apertures(win, old_poly, move_x, move_y, turn, px, py, sf, i0, j0);
            for (size_t k = 0; k < bfaces.size(); ++k) bbar[static_cast<size_t>(bfaces[k])] = avg[k];
        }
        // the cells the remap, the link states and the redistribution read (window cells; with io fetched into the view U, the same set on
        // every rank): the cells whose fluid changed, the old cut cells (their transpiration given back) and the cells of the faces whose
        // aperture changed, each with its 3 x 3 block (the partners, donors and the exchanges' sources), and the new wall's zone
        std::vector<char> mark(static_cast<size_t>(n), 0);
        const auto block = [&](int c) {
            const int i = c % nx, j = c / nx;
            for (int jj = std::max(0, j - 1); jj <= std::min(ny - 1, j + 1); ++jj)
                for (int ii = std::max(0, i - 1); ii <= std::min(nx - 1, i + 1); ++ii) mark[static_cast<size_t>(win.cell(ii, jj))] = 1;
        };
        for (int c = 0; c < n; ++c)
            if (a.alpha[static_cast<size_t>(c)] != g->alpha[static_cast<size_t>(c)]) block(c);
        for (const int c : a.cut) block(c);
        for (int j = 0; j < ny; ++j)
            for (int i = 1; i < nx; ++i) {
                const size_t f = static_cast<size_t>(win.xface(i, j));
                if (a.beta[f] != g->beta[f] || bbar[f] != a.beta[f]) {
                    block(win.cell(i - 1, j));
                    block(win.cell(i, j));
                }
            }
        for (int j = 1; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const size_t f = static_cast<size_t>(win.yface(i, j));
                if (a.beta[f] != g->beta[f] || bbar[f] != a.beta[f]) {
                    block(win.cell(i, j - 1));
                    block(win.cell(i, j));
                }
            }
        for (const int c : wall->zone()) mark[static_cast<size_t>(c)] = 1;
        for (const std::vector<int>& grp : wall->link_groups())
            for (const int c : grp) mark[static_cast<size_t>(c)] = 1;
        std::vector<int> reads, mreads;   // window cells, and their mesh cells (ascending both)
        for (int c = 0; c < n; ++c)
            if (mark[static_cast<size_t>(c)]) {
                reads.push_back(c);
                mreads.push_back(mcell(c));
            }
        if (io) io->load(mreads, *U);
        Field Uw(static_cast<size_t>(n), State{});
        for (size_t k = 0; k < reads.size(); ++k) Uw[static_cast<size_t>(reads[k])] = (*U)[static_cast<size_t>(mreads[k])];
        // the step's transpiration (old cut cells, inside the window), then the step's swept volume: the fluxes of the step used the apertures
        // of its start; with their average over the step (bbar) the volume a cell gains is the wall's swept volume (exact for a translation).
        // The difference is a volume per face, phi = -dt (bbar - beta_old) A (u_w . n), equal and opposite for its two cells: exchanged here
        // with the state of the cell that gives it (conservative; a uniform state then fills the new volumes exactly)
        std::vector<std::pair<int, State>> extra;
        std::vector<CutOrphanVolume> orphans;
        for (const auto& e : given) {
            const int i = e.first % mesh.nx - i0, j = e.first / mesh.nx - j0;
            if (i < 0 || i >= nx || j < 0 || j >= ny) throw std::logic_error("cut-cell wall: a cut cell of the step lies outside the window");
            extra.push_back({win.cell(i, j), e.second});
        }
        const auto exchange = [&](int ca, int cb, int f, bool xface, double x, double y) {
            const double db = bbar[static_cast<size_t>(f)] - a.beta[static_cast<size_t>(f)];
            if (db == 0.0) return;
            double u, v;
            wall_velocity(x, y, u, v);
            const double phi = -dt * db * (xface ? mesh.dy : mesh.dx) * (xface ? u : v);   // the volume cell ca gains (cb loses)
            if (phi == 0.0) return;
            const int gain = phi > 0.0 ? ca : cb, give = phi > 0.0 ? cb : ca;
            const int src = a.alpha[static_cast<size_t>(give)] > 0.0 ? give : a.alpha[static_cast<size_t>(gain)] > 0.0 ? gain : -1;
            if (src < 0) { orphans.push_back({gain, give, std::abs(phi)}); return; }   // (two cells without fluid: their donors' state, in the remap)
            State t, mt;
            for (int q = 0; q < kNVar; ++q) {
                t[q] = Uw[static_cast<size_t>(src)][q] * std::abs(phi);
                mt[q] = -t[q];
            }
            extra.push_back({gain, t});
            extra.push_back({give, mt});
        };
        for (int j = 0; j < ny; ++j)   // the window's inner faces (its sides are faces of whole fluid cells: the body stays off them)
            for (int i = 1; i < nx; ++i) {
                const int f = win.xface(i, j);
                const double mid = 0.5 * (a.face_mid[static_cast<size_t>(f)] + g->face_mid[static_cast<size_t>(f)]);
                exchange(win.cell(i - 1, j), win.cell(i, j), f, true, mesh.x0 + (i0 + i) * mesh.dx, mesh.y0 + (j0 + j + mid) * mesh.dy);
            }
        for (int j = 1; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int f = win.yface(i, j);
                const double mid = 0.5 * (a.face_mid[static_cast<size_t>(f)] + g->face_mid[static_cast<size_t>(f)]);
                exchange(win.cell(i, j - 1), win.cell(i, j), f, false, mesh.x0 + (i0 + i + mid) * mesh.dx, mesh.y0 + (j0 + j) * mesh.dy);
            }
        cut_remap(win, a, *g, Uw, &extra, &orphans);
        // the remapped states: a sliver's control volume one state, the small cells redistributed; back to U (the read set holds every cell
        // these write)
        wall->link_states(Uw);
        wall->redistribute(Uw);
        for (size_t k = 0; k < reads.size(); ++k) (*U)[static_cast<size_t>(mreads[k])] = Uw[static_cast<size_t>(reads[k])];
        if (io) io->store(mreads, *U);
    }
    cut_ = g;
    cut_wall_ = std::move(wall);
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
    if (cut3_ && ns && !cut3_->implicit_ready()) cut3_->implicit_setup(*ns, [this](int c) { return cut_lcell(c) >= 0; });
    if (cut3_) cut3_load_zone(Uv);   // the cut-cell wall reads the zone's states (the ghost cells filled)
    const int nx = m.nx, ny = m.ny, nz = m.nz;
    const int D = halos ? halos->depth : kHaloDepth;   // slices of the strip halos (3 with WENO5-Z)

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
    if (!ib && halos && halos->solid && Dh == 3) {   // (MPI: the strip's cells and those of the halos)
        mh.narrow = halos->solid;
        if (halos->dir == 'y') {
            mh.narrow_b = halos->solid_lo;
            mh.narrow_t = halos->solid_hi;
        } else {
            mh.narrow_l = halos->solid_lo;
            mh.narrow_r = halos->solid_hi;
        }
    }
    if (fb_active_ && cut_on() && !halos) cut_zone_flags();   // (MPI: before the flags' halo exchange)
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

    // the viscous residual, added to `Rt`
    const auto viscous_into = [&](Field& Rt) -> double {
        ProfileScope ps(Section::Viscous);
        {
            ProfileScope profile(Section::PadCopy);
            bm.get_padded_frame(Uv, frame3_);
        }
        CrossGhosts cg;
        cg.periodic_x = per[0];
        cg.periodic_y = per[1];
        cg.periodic_z = per[2];
        cg.decomposition = halos ? halos->decomposition : nullptr;
        std::vector<double> gh[2][6];   // four tangential derivatives per side, six with LES
        if (halos) {
            if (halos->dir == 'y') {
                for (int k = 0; k < nz; ++k)
                    for (int i = 0; i < nx; ++i) {
                        if (halos->lo) frame3_.at(i + 1, 0, k + 1) = (*halos->lo)[((D - 1) * nz + k) * nx + i];
                        if (halos->hi) frame3_.at(i + 1, ny + 1, k + 1) = (*halos->hi)[k * nx + i];
                    }
            } else {
                for (int k = 0; k < nz; ++k)
                    for (int j = 0; j < ny; ++j) {
                        if (halos->lo) frame3_.at(0, j + 1, k + 1) = (*halos->lo)[(k * ny + j) * D + D - 1];
                        if (halos->hi) frame3_.at(nx + 1, j + 1, k + 1) = (*halos->hi)[(k * ny + j) * D];
                    }
            }
            cg.dir = halos->dir;
            const double** slots[2][6] = {{&cg.lo_a, &cg.lo_b, &cg.lo_c, &cg.lo_d, &cg.lo_e, &cg.lo_f},
                                          {&cg.hi_a, &cg.hi_b, &cg.hi_c, &cg.hi_d, &cg.hi_e, &cg.hi_f}};
            for (int side = 0; side < 2; ++side) {
                const Field* hal = side == 0 ? halos->lo : halos->hi;
                if (!hal) continue;
                slab_tangential_derivs(fluid, bm, m, halos->dir, adjacent_slab(*hal, halos->dir, side == 0, m),
                                       gh[side], p.use_les);
                for (int q = 0; q < (p.use_les ? 6 : 4); ++q) *slots[side][q] = gh[side][q].data();
            }
        }
        {
            ProfileScope profile(Section::PadCornerFix);
            bm.fix_frame_corners(frame3_, halos ? (halos->dir == 'x' ? 0 : 1) : -1, halos && halos->lo, halos && halos->hi);
        }
        if (cut3_) {   // the cut-cell wall: the sweep without the band's own faces, into its own field, added here (the same bits as accumulating)
            Field& Rs = cut3_sweep_field();
            const double sv = ns->viscous_residual_3d(Uv, m, frame3_, Rs, &cg, dt_length, false, cut3_viscous_skip(m));
            const int nc = nx * ny * nz;
#pragma omp parallel for schedule(static) if (nc >= kOmpMinWork)
            for (int c = 0; c < nc; ++c)
                for (int q = 0; q < kNVar; ++q) Rt[static_cast<size_t>(c)][q] += Rs[static_cast<size_t>(c)][q];
            return sv;
        }
        return ns->viscous_residual_3d(Uv, m, frame3_, Rt, &cg, dt_length, true);
    };
    double S;
    const bool fourth = mu && p.fourth_flux();
    // the cut-cell wall: the fused pass takes its face states and keeps the fluxes it reads (cut3_face_override)
    const bool fused_balance = mu && fused_recon(*mu, fourth, fb_active_) && (!cut3_ || cut_fused_);
    bool fused_balance_4 = false;
    if (fused_balance) {
        FaceOverride ov;
        if (cut3_) ov = cut3_face_override(m, bm);
        ProfileScope ps(Section::Flux);   // reconstruction, Riemann solver and flux balance in one pass over tiles
        S = mu->muscl_residual(riemann, UL_, UR_, Uv, m, mh, R, cut3_ ? &ov : nullptr);
    } else if (fourth && fused_enabled()) {
        ProfileScope ps(Section::Flux);   // flux_quadrature = fourth: the whole step in one pass over tiles
        S = mu->fourth_order_residual_3d(riemann, UL_, UR_, Uv, m, mh, per, R, fourth_box_.on ? &fourth_box_.box : nullptr);
        fused_balance_4 = true;
    } else if (fourth) {
        {
            ProfileScope ps(Section::Reconstruct);
            mu->reconstruct_conserved(UL_, UR_, Uv, m, mh);
        }
        ProfileScope ps(Section::Flux);
        S = fourth_order_fluxes(riemann, fluid, UL_, UR_, m, mh, per, F_, fourth_box_.on ? &fourth_box_.box : nullptr);
    } else {
        if (mu) {
            ProfileScope ps(Section::Reconstruct);
            mu->reconstruct_3d(UL_, UR_, Uv, m, mh);
        }
        if (mu && cut3_) {   // the cut band: from where the averages sit
            ProfileScope ps(Section::Reconstruct);
            cut3_reconstruct(bm);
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
    }
    if (cut3_) cut3_fluxes(mu, R, S);   // the cells the wall crosses: their wetted faces and the wall

    divergence_scope.stop();
    if (ns) {
        if (cut3_) {   // the band's residual before the viscous term, and its fit (with a reconstruction cut3_reconstruct made it)
            cut3_keep_residuals(R);
            if (!mu) cut3_fit();
        }
        const double s_visc = viscous_into(R);
        S = std::max(S, s_visc);
        if (cut3_) {
            S = std::max(S, cut3_viscous(cut3_sweep_field(), R));
            cut_store_implicit(Uv);
        }
    }

    if (!rhs_sources.empty()) rhs_sources.apply_uniform(m, Uv, R, scheme ? scheme->stage_time : 0.0);
    if (cut3_) {
        cut3_link_residuals(R);   // a sliver and its master move as one control volume
        if (p.ibm_moving()) cut_record_stage(cut3_->wall_power(), cut3_->wall_convected());
    }
    return S;
}
const Field& Simulation::source_for(const Mesh& m, double stage_time) {
    // `m` is the whole mesh, an MPI strip or a strip with its halo layers: evaluated as a window of the whole mesh, so that Lx, ny, ... in an
    // expression are those of the domain and the cell centres have the bits of the serial run
    Mesh whole = mesh;
    whole.win_i0 = static_cast<int>(std::lround((m.x0 - mesh.x0) / mesh.dx));
    whole.win_j0 = static_cast<int>(std::lround((m.y0 - mesh.y0) / mesh.dy));
    whole.win_i1 = whole.win_i0 + m.nx;
    whole.win_j1 = whole.win_j0 + m.ny;
    const std::array<int, 4> key = {whole.win_i0, whole.win_i1, whole.win_j0, whole.win_j1};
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
        slot[1].second = evaluate_source(whole, p.source, stage_time);
        slot[1].first = stage_time;
        std::swap(slot[0], slot[1]);
        return slot[0].second;
    }
    auto it = source_cache_.find(key);
    if (it == source_cache_.end()) it = source_cache_.emplace(key, evaluate_source(whole, p.source)).first;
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
