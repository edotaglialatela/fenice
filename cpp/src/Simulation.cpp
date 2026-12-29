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

namespace fs = std::filesystem;

#include "SimulationInternal.hpp"

namespace fv {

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
// True if this side of the domain (Face) can be a plane of symmetry of a flow: a slip wall, and no body force across it.
bool symmetry_plane(const SimParams& p, int side) {
    const std::string* const type[6] = {&p.bc_xmin, &p.bc_xmax, &p.bc_ymin, &p.bc_ymax, &p.bc_zmin, &p.bc_zmax};
    const double force[3] = {p.gx, p.gy, p.gz};
    return parse_bc(*type[side]) == BCType::Wall && !(p.use_bodyforce && force[side / 2] != 0.0);
}

// True if this side of the domain is a road a body may stand on: a lower or upper side that moves along x at the inlet's speed (moving_wall with v_in = 0 at all times),
// with viscosity (without it the side does nothing a slip wall does not).
bool road_side(const SimParams& p, int side) {
    if (side / 2 != 1 || parse_bc(side == 2 ? p.bc_ymin : p.bc_ymax) != BCType::MovingWall || !p.use_viscous || p.sst()) return false;
    const std::string raw = p.source.str("v_in", "0");
    char* end = nullptr;
    const double v = std::strtod(raw.c_str(), &end);
    return end != raw.c_str() && *end == '\0' && v == 0.0 && p.source.str("v_in_table", "").empty() && !(p.use_bodyforce && p.gy != 0.0);
}

// The side of the domain normal to `axis` (0 lower, 1 upper) that cuts the placed surface, or on which it ends, when that side is its plane of symmetry or a road and
// the body is at rest. -1: none, or both.
int symmetry_side(const SimParams& p, const Mesh& mesh, const TriMesh& placed, size_t axis) {
    if (!mesh.is3d() || p.ibm_moving()) return -1;
    const double from[3] = {mesh.x0, mesh.y0, mesh.z0}, length[3] = {mesh.Lx, mesh.Ly, mesh.Lz};
    const int side = 2 * static_cast<int>(axis);
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (const auto& v : placed.v)
        for (size_t d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], v[d]);
            hi[d] = std::max(hi[d], v[d]);
        }
    const double snap = kMirrorSnap * std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));
    const auto cuts = [&](int s) { return symmetry_plane(p, s) || road_side(p, s); };
    const bool low = lo[axis] <= from[axis] + snap && cuts(side), high = hi[axis] >= from[axis] + length[axis] - snap && cuts(side + 1);
    return low == high ? -1 : (low ? 0 : 1);
}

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

void Simulation::setup(const SimParams& params, bool verbose) {
    p = params;
    if (!p.use_amr) {   // nothing refines
        p.amr_max_level = p.amr_init_levels = 0;
        p.amr_force_box.clear();
    }
    if (p.device == "gpu")
        if (const std::string what = device_refusal(p); !what.empty()) throw std::invalid_argument("device = gpu does not cover " + what + ": run it with device = cpu");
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
            TriMesh placed = place_surface(load_stl(file), p.ibm_scale, p.ibm_aoa, {p.ibm_cx, p.ibm_cy, p.ibm_cz});
            const int cut_y = symmetry_side(p, mesh, placed, 1), cut_z = symmetry_side(p, mesh, placed, 2);
            if (cut_z >= 0) placed = mirrored_body(placed, 2, cut_z == 0 ? mesh.z0 : mesh.z0 + mesh.Lz, cut_z == 0);
            if (cut_y >= 0) placed = mirrored_body(placed, 1, cut_y == 0 ? mesh.y0 : mesh.y0 + mesh.Ly, cut_y == 0);
            body_on_y_side_ = cut_y >= 0;
            const auto surface = std::make_shared<const Surface>(std::move(placed));
            const std::array<double, 3>&lo = surface->lo(), &hi = surface->hi();
            if (verbose)
                std::printf("[IBM] %s: %zu triangles, x %g to %g, y %g to %g, z %g to %g, volume %g\n", file.c_str(), surface->mesh().t.size(), lo[0],
                            hi[0], lo[1], hi[1], lo[2], hi[2], tri_mesh_volume(surface->mesh()));
            for (const auto& [cut, name] : {std::pair<int, const char*>{cut_z, "z"}, {cut_y, "y"}})
                if (verbose && cut >= 0)
                    std::printf("[IBM] The %s %s side of the domain is %s: the part of the file inside the domain and its mirror image. Loads: of the part inside\n",
                                cut == 0 ? "lower" : "upper", name, name[0] == 'y' && road_side(p, 2 + cut) ? "a road that moves at u_in, the body stands on it" : "a plane of symmetry of the body");
            if (!(lo[0] > mesh.x0 && hi[0] < mesh.x0 + mesh.Lx && (cut_y == 0 || lo[1] > mesh.y0) && (cut_y == 1 || hi[1] < mesh.y0 + mesh.Ly) &&
                  (cut_z == 0 || lo[2] > mesh.z0) && (cut_z == 1 || hi[2] < mesh.z0 + mesh.Lz)))
                throw std::invalid_argument("the body's surface must lie inside the domain (see ibm_scale, ibm_cx, ibm_cy, ibm_cz); at rest it may be cut by one y side and one z side of type wall "
                                            "with no body force across them, planes of symmetry (the y side with use_viscous also of type moving_wall with v_in = 0, a road)");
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
            if (mesh.is3d() && p.use_viscous && lower(p.ibm_shape) == "sphere") {
                const double off = std::min(std::abs(p.ibm_cz - mesh.z0), std::abs(p.ibm_cz - (mesh.z0 + mesh.Lz))),
                             off_y = std::min(std::abs(p.ibm_cy - mesh.y0), std::abs(p.ibm_cy - (mesh.y0 + mesh.Ly)));
                if ((off < p.ibm_radius && off > 1e-12 * mesh.Lz) || (off_y < p.ibm_radius && off_y > 1e-12 * mesh.Ly))
                    throw std::invalid_argument("a sphere cut by a y or z side of the domain needs its centre on that side with use_viscous (ibm_cy, ibm_cz): the side is its plane of symmetry");
            }
            if (mesh.is3d() && !p.use_viscous && lower(p.ibm_shape) == "sphere" &&
                ((parse_bc(p.bc_ymin) == BCType::MovingWall && p.ibm_cy - p.ibm_radius < mesh.y0) || (parse_bc(p.bc_ymax) == BCType::MovingWall && p.ibm_cy + p.ibm_radius > mesh.y0 + mesh.Ly)))
                throw std::invalid_argument("a sphere cut by a moving_wall side needs use_viscous: without viscosity the road exerts no friction, take the type wall");
            body_on_y_side_ = mesh.is3d() && lower(p.ibm_shape) == "sphere" && !p.ibm_moving() &&
                              (((symmetry_plane(p, 2) || road_side(p, 2)) && p.ibm_cy - p.ibm_radius < mesh.y0) || ((symmetry_plane(p, 3) || road_side(p, 3)) && p.ibm_cy + p.ibm_radius > mesh.y0 + mesh.Ly));
            ibm = std::make_unique<ImmersedBoundary>(ibm_factory(mesh));
            if (verbose)
                std::printf("[IBM] %s at (%g, %g) r=%g -> %d solid cells\n", p.ibm_shape.c_str(), p.ibm_cx, p.ibm_cy,
                            p.ibm_radius, ibm->solid_count());
        }
        if (ibm->solid_count() == 0)
            std::printf("[WARNING] The IBM body covers no cell: check its size and position\n");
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
            {   // the engine builds the body again at the pose of the moment (CellFluxEngine::body_changed)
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
        term.apply = [this](const CellMesh&, const Field& Uin, State* R, int begin, int end, double, const Field*) {
            ProfileScope profile(Section::BodyForce);
            const ConstantBodyForce& body = *body_force;
#pragma omp parallel for schedule(static) if (end - begin >= kOmpMinWork)
            for (int c = begin; c < end; ++c) {
                State& r = R[c - begin];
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
        term.apply = [](const CellMesh&, const Field&, State* R, int begin, int end, double, const Field* cached) {
            ProfileScope profile(Section::Source);
            if (!cached) throw std::logic_error("expression source field is not available");
#pragma omp parallel for schedule(static) if (end - begin >= kOmpMinWork)
            for (int c = begin; c < end; ++c)
                for (int q = 0; q < kNVar; ++q)
                    R[c - begin][static_cast<size_t>(q)] +=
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
    {
        const bool per_x = boundaries.type(Face::Left) == BCType::Periodic;
        const bool per_y = boundaries.type(Face::Bottom) == BCType::Periodic;
        const bool per_z = boundaries.type(Face::Front) == BCType::Periodic;
        int size = 1;
#ifdef FV_USE_MPI
        int init = 0;
        MPI_Initialized(&init);
        if (init) MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
        // Regular blocks of leaves without faces between them, where the uniform sweeps always take their fluxes: midpoint
        // fluxes, no stage repeated on the face list; not where every rank keeps the whole mesh. With a body the blocks keep clear of its wall,
        // which the engine marks: a mesh looks for them only once the engine and the pose of the body are there (initialize_field,
        // load_checkpoint). Several ranks cut their shares from this mesh, which itself is never advanced: its blocks need no marks.
        BlockRule rule;
        if ((size == 1 || !replicated_storage()) && !p.fourth_flux() && !p.positivity_fallback && !switch_on("FENICE_NO_FUSED") && !switch_on("FENICE_HALO_REACH"))
        {
            rule = {muscl && muscl->scheme() == Reconstruction::Weno5 ? 3 : 2, ns != nullptr};
            rule.sides = CellFluxEngine::swept_sides(boundaries, muscl.get());
            rule.apart = CellFluxEngine::apart_sides(boundaries, riemann, p.sst());
        }
        const BlockRule first = p.use_ibm && size == 1 ? BlockRule{} : rule;
        if (mesh.is3d())   // an octree
            cells = std::make_unique<CellMesh>(CellMesh::make_3d(p.Lx, p.Ly, p.Lz, p.nx, p.ny, p.nz, p.amr_max_level, per_x, per_y,
                                                                 per_z, mesh.x0, mesh.y0, mesh.z0, first));
        else
            cells = std::make_unique<CellMesh>(p.Lx, p.Ly, p.nx, p.ny, p.amr_max_level, per_x, per_y, 0.0, 0.0, first);
        cell_physics = CellPhysics{};
        cell_physics.ns = ns.get();
        if (p.sst()) {
            sst.mu = p.mu;
            sst.set_free_stream(std::hypot(p.u_in, p.v_in), p.rho_in, p.turbulence_intensity, p.turbulence_viscosity_ratio);
            cell_physics.sst = &sst;
            if (verbose) std::printf("[PHYSICS] Turbulence model: k-omega SST, free stream k = %g, omega = %g\n", sst.k_in, sst.omega_in);
        }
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
        if (p.sst() && p.use_amr && size > 1 && replicated_storage()) throw std::runtime_error("turbulence_model = sst on an adaptive mesh does not run with FENICE_REPLICATED_REMESH");
        if (p.sst() && p.use_amr) {   // the wall model samples the third cell from a no-slip side: a layer as thick as a body's band
            const auto no_slip = [](const std::string& bc) { return parse_bc(bc) == BCType::NoSlip; };
            const bool z = mesh.is3d();
            const std::array<bool, 6> sides = {no_slip(p.bc_xmin), no_slip(p.bc_xmax), no_slip(p.bc_ymin), no_slip(p.bc_ymax), z && no_slip(p.bc_zmin), z && no_slip(p.bc_zmax)};
            cell_adaptor->set_wall_sides(sides, kSstWallCells);
            if (verbose && std::find(sides.begin(), sides.end(), true) != sides.end())
                std::printf("[AMR] Wall model: finest-level layer of %d cells beside the no-slip sides\n", kSstWallCells);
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

bool Simulation::admissible(const State& u) const {
    const double rho = u[0];
    if (!(rho > 0.0)) return false;
    const double ke = 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / rho;
    return fluid.pressure_law().from_internal_energy_density(u[3] - ke) + (fluid.type == EOS::Type::StiffenedGas ? fluid.p_inf : 0.0) > 0.0;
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
    const bool global_field = p.use_hot_start || uniform;
    if (global_field) U = p.use_hot_start ? load_hot_start(p.hot_start_file) : initial_field();
    start_step = 0;
    if (p.resume) start_step = load_checkpoint();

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
                                                         linspace(dy_s / 2.0, mesh.Ly - dy_s / 2.0, nys), own ? hot_src_ : U, own ? hot_leaves_.get() : nullptr);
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
    if (p.sst()) fill_turbulence();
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

void Simulation::fill_turbulence() {
    CellMesh& m = *cells;
    const size_t n = static_cast<size_t>(m.num_leaves());
    // A run on the graphics card goes on from the k and omega its checkpoint holds: set again beside the walls here they would differ in the last digit, since
    // log and exp round differently there. (On the CPU the same bits come out.)
    const bool as_left = p.device == "gpu" && start_step > 0 && (flat() ? !turbulence.empty() : turbulence_read_);
    const auto settle = [&] {   // into range, and set beside the walls
        if (as_left) return;
        for (int l = 0; l <= m.max_level; ++l) {
            cell_engine->sst_limit(m, m.U, l);
            if (cell_par) cell_par->exchange_final(l, m.T);
        }
    };
    const auto warn = [&] {
        if (cell_comm.rank == 0)
            std::printf("[WARNING] The start file has no k and omega (a run without the turbulence model): they start from the free stream\n");
    };
    if (!flat()) {   // the leaves have them: fill_cells, or the checkpoint
        if ((start_step > 0 && !turbulence_read_) || (start_step == 0 && p.use_hot_start && !hot_interp_turbulence_ && !hot_interp3_turbulence_)) warn();
        if (start_step > 0 && !turbulence_read_) free_stream_turbulence(m);
        settle();
        return;
    }
    const bool given = !turbulence.empty();
    if (given && turbulence.size() != static_cast<size_t>(mesh.num_cells())) throw std::runtime_error("k and omega of the start file are not those of this mesh");
    if (!given && (start_step > 0 || p.use_hot_start)) warn();
    free_stream_turbulence(m);
    if (given)
        for (size_t c = 0; c < n; ++c) m.T[c] = turbulence[static_cast<size_t>(mesh.cell(m.ci[c], m.cj[c], m.dim == 3 ? m.ck[c] : 0))];
    Field().swap(turbulence);
    settle();
}

void Simulation::free_stream_turbulence(CellMesh& m) const {
    m.T.resize(m.U.size());
    for (size_t c = 0; c < m.U.size(); ++c) m.T[c] = State{m.U[c][0] * sst.k_in, m.U[c][0] * sst.omega_in, 0.0, 0.0, 0.0};
}

void Simulation::fill_cells(CellMesh& m) const {
    fill_flow(m);
    if (!p.sst() || flat()) return;   // (a uniform run: fill_turbulence)
    free_stream_turbulence(m);
    if (hot_interp_turbulence_)
        for (int c = 0; c < m.num_leaves(); ++c) m.T[static_cast<size_t>(c)] = (*hot_interp_turbulence_)(m.xc(c), m.yc(c));
    if (hot_interp3_turbulence_)
        for (int c = 0; c < m.num_leaves(); ++c) m.T[static_cast<size_t>(c)] = (*hot_interp3_turbulence_)(m.xc(c), m.yc(c), m.zc(c));
}

void Simulation::fill_flow(CellMesh& m) const {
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

void Simulation::fill_body_physics(CellPhysics& ph) const {
    if (!p.use_ibm) return;
    ph.ibm_factory = ibm_factory;
    ph.ibm_slip = !p.use_viscous || p.sst();   // (with the turbulence model the gas slides along the body, its shear is the wall law's)
    ph.cut_options.slide = p.sst();
    ph.cut_options.viscous = p.use_viscous;
    ph.cut_options.shock_blend = p.shock_blend;
    ph.cut_options.cx = p.ibm_cx;
    ph.cut_options.cy = p.ibm_cy;
    ph.cut_round = lower(p.ibm_shape) == "cylinder" || lower(p.ibm_shape) == "sphere";   // (a spin moves no geometry)
    {   // the octree's 3-D wall
        CutWall3::Options& o3 = ph.cut_options3;
        const auto is_wall = [](BCType t) { return t == BCType::Wall || t == BCType::NoSlip || t == BCType::MovingWall; };
        o3.viscous = p.use_viscous;
        o3.slide = p.sst();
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
        const bool symmetric = (o3.sphere || o3.surface) && !p.ibm_moving();   // (a body at rest that is not extruded: a slip side is a plane of symmetry)
        for (int side = 2; side < 6; ++side) {
            o3.road[side] = symmetric && road_side(p, side);
            o3.mirror[side] = o3.road[side] || (symmetric && symmetry_plane(p, side));
        }
        o3.load_pressure = body_on_y_side_ ? p.p_out : 0.0;   // (no gas under a body that stands on the side: its loads are those of the pressure above p_out)
        ph.cut_cz = p.ibm_cz;
    }
}

}   // namespace fv
