#include "fv/Unstructured.hpp"
#include "fv/IO.hpp"
#include "fv/Profile.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace fv {
namespace {
State rotate(const State& u, double x, double y) {
    return {u[0], x*u[1]+y*u[2], x*u[2]-y*u[1], u[3], u[4]};
}

State boundary_state(const State& u, double x, double y, BCType bc, const EOS& eos, const BCParams& p) {
    if (bc == BCType::Transmissive) return u;
    State w = eos.cons_to_prim(u);
    const double vn = x*w[1]+y*w[2];
    if (bc == BCType::Wall) {
        w[1] -= 2*vn*x;
        w[2] -= 2*vn*y;
    } else if (bc == BCType::Outlet) {
        if (vn < 0) w[1] = w[2] = w[4] = 0;
        w[3] = std::max(p.p_out, 1e-5);
    } else {
        w[1] = bc == BCType::NoSlip ? -w[1] : 2*p.u_in-w[1];
        w[2] = bc == BCType::NoSlip ? -w[2] : 2*p.v_in-w[2];
        w[4] = -w[4];
    }
    return eos.prim_to_cons(w);
}

// Include coordinates so moving nodes without changing incidence also invalidates a restart.
std::string identity(const UnstructuredMesh& m) {
    uint64_t hash = 14695981039346656037ULL;
    auto mix = [&](const auto& values) {
        auto bytes = reinterpret_cast<const unsigned char*>(values.data());
        for (size_t i = 0; i < values.size()*sizeof(values[0]); ++i)
            hash = (hash ^ bytes[i])*1099511628211ULL;
    };
    mix(m.offsets);
    mix(m.vertices);
    mix(m.nodes.x);
    mix(m.nodes.y);
    mix(m.nodes.z);
    return std::to_string(m.volume.size()) + "-" + std::to_string(hash);
}
}

Unstructured::Unstructured(const SimParams& p, const std::string& path) {
    if (p.use_mpi || p.use_amr || p.use_ibm || p.use_viscous || p.use_bodyforce || p.use_source ||
        p.use_hot_start || p.reconstructs() || p.nz != 1 || p.flux_quadrature != "midpoint")
        throw std::invalid_argument("mesh_file requires single-process first-order 2-D Euler without sources, AMR, IBM or hot start");
    const auto file = std::filesystem::path(path).parent_path() / p.source.str("mesh_file");
    grid = UnstructuredMesh::read(file.string());
    fingerprint = identity(grid);
    for (const auto& name : grid.names) {
        if (!p.source.has("patch."+name)) throw std::invalid_argument("missing [[patch]] for " + name);
        auto bc = parse_bc(p.source.str("patch."+name));
        if (bc == BCType::Periodic || bc == BCType::NonReflecting || bc == BCType::MassflowInlet)
            throw std::invalid_argument("unsupported mesh_file patch " + name + ": " + bc_name(bc));
        conditions.push_back(bc);
    }
    for (const auto& kv : p.source.values())
        if (kv.first.rfind("patch.",0) == 0 &&
            std::find(grid.names.begin(),grid.names.end(),kv.first.substr(6)) == grid.names.end())
            throw std::invalid_argument("unknown " + kv.first);
    for (int f = 0; f < static_cast<int>(grid.area.size()); ++f)
        if (grid.neighbour[f] < 0) exterior.push_back(f);
    flux.resize(grid.area.size());
    ghost.resize(grid.area.size());
    speed.resize(grid.area.size());
}

void Unstructured::select_candidate(Candidate choice) {
    candidate = choice;
    if (choice == Candidate::First) return;
    const auto& m = grid;
    const int n = static_cast<int>(m.volume.size());
    primitive.resize(n);
    grad_x.resize(n);
    grad_y.resize(n);
    left_state.resize(flux.size());
    right_state.resize(flux.size());
    weight_x.resize(m.faces.size());
    weight_y.resize(m.faces.size());
    const bool ls = choice == Candidate::LeastBarth || choice == Candidate::LeastVenkat;
    for (int i = 0; i < n; ++i) {
        double xx = 0, yy = 0, xy = 0;
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j];
            const double sign = m.owner[f] == i ? 1. : -1.;
            if (ls) {
                // Inverse squared distance weights, including reflected boundary centres.
                const double x = sign*m.delta.x[f], y = sign*m.delta.y[f];
                const double w = 1/(x*x + y*y);
                weight_x[j] = w*x;
                weight_y[j] = w*y;
                xx += w*x*x;
                xy += w*x*y;
                yy += w*y*y;
            } else {
                // Green-Gauss with the arithmetic mean at each face, in difference form.
                const double scale = sign*.5*m.area[f]*m.inverse[i];
                weight_x[j] = scale*m.normal.x[f];
                weight_y[j] = scale*m.normal.y[f];
            }
        }
        if (!ls) continue;
        const double det = xx*yy - xy*xy;
        if (!(det > 0)) throw std::invalid_argument("singular least-squares stencil");
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const double x = weight_x[j], y = weight_y[j];
            weight_x[j] = (yy*x - xy*y)/det;
            weight_y[j] = (xx*y - xy*x)/det;
        }
    }
}

void Unstructured::reconstruct(const Field& u, const EOS& eos, const BCParams& p) {
    ProfileScope scope(Section::Reconstruct);
    const auto& m = grid;
    const int n = static_cast<int>(u.size()), nf = static_cast<int>(flux.size());
    const bool smooth = candidate == Candidate::LeastVenkat || candidate == Candidate::GaussVenkat;
#pragma omp parallel for schedule(static) if(n >= kOmpMinWork)
    for (int i = 0; i < n; ++i) primitive[i] = eos.cons_to_prim(u[i]);

#pragma omp parallel for schedule(static) if(n >= kOmpMinWork)
    for (int i = 0; i < n; ++i) {
        State gx{}, gy{}, low{}, high{};
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j], k = m.owner[f] == i ? m.neighbour[f] : m.owner[f];
            const State other = k < 0 ? eos.cons_to_prim(ghost[f]) : primitive[k];
            for (int q = 0; q < kNVar; ++q) {
                const double diff = other[q] - primitive[i][q];
                gx[q] += weight_x[j]*diff;
                gy[q] += weight_y[j]*diff;
                low[q] = std::min(low[q], diff);
                high[q] = std::max(high[q], diff);
            }
        }
        State phi{};
        phi.fill(1.);
        const double h = 1/m.inv_h[i];
        const double eps2 = h*h*h;  // K = 1 in the nondimensional comparison
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j];
            const double x = m.midpoint.x[f]-m.centre.x[i], y = m.midpoint.y[f]-m.centre.y[i];
            for (int q = 0; q < kNVar; ++q) {
                const double d = gx[q]*x + gy[q]*y;
                if (d == 0) continue;
                const double a = d > 0 ? high[q] : low[q];
                const double limit = smooth ? (a*a + 2*a*d + eps2)/(a*a + a*d + 2*d*d + eps2) : a/d;
                phi[q] = std::min(phi[q], limit);
            }
        }
        for (int q = 0; q < kNVar; ++q) {
            grad_x[i][q] = phi[q]*gx[q];
            grad_y[i][q] = phi[q]*gy[q];
        }
    }
    const auto trace = [&](int i, int f) {
        const double x = m.midpoint.x[f]-m.centre.x[i], y = m.midpoint.y[f]-m.centre.y[i];
        State w = primitive[i];
        for (int q = 0; q < kNVar; ++q) w[q] += grad_x[i][q]*x + grad_y[i][q]*y;
        keep_positive(w, primitive[i], eos.p_inf);
        return eos.prim_to_cons(w);
    };
#pragma omp parallel for schedule(static) if(nf >= kOmpMinWork)
    for (int f = 0; f < nf; ++f) {
        left_state[f] = trace(m.owner[f], f);
        right_state[f] = m.neighbour[f] >= 0 ? trace(m.neighbour[f], f) :
            boundary_state(left_state[f], m.normal.x[f], m.normal.y[f], conditions[m.patch[f]], eos, p);
    }
}

double Unstructured::residual(const Field& u, Field& rhs, const EOS& eos, const RiemannSolver& solver, const BCParams& p) {
    const auto& m = grid;
    const int nb = static_cast<int>(exterior.size()), nf = static_cast<int>(flux.size()), nc = static_cast<int>(u.size());
    rhs.resize(u.size());
    {
        ProfileScope scope(Section::Boundary);
#pragma omp parallel for schedule(static) if(nb >= kOmpMinWork)
        for (int i = 0; i < nb; ++i) {
            int f = exterior[i];
            ghost[f] = boundary_state(u[m.owner[f]], m.normal.x[f], m.normal.y[f], conditions[m.patch[f]], eos, p);
        }
    }
    const bool linear = candidate != Candidate::First;
    if (linear) reconstruct(u, eos, p);
    {
        ProfileScope scope(Section::Flux);
#pragma omp parallel for schedule(static) if(nf >= kOmpMinWork)
        for (int f = 0; f < nf; ++f) {
            double x = m.normal.x[f], y = m.normal.y[f];
            const auto& left = linear ? left_state[f] : u[m.owner[f]];
            const auto& right = linear ? right_state[f] : (m.neighbour[f] < 0 ? ghost[f] : u[m.neighbour[f]]);
            auto local = solver.face_flux(rotate(left,x,y), rotate(right,x,y), 0, speed[f]);
            flux[f] = rotate(local,x,-y);
        }
    }
    ProfileScope scope(Section::Divergence);
    // TimeScheme adds 1e-10 to a speed. Apply it before converting speed to a rate
    // and remove the addition that step() will make with min_delta = 1.
    constexpr double speed_guard = 1e-10;
    double bound = 0;
#pragma omp parallel if(nc >= kOmpMinWork)
    {
        double largest = 0;
#pragma omp for schedule(static)
        for (int i = 0; i < nc; ++i) {
            State sum{};
            double wave = 0;
            for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
                int f = m.faces[j];
                double weight = m.owner[f] == i ? -m.area[f] : m.area[f];
                for (int q = 0; q < kNVar; ++q) sum[q] += weight*flux[f][q];
                wave = std::max(wave,speed[f]);
            }
            for (int q = 0; q < kNVar; ++q) rhs[i][q] = sum[q]*m.inverse[i];
            largest = std::max(largest,(wave+speed_guard)*m.inv_h[i]);
        }
#pragma omp critical
        bound = std::max(bound,largest);
    }
    return bound - speed_guard;
}

void Unstructured::save(const std::string& path, const Field& u, double time, int step) const {
    const auto tmp = std::filesystem::path(path).replace_extension("").string() + "_tmp.npz";
    write_npz(tmp, {{"format_version", NpyArray::from_int(1)}, {"mesh", NpyArray::from_strings({fingerprint})},
                    {"U", field_to_npy(u,5)}, {"t", NpyArray::from_double(time)}, {"step", NpyArray::from_int(step)}});
    rename_replace(tmp,path);
}

int Unstructured::restore(const std::string& path, Field& u, double& time) const {
    auto a = read_npz(path);
    if (!a.count("mesh") || a.at("format_version").scalar() != 1 ||
        a.at("mesh").as_strings() != std::vector<std::string>{fingerprint} ||
        a.at("U").shape != std::vector<int64_t>{static_cast<int64_t>(grid.volume.size()),5})
        throw std::runtime_error("incompatible checkpoint version or mesh");
    double step = a.at("step").scalar();
    time = a.at("t").scalar();
    if (!(step >= 0 && step <= std::numeric_limits<int>::max() && std::floor(step) == step && std::isfinite(time)))
        throw std::runtime_error("invalid checkpoint step or time");
    u = npy_to_field(a.at("U"));
    return static_cast<int>(step);
}
}
