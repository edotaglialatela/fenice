#include "fv/Unstructured.hpp"
#include "fv/IO.hpp"
#include "fv/Profile.hpp"
#include "fv/ViscousBound.hpp"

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
    if (p.use_mpi || p.use_amr || p.use_ibm || p.use_les || p.use_channel_wall_model || p.use_bodyforce ||
        p.use_hot_start || p.nz != 1 || p.flux_quadrature != "midpoint")
        throw std::invalid_argument("mesh_file requires single-process 2-D flow without LES, body forces, AMR, IBM or hot start");
    if (p.reconstruction != "none" && p.reconstruction != "muscl")
        throw std::invalid_argument("mesh_file supports reconstruction = none or muscl");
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
    linear = p.reconstruction == "muscl";
    reconstruct_boundary = p.boundary_order == 2;
    viscous = p.use_viscous;
    mu = p.mu;
    pr = p.pr;
    if (linear || viscous) prepare_least_squares();
    if (viscous) prepare_viscous();
}

void Unstructured::prepare_least_squares() {
    const auto& m = grid;
    const int n = static_cast<int>(m.volume.size());
    primitive.resize(n);
    if (linear) {
        grad_x.resize(n);
        grad_y.resize(n);
        left_state.resize(flux.size());
        right_state.resize(flux.size());
    }
    weight_x.resize(m.faces.size());
    weight_y.resize(m.faces.size());
    for (int i = 0; i < n; ++i) {
        double xx = 0, yy = 0, xy = 0;
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j];
            const double sign = m.owner[f] == i ? 1. : -1.;
            // Inverse squared distance weights, including reflected boundary centres.
            const double x = sign*m.delta.x[f], y = sign*m.delta.y[f];
            const double w = 1/(x*x + y*y);
            weight_x[j] = w*x;
            weight_y[j] = w*y;
            xx += w*x*x;
            xy += w*x*y;
            yy += w*y*y;
        }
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
#pragma omp parallel for schedule(static) if(n >= kOmpMinWork)
    for (int i = 0; i < n; ++i) primitive[i] = eos.cons_to_prim(u[i]);

#pragma omp parallel for schedule(static) if(n >= kOmpMinWork)
    for (int i = 0; i < n; ++i) {
        State gx{}, gy{}, low{}, high{};
        double tx = 0, ty = 0;
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j], k = m.owner[f] == i ? m.neighbour[f] : m.owner[f];
            const State other = k < 0 ? eos.cons_to_prim(ghost[f]) : primitive[k];
            if (viscous) {
                const double dt = other[3]/other[0] - primitive[i][3]/primitive[i][0];
                tx += weight_x[j]*dt;
                ty += weight_y[j]*dt;
            }
            for (int q = 0; q < kNVar; ++q) {
                const double diff = other[q] - primitive[i][q];
                gx[q] += weight_x[j]*diff;
                gy[q] += weight_y[j]*diff;
                low[q] = std::min(low[q], diff);
                high[q] = std::max(high[q], diff);
            }
        }
        if (viscous) {
            visc_x[i] = {0.,gx[1],gx[2],tx,gx[4]};
            visc_y[i] = {0.,gy[1],gy[2],ty,gy[4]};
        }
        if (!linear) continue;
        State phi{};
        phi.fill(1.);
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j];
            const double x = m.midpoint.x[f]-m.centre.x[i], y = m.midpoint.y[f]-m.centre.y[i];
            for (int q = 0; q < kNVar; ++q) {
                const double d = gx[q]*x + gy[q]*y;
                if (d == 0) continue;
                const double a = d > 0 ? high[q] : low[q];
                phi[q] = std::min(phi[q], a/d);
            }
        }
        for (int q = 0; q < kNVar; ++q) {
            grad_x[i][q] = phi[q]*gx[q];
            grad_y[i][q] = phi[q]*gy[q];
        }
    }
    if (!linear) return;
    const auto trace = [&](int i, int f) {
        const double x = m.midpoint.x[f]-m.centre.x[i], y = m.midpoint.y[f]-m.centre.y[i];
        State w = primitive[i];
        for (int q = 0; q < kNVar; ++q) w[q] += grad_x[i][q]*x + grad_y[i][q]*y;
        keep_positive(w, primitive[i], eos.p_inf);
        return eos.prim_to_cons(w);
    };
#pragma omp parallel for schedule(static) if(nf >= kOmpMinWork)
    for (int f = 0; f < nf; ++f) {
        if (m.neighbour[f] < 0 && !reconstruct_boundary) {
            left_state[f] = u[m.owner[f]];
            right_state[f] = ghost[f];
            continue;
        }
        left_state[f] = trace(m.owner[f], f);
        right_state[f] = m.neighbour[f] >= 0 ? trace(m.neighbour[f], f) :
            boundary_state(left_state[f], m.normal.x[f], m.normal.y[f], conditions[m.patch[f]], eos, p);
    }
}

void Unstructured::prepare_viscous() {
    const auto& m = grid;
    visc_x.resize(m.volume.size());
    visc_y.resize(m.volume.size());
    diffusion.resize(m.volume.size());
    inv_d2.resize(m.area.size());
    inv_dn.resize(m.area.size());
    for (size_t f = 0; f < m.area.size(); ++f) {
        const double x = m.delta.x[f], y = m.delta.y[f];
        const double dn = x*m.normal.x[f] + y*m.normal.y[f];
        if (!(dn > 0)) throw std::invalid_argument("nonpositive normal centre spacing");
        inv_d2[f] = 1/(x*x + y*y);
        inv_dn[f] = 1/dn;
    }
    // Both opposite faces contribute. On rectangles this is 2*(1/dx^2 + 1/dy^2).
    for (size_t i = 0; i < m.volume.size(); ++i) {
        double sum = 0;
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j];
            sum += m.area[f]*inv_dn[f];
        }
        diffusion[i] = sum*m.inverse[i];
    }
}

void Unstructured::subtract_viscous(const BCParams& p, double conductivity) {
    ProfileScope scope(Section::Viscous);
    const auto& m = grid;
    const int nf = static_cast<int>(flux.size());
#pragma omp parallel for schedule(static) if(nf >= kOmpMinWork)
    for (int f = 0; f < nf; ++f) {
        const int a = m.owner[f], b = m.neighbour[f];
        const double nx = m.normal.x[f], ny = m.normal.y[f];
        const State& l = primitive[a];
        double ux, uy, vx, vy, wn, heat = 0;
        double u = 0, v = 0, w = 0;
        if (b >= 0) {
            const State& r = primitive[b];
            const double dx = m.delta.x[f], dy = m.delta.y[f];
            // Enforce grad(q) dot d = q_R - q_L without changing the component perpendicular to d.
            auto gradient = [&](int q, double jump) {
                const double x = .5*(visc_x[a][q]+visc_x[b][q]);
                const double y = .5*(visc_y[a][q]+visc_y[b][q]);
                const double correction = (jump - x*dx - y*dy)*inv_d2[f];
                return std::array<double,2>{x + correction*dx, y + correction*dy};
            };
            const auto gu = gradient(1,r[1]-l[1]), gv = gradient(2,r[2]-l[2]);
            const auto gw = gradient(4,r[4]-l[4]), gt = gradient(3,r[3]/r[0]-l[3]/l[0]);
            ux = gu[0]; uy = gu[1]; vx = gv[0]; vy = gv[1];
            wn = gw[0]*nx + gw[1]*ny;
            heat = conductivity*(gt[0]*nx + gt[1]*ny);
            u = .5*(l[1]+r[1]);
            v = .5*(l[2]+r[2]);
            w = .5*(l[4]+r[4]);
        } else {
            const auto bc = conditions[m.patch[f]];
            const double inverse_distance = 2*inv_dn[f];
            if (bc == BCType::Wall) {
                // Adiabatic slip. Only the normal stress acts, with no work.
                const double normal = -(nx*l[1]+ny*l[2])*inverse_distance;
                const double tangent = ny*ny*visc_x[a][1] + nx*nx*visc_y[a][2]
                                     - nx*ny*(visc_y[a][1]+visc_x[a][2]);
                const double stress = mu*(kMuDiag*normal - kMuOff*tangent);
                flux[f][1] -= stress*nx;
                flux[f][2] -= stress*ny;
                continue;
            }
            if (bc == BCType::Transmissive || bc == BCType::Outlet) {
                // Extrapolate in the normal direction only. Cross-stream shear still acts on the face.
                const double ut = -ny*visc_x[a][1] + nx*visc_y[a][1];
                const double vt = -ny*visc_x[a][2] + nx*visc_y[a][2];
                ux = -ny*ut; uy = nx*ut;
                vx = -ny*vt; vy = nx*vt;
                wn = 0;
                u = l[1];
                v = l[2];
                w = l[4];
            } else {
                // Uniform prescribed velocity on a patch has zero tangential derivative.
                if (bc == BCType::MovingWall || bc == BCType::VelInlet) {
                    u = p.u_in;
                    v = p.v_in;
                }
                const double un = (u-l[1])*inverse_distance, vn = (v-l[2])*inverse_distance;
                ux = un*nx; uy = un*ny; vx = vn*nx; vy = vn*ny;
                wn = -l[4]*inverse_distance;
            }
        }
        const double xy = mu*(uy+vx);
        const double tx = mu*(kMuDiag*ux-kMuOff*vy)*nx + xy*ny;
        const double ty = xy*nx + mu*(kMuDiag*vy-kMuOff*ux)*ny;
        const double tz = mu*wn;
        flux[f][1] -= tx;
        flux[f][2] -= ty;
        flux[f][4] -= tz;
        flux[f][3] -= u*tx + v*ty + w*tz + heat;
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
    if (linear || viscous) reconstruct(u, eos, p);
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
    const double conductivity = viscous ? eos.transport_law().thermal_conductivity(mu,pr) : 0.;
    if (viscous) subtract_viscous(p, conductivity);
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
            double rate = (wave+speed_guard)*m.inv_h[i];
            if (viscous) rate += diffusion[i]*viscous_nu_eff(mu,conductivity,eos.gamma,primitive[i][0]);
            largest = std::max(largest,rate);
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
