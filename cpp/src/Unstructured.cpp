#include "fv/Unstructured.hpp"
#include "fv/IO.hpp"
#include "fv/Profile.hpp"
#include "fv/Switches.hpp"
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

// The momentum in the face frame of a volume mesh (normal, then the two tangents) and back. Slots 1, 2 and 4 hold it.
State to_face(const State& u, const UnstructuredMesh& m, int f) {
    const auto along = [&](const Coordinates& a) { return a.x[f]*u[1] + a.y[f]*u[2] + a.z[f]*u[4]; };
    return {u[0], along(m.normal), along(m.tangent1), u[3], along(m.tangent2)};
}

State from_face(const State& u, const UnstructuredMesh& m, int f) {
    const auto back = [&](const std::vector<double>& n, const std::vector<double>& a, const std::vector<double>& b) {
        return n[f]*u[1] + a[f]*u[2] + b[f]*u[4];
    };
    return {u[0], back(m.normal.x, m.tangent1.x, m.tangent2.x), back(m.normal.y, m.tangent1.y, m.tangent2.y), u[3],
            back(m.normal.z, m.tangent1.z, m.tangent2.z)};
}

State boundary_state(const State& u, const UnstructuredMesh& m, int f, BCType bc, const EOS& eos, const BCParams& p) {
    if (bc == BCType::Transmissive) return u;
    const bool volume = m.dim == 3;
    const double x = m.normal.x[f], y = m.normal.y[f], z = m.normal.z[f];
    State w = eos.cons_to_prim(u);
    const double vn = volume ? x*w[1]+y*w[2]+z*w[4] : x*w[1]+y*w[2];
    if (bc == BCType::Wall) {
        w[1] -= 2*vn*x;
        w[2] -= 2*vn*y;
        if (volume) w[4] -= 2*vn*z;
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
    mix(m.vertex_offsets);
    mix(m.vertices);
    mix(m.nodes.x);
    mix(m.nodes.y);
    mix(m.nodes.z);
    return std::to_string(m.volume.size()) + "-" + std::to_string(hash);
}
}

Unstructured::Unstructured(const SimParams& p, const std::string& path, CellComm communication) : comm(std::move(communication)) {
    if (p.use_amr || p.use_ibm || p.use_les || p.use_channel_wall_model || p.use_bodyforce ||
        p.use_hot_start || p.nz != 1 || p.flux_quadrature != "midpoint")
        throw std::invalid_argument("mesh_file excludes LES, body forces, AMR, IBM, hot start, fourth-order quadrature and nz > 1 "
                                    "(the dimension is the mesh's)");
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
    cells = owned = inner = static_cast<int>(grid.volume.size());
    flux_faces = static_cast<int>(grid.area.size());
    if (comm.size > 1) {
        MeshPart part = partition(grid, comm.rank, comm.size);
        if (comm.rank == 0) full = std::make_shared<const UnstructuredMesh>(std::move(grid));
        grid = std::move(part.mesh);
        owned = part.owned;
        inner = part.inner;
        flux_faces = part.flux;
        send = std::move(part.send);
        receive = std::move(part.receive);
        halo.resize(part.global.size());
        outgoing.resize(send.size());
        incoming.resize(receive.size());
        for (size_t r = 0; r < send.size(); ++r) {
            outgoing[r].resize(send[r].size()*kNVar);
            incoming[r].resize(receive[r].size()*kNVar);
        }
    }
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

const Field& Unstructured::exchange(const Field& u) {
    std::copy(u.begin(), u.end(), halo.begin());
    for (size_t r = 0; r < send.size(); ++r)
        for (size_t i = 0; i < send[r].size(); ++i)
            std::copy(u[send[r][i]].begin(), u[send[r][i]].end(), outgoing[r].begin() + i*kNVar);
    comm.exchange(outgoing, incoming);
    for (size_t r = 0; r < receive.size(); ++r)
        for (size_t i = 0; i < receive[r].size(); ++i)
            std::copy_n(incoming[r].begin() + i*kNVar, kNVar, halo[receive[r][i]].begin());
    return halo;
}

void Unstructured::gather(const Field& u, Field& all) const {
    if (comm.size <= 1) {
        all = u;
        return;
    }
    std::vector<int> counts(static_cast<size_t>(comm.size)), displs(static_cast<size_t>(comm.size));
    for (int r = 0; r < comm.size; ++r) {
        displs[r] = block_begin(cells, r, comm.size)*kNVar;
        counts[r] = block_begin(cells, r+1, comm.size)*kNVar - displs[r];
    }
    all.resize(static_cast<size_t>(cells));
    comm.allgatherv(u.front().data(), owned*kNVar, all.front().data(), counts.data(), displs.data());
}

void Unstructured::prepare_least_squares() {
    const auto& m = grid;
    const bool volume = m.dim == 3;
    const int n = static_cast<int>(m.volume.size());
    primitive.resize(n);
    if (linear) {
        grad_x.resize(inner);
        grad_y.resize(inner);
        if (volume) grad_z.resize(inner);
    }
    two_pass = linear && switch_on("FENICE_NO_FUSED");
    if (two_pass) {
        left_state.resize(flux.size());
        right_state.resize(flux.size());
    }
    weight_x.resize(m.faces.size());
    weight_y.resize(m.faces.size());
    if (volume) weight_z.resize(m.faces.size());
    for (int i = 0; i < inner; ++i) {
        double xx = 0, yy = 0, xy = 0, zz = 0, xz = 0, yz = 0;
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j];
            const double sign = m.owner[f] == i ? 1. : -1.;
            double x = sign*m.delta.x[f], y = sign*m.delta.y[f], z = sign*m.delta.z[f];
            if (m.neighbour[f] < 0) {
                const auto bc = conditions[m.patch[f]];
                if (bc == BCType::Wall || bc == BCType::NoSlip || bc == BCType::MovingWall) {
                    // Reflect across the wall plane. A skew face centroid would add a spurious tangential offset.
                    const double nx = m.normal.x[f], ny = m.normal.y[f], nz = m.normal.z[f];
                    const double distance = x*nx + y*ny + z*nz;
                    x = distance*nx;
                    y = distance*ny;
                    z = distance*nz;
                }
            }
            const double w = volume ? 1/(x*x + y*y + z*z) : 1/(x*x + y*y);
            weight_x[j] = w*x;
            weight_y[j] = w*y;
            xx += w*x*x;
            xy += w*x*y;
            yy += w*y*y;
            if (volume) {
                weight_z[j] = w*z;
                xz += w*x*z;
                yz += w*y*z;
                zz += w*z*z;
            }
        }
        if (volume) {
            // Cofactors of the symmetric 3x3 normal matrix.
            const double a = yy*zz - yz*yz, b = xz*yz - xy*zz, c = xy*yz - xz*yy;
            const double d = xx*zz - xz*xz, e = xy*xz - xx*yz, g = xx*yy - xy*xy;
            const double det = xx*a + xy*b + xz*c;
            if (!(det > 0)) throw std::invalid_argument("singular least-squares stencil");
            for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
                const double x = weight_x[j], y = weight_y[j], z = weight_z[j];
                weight_x[j] = (a*x + b*y + c*z)/det;
                weight_y[j] = (b*x + d*y + e*z)/det;
                weight_z[j] = (c*x + e*y + g*z)/det;
            }
        } else {
            const double det = xx*yy - xy*xy;
            if (!(det > 0)) throw std::invalid_argument("singular least-squares stencil");
            for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
                const double x = weight_x[j], y = weight_y[j];
                weight_x[j] = (yy*x - xy*y)/det;
                weight_y[j] = (xx*y - xy*x)/det;
            }
        }
    }
}

template<bool D3>
void Unstructured::gradients(const Field& u, const EOS& eos) {
    ProfileScope scope(Section::Reconstruct);
    const auto& m = grid;
    const int n = static_cast<int>(u.size()), ng = inner;
#pragma omp parallel for schedule(static) if(n >= kOmpMinWork)
    for (int i = 0; i < n; ++i) primitive[i] = eos.cons_to_prim(u[i]);

#pragma omp parallel for schedule(static) if(ng >= kOmpMinWork)
    for (int i = 0; i < ng; ++i) {
        State gx{}, gy{}, gz{}, low{}, high{};
        double tx = 0, ty = 0, tz = 0;
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j], k = m.owner[f] == i ? m.neighbour[f] : m.owner[f];
            const State other = k < 0 ? eos.cons_to_prim(ghost[f]) : primitive[k];
            if (viscous) {
                const double dt = other[3]/other[0] - primitive[i][3]/primitive[i][0];
                tx += weight_x[j]*dt;
                ty += weight_y[j]*dt;
                if constexpr (D3) tz += weight_z[j]*dt;
            }
            for (int q = 0; q < kNVar; ++q) {
                const double diff = other[q] - primitive[i][q];
                gx[q] += weight_x[j]*diff;
                gy[q] += weight_y[j]*diff;
                if constexpr (D3) gz[q] += weight_z[j]*diff;
                low[q] = std::min(low[q], diff);
                high[q] = std::max(high[q], diff);
            }
        }
        if (viscous) {
            visc_x[i] = {0.,gx[1],gx[2],tx,gx[4]};
            visc_y[i] = {0.,gy[1],gy[2],ty,gy[4]};
            if constexpr (D3) visc_z[i] = {0.,gz[1],gz[2],tz,gz[4]};
        }
        if (!linear) continue;
        State phi{};
        phi.fill(1.);
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j];
            const double x = m.midpoint.x[f]-m.centre.x[i], y = m.midpoint.y[f]-m.centre.y[i];
            const double z = m.midpoint.z[f]-m.centre.z[i];
            for (int q = 0; q < kNVar; ++q) {
                double d = gx[q]*x + gy[q]*y;
                if constexpr (D3) d += gz[q]*z;
                if (d == 0) continue;
                const double a = d > 0 ? high[q] : low[q];
                phi[q] = std::min(phi[q], a/d);
            }
        }
        for (int q = 0; q < kNVar; ++q) {
            grad_x[i][q] = phi[q]*gx[q];
            grad_y[i][q] = phi[q]*gy[q];
            if constexpr (D3) grad_z[i][q] = phi[q]*gz[q];
        }
    }
}

template<bool D3>
void Unstructured::convective(const Field& u, const EOS& eos, const RiemannSolver& solver, const BCParams& p) {
    if (linear || viscous) gradients<D3>(u, eos);
    ProfileScope scope(Section::Flux);
    const auto& m = grid;
    const int nf = flux_faces;
    const auto trace = [&](int i, int f) {
        const double x = m.midpoint.x[f]-m.centre.x[i], y = m.midpoint.y[f]-m.centre.y[i];
        State w = primitive[i];
        if constexpr (D3) {
            const double z = m.midpoint.z[f]-m.centre.z[i];
            for (int q = 0; q < kNVar; ++q) w[q] += grad_x[i][q]*x + grad_y[i][q]*y + grad_z[i][q]*z;
        } else {
            for (int q = 0; q < kNVar; ++q) w[q] += grad_x[i][q]*x + grad_y[i][q]*y;
        }
        keep_positive(w, primitive[i], eos.p_inf);
        return eos.prim_to_cons(w);
    };
    const auto states = [&](int f, State& left, State& right) {
        const int a = m.owner[f], b = m.neighbour[f];
        if (b < 0 && !reconstruct_boundary) {
            left = u[a];
            right = ghost[f];
            return;
        }
        left = trace(a, f);
        right = b >= 0 ? trace(b, f) :
            boundary_state(left, m, f, conditions[m.patch[f]], eos, p);
    };
    // Keep the separate face pass for bit comparisons.
    if (two_pass) {
#pragma omp parallel for schedule(static) if(nf >= kOmpMinWork)
        for (int f = 0; f < nf; ++f) states(f, left_state[f], right_state[f]);
    }
    constexpr int batch = 32;
    static constexpr int axes[batch] = {};
#pragma omp parallel for schedule(static) if(nf >= kOmpMinWork)
    for (int start = 0; start < nf; start += batch) {
        State l[batch], r[batch], local[batch];
        const int count = std::min(batch, nf-start);
        const auto normal = [&](const State& w, int f) {
            if constexpr (D3) return to_face(w,m,f);
            else return rotate(w,m.normal.x[f],m.normal.y[f]);
        };
        for (int j = 0; j < count; ++j) {
            const int f = start+j, a = m.owner[f], b = m.neighbour[f];
            if (two_pass) {
                l[j] = normal(left_state[f], f);
                r[j] = normal(right_state[f], f);
            } else if (!linear || (b < 0 && !reconstruct_boundary)) {
                l[j] = normal(u[a], f);
                r[j] = normal(b < 0 ? ghost[f] : u[b], f);
            } else {
                const State left = trace(a, f);
                l[j] = normal(left, f);
                r[j] = normal(b >= 0 ? trace(b, f) :
                    boundary_state(left, m, f, conditions[m.patch[f]], eos, p), f);
            }
        }
        solver.face_flux_batch(l,r,axes,count,local,speed.data()+start);
        for (int j = 0; j < count; ++j) {
            const int f = start+j;
            flux[f] = D3 ? from_face(local[j],m,f) : rotate(local[j],m.normal.x[f],-m.normal.y[f]);
        }
    }
}

void Unstructured::prepare_viscous() {
    const auto& m = grid;
    visc_x.resize(inner);
    visc_y.resize(inner);
    if (m.dim == 3) visc_z.resize(inner);
    diffusion.resize(owned);
    inv_d2.resize(m.area.size());
    inv_dn.resize(m.area.size());
    for (size_t f = 0; f < m.area.size(); ++f) {
        const double x = m.delta.x[f], y = m.delta.y[f], z = m.delta.z[f];
        const double dn = x*m.normal.x[f] + y*m.normal.y[f] + z*m.normal.z[f];
        if (!(dn > 0)) throw std::invalid_argument("nonpositive normal centre spacing");
        inv_d2[f] = 1/(x*x + y*y + z*z);
        inv_dn[f] = 1/dn;
    }
    // Both opposite faces contribute. On rectangles and boxes this is 2*sum(1/h^2).
    for (int i = 0; i < owned; ++i) {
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
    const int nf = flux_faces;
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

void Unstructured::subtract_viscous_3d(const BCParams& p, double conductivity) {
    ProfileScope scope(Section::Viscous);
    const auto& m = grid;
    const int nf = flux_faces;
    using Vector = std::array<double,3>;
    const auto dot = [](const Vector& a, const Vector& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
    constexpr int slot[3] = {1, 2, 4};
#pragma omp parallel for schedule(static) if(nf >= kOmpMinWork)
    for (int f = 0; f < nf; ++f) {
        const int a = m.owner[f], b = m.neighbour[f];
        const Vector n{m.normal.x[f], m.normal.y[f], m.normal.z[f]};
        const State& l = primitive[a];
        const auto cell = [&](int c, int q) { return Vector{visc_x[c][q], visc_y[c][q], visc_z[c][q]}; };
        Vector grad[3], velocity{};
        double heat = 0;
        if (b >= 0) {
            const State& r = primitive[b];
            const Vector d{m.delta.x[f], m.delta.y[f], m.delta.z[f]};
            const auto gradient = [&](int q, double jump) {
                const Vector left = cell(a, q), right = cell(b, q);
                Vector g{.5*(left[0]+right[0]), .5*(left[1]+right[1]), .5*(left[2]+right[2])};
                const double correction = (jump - dot(g, d))*inv_d2[f];
                for (int k = 0; k < 3; ++k) g[k] += correction*d[k];
                return g;
            };
            for (int i = 0; i < 3; ++i) {
                grad[i] = gradient(slot[i], r[slot[i]]-l[slot[i]]);
                velocity[i] = .5*(l[slot[i]]+r[slot[i]]);
            }
            heat = conductivity*dot(gradient(3, r[3]/r[0]-l[3]/l[0]), n);
        } else {
            const auto bc = conditions[m.patch[f]];
            const double inverse_distance = 2*inv_dn[f];
            const Vector inside{l[1], l[2], l[4]};
            if (bc == BCType::Wall) {
                // Adiabatic slip: the normal stress of the normal derivative and of the divergence along the wall.
                const double normal = -dot(n, inside)*inverse_distance;
                double tangent = 0;
                for (int i = 0; i < 3; ++i) {
                    const Vector g = cell(a, slot[i]);
                    tangent += g[i] - n[i]*dot(g, n);
                }
                const double stress = mu*(kMuDiag*normal - kMuOff*tangent);
                for (int i = 0; i < 3; ++i) flux[f][slot[i]] -= stress*n[i];
                continue;
            }
            if (bc == BCType::Transmissive || bc == BCType::Outlet) {
                for (int i = 0; i < 3; ++i) {
                    grad[i] = cell(a, slot[i]);
                    const double along = dot(grad[i], n);
                    for (int k = 0; k < 3; ++k) grad[i][k] -= along*n[k];
                }
                velocity = inside;
            } else {
                if (bc == BCType::MovingWall || bc == BCType::VelInlet) velocity = {p.u_in, p.v_in, 0.};
                for (int i = 0; i < 3; ++i) {
                    const double difference = (velocity[i]-inside[i])*inverse_distance;
                    for (int k = 0; k < 3; ++k) grad[i][k] = difference*n[k];
                }
            }
        }
        const double divergence = grad[0][0] + grad[1][1] + grad[2][2];
        Vector traction{};
        for (int i = 0; i < 3; ++i) {
            for (int k = 0; k < 3; ++k) {
                const double stress = i == k ? mu*(2*grad[i][i] - kMuOff*divergence) : mu*(grad[i][k]+grad[k][i]);
                traction[i] += stress*n[k];
            }
        }
        for (int i = 0; i < 3; ++i) flux[f][slot[i]] -= traction[i];
        flux[f][3] -= dot(velocity, traction) + heat;
    }
}

double Unstructured::residual(const Field& own, Field& rhs, const EOS& eos, const RiemannSolver& solver, const BCParams& p) {
    const Field& u = comm.size > 1 ? exchange(own) : own;
    const auto& m = grid;
    const bool volume = m.dim == 3;
    const int nb = static_cast<int>(exterior.size()), nc = owned;
    rhs.resize(own.size());
    {
        ProfileScope scope(Section::Boundary);
#pragma omp parallel for schedule(static) if(nb >= kOmpMinWork)
        for (int i = 0; i < nb; ++i) {
            int f = exterior[i];
            ghost[f] = boundary_state(u[m.owner[f]], m, f, conditions[m.patch[f]], eos, p);
        }
    }
    if (volume) convective<true>(u, eos, solver, p);
    else convective<false>(u, eos, solver, p);
    const double conductivity = viscous ? eos.transport_law().thermal_conductivity(mu,pr) : 0.;
    if (viscous) {
        if (volume) subtract_viscous_3d(p, conductivity);
        else subtract_viscous(p, conductivity);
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
            double rate = (wave+speed_guard)*m.inv_h[i];
            if (viscous) rate += diffusion[i]*viscous_nu_eff(mu,conductivity,eos.gamma,primitive[i][0]);
            largest = std::max(largest,rate);
        }
#pragma omp critical
        bound = std::max(bound,largest);
    }
    if (comm.size > 1) bound = comm.allreduce_max(bound);
    return bound - speed_guard;
}

void Unstructured::save(const std::string& path, const Field& all, double time, int step) const {
    const auto tmp = std::filesystem::path(path).replace_extension("").string() + "_tmp.npz";
    write_npz(tmp, {{"format_version", NpyArray::from_int(1)}, {"mesh", NpyArray::from_strings({fingerprint})},
                    {"U", field_to_npy(all,5)}, {"t", NpyArray::from_double(time)}, {"step", NpyArray::from_int(step)}});
    rename_replace(tmp,path);
}

int Unstructured::restore(const std::string& path, Field& u, double& time) const {
    auto a = read_npz(path);
    if (!a.count("mesh") || a.at("format_version").scalar() != 1 ||
        a.at("mesh").as_strings() != std::vector<std::string>{fingerprint} ||
        a.at("U").shape != std::vector<int64_t>{static_cast<int64_t>(cells),5})
        throw std::runtime_error("incompatible checkpoint version or mesh");
    double step = a.at("step").scalar();
    time = a.at("t").scalar();
    if (!(step >= 0 && step <= std::numeric_limits<int>::max() && std::floor(step) == step && std::isfinite(time)))
        throw std::runtime_error("invalid checkpoint step or time");
    const Field all = npy_to_field(a.at("U"));
    const int begin = block_begin(cells, comm.rank, comm.size);
    u.assign(all.begin() + begin, all.begin() + begin + owned);
    return static_cast<int>(step);
}
}
