#include "fv/Unstructured.hpp"
#include "fv/TestCases.hpp"
#include "fv/IO.hpp"
#include "SchemesSimd.hpp"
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

State boundary_state(const State& u, const UnstructuredMesh& m, int f, BCType bc, const EOS& eos, const BCParams& p,
                     double p0, double t0) {
    if (bc == BCType::Transmissive) return u;
    const bool volume = m.dim == 3;
    const double x = m.normal.x[f], y = m.normal.y[f], z = m.normal.z[f];
    State w = eos.cons_to_prim(u);
    const double vn = volume ? x*w[1]+y*w[2]+z*w[4] : x*w[1]+y*w[2];
    if (bc == BCType::TotalInlet) {
        // Outgoing invariant J = vn + a/k. For normal inflow vn = -q,
        // a = k(J+q) and a^2 + k q^2 = gamma T0. Bound q by rest and sonic inflow.
        const double g = eos.gamma, k = .5*(g-1.), a02 = g*t0;
        const double sonic = std::sqrt(a02/(1.+k));
        const double j = std::clamp(vn + eos.sound_speed(w[3],w[0])/k,
                                    sonic*(1./k-1.), std::sqrt(a02)/k);
        const double q = std::clamp((std::sqrt((1.+k)*a02/k - k*j*j) - k*j)/(1.+k), 0., sonic);
        const double ratio = 1. - k*q*q/a02;
        const double pressure = p0*std::pow(ratio,g/(g-1.));
        return eos.prim_to_cons({pressure/(t0*ratio), -q*x, -q*y, pressure, volume ? -q*z : 0.});
    }
    if (bc == BCType::Wall) {
        w[1] -= 2*vn*x;
        w[2] -= 2*vn*y;
        if (volume) w[4] -= 2*vn*z;
    } else if (bc == BCType::Outlet) {
        if (vn < 0) w[1] = w[2] = w[4] = 0;
        w[3] = std::max(p.p_out, 1e-5);
    } else {
        if (bc == BCType::VelInlet) w[0] = inlet_ghost_density(p.rho_in, w[0]);
        w[1] = bc == BCType::NoSlip ? -w[1] : 2*p.u_in-w[1];
        w[2] = bc == BCType::NoSlip ? -w[2] : 2*p.v_in-w[2];
        w[4] = -w[4];
    }
    return eos.prim_to_cons(w);
}

// d(p/rho)/dn at a velocity inlet, between the cell and the mean of cell and ghost (boundary_state) on the face.
double inlet_temperature_gradient(const State& w, double rho_in, double inverse_distance) {
    return 0.5 * (w[3] / inlet_ghost_density(rho_in, w[0]) - w[3] / w[0]) * inverse_distance;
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

void require_file_mesh_case(const TestCase& test) {
    if (!test.initial.profile.empty() || !test.probes.empty() || !test.samples.empty() || !test.averages.empty())
        throw std::invalid_argument("mesh_file requires initial state expressions and no sampling outputs");
}

// Two-ring viscous reconstruction. Coefficients in each cell are ordered
// x,y[,z],xx,xy[,xz],yy[,yz,zz]. Each row holds u,v,T,w.
struct ViscousQuadratic {
    using Row = std::array<double, 4>;
    using Basis = std::array<double, 9>;
    std::vector<int> offsets{0}, cells;
    std::vector<double> weights;
    std::vector<Row> coefficients;
    int dim, terms;
    std::vector<int> fallback;
    int linear_count = 0;

    ViscousQuadratic(const UnstructuredMesh& m, int count) : dim(m.dim), terms(dim == 3 ? 9 : 5) {
        coefficients.resize(static_cast<size_t>(count) * terms);
        // Upper bound before deduplication, for reserving contiguous stencil storage.
        size_t estimate = 0;
        for (int i = 0; i < count; ++i)
            for (int j = m.offsets[i]; j < m.offsets[i + 1]; ++j) {
                const int f = m.faces[j], b = m.owner[f] == i ? m.neighbour[f] : m.owner[f];
                if (b >= 0) estimate += m.offsets[b + 1] - m.offsets[b];
            }
        offsets.reserve(count + 1);
        cells.reserve(estimate);
        weights.reserve(estimate * terms);
        std::vector<int> ids;
        std::vector<Basis> rows;
        std::vector<double> scales;

        for (int i = 0; i < count; ++i) {
            ids.clear();
            const auto collect = [&](int c) {
                for (int j = m.offsets[c]; j < m.offsets[c + 1]; ++j) {
                    const int f = m.faces[j], b = m.owner[f] == c ? m.neighbour[f] : m.owner[f];
                    if (b >= 0 && b != i && std::find(ids.begin(), ids.end(), b) == ids.end()) ids.push_back(b);
                }
            };
            collect(i);
            const int first = static_cast<int>(ids.size());
            for (int j = 0; j < first; ++j) collect(ids[j]);
            if (static_cast<int>(ids.size()) >= terms && fit(m, i, ids, rows, scales))
                cells.insert(cells.end(), ids.begin(), ids.end());
            offsets.push_back(static_cast<int>(cells.size()));
        }
        // Only boundary and fallback faces read the linear viscous gradients.
        fallback.assign(count, -1);
        for (int i = 0; i < count; ++i)
            for (int j = m.offsets[i]; j < m.offsets[i + 1]; ++j) {
                const int f = m.faces[j], b = m.owner[f] == i ? m.neighbour[f] : m.owner[f];
                if (b < 0 || b >= count || !available(i, b)) {
                    fallback[i] = linear_count++;
                    break;
                }
            }
    }

    bool fit(const UnstructuredMesh& m, int i, const std::vector<int>& ids, std::vector<Basis>& rows,
             std::vector<double>& scales) {
        rows.resize(ids.size());
        scales.resize(ids.size());
        const double inv = m.inv_h[i];
        // Reject stretched planar cells, using perimeter squared / (16 area).
        if (dim == 2 && m.volume[i] * inv * inv > 3.) return false;
        for (size_t j = 0; j < ids.size(); ++j) {
            const int b = ids[j];
            const double d[3] = {(m.centre.x[b] - m.centre.x[i]) * inv, (m.centre.y[b] - m.centre.y[i]) * inv,
                                 (m.centre.z[b] - m.centre.z[i]) * inv};
            const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (!(r > 0)) return false;
            scales[j] = 1 / r;
            auto& row = rows[j];
            for (int k = 0; k < dim; ++k) row[k] = d[k] / r;
            int t = dim;
            for (int k = 0; k < dim; ++k)
                for (int l = k; l < dim; ++l) row[t++] = (k == l ? .5 : 1.) * d[k] * d[l] / r;
        }
        // Reorthogonalized QR of the scaled, inverse-distance weighted matrix.
        Basis R[9]{};
        for (int k = 0; k < terms; ++k) {
            for (int pass = 0; pass < 2; ++pass)
                for (int l = 0; l < k; ++l) {
                    double dot = 0;
                    for (const auto& row : rows) dot += row[k] * row[l];
                    R[l][k] += dot;
                    for (auto& row : rows) row[k] -= dot * row[l];
                }
            double sum = 0;
            for (const auto& row : rows) sum += row[k] * row[k];
            const double norm = std::sqrt(sum);
            if (!(norm > 1.e-7)) return false;
            R[k][k] = norm;
            for (auto& row : rows) row[k] /= norm;
        }
        // Bound amplification of perturbations in the dimensionless weighted fit.
        // For A=QR, ||A||_F ||A^+||_F = ||R||_F ||R^-1||_F.
        double norm2 = 0, inverse2 = 0;
        for (int j = 0; j < terms; ++j) {
            Basis column{};
            for (int k = j; k >= 0; --k) {
                double rhs = k == j ? 1. : 0.;
                for (int l = k + 1; l <= j; ++l) rhs -= R[k][l] * column[l];
                column[k] = rhs / R[k][k];
                norm2 += R[k][j] * R[k][j];
                inverse2 += column[k] * column[k];
            }
        }
        if (!(norm2 * inverse2 <= 100. * 100.)) return false;
        for (size_t j = 0; j < ids.size(); ++j) {
            auto& row = rows[j];
            for (int k = terms - 1; k >= 0; --k) {
                for (int l = k + 1; l < terms; ++l) row[k] -= R[k][l] * row[l];
                row[k] /= R[k][k];
            }
            for (int k = 0; k < terms; ++k) weights.push_back(row[k] * scales[j] * (k < dim ? inv : inv * inv));
        }
        return true;
    }

    template <int K> void accumulate(const Field& w, int count) {
#pragma omp parallel for schedule(static) if (count >= kOmpMinWork)
        for (int i = 0; i < count; ++i) {
            Row out[K]{};
            const State& a = w[i];
            const double temp = a[3] / a[0];
            for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
                const State& b = w[cells[j]];
                const Row diff = {b[1] - a[1], b[2] - a[2], b[3] / b[0] - temp, b[4] - a[4]};
                const double* wt = weights.data() + static_cast<size_t>(j) * K;
                for (int k = 0; k < K; ++k)
                    for (int q = 0; q < 4; ++q) out[k][q] += wt[k] * diff[q];
            }
            std::copy_n(out, K, coefficients.data() + static_cast<size_t>(i) * K);
        }
    }

    void evaluate(const Field& w, int count) {
#ifdef FV_SIMD
        if (detail::simd_available()) {
#pragma omp parallel for schedule(static) if (count >= kOmpMinWork)
            for (int i = 0; i < count; ++i)
                detail::quadratic_simd(w.data(), i, terms, offsets.data(), cells.data(), weights.data(),
                                       coefficients.data() + static_cast<size_t>(i) * terms);
            return;
        }
#endif
        if (dim == 3)
            accumulate<9>(w, count);
        else
            accumulate<5>(w, count);
    }

    bool available(int a, int b) const { return offsets[a] != offsets[a + 1] && offsets[b] != offsets[b + 1]; }

    template <int D>
    std::array<Row, D> face(const UnstructuredMesh& m, int f, const State& l, const State& r, double inv_d2) const {
        const int a = m.owner[f], b = m.neighbour[f];
        constexpr int K = D == 3 ? 9 : 5;
        const Row* left = coefficients.data() + static_cast<size_t>(a) * K;
        const Row* right = coefficients.data() + static_cast<size_t>(b) * K;
        const double d[3] = {m.delta.x[f], m.delta.y[f], m.delta.z[f]};
        const double shift[3] = {m.midpoint.x[f] - .5 * (m.centre.x[a] + m.centre.x[b]),
                                 m.midpoint.y[f] - .5 * (m.centre.y[a] + m.centre.y[b]),
                                 m.midpoint.z[f] - .5 * (m.centre.z[a] + m.centre.z[b])};
        Row jump = {r[1] - l[1], r[2] - l[2], r[3] / r[0] - l[3] / l[0], r[4] - l[4]};
        std::array<Row, D> g;
        for (int k = 0; k < D; ++k)
            for (int q = 0; q < 4; ++q) {
                g[k][q] = .5 * (left[k][q] + right[k][q]);
                jump[q] -= g[k][q] * d[k];
            }
        for (int k = 0; k < D; ++k)
            for (int q = 0; q < 4; ++q) g[k][q] += jump[q] * inv_d2 * d[k];
        int t = D;
        for (int k = 0; k < D; ++k)
            for (int j = k; j < D; ++j, ++t)
                for (int q = 0; q < 4; ++q) {
                    const double h = .5 * (left[t][q] + right[t][q]);
                    g[k][q] += h * shift[j];
                    if (j != k) g[j][q] += h * shift[k];
                }
        return g;
    }
};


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
        const auto value = p.source.str("patch."+name);
        const auto bc = value == "total_inlet" ? BCType::TotalInlet : parse_bc(value);
        if (bc == BCType::TotalInlet) {
            inlet_pressure = p.source.num("p0_in", 1.);
            inlet_temperature = p.source.num("T0_in", 1.);
            if (p.use_viscous || p.p_inf != 0. || !(p.gamma > 1. && p.gamma < 3.) ||
                !(inlet_pressure > 0. && inlet_temperature > 0.) ||
                !std::isfinite(inlet_pressure) || !std::isfinite(inlet_temperature))
                throw std::invalid_argument("total_inlet requires inviscid ideal gas, 1 < gamma < 3 and positive finite p0_in, T0_in");
        }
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
    const bool two_ring = p.use_viscous && p.viscous_gradient == "quadratic";
    if (comm.size > 1) {
        MeshPart part = partition(grid, comm.rank, comm.size, two_ring);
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
#ifdef FV_TRACE_CELL
    stage_phi.resize(inner);
    stage_left.resize(flux_faces);
    stage_right.resize(flux_faces);
#endif
    linear = p.reconstruction == "muscl";
    if (linear) {
        limiter = parse_limiter(p.muscl_limiter);
        if (limiter != Limiter::Minmod && limiter != Limiter::VanLeer && limiter != Limiter::MC)
            throw std::invalid_argument("muscl_limiter = " + p.muscl_limiter + " is not available on a file mesh: use Minmod, Van Leer or MC");
    }
    reconstruct_boundary = p.boundary_order == 2;
    viscous = p.use_viscous;
    mu = p.mu;
    pr = p.pr;
    if (linear || viscous) prepare_least_squares();
    if (viscous) {
        if (two_ring) quadratic = std::make_shared<ViscousQuadratic>(grid, inner);
        prepare_viscous();
    }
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

int Unstructured::viscous_index(int cell) const {
    return quadratic ? quadratic->fallback[cell] : cell;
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
        const int vi = viscous ? viscous_index(i) : -1;
        State gx{}, gy{}, gz{}, low{}, high{};
        double tx = 0, ty = 0, tz = 0;
        for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
            const int f = m.faces[j], k = m.owner[f] == i ? m.neighbour[f] : m.owner[f];
            const State other = k < 0 ? eos.cons_to_prim(ghost[f]) : primitive[k];
            if (vi >= 0) {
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
        if (vi >= 0) {
            visc_x[vi] = {0.,gx[1],gx[2],tx,gx[4]};
            visc_y[vi] = {0.,gy[1],gy[2],ty,gy[4]};
            if constexpr (D3) visc_z[vi] = {0.,gz[1],gz[2],tz,gz[4]};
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
                phi[q] = std::min(phi[q], file_mesh_limiter(limiter, a/d));
            }
        }
#ifdef FV_TRACE_CELL
        stage_phi[i] = phi;
#endif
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
            boundary_state(left, m, f, conditions[m.patch[f]], eos, p, inlet_pressure, inlet_temperature);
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
                    boundary_state(left, m, f, conditions[m.patch[f]], eos, p, inlet_pressure, inlet_temperature), f);
            }
            // Use the physical flux of the characteristic face state.
            if (b < 0 && conditions[m.patch[f]] == BCType::TotalInlet) l[j] = r[j];
#ifdef FV_TRACE_CELL
            stage_left[f] = l[j];
            stage_right[f] = r[j];
#endif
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
    const int count = quadratic ? quadratic->linear_count : inner;
    visc_x.resize(count);
    visc_y.resize(count);
    if (m.dim == 3) visc_z.resize(count);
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
            const bool fitted = quadratic && quadratic->available(a, b);
            std::array<ViscousQuadratic::Row, 2> g{};
            if (fitted) g = quadratic->face<2>(m, f, l, r, inv_d2[f]);
            auto gradient = [&](int q, double jump) {
                if (fitted) return std::array<double,2>{g[0][q-1], g[1][q-1]};
                const double x = .5*(visc_x[viscous_index(a)][q]+visc_x[viscous_index(b)][q]);
                const double y = .5*(visc_y[viscous_index(a)][q]+visc_y[viscous_index(b)][q]);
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
                const double tangent = ny*ny*visc_x[viscous_index(a)][1] + nx*nx*visc_y[viscous_index(a)][2]
                                     - nx*ny*(visc_y[viscous_index(a)][1]+visc_x[viscous_index(a)][2]);
                const double stress = mu*(kMuDiag*normal - kMuOff*tangent);
                flux[f][1] -= stress*nx;
                flux[f][2] -= stress*ny;
                continue;
            }
            if (bc == BCType::Transmissive || bc == BCType::Outlet) {
                // Extrapolate in the normal direction only. Cross-stream shear still acts on the face.
                const double ut = -ny*visc_x[viscous_index(a)][1] + nx*visc_y[viscous_index(a)][1];
                const double vt = -ny*visc_x[viscous_index(a)][2] + nx*visc_y[viscous_index(a)][2];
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
                if (bc == BCType::VelInlet) heat = conductivity * inlet_temperature_gradient(l, p.rho_in, inverse_distance);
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
        const auto cell = [&](int c, int q) {
            const int i = viscous_index(c);
            return Vector{visc_x[i][q], visc_y[i][q], visc_z[i][q]};
        };
        Vector grad[3], velocity{};
        double heat = 0;
        if (b >= 0) {
            const State& r = primitive[b];
            const Vector d{m.delta.x[f], m.delta.y[f], m.delta.z[f]};
            const bool fitted = quadratic && quadratic->available(a, b);
            std::array<ViscousQuadratic::Row, 3> rows{};
            if (fitted) rows = quadratic->face<3>(m, f, l, r, inv_d2[f]);
            const auto gradient = [&](int q, double jump) {
                if (fitted) return Vector{rows[0][q-1], rows[1][q-1], rows[2][q-1]};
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
                if (bc == BCType::VelInlet) heat = conductivity * inlet_temperature_gradient(l, p.rho_in, inverse_distance);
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
            ghost[f] = boundary_state(u[m.owner[f]], m, f, conditions[m.patch[f]], eos, p, inlet_pressure, inlet_temperature);
        }
    }
    if (volume) convective<true>(u, eos, solver, p);
    else convective<false>(u, eos, solver, p);
    const double conductivity = viscous ? eos.transport_law().thermal_conductivity(mu,pr) : 0.;
    if (viscous) {
        if (quadratic) quadratic->evaluate(primitive, inner);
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
