#include "DynamicLES.hpp"
#include "fv/MPIDecomposition.hpp"

#include <algorithm>
#include <cmath>

namespace fv::detail {
namespace {
using Vector = std::array<double, 3>;
// Symmetric tensors store xx, yy, zz, yz, xz, xy.
constexpr int ij(int i, int j) { return i == j ? i : 6 - i - j; }

// Each separable pass exchanges one plane, including the results of preceding passes.
template<class Row>
void exchange(const Mesh& m, const MPIDecomposition* part, const std::vector<Row>& v,
              std::vector<Row>& lo, std::vector<Row>& hi) {
#ifdef FV_USE_MPI
    if (!part) return;
    const bool x = part->dir == 'x';
    const int count = (x ? m.ny : m.nx) * m.nz;
    const int offset = x ? m.nx - 1 : (m.ny - 1) * m.nx;
    std::vector<Row> first(count), last(count);
    lo.resize(count);
    hi.resize(count);
    for (int s = 0; s < count; ++s) {
        const int c = x ? s * m.nx : (s / m.nx) * m.nx * m.ny + s % m.nx;
        first[s] = v[c];
        last[s] = v[c + offset];
    }
    const int prev = (part->rank + part->n_ranks - 1) % part->n_ranks;
    const int next = (part->rank + 1) % part->n_ranks;
    const int bytes = count * static_cast<int>(sizeof(Row));
    MPI_Sendrecv(first.data(), bytes, MPI_BYTE, prev, 71, hi.data(), bytes, MPI_BYTE, next, 71, part->comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(last.data(), bytes, MPI_BYTE, next, 72, lo.data(), bytes, MPI_BYTE, prev, 72, part->comm, MPI_STATUS_IGNORE);
#else
    (void)m; (void)part; (void)v; (void)lo; (void)hi;
#endif
}

struct Box {
    const Mesh& m;
    const MPIDecomposition* part;
    int split = -1;
    int n = m.num_cells();
    int stride[3] = {1, m.nx, m.nx * m.ny};
    int width[3] = {m.nx, m.ny, m.nz};

    template<class Row>
    const Row& neighbor(const std::vector<Row>& v, const std::vector<Row>& halo, int c, int d, int sign) const {
        const int t = (c / stride[d]) % width[d] + sign;
        if (t >= 0 && t < width[d]) return v[c + sign * stride[d]];
        if (d == split) return halo[d == 0 ? c / m.nx : (c / stride[2]) * m.nx + c % m.nx];
        return v[c - sign * (width[d] - 1) * stride[d]];
    }

    template<class Row>
    void filter(std::vector<Row>& v, double w = 0.25) const {
        std::vector<Row> tmp(n), lo, hi;
        for (int d = 0; d < 3; ++d) {
            if (d == split) exchange(m, part, v, lo, hi);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
            for (int c = 0; c < n; ++c) {
                const auto& l = neighbor(v, lo, c, d, -1);
                const auto& r = neighbor(v, hi, c, d, 1);
                for (size_t q = 0; q < l.size(); ++q)
                    tmp[c][q] = v[c][q] + w * ((l[q] - v[c][q]) + (r[q] - v[c][q]));
            }
            v.swap(tmp);
        }
    }
};

// Density-weighted raw moments of 1, u, T, uu, uT, u|u|^2.
using Raw = std::array<double, 17>;
Raw moments(double rho, const Vector& u, double t) {
    Raw r{rho, rho*u[0], rho*u[1], rho*u[2], rho*t};
    const double v2 = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) r[5+ij(i,j)] = r[i+1]*u[j];
        r[11+i] = r[i+1]*t;
        r[14+i] = r[i+1]*v2;
    }
    return r;
}

Vector velocity(const Raw& r) { return {r[1]/r[0], r[2]/r[0], r[3]/r[0]}; }

// Favre covariances and contracted third central moment (Martin et al., Eqs. 21, 26, 42).
Similarity similarity(const Raw& r, double rho) {
    Similarity a{};
    const auto u = velocity(r);
    const double scale = rho/r[0];
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j)
            a.stress[ij(i,j)] = scale*(r[5+ij(i,j)] - r[i+1]*u[j]);
        a.heat[i] = scale*(r[11+i] - r[4]*u[i]);
    }
    for (int i = 0; i < 3; ++i) {
        a.triple[i] = scale*(r[14+i] - u[i]*(r[5]+r[6]+r[7]));
        for (int j = 0; j < 3; ++j) a.triple[i] -= 2*u[j]*a.stress[ij(i,j)];
    }
    return a;
}

// The work terms are linear in the unknown stress coefficient. Filter both
// contributions separately so all three fits use the same stage state.
struct Model {
    Similarity a;
    std::array<double, 6> alpha;
    Vector heat, work_a, work_alpha;
};
using Packed = std::array<double, 27>;
Packed pack(const Model& v) {
    Packed p{};
    for (int q = 0; q < 6; ++q) {
        p[q] = v.a.stress[q];
        p[6+q] = v.alpha[q];
    }
    for (int j = 0; j < 3; ++j) {
        p[12+j] = v.a.heat[j];
        p[15+j] = v.heat[j];
        p[18+j] = v.a.triple[j];
        p[21+j] = v.work_a[j];
        p[24+j] = v.work_alpha[j];
    }
    return p;
}

struct Gradients {
    const Box& box;
    const std::vector<Raw>& raw;
    std::vector<Raw> lo, hi;

    Gradients(const Box& b, const std::vector<Raw>& v) : box(b), raw(v) {
        exchange(box.m, box.part, raw, lo, hi);
    }

    Model model(int c, const Similarity& a, double delta2, double* const (*G)[3]) const {
        const double h[] = {box.m.dx, box.m.dy, box.m.dz};
        const auto u = velocity(raw[c]);
        const double rho = raw[c][0];
        double g[3][3], dt[3];
        for (int j = 0; j < 3; ++j) {
            const auto& l = box.neighbor(raw, lo, c, j, -1);
            const auto& r = box.neighbor(raw, hi, c, j, 1);
            dt[j] = (r[4]/r[0] - l[4]/l[0])/(2*h[j]);
            for (int i = 0; i < 3; ++i)
                g[i][j] = G ? G[i][j][c] : ((r[i+1]-l[i+1])/(2*h[j]) - u[i]*((r[0]-l[0])/(2*h[j])))/rho;
        }
        double s2 = 0;
        for (int i = 0; i < 3; ++i)
            for (int j = i; j < 3; ++j) {
                const double s = g[i][j]+g[j][i];
                s2 += (i == j ? 0.5 : 1.0)*s*s;
            }
        const double factor = -delta2*rho*std::sqrt(s2);
        const double trace = (2.0/3.0)*(g[0][0]+g[1][1]+g[2][2]);
        Model v{};
        v.a = a;
        for (int i = 0; i < 3; ++i) {
            v.heat[i] = factor*dt[i];
            for (int j = 0; j < 3; ++j) {
                const int q = ij(i,j);
                v.alpha[q] = factor*(g[i][j]+g[j][i] - (i == j ? trace : 0));
                v.work_a[i] += 2*u[j]*a.stress[q];
                v.work_alpha[i] += 2*u[j]*v.alpha[q];
            }
        }
        return v;
    }
};

// Preserve global summation order for either strip direction. Each column has one owner.
using Fit = std::array<double, 7>;
Fit sum_columns(const Box& box, std::vector<Fit>& columns) {
#ifdef FV_USE_MPI
    if (const auto* p = box.part) {
        std::vector<Fit> global(p->nx*p->ny);
        for (int j = 0; j < box.m.ny; ++j)
            for (int i = 0; i < box.m.nx; ++i)
                global[(j+p->j_start)*p->nx+i+p->i_start] = columns[j*box.m.nx+i];
        MPI_Allreduce(MPI_IN_PLACE, global.data(), static_cast<int>(global.size()*7), MPI_DOUBLE, MPI_SUM, p->comm);
        columns.swap(global);
    }
#else
    (void)box;
#endif
    Fit sum{};
    for (const auto& col : columns)
        for (int q = 0; q < 7; ++q) sum[q] += col[q];
    return sum;
}
}  // namespace

void DynamicLES::compute(const Mesh& m, const Field& padded, double* const (*G)[3], double delta2, const MPIDecomposition* part) {
    Box box{m, part};
#ifdef FV_USE_MPI
    if (part) box.split = part->dir == 'x' ? 0 : 1;
#endif
    const int n = box.n;
    cells.resize(n);
    std::vector<Raw> raw(n);
    std::vector<Packed> grid;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) {
        const int i = c%m.nx, j = (c/m.nx)%m.ny, k = c/box.stride[2];
        const State& w = padded[((k+1)*(m.ny+2)+j+1)*(m.nx+2)+i+1];
        raw[c] = moments(w[0], {w[1], w[2], w[4]}, w[3]/w[0]);
    }
    {
        auto smooth = raw;
        box.filter(smooth, 1.0/16.0);
        const Gradients grad(box, raw);
        grid.resize(n);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = 0; c < n; ++c) {
            cells[c] = similarity(smooth[c], raw[c][0]);
            grid[c] = pack(grad.model(c, cells[c], delta2, G));
        }
    }
    box.filter(grid);
    box.filter(raw);
    std::vector<Raw> twice(n);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c)
        twice[c] = moments(raw[c][0], velocity(raw[c]), raw[c][4]/raw[c][0]);
    box.filter(twice);
    const Gradients test(box, raw);
    const int plane = box.stride[2];
    std::vector<Fit> columns(plane);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int xy = 0; xy < plane; ++xy) {
        Fit f{};
        for (int c = xy; c < n; c += plane) {
            const auto& r = raw[c];
            const auto& h = grid[c];
            const auto l = similarity(r, r[0]);
            const auto b = test.model(c, similarity(twice[c], r[0]), 4*delta2, nullptr);
            // Eq. 22, including both copies of each off-diagonal entry.
            for (int q = 0; q < 6; ++q) {
                const double M = b.alpha[q]-h[6+q];
                const double weight = q < 3 ? 1 : 2;
                f[0] += weight*M*(l.stress[q]-b.a.stress[q]+h[q]);
                f[1] += weight*M*M;
            }
            const auto u = velocity(r);
            const double v2 = u[0]*u[0]+u[1]*u[1]+u[2]*u[2];
            for (int j = 0; j < 3; ++j) {
                // Eq. 27 for C/Pr_t and Eqs. 45-47 for C_J.
                const double T = b.heat[j]-h[15+j];
                f[2] += T*(l.heat[j]-b.a.heat[j]+h[12+j]);
                f[3] += T*T;
                const double P = b.a.triple[j]-h[18+j];
                f[4] += P*(r[14+j]-r[1+j]*v2-b.work_a[j]+h[21+j]);
                f[5] += P*(b.work_alpha[j]-h[24+j]);
                f[6] += P*P;
            }
        }
        columns[xy] = f;
    }
    const auto f = sum_columns(box, columns);
    viscosity = f[1] > 0 ? std::max(0.0, f[0]/f[1]) : 0;
    diffusivity = f[3] > 0 ? std::max(0.0, f[2]/f[3]) : 0;
    diffusion = f[6] > 0 ? (f[4]-viscosity*f[5])/f[6] : 0;
    exchange(m, part, cells, lo, hi);
}

void DynamicLES::add_flux(State& flux, int d, double area, double cp, double scale, const double dev[3],
                          const double vf[3], double dT, int left, int right, int slab, bool low, bool high) const {
    const auto& l = low && !lo.empty() ? lo[slab] : cells[left];
    const auto& r = high && !hi.empty() ? hi[slab] : cells[right];
    double energy = cp*(diffusivity*scale*dT - 0.5*(l.heat[d]+r.heat[d]))
                    - 0.25*diffusion*(l.triple[d]+r.triple[d]);
    for (int i = 0; i < 3; ++i) {
        const int q = ij(i,d);
        const double traction = viscosity*scale*dev[i] - 0.5*(l.stress[q]+r.stress[q]);
        flux[kMom[i]] += area*traction;
        energy += vf[i]*traction;
    }
    flux[3] += area*energy;
}
}  // namespace fv::detail
