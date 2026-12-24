#include "DynamicLES.hpp"
#include "fv/CellMesh.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fv::detail {
namespace {
using Vector = std::array<double, 3>;
// Symmetric tensors store xx, yy, zz, yz, xz, xy.
constexpr int ij(int i, int j) { return i == j ? i : 6 - i - j; }

// One plane to each neighbouring rank: `first` goes to the previous one and arrives there as its `hi`, `last` to the next as its `lo`.
template<class Row>
void swap_planes(const StripLink* part, const std::vector<Row>& first, const std::vector<Row>& last,
                 std::vector<Row>& lo, std::vector<Row>& hi) {
    static_assert(sizeof(Row) % sizeof(double) == 0 && std::is_trivially_copyable<Row>::value, "rows of doubles");
    lo.resize(first.size());
    hi.resize(first.size());
    part->swap(reinterpret_cast<const double*>(first.data()), reinterpret_cast<const double*>(last.data()), reinterpret_cast<double*>(lo.data()),
               reinterpret_cast<double*>(hi.data()), first.size() * (sizeof(Row) / sizeof(double)));
}

// The planes of `v` next to the strip boundaries, to the neighbouring ranks.
template<class Row>
void exchange(const Mesh& m, const StripLink* part, const std::vector<Row>& v, std::vector<Row>& lo, std::vector<Row>& hi) {
    if (!part) return;
    const bool x = part->dir == 'x';
    const int count = (x ? m.ny : m.nx) * m.nz;
    const int offset = x ? m.nx - 1 : (m.ny - 1) * m.nx;
    std::vector<Row> first(count), last(count);
    for (int s = 0; s < count; ++s) {
        const int c = x ? s * m.nx : (s / m.nx) * m.nx * m.ny + s % m.nx;
        first[s] = v[c];
        last[s] = v[c + offset];
    }
    swap_planes(part, first, last, lo, hi);
}

// out[i] = centre[i] + w ((left[i] - centre[i]) + (right[i] - centre[i])): one direction of the three-point filter.
void filter_line(const double* left, const double* centre, const double* right, double w, size_t n, double* out) {
    for (size_t i = 0; i < n; ++i) out[i] = centre[i] + w * ((left[i] - centre[i]) + (right[i] - centre[i]));
}

struct Box {
    const Mesh& m;
    const StripLink* part;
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

    // sink(c, value) receives, for every cell, source(c) filtered with (w, 1 - 2w, w) in x, then y, then z. One sweep over
    // the z planes: each thread keeps three planes filtered in x and y. `source` must not read what `sink` writes.
    template<size_t N, class Source, class Sink>
    void filter(const Source& source, const Sink& sink, double w, std::vector<std::vector<double>>& scratch) const {
        using Row = std::array<double, N>;
        static_assert(sizeof(Row) == N * sizeof(double), "rows are contiguous");
        const int nx = m.nx, ny = m.ny, nz = m.nz, plane = nx * ny;
        const size_t line = static_cast<size_t>(nx) * N, size = static_cast<size_t>(plane) * N;

        // Strip halos: the source itself across x strips, its x-filtered rows across y strips.
        std::vector<Row> first, last, lo, hi;
        const auto x_line = [&](int j, int k, double* out) {   // the source row (j, k), filtered in x
            thread_local std::vector<Row> src;
            src.resize(nx + 2);
            for (int i = 0; i < nx; ++i) src[i + 1] = source((k * ny + j) * nx + i);
            if (split == 0) {
                src[0] = lo[k * ny + j];
                src[nx + 1] = hi[k * ny + j];
            } else {
                src[0] = src[nx];
                src[nx + 1] = src[1];
            }
            const double* v = src[0].data();
            filter_line(v, v + N, v + 2 * N, w, line, out);
        };
        if (split >= 0) {
            const int count = (split == 0 ? ny : nx) * nz;
            first.resize(count);
            last.resize(count);
            if (split == 0) {
                for (int s = 0; s < count; ++s) {
                    first[s] = source(s * nx);
                    last[s] = source(s * nx + nx - 1);
                }
            } else {
                for (int k = 0; k < nz; ++k) {
                    x_line(0, k, first[k * nx].data());
                    x_line(ny - 1, k, last[k * nx].data());
                }
            }
            swap_planes(part, first, last, lo, hi);
        }

        int chunks = 1;
#ifdef _OPENMP
        // A chunk refilters the two planes before it: at least 8 planes per chunk keeps that overhead below a quarter.
        if (n >= kOmpMinWork) chunks = std::min(omp_get_max_threads(), std::max(1, nz / 8));
#endif
        if (scratch.size() < static_cast<size_t>(chunks)) scratch.resize(chunks);
#pragma omp parallel for schedule(static, 1) if (chunks > 1)
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int k0 = nz * chunk / chunks, k1 = nz * (chunk + 1) / chunks;
            std::vector<double>& buffer = scratch[chunk];
            if (buffer.size() < 4 * size) buffer.resize(4 * size);
            double* x = buffer.data() + 3 * size;
            double* ring[3] = {buffer.data(), buffer.data() + size, buffer.data() + 2 * size};
            const auto make_plane = [&](int k, double* out) {   // plane k (periodic), filtered in x and y
                k = (k + nz) % nz;
                for (int j = 0; j < ny; ++j) x_line(j, k, x + j * line);
                for (int j = 0; j < ny; ++j) {
                    const double* below = j > 0 ? x + (j - 1) * line : split == 1 ? lo[k * nx].data() : x + (ny - 1) * line;
                    const double* above = j < ny - 1 ? x + (j + 1) * line : split == 1 ? hi[k * nx].data() : x;
                    filter_line(below, x + j * line, above, w, line, out + j * line);
                }
            };
            make_plane(k0 - 1, ring[0]);
            make_plane(k0, ring[1]);
            std::vector<Row> out(nx);
            for (int k = k0; k < k1; ++k) {
                make_plane(k + 1, ring[2]);
                for (int j = 0; j < ny; ++j) {
                    filter_line(ring[0] + j * line, ring[1] + j * line, ring[2] + j * line, w, line, out[0].data());
                    for (int i = 0; i < nx; ++i) sink(k * plane + j * nx + i, out[i]);
                }
                std::rotate(ring, ring + 1, ring + 3);
            }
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
Fit sum_columns(const StripLink* part, const std::vector<Fit>& columns) {
    std::vector<double> all;
    const double* v = columns.empty() ? nullptr : columns[0].data();
    size_t count = columns.size();
    if (part) {
        part->columns(std::vector<double>(v, v + count * 7), all, 7);
        v = all.data();
        count = all.size() / 7;
    }
    Fit sum{};
    for (size_t c = 0; c < count; ++c)
        for (size_t q = 0; q < 7; ++q) sum[q] += v[c * 7 + q];
    return sum;
}
}  // namespace

struct DynamicLES::Work {
    std::vector<Raw> raw, test;              // moments of the cells, and filtered at the test width
    std::vector<Packed> grid;                // grid-level terms, filtered
    std::vector<Similarity> twice;           // similarity terms of the refiltered test field
    std::vector<std::vector<double>> scratch;
};

void DynamicLES::compute(const Mesh& m, const State* prim, double* const (*G)[3], double delta2, const StripLink* part) {
    const auto fit = [&](const std::vector<Fit>& columns) {
        const auto f = sum_columns(part, columns);
        viscosity = f[1] > 0 ? std::max(0.0, f[0]/f[1]) : 0;
        diffusivity = f[3] > 0 ? std::max(0.0, f[2]/f[3]) : 0;
        diffusion = f[6] > 0 ? (f[4]-viscosity*f[5])/f[6] : 0;
    };
    if (m.ny == 0) {   // a rank without a strip: the fit alone
        cells.clear();
        return fit({});
    }
    Box box{m, part};
    if (part) box.split = part->dir == 'x' ? 0 : 1;
    const int n = box.n;
    cells.resize(n);
    if (!work) work = std::make_shared<Work>();
    auto& raw = work->raw;
    auto& test = work->test;
    auto& grid = work->grid;
    auto& twice = work->twice;
    auto& scratch = work->scratch;
    raw.resize(n);
    test.resize(n);
    grid.resize(n);
    twice.resize(n);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) {
        const State& w = prim[c];
        raw[c] = moments(w[0], {w[1], w[2], w[4]}, w[3]/w[0]);
    }
    box.filter<17>([&](int c) -> const Raw& { return raw[c]; },
                   [&](int c, const Raw& v) { cells[c] = similarity(v, raw[c][0]); }, 1.0/16.0, scratch);
    {
        const Gradients grad(box, raw);
        box.filter<27>([&](int c) { return pack(grad.model(c, cells[c], delta2, G)); },
                       [&](int c, const Packed& v) { grid[c] = v; }, 0.25, scratch);
    }
    box.filter<17>([&](int c) -> const Raw& { return raw[c]; }, [&](int c, const Raw& v) { test[c] = v; }, 0.25, scratch);
    box.filter<17>([&](int c) { return moments(test[c][0], velocity(test[c]), test[c][4]/test[c][0]); },
                   [&](int c, const Raw& v) { twice[c] = similarity(v, test[c][0]); }, 0.25, scratch);
    const Gradients grad(box, test);
    const int plane = box.stride[2];
    std::vector<Fit> columns(plane, Fit{});
    // Plane by plane in z: each column still accumulates its cells in ascending k.
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int j = 0; j < m.ny; ++j)
        for (int k = 0; k < m.nz; ++k)
            for (int xy = j * m.nx; xy < (j + 1) * m.nx; ++xy) {
                const int c = k * plane + xy;
                Fit& f = columns[xy];
                const auto& r = test[c];
                const auto& h = grid[c];
                const auto l = similarity(r, r[0]);
                const auto b = grad.model(c, twice[c], 4*delta2, nullptr);
                // Eq. 22, including both copies of each off-diagonal entry.
                for (int q = 0; q < 6; ++q) {
                    const double M = b.alpha[q]-h[6+q];
                    const double weight = q < 3 ? 1 : 2;
                    f[0] += weight*M*(l.stress[q]-b.a.stress[q]+h[q]);
                    f[1] += weight*M*M;
                }
                const auto u = velocity(r);
                const double v2 = u[0]*u[0]+u[1]*u[1]+u[2]*u[2];
                for (int i = 0; i < 3; ++i) {
                    // Eq. 27 for C/Pr_t and Eqs. 45-47 for C_J.
                    const double T = b.heat[i]-h[15+i];
                    f[2] += T*(l.heat[i]-b.a.heat[i]+h[12+i]);
                    f[3] += T*T;
                    const double P = b.a.triple[i]-h[18+i];
                    f[4] += P*(r[14+i]-r[1+i]*v2-b.work_a[i]+h[21+i]);
                    f[5] += P*(b.work_alpha[i]-h[24+i]);
                    f[6] += P*P;
                }
            }
    fit(columns);
    exchange(m, part, cells, lo, hi);
}

void DynamicLES::add_flux(State& flux, int d, double area, double cp, double scale, const double dev[3],
                          const double vf[3], double dT, const Similarity& l, const Similarity& r) const {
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

void LeafDynamicLES::plan(const CellMesh& m, int b, int e, int rank, int ranks, const Exchange& exchange) {
    const int nx = m.nx, ny = m.ny, nl = m.num_leaves();
    if (m.max_level != 0 || m.dim != 3) throw std::logic_error("LeafDynamicLES: the model filters an unrefined 3-D mesh");
    const int strips = std::min(ranks, ny);   // (with fewer rows than ranks the last ranks hold none)
    const auto first_row = [&](int r) { return static_cast<int>(static_cast<long long>(ny) * std::min(r, strips) / strips); };
    y0_ = first_row(rank);
    h_ = first_row(rank + 1) - y0_;
    leaves.resize(static_cast<size_t>(nl));
    mesh_ = &m;
    version_ = m.version;
    b_ = b;
    e_ = e;
    if (ranks == 1) {
        row_.resize(static_cast<size_t>(nl));
        for (int c = 0; c < nl; ++c) row_[c] = (m.ck[c] * ny + m.cj[c]) * nx + m.ci[c];
        return;
    }
    const size_t R = static_cast<size_t>(ranks);
    std::vector<int> owner(static_cast<size_t>(ny));
    for (int r = 0; r < ranks; ++r)
        for (int j = first_row(r); j < first_row(r + 1); ++j) owner[static_cast<size_t>(j)] = r;
    std::vector<std::vector<double>> ask(R), got(R);
    // lists of numbers to every rank: their lengths first
    const auto send_lists = [&] {
        std::vector<std::vector<double>> n(R, std::vector<double>(1)), k(R, std::vector<double>(1));
        for (size_t r = 0; r < R; ++r) n[r][0] = static_cast<double>(ask[r].size());
        exchange(n, k);
        for (size_t r = 0; r < R; ++r) got[r].assign(static_cast<size_t>(k[r][0]), 0.0);
        exchange(ask, got);
    };
    const auto numbers = [&](std::vector<std::vector<int>>& to) {
        to.resize(R);
        for (size_t r = 0; r < R; ++r) {
            to[r].clear();
            for (const double v : got[r]) to[r].push_back(static_cast<int>(v));
        }
    };
    // the states: an owned leaf goes to the strip that has its row, and to a strip its row lies beside
    send_leaf_.assign(R, {});
    for (int c = b; c < e; ++c) {
        const auto to = [&](int j, int shift) {   // row j + shift of the strip of row j
            const size_t r = static_cast<size_t>(owner[static_cast<size_t>(j)]);
            const int y = j + shift - first_row(static_cast<int>(r)) + 1, h = first_row(static_cast<int>(r) + 1) - first_row(static_cast<int>(r));
            if (shift != 0 && y >= 1 && y <= h) return;   // (a row of that strip itself)
            send_leaf_[r].push_back(c);
            ask[r].push_back(static_cast<double>((m.ck[c] * (h + 2) + y) * nx + m.ci[c]));
        };
        const int j = m.cj[c];
        to(j, 0);
        to((j + 1) % ny, -1);
        to((j + ny - 1) % ny, 1);
    }
    send_lists();
    numbers(recv_slot_);
    // the similarity terms: every leaf of the share asks the strip of its row
    recv_leaf_.assign(R, {});
    for (auto& a : ask) a.clear();
    for (int c = 0; c < nl; ++c) {
        const size_t r = static_cast<size_t>(owner[static_cast<size_t>(m.cj[c])]);
        const int f = first_row(static_cast<int>(r)), h = first_row(static_cast<int>(r) + 1) - f;
        recv_leaf_[r].push_back(c);
        ask[r].push_back(static_cast<double>((m.ck[c] * h + m.cj[c] - f) * nx + m.ci[c]));
    }
    send_lists();
    numbers(send_cell_);
}

void LeafDynamicLES::update(const CellMesh& m, const Field& U, const EOS& eos, int b, int e, int rank, int ranks, const Exchange& exchange,
                            const Gather& gather) {
    if (mesh_ != &m || version_ != m.version || b_ != b || e_ != e || leaves.size() != static_cast<size_t>(m.num_leaves()))
        plan(m, b, e, rank, ranks, exchange);
    const int nx = m.nx, h = h_, nz = m.nz, nl = m.num_leaves();
    Mesh box;
    box.nx = nx;
    box.ny = h;
    box.nz = nz;
    box.dx = m.dx(0);
    box.dy = m.dy(0);
    box.dz = m.dz(0);
    const int n = nx * h * nz, line = (h + 2) * nx;
    rows_.resize(static_cast<size_t>(line) * nz);
    constexpr size_t kTerms = sizeof(Similarity) / sizeof(double);
    out_.resize(static_cast<size_t>(ranks));
    in_.resize(static_cast<size_t>(ranks));
    if (ranks == 1) {
#pragma omp parallel for schedule(static) if (nl >= kOmpMinWork)
        for (int c = 0; c < nl; ++c) rows_[static_cast<size_t>(row_[c] + (2 * m.ck[c] + 1) * nx)] = U[c];
        for (int k = 0; k < nz; ++k) {
            State* const plane = rows_.data() + static_cast<size_t>(k) * line;
            std::copy(plane + h * nx, plane + (h + 1) * nx, plane);
            std::copy(plane + nx, plane + 2 * nx, plane + (h + 1) * nx);
        }
    } else {
        for (size_t r = 0; r < out_.size(); ++r) {
            out_[r].resize(send_leaf_[r].size() * kNVar);
            in_[r].resize(recv_slot_[r].size() * kNVar);
            double* to = out_[r].data();
            for (const int c : send_leaf_[r]) to = std::copy(U[c].begin(), U[c].end(), to);
        }
        exchange(out_, in_);
        for (size_t r = 0; r < in_.size(); ++r) {
            const double* from = in_[r].data();
            for (const int s : recv_slot_[r]) {
                std::copy(from, from + kNVar, rows_[s].begin());
                from += kNVar;
            }
        }
    }
    // primitive states and velocity gradients, the expressions of NavierStokes::viscous_residual_3d
    prim_.resize(static_cast<size_t>(n));
    grad_.resize(static_cast<size_t>(n) * 9);
    double* G[3][3];
    for (int a = 0; a < 3; ++a)
        for (int d = 0; d < 3; ++d) G[a][d] = grad_.data() + static_cast<size_t>(3 * a + d) * n;
    const double size[3] = {box.dx, box.dy, box.dz};
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int kj = 0; kj < h * nz; ++kj) {
        const int k = kj / h, j = kj % h;
        const State* const cur = rows_.data() + static_cast<size_t>(k) * line + (j + 1) * nx;
        const State* const front = rows_.data() + static_cast<size_t>((k + nz - 1) % nz) * line + (j + 1) * nx;
        const State* const back = rows_.data() + static_cast<size_t>((k + 1) % nz) * line + (j + 1) * nx;
        for (int i = 0; i < nx; ++i) {
            const int c = kj * nx + i;
            const State w = eos.cons_to_prim(cur[i]);
            prim_[c] = w;
            const State* const nb[3][2] = {{cur + (i > 0 ? i - 1 : nx - 1), cur + (i + 1 < nx ? i + 1 : 0)}, {cur + i - nx, cur + i + nx}, {front + i, back + i}};
            double grad[3][5];
            for (int d = 0; d < 3; ++d)
                for (int q : {0, 1, 2, 4}) grad[d][q] = ((*nb[d][1])[q] - (*nb[d][0])[q]) / (2.0 * size[d]);
            for (int a = 0; a < 3; ++a)
                for (int d = 0; d < 3; ++d) G[a][d][c] = (grad[d][kMom[a]] - w[kMom[a]] * grad[d][0]) / w[0];
        }
    }
    StripLink link;
    if (ranks > 1) {
        const int strips = std::min(ranks, m.ny);
        const size_t prev = static_cast<size_t>((rank + strips - 1) % strips), next = static_cast<size_t>((rank + 1) % strips);
        link.swap = [&, prev, next](const double* first, const double* last, double* lo, double* hi, size_t count) {
            if (h == 0) return;   // (no strip: nobody sends here)
            // (two ranks: the same neighbour on both sides, `first` ahead of `last` in one message)
            for (size_t r = 0; r < out_.size(); ++r) {
                out_[r].clear();
                in_[r].clear();
            }
            out_[prev].insert(out_[prev].end(), first, first + count);
            out_[next].insert(out_[next].end(), last, last + count);
            in_[prev].resize(out_[prev].size());
            in_[next].resize(out_[next].size());
            exchange(out_, in_);
            std::copy(in_[next].begin(), in_[next].begin() + static_cast<std::ptrdiff_t>(count), hi);
            std::copy(in_[prev].end() - static_cast<std::ptrdiff_t>(count), in_[prev].end(), lo);
        };
        link.columns = [&](const std::vector<double>& mine, std::vector<double>& all, int) { gather(mine, all); };   // (the strips in rank order)
    }
    const double width = std::cbrt(box.cell_volume());
    model.compute(box, prim_.data(), G, width * width, ranks > 1 ? &link : nullptr);
    if (ranks == 1) {
#pragma omp parallel for schedule(static) if (nl >= kOmpMinWork)
        for (int c = 0; c < nl; ++c) leaves[c] = model.cells[row_[c]];
        return;
    }
    for (size_t r = 0; r < out_.size(); ++r) {
        out_[r].resize(send_cell_[r].size() * kTerms);
        in_[r].resize(recv_leaf_[r].size() * kTerms);
        double* to = out_[r].data();
        for (const int c : send_cell_[r]) {
            const double* const v = reinterpret_cast<const double*>(&model.cells[c]);
            to = std::copy(v, v + kTerms, to);
        }
    }
    exchange(out_, in_);
    for (size_t r = 0; r < in_.size(); ++r) {
        const double* from = in_[r].data();
        for (const int c : recv_leaf_[r]) {
            std::copy(from, from + kTerms, reinterpret_cast<double*>(&leaves[c]));
            from += kTerms;
        }
    }
}
}  // namespace fv::detail
