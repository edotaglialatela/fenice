#include "fv/SolutionMapping.hpp"

#include <algorithm>
#include <stdexcept>

namespace fv {

std::vector<double> linspace(double a, double b, int n) {
    std::vector<double> v(std::max(n, 0));
    if (n == 1) {
        v[0] = a;
        return v;
    }
    const double step = (b - a) / (n - 1);
    for (int k = 0; k < n; ++k) v[k] = k * step + a;
    if (n > 1) v[n - 1] = b;
    return v;
}

namespace {
// scipy _find_indices: interval index (searchsorted left - 1, clamped) and
// normalised distance (unclamped -> linear extrapolation).
inline void find_index(const std::vector<double>& g, double x, int& i, double& t) {
    const int n = static_cast<int>(g.size());
    if (n < 2) {
        i = 0;
        t = 0.0;
        return;
    }
    i = static_cast<int>(std::lower_bound(g.begin(), g.end(), x) - g.begin()) - 1;
    if (i < 0) i = 0;
    if (i > n - 2) i = n - 2;
    t = (x - g[i]) / (g[i + 1] - g[i]);
}
}   // namespace

State GridInterp2D::operator()(double x, double y) const {
    const int nx = static_cast<int>(xs_.size());
    const int ny = static_cast<int>(ys_.size());
    int i, j;
    double tx, ty;
    find_index(xs_, x, i, tx);
    find_index(ys_, y, j, ty);
    const int i1 = (nx > 1) ? i + 1 : i;
    const int j1 = (ny > 1) ? j + 1 : j;
    const auto value = [&](int ic, int jc) -> const State& { return v_[leaves_ ? (*leaves_)(ic, jc) : static_cast<size_t>(jc) * nx + ic]; };
    const State &a = value(i, j), &b = value(i1, j), &c = value(i, j1), &d = value(i1, j1);
    State out;
    for (int q = 0; q < kNVar; ++q)
        out[q] = a[q] * (1 - ty) * (1 - tx) + b[q] * (1 - ty) * tx + c[q] * ty * (1 - tx) + d[q] * ty * tx;
    return out;
}

LeafIndex2D::LeafIndex2D(const std::vector<int>& level, const std::vector<int>& ci, const std::vector<int>& cj, int nx_base, int ny_base)
    : nx_(nx_base), ny_(ny_base) {
    if (ci.size() != level.size() || cj.size() != level.size()) throw std::runtime_error("hot start: the leaf arrays of the checkpoint have different lengths");
    for (const int l : level) {
        if (l < 0) throw std::runtime_error("hot start: a leaf of the checkpoint has a negative level");
        top_ = std::max(top_, l);
    }
    if (top_ > 20) throw std::runtime_error("hot start: the checkpoint has more than 20 refinement levels");
    at_.resize(static_cast<size_t>(top_) + 1);
    long long covered = 0;
    for (size_t c = 0; c < level.size(); ++c) {
        const int l = level[c];
        if (ci[c] < 0 || cj[c] < 0 || ci[c] >= nx_ << l || cj[c] >= ny_ << l) throw std::runtime_error("hot start: a leaf lies outside the base mesh of the checkpoint");
        at_[static_cast<size_t>(l)].push_back({static_cast<long long>(cj[c]) * (nx_ << l) + ci[c], c});
        covered += 1LL << 2 * (top_ - l);
    }
    for (auto& leaves : at_) std::sort(leaves.begin(), leaves.end());
    // no leaf twice and none inside another: then their areas add up to that of the mesh only if they cover it
    bool once = covered == static_cast<long long>(nx()) * ny();
    for (const auto& leaves : at_)
        for (size_t k = 1; k < leaves.size(); ++k) once = once && leaves[k].first != leaves[k - 1].first;
    for (size_t c = 0; c < level.size() && once; ++c)
        for (int up = 1; up <= level[c] && once; ++up) once = find(level[c] - up, ci[c] >> up, cj[c] >> up) == kNone;
    if (!once) throw std::runtime_error("hot start: the leaves of the checkpoint do not cover the domain once");
}

size_t LeafIndex2D::find(int level, int i, int j) const {
    const auto& leaves = at_[static_cast<size_t>(level)];
    const long long key = static_cast<long long>(j) * (nx_ << level) + i;
    const auto it = std::lower_bound(leaves.begin(), leaves.end(), key, [](const std::pair<long long, size_t>& a, long long k) { return a.first < k; });
    return it != leaves.end() && it->first == key ? it->second : kNone;
}

size_t LeafIndex2D::operator()(int i, int j) const {
    for (int up = 0; up <= top_; ++up)
        if (const size_t c = find(top_ - up, i >> up, j >> up); c != kNone) return c;
    throw std::out_of_range("LeafIndex2D: a cell outside the mesh");
}

State GridInterp3D::operator()(double x, double y, double z) const {
    // the expressions of map_solution_3d
    auto locate = [](const std::vector<double>& g, double v, int& i, double& t) {
        const int n = static_cast<int>(g.size());
        if (n < 2) {
            i = 0;
            t = 0.0;
            return;
        }
        i = static_cast<int>(std::lower_bound(g.begin(), g.end(), v) - g.begin()) - 1;
        i = std::min(std::max(i, 0), n - 2);
        t = (v - g[i]) / (g[i + 1] - g[i]);
    };
    const int nx_c = static_cast<int>(xs_.size()), ny_c = static_cast<int>(ys_.size()), nz_c = static_cast<int>(zs_.size());
    int ix, iy, iz;
    double tx, ty, tz;
    locate(xs_, x, ix, tx);
    locate(ys_, y, iy, ty);
    locate(zs_, z, iz, tz);
    const int ix1 = nx_c > 1 ? ix + 1 : ix, iy1 = ny_c > 1 ? iy + 1 : iy, iz1 = nz_c > 1 ? iz + 1 : iz;
    State out{};
    for (int c = 0; c < 8; ++c) {
        const int a = (c & 4) ? iz1 : iz, b = (c & 2) ? iy1 : iy, d = (c & 1) ? ix1 : ix;
        const double w = ((c & 4) ? tz : 1 - tz) * ((c & 2) ? ty : 1 - ty) * ((c & 1) ? tx : 1 - tx);
        const State& v = v_[(static_cast<size_t>(a) * ny_c + b) * nx_c + d];
        for (int q = 0; q < kNVar; ++q) out[q] += v[q] * w;
    }
    return out;
}

Field leaves_to_uniform_3d(const Field& U, const std::vector<int>& level, const std::vector<int>& ci, const std::vector<int>& cj,
                           const std::vector<int>& ck, int nx_base, int ny_base, int nz_base, int& nx_out, int& ny_out, int& nz_out) {
    if (U.size() != level.size() || ci.size() != level.size() || cj.size() != level.size() || ck.size() != level.size())
        throw std::runtime_error("leaves_to_uniform_3d: the leaf arrays have different lengths");
    int top = 0;
    for (int l : level) top = std::max(top, l);
    if (top > 20) throw std::runtime_error("leaves_to_uniform_3d: more than 20 refinement levels");
    nx_out = nx_base << top;
    ny_out = ny_base << top;
    nz_out = nz_base << top;
    const size_t n = static_cast<size_t>(nx_out) * static_cast<size_t>(ny_out) * static_cast<size_t>(nz_out);
    Field out(n, State{});
    std::vector<char> seen(n, 0);
    for (size_t c = 0; c < level.size(); ++c) {
        if (level[c] < 0) throw std::runtime_error("leaves_to_uniform_3d: a negative level");
        const int w = 1 << (top - level[c]);
        const int i0 = ci[c] * w, j0 = cj[c] * w, k0 = ck[c] * w;
        if (ci[c] < 0 || cj[c] < 0 || ck[c] < 0 || i0 + w > nx_out || j0 + w > ny_out || k0 + w > nz_out)
            throw std::runtime_error("leaves_to_uniform_3d: a leaf lies outside the base mesh of the checkpoint");
        for (int k = k0; k < k0 + w; ++k)
            for (int j = j0; j < j0 + w; ++j)
                for (int i = i0; i < i0 + w; ++i) {
                    const size_t q = (static_cast<size_t>(k) * ny_out + j) * nx_out + i;
                    out[q] = U[c];
                    seen[q] = 1;
                }
    }
    for (char s : seen)
        if (!s) throw std::runtime_error("leaves_to_uniform_3d: the leaves of the checkpoint do not cover the domain");
    return out;
}

Field map_solution(const Field& U_coarse, int nx_c, int ny_c, int nx_f, int ny_f, double Lx, double Ly, const LeafIndex2D* leaves) {
    const double dx_c = Lx / nx_c, dy_c = Ly / ny_c;
    const double dx_f = Lx / nx_f, dy_f = Ly / ny_f;
    GridInterp2D interp(linspace(dx_c / 2.0, Lx - dx_c / 2.0, nx_c), linspace(dy_c / 2.0, Ly - dy_c / 2.0, ny_c),
                        U_coarse, leaves);
    const auto x_f = linspace(dx_f / 2.0, Lx - dx_f / 2.0, nx_f);
    const auto y_f = linspace(dy_f / 2.0, Ly - dy_f / 2.0, ny_f);
    Field U_fine(static_cast<size_t>(nx_f) * ny_f);
#pragma omp parallel for schedule(static) if (nx_f * ny_f >= kOmpMinWork)
    for (int j = 0; j < ny_f; ++j)
        for (int i = 0; i < nx_f; ++i) U_fine[j * nx_f + i] = interp(x_f[i], y_f[j]);
    return U_fine;
}

Field map_solution_3d(const Field& U_c, int nx_c, int ny_c, int nz_c, int nx_f, int ny_f, int nz_f, double Lx,
                      double Ly, double Lz) {
    auto centres = [](double L, int n) {
        const double h = L / n;
        return linspace(h / 2.0, L - h / 2.0, n);
    };
    const auto xc = centres(Lx, nx_c), yc = centres(Ly, ny_c), zc = centres(Lz, nz_c);
    const auto xf = centres(Lx, nx_f), yf = centres(Ly, ny_f), zf = centres(Lz, nz_f);
    // Interval index and weight per axis (scipy RegularGridInterpolator: clamped index, extrapolating weight)
    auto locate = [](const std::vector<double>& g, double x, int& i, double& t) {
        const int n = static_cast<int>(g.size());
        if (n < 2) {
            i = 0;
            t = 0.0;
            return;
        }
        i = static_cast<int>(std::lower_bound(g.begin(), g.end(), x) - g.begin()) - 1;
        i = std::min(std::max(i, 0), n - 2);
        t = (x - g[i]) / (g[i + 1] - g[i]);
    };
    Field U_f(static_cast<size_t>(nx_f) * ny_f * nz_f);
#pragma omp parallel for schedule(static) if (nx_f * ny_f * nz_f >= kOmpMinWork)
    for (int k = 0; k < nz_f; ++k)
        for (int j = 0; j < ny_f; ++j)
            for (int i = 0; i < nx_f; ++i) {
                int ix, iy, iz;
                double tx, ty, tz;
                locate(xc, xf[i], ix, tx);
                locate(yc, yf[j], iy, ty);
                locate(zc, zf[k], iz, tz);
                const int ix1 = nx_c > 1 ? ix + 1 : ix, iy1 = ny_c > 1 ? iy + 1 : iy, iz1 = nz_c > 1 ? iz + 1 : iz;
                State out{};
                for (int c = 0; c < 8; ++c) {
                    const int a = (c & 4) ? iz1 : iz, b = (c & 2) ? iy1 : iy, d = (c & 1) ? ix1 : ix;
                    const double w = ((c & 4) ? tz : 1 - tz) * ((c & 2) ? ty : 1 - ty) * ((c & 1) ? tx : 1 - tx);
                    const State& v = U_c[(static_cast<size_t>(a) * ny_c + b) * nx_c + d];
                    for (int q = 0; q < kNVar; ++q) out[q] += v[q] * w;
                }
                U_f[(static_cast<size_t>(k) * ny_f + j) * nx_f + i] = out;
            }
    return U_f;
}

}   // namespace fv
