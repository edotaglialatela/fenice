// Mesh-to-mesh interpolation (scipy RegularGridInterpolator semantics) and
// conservative restriction.
#pragma once

#include "fv/Core.hpp"

namespace fv {

// numpy.linspace(a, b, n) (last point set exactly to b).
std::vector<double> linspace(double a, double b, int n);

// The leaves (level, integer coordinates on its level's grid of nx_base * 2^level by ny_base * 2^level cells) of a 2-D adaptive run, asked
// for by the cells of the uniform mesh of their finest level, nx() x ny(): that mesh is never made. Throws if the leaves do not cover the base
// mesh once.
class LeafIndex2D {
public:
    LeafIndex2D(const std::vector<int>& level, const std::vector<int>& ci, const std::vector<int>& cj, int nx_base, int ny_base);
    int nx() const { return nx_ << top_; }
    int ny() const { return ny_ << top_; }
    // The leaf that holds the cell (i, j).
    size_t operator()(int i, int j) const;

private:
    size_t find(int level, int i, int j) const;   // the leaf (i, j) of that level, or kNone
    static constexpr size_t kNone = static_cast<size_t>(-1);
    int nx_, ny_, top_ = 0;
    std::vector<std::vector<std::pair<long long, size_t>>> at_;   // per level its leaves by position, ascending
};

// Bilinear interpolation on a rectilinear grid of cell values, with linear
// extrapolation outside the grid (RegularGridInterpolator, method='linear',
// bounds_error=False, fill_value=None).  values[j*xs.size() + i] sits at (xs[i], ys[j]).
class GridInterp2D {
public:
    // Grid coordinates and the values on it (kept by reference: must outlive the interpolator). With `leaves` (kept too) the values are
    // those of the leaves, and the grid is the uniform mesh of their finest level.
    GridInterp2D(std::vector<double> xs, std::vector<double> ys, const Field& values, const LeafIndex2D* leaves = nullptr)
        : xs_(std::move(xs)), ys_(std::move(ys)), v_(values), leaves_(leaves) {}
    // Interpolated state at (x, y).
    State operator()(double x, double y) const;

private:
    std::vector<double> xs_, ys_;
    const Field& v_;
    const LeafIndex2D* leaves_;
};

// Trilinear interpolation of cell values on a rectilinear grid (the arithmetic of map_solution_3d: clamped interval, extrapolating
// weight), values[(k * ny + j) * nx + i] at (xs[i], ys[j], zs[k]): the 3-D hot start of an adaptive mesh samples it at the leaf centres.
class GridInterp3D {
public:
    GridInterp3D(std::vector<double> xs, std::vector<double> ys, std::vector<double> zs, const Field& values)
        : xs_(std::move(xs)), ys_(std::move(ys)), zs_(std::move(zs)), v_(values) {}
    // Interpolated state at (x, y, z).
    State operator()(double x, double y, double z) const;

private:
    std::vector<double> xs_, ys_, zs_;
    const Field& v_;
};

// The state of a 3-D adaptive run on the uniform mesh of its finest level: every leaf (level, integer coordinates on its level's grid) fills the
// block of finest cells it covers with its value, (k * ny_out + j) * nx_out + i. nx_out, ny_out, nz_out return the size of that mesh.
Field leaves_to_uniform_3d(const Field& U, const std::vector<int>& level, const std::vector<int>& ci, const std::vector<int>& cj,
                           const std::vector<int>& ck, int nx_base, int ny_base, int nz_base, int& nx_out, int& ny_out, int& nz_out);

// Bilinear coarse -> fine mapping over the same [0,Lx]x[0,Ly] domain. With `leaves` U_coarse holds the leaves of an adaptive run and
// nx_c x ny_c is the uniform mesh of their finest level.
Field map_solution(const Field& U_coarse, int nx_c, int ny_c, int nx_f, int ny_f, double Lx, double Ly, const LeafIndex2D* leaves = nullptr);

// Trilinear coarse -> fine mapping over the same [0,Lx]x[0,Ly]x[0,Lz] box (3-D hot start).
Field map_solution_3d(const Field& U_coarse, int nx_c, int ny_c, int nz_c, int nx_f, int ny_f, int nz_f, double Lx,
                      double Ly, double Lz);

}   // namespace fv
