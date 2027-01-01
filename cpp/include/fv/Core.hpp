// Core data types, Cartesian mesh and equations of state.
//
// Conservative state U = [rho, rho*u, rho*v, rho*E, rho*w], primitive W = [rho, u, v, p, w].
// The z-momentum comes last so that 2-D runs (nz = 1, w = 0) keep the
// [rho, rho*u, rho*v, rho*E] layout in components 0-3.
// Cell indexing is row-major: cell = (k*ny + j)*nx + i (z outer, x inner).
// Face ordering: x-normal faces (k*ny + j)*(nx+1) + i first, then y-normal faces
// (k*(ny+1) + j)*nx + i, then (3-D only) z-normal faces (k*ny + j)*nx + i.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <string>
#include <vector>

#include "fv/KernelTypes.hpp"

namespace fv {

// Number of conservative variables.
constexpr int kNVar = 5;
// One cell state: conservative [rho, rho*u, rho*v, rho*E, rho*w] or primitive [rho, u, v, p, w].
using State = std::array<double, kNVar>;
// A state per cell (row-major, cell = (k*ny + j)*nx + i) or per face.
using Field = std::vector<State>;

// An allocator whose default construction leaves the element uninitialised: a vector of it that is resized does not touch the new
// memory, so the pages nobody reads or writes are never resident. Used for the face-state arrays, whose interior faces the fused
// residual paths do not use (FV_POISON_FACES, a verification build, fills new elements with NaN so that a read of one shows).
template <class T>
struct DefaultInitAllocator : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = DefaultInitAllocator<U>;
    };
    using std::allocator<T>::allocator;
    template <class U>
    void construct(U* p) const noexcept {
        ::new (static_cast<void*>(p)) U;
#ifdef FV_POISON_FACES
        for (size_t k = 0; k < sizeof(U) / sizeof(double); ++k) reinterpret_cast<double*>(p)[k] = std::numeric_limits<double>::quiet_NaN();
#endif
    }
    template <class U, class... Args>
    void construct(U* p, Args&&... args) const {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
};
// The left / right states of every face (UL / UR of the residual): see DefaultInitAllocator.
using FaceField = std::vector<State, DefaultInitAllocator<State>>;
// The size of a work array whose old values nobody needs: a larger one is allocated anew, not copied, so its pages stay untouched.
template <class V>
void resize_work(V& v, size_t n) {
    if (n > v.capacity()) V().swap(v);
    v.resize(n);
}
// The memory of a work array given back: as large as before, its pages untouched.
template <class V>
void renew_work(V& v) {
    const size_t n = v.size();
    V().swap(v);
    v.resize(n);
}

// The ghost ring of a 2-D (ny+2) x (nx+2) padded state, without its interior (which is the cell field itself): padded rows 0
// (bottom) and ny+1 (top), columns 0 .. nx+1 each, and padded columns 0 (left) and nx+1 (right) for the cell rows 0 .. ny-1.
// The viscous sweep reads the interior from the cell field and only the ring from here, so no padded copy is made.
struct PaddedFrame {
    Field bottom, top;   // nx + 2 entries each
    Field left, right;   // ny entries each (entry j is padded row j + 1)
};
// The same for a 3-D (nz+2) x (ny+2) x (nx+2) padded state: its ghost entries, each stored once. The padded planes 0 (front) and nz+1
// (back) are whole, the rows 0 (bottom) and ny+1 (top) are those of the planes 1 .. nz, the columns 0 (left) and nx+1 (right) those of the cell rows.
struct PaddedFrame3 {
    int nx = 0, ny = 0, nz = 0;
    Field front, back;   // (ny + 2) (nx + 2) entries each
    Field bottom, top;   // nz (nx + 2)
    Field left, right;   // nz ny
    void resize(int nx_, int ny_, int nz_) {
        nx = nx_;
        ny = ny_;
        nz = nz_;
        front.resize(static_cast<size_t>(ny + 2) * (nx + 2));
        back.resize(front.size());
        bottom.resize(static_cast<size_t>(nz) * (nx + 2));
        top.resize(bottom.size());
        left.resize(static_cast<size_t>(nz) * ny);
        right.resize(left.size());
    }
    // the ghost entry at padded (ii, jj, kk): one of the indices is 0 or its last value
    State& at(int ii, int jj, int kk) { return const_cast<State&>(static_cast<const PaddedFrame3*>(this)->at(ii, jj, kk)); }
    const State& at(int ii, int jj, int kk) const {
        if (kk == 0 || kk == nz + 1) return (kk == 0 ? front : back)[static_cast<size_t>(jj) * (nx + 2) + ii];
        if (jj == 0 || jj == ny + 1) return (jj == 0 ? bottom : top)[static_cast<size_t>(kk - 1) * (nx + 2) + ii];
        return (ii == 0 ? left : right)[static_cast<size_t>(kk - 1) * ny + jj - 1];
    }
};
// Component of the momentum (conservative) / velocity (primitive) along axis 0, 1, 2.
constexpr int kMom[3] = {1, 2, 4};

// Loops shorter than this run single-threaded (OpenMP fork/join would cost
// more than the work, e.g. on a small adaptive-mesh level).
constexpr int kOmpMinWork = 4096;
// The same for the loops of the engine whose items cost some ten nanoseconds each (the state, the gradients, the sources, a flux or the balance of a leaf
// or a face): a level of an adaptive mesh often has fewer than kOmpMinWork leaves and is advanced many times per step.
constexpr int kOmpMinCellWork = 512;
// The same for the loops whose items cost some hundred nanoseconds each (the fit, the limiter, the wall's Riemann problem and the viscous
// faces of a band cell of the 2-D cut-cell wall, an interpolated cell of the adaptive mesh): their fork/join pays much earlier.
constexpr int kOmpMinHeavyWork = 128;

// Cardinal faces of a (sub)domain; Front / Back are the z-min / z-max sides (3-D only). One byte, so that the AMR face record
// (CellFace) stays 32 bytes.
enum class Face : unsigned char { Left = 0, Right = 1, Bottom = 2, Top = 3, Front = 4, Back = 5 };
// The four in-plane faces, in enum order (2-D domains).
constexpr std::array<Face, 4> kAllFaces = {Face::Left, Face::Right, Face::Bottom, Face::Top};
// All six faces of a 3-D domain.
constexpr std::array<Face, 6> kAllFaces3D = {Face::Left, Face::Right, Face::Bottom, Face::Top, Face::Front, Face::Back};

// Face on the other side of a cell (Left <-> Right, Bottom <-> Top, Front <-> Back).
inline Face opposite(Face f) {
    switch (f) {
    case Face::Left: return Face::Right;
    case Face::Right: return Face::Left;
    case Face::Bottom: return Face::Top;
    case Face::Top: return Face::Bottom;
    case Face::Front: return Face::Back;
    default: return Face::Front;
    }
}
// Axis normal to a face: 0 (x) for Left/Right, 1 (y) for Bottom/Top, 2 (z) for Front/Back.
inline int face_axis(Face f) { return static_cast<int>(f) / 2; }

// ---------------------------------------------------------------------------
// Mesh
// ---------------------------------------------------------------------------

// Uniform Cartesian mesh.  Topology is implicit (structured), so no per-face
// arrays are stored; (x0, y0, z0) is the global origin, non-zero for MPI sub-domains.  nz = 1 is a 2-D mesh: no z-faces, areas and volumes in 2-D.
struct Mesh {
    int nx = 0, ny = 0, nz = 1;            // cells in x, y, z
    double Lx = 0.0, Ly = 0.0, Lz = 1.0;   // physical extent
    double dx = 0.0, dy = 0.0, dz = 1.0;   // cell size (Lx/nx, Ly/ny, Lz/nz)
    double x0 = 0.0, y0 = 0.0, z0 = 0.0;   // global coordinates of the lower corner

    // True for a 3-D mesh (nz > 1).
    bool is3d() const { return nz > 1; }
    // Number of cells, nx*ny*nz.
    int num_cells() const { return nx * ny * nz; }
    // Number of x-normal faces, (nx+1)*ny*nz; they come first in face order.
    int num_xfaces() const { return (nx + 1) * ny * nz; }
    // Number of y-normal faces, nx*(ny+1)*nz.
    int num_yfaces() const { return nx * (ny + 1) * nz; }
    // Number of z-normal faces: nx*ny*(nz+1) in 3-D, none in 2-D.
    int num_zfaces() const { return is3d() ? nx * ny * (nz + 1) : 0; }
    // Total faces.
    int num_faces() const { return num_xfaces() + num_yfaces() + num_zfaces(); }
    // Cell area dx*dy of a 2-D cell.
    double cell_area() const { return dx * dy; }
    // Cell volume: dx*dy*dz in 3-D, dx*dy (per unit depth) in 2-D.
    double cell_volume() const { return is3d() ? dx * dy * dz : dx * dy; }
    // Face area for normal `axis`: dy*dz, dx*dz, dx*dy in 3-D; dy, dx in 2-D.
    double face_area(int axis) const {
        if (!is3d()) return axis == 0 ? dy : dx;
        return axis == 0 ? dy * dz : (axis == 1 ? dx * dz : dx * dy);
    }
    // Normal axis (0, 1, 2) of face f.
    int face_axis(int f) const { return f < num_xfaces() ? 0 : (f < num_xfaces() + num_yfaces() ? 1 : 2); }
    // Global x of the centre of column i.
    double xc(int i) const { return (i + 0.5) * dx + x0; }
    // Global y of the centre of row j.
    double yc(int j) const { return (j + 0.5) * dy + y0; }
    // Global z of the centre of layer k.
    double zc(int k) const { return (k + 0.5) * dz + z0; }

    // Window of columns and rows that the evaluation of an initial condition or a source covers (every layer; default: the whole mesh). A field made for a
    // window holds only its cells, row-major from (win_i0, win_j0); nx, ny, dx and xc / yc are those of the whole mesh, so the
    // values are the bits of the whole-mesh evaluation.
    int win_i0 = 0, win_i1 = -1, win_j0 = 0, win_j1 = -1;   // [i0, i1) x [j0, j1); a negative end means the mesh edge
    int window_i1() const { return win_i1 < 0 ? nx : win_i1; }
    int window_j1() const { return win_j1 < 0 ? ny : win_j1; }
    int window_cells() const { return (window_i1() - win_i0) * (window_j1() - win_j0) * nz; }
    int window_cell(int i, int j, int k = 0) const { return (k * (window_j1() - win_j0) + (j - win_j0)) * (window_i1() - win_i0) + (i - win_i0); }

    // Cell index of (i, j, k).
    int cell(int i, int j, int k = 0) const { return (k * ny + j) * nx + i; }
    // Index of the x-face left of cell (i, j, k) (i = nx: right boundary).
    int xface(int i, int j, int k = 0) const { return (k * ny + j) * (nx + 1) + i; }
    // Index of the y-face below cell (i, j, k) (j = ny: top boundary).
    int yface(int i, int j, int k = 0) const { return num_xfaces() + (k * (ny + 1) + j) * nx + i; }
    // Index of the z-face in front of cell (i, j, k) (k = nz: back boundary); 3-D only.
    int zface(int i, int j, int k) const { return num_xfaces() + num_yfaces() + (k * ny + j) * nx + i; }

    // Global index of the k-th boundary face on side `b`.  k runs over the two
    // transverse directions: kz*ny + j for left/right, kz*nx + i for bottom/top,
    // j*nx + i for front/back (in 2-D: row j, column i).
    int boundary_face(Face b, int k) const {
        switch (b) {
        case Face::Left: return k * (nx + 1);
        case Face::Right: return k * (nx + 1) + nx;
        case Face::Bottom: return num_xfaces() + (k / nx) * (ny + 1) * nx + k % nx;
        case Face::Top: return num_xfaces() + ((k / nx) * (ny + 1) + ny) * nx + k % nx;
        case Face::Front: return num_xfaces() + num_yfaces() + k;
        default: return num_xfaces() + num_yfaces() + nz * ny * nx + k;
        }
    }
    // Interior cell adjacent to the k-th boundary face on side `b`.
    int boundary_cell(Face b, int k) const {
        switch (b) {
        case Face::Left: return k * nx;
        case Face::Right: return k * nx + nx - 1;
        case Face::Bottom: return (k / nx) * ny * nx + k % nx;
        case Face::Top: return ((k / nx) * ny + ny - 1) * nx + k % nx;
        case Face::Front: return k;
        default: return (nz - 1) * ny * nx + k;
        }
    }
    // Number of boundary faces on side b (0 for front/back in 2-D).
    int boundary_count(Face b) const {
        switch (b) {
        case Face::Left:
        case Face::Right: return ny * nz;
        case Face::Bottom:
        case Face::Top: return nx * nz;
        default: return is3d() ? nx * ny : 0;
        }
    }
};

// Uniform nx x ny (2-D) mesh of [x0, x0+Lx] x [y0, y0+Ly].
Mesh generate_cartesian_mesh(double Lx, double Ly, int nx, int ny, double x0 = 0.0, double y0 = 0.0);
// Uniform nx x ny x nz mesh of [x0, x0+Lx] x [y0, y0+Ly] x [z0, z0+Lz] (nz = 1: 2-D).
Mesh generate_cartesian_mesh_3d(double Lx, double Ly, double Lz, int nx, int ny, int nz, double x0 = 0.0,
                                double y0 = 0.0, double z0 = 0.0);

// ---------------------------------------------------------------------------
// Equations of state
// ---------------------------------------------------------------------------

// Equation of state: calorically perfect gas, p = (gamma-1) rho e, or stiffened
// gas, p + p_inf = (gamma-1) rho e (p_inf = 0 recovers the ideal gas).
struct EOS {
    // The family of the equation of state.
    enum class Type { IdealGas, StiffenedGas };
    Type type = Type::IdealGas;
    double gamma = 1.4;   // heat capacity ratio
    double p_inf = 0.0;   // stiffness pressure [Pa] (stiffened gas only)

    // Thermodynamic relations are exposed separately so flow and future species models can use the same laws.
    struct PressureLaw {
        Type type;
        double gamma, p_inf;
        double from_internal_energy_density(double rho_e) const {
            return type == Type::IdealGas ? (gamma - 1.0) * rho_e : (gamma - 1.0) * rho_e - gamma * p_inf;
        }
    };
    // Internal energy density from pressure and density.
    struct InternalEnergyLaw {
        Type type;
        double gamma, p_inf;
        double density_from_pressure(double p) const {
            return type == Type::IdealGas ? p / (gamma - 1.0) : (p + gamma * p_inf) / (gamma - 1.0);
        }
    };
    // Thermal conductivity from viscosity and Prandtl number.
    struct TransportLaw {
        double gamma;
        double thermal_conductivity(double mu, double Pr) const { return mu * gamma / (Pr * (gamma - 1.0)); }
    };

    // The laws above with this EOS's parameters.
    PressureLaw pressure_law() const { return {type, gamma, p_inf}; }
    InternalEnergyLaw internal_energy_law() const { return {type, gamma, p_inf}; }
    TransportLaw transport_law() const { return {gamma}; }

    // The same for the kernels.
    GasLaw gas_law() const { return {type == Type::IdealGas, gamma, p_inf}; }

    // Ideal gas (default: air, gamma = 1.4).
    static EOS ideal(double g = 1.4) { return EOS{Type::IdealGas, g, 0.0}; }
    // Stiffened gas (default: liquid water, gamma = 4.4, p_inf = 6e8 Pa).
    static EOS stiffened(double g = 4.4, double pinf = 6.0e8) { return EOS{Type::StiffenedGas, g, pinf}; }

    // Primitive [rho, u, v, p, w] -> conservative [rho, rho*u, rho*v, rho*E, rho*w].
    State prim_to_cons(const State& W) const {
        const double rho = W[0], u = W[1], v = W[2], p = W[3], w = W[4];
        const double ke = 0.5 * rho * (u * u + v * v + w * w);
        const double e = internal_energy_law().density_from_pressure(p);
        return {rho, rho * u, rho * v, e + ke, rho * w};
    }

    // Conservative -> primitive; density and pressure are floored at kEosEps. One division: the velocities are the momenta
    // times 1 / rho, which `inv_rho` (when given) returns for the caller's own divisions by the density.
    State cons_to_prim(const State& U, double* inv_rho = nullptr) const {
        const double rho = std::max(U[0], kEosEps);
        const double inv = 1.0 / rho;
        if (inv_rho) *inv_rho = inv;
        const double u = U[1] * inv, v = U[2] * inv, w = U[4] * inv;
        const double e_kin = 0.5 * rho * (u * u + v * v + w * w);
        const double p = pressure_law().from_internal_energy_density(U[3] - e_kin);
        return {rho, u, v, std::max(p, kEosEps), w};
    }

    // Isentropic speed of sound: sqrt(gamma p / rho) or sqrt(gamma (p + p_inf) / rho).
    double sound_speed(double p, double rho) const {
        if (type == Type::IdealGas) return std::sqrt(gamma * std::max(p, kEosEps) / std::max(rho, kEosEps));
        return std::sqrt(gamma * (p + p_inf) / std::max(rho, kEosEps));
    }
    // The same from the inverse of a density that is already floored (cons_to_prim's `inv_rho`): no division.
    double sound_speed_inv(double p, double inv_rho) const {
        if (type == Type::IdealGas) return std::sqrt(gamma * std::max(p, kEosEps) * inv_rho);
        return std::sqrt(gamma * (p + p_inf) * inv_rho);
    }
};

// What a scan of conserved states found: the cells with a value that is not finite and, when asked for, the finite cells with
// rho <= 0 or p + p_inf <= 0.
struct StateScan {
    long long nonfinite = 0, inadmissible = 0;
};
// Add to `out` the cells [begin, end) of the conserved states `U`. With `admissibility`, density and pressure are judged on the
// raw state (cons_to_prim floors both); the cells marked in `solid` (may be null) hold no gas and are not judged. A non-finite
// value counts in every cell.
void scan_states(const EOS& eos, const State* U, int begin, int end, bool admissibility, const char* solid, StateScan& out);

// Field-wide conversions (OpenMP-parallel).
void cons_to_prim(const EOS& eos, const Field& U, Field& W);
// Field-wide primitive -> conservative conversion (OpenMP-parallel).
void prim_to_cons(const EOS& eos, const Field& W, Field& U);

// Resident memory of this process in bytes: now, and the largest so far (the high-water mark since the start); 0 where the
// platform does not tell (Windows: working set; Linux: VmRSS / VmHWM; elsewhere getrusage, the peak only).
struct MemoryUsage {
    double current = 0.0, peak = 0.0;
};
// The resident memory of this process now (see MemoryUsage).
MemoryUsage memory_usage();

}   // namespace fv
