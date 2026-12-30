// Internal: the kernels that run on the graphics card, in double (one_double) and with the fluxes in single precision (one_single). Read by
// the compiler of the card (DeviceKernels.cu) and by the CPU's (Device.cpp, which runs the same functions in loops), so no standard header
// but the functions named below.
#pragma once

#include "fv/GhostStates.hpp"
#include "fv/KernelTypes.hpp"
#include "WallTables.hpp"

#ifndef __CUDACC__
#include <cmath>
#endif

namespace fv {

// The kernels of the card, in the order of the names of kDeviceKernels (DeviceCard.cpp). From WallZone on they exist in double alone.
enum class DeviceKernel { Primitives, Riemann, Muscl, Beside, Mean, Jump, Ghost, Flux, RefinedFlux, Gradient, SideFlux, Largest, Register, Update, RefinedUpdate, Keep, Extrapolate,
                          WalledFlux, WalledRefinedFlux, WalledUpdate, BesideWall, Force, GhostLeaf, Reset, WallFace, WallBalance,
                          TurbulentFlux, SstLimit, SstWallLaw, SstNearWall, SstValue, SstMean, SstJump, SstBandSlope, SstBandEddy, SstCell,
                          SstFlux, SstBandFlux, SstRegister, SstUpdate, SstBeside, SstBandRate, SstWallStep, SstWallAverage, SstWallIncline, SstWallWrite, SstExtrapolate,
                          SstSideOmega, SstSideSlope, SstSideFlux,
                          WallZone, WallFit, WallViscous, WallMirror, WallStep, WallChange, WallAverage, WallIncline, WallGive, WallGuard, WallWrite, Count };

// The cells on the card (DeviceTables.hpp) and those a pass over the leaves of one level works on: the leaves, then the cells that stand for what
// the leaves see across a jump of the level and beyond the sides of the domain.
struct CellTable {
    int dim, cells;         // cells: the leaves of the mesh
    int jumps, means, ghosts;   // the first jump cell, mean cell and ghost cell
    const int* neighbour;   // of leaf c in direction s (2 axis + upper) at [s cells + c]
    const int* stands_for;  // of cell cells + k at [k]: the coarse leaf of a jump cell, the cell a ghost cell mirrors
    const int* fine;        // the fine leaf of jump cell jumps + j at [j]
    const unsigned char* ghost_kind;   // of ghost cell ghosts + g at [g]: its side + 8 layer (0: beside the domain)
    bool layered[6];        // the reconstruction reads the ghost layers of this side
    // the level
    bool refined;           // some leaf of the mesh has a neighbour of another size
    int first, count;       // its leaves
    int beside[6];          // of them beside each side
    int first_ghost[6];     // the first ghost cell of each side
    int low_jump[3], low_jumps[3];   // per axis the first jump cell across the lower side of its leaves, and how many
};

// The constants of the SST model (SstModel), and its free stream.
struct SstNumbers {
    double mu, k_in, omega_in, beta_star, a1, limit, max_ratio, kappa, wall_share;   // limit: SstModel::kProductionLimit
    double sigma_k[2], sigma_w[2], beta[2], gamma[2];
};

// The states on the two sides of a face: those of the cells, or reconstructed (WENO5-Z where the six cells are there, else WENO3-Z).
enum class FaceStates { Cells, Muscl, Weno5 };

namespace detail {

#ifndef __CUDACC__
using std::cbrt;
using std::copysign;
using std::exp;
using std::fabs;
using std::log;
using std::pow;
using std::sqrt;
using std::tanh;
#endif

#define FV_FLUX_KERNEL inline

namespace one_double {
using Real = double;
#include "LaneOps.inl"
#include "FluxKernels.inl"
#include "DeviceLoops.inl"
#include "FlowKernels.inl"
#include "WallKernels.inl"
#include "SstKernels.inl"
#include "WallFlow.inl"
}   // namespace one_double

namespace one_single {
using Real = float;
#include "LaneOps.inl"
#include "FluxKernels.inl"
#include "DeviceLoops.inl"
#include "FlowKernels.inl"
#include "SstKernels.inl"
#include "WallFlow.inl"
}   // namespace one_single

#undef FV_FLUX_KERNEL

}   // namespace detail
}   // namespace fv
