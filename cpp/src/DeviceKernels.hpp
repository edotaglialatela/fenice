// Internal: the kernels that run on the graphics card, in double (one_double) and with the fluxes in single precision (one_single). Read by
// the compiler of the card (DeviceKernels.cu) and by the CPU's (Device.cpp, which runs the same functions in loops), so no standard header
// but the three functions of LaneOps.inl.
#pragma once

#include "fv/GhostStates.hpp"
#include "fv/KernelTypes.hpp"

#ifndef __CUDACC__
#include <cmath>
#endif

namespace fv {

// The kernels of the card, in the order of the names of kDeviceKernels (DeviceCard.cpp).
enum class DeviceKernel { Primitives, Riemann, Muscl, Beside, Ghost, Flux, Gradient, SideFlux, Largest, Update, Count };

// The cells of a uniform mesh on the card: the leaves, then beyond each side that is not periodic three layers of ghost cells, a layer after
// the other.
struct CellTable {
    int dim, cells;
    const int* neighbour;   // of cell c in direction s (2 axis + upper) at [s cells + c]; beyond a side its ghost cell of the first layer
    const int* side_cell;   // the cell ghost cell cells + g mirrors at [g]: that beside the side in the first layer, the next ones in the others
    int beside[6];          // cells beside each side (0: periodic)
    int first_ghost[6];     // the first ghost cell of each side
    bool layered[6];        // the reconstruction reads the ghost layers of this side

    // The side of ghost cell c, and its layer (0: beside the domain).
    int side_of(int c) const {
        int s = 2 * dim - 1;
        while (s > 0 && (beside[s] == 0 || c < first_ghost[s])) --s;
        return s;
    }
    int layer_of(int c, int s) const { return (c - first_ghost[s]) / beside[s]; }
};

// The states on the two sides of a face: those of the cells, or reconstructed.
enum class FaceStates { Cells, Muscl, Weno5 };

namespace detail {

#ifndef __CUDACC__
using std::copysign;
using std::fabs;
using std::sqrt;
#endif

#define FV_FLUX_KERNEL inline

namespace one_double {
using Real = double;
#include "LaneOps.inl"
#include "FluxKernels.inl"
#include "DeviceLoops.inl"
#include "FlowKernels.inl"
}   // namespace one_double

namespace one_single {
using Real = float;
#include "LaneOps.inl"
#include "FluxKernels.inl"
#include "DeviceLoops.inl"
#include "FlowKernels.inl"
}   // namespace one_single

#undef FV_FLUX_KERNEL

}   // namespace detail
}   // namespace fv
