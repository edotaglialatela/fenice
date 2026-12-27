// Internal: the kernels that run on the graphics card, in double (one_double) and with the fluxes in single precision (one_single). Read by
// the compiler of the card (DeviceKernels.cu) and by the CPU's (Device.cpp, which runs the same functions in loops), so no standard header
// but the three functions of LaneOps.inl.
#pragma once

#include "fv/KernelTypes.hpp"

#ifndef __CUDACC__
#include <cmath>
#endif

namespace fv {

// The kernels of the card, in the order of the names of kDeviceKernels (DeviceCard.cpp).
enum class DeviceKernel { Primitives, Riemann, Muscl, Count };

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
}   // namespace one_double

namespace one_single {
using Real = float;
#include "LaneOps.inl"
#include "FluxKernels.inl"
#include "DeviceLoops.inl"
}   // namespace one_single

#undef FV_FLUX_KERNEL

}   // namespace detail
}   // namespace fv
