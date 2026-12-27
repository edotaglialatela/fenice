// The entry points of the graphics card: one per kernel and precision, named <kernel>_double / <kernel>_single (DeviceCard.cpp looks them up).
// Compiled by apps/compile_kernels.cpp when the solver is built with FV_GPU=ON, without contraction (no fused multiply-add).
#include "DeviceKernels.hpp"

#define FV_ENTRY(name, Args)                                                                             \
    extern "C" __global__ void name##_double(fv::detail::one_double::Args a, int count) {                 \
        const int i = blockIdx.x * blockDim.x + threadIdx.x;                                              \
        if (i < count) fv::detail::one_double::item(a, i);                                                \
    }                                                                                                    \
    extern "C" __global__ void name##_single(fv::detail::one_single::Args a, int count) {                 \
        const int i = blockIdx.x * blockDim.x + threadIdx.x;                                              \
        if (i < count) fv::detail::one_single::item(a, i);                                                \
    }

FV_ENTRY(primitives, PrimitivesArgs)
FV_ENTRY(riemann, RiemannArgs)
FV_ENTRY(muscl, MusclArgs)
FV_ENTRY(beside, BesideArgs)
FV_ENTRY(mean, MeanArgs)
FV_ENTRY(jump, JumpArgs)
FV_ENTRY(ghost, GhostArgs)
FV_ENTRY(flux, FluxArgs)
FV_ENTRY(refined_flux, RefinedFluxArgs)
FV_ENTRY(gradient, GradientArgs)
FV_ENTRY(side_flux, SideFluxArgs)
FV_ENTRY(largest, LargestArgs)
FV_ENTRY(register, RegisterArgs)
FV_ENTRY(update, UpdateArgs)
FV_ENTRY(refined_update, RefinedUpdateArgs)
FV_ENTRY(keep, KeepArgs)
FV_ENTRY(extrapolate, ExtrapolateArgs)
