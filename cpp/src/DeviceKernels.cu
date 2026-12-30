// The entry points of the graphics card: one per kernel and precision, named <kernel>_double / <kernel>_single (DeviceCard.cpp looks them up).
// Compiled by apps/compile_kernels.cpp when the solver is built with FV_GPU=ON, without contraction (no fused multiply-add).
#include "DeviceKernels.hpp"

#define FV_ENTRY_DOUBLE(name, Args)                                                                      \
    extern "C" __global__ void name##_double(fv::detail::one_double::Args a, int count) {                 \
        const int i = blockIdx.x * blockDim.x + threadIdx.x;                                              \
        if (i < count) fv::detail::one_double::item(a, i);                                                \
    }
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
FV_ENTRY(walled_flux, WalledFluxArgs)
FV_ENTRY(walled_refined_flux, WalledRefinedFluxArgs)
FV_ENTRY(walled_update, WalledUpdateArgs)
FV_ENTRY(beside_wall, BesideWallArgs)
FV_ENTRY(force, ForceArgs)
FV_ENTRY(ghost_leaf, GhostLeafArgs)
FV_ENTRY(reset, ResetArgs)
FV_ENTRY(wall_face, WallFaceArgs)
FV_ENTRY(wall_balance, WallBalanceArgs)
FV_ENTRY(turbulent_flux, TurbulentFluxArgs)
FV_ENTRY(sst_limit, SstLimitArgs)
FV_ENTRY(sst_wall_law, SstWallLawArgs)
FV_ENTRY(sst_near_wall, SstNearWallArgs)
FV_ENTRY(sst_value, SstValueArgs)
FV_ENTRY(sst_mean, SstMeanArgs)
FV_ENTRY(sst_jump, SstJumpArgs)
FV_ENTRY(sst_band_slope, SstBandSlopeArgs)
FV_ENTRY(sst_band_eddy, SstBandEddyArgs)
FV_ENTRY(sst_cell, SstCellArgs)
FV_ENTRY(sst_flux, SstFluxArgs)
FV_ENTRY(sst_band_flux, SstBandFluxArgs)
FV_ENTRY(sst_register, SstRegisterArgs)
FV_ENTRY(sst_update, SstUpdateArgs)
FV_ENTRY(sst_beside, SstBesideArgs)
FV_ENTRY(sst_band_rate, SstBandRateArgs)
FV_ENTRY(sst_wall_step, SstWallStepArgs)
FV_ENTRY(sst_wall_average, SstWallAverageArgs)
FV_ENTRY(sst_wall_incline, SstWallInclineArgs)
FV_ENTRY(sst_wall_write, SstWallWriteArgs)
FV_ENTRY(sst_extrapolate, SstExtrapolateArgs)
FV_ENTRY(sst_side_omega, SstSideOmegaArgs)
FV_ENTRY(sst_side_slope, SstSideSlopeArgs)
FV_ENTRY(sst_side_flux, SstSideFluxArgs)
FV_ENTRY_DOUBLE(wall_zone, WallZoneArgs)
FV_ENTRY_DOUBLE(wall_fit, WallFitArgs)
FV_ENTRY_DOUBLE(wall_viscous, WallViscousArgs)
FV_ENTRY_DOUBLE(wall_mirror, WallMirrorArgs)
FV_ENTRY_DOUBLE(wall_step, WallStepArgs)
FV_ENTRY_DOUBLE(wall_change, WallChangeArgs)
FV_ENTRY_DOUBLE(wall_average, WallAverageArgs)
FV_ENTRY_DOUBLE(wall_incline, WallInclineArgs)
FV_ENTRY_DOUBLE(wall_give, WallGiveArgs)
FV_ENTRY_DOUBLE(wall_guard, WallGuardArgs)
FV_ENTRY_DOUBLE(wall_write, WallWriteArgs)
