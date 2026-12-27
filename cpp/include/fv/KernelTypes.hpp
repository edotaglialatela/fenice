// What the kernels need to know of the solver's types, without a standard header: this file is also read by the compiler of the
// graphics card (DeviceKernels.cu).
#pragma once

// Before a short loop of a kernel: the card's compiler has to unroll it, or the arrays it runs over leave the registers for slow memory.
#ifdef __CUDACC__
#define FV_UNROLL _Pragma("unroll")
#else
#define FV_UNROLL
#endif

namespace fv {

// Numerical floor applied to density and pressure.
constexpr double kEosEps = 1e-10;
// The floor of the WENO5-Z face states (keep_positive), as a part of the cell's own density and pressure.
constexpr double kFaceFloor = 1e-2;
// The smallest size of a denominator of the HLLC solver, and what is added to the sound speed in the Mach number of the low-Mach correction.
constexpr double kDenomEps = 1e-14;
constexpr double kMachEps = 1e-12;

// Weights of the viscous stress: tau_xx = mu (4/3 du_n - 2/3 (sum of the other derivatives)).
constexpr double kMuDiag = 4.0 / 3.0;
constexpr double kMuOff = 2.0 / 3.0;

// Approximate Riemann solver variants.
enum class RiemannType { HLLC, LowMachHLLC };

// TVD slope limiters for MUSCL reconstruction.
enum class Limiter { Minmod = 0, VanLeer = 1, MC = 2, Koren = 3, Superbee = 4 };

// The equation of state as the kernels take it (EOS::gas_law): p = (gamma - 1) rho e, or p + p_inf = (gamma - 1) rho e.
struct GasLaw {
    bool ideal;
    double gamma, p_inf;
};

}   // namespace fv
