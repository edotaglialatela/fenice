// The operations of SimdOps.hpp on one number of the type Real, for the kernels that run on the graphics card and for their check on the
// CPU. A piece of text like FluxKernels.inl: the includer's namespace has the type Real and sqrt, fabs and copysign for it.
// The contract is the one of SimdOps.hpp: each operation is one IEEE operation, so with Real = double a kernel gives the CPU's bits.

// A number or, from a comparison, a mask
struct V {
    Real x;
    bool on;
};
inline V number(Real x) { return {x, false}; }
inline V mask(bool on) { return {Real(0), on}; }

// In single precision the kernels keep the small differences of a slow flow apart from the large numbers they ride on: the jumps U* - U of the
// HLLC solver are products of differences (their rounding is multiplied by the sound speed), and pressures count from VEos::shift.
constexpr bool kSmallDifferences = sizeof(Real) != sizeof(double);

inline V set1(double x) { return number(static_cast<Real>(x)); }
inline V add(V a, V b) { return number(a.x + b.x); }
inline V sub(V a, V b) { return number(a.x - b.x); }
inline V mul(V a, V b) { return number(a.x * b.x); }
inline V dv(V a, V b) { return number(a.x / b.x); }
inline V vsqrt(V a) { return number(sqrt(a.x)); }
inline V lt(V a, V b) { return mask(a.x < b.x); }
inline V ge(V a, V b) { return mask(a.x >= b.x); }
inline V le(V a, V b) { return mask(a.x <= b.x); }
// (band, bor, andnot: of masks only)
inline V band(V a, V b) { return mask(a.on && b.on); }
inline V bor(V a, V b) { return mask(a.on || b.on); }
inline V andnot(V a, V b) { return mask(!a.on && b.on); }
inline V blend(V a, V b, V m) { return m.on ? b : a; }
inline V mask_all(bool on) { return mask(on); }
inline V vmax(V a, V b) { return blend(a, b, lt(a, b)); }
inline V vmin(V a, V b) { return blend(a, b, lt(b, a)); }
inline V vabs(V a) { return number(fabs(a.x)); }
inline V vcopysign(V x, V y) { return number(copysign(x.x, y.x)); }
// (1e-300 is zero in single precision)
inline V tiny() { return set1(sizeof(Real) == sizeof(double) ? 1e-300 : 1e-30); }
