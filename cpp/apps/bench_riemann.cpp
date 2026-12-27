// Cost and bit-level fingerprint of the face-flux solvers: ns per call for each Riemann solver and EOS on a fixed
// set of state pairs (smooth flow with small jumps, plus strong shocks and vacuum-like states), and an order
// dependent hash of the bits of every flux and wave speed.  A change of a kernel that must not change the
// numerics keeps the hashes.
//   bench_riemann [calls]
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/Device.hpp"
#include "fv/Schemes.hpp"

using namespace fv;
using Clock = std::chrono::steady_clock;

namespace {

struct Lcg {
    uint64_t s = 88172645463325252ull;
    double next() {   // uniform in [0, 1)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
    }
};

uint64_t bits(double x) {
    uint64_t b;
    std::memcpy(&b, &x, sizeof b);
    return b;
}

// The fluxes of the pool on a device: the arrays go there once
struct DeviceRun {
    Device* d;
    detail::one_double::RiemannArgs a{};
    int n;
    std::vector<double> back;
    DeviceRun(Device* device, const EOS& eos, RiemannType type, const std::vector<State>& UL, const std::vector<State>& UR, const std::vector<int>& axis)
        : d(device), n(static_cast<int>(UL.size())) {
        if (!d) return;
        const auto put = [&](const std::vector<State>& U) {
            std::vector<double> s(5 * U.size());
            for (size_t k = 0; k < U.size(); ++k)
                for (size_t q = 0; q < 5; ++q) s[q * U.size() + k] = U[k][q];
            double* const p = d->array<double>(s.size());
            d->upload(p, s.data(), s.size() * sizeof(double));
            return p;
        };
        a.UL = put(UL);
        a.UR = put(UR);
        int* const x = d->array<int>(axis.size());
        d->upload(x, axis.data(), axis.size() * sizeof(int));
        a.axis = x;
        a.F = d->array<double>(6 * UL.size());
        a.smax = a.F + 5 * UL.size();
        a.stride = n;
        a.gas = eos.gas_law();
        a.lowmach = type == RiemannType::LowMachHLLC;
        back.resize(6 * UL.size());
    }
    void fluxes(std::vector<State>& F, std::vector<double>& smax) {
        const size_t m = static_cast<size_t>(n);
        d->run(a, n);
        d->download(back.data(), a.F, back.size() * sizeof(double));
        for (size_t k = 0; k < m; ++k) {
            for (size_t q = 0; q < 5; ++q) F[k][q] = back[q * m + k];
            smax[k] = back[5 * m + k];
        }
    }
};

}   // namespace

int main(int argc, char** argv) {
    const int calls = argc > 1 ? std::atoi(argv[1]) : 4000000;
    const int pool = 1 << 16;
    for (int eos_kind = 0; eos_kind < 2; ++eos_kind) {
        const EOS eos = eos_kind == 0 ? EOS::ideal(1.4) : EOS::stiffened(4.4, 6.0e8);
        Lcg rng;
        std::vector<State> UL(pool), UR(pool);
        std::vector<int> axis(pool);
        for (int k = 0; k < pool; ++k) {
            const bool strong = rng.next() < 0.1;
            const double p0 = eos_kind == 0 ? 1.0 : 1.0e8;
            State a = {1.0 + 0.2 * rng.next(), 2.0 * rng.next() - 1.0, 2.0 * rng.next() - 1.0, p0 * (1.0 + 0.2 * rng.next()), 2.0 * rng.next() - 1.0};
            State b = a;
            const double jump = strong ? 4.0 : 0.02;
            b[0] *= 1.0 + jump * rng.next();
            b[1] += jump * (rng.next() - 0.5);
            b[2] += jump * (rng.next() - 0.5);
            b[3] *= 1.0 + jump * rng.next();
            b[4] += 0.1 * jump * (rng.next() - 0.5);
            UL[k] = eos.prim_to_cons(a);
            UR[k] = eos.prim_to_cons(b);
            axis[k] = static_cast<int>(rng.next() * 3.0) % 3;
        }
        // Edge cases overwrite the first entries: densities and pressures below the floor, a negative internal energy,
        // identical and mirrored states (S_M exactly 0 or nearly), the sound speed equal to the normal velocity to the last
        // bits (a wave speed that is 0 or one ulp off), signed zeros, a stationary contact, and the same with one ulp noise.
        {
            int k = 0;
            const double p0 = eos_kind == 0 ? 1.0 : 1.0e8;
            const auto put = [&](State l, State r, int ax) {
                UL[k] = l;
                UR[k] = r;
                axis[k] = ax;
                ++k;
            };
            for (int ax = 0; ax < 3; ++ax) {
                const State a = eos.prim_to_cons({1.0, 0.3, -0.2, p0, 0.1});
                put(a, a, ax);                                                               // identical states
                put(eos.prim_to_cons({1.0, 0.3, -0.2, p0, 0.1}), eos.prim_to_cons({1.0, -0.3, -0.2, p0, 0.1}), ax);   // mirrored normal velocity
                put(eos.prim_to_cons({1.0, 0.0, 0.0, p0, 0.0}), eos.prim_to_cons({0.125, -0.0, 0.0, 0.1 * p0, -0.0}), ax);
                put(eos.prim_to_cons({1.0, 0.0, 0.0, p0, 0.0}), eos.prim_to_cons({1.0, 0.0, 0.0, 2.0 * p0, 0.0}), ax);   // stationary pressure jump
                put({1e-20, 0.0, 0.0, 1e-20, 0.0}, {1.0, 0.0, 0.0, p0, 0.0}, ax);          // density below the floor
                put({1.0, 5.0, 0.0, 0.1, 0.0}, {1.0, 5.0, 0.0, 0.1, 0.0}, ax);              // pressure floored (negative internal energy)
                put({-1.0, 1.0, 0.0, 1.0, 0.0}, {1.0, 0.0, 0.0, p0, 0.0}, ax);              // negative density
                for (int ulp = -2; ulp <= 2; ++ulp) {                                         // normal velocity = sound speed, to the ulp
                    const double c = std::sqrt(eos.gamma * (p0 + (eos_kind == 0 ? 0.0 : eos.p_inf)) / 1.0);
                    double u = c;
                    for (int q = 0; q < std::abs(ulp); ++q) u = std::nextafter(u, ulp < 0 ? 0.0 : 1e300);
                    State W = {1.0, 0.0, 0.0, p0, 0.0};
                    W[ax == 0 ? 1 : (ax == 1 ? 2 : 4)] = u;
                    State Wr = W;
                    Wr[3] *= 1.0 + 1e-3;
                    put(eos.prim_to_cons(W), eos.prim_to_cons(Wr), ax);
                    put(eos.prim_to_cons(Wr), eos.prim_to_cons(W), ax);
                }
            }
        }
        for (const RiemannType type : {RiemannType::HLLC, RiemannType::LowMachHLLC}) {
            const RiemannSolver rs(eos, type);
            uint64_t h = 1469598103934665603ull;
            double sink = 0.0;
            const bool batch = std::getenv("BENCH_BATCH") != nullptr;
            const char* const where = std::getenv("BENCH_DEVICE");   // "card": the graphics card, "host": its kernels on the CPU
            std::unique_ptr<Device> device;
            if (where) {
                std::string why;
                device = std::strcmp(where, "card") == 0 ? Device::card(why) : Device::host();
                if (!device) {
                    std::fprintf(stderr, "%s\n", why.c_str());
                    return 1;
                }
            }
            DeviceRun run(device.get(), eos, type, UL, UR, axis);
            std::vector<State> F(pool);
            std::vector<double> SM(pool);
            const auto t0 = Clock::now();
            for (int n = 0; n < calls; n += pool) {
                if (device) {
                    run.fluxes(F, SM);
                } else if (batch) {
                    rs.face_flux_batch(UL.data(), UR.data(), axis.data(), pool, F.data(), SM.data());
                } else {
                    for (int k = 0; k < pool; ++k) F[k] = rs.face_flux(UL[k], UR[k], axis[k], SM[k]);
                }
                for (int k = 0; k < pool; ++k) {
                    for (int q = 0; q < kNVar; ++q) h = (h ^ bits(F[k][q])) * 1099511628211ull;
                    h = (h ^ bits(SM[k])) * 1099511628211ull;
                    sink += SM[k];
                }
            }
            const double s = std::chrono::duration<double>(Clock::now() - t0).count();
            std::printf("%s %-22s %7.1f ns/call  hash %016llx  (%g)\n", eos_kind == 0 ? "ideal    " : "stiffened",
                        type == RiemannType::HLLC ? "HLLC" : "Low-Mach",
                        1e9 * s / calls, static_cast<unsigned long long>(h), sink);
        }
    }
    return 0;
}
