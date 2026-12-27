// The kernels of the graphics card (DeviceKernels.hpp) against the solver's: on the CPU always, on the card where there is one.
#include "../src/Device.hpp"
#include "fv/Simulation.hpp"
#include "test_common.hpp"

namespace {

// The CPU in the place of the card, and the card if this build and this machine have one.
std::vector<std::unique_ptr<Device>> devices() {
    std::vector<std::unique_ptr<Device>> out;
    out.push_back(Device::host());
    std::string why;
    if (auto card = Device::card(why)) {
        std::printf("  (also on %s)\n", card->name().c_str());
        out.push_back(std::move(card));
    } else {
        std::printf("  (no graphics card: %s)\n", why.c_str());
    }
    return out;
}

// States in the layout of the kernels, on the device: one array per variable.
double* put(Device& d, const Field& U) {
    std::vector<double> s(5 * U.size());
    for (size_t k = 0; k < U.size(); ++k)
        for (size_t q = 0; q < 5; ++q) s[q * U.size() + k] = U[k][q];
    double* const p = d.array<double>(s.size());
    d.upload(p, s.data(), s.size() * sizeof(double));
    return p;
}
int* put(Device& d, const std::vector<int>& v) {
    int* const p = d.array<int>(v.size());
    d.upload(p, v.data(), v.size() * sizeof(int));
    return p;
}
template <class Real>
std::vector<double> get(Device& d, const Real* p, size_t n) {
    std::vector<Real> v(n);
    d.download(v.data(), p, n * sizeof(Real));
    return std::vector<double>(v.begin(), v.end());
}

// Faces with random states: most jumps small, every tenth strong (the shock blend acts there).
struct Faces {
    int n = 10007;   // (above the size from which the loops are threaded, no multiple of a block)
    Field W, U;      // four cells per face
    std::vector<int> cells, axis;
    explicit Faces(const EOS& eos, double speed = 1.0) {
        std::mt19937_64 gen(7);
        std::uniform_real_distribution<double> r(-1.0, 1.0);
        const double p0 = 1.0 + eos.p_inf;
        for (int k = 0; k < n; ++k) {
            const double jump = k % 10 ? 0.05 : 0.9;
            axis.push_back(k % 3);
            for (int s = 0; s < 4; ++s) {
                cells.push_back(static_cast<int>(W.size()));
                const State w = {1.0 + jump * r(gen), speed * (0.2 + jump * r(gen)), speed * (jump * r(gen) - 0.1), p0 * (1.0 + jump * r(gen)), speed * jump * r(gen)};
                U.push_back(eos.prim_to_cons(w));
                W.push_back(eos.cons_to_prim(U.back()));
            }
        }
    }
};

}   // namespace

TEST(device_kernels_in_double_equal_the_solver_bit_for_bit) {
    namespace one = detail::one_double;
    for (const auto& d : devices())
        for (const EOS& eos : {EOS::ideal(1.4), EOS::stiffened(4.4, 0.5)}) {
            const Faces f(eos);
            const size_t n = static_cast<size_t>(f.n), m = f.U.size();
            one::PrimitivesArgs p{};
            p.U = put(*d, f.U);
            p.W = d->array<double>(5 * m);
            p.stride = static_cast<long long>(m);
            p.gas = eos.gas_law();
            d->run(p, static_cast<int>(m));
            const std::vector<double> W = get(*d, p.W, 5 * m);
            int bad = 0;
            for (size_t c = 0; c < m; ++c)
                for (size_t q = 0; q < 5; ++q) bad += std::memcmp(&W[q * m + c], &f.W[c][q], sizeof(double)) != 0;
            CHECK(bad == 0);

            Field UL(n), UR(n);
            for (size_t k = 0; k < n; ++k) {
                UL[k] = f.U[4 * k + 1];
                UR[k] = f.U[4 * k + 2];
            }
            const double *const l = put(*d, UL), *const r = put(*d, UR);
            const int *const cells = put(*d, f.cells), *const axis = put(*d, f.axis);
            double *const F = d->array<double>(5 * n), *const smax = d->array<double>(n);
            Field want(n);
            std::vector<double> speed(n);
            const auto compare = [&] {
                const std::vector<double> got = get(*d, F, 5 * n), s = get(*d, smax, n);
                int off = 0;
                for (size_t k = 0; k < n; ++k) {
                    for (size_t q = 0; q < 5; ++q) off += std::memcmp(&got[q * n + k], &want[k][q], sizeof(double)) != 0;
                    off += std::memcmp(&s[k], &speed[k], sizeof(double)) != 0;
                }
                return off;
            };
            for (const RiemannType type : {RiemannType::HLLC, RiemannType::LowMachHLLC})
                for (const double blend : {0.0, 0.2}) {
                    const RiemannSolver rs(eos, type, blend);
                    one::RiemannArgs a{};
                    a.UL = l;
                    a.UR = r;
                    a.axis = axis;
                    a.F = F;
                    a.smax = smax;
                    a.stride = f.n;
                    a.gas = eos.gas_law();
                    a.blend = blend;
                    a.lowmach = type == RiemannType::LowMachHLLC;
                    d->run(a, f.n);
                    rs.face_flux_batch(UL.data(), UR.data(), f.axis.data(), f.n, want.data(), speed.data());
                    CHECK(compare() == 0);
                    for (const Limiter lim : {Limiter::Minmod, Limiter::VanLeer, Limiter::MC, Limiter::Koren, Limiter::Superbee}) {
                        one::MusclArgs b{};
                        b.W = p.W;
                        b.cell_stride = p.stride;
                        b.cells = cells;
                        b.axis = axis;
                        b.F = F;
                        b.smax = smax;
                        b.stride = f.n;
                        b.gas = a.gas;
                        b.blend = blend;
                        b.limiter = lim;
                        b.lowmach = a.lowmach;
                        d->run(b, f.n);
                        rs.muscl_face_flux_batch(lim, f.W.data(), f.cells.data(), f.axis.data(), f.n, want.data(), speed.data());
                        CHECK(compare() == 0);
                    }
                }
        }
}

// Fluxes in single precision: within 2e-5 of those in double, in the scale of the flow (its speed and that of sound).
TEST(device_kernels_in_single_stay_close_to_double) {
    const EOS eos = EOS::ideal(1.4);
    for (const auto& d : devices())
        for (const double speed : {0.01, 1.0, 10.0}) {
            const Faces f(eos, speed);
            const size_t n = static_cast<size_t>(f.n), m = f.U.size();
            const double* const U = put(*d, f.U);
            const int *const cells = put(*d, f.cells), *const axis = put(*d, f.axis);
            const auto fluxes = [&](auto prim, auto muscl, auto real) {
                using Real = decltype(real);
                prim.U = U;
                prim.W = d->array<Real>(5 * m);
                prim.stride = static_cast<long long>(m);
                prim.gas = eos.gas_law();
                d->run(prim, static_cast<int>(m));
                muscl.W = prim.W;
                muscl.cell_stride = prim.stride;
                muscl.cells = cells;
                muscl.axis = axis;
                muscl.F = d->template array<Real>(6 * n);
                muscl.smax = muscl.F + 5 * n;
                muscl.stride = f.n;
                muscl.gas = prim.gas;
                muscl.blend = 0.2;
                muscl.limiter = Limiter::VanLeer;
                d->run(muscl, f.n);
                return get(*d, muscl.F, 6 * n);
            };
            const std::vector<double> a = fluxes(detail::one_double::PrimitivesArgs{}, detail::one_double::MusclArgs{}, 0.0);
            const std::vector<double> b = fluxes(detail::one_single::PrimitivesArgs{}, detail::one_single::MusclArgs{}, 0.0f);
            const double c = std::sqrt(1.4), v = speed + c, scale[6] = {v, v * v, v * v, v * v * v, v * v, v};   // mass, momenta, energy, speed
            double worst = 0.0;
            for (size_t q = 0; q < 6; ++q)
                for (size_t k = 0; k < n; ++k) worst = std::max(worst, std::abs(a[q * n + k] - b[q * n + k]) / scale[q]);
            CHECK(worst < 2e-5);   // (false for a value that is not a number)
            for (const double x : b) CHECK(std::isfinite(x));
        }
}

// Cold flows along the faces, 1000 to 3000 times the unit of velocity: the pressure is about 1e-6 of the energy, which single precision holds with 7 digits.
// The momentum flux across the faces is the pressure itself, so the kernel must not take the pressure from the energy there. (A different speed at every
// face: with round numbers the energy can be exact.)
TEST(device_muscl_in_single_keeps_the_pressure_of_a_fast_cold_flow) {
    namespace one = detail::one_single;
    const int n = 300;
    const size_t m = 4 * n;
    for (const auto& d : devices()) {
        std::vector<float> W(5 * m, 0.0f);
        std::vector<int> cells, axis(n, 0);
        for (size_t c = 0; c < m; ++c) {
            W[c] = 1.1f;
            W[2 * m + c] = 1000.0f + 6.73f * static_cast<float>(c / 4);   // v, along an x-face
            W[3 * m + c] = 1.0f + 0.001f * static_cast<float>(c % 4);
            cells.push_back(static_cast<int>(c));
        }
        float* const w = d->array<float>(W.size());
        d->upload(w, W.data(), W.size() * sizeof(float));
        one::MusclArgs a{};
        a.W = w;
        a.cell_stride = static_cast<long long>(m);
        a.cells = put(*d, cells);
        a.axis = put(*d, axis);
        a.F = d->array<float>(5 * n);
        a.stride = n;
        a.gas = EOS::ideal(1.4).gas_law();
        a.limiter = Limiter::VanLeer;
        d->run(a, n);
        const std::vector<double> F = get(*d, a.F, 5 * n);
        for (int k = 0; k < n; ++k) CHECK_NEAR(F[static_cast<size_t>(n + k)], 1.0015, 1e-5);   // (rho u u + p, between the second cell and the third)
    }
}

// The WENO values and the face floor that the card's kernels will use: in double those of the solver, in single close to them, and finite where a variable is
// zero in every cell (the third velocity of a planar flow: what keeps the weights' denominators from zero must not round to zero).
TEST(device_weno_values_equal_the_solver_and_stay_finite_in_single) {
    const EOS eos = EOS::ideal(1.4);
    const MusclReconstruction mr(eos, Limiter::VanLeer, Reconstruction::Weno5, 1e-6);
    const double e = 1e-6;
    std::mt19937_64 gen(3);
    std::uniform_real_distribution<double> r(-1.0, 1.0);
    namespace d = detail::one_double;
    namespace s = detail::one_single;
    for (int k = 0; k < 2000; ++k) {
        const double jump = k % 4 ? 0.01 : 1.0, mean = k % 7 ? 1.0 : 0.0;
        double c[5];
        for (double& x : c) x = k ? mean + jump * r(gen) : 0.0;
        const double v5 = d::weno5z_v(d::set1(c[0]), d::set1(c[1]), d::set1(c[2]), d::set1(c[3]), d::set1(c[4]), d::set1(e)).x;
        const double v3 = d::weno3z_v(d::set1(c[0]), d::set1(c[1]), d::set1(c[2]), d::set1(e)).x;
        CHECK(v5 == mr.weno5_value(c[0], c[1], c[2], c[3], c[4]));
        CHECK(v3 == mr.weno3_value(c[0], c[1], c[2]));
        CHECK_NEAR(static_cast<double>(s::weno5z_v(s::set1(c[0]), s::set1(c[1]), s::set1(c[2]), s::set1(c[3]), s::set1(c[4]), s::set1(e)).x), v5, 1e-4);
        CHECK_NEAR(static_cast<double>(s::weno3z_v(s::set1(c[0]), s::set1(c[1]), s::set1(c[2]), s::set1(e)).x), v3, 1e-4);

        State w = {c[0], c[1], c[2], c[3], c[4]};
        const State own = {1.0, 0.1, 0.2, 1.0, 0.3};
        d::Vec5 wv;
        d::V ov[5];
        for (size_t q = 0; q < 5; ++q) {
            wv.q[q] = d::set1(w[q]);
            ov[q] = d::set1(own[q]);
        }
        d::keep_positive_v(d::VEos(eos.gas_law()), wv, ov);
        keep_positive(w, own, eos.p_inf);
        for (size_t q = 0; q < 5; ++q) CHECK(wv.q[q].x == w[q]);
    }
}

// A new parameter is refused with device = gpu until it is in one of the lists of SimulationDevice.cpp.
TEST(device_refusal_knows_every_parameter) {
    const Params defaults = baseline_defaults();
    CHECK(device_refusal(SimParams::from(defaults)).empty());
    for (const char* key : {"use_ibm", "use_amr", "use_les", "use_mpi"}) {
        Params p = defaults;
        p.set("use_viscous", "true");   // (what use_les asks for)
        p.set("nz", "4");
        p.set(key, "true");
        CHECK(device_refusal(SimParams::from(p)) == std::string(key) + " = true");
    }
}
