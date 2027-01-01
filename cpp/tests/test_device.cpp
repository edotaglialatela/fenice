// The kernels of the graphics card (DeviceKernels.hpp) against the solver's: on the CPU always, on the card where there is one.
#include "../src/Device.hpp"
#include "../src/CutWall3Data.hpp"
#include "../src/DeviceTables.hpp"
#include "../src/WallArrays.hpp"
#include "fv/Simulation.hpp"
#include "test_amr_common.hpp"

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
    for (const char* key : {"use_les", "use_mpi"}) {
        Params p = defaults;
        p.set("use_viscous", "true");   // (what use_les asks for)
        p.set("nz", "4");
        p.set(key, "true");
        CHECK(device_refusal(SimParams::from(p)) == std::string(key) + " = true");
    }
    // a body at rest is covered, one that moves is not
    Params body = defaults;
    body.set("use_ibm", "true");
    body.set("nz", "4");
    CHECK(device_refusal(SimParams::from(body)).empty());
    body.set("ibm_vx", "0.5");
    CHECK(device_refusal(SimParams::from(body)) == "ibm_vx = 0.5 (a moving body)");
    // the SST model: beside a no-slip side and a road too, and with a body in 3-D
    Params sst = defaults;
    for (const auto& [key, value] : {std::pair<const char*, const char*>{"use_viscous", "true"}, {"mu", "1e-4"}, {"u_in", "1"}, {"rho_in", "1"}, {"nx", "16"}, {"ny", "16"},
                                     {"turbulence_model", "sst"}, {"bc_xmin", "vel_inlet"}, {"bc_xmax", "outlet"}, {"bc_ymin", "wall"}, {"bc_ymax", "wall"}})
        sst.set(key, value);
    CHECK(device_refusal(SimParams::from(sst)).empty());
    sst.set("bc_ymax", "no_slip");
    sst.set("bc_ymin", "moving_wall");
    CHECK(device_refusal(SimParams::from(sst)).empty());
    sst.set("bc_ymax", "wall");
    sst.set("bc_ymin", "wall");
    sst.set("use_ibm", "true");
    CHECK(device_refusal(SimParams::from(sst)) == "turbulence_model = sst with a body in 2-D");
}

// The wall law of the SST model against CutWall3's, over its table, below it and beyond it, where the kernel must say that it has none.
TEST(device_wall_law_equals_the_wall_and_knows_its_range) {
    const EOS eos;
    const int n = 4000;
    const double mu = 1e-4, cp = eos.transport_law().thermal_conductivity(1.0, 1.0), pr = 0.72;
    std::mt19937_64 gen(5);
    std::uniform_real_distribution<double> r(0.0, 1.0);
    Field U;
    std::vector<int> sample, is_cut(static_cast<size_t>(n), 1);
    std::vector<double> wall(3 * static_cast<size_t>(n)), height;
    std::vector<unsigned char> mark(static_cast<size_t>(n), 0);
    std::vector<State> W;
    for (int k = 0; k < n; ++k) {
        const size_t i = static_cast<size_t>(k), m = static_cast<size_t>(n);
        const double speed = k % 50 == 0 ? 0.0 : std::pow(10.0, 14.0 * r(gen) - 12.0);   // (up to a wall far hotter than twice the gas)
        W.push_back({0.5 + r(gen), speed * (r(gen) - 0.5), speed * (r(gen) - 0.5), 0.5 + r(gen), speed * (r(gen) - 0.5)});
        U.push_back(eos.prim_to_cons(W.back()));
        sample.push_back(k % 97 == 0 ? -1 : k);
        height.push_back(0.01 + r(gen));
        for (size_t a = 0; a < 3; ++a) wall[a * m + i] = r(gen) - 0.5;
    }
    for (auto& d : devices()) {
        detail::one_double::SstWallLawArgs a{};
        const auto up = [&](const auto& v) {
            using T = typename std::decay_t<decltype(v)>::value_type;
            T* const p = d->array<T>(v.size());
            d->upload(p, v.data(), v.size() * sizeof(T));
            return p;
        };
        a.t.bands = n;
        a.t.wall_vector = up(wall);
        a.t.sample_height = up(height);
        a.t.sample_mark = up(mark);
        a.sample = up(sample);
        a.U = put(*d, U);
        a.stride = n;
        a.gas = eos.gas_law();
        a.mu = mu;
        a.cp = cp;
        a.prandtl = pr;
        a.ratios = up(CutWall3::wall_ratios());
        double* const law = d->array<double>(5 * static_cast<size_t>(n));
        a.law = law;
        d->run(a, n);
        const std::vector<double> got = get(*d, law, 5 * static_cast<size_t>(n));
        const double tolerance = d->name() == devices().front()->name() ? 0.0 : 1e-13;
        int within = 0, beyond = 0, wrong = 0;
        for (int k = 0; k < n; ++k) {
            const size_t i = static_cast<size_t>(k), m = static_cast<size_t>(n);
            if (sample[i] < 0) {
                wrong += got[i] != 0.0;
                continue;
            }
            const State w = eos.cons_to_prim(U[i]);
            const double b[3] = {wall[i], wall[m + i], wall[2 * m + i]}, area = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]), e[3] = {b[0] / area, b[1] / area, b[2] / area};
            const double un = w[1] * e[0] + w[2] * e[1] + w[4] * e[2], t[3] = {w[1] - un * e[0], w[2] - un * e[1], w[4] - un * e[2]};
            const double u = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]), rise = std::cbrt(pr) * u * u / (2.0 * cp), T = w[3] / w[0];
            const double beta = rise / (T + rise), re = w[0] * T / (T + rise) * u * height[i] / mu;
            if (re > kWallReMax || beta > kWallBetaMax) {
                ++beyond;
                wrong += got[i] != kNoWallLaw;
                continue;
            }
            ++within;
            const CutWall3::WallSample s = CutWall3::channel_sample({w[0], u, 0.0, w[3], 0.0}, height[i], mu, cp, pr);
            wrong += !(std::abs(got[i] - s.tau) <= tolerance * std::abs(s.tau)) || !(std::abs(got[m + i] - s.rho) <= tolerance * s.rho);
        }
        CHECK(wrong == 0);
        CHECK(within > 1000);
        CHECK(beyond > 100);
    }
}

// The tables of a refined mesh, by the places and sizes of the cells alone (in halves of a finest cell), whatever the codes of the engine say.
TEST(device_tables_of_a_refined_mesh_name_the_cells_where_they_lie) {
    for (const int dim : {2, 3})
        for (const bool layers : {false, true})
            for (unsigned seed = 1; seed <= 3; ++seed) {
                // x periodic, a wall below and an open side above in y (3-D: z closed by walls)
                Simulation sim;
                setup_3d(sim, {"periodic", "periodic", "wall", "transmissive", dim == 3 ? "no_slip" : "periodic", dim == 3 ? "wall" : "periodic"},
                         {{"nx", "4"}, {"ny", "5"}, {"nz", dim == 3 ? "3" : "1"}, {"reconstruction", "muscl"}, {"boundary_order", layers ? "2" : "1"}});
                CellMesh m = dim == 3 ? octree_of(sim, 2) : CellMesh(1.5, 1.0, 6, 5, 3, true, false);
                random_adapt(m, seed, dim == 3 ? 2 : 5);
                CellFluxEngine engine(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
                engine.build(m);
                DeviceTables t;
                t.build(m, engine, sim.boundaries, layers, 0);
                const int N = m.num_leaves(), M = m.max_level;
                CHECK(t.slots > 0 && t.means > 0 && t.ghosts > 0);
                const long long E[3] = {2ll * m.nx << M, 2ll * m.ny << M, dim == 3 ? 2ll * m.nz << M : 2};
                struct Cell {
                    long long at[3] = {0, 0, 0}, size = 0;   // its centre and its size
                };
                std::vector<Cell> cell(static_cast<size_t>(t.cells()));
                for (int c = 0; c < N; ++c) {
                    const long long s = 2ll << (M - m.level[c]);
                    cell[c] = {{m.ci[c] * s + s / 2, m.cj[c] * s + s / 2, dim == 3 ? m.ck[c] * s + s / 2 : 1}, s};
                }
                int bad = 0;
                const auto moved = [&](Cell c, int s, long long by) {
                    long long& x = c.at[s / 2];
                    x += s & 1 ? by : -by;
                    if (s / 2 == 0) x = (x + E[0]) % E[0];
                    return c;
                };
                const auto same = [](const Cell& a, const Cell& b) { return a.size == b.size && a.at[0] == b.at[0] && a.at[1] == b.at[1] && a.at[2] == b.at[2]; };
                // a mean cell: the middle of its children, which fill it; finer blocks stand on their own children
                for (int l = M; l >= 0; --l)
                    for (int v = t.level[l].first_mean; v < t.level[l].first_mean + t.level[l].means; ++v) {
                        Cell& c = cell[static_cast<size_t>(t.first_mean() + v)];
                        const Cell& a = cell[static_cast<size_t>(t.child[static_cast<size_t>(v)])];
                        c.size = 2 * a.size;
                        bad += c.size != 2ll << (M - l);
                        for (int d = 0; d < dim; ++d) c.at[d] = a.at[d] + a.size / 2;
                        if (dim == 2) c.at[2] = 1;
                        for (int q = 0; q < m.children(); ++q) {
                            int o[3];
                            child_offset(q, o);
                            Cell want = a;
                            for (int d = 0; d < dim; ++d) want.at[d] += o[d] * a.size;
                            bad += !same(want, cell[static_cast<size_t>(t.child[static_cast<size_t>(q) * static_cast<size_t>(t.means) + static_cast<size_t>(v)])]);
                        }
                    }
                // a jump cell: beside its fine leaf, as large, inside the coarse leaf it stands for
                for (int j = 0; j < t.jumps; ++j) {
                    const int f = t.fine[static_cast<size_t>(j)], side = t.around[static_cast<size_t>(DeviceTables::around_count(dim)) * t.slots + j / t.per_slot];
                    Cell& c = cell[static_cast<size_t>(t.first_jump() + j)];
                    c = moved(cell[static_cast<size_t>(f)], side, cell[static_cast<size_t>(f)].size);
                    const Cell& coarse = cell[static_cast<size_t>(t.stands_for[static_cast<size_t>(j)])];
                    bad += coarse.size != 2 * c.size || t.neighbour[static_cast<size_t>(side) * N + f] != t.first_jump() + j;
                    for (int d = 0; d < dim; ++d) bad += std::abs(coarse.at[d] - c.at[d]) != c.size / 2;
                }
                // a ghost cell: the mirror image of the cell it stands for (a leaf, or what a leaf sees)
                for (int g = 0; g < t.ghosts; ++g) {
                    const int s = t.ghost_kind[static_cast<size_t>(g)] & 7, layer = t.ghost_kind[static_cast<size_t>(g)] >> 3;
                    Cell c = cell[static_cast<size_t>(t.stands_for[static_cast<size_t>(t.first_ghost() - N + g)])];
                    const long long wall = s & 1 ? E[s / 2] : 0;
                    if (layer == 0) bad += std::abs(c.at[s / 2] - wall) != c.size / 2;
                    c.at[s / 2] = 2 * wall - c.at[s / 2];
                    cell[static_cast<size_t>(t.first_ghost() + g)] = c;
                }
                // every leaf sees a cell of its size beside it on every side
                for (int c = 0; c < N; ++c)
                    for (int s = 0; s < t.sides; ++s) {
                        const Cell &me = cell[static_cast<size_t>(c)], &other = cell[static_cast<size_t>(t.neighbour[static_cast<size_t>(s) * N + c])];
                        Cell want = me;
                        want.at[s / 2] += s & 1 ? me.size : -me.size;
                        bad += !same(other, want) && !same(other, moved(me, s, me.size));
                        bad += (t.finer[static_cast<size_t>(c)] >> s & 1) != (t.neighbour[static_cast<size_t>(s) * N + c] >= t.first_mean() && t.neighbour[static_cast<size_t>(s) * N + c] < t.first_ghost());
                    }
                // the slot of a side with finer leaves is the one that stands for this leaf across it
                for (int c = 0; c < N; ++c)
                    for (int s = 0; s < t.sides; ++s)
                        if (t.finer[static_cast<size_t>(c)] >> s & 1) {
                            const int k = t.slot_of[static_cast<size_t>(6 * (t.neighbour[static_cast<size_t>(s) * N + c] - t.first_mean()) + s)];
                            bad += k < 0 || t.stands_for[static_cast<size_t>(k) * t.per_slot] != c || t.around[static_cast<size_t>(DeviceTables::around_count(dim)) * t.slots + k] != (s ^ 1);
                        }
                CHECK(bad == 0);
            }
}

// The kernels of the 3-D wall of `sim`, one after the other from the states its last residual had: fits with their limiter, viscous faces, redistribution.
void check_wall_kernels(Simulation& sim, const std::string& name) {
    namespace one = detail::one_double;
    const auto all_devices = devices();
    CutWall3& wall = flat_wall3(sim);
    const CutWall3::Cut3& C = wall.data();
    const WallArrays arrays(wall);
    const Field before = C.Uz;
    const size_t nz = C.zone.size(), n = C.band.size(), ns = C.srd.size();
    // the redistribution of the change to a state far from smooth, which empties some cells
    Field rough = before;
    std::mt19937_64 gen(3);
    std::uniform_real_distribution<double> r(0.6, 1.4);
    for (State& u : rough) {
        State w = sim.fluid.cons_to_prim(u);
        for (double& x : w) x *= r(gen);
        u = sim.fluid.prim_to_cons(w);
    }
    for (size_t i = 0; i < ns; i += 9)
        for (int e = 0; e < C.srd[i].nm; ++e)
            for (double& x : rough[static_cast<size_t>(C.srd[i].mem[e])]) x *= 0.02;
    wall.states() = rough;
    wall.post_stage(nullptr, nullptr, &before);
    const Field after = wall.states();
    CHECK(wall.num_whole() > 0 && wall.num_whole() < static_cast<int>(ns) / 2);
    std::vector<int> self(nz);
    for (size_t c = 0; c < nz; ++c) self[c] = static_cast<int>(c);
    CHECK(n > 100 && ns > 10);
    for (const auto& d : all_devices) {
        void* block = nullptr;
        size_t bytes = 0;
        const WallTable t = arrays.on(*d, block, bytes);
        one::WallFields f{};
        f.zone = d->array<double>(5 * nz);
        f.W = d->array<double>(5 * n);
        f.slope = d->array<double>(15 * n);
        f.limited = d->array<double>(15 * n);
        f.H = d->array<double>(18 * n);
        f.point = d->array<double>(7 * n);
        f.visc = d->array<double>(5 * static_cast<size_t>(t.faces));
        f.average = d->array<double>(5 * ns);
        f.incline = d->array<double>(15 * ns);
        f.change = d->array<double>(5 * nz);
        f.change_average = d->array<double>(5 * ns);
        f.change_incline = d->array<double>(15 * ns);
        f.given = d->array<double>(5 * nz);
        f.low = d->array<unsigned char>(ns);
        const int* const cells = put(*d, self);
        const auto differ = [](double a, double b) { return std::memcmp(&a, &b, sizeof(double)) != 0; };

        one::WallZoneArgs z{};
        z.leaf = cells;
        z.U = put(*d, before);
        z.zone = f.zone;
        z.stride = z.count = static_cast<long long>(nz);
        z.gas = sim.fluid.gas_law();
        d->run(z, static_cast<int>(nz));
        one::WallFitArgs fit{};
        fit.t = t;
        fit.f = f;
        fit.gas = z.gas;
        fit.bend_from = kCutCurvAlpha;
        fit.road = sim.boundaries.params().u_in;
        d->run(fit, static_cast<int>(n));
        const std::vector<double> W = get(*d, f.W, 5 * n), slope = get(*d, f.slope, 15 * n), limited = get(*d, f.limited, 15 * n);
        int bad_state = 0, bad_slope = 0, bad_limited = 0;
        for (size_t k = 0; k < n; ++k)
            for (size_t q = 0; q < 5; ++q) {
                bad_state += differ(W[q * n + k], C.W[k][q]);
                for (size_t a = 0; a < 3; ++a) {
                    bad_slope += differ(slope[(5 * a + q) * n + k], C.ug[k][a][q]);
                    bad_limited += differ(limited[(5 * a + q) * n + k], C.lg[k][a][q]);
                }
            }
        CHECK(bad_state == 0);
        CHECK(bad_slope == 0);
        CHECK(bad_limited == 0);
        int bad_bend = 0, bad_point = 0, bad_flux = 0, plain = 0;
        if (t.viscous) {
            one::WallViscousArgs v{};
            v.t = t;
            v.f = f;
            v.mu = sim.ns->mu();
            v.k_cond = sim.fluid.transport_law().thermal_conductivity(sim.ns->mu(), sim.ns->prandtl());
            d->run(v, t.pairs);
            one::WallMirrorArgs mirror{};
            mirror.t = t;
            mirror.f = f;
            mirror.mu = v.mu;
            mirror.k_cond = v.k_cond;
            mirror.road = fit.road;
            d->run(mirror, t.faces - t.pairs);
            const std::vector<double> H = get(*d, f.H, 18 * n), point = get(*d, f.point, 7 * n), F = get(*d, f.visc, 5 * static_cast<size_t>(t.faces));
            const WallTable& own = arrays.table;
            for (size_t k = 0; k < n; ++k) {
                for (size_t q = 0; q < 18; ++q) bad_bend += differ(t.quadratic ? H[q * n + k] : 0.0, C.H[k][q]);
                const CutWall3::Cut3::ViscousPoint& p = C.vp[k];
                const double want[7] = {p.T, p.gT[0], p.gT[1], p.gT[2], p.u[0], p.u[1], p.u[2]};
                for (size_t q = 0; q < 7; ++q) bad_point += differ(point[q * n + k], want[q]);
                if (own.is_cut[k]) continue;   // (the wall's own shear is added there)
                ++plain;
                State sum{};
                for (size_t e = 0; e < 6 && own.band_faces[e * n + k] >= 0; ++e) {
                    const int code = own.band_faces[e * n + k];
                    const size_t face = static_cast<size_t>(code >> 1);
                    for (size_t q = 0; q < 5; ++q) {
                        const double x = F[q * static_cast<size_t>(t.faces) + face] * own.face_area[face];
                        sum[q] = code & 1 ? sum[q] - x : sum[q] + x;
                    }
                }
                for (size_t q = 0; q < 5; ++q) bad_flux += differ(sum[q], C.Rvx[k][q]);
            }
            CHECK(plain > 50);
        }
        CHECK(bad_bend == 0);
        CHECK(bad_point == 0);
        CHECK(bad_flux == 0);

        f.moved = put(*d, rough);
        one::WallChangeArgs change{};
        change.t = t;
        change.f = f;
        change.leaf = cells;
        change.seen = z.U;
        change.stride = static_cast<long long>(nz);
        d->run(change, static_cast<int>(nz));
        one::WallInclineArgs in{};
        in.t = t;
        in.margin = kCutPositiveMargin;
        in.p_inf = sim.fluid.p_inf;
        const auto average = [&](const double* from, double* to) {
            one::WallAverageArgs mean{};
            mean.t = t;
            mean.from = in.from = from;
            mean.average = to;
            in.average = to;
            d->run(mean, static_cast<int>(ns));
        };
        average(f.change, f.change_average);
        in.incline = f.change_incline;
        d->run(in, static_cast<int>(ns));
        one::WallGiveArgs give{};
        give.t = t;
        give.f = f;
        give.leaf = cells;
        give.seen = z.U;
        give.stride = change.stride;
        d->run(give, t.writes);
        average(f.moved, f.average);
        one::WallGuardArgs guard{};
        guard.t = t;
        guard.f = f;
        guard.margin = in.margin;
        guard.p_inf = in.p_inf;
        d->run(guard, static_cast<int>(ns));
        in.incline = f.incline;
        in.only = f.low;
        d->run(in, static_cast<int>(ns));
        one::WallWriteArgs w{};
        w.t = t;
        w.f = f;
        w.leaf = cells;
        w.U = put(*d, rough);
        w.stride = static_cast<long long>(nz);
        d->run(w, t.writes);
        const std::vector<double> Q = get(*d, f.average, 5 * ns), g = get(*d, f.incline, 15 * ns), u = get(*d, w.U, 5 * nz), Qc = get(*d, f.change_average, 5 * ns),
                                  gc = get(*d, f.change_incline, 15 * ns), low = get(*d, f.low, ns);
        CHECK(std::count(low.begin(), low.end(), 1.0) == wall.num_whole());
        int bad_mean = 0, bad_incline = 0, bad_write = 0;
        for (size_t i = 0; i < ns; ++i)
            for (size_t q = 0; q < 5; ++q) {
                bad_mean += differ(Qc[q * ns + i], C.of_change.Q[i][q]) + (low[i] > 0.0 && differ(Q[q * ns + i], C.of_states.Q[i][q]));
                for (size_t a = 0; a < 3; ++a)
                    bad_incline += differ(gc[(5 * a + q) * ns + i], C.of_change.g[i][a][q]) + (low[i] > 0.0 && differ(g[(5 * a + q) * ns + i], C.of_states.g[i][a][q]));
            }
        for (size_t c = 0; c < nz; ++c)
            for (size_t q = 0; q < 5; ++q) bad_write += differ(u[q * nz + c], after[c][q]);
        CHECK(bad_mean == 0);
        CHECK(bad_incline == 0);
        CHECK(bad_write == 0);
        std::printf("  %s, on %s: %zu band cells, %zu small (%d exchange the whole states), %d faces, %d on a plane of symmetry; differences %d %d %d | %d %d %d | %d %d %d\n", name.c_str(),
                    d->name().c_str(), n, ns, wall.num_whole(), t.faces, t.faces - t.pairs, bad_state, bad_slope, bad_limited, bad_bend, bad_point, bad_flux, bad_mean, bad_incline, bad_write);
    }
}

TEST(device_wall_kernels_in_three_dimensions_equal_the_wall_bit_for_bit) {
    struct Set {
        const char *shape, *viscous, *zside, *eos;
    };
    for (const Set& set : {Set{"Sphere", "false", "wall", "ideal"}, Set{"Sphere", "true", "no_slip", "ideal"}, Set{"Cylinder", "true", "periodic", "ideal"},
                           Set{"Cylinder", "false", "periodic", "stiffened"}, Set{"Sphere", "true", "periodic", "stiffened"}}) {
        Simulation sim;
        SimParams sp = params_for("IBM Flow over Cylinder", {{"ibm_shape", set.shape}, {"ibm_radius", "0.29"}, {"ibm_cz", "0.505"}, {"nx", "64"}, {"ny", "32"}, {"nz", "16"},
                                                             {"Lz", "1.0"}, {"use_mpi", "false"}, {"use_viscous", set.viscous}, {"reconstruction", "muscl"}});
        sp.mu = 2e-2;
        sp.bc_zmin = sp.bc_zmax = set.zside;
        if (std::string(set.eos) == "stiffened") {
            sp.gamma = 4.4;
            sp.p_inf = 0.5;
        }
        sim.setup(sp, false);
        const Mesh& m = sim.mesh;
        Field U(static_cast<size_t>(m.num_cells())), R;
        for (int k = 0; k < m.nz; ++k)
            for (int j = 0; j < m.ny; ++j)
                for (int i = 0; i < m.nx; ++i) U[static_cast<size_t>(m.cell(i, j, k))] = test_state3(sim.fluid, m.xc(i), m.yc(j), m.zc(k));
        flat_residual(sim, U, R);
        check_wall_kernels(sim, std::string(set.shape) + (sp.use_viscous ? ", no-slip, z " : ", slip, z ") + set.zside + ", " + set.eos);
    }
}
