// Periodic flows: translation invariance, Taylor-Green decay, isentropic vortex, 3-D, sources
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_common.hpp"

// ---------------------------------------------------------------------------
// Periodic flows: translation invariance, Taylor-Green decay, isentropic vortex
// ---------------------------------------------------------------------------

namespace {
constexpr double kPi = 3.14159265358979323846;

// Advance `U0` with the run's scheme until `t_end` (or `max_steps`); case BCs applied.
Field run_to(const SimParams& sp, Field U0, double t_end, int max_steps = 1 << 30) {
    Simulation sim;
    sim.setup(sp, false);
    sim.U = std::move(U0);
    const ResidualFn res = [&](const Field& U, Field& R) { return sim.residual(U, R); };
    const double md = std::min(sim.mesh.dx, sim.mesh.dy);
    double t = 0.0;
    for (int k = 0; k < max_steps && t < t_end; ++k) t += sim.scheme->step(sim.U, res, md, t, t_end).dt;
    return sim.U;
}

Field roll(const Field& U, int nx, int ny, int sx, int sy) {
    Field out(U.size());
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) out[((j + sy) % ny) * nx + (i + sx) % nx] = U[j * nx + i];
    return out;
}

double kinetic_energy(const Field& U) {
    double ke = 0.0;
    for (const State& c : U) ke += 0.5 * (c[1] * c[1] + c[2] * c[2] + c[4] * c[4]) / c[0];
    return ke;
}

// Relative L2 error of the velocity against the exact Taylor-Green field at time t.
double tgv_velocity_error(const Field& U, const Mesh& m, const EOS& eos, double t, double mu) {
    double num = 0.0, den = 0.0;
    for (int j = 0; j < m.ny; ++j)
        for (int i = 0; i < m.nx; ++i) {
            const State W = eos.cons_to_prim(U[j * m.nx + i]);
            const State E = taylor_green_exact(m.xc(i), m.yc(j), t, m.Lx, mu);
            num += (W[1] - E[1]) * (W[1] - E[1]) + (W[2] - E[2]) * (W[2] - E[2]);
            den += E[1] * E[1] + E[2] * E[2];
        }
    return std::sqrt(num / den);
}

// L1 density error of the isentropic vortex at time t on an n x n mesh.
double vortex_density_error(int n, double t_end, const char* time_scheme = "SSP Runge-Kutta 2") {
    const SimParams sp = params_for("Isentropic Vortex", {{"nx", std::to_string(n).c_str()},
                                                          {"ny", std::to_string(n).c_str()},
                                                          {"reconstruction", "muscl"},
                                                          {"time_scheme", time_scheme}});
    Simulation init;
    init.setup(sp, false);
    const Field U =
        run_to(sp, get_test_case("Isentropic Vortex").initialize(init.mesh, init.fluid, init.p.source), t_end);
    double err = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            err += std::abs(U[j * n + i][0] -
                            isentropic_vortex_exact(init.mesh.xc(i), init.mesh.yc(j), t_end, 10.0, 10.0, 1.4)[0]);
    return err / (n * n);
}
}   // namespace

TEST(periodic_translation_invariance) {
    // A periodic domain has no special place: shifting the initial field by whole cells
    // must shift the solution exactly, with MUSCL and viscous terms on or off.
    const int nx = 16, ny = 12, sx = 5, sy = 3;
    for (const char* muscl : {"none", "muscl"})
        for (const char* visc : {"false", "true"}) {
            const SimParams sp =
                params_for("Taylor-Green Vortex",
                           {{"nx", "16"}, {"ny", "12"}, {"reconstruction", muscl}, {"use_viscous", visc}, {"mu", "0.05"}});
            Simulation s;
            s.setup(sp, false);
            Field U(nx * ny);
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const double x = 2 * kPi * (i + 0.5) / nx, y = 2 * kPi * (j + 0.5) / ny;
                    U[j * nx + i] = s.fluid.prim_to_cons(
                        {1.0 + 0.1 * std::sin(x + 0.3) * std::cos(y), 0.3 * std::sin(y + 1.0),
                         0.2 * std::cos(x - 0.5) + 0.1 * std::sin(2 * y), 100.0 + 2.0 * std::cos(x + y)});
                }
            const Field A = run_to(sp, U, 1e9, 6);
            const Field B = run_to(sp, roll(U, nx, ny, sx, sy), 1e9, 6);
            const Field Ar = roll(A, nx, ny, sx, sy);
            double diff = 0.0;
            for (size_t c = 0; c < B.size(); ++c)
                for (int q = 0; q < kNVar; ++q)
                    diff = std::max(diff, std::abs(Ar[c][q] - B[c][q]) / (1.0 + std::abs(B[c][q])));
            std::printf("    muscl=%s viscous=%s: max shifted difference %.3e\n", muscl, visc, diff);
            CHECK(diff < 1e-13);
        }
}

TEST(taylor_green_viscous_decay) {
    // Kinetic energy decays as exp(-4 nu k^2 t); subtracting the decay of the same run
    // without viscous fluxes (numerical dissipation) must recover the physical nu.
    const double mu = 0.05, t_end = 1.0;
    const SimParams visc = params_for("Taylor-Green Vortex", {{"nx", "32"}, {"ny", "32"}, {"mu", "0.05"}});
    const SimParams invisc =
        params_for("Taylor-Green Vortex", {{"nx", "32"}, {"ny", "32"}, {"mu", "0.05"}, {"use_viscous", "false"}});
    Simulation s;
    s.setup(visc, false);
    const Field U0 = get_test_case("Taylor-Green Vortex").initialize(s.mesh, s.fluid, s.p.source);
    const Field Uv = run_to(visc, U0, t_end), Ui = run_to(invisc, U0, t_end);
    const double ke0 = kinetic_energy(U0);
    const double nu_total = -std::log(kinetic_energy(Uv) / ke0) / (4.0 * t_end);
    const double nu_num = -std::log(kinetic_energy(Ui) / ke0) / (4.0 * t_end);
    const double err = tgv_velocity_error(Uv, s.mesh, s.fluid, t_end, mu);
    std::printf("    nu = %.4f: measured total %.5f, numerical %.5f, physical %.5f; velocity L2 error %.3e\n", mu,
                nu_total, nu_num, nu_total - nu_num, err);
    CHECK(std::abs((nu_total - nu_num) - mu) < 0.02 * mu);   // measured 0.4 % at 32x32
    CHECK(err < 0.015);
}

TEST(taylor_green_convergence) {
    // Velocity error against the exact solution must fall at (close to) 2nd order
    const double mu = 0.05, t_end = 0.5;
    double e[3];
    const int ns[3] = {16, 32, 64};
    for (int k = 0; k < 3; ++k) {
        const std::string n = std::to_string(ns[k]);
        const SimParams sp = params_for("Taylor-Green Vortex", {{"nx", n.c_str()}, {"ny", n.c_str()}, {"mu", "0.05"}});
        Simulation s;
        s.setup(sp, false);
        e[k] = tgv_velocity_error(
            run_to(sp, get_test_case("Taylor-Green Vortex").initialize(s.mesh, s.fluid, s.p.source), t_end), s.mesh,
            s.fluid, t_end, mu);
    }
    const double o1 = std::log2(e[0] / e[1]), o2 = std::log2(e[1] / e[2]);
    std::printf("    errors %.3e %.3e %.3e, observed orders %.2f %.2f\n", e[0], e[1], e[2], o1, o2);
    CHECK(o2 > 1.7);
}

TEST(taylor_green_viscous_time_step_budget) {
    // With a large viscosity the convective and the viscous eigenvalues must share the stability budget of the
    // time step. Taking only the smaller of the two limits let CFL 0.5 go unstable here (velocity error 0.37
    // at t = 1 for nu = 0.2, the energy decaying too fast for nu = 0.1), the combined limit keeps it exact.
    for (const double mu : {0.1, 0.2}) {
        const std::string mus = std::to_string(mu);
        const SimParams sp = params_for("Taylor-Green Vortex", {{"nx", "64"}, {"ny", "64"}, {"mu", mus.c_str()}});
        Simulation s;
        s.setup(sp, false);
        const double err = tgv_velocity_error(
            run_to(sp, get_test_case("Taylor-Green Vortex").initialize(s.mesh, s.fluid, s.p.source), 2.0), s.mesh,
            s.fluid, 2.0, mu);
        std::printf("    nu = %.1f: velocity error %.2e at t = 2\n", mu, err);
        CHECK(err < 5e-3);
    }
}

TEST(source_terms_enter_the_residual) {
    // A uniform state has no flux divergence, so one Explicit Euler step moves every cell by dt S(x, y): this
    // isolates the parsing of the source expressions, their slot in the state and the cell-centre positions
    const SimParams sp = params_for("Taylor-Green Vortex",
                                    {{"nx", "16"}, {"ny", "8"}, {"time_scheme", "Explicit Euler"},
                                     {"source_rho", "0.25"}, {"source_mx", "sin(2*pi*x/Lx)"},
                                     {"source_my", "0.5*cos(2*pi*y/Ly)"}, {"source_E", "x*y + mu"}});
    CHECK(sp.use_source);
    Simulation sim;
    sim.setup(sp, false);
    const Field U0 = uniform_field(sim.fluid, sim.mesh.num_cells(), 1.0, 0.0, 0.0, 1.0);
    sim.U = U0;
    const ResidualFn res = [&](const Field& U, Field& R) { return sim.residual(U, R); };
    const double dt = sim.scheme->step(sim.U, res, std::min(sim.mesh.dx, sim.mesh.dy), 0.0, 1e9).dt;
    const Mesh& m = sim.mesh;
    double err = 0.0;
    for (int j = 0; j < m.ny; ++j)
        for (int i = 0; i < m.nx; ++i) {
            const double x = m.xc(i), y = m.yc(j);
            const State expect = {0.25, std::sin(2 * kPi * x / m.Lx), 0.5 * std::cos(2 * kPi * y / m.Ly), x * y + sp.mu,
                                  0.0};
            const State& a = sim.U[m.cell(i, j)];
            const State& b = U0[m.cell(i, j)];
            for (int q = 0; q < kNVar; ++q) err = std::max(err, std::abs((a[q] - b[q]) - dt * expect[q]));
        }
    std::printf("    max |dU - dt S| = %.2e (dt = %.3e)\n", err, dt);
    CHECK(err < 1e-14);
}

TEST(source_terms_3d_slots) {
    // Only source_mz: only the w-momentum slot of the 3-D state moves, with the z dependence of the expression
    const SimParams sp = params_for("Taylor-Green Vortex 3D",
                                    {{"nx", "8"}, {"ny", "8"}, {"nz", "8"}, {"time_scheme", "Explicit Euler"},
                                     {"source_mz", "cos(2*pi*z/Lz)*(1+0.5*sin(x))"}});
    Simulation sim;
    sim.setup(sp, false);
    const Mesh& m = sim.mesh;
    const Field U0(static_cast<size_t>(m.num_cells()), sim.fluid.prim_to_cons({1.0, 0.0, 0.0, 1.0, 0.0}));
    sim.U = U0;
    const ResidualFn res = [&](const Field& U, Field& R) { return sim.residual(U, R); };
    const double dt = sim.scheme->step(sim.U, res, sim.dt_length, 0.0, 1e9).dt;
    double err = 0.0, other = 0.0;
    for (int k = 0; k < m.nz; ++k)
        for (int j = 0; j < m.ny; ++j)
            for (int i = 0; i < m.nx; ++i) {
                const State& a = sim.U[m.cell(i, j, k)];
                const State& b = U0[m.cell(i, j, k)];
                const double s = std::cos(2 * kPi * m.zc(k) / m.Lz) * (1 + 0.5 * std::sin(m.xc(i)));
                err = std::max(err, std::abs((a[4] - b[4]) - dt * s));
                for (int q = 0; q < 4; ++q) other = std::max(other, std::abs(a[q] - b[q]));
            }
    std::printf("    w-momentum error %.2e, other slots %.2e\n", err, other);
    CHECK(err < 1e-14);
    CHECK(other == 0.0);
}

TEST(source_of_a_strip_equals_the_whole_mesh_bit_for_bit) {
    // The strips of an MPI run, built as run_mpi does (also with the three halo layers of the fourth-order flux): the domain's
    // Lx, Ly, nx, ny in the expression and the serial cell centres, on mesh sizes where start * dy + (j + 0.5) * dy rounds differently
    for (const bool three_d : {false, true})
        for (const char* unsteady : {"", " + t*y"}) {
            const std::string energy = std::string("exp(x)*cos(3*y)") + unsteady;
            const SimParams sp = params_for(three_d ? "Taylor-Green Vortex 3D" : "Taylor-Green Vortex",
                                            {{"nx", "14"}, {"ny", "13"}, {"nz", three_d ? "3" : "1"}, {"Lx", "1.3"}, {"Ly", "0.7"},
                                             {"source_rho", "sin(2*pi*x/Lx)*y/Ly"}, {"source_mx", "x*nx + y*ny"},
                                             {"source_E", energy.c_str()}});
            Simulation sim;
            sim.setup(sp, false);
            const Mesh& m = sim.mesh;
            const Field whole = sim.source_for(m, 0.3);
            long long wrong = 0, cells = 0;
            for (const bool y : {true, false})
                for (int ranks = 1; ranks <= 4; ++ranks)
                    for (const int halo : {0, 3}) {
                        const int n = y ? m.ny : m.nx;
                        for (int r = 0, start = 0; r < ranks; ++r) {
                            const int count = n / ranks + (r < n % ranks ? 1 : 0), lo = r > 0 ? halo : 0, hi = r + 1 < ranks ? halo : 0;
                            const double h = y ? m.dy : m.dx, origin = start * h - lo * h, length = h * (count + lo + hi);
                            Mesh s = y ? generate_cartesian_mesh_3d(m.Lx, length, m.Lz, m.nx, count + lo + hi, m.nz, 0.0, origin)
                                       : generate_cartesian_mesh_3d(length, m.Ly, m.Lz, count + lo + hi, m.ny, m.nz, origin, 0.0);
                            s.dx = m.dx;
                            s.dy = m.dy;
                            s.dz = m.dz;
                            const Field S = sim.source_for(s, 0.3);
                            CHECK(static_cast<int>(S.size()) == s.num_cells());
                            const int first = start - lo;
                            for (int k = 0; k < s.nz; ++k)
                                for (int j = 0; j < s.ny; ++j)
                                    for (int i = 0; i < s.nx; ++i, ++cells)
                                        wrong += S[s.cell(i, j, k)] != whole[m.cell(i + (y ? 0 : first), j + (y ? first : 0), k)];
                            start += count;
                        }
                    }
            std::printf("    %s%s: %lld of %lld cells differ\n", three_d ? "3-D" : "2-D", *unsteady ? " unsteady" : "", wrong, cells);
            CHECK(wrong == 0);
        }
}

namespace {
// Density after one step of the scheme on a uniform periodic state with only source_rho = f(t), started at t0.
// A uniform state has no flux divergence, so the step integrates drho/dt = f(t) with the scheme's own stage times.
double density_after_step(const char* scheme, const char* f, double t0, double* dt_out, int steps = 1) {
    const SimParams sp = params_for("Taylor-Green Vortex",
                                    {{"nx", "8"}, {"ny", "8"}, {"time_scheme", scheme}, {"source_rho", f}});
    Simulation sim;
    sim.setup(sp, false);
    sim.U = uniform_field(sim.fluid, sim.mesh.num_cells(), 1.0, 0.0, 0.0, 1.0);
    const ResidualFn res = [&](const Field& U, Field& R) { return sim.residual(U, R); };
    double t = t0;
    for (int n = 0; n < steps; ++n) {
        const StepResult r = sim.scheme->step(sim.U, res, std::min(sim.mesh.dx, sim.mesh.dy), t, 1e9);
        t += r.dt;
        *dt_out = r.dt;
    }
    return sim.U[0][0];
}
double f_poly(double t) { return 1.0 + 2.0 * t + 3.0 * t * t + 4.0 * t * t * t; }
}   // namespace

TEST(time_dependent_source_stage_times) {
    // Each scheme must evaluate the source at ITS stage times, started from an arbitrary absolute time t0 (resume):
    // Euler at t0; SSP-RK2 (Heun) at t0 and t0 + dt, the trapezoid rule; SSP-RK3 at t0, t0 + dt, t0 + dt/2 with weights 1/6, 1/6, 2/3, which
    // is Simpson's rule. This is independent of the spatial scheme and of the limiter.
    const char* f = "1 + 2*t + 3*t*t + 4*t*t*t";
    const double t0 = 0.37;
    double dt = 0.0;
    double rho = density_after_step("Explicit Euler", f, t0, &dt);
    CHECK_NEAR(rho - 1.0, dt * f_poly(t0), 1e-14);
    rho = density_after_step("SSP Runge-Kutta 2", f, t0, &dt);
    CHECK_NEAR(rho - 1.0, 0.5 * dt * (f_poly(t0) + f_poly(t0 + dt)), 1e-14);
    rho = density_after_step("SSP Runge-Kutta 3", f, t0, &dt);
    CHECK_NEAR(rho - 1.0, dt / 6.0 * (f_poly(t0) + 4.0 * f_poly(t0 + 0.5 * dt) + f_poly(t0 + dt)), 1e-14);
    // Simpson integrates a cubic exactly: the step is the integral of f over [t0, t0 + dt]
    const auto F = [](double t) { return t + t * t + t * t * t + t * t * t * t; };
    CHECK_NEAR(rho - 1.0, F(t0 + dt) - F(t0), 1e-14);
}

TEST(time_dependent_boundary_stage_times) {
    // Every residual of a step must see u_in, v_in, rho_in and p_out at ITS stage time, started from t0 (resume).
    // On adaptive meshes the stage times themselves are pinned by celladvance_free_stream_and_stage_times.
    const double t0 = 0.37;
    const struct {
        const char* scheme;
        std::vector<double> offsets;
    } schemes[] = {{"Explicit Euler", {0.0}}, {"SSP Runge-Kutta 2", {0.0, 1.0}}, {"SSP Runge-Kutta 3", {0.0, 1.0, 0.5}}};
    for (const auto& s : schemes) {
        const SimParams sp = params_for("Lid Driven Cavity", {{"nx", "8"}, {"ny", "8"}, {"time_scheme", s.scheme},
                                                              {"u_in", "1 + 2*t + 3*t*t"}, {"v_in", "t*t*t"},
                                                              {"rho_in", "1 + 4*t"}, {"p_out", "2 + t*t"}});
        Simulation sim;
        sim.setup(sp, false);
        sim.U = uniform_field(sim.fluid, sim.mesh.num_cells(), 1.0, 0.0, 0.0, 1.0);
        std::vector<BCParams> seen;
        const ResidualFn res = [&](const Field& U, Field& R) {
            const double speed = sim.residual(U, R);
            seen.push_back(sim.boundaries.params());
            return speed;
        };
        const double dt = sim.scheme->step(sim.U, res, std::min(sim.mesh.dx, sim.mesh.dy), t0, 1e9).dt;
        CHECK(seen.size() == s.offsets.size());
        for (size_t k = 0; k < seen.size() && k < s.offsets.size(); ++k) {
            const double t = t0 + s.offsets[k] * dt;
            CHECK_NEAR(seen[k].u_in, 1 + 2 * t + 3 * t * t, 1e-14);
            CHECK_NEAR(seen[k].v_in, t * t * t, 1e-14);
            CHECK_NEAR(seen[k].rho_in, 1 + 4 * t, 1e-14);
            CHECK_NEAR(seen[k].p_out, 2 + t * t, 1e-14);
        }
    }
}

TEST(source_time_dependence_is_detected_by_identifier) {
    // `t` as a whole identifier only: sqrt, tan, t_end and the exponent of 1e-3 do not count
    const auto unsteady = [](const char* e) {
        return params_for("Taylor-Green Vortex", {{"source_rho", e}}).source_unsteady;
    };
    CHECK(!unsteady("0"));
    CHECK(!unsteady("sqrt(2)*x + tan(y) + 1e-3 + 2.5e+2*x"));
    CHECK(!unsteady("sin(x)*cos(y) + 5e-1"));
    CHECK(unsteady("sin(t)"));
    CHECK(unsteady("x*t"));
    CHECK(unsteady("1e-3*t"));
    CHECK(unsteady("pow(x,2)+pow(t,2)"));
    CHECK(unsteady("(t)"));
}

TEST(source_terms_are_accepted_on_adaptive_meshes_and_with_the_ibm) {
    CHECK(params_for("Sod Shock Tube", {{"use_amr", "true"}, {"source_rho", "1"}}).use_source);   // sources work on adaptive meshes
    CHECK(params_for("IBM Flow over Cylinder", {{"source_mx", "x"}}).use_source);                  // and with the IBM
    CHECK(!params_for("Sod Shock Tube", {}).use_source);
    CHECK(!params_for("Sod Shock Tube", {{"source_rho", "0.0"}}).use_source);   // a zero number is no source
}

TEST(isentropic_vortex_convergence) {
    // Smooth inviscid advection: MUSCL + SSP-RK2 must converge at (close to) 2nd order
    const double e20 = vortex_density_error(20, 1.0), e40 = vortex_density_error(40, 1.0),
                 e80 = vortex_density_error(80, 1.0);
    const double o1 = std::log2(e20 / e40), o2 = std::log2(e40 / e80);
    std::printf("    L1 density errors %.3e %.3e %.3e, observed orders %.2f %.2f\n", e20, e40, e80, o1, o2);
    CHECK(o2 > 1.7);
}

// ---------------------------------------------------------------------------
// 3-D: consistency with 2-D, symmetry, Taylor-Green dissipation
// ---------------------------------------------------------------------------

namespace {
// Full run setup (initial field, IBM forcing, case BCs) advanced by `steps` steps.
// `dt_length` > 0 overrides the CFL length scale (to step a 3-D run exactly like a 2-D one).
Simulation run_case(const SimParams& sp, int steps, double dt_length = 0.0) {
    Simulation sim;
    sim.setup(sp, false);
    if (dt_length > 0.0) sim.dt_length = dt_length;
    sim.initialize_field();
    const ResidualFn res = [&](const Field& U, Field& R) { return sim.residual(U, R); };
    const double md = sim.dt_length;
    double t = 0.0;
    for (int k = 0; k < steps && t < sp.t_end; ++k) {
        t += sim.scheme->step(sim.U, res, md, t, sp.t_end).dt;
        if (sp.use_ibm) sim.ibm->apply_solid_reset(sim.U, sim.fluid);
    }
    return sim;
}

double rel_diff(const State& a, const State& b) {
    double d = 0.0;
    for (int q = 0; q < kNVar; ++q) d = std::max(d, std::abs(a[q] - b[q]) / (1.0 + std::abs(b[q])));
    return d;
}

// Advance an explicit 3-D field (periodic box, case defaults + overrides) by `steps` steps.
// `dt_length` > 0 overrides the CFL length scale.
Field run_field_3d(const SimParams& sp, Field U0, int steps, double dt_length = 0.0) {
    Simulation sim;
    sim.setup(sp, false);
    if (dt_length > 0.0) sim.dt_length = dt_length;
    sim.U = std::move(U0);
    const ResidualFn res = [&](const Field& U, Field& R) { return sim.residual(U, R); };
    double t = 0.0;
    for (int k = 0; k < steps; ++k) t += sim.scheme->step(sim.U, res, sim.dt_length, t, 1e9).dt;
    return sim.U;
}

// Smooth, fully 3-D periodic test field on [0, 2 pi]^3 (all velocity components non-zero).
State smooth_3d(const EOS& eos, double x, double y, double z) {
    return eos.prim_to_cons({1.0 + 0.1 * std::sin(x + 0.3) * std::cos(y - 0.2) * std::cos(z + 0.5),
                             0.4 * std::sin(y + 1.0) * std::cos(z), 0.3 * std::cos(x - 0.5) * std::sin(z + 0.7),
                             100.0 + 2.0 * std::cos(x + y - z), 0.2 * std::sin(x) * std::cos(y + 0.4)});
}
}   // namespace

namespace {
Simulation ibm_source_run(const char* mx, const char* my) {
    // a body of radius 0.25 (ten cells): its centre lies beyond the reach of every stencil, a deep solid cell
    SimParams sp = params_for("IBM Flow over Cylinder", {{"nx", "160"}, {"ny", "80"}, {"time_scheme", "Explicit Euler"}, {"ibm_radius", "0.25"},
                                                          {"source_mx", mx}, {"source_my", my}});
    return run_case(sp, 1);
}
}   // namespace

TEST(source_terms_with_the_ibm_act_on_the_fluid_and_leave_the_body_at_rest) {
    // a zero expression changes nothing (bit for bit); a y-momentum source on the uniform stream adds dt * S to the far cells
    // (twice the source gives twice the increment), and the solid cells are still at rest after the reset
    const Simulation s0 = ibm_source_run("0", "0");
    const Simulation sz = ibm_source_run("0*x", "0*y");
    const Simulation s1 = ibm_source_run("0", "0.5");
    const Simulation s2 = ibm_source_run("0", "1.0");
    CHECK(sz.p.use_source && !s0.p.use_source);
    bool same = true;
    for (size_t c = 0; c < s0.U.size(); ++c)
        for (int q = 0; q < kNVar; ++q) same = same && s0.U[c][q] == sz.U[c][q];
    CHECK(same);
    const Mesh& m = s0.mesh;
    const size_t far = static_cast<size_t>(16 + (m.ny / 2) * m.nx);    // x = 0.41 (the cylinder is at x = 1), mid height: uniform flow
    const double d1 = s1.U[far][2] - s0.U[far][2], d2 = s2.U[far][2] - s0.U[far][2];
    CHECK(d1 > 0.0);
    CHECK_NEAR(d2, 2.0 * d1, 1e-9 * d1);
    // the centre of the cylinder (x = 1, y = 1, radius of ten cells) is a deep solid cell
    const size_t core = static_cast<size_t>(40 + 40 * m.nx);
    CHECK(s2.ibm->mask()[core]);
    std::printf("    core cell: rho %.6e, rho u %.3e, rho v %.3e\n", s2.U[core][0], s2.U[core][1], s2.U[core][2]);
    CHECK(std::abs(s2.U[core][1]) < 1e-9 && std::abs(s2.U[core][2]) < 1e-9);
}

TEST(extrusion_matches_2d) {
    // A 2-D case extruded along a periodic z must reproduce the 2-D solution in every layer. With an immersed body the 3-D wall fits over
    // the 3 x 3 x 3 block, so it is not the 2-D wall's arithmetic: there every layer must equal the first one bit for bit, with no z momentum.
    struct Case {
        const char* name;
        std::vector<std::pair<const char*, const char*>> ov;
        int steps;
    };
    const std::vector<Case> cases = {
        {"Sod Shock Tube", {{"nx", "40"}, {"ny", "4"}, {"reconstruction", "muscl"}, {"time_scheme", "ssprk2"}}, 15},
        {"Lid Driven Cavity", {{"nx", "12"}, {"ny", "12"}, {"reconstruction", "muscl"}}, 20},
        {"Poiseuille Flow", {{"nx", "16"}, {"ny", "8"}}, 30},
        {"IBM Flow over Cylinder", {{"nx", "40"}, {"ny", "20"}, {"use_mpi", "false"}}, 10},   // sharp wall, no-slip
        {"IBM Supersonic Flow over Cylinder", {{"nx", "40"}, {"ny", "40"}, {"use_mpi", "false"}}, 10},   // slip
        {"IBM Airfoil", {{"nx", "96"}, {"ny", "48"}, {"use_mpi", "false"}}, 10},   // polygon
        {"Isentropic Vortex", {{"nx", "20"}, {"ny", "20"}}, 10},
    };
    for (const Case& c : cases) {
        Params p2 = baseline_defaults();
        p2.merge(get_test_case(c.name).defaults);
        p2.set("test_case", c.name);
        p2.set("output_root", tmp_dir().string());
        for (const auto& kv : c.ov) p2.set(kv.first, kv.second);
        Params p3 = p2;
        p3.set("nz", "3");
        p3.set("Lz", "3.0e5");   // deep cells: dz must neither set the CFL step nor add to the viscous one
        const Simulation a = run_case(SimParams::from(p2), c.steps);
        const Simulation b = run_case(SimParams::from(p3), c.steps, a.dt_length);
        const bool body = std::string(c.name).rfind("IBM", 0) == 0;
        double diff = 0.0, wmax = 0.0;
        for (int k = 0; k < 3; ++k)
            for (int c2 = 0; c2 < a.mesh.num_cells(); ++c2) {
                const State& s3 = b.U[k * a.mesh.num_cells() + c2];
                State s3_2d = s3;
                s3_2d[4] = 0.0;
                diff = std::max(diff, body ? (s3 == b.U[c2] ? 0.0 : 1.0) : rel_diff(s3_2d, a.U[c2]));
                wmax = std::max(wmax, std::abs(s3[4]));
            }
        std::printf("    %-24s extruded vs %s: max rel diff %.2e, max |rho w| %.2e\n", c.name, body ? "its first layer" : "2-D", diff, wmax);
        CHECK(diff < 1e-10);
        CHECK(wmax < 1e-12);
    }
}

TEST(taylor_green_rotated_planes) {
    // The 2-D Taylor-Green vortex placed in the x-z and y-z planes of a 3-D box must
    // reproduce the 2-D (x-y) run with the velocity components rotated accordingly.
    const int n = 16;
    const SimParams p2 = params_for("Taylor-Green Vortex", {{"nx", "16"}, {"ny", "16"}, {"mu", "0.05"}});
    Simulation s2;
    s2.setup(p2, false);
    const Field A =
        run_to(p2, get_test_case("Taylor-Green Vortex").initialize(s2.mesh, s2.fluid, s2.p.source), 1e9, 12);
    for (int plane = 0; plane < 2; ++plane) {   // 0: x-z plane, 1: y-z plane
        const char* nx = plane == 0 ? "16" : "3";
        const char* ny = plane == 0 ? "3" : "16";
        // The 3-cell direction is made very long: its 1/h^2 would otherwise add to the viscous time-step limit
        const char* lx = plane == 0 ? "6.283185307179586" : "6.283185307179586e5";
        const char* ly = plane == 0 ? "6.283185307179586e5" : "6.283185307179586";
        const SimParams p3 = params_for("Taylor-Green Vortex 3D",
                                        {{"nx", nx},
                                         {"ny", ny},
                                         {"nz", "16"},
                                         {"Lx", lx},
                                         {"Ly", ly},
                                         {"mu", "0.05"},
                                         {"riemann_solver", "HLLC (Low-Mach Thornber)"}});
        Simulation s3;
        s3.setup(p3, false);
        const Mesh& m = s3.mesh;
        Field U0(m.num_cells());
        for (int k = 0; k < m.nz; ++k)
            for (int j = 0; j < m.ny; ++j)
                for (int i = 0; i < m.nx; ++i) {
                    const int a = plane == 0 ? i : j;   // in-plane first coordinate
                    const State W =
                        taylor_green_exact(m.xc(0) * 0 + (a + 0.5) * 2 * kPi / n, m.zc(k), 0.0, 2 * kPi, 0.05);
                    // 2-D (u, v) -> 3-D (u, w) for x-z, (v, w) for y-z
                    const State W3 =
                        plane == 0 ? State{W[0], W[1], 0.0, W[3], W[2]} : State{W[0], 0.0, W[1], W[3], W[2]};
                    U0[m.cell(i, j, k)] = s3.fluid.prim_to_cons(W3);
                }
        const Field B = run_field_3d(p3, U0, 12, std::min(s2.mesh.dx, s2.mesh.dy));   // same steps as the 2-D run
        double diff = 0.0;
        for (int k = 0; k < n; ++k)
            for (int a = 0; a < n; ++a) {
                const State& u2 = A[k * n + a];
                const State expect =
                    plane == 0 ? State{u2[0], u2[1], 0.0, u2[3], u2[2]} : State{u2[0], 0.0, u2[1], u2[3], u2[2]};
                for (int b = 0; b < 3; ++b)
                    diff = std::max(diff, rel_diff(B[plane == 0 ? m.cell(a, b, k) : m.cell(b, a, k)], expect));
            }
        std::printf("    %s plane vs 2-D x-y run: max rel diff %.2e\n", plane == 0 ? "x-z" : "y-z", diff);
        CHECK(diff < 1e-10);
    }
}

TEST(axis_permutation_3d) {
    // Cyclic relabelling x -> y -> z of a fully 3-D field must relabel the solution
    const int n = 10;
    const std::string ns = std::to_string(n);
    const SimParams sp = params_for("Taylor-Green Vortex 3D",
                                    {{"nx", ns.c_str()}, {"ny", ns.c_str()}, {"nz", ns.c_str()}, {"mu", "0.05"}});
    Simulation s;
    s.setup(sp, false);
    const Mesh& m = s.mesh;
    Field A0(m.num_cells()), B0(m.num_cells());
    // B(x', y', z') = A(x = z', y = x', z = y') with velocities (u', v', w') = (v, w, u)
    auto rot = [](const State& a) { return State{a[0], a[2], a[4], a[3], a[1]}; };
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) A0[m.cell(i, j, k)] = smooth_3d(s.fluid, m.xc(i), m.yc(j), m.zc(k));
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) B0[m.cell(i, j, k)] = rot(A0[m.cell(k, i, j)]);
    const Field A = run_field_3d(sp, A0, 8), B = run_field_3d(sp, B0, 8);
    double diff = 0.0;
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) diff = std::max(diff, rel_diff(B[m.cell(i, j, k)], rot(A[m.cell(k, i, j)])));
    std::printf("    permuted vs original: max rel diff %.2e\n", diff);
    CHECK(diff < 1e-11);
}

TEST(periodic_translation_invariance_3d) {
    const int nx = 12, ny = 10, nz = 8, sx = 5, sy = 3, sz = 2;
    const SimParams sp =
        params_for("Taylor-Green Vortex 3D", {{"nx", "12"}, {"ny", "10"}, {"nz", "8"}, {"mu", "0.05"}});
    Simulation s;
    s.setup(sp, false);
    const Mesh& m = s.mesh;
    Field U(m.num_cells()), Us(m.num_cells());
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) U[m.cell(i, j, k)] = smooth_3d(s.fluid, m.xc(i), m.yc(j), m.zc(k));
    auto shift = [&](const Field& F) {
        Field out(F.size());
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    out[m.cell((i + sx) % nx, (j + sy) % ny, (k + sz) % nz)] = F[m.cell(i, j, k)];
        return out;
    };
    const Field A = shift(run_field_3d(sp, U, 6)), B = run_field_3d(sp, shift(U), 6);
    double diff = 0.0;
    for (size_t c = 0; c < A.size(); ++c) diff = std::max(diff, rel_diff(A[c], B[c]));
    std::printf("    max shifted difference %.3e\n", diff);
    CHECK(diff < 1e-13);
}

TEST(uniform_flow_is_preserved_3d) {
    for (const char* rs : {"HLLC", "HLLC (Low-Mach Thornber)"})
        for (const char* visc : {"false", "true"}) {
            Simulation sim;
            sim.setup(params_for("Taylor-Green Vortex 3D", {{"nx", "6"},
                                                            {"ny", "5"},
                                                            {"nz", "4"},
                                                            {"riemann_solver", rs},
                                                            {"use_viscous", visc},
                                                            {"bc_xmin", "transmissive"},
                                                            {"bc_xmax", "transmissive"},
                                                            {"bc_ymin", "transmissive"},
                                                            {"bc_ymax", "transmissive"},
                                                            {"bc_zmin", "transmissive"},
                                                            {"bc_zmax", "transmissive"}}),
                      false);
            const Field U(sim.mesh.num_cells(), sim.fluid.prim_to_cons({1.3, 0.4, -0.2, 2.0, 0.3}));
            Field R;
            sim.residual(U, R);
            CHECK(max_abs(R) < 1e-11);
        }
}

TEST(les_smagorinsky_stress_heat_and_knight_work) {
    // An affine velocity with div u = 3, 2 S:S = 77 and all three shears nonzero.
    // Isolate each positive face of the centre cell by omitting it in a second sweep.
    const EOS eos = EOS::ideal(1.4);
    const Mesh m = generate_cartesian_mesh_3d(2.5, 5.0, 10.0, 5, 5, 5);
    const double h[3] = {m.dx, m.dy, m.dz};
    const double g[3][3] = {{1, 2, -1}, {3, -2, 2}, {4, -1, 4}};
    const double dev[3][3] = {{0, 5, 3}, {5, -6, 1}, {3, 1, 6}};
    const double dT[3] = {2, -1, 3};
    Field U(m.num_cells()), R, without;
    PaddedFrame3 P;
    for (int k = 0; k < 5; ++k)
        for (int j = 0; j < 5; ++j)
            for (int i = 0; i < 5; ++i) {
                const double x = (i - 2) * h[0], y = (j - 2) * h[1], z = (k - 2) * h[2];
                U[m.cell(i, j, k)] = eos.prim_to_cons({2, 1 + x + 2*y - z, 2 + 3*x - 2*y + 2*z,
                                                       2 * (50 + 2*x - y + 3*z), 3 + 4*x - y + 4*z});
            }
    BoundaryManager(m, eos).get_padded_frame(U, P);
    NavierStokes les(eos, 0.0, 0.72, true);
    const double speed = les.viscous_residual_3d(U, m, P, R);
    CHECK(speed > NavierStokes(eos, 0.0, 0.72).viscous_residual_3d(U, m, P, without));
    const double mu_t = 2 * 0.18 * 0.18 * std::sqrt(77.0);   // rho = 2, filter width = 1
    const int cell = m.cell(2, 2, 2);
    for (int d = 0; d < 3; ++d) {
        std::array<std::vector<std::vector<int>>, 3> skip;
        const int row = d == 0 ? 12 : (d == 1 ? 15 : 17);
        skip[d].resize(row + 1);
        skip[d][row].push_back(d == 0 ? 3 : 2);
        les.viscous_residual_3d(U, m, P, without, nullptr, 0.0, false, &skip);
        double work = 0.0;
        CHECK(R[cell][0] == 0.0);
        for (int a = 0; a < 3; ++a) {
            const double stress = mu_t * dev[a][d] - (a == d ? 0.09 * 2 * 77 / 3 : 0.0);
            CHECK_NEAR((R[cell][kMom[a]] - without[cell][kMom[a]]) * h[d], stress, 1e-12);
            work += (a + 1 + 0.5 * h[d] * g[a][d]) * stress;
        }
        CHECK_NEAR((R[cell][3] - without[cell][3]) * h[d], 0.5 * work + 3.5 * mu_t * dT[d] / 0.71, 1e-11);
    }
}

TEST(les_wale_rate_vanishes_in_shear_and_matches_its_definition) {
    // Plain shear on any axis: exactly zero (Smagorinsky's |S| is not); solid-body rotation: Sd is not zero, S is, so the rate is (Sd:Sd)^(1/4).
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            if (a == b) continue;
            double G[3][3] = {};
            G[a][b] = 7.0;
            CHECK(NavierStokes::wale_rate(G) == 0.0);
        }
    const double none[3][3] = {}, spin[3][3] = {{0, -2, 0}, {2, 0, 0}, {0, 0, 0}};
    CHECK(NavierStokes::wale_rate(none) == 0.0);
    CHECK_NEAR(NavierStokes::wale_rate(spin), std::pow(32.0 / 3.0, 0.25), 1e-14);   // G G = -4 on x and y: Sd = (-4/3, -4/3, 8/3)
    // the affine field of the test above, G G by hand: {{3, -1, -1}, {5, 8, 1}, {17, 6, 10}}, trace 21; S:S = 77/2
    const double G[3][3] = {{1, 2, -1}, {3, -2, 2}, {4, -1, 4}};
    const double dd = 16 + 1 + 9 + 2 * (4.0 + 64.0 + 12.25), ss = 1 + 4 + 16 + 2 * (6.25 + 2.25 + 0.25);
    const double rate = std::pow(dd, 1.5) / (std::pow(ss, 2.5) + std::pow(dd, 1.25));
    CHECK_NEAR(NavierStokes::wale_rate(G), rate, 1e-13);
    // on a face: the stress is mu_t times twice the deviatoric strain with no isotropic part
    const EOS eos = EOS::ideal(1.4);
    const double dev[3] = {0, 5, 3}, vf[3] = {1, 2, 3};
    State F{};
    const double mu_t = NavierStokes(eos, 0.0, 0.72, true, false, true).add_closure_flux(F, 0, 1.0, 2.0, 1.0, 0.0, 77.0, G, dev, vf, 0.0);
    CHECK_NEAR(mu_t, 2.0 * 0.25 * rate, 1e-13);
    CHECK(F[1] == 0.0);
    CHECK_NEAR(F[2], 5 * mu_t, 1e-13);
    CHECK_NEAR(F[4], 3 * mu_t, 1e-13);
}

TEST(les_periodic_decay_conserves_total_energy) {
    for (const char* name : {"LES Taylor-Green Vortex 3D", "LES Compressible HIT"}) {
        const SimParams sp = params_for(name, {{"nx", "16"}, {"ny", "16"}, {"nz", "16"}});
        CHECK(sp.use_les && sp.use_viscous);
        Simulation sim;
        sim.setup(sp, false);
        const Field U = sim.initial_field();
        const double ke = kinetic_energy(U);
        if (sp.test_case == "LES Compressible HIT") {
            // mu is set for Re_lambda = 100 at Mt = 0.6; the cell averages hold a little less than that Mach number
            const double rho = U[0][0], rms = 0.6 * sim.fluid.sound_speed(101320.0, rho) / std::sqrt(3.0);
            CHECK_NEAR(rho * 0.5 * rms / sp.mu, 100.0, 1e-10);
            const double mt = std::sqrt(2 * ke / (rho * U.size())) / sim.fluid.sound_speed(101320.0, rho);
            CHECK(mt > 0.45 && mt < 0.6);
        }
        // Compare at equal physical time, keeping molecular diffusion and numerical dissipation in both runs.
        SimParams short_run = sp;
        short_run.t_end = sp.test_case == "LES Compressible HIT" ? 1e-4 : 0.02;
        const auto result = run_case(short_run, 20);
        short_run.use_les = false;
        CHECK(kinetic_energy(result.U) < kinetic_energy(run_case(short_run, 20).U));
        CHECK(kinetic_energy(result.U) < ke);
        for (int q = 0; q < kNVar; ++q) {
            double change = 0.0, scale = 0.0;
            for (size_t i = 0; i < U.size(); ++i) {
                change += result.U[i][q] - U[i][q];
                scale += std::abs(U[i][q]);
            }
            CHECK_NEAR(change, 0.0, 1e-12 * std::max(scale, 1.0));
        }
    }
}

// Every grid starts from the same field: a cell holds its average, so it is the mean of the eight cells of the twice
// finer grid, to roundoff.
TEST(compressible_hit_coarse_grids_start_from_the_filtered_fine_field) {
    const auto field = [](int n) {
        const std::string s = std::to_string(n);
        Simulation sim;
        sim.setup(params_for("LES Compressible HIT", {{"nx", s.c_str()}, {"ny", s.c_str()}, {"nz", s.c_str()}}), false);
        return sim.initial_field();
    };
    constexpr int n = 16;
    const Field c = field(n), f = field(2 * n);
    double d = 0.0, scale = 0.0;
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                for (const int q : {1, 2, 4}) {
                    double mean = 0.0;
                    for (int o = 0; o < 8; ++o)
                        mean += f[((2 * k + (o >> 2)) * 2 * n + 2 * j + ((o >> 1) & 1)) * 2 * n + 2 * i + (o & 1)][q] / 8;
                    const double v = c[(k * n + j) * n + i][q];
                    d += (v - mean) * (v - mean);
                    scale += v * v;
                }
    CHECK(c == field(n));
    CHECK(std::sqrt(d / scale) < 1e-12);
}

TEST(les_dmm1_similarity_flux_and_degenerate_fit) {
    // Alternating u = 2 +/- 1 and T = 10 +/- 1. The test filter removes
    // the fluctuation and all cell gradients vanish. The grid filter leaves
    // amplitude 3/4, so the velocity variance and heat covariance are 7/16.
    const EOS eos = EOS::ideal(1.4);
    const Mesh m = generate_cartesian_mesh_3d(6, 4, 4, 6, 4, 4);
    Field U(m.num_cells()), R;
    PaddedFrame3 ghosts;
    CrossGhosts cg;
    cg.periodic_x = cg.periodic_y = cg.periodic_z = true;
    NavierStokes les(eos, 0.0, 0.71, true, true);
    for (int amplitude : {0, 1}) {
        for (int c = 0; c < m.num_cells(); ++c) {
            const double a = (c % 2 ? -1 : 1) * amplitude;
            U[c] = eos.prim_to_cons({1, 2+a, 0, 10+a, 0});
        }
        ghosts.resize(6, 4, 4);
        for (int kk = 0; kk < 6; ++kk)
            for (int jj = 0; jj < 6; ++jj)
                for (int ii = 0; ii < 8; ++ii)
                    if (ii % 7 == 0 || jj % 5 == 0 || kk % 5 == 0) ghosts.at(ii, jj, kk) = U[1 - ii % 2];
        std::array<std::vector<std::vector<int>>, 3> skip;
        skip[0].resize(6);
        skip[0][5].push_back(3);
        les.viscous_residual_3d(U, m, ghosts, R, &cg, 0.0, false, &skip);
        const auto& r = R[m.cell(2, 1, 1)];
        CHECK_NEAR(r[1], amplitude * 7.0/16, 1e-12);
        CHECK_NEAR(r[3], amplitude * (3.5+2)*7.0/16, 1e-12);
    }
}

TEST(les_dmm1_periodic_conservation) {
    for (const char* name : {"LES Taylor-Green Vortex 3D", "LES Compressible HIT"}) {
        SimParams sp = params_for(name, {{"nx", "12"}, {"ny", "12"}, {"nz", "12"}, {"les_model", "dmm1"}});
        sp.t_end = sp.test_case == "LES Compressible HIT" ? 1e-4 : 0.02;
        Simulation sim;
        sim.setup(sp, false);
        const Field U = sim.initial_field();
        const auto result = run_case(sp, 20);
        sp.les_model = "smagorinsky";
        CHECK(result.U != run_case(sp, 20).U);
        for (int q = 0; q < kNVar; ++q) {
            double change = 0, scale = 0;
            for (size_t i = 0; i < U.size(); ++i) {
                change += result.U[i][q] - U[i][q];
                scale += std::abs(U[i][q]);
            }
            CHECK_NEAR(change, 0.0, 1e-12 * std::max(scale, 1.0));
        }
    }
}

TEST(les_channel_wall_flux_matches_integrated_momentum_and_energy) {
    auto sp = params_for("LES Turbulent Channel", {{"nx", "12"}, {"ny", "8"}, {"nz", "6"}, {"use_bodyforce", "false"},
                                                   {"source_E", "0"}});
    Simulation s;
    s.setup(sp, false);
    const Mesh& m = s.mesh;
    const State w{1.0, 0.8, 0.0, 15.0, -0.6};
    Field u(m.num_cells(), s.fluid.prim_to_cons(w)), r;
    s.residual(u, r);
    State sum{};
    for (const State& row : r)
        for (int a = 0; a < kNVar; ++a) sum[a] += row[a] * m.cell_volume();
    const double k1 = s.fluid.transport_law().thermal_conductivity(1.0, 1.0);
    const auto sample = CutWall3::channel_sample(w, NavierStokes::channel_sample_height(m.dy), sp.mu, k1, sp.pr);
    const double force = 2 * m.Lx * m.Lz * sample.tau;
    CHECK(force > 0);
    CHECK_NEAR(sum[1], -0.8 * force, 1.e-11);
    CHECK_NEAR(sum[4], 0.6 * force, 1.e-11);
    CHECK_NEAR(sum[0], 0.0, 1.e-11);
    CHECK_NEAR(sum[3], 0.0, 1.e-11);

    // A sheared profile: the wall force is the model's shear of the third cell from each wall, not of the wall cells.
    const auto speed_of_row = [](int j) { return 0.3 + 0.1 * j; };
    for (int k = 0; k < m.nz; ++k)
        for (int j = 0; j < m.ny; ++j)
            for (int i = 0; i < m.nx; ++i) u[m.cell(i, j, k)] = s.fluid.prim_to_cons(State{1.0, speed_of_row(j), 0.0, 15.0, 0.0});
    s.residual(u, r);
    double fx = 0;
    for (const State& row : r) fx += row[1] * m.cell_volume();
    double expected = 0;
    for (int j : {NavierStokes::kChannelSampleCell, m.ny - 1 - NavierStokes::kChannelSampleCell})
        expected -= m.Lx * m.Lz * CutWall3::channel_sample(State{1.0, speed_of_row(j), 0.0, 15.0, 0.0},
                                                           NavierStokes::channel_sample_height(m.dy), sp.mu, k1, sp.pr).tau;
    CHECK_NEAR(fx, expected, 1.e-11);
}

TEST(les_rejects_unsupported_configurations) {
    for (const auto& option : std::map<std::string, std::string>{{"use_les", "false"}, {"mu", "0"}, {"bc_ymin", "wall"}}) {
        bool rejected = false;
        try {
            params_for("LES Turbulent Channel", {{option.first.c_str(), option.second.c_str()}});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
    }
    CHECK(params_for("LES Compressible HIT", {{"use_ibm", "true"}}).use_les);
    for (const auto* model : {"unknown", "equilibrium"}) {
        bool refused = false;
        try {
            params_for("LES Compressible HIT", {{"use_ibm", "true"}, {"ibm_wall_model", model}, {"mu", "0"}});
        } catch (const std::invalid_argument& e) {
            refused = std::string(e.what()).find("ibm_wall_model") != std::string::npos;
        }
        CHECK(refused);
    }
    bool dynamic_wall = false;
    try {
        params_for("LES Compressible HIT", {{"use_ibm", "true"}, {"les_model", "dmm1"}});
    } catch (const std::invalid_argument& e) {
        dynamic_wall = std::string(e.what()).find("dmm1") != std::string::npos;
    }
    CHECK(dynamic_wall);
    for (const auto* model : {"dmm1", "unknown"}) {
        bool refused = false;
        try {
            params_for("LES Compressible HIT", {{"les_model", model}, {"bc_xmin", "outflow"}, {"bc_xmax", "outflow"}});
        } catch (const std::invalid_argument& e) {
            refused = std::string(e.what()).find("les_model") != std::string::npos;
        }
        CHECK(refused);
    }
    for (const auto& kv : std::map<std::string, std::string>{{"use_viscous", "false"}, {"nz", "1"},
                                                             {"eos_type", "Stiffened Gas"}}) {
        bool refused = false;
        try {
            params_for("LES Taylor-Green Vortex 3D", {{kv.first.c_str(), kv.second.c_str()}});
        } catch (const std::invalid_argument& e) {
            refused = std::string(e.what()).find("use_les") != std::string::npos;
        }
        CHECK(refused);
    }
}

TEST(les_on_the_octree_takes_the_fixed_model_only) {
    CHECK(params_for("LES Taylor-Green Vortex 3D", {{"use_amr", "true"}, {"les_model", "smagorinsky"}}).use_les);
    bool refused = false;
    try {
        params_for("LES Taylor-Green Vortex 3D", {{"use_amr", "true"}, {"les_model", "dmm1"}});
    } catch (const std::invalid_argument& e) {
        refused = std::string(e.what()).find("dmm1") != std::string::npos;
    }
    CHECK(refused);
}

TEST(taylor_green_3d_default_is_stable) {
    // Regression for the 3-D CFL length: with min(dx, dy, dz) the default 32^3 case (CFL 0.5, three
    // summed Courant numbers) blew up after ~30 steps; the kinetic energy must only decay.
    const SimParams sp = params_for("Taylor-Green Vortex 3D", {{"t_end", "1e9"}});
    Simulation sim;
    sim.setup(sp, false);
    sim.initialize_field();
    const ResidualFn res = [&](const Field& U, Field& R) { return sim.residual(U, R); };
    auto ke = [&] {
        double e = 0.0;
        for (const State& c : sim.U) e += 0.5 * (c[1] * c[1] + c[2] * c[2] + c[4] * c[4]) / c[0];
        return e / sim.U.size();
    };
    double prev = ke(), t = 0.0;
    bool monotone = true;
    for (int k = 0; k < 80; ++k) {
        t += sim.scheme->step(sim.U, res, sim.dt_length, t, 1e9).dt;
        const double e = ke();
        monotone = monotone && e <= prev * (1.0 + 1e-12);
        prev = e;
    }
    std::printf("    80 steps to t = %.3f: KE %.6f (monotone decay: %s)\n", t, prev, monotone ? "yes" : "no");
    CHECK(monotone);
    CHECK(prev < 0.125 && prev > 0.11);
}

TEST(taylor_green_3d_initial_dissipation) {
    // At t = 0 the 3-D Taylor-Green kinetic energy decays at eps = nu <|omega|^2> = 0.75 nu
    const double mu = 0.01, t_end = 0.1;
    const SimParams visc = params_for("Taylor-Green Vortex 3D",
                                      {{"nx", "24"}, {"ny", "24"}, {"nz", "24"}, {"mu", "0.01"}, {"t_end", "0.1"}});
    const SimParams inv = params_for(
        "Taylor-Green Vortex 3D",
        {{"nx", "24"}, {"ny", "24"}, {"nz", "24"}, {"mu", "0.01"}, {"t_end", "0.1"}, {"use_viscous", "false"}});
    auto ke_mean = [](const Field& U) {
        double ke = 0.0;
        for (const State& c : U) ke += 0.5 * (c[1] * c[1] + c[2] * c[2] + c[4] * c[4]) / c[0];
        return ke / U.size();
    };
    const Simulation a = run_case(visc, 1 << 30), b = run_case(inv, 1 << 30);
    const double eps = (ke_mean(b.U) - ke_mean(a.U)) / t_end;
    std::printf("    physical dissipation %.5e vs exact 0.75 nu = %.5e (ratio %.4f); KE0 %.4f\n", eps, 0.75 * mu,
                eps / (0.75 * mu), ke_mean(a.initial_field()));
    CHECK(std::abs(eps / (0.75 * mu) - 1.0) < 0.05);
    CHECK(std::abs(ke_mean(a.initial_field()) - 0.125) < 2e-3);
}


TEST(positivity_fallback_is_exact_across_a_periodic_seam) {
    // Two jets move apart at +-20 (p = 0.4, rho = 1: vacuum forms at +-3.7) and meet again on the other side of the box, so WENO5-Z
    // loses positivity in the opening and the repair has to fire. Rolled by half the box the opening sits on the periodic seam instead
    // of in the interior: both copies of a seam face must take the first-order states, or the two runs differ (and mass is made).
    const int nx = 200, ny = 8, steps = 40;
    const SimParams sp = params_for("Taylor-Green Vortex", {{"nx", "200"}, {"ny", "8"}, {"reconstruction", "weno5"}, {"riemann_solver", "HLLC"},
                                                              {"time_scheme", "SSP Runge-Kutta 3"}, {"cfl", "0.3"}, {"use_viscous", "false"},
                                                              {"positivity_fallback", "true"}});
    Simulation s;
    s.setup(sp, false);
    Field U(nx * ny);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) U[j * nx + i] = s.fluid.prim_to_cons({1.0, i < nx / 2 ? 160.0 : -160.0, 0.0, 0.4});
    const auto run = [&](Field U0, long long* repairs) {
        Simulation sim;
        sim.setup(sp, false);
        sim.U = std::move(U0);
        const ResidualFn res = [&](const Field& Uin, Field& R) { return sim.residual(Uin, R); };
        const double md = std::min(sim.mesh.dx, sim.mesh.dy);
        double t = 0.0;
        for (int k = 0; k < steps; ++k) t += sim.scheme->step(sim.U, res, md, t, 1e9).dt;
        *repairs = sim.positivity_repairs();
        return sim.U;
    };
    long long ra = 0, rb = 0;
    const Field A = run(U, &ra);
    const Field B = run(roll(U, nx, ny, nx / 2, 0), &rb);
    const Field Ar = roll(A, nx, ny, nx / 2, 0);
    double diff = 0.0;
    for (size_t c = 0; c < B.size(); ++c)
        for (int q = 0; q < kNVar; ++q) diff = std::max(diff, std::abs(Ar[c][q] - B[c][q]) / (1.0 + std::abs(B[c][q])));
    std::printf("    repair passes: %lld (opening on the seam), %lld (opening inside); max rolled difference %.3e\n", ra, rb, diff);
    CHECK(ra > 0 && rb > 0);
    CHECK(diff < 1e-12);
}

TEST(positivity_fallback_extruded_3d_equals_2d) {
    // The jets of the seam test (vacuum opening, repair firing) in 2-D and extruded along a periodic z: every layer of the 3-D run must
    // be the 2-D run, bit for bit up to roundoff, and the 3-D run must repair too (the 3-D override of the faces is the code under test).
    // The jets are not symmetric (+80 / -64, p 0.40 / 0.45): with a symmetric pair of cells across the seam, roundoff alone decides which
    // of the two goes negative first, the two runs then repair different cells, and the comparison means nothing.
    const int nx = 100, ny = 8, nz = 3, steps = 25;
    const auto make = [&](bool three, const char* fb = "true") {
        std::vector<std::pair<const char*, const char*>> kv = {{"nx", "100"}, {"ny", "8"}, {"reconstruction", "weno5"}, {"riemann_solver", "HLLC"},
                                                                 {"time_scheme", "SSP Runge-Kutta 3"}, {"cfl", "0.3"}, {"use_viscous", "false"},
                                                                 {"positivity_fallback", fb}};
        if (three) {
            kv.push_back({"nz", "3"});
            kv.push_back({"Lz", "3.0e5"});   // deep cells: dz must not set the step
        }
        Params pr = baseline_defaults();
        pr.merge(get_test_case("Taylor-Green Vortex").defaults);
        pr.set("test_case", "Taylor-Green Vortex");
        pr.set("output_root", tmp_dir().string());
        for (const auto& e : kv) pr.set(e.first, e.second);
        return SimParams::from(pr);
    };
    const auto run = [&](const SimParams& sp, int layers, long long* repairs, double* md, int nsteps) {
        Simulation sim;
        sim.setup(sp, false);
        sim.U.resize(static_cast<size_t>(nx) * ny * layers);
        for (int k = 0; k < layers; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    sim.U[(static_cast<size_t>(k) * ny + j) * nx + i] = sim.fluid.prim_to_cons({1.0, i < nx / 2 ? 80.0 : -64.0, 0.0, i < nx / 2 ? 0.4 : 0.45, 0.0});
        const ResidualFn res = [&](const Field& Uin, Field& R) { return sim.residual(Uin, R); };
        if (layers == 1) *md = std::min(sim.mesh.dx, sim.mesh.dy);
        double t = 0.0;
        for (int k = 0; k < nsteps; ++k) t += sim.scheme->step(sim.U, res, *md, t, 1e9).dt;
        *repairs = sim.positivity_repairs();
        return sim.U;
    };
    long long r2 = 0, r3 = 0;
    double md = 0.0;
    {   // before any vacuum opens (key off, 5 steps) the two runs agree: the discrepancy, if any, is not the fallback's
        const Field A0 = run(make(false, "false"), 1, &r2, &md, 5);
        const Field B0 = run(make(true, "false"), nz, &r3, &md, 5);
        double d0 = 0.0;
        for (int k = 0; k < nz; ++k)
            for (int c = 0; c < nx * ny; ++c)
                for (int q = 0; q < 4; ++q) d0 = std::max(d0, std::abs(B0[static_cast<size_t>(k) * nx * ny + c][q] - A0[c][q]) / (1.0 + std::abs(A0[c][q])));
        std::printf("    without the key, 5 steps: max layer difference %.3e\n", d0);
        CHECK(d0 < 1e-10);
    }
    const Field A = run(make(false), 1, &r2, &md, steps);
    const Field B = run(make(true), nz, &r3, &md, steps);
    double diff = 0.0, wmax = 0.0;
    for (int k = 0; k < nz; ++k)
        for (int c = 0; c < nx * ny; ++c) {
            State s3 = B[static_cast<size_t>(k) * nx * ny + c];
            wmax = std::max(wmax, std::abs(s3[4]));
            s3[4] = 0.0;
            for (int q = 0; q < kNVar; ++q) diff = std::max(diff, std::abs(s3[q] - A[c][q]) / (1.0 + std::abs(A[c][q])));
        }
    std::printf("    repair passes: %lld (2-D), %lld (3-D); max layer difference %.3e, max |rho w| %.2e\n", r2, r3, diff, wmax);
    CHECK(r2 > 0 && r3 > 0);
    CHECK(diff < 1e-10);
    CHECK(wmax < 1e-12);
}

TEST(positivity_fallback_leaves_a_smooth_flow_untouched) {
    // Where no cell loses density or pressure the key must change nothing: smooth WENO runs with the fallback on and off give the same bits
    // and count no repair (2-D vortex and 3-D Taylor-Green, WENO5-Z).
    struct Case { const char* name; const char* n; const char* nz; };
    for (const Case& cs : {Case{"Isentropic Vortex", "48", "1"}, Case{"Taylor-Green Vortex 3D", "16", "16"}})
        for (const char* rec : {"weno5"}) {
            long long repairs = -1;
            const auto run = [&](const char* fb) {
                std::vector<std::pair<const char*, const char*>> kv = {{"nx", cs.n}, {"ny", cs.n}, {"nz", cs.nz}, {"reconstruction", rec},
                                                                         {"riemann_solver", "HLLC"}, {"time_scheme", "SSP Runge-Kutta 3"}, {"cfl", "0.4"},
                                                                         {"use_mpi", "false"}, {"positivity_fallback", fb}};
                Params pr = baseline_defaults();
                pr.merge(get_test_case(cs.name).defaults);
                pr.set("test_case", cs.name);
                pr.set("output_root", tmp_dir().string());
                for (const auto& e : kv) pr.set(e.first, e.second);
                Simulation sim;
                sim.setup(SimParams::from(pr), false);
                sim.U = sim.initial_field();
                const Field start = sim.U;
                const ResidualFn res = [&](const Field& Uin, Field& R) { return sim.residual(Uin, R); };
                double t = 0.0;
                for (int k = 0; k < 10; ++k) t += sim.scheme->step(sim.U, res, sim.dt_length, t, 1e9).dt;
                CHECK(sim.U != start);   // the run did something
                if (std::string(fb) == "true") repairs = sim.positivity_repairs();
                return sim.U;
            };
            const Field off = run("false"), on = run("true");
            CHECK(repairs == 0);
            CHECK(off == on);
        }
}
