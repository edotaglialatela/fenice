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
    for (const State& c : U) ke += 0.5 * (c[1] * c[1] + c[2] * c[2]) / c[0];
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

TEST(muscl_hancock_vortex_convergence) {
    // The same smooth advection with the one-residual predictor-corrector: second order, and an error of the size of SSP-RK2's
    const double e20 = vortex_density_error(20, 1.0, "MUSCL-Hancock"), e40 = vortex_density_error(40, 1.0, "MUSCL-Hancock"),
                 e80 = vortex_density_error(80, 1.0, "MUSCL-Hancock");
    const double r80 = vortex_density_error(80, 1.0);
    const double o1 = std::log2(e20 / e40), o2 = std::log2(e40 / e80);
    std::printf("    Hancock L1 density errors %.3e %.3e %.3e, orders %.2f %.2f; SSP-RK2 at 80: %.3e\n", e20, e40, e80, o1, o2, r80);
    CHECK(o2 > 1.7);
    CHECK(e80 < 2.0 * r80);
}

TEST(muscl_hancock_periodic_translation_invariance) {
    // The seam faces carry two copies of a predicted state: shifting the field by whole cells must still shift the solution exactly
    const int nx = 16, ny = 12, sx = 5, sy = 3;
    const SimParams sp = params_for("Taylor-Green Vortex",
                                    {{"nx", "16"}, {"ny", "12"}, {"reconstruction", "muscl"}, {"time_scheme", "MUSCL-Hancock"},
                                     {"use_viscous", "true"}, {"mu", "0.05"}});
    Simulation s;
    s.setup(sp, false);
    Field U(nx * ny);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const double x = 2 * kPi * (i + 0.5) / nx, y = 2 * kPi * (j + 0.5) / ny;
            U[j * nx + i] = s.fluid.prim_to_cons({1.0 + 0.1 * std::sin(x + 0.3) * std::cos(y), 0.3 * std::sin(y + 1.0),
                                                  0.2 * std::cos(x - 0.5) + 0.1 * std::sin(2 * y), 100.0 + 2.0 * std::cos(x + y)});
        }
    const Field A = run_to(sp, U, 1e9, 6);
    const Field B = run_to(sp, roll(U, nx, ny, sx, sy), 1e9, 6);
    const Field Ar = roll(A, nx, ny, sx, sy);
    double diff = 0.0;
    for (size_t c = 0; c < B.size(); ++c)
        for (int q = 0; q < kNVar; ++q) diff = std::max(diff, std::abs(Ar[c][q] - B[c][q]) / (1.0 + std::abs(B[c][q])));
    std::printf("    max shifted difference %.3e\n", diff);
    CHECK(diff < 1e-13);
}

TEST(muscl_hancock_resume_equals_the_uninterrupted_run_bit_for_bit) {
    // The step is taken from the previous step's wave speed: a checkpoint carries it, so a resumed run takes the steps of the original
    const auto root = tmp_dir() / "hancock_resume";
    std::filesystem::remove_all(root);
    const std::string rs = root.string();
    const auto make = [&](bool resume) {
        return params_for("Taylor-Green Vortex", {{"nx", "24"}, {"ny", "20"}, {"reconstruction", "muscl"}, {"time_scheme", "MUSCL-Hancock"},
                                                  {"use_viscous", "true"}, {"mu", "0.05"}, {"resume", resume ? "true" : "false"},
                                                  {"output_root", rs.c_str()}});
    };
    const auto advance = [](Simulation& s, int from, int to) {
        const ResidualFn res = [&](const Field& U, Field& R) { return s.residual(U, R); };
        for (int k = from; k < to; ++k) s.t += s.scheme->step(s.U, res, s.dt_length, s.t, 1e9).dt;
    };
    Simulation a;
    a.setup(make(false), false);
    a.initialize_field();
    advance(a, 0, 12);
    Simulation b;
    b.setup(make(false), false);
    b.initialize_field();
    advance(b, 0, 5);
    b.save_checkpoint(5);
    CHECK(read_npz(b.checkpoint_path()).count("S") == 1);
    Simulation c;
    c.setup(make(true), false);
    c.initialize_field();
    CHECK(c.start_step == 5 && c.t == b.t && c.U == b.U);
    advance(c, 5, 12);
    CHECK(c.t == a.t);
    CHECK(c.U == a.U);
}

TEST(muscl_hancock_predictor_kernel) {
    // One cell of a 4 x 3 mesh: the four states move by half_dt * (dFx / dx + dFy / dy); an inadmissible result is left as it was
    const EOS eos = EOS::ideal(1.4);
    const MusclReconstruction mu(eos, Limiter::Minmod);
    const Mesh m = generate_cartesian_mesh(4.0, 3.0, 4, 3);   // dx = dy = 1
    const State a = eos.prim_to_cons({1.0, 0.5, -0.25, 1.0, 0.0}), b = eos.prim_to_cons({1.2, 5.0, -0.2, 1.3, 0.0});
    Field UL(m.num_faces(), a), UR(m.num_faces(), a);
    const int i = 1, j = 1, xl = j * 5 + i, xr = xl + 1, yb = m.yface(i, j), yt = m.yface(i, j + 1);
    UR[xl] = a;
    UL[xr] = b;
    UR[yb] = a;
    UL[yt] = b;
    const Field UL0 = UL, UR0 = UR;
    const double h = 1e-3;
    CHECK(mu.hancock_predict(UL, UR, m, h, false, false) == 0);
    // the right x state: F_x(b) - F_x(a) and F_y(b) - F_y(a) of this cell, by hand
    const auto fx = [&](const State& U) {
        const State W = eos.cons_to_prim(U);
        return State{U[0] * W[1], U[1] * W[1] + W[3], U[2] * W[1], (U[3] + W[3]) * W[1], 0.0};
    };
    const auto fy = [&](const State& U) {
        const State W = eos.cons_to_prim(U);
        return State{U[0] * W[2], U[1] * W[2], U[2] * W[2] + W[3], (U[3] + W[3]) * W[2], 0.0};
    };
    for (int q = 0; q < kNVar; ++q) {
        const double d = h * ((fx(b)[q] - fx(a)[q]) + (fy(b)[q] - fy(a)[q]));
        CHECK_NEAR(UL[xr][q], UL0[xr][q] - d, 1e-14);
        CHECK_NEAR(UR[xl][q], UR0[xl][q] - d, 1e-14);
        CHECK_NEAR(UL[yt][q], UL0[yt][q] - d, 1e-14);
        CHECK_NEAR(UR[yb][q], UR0[yb][q] - d, 1e-14);
    }
    // a huge step takes the density of every state of the cell below zero: all four stay as they were
    UL = UL0;
    UR = UR0;
    CHECK(mu.hancock_predict(UL, UR, m, 50.0, false, false) == 4);
    for (int f : {xr, yt}) CHECK(UL[f] == UL0[f]);
    for (int f : {xl, yb}) CHECK(UR[f] == UR0[f]);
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

TEST(muscl_hancock_conserves_mass_and_energy_in_a_closed_box) {
    // The ghost side of a wall face is made of the predicted state of the cell next to it, so the flux through the wall is its pressure alone.
    // A wall ghost built from the unpredicted cell leaked 4.5e-4 of the mass of a Sod tube by t = 0.2.
    for (const int nz : {1, 4})
        for (const char* bo : {"1", "2"}) {
            std::vector<std::pair<const char*, const char*>> ov = {{"nx", "40"}, {"ny", "8"}, {"bc_xmin", "wall"}, {"bc_xmax", "wall"},
                                                                  {"bc_ymin", "wall"}, {"bc_ymax", "wall"}, {"boundary_order", bo},
                                                                  {"reconstruction", "muscl"}, {"time_scheme", "MUSCL-Hancock"}};
            if (nz > 1) {
                ov.push_back({"nz", "4"});
                ov.push_back({"Lz", "0.4"});
                ov.push_back({"bc_zmin", "wall"});
                ov.push_back({"bc_zmax", "wall"});
            }
            Params pr = baseline_defaults();
            pr.merge(get_test_case("Sod Shock Tube").defaults);
            pr.set("test_case", "Sod Shock Tube");
            pr.set("output_root", tmp_dir().string());
            for (const auto& kv : ov) pr.set(kv.first, kv.second);
            const SimParams sp = SimParams::from(pr);
            const Simulation a = run_case(sp, 0), b = run_case(sp, 40);
            for (int q : {0, 3}) {
                double ta = 0.0, tb = 0.0;
                for (size_t c = 0; c < a.U.size(); ++c) {
                    ta += a.U[c][q];
                    tb += b.U[c][q];
                }
                std::printf("    nz %d boundary_order %s, variable %d: relative change %.2e\n", nz, bo, q, (tb - ta) / ta);
                CHECK(std::abs(tb - ta) < 1e-12 * std::abs(ta));
            }
        }
}

TEST(muscl_hancock_3d_invariances) {
    const std::vector<std::pair<const char*, const char*>> hancock = {{"reconstruction", "muscl"}, {"time_scheme", "MUSCL-Hancock"}};
    // a 2-D case extruded along a periodic z gives the 2-D solution in every layer (viscous, walls, immersed body)
    struct Case {
        const char* name;
        std::vector<std::pair<const char*, const char*>> ov;
        int steps;
    };
    const std::vector<Case> cases = {
        {"Sod Shock Tube", {{"nx", "40"}, {"ny", "4"}}, 15},
        {"Lid Driven Cavity", {{"nx", "12"}, {"ny", "12"}}, 20},
        {"IBM Flow over Cylinder", {{"nx", "40"}, {"ny", "20"}, {"use_mpi", "false"}}, 10},
        {"IBM Supersonic Flow over Cylinder", {{"nx", "40"}, {"ny", "40"}, {"use_mpi", "false"}}, 10},
        {"Isentropic Vortex", {{"nx", "20"}, {"ny", "20"}}, 10},
    };
    for (const Case& c : cases) {
        Params p2 = baseline_defaults();
        p2.merge(get_test_case(c.name).defaults);
        p2.set("test_case", c.name);
        p2.set("output_root", tmp_dir().string());
        for (const auto& kv : c.ov) p2.set(kv.first, kv.second);
        for (const auto& kv : hancock) p2.set(kv.first, kv.second);
        Params p3 = p2;
        p3.set("nz", "3");
        p3.set("Lz", "3.0e5");
        const Simulation a = run_case(SimParams::from(p2), c.steps);
        const Simulation b = run_case(SimParams::from(p3), c.steps, a.dt_length);
        const bool body = std::string(c.name).rfind("IBM", 0) == 0;   // the 3-D wall: every layer equals the first (see extrusion_matches_2d)
        double diff = 0.0, wmax = 0.0;
        for (int k = 0; k < 3; ++k)
            for (int c2 = 0; c2 < a.mesh.num_cells(); ++c2) {
                State s3 = b.U[k * a.mesh.num_cells() + c2];
                const bool same = s3 == b.U[c2];
                wmax = std::max(wmax, std::abs(s3[4]));
                s3[4] = 0.0;
                diff = std::max(diff, body ? (same ? 0.0 : 1.0) : rel_diff(s3, a.U[c2]));
            }
        std::printf("    %-24s extruded vs %s: max rel diff %.2e, max |rho w| %.2e\n", c.name, body ? "its first layer" : "2-D", diff, wmax);
        CHECK(diff < 1e-10);
        CHECK(wmax < 1e-12);
    }
    // relabelling the axes and shifting a periodic box
    {
        const int n = 10;
        const SimParams sp = params_for("Taylor-Green Vortex 3D", {{"nx", "10"}, {"ny", "10"}, {"nz", "10"}, {"mu", "0.05"},
                                                                   {"reconstruction", "muscl"}, {"time_scheme", "MUSCL-Hancock"}});
        Simulation s;
        s.setup(sp, false);
        const Mesh& m = s.mesh;
        Field A0(m.num_cells()), B0(m.num_cells());
        const auto rot = [](const State& a) { return State{a[0], a[2], a[4], a[3], a[1]}; };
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
    {
        const int nx = 12, ny = 10, nz = 8, sx = 5, sy = 3, sz = 2;
        const SimParams sp = params_for("Taylor-Green Vortex 3D", {{"nx", "12"}, {"ny", "10"}, {"nz", "8"}, {"mu", "0.05"},
                                                                   {"reconstruction", "muscl"}, {"time_scheme", "MUSCL-Hancock"}});
        Simulation s;
        s.setup(sp, false);
        const Mesh& m = s.mesh;
        Field U(m.num_cells());
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) U[m.cell(i, j, k)] = smooth_3d(s.fluid, m.xc(i), m.yc(j), m.zc(k));
        const auto shift = [&](const Field& F) {
            Field out(F.size());
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) out[m.cell((i + sx) % nx, (j + sy) % ny, (k + sz) % nz)] = F[m.cell(i, j, k)];
            return out;
        };
        const Field A = shift(run_field_3d(sp, U, 6)), B = run_field_3d(sp, shift(U), 6);
        double diff = 0.0;
        for (size_t q = 0; q < A.size(); ++q) diff = std::max(diff, rel_diff(A[q], B[q]));
        std::printf("    max shifted difference %.3e\n", diff);
        CHECK(diff < 1e-13);
    }
    // a uniform flow stays uniform (transmissive faces on every side)
    {
        const SimParams sp = params_for("Taylor-Green Vortex 3D", {{"nx", "6"}, {"ny", "5"}, {"nz", "4"}, {"use_viscous", "true"},
                                                                   {"reconstruction", "muscl"}, {"time_scheme", "MUSCL-Hancock"},
                                                                   {"bc_xmin", "transmissive"}, {"bc_xmax", "transmissive"},
                                                                   {"bc_ymin", "transmissive"}, {"bc_ymax", "transmissive"},
                                                                   {"bc_zmin", "transmissive"}, {"bc_zmax", "transmissive"}});
        Simulation sim;
        sim.setup(sp, false);
        const State u = sim.fluid.prim_to_cons({1.3, 0.4, -0.2, 2.0, 0.3});
        const Field U(sim.mesh.num_cells(), u);
        const Field A = run_field_3d(sp, U, 5);
        double diff = 0.0;
        for (const State& a : A) diff = std::max(diff, rel_diff(a, u));
        CHECK(diff < 1e-12);
    }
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
        for (int i = 0; i < nx; ++i) U[j * nx + i] = s.fluid.prim_to_cons({1.0, i < nx / 2 ? 20.0 : -20.0, 0.0, 0.4});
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
    // The jets are not symmetric (+20 / -16, p 0.40 / 0.45): with a symmetric pair of cells across the seam, roundoff alone decides which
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
                    sim.U[(static_cast<size_t>(k) * ny + j) * nx + i] = sim.fluid.prim_to_cons({1.0, i < nx / 2 ? 20.0 : -16.0, 0.0, i < nx / 2 ? 0.4 : 0.45, 0.0});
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
    // and count no repair (2-D vortex and 3-D Taylor-Green, WENO3-Z and WENO5-Z).
    struct Case { const char* name; const char* n; const char* nz; };
    for (const Case& cs : {Case{"Isentropic Vortex", "48", "1"}, Case{"Taylor-Green Vortex 3D", "16", "16"}})
        for (const char* rec : {"weno3", "weno5"}) {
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
