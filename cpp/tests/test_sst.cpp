// The k-omega SST model (Sst.hpp, CellSst.cpp): formulas, fluxes, wall model, order of accuracy.
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_amr_common.hpp"
#include "fake_hub.hpp"

#include "fv/CellParallel.hpp"

#include <mutex>
#include <thread>

namespace {

constexpr double kPi2 = 6.283185307179586;

// The model written out again from its publication (Menter 1994, production from the vorticity limited to 20 times the destruction):
// everything as one expression per quantity, to compare SstModel::evaluate with.
struct Written {
    double f1, mut, gk, gw, sk, sw;
};
Written written(double rho, double k, double w, double d, double om, double grad, double mu) {
    const double nu = mu / rho;
    const double cd = std::max(2 * rho * 0.856 / w * grad, 1e-20);
    const double arg1 = std::min(std::max(std::sqrt(k) / (0.09 * w * d), 500 * nu / (d * d * w)), 4 * rho * 0.856 * k / (cd * d * d));
    const double arg2 = std::max(2 * std::sqrt(k) / (0.09 * w * d), 500 * nu / (d * d * w));
    Written r;
    r.f1 = std::tanh(std::pow(arg1, 4));
    const double f2 = std::tanh(std::pow(arg2, 2)), f = r.f1;
    r.mut = rho * 0.31 * k / std::max(0.31 * w, om * f2);
    r.gk = mu + (f * 0.85 + (1 - f) * 1.0) * r.mut;
    r.gw = mu + (f * 0.5 + (1 - f) * 0.856) * r.mut;
    const double g1 = 0.075 / 0.09 - 0.5 * 0.41 * 0.41 / 0.3, g2 = 0.0828 / 0.09 - 0.856 * 0.41 * 0.41 / 0.3;
    r.sk = std::min(r.mut * om * om, 20 * 0.09 * rho * k * w) - 0.09 * rho * k * w;
    r.sw = (f * g1 + (1 - f) * g2) * rho * om * om - (f * 0.075 + (1 - f) * 0.0828) * rho * w * w + 2 * (1 - f) * rho * 0.856 / w * grad;
    return r;
}

bool close(double a, double b, double tol) { return std::abs(a - b) <= tol * (std::abs(a) + std::abs(b)) + 1e-300; }

// A mesh (uniform to begin with) with an engine that runs the model: the states of a smooth flow, k and omega from functions of the leaf centre.
struct SstRig {
    ParityRig rig;
    SstModel model;
    CellMesh& m;
    CellFluxEngine& e;
    explicit SstRig(std::initializer_list<std::pair<const char*, const char*>> kv, int max_level = 0) : rig(kv, max_level), m(*rig.cm), e(fresh(rig)) {
        model.mu = rig.sim.p.mu;
        model.set_free_stream(0.73, 1.2, 0.05, 10.0);
        rig.ph.sst = &model;
        if (rig.sim.p.use_ibm) {
            rig.sim.fill_body_physics(rig.ph);
            rig.ph.ibm_slip = rig.ph.cut_options.slide = true;
            rig.ph.ibm_velocity = rig.sim.cell_physics.ibm_velocity;   // (a moving body)
        }
        e.set_physics(rig.ph);
        e.build(m);
    }
    // A new engine for the rig: the one it has made its wall without the options set here.
    static CellFluxEngine& fresh(ParityRig& r) {
        r.eng = std::make_unique<CellFluxEngine>(r.sim.fluid, r.sim.riemann, r.sim.muscl.get(), r.sim.boundaries);
        return *r.eng;
    }
    // The part of a leaf that is fluid.
    double fluid(int c) const { return e.has_body() ? e.fluid_fraction(m, c) : 1.0; }
    template <class K, class W>
    void fill(const K& k, const W& w) {
        m.T.assign(m.U.size(), State{});
        for (int c = 0; c < m.num_leaves(); ++c) {
            m.T[c][0] = m.U[c][0] * k(m.xc(c), m.yc(c));
            m.T[c][1] = m.U[c][0] * w(m.xc(c), m.yc(c));
        }
    }
};

}   // namespace

TEST(sst_model_equals_the_published_formulas) {
    SstModel s;
    s.mu = 1e-4;
    int blend = 0, limited = 0, capped = 0;
    for (int i = 0; i < 4000; ++i) {
        const auto r = [&](int q) { return 0.5 + 0.5 * std::sin(12.9898 * i + 78.233 * q + 0.37 * i * q); };
        const double rho = 0.5 + r(1), k = std::pow(10.0, -4 + 4 * r(2)), w = std::pow(10.0, -1 + 4 * r(3)), d = std::pow(10.0, -3 + 3 * r(4));
        const double om = std::pow(10.0, -1 + 4 * r(5)), grad = (r(6) - 0.5) * k * w * 100;
        const SstModel::Point p = s.evaluate(rho, k, w, d, om, grad);
        const Written q = written(rho, k, w, d, om, grad, s.mu);
        CHECK(close(p.f1, q.f1, 1e-10) && close(p.mu_t, q.mut, 1e-12) && close(p.gk, q.gk, 1e-12) && close(p.gw, q.gw, 1e-12));
        const double scale = rho * om * om + rho * w * w + std::abs(rho / w * grad);
        CHECK(std::abs(p.sk - q.sk) <= 1e-11 * (q.mut * om * om + rho * k * w) && std::abs(p.sw - q.sw) <= 1e-11 * scale);
        CHECK(p.jk > 0.0 && p.jw > 0.0);
        blend += p.f1 > 0.05 && p.f1 < 0.95;
        limited += p.mu_t < 0.99 * rho * k / w;
        capped += p.mu_t * om * om > 20 * 0.09 * rho * k * w;
    }
    CHECK(blend > 100 && limited > 100 && capped > 100);   // every branch was met
}

TEST(sst_uniform_k_follows_the_density_and_zero_k_is_laminar) {
    for (const char* rec : {"none", "muscl", "weno5"}) {
        SstRig s({{"nx", "24"}, {"ny", "20"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_ymin", "periodic"}, {"bc_ymax", "periodic"},
                  {"use_viscous", "true"}, {"mu", "0.01"}, {"reconstruction", rec}});
        s.fill([](double, double) { return 0.3; }, [](double, double) { return 7.0; });
        Field R, L;
        s.e.residual(s.m, s.m.U, R);
        double worst = 0.0, size = 0.0;
        for (int c = 0; c < s.m.num_leaves(); ++c) {
            worst = std::max({worst, std::abs(s.e.sst_residual()[c][0] - 0.3 * R[c][0]) / 0.3, std::abs(s.e.sst_residual()[c][1] - 7.0 * R[c][0]) / 7.0});
            size = std::max(size, std::abs(R[c][0]));
            CHECK(s.e.sst_residual()[c][2] == R[c][0]);
        }
        CHECK(size > 0.1 && worst < 1e-12 * size);
        // no k, no eddy viscosity: the residual and the speed of a run without the model, bit for bit
        s.fill([](double, double) { return 0.0; }, [](double, double) { return 7.0; });
        const double with = s.e.residual(s.m, s.m.U, R);
        s.rig.ph.sst = nullptr;
        s.e.set_physics(s.rig.ph);
        s.e.build(s.m);
        const double without = s.e.residual(s.m, s.m.U, L);
        CHECK(with == without && bits_equal(R, L));
    }
}

TEST(sst_walls_on_every_side_are_the_same_wall) {
    // the wall below, an inlet on the left; then the picture mirrored, and turned over the diagonal
    const auto k = [](double x, double y) { return 0.05 * (1.2 + std::sin(3 * x) * std::cos(2 * y)); };
    const auto w = [](double x, double y) { return 9.0 * (1.3 + std::cos(2 * x) * std::sin(4 * y)); };
    const int nx = 12, ny = 10;
    SstRig a({{"nx", "12"}, {"ny", "10"}, {"Lx", "1.2"}, {"Ly", "1.0"}, {"bc_xmin", "vel_inlet"}, {"bc_xmax", "outlet"}, {"bc_ymin", "no_slip"}, {"bc_ymax", "wall"},
              {"use_viscous", "true"}, {"mu", "0.001"}, {"reconstruction", "muscl"}, {"u_in", "0.7"}, {"v_in", "0.2"}});
    SstRig b({{"nx", "12"}, {"ny", "10"}, {"Lx", "1.2"}, {"Ly", "1.0"}, {"bc_xmin", "vel_inlet"}, {"bc_xmax", "outlet"}, {"bc_ymin", "wall"}, {"bc_ymax", "no_slip"},
              {"use_viscous", "true"}, {"mu", "0.001"}, {"reconstruction", "muscl"}, {"u_in", "0.7"}, {"v_in", "-0.2"}});
    SstRig d({{"nx", "10"}, {"ny", "12"}, {"Lx", "1.0"}, {"Ly", "1.2"}, {"bc_ymin", "vel_inlet"}, {"bc_ymax", "outlet"}, {"bc_xmin", "no_slip"}, {"bc_xmax", "wall"},
              {"use_viscous", "true"}, {"mu", "0.001"}, {"reconstruction", "muscl"}, {"u_in", "0.2"}, {"v_in", "0.7"}});
    const auto at = [](const CellMesh& m, int i, int j) {
        for (int c = 0; c < m.num_leaves(); ++c)
            if (m.ci[c] == i && m.cj[c] == j) return c;
        return -1;
    };
    a.fill(k, w);
    b.fill(k, w);
    d.fill(k, w);
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j) {
            const int c = at(a.m, i, j), cb = at(b.m, i, ny - 1 - j), cd = at(d.m, j, i);
            const State U = a.m.U[c];
            b.m.U[cb] = {U[0], U[1], -U[2], U[3], U[4]};
            d.m.U[cd] = {U[0], U[2], U[1], U[3], U[4]};
            b.m.T[cb] = d.m.T[cd] = a.m.T[c];
        }
    Field Ra, Rb, Rd;
    for (SstRig* r : {&a, &b, &d}) r->e.sst_limit(r->m, r->m.U, 0);
    const double sa = a.e.residual(a.m, a.m.U, Ra), sb = b.e.residual(b.m, b.m.U, Rb), sd = d.e.residual(d.m, d.m.U, Rd);
    CHECK(close(sa, sb, 1e-12) && close(sa, sd, 1e-12));
    double size[7] = {}, worst = 0.0;
    for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < nx; ++i)
            for (int j = 0; j < ny; ++j) {
                const int c = at(a.m, i, j), cb = at(b.m, i, ny - 1 - j), cd = at(d.m, j, i);
                const double A[7] = {Ra[c][0], Ra[c][1], Ra[c][2], Ra[c][3], a.m.T[c][1], a.e.sst_residual()[c][0], a.e.sst_residual()[c][1]};
                const double B[7] = {Rb[cb][0], Rb[cb][1], -Rb[cb][2], Rb[cb][3], b.m.T[cb][1], b.e.sst_residual()[cb][0], b.e.sst_residual()[cb][1]};
                const double D[7] = {Rd[cd][0], Rd[cd][2], Rd[cd][1], Rd[cd][3], d.m.T[cd][1], d.e.sst_residual()[cd][0], d.e.sst_residual()[cd][1]};
                // (the flow of the cells where the inlet meets a wall is not the same turned over, with or without the model: the ghost corners
                // follow the x sides first)
                const bool corner = i == 0 && (j == 0 || j == ny - 1);
                for (int q = 0; q < 7; ++q) {
                    if (pass == 0) size[q] = std::max(size[q], std::abs(A[q]));
                    else worst = std::max({worst, std::abs(A[q] - B[q]) / size[q], corner && q < 4 ? 0.0 : std::abs(A[q] - D[q]) / size[q]});
                }
            }
    CHECK(worst < 1e-12);
    // the shear is the wall law's from the third cell, and omega below that cell the formula's
    const int c0 = at(a.m, 5, 0), c1 = at(a.m, 5, 1), c2 = at(a.m, 5, 2);
    const State W = a.rig.sim.fluid.cons_to_prim(a.m.U[c2]);
    const double h = 0.1, tau = CutWall3::equilibrium_shear(std::abs(W[1]), 2.5 * h, W[0], W[3] / W[0], 0.001, 1.4 / 0.4, a.rig.sim.p.pr);
    bool found = false;
    for (const auto& [leaf, sample] : a.e.sst_wall_samples(a.m, a.m.U)) {
        if (leaf != c0) continue;
        found = true;
        CHECK_NEAR(sample.tau, tau, 1e-12 * tau);
        const int cells[2] = {c0, c1};
        for (int q = 0; q < 2; ++q) {
            const double y = (q + 0.5) * h, nu = 0.001 / a.m.U[cells[q]][0];
            const double u = std::max(std::sqrt(tau / sample.rho), 0.5 * std::sqrt(0.3 * a.m.T[cells[q]][0] / a.m.U[cells[q]][0]));   // (or half the velocity k has in a layer in equilibrium)
            const double want = std::hypot(6 * nu / (0.075 * y * y), u / (0.3 * 0.41 * y));
            CHECK_NEAR(a.m.T[cells[q]][1] / a.m.U[cells[q]][0], want, 1e-12 * want);
        }
    }
    CHECK(found);
}

TEST(sst_eddy_viscosity_is_bounded_at_any_density) {
    for (const double rho : {0.2, 5.0}) {
        SstRig s({{"nx", "8"}, {"ny", "8"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_ymin", "periodic"}, {"bc_ymax", "periodic"},
                  {"use_viscous", "true"}, {"mu", "1e-4"}, {"reconstruction", "muscl"}});
        for (State& U : s.m.U) U = s.rig.sim.fluid.prim_to_cons({rho, 0.3, 0.2, 2.0, 0.0});
        s.fill([](double, double) { return 50.0; }, [](double, double) { return 1e-6; });
        s.e.sst_limit(s.m, s.m.U, 0);
        Field R;
        s.e.residual(s.m, s.m.U, R);
        for (int c = 0; c < s.m.num_leaves(); ++c) CHECK_NEAR(s.e.sst_point(c).mu_t, 1e5 * 1e-4, 1e-9);
    }
}

TEST(sst_shear_along_a_wall_is_carried_as_shear) {
    // a flow with a linear velocity along the wall and a uniform normal one through its cells, beside no-slip sides: the momentum balance of the
    // first cells is that of the cells inside (no trace of a velocity that goes to zero at the wall), with MUSCL and WENO5-Z. The shear of the
    // wall itself acts on the first row alone, left out here.
    for (const char* rec : {"muscl", "weno5"}) {
        SstRig s({{"nx", "12"}, {"ny", "12"}, {"Lx", "1.2"}, {"Ly", "1.2"}, {"bc_xmin", "transmissive"}, {"bc_xmax", "transmissive"}, {"bc_ymin", "no_slip"},
                  {"bc_ymax", "no_slip"}, {"use_viscous", "true"}, {"mu", "0.01"}, {"reconstruction", rec}, {"boundary_order", "2"}});
        for (int c = 0; c < s.m.num_leaves(); ++c) s.m.U[c] = s.rig.sim.fluid.prim_to_cons({1.0, 1.0 + 0.5 * s.m.yc(c), 0.1, 2.0, 0.0});
        s.fill([](double, double) { return 0.0; }, [](double, double) { return 5.0; });
        Field R;
        s.e.residual(s.m, s.m.U, R);
        // rows 1 to 10: no flux through the wall enters; d(rho u v)/dy = 0.1 * 0.5, all gradients constant: the same in every one
        double worst = 0.0;
        for (int c = 0; c < s.m.num_leaves(); ++c)
            if (s.m.cj[c] > 0 && s.m.cj[c] < 11) worst = std::max(worst, std::abs(R[c][1] + 0.05));
        CHECK(worst < 1e-3 * 0.05);
        // the shear on an inlet or outlet face beside a wall is that of the faces inside: no difference along the first row
        double row[12] = {};
        for (int c = 0; c < s.m.num_leaves(); ++c)
            if (s.m.cj[c] == 0) row[s.m.ci[c]] = R[c][2];
        CHECK(std::abs(row[0] - row[5]) < 1e-10 && std::abs(row[11] - row[5]) < 1e-10);
        if (worst >= 1e-3 * 0.05) std::printf("    %s: %.3e against 0.05\n", rec, worst);
    }
}

TEST(sst_steady_state_does_not_depend_on_the_time_step) {
    // a uniform flow whose destruction a source balances stays as it is, however long the step is against the destruction's time
    SstRig s({{"nx", "8"}, {"ny", "8"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_ymin", "periodic"}, {"bc_ymax", "periodic"},
              {"use_viscous", "true"}, {"mu", "1e-4"}, {"reconstruction", "muscl"}});
    for (State& U : s.m.U) U = s.rig.sim.fluid.prim_to_cons({1.1, 0.3, 0.2, 2.0, 0.0});
    s.fill([](double, double) { return 0.02; }, [](double, double) { return 500.0; });
    s.model.source = [](double, double, double, double* out) {
        out[0] = 0.09 * 1.1 * 0.02 * 500.0;
        out[1] = 0.0828 * 1.1 * 500.0 * 500.0;   // (no wall: the outer constants)
    };
    std::unique_ptr<TimeScheme> ts = make_time_scheme(TimeSchemeType::SSPRK3, 0.5);
    CellAdvance adv(s.m, s.e, *ts);
    const double dt = 0.02;   // 0.02 * 0.0828 * 500 = 0.8
    for (int n = 0; n < 5; ++n) adv.step(dt, n * dt);
    for (int c = 0; c < s.m.num_leaves(); ++c) {
        CHECK_NEAR(s.m.T[c][0], 1.1 * 0.02, 1e-13);
        CHECK_NEAR(s.m.T[c][1], 1.1 * 500.0, 1e-9);
    }
}

namespace {

// A smooth flow with k and omega, exact with the sources of its equations. The wall distance is prescribed so that F1 lies between 0 and 1;
// every maximum and minimum of the model stays on one side.
struct Exact {
    static constexpr double mu = 1e-4, pr = 0.72, gam = 1.4, d = 0.45;
    // rho, u, v, p, k, omega
    static std::array<double, 6> q(double x, double y) {
        const double X = kPi2 * x, Y = kPi2 * y;
        return {1.0 + 0.1 * std::sin(X + 0.3) * std::cos(Y), 1.0 + 0.2 * std::sin(Y + 0.4) + 0.1 * std::cos(X), 0.5 + 0.2 * std::cos(X + 0.2) + 0.1 * std::sin(Y),
                2.0 + 0.2 * std::cos(X) * std::sin(Y + 0.5), 0.1 * (1.0 + 0.2 * std::sin(X) * std::sin(Y + 0.1)), 10.0 * (1.0 + 0.2 * std::cos(X + 0.7) * std::cos(Y))};
    }
    static constexpr double e = 4e-3;   // step of the sixth-order differences below: their error is far below the solver's
    template <class F>
    static double diff(const F& f) {
        return (45.0 * (f(e) - f(-e)) - 9.0 * (f(2 * e) - f(-2 * e)) + (f(3 * e) - f(-3 * e))) / (60.0 * e);
    }
    struct Local {
        std::array<double, 6> q;
        double gx[7], gy[7];   // gradients of q and (6) of T = p / rho
        Written model;
        double om;
    };
    static Local local(double x, double y) {
        Local l;
        l.q = q(x, y);
        const auto comp = [](const std::array<double, 6>& a, int i) { return i < 6 ? a[static_cast<size_t>(i)] : a[3] / a[0]; };
        for (int i = 0; i < 7; ++i) {
            l.gx[i] = diff([&](double s) { return comp(q(x + s, y), i); });
            l.gy[i] = diff([&](double s) { return comp(q(x, y + s), i); });
        }
        l.om = std::abs(l.gx[2] - l.gy[1]);
        l.model = written(l.q[0], l.q[4], l.q[5], d, l.om, l.gx[4] * l.gx[5] + l.gy[4] * l.gy[5], mu);
        return l;
    }
    // Flux number `eq` (rho, rho u, rho v, rho E, rho k, rho omega) along the axis.
    static double flux(int eq, int axis, double x, double y) {
        const Local l = local(x, y);
        const auto& [rho, u, v, p, k, w] = l.q;
        const double un = axis == 0 ? u : v, m = mu + l.model.mut, *g = axis == 0 ? l.gx : l.gy;
        const double div = l.gx[1] + l.gy[2], txx = m * (2 * l.gx[1] - 2.0 / 3 * div), tyy = m * (2 * l.gy[2] - 2.0 / 3 * div), txy = m * (l.gy[1] + l.gx[2]);
        const double tx = axis == 0 ? txx : txy, ty = axis == 0 ? txy : tyy, cp = gam / (gam - 1);
        switch (eq) {
        case 0: return rho * un;
        case 1: return rho * u * un + (axis == 0 ? p : 0.0) - tx;
        case 2: return rho * v * un + (axis == 1 ? p : 0.0) - ty;
        case 3: return (cp * p + 0.5 * rho * (u * u + v * v)) * un - tx * u - ty * v - cp * (mu / pr + l.model.mut / 0.9) * g[6];
        case 4: return rho * k * un - l.model.gk * g[4];
        default: return rho * w * un - l.model.gw * g[5];
        }
    }
    static std::array<double, 6> source(double x, double y) {
        std::array<double, 6> s;
        for (int eq = 0; eq < 6; ++eq)
            s[static_cast<size_t>(eq)] = diff([&](double t) { return flux(eq, 0, x + t, y); }) + diff([&](double t) { return flux(eq, 1, x, y + t); });
        const Local l = local(x, y);
        s[4] -= l.model.sk;
        s[5] -= l.model.sw;
        return s;
    }
};

}   // namespace

namespace {

// The error of rho, k and omega (relative; the mean over the area, then the root of the mean square) after a run of the solution above on n x n cells, with a patch in the middle one
// level finer if `patch`; widens f_low .. f_high by the F1 met.
std::array<double, 6> manufactured_error(int n, bool patch, double& f_low, double& f_high) {
    const std::string cells = std::to_string(n);
    SstRig s({{"nx", cells.c_str()}, {"ny", cells.c_str()}, {"Lx", "1"}, {"Ly", "1"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_ymin", "periodic"},
              {"bc_ymax", "periodic"}, {"use_viscous", "true"}, {"mu", "1e-4"}, {"pr", "0.72"}, {"reconstruction", "muscl"}},
             patch ? 1 : 0);
    if (patch) {
        std::vector<char> fine(static_cast<size_t>(s.m.num_leaves()));
        for (int c = 0; c < s.m.num_leaves(); ++c) fine[c] = std::abs(s.m.xc(c) - 0.45) < 0.25 && std::abs(s.m.yc(c) - 0.55) < 0.2;
        s.m.adapt(fine);
        s.e.build(s.m);
    }
    const auto cell = [n](double x, double y) { return static_cast<size_t>(static_cast<int>(y * 4 * n) * 4 * n + static_cast<int>(x * 4 * n)); };   // (centres of both levels)
    std::vector<std::array<double, 6>> S(static_cast<size_t>(16) * n * n);
#pragma omp parallel for schedule(static)
    for (int c = 0; c < s.m.num_leaves(); ++c) S[cell(s.m.xc(c), s.m.yc(c))] = Exact::source(s.m.xc(c), s.m.yc(c));
    s.model.distance = [](double, double, double) { return Exact::d; };
    s.model.source = [&](double x, double y, double, double* out) {
        out[0] = S[cell(x, y)][4];
        out[1] = S[cell(x, y)][5];
    };
    RhsSourceTerms flow;
    flow.add({[&](const CellMesh& m, const Field&, State* R, int b, int e, double, const Field*) {
        for (int c = b; c < e; ++c)
            for (int q = 0; q < 4; ++q) R[c - b][q] += S[cell(m.xc(c), m.yc(c))][static_cast<size_t>(q)];
    }});
    s.rig.ph.rhs_sources = &flow;
    s.e.set_physics(s.rig.ph);
    s.e.build(s.m);
    s.m.U.resize(static_cast<size_t>(s.m.num_leaves()));
    for (int c = 0; c < s.m.num_leaves(); ++c) {
        const auto q = Exact::q(s.m.xc(c), s.m.yc(c));
        s.m.U[c] = s.rig.sim.fluid.prim_to_cons({q[0], q[1], q[2], q[3], 0.0});
    }
    s.fill([](double x, double y) { return Exact::q(x, y)[4]; }, [](double x, double y) { return Exact::q(x, y)[5]; });
    std::unique_ptr<TimeScheme> ts = make_time_scheme(TimeSchemeType::SSPRK2, 0.5);
    CellAdvance adv(s.m, s.e, *ts);
    const double t_end = 0.4;
    double S_max = s.e.wave_speed(s.m, s.m.U);
    for (double t = 0.0; t < t_end * (1 - 1e-12);) {
        if (!patch) {
            t += adv.step_cfl(1.0 / n, t, t_end, 0.0).dt;
            continue;
        }
        const double dt = std::min(0.5 / n / S_max, t_end - t);
        S_max = adv.step(dt, t);
        t += dt;
    }
    std::array<double, 6> err{};
    for (int c = 0; c < s.m.num_leaves(); ++c) {
        const auto q = Exact::q(s.m.xc(c), s.m.yc(c));
        const double got[3] = {s.m.U[c][0], s.m.T[c][0] / s.m.U[c][0], s.m.T[c][1] / s.m.U[c][0]}, want[3] = {q[0], q[4], q[5]};
        for (size_t v = 0; v < 3; ++v) {
            const double off = got[v] / want[v] - 1.0;
            err[v] += std::abs(off) * s.m.area(c);
            err[v + 3] += off * off * s.m.area(c);
        }
        f_low = std::min(f_low, s.e.sst_point(c).f1);
        f_high = std::max(f_high, s.e.sst_point(c).f1);
    }
    for (size_t v = 3; v < 6; ++v) err[v] = std::sqrt(err[v]);
    return err;
}

}   // namespace

TEST(sst_manufactured_solution_second_order) {
    // on a uniform mesh, and with a refined patch the solution runs through
    for (const bool patch : {false, true}) {
        double f_low = 1.0, f_high = 0.0;
        std::array<std::array<double, 6>, 3> err;
        for (int level = 0; level < 3; ++level) err[static_cast<size_t>(level)] = manufactured_error(32 << level, patch, f_low, f_high);
        CHECK(f_low > 0.01 && f_high > 0.5 && f_high < 0.99);
        std::printf("    %s, F1 between %.3f and %.3f\n", patch ? "refined patch" : "uniform", f_low, f_high);
        const char* names[6] = {"L1 rho", "L1 k", "L1 omega", "L2 rho", "L2 k", "L2 omega"};
        for (size_t v = 0; v < 6; ++v) {
            const double p1 = std::log2(err[0][v] / err[1][v]), p2 = std::log2(err[1][v] / err[2][v]);
            std::printf("    %-8s error %.3e %.3e %.3e  orders %.2f %.2f\n", names[v], err[0][v], err[1][v], err[2][v], p1, p2);
            if (v % 3 > 0) CHECK(p2 >= 1.8);
        }
    }
}

namespace {

// A vortex through a refined region that moves and is remeshed every step, three levels: the leaves with their state, k and omega after `steps`
// steps, by key. ranks = 0: serial. The model's sources are off unless `sources`; walls: a no-slip side below (finest layer) and a flow along it.
struct SstLeafState {
    State U, T;
    double fluid = 1.0;
    bool operator==(const SstLeafState& o) const { return bits_equal({U, T}, {o.U, o.T}); }
};
using SstLeaves = std::map<std::array<int, 3>, SstLeafState>;
struct SstMoving {
    bool uniform_k = true, sources = false, walls = false, road = false;   // road: a side below that moves, with the refined region over it
    const char* rec = "muscl";
    int steps = 12;
    int body = 0;   // 1: a cylinder, 2: a plate at 15 degrees
    bool hole = true;
    double vx = 0.0, vy = 0.0, omega = 0.0;   // the body's motion
    bool flat = false;                        // one level, as fine as the finest of the three
    bool moving() const { return vx != 0.0 || vy != 0.0 || omega != 0.0; }
};

// A closed polygon of a plate of length 1 and thickness 0.12 with a wedge at each end.
std::string plate_file() {
    const std::filesystem::path f = tmp_dir() / "sst_plate.dat";
    std::ofstream(f) << "1 0\n0.9 0.06\n0.1 0.06\n0 0\n0.1 -0.06\n0.9 -0.06\n1 0\n";
    return f.string();
}

// A closed flat body of length 1 and the given thickness, with short wedges as ends.
std::string block_file(const char* name, double thickness) {
    const std::filesystem::path f = tmp_dir() / name;
    std::ofstream out(f);
    out.precision(17);
    const double t = 0.5 * thickness;
    out << "1 0\n0.98 " << t << "\n0.02 " << t << "\n0 0\n0.02 " << -t << "\n0.98 " << -t << "\n1 0\n";
    return f.string();
}

// area_total: the totals of rho k, rho omega, the mass and the energy without the work of a moving wall, in the fluid (one process).
SstLeaves run_sst_moving(const SstMoving& sp, int ranks, double* area_total = nullptr) {
    SstLeaves out;
    std::mutex lock;
    std::vector<std::string> error(static_cast<size_t>(std::max(ranks, 1)));
    FakeHub hub(std::max(ranks, 1));
    const char* side = sp.walls ? "no_slip" : sp.road ? "moving_wall" : "periodic";
    const char* cells = sp.flat ? "64" : "16";
    const std::string file = plate_file(), vx = std::to_string(sp.vx), vy = std::to_string(sp.vy), omega = std::to_string(sp.omega);
    const double dt = sp.body ? 0.002 : 0.004;   // (within the limits of the finest level, whose eddy viscosity is about 5 times the molecular one)
    // (set up one after the other: a Simulation has global state)
    std::vector<std::unique_ptr<SstRig>> rigs;
    for (int r = 0; r < std::max(ranks, 1); ++r)
        rigs.push_back(std::make_unique<SstRig>(std::initializer_list<std::pair<const char*, const char*>>{
                                                    {"nx", cells}, {"ny", cells}, {"Lx", "1"}, {"Ly", "1"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_ymin", side},
                                                    {"bc_ymax", sp.walls || sp.road ? "wall" : "periodic"}, {"u_in", "1.3"}, {"v_in", sp.road ? "0" : "0.2"}, {"use_viscous", "true"}, {"mu", "1e-3"}, {"reconstruction", sp.rec},
                                                    {"use_ibm", sp.body ? "true" : "false"}, {"ibm_shape", sp.body == 2 ? "Airfoil" : "Cylinder"}, {"ibm_file", sp.body == 2 ? file.c_str() : ""},
                                                    {"ibm_radius", "0.09"}, {"ibm_chord", "0.24"}, {"ibm_aoa", "15"}, {"ibm_cx", sp.body == 2 ? "0.5" : "0.613"}, {"ibm_cy", "0.507"},
                                                    {"ibm_vx", vx.c_str()}, {"ibm_vy", vy.c_str()}, {"ibm_omega", omega.c_str()}},
                                                sp.flat ? 0 : 2));
    const auto body = [&](int rank) {
        try {
            SstRig& s = *rigs[static_cast<size_t>(rank)];
            s.model.no_sources = !sp.sources;
            CellMesh& m = s.m;
            const auto fill = [&](CellMesh& mm) {
                mm.U.assign(static_cast<size_t>(mm.num_leaves()), State{});
                mm.T = mm.U;
                for (int c = 0; c < mm.num_leaves(); ++c) {
                    const double x = mm.xc(c) - 0.4, y = mm.yc(c) - 0.5, g = std::exp(-40.0 * (x * x + y * y)), rho = 1.0 + 0.3 * g;
                    mm.U[c] = s.rig.sim.fluid.prim_to_cons({rho, 1.0 - 6.0 * y * g, 0.4 + 6.0 * x * g, 2.0 - 0.3 * g, 0.0});
                    mm.T[c][0] = rho * (sp.uniform_k ? 0.03 : 0.03 + 0.01 * std::sin(kPi2 * x) * std::cos(kPi2 * y));
                    mm.T[c][1] = rho * (sp.uniform_k ? 7.0 : 7.0 + 2.0 * std::cos(kPi2 * x));
                }
            };
            int step = 0;
            // the leaves in a disk that moves, two levels; outside it they are joined
            const auto want = [&](const CellMesh& mm, int c, char& refine, char& join) {
                refine = join = 0;
                if (sp.flat) return;
                const double x = mm.xc(c) - 0.35 - 0.005 * step, y = mm.yc(c) - (sp.road ? 0.1 : 0.5), r = std::sqrt(x * x + y * y);
                const int l = mm.level[c];
                refine = l < 2 && r < (l == 0 ? 0.28 : 0.17);
                join = l > 0 && r > (l == 1 ? 0.33 : 0.21);
                if (sp.hole && l == 2 && step % 4 >= 2 && (mm.ci[c] >> 1) == 10 + step / 4 && (mm.cj[c] >> 1) == 14) {   // one coarser leaf alone among the finest
                    refine = 0;
                    join = 1;
                }
                if (sp.walls && (mm.cj[c] << (2 - l)) < kSstWallCells) {
                    refine = l < 2;
                    join = 0;
                }
                if (sp.body) {   // the wall's band at the finest level
                    const double e = std::hypot(mm.xc(c) - 0.613 - sp.vx * dt * step, mm.yc(c) - 0.507 - sp.vy * dt * step) - (sp.body == 2 ? 0.13 : 0.09);
                    if (l < 2 && e < 0.18) refine = 1;
                    if (e < 0.22) join = 0;
                }
            };
            CellIndicator ind;
            CellAdaptor ad(m, s.e, s.rig.sim.fluid, ind);
            m.fill = ad.child_fill();
            const auto adapt = [&] {
                std::vector<char> rf(static_cast<size_t>(m.num_leaves())), cf(rf.size());
                for (int c = 0; c < m.num_leaves(); ++c) want(m, c, rf[c], cf[c]);
                if (m.adapt(rf, cf)) s.e.build(m);
            };
            for (int pass = 0; pass < 3; ++pass) {
                fill(m);
                adapt();
            }
            fill(m);
            std::unique_ptr<CellParallel> par;
            if (ranks > 0) {
                par = std::make_unique<CellParallel>(m, s.e, hub.comm(rank));
                par->poison = true;
                par->partition();
                par->localize();
                fill(m);
                par->flag_hook = [&](const CellMesh& W, const std::vector<int>& which, std::vector<char>& r, std::vector<char>& c) {
                    r.assign(which.size(), 0);
                    c.assign(which.size(), 0);
                    for (size_t k = 0; k < which.size(); ++k) want(W, which[k], r[k], c[k]);
                };
            }
            std::unique_ptr<TimeScheme> ts = make_time_scheme(TimeSchemeType::SSPRK2, 0.4);
            CellAdvance adv(m, s.e, *ts);
            adv.par = par.get();
            adv.follow_mesh();
            if (sp.moving())
                adv.finest_moved = [&](double t_end, double dt_sub) {
                    s.rig.sim.amr_body_->geo = s.rig.sim.prescribed_pose(t_end);
                    s.e.cut_move(m, m.U, dt_sub, ts->stage_weights(), &m.T);
                };
            for (step = 1; step <= sp.steps; ++step) {
                adv.step(dt, (step - 1) * dt);
                s.e.solid_reset(m, m.U);   // (once per step, as a run does)
                if (par && sp.moving()) par->exchange_solid();
                if (sp.moving()) s.e.sst_follow_body();
                if (par) par->remesh(ad);
                else adapt();
                adv.follow_mesh();
                if (!par && !sp.moving()) {   // the distances kept through the remeshes are those of an engine that has seen no other mesh
                    CellFluxEngine anew(s.rig.sim.fluid, s.rig.sim.riemann, s.rig.sim.muscl.get(), s.rig.sim.boundaries);
                    anew.set_physics(s.rig.ph);
                    anew.build(m);
                    CellMesh copy = m;
                    for (int l = 0; l <= m.max_level; ++l) anew.sst_limit(copy, copy.U, l);
                    CHECK(s.e.same_wall_distances(anew));
                }
            }
            const std::lock_guard<std::mutex> hold(lock);
            if (area_total) area_total[3] = -s.e.cut_work();
            for (int l = 0; l <= m.max_level; ++l)
                for (int c = s.e.owned_begin(l); c < s.e.owned_end(l); ++c) {
                    out[{l, m.ci[c], m.cj[c]}] = {m.U[c], m.T[c], s.fluid(c)};
                    if (area_total)
                        for (int q = 0; q < 4; ++q) area_total[q] += (q < 2 ? m.T[c][q] : m.U[c][q == 2 ? 0 : 3]) * m.area(c) * s.fluid(c);
                }
        } catch (const std::exception& e) {
            error[static_cast<size_t>(rank)] = e.what();
        }
    };
    std::vector<std::thread> threads;
    for (int r = 1; r < ranks; ++r) threads.emplace_back(body, r);
    body(0);
    for (std::thread& t : threads) t.join();
    for (const std::string& e : error) {
        if (!e.empty()) std::printf("    %s\n", e.c_str());
        CHECK(e.empty());
    }
    return out;
}

}   // namespace

TEST(sst_uniform_k_stays_uniform_through_jumps_and_remeshes) {
    for (const char* rec : {"none", "muscl", "weno5"}) {
        SstMoving sp;
        sp.rec = rec;
        sp.steps = 60;
        const SstLeaves end = run_sst_moving(sp, 0);
        double worst = 0.0, least = 1e300, most = 0.0;
        int count[3] = {};
        for (const auto& [key, v] : end) {
            worst = std::max({worst, std::abs(v.T[0] / v.U[0] / 0.03 - 1.0), std::abs(v.T[1] / v.U[0] / 7.0 - 1.0)});
            least = std::min(least, v.U[0]);
            most = std::max(most, v.U[0]);
            ++count[key[0]];
        }
        std::printf("    %s: k and omega uniform to %.1e, density %.3f to %.3f, leaves %d %d %d\n", rec, worst, least, most, count[0], count[1], count[2]);
        CHECK(worst < 1e-11 && most > 1.05 * least && count[0] > 0 && count[1] > 0 && count[2] > 0);
    }
}

TEST(sst_k_and_omega_are_conserved_through_jumps_and_remeshes) {
    for (const int body : {0, 1, 2}) {
        SstMoving sp;
        sp.uniform_k = false;
        sp.body = body;
        double before[4] = {}, after[4] = {};   // of rho k, rho omega and the mass
        sp.steps = body ? 20 : 0;   // (at a body's wall the first steps give the slivers of the initial state their masters' states: the mass changes too)
        run_sst_moving(sp, 0, before);
        sp.steps = 60;
        run_sst_moving(sp, 0, after);
        std::printf("    body %d: drift of the totals %.1e %.1e, of the mass %.1e\n", body, after[0] / before[0] - 1.0, after[1] / before[1] - 1.0, after[2] / before[2] - 1.0);
        for (int q = 0; q < 3; ++q) CHECK(std::abs(after[q] / before[q] - 1.0) < 1e-12);
    }
}

TEST(sst_uniform_k_stays_uniform_past_a_body) {
    for (const int body : {1, 2})
        for (const char* rec : {"none", "muscl", "weno5"}) {
            SstMoving sp;
            sp.rec = rec;
            sp.steps = 60;
            sp.body = body;
            double worst = 0.0;
            for (const int ranks : {0, 3})
            for (const auto& [key, v] : run_sst_moving(sp, ranks)) {
                if (!(v.fluid > 0.0)) continue;
                const double e = std::max(std::abs(v.T[0] / v.U[0] / 0.03 - 1.0), std::abs(v.T[1] / v.U[0] / 7.0 - 1.0));
                worst = std::max(worst, e);
            }
            std::printf("    body %d, %s: k and omega uniform to %.1e\n", body, rec, worst);
            CHECK(worst < 1e-11);
        }
}

TEST(sst_uniform_k_stays_uniform_past_a_moving_body) {
    // The model only carried and diffused: a uniform k and omega stay uniform whatever the density does, past a body that crosses about ten finest
    // cells and turns, with cells covered, uncovered, linked, redistributed and remeshed; and their totals change only as roundoff. Then a slow body, and
    // one level only.
    for (const int body : {1, 2})
        for (const char* rec : {"none", "muscl", "weno5", "slow", "flat"}) {
            SstMoving sp;
            const bool slow = rec == std::string("slow");
            sp.flat = rec == std::string("flat");
            sp.rec = slow || sp.flat ? "muscl" : rec;
            sp.steps = 60;
            sp.body = body;
            sp.vx = slow ? -0.1 : -1.2;
            sp.vy = slow ? 0.04 : 0.5;
            sp.omega = slow ? 0.1 : 2.0;
            double worst = 0.0;
            for (const int ranks : {0, 3})
                for (const auto& [key, v] : run_sst_moving(sp, ranks)) {
                    if (!(v.fluid > 0.0)) continue;
                    worst = std::max({worst, std::abs(v.T[0] / v.U[0] / 0.03 - 1.0), std::abs(v.T[1] / v.U[0] / 7.0 - 1.0)});
                }
            sp.uniform_k = false;
            double before[4] = {}, after[4] = {};   // of rho k, rho omega and the mass
            sp.steps = 20;
            run_sst_moving(sp, 0, before);
            sp.steps = 60;
            run_sst_moving(sp, 0, after);
            double drift = 0.0;
            for (int q = 0; q < 3; ++q) drift = std::max(drift, std::abs(after[q] / before[q] - 1.0));
            std::printf("    body %d, %s: k and omega uniform to %.1e, drift of the totals %.1e\n", body, rec, worst, drift);
            CHECK(worst < 1e-12 && drift < 1e-12);
        }
}

TEST(sst_k_goes_back_to_the_cells_when_the_wall_stays) {
    // A wall that had a velocity in the stages and ends the substep where it began (a rotation that stops there): the gas it carried goes back to its
    // cells, with its k and omega.
    const std::string file = plate_file();
    SstRig s({{"nx", "48"}, {"ny", "48"}, {"Lx", "1"}, {"Ly", "1"}, {"bc_ymin", "wall"}, {"bc_ymax", "wall"}, {"use_viscous", "true"}, {"mu", "1e-4"}, {"reconstruction", "muscl"}, {"use_ibm", "true"},
              {"ibm_shape", "Airfoil"}, {"ibm_file", file.c_str()}, {"ibm_chord", "0.5"}, {"ibm_aoa", "15"}, {"ibm_cx", "0.45"}, {"ibm_cy", "0.507"}, {"ibm_vx", "0.7"}, {"ibm_vy", "-0.4"}});
    s.model.no_sources = true;
    for (int c = 0; c < s.m.num_leaves(); ++c)
        s.m.U[c] = s.rig.sim.fluid.prim_to_cons({1.0 + 0.1 * std::sin(kPi2 * s.m.xc(c)), 0.5, 0.1 * std::sin(kPi2 * s.m.xc(c)), 18.0, 0.0});
    s.fill([](double, double) { return 0.03; }, [](double, double) { return 7.0; });
    Field R;
    s.e.cut_record(true);
    s.e.residual(s.m, s.m.U, R);
    s.e.cut_record(false);
    const auto T = s.e.sst_residual();
    const double dt = 1e-5;
    const auto off = [&] {
        double worst = 0.0;
        for (int c = 0; c < s.m.num_leaves(); ++c)
            if (s.fluid(c) > 0.0) worst = std::max({worst, std::abs(s.m.T[c][0] / s.m.U[c][0] / 0.03 - 1.0), std::abs(s.m.T[c][1] / s.m.U[c][0] / 7.0 - 1.0)});
        return worst;
    };
    double moved = 0.0;
    for (int c = 0; c < s.m.num_leaves(); ++c) {
        if (!(s.fluid(c) > 0.0)) continue;
        for (int q = 0; q < 5; ++q) s.m.U[c][q] += dt * R[c][q];
        for (int q = 0; q < 2; ++q) s.m.T[c][q] += dt * T[c][q];
    }
    const Field U = s.m.U;
    const double before = off();
    s.e.cut_move(s.m, s.m.U, dt, {1.0}, &s.m.T);   // (the pose is the one of the start)
    for (int c = 0; c < s.m.num_leaves(); ++c) moved = std::max(moved, std::abs(s.m.U[c][0] - U[c][0]));
    std::printf("    density given back %.1e at most, k and omega uniform to %.1e before and %.1e after\n", moved, before, off());
    CHECK(moved > 1e-6 && before < 1e-12 && off() < 1e-12);
}

TEST(sst_moving_wall_changes_the_energy_by_its_work) {
    // In a periodic box the pressure and the wall law's shear on a moving body are all that change the energy of the gas: by the work of the wall.
    for (const int body : {1, 2})
        for (const double speed : {1.0, 0.08}) {
            SstMoving sp;
            sp.body = body;
            sp.uniform_k = false;
            sp.sources = true;
            sp.vx = -1.2 * speed;
            sp.vy = 0.5 * speed;
            sp.omega = 2.0 * speed;
            double before[4] = {}, after[4] = {};
            sp.steps = 20;
            run_sst_moving(sp, 0, before);
            sp.steps = 60;
            run_sst_moving(sp, 0, after);
            const double left = after[3] - before[3];
            std::printf("    body %d, speed %.2f: energy without the work changed by %.1e of %.3f\n", body, speed, left, after[3]);
            CHECK(std::abs(left) < 1e-12 * std::abs(after[3]));
        }
}

TEST(sst_wall_model_reads_the_motion_relative_to_the_body) {
    // The same gas past a body at rest and, seen from a moving frame, past one that has just moved to that place: the same friction, omega beside the
    // wall and eddy viscosity.
    const std::string file = plate_file();
    const double vx = 0.7, vy = -0.4, dt = 0.4 / 48.0;
    const auto text = [](double x) {
        char b[40];
        std::snprintf(b, sizeof b, "%.17g", x);
        return std::string(b);
    };
    const auto rig = [&](double cx, double cy, double u, double v) {
        const std::string sx = text(cx), sy = text(cy), su = text(u), sv = text(v);
        return std::make_unique<SstRig>(std::initializer_list<std::pair<const char*, const char*>>{
            {"nx", "48"}, {"ny", "48"}, {"Lx", "1"}, {"Ly", "1"}, {"bc_ymin", "wall"}, {"bc_ymax", "wall"}, {"use_viscous", "true"}, {"mu", "1e-4"}, {"reconstruction", "muscl"}, {"use_ibm", "true"},
            {"ibm_shape", "Airfoil"}, {"ibm_file", file.c_str()}, {"ibm_chord", "0.5"}, {"ibm_aoa", "15"}, {"ibm_cx", sx.c_str()}, {"ibm_cy", sy.c_str()}, {"ibm_vx", su.c_str()}, {"ibm_vy", sv.c_str()}});
    };
    const auto rest = rig(0.45 + vx * dt, 0.507 + vy * dt, 0.0, 0.0), moved = rig(0.45, 0.507, vx, vy);
    const auto fill = [&](SstRig& s, double u, double v) {
        for (int c = 0; c < s.m.num_leaves(); ++c)
            s.m.U[c] = s.rig.sim.fluid.prim_to_cons({1.0, 0.5 + 0.1 * std::sin(kPi2 * s.m.yc(c)) + u, 0.1 * std::sin(kPi2 * s.m.xc(c)) + v, 18.0, 0.0});
        s.fill([](double x, double y) { return 0.03 + 0.01 * std::sin(kPi2 * x) * std::cos(kPi2 * y); }, [](double x, double) { return 7.0 + 2.0 * std::cos(kPi2 * x); });
    };
    Field R;
    fill(*moved, vx, vy);
    moved->e.sst_limit(moved->m, moved->m.U, 0);
    moved->e.cut_record(true);
    moved->e.residual(moved->m, moved->m.U, R);
    moved->e.cut_record(false);
    moved->rig.sim.amr_body_->geo = moved->rig.sim.prescribed_pose(dt);
    moved->e.cut_move(moved->m, moved->m.U, dt, {1.0}, &moved->m.T);
    fill(*moved, vx, vy);
    fill(*rest, 0.0, 0.0);
    std::map<int, double> tau[2];
    int b = 0;
    for (SstRig* s : {rest.get(), moved.get()}) {
        s->e.sst_limit(s->m, s->m.U, 0);
        s->e.residual(s->m, s->m.U, R);
        for (const auto& [leaf, sample] : s->e.sst_wall_samples(s->m, s->m.U)) tau[b][leaf] = sample.tau;
        ++b;
    }
    CHECK(tau[0].size() == tau[1].size() && tau[0].size() > 40);
    double worst[3] = {}, mu_t = 0.0;
    for (const auto& [leaf, t] : tau[0]) worst[0] = std::max(worst[0], std::abs(tau[1][leaf] / t - 1.0));
    for (int c = 0; c < rest->m.num_leaves(); ++c) mu_t = std::max(mu_t, rest->e.sst_point(c).mu_t);
    for (int c = 0; c < rest->m.num_leaves(); ++c) {
        if (!(rest->fluid(c) > 0.0)) continue;
        worst[1] = std::max(worst[1], std::abs(moved->m.T[c][1] / rest->m.T[c][1] - 1.0));
        worst[2] = std::max(worst[2], std::abs(moved->e.sst_point(c).mu_t - rest->e.sst_point(c).mu_t) / mu_t);
    }
    std::printf("    differences: friction %.1e, omega %.1e, eddy viscosity %.1e\n", worst[0], worst[1], worst[2]);
    for (const double w : worst) CHECK(w < 1e-9);
}

TEST(sst_wall_of_a_body_along_the_grid_is_a_no_slip_side) {
    // the same layer above a no-slip side and above the top of a rectangular body that lies on a grid line eight cells up: the same friction, omega
    // and residuals of the flow, k and omega in the middle of the body
    const double h = 0.025;
    const std::string file = block_file("sst_block.dat", 0.1 / 0.8);
    SstRig side({{"nx", "40"}, {"ny", "24"}, {"Lx", "1"}, {"Ly", "0.6"}, {"bc_ymin", "no_slip"}, {"bc_ymax", "wall"}, {"use_viscous", "true"}, {"mu", "1e-5"}, {"reconstruction", "muscl"}});
    SstRig body({{"nx", "40"}, {"ny", "32"}, {"Lx", "1"}, {"Ly", "0.8"}, {"bc_ymin", "wall"}, {"bc_ymax", "wall"}, {"use_viscous", "true"}, {"mu", "1e-5"}, {"reconstruction", "muscl"},
                 {"use_ibm", "true"}, {"ibm_shape", "Airfoil"}, {"ibm_file", file.c_str()}, {"ibm_chord", "0.8"}, {"ibm_cx", "0.3"}, {"ibm_cy", "0.15"}});
    Field R[2];
    std::map<std::pair<int, int>, std::array<double, 8>> got[2];   // by column and row from the wall
    for (SstRig* r : {&side, &body}) {
        const int b = r == &body ? 1 : 0;
        const auto row = [&](int c) { return r->m.cj[c] - 8 * b; };
        const auto d = [&](int c) { return std::abs(row(c) + 0.5) * h; };
        for (int c = 0; c < r->m.num_leaves(); ++c) r->m.U[c] = r->rig.sim.fluid.prim_to_cons({1.0, std::pow(d(c), 0.15), 0.0, 18.0, 0.0});
        r->m.T.assign(r->m.U.size(), State{});
        for (int c = 0; c < r->m.num_leaves(); ++c) {
            r->m.T[c][0] = 0.004 * (1.0 - d(c));
            r->m.T[c][1] = 2.0 / d(c);
        }
        r->e.sst_limit(r->m, r->m.U, 0);
        r->e.residual(r->m, r->m.U, R[b]);
        for (int c = 0; c < r->m.num_leaves(); ++c) {
            if (row(c) < 0) continue;
            const State& F = R[b][c];
            const auto& G = r->e.sst_residual()[c];
            got[b][{r->m.ci[c], row(c)}] = {F[0], F[1], F[2], F[3], r->m.T[c][1], G[0], G[1], r->e.sst_point(c).mu_t};
        }
        for (const auto& [leaf, sample] : r->e.sst_wall_samples(r->m, r->m.U))
            if (row(leaf) == 0) got[b][{r->m.ci[leaf], -1}] = {sample.tau, sample.h, sample.rho};
    }
    double size[8] = {}, worst[8] = {}, friction = 0.0;
    for (int i = 14; i < 26; ++i)
        for (int j = 0; j < 20; ++j)
            for (int q = 0; q < 8; ++q) size[q] = std::max(size[q], std::abs(got[0][{i, j}][q]));
    for (int i = 14; i < 26; ++i) {
        friction = std::max(friction, std::abs(got[1][{i, -1}][0] / got[0][{i, -1}][0] - 1.0));
        for (int j = 0; j < 20; ++j)
            for (int q = 0; q < 8; ++q) worst[q] = std::max(worst[q], std::abs(got[1][{i, j}][q] - got[0][{i, j}][q]) / (size[q] > 0.0 && q != 0 && q != 2 ? size[q] : 1.0));
    }
    std::printf("    differences: friction %.1e, residuals of the flow %.1e %.1e %.1e %.1e, omega %.1e, residuals of k and omega %.1e %.1e, eddy viscosity %.1e\n", friction, worst[0], worst[1],
                worst[2], worst[3], worst[4], worst[5], worst[6], worst[7]);
    CHECK(friction < 1e-10);
    for (int q = 0; q < 8; ++q) CHECK(worst[q] < (q == 3 ? 0.02 : 1e-10));   // (the energy: the work of the shear at a face of the wall's band takes the fits' velocity there)
}

TEST(sst_wall_law_profile_along_an_inclined_wall) {
    // a layer of constant shear along a wall at 15 degrees: every cut cell reads that shear, whatever its cut; the scatter of the vorticity is printed
    const double h = 0.0125, tau0 = 1.6e-3, angle = 15.0 * kPi2 / 360.0, half = 0.05, cx = 0.3, cy = 0.45;
    const std::string file = block_file("sst_block15.dat", 2.0 * half / 0.8);
    SstRig s({{"nx", "80"}, {"ny", "80"}, {"Lx", "1"}, {"Ly", "1"}, {"bc_ymin", "wall"}, {"bc_ymax", "wall"}, {"use_viscous", "true"}, {"mu", "4.2e-6"}, {"reconstruction", "muscl"},
              {"use_ibm", "true"}, {"ibm_shape", "Airfoil"}, {"ibm_file", file.c_str()}, {"ibm_chord", "0.8"}, {"ibm_aoa", "15"}, {"ibm_cx", "0.3"}, {"ibm_cy", "0.45"}});
    const double tx = std::cos(angle), ty = -std::sin(angle), nx = -ty, ny = tx;
    const auto law = [&](double d) {   // the speed at the distance d whose shear is tau0
        double lo = 0.0, hi = 5.0;
        for (int it = 0; it < 60; ++it) {
            const double mid = 0.5 * (lo + hi);
            (CutWall3::channel_sample({1.0, mid, 0.0, 18.0, 0.0}, d, 4.2e-6, 3.5, s.rig.sim.p.pr).tau < tau0 ? lo : hi) = mid;
        }
        return 0.5 * (lo + hi);
    };
    const CutWall2& w = *s.e.cut_wall2();
    const Mesh& wm = w.mesh();
    const auto window = [&](int c) {
        const int i = s.m.ci[c] - w.geometry().i0, j = s.m.cj[c] - w.geometry().j0;
        return i >= 0 && i < wm.nx && j >= 0 && j < wm.ny ? wm.cell(i, j) : -1;
    };
    const auto distance = [&](int c, double* along = nullptr) {
        const int wc = window(c);
        const std::array<double, 2> at = wc >= 0 && s.fluid(c) > 0.0 ? w.position(wc) : std::array<double, 2>{s.m.xc(c), s.m.yc(c)};
        if (along) *along = (at[0] - cx) * tx + (at[1] - cy) * ty;
        return (at[0] - cx) * nx + (at[1] - cy) * ny - half;
    };
    for (int c = 0; c < s.m.num_leaves(); ++c) {
        const double u = law(std::max(distance(c), 1e-4));
        s.m.U[c] = s.rig.sim.fluid.prim_to_cons({1.0, u * tx, u * ty, 18.0, 0.0});
    }
    s.fill([](double, double) { return 0.004; }, [](double, double) { return 50.0; });
    s.e.sst_limit(s.m, s.m.U, 0);
    Field R;
    s.e.residual(s.m, s.m.U, R);
    double sum = 0.0, sq = 0.0;
    int n = 0;
    for (const auto& [leaf, sample] : s.e.sst_wall_samples(s.m, s.m.U)) {
        double along;
        const double d = distance(leaf, &along);
        if (std::abs(d) > 1.5 * h || along < 0.0 || along > 0.4) continue;
        const double e = sample.tau / tau0 - 1.0;
        sum += e;
        sq += e * e;
        ++n;
    }
    std::printf("    %d cut cells: shear off by %.1e in the mean, %.1e rms\n", n, sum / n, std::sqrt(sq / n));
    CHECK(n > 20 && std::sqrt(sq / n) < 0.01);
    // the vorticity of the wall's fits against the profile's, by distance
    for (int band = 0; band < 5; ++band) {
        double m1 = 0.0, m2 = 0.0;
        int k = 0;
        for (int c = 0; c < s.m.num_leaves(); ++c) {
            const int wc = window(c);
            double along;
            const double d = distance(c, &along);
            if (wc < 0 || !(s.fluid(c) > 0.0) || d < 0.0 || along < 0.0 || along > 0.4 || static_cast<int>(2.0 * d / h) != band) continue;
            const std::vector<int> cells = w.band_cells();
            if (!std::binary_search(cells.begin(), cells.end(), wc)) continue;
            const auto [gx, gy] = w.band_gradient(wc);
            const double exact = (law(d * 1.01) - law(d * 0.99)) / (0.02 * d), e = std::abs(gy[1] - gx[2]) / exact;
            m1 += e;
            m2 += e * e;
            ++k;
        }
        if (k > 0) std::printf("    %d cells at %.1f to %.1f cells: vorticity over the profile's %.2f, scatter %.2f\n", k, 0.5 * band, 0.5 * band + 0.5, m1 / k, std::sqrt(std::max(m2 / k - m1 / k * (m1 / k), 0.0)));
    }
}

TEST(sst_redistribution_keeps_a_straight_shear_along_a_wall) {
    // the small cells beside a wall at 15 degrees: a velocity that grows linearly with the distance passes a stage's redistribution unchanged
    const std::string file = block_file("sst_block15.dat", 0.125);
    SstRig s({{"nx", "80"}, {"ny", "80"}, {"Lx", "1"}, {"Ly", "1"}, {"bc_ymin", "wall"}, {"bc_ymax", "wall"}, {"use_viscous", "true"}, {"mu", "4.2e-6"}, {"reconstruction", "muscl"},
              {"use_ibm", "true"}, {"ibm_shape", "Airfoil"}, {"ibm_file", file.c_str()}, {"ibm_chord", "0.8"}, {"ibm_aoa", "15"}, {"ibm_cx", "0.3"}, {"ibm_cy", "0.45"}});
    const double angle = 15.0 * kPi2 / 360.0, tx = std::cos(angle), ty = -std::sin(angle), h = 0.0125;
    const CutWall2& w = *s.e.cut_wall2();
    const Mesh& wm = w.mesh();
    std::vector<std::array<double, 2>> at(static_cast<size_t>(s.m.num_leaves()));
    for (int c = 0; c < s.m.num_leaves(); ++c) {
        const int i = s.m.ci[c] - w.geometry().i0, j = s.m.cj[c] - w.geometry().j0;
        const bool in = i >= 0 && i < wm.nx && j >= 0 && j < wm.ny && s.fluid(c) > 0.0;
        const std::array<double, 2> x = in ? w.position(wm.cell(i, j)) : std::array<double, 2>{s.m.xc(c), s.m.yc(c)};
        at[static_cast<size_t>(c)] = {(x[0] - 0.3) * tx + (x[1] - 0.45) * ty, -(x[0] - 0.3) * ty + (x[1] - 0.45) * tx - 0.05};
        const double u = 0.5 + 4.0 * at[static_cast<size_t>(c)][1];
        s.m.U[c] = s.rig.sim.fluid.prim_to_cons({1.0, u * tx, u * ty, 18.0, 0.0});
    }
    s.fill([](double, double) { return 0.004; }, [](double, double) { return 50.0; });
    Field R, U = s.m.U, T = s.m.T;
    s.e.residual(s.m, s.m.U, R);
    s.e.cut_post_stage(s.m, U, 0, &T);
    double worst = 0.0;
    int cells = 0;
    for (int c = 0; c < s.m.num_leaves(); ++c) {
        const auto [along, d] = at[static_cast<size_t>(c)];
        if (!(s.fluid(c) > 0.0) || std::abs(d) > 1.5 * h || along < 0.0 || along > 0.4) continue;
        worst = std::max({worst, std::abs(U[c][1] - s.m.U[c][1]), std::abs(U[c][2] - s.m.U[c][2]), std::abs(T[c][0] - s.m.T[c][0])});
        ++cells;
    }
    std::printf("    %d cells beside the wall: momentum changed by %.1e at most\n", cells, worst);
    CHECK(cells > 50 && worst < 1e-12);
}

TEST(sst_nothing_outside_a_body_reads_k_inside_it) {
    for (const char* rec : {"none", "muscl", "weno5"}) {
        SstRig s({{"nx", "48"}, {"ny", "48"}, {"Lx", "1"}, {"Ly", "1"}, {"bc_ymin", "wall"}, {"bc_ymax", "wall"}, {"use_viscous", "true"}, {"mu", "1e-3"}, {"reconstruction", rec},
                  {"use_ibm", "true"}, {"ibm_shape", "Cylinder"}, {"ibm_radius", "0.13"}, {"ibm_cx", "0.507"}, {"ibm_cy", "0.491"}});
        for (int c = 0; c < s.m.num_leaves(); ++c)
            s.m.U[c] = s.rig.sim.fluid.prim_to_cons({1.0 + 0.1 * std::sin(kPi2 * s.m.xc(c)), 0.5, 0.1 * std::sin(kPi2 * s.m.yc(c)), 18.0, 0.0});
        s.fill([](double x, double y) { return 0.03 + 0.01 * std::sin(kPi2 * x) * std::cos(kPi2 * y); }, [](double x, double) { return 7.0 + 2.0 * std::cos(kPi2 * x); });
        Field R, flow;
        std::vector<std::array<double, 3>> before;
        int inside = 0, differ = 0;
        s.e.residual(s.m, s.m.U, R);
        flow = R;
        before = s.e.sst_residual();
        for (int c = 0; c < s.m.num_leaves(); ++c)
            if (!(s.fluid(c) > 0.0)) {
                s.m.T[c][0] *= 1.0 + 40.0 * s.m.xc(c);
                s.m.T[c][1] *= 0.1;
                ++inside;
            }
        s.e.residual(s.m, s.m.U, R);
        for (int c = 0; c < s.m.num_leaves(); ++c)
            if (s.fluid(c) > 0.0 && !(s.e.sst_residual()[c] == before[c] && R[c] == flow[c])) ++differ;
        std::printf("    %s: %d cells inside, %d outside differ\n", rec, inside, differ);
        CHECK(inside > 50 && differ == 0);
    }
}

TEST(sst_on_moving_levels_is_the_same_on_any_number_of_ranks) {
    for (const int walls : {0, 1, 2, 3, 4, 5, 6})   // 1: a no-slip side, 2 and 3: a body, 4 and 5: a moving one, 6: a road
        for (const char* rec : {"muscl", "weno5"}) {
            SstMoving sp;
            sp.body = walls < 2 || walls == 6 ? 0 : (walls - 2) % 2 + 1;
            sp.road = walls == 6;
            if (walls == 4 || walls == 5) {
                sp.vx = -1.2;
                sp.vy = 0.5;
                sp.omega = 2.0;
            }
            sp.uniform_k = false;
            sp.sources = true;
            sp.walls = walls == 1;
            sp.rec = rec;
            const SstLeaves serial = run_sst_moving(sp, 0);
            for (const int ranks : {1, 2, 3, 5}) {
                const bool same = run_sst_moving(sp, ranks) == serial;
                CHECK(same);
                if (!same) std::printf("    %s, %s: %d ranks differ\n", rec, walls == 0 ? "periodic" : walls == 1 ? "walls" : walls < 4 ? "body" : walls < 6 ? "moving body" : "road", ranks);
            }
        }
}

TEST(sst_refuses_what_it_does_not_run_with) {
    const auto refused = [](std::initializer_list<std::pair<const char*, const char*>> extra) {
        std::vector<std::pair<const char*, const char*>> kv = {{"turbulence_model", "sst"}, {"use_viscous", "true"}, {"mu", "1e-3"}};
        kv.insert(kv.end(), extra.begin(), extra.end());
        Params p = baseline_defaults();
        p.set("u_in", "1.0");
        for (const auto& e : kv) p.set(e.first, e.second);
        try {
            SimParams::from(p);
        } catch (const std::invalid_argument& e) {
            return std::string(e.what()).find("sst") != std::string::npos;
        }
        return false;
    };
    CHECK(!refused({}));
    CHECK(refused({{"use_viscous", "false"}}));
    CHECK(refused({{"mu", "0"}}));
    CHECK(!refused({{"nz", "8"}}));
    CHECK(!refused({{"nz", "8"}, {"use_ibm", "true"}}));
    CHECK(refused({{"nz", "8"}, {"use_ibm", "true"}, {"ibm_vx", "0.1"}}));
    CHECK(refused({{"nz", "8"}, {"use_ibm", "true"}, {"bc_zmin", "no_slip"}, {"bc_zmax", "wall"}}));   // (an extruded section that ends on the side)
    CHECK(!refused({{"nz", "8"}, {"use_ibm", "true"}, {"ibm_shape", "Sphere"}, {"bc_zmin", "no_slip"}, {"bc_zmax", "wall"}}));
    CHECK(refused({{"nz", "5"}, {"bc_zmin", "no_slip"}, {"bc_zmax", "wall"}}));
    CHECK(refused({{"nz", "8"}, {"bc_zmin", "wall"}, {"bc_zmax", "moving_wall"}}));
    CHECK(!refused({{"use_amr", "true"}}));
    CHECK(refused({{"use_amr", "true"}, {"flux_quadrature", "fourth"}, {"reconstruction", "weno5"}}));
    CHECK(!refused({{"use_ibm", "true"}}));
    CHECK(!refused({{"use_ibm", "true"}, {"ibm_vx", "0.1"}}));
    CHECK(refused({{"u_in", "0"}}));
    CHECK(!refused({{"bc_ymax", "moving_wall"}}));   // a road
    CHECK(!refused({{"bc_ymin", "Moving Wall"}, {"nz", "8"}}));
    CHECK(refused({{"bc_ymax", "moving_wall"}, {"v_in", "0.1"}}));
    CHECK(refused({{"bc_ymin", "moving_wall"}, {"ny", "5"}}));
    CHECK(refused({{"bc_xmin", "moving_wall"}}));
    CHECK(refused({{"bc_ymin", "Viscous Wall (No-Slip)"}, {"ny", "5"}}));
    CHECK(refused({{"bc_ymin", "no_slip"}, {"ny", "5"}}));
    CHECK(refused({{"turbulence_intensity", "0"}}));
    CHECK(refused({{"turbulence_model", "sst2"}}));
}

// Beside a wall without friction k alone sets omega: the eddy viscosity stays below twice that of a wall layer with this k, whatever the friction does.
TEST(sst_omega_beside_a_wall_without_friction_follows_k) {
    const double nu = 1e-4, y = 0.02, k = 200.0;
    CHECK(k / SstModel::wall_omega(nu, 0.0, k, y) < 2.02 * 0.41 * y * std::sqrt(0.3 * k));
    const double plain = SstModel::wall_omega(nu, 5.0, 0.0, y);
    CHECK(SstModel::wall_omega(nu, 5.0, 25.0 / 0.3, y) == plain);       // in equilibrium, and up to four times its k: the friction velocity alone
    CHECK(SstModel::wall_omega(nu, 5.0, 3.99 * 25.0 / 0.3, y) == plain);
    CHECK(SstModel::wall_omega(nu, 5.0, 4.1 * 25.0 / 0.3, y) > plain);
    // gas at rest above a no-slip side, above a road at rest and round a body, with k: no wall shear at all
    SstRig side({{"nx", "20"}, {"ny", "12"}, {"Lx", "1"}, {"Ly", "0.6"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_ymin", "no_slip"}, {"bc_ymax", "wall"}, {"use_viscous", "true"}, {"mu", "1e-5"},
                 {"reconstruction", "muscl"}});
    SstRig road({{"nx", "20"}, {"ny", "12"}, {"Lx", "1"}, {"Ly", "0.6"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_ymin", "moving_wall"}, {"u_in", "0"}, {"v_in", "0"}, {"bc_ymax", "wall"},
                 {"use_viscous", "true"}, {"mu", "1e-5"}, {"reconstruction", "muscl"}});
    SstRig body({{"nx", "48"}, {"ny", "48"}, {"Lx", "1"}, {"Ly", "1"}, {"bc_ymin", "wall"}, {"bc_ymax", "wall"}, {"use_viscous", "true"}, {"mu", "1e-5"}, {"reconstruction", "muscl"}, {"use_ibm", "true"},
                 {"ibm_shape", "Cylinder"}, {"ibm_radius", "0.15"}, {"ibm_cx", "0.5"}, {"ibm_cy", "0.5"}});
    for (SstRig* r : {&side, &road, &body}) {
        for (State& u : r->m.U) u = r->rig.sim.fluid.prim_to_cons({1.0, 0.0, 0.0, 17.0, 0.0});
        r->fill([&](double, double) { return k; }, [](double, double) { return 1e-3; });
        r->e.sst_limit(r->m, r->m.U, 0);
        int set = 0;
        double largest = 0.0;
        for (int c = 0; c < r->m.num_leaves(); ++c) {
            if (r->fluid(c) <= 0.0 || r->m.T[c][1] < 210.0) continue;   // (the others hold the cap of the eddy viscosity, omega = 200)
            ++set;
            largest = std::max(largest, r->m.T[c][0] / r->m.T[c][1]);
        }
        CHECK(set >= 20);
        CHECK(largest < 2.02 * 0.41 * 2.5 * (r == &body ? 1.0 / 48 : 0.05) * std::sqrt(0.3 * k));
    }
}

// A body's forced states of every level are made before the speed is asked for, so that the answer after a change of the state is the one of the second try.
TEST(sst_model_after_a_new_state_does_not_remember_the_old_one) {
    Simulation sim;
    SimParams sp = params_for("IBM Flow over Cylinder", {{"ibm_shape", "Sphere"}, {"ibm_radius", "0.25"}, {"ibm_cy", "0.5"}, {"ibm_cz", "0.5"}, {"ibm_cx", "0.7"}, {"nx", "20"}, {"ny", "10"}, {"nz", "10"},
                                                         {"Lx", "2.0"}, {"Ly", "1.0"}, {"Lz", "1.0"}, {"use_mpi", "false"}, {"use_viscous", "true"}, {"reynolds", "0"}, {"mu", "1e-4"}, {"reconstruction", "muscl"},
                                                         {"bc_ymin", "wall"}, {"bc_ymax", "wall"}, {"bc_zmin", "wall"}, {"bc_zmax", "wall"}, {"use_amr", "true"}, {"amr_max_level", "1"},
                                                         {"turbulence_model", "sst"}, {"turbulence_intensity", "0.05"}, {"turbulence_viscosity_ratio", "5"}});
    sim.setup(sp, false);
    sim.initialize_field();
    CellMesh& m = *sim.cells;
    CellFluxEngine& engine = *sim.cell_engine;
    engine.wave_speed(m, m.U);
    for (int c = 0; c < m.num_leaves(); ++c) {
        const double rho = m.U[static_cast<size_t>(c)][0];
        m.U[static_cast<size_t>(c)] = test_state3(sim.fluid, m.xc(c), m.yc(c), m.zc(c));
        for (double& v : m.T[static_cast<size_t>(c)]) v *= m.U[static_cast<size_t>(c)][0] / rho;
    }
    std::vector<double> eddy[2], speed;
    for (std::vector<double>& e : eddy) {
        speed.push_back(engine.wave_speed(m, m.U));
        for (int c = 0; c < m.num_leaves(); ++c) e.push_back(engine.sst_point(c).mu_t);
    }
    CHECK(speed[0] == speed[1]);
    CHECK(eddy[0] == eddy[1]);
    CHECK(m.level_begin[2] > m.level_begin[1] && m.level_begin[1] > 0);
}
