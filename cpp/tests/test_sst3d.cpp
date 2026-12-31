// The k-omega SST model in 3-D (CellSst.cpp): against the 2-D code, with the axes exchanged, at walls on every side, order of accuracy, level jumps, ranks.
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_amr_common.hpp"
#include "fake_hub.hpp"

#include "fv/CellParallel.hpp"

#include <mutex>
#include <thread>

namespace {

constexpr double kTurn = 6.283185307179586;

// A case in axes of its own (0: along, 1: across, 2: the span), laid on the axes of a mesh in any order and direction. n[2] = 1: a 2-D mesh.
struct Laid {
    int n[3];
    double L[3];
    const char* bc[6];   // low and high side of each of its axes
    std::vector<std::pair<std::string, std::string>> more = {};
    int levels = 0;
};
struct Lay {
    int axis[3] = {0, 1, 2};   // the mesh's axis of each axis of the case
    bool flip[3] = {false, false, false};
};

struct Rig3 {
    Laid c;
    Lay lay;
    Simulation sim;
    SstModel model;
    CellPhysics ph;
    std::unique_ptr<CellMesh> mesh;
    std::unique_ptr<CellFluxEngine> eng;
    CellMesh& m;
    CellFluxEngine& e;

    Rig3(const Laid& laid, const Lay& how = {}) : c(laid), lay(how), m(*make()), e(*eng) {}

    CellMesh* make() {
        Params p = baseline_defaults();
        p.merge(get_test_case("Sod Shock Tube").defaults);
        const auto set = [&](const std::string& key, const std::string& value) { p.set(key, value); };
        const auto text = [](double v) {
            char b[40];
            std::snprintf(b, sizeof b, "%.17g", v);
            return std::string(b);
        };
        set("test_case", "Sod Shock Tube");
        set("output_root", tmp_dir().string());
        set("use_mpi", "false");
        set("use_viscous", "true");
        set("mu", "0.001");
        set("reconstruction", "muscl");
        const char* const N[3] = {"nx", "ny", "nz"};
        const char* const L[3] = {"Lx", "Ly", "Lz"};
        const char* const B[6] = {"bc_xmin", "bc_xmax", "bc_ymin", "bc_ymax", "bc_zmin", "bc_zmax"};
        for (int a = 0; a < (c.n[2] > 1 ? 3 : 2); ++a) {
            const int r = lay.axis[a];
            set(N[r], std::to_string(c.n[a]));
            set(L[r], text(c.L[a]));
            set(B[2 * r + (lay.flip[a] ? 1 : 0)], c.bc[2 * a]);
            set(B[2 * r + (lay.flip[a] ? 0 : 1)], c.bc[2 * a + 1]);
        }
        for (const auto& [key, value] : c.more) {
            set(key, value);
            if (key != "use_ibm") continue;
            set("turbulence_model", "sst");
            set("u_in", "1.2");
        }
        sim.setup(SimParams::from(p), false);
        const Mesh& u = sim.mesh;
        const auto periodic = [&](Face f) { return sim.boundaries.type(f) == BCType::Periodic; };
        if (u.is3d())
            mesh = std::make_unique<CellMesh>(CellMesh::make_3d(u.Lx, u.Ly, u.Lz, u.nx, u.ny, u.nz, c.levels, periodic(Face::Left), periodic(Face::Bottom), periodic(Face::Front)));
        else mesh = std::make_unique<CellMesh>(u.Lx, u.Ly, u.nx, u.ny, c.levels, periodic(Face::Left), periodic(Face::Bottom));
        model.mu = sim.p.mu;
        model.set_free_stream(0.73, 1.2, 0.05, 10.0);
        ph.ns = sim.ns.get();
        ph.sst = &model;
        if (sim.p.use_ibm) {
            sim.fill_body_physics(ph);
            CHECK(ph.ibm_slip && ph.cut_options3.slide);   // (what a run sets with the model)
        }
        eng = std::make_unique<CellFluxEngine>(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
        eng->set_physics(ph);
        eng->build(*mesh);
        mesh->U.resize(static_cast<size_t>(mesh->num_leaves()));
        return mesh.get();
    }
    void again() {   // after a change of the physics
        e.set_physics(ph);
        e.build(m);
    }
    // The centre of a leaf in the axes of the case.
    std::array<double, 3> at(int q) const {
        const double x[3] = {m.xc(q), m.yc(q), m.dim == 3 ? m.zc(q) : 0.0};
        std::array<double, 3> out{};
        for (int a = 0; a < m.dim; ++a) {
            const size_t s = static_cast<size_t>(a);
            out[s] = lay.flip[a] ? c.L[a] - x[lay.axis[a]] : x[lay.axis[a]];
        }
        return out;
    }
    std::array<int, 4> key(int q) const {
        const int l = m.level[q], i[3] = {m.ci[q], m.cj[q], m.dim == 3 ? m.ck[q] : 0};
        std::array<int, 4> out = {l, 0, 0, 0};
        for (int a = 0; a < m.dim; ++a) out[static_cast<size_t>(a) + 1] = lay.flip[a] ? (c.n[a] << l) - 1 - i[lay.axis[a]] : i[lay.axis[a]];
        return out;
    }
    // Splits the leaves `want` names (by level and centre), as often as there are levels.
    template <class F>
    void refine(const F& want) {
        for (int pass = 0; pass < c.levels; ++pass) {
            std::vector<char> fine(static_cast<size_t>(m.num_leaves()));
            for (int q = 0; q < m.num_leaves(); ++q) fine[q] = m.level[q] < c.levels && want(m.level[q], at(q));
            if (m.adapt(fine)) e.build(m);
        }
        m.U.resize(static_cast<size_t>(m.num_leaves()));
    }
    // The state from {rho, the velocity along the axes of the case, p, k, omega} at a point, then the model's own values beside the walls.
    template <class F>
    void fill(const F& f, bool limit = true) {
        m.T.assign(static_cast<size_t>(m.num_leaves()), State{});
        for (int q = 0; q < m.num_leaves(); ++q) {
            const std::array<double, 7> v = f(at(q));
            State W{v[0], 0.0, 0.0, v[4], 0.0};
            for (int a = 0; a < m.dim; ++a) W[static_cast<size_t>(kMom[lay.axis[a]])] = lay.flip[a] ? -v[static_cast<size_t>(a) + 1] : v[static_cast<size_t>(a) + 1];
            m.U[q] = sim.fluid.prim_to_cons(W);
            m.T[q] = {v[0] * v[5], v[0] * v[6], 0.0, 0.0, 0.0};
        }
        for (int l = 0; limit && l <= m.max_level; ++l) e.sst_limit(m, m.U, l);
    }
    // Per leaf: the residuals of rho, the momentum along the axes of the case, the energy, rho k, rho omega; rho omega itself and the eddy viscosity.
    using Row = std::array<double, 9>;
    double speed = 0.0;
    std::map<std::array<int, 4>, Row> pass() {
        Field R;
        speed = e.residual(m, m.U, R);
        std::map<std::array<int, 4>, Row> out;
        for (int q = 0; q < m.num_leaves(); ++q) {
            Row r{};
            r[0] = R[q][0];
            for (int a = 0; a < m.dim; ++a) r[static_cast<size_t>(a) + 1] = (lay.flip[a] ? -1.0 : 1.0) * R[q][static_cast<size_t>(kMom[lay.axis[a]])];
            r[4] = R[q][3];
            r[5] = e.sst_residual()[q][0];
            r[6] = e.sst_residual()[q][1];
            r[7] = m.T[q][1];
            r[8] = e.sst_point(q).mu_t;
            out[key(q)] = r;
        }
        return out;
    }
};
using Rows = std::map<std::array<int, 4>, Rig3::Row>;

// The largest difference over the quantities, each relative to its largest value in `want` (the momenta: to the largest of the three). The span index
// of `got` is dropped if `want` is of a 2-D mesh. `skip` leaves a cell's flow out.
double difference(const Rows& got, const Rows& want, bool plane, const std::function<bool(const std::array<int, 4>&)>& skip = nullptr) {
    double size[9] = {};
    for (const auto& [key, r] : want)
        for (size_t q = 0; q < 9; ++q) size[q] = std::max(size[q], std::abs(r[q]));
    size[1] = size[2] = size[3] = std::max({size[1], size[2], size[3]});
    double worst = 0.0;
    for (const auto& [key, r] : got) {
        std::array<int, 4> k = key;
        if (plane) k[3] = 0;
        const auto it = want.find(k);
        if (it == want.end()) return 1e300;
        for (size_t q = 0; q < 9; ++q) {
            if (q < 5 && skip && skip(k)) continue;
            const double d = std::abs(r[q] - it->second[q]) / size[q];
            worst = std::max(worst, std::isfinite(d) ? d : 1e300);
        }
    }
    return worst;
}

const Lay kLays[6] = {{{0, 1, 2}}, {{1, 0, 2}}, {{0, 2, 1}}, {{2, 0, 1}}, {{1, 2, 0}}, {{2, 1, 0}}};

double near_one(double x) { return 1.0 + 0.1 * std::sin(x); }

}   // namespace

TEST(sst3d_an_extruded_flow_is_the_2d_flow) {
    // the wall on each axis in turn, the span on each: uniform, and with a finer region round the wall and in the middle
    const auto flow = [](const std::array<double, 3>& x) -> std::array<double, 7> {
        const double a = 3.0 * x[0], b = 4.0 * x[1];
        return {near_one(a + b), 0.7 + 0.2 * std::sin(b) * std::cos(a), 0.15 * std::sin(a + 0.4) * std::cos(b), 0.0, 1.5 + 0.1 * std::cos(a - b), 0.05 * (1.2 + std::sin(a) * std::cos(b)),
                9.0 * (1.3 + std::cos(a) * std::sin(b))};
    };
    for (const int levels : {0, 1})
        for (const char* rec : {"muscl", "weno5", "none"})
            for (const bool inlet : {false, true}) {
                Laid c{{12, 10, 1}, {1.2, 1.1, 0.6}, {inlet ? "vel_inlet" : "transmissive", "transmissive", "no_slip", "wall", "periodic", "periodic"}, {{"reconstruction", rec}}, levels};
                const auto finer = [&](int, const std::array<double, 3>& x) { return x[1] < 0.4 || (x[0] > 0.6 && x[1] < 0.7); };
                if (inlet) c.more.insert(c.more.end(), {{"u_in", "0.7"}, {"v_in", "0.2"}});
                Rig3 plane(c);
                plane.refine(finer);
                plane.fill(flow);
                const Rows want = plane.pass();
                double worst = 0.0;
                c.n[2] = 6;
                for (const Lay& lay : kLays) {
                    if (inlet && lay.axis[2] != 2) continue;   // (the inlet's velocity has no component along z)
                    if (inlet && lay.axis[0] == 1)
                        for (auto& [key, value] : c.more)
                            if (key == "u_in" || key == "v_in") value = key == "u_in" ? "0.2" : "0.7";
                    Rig3 r(c, lay);
                    r.refine(finer);
                    r.fill(flow);
                    // (where the inlet meets a wall the ghost corners follow the x sides first: not the same turned over)
                    const auto skip = [&](const std::array<int, 4>& k) { return inlet && k[1] == 0 && (k[2] == 0 || k[2] == (10 << k[0]) - 1); };
                    worst = std::max(worst, difference(r.pass(), want, true, skip));
                }
                CHECK(worst < 1e-12);
                if (worst >= 1e-12) std::printf("    %d levels, %s, inlet %d: %.1e\n", levels, rec, inlet, worst);
            }
}

TEST(sst3d_the_shear_follows_the_flow_along_the_wall) {
    // a layer between two walls that depends on the distance alone, its flow turned in the plane of the walls: the same but for the direction of
    // the momentum; the walls on each axis, and the force on the layer that of the wall law
    const Laid c{{6, 14, 7}, {0.5, 1.0, 0.8}, {"periodic", "periodic", "no_slip", "no_slip", "periodic", "periodic"}, {{"mu", "0.0001"}}};
    const auto layer = [](double turn) {
        return [turn](const std::array<double, 3>& x) -> std::array<double, 7> {
            const double y = std::min(x[1], 1.0 - x[1]), u = std::pow(2.0 * y, 0.2) * (1.0 + 0.1 * x[1]);
            return {near_one(x[1]), u * std::cos(turn), 0.0, u * std::sin(turn), 9.0 + x[1], 0.004 * (1.2 - y), 2.0 / y};
        };
    };
    Rows want;
    double tau[2] = {};
    for (const Lay& lay : kLays)
        for (const double turn : {0.0, 0.7, 0.25 * kTurn, 2.5}) {
            Rig3 r(c, lay);
            r.fill(layer(turn));
            Rows got = r.pass();
            double force = 0.0;   // on a column, along the flow
            const double co = std::cos(turn), si = std::sin(turn);
            for (auto& [key, v] : got) {
                const double a = v[1], s = v[3];
                v[1] = a * co + s * si;
                v[3] = s * co - a * si;
                if (key[1] == 0 && key[3] == 0) force += v[1] / 14.0;
            }
            double law[2] = {};
            for (const auto& [leaf, sample] : r.e.sst_wall_samples(r.m, r.m.U)) law[r.key(leaf)[2] > 0] = sample.tau;
            if (want.empty()) {
                want = got;
                for (const int s : {0, 1}) {
                    const double y = 2.5 / 14.0, x = s ? 1.0 - y : y, u = std::pow(2.0 * y, 0.2) * (1.0 + 0.1 * x);
                    tau[s] = CutWall3::equilibrium_shear(u, y, near_one(x), (9.0 + x) / near_one(x), 1e-4, 1.4 / 0.4, r.sim.p.pr);
                }
            }
            CHECK(difference(got, want, false) < 1e-12);
            for (const int s : {0, 1}) CHECK_NEAR(law[s], tau[s], 1e-12 * tau[s]);
            CHECK_NEAR(force, -(tau[0] + tau[1]), 1e-11 * tau[0]);
        }
}

TEST(sst3d_no_axis_is_special) {
    // a flow that varies in every direction, two walls that meet at an edge, a finer region along them and a finer block: every order of the axes
    // and both directions
    const auto flow = [](const std::array<double, 3>& x) -> std::array<double, 7> {
        const double a = 2.0 * x[0], b = 3.0 * x[1], s = kTurn * x[2];
        return {near_one(a + b + std::sin(s)), 0.5 + 0.2 * std::sin(b + std::cos(s)), 0.3 + 0.1 * std::cos(a) * std::sin(s), 0.4 + 0.2 * std::sin(a - b) + 0.1 * std::cos(s),
                1.5 + 0.1 * std::cos(a - b + std::sin(s)), 0.05 * (1.2 + std::sin(a) * std::cos(b + std::sin(s))), 9.0 * (1.3 + std::cos(a + std::cos(s)) * std::sin(b))};
    };
    for (const char* rec : {"muscl", "weno5"}) {
        const Laid c{{9, 8, 6}, {1.1, 0.9, 1.0}, {"no_slip", "transmissive", "no_slip", "wall", "periodic", "periodic"}, {{"reconstruction", rec}}, 1};
        const auto finer = [](int, const std::array<double, 3>& x) { return x[0] < 0.35 || x[1] < 0.32 || (x[2] < 0.5 && x[0] < 0.8 && x[1] < 0.7); };
        Rows want;
        double worst = 0.0;
        for (Lay lay : kLays)
            for (const int flips : {0, 7, 2}) {
                for (int a = 0; a < 3; ++a) lay.flip[a] = flips >> a & 1;
                Rig3 r(c, lay);
                r.refine(finer);
                r.fill(flow);
                const Rows got = r.pass();
                if (want.empty()) want = got;
                CHECK(r.m.level_begin[1] > 0 && r.m.num_leaves() > r.m.level_begin[1]);
                worst = std::max(worst, difference(got, want, false));
            }
        std::printf("    %s: %.1e\n", rec, worst);
        CHECK(worst < 1e-12);
    }
}

TEST(sst3d_time_step_speed) {
    // the bound written out: the largest velocity, the sound speed and twice the diffusive speed with the eddy viscosity, of the leaves and, with the
    // viscosity its shear stands for, of those beside a wall; w the largest velocity
    for (const bool walls : {false, true}) {
        const char* side = walls ? "no_slip" : "periodic";
        Rig3 r({{8, 9, 7}, {0.8, 1.3, 0.5}, {"periodic", "periodic", "periodic", "periodic", side, side}, {{"mu", "0.0002"}}});
        r.fill([&](const std::array<double, 3>& x) -> std::array<double, 7> {
            return {near_one(3 * x[1]), 0.2, 0.1, walls ? 0.0 : 1.4 + 0.2 * std::sin(kTurn * x[0] / 0.8), 1.5, walls ? 1e-9 : 0.05 * (1.2 + std::sin(kTurn * x[1] / 1.3)), 6.0};
        });
        r.pass();
        const double dx = 0.1, dy = 1.3 / 9, dz = 0.5 / 7, len = 2.0 / (1 / dx + 1 / dy + 1 / dz), sum = 1 / (dx * dx) + 1 / (dy * dy) + 1 / (dz * dz), cp = 3.5, mu = 2e-4;
        const auto bound = [&](int c, double viscosity, double conductivity) {
            const State W = r.sim.fluid.cons_to_prim(r.m.U[c]);
            return std::max({std::abs(W[1]), std::abs(W[2]), std::abs(W[4])}) + std::sqrt(1.4 * W[3] / W[0]) +
                   2.0 * len * sum * (std::max(4.0 / 3.0 * viscosity, conductivity * 0.4) / W[0] + 1e-12);   // (1e-12: viscous_nu_eff)
        };
        double want = 0.0, wall = 0.0;
        for (int c = 0; c < r.m.num_leaves(); ++c) want = std::max(want, bound(c, mu + r.e.sst_point(c).mu_t, cp * (mu / r.sim.p.pr + r.e.sst_point(c).mu_t / 0.9)));
        for (const auto& [leaf, s] : r.e.sst_wall_samples(r.m, r.m.U)) wall = std::max(wall, bound(leaf, s.tau / std::hypot(0.2, 0.1) * 2.5 * dz, cp * mu / r.sim.p.pr));
        CHECK(walls ? wall > want : wall == 0.0);
        CHECK_NEAR(r.speed, std::max(want, wall), 1e-12 * r.speed);
    }
}

namespace {

// A smooth 3-D flow with k and omega, exact with the sources of its equations (as in 2-D: the wall distance prescribed, the model written out in its
// published form).
struct Exact3 {
    static constexpr double mu = 1e-4, pr = 0.72, gam = 1.4, d = 0.45, e = 4e-3;
    using V = std::array<double, 7>;   // rho, u, v, w, p, k, omega
    static V q(double x, double y, double z) {
        const double X = kTurn * x, Y = kTurn * y, Z = kTurn * z;
        return {1.0 + 0.1 * std::sin(X + 0.3) * std::cos(Y + Z), 1.0 + 0.2 * std::sin(Y + 0.4) + 0.1 * std::cos(Z), 0.5 + 0.2 * std::cos(X + 0.2) + 0.1 * std::sin(Z + 0.3),
                0.7 + 0.2 * std::sin(X + 0.1) + 0.1 * std::cos(Y), 2.0 + 0.2 * std::cos(X + Z) * std::sin(Y + 0.5), 0.1 * (1.0 + 0.2 * std::sin(X + Z) * std::sin(Y + 0.1)),
                10.0 * (1.0 + 0.2 * std::cos(X + 0.7) * std::cos(Y - Z))};
    }
    template <class F>
    static double diff(const F& f) {
        return (45.0 * (f(e) - f(-e)) - 9.0 * (f(2 * e) - f(-2 * e)) + (f(3 * e) - f(-3 * e))) / (60.0 * e);
    }
    struct Local {
        V q;
        double g[3][8];   // gradients of q and (7) of p / rho
        double mut, gk, gw, sk, sw, f1;
    };
    static Local local(const std::array<double, 3>& x) {
        Local l;
        l.q = q(x[0], x[1], x[2]);
        for (int a = 0; a < 3; ++a) {
            V at[7];
            for (int s = -3; s <= 3; ++s) at[s + 3] = q(x[0] + (a == 0) * s * e, x[1] + (a == 1) * s * e, x[2] + (a == 2) * s * e);
            for (size_t i = 0; i < 8; ++i) {
                const auto f = [&](double s) {
                    const V& v = at[static_cast<int>(std::lround(s / e)) + 3];
                    return i < 7 ? v[i] : v[4] / v[0];
                };
                l.g[a][i] = diff(f);
            }
        }
        const double rho = l.q[0], k = l.q[5], w = l.q[6], nu = mu / rho;
        const double ox = l.g[1][3] - l.g[2][2], oy = l.g[2][1] - l.g[0][3], oz = l.g[0][2] - l.g[1][1], om = std::sqrt(ox * ox + oy * oy + oz * oz);
        const double kw = l.g[0][5] * l.g[0][6] + l.g[1][5] * l.g[1][6] + l.g[2][5] * l.g[2][6];
        const double cd = std::max(2 * rho * 0.856 / w * kw, 1e-20), a1 = std::sqrt(k) / (0.09 * w * d), a2 = 500 * nu / (d * d * w);
        const double f = std::tanh(std::pow(std::min(std::max(a1, a2), 4 * rho * 0.856 * k / (cd * d * d)), 4)), f2 = std::tanh(std::pow(std::max(2 * a1, a2), 2));
        l.f1 = f;
        l.mut = rho * 0.31 * k / std::max(0.31 * w, om * f2);
        l.gk = mu + (f * 0.85 + (1 - f)) * l.mut;
        l.gw = mu + (f * 0.5 + (1 - f) * 0.856) * l.mut;
        const double g1 = 0.075 / 0.09 - 0.5 * 0.41 * 0.41 / 0.3, g2 = 0.0828 / 0.09 - 0.856 * 0.41 * 0.41 / 0.3;
        l.sk = std::min(l.mut * om * om, 20 * 0.09 * rho * k * w) - 0.09 * rho * k * w;
        l.sw = (f * g1 + (1 - f) * g2) * rho * om * om - (f * 0.075 + (1 - f) * 0.0828) * rho * w * w + 2 * (1 - f) * rho * 0.856 / w * kw;
        return l;
    }
    // The fluxes of rho, the three momenta, rho E, rho k and rho omega along the axis.
    static V flux(int axis, const std::array<double, 3>& x) {
        const Local l = local(x);
        const double rho = l.q[0], p = l.q[4], un = l.q[static_cast<size_t>(axis) + 1], m = mu + l.mut, div = l.g[0][1] + l.g[1][2] + l.g[2][3], cp = gam / (gam - 1);
        V F{};
        F[0] = rho * un;
        double ke = 0.0, work = 0.0;
        for (int a = 0; a < 3; ++a) {
            const size_t s = static_cast<size_t>(a) + 1;
            const double t = m * (l.g[axis][s] + l.g[a][axis + 1] - (a == axis ? 2.0 / 3 * div : 0.0));
            F[s] = rho * un * l.q[s] + (a == axis ? p : 0.0) - t;
            ke += 0.5 * rho * l.q[s] * l.q[s];
            work += t * l.q[s];
        }
        F[4] = (cp * p + ke) * un - work - cp * (mu / pr + l.mut / 0.9) * l.g[axis][7];
        F[5] = rho * l.q[5] * un - l.gk * l.g[axis][5];
        F[6] = rho * l.q[6] * un - l.gw * l.g[axis][6];
        return F;
    }
    static V source(const std::array<double, 3>& x) {
        V s{};
        for (int a = 0; a < 3; ++a) {
            V at[7];
            for (int n = -3; n <= 3; ++n) {
                std::array<double, 3> y = x;
                y[static_cast<size_t>(a)] += n * e;
                if (n != 0) at[n + 3] = flux(a, y);
            }
            for (size_t i = 0; i < 7; ++i) s[i] += (45.0 * (at[4][i] - at[2][i]) - 9.0 * (at[5][i] - at[1][i]) + (at[6][i] - at[0][i])) / (60.0 * e);
        }
        const Local l = local(x);
        s[5] -= l.sk;
        s[6] -= l.sw;
        return s;
    }
};

// Mean and root mean square of the relative errors of rho, k and omega after a run on n^3 cells, with a finer block in the middle if `patch`.
std::array<double, 6> error3(int n, bool patch, double t_end, double& f_low, double& f_high) {
    Rig3 r({{n, n, n}, {1, 1, 1}, {"periodic", "periodic", "periodic", "periodic", "periodic", "periodic"}, {{"mu", "1e-4"}, {"pr", "0.72"}}, patch ? 1 : 0});
    r.refine([](int, const std::array<double, 3>& x) { return std::abs(x[0] - 0.45) < 0.25 && std::abs(x[1] - 0.55) < 0.2 && std::abs(x[2] - 0.5) < 0.2; });
    const int N = r.m.num_leaves();
    std::map<std::array<double, 3>, int> where;
    std::vector<Exact3::V> S(static_cast<size_t>(N));
    for (int c = 0; c < N; ++c) where[r.at(c)] = c;
#pragma omp parallel for schedule(static)
    for (int c = 0; c < N; ++c) S[static_cast<size_t>(c)] = Exact3::source(r.at(c));
    r.model.distance = [](double, double, double) { return Exact3::d; };
    r.model.source = [&](double x, double y, double z, double* out) {
        const Exact3::V& s = S[static_cast<size_t>(where.at({x, y, z}))];
        out[0] = s[5];
        out[1] = s[6];
    };
    RhsSourceTerms flow;
    flow.add({[&](const CellMesh&, const Field&, State* R, int b, int e, double, const Field*) {
        for (int c = b; c < e; ++c) {
            const Exact3::V& s = S[static_cast<size_t>(c)];
            const double add[5] = {s[0], s[1], s[2], s[4], s[3]};
            for (int q = 0; q < 5; ++q) R[c - b][static_cast<size_t>(q)] += add[q];
        }
    }});
    r.ph.rhs_sources = &flow;
    r.again();
    r.fill([](const std::array<double, 3>& x) { return Exact3::q(x[0], x[1], x[2]); }, false);
    std::unique_ptr<TimeScheme> ts = make_time_scheme(TimeSchemeType::SSPRK2, 0.5);
    CellAdvance adv(r.m, r.e, *ts);
    double S_max = r.e.wave_speed(r.m, r.m.U);
    for (double t = 0.0; t < t_end * (1 - 1e-12);) {
        const double dt = std::min(0.5 * (2.0 / 3.0) / n / S_max, t_end - t);
        S_max = adv.step(dt, t);
        t += dt;
    }
    std::array<double, 6> err{};
    for (int c = 0; c < N; ++c) {
        const auto x = r.at(c);
        const Exact3::V q = Exact3::q(x[0], x[1], x[2]);
        const double off[3] = {r.m.U[c][0] / q[0] - 1.0, r.m.T[c][0] / r.m.U[c][0] / q[5] - 1.0, r.m.T[c][1] / r.m.U[c][0] / q[6] - 1.0};
        for (size_t v = 0; v < 3; ++v) {
            err[v] += std::abs(off[v]) * r.m.volume(c);
            err[v + 3] += off[v] * off[v] * r.m.volume(c);
        }
        f_low = std::min(f_low, r.e.sst_point(c).f1);
        f_high = std::max(f_high, r.e.sst_point(c).f1);
    }
    for (size_t v = 3; v < 6; ++v) err[v] = std::sqrt(err[v]);
    return err;
}

}   // namespace

TEST(sst3d_manufactured_solution_second_order) {
    const char* const longer = std::getenv("SST3D_CELLS");   // (the study: 64 cells on the finest mesh)
    const int finest = longer ? std::atoi(longer) : 40;
    for (const bool patch : {false, true}) {
        double f_low = 1.0, f_high = 0.0;
        const auto coarse = error3(finest / 2, patch, 0.1, f_low, f_high), fine = error3(finest, patch, 0.1, f_low, f_high);
        std::printf("    %s, F1 between %.3f and %.3f\n", patch ? "finer block" : "uniform", f_low, f_high);
        CHECK(f_low > 0.01 && f_high > 0.5 && f_high < 0.99);
        const char* names[6] = {"L1 rho", "L1 k", "L1 omega", "L2 rho", "L2 k", "L2 omega"};
        for (size_t v = 0; v < 6; ++v) {
            const double order = std::log2(coarse[v] / fine[v]);
            std::printf("    %-8s error %.3e %.3e  order %.2f\n", names[v], coarse[v], fine[v], order);
            CHECK(order >= 1.8);
        }
    }
}

namespace {

// A vortex ring's worth of flow through a refined region that moves, remeshed every step, three levels of an octree: the leaves with the flow, k and
// omega after `steps` steps. ranks = 0: serial.
struct Moving3 {
    bool uniform_k = true, sources = false, walls = false, road = false;   // walls: no-slip sides below (z) and in front (y); road: a side that moves in y
    bool block = false;   // instead of the moving region: every leaf refined once, and all of them joined after the first step
    int* alone = nullptr;   // counts the first leaves of a group whose rank owns none of the others
    const char* rec = "muscl";
    int steps = 8;
    int body = 0;   // 1: a sphere, 2: a plate at 15 degrees extruded along z, 3: a box from a file
    bool corner = false;   // the refined ball goes along an edge of the box, clear of a body's own leaves
    int* stands = nullptr;   // counts the road faces a body covers in part and the cells below both samples, over the ranks
};
using Leaves3 = std::map<std::array<int, 4>, std::array<State, 3>>;   // (the third: the part of the leaf that is fluid and what the output shows of the wall)

std::string moving3_file(int body);

Leaves3 run_moving3(const Moving3& sp, int ranks, double* totals = nullptr, long long* joined = nullptr) {
    Leaves3 out;
    std::mutex lock;
    const int R = std::max(ranks, 1);
    std::vector<std::string> error(static_cast<size_t>(R));
    FakeHub hub(R);
    const char *low = sp.walls ? "no_slip" : "periodic", *high = sp.walls ? "wall" : "periodic";
    const double dt = sp.body ? 0.003 : 0.006;
    std::vector<std::pair<std::string, std::string>> more = {{"reconstruction", sp.rec}};
    if (sp.road) more.push_back({"u_in", "1.3"});
    if (sp.body)
        for (const auto& kv : std::vector<std::pair<std::string, std::string>>{{"use_ibm", "true"}, {"ibm_shape", sp.body == 1 ? "Sphere" : sp.body == 2 ? "Airfoil" : "Surface"},
                                                                               {"ibm_file", moving3_file(sp.body)}, {"ibm_radius", "0.11"}, {"ibm_chord", "0.24"}, {"ibm_aoa", sp.body == 2 ? "15" : "0"},
                                                                               {"ibm_scale", "1"}, {"ibm_cx", sp.body == 2 ? "0.44" : "0.507"}, {"ibm_cy", sp.road ? "0.02" : "0.493"}, {"ibm_cz", "0.511"}})
            more.push_back(kv);
    std::vector<std::unique_ptr<Rig3>> rigs;   // (set up one after the other: a Simulation has global state)
    for (int r = 0; r < R; ++r) rigs.push_back(std::make_unique<Rig3>(Laid{{8, 8, 8}, {1, 1, 1}, {"periodic", "periodic", sp.road ? "moving_wall" : low, sp.road ? "wall" : high, sp.road ? "wall" : low, sp.road ? "wall" : high}, more, 2}));
    const auto body = [&](int rank) {
        try {
            Rig3& s = *rigs[static_cast<size_t>(rank)];
            s.model.no_sources = !sp.sources;
            CellMesh& m = s.m;
            const auto fill = [&](CellMesh& mm) {
                mm.U.assign(static_cast<size_t>(mm.num_leaves()), State{});
                mm.T = mm.U;
                for (int c = 0; c < mm.num_leaves(); ++c) {
                    const double x = mm.xc(c) - 0.4, y = mm.yc(c) - 0.5, z = mm.zc(c) - 0.45, g = std::exp(-40.0 * (x * x + y * y + z * z)), rho = 1.0 + 0.3 * g;
                    mm.U[c] = s.sim.fluid.prim_to_cons({rho, 1.0 - 6.0 * y * g + 3.0 * z * g, 0.4 + 6.0 * x * g, 2.0 - 0.3 * g, 0.3 - 3.0 * x * g});
                    mm.T[c][0] = rho * (sp.uniform_k ? 0.03 : 0.03 + 0.01 * std::sin(kTurn * x) * std::cos(kTurn * (y + z)));
                    mm.T[c][1] = rho * (sp.uniform_k ? 7.0 : 7.0 + 2.0 * std::cos(kTurn * (x - z)));
                }
            };
            int step = 0;
            const auto want = [&](const CellMesh& mm, int c, char& refine, char& join) {
                const double x = mm.xc(c) - (sp.corner ? 0.05 + 0.03 * step : 0.35 + 0.012 * step), y = mm.yc(c) - (sp.corner ? 0.05 : 0.5), z = mm.zc(c) - (sp.corner ? 0.05 : 0.45), r = std::sqrt(x * x + y * y + z * z);
                const int l = mm.level[c];
                if (sp.block) {
                    refine = step == 0 && l == 0;
                    join = step > 0;
                    return;
                }
                refine = l < 2 && r < (l == 0 ? 0.32 : 0.2);
                join = l > 0 && r > (l == 1 ? 0.34 : 0.22);
                if (sp.walls && std::min(mm.cj[c], mm.ck[c]) << (2 - l) < kSstWallCells) {
                    refine = l < 2;
                    join = 0;
                }
                if (sp.body) {   // the wall's band at the finest level
                    const double bx = mm.xc(c) - 0.507, by = mm.yc(c) - (sp.road ? 0.02 : 0.493), bz = sp.body == 2 ? 0.0 : mm.zc(c) - 0.511, e = std::sqrt(bx * bx + by * by + bz * bz) - 0.13;
                    if (l < 2 && e < 0.27) refine = 1;
                    if (e < 0.31) join = 0;
                }
            };
            CellIndicator ind;
            CellAdaptor ad(m, s.e, s.sim.fluid, ind);
            m.fill = ad.child_fill();
            const auto adapt = [&] {
                std::vector<char> rf(static_cast<size_t>(m.num_leaves())), cf(rf.size());
                for (int c = 0; c < m.num_leaves(); ++c) want(m, c, rf[c], cf[c]);
                const int before = m.num_leaves();
                if (m.adapt(rf, cf)) s.e.build(m);
                if (joined && m.num_leaves() < before) *joined += (before - m.num_leaves()) / 7;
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
                if (sp.alone)
                    for (int c = s.e.owned_begin(1); c < s.e.owned_end(1); ++c) {
                        if ((m.ci[c] | m.cj[c] | m.ck[c]) & 1) continue;
                        int siblings = 0;
                        for (int o = s.e.owned_begin(1); o < s.e.owned_end(1); ++o) siblings += m.ci[o] >> 1 == m.ci[c] >> 1 && m.cj[o] >> 1 == m.cj[c] >> 1 && m.ck[o] >> 1 == m.ck[c] >> 1;
                        const std::lock_guard<std::mutex> hold(lock);
                        *sp.alone += siblings == 1;
                    }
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
            for (step = 1; step <= sp.steps; ++step) {
                adv.step(dt, (step - 1) * dt);
                if (sp.body) s.e.solid_reset(m, m.U);   // (once per step, as a run does)
                if (par) par->remesh(ad);
                else adapt();
                adv.follow_mesh();
                if (!par && sp.body) {   // the distances kept through the remeshes are those of an engine that has seen no other mesh
                    CellFluxEngine anew(s.sim.fluid, s.sim.riemann, s.sim.muscl.get(), s.sim.boundaries);
                    anew.set_physics(s.ph);
                    anew.build(m);
                    CellMesh copy = m;
                    for (int l = 0; l <= m.max_level; ++l) anew.sst_limit(copy, copy.U, l);
                    CHECK(s.e.same_wall_distances(anew));
                }
            }
            std::map<int, State> wall;   // (every rank asks: the samples are exchanged)
            for (const auto& [leaf, w] : s.e.sst_wall_samples(m, m.U)) wall[leaf] = {0.0, w.tau, w.rho, w.h, w.tx};
            const std::lock_guard<std::mutex> hold(lock);
            if (sp.stands && ranks == 0) {   // (the tables of a whole mesh)
                const auto tables = s.e.sst_tables(m);
                for (const auto& near : tables.beside) sp.stands[0] += near.road;
                for (const auto& side : tables.sides) sp.stands[1] += side.open < 1.0;
            }
            for (int l = 0; l <= m.max_level; ++l)
                for (int c = s.e.owned_begin(l); c < s.e.owned_end(l); ++c) {
                    const double fluid = sp.body ? s.e.fluid_fraction(m, c) : 1.0;
                    out[{l, m.ci[c], m.cj[c], m.ck[c]}] = {m.U[c], m.T[c], wall.count(c) ? wall[c] : State{}};
                    out[{l, m.ci[c], m.cj[c], m.ck[c]}][2][0] = fluid;
                    if (totals)
                        for (int q = 0; q < (sp.body ? 4 : 3); ++q) totals[q] += (q < 2 ? m.T[c][static_cast<size_t>(q)] : m.U[c][q == 2 ? 0 : 3]) * m.volume(c) * fluid;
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

TEST(sst3d_uniform_k_and_the_totals_through_jumps_and_remeshes) {
    for (const char* rec : {"none", "muscl", "weno5"}) {
        Moving3 sp;
        sp.rec = rec;
        sp.steps = 20;
        double worst = 0.0, least = 1e300, most = 0.0, before[3] = {}, after[3] = {};
        long long joined = 0;
        int count[3] = {};
        for (const auto& [key, v] : run_moving3(sp, 0, nullptr, &joined)) {
            worst = std::max({worst, std::abs(v[1][0] / v[0][0] / 0.03 - 1.0), std::abs(v[1][1] / v[0][0] / 7.0 - 1.0)});
            least = std::min(least, v[0][0]);
            most = std::max(most, v[0][0]);
            ++count[key[0]];
        }
        sp.uniform_k = false;
        run_moving3(sp, 0, after);
        sp.steps = 0;
        run_moving3(sp, 0, before);
        double drift = 0.0;
        for (int q = 0; q < 3; ++q) drift = std::max(drift, std::abs(after[q] / before[q] - 1.0));
        std::printf("    %s: k and omega uniform to %.1e, drift of the totals %.1e, density %.3f to %.3f, leaves %d %d %d, %lld groups joined at least\n", rec, worst, drift, least, most,
                    count[0], count[1], count[2], joined);
        CHECK(worst < 1e-12 && drift < 1e-12 && most > 1.03 * least && count[0] > 0 && count[1] > 0 && count[2] > 0);
    }
}

TEST(sst3d_on_moving_levels_is_the_same_on_any_number_of_ranks) {
    for (const int kind : {0, 1, 2, 3, 4, 5, 6})   // 1: no-slip sides, 2 to 4: a sphere, an extruded plate, a box, 5: a road under the refined ball, 6: a box standing on it
        for (const char* rec : {"muscl", "weno5"}) {
            const bool walls = kind == 1;
            Moving3 sp;
            sp.uniform_k = false;
            sp.sources = true;
            sp.walls = walls;
            sp.road = kind >= 5;
            sp.corner = kind == 5;
            sp.body = kind == 5 ? 0 : kind == 6 ? 3 : std::max(kind - 1, 0);
            int stands[2] = {0, 0};
            sp.stands = kind == 6 ? stands : nullptr;
            sp.steps = sp.body ? 4 : 8;
            sp.rec = rec;
            const Leaves3 serial = run_moving3(sp, 0);
            for (const int ranks : {1, 2, 3, 5}) {
                const Leaves3 got = run_moving3(sp, ranks);
                bool same = got.size() == serial.size();
                for (const auto& [key, v] : got) {
                    const auto it = serial.find(key);
                    same = same && it != serial.end() && bits_equal({v[0], v[1], v[2]}, {it->second[0], it->second[1], it->second[2]});
                }
                CHECK(same);
                if (!same) std::printf("    %s, kind %d: %d ranks differ\n", rec, kind, ranks);
            }
            if (kind == 6) {
                std::printf("    %s, a box on the road: %d cells below both samples, %d road faces covered in part or whole\n", rec, stands[0], stands[1]);
                CHECK(stands[0] > 0 && stands[1] > 0);
            }
        }
}

TEST(sst3d_body_wall_law_keeps_its_geometric_distance_with_a_supplied_model_distance) {
    Rig3 r({{24, 24, 24}, {1, 1, 1}, {"periodic", "periodic", "periodic", "periodic", "periodic", "periodic"},
            {{"use_ibm", "true"}, {"ibm_shape", "Sphere"}, {"ibm_radius", "0.2"}, {"ibm_cx", "0.507"}, {"ibm_cy", "0.491"}, {"ibm_cz", "0.513"}}});
    r.e.sst_prepare(r.m);
    const auto reference = r.e.sst_tables(r.m).beside;
    CHECK(!reference.empty());
    r.model.distance = [](double, double, double) { return 1.0; };
    r.again();
    r.e.sst_prepare(r.m);
    const auto tables = r.e.sst_tables(r.m);
    CHECK(tables.beside.size() == reference.size());
    for (size_t i = 0; i < reference.size() && i < tables.beside.size(); ++i) {
        const auto& b = tables.beside[i];
        CHECK(b.leaf == reference[i].leaf && b.cut == reference[i].cut);
        CHECK((*tables.distance)[static_cast<size_t>(b.leaf)] == 1.0);
        CHECK(b.distance == reference[i].distance && b.distance < 1.0);
    }
}

TEST(sst3d_wall_samples_follow_renumbered_leaves) {
    Rig3 r({{16, 16, 16}, {1, 1, 1}, {"periodic", "periodic", "periodic", "periodic", "periodic", "periodic"},
            {{"use_ibm", "true"}, {"ibm_shape", "Sphere"}, {"ibm_radius", "0.12"}, {"ibm_cx", "0.507"}, {"ibm_cy", "0.491"}, {"ibm_cz", "0.513"}}, 1});
    r.refine([](int, const std::array<double, 3>& x) { return x[0] > 0.1; });
    r.e.sst_prepare(r.m);
    const auto before = r.e.sst_tables(r.m).beside;
    CHECK(!before.empty());
    // Refine a strip away from the body. Samples stay in place but their leaf numbers change.
    r.refine([](int, const std::array<double, 3>&) { return true; });
    r.e.sst_prepare(r.m);
    const auto after = r.e.sst_tables(r.m).beside;
    CHECK(before.size() == after.size());
    bool changed = false;
    for (size_t i = 0; i < before.size() && i < after.size(); ++i) {
        changed = changed || before[i].leaf != after[i].leaf;
        CHECK(before[i].cut == after[i].cut && before[i].distance == after[i].distance);
    }
    CHECK(changed);
    CellFluxEngine fresh(r.sim.fluid, r.sim.riemann, r.sim.muscl.get(), r.sim.boundaries);
    fresh.set_physics(r.ph);
    fresh.build(r.m);
    fresh.sst_prepare(r.m);
    CHECK(r.e.same_wall_distances(fresh));
}

TEST(sst3d_wall_distances_kept_through_remeshes) {
    // (run_moving3 compares them with those of a new engine after every step)
    for (const int body : {1, 2, 3}) {
        Moving3 sp;
        sp.body = body;
        sp.corner = true;
        sp.steps = 3;
        const Leaves3 early = run_moving3(sp, 0);
        sp.steps = 9;
        const Leaves3 late = run_moving3(sp, 0);
        bool other = early.size() != late.size();
        for (const auto& [key, v] : late) other = other || !early.count(key);
        CHECK(other);   // the leaves did change
    }
}

TEST(sst3d_leaves_that_join_across_ranks) {
    // a rank that makes the parent and owns only the first of the eight leaves reads k and omega of the others from its halo: they are declared for that
    // leaf (the faces of the groups before it read them too, but another rank may own those)
    Rig3 r({{4, 4, 4}, {1, 1, 1}, {"periodic", "periodic", "periodic", "periodic", "periodic", "periodic"}, {}, 1});
    r.refine([](int, const std::array<double, 3>&) { return true; });
    CHECK(r.m.num_leaves() == 512);
    for (int c = 0; c < r.m.num_leaves(); ++c) {
        if ((r.m.ci[c] | r.m.cj[c] | r.m.ck[c]) & 1) continue;
        std::vector<int> reads;
        r.e.source_dependencies(r.m, c, reads);
        for (int o = 1; o < 8; ++o) CHECK(std::count(reads.begin(), reads.end(), r.m.find(1, r.m.ci[c] + (o & 1), r.m.cj[c] + (o >> 1 & 1), r.m.ck[c] + (o >> 2))) > 0);
    }
    Moving3 sp;
    sp.uniform_k = false;
    sp.block = true;
    sp.steps = 1;
    const Leaves3 serial = run_moving3(sp, 0);
    CHECK(serial.size() == 512);
    int alone = 0;
    sp.alone = &alone;
    for (int ranks = 2; ranks <= 7; ++ranks) {
        const Leaves3 got = run_moving3(sp, ranks);
        bool same = got.size() == serial.size();
        for (const auto& [key, v] : got) {
            const auto it = serial.find(key);
            same = same && it != serial.end() && bits_equal({v[0], v[1]}, {it->second[0], it->second[1]});
        }
        CHECK(same);
    }
    std::printf("    %d groups with their first leaf alone on its rank\n", alone);
    CHECK(alone > 0);
}

namespace {

// A box [lo, hi] given in the axes of a case, as an STL file in those of the mesh.
std::string box_file(const char* name, const double* lo, const double* hi, const Lay& lay) {
    const int face[12][3] = {{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4}, {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}};   // outward; corner = bits x, y, z
    const std::filesystem::path f = tmp_dir() / name;
    std::ofstream out(f);
    out.precision(17);
    out << "solid box\n";
    for (const auto& t : face) {
        out << "facet normal 0 0 0\nouter loop\n";
        for (const int v : t) {
            double x[3];
            for (int d = 0; d < 3; ++d) {
                int a = 0;
                while (lay.axis[a] != d) ++a;
                x[d] = v >> d & 1 ? hi[a] : lo[a];
            }
            out << "vertex " << x[0] << " " << x[1] << " " << x[2] << "\n";
        }
        out << "endloop\nendfacet\n";
    }
    out << "endsolid box\n";
    return f.string();
}

// The section of a flat body of length 1 and the given thickness with short wedges as ends.
std::string flat_file(const char* name, double thickness) {
    const std::filesystem::path f = tmp_dir() / name;
    std::ofstream out(f);
    out.precision(17);
    const double t = 0.5 * thickness;
    out << "1 0\n0.98 " << t << "\n0.02 " << t << "\n0 0\n0.02 " << -t << "\n0.98 " << -t << "\n1 0\n";
    return f.string();
}

// The centre of a leaf's fluid beside the wall (a sliver: its master's), the leaf's own centre elsewhere.
std::array<double, 3> fluid_centre(const Rig3& r, int c) {
    const CutWall3& w = *r.e.cut_wall3();
    const Mesh& wm = w.mesh();
    const int i = r.m.ci[c] - w.geometry().i0, j = r.m.cj[c] - w.geometry().j0, k = r.m.ck[c] - w.geometry().k0;
    if (i >= 0 && i < wm.nx && j >= 0 && j < wm.ny && k >= 0 && k < wm.nz) {
        const int cell = wm.cell(i, j, k);
        const std::vector<int>& zone = w.zone();
        if (std::binary_search(zone.begin(), zone.end(), cell)) return w.position(cell);
    }
    return {r.m.xc(c), r.m.yc(c), r.m.zc(c)};
}

// A plate at 15 degrees, extruded along a periodic z, 80 x 80 x 6 cells, with the frame of its upper side.
struct Inclined {
    static constexpr double h = 0.0125, half = 0.05, cx = 0.3, cy = 0.45;
    const double angle = 15.0 * kTurn / 360.0, tx = std::cos(angle), ty = -std::sin(angle);
    Rig3 r;
    explicit Inclined(const std::string& file, const char* span = "periodic")
        : r({{80, 80, 6}, {1, 1, 0.075}, {"transmissive", "transmissive", "wall", "wall", span, span},
             {{"mu", "4.2e-6"}, {"use_ibm", "true"}, {"ibm_shape", "Airfoil"}, {"ibm_file", file}, {"ibm_chord", "0.8"}, {"ibm_aoa", "15"}, {"ibm_cx", "0.3"}, {"ibm_cy", "0.45"}}}) {}
    // the distance from the upper side and the place along it
    std::array<double, 2> place(int c) const {
        const std::array<double, 3> x = fluid_centre(r, c);
        return {-(x[0] - cx) * ty + (x[1] - cy) * tx - half, (x[0] - cx) * tx + (x[1] - cy) * ty};
    }
    // a flow along the wall, `turn` from its slope towards z
    void flow(const std::function<double(double)>& speed, double turn) {
        r.m.T.assign(static_cast<size_t>(r.m.num_leaves()), State{});
        for (int c = 0; c < r.m.num_leaves(); ++c) {
            const double u = speed(place(c)[0]);
            r.m.U[c] = r.sim.fluid.prim_to_cons({1.0, u * std::cos(turn) * tx, u * std::cos(turn) * ty, 18.0, u * std::sin(turn)});
            r.m.T[c] = {0.004, 50.0, 0.0, 0.0, 0.0};
        }
    }
    bool beside(int c) const {
        const auto [d, along] = place(c);
        return r.e.fluid_fraction(r.m, c) > 0.0 && std::abs(d) < 1.5 * h && along > 0.0 && along < 0.4;
    }
};

std::string moving3_file(int body) {
    const double lo[3] = {-0.1, -0.05, -0.08}, hi[3] = {0.1, 0.05, 0.08};
    return body == 2 ? flat_file("sst3d_flat24.dat", 0.35) : body == 3 ? box_file("sst3d_moving.stl", lo, hi, {}) : std::string();
}

}   // namespace

TEST(sst3d_wall_of_a_body_along_the_grid_is_a_no_slip_side) {
    // the layer above a no-slip side and above a box (an STL file) or a section extruded along z that ends on the same grid plane, the wall normal along
    // each axis, the flow turned in the plane of the wall: the same friction, omega and residuals in the middle of the body
    const double turn = 0.6;
    const Lay lays[4] = {{{0, 1, 2}}, {{1, 0, 2}}, {{0, 2, 1}}, {{0, 1, 2}}};   // normals y, x, z; the last: the extruded section
    for (int way = 0; way < 4; ++way) {
        const Lay& lay = lays[way];
        const bool section = way == 3;
        const double lo[3] = {0.1, 0.1, 0.1}, hi[3] = {0.9, 0.2, 0.5};
        std::vector<std::pair<std::string, std::string>> body = {{"mu", "1e-5"}, {"use_ibm", "true"}};
        if (section)
            for (const auto& kv : std::vector<std::pair<std::string, std::string>>{{"ibm_shape", "Airfoil"}, {"ibm_file", flat_file("sst3d_flat.dat", 0.1 / 0.8)}, {"ibm_chord", "0.8"}, {"ibm_cx", "0.3"}, {"ibm_cy", "0.15"}})
                body.push_back(kv);
        else
            for (const auto& kv : std::vector<std::pair<std::string, std::string>>{{"ibm_shape", "Surface"}, {"ibm_file", box_file("sst3d_box.stl", lo, hi, lay)}, {"ibm_scale", "1"}, {"ibm_cx", "0"}, {"ibm_cy", "0"}, {"ibm_cz", "0"}, {"ibm_aoa", "0"}})
                body.push_back(kv);
        const char* span = section ? "periodic" : "wall";
        Rig3 side({{40, 24, 24}, {1.0, 0.6, 0.6}, {"wall", "wall", "no_slip", "wall", span, span}, {{"mu", "1e-5"}}}, lay);
        Rig3 wall({{40, 32, 24}, {1.0, 0.8, 0.6}, {"wall", "wall", "wall", "wall", span, span}, body}, lay);
        std::map<std::array<int, 3>, double> tau[2];
        Rows got[2];
        for (int b = 0; b < 2; ++b) {
            Rig3& r = b ? wall : side;
            r.fill([&](const std::array<double, 3>& x) {
                const double d = std::abs(x[1] - 0.2 * b), u = std::pow(d, 0.15);
                return std::array<double, 7>{1.0, u * std::cos(turn), 0.0, u * std::sin(turn), 18.0, 0.004 * (1.0 - d), 2.0 / d};
            });
            for (const auto& [key, row] : r.pass())
                if (key[2] - 8 * b >= 0 && key[2] - 8 * b < 20 && key[1] >= 14 && key[1] < 26 && key[3] >= 10 && key[3] < 14) got[b][{0, key[1], key[2] - 8 * b, key[3]}] = row;
            for (const auto& [leaf, s] : r.e.sst_wall_samples(r.m, r.m.U)) {
                const auto k = r.key(leaf);
                if (k[2] == 8 * b && k[1] >= 14 && k[1] < 26 && k[3] >= 10 && k[3] < 14) tau[b][{k[1], k[3], 0}] = s.tau;
            }
        }
        double friction = 0.0, energy = 0.0, size = 0.0;
        for (const auto& [k, t] : tau[0]) friction = std::max(friction, std::abs(tau[1][k] / t - 1.0));
        for (auto& [k, row] : got[0]) size = std::max(size, std::abs(row[4]));
        for (auto& [k, row] : got[0]) {   // (the energy apart: the work of the shear at a face of the wall's band takes the fits' velocity there)
            energy = std::max(energy, std::abs(row[4] - got[1][k][4]) / size);
            got[1][k][4] = row[4];
            for (const size_t q : {size_t{0}}) {
                CHECK(std::abs(row[q]) < 1e-10 && std::abs(got[1][k][q]) < 1e-10);   // (no mass moves)
                row[q] = got[1][k][q] = 1.0;
            }
        }
        const double worst = difference(got[1], got[0], false);
        std::printf("    normal along %c%s: friction %.1e, residuals, omega and eddy viscosity %.1e, energy %.1e\n", "yxzy"[way], section ? " (section)" : "", friction, worst, energy);
        CHECK(tau[0].size() == 48 && tau[1].size() == 48 && got[0].size() == got[1].size());
        CHECK(friction < 1e-10 && worst < 1e-10 && energy < 0.02);
    }
}

TEST(sst3d_wall_law_along_an_inclined_wall_with_a_flow_across) {
    const double tau0 = 1.6e-3, turn = 0.6;
    Inclined s(flat_file("sst3d_flat15.dat", 0.125));
    const auto law = [&](double d) {   // the speed at the distance d whose shear is tau0
        double lo = 0.0, hi = 5.0;
        for (int it = 0; it < 60; ++it) {
            const double mid = 0.5 * (lo + hi);
            (CutWall3::channel_sample({1.0, mid, 0.0, 18.0, 0.0}, d, 4.2e-6, 3.5, s.r.sim.p.pr).tau < tau0 ? lo : hi) = mid;
        }
        return 0.5 * (lo + hi);
    };
    s.flow([&](double d) { return law(std::max(d, 1e-4)); }, turn);
    s.r.e.sst_limit(s.r.m, s.r.m.U, 0);
    s.r.pass();
    double sum = 0.0, sq = 0.0, across = 0.0;
    int n = 0;
    for (const auto& [leaf, sample] : s.r.e.sst_wall_samples(s.r.m, s.r.m.U)) {
        if (!s.beside(leaf)) continue;
        const double off = sample.tau / tau0 - 1.0;
        sum += off;
        sq += off * off;
        across = std::max(across, std::abs(sample.tx / sample.tau / (std::cos(turn) * s.tx) - 1.0));
        ++n;
    }
    std::printf("    %d cut cells: shear off by %.1e in the mean, %.1e rms, its direction by %.1e\n", n, sum / n, std::sqrt(sq / n), across);
    CHECK(n > 100 && std::sqrt(sq / n) < 0.01 && across < 1e-12);
}

TEST(sst3d_redistribution_keeps_a_straight_shear_along_a_wall) {
    Inclined s(flat_file("sst3d_flat15.dat", 0.125));
    s.flow([](double d) { return 0.5 + 4.0 * d; }, 0.6);
    s.r.pass();
    Field U = s.r.m.U, T = s.r.m.T;
    s.r.e.cut_post_stage(s.r.m, U, 0, &T);
    double worst = 0.0;
    int cells = 0;
    for (int c = 0; c < s.r.m.num_leaves(); ++c) {
        if (!s.beside(c)) continue;
        for (const int q : {1, 2, 4}) worst = std::max(worst, std::abs(U[c][q] - s.r.m.U[c][q]));
        worst = std::max({worst, std::abs(T[c][0] - s.r.m.T[c][0]), std::abs(T[c][1] / s.r.m.T[c][1] - 1.0)});
        ++cells;
    }
    std::printf("    %d cells beside the wall: momentum, k and omega changed by %.1e at most\n", cells, worst);
    CHECK(cells > 300 && worst < 1e-12);
}

TEST(sst3d_uniform_k_the_totals_and_the_energy_past_a_body) {
    for (const int body : {1, 2, 3})
        for (const char* rec : {"none", "muscl", "weno5"}) {
            Moving3 sp;
            sp.rec = rec;
            sp.body = body;
            double worst = 0.0, drift[2] = {};
            for (const int ranks : {0, 3})
                for (const auto& [key, v] : run_moving3(sp, ranks))
                    if (v[2][0] > 0.0) worst = std::max({worst, std::abs(v[1][0] / v[0][0] / 0.03 - 1.0), std::abs(v[1][1] / v[0][0] / 7.0 - 1.0)});
            for (const bool sources : {false, true}) {   // (with the sources the totals of k and omega change; the wall at rest does no work on the gas)
                sp.uniform_k = !sources;
                sp.sources = sources;
                double before[4] = {}, after[4] = {};
                sp.steps = 8;   // (the slivers start with a state of their own, which goes in the first steps)
                run_moving3(sp, 0, before);
                sp.steps = 16;
                run_moving3(sp, 0, after);
                for (int q = sources ? 2 : 0; q < 4; ++q) drift[sources] = std::max(drift[sources], std::abs(after[q] / before[q] - 1.0));
            }
            std::printf("    %s, %s: k and omega uniform to %.1e, drift of the totals of k, omega, mass and energy %.1e, of mass and energy with the sources %.1e\n",
                        body == 1 ? "sphere" : body == 2 ? "extruded plate" : "box from a file", rec, worst, drift[0], drift[1]);
            CHECK(worst < 1e-12 && drift[0] < 1e-12 && drift[1] < 1e-12);
        }
}

TEST(sst3d_flow_that_varies_along_an_extruded_wall) {
    // every quantity varies along z: moved by some layers through the periodic seam, the residuals move with it
    Inclined s(flat_file("sst3d_flat15.dat", 0.125));
    std::vector<Rows> got;
    for (const int by : {0, 1, 4}) {
        Rig3& r = s.r;
        r.m.T.assign(static_cast<size_t>(r.m.num_leaves()), State{});
        for (int c = 0; c < r.m.num_leaves(); ++c) {
            const double d = s.place(c)[0], a = kTurn * ((r.m.ck[c] + 6 - by) % 6) / 6.0, u = 0.5 + 4.0 * d;
            r.m.U[c] = r.sim.fluid.prim_to_cons({1.0 + 0.1 * std::sin(a), u * s.tx, u * s.ty, 18.0 + std::cos(a), 0.3 + 0.2 * std::cos(a)});
            r.m.T[c] = {0.004 * (1.0 + 0.5 * std::sin(a + 1.0)), 50.0 * (1.0 + 0.4 * std::cos(a)), 0.0, 0.0, 0.0};
        }
        r.e.sst_limit(r.m, r.m.U, 0);
        Rows moved;
        for (const auto& [key, row] : r.pass())
            if (const int c = r.m.find(0, key[1], key[2], key[3]); r.e.fluid_fraction(r.m, c) > 0.0) moved[{0, key[1], key[2], (key[3] + 6 - by) % 6}] = row;
        got.push_back(moved);
    }
    const double one = difference(got[1], got[0], false), four = difference(got[2], got[0], false);
    std::printf("    moved by one layer %.1e, by four %.1e\n", one, four);
    CHECK(got[0].size() > 30000 && one < 1e-12 && four < 1e-12);
}

TEST(sst3d_uniform_k_with_an_open_side_along_an_extruded_wall) {
    // the wall's band reaches the sides z: gas that enters or leaves there carries k and omega with it, the residual of rho k is k times that of rho
    Inclined s(flat_file("sst3d_flat15.dat", 0.125), "transmissive");
    s.r.model.no_sources = true;
    for (int c = 0; c < s.r.m.num_leaves(); ++c) {
        const double z = s.r.m.zc(c) / 0.075, rho = 1.0 + 0.1 * z;
        s.r.m.U[c] = s.r.sim.fluid.prim_to_cons({rho, 0.8 * s.tx, 0.8 * s.ty, 18.0, 0.5 + 0.3 * z});
    }
    s.r.m.T.assign(s.r.m.U.size(), State{});
    for (size_t c = 0; c < s.r.m.U.size(); ++c) s.r.m.T[c] = {0.03 * s.r.m.U[c][0], 7.0 * s.r.m.U[c][0], 0.0, 0.0, 0.0};
    double worst = 0.0, ends = 0.0;
    for (const auto& [key, row] : s.r.pass()) {
        const int c = s.r.m.find(0, key[1], key[2], key[3]);
        if (!(s.r.e.fluid_fraction(s.r.m, c) > 0.0)) continue;
        if ((key[3] == 0 || key[3] == 5) && s.beside(c)) ends = std::max(ends, std::abs(row[0]));
        worst = std::max({worst, std::abs(row[5] - 0.03 * row[0]) / 0.03, std::abs(row[6] - 7.0 * row[0]) / 7.0});
    }
    std::printf("    k and omega off by %.1e of the density residual beside the wall at the sides, %.1e\n", worst / ends, ends);
    CHECK(ends > 1.0 && worst < 1e-12 * ends);
}

TEST(sst3d_heat_past_a_body_at_rest_follows_the_eddy_viscosity) {
    // a gas at rest with one pressure and one eddy viscosity: only heat moves, in proportion to the conductivity c_p (mu / Pr + mu_t / 0.9)
    for (const char* shape : {"Sphere", "Airfoil"}) {
        const bool sphere = shape[0] == 'S';
        std::vector<std::pair<std::string, std::string>> body = {{"use_ibm", "true"}, {"ibm_shape", shape}, {"ibm_radius", "0.2"}, {"ibm_cx", sphere ? "0.507" : "0.4"}, {"ibm_cy", "0.491"}, {"ibm_cz", "0.513"}};
        if (!sphere) body.insert(body.end(), {{"ibm_file", flat_file("sst3d_heat.dat", 0.3)}, {"ibm_chord", "0.4"}, {"ibm_aoa", "15"}});
        Rig3 r({{24, 24, 24}, {1, 1, 1}, {"periodic", "periodic", "periodic", "periodic", "periodic", "periodic"}, body});
        Rows got[2];
        for (int with = 0; with < 2; ++with) {
            r.fill([&](const std::array<double, 3>& x) {
                const double rho = 1.0 + 0.2 * std::sin(kTurn * x[0]) * std::cos(kTurn * (x[1] - x[2]));
                return std::array<double, 7>{rho, 0.0, 0.0, 0.0, 18.0, 0.0, 1.0};
            }, false);
            for (int c = 0; c < r.m.num_leaves(); ++c) r.m.T[c] = {0.02 * with, 5.0 * r.m.U[c][0], 0.0, 0.0, 0.0};   // mu_t = rho k / omega = 0.004
            got[with] = r.pass();
        }
        const double mu_t = 0.004, ratio = (0.001 / r.sim.p.pr + mu_t / 0.9) / (0.001 / r.sim.p.pr);
        double size = 0.0, worst = 0.0, cut = 0.0;
        for (const auto& [key, row] : got[0]) size = std::max(size, std::abs(row[4]) * ratio);
        for (const auto& [key, row] : got[1]) {
            const double fluid = r.e.fluid_fraction(r.m, r.m.find(0, key[1], key[2], key[3])), off = std::abs(row[4] - ratio * got[0].at(key)[4]) / size;
            if (fluid > 0.0) worst = std::max(worst, off);
            if (fluid > 0.0 && fluid < 1.0) cut = std::max(cut, std::abs(row[4]) / size);
        }
        std::printf("    %s: heat in the cut cells %.2f of the largest, off the ratio %.4f by %.1e\n", shape, cut, ratio, worst);
        CHECK(cut > 0.1 && worst < 1e-10);
    }
}
TEST(sst3d_time_step_speed_of_the_cut_cells) {
    // the bound of a cut cell written out: the one of a whole cell with the eddy viscosity over the part f of it that is gas, and the shear on its wall.
    // A box that leaves 0.7 of the cells beside its sides
    const double h = 1.0 / 24, f = 0.7, u[3] = {0.7, -0.4, 0.5}, mu = 2e-4, mu_t = 0.004, lo[3] = {(8 + f) * h, (8 + f) * h, (9 + f) * h}, hi[3] = {(16 - f) * h, (15 - f) * h, (16 - f) * h};
    Rig3 r({{24, 24, 24}, {1, 1, 1}, {"periodic", "periodic", "periodic", "periodic", "periodic", "periodic"},
            {{"mu", "0.0002"}, {"use_ibm", "true"}, {"ibm_shape", "Surface"}, {"ibm_file", box_file("sst3d_speed.stl", lo, hi, {})}, {"ibm_scale", "1"}, {"ibm_cx", "0"}, {"ibm_cy", "0"}, {"ibm_cz", "0"}}});
    r.fill([&](const std::array<double, 3>&) { return std::array<double, 7>{1.0, u[0], u[1], u[2], 1.5, 0.02, 5.0}; }, false);
    r.pass();
    const double len = 2.0 * h / 3.0, cp = 3.5, whole = 0.7 + std::sqrt(1.4 * 1.5) + 2.0 * len * 3.0 / (h * h) * (std::max(4.0 / 3.0 * (mu + mu_t), 0.4 * cp * (mu / r.sim.p.pr + mu_t / 0.9)) + 1e-12);
    double want = 0.0, drag = 0.0;
    int sides = 0;
    for (const auto& [leaf, s] : r.e.sst_wall_samples(r.m, r.m.U)) {
        if (std::abs(r.e.fluid_fraction(r.m, leaf) - f) > 1e-9) continue;   // (an edge or a corner)
        const double x[3] = {r.m.xc(leaf), r.m.yc(leaf), r.m.zc(leaf)};
        double along = 0.0;   // the speed along the side: without the component across it
        for (size_t a = 0; a < 3; ++a) along += x[a] > lo[a] && x[a] < hi[a] ? u[a] * u[a] : 0.0;
        const double shear = 2.0 * len * s.tau / std::sqrt(along) / (f * h);
        want = std::max(want, whole / f + shear);
        drag = std::max(drag, shear);
        ++sides;
    }
    std::printf("    %d cells beside the sides: speed %.6f, written out %.6f, of it the shear %.4f\n", sides, r.speed, want, drag);
    CHECK(sides > 100 && drag > 1e-4 * want);
    CHECK_NEAR(r.speed, want, 1e-10 * want);
}
TEST(sst3d_nothing_outside_a_body_reads_k_inside_it) {
    for (const char* rec : {"none", "muscl", "weno5"}) {
        Rig3 r({{24, 24, 24}, {1, 1, 1}, {"periodic", "periodic", "wall", "wall", "periodic", "periodic"},
                {{"reconstruction", rec}, {"use_ibm", "true"}, {"ibm_shape", "Sphere"}, {"ibm_radius", "0.2"}, {"ibm_cx", "0.507"}, {"ibm_cy", "0.491"}, {"ibm_cz", "0.513"}}});
        r.fill([](const std::array<double, 3>& x) -> std::array<double, 7> {
            return {1.0 + 0.1 * std::sin(kTurn * x[0]), 0.5, 0.1 * std::sin(kTurn * x[1]), 0.2, 18.0, 0.03 + 0.01 * std::sin(kTurn * x[0]) * std::cos(kTurn * (x[1] + x[2])), 7.0 + 2.0 * std::cos(kTurn * x[0])};
        });
        const Rows before = r.pass();
        int inside = 0, differ = 0;
        for (int c = 0; c < r.m.num_leaves(); ++c)
            if (!(r.e.fluid_fraction(r.m, c) > 0.0)) {
                r.m.T[c][0] *= 1.0 + 40.0 * r.m.xc(c);
                r.m.T[c][1] *= 0.1;
                ++inside;
            }
        for (const auto& [key, row] : r.pass()) differ += r.e.fluid_fraction(r.m, r.m.find(0, key[1], key[2], key[3])) > 0.0 && row != before.at(key);
        std::printf("    %s: %d cells inside, %d outside differ\n", rec, inside, differ);
        CHECK(inside > 200 && differ == 0);
    }
}

TEST(sst_blocks_without_inner_faces_equal_the_face_list_bit_for_bit) {
    // The flow, k and omega on a mesh whose regular blocks have no faces between their leaves (the sweeps take them) against a mesh with all
    // faces on the face list: 2-D and 3-D, uniform and refined in the middle, periodic and with a wall, an inlet and an outlet.
    int n = 0;
    for (const int dim : {2, 3})
        for (const char* rec : {"none", "muscl", "weno5"})
            for (const bool sides : {false, true})
                for (const int levels : {0, 1}) {
                    Laid laid = dim == 2 ? Laid{{64, 48, 1}, {1.6, 1.2, 1.0}, {"periodic", "periodic", "periodic", "periodic", "periodic", "periodic"}}
                                         : Laid{{32, 24, 24}, {1.6, 1.2, 1.2}, {"periodic", "periodic", "periodic", "periodic", "periodic", "periodic"}};
                    if (sides) {
                        laid.bc[0] = "vel_inlet";
                        laid.bc[1] = "outlet";
                        laid.bc[levels ? 3 : 2] = "wall";
                        laid.bc[levels ? 2 : 3] = levels ? "wall" : "no_slip";   // (the model wants the finest level beside a no-slip side)
                    }
                    laid.more = {{"reconstruction", rec}, {"boundary_order", std::string(rec) == "none" ? "1" : "2"}, {"u_in", "0.6"}};
                    if (std::string(rec) == "weno5") laid.more.push_back({"time_scheme", "SSP Runge-Kutta 3"});
                    laid.levels = levels;
                    Rig3 r(laid);
                    const CellMesh& a = r.m;
                    r.refine([&](int, const std::array<double, 3>& x) { return std::abs(x[0] - 0.8) < 0.45 && std::abs(x[1] - 0.6) < 0.3 && (dim == 2 || std::abs(x[2] - 0.6) < 0.3); });
                    r.fill([&](const std::array<double, 3>& x) {
                        const double X = kTurn * x[0] / 1.6, Y = kTurn * x[1] / 1.2, Z = dim == 3 ? kTurn * x[2] / 1.2 : 0.3;
                        return std::array<double, 7>{1.0 + 0.2 * std::sin(X) * std::cos(Y + Z), 0.5 + 0.4 * std::sin(2 * Y) * std::cos(Z), 0.3 * std::cos(X + Z), dim == 3 ? 0.2 * std::sin(X - Y) : 0.0,
                                                     2.0 + 0.3 * std::cos(X) * std::sin(Y), 0.02 * (1.3 + std::sin(X + 2 * Y) * std::cos(Z)), 3.0 * (1.4 + std::cos(2 * X) * std::sin(Y - Z))};
                    });
                    Field R;
                    const double S = r.e.residual(r.m, r.m.U, R);
                    BlockRule rule{std::string(rec) == "weno5" ? 3 : 2, true, {}, CellFluxEngine::swept_sides(r.sim.boundaries, r.sim.muscl.get())};
                    rule.apart = CellFluxEngine::apart_sides(r.sim.boundaries, r.sim.riemann, true);
                    const Mesh& u = r.sim.mesh;
                    const auto wraps = [&](Face f) { return r.sim.boundaries.type(f) == BCType::Periodic; };
                    CellMesh b = dim == 2 ? CellMesh(u.Lx, u.Ly, u.nx, u.ny, levels, wraps(Face::Left), wraps(Face::Bottom), u.x0, u.y0, rule)
                                          : CellMesh::make_3d(u.Lx, u.Ly, u.Lz, u.nx, u.ny, u.nz, levels, wraps(Face::Left), wraps(Face::Bottom), wraps(Face::Front), u.x0, u.y0, u.z0, rule);
                    if (dim == 2) b.assign_leaves(a.level, a.ci, a.cj);
                    else b.assign_leaves(a.level, a.ci, a.cj, a.ck);
                    CHECK(b.level == a.level && b.ci == a.ci && b.cj == a.cj && b.faces.size() < a.faces.size());
                    b.U = a.U;
                    b.T = a.T;
                    for (const int threads : {1, 3, 7}) {
#ifdef _OPENMP
                        omp_set_num_threads(threads);
#endif
                        CellFluxEngine e(r.sim.fluid, r.sim.riemann, r.sim.muscl.get(), r.sim.boundaries);
                        e.set_physics(r.ph);
                        e.build(b);
                        Field Rb;
                        const double Sb = e.residual(b, b.U, Rb);
                        CHECK(S == Sb && std::isfinite(S) && bits_equal(R, Rb));
                        const auto &kw = r.e.sst_residual(), &kwb = e.sst_residual();
                        CHECK(kw.size() == kwb.size() && !kw.empty() && std::memcmp(kw.data(), kwb.data(), kw.size() * sizeof kw[0]) == 0);
                        ++n;
                    }
#ifdef _OPENMP
                    omp_set_num_threads(omp_get_num_procs());
#endif
                }
    CHECK(n == 72);
}

// --- a road: a y side that moves along x (moving_wall) ---

namespace {

// A mesh over a road, refined at random so that every pair of levels meets on it.
void refine_over_road(Rig3& r, unsigned seed) {
    std::mt19937 rng(seed);
    r.refine([&](int, const std::array<double, 3>& x) { return x[1] < 0.5 && rng() % 100 < 30; });
}

}   // namespace

TEST(sst_road_seen_from_another_frame_is_the_same_wall) {
    // a flow without change along x, rough across it: beside a no-slip side, and the same seen by someone who moves at -V, for whom the side is a road at V.
    // Every balance is that of the other frame: the momentum's gains V times the mass's, the energy's V times the momentum's and V^2 / 2 times the mass's.
    const double V = 0.9;
    for (const int dim : {2, 3})
        for (const bool below : {true, false})
            for (const char* rec : {"none", "muscl", "weno5"}) {
                const auto laid = [&](const char* wall) {
                    Laid c{{6, 14, dim == 3 ? 7 : 1}, {0.6, 1.1, 0.8}, {"periodic", "periodic", below ? wall : "wall", below ? "wall" : wall, "periodic", "periodic"},
                           {{"reconstruction", rec}, {"boundary_order", std::string(rec) == "none" ? "1" : "2"}, {"u_in", "0.9"}, {"v_in", "0"}}};
                    if (std::string(rec) == "weno5") c.more.push_back({"time_scheme", "SSP Runge-Kutta 3"});
                    return c;
                };
                Rig3 still(laid("no_slip")), road(laid("moving_wall"));
                const auto flow = [&](double shift) {
                    return [=](const std::array<double, 3>& x) {
                        const double Y = 9.0 * x[1], Z = dim == 3 ? kTurn * x[2] / 0.8 : 0.4;
                        return std::array<double, 7>{1.0 + 0.2 * std::sin(3.1 * Y + Z), 0.7 + 0.5 * std::sin(2.3 * Y - Z) + shift, 0.2 * std::sin(1.7 * Y) * std::cos(Z), dim == 3 ? 0.3 * std::cos(Y + Z) : 0.0,
                                                     2.0 + 0.3 * std::cos(2.7 * Y + 2 * Z), 0.02 * (1.3 + std::sin(2 * Y + Z)), 5.0 * (1.4 + std::cos(3 * Y - Z))};
                    };
                };
                still.fill(flow(0.0));
                road.fill(flow(V));
                const Rows a = still.pass(), b = road.pass();
                double size[9] = {}, worst = 0.0;
                Rows want = a;
                for (auto& [key, r] : want) {
                    r[4] += V * r[1] + 0.5 * V * V * r[0];
                    r[1] += V * r[0];
                    for (size_t q = 0; q < 9; ++q) size[q] = std::max(size[q], std::abs(r[q]));
                }
                size[1] = size[2] = size[3] = std::max({size[1], size[2], size[3]});
                for (const auto& [key, r] : b)
                    for (size_t q = 0; q < 9; ++q) worst = std::max(worst, std::abs(r[q] - want.at(key)[q]) / size[q]);
                const double mark = std::string(rec) == "weno5" ? 1e-6 : 1e-12;   // (its smoothness indicators are weighed against the values themselves: not the same from another frame)
                CHECK(worst < mark);
                if (!(worst < mark)) std::printf("    %d-D, %s, %s: %.2e\n", dim, rec, below ? "below" : "above", worst);
            }
}

TEST(sst_road_at_rest_is_a_no_slip_side_bit_for_bit) {
    for (const int dim : {2, 3})
        for (const char* rec : {"none", "muscl", "weno5"}) {
            const auto laid = [&](const char* wall) {
                Laid c{{12, 10, dim == 3 ? 8 : 1}, {1.2, 1.0, 0.8}, {"vel_inlet", "outlet", wall, "wall", "wall", "wall"}, {{"reconstruction", rec}, {"u_in", "0"}, {"v_in", "0"}}};
                if (std::string(rec) == "weno5") c.more.push_back({"time_scheme", "SSP Runge-Kutta 3"});
                return c;
            };
            Rig3 a(laid("no_slip")), b(laid("moving_wall"));
            const auto flow = [&](const std::array<double, 3>& x) {
                return std::array<double, 7>{near_one(7 * x[0] + 5 * x[1]), 0.5 + 0.4 * std::sin(6 * x[1] + 3 * x[2]), 0.2 * std::cos(5 * x[0]), dim == 3 ? 0.2 * std::sin(4 * x[0] + 7 * x[1]) : 0.0,
                                             2.0 + 0.2 * std::sin(8 * x[1]), 0.02 * near_one(9 * x[1]), 5.0 * near_one(6 * x[0])};
            };
            a.fill(flow);
            b.fill(flow);
            Field Ra, Rb;
            const double Sa = a.e.residual(a.m, a.m.U, Ra), Sb = b.e.residual(b.m, b.m.U, Rb);
            CHECK(Sa == Sb && bits_equal(Ra, Rb) && bits_equal(a.m.T, b.m.T));
            CHECK(std::memcmp(a.e.sst_residual().data(), b.e.sst_residual().data(), a.e.sst_residual().size() * sizeof a.e.sst_residual()[0]) == 0);
        }
}

TEST(sst_road_does_nothing_to_a_stream_at_its_speed) {
    for (const int dim : {2, 3}) {
        Rig3 r(Laid{{8, 6, dim == 3 ? 6 : 1}, {1.2, 0.9, 0.9}, {"periodic", "periodic", "moving_wall", "wall", "wall", "wall"}, {{"boundary_order", "2"}, {"u_in", "0.8"}, {"v_in", "0"}}, 2});
        refine_over_road(r, 11);
        r.fill([](const std::array<double, 3>&) { return std::array<double, 7>{1.1, 0.8, 0.0, 0.0, 2.0, 0.02, 5.0}; });
        int on = 0;
        for (const auto& [leaf, w] : r.e.sst_wall_samples(r.m, r.m.U)) {
            CHECK(w.tau <= 1e-28);
            ++on;
        }
        CHECK(on > 8);
        double worst = 0.0;
        for (const auto& [key, v] : r.pass()) worst = std::max({worst, std::abs(v[0]), std::abs(v[1]), std::abs(v[2]), std::abs(v[3]), std::abs(v[4])});
        CHECK(worst < 1e-11);
        if (!(worst < 1e-11)) std::printf("    %d-D: %.2e\n", dim, worst);
    }
}

TEST(sst_road_gives_its_force_and_its_work) {
    // a closed box over a road under leaves of every level: the mass stays, the gas takes the wall law's force and that force times the road's speed
    const double V = 1.4;
    for (const int dim : {2, 3})
        for (const bool below : {true, false}) {
            Rig3 r(Laid{{8, 6, dim == 3 ? 6 : 1}, {1.2, 0.9, 0.9}, {"wall", "wall", below ? "moving_wall" : "wall", below ? "wall" : "moving_wall", "wall", "wall"},
                        {{"boundary_order", "2"}, {"u_in", "1.4"}, {"v_in", "0"}}, 2});
            std::mt19937 rng(5);
            r.refine([&](int, const std::array<double, 3>& x) { return (below ? x[1] : 0.9 - x[1]) < 0.5 && rng() % 100 < 30; });
            r.fill([&](const std::array<double, 3>& x) {
                return std::array<double, 7>{near_one(7 * x[0] + 5 * x[1]), 0.5 + 0.4 * std::sin(6 * x[1] + 3 * x[2] + 2 * x[0]), 0.2 * std::cos(5 * x[0]), dim == 3 ? 0.2 * std::sin(4 * x[0] + 7 * x[1]) : 0.0,
                                             2.0 + 0.2 * std::sin(8 * x[1]), 0.02 * near_one(9 * x[1]), 5.0 * near_one(6 * x[0])};
            });
            Field R;
            r.e.residual(r.m, r.m.U, R);
            double mass = 0.0, energy = 0.0, size = 0.0;
            for (int q = 0; q < r.m.num_leaves(); ++q) {
                const double v = r.m.volume(q);
                mass += R[q][0] * v;
                energy += R[q][3] * v;
                size += (std::abs(R[q][0]) + std::abs(R[q][3])) * v;
            }
            double force = 0.0;
            for (const auto& [leaf, w] : r.e.sst_wall_samples(r.m, r.m.U)) force += w.tx * r.m.volume(leaf) / r.m.dy(r.m.level[leaf]);
            CHECK(std::abs(mass) < 1e-12 * size && std::abs(force) > 1e-6);
            CHECK(std::abs(energy - V * force) < 1e-12 * size);
            if (!(std::abs(energy - V * force) < 1e-12 * size)) std::printf("    %d-D: mass %.2e, energy %.6e, force x speed %.6e, size %.2e\n", dim, mass, energy, V * force, size);
        }
}

TEST(sst_road_under_leaves_of_any_size_reads_the_same_law) {
    // a velocity that grows as the logarithm of the height, given at the leaves' centres: the friction velocity of every leaf on the road is the profile's, whatever lies
    // over it (a third cell of its size, finer leaves, a coarser one)
    const double ut = 0.05, mu = 1e-5, V = 1.0;
    for (const int dim : {2, 3}) {
        int kinds[3] = {}, on = 0;
        double worst = 0.0;
        for (const unsigned seed : {3u, 4u, 5u}) {
            Rig3 r(Laid{{8, 8, dim == 3 ? 6 : 1}, {1.0, 1.0, 0.75}, {"periodic", "periodic", "moving_wall", "wall", "periodic", "periodic"}, {{"mu", "0.00001"}, {"u_in", "1"}, {"v_in", "0"}}, 3});
            refine_over_road(r, seed);
            const auto law = [&](double y) { return ut * (std::log(y * ut / mu) / 0.41 + 5.0); };
            r.fill([&](const std::array<double, 3>& x) { return std::array<double, 7>{1.0, V - law(x[1]), 0.0, 0.0, 60.0, 0.003, 5.0}; });
            const CellMesh& m = r.m;
            std::map<int, double> tau;
            for (const auto& [leaf, w] : r.e.sst_wall_samples(m, m.U)) tau[leaf] = w.tau;
            for (int c = 0; c < m.num_leaves(); ++c) {
                if (m.cj[c] != 0) continue;
                ++on;
                CHECK(tau.count(c) == 1);
                const int l = m.level[c], i = m.ci[c], k = dim == 3 ? m.ck[c] : 0;
                const bool own = m.find(l, i, 1, k) >= 0, third = m.find(l, i, 2, k) >= 0;
                ++kinds[own && third ? 0 : own && m.covering(l, i, 2, k) >= 0 ? 2 : 1];
                worst = std::max(worst, std::abs(std::sqrt(tau[c]) / ut - 1.0));
            }
        }
        std::printf("    %d-D: %d leaves on the road, %d read a cell of their size, %d finer leaves, %d a coarser one: friction velocity within %.1f %%\n", dim, on, kinds[0], kinds[1], kinds[2], 100 * worst);
        CHECK(kinds[0] > 10 && kinds[1] > 5 && kinds[2] > 5 && worst < 0.05);
    }
}
