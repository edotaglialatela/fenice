#include "test_common.hpp"
#include "fv/UnstructuredMesh.hpp"
#include "fv/ViscousBound.hpp"
#include "fake_hub.hpp"
#include "fv/CaseFile.hpp"

#include <numeric>
#include <thread>

TEST(unstructured_shock_blend_default_and_overrides) {
    Params p = baseline_defaults();
    p.set("reconstruction", "muscl");
    CHECK(SimParams::from(p).shock_blend == .2);
    p.set("mesh_file", "tri.msh");
    p.set("u_in", "2*shock_blend");
    const auto linear = SimParams::from(p);
    CHECK(linear.shock_blend == .1);
    CHECK(linear.source.num("shock_blend") == .1);
    CHECK(linear.u_in == .2);
    p.set("reconstruction", "none");
    CHECK(SimParams::from(p).shock_blend == .2);
    p.set("use_muscl", "true");
    CHECK(SimParams::from(p).shock_blend == .1);
    for (const char* value : {"0", "0.2", "0.35"}) {
        p.set("shock_blend", value);
        CHECK(SimParams::from(p).shock_blend == p.num("shock_blend"));
    }
}

TEST(unstructured_viscous_gradient_options) {
    Params p = baseline_defaults();
    CHECK(SimParams::from(p).viscous_gradient == "linear");
    auto rejected = [&] {
        try { SimParams::from(p); }
        catch (const std::invalid_argument& e) { return std::string(e.what()).find("viscous_gradient") != std::string::npos; }
        return false;
    };
    p.set("viscous_gradient", "quadratic");
    p.set("use_viscous", "true");
    CHECK(rejected());
    p.set("mesh_file", "tri.msh");
    CHECK(SimParams::from(p).viscous_gradient == "quadratic");
    p.set("use_viscous", "false");
    CHECK(rejected());
    p.set("viscous_gradient", "cubic");
    CHECK(rejected());
}

TEST(unstructured_quadratic_viscous_fallback_and_conservation) {
    const auto eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    const auto dir = std::string(FV_PROJECT_ROOT) + "/cpp/tests/";
    for (const std::string mesh : {"quad.msh", "box_tet.msh"}) {
        auto p = params_for("Sod Shock Tube", {{"mesh_file", mesh.c_str()}, {"use_viscous", "true"}, {"mu", "0.02"}});
        for (const auto& side : UnstructuredMesh::read(dir + mesh).names) p.source.set("patch." + side, "no_slip");
        Unstructured linear(p, dir + "case.toml");
        p.viscous_gradient = "quadratic";
        Unstructured quadratic(p, dir + "case.toml");
        Field u(linear.cells), a, b;
        const auto& c = linear.grid.centre;
        for (int i = 0; i < linear.cells; ++i)
            u[i] = eos.prim_to_cons({1., .2*c.y[i]*c.y[i], .1*c.x[i]*c.z[i], 1.+.3*c.x[i]*c.x[i], .05*c.z[i]});
        const double rate = linear.residual(u, a, eos, solver, {});
        CHECK(quadratic.residual(u, b, eos, solver, {}) == rate);
        // Four quadrilaterals cannot supply five independent differences.
        if (mesh == "quad.msh") CHECK(a == b);
        else CHECK(a != b);
        for (int q : {0, 3}) {
            double total = 0;
            for (int i = 0; i < linear.cells; ++i) total += linear.grid.volume[i]*b[i][q];
            CHECK_NEAR(total, 0., 1e-12);
        }
    }
}

TEST(unstructured_geometry) {
    for (int n : {4,12}) {
        auto m = UnstructuredMesh::read(std::string(FV_PROJECT_ROOT) + (n == 4 ? "/cpp/tests/quad.msh" : "/cpp/tests/tri.msh"));
        CHECK(static_cast<int>(m.volume.size()) == n);
        CHECK_NEAR(std::accumulate(m.volume.begin(), m.volume.end(), 0.), 1., 1e-14);
        std::set<std::string> expected{"left","right","bottom","top"};
        CHECK(std::set<std::string>(m.names.begin(),m.names.end()) == expected);
        for (int i = 0; i < n; ++i) {
            double x = 0, y = 0;
            for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
                int f = m.faces[j];
                double a = m.owner[f] == i ? m.area[f] : -m.area[f];
                x += a*m.normal.x[f];
                y += a*m.normal.y[f];
                CHECK((m.patch[f] >= 0) == (m.neighbour[f] < 0));
            }
            CHECK(std::hypot(x,y) < 1e-14);
        }
    }
}

TEST(unstructured_bad_file) {
    auto path = tmp_dir() / "bad.msh";
    std::ofstream(path) << "$MeshFormat\n2.2 0 8\n";
    bool refused = false;
    try { UnstructuredMesh::read(path.string()); }
    catch (const std::runtime_error& e) { refused = std::string(e.what()).find("4.1 ASCII") != std::string::npos; }
    CHECK(refused);
}

TEST(unstructured_euler_balance) {
    auto params = params_for("Sod Shock Tube", {{"mesh_file","tri.msh"}});
    for (const char* bc : {"transmissive","wall","no_slip","vel_inlet","outlet"}) {
        for (const char* side : {"left","right","top","bottom"})
            params.source.set(std::string("patch.") + side, bc);
        Unstructured engine(params, std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml");
        const auto eos = EOS::ideal(1.4);
        const RiemannSolver solver(eos, parse_riemann("HLLC"), params.shock_blend);
        BCParams values{};
        values.u_in = .2;
        values.v_in = -.1;
        values.p_out = 1.;
        Field state(12, eos.prim_to_cons({1.,.2,-.1,1.,0.})), rhs;
        const std::string kind(bc);
        if (kind == "outlet") state = uniform_field(eos,12,1.,0.,0.,1.);
        CHECK(engine.residual(state,rhs,eos,solver,values) > 0);
        State integral{};
        for (size_t i = 0; i < state.size(); ++i)
            for (int q = 0; q < kNVar; ++q) {
                if (kind != "wall" && kind != "no_slip") CHECK(std::abs(rhs[i][q]) < 1e-12);
                integral[q] += engine.grid.volume[i]*rhs[i][q];
            }
        CHECK(std::abs(integral[0]) < 1e-12);
        CHECK(std::abs(integral[3]) < 1e-12);
    }
}

TEST(unstructured_muscl_preserves_free_stream_and_wall_inventory) {
    const auto eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    for (const char* mesh : {"tri.msh", "quad.msh"}) {
        auto params = params_for("Sod Shock Tube", {{"mesh_file",mesh}});
        for (const char* side : {"left","right","top","bottom"})
            params.source.set(std::string("patch.") + side, "transmissive");
        Unstructured engine(params, std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml");
        const auto& m = engine.grid;
        Field rhs, reference;
        Field uniform(m.volume.size(), eos.prim_to_cons({1.,.2,-.1,1.,.03}));
        Field variable = uniform;
        for (size_t i = 0; i < variable.size(); ++i)
            variable[i] = eos.prim_to_cons({1.+m.centre.x[i]+m.centre.y[i],.1*m.centre.y[i],-.2,1.+m.centre.y[i],.03});
        engine.residual(variable, reference, eos, solver, {});
        for (int order : {1,2}) {
            params.reconstruction = "muscl";
            params.boundary_order = order;
            Unstructured second(params, std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml");
            CHECK(second.residual(uniform, rhs, eos, solver, {}) > 0);
            for (const auto& row : rhs)
                for (double v : row) CHECK(std::abs(v) < 1e-12);
            second.residual(variable, rhs, eos, solver, {});
            CHECK(rhs != reference);
            std::fill(second.conditions.begin(),second.conditions.end(),BCType::Wall);
            second.residual(variable, rhs, eos, solver, {});
            for (int q : {0,3}) {
                double integral = 0;
                for (size_t i = 0; i < variable.size(); ++i) integral += rhs[i][q]*m.volume[i];
                CHECK(std::abs(integral) < 1e-12);
            }
        }
    }
}

TEST(unstructured_total_inlet_recovers_reservoir_and_outgoing_characteristic) {
    auto params = params_for("Sod Shock Tube", {{"mesh_file","quad.msh"},{"p0_in","1.2"},{"T0_in","1.1"}});
    params.source.set("patch.left", "total_inlet");
    for (const char* side : {"right","top","bottom"})
        params.source.set(std::string("patch.") + side, "transmissive");
    const auto eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    const std::string path = std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml";
    for (const char* method : {"none","muscl"}) {
        params.reconstruction = method;
        params.boundary_order = params.reconstructs() ? 2 : 1;
        Unstructured engine(params, path);
        Field rhs;
        for (double speed : {.3, -3., 6.}) {
            const Field u = uniform_field(eos,4,1.,speed,.1,1.);
            engine.residual(u,rhs,eos,solver,{});
            int count = 0;
            for (int f : engine.exterior) {
                if (engine.conditions[engine.grid.patch[f]] != BCType::TotalInlet) continue;
                ++count;
                const auto w = eos.cons_to_prim(engine.ghost[f]);
                if (!params.reconstructs()) CHECK_NEAR(engine.flux[f][0],-w[0]*w[1],1e-12);
                const double a = eos.sound_speed(w[3],w[0]);
                CHECK_NEAR(w[2],0.,1e-14);
                CHECK_NEAR(w[3]/w[0]+w[1]*w[1]/7.,1.1,1e-12);
                CHECK_NEAR(w[3]*std::pow(1.1*w[0]/w[3],3.5),1.2,1e-12);
                if (speed == .3) {
                    CHECK_NEAR(5*a-w[1],5*std::sqrt(1.4)-speed,1e-12);
                } else {
                    CHECK_NEAR(w[1],speed < 0 ? 0. : a,1e-12);
                }
            }
            CHECK(count > 0);
        }
    }
    params.source.set("T0_in","0");
    bool rejected = false;
    try { Unstructured invalid(params,path); }
    catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

TEST(unstructured_viscous_shear_and_combined_cfl) {
    auto params = params_for("Sod Shock Tube", {{"mesh_file","quad.msh"},{"use_viscous","true"},
                             {"mu","0.02"},{"pr","0.72"}});
    params.source.set("patch.left", "transmissive");
    params.source.set("patch.right", "transmissive");
    params.source.set("patch.top", "moving_wall");
    params.source.set("patch.bottom", "no_slip");
    const auto eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    const std::string path = std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml";
    for (const char* method : {"none","muscl"}) {
        params.reconstruction = method;
        params.boundary_order = params.reconstructs() ? 2 : 1;
        Unstructured engine(params, path);
        BCParams bc{};
        bc.u_in = 0;
        Field u = uniform_field(eos,4,1.,0.,0.,1.), rhs;
        const double k = eos.transport_law().thermal_conductivity(params.mu,params.pr);
        const double nu = viscous_nu_eff(params.mu,k,1.4,1.);
        const double rate = viscous_speed_bound(0.,eos.sound_speed(1.,1.),.5,inv_h2_2d(.5,.5),nu)/.5;
        CHECK_NEAR(engine.residual(u,rhs,eos,solver,bc)+1e-10,rate+2e-10,1e-12);
        // Linear shear has a constant stress on the horizontal and open vertical faces.
        bc.u_in = .2;
        for (size_t i = 0; i < u.size(); ++i)
            u[i] = eos.prim_to_cons({1.,bc.u_in*engine.grid.centre.y[i],0.,1.,0.});
        engine.residual(u,rhs,eos,solver,bc);
        for (const auto& r : rhs) {
            CHECK_NEAR(r[0],0.,1e-12);
            CHECK_NEAR(r[1],0.,1e-12);
            CHECK_NEAR(r[2],0.,1e-12);
            CHECK_NEAR(r[3],params.mu*bc.u_in*bc.u_in,1e-12);
        }
    }
}

TEST(unstructured_adiabatic_viscous_walls_conserve_mass_and_energy) {
    auto params = params_for("Sod Shock Tube", {{"mesh_file","tri.msh"},{"use_viscous","true"},
                             {"mu","0.02"},{"reconstruction","muscl"}});
    const auto eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    for (const char* kind : {"no_slip","wall"}) {
        for (const char* side : {"left","right","top","bottom"})
            params.source.set(std::string("patch.") + side, kind);
        Unstructured engine(params, std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml");
        const auto& m = engine.grid;
        Field u(m.volume.size()), rhs;
        for (size_t i = 0; i < u.size(); ++i) {
            double x = m.centre.x[i], y = m.centre.y[i];
            u[i] = eos.prim_to_cons({1.+x*x,.2*y,.1*x,1.+y*y,.05*x});
        }
        engine.residual(u,rhs,eos,solver,{});
        for (int q : {0,3}) {
            double total = 0;
            for (size_t i = 0; i < u.size(); ++i) total += m.volume[i]*rhs[i][q];
            CHECK_NEAR(total,0.,1e-12);
        }
    }
}

TEST(unstructured_conduction_uses_temperature_jump_with_insulated_walls) {
    auto params = params_for("Sod Shock Tube", {{"mesh_file","quad.msh"},{"use_viscous","true"},
                             {"mu","0.02"},{"pr","0.72"}});
    for (const char* side : {"left","right","top","bottom"})
        params.source.set(std::string("patch.") + side, "no_slip");
    const auto eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    Unstructured engine(params, std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml");
    // T = 1+x at constant pressure. The one interior vertical face conducts k per unit length.
    const double k = eos.transport_law().thermal_conductivity(params.mu,params.pr);
    const auto& x = engine.grid.centre.x;
    Field u(x.size()), rhs;
    for (size_t i = 0; i < u.size(); ++i)
        u[i] = eos.prim_to_cons({1/(1+x[i]),0.,0.,1.,0.});
    engine.residual(u,rhs,eos,solver,{});
    for (size_t i = 0; i < u.size(); ++i)
        CHECK_NEAR(rhs[i][3],x[i] < .5 ? 2*k : -2*k,1e-12);
}

TEST(unstructured_wall_tangential_temperature_gradient) {
    const auto eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    for (const char* mesh : {"tri.msh", "box_tet.msh"}) {
        const auto names = UnstructuredMesh::read(std::string(FV_PROJECT_ROOT) + "/cpp/tests/" + mesh).names;
        for (const char* wall : {"wall", "no_slip", "moving_wall"}) {
            auto params = params_for("Sod Shock Tube", {{"mesh_file",mesh},{"use_viscous","true"},
                                 {"mu","0.02"},{"pr","0.72"},{"reconstruction","none"}});
            for (const auto& side : names) params.source.set("patch." + side, wall);
            Unstructured engine(params, std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml");
            const auto& m = engine.grid;
            // Temperature varies along the walls, except at the two ends of the box.
            // Exclude the end cells whose insulated ghosts cannot match this field.
            std::vector<bool> end(m.volume.size()), adjacent(m.volume.size());
            double x = 0, y = 0;
            for (int f : engine.exterior) {
                const auto& side = m.names[m.patch[f]];
                if (side == "left" || side == "right") {
                    end[m.owner[f]] = true;
                    if (side == "right") {
                        x = m.normal.x[f];
                        y = m.normal.y[f];
                    }
                } else adjacent[m.owner[f]] = true;
            }
            Field u(m.volume.size()), rhs;
            for (size_t i = 0; i < u.size(); ++i) {
                const double t = 2 + x*m.centre.x[i] + y*m.centre.y[i];
                u[i] = eos.prim_to_cons({1/t,0.,0.,1.,0.});
            }
            engine.residual(u,rhs,eos,solver,{});
            const double k = eos.transport_law().thermal_conductivity(params.mu,params.pr);
            int checked = 0;
            for (size_t f = 0; f < m.area.size(); ++f) {
                const int a = m.owner[f], b = m.neighbour[f];
                if (b < 0 || end[a] || end[b] || !(adjacent[a] || adjacent[b])) continue;
                CHECK_NEAR(engine.flux[f][3], -k*(x*m.normal.x[f]+y*m.normal.y[f]), 1e-12);
                ++checked;
            }
            CHECK(checked > 0);
        }
    }
}

TEST(unstructured_volume_geometry) {
    for (const char* cells : {"box_hex.msh", "box_prism.msh", "box_tet.msh", "box_pyramid.msh"}) {
        const auto m = UnstructuredMesh::read(std::string(FV_PROJECT_ROOT) + "/cpp/tests/" + cells);
        CHECK(m.dim == 3);
        CHECK_NEAR(std::accumulate(m.volume.begin(), m.volume.end(), 0.), 1., 1e-14);
        const std::set<std::string> expected{"left", "right", "bottom", "top", "back", "front"};
        CHECK(std::set<std::string>(m.names.begin(), m.names.end()) == expected);
        for (size_t i = 0; i < m.volume.size(); ++i) {   // every cell is closed
            double x = 0, y = 0, z = 0;
            for (int j = m.offsets[i]; j < m.offsets[i+1]; ++j) {
                const int f = m.faces[j];
                const double a = m.owner[f] == static_cast<int>(i) ? m.area[f] : -m.area[f];
                x += a*m.normal.x[f];
                y += a*m.normal.y[f];
                z += a*m.normal.z[f];
            }
            CHECK(std::hypot(x, y, z) < 1e-14);
        }
        for (size_t f = 0; f < m.area.size(); ++f) {   // normal and tangents form a right-handed frame
            const double nx = m.normal.x[f], ny = m.normal.y[f], nz = m.normal.z[f];
            const double ax = m.tangent1.x[f], ay = m.tangent1.y[f], az = m.tangent1.z[f];
            const double bx = m.tangent2.x[f], by = m.tangent2.y[f], bz = m.tangent2.z[f];
            CHECK_NEAR(nx*(ay*bz - az*by) + ny*(az*bx - ax*bz) + nz*(ax*by - ay*bx), 1., 1e-13);
            CHECK_NEAR(ax*nx + ay*ny + az*nz, 0., 1e-13);
        }
    }
}

// The residual of every rank against the serial one, ranks emulated by threads.
TEST(unstructured_distributed_residual_equals_serial) {
    const auto eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    const std::string path = std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml";
    for (const char* fit : {"linear", "quadratic"})
    for (const char* mesh : {"tri.msh", "box_tet.msh", "box_hex.msh"}) {
        for (const char* method : {"none", "muscl"}) {
            auto params = params_for("Sod Shock Tube", {{"mesh_file", mesh}, {"use_viscous", "true"}, {"mu", "0.02"},
                                                        {"reconstruction", method}, {"viscous_gradient", fit}});
            const auto names = UnstructuredMesh::read(std::string(FV_PROJECT_ROOT) + "/cpp/tests/" + mesh).names;
            for (const auto& side : names) params.source.set("patch." + side, side == "left" ? "no_slip" : "wall");
            Unstructured serial(params, path);
            const auto& c = serial.grid.centre;
            Field whole(serial.cells), rhs;
            for (int i = 0; i < serial.cells; ++i)
                whole[i] = eos.prim_to_cons({1. + .2*std::sin(3*c.x[i])*std::cos(2*c.y[i]), .2*c.y[i], -.1*c.x[i],
                                             1. + .3*c.x[i]*c.y[i] + .1*c.z[i], serial.grid.dim == 3 ? .1*c.x[i] : 0.});
            BCParams bc{};
            const double rate = serial.residual(whole, rhs, eos, solver, bc);
            for (int size = 2; size <= 7; ++size) {
                FakeHub hub(size);
                std::vector<std::thread> ranks;
                std::vector<int> ok(size, 0);
                for (int r = 0; r < size; ++r)
                    ranks.emplace_back([&, r] {
                        Unstructured part(params, path, hub.comm(r));
                        const int begin = block_begin(serial.cells, r, size);
                        const Field own(whole.begin() + begin, whole.begin() + begin + part.owned);
                        Field out, all;
                        const double speed = part.residual(own, out, eos, solver, bc);
                        part.gather(own, all);
                        ok[r] = speed == rate && part.owned == block_begin(serial.cells, r + 1, size) - begin && all == whole &&
                                std::equal(out.begin(), out.end(), rhs.begin() + begin);
                    });
                for (auto& t : ranks) t.join();
                CHECK(std::accumulate(ok.begin(), ok.end(), 0) == size);
            }
        }
    }
}

TEST(unstructured_patches_from_the_command_line) {
    Params p;
    p.set_assignment("patch.inlet=vel_inlet");
    bool accepted = true;
    try { check_parameter_keys(p, "--set"); } catch (const std::invalid_argument&) { accepted = false; }
    CHECK(accepted);
    Params bad;
    bad.set_assignment("patch.=wall");
    bool refused = false;
    try { check_parameter_keys(bad, "--set"); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
}

TEST(unstructured_limiters_reduce_to_the_cartesian_slopes_in_1d) {
    // A cell between neighbours that differ by dm (left) and dp (right) at spacing 1: the least-squares gradient is
    // central, each face moves the state by d = +-(dm + dp)/4, and the bound is the largest change to a neighbour.
    for (Limiter lim : {Limiter::Minmod, Limiter::VanLeer, Limiter::MC}) {
        for (int k = 0; k < 400; ++k) {
            const double dm = std::sin(1.7*k + .3)*(1 + k % 7), dp = std::cos(2.3*k)*(1 + k % 5);
            const double high = std::max({0., dp, -dm}), low = std::min({0., dp, -dm}), d = .25*(dm + dp);
            double phi = 1;
            for (double face : {d, -d}) {
                if (face == 0) continue;
                phi = std::min(phi, file_mesh_limiter(lim, (face > 0 ? high : low)/face));
            }
            CHECK_NEAR(phi*.5*(dm + dp), apply_limiter(lim, dm, dp), 1e-12);
        }
    }
}

TEST(unstructured_limiter_choice) {
    const auto eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    auto params = params_for("Sod Shock Tube", {{"mesh_file","tri.msh"}});
    for (const char* side : {"left","right","top","bottom"})
        params.source.set(std::string("patch.") + side, "transmissive");
    params.reconstruction = "muscl";
    const auto path = std::string(FV_PROJECT_ROOT) + "/cpp/tests/case.toml";
    for (const char* name : {"Koren", "Superbee"}) {
        params.muscl_limiter = name;
        bool refused = false;
        try { Unstructured engine(params, path); }
        catch (const std::invalid_argument& e) { refused = std::string(e.what()).find("Minmod, Van Leer or MC") != std::string::npos; }
        CHECK(refused);
    }
    std::vector<Field> results;
    for (const char* name : {"Minmod", "Van Leer", "MC"}) {
        params.muscl_limiter = name;
        Unstructured engine(params, path);
        const auto& m = engine.grid;
        Field rhs, uniform(m.volume.size(), eos.prim_to_cons({1.,.2,-.1,1.,0.}));
        engine.residual(uniform, rhs, eos, solver, {});
        for (const auto& row : rhs)
            for (double v : row) CHECK(std::abs(v) < 1e-12);
        Field variable = uniform;
        for (size_t i = 0; i < variable.size(); ++i)
            variable[i] = eos.prim_to_cons({1.+m.centre.x[i]*m.centre.x[i],.1,-.2,1.+.5*m.centre.y[i],0.});
        engine.residual(variable, rhs, eos, solver, {});
        results.push_back(rhs);
    }
    CHECK(results[0] != results[1] && results[1] != results[2] && results[0] != results[2]);
}
