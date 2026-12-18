#include "test_common.hpp"
#include "fv/UnstructuredMesh.hpp"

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

TEST(unstructured_candidates_preserve_free_stream_and_wall_inventory) {
    using C = Unstructured::Candidate;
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
        for (auto c : {C::LeastBarth, C::LeastVenkat, C::GaussBarth, C::GaussVenkat}) {
            engine.select_candidate(c);
            CHECK(engine.residual(uniform, rhs, eos, solver, {}) > 0);
            for (const auto& row : rhs)
                for (double v : row) CHECK(std::abs(v) < 1e-12);
            engine.residual(variable, rhs, eos, solver, {});
            CHECK(rhs != reference);
            std::fill(engine.conditions.begin(),engine.conditions.end(),BCType::Wall);
            engine.residual(variable, rhs, eos, solver, {});
            for (int q : {0,3}) {
                double integral = 0;
                for (size_t i = 0; i < variable.size(); ++i) integral += rhs[i][q]*m.volume[i];
                CHECK(std::abs(integral) < 1e-12);
            }
            std::fill(engine.conditions.begin(),engine.conditions.end(),BCType::Transmissive);
        }
        engine.select_candidate(C::First);
        engine.residual(variable, rhs, eos, solver, {});
        CHECK(rhs == reference);
    }
}
