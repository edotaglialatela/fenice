// AMR: CellMesh topology, the face-list flux engine, subcycling
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include <map>
#include "test_amr_common.hpp"

// ---------------------------------------------------------------------------
// CellMesh (cell-based AMR topology)
// ---------------------------------------------------------------------------


TEST(cellmesh_level0_matches_uniform_mesh) {
    for (int per = 0; per < 4; ++per) {
        const bool px = per & 1, py = per & 2;
        CellMesh m(3.7, 1.9, 7, 5, 2, px, py, -0.3, 0.45);
        const Mesh u = generate_cartesian_mesh(3.7, 1.9, 7, 5, -0.3, 0.45);
        CHECK(m.num_leaves() == 35);
        for (int c = 0; c < m.num_leaves(); ++c) {
            CHECK(m.dx(0) == u.dx && m.dy(0) == u.dy);
            CHECK(m.xc(c) == u.xc(m.ci[c]) && m.yc(c) == u.yc(m.cj[c]));
            CHECK(m.area(c) == u.cell_area());
        }
        CHECK(m.dx(2) == u.dx / 4.0 && m.dy(1) == u.dy / 2.0);
        const int nxf = px ? 7 : 8, nyf = py ? 5 : 6;
        CHECK(static_cast<int>(m.faces.size()) == nxf * 5 + 7 * nyf);
        check_cell_mesh(m);
    }
}

TEST(cellmesh_small_periodic_domains) {
    // nx = 1 (a leaf is its own neighbour) and nx = 2 (two faces between the same pair of leaves)
    for (const auto& n : std::vector<std::pair<int, int>>{{1, 1}, {1, 3}, {2, 2}, {2, 1}}) {
        CellMesh m(1.0, 1.0, n.first, n.second, 3, true, true);
        check_cell_mesh(m);
        std::mt19937 rng(7u + static_cast<unsigned>(n.first * 10 + n.second));
        for (int round = 0; round < 6; ++round) {
            std::vector<char> r(m.num_leaves()), c(m.num_leaves());
            for (int k = 0; k < m.num_leaves(); ++k) {
                r[k] = rng() % 100 < 25;
                c[k] = rng() % 100 < 50;
            }
            m.adapt(r, c);
            check_cell_mesh(m);
        }
    }
    CellMesh two(1.0, 1.0, 2, 2, 0, true, true);
    CHECK(two.faces.size() == 8);
}

TEST(cellmesh_random_adapt_invariants) {
    const bool flags[4][2] = {{false, false}, {true, false}, {false, true}, {true, true}};
    for (int cfg = 0; cfg < 4; ++cfg) {
        CellMesh m(2.0, 1.5, 6, 5, 3, flags[cfg][0], flags[cfg][1]);
        std::mt19937 rng(1234u + static_cast<unsigned>(cfg));
        random_state(m, rng);
        for (int round = 0; round < 10; ++round) {
            double before[kNVar];
            for (int q = 0; q < kNVar; ++q) before[q] = cell_mesh_total(m, q);
            std::vector<char> r(m.num_leaves()), c(m.num_leaves());
            for (int k = 0; k < m.num_leaves(); ++k) {
                r[k] = rng() % 100 < 12;
                c[k] = rng() % 100 < 60;
            }
            m.adapt(r, c);
            check_cell_mesh(m);
            CHECK(static_cast<int>(m.U.size()) == m.num_leaves());
            for (int q = 0; q < kNVar; ++q) CHECK_NEAR(cell_mesh_total(m, q), before[q], 1e-12 * before[q]);
        }
    }
}

TEST(cellmesh_refine_then_coarsen_restores_state) {
    CellMesh m(1.0, 1.0, 5, 4, 2);
    std::mt19937 rng(99);
    random_state(m, rng);
    const Field U0 = m.U;
    const std::vector<int> ci0 = m.ci, cj0 = m.cj;
    std::vector<char> r(m.num_leaves());
    for (char& v : r) v = rng() % 100 < 40;
    m.adapt(r);
    CHECK(m.num_leaves() > 20);
    std::vector<char> c(m.num_leaves());
    for (int k = 0; k < m.num_leaves(); ++k) c[k] = m.level[k] == 1;
    m.adapt({}, c);
    CHECK(m.num_leaves() == 20 && m.ci == ci0 && m.cj == cj0);
    CHECK(m.U == U0);   // bitwise: injection, then the mean of four equal values
    check_cell_mesh(m);
}

TEST(cellmesh_ripple_and_merge_refusal) {
    CellMesh m(4.0, 4.0, 4, 4, 3);
    const auto flag_cell = [](const CellMesh& mesh, int l, int i, int j) {
        std::vector<char> r(mesh.num_leaves(), 0);
        const int c = mesh.find(l, i, j);
        CHECK(c >= 0);
        if (c >= 0) r[c] = 1;
        return r;
    };
    m.adapt(flag_cell(m, 0, 1, 1));
    CHECK(m.num_leaves() == 19 && m.find(1, 2, 2) >= 0);
    // refine the child touching the corner of (0;2,2): its level-0 neighbours must follow (ripple)
    m.adapt(flag_cell(m, 1, 3, 3));
    CHECK(m.find(0, 2, 2) < 0 && m.find(0, 2, 1) < 0 && m.find(0, 1, 2) < 0);
    CHECK(m.find(2, 6, 6) >= 0 && m.find(1, 4, 4) >= 0 && m.find(0, 0, 0) >= 0 && m.find(0, 3, 3) >= 0);
    CHECK(m.num_leaves() == 31);
    check_cell_mesh(m);
    {
        // the group of (0;2,2) cannot merge back: its corner neighbour block (1,1) is two levels deeper there
        std::vector<char> c(m.num_leaves(), 0);
        for (int k = 0; k < m.num_leaves(); ++k) c[k] = m.level[k] == 1 && m.ci[k] / 2 == 2 && m.cj[k] / 2 == 2;
        m.adapt({}, c);
        CHECK(m.num_leaves() == 31);
    }
    {
        const CellNeighbour nb = m.neighbour(m.find(0, 0, 1), Face::Right);
        CHECK(nb.kind == CellNeighbour::Kind::Finer && m.cj[nb.a] < m.cj[nb.b]);
        const CellNeighbour back = m.neighbour(nb.a, Face::Left);
        CHECK(back.kind == CellNeighbour::Kind::Coarser && back.a == m.find(0, 0, 1));
    }

    // a merge refused because a neighbour is refined in the same call (and the ripple it causes)
    CellMesh q(4.0, 4.0, 4, 4, 3);
    std::vector<char> r(q.num_leaves(), 0);
    r[q.find(0, 1, 1)] = 1;
    r[q.find(0, 2, 1)] = 1;
    q.adapt(r);
    CHECK(q.num_leaves() == 22);
    std::mt19937 rng(5);
    random_state(q, rng);
    std::vector<char> co(q.num_leaves(), 0);
    for (int k = 0; k < q.num_leaves(); ++k) co[k] = q.level[k] == 1 && q.ci[k] / 2 == 1 && q.cj[k] / 2 == 1;
    q.adapt(flag_cell(q, 1, 4, 3), co);   // right of the block (1,1)
    CHECK(q.find(1, 3, 3) >= 0 && q.find(2, 8, 6) >= 0);   // block (1,1) kept, (1;4,3) split
    CHECK(q.find(0, 1, 2) < 0 && q.find(0, 2, 2) < 0);      // ripple to the level-0 corner neighbours
    CHECK(q.num_leaves() == 31);
    check_cell_mesh(q);
    // asked again: still refused, the level-2 children are next to the block
    co.assign(q.num_leaves(), 0);
    for (int k = 0; k < q.num_leaves(); ++k) co[k] = q.level[k] == 1 && q.ci[k] / 2 == 1 && q.cj[k] / 2 == 1;
    q.adapt({}, co);
    CHECK(q.find(1, 3, 3) >= 0);
    // coarsen the level-2 children first, then the block merges
    co.assign(q.num_leaves(), 0);
    for (int k = 0; k < q.num_leaves(); ++k) co[k] = q.level[k] == 2;
    q.adapt({}, co);
    CHECK(q.find(1, 4, 3) >= 0);
    co.assign(q.num_leaves(), 0);
    for (int k = 0; k < q.num_leaves(); ++k) co[k] = q.level[k] == 1 && q.ci[k] / 2 == 1 && q.cj[k] / 2 == 1;
    q.adapt({}, co);
    CHECK(q.find(0, 1, 1) >= 0);
    check_cell_mesh(q);
}

// ---------------------------------------------------------------------------
// CellFluxEngine (convective residual on the face list)
// ---------------------------------------------------------------------------


TEST(cellflux_level0_matches_uniform_residual_bitwise) {
    struct BCs {
        const char *l, *r, *b, *t;
    };
    const BCs sets[] = {{"wall", "wall", "wall", "wall"},
                        {"transmissive", "outlet", "no_slip", "moving_wall"},
                        {"vel_inlet", "outlet", "wall", "transmissive"},
                        {"massflow_inlet", "transmissive", "wall", "wall"},
                        {"periodic", "periodic", "wall", "wall"},
                        {"wall", "transmissive", "periodic", "periodic"},
                        {"periodic", "periodic", "periodic", "periodic"}};
    struct Scheme {
        const char *muscl, *limiter, *riemann;
    };
    const Scheme schemes[] = {{"none", "Van Leer", "HLLC"},     {"muscl", "Van Leer", "HLLC"},
                              {"muscl", "Minmod", "HLLC"},      {"muscl", "MC", "lowmach"},
                              {"muscl", "Koren", "lowmach"}};
    int n_cases = 0;
    for (const BCs& bc : sets)
        for (const Scheme& sc : schemes) {
            Simulation sim;
            sim.setup(cell_flux_params({{"bc_xmin", bc.l},
                                        {"bc_xmax", bc.r},
                                        {"bc_ymin", bc.b},
                                        {"bc_ymax", bc.t},
                                        {"reconstruction", sc.muscl},
                                        {"muscl_limiter", sc.limiter},
                                        {"riemann_solver", sc.riemann}}),
                      false);
            const Mesh& u = sim.mesh;
            const bool px = sim.boundaries.type(Face::Left) == BCType::Periodic;
            const bool py = sim.boundaries.type(Face::Bottom) == BCType::Periodic;
            CellMesh cm(u.Lx, u.Ly, u.nx, u.ny, 0, px, py, u.x0, u.y0);
            Field Uu(static_cast<size_t>(u.num_cells()));
            for (int j = 0; j < u.ny; ++j)
                for (int i = 0; i < u.nx; ++i) Uu[j * u.nx + i] = test_state(sim.fluid, u.xc(i), u.yc(j));
            cm.U.resize(cm.num_leaves());
            for (int c = 0; c < cm.num_leaves(); ++c) cm.U[c] = Uu[cm.cj[c] * u.nx + cm.ci[c]];

            Field Ru;
            const double Su = flat_residual(sim, Uu, Ru);
            CellFluxEngine eng(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
            eng.build(cm);
            Field Rc;
            const double Sc = eng.residual(cm, cm.U, Rc);
            Field Rperm(Ru.size());
            for (int c = 0; c < cm.num_leaves(); ++c) Rperm[c] = Ru[cm.cj[c] * u.nx + cm.ci[c]];
            const bool same = bits_equal(Rperm, Rc) && Su == Sc;
            CHECK(same);
            if (!same) std::printf("    case bc %s/%s/%s/%s  muscl %s %s %s\n", bc.l, bc.r, bc.b, bc.t, sc.muscl, sc.limiter, sc.riemann);
            ++n_cases;
        }
    CHECK(n_cases == 35);

    // above kOmpMinWork the loops run in parallel: same bits
    for (const BCs& bc : {BCs{"wall", "outlet", "no_slip", "moving_wall"}, BCs{"periodic", "periodic", "wall", "wall"}}) {
        Simulation sim;
        sim.setup(cell_flux_params({{"nx", "96"}, {"ny", "64"}, {"bc_xmin", bc.l}, {"bc_xmax", bc.r}, {"bc_ymin", bc.b},
                                    {"bc_ymax", bc.t}, {"reconstruction", "muscl"}, {"muscl_limiter", "MC"}}),
                  false);
        const Mesh& u = sim.mesh;
        CellMesh cm(u.Lx, u.Ly, u.nx, u.ny, 0, sim.boundaries.type(Face::Left) == BCType::Periodic, false, u.x0, u.y0);
        CHECK(cm.num_leaves() >= kOmpMinWork);
        Field Uu(static_cast<size_t>(u.num_cells()));
        for (int j = 0; j < u.ny; ++j)
            for (int i = 0; i < u.nx; ++i) Uu[j * u.nx + i] = test_state(sim.fluid, u.xc(i), u.yc(j));
        cm.U.resize(cm.num_leaves());
        for (int c = 0; c < cm.num_leaves(); ++c) cm.U[c] = Uu[cm.cj[c] * u.nx + cm.ci[c]];
        Field Ru, Rc, Rperm(Uu.size());
        const double Su = flat_residual(sim, Uu, Ru);
        CellFluxEngine eng(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
        eng.build(cm);
        const double Sc = eng.residual(cm, cm.U, Rc);
        for (int c = 0; c < cm.num_leaves(); ++c) Rperm[c] = Ru[cm.cj[c] * u.nx + cm.ci[c]];
        CHECK(bits_equal(Rperm, Rc) && Su == Sc);
    }
}


TEST(cellflux_free_stream_is_exact_across_level_jumps) {
    const EOS eos = EOS::ideal(1.4);
    for (int per = 0; per < 4; ++per) {
        const bool px = per & 1, py = per & 2;
        for (const char* limiter : {"Van Leer", "Koren"}) {
            CellMesh m = random_adapted_mesh(px, py, 17u + static_cast<unsigned>(per));
            int jumps = 0;
            for (const CellFace& f : m.faces) jumps += f.kind == CellFaceKind::CoarseFine;
            CHECK(jumps > 10);
            BoundaryManager bm(generate_cartesian_mesh(1.5, 1.0, 6, 5), eos);
            bm.set_boundary_types(px ? BCType::Periodic : BCType::Transmissive, px ? BCType::Periodic : BCType::Transmissive,
                                  py ? BCType::Periodic : BCType::Transmissive, py ? BCType::Periodic : BCType::Transmissive);
            RiemannSolver rs(eos, RiemannType::HLLC);
            MusclReconstruction mu(eos, parse_limiter(limiter));
            CellFluxEngine eng(eos, rs, &mu, bm);
            eng.build(m);
            CHECK(eng.num_virtual() > 0);
            m.U.assign(static_cast<size_t>(m.num_leaves()), eos.prim_to_cons({1.3, 0.8, -0.45, 2.1}));
            Field R;
            eng.residual(m, m.U, R);
            double worst = 0.0;
            for (const State& r : R)
                for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(r[q]));
            CHECK(worst == 0.0);
        }
    }
}

TEST(cellflux_residual_is_conservative_on_adapted_meshes) {
    const EOS eos = EOS::ideal(1.4);
    for (int per = 0; per < 4; ++per) {
        CellMesh m = random_adapted_mesh(true, true, 5u + static_cast<unsigned>(per));
        BoundaryManager bm(generate_cartesian_mesh(1.5, 1.0, 6, 5), eos);
        bm.set_boundary_types(BCType::Periodic, BCType::Periodic, BCType::Periodic, BCType::Periodic);
        RiemannSolver rs(eos, per % 2 ? RiemannType::LowMachHLLC : RiemannType::HLLC);
        MusclReconstruction mu(eos, Limiter::MC);
        CellFluxEngine eng(eos, rs, per < 2 ? &mu : nullptr, bm);
        eng.build(m);
        m.U.resize(m.num_leaves());
        for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = test_state(eos, m.xc(c), m.yc(c));
        Field R;
        const double S = eng.residual(m, m.U, R);
        CHECK(S > 0.5);
        for (int q = 0; q < 4; ++q) {
            double sum = 0.0, mag = 0.0;
            for (int c = 0; c < m.num_leaves(); ++c) {
                sum += R[c][q] * m.area(c);
                mag += std::abs(R[c][q]) * m.area(c);
            }
            CHECK(mag > 1e-6);
            CHECK(std::abs(sum) <= 1e-13 * mag);   // each face flux is used by both sides with the same length
        }
    }
}

// ---------------------------------------------------------------------------
// CellAdvance (subcycling with flux replacement)
// ---------------------------------------------------------------------------


TEST(celladvance_level0_steps_match_uniform_steps_bitwise) {
    struct BCs {
        const char *l, *r, *b, *t;
    };
    const BCs sets[] = {{"wall", "outlet", "no_slip", "moving_wall"}, {"periodic", "periodic", "wall", "wall"},
                        {"transmissive", "vel_inlet", "periodic", "periodic"}};
    for (int big = 0; big < 2; ++big)
        for (const BCs& bc : sets)
            for (int sc = 0; sc < 3; ++sc) {
                Simulation sim;
                sim.setup(cell_flux_params({{"nx", big ? "96" : "9"}, {"ny", big ? "64" : "7"}, {"bc_xmin", bc.l},
                                            {"bc_xmax", bc.r}, {"bc_ymin", bc.b}, {"bc_ymax", bc.t},
                                            {"reconstruction", "muscl"}, {"time_scheme", kSchemeNames[sc]}}),
                          false);
                const Mesh& u = sim.mesh;
                const bool px = sim.boundaries.type(Face::Left) == BCType::Periodic;
                const bool py = sim.boundaries.type(Face::Bottom) == BCType::Periodic;
                for (int max_level : {0, 2}) {   // 2: the recursion with nothing to recurse into
                    CellMesh cm(u.Lx, u.Ly, u.nx, u.ny, max_level, px, py, u.x0, u.y0);
                    Field Uu(static_cast<size_t>(u.num_cells()));
                    for (int j = 0; j < u.ny; ++j)
                        for (int i = 0; i < u.nx; ++i) Uu[j * u.nx + i] = test_state(sim.fluid, u.xc(i), u.yc(j));
                    cm.U.resize(cm.num_leaves());
                    for (int c = 0; c < cm.num_leaves(); ++c) cm.U[c] = Uu[cm.cj[c] * u.nx + cm.ci[c]];
                    CellFluxEngine eng(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
                    eng.build(cm);
                    std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[sc]), 0.4);
                    CellAdvance adv(cm, eng, *ts);
                    const double dt = 2e-3;
                    const ResidualFn res = [&](const Field& Uin, Field& R) { return flat_residual(sim, Uin, R); };
                    bool same = true;
                    for (int k = 0; k < 4; ++k) {
                        sim.scheme->advance_fixed_dt(Uu, res, dt);
                        adv.step(dt, k * dt);
                    }
                    for (int c = 0; c < cm.num_leaves(); ++c)
                        for (int q = 0; q < kNVar; ++q) same = same && cm.U[c][q] == Uu[cm.cj[c] * u.nx + cm.ci[c]][q];
                    CHECK(same);
                    if (!same) std::printf("    %s %s/%s/%s/%s big %d max_level %d\n", kSchemeNames[sc], bc.l, bc.r, bc.b, bc.t, big, max_level);
                }
            }
}

TEST(celladvance_level0_second_order_boundary_steps_match_uniform_steps_bitwise) {
    struct BCs {
        const char *l, *r, *b, *t;
    };
    const BCs sets[] = {{"wall", "outlet", "no_slip", "moving_wall"}, {"periodic", "periodic", "wall", "wall"},
                        {"transmissive", "vel_inlet", "periodic", "periodic"},
                        {"massflow_inlet", "outlet", "wall", "no_slip"}};
    for (int big = 0; big < 2; ++big)
        for (const BCs& bc : sets)
            for (int sc = 0; sc < 3; ++sc)
              for (int rec = 0; rec < 2; ++rec) {
                if (rec == 1 && sc != 2) continue;   // WENO5-Z runs with SSP-RK3 only
                Simulation sim;
                sim.setup(cell_flux_params({{"nx", big ? "96" : "9"}, {"ny", big ? "64" : "7"}, {"bc_xmin", bc.l},
                                            {"bc_xmax", bc.r}, {"bc_ymin", bc.b}, {"bc_ymax", bc.t},
                                            {"boundary_order", "2"}, {"reconstruction", rec ? "weno5" : "muscl"}, {"time_scheme", kSchemeNames[sc]}}),
                          false);
                const Mesh& u = sim.mesh;
                const bool px = sim.boundaries.type(Face::Left) == BCType::Periodic;
                const bool py = sim.boundaries.type(Face::Bottom) == BCType::Periodic;
                for (int max_level : {0, 2}) {   // 2: the recursion with nothing to recurse into
                    CellMesh cm(u.Lx, u.Ly, u.nx, u.ny, max_level, px, py, u.x0, u.y0);
                    Field Uu(static_cast<size_t>(u.num_cells()));
                    for (int j = 0; j < u.ny; ++j)
                        for (int i = 0; i < u.nx; ++i) Uu[j * u.nx + i] = test_state(sim.fluid, u.xc(i), u.yc(j));
                    cm.U.resize(cm.num_leaves());
                    for (int c = 0; c < cm.num_leaves(); ++c) cm.U[c] = Uu[cm.cj[c] * u.nx + cm.ci[c]];
                    CellFluxEngine eng(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
                    eng.build(cm);
                    std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[sc]), 0.4);
                    CellAdvance adv(cm, eng, *ts);
                    const double dt = 2e-3;
                    const ResidualFn res = [&](const Field& Uin, Field& R) { return flat_residual(sim, Uin, R); };
                    bool same = true;
                    for (int k = 0; k < 4; ++k) {
                        sim.scheme->advance_fixed_dt(Uu, res, dt);
                        adv.step(dt, k * dt);
                    }
                    for (int c = 0; c < cm.num_leaves(); ++c)
                        for (int q = 0; q < kNVar; ++q) same = same && cm.U[c][q] == Uu[cm.cj[c] * u.nx + cm.ci[c]][q];
                    CHECK(same);
                    if (!same) std::printf("    %s %s/%s/%s/%s big %d max_level %d\n", kSchemeNames[sc], bc.l, bc.r, bc.b, bc.t, big, max_level);
                }
            }
}

TEST(celladvance_level0_weno5_steps_match_uniform_steps_bitwise) {
    // WENO5-Z on a level-0 adaptive mesh: every interior face is wide (six cells, replicated at a physical side or wrapped on a
    // periodic axis), and with boundary_order = 2 the sides have three ghost layers and wide boundary faces: the bits of the uniform
    // solver, for walls (slip, no-slip, moving), inlets, outlets and periodic axes.
    struct BCs {
        const char *l, *r, *b, *t;
    };
    const BCs sets[] = {{"wall", "outlet", "no_slip", "moving_wall"}, {"periodic", "periodic", "wall", "wall"},
                        {"transmissive", "vel_inlet", "periodic", "periodic"},
                        {"massflow_inlet", "outlet", "wall", "no_slip"}};
    const int sc = 2;   // WENO5-Z runs with SSP-RK3 only
    int cases = 0;
    for (const char* order : {"1", "2"})
        for (int big = 0; big < 2; ++big)
            for (const BCs& bc : sets) {
                Simulation sim;
                sim.setup(cell_flux_params({{"nx", big ? "96" : "9"}, {"ny", big ? "64" : "7"}, {"bc_xmin", bc.l},
                                            {"bc_xmax", bc.r}, {"bc_ymin", bc.b}, {"bc_ymax", bc.t},
                                            {"boundary_order", order}, {"reconstruction", "weno5"}, {"time_scheme", kSchemeNames[sc]}}),
                          false);
                const Mesh& u = sim.mesh;
                const bool px = sim.boundaries.type(Face::Left) == BCType::Periodic;
                const bool py = sim.boundaries.type(Face::Bottom) == BCType::Periodic;
                for (int max_level : {0, 2}) {   // 2: the recursion with nothing to recurse into
                    CellMesh cm(u.Lx, u.Ly, u.nx, u.ny, max_level, px, py, u.x0, u.y0);
                    Field Uu(static_cast<size_t>(u.num_cells()));
                    for (int j = 0; j < u.ny; ++j)
                        for (int i = 0; i < u.nx; ++i) Uu[j * u.nx + i] = test_state(sim.fluid, u.xc(i), u.yc(j));
                    cm.U.resize(cm.num_leaves());
                    for (int c = 0; c < cm.num_leaves(); ++c) cm.U[c] = Uu[cm.cj[c] * u.nx + cm.ci[c]];
                    CellFluxEngine eng(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
                    eng.build(cm);
                    int narrow = 0;
                    for (int f = 0; f < static_cast<int>(cm.faces.size()); ++f)
                        narrow += cm.faces[static_cast<size_t>(f)].kind == CellFaceKind::Interior && !eng.wide_face(f);
                    CHECK(narrow == 0);
                    std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[sc]), 0.4);
                    CellAdvance adv(cm, eng, *ts);
                    const double dt = 2e-3;
                    const ResidualFn res = [&](const Field& Uin, Field& R) { return flat_residual(sim, Uin, R); };
                    bool same = true;
                    for (int k = 0; k < 4; ++k) {
                        sim.scheme->advance_fixed_dt(Uu, res, dt);
                        adv.step(dt, k * dt);
                    }
                    for (int c = 0; c < cm.num_leaves(); ++c)
                        for (int q = 0; q < kNVar; ++q) same = same && cm.U[c][q] == Uu[cm.cj[c] * u.nx + cm.ci[c]][q];
                    CHECK(same);
                    ++cases;
                    if (!same) std::printf("    boundary_order %s %s/%s/%s/%s big %d max_level %d\n", order, bc.l, bc.r, bc.b, bc.t, big, max_level);
                }
            }
    CHECK(cases == 32);
}

TEST(celladvance_level0_fourth_flux_steps_match_uniform_steps_bitwise) {
    // flux_quadrature = fourth on a level-0 adaptive mesh: the conserved WENO5-Z states, the transverse faces of the same level and the
    // correction give the bits of the uniform fourth-order flux, for walls (slip, no-slip, moving), inlets, outlets and periodic axes,
    // with and without ghost layers.
    struct BCs {
        const char *l, *r, *b, *t;
    };
    const BCs sets[] = {{"wall", "outlet", "no_slip", "moving_wall"}, {"periodic", "periodic", "wall", "wall"},
                        {"transmissive", "vel_inlet", "periodic", "periodic"},
                        {"massflow_inlet", "outlet", "wall", "no_slip"}, {"periodic", "periodic", "periodic", "periodic"}};
    int cases = 0;
    for (const char* order : {"1", "2"})
        for (int big = 0; big < 2; ++big)
            for (const BCs& bc : sets) {
                Simulation sim;
                sim.setup(cell_flux_params({{"nx", big ? "96" : "9"}, {"ny", big ? "64" : "7"}, {"bc_xmin", bc.l},
                                            {"bc_xmax", bc.r}, {"bc_ymin", bc.b}, {"bc_ymax", bc.t},
                                            {"boundary_order", order}, {"reconstruction", "weno5"}, {"flux_quadrature", "fourth"},
                                            {"time_scheme", kSchemeNames[2]}}),
                          false);
                const Mesh& u = sim.mesh;
                const bool px = sim.boundaries.type(Face::Left) == BCType::Periodic;
                const bool py = sim.boundaries.type(Face::Bottom) == BCType::Periodic;
                for (int max_level : {0, 2}) {
                    CellMesh cm(u.Lx, u.Ly, u.nx, u.ny, max_level, px, py, u.x0, u.y0);
                    Field Uu(static_cast<size_t>(u.num_cells()));
                    for (int j = 0; j < u.ny; ++j)
                        for (int i = 0; i < u.nx; ++i) Uu[j * u.nx + i] = test_state(sim.fluid, u.xc(i), u.yc(j));
                    cm.U.resize(cm.num_leaves());
                    for (int c = 0; c < cm.num_leaves(); ++c) cm.U[c] = Uu[cm.cj[c] * u.nx + cm.ci[c]];
                    CellFluxEngine eng(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
                    eng.fourth_flux = true;
                    eng.build(cm);
                    std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[2]), 0.4);
                    CellAdvance adv(cm, eng, *ts);
                    const double dt = 2e-3;
                    const ResidualFn res = [&](const Field& Uin, Field& R) { return flat_residual(sim, Uin, R); };
                    // the residual and the wave speed of the first state, then four steps
                    Field Ru, Rc;
                    const double su = flat_residual(sim, Uu, Ru), scell = eng.residual(cm, cm.U, Rc);
                    bool same = su == scell;
                    for (int c = 0; c < cm.num_leaves(); ++c)
                        for (int q = 0; q < kNVar; ++q) same = same && Rc[c][q] == Ru[cm.cj[c] * u.nx + cm.ci[c]][q];
                    if (big && max_level == 0) {   // negative control: the midpoint flux of the same engine is not the uniform fourth-order flux
                        CellFluxEngine mid(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
                        mid.build(cm);
                        Field Rm;
                        mid.residual(cm, cm.U, Rm);
                        double diff = 0.0;
                        for (int c = 0; c < cm.num_leaves(); ++c)
                            for (int q = 0; q < kNVar; ++q) diff = std::max(diff, std::abs(Rm[c][q] - Rc[c][q]));
                        CHECK(diff > 1e-8);
                    }
                    for (int k = 0; k < 4; ++k) {
                        sim.scheme->advance_fixed_dt(Uu, res, dt);
                        adv.step(dt, k * dt);
                    }
                    for (int c = 0; c < cm.num_leaves(); ++c)
                        for (int q = 0; q < kNVar; ++q) same = same && cm.U[c][q] == Uu[cm.cj[c] * u.nx + cm.ci[c]][q];
                    CHECK(same);
                    ++cases;
                    if (!same) std::printf("    boundary_order %s %s/%s/%s/%s big %d max_level %d (speed %.17g vs %.17g)\n", order, bc.l, bc.r, bc.b,
                                           bc.t, big, max_level, scell, su);
                }
            }
    CHECK(cases == 40);
}

TEST(cellflux_fourth_jump_uses_cubic_half_cell_averages) {
    // Supersonic flow from the coarse side. A cubic density distinguishes the two half-cell averages
    // from a quadratic split. The short upwind reconstruction itself is exact through degree two.
    for (const int sign : {-1, 1}) {
        CellSetup su(true, Limiter::VanLeer, Reconstruction::Weno5);
        CellMesh m(1.0, 1.0, 16, 8, 1, true, true);
        std::vector<char> r(m.num_leaves()), join(m.num_leaves(), 0);
        for (int c = 0; c < m.num_leaves(); ++c) r[c] = sign * (m.xc(c) - 0.5) > 0;
        m.adapt(r, join);
        m.U.resize(m.num_leaves());
        const auto rho = [](double x, double h) { return 1.0 + x + x * (x * x + 0.25 * h * h); };
        const double u = sign * 2.0, h = m.dx(1);
        for (int c = 0; c < m.num_leaves(); ++c)
            m.U[c] = su.eos.prim_to_cons({rho(sign * (m.xc(c) - 0.5), m.dx(m.level[c])), u, 0.0, 1.0});
        CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
        eng.fourth_flux = true;
        eng.build(m);
        Field R;
        eng.residual(m, m.U, R);
        const double face = (-rho(-1.5 * h, h) + 5.0 * rho(-0.5 * h, h) + 2.0 * rho(0.5 * h, h)) / 6.0;
        int checked = 0;
        for (const int f : eng.level_faces(1)) {
            const CellFace& fc = m.faces[f];
            if (fc.kind != CellFaceKind::CoarseFine || std::abs(m.xc(fc.left) - 0.5) > h) continue;
            CHECK_NEAR(eng.face_flux(f)[0], u * face, 2e-14);
            ++checked;
        }
        CHECK(checked == 16);
    }
}

// A mesh refined everywhere has no leaves on its coarse levels: a step of the base level is 2^level steps of the mesh made of the fine cells.
TEST(celladvance_a_mesh_refined_everywhere_moves_like_the_fine_mesh_bitwise) {
    for (const char* scheme : kSchemeNames) {
        Simulation sim;
        sim.setup(cell_flux_params({{"reconstruction", "muscl"}, {"use_viscous", "true"}, {"mu", "0.01"}, {"time_scheme", scheme}, {"bc_ymin", "no_slip"}}), false);
        for (int levels = 1; levels <= 3; ++levels) {
            const int n = 1 << levels;
            CellMesh deep(1.5, 1.0, 6, 4, 3), fine(1.5, 1.0, 6 * n, 4 * n, 0);
            for (int k = 0; k < levels; ++k) deep.adapt(std::vector<char>(static_cast<size_t>(deep.num_leaves()), 1));
            CHECK(deep.num_leaves() == fine.num_leaves() && deep.level_begin[levels] == 0);
            const auto run = [&](CellMesh& m, int steps, double dt) {
                init_cell_case(m, sim, "Sod Shock Tube");
                CellFluxEngine eng(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
                eng.set_physics(physics_of(sim));
                eng.build(m);
                std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(sim.p.time_scheme), sim.p.cfl);
                CellAdvance adv(m, eng, *ts);
                double S = 0.0;
                for (int k = 0; k < steps; ++k) S = adv.step(dt, k * dt);
                return S;
            };
            const double dt = 1.0 / 256;
            const double S_deep = run(deep, 2, dt), S_fine = run(fine, 2 * n, dt / n);
            CHECK(S_deep > 0.0 && S_fine > 0.0);
            std::map<std::pair<int, int>, State> want;
            for (int c = 0; c < fine.num_leaves(); ++c) want[{fine.ci[c], fine.cj[c]}] = fine.U[c];
            int different = 0;
            for (int c = 0; c < deep.num_leaves(); ++c) different += deep.U[c] != want[{deep.ci[c], deep.cj[c]}];
            CHECK(different == 0);
        }
    }
}

TEST(celladvance_fourth_coarse_stages_read_the_matching_fine_states) {
    CellSetup su(true, Limiter::VanLeer, Reconstruction::Weno5);
    CellMesh m(1.0, 1.0, 16, 8, 1, true, true);
    std::vector<char> r(m.num_leaves()), join(m.num_leaves(), 0);
    for (int c = 0; c < m.num_leaves(); ++c) r[c] = m.xc(c) > 0.5;
    m.adapt(r, join);
    m.U.resize(m.num_leaves());
    for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = test_state(su.eos, m.xc(c), m.yc(c));
    CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
    eng.fourth_flux = true;
    eng.build(m);
    auto ts = make_time_scheme(TimeSchemeType::SSPRK3, 0.4);
    CellAdvance adv(m, eng, *ts);
    const int c = m.find(1, 16, 6, 0);
    CHECK(c >= 0);
    const double dt = 0.001;
    const State start = m.U[c];
    State half{}, end{};
    int fine = 0, coarse = 0;
    adv.stage_hook = [&](int l, double t) {
        if (l == 1) {
            if (++fine == 4) half = m.U[c];
        } else {
            ++coarse;
            if (t == 0.0) CHECK(m.U[c] == start);
            if (t == dt) end = m.U[c];
            if (t == dt / 2) CHECK(m.U[c] == half);
        }
    };
    adv.step(dt, 0.0);
    CHECK(fine == 6 && coarse == 3);
    CHECK(start != half && half != end && end == m.U[c]);
}

TEST(cellflux_fourth_flux_on_adapted_meshes_conserves_keeps_a_free_stream_and_is_thread_independent) {
    // Two refined levels (a refined disc, and random refinements). Conservation to roundoff with the flux registers, a uniform flow stays
    // uniform, the residual does not depend on the thread count, and it differs from the midpoint flux (the correction is on).
    for (int cfg = 0; cfg < 4; ++cfg) {
        const bool periodic = cfg & 1, disc = (cfg & 2) == 0;
        CellSetup su(periodic, Limiter::VanLeer, Reconstruction::Weno5);
        CellMesh m(1.5, 1.0, 48, 32, 2, periodic, periodic);
        std::mt19937 rng(7u + static_cast<unsigned>(cfg));
        for (int round = 0; round < 2; ++round) {
            std::vector<char> r(m.num_leaves()), c(m.num_leaves(), 0);
            for (int k = 0; k < m.num_leaves(); ++k) {
                const double x = m.xc(k) - 0.7, y = m.yc(k) - 0.5;
                r[k] = disc ? (x * x + y * y < 0.09 ? 1 : 0) : (rng() % 100 < 12 ? 1 : 0);
            }
            m.adapt(r, c);
        }
        CHECK(m.level_begin[2] < m.num_leaves());   // two refined levels
        m.U.resize(static_cast<size_t>(m.num_leaves()));
        for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = test_state(su.eos, m.xc(c), m.yc(c));
        CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
        eng.fourth_flux = true;
        eng.build(m);
        // the correction is on, and the residual does not depend on the thread count
        Field R1, Rn, Rm;
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        const double s1 = eng.residual(m, m.U, R1);
#ifdef _OPENMP
        omp_set_num_threads(omp_get_num_procs());
#endif
        const double sn = eng.residual(m, m.U, Rn);
        CHECK(bits_equal(R1, Rn) && s1 == sn);
        CellFluxEngine mid(su.eos, su.rs, &su.mu, su.bm);
        mid.build(m);
        mid.residual(m, m.U, Rm);
        double diff = 0.0;
        for (int c = 0; c < m.num_leaves(); ++c)
            for (int q = 0; q < kNVar; ++q) diff = std::max(diff, std::abs(Rm[c][q] - R1[c][q]));
        CHECK(diff > 1e-8);
        // a uniform flow stays uniform
        {
            CellMesh mf = m;
            const State u0 = su.eos.prim_to_cons({1.3, 0.4, periodic ? -0.25 : 0.0, 0.9, 0.0});   // (along the walls of the walled box)
            for (State& u : mf.U) u = u0;
            Field Rf;
            eng.residual(mf, mf.U, Rf);
            double worst = 0.0;
            for (const State& r : Rf)
                for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(r[q]));
            CHECK(worst < 1e-12);
            if (!(worst < 1e-12)) std::printf("    cfg %d: free-stream residual %.3e\n", cfg, worst);
        }
        // conservation with subcycling and the flux registers (periodic: every side closed)
        if (periodic) {
            std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[2]), 0.4);
            CellAdvance adv(m, eng, *ts);
            double before[4], mag[4], worst = 0.0;
            for (int q = 0; q < 4; ++q) {
                before[q] = cell_total(m, q);
                mag[q] = 0.0;
                for (int c = 0; c < m.num_leaves(); ++c) mag[q] += std::abs(m.U[c][q]) * m.area(c);
            }
            double S = s1;
            for (int k = 0; k < 6; ++k) S = adv.step(0.4 * m.dx(0) / S, k * 0.01);
            for (int q = 0; q < 4; ++q) worst = std::max(worst, std::abs(cell_total(m, q) - before[q]) / mag[q]);
            CHECK(worst < 1e-13);
            if (!(worst < 1e-13)) std::printf("    cfg %d: conservation error %.3e\n", cfg, worst);
        }
    }
}

TEST(cellflux_fourth_flux_fully_refined_mesh_equals_the_finer_level0_mesh) {
    // Every leaf at level 1: the fourth-order residual is that of the level-0 mesh of the same spacing (twice the base cells), bit for bit:
    // the transverse faces and the correction do not depend on the level.
    for (int periodic = 0; periodic < 2; ++periodic) {
        CellSetup su(periodic != 0, Limiter::VanLeer, Reconstruction::Weno5);
        CellMesh coarse(1.5, 1.0, 12, 8, 1, periodic != 0, periodic != 0), fine(1.5, 1.0, 24, 16, 0, periodic != 0, periodic != 0);
        coarse.adapt(std::vector<char>(static_cast<size_t>(coarse.num_leaves()), 1), std::vector<char>(static_cast<size_t>(coarse.num_leaves()), 0));
        CHECK(coarse.num_leaves() == fine.num_leaves() && coarse.level_begin[1] == 0);
        fine.U.resize(static_cast<size_t>(fine.num_leaves()));
        for (int c = 0; c < fine.num_leaves(); ++c) fine.U[c] = test_state(su.eos, fine.xc(c), fine.yc(c));
        coarse.U.resize(static_cast<size_t>(coarse.num_leaves()));
        std::vector<int> to_fine(static_cast<size_t>(coarse.num_leaves()));
        for (int c = 0; c < coarse.num_leaves(); ++c) {
            to_fine[c] = fine.find(0, coarse.ci[c], coarse.cj[c], 0);
            coarse.U[c] = fine.U[static_cast<size_t>(to_fine[c])];
        }
        CellFluxEngine ec(su.eos, su.rs, &su.mu, su.bm), ef(su.eos, su.rs, &su.mu, su.bm);
        ec.fourth_flux = ef.fourth_flux = true;
        ec.build(coarse);
        ef.build(fine);
        Field Rc, Rf;
        const double sc = ec.residual(coarse, coarse.U, Rc), sf = ef.residual(fine, fine.U, Rf);
        int bad = 0;
        double worst = 0.0;
        for (int c = 0; c < coarse.num_leaves(); ++c)
            for (int q = 0; q < kNVar; ++q) {
                const double d = std::abs(Rc[c][q] - Rf[static_cast<size_t>(to_fine[c])][q]);
                if (d != 0.0) ++bad;
                worst = std::max(worst, d);
            }
        CHECK(bad == 0 && sc == sf);
        if (bad) std::printf("    periodic %d: %d residual entries differ (worst %.3e), speed %.17g vs %.17g\n", periodic, bad, worst, sc, sf);
    }
}

TEST(cellflux_level_jump_is_exact_for_a_linear_field) {
    // A density linear in x, y (and z) with constant velocity and pressure: the conserved and the primitive variables are both linear, so
    // every reconstruction above first order is exact and the flux of every coarse-fine face must be the exact flux at the centre of that
    // fine face, to roundoff, with the fine leaf on either side, in 2-D and 3-D. The coarse side of such a face is evaluated at the centre of
    // the fine face (the coarse leaf's tangential slopes); at the coarse face's centre it was off by the tangential gradient times a quarter
    // of the coarse cell.
    const EOS eos = EOS::ideal(1.4);
    RiemannSolver rs(eos, RiemannType::HLLC);
    const double g[3] = {0.05, -0.03, 0.04};
    for (const Reconstruction rec : {Reconstruction::Muscl, Reconstruction::Weno5})
        for (int dim : {2, 3}) {
            const auto W = [&](double x, double y, double z) { return State{1.0 + g[0] * x + g[1] * y + g[2] * z, 0.3, -0.2, 1.0, dim == 3 ? 0.1 : 0.0}; };
            MusclReconstruction mu(eos, Limiter::VanLeer, rec);
            CellMesh m = dim == 2 ? CellMesh(1.0, 1.0, 16, 16, 1) : CellMesh::make_3d(1.0, 1.0, 1.0, 12, 12, 12, 1);
            BoundaryManager bm(dim == 2 ? generate_cartesian_mesh(1.0, 1.0, 16, 16) : generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 12, 12, 12), eos);
            for (Face f : {Face::Left, Face::Right, Face::Bottom, Face::Top, Face::Front, Face::Back}) bm.set_type(f, BCType::Transmissive);
            // a refined box in the middle: every coarse leaf at the jump has its tangential neighbours (no physical side in the slopes)
            std::vector<char> r(static_cast<size_t>(m.num_leaves())), c(static_cast<size_t>(m.num_leaves()), 0);
            for (int k = 0; k < m.num_leaves(); ++k) {
                const bool in = std::abs(m.xc(k) - 0.5) < 0.2 && std::abs(m.yc(k) - 0.5) < 0.2 && (dim == 2 || std::abs(m.zc(k) - 0.5) < 0.2);
                r[static_cast<size_t>(k)] = in ? 1 : 0;
            }
            m.adapt(r, c);
            m.U.resize(static_cast<size_t>(m.num_leaves()));
            for (int k = 0; k < m.num_leaves(); ++k) m.U[k] = eos.prim_to_cons(W(m.xc(k), m.yc(k), dim == 3 ? m.zc(k) : 0.0));
            CellFluxEngine eng(eos, rs, &mu, bm);
            eng.build(m);
            Field R;
            eng.residual(m, m.U, R);
            int n_cf = 0;
            double worst = 0.0;
            for (int f = 0; f < static_cast<int>(m.faces.size()); ++f) {
                const CellFace& face = m.faces[static_cast<size_t>(f)];
                if (face.kind != CellFaceKind::CoarseFine) continue;
                const int fine = m.level[static_cast<size_t>(face.left)] > m.level[static_cast<size_t>(face.right)] ? face.left : face.right;
                const double h[3] = {m.dx(1), m.dy(1), dim == 3 ? m.dz(1) : 0.0};
                double x[3] = {m.xc(fine), m.yc(fine), dim == 3 ? m.zc(fine) : 0.0};
                x[face.axis] += (fine == face.left ? 0.5 : -0.5) * h[face.axis];
                const State u = eos.prim_to_cons(W(x[0], x[1], x[2]));
                double sm = 0.0;
                const State exact = rs.face_flux(u, u, face.axis, sm);
                for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(eng.face_flux(f)[q] - exact[q]));
                ++n_cf;
            }
            CHECK(n_cf > 0);
            CHECK(worst < 1e-13);
            if (!(worst < 1e-13)) std::printf("    %s %d-D: %d coarse-fine faces, worst flux error %.3e\n", rec == Reconstruction::Muscl ? "muscl" : "weno5", dim, n_cf, worst);
        }
}

TEST(cellflux_level_jump_is_exact_for_a_quadratic_field) {
    // The conserved variables quadratic in x, y (and z) with cross terms, the leaves holding their exact averages: the coarse leaf's quadratic
    // (from its axis and diagonal neighbours, all leaves of its level or means of finer leaves around a refined box in the middle) is the field
    // itself, so the interpolated virtual cell a fine leaf sees across a jump is the exact average over the fine cell that would sit there, to
    // roundoff, with the fine leaf on either side, in 2-D and 3-D. Not a linear field: the curvature changes a fine cell's average by far more
    // than the tolerance, so the limited linear interpolation (the fallback) would fail.
    const EOS eos = EOS::ideal(1.4);
    RiemannSolver rs(eos, RiemannType::HLLC);
    for (const Reconstruction rec : {Reconstruction::Muscl, Reconstruction::Weno5})
        for (int dim : {2, 3}) {
            const double A[kNVar] = {1.0, 0.3, -0.2, 2.5, dim == 3 ? 0.1 : 0.0};
            const double B[3] = {0.05, -0.03, 0.04}, C[3] = {0.2, -0.15, 0.1}, D = 0.08;
            // the average of component k over the box of widths h centred at x (h = 0: the value; the products average to their value)
            const auto avg = [&](const double* x, const double* h) {
                State u{};
                for (int k = 0; k < kNVar; ++k) {
                    if (k == 4 && dim == 2) continue;
                    const double s = 1.0 + 0.5 * k;
                    u[k] = A[k];
                    for (int a = 0; a < dim; ++a) u[k] += s * (B[a] * x[a] + C[a] * (x[a] * x[a] + h[a] * h[a] / 12.0));
                    u[k] += s * D * (x[0] * x[1] + (dim == 3 ? x[0] * x[2] + x[1] * x[2] : 0.0));
                }
                return u;
            };
            MusclReconstruction mu(eos, Limiter::VanLeer, rec);
            CellMesh m = dim == 2 ? CellMesh(1.0, 1.0, 16, 16, 1) : CellMesh::make_3d(1.0, 1.0, 1.0, 12, 12, 12, 1);
            BoundaryManager bm(dim == 2 ? generate_cartesian_mesh(1.0, 1.0, 16, 16) : generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 12, 12, 12), eos);
            for (Face f : {Face::Left, Face::Right, Face::Bottom, Face::Top, Face::Front, Face::Back}) bm.set_type(f, BCType::Transmissive);
            std::vector<char> r(static_cast<size_t>(m.num_leaves())), c(static_cast<size_t>(m.num_leaves()), 0);
            for (int k = 0; k < m.num_leaves(); ++k)
                r[static_cast<size_t>(k)] = std::abs(m.xc(k) - 0.5) < 0.2 && std::abs(m.yc(k) - 0.5) < 0.2 && (dim == 2 || std::abs(m.zc(k) - 0.5) < 0.2);
            m.adapt(r, c);
            const auto centre = [&](int k, double* x) {
                x[0] = m.xc(k);
                x[1] = m.yc(k);
                x[2] = dim == 3 ? m.zc(k) : 0.0;
            };
            const auto widths = [&](int l, double* h) {
                h[0] = m.dx(l);
                h[1] = m.dy(l);
                h[2] = dim == 3 ? m.dz(l) : 0.0;
            };
            m.U.resize(static_cast<size_t>(m.num_leaves()));
            for (int k = 0; k < m.num_leaves(); ++k) {
                double x[3], h[3];
                centre(k, x);
                widths(m.level[static_cast<size_t>(k)], h);
                m.U[k] = avg(x, h);
            }
            CellFluxEngine eng(eos, rs, &mu, bm);
            eng.build(m);
            Field R;
            eng.residual(m, m.U, R);
            const std::vector<CellFluxEngine::InterpVirtual>& iv = eng.interpolated();
            int sides[2] = {0, 0};
            double worst = 0.0, curv = 0.0;
            for (size_t k = 0; k < iv.size(); ++k) {
                const int s = static_cast<int>(iv[k].side), axis = s / 2;
                double x[3], h[3], hc[3];
                centre(iv[k].fine, x);
                widths(m.level[static_cast<size_t>(iv[k].fine)], h);
                widths(m.level[static_cast<size_t>(iv[k].coarse)], hc);
                x[axis] += (s % 2 ? 1.0 : -1.0) * h[axis];   // the centre of the fine cell that would sit across the side
                const State exact = avg(x, h), got = eos.prim_to_cons(eng.interpolated_state(static_cast<int>(k)));
                double xm[3] = {x[0], x[1], x[2]}, xp[3] = {x[0], x[1], x[2]};   // the second difference at the coarse spacing
                xm[axis] -= hc[axis];
                xp[axis] += hc[axis];
                const State um = avg(xm, h), up = avg(xp, h);
                for (int q = 0; q < kNVar; ++q) {
                    worst = std::max(worst, std::abs(got[q] - exact[q]));
                    curv = std::max(curv, std::abs(up[q] - 2.0 * exact[q] + um[q]));
                }
                ++sides[s % 2];
            }
            CHECK(sides[0] > 0 && sides[1] > 0);
            CHECK(worst < 1e-13);
            CHECK(curv > 1e-4);
            if (!(worst < 1e-13) || !(curv > 1e-4))
                std::printf("    %s %d-D: %zu virtual cells, worst error %.3e (curvature term %.3e)\n", rec == Reconstruction::Muscl ? "muscl" : "weno5", dim,
                            iv.size(), worst, curv);
        }
}

TEST(celladvance_time_history_survives_saves_and_resumes_bitwise) {
    // With a reconstruction the finer levels read the coarse state extrapolated in time with its rate over its previous step. The checkpoint
    // holds that history (t_prev, U_prev): a run that saves halfway, and a run resumed from that checkpoint, end in the bits of the run that
    // never saved. A static mesh (a forced box with a jump at the diaphragm, no refinement by the indicator): no remesh forgets the history
    // near the stop. Control: the same checkpoint without the history keys resumes with the frozen coarse state for one step and differs.
    const fs::path root = tmp_dir() / "amr_resume_rates";
    fs::remove_all(root);
    const auto setup = [&](Simulation& sim, const char* dir, const char* steps, const char* save, const char* resume) {
        const std::string r = (root / dir).string();
        sim.setup(params_for("Sod Shock Tube", {{"use_amr", "true"}, {"nx", "40"}, {"ny", "4"}, {"amr_max_level", "1"}, {"amr_force_box", "0.2 0.5 -1 1"},
                                                {"amr_criterion", "1e9"}, {"reconstruction", "muscl"}, {"max_steps", steps}, {"save_interval", save},
                                                {"monitor_interval", "0"}, {"resume", resume}, {"use_mpi", "false"}, {"output_root", r.c_str()}}),
                  false);
    };
    const auto run = [&](const char* dir, const char* steps, const char* save, const char* resume) {
        Simulation sim;
        setup(sim, dir, steps, save, resume);
        sim.initialize_field();
        sim.solve();
        CHECK(sim.cells->max_level == 1 && sim.cells->level_begin[2] > sim.cells->level_begin[1]);
        return sim.cells->U;
    };
    const Field plain = run("a", "12", "1000000000", "false");
    const Field saved = run("b", "12", "6", "false");
    run("c", "6", "6", "false");
    // the control's checkpoint: the one of step 6 without the history
    Simulation c, d;
    setup(c, "c", "6", "1000000000", "true");
    setup(d, "d", "6", "1000000000", "true");
    NpzArchive z = read_npz(c.checkpoint_path());
    CHECK(z.count("U_prev") == 1 && z.count("t_prev") == 1);
    z.erase("U_prev");
    z.erase("t_prev");
    fs::create_directories(fs::path(d.checkpoint_path()).parent_path());
    write_npz(d.checkpoint_path(), z);
    const Field resumed = run("c", "6", "1000000000", "true");
    const Field forgotten = run("d", "6", "1000000000", "true");
    CHECK(saved == plain);
    CHECK(resumed == plain);
    CHECK(forgotten.size() == plain.size() && forgotten != plain);
}

TEST(celladvance_time_history_follows_the_leaves_through_a_remesh) {
    // After a remesh a leaf that stayed keeps its previous state, a child or a parent has none (rho = 0, so rate 0 for one step).
    CellSetup su(true);
    CellMesh m = random_adapted_mesh(true, true, 41u, 6);
    m.U.resize(m.num_leaves());
    for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = test_state(su.eos, m.xc(c), m.yc(c));
    CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
    eng.build(m);
    std::unique_ptr<TimeScheme> ts = make_time_scheme(TimeSchemeType::SSPRK2, 0.4);
    CellAdvance adv(m, eng, *ts);
    Field R;
    double S = eng.residual(m, m.U, R);
    for (int k = 0; k < 2; ++k) S = adv.step(0.4 * m.dx(0) / S, k * 0.01);
    using Id = std::array<int, 3>;
    std::map<Id, State> before;
    for (int l = 0; l < m.max_level; ++l) {
        double tp = 0.0;
        const Field* P = nullptr;
        if (!adv.time_history(l, tp, P)) continue;   // (a level with no leaf has none)
        for (int c = m.level_begin[l]; c < m.level_begin[l + 1]; ++c) before[{l, m.ci[c], m.cj[c]}] = (*P)[c - m.level_begin[l]];
    }
    std::vector<char> r(m.num_leaves(), 0), coarsen(m.num_leaves(), 0);
    r[m.level_begin[1]] = 1;   // one level-1 leaf is split (the balance may split a few coarser ones with it)
    CHECK(m.adapt(r, coarsen));
    eng.build(m);
    adv.follow_mesh();
    int kept = 0, made = 0;
    for (int l = 0; l < m.max_level; ++l) {
        double tp = 0.0;
        const Field* P = nullptr;
        if (!adv.time_history(l, tp, P)) continue;
        CHECK(static_cast<int>(P->size()) == m.level_begin[l + 1] - m.level_begin[l]);
        for (int c = m.level_begin[l]; c < m.level_begin[l + 1]; ++c) {
            const auto it = before.find({l, m.ci[c], m.cj[c]});
            const State& p = (*P)[c - m.level_begin[l]];
            if (it != before.end()) {
                CHECK(p == it->second);
                ++kept;
            } else {
                CHECK(p == State{});
                ++made;
            }
        }
    }
    CHECK(kept > 0 && made > 0);
    S = eng.residual(m, m.U, R);
    adv.step(0.4 * m.dx(0) / S, 0.02);
}

TEST(celladvance_time_history_resumes_bitwise_across_remeshes) {
    // A run that remeshes every 1 or 3 steps, saves at step 6 (a remesh step) and is resumed there ends in the bits of the run that
    // never saved: the checkpoint holds the history of the leaves that stayed and the mark of the new ones.
    const fs::path root = tmp_dir() / "amr_resume_remesh";
    for (const char* every : {"1", "3"}) {
        fs::remove_all(root);
        const auto run = [&](const char* dir, const char* steps, const char* save, const char* resume) {
            Simulation sim;
            const std::string r = (root / dir).string();
            sim.setup(params_for("Sod Shock Tube", {{"use_amr", "true"}, {"nx", "40"}, {"ny", "4"}, {"amr_max_level", "2"}, {"amr_refine_every", every},
                                                    {"reconstruction", "muscl"}, {"max_steps", steps}, {"save_interval", save},
                                                    {"monitor_interval", "0"}, {"resume", resume}, {"use_mpi", "false"}, {"output_root", r.c_str()}}),
                      false);
            sim.initialize_field();
            sim.solve();
            return std::make_pair(sim.cells->U, sim.cells->level);
        };
        const auto plain = run("a", "14", "1000000000", "false");
        const auto first = run("b", "6", "6", "false");
        const auto resumed = run("b", "8", "1000000000", "true");   // (max_steps counts the steps of this run)
        CHECK(first.second != plain.second);   // the mesh moved after the save: remeshes on both sides of it
        CHECK(resumed.second == plain.second);
        CHECK(resumed.first == plain.first);
    }
}

TEST(celladvance_conserves_across_level_jumps_and_the_control_fails) {
    for (int sc = 0; sc < 3; ++sc) {
        CellSetup su(true);
        CellMesh m = random_adapted_mesh(true, true, 41u + static_cast<unsigned>(sc), 6);
        CHECK(m.level_begin[3] < m.num_leaves());   // three levels in play
        const auto run = [&](bool replace) {
            CellMesh mm = m;
            mm.U.resize(mm.num_leaves());
            for (int c = 0; c < mm.num_leaves(); ++c) mm.U[c] = test_state(su.eos, mm.xc(c), mm.yc(c));
            CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
            eng.build(mm);
            std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[sc]), 0.4);
            CellAdvance adv(mm, eng, *ts);
            adv.flux_replacement = replace;
            Field R;
            double S = eng.residual(mm, mm.U, R);
            double before[4], mag[4], worst = 0.0;
            for (int q = 0; q < 4; ++q) {
                before[q] = cell_total(mm, q);
                mag[q] = 0.0;
                for (int c = 0; c < mm.num_leaves(); ++c) mag[q] += std::abs(mm.U[c][q]) * mm.area(c);
            }
            for (int k = 0; k < 6; ++k) S = adv.step(0.4 * mm.dx(0) / S, k * 0.01);
            for (int q = 0; q < 4; ++q) worst = std::max(worst, std::abs(cell_total(mm, q) - before[q]) / mag[q]);
            return worst;
        };
        const double with = run(true), without = run(false);
        CHECK(with < 1e-13);
        CHECK(without > 1e-8);   // negative control: the register is what conserves
        if (!(with < 1e-13) || !(without > 1e-8))
            std::printf("    %s: conservation error with replacement %.3e, without %.3e\n", kSchemeNames[sc], with, without);
    }
}

// positivity_fallback on the adaptive mesh. Two jets collide head on at Mach ~100 (p = 0.4): WENO3-Z with HLLC at CFL 0.95 leaves cells
// without density or pressure, so the repair fires. jets_admissible() is the test of Simulation's guard.
static bool jets_admissible(const EOS& eos, const State& u) {
    const double rho = u[0];
    if (!(rho > 0.0)) return false;
    const double ke = 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / rho;
    return eos.pressure_law().from_internal_energy_density(u[3] - ke) > 0.0;
}

static State jets_state(const EOS& eos, double x, double Lx) {
    return x < 0.5 * Lx ? eos.prim_to_cons({1.0, -80.0, 0.0, 0.4, 0.0}) : eos.prim_to_cons({1.0, 72.0, 0.0, 0.45, 0.0});
}

TEST(positivity_fallback_level0_steps_equal_the_uniform_steps_bitwise) {
    // The same fixed dt, on the uniform run's mesh and on one that could refine (a CFL run takes its wave-speed bound at another moment
    // there): the guarded stages repeat the same way, every state bit for bit, and the repair fires.
    for (int max_level : {0, 2}) {
        Simulation sim;
        sim.setup(cell_flux_params({{"nx", "120"}, {"ny", "4"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_ymin", "periodic"},
                                    {"bc_ymax", "periodic"}, {"reconstruction", "weno5"}, {"riemann_solver", "HLLC"},
                                    {"time_scheme", "SSP Runge-Kutta 3"}, {"positivity_fallback", "true"}, {"use_viscous", "false"}}),
                  false);
        const Mesh& u = sim.mesh;
        CellMesh cm(u.Lx, u.Ly, u.nx, u.ny, max_level, true, true, u.x0, u.y0);
        Field Uu(static_cast<size_t>(u.num_cells()));
        for (int j = 0; j < u.ny; ++j)
            for (int i = 0; i < u.nx; ++i) Uu[j * u.nx + i] = jets_state(sim.fluid, u.xc(i), u.Lx);
        cm.U.resize(cm.num_leaves());
        for (int c = 0; c < cm.num_leaves(); ++c) cm.U[c] = Uu[cm.cj[c] * u.nx + cm.ci[c]];
        CellFluxEngine eng(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
        eng.build(cm);
        std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme("SSP Runge-Kutta 3"), 0.4);
        CellAdvance adv(cm, eng, *ts);
        adv.enable_positivity_fallback([&](const State& s) { return jets_admissible(sim.fluid, s); });
        const double dt = 0.95 * std::min(u.dx, u.dy) / 82.0;
        flat_ready(sim);
        flat_put(sim, Uu);
        CellAdvance flat(*sim.cells, *sim.cell_engine, *sim.scheme);
        flat.enable_positivity_fallback([&](const State& s) { return jets_admissible(sim.fluid, s); });
        for (int k = 0; k < 12; ++k) {
            flat.step(dt, k * dt);
            adv.step(dt, k * dt);
        }
        flat_rows(sim, sim.cells->U, Uu);
        bool same = true;
        for (int c = 0; c < cm.num_leaves(); ++c)
            for (int q = 0; q < kNVar; ++q) same = same && cm.U[c][q] == Uu[cm.cj[c] * u.nx + cm.ci[c]][q];
        CHECK(same);
        CHECK(adv.positivity_repairs() > 0);
        CHECK(adv.positivity_repairs() == flat.positivity_repairs());
        if (!same) std::printf("    max_level %d: the guarded steps differ from the uniform ones\n", max_level);
    }
}

TEST(positivity_fallback_conserves_across_level_jumps_while_it_repairs) {
    // Three levels, periodic: a repeated stage replaces its flux-register contribution, so the totals stay constant to roundoff while
    // the repair fires (a stage that added its registers twice would not conserve). The opening of the vacuum sits in the middle of
    // the finest level; its coarse-fine faces are far from it for the few steps taken (a coarse leaf that loses positivity next to a
    // jump keeps the register flux of the fine stage: see CellAdvance::enable_positivity_fallback).
    CellSetup su(true, Limiter::VanLeer, Reconstruction::Weno5);
    CellMesh mm(1.2, 0.08, 60, 4, 2, true, true);
    for (int round = 0; round < 2; ++round) {
        std::vector<char> r(static_cast<size_t>(mm.num_leaves())), c(static_cast<size_t>(mm.num_leaves()), 0);
        for (int k = 0; k < mm.num_leaves(); ++k) r[static_cast<size_t>(k)] = std::abs(mm.xc(k) - 0.6) < 0.3 ? 1 : 0;
        mm.adapt(r, c);
    }
    CHECK(mm.level_begin[2] < mm.num_leaves());   // the finest level exists
    mm.U.resize(mm.num_leaves());
    for (int c = 0; c < mm.num_leaves(); ++c) mm.U[c] = jets_state(su.eos, mm.xc(c), mm.Lx);
    CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
    eng.build(mm);
    std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme("SSP Runge-Kutta 3"), 0.95);
    CellAdvance adv(mm, eng, *ts);
    adv.enable_positivity_fallback([&](const State& s) { return jets_admissible(su.eos, s); });
    double before[4], mag[4], worst = 0.0;
    for (int q = 0; q < 4; ++q) {
        before[q] = cell_total(mm, q);
        mag[q] = 0.0;
        for (int c = 0; c < mm.num_leaves(); ++c) mag[q] += std::abs(mm.U[c][q]) * mm.area(c);
    }
    double S = 82.0;
    for (int k = 0; k < 4; ++k) S = std::max(adv.step(0.95 * mm.dx(0) / S, k * 0.001), 1.0);
    for (int q = 0; q < 4; ++q) {
        if (mag[q] == 0.0) continue;   // the transverse momentum is zero everywhere
        const double e = std::abs(cell_total(mm, q) - before[q]) / mag[q];
        worst = e == e ? std::max(worst, e) : 1e30;   // a NaN is a failure
    }
    std::printf("    %lld repair passes, conservation error %.3e\n", adv.positivity_repairs(), worst);
    CHECK(adv.positivity_repairs() > 0);
    CHECK(worst < 1e-13);
    bool admissible = true;
    for (int c = 0; c < mm.num_leaves(); ++c) admissible = admissible && jets_admissible(su.eos, mm.U[c]);
    CHECK(admissible);
}

TEST(celladvance_second_order_wall_faces_conserve_mass_and_energy_in_a_closed_box) {
    // Four slip walls with ghost layers (boundary_order = 2), three levels with jumps that meet the walls: the mirrored face states
    // carry no mass and no energy through a wall, so the totals stay constant to roundoff. Momentum is not conserved (wall pressure).
    for (const Reconstruction rec : {Reconstruction::Muscl, Reconstruction::Weno5}) {
        const int sc = 2;
        CellSetup su(false, Limiter::VanLeer, rec);
        su.bm.set_boundary_types(BCType::Wall, BCType::Wall, BCType::Wall, BCType::Wall);
        BCParams bp;
        bp.boundary_order = 2;
        su.bm.set_params(bp);
        CellMesh mm = random_adapted_mesh(false, false, 57u, 6);
        CHECK(mm.level_begin[3] < mm.num_leaves());
        mm.U.resize(mm.num_leaves());
        for (int c = 0; c < mm.num_leaves(); ++c) mm.U[c] = test_state(su.eos, mm.xc(c), mm.yc(c));
        CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
        eng.build(mm);
        std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[sc]), 0.4);
        CellAdvance adv(mm, eng, *ts);
        Field R;
        double S = eng.residual(mm, mm.U, R);
        const double m0 = cell_total(mm, 0), e0 = cell_total(mm, 3);
        for (int k = 0; k < 8; ++k) S = adv.step(0.4 * mm.dx(0) / S, k * 0.01);
        const double dm = std::abs(cell_total(mm, 0) - m0) / m0, de = std::abs(cell_total(mm, 3) - e0) / e0;
        CHECK(dm < 1e-13);
        CHECK(de < 1e-13);
        if (!(dm < 1e-13) || !(de < 1e-13)) std::printf("    %s: mass error %.3e, energy error %.3e\n", rec == Reconstruction::Muscl ? "MUSCL" : "WENO5-Z", dm, de);
    }
}

TEST(celladvance_weno5_conserves_across_level_jumps_and_the_control_fails) {
    for (int sc = 2; sc < 3; ++sc) {
        CellSetup su(true, Limiter::VanLeer, Reconstruction::Weno5);
        CellMesh m = random_adapted_mesh(true, true, 41u + static_cast<unsigned>(sc), 6);
        CHECK(m.level_begin[3] < m.num_leaves());   // three levels in play
        const auto run = [&](bool replace) {
            CellMesh mm = m;
            mm.U.resize(mm.num_leaves());
            for (int c = 0; c < mm.num_leaves(); ++c) mm.U[c] = test_state(su.eos, mm.xc(c), mm.yc(c));
            CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
            eng.build(mm);
            std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[sc]), 0.4);
            CellAdvance adv(mm, eng, *ts);
            adv.flux_replacement = replace;
            Field R;
            double S = eng.residual(mm, mm.U, R);
            double before[4], mag[4], worst = 0.0;
            for (int q = 0; q < 4; ++q) {
                before[q] = cell_total(mm, q);
                mag[q] = 0.0;
                for (int c = 0; c < mm.num_leaves(); ++c) mag[q] += std::abs(mm.U[c][q]) * mm.area(c);
            }
            for (int k = 0; k < 6; ++k) S = adv.step(0.4 * mm.dx(0) / S, k * 0.01);
            for (int q = 0; q < 4; ++q) worst = std::max(worst, std::abs(cell_total(mm, q) - before[q]) / mag[q]);
            return worst;
        };
        const double with = run(true), without = run(false);
        CHECK(with < 1e-13);
        CHECK(without > 1e-8);   // negative control: the register is what conserves
        if (!(with < 1e-13) || !(without > 1e-8))
            std::printf("    %s: conservation error with replacement %.3e, without %.3e\n", kSchemeNames[sc], with, without);
    }
}

TEST(celladvance_free_stream_and_stage_times) {
    for (int sc = 0; sc < 3; ++sc) {
        CellSetup su(true);
        CellMesh m = random_adapted_mesh(true, true, 77u, 6);
        CHECK(m.level_begin[3] < m.num_leaves());
        m.U.assign(static_cast<size_t>(m.num_leaves()), su.eos.prim_to_cons({1.3, 0.8, -0.45, 2.1}));
        const Field U0 = m.U;
        CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
        eng.build(m);
        std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[sc]), 0.4);
        CellAdvance adv(m, eng, *ts);
        std::vector<std::pair<int, double>> seen;
        adv.stage_hook = [&](int l, double st) { seen.push_back({l, st}); };
        const double dt = 0.003, t0 = 0.125;
        for (int k = 0; k < 3; ++k) adv.step(dt, t0 + k * dt);
        double drift = 0.0;
        for (int c = 0; c < m.num_leaves(); ++c)
            for (int q = 0; q < kNVar; ++q) drift = std::max(drift, std::abs(m.U[c][q] - U0[c][q]));
        if (sc < 2)
            CHECK(drift == 0.0);   // zero residual in every stage: bitwise unchanged
        else
            CHECK(drift < 1e-14);   // the stage weights of SSP-RK3 sum to 1 only up to rounding
        // expected order of the stage evaluations: finer level first, two substeps, stage times as TimeScheme::step()
        const std::vector<double> off = ts->stage_offsets();
        std::vector<std::pair<int, double>> want;
        std::function<void(int, double, double)> emit = [&](int l, double d, double t) {
            if (l < m.max_level && m.level_begin[l + 2] > m.level_begin[l + 1])
                for (int sub = 0; sub < 2; ++sub) emit(l + 1, d / 2, t + sub * (d / 2));
            if (m.level_begin[l + 1] > m.level_begin[l])
                for (double o : off) want.push_back({l, o == 0.0 ? t : (o == 1.0 ? t + d : t + o * d)});
        };
        for (int k = 0; k < 3; ++k) emit(0, dt, t0 + k * dt);
        CHECK(seen == want);
        CHECK(seen.size() > 3 * off.size() * 3);
    }
}

TEST(celladvance_sod_on_a_static_refined_band) {
    // Bands fixed before the first run: the adaptive run (base 50, two levels, equivalent to 200) is within
    // 1.6 x of the uniform 200 error against the exact density, and below half the uniform 50 error.
    CellSetup su(false);
    const auto run = [&](int nx, int max_level, bool band, double xlo = 0.2, double xhi = 0.92,
                         double* win_err = nullptr, double* rho_max_out = nullptr) {
        CellMesh m(1.0, 0.08, nx, nx / 12 > 0 ? std::max(4, nx / 12) : 4, max_level);   // square cells
        if (band)
            for (int pass = 0; pass < max_level; ++pass) {
                std::vector<char> r(m.num_leaves(), 0);
                for (int c = 0; c < m.num_leaves(); ++c) r[c] = m.xc(c) > xlo && m.xc(c) < xhi;
                m.adapt(r);
            }
        m.U.resize(m.num_leaves());
        for (int c = 0; c < m.num_leaves(); ++c)
            m.U[c] = m.xc(c) < 0.5 ? su.eos.prim_to_cons({1.0, 0.0, 0.0, 1.0}) : su.eos.prim_to_cons({0.125, 0.0, 0.0, 0.1});
        CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
        eng.build(m);
        std::unique_ptr<TimeScheme> ts = make_time_scheme(TimeSchemeType::SSPRK2, 0.4);
        CellAdvance adv(m, eng, *ts);
        const double mass0 = cell_total(m, 0);
        Field R;
        double S = eng.residual(m, m.U, R), t = 0.0;
        while (t < 0.2) {
            const double dt = std::min(0.4 * m.dx(0) / S, 0.2 - t);
            S = adv.step(dt, t);
            t += dt;
        }
        CHECK_NEAR(cell_total(m, 0), mass0, 1e-12 * mass0);
        double err = 0.0, area = 0.0, rho_min = 1e9, rho_max = 0.0, werr = 0.0, warea = 0.0;
        for (int c = 0; c < m.num_leaves(); ++c) {
            rho_min = std::min(rho_min, m.U[c][0]);
            rho_max = std::max(rho_max, m.U[c][0]);
            if (m.xc(c) > 0.55 && m.xc(c) < 0.75) {
                werr += std::abs(m.U[c][0] - sod_exact_density(m.xc(c), 0.2)) * m.area(c);
                warea += m.area(c);
            }
            err += std::abs(m.U[c][0] - sod_exact_density(m.xc(c), 0.2)) * m.area(c);
            area += m.area(c);
        }
        CHECK(rho_min > 0.1 && std::isfinite(err));
        if (win_err) *win_err = werr / warea;
        if (rho_max_out) {
            *rho_max_out = rho_max;
            *win_err = werr / warea;
            CHECK(rho_min > 0.125 - 0.01 && rho_max < 1.0 + 0.01);   // TVD: no overshoot born at a jump
        }
        return std::make_pair(err / area, m.num_leaves());
    };
    const auto coarse = run(50, 0, false), fine = run(200, 0, false), amr = run(50, 2, true);
    std::printf("    Sod L1(rho): uniform 50 %.4e (%d cells), uniform 200 %.4e (%d), AMR %.4e (%d)\n", coarse.first,
                coarse.second, fine.first, fine.second, amr.first, amr.second);
    CHECK(amr.first < 1.6 * fine.first);
    CHECK(amr.first < 0.5 * coarse.first);
    CHECK(amr.second < fine.second);

    // Narrow bands, so that waves cross the coarse-fine jumps (mass to 1e-12 is checked in run; density in
    // [0.115, 1.01], i.e. no overshoot born at a jump; global error below the uniform-50 error).
    //  (a) band [0.55, 0.75], fixed first: the shock enters it at t ~ 0.03 and leaves at ~ 0.14, the contact
    //      enters at ~ 0.05 after being smeared on the coarse grid, the rarefaction stays coarse. Window error
    //      in [0.55, 0.75] required below the uniform-50 one (the contact smear made on the coarse grid stays).
    //  (b) band [0.4, 0.8], the contact is fine from t = 0 and the rarefaction head (t ~ 0.085) and the shock
    //      (t ~ 0.17) cross the jumps moving out: window error within 1.6 x of the uniform-200 one there.
    double w_a = 0.0, w_b = 0.0, w_fine = 0.0, w_coarse = 0.0, rmax = 0.0, unused = 0.0;
    const auto a = run(50, 2, true, 0.55, 0.75, &w_a, &rmax);
    const auto b = run(50, 2, true, 0.4, 0.8, &w_b, &unused);
    run(200, 0, false, 0.2, 0.92, &w_fine, &unused);
    run(50, 0, false, 0.2, 0.92, &w_coarse, &unused);
    std::printf("    Sod, waves crossing the jumps: L1 (a) %.4e (%d cells), (b) %.4e (%d cells); error in [0.55, 0.75]: (a) %.4e, (b) %.4e, "
                "uniform 200 %.4e, uniform 50 %.4e\n",
                a.first, a.second, b.first, b.second, w_a, w_b, w_fine, w_coarse);
    CHECK(a.first < coarse.first && b.first < coarse.first);
    CHECK(w_a < w_coarse);
    CHECK(w_b < 1.6 * w_fine);
}

TEST(celladvance_weno5_sod_on_a_static_refined_band) {
    // Bands fixed before the first run: the adaptive run (base 50, two levels, equivalent to 200) is within
    // 1.6 x of the uniform 200 error against the exact density, and below half the uniform 50 error.
    // The bands of the MUSCL test, except one: with the narrow band (a) the global error is not compared with the uniform 50-cell run
    // of the scheme (the uniform grid gains more from WENO5-Z than a mesh whose seams keep the four-cell stencil).
    CellSetup su5(false, Limiter::VanLeer, Reconstruction::Weno5);
    const CellSetup* cur = &su5;
    const auto run = [&](int nx, int max_level, bool band, double xlo = 0.2, double xhi = 0.92,
                         double* win_err = nullptr, double* rho_max_out = nullptr) {
        CellMesh m(1.0, 0.08, nx, nx / 12 > 0 ? std::max(4, nx / 12) : 4, max_level);   // square cells
        if (band)
            for (int pass = 0; pass < max_level; ++pass) {
                std::vector<char> r(m.num_leaves(), 0);
                for (int c = 0; c < m.num_leaves(); ++c) r[c] = m.xc(c) > xlo && m.xc(c) < xhi;
                m.adapt(r);
            }
        m.U.resize(m.num_leaves());
        for (int c = 0; c < m.num_leaves(); ++c)
            m.U[c] = m.xc(c) < 0.5 ? cur->eos.prim_to_cons({1.0, 0.0, 0.0, 1.0}) : cur->eos.prim_to_cons({0.125, 0.0, 0.0, 0.1});
        CellFluxEngine eng(cur->eos, cur->rs, &cur->mu, cur->bm);
        eng.build(m);
        std::unique_ptr<TimeScheme> ts = make_time_scheme(TimeSchemeType::SSPRK3, 0.4);
        CellAdvance adv(m, eng, *ts);
        const double mass0 = cell_total(m, 0);
        Field R;
        double S = eng.residual(m, m.U, R), t = 0.0;
        while (t < 0.2) {
            const double dt = std::min(0.4 * m.dx(0) / S, 0.2 - t);
            S = adv.step(dt, t);
            t += dt;
        }
        // the transmissive ends leak the tails of the WENO waves (1e-10 of the mass even on the uniform 50-cell grid, no seam involved);
        // conservation to roundoff across the jumps is checked on a periodic mesh by celladvance_weno5_conserves_across_level_jumps...
        CHECK_NEAR(cell_total(m, 0), mass0, 1e-8 * mass0);
        double err = 0.0, area = 0.0, rho_min = 1e9, rho_max = 0.0, werr = 0.0, warea = 0.0;
        for (int c = 0; c < m.num_leaves(); ++c) {
            rho_min = std::min(rho_min, m.U[c][0]);
            rho_max = std::max(rho_max, m.U[c][0]);
            if (m.xc(c) > 0.55 && m.xc(c) < 0.75) {
                werr += std::abs(m.U[c][0] - sod_exact_density(m.xc(c), 0.2)) * m.area(c);
                warea += m.area(c);
            }
            err += std::abs(m.U[c][0] - sod_exact_density(m.xc(c), 0.2)) * m.area(c);
            area += m.area(c);
        }
        CHECK(rho_min > 0.1 && std::isfinite(err));
        if (win_err) *win_err = werr / warea;
        if (rho_max_out) {
            *rho_max_out = rho_max;
            *win_err = werr / warea;
            CHECK(rho_min > 0.125 - 0.01 && rho_max < 1.0 + 0.01);   // TVD: no overshoot born at a jump
        }
        return std::make_pair(err / area, m.num_leaves());
    };
    const auto coarse = run(50, 0, false), fine = run(200, 0, false), amr = run(50, 2, true);
    std::printf("    Sod L1(rho): uniform 50 %.4e (%d cells), uniform 200 %.4e (%d), AMR %.4e (%d)\n", coarse.first,
                coarse.second, fine.first, fine.second, amr.first, amr.second);
    CHECK(amr.first < 1.6 * fine.first);
    CHECK(amr.first < 0.5 * coarse.first);
    CHECK(amr.second < fine.second);

    // Narrow bands, so that waves cross the coarse-fine jumps (mass to 1e-12 is checked in run; density in
    // [0.115, 1.01], i.e. no overshoot born at a jump; global error below the uniform-50 error).
    //  (a) band [0.55, 0.75], fixed first: the shock enters it at t ~ 0.03 and leaves at ~ 0.14, the contact
    //      enters at ~ 0.05 after being smeared on the coarse grid, the rarefaction stays coarse. Window error
    //      in [0.55, 0.75] required below the uniform-50 one (the contact smear made on the coarse grid stays).
    //  (b) band [0.4, 0.8], the contact is fine from t = 0 and the rarefaction head (t ~ 0.085) and the shock
    //      (t ~ 0.17) cross the jumps moving out: window error within 1.6 x of the uniform-200 one there.
    double w_a = 0.0, w_b = 0.0, w_fine = 0.0, w_coarse = 0.0, rmax = 0.0, unused = 0.0;
    const auto a = run(50, 2, true, 0.55, 0.75, &w_a, &rmax);
    const auto b = run(50, 2, true, 0.4, 0.8, &w_b, &unused);
    run(200, 0, false, 0.2, 0.92, &w_fine, &unused);
    run(50, 0, false, 0.2, 0.92, &w_coarse, &unused);
    std::printf("    Sod, waves crossing the jumps: L1 (a) %.4e (%d cells), (b) %.4e (%d cells); error in [0.55, 0.75]: (a) %.4e, (b) %.4e, "
                "uniform 200 %.4e, uniform 50 %.4e\n",
                a.first, a.second, b.first, b.second, w_a, w_b, w_fine, w_coarse);
    CHECK(b.first < coarse.first);
    CHECK(w_a < w_coarse);
    CHECK(w_b < 1.6 * w_fine);
}

TEST(cellmesh_quadratic_fill_of_children_is_exact_for_a_quadratic_and_conservative) {
    // fill.quadratic: the states are the exact cell averages of a quadratic; after random refinements (with the ripple, so some
    // parents read a coarser neighbour through its own children) every leaf away from the sides still holds its exact average,
    // and the totals do not change. Without it the children copy the parent.
    for (int dim = 2; dim <= 3; ++dim) {
        CellMesh m = dim == 2 ? CellMesh(1.0, 1.0, 16, 16, 2) : CellMesh::make_3d(1.0, 1.0, 1.0, 10, 10, 10, 2);
        const auto exact = [&](const CellMesh& a, int c) {
            const int l = a.level[static_cast<size_t>(c)];
            const double x = a.xc(c), y = a.yc(c), z = dim == 3 ? a.zc(c) : 0.0;
            const double hx = a.dx(l), hy = a.dy(l), hz = dim == 3 ? a.dz(l) : 0.0;
            State u;
            for (int n = 0; n < kNVar; ++n) {
                const double k = 1.0 + n;
                u[n] = (n == 0 ? 3.0 : (n == 3 ? 20.0 : 0.0)) + 0.1 * k * x - 0.07 * y + 0.05 * z + 0.2 * (x * x + hx * hx / 12.0) -
                       0.1 * k * (y * y + hy * hy / 12.0) + 0.06 * (z * z + hz * hz / 12.0) + 0.09 * x * y - 0.04 * x * z + 0.03 * y * z;
            }
            return u;
        };
        std::mt19937 rng(11u);
        const auto flags = [&](double share) {
            std::vector<char> r(static_cast<size_t>(m.num_leaves()), 0);
            for (char& f : r) f = static_cast<double>(rng() % 1000) < 1000.0 * share;
            return r;
        };
        m.adapt(flags(0.08));   // a mesh with level jumps, then the states on it
        m.U.resize(static_cast<size_t>(m.num_leaves()));
        for (int c = 0; c < m.num_leaves(); ++c) m.U[static_cast<size_t>(c)] = exact(m, c);
        const auto totals = [&](const CellMesh& a) {
            State t{};
            for (int c = 0; c < a.num_leaves(); ++c)
                for (int n = 0; n < kNVar; ++n) t[n] += a.volume(c) * a.U[static_cast<size_t>(c)][n];
            return t;
        };
        const State before = totals(m);
        const std::vector<char> r = flags(0.15);
        CellMesh copy = m;
        m.fill.quadratic = true;
        CHECK(m.adapt(r));
        CHECK(copy.adapt(r));
        const State after = totals(m);
        for (int n = 0; n < kNVar; ++n) CHECK_NEAR(after[n], before[n], 1e-12 * std::max(1.0, std::abs(before[n])));
        double worst = 0.0, injected = 0.0;
        int checked = 0;
        for (int c = 0; c < m.num_leaves(); ++c) {
            const double margin = 0.3;
            if (m.xc(c) < margin || m.xc(c) > 1.0 - margin || m.yc(c) < margin || m.yc(c) > 1.0 - margin ||
                (dim == 3 && (m.zc(c) < margin || m.zc(c) > 1.0 - margin)))
                continue;
            ++checked;
            const State want = exact(m, c);
            for (int n = 0; n < kNVar; ++n) {
                worst = std::max(worst, std::abs(m.U[static_cast<size_t>(c)][n] - want[n]));
                injected = std::max(injected, std::abs(copy.U[static_cast<size_t>(c)][n] - want[n]));
            }
        }
        std::printf("    %d-D: %d interior leaves, worst error %.3e (parent copied: %.3e)\n", dim, checked, worst, injected);
        CHECK(checked > 20);
        CHECK(worst < 1e-11);
        CHECK(injected > 1e-4);
    }
}

TEST(cellflux_level_jump_and_new_children_are_exact_at_slip_sides_for_a_mirrored_quadratic) {
    // A quadratic that is its own mirror image in the slip side y = 0 (3-D: and z = 0; the momentum across a side is odd, the rest even), exact cell
    // averages, a refined box in the corner of these sides: the cells the fine leaves see across the jump and the children of newly refined leaves
    // are its exact averages up to the sides. The control: with an open side instead of the slip wall they are not.
    const EOS eos = EOS::ideal(1.4);
    RiemannSolver rs(eos, RiemannType::HLLC);
    const MusclReconstruction mu(eos, Limiter::VanLeer, Reconstruction::Muscl);
    for (int dim : {2, 3})
        for (const bool slip : {true, false}) {
            const auto avg = [&](const double* x, const double* h) {
                const auto sq = [&](int a) { return x[a] * x[a] + h[a] * h[a] / 12.0; };
                State u{};
                for (int q : {0, 1, 3}) u[static_cast<size_t>(q)] = (q == 0 ? 1.0 : q == 1 ? 0.3 : 2.5) + (1.0 + 0.5 * q) * (0.05 * x[0] + 0.1 * sq(0) - 0.15 * sq(1) + (dim == 3 ? 0.12 * sq(2) : 0.0));
                u[2] = x[1] * (0.2 - 0.1 * x[0]);
                if (dim == 3) u[4] = x[2] * (-0.15 + 0.08 * x[0]);
                return u;
            };
            CellMesh m = dim == 2 ? CellMesh(1.0, 1.0, 16, 16, 1) : CellMesh::make_3d(1.0, 1.0, 1.0, 12, 12, 12, 1);
            const auto exact = [&](int c, int side) {   // of the leaf, or of the cell of its size across a side
                const int l = m.level[static_cast<size_t>(c)];
                double x[3] = {m.xc(c), m.yc(c), dim == 3 ? m.zc(c) : 0.0};
                const double h[3] = {m.dx(l), m.dy(l), dim == 3 ? m.dz(l) : 0.0};
                if (side >= 0) x[side / 2] += (side % 2 ? 1.0 : -1.0) * h[side / 2];
                return avg(x, h);
            };
            const auto flags = [&](double from, double to) {
                std::vector<char> r(static_cast<size_t>(m.num_leaves()));
                for (int c = 0; c < m.num_leaves(); ++c) r[static_cast<size_t>(c)] = m.level[static_cast<size_t>(c)] == 0 && m.xc(c) > from && m.xc(c) < to && m.yc(c) < 0.3 && (dim == 2 || m.zc(c) < 0.3);
                return r;
            };
            const auto fill = [&] {
                m.U.resize(static_cast<size_t>(m.num_leaves()));
                for (int c = 0; c < m.num_leaves(); ++c) m.U[static_cast<size_t>(c)] = exact(c, -1);
            };
            const auto error = [](const State& a, const State& b) {
                double e = 0.0;
                for (size_t q = 0; q < kNVar; ++q) e = std::max(e, std::abs(a[q] - b[q]));
                return e;
            };
            BoundaryManager bm(dim == 2 ? generate_cartesian_mesh(1.0, 1.0, 16, 16) : generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 12, 12, 12), eos);
            for (Face f : {Face::Left, Face::Right, Face::Bottom, Face::Top, Face::Front, Face::Back}) bm.set_type(f, BCType::Transmissive);
            if (slip) {
                bm.set_type(Face::Bottom, BCType::Wall);
                bm.set_type(Face::Front, BCType::Wall);
            }
            m.adapt(flags(0.35, 0.65), {});
            fill();
            CellFluxEngine eng(eos, rs, &mu, bm);
            eng.build(m);
            Field R;
            eng.residual(m, m.U, R);
            double jump = 0.0;
            int beside = 0;
            const std::vector<CellFluxEngine::InterpVirtual>& iv = eng.interpolated();
            for (size_t k = 0; k < iv.size(); ++k) {
                jump = std::max(jump, error(eos.prim_to_cons(eng.interpolated_state(static_cast<int>(k))), exact(iv[k].fine, static_cast<int>(iv[k].side))));
                beside += m.cj[static_cast<size_t>(iv[k].coarse)] == 0;
            }
            m.fill = {true, 0.4, 0.0, {}};
            for (int s = 0; s < 2 * dim; ++s) m.fill.mirror[s] = eng.mirror_side(s);
            const int before = m.num_leaves();
            CHECK(m.adapt(flags(0.2, 0.8), {}));
            double kids = 0.0;
            for (int c = 0; c < m.num_leaves(); ++c) kids = std::max(kids, error(m.U[static_cast<size_t>(c)], exact(c, -1)));
            std::printf("    %d-D, %s: %d cells across the jump beside the side, worst %.1e; %d new leaves, worst %.1e\n", dim, slip ? "slip wall" : "open side", beside, jump, m.num_leaves() - before, kids);
            CHECK(beside > 0);
            CHECK(slip ? jump < 1e-13 && kids < 1e-13 : jump > 1e-5 && kids > 1e-5);
        }
}

TEST(cellmesh_quadratic_fill_of_children_makes_no_new_extrema_at_a_step) {
    // Sod's two states across an oblique step: the children stay within [right, left] in density and pressure (the fill's
    // guard: the range of the cells read, nothing wider) and the totals do not change.
    CellMesh m(1.0, 1.0, 16, 16, 2);
    m.fill.quadratic = true;
    m.U.resize(static_cast<size_t>(m.num_leaves()));
    for (int c = 0; c < m.num_leaves(); ++c)
        m.U[static_cast<size_t>(c)] = m.xc(c) + 0.4 * m.yc(c) < 0.7 ? State{1.0, 0.0, 0.0, 2.5, 0.0} : State{0.125, 0.0, 0.0, 0.25, 0.0};
    const auto mass = [&]() {
        double t = 0.0;
        for (int c = 0; c < m.num_leaves(); ++c) t += m.volume(c) * m.U[static_cast<size_t>(c)][0];
        return t;
    };
    const double before = mass();
    CHECK(m.adapt(std::vector<char>(static_cast<size_t>(m.num_leaves()), 1)));
    double lo = 1.0, hi = 0.125, elo = 2.5, ehi = 0.25;
    for (const State& u : m.U) {
        lo = std::min(lo, u[0]);
        hi = std::max(hi, u[0]);
        elo = std::min(elo, u[3]);
        ehi = std::max(ehi, u[3]);
    }
    CHECK(lo >= 0.125 - 1e-12 && hi <= 1.0 + 1e-12);
    CHECK(elo >= 0.25 - 1e-12 && ehi <= 2.5 + 1e-12);
    CHECK_NEAR(mass(), before, 1e-12);
}

// The face list and the neighbours of a mesh with regular blocks against those of the same leaves with all faces.
static void check_blocks_against_all_faces(const CellMesh& m, const CellMesh& all, long long& dropped, int& partial) {
    CHECK(m.num_leaves() == all.num_leaves() && m.level == all.level && m.ci == all.ci && m.cj == all.cj && m.ck == all.ck);
    std::vector<const CellFace*> kept;
    for (const CellFace& f : all.faces)
        if (!(f.kind == CellFaceKind::Interior && m.inner[static_cast<size_t>(f.left)] && m.inner[static_cast<size_t>(f.right)])) kept.push_back(&f);
    dropped += static_cast<long long>(all.faces.size() - kept.size());
    bool same = kept.size() == m.faces.size();
    for (size_t f = 0; same && f < kept.size(); ++f) {
        const CellFace &a = m.faces[f], &b = *kept[f];
        same = a.left == b.left && a.right == b.right && a.level == b.level && a.kind == b.kind && a.axis == b.axis && a.tpos == b.tpos && a.tpos2 == b.tpos2 &&
               a.length == b.length && (a.kind != CellFaceKind::Boundary || a.side == b.side);
    }
    CHECK(same);
    // a neighbour without a face between is found from the leaves
    bool beside = true;
    for (int c = 0; c < m.num_leaves(); ++c)
        for (int s = 0; s < m.sides(); ++s) {
            const CellNeighbour a = m.neighbour(c, static_cast<Face>(s)), b = all.neighbour(c, static_cast<Face>(s));
            beside = beside && a.kind == b.kind && a.a == b.a && a.b == b.b && a.c == b.c && a.d == b.d;
        }
    CHECK(beside);
    // the rule itself, leaf by leaf: an inner leaf finds leaves of its level in reach, or the ghost layers of a side of the domain
    // (one of the rule's if it touches it), straight and (diagonal) across its edges
    bool regular = true;
    for (int c = 0; c < m.num_leaves(); ++c) {
        if (!m.inner[static_cast<size_t>(c)]) continue;
        for (int s = 0; s < m.sides(); ++s) {
            int g = c;
            for (int d = 1; d <= m.block_rule.reach && regular; ++d) {
                const CellNeighbour n = all.neighbour(g, static_cast<Face>(s));
                if ((d > 1 || (m.block_rule.sides >> s & 1)) && n.kind == CellNeighbour::Kind::Boundary) break;   // (ghost layers)
                regular = n.kind == CellNeighbour::Kind::Same;
                g = n.a;
                for (int t = (s / 2 + 1) * 2; m.block_rule.diagonal && d == 1 && regular && t < m.sides(); ++t) {
                    const CellNeighbour::Kind k = all.neighbour(g, static_cast<Face>(t)).kind;
                    regular = k == CellNeighbour::Kind::Same || k == CellNeighbour::Kind::Boundary;
                }
            }
        }
    }
    CHECK(regular);
    for (const CellBlock& k : m.blocks) {
        const int count = m.dim == 3 ? k.edge * k.edge * k.edge : k.edge * k.edge;
        partial += std::count(m.inner.begin() + k.first, m.inner.begin() + k.first + count, char(1)) < count;
    }
}

TEST(cellmesh_blocks_drop_only_the_faces_between_their_leaves) {
    // Quadtree and octree, periodic and with sides, a base mesh that is no multiple of a block too: after every one of a run of adapts (a moving
    // refined spot and random joins) the faces, updated from the ones before, are those of a mesh with all faces less the ones inside the blocks,
    // and those of a mesh built anew; the blocks do not depend on the number of threads.
    long long dropped = 0;
    int partial = 0, adapts = 0;
    for (const int dim : {2, 3})
        for (const bool periodic : {true, false})
            for (const BlockRule& rule : {BlockRule{2, false}, BlockRule{3, true}, BlockRule{2, true, {}, 0b110101}, BlockRule{3, false, {}, 0b111111}}) {
                const int nx = dim == 2 ? 72 : 24, ny = dim == 2 ? 64 : 24;
                const auto make = [&](BlockRule r) {
                    return dim == 2 ? CellMesh(1.5, 1.0, nx, ny, 2, periodic, periodic, 0.0, 0.0, r)
                                    : CellMesh::make_3d(1.0, 1.0, 1.0, nx, ny, 26, 1, periodic, periodic, false, 0.0, 0.0, 0.0, r);
                };
                CellMesh m = make(rule), all = make(BlockRule{});
                check_blocks_against_all_faces(m, all, dropped, partial);
                std::mt19937 rng(17u);
                for (int it = 0; it < (dim == 2 ? 8 : 4); ++it) {
                    const double x = 0.35 + 0.05 * it, y = 0.5 + 0.04 * it;
                    std::vector<char> r(static_cast<size_t>(m.num_leaves())), c(r.size());
                    for (int k = 0; k < m.num_leaves(); ++k) {
                        const double d = std::max(std::abs(m.xc(k) / m.Lx - x), std::abs(m.yc(k) / m.Ly - y));
                        r[static_cast<size_t>(k)] = d < (m.level[k] ? 0.14 : 0.24) && (dim == 2 || std::abs(m.zc(k) - 0.5) < 0.3);
                        c[static_cast<size_t>(k)] = !r[static_cast<size_t>(k)] && rng() % 100 < 97;
                    }
                    const bool changed = m.adapt(r, c);
                    CHECK(all.adapt(r, c) == changed);
                    if (!changed) continue;
                    ++adapts;
                    check_blocks_against_all_faces(m, all, dropped, partial);
                    for (const int threads : {1, 5}) {
#ifdef _OPENMP
                        omp_set_num_threads(threads);
#endif
                        CellMesh anew = make(rule);
                        if (dim == 2) anew.assign_leaves(m.level, m.ci, m.cj);
                        else anew.assign_leaves(m.level, m.ci, m.cj, m.ck);
                        CHECK(anew.same_arrays(m) && anew.blocks.size() == m.blocks.size() && anew.block_begin == m.block_begin);
                    }
#ifdef _OPENMP
                    omp_set_num_threads(omp_get_num_procs());
#endif
                }
            }
    std::printf("    %d adapts, %lld faces left out, %d blocks with irregular leaves\n", adapts, dropped, partial);
    CHECK(adapts >= 20 && dropped > 100000 && partial > 10);
    // a share looks for blocks only among the leaves it is told to (block_span), and a block goes to a share whole or not at all
    CellMesh m(1.0, 1.0, 32, 32, 0, true, true, 0.0, 0.0, BlockRule{2, false});
    const std::vector<char> every(static_cast<size_t>(m.num_leaves()), 1);
    const auto refused = [](const auto& f) {
        try {
            f();
        } catch (const std::logic_error&) {
            return true;
        }
        return false;
    };
    CellMesh share = CellMesh::make_empty(m);
    CHECK(!share.block_rule.on());
    share.block_rule = m.block_rule;
    CHECK(refused([&] { share.build_from(m, every, nullptr); }));
    share.block_span = {{0, 512}};   // the lower half of the keys
    share.build_from(m, every, nullptr);
    for (int c = 0; c < share.num_leaves(); ++c) CHECK((share.inner[static_cast<size_t>(c)] != 0) == (c < 512));
    CHECK(m.faces.empty() && share.partial && !share.faces.empty());
    std::vector<int> a, f;
    std::vector<char> less(every);
    less[100] = 0;
    CHECK(refused([&] { share.keep_partial(less, std::vector<char>(share.faces.size(), 1), a, f); }));
}
