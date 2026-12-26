// AMR: viscous, forces, sources, immersed body, non-reflecting outlet, physics on adapted meshes
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_amr_common.hpp"

// ---------------------------------------------------------------------------
// CellFluxEngine physics (viscous, forces, sources, immersed body, non-reflecting outlet)
// ---------------------------------------------------------------------------


TEST(cellphys_viscous_matches_uniform_bitwise) {
    struct BCs {
        const char *l, *r, *b, *t;
    };
    const BCs sets[] = {{"wall", "wall", "wall", "wall"},
                        {"transmissive", "outlet", "no_slip", "moving_wall"},
                        {"vel_inlet", "outlet", "wall", "transmissive"},
                        {"massflow_inlet", "transmissive", "no_slip", "no_slip"},
                        {"periodic", "periodic", "no_slip", "moving_wall"},
                        {"moving_wall", "no_slip", "periodic", "periodic"},
                        {"periodic", "periodic", "periodic", "periodic"}};
    int n = 0;
    for (const BCs& bc : sets)
        for (const char* muscl : {"none", "muscl"}) {
            ParityRig rig({{"bc_xmin", bc.l}, {"bc_xmax", bc.r}, {"bc_ymin", bc.b}, {"bc_ymax", bc.t},
                           {"use_viscous", "true"}, {"mu", "0.05"}, {"reconstruction", muscl}});
            const bool same = rig.residual_equal();
            CHECK(same);
            if (!same) std::printf("    viscous %s/%s/%s/%s muscl %s\n", bc.l, bc.r, bc.b, bc.t, muscl);
            ++n;
        }
    CHECK(n == 14);
    // parallel size
    ParityRig big({{"nx", "96"}, {"ny", "64"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_ymin", "no_slip"},
                   {"bc_ymax", "moving_wall"}, {"use_viscous", "true"}, {"mu", "0.05"}, {"reconstruction", "muscl"}});
    CHECK(big.residual_equal());
}

TEST(cellphys_viscous_second_order_boundary_matches_uniform_bitwise) {
    // boundary_order = 2: the corner entries of the tangential differences (BoundaryManager::fix_frame_corners) and the face values
    // of the neighbours along a wall, on every combination of wall kinds, with MUSCL and WENO5-Z, on a small and a larger mesh
    struct BCs {
        const char *l, *r, *b, *t;
    };
    const BCs sets[] = {{"wall", "wall", "wall", "wall"},
                        {"transmissive", "outlet", "no_slip", "moving_wall"},
                        {"vel_inlet", "outlet", "wall", "transmissive"},
                        {"massflow_inlet", "transmissive", "no_slip", "no_slip"},
                        {"periodic", "periodic", "no_slip", "moving_wall"},
                        {"moving_wall", "no_slip", "periodic", "periodic"},
                        {"no_slip", "moving_wall", "moving_wall", "no_slip"},
                        {"nonreflecting", "wall", "no_slip", "transmissive"},
                        {"wall", "moving_wall", "wall", "wall"}, {"wall", "wall", "moving_wall", "wall"}, {"wall", "moving_wall", "moving_wall", "wall"},
                        {"no_slip", "wall", "moving_wall", "wall"}, {"wall", "moving_wall", "no_slip", "wall"}};
    int n = 0;
    for (const BCs& bc : sets)
        for (const char* rec : {"muscl", "weno5"})
            for (const char* big : {"0", "1"}) {
                ParityRig rig({{"nx", big[0] == '1' ? "48" : "9"}, {"ny", big[0] == '1' ? "40" : "7"}, {"bc_xmin", bc.l},
                               {"bc_xmax", bc.r}, {"bc_ymin", bc.b}, {"bc_ymax", bc.t}, {"use_viscous", "true"}, {"mu", "0.05"},
                               {"reconstruction", rec}, {"boundary_order", "2"},
                               {"time_scheme", "SSP Runge-Kutta 3"}});
                const bool same = rig.residual_equal();
                CHECK(same);
                if (!same) std::printf("    viscous bo2 %s/%s/%s/%s %s big %s\n", bc.l, bc.r, bc.b, bc.t, rec, big);
                ++n;
            }
    CHECK(n == 52);
}

TEST(cellphys_forces_and_sources_match_uniform_bitwise) {
    ParityRig bf({{"use_viscous", "true"}, {"mu", "0.03"}, {"use_bodyforce", "true"}, {"gx", "0.3"}, {"gy", "-0.7"},
                  {"bc_ymin", "no_slip"}, {"reconstruction", "muscl"}});
    CHECK(bf.sim.body_force != nullptr && bf.residual_equal());
    ParityRig steady({{"use_viscous", "true"}, {"mu", "0.03"}, {"source_rho", "0.1*sin(3*x)*cos(2*y)"},
                      {"source_mx", "0.2*x*y"}, {"source_my", "0.3"}, {"source_E", "0.5*cos(x+y)"}, {"reconstruction", "muscl"}});
    CHECK(steady.sim.p.use_source && !steady.sim.p.source_unsteady && steady.residual_equal());
    ParityRig unsteady({{"source_rho", "0.1*sin(3*x+t)"}, {"source_E", "0.5*cos(x+y)*t"}, {"reconstruction", "muscl"}});
    CHECK(unsteady.sim.p.source_unsteady);
    CHECK(unsteady.residual_equal(0.0) && unsteady.residual_equal(0.37) && unsteady.residual_equal(1.25));
    // the time actually enters
    unsteady.sim.scheme->stage_time = 0.0;
    unsteady.eng->stage_time = 0.0;
    Field a, b;
    unsteady.eng->residual(*unsteady.cm, unsteady.cm->U, a);
    unsteady.eng->stage_time = 0.9;
    unsteady.eng->residual(*unsteady.cm, unsteady.cm->U, b);
    CHECK(!bits_equal(a, b));
}

TEST(cellphys_nonreflecting_matches_uniform_bitwise) {
    for (const char* beta : {"-1", "0.3", "1"}) {
        ParityRig rig({{"bc_xmax", "nonreflecting"}, {"bc_ymax", "nonreflecting"}, {"bc_xmin", "outlet"}, {"bc_ymin", "wall"},
                       {"p_out", "17.5"}, {"nrbc_beta", beta}, {"reconstruction", "muscl"}});
        CHECK(rig.residual_equal());
        ParityRig per({{"bc_xmax", "nonreflecting"}, {"bc_xmin", "wall"}, {"bc_ymin", "periodic"}, {"bc_ymax", "periodic"},
                       {"p_out", "17.5"}, {"nrbc_beta", beta}, {"use_viscous", "true"}, {"mu", "0.02"}});
        CHECK(per.residual_equal());
    }
}

TEST(cellphys_viscous_ghost_matches_the_padded_state) {
    // BoundaryManager::viscous_ghost is the 2-D rule of get_padded_U for every boundary type
    const Mesh m = generate_cartesian_mesh(1.0, 1.0, 5, 4);
    const EOS eos = EOS::ideal(1.4);
    for (BCType t : {BCType::Wall, BCType::NoSlip, BCType::MovingWall, BCType::VelInlet, BCType::MassflowInlet, BCType::Outlet,
                     BCType::Transmissive, BCType::NonReflecting})
        for (int side = 0; side < 4; ++side) {
            BoundaryManager bm(m, eos);
            bm.set_boundary_types(BCType::Transmissive, BCType::Transmissive, BCType::Transmissive, BCType::Transmissive);
            bm.set_type(static_cast<Face>(side), t);
            BCParams bp;
            bp.u_in = 0.8;
            bp.v_in = -0.3;
            bm.set_params(bp);
            Field U(20);
            for (int c = 0; c < 20; ++c) U[c] = test_state(eos, 0.2 * c, 0.1 * c + 0.3);
            Field P;
            bm.get_padded_U(U, P);
            const int W = 7;
            for (int k = 0; k < (side < 2 ? 4 : 5); ++k) {
                int cell, pad;
                switch (side) {
                case 0: cell = k * 5; pad = (k + 1) * W; break;
                case 1: cell = k * 5 + 4; pad = (k + 1) * W + 6; break;
                case 2: cell = k; pad = k + 1; break;
                default: cell = 15 + k; pad = 5 * W + k + 1; break;
                }
                const State g = bm.viscous_ghost(static_cast<Face>(side), U[cell]);
                CHECK(g == P[pad]);
            }
        }
}

// ---------------------------------------------------------------------------
// Physics on adapted meshes
// ---------------------------------------------------------------------------


TEST(celladvance_viscous_conservation_free_stream_and_control) {
    const EOS eos = EOS::ideal(1.4);
    NavierStokes ns(eos, 0.08, 0.72);
    for (int sc = 0; sc < 3; ++sc) {
        CellSetup su(true);
        CellMesh m = random_adapted_mesh(true, true, 91u + static_cast<unsigned>(sc), 6);
        CHECK(m.level_begin[3] < m.num_leaves());
        CellPhysics ph;
        ph.ns = &ns;
        const auto run = [&](bool replace, bool uniform_state) {
            CellMesh mm = m;
            mm.U.resize(mm.num_leaves());
            for (int c = 0; c < mm.num_leaves(); ++c)
                mm.U[c] = uniform_state ? eos.prim_to_cons({1.3, 0.8, -0.45, 2.1}) : test_state(eos, mm.xc(c), mm.yc(c));
            const Field U0 = mm.U;
            CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
            eng.set_physics(ph);
            eng.build(mm);
            std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(kSchemeNames[sc]), 0.3);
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
            for (int k = 0; k < 5; ++k) S = adv.step(0.3 * mm.dx(0) / S, k * 0.01);
            for (int q = 0; q < 4; ++q) worst = std::max(worst, std::abs(cell_total(mm, q) - before[q]) / mag[q]);
            double drift = 0.0;
            for (int c = 0; c < mm.num_leaves(); ++c)
                for (int q = 0; q < kNVar; ++q) drift = std::max(drift, std::abs(mm.U[c][q] - U0[c][q]));
            return std::make_pair(worst, drift);
        };
        const auto with = run(true, false), without = run(false, false), stream = run(true, true);
        CHECK(with.first < 1e-13);
        CHECK(without.first > 1e-8);   // negative control
        CHECK(stream.second < 1e-14);   // a uniform state has zero gradients: nothing moves
        if (!(with.first < 1e-13)) std::printf("    %s: viscous conservation error %.3e\n", kSchemeNames[sc], with.first);
    }
}

TEST(celladvance_fully_refined_mesh_equals_the_finer_uniform_mesh) {
    // every leaf at level 1 (level 0 empty): the same arithmetic as the uniform 64x64 mesh with two substeps of dt/2
    Simulation sim;
    sim.setup(params_for("Manufactured Solution", {{"nx", "32"}, {"ny", "32"}}), false);
    CellMesh amr(sim.mesh.Lx, sim.mesh.Ly, 32, 32, 1, true, true);
    amr.adapt(std::vector<char>(static_cast<size_t>(amr.num_leaves()), 1));
    CellMesh uni(sim.mesh.Lx, sim.mesh.Ly, 64, 64, 0, true, true);
    CHECK(amr.num_leaves() == uni.num_leaves() && amr.level_begin[1] == 0);
    init_cell_case(amr, sim, "Manufactured Solution");
    init_cell_case(uni, sim, "Manufactured Solution");
    CHECK(amr.U == uni.U);
    CellFluxEngine ea(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries), eu(sim.fluid, sim.riemann, sim.muscl.get(), sim.boundaries);
    ea.set_physics(physics_of(sim));
    eu.set_physics(physics_of(sim));
    ea.build(amr);
    eu.build(uni);
    std::unique_ptr<TimeScheme> ta = make_time_scheme(parse_time_scheme(sim.p.time_scheme), 0.4);
    std::unique_ptr<TimeScheme> tu = make_time_scheme(parse_time_scheme(sim.p.time_scheme), 0.4);
    CellAdvance aa(amr, ea, *ta), au(uni, eu, *tu);
    const double dt = 1e-3;
    for (int k = 0; k < 3; ++k) {
        aa.step(dt, k * dt);
        au.step(dt / 2, k * dt);
        au.step(dt / 2, k * dt + dt / 2);
    }
    CHECK(amr.U == uni.U);
}

TEST(cellflux_level_pieces_equal_the_whole_residual) {
    // compute_level_fluxes + gather_level of every level == the residual's slices bit for bit on random meshes of four levels, for MUSCL,
    // WENO5-Z and the fourth-order flux with viscous terms. The pass of a level evaluates only the virtual cells of the sizes it reads
    // (the whole residual every one); FENICE_CHECK_HALO, on in the tests, makes the others NaN.
    struct Scheme {
        Reconstruction rec;
        bool fourth;
    };
    int n = 0;
    for (const Scheme sc : {Scheme{Reconstruction::Muscl, false}, Scheme{Reconstruction::Weno5, false}, Scheme{Reconstruction::Weno5, true}})
        for (const bool periodic : {true, false})
            for (const unsigned seed : {3u, 4u}) {
                CellSetup su(periodic, Limiter::VanLeer, sc.rec);
                NavierStokes ns(su.eos, 0.05, 0.72);
                CellMesh m = random_adapted_mesh(periodic, periodic, seed, 6);
                CHECK(m.max_level >= 2 && m.level_begin[m.max_level] < m.num_leaves());
                m.U.resize(static_cast<size_t>(m.num_leaves()));
                for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = test_state(su.eos, m.xc(c), m.yc(c));
                CellFluxEngine eng(su.eos, su.rs, &su.mu, su.bm);
                CellPhysics ph;
                ph.ns = &ns;
                eng.set_physics(ph);
                eng.fourth_flux = sc.fourth;
                eng.build(m);
                Field R;
                const double S = eng.residual(m, m.U, R);
                bool same = eng.wave_speed(m, m.U) == S;
                for (int l = 0; l <= m.max_level; ++l) {
                    eng.compute_level_fluxes(m, m.U, l);
                    Field Rl;
                    eng.gather_level(m, l, false, Rl);
                    same = same && bits_equal(Rl, Field(R.begin() + m.level_begin[l], R.begin() + m.level_begin[l + 1]));
                }
                CHECK(same);
                CHECK(std::isfinite(S) && S > 0.0);
                ++n;
            }
    CHECK(n == 12);
}

TEST(cellflux_viscous_jump_faces_are_exact_for_a_linear_field) {
    // Linear u, v (and w), p at constant density: T = p / rho is linear, every gradient is constant, so the viscous flux of every
    // face is the same exact value. A coarse-fine face differences the fine leaf against its interpolated virtual cell (on the
    // normal through the fine centre) and is exact; control: the difference with the coarse leaf itself, whose centre is offset
    // along the face by a quarter of its width, is wrong by a third of the tangential derivative.
    const EOS eos = EOS::ideal(1.4);
    const double mu = 0.05, pr = 0.72, k = eos.transport_law().thermal_conductivity(mu, pr);
    NavierStokes ns(eos, mu, pr);
    const double g[3][3] = {{0.04, -0.03, 0.02}, {0.025, 0.035, -0.015}, {-0.01, 0.02, 0.03}};   // du_a / dx_b
    const double gp[3] = {-0.06, 0.05, 0.04};
    for (const int dim : {2, 3}) {
        CellMesh m = dim == 2 ? CellMesh(8.0, 8.0, 8, 8, 1) : CellMesh::make_3d(8.0, 8.0, 8.0, 8, 8, 8, 1);
        std::vector<char> r(static_cast<size_t>(m.num_leaves()), 0);
        r[m.find(0, 3, 3, dim == 3 ? 3 : 0)] = 1;   // one interior block
        m.adapt(r);
        BoundaryManager bm(dim == 2 ? generate_cartesian_mesh(8.0, 8.0, 8, 8) : generate_cartesian_mesh_3d(8.0, 8.0, 8.0, 8, 8, 8), eos);
        bm.set_boundary_types(BCType::Transmissive, BCType::Transmissive, BCType::Transmissive, BCType::Transmissive);
        if (dim == 3) {   // front / back are periodic by default
            bm.set_type(Face::Front, BCType::Transmissive);
            bm.set_type(Face::Back, BCType::Transmissive);
        }
        RiemannSolver rs(eos, RiemannType::HLLC);
        MusclReconstruction mus(eos, Limiter::VanLeer);
        CellFluxEngine eng(eos, rs, &mus, bm);
        CellPhysics ph;
        ph.ns = &ns;
        eng.set_physics(ph);
        eng.build(m);
        const auto pos = [&](int c) { return std::array<double, 3>{m.xc(c), m.yc(c), dim == 3 ? m.zc(c) : 0.0}; };
        const auto vel = [&](const std::array<double, 3>& x, int a) {
            const double base[3] = {0.3, -0.2, dim == 3 ? 0.1 : 0.0};
            if (a == 2 && dim == 2) return 0.0;
            return base[a] + g[a][0] * x[0] + g[a][1] * x[1] + (dim == 3 ? g[a][2] * x[2] : 0.0);
        };
        const auto pres = [&](const std::array<double, 3>& x) { return 2.0 + gp[0] * x[0] + gp[1] * x[1] + (dim == 3 ? gp[2] * x[2] : 0.0); };
        m.U.resize(m.num_leaves());
        for (int c = 0; c < m.num_leaves(); ++c) {
            const auto x = pos(c);
            m.U[c] = eos.prim_to_cons({1.0, vel(x, 0), vel(x, 1), pres(x), vel(x, 2)});
        }
        Field R;
        eng.residual(m, m.U, R);
        double worst = 0.0, control = 0.0;
        int nfaces = 0;
        for (int f = 0; f < static_cast<int>(m.faces.size()); ++f) {
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            if (face.kind != CellFaceKind::CoarseFine) continue;
            ++nfaces;
            const int d = face.axis;
            const bool fine_left = m.level[face.left] > m.level[face.right];
            const int F = fine_left ? face.left : face.right, C = fine_left ? face.right : face.left;
            const double hf = d == 0 ? m.dx(1) : (d == 1 ? m.dy(1) : m.dz(1));
            std::array<double, 3> xf = pos(F);
            xf[static_cast<size_t>(d)] += fine_left ? 0.5 * hf : -0.5 * hf;   // the face centre
            double tau[3], vf[3];
            const int nd = dim;
            double div = 0.0;
            for (int a = 0; a < nd; ++a) div += g[a][a];
            for (int a = 0; a < 3; ++a) {
                vf[a] = vel(xf, a);
                if (a >= nd) { tau[a] = 0.0; continue; }
                tau[a] = a == d ? mu * (4.0 / 3.0 * g[d][d] - 2.0 / 3.0 * (div - g[d][d])) : mu * (g[a][d] + g[d][a]);
            }
            const double q = -k * gp[d];   // T = p / rho with rho = 1
            const double want[4] = {tau[0], tau[1], vf[0] * tau[0] + vf[1] * tau[1] + vf[2] * tau[2] - q, tau[2]};
            const State& got = eng.viscous_face_flux(f);
            const double slot[4] = {got[1], got[2], got[3], got[4]};
            for (int q2 = 0; q2 < (dim == 3 ? 4 : 3); ++q2) worst = std::max(worst, std::abs(slot[q2] / face.length - want[q2]));
            // control: the normal difference of u_t with the coarse leaf itself
            const int t = (d + 1) % dim;
            const double hcf = 0.75 * (d == 0 ? m.dx(0) : (d == 1 ? m.dy(0) : m.dz(0)));
            const double raw = (vel(pos(fine_left ? C : F), t) - vel(pos(fine_left ? F : C), t)) / hcf;
            control = std::max(control, std::abs(mu * (raw + g[d][t]) - mu * (g[t][d] + g[d][t])));
        }
        std::printf("    %d-D: %d coarse-fine faces, worst viscous flux error %.3e (raw coarse leaf: %.3e)\n", dim, nfaces, worst, control);
        CHECK(nfaces == (dim == 2 ? 8 : 24));
        // not to roundoff: the leaves hold point values of a field whose kinetic energy has curvature, and the interpolated cell is the
        // average of the coarse leaf's quadratic in conserved variables (the mean over the fine cell, as a fine leaf would hold it), which
        // differs from the point value there by O(h^2) (the coarse slopes over the refined block read the mean of conservative fine values,
        // see the interpolated-values test); the control, the coarse leaf itself, is O(h): thirty times worse
        CHECK(worst < 1e-4);
        CHECK(control > 1e-4 && worst < 0.1 * control);
    }
}

TEST(celladvance_adapted_manufactured_solutions_regression_guards) {
    // Base 32x32 with the lower half refined once, against the uniform 32 (coarse) and 64 (fine, the reference). Acceptance,
    // fixed before the first run: the error to the fine solution is below 0.75 x the coarse one. With the injected jump closure
    // it was not met (1.1-1.3 x: the first-order coarse side of a jump puts an error of the size of the whole coarse-grid error
    // in a strip along each jump, see the closure study); with the default closure (interpolated fine side, second-order coarse
    // side) it is (about 0.7 x). The split below is a regression guard taken from measurement (default closure): away from the
    // jumps the adaptive error must be below 0.8 x the coarse one (measured 0.6), near them below 1.2 x (measured 0.85).
    struct Case {
        const char* name;
        double t_end;
    };
    for (const Case& cs : {Case{"Manufactured Solution", 0.05}, Case{"Manufactured Solution Unsteady Euler", 0.05}}) {
        Simulation s32, s64;
        s32.setup(params_for(cs.name, {{"nx", "32"}, {"ny", "32"}}), false);
        s64.setup(params_for(cs.name, {{"nx", "64"}, {"ny", "64"}}), false);
        CellMesh fine(1.0, 1.0, 64, 64, 0, true, true), coarse(1.0, 1.0, 32, 32, 0, true, true), amr(1.0, 1.0, 32, 32, 1, true, true);
        std::vector<char> r(static_cast<size_t>(amr.num_leaves()), 0);
        for (int c = 0; c < amr.num_leaves(); ++c) r[c] = amr.yc(c) < 0.5;
        amr.adapt(r);
        CHECK(amr.num_leaves() > 32 * 32 && amr.num_leaves() < 64 * 64);
        init_cell_case(fine, s64, cs.name);
        init_cell_case(coarse, s32, cs.name);
        init_cell_case(amr, s32, cs.name);
        run_cell_mesh(fine, s64, cs.t_end);
        run_cell_mesh(coarse, s32, cs.t_end);
        run_cell_mesh(amr, s32, cs.t_end);
        const double e_coarse = density_error(coarse, fine), e_amr = density_error(amr, fine);
        std::printf("    %s: L1 density difference to the 64x64 solution: uniform 32 %.4e, adaptive %.4e (%d leaves)\n", cs.name,
                    e_coarse, e_amr, amr.num_leaves());
        {   // where is the error? away from the two jump lines (y = 0 ~ 1 and y = 0.5) or within 0.12 of them
            std::vector<double> grid(64 * 64);
            for (int c = 0; c < fine.num_leaves(); ++c) grid[static_cast<size_t>(fine.cj[c]) * 64 + fine.ci[c]] = fine.U[c][0];
            double far_a = 0, near_a = 0, far_c = 0, near_c = 0, far_area = 0, near_area = 0;
            const auto err_of = [&](const CellMesh& m, double& far_e, double& near_e, bool count) {
                for (int c = 0; c < m.num_leaves(); ++c) {
                    const int rr = 64 / m.nx_at(m.level[c]);
                    double mean = 0.0;
                    for (int j = 0; j < rr; ++j)
                        for (int i = 0; i < rr; ++i) mean += grid[static_cast<size_t>(m.cj[c] * rr + j) * 64 + m.ci[c] * rr + i];
                    mean /= rr * rr;
                    const double y = m.yc(c), d = std::min(std::min(std::abs(y - 0.5), y), 1.0 - y);
                    const double e = std::abs(m.U[c][0] - mean) * m.area(c);
                    if (d > 0.12) { far_e += e; if (count) far_area += m.area(c); }
                    else { near_e += e; if (count) near_area += m.area(c); }
                }
            };
            err_of(amr, far_a, near_a, true);
            err_of(coarse, far_c, near_c, false);
            std::printf("    error split (sum |d rho| area): away from the jumps adaptive %.3e coarse %.3e | near the jumps adaptive %.3e coarse %.3e\n",
                        far_a, far_c, near_a, near_c);
            CHECK(far_a < 0.8 * far_c);
            CHECK(near_a < 1.2 * near_c);
        }
        CHECK(e_coarse > 1e-7);
        CHECK(e_amr < 0.75 * e_coarse);
    }
}

TEST(celladvance_jump_closure_study) {
    // How big is the error of the jump closure, and does it shrink with resolution?  Steady manufactured solution, base
    // n x n with the half y < 0.5 refined once, against the uniform n x n run and the uniform 2n x 2n reference at t = 0.05.
    // Mean absolute density difference to the reference per unit area in bins of the distance to the nearest jump line (in
    // coarse cell widths), on the fine and on the coarse side. Closures: 0 injection of the coarse value (the original),
    // 1 the coarse value interpolated to the virtual fine cell (option b), 2 = 1 plus a second-order coarse side (option c,
    // an experiment).
    const char* name = "Manufactured Solution";
    const char* const closure_name[4] = {"injection", "interpolated (b)", "interpolated + 2nd-order coarse side (b+c)", "injection + 2nd-order coarse side (c)"};
    double ratio_prev[4] = {0.0, 0.0, 0.0, 0.0};
    for (int n : {16, 32, 64}) {
        Simulation sn, s2;
        sn.setup(params_for(name, {{"nx", std::to_string(n).c_str()}, {"ny", std::to_string(n).c_str()}}), false);
        s2.setup(params_for(name, {{"nx", std::to_string(2 * n).c_str()}, {"ny", std::to_string(2 * n).c_str()}}), false);
        CellMesh ref(1.0, 1.0, 2 * n, 2 * n, 0, true, true), coarse(1.0, 1.0, n, n, 0, true, true);
        init_cell_case(ref, s2, name);
        init_cell_case(coarse, sn, name);
        run_cell_mesh(ref, s2, 0.05);
        run_cell_mesh(coarse, sn, 0.05);
        std::vector<double> grid(static_cast<size_t>(4 * n) * n);
        for (int c = 0; c < ref.num_leaves(); ++c) grid[static_cast<size_t>(ref.cj[c]) * 2 * n + ref.ci[c]] = ref.U[c][0];
        const double hc = 1.0 / n;
        // bins: [0,1), [1,2), [2,4), [4,inf) coarse widths; index = side * 4 + bin, side 0 = fine region (y < 0.5)
        const auto accumulate = [&](const CellMesh& m, double* e, double* a) {
            for (int c = 0; c < m.num_leaves(); ++c) {
                const int rr = 2 * n / m.nx_at(m.level[c]);
                double mean = 0.0;
                for (int j = 0; j < rr; ++j)
                    for (int i = 0; i < rr; ++i) mean += grid[static_cast<size_t>(m.cj[c] * rr + j) * 2 * n + m.ci[c] * rr + i];
                mean /= rr * rr;
                const double y = m.yc(c), d = std::min(std::min(std::abs(y - 0.5), y), 1.0 - y) / hc;
                const int bin = d < 1 ? 0 : (d < 2 ? 1 : (d < 4 ? 2 : 3)), idx = (y < 0.5 ? 0 : 4) + bin;
                e[idx] += std::abs(m.U[c][0] - mean) * m.area(c);
                if (a) a[idx] += m.area(c);
            }
        };
        double ec[8] = {}, ar[8] = {};
        accumulate(coarse, ec, nullptr);
        for (int closure = 0; closure < 4; ++closure) {
            CellMesh amr(1.0, 1.0, n, n, 1, true, true);
            std::vector<char> r(static_cast<size_t>(amr.num_leaves()), 0);
            for (int c = 0; c < amr.num_leaves(); ++c) r[c] = amr.yc(c) < 0.5;
            amr.adapt(r);
            init_cell_case(amr, sn, name);
            run_cell_mesh(amr, sn, 0.05, 100000, closure);
            double ea[8] = {};
            std::fill(ar, ar + 8, 0.0);
            accumulate(amr, ea, ar);
            std::printf("    n = %d, closure %s: error per unit area, adaptive (ratio to uniform n)\n", n, closure_name[closure]);
            for (int side = 0; side < 2; ++side) {
                std::printf("      %s side:", side == 0 ? "fine  " : "coarse");
                for (int b = 0; b < 4; ++b) {
                    const int i = side * 4 + b;
                    if (ar[i] > 0.0) std::printf("  bin%d %.2e (%.2f)", b, ea[i] / ar[i], ea[i] / ec[i]);
                }
                std::printf("\n");
            }
            double near_a = 0.0, near_c = 0.0;
            for (int i : {0, 1, 4, 5}) {
                near_a += ea[i];
                near_c += ec[i];
            }
            const double ratio = near_a / near_c;
            std::printf("      within 2 coarse widths of a jump: adaptive / uniform = %.2f\n", ratio);
            if (n > 16) CHECK(ratio < 4.0 * ratio_prev[closure] + 1.0);   // loose guard against a runaway
            ratio_prev[closure] = ratio;
        }
    }
}

TEST(cellflux_incremental_rebuild_equals_full_rebuild) {
    // After every adapt of a run of random refinements and joins, the faces and gather lists that CellMesh::adapt updates
    // (copied for the clean leaves) and the engine tables that CellFluxEngine::build updates must equal a full rebuild of the
    // same leaves bit for bit: walled and periodic axes, interpolated jumps on and off, an immersed body, steady sources.
    const EOS eos = EOS::ideal(1.4);
    unsigned seed = 2024u;
    const auto rnd = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<double>((seed >> 8) & 0xFFFFu) / 65536.0;
    };
    for (int cfg = 0; cfg < 4; ++cfg) {
        const bool periodic = cfg & 1, ip = (cfg & 2) == 0;
        const int nx = 24, ny = 16, maxl = 3;
        const double Lx = 3.0, Ly = 2.0;
        const Mesh base = generate_cartesian_mesh(Lx, Ly, nx, ny);
        BoundaryManager bm(base, eos);
        if (periodic)
            bm.set_boundary_types(BCType::Periodic, BCType::Periodic, BCType::Wall, BCType::Wall);
        else
            bm.set_boundary_types(BCType::Transmissive, BCType::Transmissive, BCType::Wall, BCType::Wall);
        RiemannSolver rs(eos, RiemannType::HLLC);
        MusclReconstruction mu(eos, Limiter::VanLeer);
        Params src;
        src.set("source_rho", "0.1*sin(x)*cos(y)");
        src.set("source_E", "x*y");
        CellPhysics ph;
        ph.source = &src;
        ph.source_mesh = &base;
        ph.ibm_factory = [](const Mesh& m) { return ImmersedBoundary(m, "Cylinder", 0.3, 1.2, 1.0, 1.0, 1.0); };
        const auto make_engine = [&]() {
            auto e = std::make_unique<CellFluxEngine>(eos, rs, &mu, bm);
            e->interpolate_jumps = ip;
            e->set_physics(ph);
            return e;
        };
        CellMesh m(Lx, Ly, nx, ny, maxl, periodic, false);
        auto eng = make_engine();
        eng->build(m);
        int incremental = 0, clean_total = 0, bad_mesh = 0, bad_eng = 0;
        for (int it = 0; it < 14; ++it) {
            // refine near a moving spot and at random, join at random
            const double sx = 0.4 + 0.15 * it, sy = 1.0 + 0.5 * std::sin(0.7 * it);
            std::vector<char> r(static_cast<size_t>(m.num_leaves()), 0), co(r.size(), 0);
            for (int c = 0; c < m.num_leaves(); ++c) {
                const double d = std::hypot(m.xc(c) - sx, m.yc(c) - sy);
                r[c] = (d < 0.35 && rnd() < 0.8) || rnd() < 0.01;
                co[c] = !r[c] && rnd() < 0.7;
            }
            if (!m.adapt(r, co)) continue;
            CHECK(static_cast<int>(m.prev_leaf.size()) == m.num_leaves());
            for (const char d : m.topo_dirty) clean_total += d ? 0 : 1;
            eng->build(m);
            ++incremental;
            CellMesh full(Lx, Ly, nx, ny, maxl, periodic, false);
            full.assign_leaves(m.level, m.ci, m.cj);
            bool same = full.faces.size() == m.faces.size() && full.side_ptr == m.side_ptr && full.side_face == m.side_face &&
                        full.face_level_begin == m.face_level_begin;
            for (size_t f = 0; same && f < m.faces.size(); ++f) {
                const CellFace &a = m.faces[f], &b = full.faces[f];
                same = a.left == b.left && a.right == b.right && a.level == b.level && a.tpos == b.tpos && a.axis == b.axis &&
                       a.kind == b.kind && a.side == b.side && std::memcmp(&a.length, &b.length, sizeof(double)) == 0;
            }
            bad_mesh += same ? 0 : 1;
            auto ref = make_engine();
            ref->build(m);   // a new engine: a full build
            bad_eng += eng->same_tables(*ref) ? 0 : 1;
        }
        CHECK(incremental >= 8);
        CHECK(clean_total > 0);
        CHECK(bad_mesh == 0);
        CHECK(bad_eng == 0);
        if (bad_mesh || bad_eng)
            std::printf("    periodic %d interpolate %d: %d of %d meshes, %d engines differ\n", periodic, ip, bad_mesh, incremental,
                        bad_eng);
    }
}

TEST(cellflux_far_cells_equal_a_full_build) {
    // WENO5-Z on the adaptive mesh: a face is wide when the six cells along its normal are fluid leaves of its level (replicated at
    // a physical side, wrapped on a periodic axis). The flags and the two outer cells are recomputed at every build: after random
    // adapts they equal those of a new engine and an independent lookup in the mesh, and a MUSCL engine has no such table.
    const EOS eos = EOS::ideal(1.4);
    unsigned seed = 77u;
    const auto rnd = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<double>((seed >> 8) & 0xFFFFu) / 65536.0;
    };
    RiemannSolver rs(eos, RiemannType::HLLC);
    MusclReconstruction w5(eos, Limiter::VanLeer, Reconstruction::Weno5), mu(eos, Limiter::VanLeer);
    // the definition, from the mesh alone
    const auto expected_wide = [&](const CellMesh& m, const CellFluxEngine& e, int f, bool periodic, int far[2]) {
        const CellFace& face = m.faces[static_cast<size_t>(f)];
        far[0] = far[1] = -1;
        if (face.kind != CellFaceKind::Interior) return false;
        const int l = face.level, n = face.axis == 0 ? m.nx_at(l) : m.ny_at(l);
        const int i0 = face.axis == 0 ? m.ci[face.left] : m.cj[face.left], t = face.axis == 0 ? m.cj[face.left] : m.ci[face.left];
        int cells[6];
        for (int k = 0; k < 6; ++k) {
            int i = i0 - 2 + k;
            if (face.axis == 0 && periodic) i = ((i % n) + n) % n;
            i = std::min(std::max(i, 0), n - 1);
            const int c = face.axis == 0 ? m.find(l, i, t) : m.find(l, t, i);
            if (c < 0 || (!e.solid().empty() && e.solid()[static_cast<size_t>(c)])) return false;
            cells[k] = c;
        }
        far[0] = cells[0];
        far[1] = cells[5];
        return true;
    };
    for (int cfg = 0; cfg < 4; ++cfg) {
        const bool periodic = cfg & 1, body = cfg & 2;
        const int nx = 24, ny = 16, maxl = 3;
        const double Lx = 3.0, Ly = 2.0;
        const Mesh base = generate_cartesian_mesh(Lx, Ly, nx, ny);
        BoundaryManager bm(base, eos);
        if (periodic)
            bm.set_boundary_types(BCType::Periodic, BCType::Periodic, BCType::Wall, BCType::Wall);
        else
            bm.set_boundary_types(BCType::Transmissive, BCType::Transmissive, BCType::Wall, BCType::Wall);
        CellPhysics ph;
        if (body) ph.ibm_factory = [](const Mesh& mm) { return ImmersedBoundary(mm, "Cylinder", 0.3, 1.2, 1.0, 1.0, 1.0); };
        const auto make_engine = [&](const MusclReconstruction& r) {
            auto e = std::make_unique<CellFluxEngine>(eos, rs, &r, bm);
            e->set_physics(ph);
            return e;
        };
        CellMesh m(Lx, Ly, nx, ny, maxl, periodic, false);
        auto eng = make_engine(w5);
        eng->build(m);
        int builds = 0, bad_tables = 0, bad_def = 0, wide_faces = 0, narrow_interior = 0, bad_muscl = 0;
        for (int it = 0; it < 12; ++it) {
            if (it > 0) {
                const double sx = 0.4 + 0.2 * it, sy = 1.0 + 0.5 * std::sin(0.7 * it);
                std::vector<char> r(static_cast<size_t>(m.num_leaves()), 0), co(r.size(), 0);
                for (int c = 0; c < m.num_leaves(); ++c) {
                    const double d = std::hypot(m.xc(c) - sx, m.yc(c) - sy);
                    r[c] = (d < 0.35 && rnd() < 0.8) || rnd() < 0.01;
                    co[c] = !r[c] && rnd() < 0.7;
                }
                if (!m.adapt(r, co)) continue;
                eng->build(m);   // incremental
            }
            ++builds;
            auto ref = make_engine(w5);
            ref->build(m);
            bad_tables += eng->same_tables(*ref) ? 0 : 1;
            auto plain = make_engine(mu);
            plain->build(m);
            for (int f = 0; f < static_cast<int>(m.faces.size()); ++f) {
                int far[2];
                const bool wide = expected_wide(m, *eng, f, periodic, far);
                const std::array<int, 2> got = eng->far_cells_of(f);
                if (wide != eng->wide_face(f) || got[0] != far[0] || got[1] != far[1]) ++bad_def;
                wide_faces += wide ? 1 : 0;
                narrow_interior += (!wide && m.faces[static_cast<size_t>(f)].kind == CellFaceKind::Interior) ? 1 : 0;
                if (plain->wide_face(f) || plain->far_cells_of(f)[0] != -1) ++bad_muscl;
            }
        }
        CHECK(builds >= 8);
        CHECK(bad_tables == 0);
        CHECK(bad_def == 0);
        CHECK(bad_muscl == 0);
        CHECK(wide_faces > 0);
        CHECK(narrow_interior > 0);
        if (bad_tables || bad_def)
            std::printf("    periodic %d body %d: %d tables, %d faces differ in %d builds\n", periodic, body, bad_tables, bad_def, builds);
    }
    // A refinement two cells from a face turns its wide flag off although both its leaves are clean (not copied: recomputed).
    {
        const int nx = 8, ny = 8;
        const Mesh base = generate_cartesian_mesh(1.0, 1.0, nx, ny);
        BoundaryManager bm(base, eos);
        bm.set_boundary_types(BCType::Wall, BCType::Wall, BCType::Wall, BCType::Wall);
        CellMesh m(1.0, 1.0, nx, ny, 2, false, false);
        CellFluxEngine eng(eos, rs, &w5, bm);
        eng.build(m);
        const auto face_between = [&](int ia, int j) {   // the x face between the level-0 cells (ia, j) and (ia + 1, j)
            const int a = m.find(0, ia, j), b = m.find(0, ia + 1, j);
            for (int f = 0; f < static_cast<int>(m.faces.size()); ++f)
                if (m.faces[static_cast<size_t>(f)].left == a && m.faces[static_cast<size_t>(f)].right == b) return f;
            return -1;
        };
        int all_wide = 0, interior = 0;
        for (int f = 0; f < static_cast<int>(m.faces.size()); ++f)
            if (m.faces[static_cast<size_t>(f)].kind == CellFaceKind::Interior) {
                ++interior;
                all_wide += eng.wide_face(f) ? 1 : 0;
            }
        CHECK(interior > 0 && all_wide == interior);   // a uniform level: every interior face, replication at the walls
        CHECK(eng.far_cells_of(face_between(0, 3))[0] == m.find(0, 0, 3));   // replicated twice at the wall
        std::vector<char> r(static_cast<size_t>(m.num_leaves()), 0), co(r.size(), 0);
        r[static_cast<size_t>(m.find(0, 5, 3))] = 1;
        CHECK(m.adapt(r, co));
        eng.build(m);   // incremental
        const int near = face_between(2, 3), further = face_between(1, 3);
        CHECK(near >= 0 && further >= 0);
        CHECK(!m.topo_dirty[static_cast<size_t>(m.find(0, 2, 3))] && !m.topo_dirty[static_cast<size_t>(m.find(0, 3, 3))]);
        CHECK(!eng.wide_face(near));      // its sixth cell (5, 3) is refined
        CHECK(eng.wide_face(further));    // cells 0 .. 4 of the row: still leaves of the level
        CHECK(!eng.wide_face(face_between(3, 3)));
    }
}

TEST(cellflux_interpolated_jump_values_are_exact_for_a_linear_field) {
    // A linear primitive field: the value interpolated to the virtual fine cell across a jump is the exact one there (all
    // limiters return the exact slope on linear data). Control: the injected coarse value is not.
    const EOS eos = EOS::ideal(1.4);
    const auto prim = [&](double x, double y) {
        return State{1.0 + 0.05 * x + 0.02 * y, 0.3 + 0.04 * x - 0.01 * y, -0.2 + 0.03 * y, 2.0 - 0.06 * x + 0.05 * y, 0.0};
    };
    for (const Limiter lim : {Limiter::Minmod, Limiter::VanLeer, Limiter::MC, Limiter::Koren, Limiter::Superbee}) {
        CellMesh m(8.0, 8.0, 8, 8, 2);
        std::vector<char> r(static_cast<size_t>(m.num_leaves()), 0);
        r[m.find(0, 3, 3)] = 1;   // one interior block refined: its coarse neighbours have same-level neighbours only
        m.adapt(r);
        BoundaryManager bm(generate_cartesian_mesh(8.0, 8.0, 8, 8), eos);
        bm.set_boundary_types(BCType::Transmissive, BCType::Transmissive, BCType::Transmissive, BCType::Transmissive);
        RiemannSolver rs(eos, RiemannType::HLLC);
        MusclReconstruction mu(eos, lim);
        CellFluxEngine eng(eos, rs, &mu, bm);
        eng.build(m);
        m.U.resize(m.num_leaves());
        for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = eos.prim_to_cons(prim(m.xc(c), m.yc(c)));
        Field R;
        eng.residual(m, m.U, R);
        CHECK(eng.interpolated().size() == 8);   // each of the 4 fine leaves faces a coarse leaf on two sides
        double worst = 0.0, injected = 0.0;
        for (size_t k = 0; k < eng.interpolated().size(); ++k) {
            const CellFluxEngine::InterpVirtual& iv = eng.interpolated()[k];
            const double h = m.dx(m.level[iv.fine]);
            const int s = static_cast<int>(iv.side);
            const double x = m.xc(iv.fine) + (s == 1 ? h : (s == 0 ? -h : 0.0)), y = m.yc(iv.fine) + (s == 3 ? h : (s == 2 ? -h : 0.0));
            const State want = prim(x, y), got = eng.interpolated_state(static_cast<int>(k));
            const State coarse_value = eos.cons_to_prim(m.U[iv.coarse]);
            for (int q = 0; q < 4; ++q) {
                worst = std::max(worst, std::abs(got[q] - want[q]));
                injected = std::max(injected, std::abs(coarse_value[q] - want[q]));
            }
        }
        std::printf("    interpolation vs injection error on a linear field: %.3e vs %.3e\n", worst, injected);
        // not exact to roundoff: the coarse leaf's neighbour over the refined block is the mean of CONSERVATIVE fine values,
        // which is not the primitive-linear value (difference of order 1e-5 here); the control is a thousand times worse
        CHECK(worst < 1e-4);
        CHECK(injected > 1e-2 && worst < 1e-2 * injected);
        // with the interpolation disabled there is no such cell
        CellFluxEngine off(eos, rs, &mu, bm);
        off.interpolate_jumps = false;
        off.build(m);
        CHECK(off.interpolated().empty());
    }
}

static const char* const kTiled[4] = {"first order", "muscl", "weno5", "fourth"};

TEST(a_block_with_dropped_cells_keeps_their_speed_out) {
    // A partial tile: cells nobody wants the residual of, one of them far faster than all others. The wanted cells and the speed are those of the
    // same block without the fast cell, first order, MUSCL, WENO5-Z and fourth-order fluxes, 2-D and 3-D, and with an eddy viscosity (its bound is taken at the faces).
    for (const int dim : {2, 3})
        for (const int scheme : {0, 1, 2, 3}) {
            const Reconstruction rec = scheme >= 2 ? Reconstruction::Weno5 : Reconstruction::Muscl;   // (0: first order, 3: fourth-order fluxes)
            CellSetup su(true, Limiter::VanLeer, rec);
            const MusclReconstruction* const mu = scheme == 0 ? nullptr : &su.mu;
            const int pad = rec == Reconstruction::Weno5 ? 3 : 2, n = 16 + 2 * pad;
            Mesh block;
            const auto sweep = [&](const Field& state, Field& R, const char* wanted = nullptr) {
                if (scheme == 3) return mu->fourth_block_residual(su.rs, state, block, R, wanted);
                return mu ? mu->block_residual(su.rs, state, block, R, wanted) : su.rs.block_residual(state, block, R, wanted);
            };
            block.nx = block.ny = n;
            block.nz = dim == 3 ? n : 1;
            block.dx = block.dy = 0.01;
            if (dim == 3) block.dz = 0.01;
            const int cells = block.num_cells();
            Field U(static_cast<size_t>(cells)), R0(U.size()), R1(U.size());
            std::vector<char> keep(U.size(), 0);
            const auto inside = [&](int c) { return c >= pad && c < n - pad; };
            for (int k = 0; k < block.nz; ++k)
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < n; ++i) {
                        U[static_cast<size_t>(block.cell(i, j, k))] = test_state(su.eos, 0.05 * i + 0.01 * k, 0.04 * j);
                        // dropped: the cells at i >= pad + 8, the fast one six cells further on
                        keep[static_cast<size_t>(block.cell(i, j, k))] = i < pad + 8 && inside(i) && inside(j) && (dim == 2 || inside(k));
                    }
            const NavierStokes ns(su.eos, 0.01, 0.72, dim == 3);
            const SweepBox box{{pad, pad, dim == 3 ? pad : 0}, {n - pad, n - pad, dim == 3 ? n - pad : 1}, keep.data()};
            const double s0 = sweep(U, R0, keep.data()), all0 = sweep(U, R0);
            const double v0 = dim == 3 ? ns.viscous_residual_box(U, block, box, R0) : 0.0;
            const int fast = block.cell(pad + 14, n / 2, dim == 3 ? n / 2 : 0);
            U[static_cast<size_t>(fast)][1] += 1e4 * U[static_cast<size_t>(fast)][0];
            U[static_cast<size_t>(fast)][3] += 1e9 * U[static_cast<size_t>(fast)][0];
            const double s1 = sweep(U, R1, keep.data());
            const double v1 = dim == 3 ? ns.viscous_residual_box(U, block, box, R1) : 0.0;
            Field scratch(U.size());
            CHECK(s1 == s0 && s0 > 0.0 && s0 <= all0 && v1 == v0);
            CHECK(sweep(U, scratch) > 100.0 * s1);   // (the fast cell counts when it is wanted)
            bool same = true;
            for (int c = 0; c < cells; ++c)
                if (keep[static_cast<size_t>(c)]) same = same && R0[static_cast<size_t>(c)] == R1[static_cast<size_t>(c)];
            CHECK(same);
        }
}

TEST(cellflux_tiles_along_sides_equal_the_face_list_bit_for_bit) {
    // One level with four sides: the tiles along them read ghost layers (with fourth-order fluxes, and with a
    // reconstruction and boundary_order = 1, they hold the leaves beside the side, which the
    // face list solves again). On 1 and 3 threads (tiles of 64 and 32 leaves a side).
    for (const int order : {1, 2})
        for (const int run : {0, 1, 2, 3, 4, 5, 6, 7}) {
            const int scheme = run % 4, v = run / 4;
            const bool viscous = v != 0;
            const Reconstruction rec = scheme >= 2 ? Reconstruction::Weno5 : Reconstruction::Muscl;   // (0: first order, 3: fourth-order fluxes)
            CellSetup su(false, Limiter::VanLeer, rec);
            BCParams bp = su.bm.params();
            bp.boundary_order = order;
            su.bm.set_params(bp);
            const bool ghosts = scheme == 0 || (scheme < 3 && order == 2);   // the tiles take every leaf
            const MusclReconstruction* const mu = scheme == 0 ? nullptr : &su.mu;
            NavierStokes ns(su.eos, 0.05, 0.72);
            CellMesh m(1.5, 1.0, 192, 128, 1);
            m.U.resize(static_cast<size_t>(m.num_leaves()));
            for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = test_state(su.eos, m.xc(c), m.yc(c));
            CellFluxEngine eng(su.eos, su.rs, mu, su.bm);
            eng.fourth_flux = scheme == 3;
            CellPhysics ph;
            if (viscous) ph.ns = &ns;
            eng.set_physics(ph);
            eng.build(m);
            Field R;
            const double S = eng.residual(m, m.U, R);
            for (const int threads : {1, 3}) {
#ifdef _OPENMP
                omp_set_num_threads(threads);
#endif
                eng.build(m);
                int tiled = 0;
                CHECK(tiled_levels_equal(eng, m, R, S, tiled));
                const int along = ghosts ? eng.side_tiles(m, 0) : eng.partial_tiles(m, 0);
                std::printf("    %s%s, %d threads: %d of %d leaves in tiles, %d tiles along the sides\n", kTiled[scheme], viscous ? ", viscous" : "", threads, tiled, m.num_leaves(), along);
                CHECK(along >= 6 && (tiled == m.num_leaves()) == ghosts);
            }
#ifdef _OPENMP
            omp_set_num_threads(omp_get_num_procs());
#endif
        }
}

TEST(cellflux_tiles_keep_off_a_nonreflecting_side_with_the_low_mach_correction) {
    // The faces of the leaves beside the side take the flux without the correction: no tile holds one of them, nor does a block of the mesh.
    for (const int scheme : {0, 1, 2, 3})
        for (const bool own_blocks : {false, true}) {
            if (own_blocks && scheme == 3) continue;
            CellSetup su(false, Limiter::VanLeer, scheme >= 2 ? Reconstruction::Weno5 : Reconstruction::Muscl);
            su.bm.set_type(Face::Right, BCType::NonReflecting);
            su.bm.set_type(Face::Top, BCType::NonReflecting);
            const RiemannSolver low(su.eos, RiemannType::LowMachHLLC);
            const MusclReconstruction* const mu = scheme == 0 ? nullptr : &su.mu;
            const auto fill = [&](CellMesh& m) {
                m.U.resize(static_cast<size_t>(m.num_leaves()));
                for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = test_state(su.eos, m.xc(c), m.yc(c));
            };
            CellMesh m(1.5, 1.0, 96, 64, 0);
            fill(m);
            CellFluxEngine eng(su.eos, low, mu, su.bm);
            eng.fourth_flux = scheme == 3;
            eng.build(m);
            Field R, plain;
            const double S = eng.residual(m, m.U, R);
            int tiled = 0;
            if (own_blocks) {
                BlockRule rule{scheme == 2 ? 3 : 2};
                rule.sides = CellFluxEngine::swept_sides(su.bm, mu);
                rule.apart = CellFluxEngine::plain_sides(su.bm, low);
                CHECK(rule.apart == ((1 << 1) | (1 << 3)));
                CellMesh b(1.5, 1.0, 96, 64, 0, false, false, 0.0, 0.0, rule);
                fill(b);
                CellFluxEngine e2(su.eos, low, mu, su.bm);
                e2.build(b);
                CHECK(tiled_levels_equal(e2, b, R, S, tiled));
            } else {
                CHECK(tiled_levels_equal(eng, m, R, S, tiled));
            }
            CHECK(tiled > 0 && tiled < m.num_leaves());
            // the same run with the plain flux differs, but not beside the side
            CellFluxEngine other(su.eos, su.rs, mu, su.bm);
            other.fourth_flux = scheme == 3;
            other.build(m);
            other.residual(m, m.U, plain);
            bool beside = true, inside = true;
            for (int c = 0; c < m.num_leaves(); ++c) {
                const bool same = R[c] == plain[c];
                if (m.ci[c] == 95 || m.cj[c] == 63) beside = beside && same;
                else inside = inside && same;
            }
            CHECK(beside);
            CHECK(!inside);
        }
}

TEST(cellflux_tiles_equal_the_face_list_bit_for_bit) {
    // The blocks of leaves the sweeps over a uniform mesh take against the face list: residual and speed of every level, for first order, MUSCL, WENO5-Z and fourth-order fluxes,
    // inviscid and viscous, periodic (tiles across the seam) and with sides, refined in the middle and at random, on 1, 3 and 7 threads.
    int n = 0;
    for (const int scheme : {0, 1, 2, 3})
        for (const bool viscous : {false, true})
            for (const bool periodic : {true, false}) {
                const Reconstruction rec = scheme >= 2 ? Reconstruction::Weno5 : Reconstruction::Muscl;   // (0: first order, 3: fourth-order fluxes)
                CellSetup su(periodic, Limiter::VanLeer, rec);
                const MusclReconstruction* const mu = scheme == 0 ? nullptr : &su.mu;
                NavierStokes ns(su.eos, 0.05, 0.72);
                CellMesh m(1.5, 1.0, 96, 72, 2, periodic, periodic);
                refine_middle(m, 0.3, 2);
                random_adapt(m, 5u, 1, 1, 0);
                CHECK(m.level_begin[1] > 0 && m.level_begin[2] > m.level_begin[1] && m.num_leaves() > m.level_begin[2]);
                m.U.resize(static_cast<size_t>(m.num_leaves()));
                for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = test_state(su.eos, m.xc(c), m.yc(c));
                CellFluxEngine eng(su.eos, su.rs, mu, su.bm);
                eng.fourth_flux = scheme == 3;
                CellPhysics ph;
                if (viscous) ph.ns = &ns;
                eng.set_physics(ph);
                eng.build(m);
                Field R;
                const double S = eng.residual(m, m.U, R);
                CHECK(std::isfinite(S) && S > 0.0);
                for (const int threads : {1, 3, 7}) {
#ifdef _OPENMP
                    omp_set_num_threads(threads);
#endif
                    eng.build(m);   // (the largest tile depends on the thread count)
                    int tiled = 0;
                    CHECK(tiled_levels_equal(eng, m, R, S, tiled));
                    std::printf("    %s%s%s, %d threads: %d of %d leaves in tiles\n", kTiled[scheme], viscous ? ", viscous" : "", periodic ? ", periodic" : "", threads, tiled, m.num_leaves());
                    CHECK(tiled > m.num_leaves() / 4);
                    ++n;
                }
#ifdef _OPENMP
                omp_set_num_threads(omp_get_num_procs());
#endif
                eng.use_tiles = false;
                int none = 0;
                CHECK(tiled_levels_equal(eng, m, R, S, none));
                CHECK(none == 0);
                // the residual of a pass with tiles is the one that pass was given
                eng.use_tiles = true;
                Field Rl;
                eng.compute_level_fluxes(m, m.U, 2, &Rl);
                Field other(Rl.size());
                bool refused = false;
                try {
                    eng.gather_level(m, 2, false, other);
                } catch (const std::logic_error&) {
                    refused = true;
                }
                CHECK(refused);
            }
    CHECK(n == 48);
}

TEST(cellflux_blocks_without_inner_faces_equal_the_face_list_bit_for_bit) {
    // A mesh with regular blocks has no face between two of their leaves (CellMesh::BlockRule): its residual and speed, with the engine's tables
    // updated through a run of adapts, against those of a mesh with all faces and the face list alone; the tables equal a full build's.
    int n = 0;
    for (const int scheme : {0, 1, 2})
        for (const bool viscous : {false, true})
            for (const bool periodic : {true, false}) {
                const Reconstruction rec = scheme == 2 ? Reconstruction::Weno5 : Reconstruction::Muscl;   // (0: first order)
                CellSetup su(periodic, Limiter::VanLeer, rec);
                BCParams bp = su.bm.params();
                bp.boundary_order = scheme == 1 && viscous ? 1 : 2;
                su.bm.set_params(bp);
                const MusclReconstruction* const mu = scheme == 0 ? nullptr : &su.mu;
                NavierStokes ns(su.eos, 0.05, 0.72);
                CellPhysics ph;
                if (viscous) ph.ns = &ns;
                const BlockRule rule{rec == Reconstruction::Weno5 ? 3 : 2, viscous, {}, CellFluxEngine::swept_sides(su.bm, mu)};
                CellMesh all(1.5, 1.0, 96, 72, 2, periodic, periodic), m(1.5, 1.0, 96, 72, 2, periodic, periodic, 0.0, 0.0, rule);
                CellFluxEngine ref(su.eos, su.rs, mu, su.bm), eng(su.eos, su.rs, mu, su.bm);
                ref.set_physics(ph);
                eng.set_physics(ph);
                std::mt19937 rng(11u);
                for (int it = 0; it < 6; ++it) {
                    ref.build(all);
                    eng.build(m);
                    CHECK(m.level == all.level && m.ci == all.ci && m.cj == all.cj && m.faces.size() < all.faces.size());
                    m.U.resize(static_cast<size_t>(m.num_leaves()));
                    for (int c = 0; c < m.num_leaves(); ++c) m.U[c] = test_state(su.eos, m.xc(c), m.yc(c));
                    all.U = m.U;
                    Field R, Rb;
                    const double S = ref.residual(all, all.U, R);
                    for (const int threads : {1, 3, 7}) {   // (the tiles a block is cut into depend on the number of threads)
#ifdef _OPENMP
                        omp_set_num_threads(threads);
#endif
                        CellFluxEngine cut(eng);
                        cut.build(m);
                        const double Sb = cut.residual(m, m.U, Rb);
                        CHECK(S == Sb && S > 0.0 && bits_equal(R, Rb));
                    }
#ifdef _OPENMP
                    omp_set_num_threads(omp_get_num_procs());
#endif
                    CHECK(eng.residual(m, m.U, Rb) == S && bits_equal(R, Rb));   // the tables updated through the adapts
                    CellFluxEngine anew(su.eos, su.rs, mu, su.bm);
                    anew.set_physics(ph);
                    CellMesh again(1.5, 1.0, 96, 72, 2, periodic, periodic, 0.0, 0.0, rule);
                    again.assign_leaves(m.level, m.ci, m.cj);
                    anew.build(again);
                    CHECK(again.same_arrays(m) && anew.same_tables(eng));
                    ++n;
                    std::vector<char> r(static_cast<size_t>(m.num_leaves())), c(r.size());
                    for (int k = 0; k < m.num_leaves(); ++k) {
                        const double d = std::max(std::abs(m.xc(k) / 1.5 - 0.4 - 0.05 * it), std::abs(m.yc(k) - 0.5));
                        r[static_cast<size_t>(k)] = d < (m.level[k] ? 0.13 : 0.26) || rng() % 2000 == 0;
                        c[static_cast<size_t>(k)] = !r[static_cast<size_t>(k)] && rng() % 100 < 97;
                    }
                    CHECK(m.adapt(r, c) == all.adapt(r, c));
                }
                // without the sweeps there is no flux inside the blocks: an error, not a wrong residual
                eng.build(m);
                eng.use_tiles = false;
                Field R;
                bool refused = false;
                m.U.assign(static_cast<size_t>(m.num_leaves()), test_state(su.eos, 0.3, 0.3));
                try {
                    eng.residual(m, m.U, R);
                } catch (const std::logic_error&) {
                    refused = true;
                }
                CHECK(refused);
            }
    std::printf("    %d meshes\n", n);
}
