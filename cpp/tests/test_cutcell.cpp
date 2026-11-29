// Cut-cell geometry: fluid fractions, apertures, closure of each cut cell, merge groups
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_common.hpp"

#include "fv/CutCell.hpp"

namespace {

double polygon_area(const Polygon2D& p) {
    double a = 0.0;
    const size_t n = p.pts.size();
    for (size_t k = 0; k < n; ++k) a += p.pts[k][0] * p.pts[(k + 1) % n][1] - p.pts[(k + 1) % n][0] * p.pts[k][1];
    return 0.5 * std::abs(a);
}

// Length of the vertical segment x = x0, y in [y0, y0 + L] outside the exact circle
double outside_circle_vertical(double x0, double y0, double L, double cx, double cy, double r) {
    const double dx = x0 - cx;
    if (std::abs(dx) >= r) return L;
    const double h = std::sqrt(r * r - dx * dx), lo = std::max(y0, cy - h), hi = std::min(y0 + L, cy + h);
    return L - std::max(0.0, hi - lo);
}

}  // namespace

TEST(cutcell_fluid_centroids_and_second_moments_match_a_sampling) {
    // The fluid part of each cut cell sampled on a 400 x 400 grid of points (the polygon's own inside test): its centroid and its second
    // moments about the centroid against the clipped polygon's (an independent check of the moments the quadratic fit uses)
    const Mesh m = generate_cartesian_mesh(2.0, 2.0, 40, 40);
    const Polygon2D body = circle_polygon(1.03, 0.97, 0.37);
    const CutGeometry g = build_cut_geometry(m, body);
    const int ns = 400;
    const double h2 = m.dx * m.dx / 12.0;
    double worst_c = 0.0, worst_m = 0.0;
    int checked = 0;
    for (size_t k = 0; k < g.cut.size(); ++k) {
        const int c = g.cut[k];
        if (g.alpha[c] < 0.05) continue;   // a sliver: too few samples
        const double x0 = m.x0 + (c % m.nx) * m.dx, y0 = m.y0 + (c / m.nx) * m.dy;
        double n = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, syy = 0.0;
        for (int b = 0; b < ns; ++b)
            for (int a = 0; a < ns; ++a) {
                const double x = x0 + (a + 0.5) * m.dx / ns, y = y0 + (b + 0.5) * m.dy / ns;
                if (body.contains(x, y)) continue;
                const double lx = x - x0, ly = y - y0;
                n += 1.0;
                sx += lx;
                sy += ly;
                sxx += lx * lx;
                sxy += lx * ly;
                syy += ly * ly;
            }
        const double cx = sx / n, cy = sy / n;
        worst_c = std::max(worst_c, std::hypot(x0 + cx - g.centroid[k][0], y0 + cy - g.centroid[k][1]) / m.dx);
        const double mm[3] = {sxx / n - cx * cx, sxy / n - cx * cy, syy / n - cy * cy};
        for (int q = 0; q < 3; ++q) worst_m = std::max(worst_m, std::abs(mm[q] - g.moment[k][q]) / h2);
        ++checked;
    }
    std::printf("    %d cut cells: centroid off by %.2e h, moments by %.2e of h^2 / 12 at most\n", checked, worst_c, worst_m);
    CHECK(checked > 40);
    CHECK(worst_c < 1e-2);
    CHECK(worst_m < 1e-2);
    // a cell cut by a grid line through its middle: the half cell's exact moments
    const Mesh m1 = generate_cartesian_mesh(1.0, 1.0, 4, 4);
    Polygon2D lower;
    lower.pts = {{0.05, 0.05}, {0.95, 0.05}, {0.95, 0.375}, {0.05, 0.375}};   // the top edge halves the cells of the second row
    const CutGeometry g1 = build_cut_geometry(m1, lower);
    const int k1 = g1.cut_index(m1.cell(1, 1));
    CHECK(k1 >= 0);
    if (k1 >= 0) {
        CHECK_NEAR(g1.moment[k1][0], 0.25 * 0.25 / 12.0, 1e-15);
        CHECK_NEAR(g1.moment[k1][1], 0.0, 1e-15);
        CHECK_NEAR(g1.moment[k1][2], 0.125 * 0.125 / 12.0, 1e-15);
    }
}

TEST(cutcell_circle_areas_apertures_and_closure) {
    // An off-centre circle on a mesh: the fluid areas sum to the domain minus the polygon's area (to roundoff), the apertures of the
    // x-faces match the exact circle up to the polygon's own error, and every cut cell closes (faces + wall = 0) to roundoff.
    const Mesh m = generate_cartesian_mesh(2.0, 2.0, 64, 64);
    const double cx = 1.03, cy = 0.97, r = 0.37;
    const Polygon2D body = circle_polygon(cx, cy, r);
    const CutGeometry g = build_cut_geometry(m, body);
    double fluid = 0.0;
    for (int c = 0; c < m.num_cells(); ++c) fluid += g.alpha[c] * m.cell_area();
    const double want = 4.0 - polygon_area(body) - g.removed_area;   // the slivers made solid take their fluid with them
    std::printf("    %zu cut cells, %zu slivers made solid (%.2e of a cell); fluid area %.15f vs %.15f\n", g.cut.size(), g.removed.size(),
                g.removed_area / m.cell_area(), fluid, want);
    CHECK(std::abs(fluid - want) < 1e-12);
    CHECK(g.cut.size() > 60);
    // first moment of the fluid: full cells at their centres, cut cells at their fluid centroids = the domain's minus the polygon's (whose
    // centroid is the circle's centre)
    double mx = 0.0, my = 0.0;
    for (int c = 0; c < m.num_cells(); ++c) {
        if (g.alpha[c] == 0.0) continue;
        const int k = g.cut_index(c);
        const double x = k >= 0 ? g.centroid[k][0] : m.xc(c % m.nx), y = k >= 0 ? g.centroid[k][1] : m.yc(c / m.nx);
        mx += g.alpha[c] * m.cell_area() * x;
        my += g.alpha[c] * m.cell_area() * y;
    }
    const double pa = polygon_area(body);
    const double wx_ = 4.0 - pa * cx - g.removed_moment[0], wy_ = 4.0 - pa * cy - g.removed_moment[1];
    std::printf("    first moment of the fluid: %.3e, %.3e off\n", mx - wx_, my - wy_);
    CHECK(std::abs(mx - wx_) < 1e-12);
    CHECK(std::abs(my - wy_) < 1e-12);
    for (size_t k = 0; k < g.cut.size(); ++k) {   // a centroid lies in its cell
        const int c = g.cut[k];
        CHECK(std::abs(g.centroid[k][0] - m.xc(c % m.nx)) <= 0.5 * m.dx + 1e-12);
        CHECK(std::abs(g.centroid[k][1] - m.yc(c / m.nx)) <= 0.5 * m.dy + 1e-12);
    }
    double worst_ap = 0.0;
    const auto removed = [&](int c) { return std::find(g.removed.begin(), g.removed.end(), c) != g.removed.end(); };
    for (int j = 0; j < m.ny; ++j)
        for (int i = 0; i <= m.nx; ++i) {
            if ((i > 0 && removed(m.cell(i - 1, j))) || (i < m.nx && removed(m.cell(i, j)))) continue;   // closed with its sliver
            const double exact = outside_circle_vertical(m.x0 + i * m.dx, m.y0 + j * m.dy, m.dy, cx, cy, r);
            worst_ap = std::max(worst_ap, std::abs(g.beta[m.xface(i, j)] * m.dy - exact));
        }
    const double poly_err = r * (1.0 - std::cos(std::acos(-1.0) / kCutCircleSides));   // the polygon's distance from the circle
    std::printf("    worst x-face wetted length vs the exact circle: %.3e (polygon error %.3e)\n", worst_ap, poly_err);
    CHECK(worst_ap < 40.0 * poly_err);   // a chord nearly tangent to the circle amplifies the radial error
    double worst = 0.0, worst_e = 0.0;
    for (const double d : cut_closure_defects(m, g)) worst = std::max(worst, d);
    for (const double d : cut_closure_defects(m, g, true)) worst_e = std::max(worst_e, d);
    std::printf("    closure defect: wall vector %.3e, clipped edges %.3e\n", worst, worst_e);
    CHECK(worst < 1e-16);
    CHECK(worst_e * 2.0 * (m.dx + m.dy) < 1e-14 * m.Lx);   // the edges agree up to the rounding of the coordinates
    for (size_t k = 0; k < g.cut.size(); ++k) {
        const double a = g.alpha[g.cut[k]];
        CHECK(a > 0.0 && a < 1.0);
        CHECK(g.wall_len[k] > 0.0);
    }
}

TEST(cutcell_merge_groups_reach_a_cell_that_is_not_small) {
    // Circles at several offsets and an airfoil at incidence (a sharp trailing edge): every small cut cell has a root that is not
    // small and has fluid, the roots are wetted neighbours or reachable through small cells, and the cells that are not small are
    // their own root.
    struct Body {
        const char* name;
        Polygon2D poly;
        Mesh m;
    };
    std::vector<Body> bodies;
    for (const double off : {0.0, 0.013, 0.031})
        bodies.push_back({"circle", circle_polygon(1.0 + off, 1.0 - 0.7 * off, 0.29), generate_cartesian_mesh(2.0, 2.0, 50, 50)});
    for (const int n : {120, 240, 480})
        bodies.push_back({"NACA 0012", place_airfoil(naca4("0012"), 1.0, 4.0, 0.75, 0.5), generate_cartesian_mesh(2.0, 1.0, n, n / 2)});
    {   // a wedge whose nose lies on a grid node (100 cells per unit): edges through cell corners leave cells with no fluid area
        Polygon2D wedge;
        const double t = std::tan(10.0 * std::acos(-1.0) / 180.0);
        wedge.pts = {{0.75, 1.0}, {1.75, 1.0 - t}, {1.75, 1.0 + t}};
        bodies.push_back({"wedge, nose on a node", wedge, generate_cartesian_mesh(4.0, 2.0, 400, 200)});
    }
    for (const Body& b : bodies) {
        const CutGeometry g = build_cut_geometry(b.m, b.poly);
        int small = 0, far = 0;
        for (const int c : g.cut) {
            const double a = g.alpha[c];
            CHECK(a > kCutMinFraction);   // a cut cell always has fluid area
            if (a >= kCutMergeFraction) {
                CHECK(g.root[c] == c);
                continue;
            }
            ++small;
            const int r = g.root[c];
            CHECK(r != c);
            CHECK(g.alpha[r] >= kCutMergeFraction);
            const int ic = c % b.m.nx, jc = c / b.m.nx, ir = r % b.m.nx, jr = r / b.m.nx;
            if (std::abs(ic - ir) + std::abs(jc - jr) > 1) ++far;
        }
        double worst = 0.0, worst_e = 0.0;
        for (const double d : cut_closure_defects(b.m, g)) worst = std::max(worst, d);
        for (const double d : cut_closure_defects(b.m, g, true)) worst_e = std::max(worst_e, d);
        std::printf("    %s on %dx%d: %zu cut cells, %d small (%d merged beyond a neighbour), closure %.1e (edges %.1e)\n", b.name,
                    b.m.nx, b.m.ny, g.cut.size(), small, far, worst, worst_e);
        CHECK(small > 0);
        CHECK(worst < 1e-16);
        CHECK(worst_e * 2.0 * (b.m.dx + b.m.dy) < 1e-14 * b.m.Lx);   // the edges agree up to the rounding of the coordinates
    }
}

TEST(cutcell_wall_keeps_a_gas_at_rest) {
    // ibm_wall = cut: a uniform gas at rest round a cylinder and round an airfoil has a zero residual in every cell the wall crosses and
    // in their neighbours (the faces and the wall of a cut cell close; the wall pressure of the reflective problem at rest is the cell's)
    // (with use_viscous the no-slip wall too: the fit of a gas at rest has zero velocity gradients, so no stress)
    for (const char* visc : {"false", "true"})
    for (const char* shape : {"Cylinder", "NACA 0012"}) {
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"use_viscous", visc}, {"ibm_wall", "cut"}, {"ibm_shape", shape}, {"ibm_chord", "0.6"},
                                                       {"ibm_aoa", "7"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"},
                                                       {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}}),
                false);
        Field U(static_cast<size_t>(s.mesh.num_cells()), s.fluid.prim_to_cons({1.0, 0.0, 0.0, 100.0, 0.0})), R;
        s.residual(U, R);
        const Mesh& m = s.mesh;
        double worst = 0.0;
        int near = 0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const double xc = m.xc(c % m.nx), yc = m.yc(c / m.nx);
            if (std::abs(xc - 1.0) > 0.45 || std::abs(yc - 1.0) > 0.3) continue;   // round the body (the inlet side is not at rest)
            ++near;
            for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(R[c][q]));
        }
        std::printf("    %s%s: %d cells round the body, worst residual at rest %.3e\n", shape, visc[0] == 't' ? " (no-slip)" : "", near, worst);
        CHECK(near > 100);
        CHECK(worst < 1e-10);   // p = 100: one rounding of the momentum flux is ~1e-14 / cell area
    }
}

TEST(cutcell_viscous_wall_is_exact_for_a_shear_along_a_straight_wall) {
    // ibm_wall = cut, use_viscous: a square turned by 27 degrees (no sliver cell along the middle of its lower edge on this mesh), whose
    // lower edge is a straight wall across the mesh lines; the profile
    // u = (gamma d + kappa d^2) t (d the distance from the edge into the fluid, t its direction), with the exact cell averages. The no-slip
    // quadratic fit reproduces it, the face stresses are exact at the wetted midpoints and the wall stress at the wall midpoint, so the
    // viscous momentum residual of each cut cell along the middle of the edge is mu laplacian(u) = 2 mu kappa t; for the linear shear
    // (kappa = 0) the energy residual is the dissipation mu gamma^2 (the wall does no work). The viscous part is the difference of two
    // residuals that differ only in the viscosity.
    const fs::path file = tmp_dir() / "cut_square.dat";
    std::ofstream(file) << "square\n0 0\n1 0\n1 1\n0 1\n";
    const std::string fpath = file.string();
    for (const double kap : {0.0, 200.0}) {
    const double gam = 10.0, dmu = 1e-3;
    Field R[2];
    std::vector<int> picked;
    double h = 0.0, tx = 0.0, ty = 0.0;
    int linear = 0;
    std::vector<double> alpha;
    for (int run = 0; run < 2; ++run) {
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"ibm_shape", "Airfoil"}, {"ibm_file", fpath.c_str()},
                                                       {"ibm_chord", "0.8"}, {"ibm_aoa", "27"}, {"ibm_cx", "2"}, {"ibm_cy", "0.8"},
                                                       {"nx", "320"}, {"ny", "160"}, {"use_mpi", "false"}, {"mu", run ? "1e-3" : "2e-3"},
                                                       {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}}),
                false);
        const Mesh& m = s.mesh;
        const CutGeometry& g = *s.cut_;
        const auto& P = s.ibm->boundary_polygon().pts;
        const double ax = P[0][0], ay = P[0][1], ex = P[1][0] - ax, ey = P[1][1] - ay, len = std::hypot(ex, ey);
        tx = ex / len;
        ty = ey / len;
        double nxi = -ty, nyi = tx, mx = 0.0, my = 0.0;   // the normal into the fluid: away from the square's centre
        for (const auto& q : P) {
            mx += q[0] / P.size();
            my += q[1] / P.size();
        }
        if ((mx - ax) * nxi + (my - ay) * nyi > 0.0) {
            nxi = -nxi;
            nyi = -nyi;
        }
        Field U(static_cast<size_t>(m.num_cells()));
        for (int c = 0; c < m.num_cells(); ++c) {
            const int k = g.cut_index(c);
            const double x = k >= 0 ? g.centroid[k][0] : m.xc(c % m.nx), y = k >= 0 ? g.centroid[k][1] : m.yc(c / m.nx);
            const double d = (x - ax) * nxi + (y - ay) * nyi;
            // the cell average: the value at the centroid plus kappa n.M.n (M the second moments of the cell's fluid part)
            const double Mxx = k >= 0 ? g.moment[k][0] : m.dx * m.dx / 12.0, Mxy = k >= 0 ? g.moment[k][1] : 0.0,
                         Myy = k >= 0 ? g.moment[k][2] : m.dy * m.dy / 12.0;
            const double f = gam * d + kap * (d * d + nxi * nxi * Mxx + 2.0 * nxi * nyi * Mxy + nyi * nyi * Myy);
            U[c] = s.fluid.prim_to_cons({1.0, f * tx, f * ty, 100.0, 0.0});
        }
        s.residual(U, R[run]);
        if (run) continue;
        linear = s.cut_linear_;
        h = std::min(m.dx, m.dy);
        alpha = g.alpha;
        std::vector<int> members(static_cast<size_t>(m.num_cells()), 0);
        for (const int c : g.cut) ++members[g.root[c]];
        for (size_t k = 0; k < g.cut.size(); ++k) {
            const int c = g.cut[k];
            const double wx = g.wall_mid[k][0] - ax, wy = g.wall_mid[k][1] - ay, along = (wx * tx + wy * ty) / len;
            // on the edge, far from the corners, and in no merge group (a group's residual is shared with its other cells); not within two
            // cells of a sliver made solid (its wall sits on a grid face, off the line by up to kCutMinFraction of a cell)
            bool near_removed = false;
            for (const int r : g.removed)
                if (std::abs(r % m.nx - c % m.nx) <= 2 && std::abs(r / m.nx - c / m.nx) <= 2) near_removed = true;
            if (std::abs(wx * nxi + wy * nyi) < 0.5 * h && along > 0.25 && along < 0.75 && g.root[c] == c && members[c] == 1 &&
                !near_removed)
                picked.push_back(c);
        }
    }
    // momentum: 2 mu kappa t (to the rounding of the face stresses, mu gamma / (alpha h) per cell); energy (kappa = 0): the dissipation
    double worst = 0.0, worst_e = 0.0;
    for (const int c : picked) {
        const double want[5] = {0.0, 2.0 * dmu * kap * tx, 2.0 * dmu * kap * ty, 0.0, 0.0};
        for (const int q : {0, 1, 2, 4}) worst = std::max(worst, std::abs(R[0][c][q] - R[1][c][q] - want[q]) * alpha[c]);
        if (kap == 0.0) worst_e = std::max(worst_e, std::abs((R[0][c][3] - R[1][c][3]) / (dmu * gam * gam) - 1.0));
    }
    worst /= dmu * gam / h;
    std::printf("    kappa %g: %zu cut cells along the edge (%d band cells with a linear fit): worst momentum error %.2e of mu gamma / (alpha h)%s",
                kap, picked.size(), linear, worst, kap == 0.0 ? "" : "\n");
    if (kap == 0.0) std::printf(", energy residual vs the dissipation %.2e\n", worst_e);
    CHECK(picked.size() > 10);
    CHECK(worst < 1e-9);
    CHECK(worst_e < 1e-10);
    }
}

TEST(cutcell_state_redistribution_conserves_and_keeps_uniform_and_linear_states) {
    // ibm_wall = cut: the weighted redistribution of the small cut cells' states keeps sum(alpha U) to roundoff for any state, leaves a
    // uniform state unchanged and reproduces a linear one (the averages at the centroids) in every cell it touches
    Simulation s;
    s.setup(params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"},
                                                   {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}}),
            false);
    const Mesh& m = s.mesh;
    const CutGeometry& g = *s.cut_;
    CHECK(!s.cut_srd_.empty());
    const auto inventory = [&](const Field& U) {
        State t{};
        for (int c = 0; c < m.num_cells(); ++c)
            for (int q = 0; q < kNVar; ++q) t[q] += g.alpha[c] * U[c][q];
        return t;
    };
    // an arbitrary state: a smooth one plus a cell-to-cell jitter (the small cells' raw updates are far from smooth)
    Field U(static_cast<size_t>(m.num_cells()));
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> jit(0.8, 1.2);
    for (int c = 0; c < m.num_cells(); ++c) {
        U[c] = test_state(s.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
        for (int q = 0; q < 4; ++q) U[c][q] *= jit(rng);
    }
    const State before = inventory(U);
    s.cut_redistribute(U);
    const State after = inventory(U);
    double worst = 0.0;
    for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(after[q] - before[q]) / (std::abs(before[q]) + 1.0));
    // a uniform state
    Field V(static_cast<size_t>(m.num_cells()), s.fluid.prim_to_cons({1.3, 0.4, -0.2, 90.0, 0.0}));
    const Field V0 = V;
    s.cut_redistribute(V);
    double worst_u = 0.0;
    for (int c = 0; c < m.num_cells(); ++c)
        for (int q = 0; q < kNVar; ++q) worst_u = std::max(worst_u, std::abs(V[c][q] - V0[c][q]) / (std::abs(V0[c][q]) + 1.0));
    // a linear state, the averages at the positions (centroids)
    Field L(static_cast<size_t>(m.num_cells()));
    for (int c = 0; c < m.num_cells(); ++c) {
        const int k = g.cut_index(c);
        const double x = k >= 0 ? g.centroid[k][0] : m.xc(c % m.nx), y = k >= 0 ? g.centroid[k][1] : m.yc(c / m.nx);
        for (int q = 0; q < kNVar; ++q) L[c][q] = 1.0 + 0.3 * x - 0.2 * y + q;
    }
    const Field L0 = L;
    s.cut_redistribute(L);
    int exact = 0, members = 0;
    for (const int c : s.cut_srd_touched_) {
        ++members;
        double d = 0.0;
        for (int q = 0; q < kNVar; ++q) d = std::max(d, std::abs(L[c][q] - L0[c][q]));
        if (d < 1e-13) ++exact;
    }
    std::printf("    %zu small cells: inventory change %.2e, uniform state change %.2e, linear state exact at %d of %d members\n",
                s.cut_srd_.size(), worst, worst_u, exact, members);
    CHECK(worst < 1e-14);
    CHECK(worst_u < 1e-15);
    CHECK(exact == members);
    // the slivers linked to their masters (this mesh has them at the poles, where the wall runs along grid lines): after a stage's
    // redistribution each sliver holds its master's state, and the inventory is kept (the master counts with its slivers' volume)
    int linked = 0;
    for (const int r : s.cut_link_) linked += r >= 0 ? 1 : 0;
    Field W = U;
    s.cut_link_states(W);
    const State w0 = inventory(W);
    s.scheme->post_stage(W);
    const State w1 = inventory(W);
    double worst_l = 0.0, worst_s = 0.0;
    for (int q = 0; q < kNVar; ++q) worst_l = std::max(worst_l, std::abs(w1[q] - w0[q]) / (std::abs(w0[q]) + 1.0));
    for (int c = 0; c < m.num_cells(); ++c)
        if (s.cut_link_[c] >= 0)
            for (int q = 0; q < kNVar; ++q) worst_s = std::max(worst_s, std::abs(W[c][q] - W[s.cut_link_[c]][q]));
    std::printf("    %d linked slivers: inventory change after a stage's redistribution %.2e, sliver vs master %.1e\n", linked, worst_l, worst_s);
    CHECK(linked > 0);
    CHECK(worst_l < 1e-14);
    CHECK(worst_s == 0.0);
}

TEST(cutcell_viscous_wall_conserves_mass_and_energy) {
    // ibm_wall = cut, use_viscous, in a closed no-slip box: whatever the state, the residuals of mass and energy weighted by the fluid
    // volumes sum to zero (each face flux enters two cells with opposite signs; the static adiabatic wall carries neither), also where
    // a band cell meets an ordinary one (the sweep's flux, copied)
    for (const char* recon : {"muscl", "none"}) {
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"bc_xmin", "no_slip"}, {"bc_xmax", "no_slip"}, {"bc_ymin", "no_slip"},
                                                       {"bc_ymax", "no_slip"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"}, {"mu", "2e-2"},
                                                       {"reconstruction", recon}, {"time_scheme", "SSP Runge-Kutta 2"}}),
                false);
        const Mesh& m = s.mesh;
        Field U(static_cast<size_t>(m.num_cells())), R;
        for (int c = 0; c < m.num_cells(); ++c) U[c] = test_state(s.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
        s.residual(U, R);
        double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const double a = s.cut_->alpha[c];
            sm += a * R[c][0];
            se += a * R[c][3];
            am += a * std::abs(R[c][0]);
            ae += a * std::abs(R[c][3]);
        }
        std::printf("    %s: sum of mass residuals %.2e of their magnitudes, energy %.2e\n", recon, std::abs(sm) / am, std::abs(se) / ae);
        CHECK(std::abs(sm) < 1e-13 * am);
        CHECK(std::abs(se) < 1e-13 * ae);
    }
}

TEST(cutcell3d_extruded_geometry_closes_and_repeats_the_layer) {
    // the 3-D geometry of a body extruded along z: every layer repeats the 2-D cut cells (fluid fraction, apertures, centroid), the z faces
    // of a cut cell are wetted like its fluid fraction, and each cut cell closes (sum of beta A n + wall vector = 0) to roundoff
    const Mesh m = generate_cartesian_mesh_3d(4.0, 2.0, 0.6, 200, 100, 3);
    const Mesh layer = generate_cartesian_mesh(4.0, 2.0, 200, 100);
    const CutGeometry g2 = build_cut_geometry(layer, circle_polygon(1.0, 1.0, 0.1));
    const CutGeometry3 g = extrude_cut_geometry(m, g2);
    CHECK(g.cut.size() == 3 * g2.cut.size());
    double worst = 0.0;
    for (const double d : cut_closure_defects3(m, g)) worst = std::max(worst, d / (m.dx * m.dz));
    bool repeats = true;
    for (size_t k = 0; k < g.cut.size(); ++k) {
        const size_t q = k % g2.cut.size();
        const int c2 = g2.cut[q];
        repeats = repeats && g.cut[k] % (200 * 100) == c2 && g.alpha[k] == g2.alpha[static_cast<size_t>(c2)] && g.beta[k][4] == g.alpha[k] &&
                  g.beta[k][5] == g.alpha[k] && g.centroid[k][0] == g2.centroid[q][0] && g.wall_vec[k][2] == 0.0;
    }
    std::printf("    %zu cut cells in 3 layers, worst closure defect %.1e of a face area\n", g.cut.size(), worst);
    CHECK(repeats);
    CHECK(worst < 1e-13);
}

TEST(cutcell3d_wall_keeps_a_gas_at_rest) {
    // the 3-D wall (an extruded cylinder or airfoil): a uniform gas at rest has a zero residual round the body, slip and no-slip
    for (const char* visc : {"false", "true"})
    for (const char* shape : {"Cylinder", "NACA 0012"}) {
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"use_viscous", visc}, {"ibm_wall", "cut"}, {"ibm_shape", shape}, {"ibm_chord", "0.6"},
                                                       {"ibm_aoa", "7"}, {"nx", "160"}, {"ny", "80"}, {"nz", "3"}, {"Lz", "0.075"},
                                                       {"use_mpi", "false"}, {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}}),
                false);
        Field U(static_cast<size_t>(s.mesh.num_cells()), s.fluid.prim_to_cons({1.0, 0.0, 0.0, 100.0, 0.0})), R;
        s.residual(U, R);
        const Mesh& m = s.mesh;
        double worst = 0.0;
        int near = 0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const int r = c % (m.nx * m.ny);
            const double xc = m.xc(r % m.nx), yc = m.yc(r / m.nx);
            if (std::abs(xc - 1.0) > 0.45 || std::abs(yc - 1.0) > 0.3) continue;
            ++near;
            for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(R[c][q]));
        }
        std::printf("    %s%s (3-D): %d cells round the body, worst residual at rest %.3e\n", shape, visc[0] == 't' ? " (no-slip)" : "", near, worst);
        CHECK(near > 300);
        CHECK(worst < 1e-10);
    }
}

TEST(cutcell3d_extruded_flow_stays_uniform_along_z) {
    // an extruded body in a flow that does not vary along z (periodic z, cubic cells): the residual and a stage's redistribution are the
    // same in every layer bit for bit and give no z momentum (the fits sum the -dz / +dz images of an offset together, the periodic seam's
    // faces take the fits' states and fluxes like the others)
    for (const char* visc : {"false", "true"})
    for (const char* recon : {"muscl", "none"}) {
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"use_viscous", visc}, {"ibm_wall", "cut"}, {"nx", "100"}, {"ny", "50"}, {"nz", "4"},
                                                       {"Lz", "0.16"}, {"bc_zmin", "periodic"}, {"bc_zmax", "periodic"}, {"use_mpi", "false"},
                                                       {"reconstruction", recon}, {"time_scheme", "SSP Runge-Kutta 2"}}),
                false);
        const Mesh& m = s.mesh;
        const int nxy = m.nx * m.ny;
        Field U(static_cast<size_t>(m.num_cells())), R;
        for (int c = 0; c < m.num_cells(); ++c) {   // a smooth 2-D state, the same in every layer
            const int r = c % nxy;
            const double x = m.xc(r % m.nx), y = m.yc(r / m.nx);
            U[static_cast<size_t>(c)] = s.fluid.prim_to_cons({1.0 + 0.1 * std::sin(3.0 * x) * std::cos(2.0 * y), 0.4 + 0.1 * std::cos(5.0 * y),
                                                              0.05 * std::sin(4.0 * x + y), 100.0 + 2.0 * std::cos(x - 2.0 * y), 0.0});
        }
        s.residual(U, R);
        Field Us = U;
        s.scheme->post_stage(Us);
        bool same = true;
        double wmax = 0.0;
        for (int c = nxy; c < m.num_cells(); ++c)
            same = same && R[static_cast<size_t>(c)] == R[static_cast<size_t>(c % nxy)] && Us[static_cast<size_t>(c)] == Us[static_cast<size_t>(c % nxy)];
        for (int c = 0; c < m.num_cells(); ++c) wmax = std::max({wmax, std::abs(R[static_cast<size_t>(c)][4]), std::abs(Us[static_cast<size_t>(c)][4])});
        std::printf("    %s, %s: layers equal %s, largest z momentum %.1e\n", visc[0] == 't' ? "no-slip" : "slip", recon, same ? "yes" : "no", wmax);
        CHECK(same);
        CHECK(wmax == 0.0);
    }
}
