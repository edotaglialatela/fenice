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

TEST(cutcell_circle_areas_apertures_and_closure) {
    // An off-centre circle on a mesh: the fluid areas sum to the domain minus the polygon's area (to roundoff), the apertures of the
    // x-faces match the exact circle up to the polygon's own error, and every cut cell closes (faces + wall = 0) to roundoff.
    const Mesh m = generate_cartesian_mesh(2.0, 2.0, 64, 64);
    const double cx = 1.03, cy = 0.97, r = 0.37;
    const Polygon2D body = circle_polygon(cx, cy, r);
    const CutGeometry g = build_cut_geometry(m, body);
    double fluid = 0.0;
    for (int c = 0; c < m.num_cells(); ++c) fluid += g.alpha[c] * m.cell_area();
    const double want = 4.0 - polygon_area(body);
    std::printf("    %zu cut cells; fluid area %.15f vs %.15f\n", g.cut.size(), fluid, want);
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
    std::printf("    first moment of the fluid: %.3e, %.3e off\n", mx - (4.0 * 1.0 - pa * cx), my - (4.0 * 1.0 - pa * cy));
    CHECK(std::abs(mx - (4.0 - pa * cx)) < 1e-12);
    CHECK(std::abs(my - (4.0 - pa * cy)) < 1e-12);
    for (size_t k = 0; k < g.cut.size(); ++k) {   // a centroid lies in its cell
        const int c = g.cut[k];
        CHECK(std::abs(g.centroid[k][0] - m.xc(c % m.nx)) <= 0.5 * m.dx + 1e-12);
        CHECK(std::abs(g.centroid[k][1] - m.yc(c / m.nx)) <= 0.5 * m.dy + 1e-12);
    }
    double worst_ap = 0.0;
    for (int j = 0; j < m.ny; ++j)
        for (int i = 0; i <= m.nx; ++i) {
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
    // ibm_wall = cut, use_viscous: a square turned by 20 degrees, whose lower edge is a straight wall across the mesh lines; the shear
    // u = gamma d t (d the distance from the edge into the fluid, t its direction) has a uniform stress, and every average sits where
    // the fit puts it (a linear field: the value at the centroid), so the no-slip fit is exact and the viscous momentum residual of each
    // cut cell along the middle of the edge is zero (its faces' stresses and the wall shear balance), its energy residual the dissipation
    // mu gamma^2 (the wall does no work). The viscous part is the difference of two residuals that differ only in the viscosity.
    const fs::path file = tmp_dir() / "cut_square.dat";
    std::ofstream(file) << "square\n0 0\n1 0\n1 1\n0 1\n";
    const std::string fpath = file.string();
    const double gam = 10.0, dmu = 1e-3;
    Field R[2];
    std::vector<int> picked;
    double h = 0.0;
    std::vector<double> alpha;
    for (int run = 0; run < 2; ++run) {
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"ibm_shape", "Airfoil"}, {"ibm_file", fpath.c_str()},
                                                       {"ibm_chord", "0.8"}, {"ibm_aoa", "20"}, {"ibm_cx", "2"}, {"ibm_cy", "0.8"},
                                                       {"nx", "320"}, {"ny", "160"}, {"use_mpi", "false"}, {"mu", run ? "1e-3" : "2e-3"},
                                                       {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}}),
                false);
        const Mesh& m = s.mesh;
        const CutGeometry& g = *s.cut_;
        const auto& P = s.ibm->boundary_polygon().pts;
        const double ax = P[0][0], ay = P[0][1], ex = P[1][0] - ax, ey = P[1][1] - ay, len = std::hypot(ex, ey), tx = ex / len, ty = ey / len;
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
            U[c] = s.fluid.prim_to_cons({1.0, gam * d * tx, gam * d * ty, 100.0, 0.0});
        }
        s.residual(U, R[run]);
        if (run) continue;
        h = std::min(m.dx, m.dy);
        alpha = g.alpha;
        std::vector<int> members(static_cast<size_t>(m.num_cells()), 0);
        for (const int c : g.cut) ++members[g.root[c]];
        for (size_t k = 0; k < g.cut.size(); ++k) {
            const int c = g.cut[k];
            const double wx = g.wall_mid[k][0] - ax, wy = g.wall_mid[k][1] - ay, along = (wx * tx + wy * ty) / len;
            // on the edge, far from the corners, and in no merge group (a group's residual is shared with its other cells)
            if (std::abs(wx * nxi + wy * nyi) < 0.5 * h && along > 0.25 && along < 0.75 && g.root[c] == c && members[c] == 1)
                picked.push_back(c);
        }
    }
    // momentum: zero (to the rounding of the face stresses, mu gamma / (alpha h) per cell); energy: the dissipation tau : grad u = mu gamma^2
    double worst = 0.0, worst_e = 0.0;
    for (const int c : picked) {
        for (const int q : {0, 1, 2, 4}) worst = std::max(worst, std::abs(R[0][c][q] - R[1][c][q]) * alpha[c]);
        worst_e = std::max(worst_e, std::abs((R[0][c][3] - R[1][c][3]) / (dmu * gam * gam) - 1.0));
    }
    worst /= dmu * gam / h;
    std::printf("    %zu cut cells along the edge: worst momentum residual %.2e of mu gamma / (alpha h), energy residual vs the dissipation %.2e\n",
                picked.size(), worst, worst_e);
    CHECK(picked.size() > 10);
    CHECK(worst < 1e-10);
    CHECK(worst_e < 1e-10);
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
