// Cut-cell geometry: fluid fractions, apertures, closure of each cut cell, merge groups
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_common.hpp"
#include "fake_hub.hpp"

#include "fv/CutCell.hpp"
#include "fv/CutWall.hpp"

#include <map>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif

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

TEST(cutcell_a_circle_has_no_side_longer_than_a_cell) {
    // The number of sides of a circle follows the mesh: never below kCutCircleSides (coarse meshes keep their bits), a side never longer than
    // a cell, the vertices of a coarser polygon among those of a finer one; and the wall of a run is built with them.
    CHECK(circle_sides(1.0, 1.0 / 40.0) == 256);
    CHECK(circle_sides(1.0, 1.0 / 41.0) == 512);
    CHECK(circle_sides(1.0, 1.0 / 160.0) == 1024);
    CHECK(circle_sides(1.0, 1.0 / 320.0) == 2048);
    for (const int k : {3, 40, 41, 81, 82, 200, 700}) {
        const int n = circle_sides(1.0, 1.0 / k);
        const auto P = circle_polygon(0.3, -0.2, 1.0, n).pts;
        CHECK(static_cast<int>(P.size()) == n);
        CHECK(std::hypot(P[1][0] - P[0][0], P[1][1] - P[0][1]) <= 1.0 / k);
        CHECK(n == 256 || 2.0 * std::acos(-1.0) * k > n / 2);   // (no more than needed)
    }
    const auto a = circle_polygon(0.3, -0.2, 1.0).pts, b = circle_polygon(0.3, -0.2, 1.0, 1024).pts;
    bool same = true;
    for (size_t q = 0; q < a.size(); ++q) same = same && a[q] == b[4 * q];
    CHECK(same);
    // a radius of 96 cells on the uniform mesh: 1024 sides, and the wall's fluid areas are those of that polygon
    Simulation s;
    s.setup(params_for("IBM Flow over Cylinder", {{"Lx", "4"}, {"Ly", "4"}, {"nx", "256"}, {"ny", "256"}, {"ibm_radius", "1.5"}, {"ibm_cx", "2"},
                                                   {"ibm_cy", "2"}, {"use_mpi", "false"}}),
            false);
    const Mesh& m = s.mesh;
    CHECK(static_cast<int>(s.ibm->boundary_polygon(m.dx).pts.size()) == 1024);
    const CutGeometry g = build_cut_geometry(m, circle_polygon(2.0, 2.0, 1.5, 1024));
    const std::vector<double> alpha = flat_alpha(s);
    bool equal = alpha.size() == g.alpha.size();
    for (size_t c = 0; equal && c < alpha.size(); ++c) equal = alpha[c] == g.alpha[c];
    CHECK(equal);
}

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
        flat_residual(s, U, R);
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
        const CutGeometry g = build_cut_geometry(m, s.ibm->boundary_polygon(std::min(m.dx, m.dy)));   // (on the whole mesh: the wall's window's numbers)
        const auto& P = s.ibm->boundary_polygon(std::min(m.dx, m.dy)).pts;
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
        flat_residual(s, U, R[run]);
        if (run) continue;
        linear = flat_wall2(s).num_linear();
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
    // the wall on the whole mesh (a run's lies on a window round the body: its post stage below)
    const auto gsh = std::make_shared<const CutGeometry>(build_cut_geometry(m, s.ibm->boundary_polygon(std::min(m.dx, m.dy))));
    const CutGeometry& g = *gsh;
    CutWall2 wall(m, gsh, *s.ibm, s.fluid, s.riemann, s.cell_physics.cut_options);
    CHECK(wall.num_small() > 0);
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
    wall.redistribute(U);
    const State after = inventory(U);
    double worst = 0.0;
    for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(after[q] - before[q]) / (std::abs(before[q]) + 1.0));
    // a uniform state
    Field V(static_cast<size_t>(m.num_cells()), s.fluid.prim_to_cons({1.3, 0.4, -0.2, 90.0, 0.0}));
    const Field V0 = V;
    wall.redistribute(V);
    double worst_u = 0.0;
    for (int c = 0; c < m.num_cells(); ++c)
        for (int q = 0; q < kNVar; ++q) worst_u = std::max(worst_u, std::abs(V[c][q] - V0[c][q]) / (std::abs(V0[c][q]) + 1.0));
    // a linear state, the averages at the positions (centroids)
    Field L(static_cast<size_t>(m.num_cells()));
    for (int c = 0; c < m.num_cells(); ++c) {
        const int k = g.cut_index(c);
        const double x = k >= 0 ? g.centroid[k][0] : m.xc(c % m.nx), y = k >= 0 ? g.centroid[k][1] : m.yc(c / m.nx);
        for (int q = 0; q < kNVar; ++q) L[c][q] = 1.0 + 0.3 * x - 0.2 * y + q;
        L[c][3] += 20.0;   // the total energy, above the kinetic: a state with a pressure
    }
    const Field L0 = L;
    wall.redistribute(L);
    int exact = 0, members = 0;
    for (const int c : wall.touched()) {
        ++members;
        double d = 0.0;
        for (int q = 0; q < kNVar; ++q) d = std::max(d, std::abs(L[c][q] - L0[c][q]));
        if (d < 1e-13) ++exact;
    }
    std::printf("    %zu small cells: inventory change %.2e, uniform state change %.2e, linear state exact at %d of %d members\n",
                wall.num_small(), worst, worst_u, exact, members);
    CHECK(worst < 1e-14);
    CHECK(worst_u < 1e-15);
    CHECK(exact == members);
    // the slivers linked to their masters (this mesh has them at the poles, where the wall runs along grid lines): after a stage's
    // redistribution each sliver holds its master's state, and the inventory is kept (the master counts with its slivers' volume)
    int linked = 0;
    linked = static_cast<int>(wall.num_linked());
    Field W = U;
    wall.link_states(W);
    const State w0 = inventory(W);
    flat_post_stage(s, W);
    const State w1 = inventory(W);
    double worst_l = 0.0, worst_s = 0.0;
    for (int q = 0; q < kNVar; ++q) worst_l = std::max(worst_l, std::abs(w1[q] - w0[q]) / (std::abs(w0[q]) + 1.0));
    for (int c = 0; c < m.num_cells(); ++c)
        if (wall.link_of(c) >= 0)
            for (int q = 0; q < kNVar; ++q) worst_s = std::max(worst_s, std::abs(W[c][q] - W[wall.link_of(c)][q]));
    std::printf("    %d linked slivers: inventory change after a stage's redistribution %.2e, sliver vs master %.1e\n", linked, worst_l, worst_s);
    CHECK(linked > 0);
    CHECK(worst_l < 1e-14);
    CHECK(worst_s == 0.0);
}

TEST(cutcell_state_redistribution_keeps_density_and_pressure) {
    // Density, momentum and energy slopes are limited one by one, and in a fast gas the pressure is a small difference of large
    // energies: without one factor on all of them a member of a neighbourhood ends with a negative pressure. Every input cell has
    // density and pressure, so every neighbourhood average has them, and so must every cell after the redistribution.
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> r(0.0, 1.0);
    const auto fast_state = [&](const EOS& eos, double w) {
        return eos.prim_to_cons({0.1 + 10.0 * r(rng), 50.0 + 10.0 * r(rng), -20.0 + 10.0 * r(rng), 0.01 + 0.01 * r(rng), w * r(rng)});
    };
    const auto without = [](const EOS& eos, const Field& U) {
        StateScan found;
        scan_states(eos, U.data(), 0, static_cast<int>(U.size()), true, nullptr, found);
        return found.inadmissible + found.nonfinite;
    };
    {   // 2-D: a cylinder's small cells
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"},
                                                       {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}}),
                false);
        const Mesh& m = s.mesh;
        const auto g = std::make_shared<const CutGeometry>(build_cut_geometry(m, s.ibm->boundary_polygon(std::min(m.dx, m.dy))));
        CutWall2 wall(m, g, *s.ibm, s.fluid, s.riemann, s.cell_physics.cut_options);
        CHECK(wall.num_small() > 0);
        long long bad = 0;
        for (int sample = 0; sample < 5; ++sample) {
            Field U(static_cast<size_t>(m.num_cells()));
            for (State& u : U) u = fast_state(s.fluid, 0.0);
            CHECK(without(s.fluid, U) == 0);
            wall.redistribute(U);
            bad += without(s.fluid, U);
        }
        std::printf("    2-D: %lld cells without density or pressure after the redistribution\n", bad);
        CHECK(bad == 0);
    }
    {   // 3-D: a flat wall cutting its row of cells to a fluid fraction of 0.15
        const EOS eos = EOS::ideal(1.4);
        const RiemannSolver rs(eos, RiemannType::HLLC, 0.2);
        const Mesh m = generate_cartesian_mesh_3d(1.0, 1.0, 0.2, 24, 24, 4);
        const Mesh layer = generate_cartesian_mesh(m.Lx, m.Ly, m.nx, m.ny, m.x0, m.y0);
        const double xw = 12.15 * m.dx;
        Polygon2D slab;
        slab.pts = {{xw, 0.1501}, {0.8501, 0.1501}, {0.8501, 0.8501}, {xw, 0.8501}};
        const CutGeometry3 g = extrude_cut_geometry(m, build_cut_geometry(layer, slab));
        const ImmersedBoundary body(m, "Cylinder", 0.1, 0.5, 0.5, 1.0, 1.0, 0.1);
        CutWall3::Options o;
        o.radius = 0.1;
        o.cx = 0.5;
        o.cy = 0.5;
        o.domain[0] = m.nx;
        o.domain[1] = m.ny;
        o.domain[2] = m.nz;
        o.zper = true;
        CutWall3 wall(m, g, body, eos, rs, o);
        CHECK(wall.num_small() > 0);
        long long bad = 0;
        for (int sample = 0; sample < 5; ++sample) {
            for (State& u : wall.states()) u = fast_state(eos, 10.0);
            wall.post_stage();
            bad += without(eos, wall.states());
        }
        std::printf("    3-D: %lld cells without density or pressure after the redistribution\n", bad);
        CHECK(bad == 0);
    }
}

namespace {
// A stage of a wall (CutWall2 or CutWall3) whose redistribution takes only the stage's change (post_stage with `start`). `make` gives a wall, `at` the entry
// of a cell in its states, `fraction` a cell's own fluid fraction, `cells` every cell of the zone, `rho_p` a state of the gas at a cell.
template <class Make, class At, class Fraction, class StateAt>
void check_change_of_a_stage(const char* name, const Make& make, const At& at, const Fraction& fraction, const std::vector<int>& cells, const std::vector<int>& touched,
                             const std::vector<std::vector<int>>& groups, const StateAt& state_of) {
    const auto wall_with = [&](const Field& U) {
        auto w = make();
        w->states() = U;
        return w;
    };
    const Field any = make()->states();
    Field start = any, change = any;   // two states of the gas; a linked sliver has its master's
    for (const int c : cells) {
        start[at(c)] = state_of(c, 0);
        change[at(c)] = state_of(c, 1);
    }
    Field empty = change;   // ... and every third small neighbourhood's cell nearly empty
    for (size_t t = 0; t < touched.size(); t += 3)
        for (int q = 0; q < kNVar; ++q) empty[at(touched[t])][q] *= 0.02;
    for (Field* U : {&start, &change, &empty})
        for (const std::vector<int>& grp : groups)
            for (const int c : grp) (*U)[at(c)] = (*U)[at(grp[0])];
    std::vector<int> all = touched;
    for (const std::vector<int>& grp : groups) all.insert(all.end(), grp.begin() + 1, grp.end());
    const auto amount = [&](const Field& U, int q) {
        double sum = 0.0;
        for (const int c : all) sum += fraction(c) * U[at(c)][q];
        return sum;
    };
    // nothing happened in the stage: not a bit moves (the whole states' redistribution moves them)
    const auto still = wall_with(start), mixed = wall_with(start);
    still->post_stage(nullptr, nullptr, &start);
    mixed->post_stage();
    bool same = true, moved = false;
    for (const int c : all) {
        same = same && std::memcmp(still->states()[at(c)].data(), start[at(c)].data(), sizeof(State)) == 0;
        moved = moved || mixed->states()[at(c)] != start[at(c)];
    }
    CHECK(same);
    CHECK(moved);
    int whole[2];
    for (int row = 0; row < 2; ++row) {
        const Field& end = row == 0 ? change : empty;
        const auto full = wall_with(end);
        full->post_stage(nullptr, nullptr, &start);
        whole[row] = full->num_whole();
        double off = 0.0;
        for (const int q : {0, 3}) off = std::max(off, std::abs(amount(full->states(), q) / amount(end, q) - 1.0));
        std::printf("    %s, %s: %d of %zu neighbourhoods redistribute the whole states, mass and energy change by %.1e\n", name, row == 0 ? "ordinary change" : "cells emptied",
                    whole[row], full->num_small(), off);
        CHECK(off < 1e-14);
        // a rank's share: the kept cells bit for bit
        for (int pattern = 0; pattern < 3; ++pattern) {
            const int one = touched[touched.size() / 2];
            const auto keep = [&](int c) { return pattern == 0 ? c % 2 == 0 : pattern == 1 ? c % 3 == 0 : c == one; };
            const auto part = wall_with(end);
            part->post_stage(keep, nullptr, &start);
            bool kept = true;
            for (const int c : all)
                if (keep(c)) kept = kept && std::memcmp(part->states()[at(c)].data(), full->states()[at(c)].data(), sizeof(State)) == 0;
            CHECK(kept);
        }
    }
    CHECK(whole[0] == 0);
    CHECK(whole[1] > 0);
}
}  // namespace

TEST(cutcell_a_stage_redistributes_its_change_and_an_emptied_neighbourhood_its_states) {
    {   // 2-D: a cylinder's small cells
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"}, {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}}), false);
        const Mesh& m = s.mesh;
        const auto g = std::make_shared<const CutGeometry>(build_cut_geometry(m, s.ibm->boundary_polygon(std::min(m.dx, m.dy))));
        const auto make = [&] { return std::make_unique<CutWall2>(m, g, *s.ibm, s.fluid, s.riemann, s.cell_physics.cut_options); };
        const auto w = make();
        check_change_of_a_stage("2-D", make, [](int c) { return static_cast<size_t>(c); }, [&](int c) { return g->alpha[static_cast<size_t>(c)]; }, w->zone(), w->touched(), w->link_groups(),
                                [&](int c, int k) {
                                    State u = test_state(s.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
                                    for (int q = 0; q < 4; ++q) u[q] *= 1.0 + 0.01 * k * std::sin(1.7 * c + q);
                                    return u;
                                });
    }
    {   // 3-D: a sphere's
        const EOS eos = EOS::ideal(1.4);
        const RiemannSolver rs(eos, RiemannType::HLLC, 0.2);
        const Mesh m = generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 24, 24, 24);
        const double r = 0.22;
        const CutGeometry3 g = build_cut_geometry3(m, sphere_tri_mesh(0.5, 0.49, 0.51, r, 0.25 * m.dx));
        const ImmersedBoundary body(m, "Sphere", r, 0.5, 0.49, 1.0, 1.0, 0.51);
        CutWall3::Options o;
        o.sphere = true;
        o.radius = r;
        o.cx = 0.5;
        o.cy = 0.49;
        o.domain[0] = m.nx;
        o.domain[1] = m.ny;
        o.domain[2] = m.nz;
        const auto make = [&] { return std::make_unique<CutWall3>(m, g, body, eos, rs, o); };
        const auto w = make();
        check_change_of_a_stage("3-D", make, [&](int c) { return static_cast<size_t>(w->slot(c)); },
                                [&](int c) { return g.cut_index(c) >= 0 ? g.alpha[static_cast<size_t>(g.cut_index(c))] : 1.0; }, w->zone(), w->touched_cells(), w->link_groups(),
                                [&](int c, int k) {
                                    State u = test_state(eos, 3.0 * m.xc(c % m.nx), 3.0 * m.yc((c / m.nx) % m.ny));
                                    for (int q = 0; q < 4; ++q) u[q] *= 1.0 + 0.01 * k * std::sin(1.7 * c + q);
                                    return u;
                                });
    }
}

TEST(cutcell_wall_on_a_window_equals_the_wall_on_the_whole_mesh) {
    // The wall on a window of the mesh round the body (the adaptive mesh's finest level uses one) against the wall on the whole mesh: the
    // same cut cells, fractions, walls, centroids and merge roots bit for bit (the window's positions are the mesh's), the same band, small
    // cells and slivers, and the same redistributed states (cylinder; airfoil with its trailing-edge slivers). A run's static wall is on
    // that window.
    for (const char* name : {"IBM Flow over Cylinder", "IBM Airfoil"}) {
        const bool airfoil = std::string(name) == "IBM Airfoil";
        Simulation s;
        s.setup(params_for(name, {{"ibm_wall", "cut"}, {"nx", airfoil ? "192" : "160"}, {"ny", airfoil ? "96" : "80"}, {"use_mpi", "false"}}),
                false);
        const Mesh& m = s.mesh;
        const Polygon2D poly = s.ibm->boundary_polygon(std::min(m.dx, m.dy));
        const auto gh = std::make_shared<const CutGeometry>(build_cut_geometry(m, poly));   // the whole mesh
        const CutGeometry& g = *gh;
        int i0 = 0, j0 = 0;
        const Mesh w = cut_window(m, poly, i0, j0);
        CHECK(w.nx < m.nx && w.ny < m.ny);
        const CutWall2& own = flat_wall2(s);
        CHECK(own.geometry().i0 == i0 && own.geometry().j0 == j0 && own.mesh().nx == w.nx && own.mesh().ny == w.ny);
        const auto gw = std::make_shared<const CutGeometry>(build_cut_geometry(w, poly, i0, j0));
        const auto global = [&](int c) { return m.cell(i0 + c % w.nx, j0 + c / w.nx); };
        bool same_cells = gw->cut.size() == g.cut.size();
        double worst = 0.0;
        for (size_t k = 0; same_cells && k < g.cut.size(); ++k) {
            const int c = gw->cut[k];
            same_cells = global(c) == g.cut[k] && global(gw->root[c]) == g.root[g.cut[k]];
            worst = std::max({worst, std::abs(gw->alpha[c] - g.alpha[g.cut[k]]), std::abs(gw->wall_vec[k][0] - g.wall_vec[k][0]) / m.dx,
                              std::abs(gw->wall_vec[k][1] - g.wall_vec[k][1]) / m.dx, std::abs(gw->centroid[k][0] - g.centroid[k][0]) / m.dx,
                              std::abs(gw->centroid[k][1] - g.centroid[k][1]) / m.dx});
        }
        CutWall2::Options opt;
        opt.viscous = s.p.use_viscous;
        opt.shock_blend = s.p.shock_blend;
        CutWall2 ww(w, gw, *s.ibm, s.fluid, s.riemann, opt);
        CutWall2 wh(m, gh, *s.ibm, s.fluid, s.riemann, opt);
        const bool same_counts = ww.num_cut() == wh.num_cut() && ww.num_band() == wh.num_band() && ww.num_small() == wh.num_small() &&
                                 ww.num_linked() == wh.num_linked() && ww.num_fallback() == wh.num_fallback();
        // a jittered state redistributed on both
        Field U(static_cast<size_t>(m.num_cells())), Uw(static_cast<size_t>(w.num_cells()));
        std::mt19937 rng(11);
        std::uniform_real_distribution<double> jit(0.8, 1.2);
        for (int c = 0; c < m.num_cells(); ++c) {
            U[c] = test_state(s.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
            for (int q = 0; q < 4; ++q) U[c][q] *= jit(rng);
        }
        for (int c = 0; c < w.num_cells(); ++c) Uw[c] = U[global(c)];
        const Field Uw0 = Uw;
        wh.redistribute(U);
        ww.redistribute(Uw);
        double worst_u = 0.0;
        for (int c = 0; c < w.num_cells(); ++c)
            for (int q = 0; q < kNVar; ++q) worst_u = std::max(worst_u, std::abs(Uw[c][q] - U[global(c)][q]) / (std::abs(U[global(c)][q]) + 1.0));
        std::printf("    %s: window %d x %d of %d x %d, %zu cut cells, geometry difference %.1e cells, redistributed states %.1e\n", name, w.nx,
                    w.ny, m.nx, m.ny, ww.num_cut(), worst, worst_u);
        CHECK(same_cells);
        CHECK(same_counts);
        CHECK(worst == 0.0);
        CHECK(worst_u == 0.0);
        // a rank's share of a stage's redistribution and links (post_stage with `keep`): the kept cells are the whole pass's, bit for bit, for
        // a half of the window, a scatter of cells and a single cell
        CutWall2 full(w, gw, *s.ibm, s.fluid, s.riemann, opt);
        full.states() = Uw0;
        full.post_stage();
        int kept_total = 0;
        for (int pattern = 0; pattern < 3; ++pattern) {
            CutWall2 part(w, gw, *s.ibm, s.fluid, s.riemann, opt);
            part.states() = Uw0;
            const int one = full.touched().empty() ? -1 : full.touched()[full.touched().size() / 2];
            const auto keep = [&](int c) { return pattern == 0 ? c % w.nx < w.nx / 2 : pattern == 1 ? c % 3 == 0 : c == one; };
            part.post_stage(keep);
            bool same_kept = true;
            int kept = 0;
            for (int c = 0; c < w.num_cells(); ++c) {
                if (!keep(c)) continue;
                ++kept;
                same_kept = same_kept && std::memcmp(part.states()[c].data(), full.states()[c].data(), sizeof(State)) == 0;
            }
            CHECK(same_kept);
            kept_total += kept;
        }
        CHECK(kept_total > 0);
        CHECK(!full.touched().empty());
    }
}

TEST(cutcell_moving_wall_does_not_depend_on_its_window) {
    // A moving body's wall on two different windows of the mesh (the adaptive mesh takes a new window when the body has moved on, and a
    // resume takes the window of its own pose): at the same pose the geometry, the zone, band and link groups, the face states, residuals,
    // loads, power and transpiration of a pass, the remap to the next pose (with amounts added) and the redistribution are bit for bit
    // those of the same global cells. Cylinder and airfoil (turning), slip and no-slip.
    for (const bool viscous : {false, true})
        for (const bool airfoil : {false, true}) {
            SimParams sp = airfoil ? airfoil_params({{"ibm_wall", "cut"}, {"nx", "192"}, {"ny", "96"}})
                                   : params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"}});
            sp.use_viscous = viscous;
            sp.mu = 2e-2;
            sp.reconstruction = "muscl";
            sp.time_scheme = "SSP Runge-Kutta 2";
            sp.ibm_vx = 0.3;
            sp.ibm_vy = -0.2;
            sp.ibm_omega = 0.7;
            Simulation s;
            s.setup(sp, false);
            const Mesh& m = s.mesh;
            ImmersedBoundary::BodyPose pose;
            pose.x = 0.31 * m.dx;
            pose.y = -0.23 * m.dy;
            pose.angle = airfoil ? 0.13 * m.dx / s.ibm->rotation_reach() : 0.0;
            pose.u = 0.3;
            pose.v = -0.2;
            pose.omega = 0.7;
            flat_place(s, pose);
            const ImmersedBoundary& body = *s.cell_engine->ghost_table();   // the body (and its ghost table) at the pose
            const Polygon2D poly = body.boundary_polygon(std::min(m.dx, m.dy));
            CutWall2::Options opt = s.cell_physics.cut_options;
            opt.moving = true;
            opt.round = s.cell_physics.cut_round;
            opt.cx += pose.x;
            opt.cy += pose.y;
            int a0 = 0, b0 = 0;
            const Mesh wa = cut_window(m, poly, a0, b0);
            // the second window: shifted and wider (more cells on every side, unequally)
            const int c0 = a0 - 3, d0 = b0 - 5;
            Mesh wb = wa;
            wb.nx = wa.nx + 3 + 6;
            wb.ny = wa.ny + 5 + 2;
            CHECK(c0 >= 0 && d0 >= 0 && c0 + wb.nx <= m.nx && d0 + wb.ny <= m.ny);
            struct Win {
                Mesh w;
                int i0, j0;
            };
            const Win W[2] = {{wa, a0, b0}, {wb, c0, d0}};
            const auto gcell = [&](const Win& v, int c) { return m.cell(v.i0 + c % v.w.nx, v.j0 + c / v.w.nx); };
            const auto gface = [&](const Win& v, int f) {
                const int nxf = (v.w.nx + 1) * v.w.ny;
                if (f < nxf) return m.xface(v.i0 + f % (v.w.nx + 1), v.j0 + f / (v.w.nx + 1));
                const int r = f - nxf;
                return m.yface(v.i0 + r % v.w.nx, v.j0 + r / v.w.nx);
            };
            // a smooth jittered state, and face fluxes that are a function of the global face
            Field U(static_cast<size_t>(m.num_cells()));
            std::mt19937 rng(5);
            std::uniform_real_distribution<double> jit(0.9, 1.1);
            for (int c = 0; c < m.num_cells(); ++c) {
                U[c] = test_state(s.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
                for (int q = 0; q < 4; ++q) U[c][q] *= jit(rng);
            }
            const int nface = (m.nx + 1) * m.ny + m.nx * (m.ny + 1);
            Field Fg(static_cast<size_t>(nface));
            for (int f = 0; f < nface; ++f)
                for (int q = 0; q < kNVar; ++q) Fg[f][q] = std::sin(0.37 * f + q);
            // the next pose (a quarter cell on, turned a little more)
            ImmersedBoundary::BodyPose next = pose;
            next.x += 0.27 * m.dx;
            next.y -= 0.19 * m.dy;
            next.angle += airfoil ? 0.11 * m.dx / s.ibm->rotation_reach() : 0.0;
            ImmersedBoundary moved = body;
            moved.set_pose(m, next, false);   // (its boundary only: the ghost table of the engine has no mask over the mesh)
            const Polygon2D poly2 = moved.boundary_polygon(std::min(m.dx, m.dy));
            struct Out {
                std::map<int, std::array<double, 12>> geo;   // per global cell: alpha, root, beta and face_mid of its left and bottom faces, cut data
                std::vector<int> zone, band, touched;
                std::vector<std::vector<int>> groups;
                std::map<std::pair<int, int>, State> face_states;
                std::map<int, State> R, remapped, linked;
                std::array<double, 3> loads{};
                double power = 0.0;
                std::map<int, State> conv;
            } out[2];
            for (int k = 0; k < 2; ++k) {
                const Win& v = W[k];
                Out& o = out[k];
                const auto g = std::make_shared<const CutGeometry>(build_cut_geometry(v.w, poly, v.i0, v.j0));
                for (int c = 0; c < v.w.num_cells(); ++c) {
                    const int i = c % v.w.nx, j = c / v.w.nx, ci = g->cut_index(c);
                    std::array<double, 12> e{};
                    e[0] = g->alpha[c];
                    e[1] = gcell(v, g->root[c]);
                    e[2] = g->beta[v.w.xface(i, j)];
                    e[3] = g->face_mid[v.w.xface(i, j)];
                    e[4] = g->beta[v.w.yface(i, j)];
                    e[5] = g->face_mid[v.w.yface(i, j)];
                    if (ci >= 0) {
                        e[6] = g->wall_vec[ci][0];
                        e[7] = g->wall_vec[ci][1];
                        e[8] = g->centroid[ci][0];
                        e[9] = g->centroid[ci][1];
                        e[10] = g->wall_mid[ci][0];
                        e[11] = g->moment[ci][1];
                    }
                    o.geo[gcell(v, c)] = e;
                }
                CutWall2 w(v.w, g, body, s.fluid, s.riemann, opt);
                for (const int c : w.zone()) o.zone.push_back(gcell(v, c));
                for (const int c : w.band_cells()) o.band.push_back(gcell(v, c));
                for (const int c : w.touched()) o.touched.push_back(gcell(v, c));
                for (const std::vector<int>& grp : w.link_groups()) {
                    o.groups.emplace_back();
                    for (const int c : grp) o.groups.back().push_back(gcell(v, c));
                }
                Field& Ug = w.states();
                for (const int c : w.zone()) Ug[static_cast<size_t>(c)] = U[gcell(v, c)];
                w.reconstruct([&](int f, bool right, const State& st) { o.face_states[{gface(v, f), right ? 1 : 0}] = st; });
                double S = 0.0;
                w.fluxes(true, [](int) { return true; }, [&](int f) { return &Fg[static_cast<size_t>(gface(v, f))]; },
                         [&](int c, const State& r) { o.R[gcell(v, c)] = r; }, S);
                if (viscous) {
                    w.keep_residuals([](int) { return true; }, [&](int c) -> const State& { return o.R[gcell(v, c)]; });   // (zero for the band's other cells)
                    w.viscous(*s.ns, nullptr, [](int) { return true; }, [&](int c, const State& r) { o.R[gcell(v, c)] = r; });
                }
                o.loads = w.loads();
                o.power = w.wall_power();
                for (size_t q = 0; q < w.wall_convected().size(); ++q) o.conv[gcell(v, g->cut[q])] = w.wall_convected()[q];
                // the remap to the next pose with amounts added (the window's states)
                const CutGeometry g2 = build_cut_geometry(v.w, poly2, v.i0, v.j0);
                Field Uw(static_cast<size_t>(v.w.num_cells()));
                for (int c = 0; c < v.w.num_cells(); ++c) Uw[c] = U[gcell(v, c)];
                std::vector<std::pair<int, State>> extra;
                for (size_t q = 0; q < g->cut.size(); ++q) {
                    State a;
                    for (int r = 0; r < kNVar; ++r) a[r] = 1e-4 * std::cos(0.5 * gcell(v, g->cut[q]) + r) * m.cell_area();
                    extra.push_back({g->cut[q], a});
                }
                cut_remap(v.w, *g, g2, Uw, &extra);
                for (int c = 0; c < v.w.num_cells(); ++c) o.remapped[gcell(v, c)] = Uw[c];
                w.link_states(Uw);
                w.redistribute(Uw);
                for (int c = 0; c < v.w.num_cells(); ++c) o.linked[gcell(v, c)] = Uw[c];
            }
            // every cell of the smaller window, and every state either window wrote
            bool same_geo = true, same_sets = out[0].zone == out[1].zone && out[0].band == out[1].band && out[0].touched == out[1].touched &&
                                              out[0].groups == out[1].groups && out[0].face_states.size() == out[1].face_states.size();
            for (const auto& [c, e] : out[0].geo) same_geo = same_geo && out[1].geo.count(c) && out[1].geo.at(c) == e;
            bool same_states = out[0].face_states == out[1].face_states && out[0].R == out[1].R && out[0].conv == out[1].conv &&
                               out[0].loads == out[1].loads && out[0].power == out[1].power;
            bool same_remap = true;
            for (const auto& [c, u] : out[0].remapped) same_remap = same_remap && out[1].remapped.at(c) == u && out[1].linked.at(c) == out[0].linked.at(c);
            for (const auto& [c, u] : out[1].remapped)   // the wider window's extra cells: untouched
                if (!out[0].remapped.count(c)) same_remap = same_remap && u == U[c] && out[1].linked.at(c) == U[c];
            std::printf("    %s, %s: windows %d x %d at (%d, %d) and %d x %d at (%d, %d); %zu zone cells, %zu residuals: geometry %s, sets %s, "
                        "pass %s, remap %s\n", airfoil ? "airfoil" : "cylinder", viscous ? "no-slip" : "slip", wa.nx, wa.ny, a0, b0, wb.nx, wb.ny,
                        c0, d0, out[0].zone.size(), out[0].R.size(), same_geo ? "same" : "DIFFERENT", same_sets ? "same" : "DIFFERENT",
                        same_states ? "same" : "DIFFERENT", same_remap ? "same" : "DIFFERENT");
            CHECK(same_geo);
            CHECK(same_sets);
            CHECK(same_states);
            CHECK(same_remap);
        }
}

namespace {
// An adaptive run of `name` with the cut-cell wall, its first mesh made (the body band at the finest level), the engine ready.
void amr_cut_setup(Simulation& s, const char* name, std::initializer_list<std::pair<const char*, const char*>> kv) {
    s.setup(params_for(name, kv), false);
    s.initialize_field();
    CHECK(s.cell_engine->cut_ready());
}
}  // namespace

TEST(cellcut_level0_residual_equals_the_uniform_cut_wall) {
    // An adaptive run whose mesh stays at level 0 is on the uniform mesh: on a smooth state its residual with the cut-cell wall (the wall's
    // faces, the band cells' residuals, the sliver links, viscous terms) equals the uniform run's to roundoff (its body forcing makes a copy of
    // the state, rounded through the primitive variables; a uniform run forces the state in place), and so do the loads. Slip cylinder, airfoil with slivers, no-slip cylinder (also first order,
    // where the wall's fit is made for the viscous terms alone).
    struct Case {
        const char* name;
        const char* nx;
        const char* ny;
        const char* viscous;
        const char* reconstruction = "muscl";
    };
    for (const Case& k : {Case{"IBM Flow over Cylinder", "200", "100", "false"}, Case{"IBM Airfoil", "384", "192", "false"},
                          Case{"IBM Flow over Cylinder", "200", "100", "true"}, Case{"IBM Flow over Cylinder", "200", "100", "true", "none"}}) {
        Simulation u, a;
        u.setup(params_for(k.name, {{"ibm_wall", "cut"}, {"nx", k.nx}, {"ny", k.ny}, {"use_mpi", "false"}, {"use_viscous", k.viscous},
                                  {"reconstruction", k.reconstruction}}), false);
        amr_cut_setup(a, k.name, {{"ibm_wall", "cut"}, {"nx", k.nx}, {"ny", k.ny}, {"use_mpi", "false"}, {"use_viscous", k.viscous},
                                  {"reconstruction", k.reconstruction}, {"use_amr", "true"}, {"amr_max_level", "0"}});
        const Mesh& m = u.mesh;
        Field U(static_cast<size_t>(m.num_cells())), Ru, Ra;
        for (int c = 0; c < m.num_cells(); ++c) U[c] = test_state(u.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
        CellMesh& cm = *a.cells;
        for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = U[static_cast<size_t>(m.cell(cm.ci[l], cm.cj[l]))];
        flat_residual(u, U, Ru);
        a.cell_engine->residual(cm, cm.U, Ra);
        const std::vector<double> alpha = flat_alpha(u);
        double big = 0.0, diff = 0.0;
        for (int l = 0; l < cm.num_leaves(); ++l) {
            const int c = m.cell(cm.ci[l], cm.cj[l]);
            if (alpha[static_cast<size_t>(c)] == 0.0) continue;   // the body's cells (reset, no balance)
            for (int q = 0; q < 4; ++q) {
                big = std::max(big, std::abs(Ru[c][q]));
                diff = std::isfinite(Ra[l][q]) ? std::max(diff, std::abs(Ru[c][q] - Ra[l][q])) : HUGE_VAL;
            }
        }
        const std::array<double, 3> lu = u.cell_engine->cut_loads(), la = a.cell_engine->cut_loads();
        const double dl = std::max({std::abs(lu[0] - la[0]), std::abs(lu[1] - la[1]), std::abs(lu[2] - la[2])}) / (std::abs(lu[0]) + std::abs(lu[1]) + 1e-300);
        std::printf("    %s%s: residual difference %.2e of max |R| %.2e; loads %.2e relative\n", k.name, std::string(k.viscous) == "true" ? " (no-slip)" : "",
                    diff / big, big, dl);
        CHECK(diff < 1e-10 * big);
        CHECK(dl < 1e-10);
    }
}

namespace {
// The moving cut-cell wall's parameters: a cylinder (or the airfoil) translating and turning, MUSCL, SSP-RK2, the sides given.
SimParams moving_cut_params(bool airfoil, bool viscous, const char* sides, const char* nx, const char* ny) {
    SimParams sp = airfoil ? airfoil_params({{"ibm_wall", "cut"}, {"nx", nx}, {"ny", ny}})
                           : params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", nx}, {"ny", ny}, {"use_mpi", "false"}});
    sp.bc_xmin = sp.bc_xmax = sp.bc_ymin = sp.bc_ymax = sides;
    sp.use_viscous = viscous;
    sp.mu = 2e-2;
    sp.reconstruction = "muscl";
    sp.time_scheme = "SSP Runge-Kutta 2";
    sp.ibm_vx = 0.3;
    sp.ibm_vy = -0.2;
    sp.ibm_omega = 0.7;
    sp.use_mpi = false;
    return sp;
}
// One move of an adaptive run's wall to `pose` after a residual of its state (the records of one stage of weight 1, length dt).
void amr_cut_move(Simulation& a, const ImmersedBoundary::BodyPose& pose, double dt) {
    CellMesh& cm = *a.cells;
    CellFluxEngine& eng = *a.cell_engine;
    Field R;
    eng.cut_record(true);
    eng.residual(cm, cm.U, R);
    eng.cut_record(false);
    a.amr_body_->geo = pose;
    eng.cut_move(cm, cm.U, dt, {1.0});
}
}  // namespace

TEST(cutcell_wall_does_not_depend_on_the_thread_count) {
    // The 2-D wall's loops over its band cells, cut cells and faces run on several threads from kOmpMinHeavyWork items: with more items than
    // that, 1, 3 and 7 threads give the same residual, wave speed and loads bit for bit. A fixed slip and a moving no-slip cylinder, on the
    // uniform mesh (the fused pass, whose face marks the threads share) and on an adaptive one.
    for (const bool moving : {false, true})
        for (const bool amr : {false, true}) {
            SimParams sp = moving_cut_params(false, moving, moving ? "no_slip" : "wall", amr ? "200" : "800", amr ? "100" : "400");
            if (!moving) sp.ibm_vx = sp.ibm_vy = sp.ibm_omega = 0.0;
            if (amr) {
                sp.use_amr = true;
                sp.amr_max_level = 2;
            }
            Simulation s;
            s.setup(sp, false);
            if (amr) s.initialize_field();
            const CutWall2& w = amr ? *s.cell_engine->cut_wall2() : flat_wall2(s);
            CHECK(static_cast<int>(w.num_cut()) >= kOmpMinHeavyWork);   // (else this test runs the serial loops)
            Field U;
            if (amr) {
                CellMesh& cm = *s.cells;
                for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = test_state(s.fluid, 3.0 * cm.xc(l), 3.0 * cm.yc(l));
                U = cm.U;
            } else {
                U.resize(static_cast<size_t>(s.mesh.num_cells()));
                for (int c = 0; c < s.mesh.num_cells(); ++c) U[static_cast<size_t>(c)] = test_state(s.fluid, 3.0 * s.mesh.xc(c % s.mesh.nx), 3.0 * s.mesh.yc(c / s.mesh.nx));
            }
            Field R1;
            double S1 = 0.0;
            std::array<double, 3> l1{};
            bool same = true;
            for (const int threads : {1, 3, 7}) {
#ifdef _OPENMP
                omp_set_num_threads(threads);
#endif
                Field R;
                const double S = amr ? s.cell_engine->residual(*s.cells, U, R) : flat_residual(s, U, R);
                const std::array<double, 3> l = w.loads();
                if (threads == 1) {
                    R1 = R;
                    S1 = S;
                    l1 = l;
                } else {
                    same = same && R == R1 && S == S1 && l == l1;
                }
            }
#ifdef _OPENMP
            omp_set_num_threads(omp_get_num_procs());
#endif
            std::printf("    %s, %s mesh: %zu cut cells, %zu band cells: 3 and 7 threads %s\n", moving ? "moving no-slip" : "fixed slip",
                        amr ? "adaptive" : "uniform", w.num_cut(), w.num_band(), same ? "same" : "DIFFERENT");
            CHECK(same);
            CHECK(std::abs(l1[0]) > 0.0);
        }
}

TEST(cellcut_moving_wall_level0_move_equals_the_uniform_move) {
    // A moving body's wall in an adaptive run at level 0 (the uniform mesh): one move after a residual (its transpiration given back, its
    // swept volume exchanged, the remap, the links and the redistribution) gives the uniform run's fluid fractions, ghost table and states
    // (to the roundoff of the adaptive run's forced copy), and the loads of the next residual. Cylinder and airfoil, slip and no-slip.
    for (const bool viscous : {false, true})
        for (const bool airfoil : {false, true}) {
            const SimParams sp = moving_cut_params(airfoil, viscous, "wall", airfoil ? "192" : "160", airfoil ? "96" : "80");
            SimParams sa = sp;
            sa.use_amr = true;
            sa.amr_max_level = 0;
            Simulation u, a;
            u.setup(sp, false);
            a.setup(sa, false);
            a.initialize_field();
            CHECK(a.cell_engine->cut_ready());
            const Mesh& m = u.mesh;
            CellMesh& cm = *a.cells;
            Field U(static_cast<size_t>(m.num_cells())), R;
            for (int c = 0; c < m.num_cells(); ++c) U[c] = test_state(u.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
            for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = U[static_cast<size_t>(m.cell(cm.ci[l], cm.cj[l]))];
            const double dt = 0.4 * m.dx;
            const ImmersedBoundary::BodyPose pose = u.prescribed_pose(dt);
            flat_move(u, pose, dt, U);
            const std::vector<double> alpha = flat_alpha(u);
            amr_cut_move(a, pose, dt);
            bool same_alpha = true;
            double worst = 0.0;
            for (int l = 0; l < cm.num_leaves(); ++l) {
                const int c = m.cell(cm.ci[l], cm.cj[l]);
                same_alpha = same_alpha && a.cell_engine->fluid_fraction(cm, l) == alpha[static_cast<size_t>(c)];
                if (alpha[static_cast<size_t>(c)] == 0.0) continue;
                for (int q = 0; q < 4; ++q) worst = std::max(worst, std::abs(U[c][q] - cm.U[l][q]) / (std::abs(U[c][q]) + 1.0));
            }
            const bool same_ghosts = a.cell_engine->ghost_table()->ghost_cell_list() == u.cell_engine->ghost_table()->ghost_cell_list();
            // the loads of a residual at the new pose
            Field Ra;
            flat_residual(u, U, R);
            a.cell_engine->residual(cm, cm.U, Ra);
            const std::array<double, 3> lu = u.cell_engine->cut_loads(), la = a.cell_engine->cut_loads();
            const double dl = std::max({std::abs(lu[0] - la[0]), std::abs(lu[1] - la[1]), std::abs(lu[2] - la[2])}) / (std::abs(lu[0]) + std::abs(lu[1]) + 1e-300);
            std::printf("    %s, %s: fluid fractions %s, ghost table %s, states after the move %.2e, loads %.2e relative\n", airfoil ? "airfoil" : "cylinder",
                        viscous ? "no-slip" : "slip", same_alpha ? "same" : "DIFFERENT", same_ghosts ? "same" : "DIFFERENT", worst, dl);
            CHECK(same_alpha);
            CHECK(same_ghosts);
            CHECK(worst < 1e-12);
            CHECK(dl < 1e-10);
        }
}

TEST(cellcut_tiles_keep_clear_of_a_moving_wall) {
    // The blocks of leaves the sweeps over a uniform mesh take beside a moving cylinder and airfoil: the bits of the whole face list after every
    // move, while the wall's band travels into cells that were in tiles (they are found again then). MUSCL and WENO5-Z, slip and no-slip.
    for (const char* recon : {"muscl", "weno5"})
        for (const bool airfoil : {false, true}) {
            SimParams sa = moving_cut_params(airfoil, airfoil, "wall", airfoil ? "192" : "160", airfoil ? "96" : "80");
            sa.reconstruction = recon;
            sa.use_amr = true;
            sa.amr_max_level = 0;
            Simulation a;
            a.setup(sa, false);
            a.cells->block_rule = BlockRule{};   // a mesh with all faces, as on several ranks: the engine finds the tiles itself
            a.initialize_field();
            CellMesh& cm = *a.cells;
            CellFluxEngine& eng = *a.cell_engine;
            const double h = cm.dx(0);
            int changed = 0, before = -1;
            bool same = true;
            for (int k = 1; k <= 24; ++k) {
                for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = test_state(a.fluid, 3.0 * cm.xc(l), 3.0 * cm.yc(l));
                Field R;
                const double S = eng.residual(cm, cm.U, R);
                int tiled = 0;
                same = same && tiled_levels_equal(eng, cm, R, S, tiled);
                CHECK(tiled > cm.num_leaves() / 4);
                changed += before >= 0 && tiled != before;
                before = tiled;
                amr_cut_move(a, a.prescribed_pose(0.45 * h * k), 0.45 * h);
            }
            std::printf("    %s, %s: %d of %d leaves in tiles, their number changed %d times\n", airfoil ? "airfoil" : "cylinder", recon, before, cm.num_leaves(), changed);
            CHECK(same);
            CHECK(changed > 0);
        }
}

TEST(cellcut_moving_wall_conserves_across_level_jumps) {
    // A moving body's wall on an adaptive mesh with level jumps (two levels below the band): after a move, whatever the state, the residuals
    // weighted by the fluid volumes sum to minus the transpiration's convected part for the mass and to the wall's power minus it for the
    // energy (closed box, slip and no-slip, cylinder and turning airfoil); and in a periodic box a uniform state moving with the body has a
    // zero residual in every leaf.
    for (const bool viscous : {false, true})
        for (const bool airfoil : {false, true}) {
            double closure[2] = {0.0, 0.0}, uniform = 0.0;
            int levels = 0;
            for (const char* sides : {"wall", "periodic"}) {
                const bool box = std::string(sides) == "wall";
                SimParams sa = moving_cut_params(airfoil, viscous, box && viscous ? "no_slip" : sides, airfoil ? "48" : "40", airfoil ? "24" : "20");
                sa.use_amr = true;
                sa.amr_max_level = 2;
                if (!box) sa.ibm_omega = 0.0;   // (a turning wall does not move with a translating gas)
                Simulation a;
                a.setup(sa, false);
                a.initialize_field();
                CHECK(a.cell_engine->cut_ready());
                CellMesh& cm = *a.cells;
                CellFluxEngine& eng = *a.cell_engine;
                const double h = cm.dx(cm.max_level);
                amr_cut_move(a, a.prescribed_pose(0.4 * h), 0.4 * h);
                CHECK(eng.cut_ready());
                Field R;
                if (box) {
                    for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = test_state(a.fluid, 3.0 * cm.xc(l), 3.0 * cm.yc(l));
                    eng.residual(cm, cm.U, R);
                    double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
                    for (int l = 0; l < cm.num_leaves(); ++l) {
                        const double v = cm.volume(l) * eng.fluid_fraction(cm, l);
                        sm += v * R[l][0];
                        se += v * R[l][3];
                        am += std::abs(v * R[l][0]);
                        ae += std::abs(v * R[l][3]);
                    }
                    double cmass = 0.0, cen = 0.0;
                    for (const State& t : eng.cut_wall2()->wall_convected()) {
                        cmass += t[0];
                        cen += t[3];
                    }
                    closure[0] = std::abs(sm + cmass) / am;
                    closure[1] = std::abs(se + cen - eng.cut_wall2()->wall_power()) / ae;
                    for (int l = 0; l < cm.num_leaves(); ++l) levels |= 1 << cm.level[l];
                } else {
                    const State U0 = a.fluid.prim_to_cons({1.3, 0.3, -0.2, 17.0, 0.0});
                    for (State& s : cm.U) s = U0;
                    eng.residual(cm, cm.U, R);
                    for (int l = 0; l < cm.num_leaves(); ++l) {
                        const double f = eng.fluid_fraction(cm, l);
                        if (f > 0.0)
                            for (int q = 0; q < 4; ++q)
                                uniform = std::max(uniform, f * std::abs(R[l][q]) * cm.dx(cm.level[l]) / std::max(1.0, std::abs(U0[q])));
                    }
                }
            }
            std::printf("    %s, %s: closed box mass %.2e, energy minus the work %.2e; uniform state moving with the body %.2e\n",
                        airfoil ? "airfoil" : "cylinder", viscous ? "no-slip" : "slip", closure[0], closure[1], uniform);
            CHECK(levels == 7);   // leaves at levels 0, 1 and 2
            CHECK(closure[0] < 1e-13);
            CHECK(closure[1] < 1e-13);
            CHECK(uniform < 1e-11);
        }
}

TEST(cellcut_moving_wall_after_moves_equals_a_fresh_start_at_the_pose) {
    // A moving body's wall on the adaptive mesh after several moves (its window taken again on the way) against an adaptive run started at the
    // final pose: the same fluid fractions of the finest leaves, ghost table, solid leaves and zone, bit for bit (the tables depend on the
    // pose alone). Cylinder and turning airfoil.
    for (const bool airfoil : {false, true}) {
        SimParams sa = moving_cut_params(airfoil, false, "wall", airfoil ? "48" : "40", airfoil ? "24" : "20");
        sa.use_amr = true;
        sa.amr_max_level = 2;
        Simulation a, b;
        a.setup(sa, false);
        a.initialize_field();
        CellMesh& cm = *a.cells;
        const double h = cm.dx(cm.max_level);
        double t = 0.0;
        int remeshes = 0, windows = 0;
        for (int k = 0; k < 50; ++k) {   // about six finest cells of travel: the band remeshed as the run loop does, the window taken again
            t += 0.45 * h;
            if (!a.cell_engine->cut_band_holds(cm)) {
                a.cell_adaptor->body_changed();
                a.cell_adaptor->remesh(true, false);
                ++remeshes;
            }
            const int i0 = a.cell_engine->cut_wall2()->geometry().i0;
            amr_cut_move(a, a.prescribed_pose(t), 0.45 * h);
            windows += a.cell_engine->cut_wall2()->geometry().i0 != i0 ? 1 : 0;
        }
        std::printf("    %s: %d band remeshes, %d new windows on the way\n", airfoil ? "airfoil" : "cylinder", remeshes, windows);
        if (!airfoil) CHECK(remeshes > 0);   // (the airfoil's refined region covered its travel here)
        CHECK(windows > 0);
        const ImmersedBoundary::BodyPose pose = a.prescribed_pose(t);
        b.setup(sa, false);
        b.amr_body_->geo = pose;
        b.initialize_field();
        const CellFluxEngine &ea = *a.cell_engine, &eb = *b.cell_engine;
        CellMesh& bm = *b.cells;
        const int M = cm.max_level, NX = cm.nx_at(M);
        // per finest cell: the fluid fraction and solid flag of the leaves both meshes hold at the finest level
        int compared = 0;
        bool same_cells = true;
        for (int l = 0; l < cm.num_leaves(); ++l) {
            if (cm.level[l] != M) continue;
            const int k = bm.find(M, cm.ci[l], cm.cj[l]);
            if (k < 0) continue;
            ++compared;
            same_cells = same_cells && ea.fluid_fraction(cm, l) == eb.fluid_fraction(bm, k) && ea.solid()[l] == eb.solid()[k];
        }
        const bool same_ghosts = ea.ghost_table()->ghost_cell_list() == eb.ghost_table()->ghost_cell_list() &&
                                 ea.ghost_table()->referenced_cells() == eb.ghost_table()->referenced_cells();
        const auto zone = [&](const CellFluxEngine& e) {
            std::vector<int> z;
            const CutWall2& w = *e.cut_wall2();
            for (const int c : w.zone()) z.push_back((w.geometry().j0 + c / w.mesh().nx) * NX + (w.geometry().i0 + c % w.mesh().nx));
            return z;
        };
        const bool same_zone = zone(ea) == zone(eb);
        std::printf("    %s: pose (%.4f, %.4f, %.4f) after %.2f finest cells; %d finest leaves compared: cells %s, ghost table %s, zone %s\n",
                    airfoil ? "airfoil" : "cylinder", pose.x, pose.y, pose.angle, t * 0.3 / h, compared, same_cells ? "same" : "DIFFERENT",
                    same_ghosts ? "same" : "DIFFERENT", same_zone ? "same" : "DIFFERENT");
        CHECK(compared > 100);
        CHECK(same_cells);
        CHECK(same_ghosts);
        CHECK(same_zone);
    }
}

TEST(cellcut3d_level0_residual_equals_the_uniform_cut_wall) {
    // An adaptive run whose octree stays at level 0 is on the uniform 3-D mesh: on a smooth state its residual with the cut-cell wall equals
    // the uniform run's to roundoff, and so do the loads. A sphere (z walls; slip and no-slip) and a cylinder extruded along z (periodic z; no-slip z walls).
    struct Case {
        const char* what;
        std::vector<std::pair<const char*, const char*>> kv;
    };
    const std::vector<Case> cases = {
        {"sphere, slip", {{"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"}, {"nx", "32"}, {"ny", "16"}, {"nz", "16"}, {"Lz", "1.0"},
                          {"bc_zmin", "wall"}, {"bc_zmax", "wall"}, {"use_viscous", "false"}}},
        {"sphere, no-slip", {{"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"}, {"nx", "32"}, {"ny", "16"}, {"nz", "16"}, {"Lz", "1.0"},
                             {"bc_zmin", "wall"}, {"bc_zmax", "wall"}, {"use_viscous", "true"}}},
        {"sphere, no-slip, first order", {{"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"}, {"nx", "32"}, {"ny", "16"}, {"nz", "16"},
                                          {"Lz", "1.0"}, {"bc_zmin", "wall"}, {"bc_zmax", "wall"}, {"use_viscous", "true"}, {"reconstruction", "none"}}},
        {"sphere, Smagorinsky and wall model", {{"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"}, {"nx", "32"}, {"ny", "16"}, {"nz", "16"},
                             {"Lz", "1.0"}, {"bc_zmin", "wall"}, {"bc_zmax", "wall"}, {"use_viscous", "true"}, {"use_les", "true"},
                             {"les_model", "smagorinsky"}, {"ibm_wall_model", "equilibrium"}, {"reynolds", "10000"}}},
        {"sphere, WALE", {{"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"}, {"nx", "32"}, {"ny", "16"}, {"nz", "16"}, {"Lz", "1.0"},
                          {"bc_zmin", "wall"}, {"bc_zmax", "wall"}, {"use_viscous", "true"}, {"use_les", "true"}, {"les_model", "wale"}, {"reynolds", "1000"}}},
        {"extruded, periodic z", {{"nx", "100"}, {"ny", "50"}, {"nz", "4"}, {"Lz", "0.08"}, {"bc_zmin", "periodic"}, {"bc_zmax", "periodic"},
                                  {"use_viscous", "false"}}},
        {"extruded, no-slip z walls", {{"nx", "100"}, {"ny", "50"}, {"nz", "4"}, {"Lz", "0.08"}, {"bc_zmin", "no_slip"}, {"bc_zmax", "no_slip"},
                                       {"use_viscous", "true"}}},
    };
    for (const Case& k : cases) {
        const auto params = [&](bool amr) {
            Params pr = baseline_defaults();
            pr.merge(get_test_case("IBM Flow over Cylinder").defaults);
            pr.set("test_case", "IBM Flow over Cylinder");
            pr.set("output_root", tmp_dir().string());
            pr.set("ibm_wall", "cut");
            pr.set("use_mpi", "false");
            for (const auto& [key, val] : k.kv) pr.set(key, val);
            if (amr) {
                pr.set("use_amr", "true");
                pr.set("amr_max_level", "0");
            }
            return SimParams::from(pr);
        };
        Simulation u, a;
        u.setup(params(false), false);
        a.setup(params(true), false);
        a.initialize_field();
        CHECK(a.cell_engine->cut_ready());
        const Mesh& m = u.mesh;
        Field U(static_cast<size_t>(m.num_cells())), Ru, Ra;
        for (int c = 0; c < m.num_cells(); ++c) {
            const int i = c % m.nx, j = (c / m.nx) % m.ny, kk = c / (m.nx * m.ny);
            U[c] = test_state(u.fluid, 3.0 * m.xc(i), 3.0 * m.yc(j));
            U[c][4] = 0.05 * std::sin(2.0 * m.zc(kk)) * U[c][0];   // some z velocity (not for the periodic extruded case: z-uniform there)
            if (std::string(k.what).find("periodic") != std::string::npos) U[c][4] = 0.0;
            U[c][3] += 0.5 * U[c][4] * U[c][4] / U[c][0];
        }
        CellMesh& cm = *a.cells;
        for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = U[static_cast<size_t>(m.cell(cm.ci[l], cm.cj[l], cm.ck[l]))];
        const double Su = flat_residual(u, U, Ru), Sa = a.cell_engine->residual(cm, cm.U, Ra);
        CHECK(std::abs(Su - Sa) < 1e-10 * Su);
        if (u.p.use_les) {   // the wall's samples of the snapshot files
            const SnapshotScalars fu = u.les_scalars_leaves(*u.cell_engine, *u.cells), fa = a.les_scalars_leaves(*a.cell_engine, cm);
            double worst = 0.0, top = 0.0;
            for (const char* key : {"WallMask", "WallShear", "WallShearX", "FrictionVelocity", "MatchingYPlus", "WallModelFallback"})
                for (int l = 0; l < cm.num_leaves(); ++l) {
                    const double x = fu.at(key)[static_cast<size_t>(l)], y = fa.at(key)[static_cast<size_t>(l)];
                    worst = std::max(worst, std::abs(x - y) / (1.0 + std::abs(x)));
                    if (std::string(key) == "WallShear") top = std::max(top, y);
                }
            CHECK(top > 0.0 && worst < 1e-10);
        }
        double big = 0.0, diff = 0.0;
        for (int l = 0; l < cm.num_leaves(); ++l) {
            const int c = m.cell(cm.ci[l], cm.cj[l], cm.ck[l]);
            if (a.cell_engine->fluid_fraction(cm, l) == 0.0) continue;
            for (int q = 0; q < kNVar; ++q) {
                big = std::max(big, std::abs(Ru[c][q]));
                diff = std::isfinite(Ra[l][q]) ? std::max(diff, std::abs(Ru[c][q] - Ra[l][q])) : HUGE_VAL;
            }
        }
        const std::array<double, 3> lu = u.cell_engine->cut_loads(), la = a.cell_engine->cut_loads();
        const double dl = std::max({std::abs(lu[0] - la[0]), std::abs(lu[1] - la[1]), std::abs(lu[2] - la[2])}) / (std::abs(lu[0]) + std::abs(lu[1]) + 1e-300);
        std::printf("    %s: residual difference %.2e of max |R| %.2e; loads %.2e relative\n", k.what, diff / big, big, dl);
        CHECK(diff < 1e-10 * big);
        CHECK(dl < 1e-10);
    }
}

TEST(cellcut3d_wall_keeps_a_gas_at_rest_across_level_jumps) {
    // A gas at rest round the 3-D cut-cell wall on an octree with level jumps (a sphere in a closed box; slip and no-slip): every residual
    // vanishes to roundoff
    for (const char* visc : {"false", "true"}) {
        const char* w = std::string(visc) == "true" ? "no_slip" : "wall";
        Simulation a;
        amr_cut_setup(a, "IBM Flow over Cylinder",
                      {{"ibm_wall", "cut"}, {"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"}, {"nx", "16"}, {"ny", "8"}, {"nz", "8"},
                       {"Lz", "1.0"}, {"use_mpi", "false"}, {"use_viscous", visc}, {"use_amr", "true"}, {"amr_max_level", "2"}, {"bc_xmin", w},
                       {"bc_xmax", w}, {"bc_ymin", w}, {"bc_ymax", w}, {"bc_zmin", w}, {"bc_zmax", w}});
        CellMesh& cm = *a.cells;
        const State rest = a.fluid.prim_to_cons({1.0, 0.0, 0.0, 100.0, 0.0});
        for (State& s : cm.U) s = rest;
        Field R;
        a.cell_engine->residual(cm, cm.U, R);
        double worst = 0.0;
        int levels[3] = {0, 0, 0};
        for (int l = 0; l < cm.num_leaves(); ++l) {
            ++levels[cm.level[l]];
            if (a.cell_engine->fluid_fraction(cm, l) == 0.0) continue;
            for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(R[l][q]));
        }
        std::printf("    %s: %d / %d / %d leaves at levels 0 / 1 / 2, worst residual at rest %.2e\n", std::string(visc) == "true" ? "no-slip" : "slip",
                    levels[0], levels[1], levels[2], worst);
        CHECK(levels[0] > 0 && levels[2] > 0);
        CHECK(worst < 1e-9);
    }
}

TEST(cellcut3d_closed_box_residual_conserves_mass_and_energy) {
    // A sphere in a closed box on an octree with the cut-cell wall: for any state the residuals of mass and energy weighted by the fluid
    // volumes of the leaves sum to zero, slip and no-slip
    for (const char* visc : {"false", "true"}) {
        const char* w = std::string(visc) == "true" ? "no_slip" : "wall";
        Simulation a;
        amr_cut_setup(a, "IBM Flow over Cylinder",
                      {{"ibm_wall", "cut"}, {"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"}, {"nx", "16"}, {"ny", "8"}, {"nz", "8"},
                       {"Lz", "1.0"}, {"use_mpi", "false"}, {"use_viscous", visc}, {"use_amr", "true"}, {"amr_max_level", "2"}, {"bc_xmin", w},
                       {"bc_xmax", w}, {"bc_ymin", w}, {"bc_ymax", w}, {"bc_zmin", w}, {"bc_zmax", w}});
        CellMesh& cm = *a.cells;
        for (int l = 0; l < cm.num_leaves(); ++l) {
            State u = test_state(a.fluid, 3.0 * cm.xc(l), 3.0 * cm.yc(l));
            u[4] = 0.1 * std::sin(3.0 * cm.zc(l)) * u[0];
            u[3] += 0.5 * u[4] * u[4] / u[0];
            cm.U[static_cast<size_t>(l)] = u;
        }
        Field R;
        a.cell_engine->residual(cm, cm.U, R);
        double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
        for (int l = 0; l < cm.num_leaves(); ++l) {
            const double v = cm.volume(l) * a.cell_engine->fluid_fraction(cm, l);
            sm += v * R[l][0];
            se += v * R[l][3];
            am += std::abs(v * R[l][0]);
            ae += std::abs(v * R[l][3]);
        }
        std::printf("    %s: sum of the fluid-volume weighted residuals: mass %.2e, energy %.2e (of the sums of their magnitudes)\n",
                    std::string(visc) == "true" ? "no-slip" : "slip", std::abs(sm) / am, std::abs(se) / ae);
        CHECK(std::abs(sm) < 1e-13 * am);
        CHECK(std::abs(se) < 1e-13 * ae);
    }
}

TEST(cellcut_wall_keeps_a_gas_at_rest_across_level_jumps) {
    // A gas at rest round the cut-cell wall on an adaptive mesh in a closed box (the body band at the finest level, coarser leaves away
    // from it): every residual vanishes to roundoff, slip and no-slip
    for (const char* visc : {"false", "true"}) {
        const char* w = std::string(visc) == "true" ? "no_slip" : "wall";
        Simulation a;
        amr_cut_setup(a, "IBM Flow over Cylinder",
                      {{"ibm_wall", "cut"}, {"nx", "50"}, {"ny", "25"}, {"use_mpi", "false"}, {"use_viscous", visc}, {"use_amr", "true"}, {"amr_max_level", "2"},
                       {"bc_xmin", w}, {"bc_xmax", w}, {"bc_ymin", w}, {"bc_ymax", w}});
        CellMesh& cm = *a.cells;
        const State rest = a.fluid.prim_to_cons({1.0, 0.0, 0.0, 100.0, 0.0});
        for (State& s : cm.U) s = rest;
        Field R;
        a.cell_engine->residual(cm, cm.U, R);
        double worst = 0.0;
        int levels[3] = {0, 0, 0};
        for (int l = 0; l < cm.num_leaves(); ++l) {
            ++levels[cm.level[l]];
            if (a.cell_engine->fluid_fraction(cm, l) == 0.0) continue;
            for (int q = 0; q < 4; ++q) worst = std::max(worst, std::abs(R[l][q]));
        }
        std::printf("    %s: %d / %d / %d leaves at levels 0 / 1 / 2, worst residual at rest %.2e\n", std::string(visc) == "true" ? "no-slip" : "slip",
                    levels[0], levels[1], levels[2], worst);
        CHECK(levels[0] > 0 && levels[2] > 0);
        CHECK(worst < 1e-9);
    }
}

TEST(cellcut_closed_box_residual_conserves_mass_and_energy) {
    // A closed box on an adaptive mesh with the cut-cell wall: for any state the residuals of mass and energy weighted by the fluid volumes
    // of the leaves sum to zero (every face flux enters two cells, the static wall carries neither), slip and no-slip
    for (const char* visc : {"false", "true"}) {
        Simulation a;
        amr_cut_setup(a, "IBM Flow over Cylinder",
                      {{"ibm_wall", "cut"}, {"nx", "50"}, {"ny", "25"}, {"use_mpi", "false"}, {"use_viscous", visc}, {"use_amr", "true"}, {"amr_max_level", "2"},
                       {"bc_xmin", std::string(visc) == "true" ? "no_slip" : "wall"}, {"bc_xmax", std::string(visc) == "true" ? "no_slip" : "wall"},
                       {"bc_ymin", std::string(visc) == "true" ? "no_slip" : "wall"}, {"bc_ymax", std::string(visc) == "true" ? "no_slip" : "wall"}});
        CellMesh& cm = *a.cells;
        for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = test_state(a.fluid, 3.0 * cm.xc(l), 3.0 * cm.yc(l));
        Field R;
        a.cell_engine->residual(cm, cm.U, R);
        double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
        for (int l = 0; l < cm.num_leaves(); ++l) {
            const double v = cm.volume(l) * a.cell_engine->fluid_fraction(cm, l);
            sm += v * R[l][0];
            se += v * R[l][3];
            am += std::abs(v * R[l][0]);
            ae += std::abs(v * R[l][3]);
        }
        std::printf("    %s: sum of the fluid-volume weighted residuals: mass %.2e, energy %.2e (of the sums of their magnitudes)\n",
                    std::string(visc) == "true" ? "no-slip" : "slip", std::abs(sm) / am, std::abs(se) / ae);
        CHECK(std::abs(sm) < 1e-13 * am);
        CHECK(std::abs(se) < 1e-13 * ae);
    }
}

TEST(cutcell_moving_wall_window_and_mask_follow_the_body) {
    // A moving body's wall on the uniform mesh lives on a window with slack round the body (cut_move_window), taken again when the body's own
    // window leaves it; the mask and the ghost table change only at the solid cells of the two poses. Over moves that cross several windows the
    // window holds the body's, its fluid fractions are the whole mesh's geometry's, and the mask and the ghost table equal those built again on
    // the whole mesh (rebuild_with_mask) bit for bit. Cylinder and turning airfoil.
    for (const bool airfoil : {false, true}) {
        Simulation s;
        s.setup(moving_cut_params(airfoil, false, "wall", airfoil ? "192" : "160", airfoil ? "96" : "80"), false);
        const Mesh& m = s.mesh;
        Field U(static_cast<size_t>(m.num_cells()));
        for (int c = 0; c < m.num_cells(); ++c) U[c] = test_state(s.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
        ImmersedBoundary::BodyPose pose = s.prescribed_pose(0.0);
        int windows = 1, prev_i0 = flat_wall2(s).geometry().i0, prev_j0 = flat_wall2(s).geometry().j0;
        bool holds = true, same_alpha = true, same_mask = true, same_ghosts = true;
        for (int step = 0; step < 14; ++step) {
            pose.x += 0.45 * m.dx;
            pose.y -= 0.2 * m.dy;
            if (airfoil) pose.angle += 0.03 * std::min(m.dx, m.dy) / s.ibm->rotation_reach();
            flat_move(s, pose, 0.45 * m.dx, U);
            const CutGeometry& g = flat_wall2(s).geometry();
            const ImmersedBoundary& body = *s.cell_engine->ghost_table();
            if (g.i0 != prev_i0 || g.j0 != prev_j0) {
                ++windows;
                prev_i0 = g.i0;
                prev_j0 = g.j0;
            }
            const Polygon2D poly = body.boundary_polygon(std::min(m.dx, m.dy));
            int a0 = 0, b0 = 0;
            const Mesh need = cut_window(m, poly, a0, b0);
            const Mesh& w = flat_wall2(s).mesh();
            holds = holds && a0 >= g.i0 && b0 >= g.j0 && a0 + need.nx <= g.i0 + w.nx && b0 + need.ny <= g.j0 + w.ny;
            const CutGeometry whole = build_cut_geometry(m, poly);
            const std::vector<double> alpha = flat_alpha(s);
            std::vector<char> mask(static_cast<size_t>(m.num_cells()), 0), solid(mask);
            for (int l = 0; l < s.cells->num_leaves(); ++l) solid[flat_cell(s, l)] = s.cell_engine->solid()[static_cast<size_t>(l)];
            for (int c = 0; c < m.num_cells(); ++c) {
                mask[c] = whole.alpha[c] == 0.0 ? 1 : 0;
                same_alpha = same_alpha && whole.alpha[c] == alpha[static_cast<size_t>(c)];
            }
            same_mask = same_mask && mask == solid;
            ImmersedBoundary ref = s.ibm_factory(m);
            ref.enable_ghost_cells(m, true, false);
            ref.rebuild_with_mask(m, mask);
            same_ghosts = same_ghosts && ref.ghost_cell_list() == body.ghost_cell_list() && ref.ghost_ratios() == body.ghost_ratios() &&
                          ref.ghost_reads() == body.ghost_reads() && ref.ghost_fallback_count() == body.ghost_fallback_count();
        }
        std::printf("    %s: %d windows over 14 moves, window holds the body %s, fluid fractions %s, mask %s, ghost table %s\n",
                    airfoil ? "airfoil" : "cylinder", windows, holds ? "yes" : "NO", same_alpha ? "same" : "DIFFERENT", same_mask ? "same" : "DIFFERENT",
                    same_ghosts ? "same" : "DIFFERENT");
        CHECK(windows >= 2);
        CHECK(holds);
        CHECK(same_alpha);
        CHECK(same_mask);
        CHECK(same_ghosts);
    }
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
        flat_residual(s, U, R);
        const std::vector<double> alpha = flat_alpha(s);
        double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const double a = alpha[static_cast<size_t>(c)];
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

TEST(cutcell_remap_of_a_moving_body_conserves_and_leaves_the_other_cells_alone) {
    // ibm_wall = cut, a moving body: the states remapped from one pose of a circle to the next keep the fluid's mass, momentum and energy to
    // roundoff, give every cell of the new fluid a physical state, and leave every cell away from the moving wall bit for bit
    const Mesh m = generate_cartesian_mesh(1.0, 1.0, 50, 50);
    const EOS eos = EOS::ideal(1.4);
    const double h = m.dx, area = m.cell_area();
    const double shifts[][2] = {{0.3, 0.0}, {0.0, -0.45}, {0.35, 0.2}, {-0.49, 0.49}};
    int covered = 0, uncovered = 0;
    for (const auto& sh : shifts) {
        const CutGeometry a = build_cut_geometry(m, circle_polygon(0.503, 0.497, 0.21));
        const CutGeometry b = build_cut_geometry(m, circle_polygon(0.503 + sh[0] * h, 0.497 + sh[1] * h, 0.21));
        Field U(static_cast<size_t>(m.num_cells()));
        for (int c = 0; c < m.num_cells(); ++c) U[c] = test_state(eos, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
        Field V = U;
        const CutRemapCount cnt = cut_remap(m, a, b, V);
        covered += cnt.covered;
        uncovered += cnt.uncovered;
        double worst = 0.0;
        for (int q = 0; q < 4; ++q) {
            double s0 = 0.0, s1 = 0.0, mag = 0.0;
            for (int c = 0; c < m.num_cells(); ++c) {
                s0 += a.alpha[c] * area * U[c][q];
                s1 += b.alpha[c] * area * V[c][q];
                mag += a.alpha[c] * area * std::abs(U[c][q]);
            }
            worst = std::max(worst, std::abs(s1 - s0) / mag);
        }
        int moved = 0, bad = 0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const int i = c % m.nx, j = c / m.nx;
            bool near = false;   // a cell whose 3 x 3 block saw its fluid change
            for (int dj = -1; dj <= 1; ++dj)
                for (int di = -1; di <= 1; ++di) {
                    const int ii = i + di, jj = j + dj;
                    if (ii >= 0 && ii < m.nx && jj >= 0 && jj < m.ny && a.alpha[m.cell(ii, jj)] != b.alpha[m.cell(ii, jj)]) near = true;
                }
            if (!near && V[c] != U[c]) ++moved;
            if (b.alpha[c] > 0.0) {
                const State W = eos.cons_to_prim(V[c]);
                if (!(W[0] > 0.0 && W[3] > 0.0) || !std::isfinite(W[1]) || !std::isfinite(W[2])) ++bad;
            }
        }
        std::printf("    shift (%.2f, %.2f) cells: %d changed, %d covered, %d uncovered; worst inventory change %.1e, cells away from the wall "
                    "changed %d, unphysical %d\n", sh[0], sh[1], cnt.changed, cnt.covered, cnt.uncovered, worst, moved, bad);
        CHECK(worst < 1e-14);
        CHECK(moved == 0);
        CHECK(bad == 0);
    }
    CHECK(covered > 0);
    CHECK(uncovered > 0);
}

TEST(cutcell_moving_wall_keeps_the_mass_and_does_its_work_on_the_energy) {
    // ibm_wall = cut, a body on a prescribed path (translating and turning) in a closed box: whatever the state, the residuals weighted by
    // the fluid volumes sum to zero for the mass and to the wall's power (the work of its pressure, and with use_viscous its shear) for the
    // energy; also for an airfoil, whose rotation moves its wall along its normal
    for (const bool viscous : {false, true})
        for (const bool airfoil : {false, true}) {
            SimParams sp = airfoil ? airfoil_params({{"ibm_wall", "cut"}, {"nx", "192"}, {"ny", "96"}})
                                   : params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"}});
            sp.bc_xmin = sp.bc_xmax = sp.bc_ymin = sp.bc_ymax = viscous ? "no_slip" : "wall";
            sp.use_viscous = viscous;
            sp.mu = 2e-2;
            sp.reconstruction = "muscl";
            sp.time_scheme = "SSP Runge-Kutta 2";
            sp.ibm_vx = 0.3;
            sp.ibm_vy = -0.2;
            sp.ibm_omega = 0.7;
            Simulation s;
            s.setup(sp, false);
            const Mesh& m = s.mesh;
            ImmersedBoundary::BodyPose pose;   // a pose a little away from the start, with the velocities of the motion
            pose.x = 0.3 * m.dx;
            pose.y = -0.2 * m.dy;
            pose.angle = airfoil ? 0.1 * m.dx / s.ibm->rotation_reach() : 0.0;
            pose.u = 0.3;
            pose.v = -0.2;
            pose.omega = 0.7;
            flat_place(s, pose);
            Field U(static_cast<size_t>(m.num_cells())), R;
            for (int c = 0; c < m.num_cells(); ++c) U[c] = test_state(s.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
            flat_residual(s, U, R);
            const std::vector<double> alpha = flat_alpha(s);
            double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
            for (int c = 0; c < m.num_cells(); ++c) {
                const double a = alpha[static_cast<size_t>(c)] * m.cell_area();
                sm += a * R[c][0];
                se += a * R[c][3];
                am += a * std::abs(R[c][0]);
                ae += a * std::abs(R[c][3]);
            }
            // the frozen wall's transpiration takes its convected part out (given back by the remap)
            double cm = 0.0, ce = 0.0;
            for (const State& t : flat_wall2(s).wall_convected()) {
                cm += t[0];
                ce += t[3];
            }
            const double P = flat_wall2(s).wall_power();
            std::printf("    %s, %s: mass residuals plus the convected part %.2e of their magnitudes, energy minus the wall's power %.2e "
                        "(power %.3e)\n", airfoil ? "airfoil" : "cylinder", viscous ? "no-slip" : "slip", std::abs(sm + cm) / am,
                        std::abs(se + ce - P) / ae, P);
            CHECK(std::abs(sm + cm) < 1e-13 * am);
            CHECK(std::abs(se + ce - P) < 1e-13 * ae);
            CHECK(P != 0.0);
            CHECK(cm != 0.0);
        }
}

TEST(cutcell_moving_wall_keeps_a_uniform_state_moving_with_the_body) {
    // ibm_wall = cut, a body translating with the gas: the frozen wall's transpiration makes the residual of the uniform state zero in every
    // cell (the fits, the wall pressure and the wetted faces of the cut cells included), slip and no-slip, cylinder and airfoil
    for (const bool viscous : {false, true})
        for (const bool airfoil : {false, true}) {
            SimParams sp = airfoil ? airfoil_params({{"ibm_wall", "cut"}, {"nx", "192"}, {"ny", "96"}})
                                   : params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"}});
            sp.bc_xmin = sp.bc_xmax = sp.bc_ymin = sp.bc_ymax = "periodic";
            sp.use_viscous = viscous;
            sp.mu = 2e-2;
            sp.reconstruction = "muscl";
            sp.time_scheme = "SSP Runge-Kutta 2";
            sp.ibm_vx = 0.3;
            sp.ibm_vy = -0.2;
            Simulation s;
            s.setup(sp, false);
            const Mesh& m = s.mesh;
            ImmersedBoundary::BodyPose pose;
            pose.x = 0.3 * m.dx;
            pose.y = -0.2 * m.dy;
            pose.u = 0.3;
            pose.v = -0.2;
            flat_place(s, pose);
            const State U0 = s.fluid.prim_to_cons({1.3, 0.3, -0.2, 17.0, 0.0});
            Field U(static_cast<size_t>(m.num_cells()), U0), R;
            flat_residual(s, U, R);
            const std::vector<double> alpha = flat_alpha(s);
            double worst = 0.0;
            for (int c = 0; c < m.num_cells(); ++c)
                if (alpha[static_cast<size_t>(c)] > 0.0)
                    for (int q = 0; q < 4; ++q)   // the rate of the cell's amount per unit area and per cell (alpha R h), against the state
                        worst = std::max(worst, alpha[static_cast<size_t>(c)] * std::abs(R[c][q]) * m.dx / std::max(1.0, std::abs(U0[q])));
            std::printf("    %s, %s: largest residual of the uniform state %.2e\n", airfoil ? "airfoil" : "cylinder", viscous ? "no-slip" : "slip",
                        worst);
            CHECK(worst < 1e-11);
        }
}

TEST(cutcell_moving_wall_speed_bound_sees_the_speed_relative_to_the_wall) {
    // gas at rest and a wall moving at U along x is, to the wall, a fixed body in gas at -U: the largest speed of the time step is the same
    // (the cut cells count the speed relative to the wall). U is above the sound speed, so the cut cells with half their volume set it
    for (const bool viscous : {false, true}) {
        double S[2];
        for (const bool moving : {false, true}) {
            SimParams sp = params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "80"}, {"ny", "40"}, {"use_mpi", "false"}});
            sp.bc_xmin = sp.bc_xmax = sp.bc_ymin = sp.bc_ymax = "periodic";
            sp.use_viscous = viscous;
            sp.mu = 1e-2;
            sp.reconstruction = "muscl";
            sp.time_scheme = "SSP Runge-Kutta 2";
            sp.ibm_vx = moving ? 3.0 : 0.0;
            sp.ibm_vy = 0.0;
            Simulation s;
            s.setup(sp, false);
            const State U0 = s.fluid.prim_to_cons({1.0, moving ? 0.0 : -3.0, 0.0, 1.0, 0.0});
            Field U(static_cast<size_t>(s.mesh.num_cells()), U0), R;
            S[moving] = flat_residual(s, U, R);
        }
        std::printf("    %s: fixed %.12g, moving %.12g\n", viscous ? "no-slip" : "slip", S[0], S[1]);
        CHECK(std::abs(S[1] - S[0]) < 1e-12 * S[0]);
    }
}

TEST(cutcell_tiles_round_the_wall_equal_the_face_list_bit_for_bit) {
    // The cut-cell wall in 2-D: the residual and wave speed of a uniform run, its regular leaves in tiles, are those of the face list on a mesh
    // with every face bit for bit (MUSCL with the viscous wall, WENO5-Z with and without viscosity; 1, 3, 7 threads), whatever the thread count
    struct Run {
        const char* recon;
        const char* visc;
        const char* scheme;
    };
    for (const Run run : {Run{"muscl", "true", "SSP Runge-Kutta 2"}, Run{"weno5", "false", "SSP Runge-Kutta 3"}, Run{"weno5", "true", "SSP Runge-Kutta 3"}}) {
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"},
                                                       {"use_viscous", run.visc}, {"reconstruction", run.recon}, {"time_scheme", run.scheme}}),
                false);
        const Mesh& m = s.mesh;
        Field U(static_cast<size_t>(m.num_cells()));
        for (int c = 0; c < m.num_cells(); ++c) {   // a smooth flow with gradients everywhere
            const double x = m.xc(c % m.nx), y = m.yc(c / m.nx);
            U[static_cast<size_t>(c)] =
                s.fluid.prim_to_cons({1.0 + 0.2 * std::sin(3.0 * x + y), 0.4 + 0.2 * std::cos(2.0 * y), 0.3 * std::sin(x - y), 10.0 + std::cos(x + 2.0 * y), 0.0});
        }
        Field Rref;
        double Sref = 0.0;
        bool same = true, given = false;
        for (const int threads : {1, 3, 7}) {
#ifdef _OPENMP
            omp_set_num_threads(threads);
#else
            (void)threads;
#endif
            Field Rf, Rt;
            const double Sf = flat_residual(s, U, Rf);
            given = given || s.cell_engine->tiled_leaves(*s.cells, 0) > 0;
            const double St = flat_faces(s, U, Rt);
            if (Rref.empty()) {
                Rref = Rt;
                Sref = St;
            }
            same = same && Sf == St && St == Sref && Rf.size() == Rt.size() && Rt.size() == Rref.size();
            for (size_t c = 0; same && c < Rf.size(); ++c)
                for (int q = 0; q < kNVar; ++q) same = same && Rf[c][q] == Rt[c][q] && Rt[c][q] == Rref[c][q];
        }
#ifdef _OPENMP
        omp_set_num_threads(omp_get_num_procs());
#endif
        std::printf("    %s%s: tiles == face list %s\n", run.recon, run.visc[0] == 't' ? " (viscous)" : "", same ? "yes" : "NO");
        CHECK(same);
        CHECK(given);
    }
}

TEST(cutcell3d_tiles_round_the_wall_equal_the_face_list_bit_for_bit) {
    // The same in 3-D (a sphere with the viscous wall and MUSCL, an extruded cylinder on a periodic z axis with WENO5-Z, a sphere with WENO5-Z; 1, 3, 7
    // threads)
    struct Run {
        const char* name;
        std::vector<std::pair<std::string, std::string>> sets;
    };
    const std::vector<std::pair<std::string, std::string>> sphere = {{"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"}, {"nx", "48"},
                                                                     {"ny", "24"},          {"nz", "16"},     {"Lz", "1.0"},        {"bc_zmin", "wall"},
                                                                     {"bc_zmax", "wall"}};
    std::vector<Run> runs = {{"sphere, MUSCL (viscous)", sphere}, {"sphere, WENO5-Z", sphere},
                             {"extruded, periodic z, WENO5-Z",
                              {{"nx", "60"}, {"ny", "30"}, {"nz", "16"}, {"Lz", "0.64"}, {"bc_zmin", "periodic"}, {"bc_zmax", "periodic"}, {"use_viscous", "false"},
                               {"reconstruction", "weno5"}, {"time_scheme", "SSP Runge-Kutta 3"}}}};
    runs[0].sets.push_back({"reconstruction", "muscl"});
    runs[1].sets.insert(runs[1].sets.end(), {{"use_viscous", "false"}, {"reconstruction", "weno5"}, {"time_scheme", "SSP Runge-Kutta 3"}});
    for (Run& run : runs) {
        run.sets.insert(run.sets.end(), {{"ibm_wall", "cut"}, {"use_mpi", "false"}});
        Params pr = baseline_defaults();   // (params_for with a list built at run time)
        pr.merge(get_test_case("IBM Flow over Cylinder").defaults);
        pr.set("test_case", "IBM Flow over Cylinder");
        pr.set("output_root", tmp_dir().string());
        for (const auto& e : run.sets) pr.set(e.first, e.second);
        Simulation s;
        s.setup(SimParams::from(pr), false);
        const Mesh& m = s.mesh;
        Field U(static_cast<size_t>(m.num_cells()));
        for (int c = 0; c < m.num_cells(); ++c) {   // a smooth flow with gradients everywhere
            const double x = m.xc(c % m.nx), y = m.yc((c / m.nx) % m.ny), z = m.zc(c / (m.nx * m.ny));
            U[static_cast<size_t>(c)] = s.fluid.prim_to_cons({1.0 + 0.2 * std::sin(3.0 * x + y + z), 0.4 + 0.2 * std::cos(2.0 * y), 0.3 * std::sin(x - y),
                                                              10.0 + std::cos(x + 2.0 * y - z), 0.1 * std::sin(2.0 * z + x)});
        }
        Field Rref;
        double Sref = 0.0;
        bool same = true, given = false;
        for (const int threads : {1, 3, 7}) {
#ifdef _OPENMP
            omp_set_num_threads(threads);
#else
            (void)threads;
#endif
            Field Rf, Rt;
            const double Sf = flat_residual(s, U, Rf);
            given = given || s.cell_engine->tiled_leaves(*s.cells, 0) > 0;
            const double St = flat_faces(s, U, Rt);
            if (Rref.empty()) {
                Rref = Rt;
                Sref = St;
            }
            same = same && Sf == St && St == Sref && Rf.size() == Rt.size() && Rt.size() == Rref.size();
            for (size_t c = 0; same && c < Rf.size(); ++c)
                for (int q = 0; q < kNVar; ++q) same = same && Rf[c][q] == Rt[c][q] && Rt[c][q] == Rref[c][q];
        }
#ifdef _OPENMP
        omp_set_num_threads(omp_get_num_procs());
#endif
        std::printf("    %s: tiles == face list %s\n", run.name, same ? "yes" : "NO");
        CHECK(same);
        CHECK(given);
    }
}

TEST(cutcell_the_inside_of_a_body_does_not_count) {
    // A leaf without fluid has a zero residual, and what the leaves deep inside a body hold (here a gas 1000 times hotter than the flow's, which
    // would set the time step) changes no bit of the other leaves' residual nor the speed bound: on a uniform mesh with and without tiles, and on
    // an adaptive one, level by level and as a whole; inviscid and viscous, MUSCL and WENO5-Z.
    for (const char* recon : {"muscl", "weno5"})
        for (const char* visc : {"false", "true"})
            for (const int levels : {0, 1}) {
                Simulation s;
                s.setup(params_for("IBM Flow over Cylinder", {{"nx", levels ? "80" : "160"}, {"ny", levels ? "40" : "80"}, {"ibm_radius", "0.3"}, {"use_mpi", "false"}, {"use_viscous", visc},
                                                               {"reconstruction", recon}, {"time_scheme", "SSP Runge-Kutta 3"}, {"use_amr", levels ? "true" : "false"}, {"amr_max_level", levels ? "1" : "0"}}),
                        false);
                s.initialize_field();
                const CellMesh& m = *s.cells;
                CellFluxEngine& eng = *s.cell_engine;
                CHECK(eng.cut_ready());
                const double h = m.dx(m.max_level), cx = s.p.ibm_cx, cy = s.p.ibm_cy;
                Field U[2];
                int deep = 0;
                for (int hot = 0; hot < 2; ++hot)
                    for (int c = 0; c < m.num_leaves(); ++c) {
                        const bool in = std::hypot(m.xc(c) - cx, m.yc(c) - cy) < 0.3 - 6.0 * h;   // (the ghost values reach less deep)
                        deep += hot && in;
                        U[hot].push_back(hot && in ? s.fluid.prim_to_cons({0.01, 0.0, 0.0, 100.0, 0.0}) : test_state(s.fluid, 3.0 * m.xc(c), 3.0 * m.yc(c)));
                    }
                const auto passes = [&](const Field& W, bool tiles, std::vector<Field>& R) {   // per level, and with all faces the whole residual
                    eng.use_tiles = tiles;
                    double speed = 0.0;
                    eng.force_state(m, W);
                    R.resize(static_cast<size_t>(m.max_level) + 1);
                    for (int l = 0; l <= m.max_level; ++l) speed = std::max(speed, eng.compute_level_fluxes(m, W, l, &R[static_cast<size_t>(l)]));
                    for (int l = 0; l <= m.max_level; ++l) eng.gather_level(m, l, false, R[static_cast<size_t>(l)]);   // (a coarse leaf reads the fluxes of the finer level)
                    eng.use_tiles = true;
                    return speed;
                };
                bool same = true, zero = true;
                for (const bool tiles : {true, false}) {
                    if (!tiles && m.block_rule.on()) continue;   // (such a mesh has no faces inside its blocks)
                    std::vector<Field> R[2];
                    const double a = passes(U[0], tiles, R[0]), b = passes(U[1], tiles, R[1]);
                    same = same && a == b && R[0] == R[1];
                    for (int l = 0; l <= m.max_level; ++l)
                        for (int c = m.level_begin[l]; c < m.level_begin[l + 1]; ++c)
                            if (eng.solid()[static_cast<size_t>(c)]) zero = zero && R[0][static_cast<size_t>(l)][static_cast<size_t>(c - m.level_begin[l])] == State{};
                }
                Field R[2];
                const double a = eng.residual(m, U[0], R[0]), b = eng.residual(m, U[1], R[1]);
                same = same && a == b && R[0] == R[1];
                std::printf("    %s, %s, %d levels: %d of %d leaves deep inside, the others do not see them: %s\n", recon, visc[0] == 't' ? "viscous" : "inviscid", levels + 1, deep, m.num_leaves(), same ? "yes" : "NO");
                CHECK(deep > 20);
                CHECK(same);
                CHECK(zero);
            }
}

TEST(cutcell_positivity_fallback_with_every_cell_flagged_is_the_first_order_scheme) {
    // positivity_fallback on the cut wall: with every cell flagged, WENO5-Z gives the residual of the first-order scheme bit for bit (the
    // regular faces and the band's sides of its faces take the cell values, the wall state is the cell's own), round a cylinder and a sphere
    for (const bool sphere : {false, true}) {
        const auto make = [&](const char* recon, bool fallback) {
            SimParams sp = params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"ibm_shape", sphere ? "Sphere" : "Cylinder"}, {"ibm_radius", "0.1013"},
                                                              {"ibm_cz", "0.2037"}, {"nx", "120"}, {"ny", "60"}, {"nz", sphere ? "12" : "1"}, {"Lz", "0.4"},
                                                              {"use_mpi", "false"}, {"use_viscous", "false"}, {"reconstruction", recon},
                                                              {"time_scheme", "SSP Runge-Kutta 3"}});
            sp.bc_xmin = sp.bc_xmax = sp.bc_ymin = sp.bc_ymax = sp.bc_zmin = sp.bc_zmax = "periodic";
            sp.positivity_fallback = fallback;
            auto s = std::make_unique<Simulation>();
            s->setup(sp, false);
            return s;
        };
        auto hi = make("weno5", true), lo = make("none", false);
        const Mesh& m = hi->mesh;
        Field U(static_cast<size_t>(m.num_cells()));
        for (int c = 0; c < m.num_cells(); ++c) {   // a smooth state with gradients everywhere
            const int r = c % (m.nx * m.ny);
            const double x = m.xc(r % m.nx), y = m.yc(r / m.nx), z = m.zc(c / (m.nx * m.ny));
            U[static_cast<size_t>(c)] = hi->fluid.prim_to_cons({1.0 + 0.2 * std::sin(3.0 * x + y), 0.4 * std::cos(2.0 * y), 0.3 * std::sin(x - z),
                                                               10.0 + std::cos(x + 2.0 * z), sphere ? 0.2 * std::cos(x + y) : 0.0});
        }
        Field Rh, Rl, Rq;
        flat_residual(*hi, U, Rq);
        hi->cell_engine->fallback_flags.assign(static_cast<size_t>(m.num_cells()), 1);
        hi->cell_engine->fallback_on = true;
        flat_residual(*hi, U, Rh);
        hi->cell_engine->fallback_on = false;
        flat_residual(*lo, U, Rl);
        const std::vector<double> alpha = flat_alpha(*hi);
        long long differ = 0, moved = 0;
        for (int c = 0; c < m.num_cells(); ++c) {
            if (alpha[static_cast<size_t>(c)] == 0.0) continue;
            differ += Rh[static_cast<size_t>(c)] != Rl[static_cast<size_t>(c)] ? 1 : 0;
            moved += Rq[static_cast<size_t>(c)] != Rl[static_cast<size_t>(c)] ? 1 : 0;
        }
        std::printf("    %s: %lld fluid cells differ from the first-order residual with every cell flagged (%lld without flags)\n",
                    sphere ? "sphere" : "cylinder", differ, moved);
        CHECK(differ == 0);
        CHECK(moved > 0);   // (the flags made the difference)
        CHECK(hi->cell_engine->cut_first_order() > 0);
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
        flat_residual(s, U, R);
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
    // the sphere (a triangulated surface clipped to the cells)
    for (const char* visc : {"false", "true"}) {
        Simulation s;
        s.setup(params_for("IBM Flow over Cylinder", {{"use_viscous", visc}, {"ibm_wall", "cut"}, {"ibm_shape", "Sphere"}, {"ibm_radius", "0.1013"},
                                                       {"ibm_cz", "0.2037"}, {"nx", "160"}, {"ny", "80"}, {"nz", "16"}, {"Lz", "0.4"},
                                                       {"bc_zmin", "wall"}, {"bc_zmax", "wall"}, {"use_mpi", "false"}, {"reconstruction", "muscl"},
                                                       {"time_scheme", "SSP Runge-Kutta 2"}}),
                false);
        Field U(static_cast<size_t>(s.mesh.num_cells()), s.fluid.prim_to_cons({1.0, 0.0, 0.0, 100.0, 0.0})), R;
        flat_residual(s, U, R);
        const Mesh& m = s.mesh;
        // the fluid cells (those of the body are refilled from the ghost rule and reset, not part of the balance)
        const CutGeometry3 gg = build_cut_geometry3(m, sphere_tri_mesh(1.0, 1.0, 0.2037, 0.1013, 0.25 * m.dx));
        double worst = 0.0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const int r = c % (m.nx * m.ny);
            if (gg.solid[static_cast<size_t>(c)] || std::abs(m.xc(r % m.nx) - 1.0) > 0.45 || std::abs(m.yc(r / m.nx) - 1.0) > 0.3) continue;
            for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(R[c][q]));
        }
        std::printf("    Sphere%s: worst residual at rest round the body %.3e\n", visc[0] == 't' ? " (no-slip)" : "", worst);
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
        flat_residual(s, U, R);
        Field Us = U;
        flat_post_stage(s, Us);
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

namespace {

// a cube [c - a, c + a]^3 as 12 triangles (outward), turned by the rotation R about its centre
TriMesh cube_mesh(double cx, double cy, double cz, double a, const double (*R)[3]) {
    TriMesh b;
    for (int k = 0; k < 8; ++k) {
        const double p[3] = {(k & 1) ? a : -a, (k & 2) ? a : -a, (k & 4) ? a : -a};
        b.v.push_back({cx + R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2], cy + R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2],
                       cz + R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2]});
    }
    const int q[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
    for (const auto& f : q) {
        b.t.push_back({f[0], f[1], f[2]});
        b.t.push_back({f[0], f[2], f[3]});
    }
    for (auto& t : b.t) {   // each triangle counter-clockwise seen from outside
        const auto &p0 = b.v[static_cast<size_t>(t[0])], &p1 = b.v[static_cast<size_t>(t[1])], &p2 = b.v[static_cast<size_t>(t[2])];
        const double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]}, e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const double nrm[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double out = nrm[0] * (p0[0] - cx) + nrm[1] * (p0[1] - cy) + nrm[2] * (p0[2] - cz);
        if (out < 0.0) std::swap(t[1], t[2]);
    }
    return b;
}

}  // namespace

TEST(cutcell3d_triangulated_bodies_close_and_keep_their_volume) {
    // the geometry of closed triangulated bodies, the cases where planes meet vertices, edges and faces: a cube lying on grid planes, the
    // same cube turned, a sphere centred on a node and one off the nodes. The fluid volume is the domain's minus the polyhedron's (its own
    // volume), the body's centroid comes back from the fluid's first moments, the wall vectors of a body inside the domain sum to zero and
    // every cut cell closes
    const Mesh m = generate_cartesian_mesh_3d(2.0, 2.0, 2.0, 40, 40, 40);
    const double I3[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const double c1 = std::cos(0.37), s1 = std::sin(0.37), c2 = std::cos(0.91), s2 = std::sin(0.91);
    const double Rt[3][3] = {{c1 * c2, -s1, c1 * s2}, {s1 * c2, c1, s1 * s2}, {-s2, 0.0, c2}};
    struct Body {
        const char* name;
        TriMesh b;
        double cx, cy, cz;
    };
    const Body bodies[] = {{"cube on the grid planes", cube_mesh(1.0, 1.0, 1.0, 0.5, I3), 1.0, 1.0, 1.0},
                           {"turned cube", cube_mesh(1.013, 0.987, 1.004, 0.41, Rt), 1.013, 0.987, 1.004},
                           {"sphere on a node", sphere_tri_mesh(1.0, 1.0, 1.0, 0.3, m.dx / 4.0), 1.0, 1.0, 1.0},
                           {"sphere off the nodes", sphere_tri_mesh(1.0123, 0.9871, 1.0049, 0.3, m.dx / 4.0), 1.0123, 0.9871, 1.0049}};
    for (const Body& bd : bodies) {
        const CutGeometry3 g = build_cut_geometry3(m, bd.b);
        const double V = m.cell_volume(), vb = tri_mesh_volume(bd.b);
        double vs = 0.0, mx = 0.0, my = 0.0, mz = 0.0, wsum[3] = {0.0, 0.0, 0.0}, worst = 0.0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const double a = g.alpha_of(c);
            const int i = c % m.nx, j = (c / m.nx) % m.ny, k = c / (m.nx * m.ny);
            const int kc = g.cut_index(c);
            const double x = kc >= 0 ? g.centroid[static_cast<size_t>(kc)][0] : m.xc(i), y = kc >= 0 ? g.centroid[static_cast<size_t>(kc)][1] : m.yc(j),
                         z = kc >= 0 ? g.centroid[static_cast<size_t>(kc)][2] : m.zc(k);
            vs += (1.0 - a) * V;
            mx += a * V * (x - 1.0);
            my += a * V * (y - 1.0);
            mz += a * V * (z - 1.0);
        }
        for (size_t k = 0; k < g.cut.size(); ++k)
            for (int q = 0; q < 3; ++q) wsum[q] += g.wall_vec[k][static_cast<size_t>(q)];
        for (const double d : cut_closure_defects3(m, g)) worst = std::max(worst, d);
        // the body's first moment about (1, 1, 1): minus the fluid's (the domain's is zero)
        const double bx = 1.0 - mx / vb, by = 1.0 - my / vb, bz = 1.0 - mz / vb;
        const double cerr = std::max({std::abs(bx - bd.cx), std::abs(by - bd.cy), std::abs(bz - bd.cz)});
        const double wnorm = std::sqrt(wsum[0] * wsum[0] + wsum[1] * wsum[1] + wsum[2] * wsum[2]);
        std::printf("    %s: %zu triangles, %zu cut cells; solid volume %.12f vs %.12f (rel %.1e), centroid off by %.1e, sum of wall vectors %.1e, "
                    "worst closure %.1e\n", bd.name, bd.b.t.size(), g.cut.size(), vs, vb, std::abs(vs / vb - 1.0), cerr, wnorm, worst);
        CHECK(std::abs(vs / vb - 1.0) < 1e-10);
        CHECK(cerr < 1e-10);
        CHECK(wnorm < 1e-13);
        CHECK(worst < 1e-15);
    }
    // a slice: the node-centred sphere's slice by the grid plane through its centre, against the circle (the facets lie inside it)
    const TriMesh sph = sphere_tri_mesh(1.0, 1.0, 1.0, 0.3, m.dx / 4.0);
    const double sa = tri_mesh_slice_area(sph, 2, 1.0), circle = std::acos(-1.0) * 0.09;
    std::printf("    sphere's middle slice %.6f, circle %.6f (rel %.1e)\n", sa, circle, sa / circle - 1.0);
    CHECK(sa > 0.0 && sa < circle && sa > 0.998 * circle);
}

TEST(cutcell3d_wall_on_a_window_equals_the_wall_on_the_whole_mesh) {
    // The 3-D wall on a window of the mesh round the body (the adaptive mesh's finest level uses one) against the wall on the whole mesh: a
    // sphere (the window inside the mesh) and a cylinder extruded along periodic z (the window spans z). The same cut cells, fractions, walls,
    // centroids and merge roots bit for bit, the same band, small cells and links, and the same redistributed states
    const EOS eos = EOS::ideal(1.4);
    const RiemannSolver rs(eos, RiemannType::HLLC, 0.2);
    for (const bool sphere : {true, false}) {
        const double cx = 1.03, cy = 0.97, cz = 1.01, r = 0.37;
        const Mesh m = sphere ? generate_cartesian_mesh_3d(2.0, 2.0, 2.0, 40, 40, 40) : generate_cartesian_mesh_3d(2.0, 2.0, 0.4, 40, 40, 8);
        CutGeometry3 g, gw;
        Mesh w;
        if (sphere) {
            const TriMesh tm = sphere_tri_mesh(cx, cy, cz, r, 0.25 * m.dx);
            const double lo[3] = {cx - r, cy - r, cz - r}, hi[3] = {cx + r, cy + r, cz + r};
            std::array<int, 6> win{};
            w = cut_window3(m, lo, hi, false, win);
            g = build_cut_geometry3(m, tm);
            gw = build_cut_geometry3(m, tm, &win);
        } else {
            const Mesh layer = generate_cartesian_mesh(m.Lx, m.Ly, m.nx, m.ny, m.x0, m.y0);
            const Polygon2D poly = circle_polygon(cx, cy, r);
            int i0 = 0, j0 = 0;
            const Mesh lw = cut_window(layer, poly, i0, j0);
            const double lo[3] = {cx - r, cy - r, m.z0}, hi[3] = {cx + r, cy + r, m.z0 + m.Lz};
            std::array<int, 6> win{};
            w = cut_window3(m, lo, hi, true, win);
            CHECK(win[0] == i0 && win[1] == j0 && w.nx == lw.nx && w.ny == lw.ny && win[2] == 0 && w.nz == m.nz);
            g = extrude_cut_geometry(m, build_cut_geometry(layer, poly));
            gw = extrude_cut_geometry(w, build_cut_geometry(lw, poly, i0, j0));
        }
        CHECK(w.nx < m.nx && w.ny < m.ny && (sphere ? w.nz < m.nz : w.nz == m.nz));
        const auto global = [&](int c) {
            return m.cell(gw.i0 + c % w.nx, gw.j0 + (c / w.nx) % w.ny, gw.k0 + c / (w.nx * w.ny));
        };
        bool same = gw.cut.size() == g.cut.size();
        for (size_t k = 0; same && k < g.cut.size(); ++k)
            same = global(gw.cut[k]) == g.cut[k] && global(gw.root[k]) == g.root[k] && gw.alpha[k] == g.alpha[k] && gw.beta[k] == g.beta[k] &&
                   gw.wall_vec[k] == g.wall_vec[k] && gw.wall_mid[k] == g.wall_mid[k] && gw.centroid[k] == g.centroid[k] && gw.moment[k] == g.moment[k];
        CHECK(same);
        // the walls
        const ImmersedBoundary body(m, sphere ? "Sphere" : "Cylinder", r, cx, cy, 1.0, 1.0, cz);
        CutWall3::Options o;
        o.sphere = sphere;
        o.radius = r;
        o.cx = cx;
        o.cy = cy;
        o.domain[0] = m.nx;
        o.domain[1] = m.ny;
        o.domain[2] = m.nz;
        o.zper = !sphere;
        CutWall3 whole(m, g, body, eos, rs, o), win(w, gw, body, eos, rs, o);
        CHECK(whole.num_band() == win.num_band() && whole.num_small() == win.num_small() && whole.link_groups().size() == win.link_groups().size() &&
              whole.zone().size() == win.zone().size());
        // a jittered state on both zones (by the cell of the mesh), then a stage's redistribution
        const auto state_of = [&](int gc) {
            const int i = gc % m.nx, j = (gc / m.nx) % m.ny;
            State u = test_state(eos, 3.0 * m.xc(i), 3.0 * m.yc(j));
            for (int q = 0; q < 4; ++q) u[q] *= 1.0 + 0.1 * std::sin(1.7 * gc + q);
            return u;
        };
        for (size_t t = 0; t < whole.zone().size(); ++t) whole.states()[t] = state_of(whole.zone()[t]);
        for (size_t t = 0; t < win.zone().size(); ++t) win.states()[t] = state_of(global(win.zone()[t]));
        whole.post_stage();
        win.post_stage();
        double worst = 0.0;
        for (size_t t = 0; t < win.zone().size(); ++t) {
            const State& a = win.states()[t];
            const State& b = whole.states()[static_cast<size_t>(whole.slot(global(win.zone()[t])))];
            for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(a[q] - b[q]));
        }
        std::printf("    %s: window %d x %d x %d of %d x %d x %d, %zu cut cells, %zu small, redistributed states differ by %.1e\n",
                    sphere ? "sphere" : "extruded cylinder", w.nx, w.ny, w.nz, m.nx, m.ny, m.nz, win.num_cut(), win.num_small(), worst);
        CHECK(worst == 0.0);
        // a rank's share of the redistribution (post_stage with `keep`): the kept cells are the whole pass's, bit for bit, for a slab, a
        // scatter of cells and a single cell
        int kept_total = 0;
        for (int pattern = 0; pattern < 3; ++pattern) {
            CutWall3 part(m, g, body, eos, rs, o);
            for (size_t t = 0; t < part.zone().size(); ++t) part.states()[t] = state_of(part.zone()[t]);
            const int one = whole.touched_cells().empty() ? -1 : whole.touched_cells()[whole.touched_cells().size() / 2];
            const auto keep = [&](int c) {
                return pattern == 0 ? m.xc(c % m.nx) < cx : pattern == 1 ? c % 3 == 0 : c == one;
            };
            part.post_stage(keep);
            bool same_kept = true;
            int kept = 0;
            for (size_t t = 0; t < part.zone().size(); ++t) {
                const int c = part.zone()[t];
                if (!keep(c)) continue;
                ++kept;
                same_kept = same_kept && std::memcmp(part.states()[t].data(), whole.states()[static_cast<size_t>(whole.slot(c))].data(), sizeof(State)) == 0;
            }
            CHECK(same_kept);
            kept_total += kept;
        }
        CHECK(kept_total > 0);
    }
}

TEST(cutcell_redistribution_in_a_narrow_slot_does_not_follow_the_rounding_of_the_coordinates) {
    // A block with a slot that leans and opens a little, narrower than a cell: two small cells beside each other in it share with each other, so their
    // neighbourhoods are the same and their centroids the same point but for rounding. Such a pair says nothing about a slope: the same block
    // on a mesh with another origin (other rounding) must give the same states.
    Simulation s;
    s.setup(params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"},
                                                   {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}}),
            false);
    const std::array<std::pair<int, double>, 4> slots = {{{4, 0.1}, {5, 0.1}, {3, 0.2}, {4, 0.2}}};   // its place and width, and how far it opens (cells)
    for (const auto& [t, open] : slots) {
        Field first;
        double worst = 0.0;
        for (const double origin : {0.0, 0.7, 1.3, 3.1}) {
            const Mesh m = generate_cartesian_mesh(1.0, 1.0, 24, 24, origin, origin);
            const double h = m.dx, w = 0.1 + 0.02 * t, x0 = (12.0 - w * (0.02 + 0.021 * t)) * h, x1 = x0 + 1.3 * w * h;
            const double corners[8][2] = {{0.2011, 0.2011}, {0.8011, 0.2011}, {0.8011, 0.6511}, {x1 + (1.5 + open) * h, 0.6511},
                                          {x1, 0.4033},     {x0, 0.4033},     {x0 + 1.5 * h, 0.6511}, {0.2011, 0.6511}};
            Polygon2D block;
            for (const auto& q : corners) block.pts.push_back({q[0] + origin, q[1] + origin});
            const auto g = std::make_shared<const CutGeometry>(build_cut_geometry(m, block));
            CutWall2 wall(m, g, *s.ibm, s.fluid, s.riemann, s.cell_physics.cut_options);
            Field U(static_cast<size_t>(m.num_cells()));
            for (int c = 0; c < m.num_cells(); ++c) {
                const int i = c % m.nx, j = c / m.nx;
                U[c] = s.fluid.prim_to_cons({1.0 + 0.1 * std::sin(1.7 * i + 0.9 * j), 0.2 * std::sin(1.1 * i), 0.3 * std::cos(0.8 * j), 1.0 + 0.1 * std::cos(1.3 * i - j), 0.0});
            }
            wall.redistribute(U);
            if (first.empty()) first = U;
            for (int c = 0; c < m.num_cells(); ++c)
                for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(U[c][q] - first[c][q]));
        }
        std::printf("    slot %d, opening %.1f: states differ by at most %.2e\n", t, open, worst);
        CHECK(worst < 1e-9);
    }
}

TEST(cutcell_redistribution_keeps_a_no_slip_profile_that_vanishes_at_the_wall) {
    // The 2-D wall's redistribution on the state of the 3-D test below (an in-plane momentum along a flat wall, linear in the distance
    // from it and zero on it): reproduced at every cell it touches next to that wall
    const Mesh m = generate_cartesian_mesh(1.0, 1.0, 24, 24);
    Simulation s;
    s.setup(params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"},
                                                   {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}}),
            false);
    for (const double fluid : {0.15, 0.25, 0.35, 0.40, 0.45, 0.48}) {
        const double xw = (12.0 + fluid) * m.dx;
        Polygon2D slab;   // (a block, three cells from the sides: its other walls are not the one tested)
        slab.pts = {{xw, 0.1501}, {0.8501, 0.1501}, {0.8501, 0.8501}, {xw, 0.8501}};
        const auto gsh = std::make_shared<const CutGeometry>(build_cut_geometry(m, slab));
        CutWall2 wall(m, gsh, *s.ibm, s.fluid, s.riemann, s.cell_physics.cut_options);
        CHECK(wall.num_small() > 0);
        Field U(static_cast<size_t>(m.num_cells()));
        for (int c = 0; c < m.num_cells(); ++c) {
            const int k = gsh->cut_index(c);
            const double x = k >= 0 ? gsh->centroid[k][0] : m.xc(c % m.nx);
            U[c] = s.fluid.prim_to_cons({1.0, 0.0, 0.7 * (xw - x), 1.0, 0.0});
        }
        const Field U0 = U;
        wall.redistribute(U);
        double worst = 0.0;
        int tested = 0;
        for (const int c : wall.touched()) {
            if (std::abs(m.xc(c % m.nx) - xw) > 2.5 * m.dx || std::abs(m.yc(c / m.nx) - 0.5) > 0.25) continue;
            ++tested;
            worst = std::max(worst, std::abs(U[c][kMom[1]] - U0[c][kMom[1]]));
        }
        std::printf("    fluid fraction %.2f: %zu small cells, %d cells tested, momentum profile changed by at most %.2e\n", fluid, wall.num_small(),
                    tested, worst);
        CHECK(tested > 5);
        CHECK(worst < 1e-12);
        // the cells the wall cuts at 0.6 of their velocity: the slope must not give this error back whole (a fit through one row of cells does)
        const auto beside = [&](int c) { return gsh->cut_index(c) >= 0 && std::abs(m.xc(c % m.nx) - xw) < m.dx && std::abs(m.yc(c / m.nx) - 0.5) < 0.25; };
        U = U0;
        for (int c = 0; c < m.num_cells(); ++c)
            if (gsh->cut_index(c) >= 0) U[c] = s.fluid.prim_to_cons({1.0, 0.0, 0.6 * U0[c][kMom[1]], 1.0, 0.0});
        wall.redistribute(U);
        double left = 0.0;
        for (int c = 0; c < m.num_cells(); ++c)
            if (beside(c)) left = std::max(left, std::abs(U[c][kMom[1]] / U0[c][kMom[1]] - 1.0) / 0.4);
        std::printf("    fluid fraction %.2f: %.3f of an error of the cut cells left\n", fluid, left);
        CHECK(left < 1.0 - 0.5 * (0.5 - fluid));   // (at half a cell of fluid it is no longer redistributed)
    }
}

TEST(cutcell3d_redistribution_keeps_a_no_slip_profile_that_vanishes_at_the_wall) {
    // A flat wall across the grid (z periodic) cutting its row of cells to fluid fractions 0.15 .. 0.48 (small cells, redistributed), and a
    // momentum along the wall that is linear in the distance from it and zero on it. The wall's zero momentum is a value of the limiter's
    // range, so the redistribution reproduces this state at every cell it touches (the cells' states alone leave the wall side outside
    // the range: the slope of the limited reconstruction was zero there, a first-order cut)
    const EOS eos = EOS::ideal(1.4);
    const RiemannSolver rs(eos, RiemannType::HLLC, 0.2);
    const Mesh m = generate_cartesian_mesh_3d(1.0, 1.0, 0.2, 24, 24, 4);
    const Mesh layer = generate_cartesian_mesh(m.Lx, m.Ly, m.nx, m.ny, m.x0, m.y0);
    for (const double fluid : {0.15, 0.25, 0.35, 0.40, 0.45, 0.48}) {
        const double xw = (12.0 + fluid) * m.dx;
        Polygon2D slab;
        slab.pts = {{xw, 0.1501}, {0.8501, 0.1501}, {0.8501, 0.8501}, {xw, 0.8501}};   // (a block, three cells from the sides)
        const CutGeometry3 g = extrude_cut_geometry(m, build_cut_geometry(layer, slab));
        const ImmersedBoundary body(m, "Cylinder", 0.1, 0.5, 0.5, 1.0, 1.0, 0.1);
        CutWall3::Options o;
        o.radius = 0.1;
        o.cx = 0.5;
        o.cy = 0.5;
        o.domain[0] = m.nx;
        o.domain[1] = m.ny;
        o.domain[2] = m.nz;
        o.zper = true;
        o.viscous = true;   // no-slip
        CutWall3 wall(m, g, body, eos, rs, o);
        CHECK(wall.num_small() > 0);
        const double slope = 0.7;
        const auto state_at = [&](double x) { return eos.prim_to_cons({1.0, 0.0, slope * (xw - x), 1.0, 0.0}); };
        std::vector<State> ref(wall.zone().size());
        for (size_t t = 0; t < wall.zone().size(); ++t) {
            const int c = wall.zone()[t];
            double x = m.xc(c % m.nx);
            for (size_t k = 0; k < g.cut.size(); ++k)
                if (g.cut[k] == c) x = g.centroid[k][0];   // a cut cell's average sits at its fluid centroid
            ref[t] = state_at(x);
            wall.states()[t] = ref[t];
        }
        wall.post_stage();
        double worst = 0.0;
        int tested = 0;
        for (const int c : wall.touched_cells()) {
            // (the cells of the tested wall: away from the block's other walls, where this profile does not vanish)
            if (std::abs(m.xc(c % m.nx) - xw) > 2.5 * m.dx || std::abs(m.yc((c / m.nx) % m.ny) - 0.5) > 0.25) continue;
            ++tested;
            worst = std::max(worst, std::abs(wall.states()[static_cast<size_t>(wall.slot(c))][kMom[1]] - ref[static_cast<size_t>(wall.slot(c))][kMom[1]]));
        }
        std::printf("    fluid fraction %.2f: %zu small cells, %d cells tested, momentum profile changed by at most %.2e\n", fluid, wall.num_small(),
                    tested, worst);
        CHECK(tested > 20);
        CHECK(worst < 1e-12);
        // the cells the wall cuts at 0.6 of their velocity: the slope must not give this error back whole (a fit through one row of cells does)
        for (size_t t = 0; t < wall.zone().size(); ++t)
            wall.states()[t] = g.cut_index(wall.zone()[t]) >= 0 ? eos.prim_to_cons({1.0, 0.0, 0.6 * ref[t][kMom[1]], 1.0, 0.0}) : ref[t];
        wall.post_stage();
        double left = 0.0;
        for (const int c : wall.touched_cells()) {
            if (g.cut_index(c) < 0 || std::abs(m.xc(c % m.nx) - xw) > m.dx || std::abs(m.yc((c / m.nx) % m.ny) - 0.5) > 0.25) continue;
            const size_t t = static_cast<size_t>(wall.slot(c));
            left = std::max(left, std::abs(wall.states()[t][kMom[1]] / ref[t][kMom[1]] - 1.0) / 0.4);
        }
        std::printf("    fluid fraction %.2f: %.3f of an error of the cut cells left\n", fluid, left);
        CHECK(left < 1.0 - 0.5 * (0.5 - fluid));   // (at half a cell of fluid it is no longer redistributed)
    }
}

TEST(cutcell_two_slivers_of_one_root_keep_the_viscous_wall_finite) {
    // A square duct in a solid frame whose walls run just off grid lines: at each inner corner the corner cell and the slivers beside it
    // are one control volume, at one position, so a face between two of them must carry no viscous flux (its gradient has no length to
    // divide by: it was 0 / 0). Fluid fraction of the cells along the x walls 0.04, along the y walls 0.2 and 0.04; 2-D and 3-D
    const double L = 2.5, h = L / 64, o0 = 5.45 * h, o1 = L - o0, chord = o1 - o0;
    for (const double fy : {0.2, 0.04}) {
        const double x0 = (15 - 0.04) * h, x1 = L - x0, y0 = (15 - fy) * h, y1 = L - y0;
        const fs::path file = tmp_dir() / "sliver_duct.dat";
        {
            std::ofstream out(file);
            out.precision(17);
            const double pts[][2] = {{o0, o0}, {o1, o0}, {o1, o1}, {o0, o1}, {o0, 1.25}, {x0, 1.25},
                                     {x0, y1}, {x1, y1}, {x1, y0}, {x0, y0}, {x0, 1.25}, {o0, 1.25}};
            for (const auto& q : pts) out << q[0] << ' ' << q[1] << '\n';
        }
        const auto text = [](double v) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.17g", v);
            return std::string(buf);
        };
        const std::string dat = file.generic_string(), ch = text(chord), cx = text(o0 + 0.25 * chord), cy = text(o0);
        for (const char* nz : {"1", "4"}) {
            Simulation s;
            s.setup(params_for("Lid Driven Cavity", {{"use_ibm", "true"}, {"ibm_shape", "Airfoil"}, {"ibm_file", dat.c_str()},
                                                     {"ibm_chord", ch.c_str()}, {"ibm_cx", cx.c_str()}, {"ibm_cy", cy.c_str()},
                                                     {"Lx", "2.5"}, {"Ly", "2.5"}, {"nx", "64"}, {"ny", "64"}, {"nz", nz}, {"Lz", "0.15625"},
                                                     {"mu", "0.1"}, {"bc_xmin", "wall"}, {"bc_xmax", "wall"}, {"bc_ymin", "wall"},
                                                     {"bc_ymax", "wall"}, {"bc_zmin", "periodic"}, {"bc_zmax", "periodic"},
                                                     {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}, {"use_mpi", "false"}}),
                    false);
            const Mesh& m = s.mesh;
            Field U(static_cast<size_t>(m.num_cells()), s.fluid.prim_to_cons({1.0, 0.0, 0.0, 1.0, 0.0})), R;
            flat_residual(s, U, R);
            size_t bad = 0;
            for (const State& r : R)
                for (const double v : r) bad += std::isfinite(v) ? 0 : 1;
            std::printf("    x walls 0.04, y walls %.2f, nz = %s: %zu residual entries not finite\n", fy, nz, bad);
            CHECK(bad == 0);
        }
    }
}

TEST(cutcell3d_remap_of_a_moving_sphere_conserves_and_leaves_the_other_cells_alone) {
    // ibm_wall = cut, a moving sphere: the remap between two poses keeps every inventory to roundoff, gives the new fluid physical states and
    // leaves every cell away from the moving wall bit for bit
    const Mesh m = generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 24, 24, 24);
    const EOS eos = EOS::ideal(1.4);
    const double h = m.dx, vol = m.cell_volume();
    const double shifts[][3] = {{0.3, 0.0, 0.0}, {0.0, -0.45, 0.2}, {-0.35, 0.25, -0.4}};
    int covered = 0, uncovered = 0;
    for (const auto& sh : shifts) {
        const CutGeometry3 a = build_cut_geometry3(m, sphere_tri_mesh(0.503, 0.497, 0.501, 0.23, 0.25 * h));
        const CutGeometry3 b = build_cut_geometry3(m, sphere_tri_mesh(0.503 + sh[0] * h, 0.497 + sh[1] * h, 0.501 + sh[2] * h, 0.23, 0.25 * h));
        Field U(static_cast<size_t>(m.num_cells()));
        for (int c = 0; c < m.num_cells(); ++c) {
            const int i = c % m.nx, j = (c / m.nx) % m.ny, k = c / (m.nx * m.ny);
            State s = test_state(eos, 3.0 * m.xc(i) + m.zc(k), 3.0 * m.yc(j));
            s[4] = 0.1 * s[0] * std::sin(2.0 * m.zc(k));
            U[c] = s;
        }
        Field V = U;
        const CutRemapCount cnt = cut_remap3(m, a, b, V);
        covered += cnt.covered;
        uncovered += cnt.uncovered;
        double worst = 0.0;
        for (int q = 0; q < kNVar; ++q) {
            double s0 = 0.0, s1 = 0.0, mag = 0.0;
            for (int c = 0; c < m.num_cells(); ++c) {
                s0 += a.alpha_of(c) * vol * U[c][q];
                s1 += b.alpha_of(c) * vol * V[c][q];
                mag += a.alpha_of(c) * vol * std::abs(U[c][q]);
            }
            worst = std::max(worst, std::abs(s1 - s0) / mag);
        }
        int moved = 0, bad = 0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const int i = c % m.nx, j = (c / m.nx) % m.ny, k = c / (m.nx * m.ny);
            bool near = false;
            for (int dk = -1; dk <= 1; ++dk)
                for (int dj = -1; dj <= 1; ++dj)
                    for (int di = -1; di <= 1; ++di) {
                        const int ii = i + di, jj = j + dj, kk = k + dk;
                        if (ii >= 0 && ii < m.nx && jj >= 0 && jj < m.ny && kk >= 0 && kk < m.nz &&
                            a.alpha_of(m.cell(ii, jj, kk)) != b.alpha_of(m.cell(ii, jj, kk)))
                            near = true;
                    }
            if (!near && V[c] != U[c]) ++moved;
            if (b.alpha_of(c) > 0.0) {
                const State W = eos.cons_to_prim(V[c]);
                if (!(W[0] > 0.0 && W[3] > 0.0) || !std::isfinite(W[1]) || !std::isfinite(W[4])) ++bad;
            }
        }
        std::printf("    shift (%.2f, %.2f, %.2f) cells: %d changed, %d covered, %d uncovered; worst inventory change %.1e, cells away from the "
                    "wall changed %d, unphysical %d\n", sh[0], sh[1], sh[2], cnt.changed, cnt.covered, cnt.uncovered, worst, moved, bad);
        CHECK(worst < 1e-14);
        CHECK(moved == 0);
        CHECK(bad == 0);
    }
    CHECK(covered > 0);
    CHECK(uncovered > 0);
}

namespace {
// A sphere of radius 0.3 at (1, 1, 0.5) in the 4 x 2 x 1 box, 64 x 32 x 16 cells, on a prescribed path (translation and a spin about a tilted
// axis), its wall moved a little away from the start with the velocities of the motion
SimParams moving_sphere_params(bool viscous, bool spin, const char* bc) {
    SimParams sp = params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"},
                                                         {"nx", "64"}, {"ny", "32"}, {"nz", "16"}, {"Lz", "1.0"}, {"use_mpi", "false"}});
    sp.bc_xmin = sp.bc_xmax = sp.bc_ymin = sp.bc_ymax = sp.bc_zmin = sp.bc_zmax = bc;
    sp.use_viscous = viscous;
    sp.mu = 2e-2;
    sp.reconstruction = "muscl";
    sp.time_scheme = "SSP Runge-Kutta 2";
    sp.ibm_vx = 0.3;
    sp.ibm_vy = -0.2;
    sp.ibm_vz = 0.1;
    if (spin) {
        sp.ibm_omega_x = 0.4;
        sp.ibm_omega_y = -0.3;
        sp.ibm_omega = 0.5;
    }
    return sp;
}
void move_the_sphere(Simulation& s, bool spin) {
    const Mesh& m = s.mesh;
    ImmersedBoundary::BodyPose pose;
    pose.x = 0.3 * m.dx;
    pose.y = -0.2 * m.dy;
    pose.z = 0.1 * m.dz;
    pose.u = 0.3;
    pose.v = -0.2;
    pose.w = 0.1;
    if (spin) {
        pose.omega_x = 0.4;
        pose.omega_y = -0.3;
        pose.omega = 0.5;
    }
    flat_place(s, pose);
}
}  // namespace

TEST(cutcell3d_equilibrium_shear_matches_adiabatic_profiles) {
    // Independent adaptive integration of the inverse transformation in y+.
    const double speed[] = {0.01, 1, 5, 10};
    const double ref[] = {1.2335245093e-6, 0.002205477662, 0.01274013024, 0.01556477219};
    for (int i = 0; i < 4; ++i) {
        const double tau = CutWall3::equilibrium_shear(speed[i], 1, 1, 1, 1e-4, 3.5, 0.72);
        CHECK_NEAR(tau, ref[i], 1.e-4 * ref[i]);
    }
    CHECK(CutWall3::equilibrium_shear(0, 1, 1, 1, 1e-4, 3.5, 0.72) == 0.0);
    CHECK_NEAR(CutWall3::equilibrium_shear(1.e-8, 0.5, 1, 1, 1, 3.5, 0.72), 2.e-8, 1.e-18);
}

TEST(cutcell3d_equilibrium_shear_table_matches_the_shooting_solve) {
    // speed = h = 1 and rho = 1: T sets the recovery ratio beta and mu the matching Reynolds number re
    const double cp = 3.5, pr = 0.72, rise = std::cbrt(pr) / (2.0 * cp);
    double worst = 0.0;
    unsigned seed = 12345;
    const auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (seed >> 8) / 16777216.0;
    };
    for (int k = 0; k < 1000; ++k) {
        // the last 100: the table's upper corner, where the interpolation error is largest
        const double re = k < 900 ? std::exp(std::log(1.0001e-5) + (std::log(9.999e6) - std::log(1.0001e-5)) * next()) : 5.e6 + 4.999e6 * next();
        const double beta = k < 900 ? 1.e-6 + 0.4999 * next() : 0.45 + 0.0499 * next();
        const double T = rise * (1.0 - beta) / beta, mu = (1.0 - beta) / re;
        const double table = CutWall3::equilibrium_shear(1, 1, 1, T, mu, cp, pr);
        const double solve = CutWall3::equilibrium_shear_direct(1, 1, 1, T, mu, cp, pr);
        worst = std::max(worst, std::abs(table / solve - 1.0));
    }
    CHECK(worst < 2.e-5);
    // outside the table (beta above 0.5: the solve itself; re below 1e-5: the laminar shear)
    CHECK(CutWall3::equilibrium_shear(10, 1, 1, 1, 1e-4, cp, pr) == CutWall3::equilibrium_shear_direct(10, 1, 1, 1, 1e-4, cp, pr));
    CHECK(CutWall3::equilibrium_shear(1e-7, 1, 1, 1, 0.1, cp, pr) == 0.1 * 1e-7);
}

TEST(cutcell3d_moving_sphere_keeps_the_mass_and_does_its_work_on_the_energy) {
    // a translating and spinning sphere in a closed box: whatever the state, the residuals weighted by the fluid volumes sum to minus the
    // transpiration's convected part for the mass, and to the wall's power minus it for the energy (slip and no-slip)
    Field molecular;
    double molecular_power = 0.0;
    for (int mode : {0, 1, 2, 3}) {
        const bool viscous = mode != 0;
        Simulation s;
        auto sp = moving_sphere_params(viscous, true, viscous ? "no_slip" : "wall");
        sp.use_les = mode >= 2;
        if (mode == 3) sp.ibm_wall_model = "equilibrium";
        s.setup(sp, false);
        move_the_sphere(s, true);
        const Mesh& m = s.mesh;
        Field U(static_cast<size_t>(m.num_cells())), R;
        for (int c = 0; c < m.num_cells(); ++c) {
            const int i = c % m.nx, j = (c / m.nx) % m.ny, k = c / (m.nx * m.ny);
            State st = test_state(s.fluid, 3.0 * m.xc(i) + m.zc(k), 3.0 * m.yc(j));
            st[4] = 0.1 * st[0] * std::sin(2.0 * m.zc(k));
            st[3] += 0.5 * st[4] * st[4] / st[0];
            U[c] = st;
        }
        flat_residual(s, U, R);
        const CutGeometry3& g = flat_wall3(s).geometry();
        const std::vector<double> alpha = flat_alpha(s);
        if (mode == 3) {
            const SnapshotScalars fields = s.les_scalars_leaves(*s.cell_engine, *s.cells);   // (by leaf)
            std::vector<int> leaf(static_cast<size_t>(m.num_cells()));
            for (int l = 0; l < s.cells->num_leaves(); ++l) leaf[flat_cell(s, l)] = l;
            const auto& shear = fields.at("WallShear");
            const auto& ut = fields.at("FrictionVelocity");
            const auto& yp = fields.at("MatchingYPlus");
            const auto& fallback = fields.at("WallModelFallback");
            int sampled = 0;
            for (size_t kc = 0; kc < g.cut.size(); ++kc) {
                const int c = leaf[static_cast<size_t>(flat_wall_cell(s, g.cut[kc]))];
                if (fallback[c] || ut[c] == 0.0) continue;
                const double h = yp[c] * s.p.mu * ut[c] / shear[c];
                const auto& n = g.wall_vec[kc];
                const double hn = std::sqrt((n[0]*n[0]*m.dx*m.dx + n[1]*n[1]*m.dy*m.dy + n[2]*n[2]*m.dz*m.dz)
                                            / (n[0]*n[0] + n[1]*n[1] + n[2]*n[2]));
                CHECK(h / hn > 1.5 && h / hn < 3.5);
                ++sampled;
            }
            CHECK(sampled > 0);
        }
        double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const double a = alpha[static_cast<size_t>(c)] * m.cell_volume();
            sm += a * R[c][0];
            se += a * R[c][3];
            am += a * std::abs(R[c][0]);
            ae += a * std::abs(R[c][3]);
        }
        double cm = 0.0, ce = 0.0;
        for (const State& t : flat_wall3(s).wall_convected()) {
            cm += t[0];
            ce += t[3];
        }
        const double P = flat_wall3(s).wall_power();
        std::printf("    %s: mass residuals plus the convected part %.2e of their magnitudes, energy minus the wall's power %.2e (power %.3e)\n",
                    viscous ? "no-slip" : "slip", std::abs(sm + cm) / am, std::abs(se + ce - P) / ae, P);
        CHECK(std::abs(sm + cm) < 1e-13 * am);
        CHECK(std::abs(se + ce - P) < 1e-13 * ae);
        CHECK(P != 0.0);
        if (mode == 1) {
            molecular = R;
            molecular_power = P;
        } else if (sp.use_les) {
            if (mode == 2) CHECK(P == molecular_power);
            else CHECK(std::abs(P - molecular_power) > 1e-8);
            double change = 0.0;
            for (const int w : g.cut) {
                const int c = flat_wall_cell(s, w);
                CHECK(R[c][0] == molecular[c][0]);
                change = std::max(change, std::abs(R[c][1] - molecular[c][1]));
            }
            CHECK(change > 1e-8);
        }
    }
}

TEST(cutcell3d_moving_sphere_speed_bound_sees_the_speed_relative_to_the_wall) {
    // as in 2-D: a sphere moving at U through gas at rest and a fixed one in gas at -U give the same largest speed (slip, no-slip, LES). U is
    // small: the solid cells' ghost values reach twice the wall's speed in the grid's frame, and at a large U their faces would set it
    for (int mode : {0, 1, 2}) {
        double S[2];
        for (const bool moving : {false, true}) {
            auto sp = moving_sphere_params(mode != 0, false, "periodic");
            sp.use_les = mode == 2;
            sp.mu = 1e-2;
            sp.ibm_vx = moving ? 0.5 : 0.0;
            sp.ibm_vy = sp.ibm_vz = 0.0;
            Simulation s;
            s.setup(sp, false);
            const State U0 = s.fluid.prim_to_cons({1.0, moving ? 0.0 : -0.5, 0.0, 1.0, 0.0});
            Field U(static_cast<size_t>(s.mesh.num_cells()), U0), R;
            S[moving] = flat_residual(s, U, R);
        }
        std::printf("    %s: fixed %.12g, moving %.12g\n", mode == 0 ? "slip" : mode == 1 ? "no-slip" : "LES", S[0], S[1]);
        CHECK(std::abs(S[1] - S[0]) < 1e-12 * S[0]);
    }
}

TEST(cutcell3d_moving_sphere_keeps_a_uniform_state_moving_with_it) {
    // a sphere translating with the gas (slip: also spinning about a tilted axis, which a slip wall does not feel): the residual of the uniform
    // state is zero in every cell
    for (const bool viscous : {false, true}) {
        const bool spin = !viscous;
        Simulation s;
        s.setup(moving_sphere_params(viscous, spin, "periodic"), false);
        move_the_sphere(s, spin);
        const Mesh& m = s.mesh;
        const State U0 = s.fluid.prim_to_cons({1.3, 0.3, -0.2, 17.0, 0.1});
        Field U(static_cast<size_t>(m.num_cells()), U0), R;
        flat_residual(s, U, R);
        const std::vector<double> alpha = flat_alpha(s);
        double worst = 0.0;
        for (int c = 0; c < m.num_cells(); ++c)
            if (alpha[static_cast<size_t>(c)] > 0.0)
                for (int q = 0; q < kNVar; ++q)
                    worst = std::max(worst, alpha[static_cast<size_t>(c)] * std::abs(R[c][q]) * m.dx / std::max(1.0, std::abs(U0[q])));
        std::printf("    %s: largest residual of the uniform state %.2e\n", viscous ? "no-slip" : "slip, spinning", worst);
        CHECK(worst < 1e-11);
    }
}

TEST(cutcell3d_cut_cells_match_a_sampling) {
    // fluid fraction, centroid and second moments of the sphere's cut cells against a sampling of each cell (24^3 points, the exact sphere:
    // the facets differ from it by far less than the sampling error)
    const Mesh m = generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 20, 20, 20);
    const double cx = 0.5123, cy = 0.4871, cz = 0.5049, r = 0.23;
    const CutGeometry3 g = build_cut_geometry3(m, sphere_tri_mesh(cx, cy, cz, r, m.dx / 16.0));
    const int ns = 24;
    double ea = 0.0, ec = 0.0, em = 0.0;
    int tested = 0;
    for (size_t k = 0; k < g.cut.size(); k += 7) {
        const int c = g.cut[k];
        if (g.alpha[k] < 0.1) continue;   // a sampling of a sliver is too coarse
        const int i = c % m.nx, j = (c / m.nx) % m.ny, kk = c / (m.nx * m.ny);
        double n = 0.0, sx = 0.0, sy = 0.0, sz = 0.0, s2[6] = {};
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b < ns; ++b)
                for (int e = 0; e < ns; ++e) {
                    const double x = m.x0 + (i + (a + 0.5) / ns) * m.dx, y = m.y0 + (j + (b + 0.5) / ns) * m.dy, z = m.z0 + (kk + (e + 0.5) / ns) * m.dz;
                    if ((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz) < r * r) continue;
                    n += 1.0;
                    sx += x;
                    sy += y;
                    sz += z;
                }
        const double af = n / (ns * ns * ns), gx = sx / n, gy = sy / n, gz = sz / n;
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b < ns; ++b)
                for (int e = 0; e < ns; ++e) {
                    const double x = m.x0 + (i + (a + 0.5) / ns) * m.dx, y = m.y0 + (j + (b + 0.5) / ns) * m.dy, z = m.z0 + (kk + (e + 0.5) / ns) * m.dz;
                    if ((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz) < r * r) continue;
                    const double d[3] = {x - gx, y - gy, z - gz};
                    const int pr[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
                    for (int q = 0; q < 6; ++q) s2[q] += d[pr[q][0]] * d[pr[q][1]] / n;
                }
        ea = std::max(ea, std::abs(af - g.alpha[k]));
        ec = std::max({ec, std::abs(gx - g.centroid[k][0]) / m.dx, std::abs(gy - g.centroid[k][1]) / m.dx, std::abs(gz - g.centroid[k][2]) / m.dx});
        for (int q = 0; q < 6; ++q) em = std::max(em, std::abs(s2[q] - g.moment[k][static_cast<size_t>(q)]) / (m.dx * m.dx));
        ++tested;
    }
    std::printf("    %d cut cells: worst fluid fraction error %.1e, centroid %.1e cells, second moments %.1e cells^2\n", tested, ea, ec, em);
    CHECK(tested > 20);
    CHECK(ea < 3e-3);
    CHECK(ec < 3e-3);
    CHECK(em < 2e-3);
}

namespace {
// A sphere moving with the cut-cell wall on a 3-D mesh (translation and a spin about z), MUSCL, SSP-RK2, the sides given.
// A box given as triangles in a file whose origin (the pivot of its rotation) is not its centre.
std::string box_file() {
    const std::string path = (tmp_dir() / "moving_box.stl").string();
    const double lo[3] = {-0.27, -0.2, -0.18}, hi[3] = {0.21, 0.24, 0.23};
    const int q[12][3] = {{0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}, {0, 1, 5}, {0, 5, 4}, {2, 6, 7}, {2, 7, 3}, {0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}};
    std::ofstream f(path);
    f << "solid box\n";
    for (const auto& t : q) {
        f << "facet normal 0 0 0\nouter loop\n";
        for (const int k : t) f << "vertex " << ((k & 1) ? hi : lo)[0] << " " << ((k & 2) ? hi : lo)[1] << " " << ((k & 4) ? hi : lo)[2] << "\n";
        f << "endloop\nendfacet\n";
    }
    f << "endsolid box\n";
    return path;
}
SimParams moving_cut3_params(bool viscous, const char* sides, const char* nx, const char* ny, const char* nz, bool box = false) {
    SimParams sp = params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"ibm_shape", "Sphere"}, {"ibm_cz", "0.5"}, {"ibm_radius", "0.3"},
                                                         {"nx", nx}, {"ny", ny}, {"nz", nz}, {"Lz", "1.0"}, {"use_mpi", "false"}});
    sp.bc_xmin = sp.bc_xmax = sp.bc_ymin = sp.bc_ymax = sp.bc_zmin = sp.bc_zmax = sides;
    sp.use_viscous = viscous;
    sp.mu = 2e-2;
    sp.reconstruction = "muscl";
    sp.time_scheme = "SSP Runge-Kutta 2";
    sp.ibm_vx = 0.3;
    sp.ibm_vy = -0.2;
    sp.ibm_vz = 0.15;
    sp.ibm_omega = 0.7;
    if (box) {   // turning about a tilted axis through the file's origin
        sp.ibm_shape = "Surface";
        sp.ibm_file = box_file();
        sp.ibm_aoa = 20.0;
        sp.ibm_omega_x = 0.5;
        sp.ibm_omega_y = -0.4;
    }
    return sp;
}
State test_state3(const EOS& eos, double x, double y, double z) {
    State u = test_state(eos, 3.0 * x, 3.0 * y);
    u[4] = 0.05 * std::sin(2.0 * z) * u[0];
    u[3] += 0.5 * u[4] * u[4] / u[0];
    return u;
}
}  // namespace

TEST(cutcell3d_residual_and_redistribution_do_not_depend_on_the_thread_count) {
    // The 3-D wall's pass and its redistribution on 1, 3 and 7 threads: the same residual and the same redistributed states bit for bit, with
    // more small cells than kOmpMinHeavyWork (else the redistribution runs its serial loops). A moving sphere and a turning box, slip and no-slip.
    for (const bool box : {false, true})
        for (const bool viscous : {false, true}) {
            Simulation s;
            s.setup(moving_cut3_params(viscous, viscous ? "no_slip" : "wall", "64", "32", "32", box), false);
            CutWall3& wall = flat_wall3(s);
            const Mesh& m = s.mesh;
            CHECK(static_cast<int>(wall.num_small()) >= kOmpMinHeavyWork);
            const auto state_at = [&](int c) { return test_state3(s.fluid, m.xc(c % m.nx), m.yc((c / m.nx) % m.ny), m.zc(c / (m.nx * m.ny))); };
            Field U(static_cast<size_t>(m.num_cells())), R1, Z1;
            for (int c = 0; c < m.num_cells(); ++c) U[static_cast<size_t>(c)] = state_at(c);
            bool same = true, moved = false;
            for (const int threads : {1, 3, 7}) {
#ifdef _OPENMP
                omp_set_num_threads(threads);
#endif
                Field R;
                flat_residual(s, U, R);
                for (size_t t = 0; t < wall.zone().size(); ++t) wall.states()[t] = state_at(flat_wall_cell(s, wall.zone()[t]));
                const Field before = wall.states();
                wall.post_stage();
                if (threads == 1) {
                    R1 = R;
                    Z1 = wall.states();
                    moved = Z1 != before;
                } else {
                    same = same && R == R1 && wall.states() == Z1;
                }
            }
#ifdef _OPENMP
            omp_set_num_threads(omp_get_num_procs());
#endif
            std::printf("    %s, %s: %zu cut cells, %zu small ones: 3 and 7 threads %s\n", box ? "box" : "sphere", viscous ? "no-slip" : "slip", wall.num_cut(), wall.num_small(),
                        same ? "same" : "DIFFERENT");
            CHECK(same);
            CHECK(moved);
        }
}

TEST(cellcut3d_moving_wall_level0_move_equals_the_uniform_move) {
    // The wall of a moving sphere and of a turning box in an adaptive run at level 0 (the uniform 3-D mesh): one move after a residual (its transpiration given back, its swept
    // volume exchanged, the remap, the links and the redistribution) gives the uniform run's fluid fractions, ghost table and states (to the
    // roundoff of the adaptive run's forced copy), and the loads of the next residual. Slip and no-slip.
    for (const bool box : {false, true})
        for (const bool viscous : {false, true}) {
            const SimParams sp = moving_cut3_params(viscous, "wall", "32", "16", "16", box);
            SimParams sa = sp;
            sa.use_amr = true;
            sa.amr_max_level = 0;
            Simulation u, a;
            u.setup(sp, false);
            a.setup(sa, false);
            a.initialize_field();
            CHECK(a.cell_engine->cut_ready());
            const Mesh& m = u.mesh;
            CellMesh& cm = *a.cells;
            Field U(static_cast<size_t>(m.num_cells())), R;
            for (int c = 0; c < m.num_cells(); ++c)
                U[c] = test_state3(u.fluid, m.xc(c % m.nx), m.yc((c / m.nx) % m.ny), m.zc(c / (m.nx * m.ny)));
            for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = U[static_cast<size_t>(m.cell(cm.ci[l], cm.cj[l], cm.ck[l]))];
            const double dt = 0.4 * m.dx;
            const ImmersedBoundary::BodyPose pose = u.prescribed_pose(dt);
            flat_move(u, pose, dt, U);
            const std::vector<double> alpha = flat_alpha(u);
            amr_cut_move(a, pose, dt);
            bool same_alpha = true;
            double worst = 0.0;
            for (int l = 0; l < cm.num_leaves(); ++l) {
                const int c = m.cell(cm.ci[l], cm.cj[l], cm.ck[l]);
                const double al = alpha[static_cast<size_t>(c)];
                same_alpha = same_alpha && a.cell_engine->fluid_fraction(cm, l) == al;
                if (al == 0.0) continue;
                for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(U[c][q] - cm.U[l][q]) / (std::abs(U[c][q]) + 1.0));
            }
            const bool same_ghosts = a.cell_engine->ghost_table()->ghost_cell_list() == u.cell_engine->ghost_table()->ghost_cell_list();
            Field Ra;
            flat_residual(u, U, R);
            a.cell_engine->residual(cm, cm.U, Ra);
            const std::array<double, 6>& lu = u.cell_engine->cut_loads6();
            const std::array<double, 6>& la = a.cell_engine->cut_loads6();
            double dl = 0.0, big = 1e-300;
            for (int q = 0; q < 6; ++q) {
                dl = std::max(dl, std::abs(lu[q] - la[q]));
                big = std::max(big, std::abs(lu[q]));
            }
            std::printf("    %s, %s: fluid fractions %s, ghost table %s, states after the move %.2e, loads %.2e relative\n", box ? "box" : "sphere", viscous ? "no-slip" : "slip",
                        same_alpha ? "same" : "DIFFERENT", same_ghosts ? "same" : "DIFFERENT", worst, dl / big);
            CHECK(same_alpha);
            CHECK(same_ghosts);
            CHECK(worst < 1e-12);
            CHECK(dl < 1e-10 * big);
        }
}

namespace {
// A body extruded along periodic z (two layers of cubic cells) on a prescribed path, the 2-D parameters of moving_cut_params.
SimParams moving_extruded_params(bool airfoil, bool viscous, const char* sides) {
    SimParams sp = moving_cut_params(airfoil, viscous, sides, airfoil ? "192" : "160", airfoil ? "96" : "80");
    sp.nz = 2;
    sp.Lz = 2.0 * sp.Lx / sp.nx;
    sp.bc_zmin = sp.bc_zmax = "periodic";
    return sp;
}
}  // namespace

TEST(cutcell3d_moving_extruded_body_is_the_2d_wall_in_every_layer_and_keeps_the_mass) {
    // ibm_wall = cut, a cylinder and an airfoil extruded along z, translating and turning about z: after a move every layer has the fluid
    // fractions of the 2-D wall at the same pose bit for bit, and in a closed box the residuals of any state weighted by the fluid volumes sum to
    // minus the transpiration's convected part for the mass and to the wall's power minus it for the energy (slip and no-slip)
    for (const bool viscous : {false, true})
        for (const bool airfoil : {false, true}) {
            Simulation s, s2;
            s.setup(moving_extruded_params(airfoil, viscous, viscous ? "no_slip" : "wall"), false);
            s2.setup(moving_cut_params(airfoil, viscous, viscous ? "no_slip" : "wall", airfoil ? "192" : "160", airfoil ? "96" : "80"), false);
            const Mesh& m = s.mesh;
            const int nxy = m.nx * m.ny;
            ImmersedBoundary::BodyPose pose;
            pose.x = 0.3 * m.dx;
            pose.y = -0.2 * m.dy;
            pose.angle = airfoil ? 0.1 * m.dx / s.ibm->rotation_reach() : 0.0;
            pose.u = 0.3;
            pose.v = -0.2;
            pose.omega = 0.7;
            flat_place(s, pose);
            flat_place(s2, pose);
            const std::vector<double> alpha = flat_alpha(s), layer = flat_alpha(s2);
            bool same_alpha = true;
            for (int c = 0; c < m.num_cells(); ++c) same_alpha = same_alpha && alpha[static_cast<size_t>(c)] == layer[static_cast<size_t>(c % nxy)];
            Field U(static_cast<size_t>(m.num_cells())), R;
            for (int c = 0; c < m.num_cells(); ++c)
                U[c] = test_state3(s.fluid, m.xc(c % m.nx), m.yc((c / m.nx) % m.ny), m.zc(c / nxy));
            flat_residual(s, U, R);
            double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
            for (int c = 0; c < m.num_cells(); ++c) {
                const double a = alpha[static_cast<size_t>(c)] * m.cell_volume();
                sm += a * R[c][0];
                se += a * R[c][3];
                am += a * std::abs(R[c][0]);
                ae += a * std::abs(R[c][3]);
            }
            double cm = 0.0, ce = 0.0;
            for (const State& t : flat_wall3(s).wall_convected()) {
                cm += t[0];
                ce += t[3];
            }
            const double P = flat_wall3(s).wall_power();
            std::printf("    %s, %s: layers' fluid fractions %s the 2-D wall's; mass residuals plus the convected part %.2e of their magnitudes, "
                        "energy minus the wall's power %.2e (power %.3e)\n", airfoil ? "airfoil" : "cylinder", viscous ? "no-slip" : "slip",
                        same_alpha ? "equal" : "DIFFER FROM", std::abs(sm + cm) / am, std::abs(se + ce - P) / ae, P);
            CHECK(same_alpha);
            CHECK(std::abs(sm + cm) < 1e-13 * am);
            CHECK(std::abs(se + ce - P) < 1e-13 * ae);
            CHECK(P != 0.0);
        }
}

TEST(cellcut3d_moving_extruded_wall_level0_move_equals_the_uniform_move) {
    // A turning airfoil extruded along z in an adaptive run at level 0 (the uniform 3-D mesh): one move after a residual gives the uniform run's
    // fluid fractions, ghost table and states (to the roundoff of the adaptive run's forced copy), and the loads of the next residual. Slip and no-slip.
    for (const bool viscous : {false, true}) {
        const SimParams sp = moving_extruded_params(true, viscous, "wall");
        SimParams sa = sp;
        sa.use_amr = true;
        sa.amr_max_level = 0;
        Simulation u, a;
        u.setup(sp, false);
        a.setup(sa, false);
        a.initialize_field();
        CHECK(a.cell_engine->cut_ready());
        const Mesh& m = u.mesh;
        CellMesh& cm = *a.cells;
        Field U(static_cast<size_t>(m.num_cells())), R;
        for (int c = 0; c < m.num_cells(); ++c)
            U[c] = test_state3(u.fluid, m.xc(c % m.nx), m.yc((c / m.nx) % m.ny), m.zc(c / (m.nx * m.ny)));
        for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = U[static_cast<size_t>(m.cell(cm.ci[l], cm.cj[l], cm.ck[l]))];
        const double dt = 0.4 * m.dx;
        const ImmersedBoundary::BodyPose pose = u.prescribed_pose(dt);
        flat_move(u, pose, dt, U);
        const std::vector<double> alpha = flat_alpha(u);
        amr_cut_move(a, pose, dt);
        bool same_alpha = true;
        double worst = 0.0;
        for (int l = 0; l < cm.num_leaves(); ++l) {
            const int c = m.cell(cm.ci[l], cm.cj[l], cm.ck[l]);
            const double al = alpha[static_cast<size_t>(c)];
            same_alpha = same_alpha && a.cell_engine->fluid_fraction(cm, l) == al;
            if (al == 0.0) continue;
            for (int q = 0; q < kNVar; ++q) worst = std::max(worst, std::abs(U[c][q] - cm.U[l][q]) / (std::abs(U[c][q]) + 1.0));
        }
        const bool same_ghosts = a.cell_engine->ghost_table()->ghost_cell_list() == u.cell_engine->ghost_table()->ghost_cell_list();
        Field Ra;
        flat_residual(u, U, R);
        a.cell_engine->residual(cm, cm.U, Ra);
        const std::array<double, 6>& lu = u.cell_engine->cut_loads6();
        const std::array<double, 6>& la = a.cell_engine->cut_loads6();
        double dl = 0.0, big = 1e-300;
        for (int q = 0; q < 6; ++q) {
            dl = std::max(dl, std::abs(lu[q] - la[q]));
            big = std::max(big, std::abs(lu[q]));
        }
        std::printf("    extruded airfoil, %s: fluid fractions %s, ghost table %s, states after the move %.2e, loads %.2e relative\n",
                    viscous ? "no-slip" : "slip", same_alpha ? "same" : "DIFFERENT", same_ghosts ? "same" : "DIFFERENT", worst, dl / big);
        CHECK(same_alpha);
        CHECK(same_ghosts);
        CHECK(worst < 1e-12);
        CHECK(dl < 1e-10 * big);
    }
}

TEST(cutcell3d_sphere_geometry_does_not_depend_on_its_window) {
    // A sphere's cut-cell geometry built on two different windows of the mesh (the octree takes a new window when the sphere has moved on):
    // per global cell the same solid flags and, per cut cell, the same fluid fraction, apertures, face centroids, wall vector, area and centroid,
    // fluid centroid, moments and root, bit for bit.
    const Mesh m = generate_cartesian_mesh_3d(2.0, 2.0, 2.0, 64, 64, 64, 0.0, 0.0, 0.0);
    const double c[3] = {1.013, 0.997, 1.012}, r = 0.3;
    const TriMesh tri = sphere_tri_mesh(c[0], c[1], c[2], r, 0.25 * m.dx);
    const double lo[3] = {c[0] - r, c[1] - r, c[2] - r}, hi[3] = {c[0] + r, c[1] + r, c[2] + r};
    std::array<int, 6> wa{};
    cut_window3(m, lo, hi, false, wa);
    std::array<int, 6> wb = wa;   // shifted and wider, unequally on every side (inside the mesh)
    wb[0] -= 3;
    wb[1] -= 1;
    wb[2] -= 2;
    wb[3] += 3 + 5;
    wb[4] += 1 + 2;
    wb[5] += 2 + 1;
    CHECK(wb[0] >= 0 && wb[1] >= 0 && wb[2] >= 0 && wb[0] + wb[3] <= m.nx && wb[1] + wb[4] <= m.ny && wb[2] + wb[5] <= m.nz);
    const CutGeometry3 ga = build_cut_geometry3(m, tri, &wa), gb = build_cut_geometry3(m, tri, &wb);
    const auto gcell = [&](const std::array<int, 6>& w, int cw) {
        return m.cell(w[0] + cw % w[3], w[1] + (cw / w[3]) % w[4], w[2] + cw / (w[3] * w[4]));
    };
    std::map<int, int> solid_a, solid_b;
    for (int cw = 0; cw < wa[3] * wa[4] * wa[5]; ++cw)
        if (ga.solid[static_cast<size_t>(cw)]) solid_a[gcell(wa, cw)] = 1;
    for (int cw = 0; cw < wb[3] * wb[4] * wb[5]; ++cw)
        if (gb.solid[static_cast<size_t>(cw)]) solid_b[gcell(wb, cw)] = 1;
    bool same = solid_a == solid_b && ga.cut.size() == gb.cut.size();
    for (size_t k = 0; same && k < ga.cut.size(); ++k) {
        same = gcell(wa, ga.cut[k]) == gcell(wb, gb.cut[k]) && ga.alpha[k] == gb.alpha[k] && ga.beta[k] == gb.beta[k] &&
               ga.face_mid[k] == gb.face_mid[k] && ga.wall_vec[k] == gb.wall_vec[k] && ga.wall_area[k] == gb.wall_area[k] &&
               ga.wall_mid[k] == gb.wall_mid[k] && ga.centroid[k] == gb.centroid[k] && ga.moment[k] == gb.moment[k] &&
               gcell(wa, ga.root[k]) == gcell(wb, gb.root[k]);
    }
    std::printf("    %zu cut cells, %zu solid cells: %s\n", ga.cut.size(), solid_a.size(), same ? "same" : "DIFFERENT");
    CHECK(ga.cut.size() > 500);
    CHECK(same);
}

TEST(cutcell3d_geometry_and_wall_do_not_depend_on_the_thread_count) {
    // The geometry build (slices per plane, triangle pieces per cell) and the wall's fits (per band cell) run on the OpenMP threads: on 1, 2
    // and 7 threads the same geometry bit for bit (a sphere off the nodes on a window, a cube on the grid planes, a turned cube), and walls
    // built on 1 and 7 threads give the same residual (a moving sphere, slip and no-slip; the residual itself on one thread).
    const Mesh m = generate_cartesian_mesh_3d(2.0, 2.0, 2.0, 48, 48, 48);
    const double I3[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const double c1 = std::cos(0.37), s1 = std::sin(0.37), c2 = std::cos(0.91), s2 = std::sin(0.91);
    const double Rt[3][3] = {{c1 * c2, -s1, c1 * s2}, {s1 * c2, c1, s1 * s2}, {-s2, 0.0, c2}};
    const double c[3] = {1.013, 0.987, 1.004}, r = 0.3;
    const double lo[3] = {c[0] - r, c[1] - r, c[2] - r}, hi[3] = {c[0] + r, c[1] + r, c[2] + r};
    std::array<int, 6> win{};
    cut_window3(m, lo, hi, false, win);
    struct Body {
        const char* name;
        TriMesh b;
        const std::array<int, 6>* window;
    };
    const Body bodies[] = {{"sphere on a window", sphere_tri_mesh(c[0], c[1], c[2], r, 0.25 * m.dx), &win},
                           {"cube on the grid planes", cube_mesh(1.0, 1.0, 1.0, 0.5, I3), nullptr},
                           {"turned cube", cube_mesh(1.013, 0.987, 1.004, 0.41, Rt), nullptr}};
    const auto same = [](const CutGeometry3& a, const CutGeometry3& b) {
        return a.i0 == b.i0 && a.j0 == b.j0 && a.k0 == b.k0 && a.solid == b.solid && a.cut == b.cut && a.alpha == b.alpha && a.beta == b.beta &&
               a.face_mid == b.face_mid && a.wall_vec == b.wall_vec && a.wall_area == b.wall_area && a.wall_mid == b.wall_mid &&
               a.centroid == b.centroid && a.moment == b.moment && a.root == b.root;
    };
    for (const Body& bd : bodies) {
        CutGeometry3 g1;
        bool all = true;
        for (const int threads : {1, 2, 7}) {
#ifdef _OPENMP
            omp_set_num_threads(threads);
#endif
            const CutGeometry3 g = build_cut_geometry3(m, bd.b, bd.window);
            if (threads == 1)
                g1 = g;
            else
                all = all && same(g, g1);
        }
        std::printf("    %s: %zu cut cells, 2 and 7 threads %s\n", bd.name, g1.cut.size(), all ? "same" : "DIFFERENT");
        CHECK(g1.cut.size() > 100);
        CHECK(all);
    }
    for (const int kind : {0, 1, 2, 3}) {
        const bool viscous = kind % 2 == 1, box = kind >= 2;
        const SimParams sp = moving_cut3_params(viscous, viscous ? "no_slip" : "wall", "32", "16", "16", box);
        Field R1;
        bool all = true;
        for (const int threads : {1, 7}) {
#ifdef _OPENMP
            omp_set_num_threads(threads);
#endif
            Simulation s;
            s.setup(sp, false);   // (the wall is built here)
#ifdef _OPENMP
            omp_set_num_threads(1);
#endif
            const Mesh& sm = s.mesh;
            Field U(static_cast<size_t>(sm.num_cells())), R;
            for (int q = 0; q < sm.num_cells(); ++q)
                U[static_cast<size_t>(q)] = test_state3(s.fluid, sm.xc(q % sm.nx), sm.yc((q / sm.nx) % sm.ny), sm.zc(q / (sm.nx * sm.ny)));
            flat_residual(s, U, R);
            if (threads == 1)
                R1 = R;
            else
                all = all && R == R1;
        }
        std::printf("    moving %s, %s: residual with the wall built on 7 threads %s\n", box ? "box" : "sphere", viscous ? "no-slip" : "slip", all ? "same" : "DIFFERENT");
        CHECK(all);
    }
#ifdef _OPENMP
    omp_set_num_threads(omp_get_num_procs());
#endif
}

TEST(cellcut3d_moving_wall_conserves_across_level_jumps) {
    // The wall of a moving sphere and of a turning box on an octree with level jumps: after a move, whatever the state, the residuals weighted by the fluid volumes sum
    // to minus the transpiration's convected part for the mass and to the wall's power minus it for the energy (closed box, slip and no-slip).
    for (const bool box : {false, true})
        for (const bool viscous : {false, true}) {
            SimParams sa = moving_cut3_params(viscous, viscous ? "no_slip" : "wall", "16", "8", "8", box);
            sa.use_amr = true;
            sa.amr_max_level = 2;
            Simulation a;
            a.setup(sa, false);
            a.initialize_field();
            CHECK(a.cell_engine->cut_ready());
            CellMesh& cm = *a.cells;
            CellFluxEngine& eng = *a.cell_engine;
            const double h = cm.dx(cm.max_level);
            amr_cut_move(a, a.prescribed_pose(0.4 * h), 0.4 * h);
            CHECK(eng.cut_ready());
            Field R;
            for (int l = 0; l < cm.num_leaves(); ++l) cm.U[static_cast<size_t>(l)] = test_state3(a.fluid, cm.xc(l), cm.yc(l), cm.zc(l));
            eng.residual(cm, cm.U, R);
            double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
            int levels = 0;
            for (int l = 0; l < cm.num_leaves(); ++l) {
                const double v = cm.volume(l) * eng.fluid_fraction(cm, l);
                sm += v * R[l][0];
                se += v * R[l][3];
                am += std::abs(v * R[l][0]);
                ae += std::abs(v * R[l][3]);
                levels |= 1 << cm.level[l];
            }
            double cmass = 0.0, cen = 0.0;
            for (const State& t : eng.cut_wall3()->wall_convected()) {
                cmass += t[0];
                cen += t[3];
            }
            const double closure[2] = {std::abs(sm + cmass) / am, std::abs(se + cen - eng.cut_wall3()->wall_power()) / ae};
            std::printf("    %s, %s: closed box mass %.2e, energy minus the work %.2e\n", box ? "box" : "sphere", viscous ? "no-slip" : "slip", closure[0], closure[1]);
            CHECK(levels == 7);
            CHECK(closure[0] < 1e-13);
            CHECK(closure[1] < 1e-13);
        }
}

TEST(cellcut3d_moving_wall_after_moves_equals_a_fresh_start_at_the_pose) {
    // The wall of a moving sphere and of a turning box on the octree after several moves (its window taken again on the way, the band remeshed as the run loop does)
    // against an adaptive run started at the final pose: the same fluid fractions of the finest leaves, solid leaves, ghost table and zone.
    for (const bool box : {false, true}) {
        SimParams sa = moving_cut3_params(false, "wall", "16", "8", "8", box);
        if (box) sa.ibm_vz = 0.0;   // (its corners swing close to the z sides)
        sa.use_amr = true;
        sa.amr_max_level = 2;
        Simulation a, b;
        a.setup(sa, false);
        a.initialize_field();
        CellMesh& cm = *a.cells;
        const double h = cm.dx(cm.max_level);
        double t = 0.0;
        int remeshes = 0, windows = 0;
        for (int k = 0; k < 40; ++k) {
            t += 0.45 * h;
            if (!a.cell_engine->cut_band_holds(cm)) {
                a.cell_adaptor->body_changed();
                a.cell_adaptor->remesh(true, false);
                ++remeshes;
            }
            const int i0 = a.cell_engine->cut_wall3()->geometry().i0;
            amr_cut_move(a, a.prescribed_pose(t), 0.45 * h);
            windows += a.cell_engine->cut_wall3()->geometry().i0 != i0 ? 1 : 0;
        }
        const ImmersedBoundary::BodyPose pose = a.prescribed_pose(t);
        b.setup(sa, false);
        b.amr_body_->geo = pose;
        b.initialize_field();
        const CellFluxEngine &ea = *a.cell_engine, &eb = *b.cell_engine;
        CellMesh& bm = *b.cells;
        const int M = cm.max_level, NX = cm.nx_at(M), NY = cm.ny_at(M);
        int compared = 0;
        bool same_cells = true;
        for (int l = 0; l < cm.num_leaves(); ++l) {
            if (cm.level[l] != M) continue;
            const int k = bm.find(M, cm.ci[l], cm.cj[l], cm.ck[l]);
            if (k < 0) continue;
            ++compared;
            same_cells = same_cells && ea.fluid_fraction(cm, l) == eb.fluid_fraction(bm, k) && ea.solid()[l] == eb.solid()[k];
        }
        const bool same_ghosts = ea.ghost_table()->ghost_cell_list() == eb.ghost_table()->ghost_cell_list() &&
                                 ea.ghost_table()->referenced_cells() == eb.ghost_table()->referenced_cells();
        const auto zone = [&](const CellFluxEngine& e) {
            std::vector<int> z;
            const CutWall3& w = *e.cut_wall3();
            const CutGeometry3& g = w.geometry();
            for (const int c : w.zone())
                z.push_back(((g.k0 + c / (w.mesh().nx * w.mesh().ny)) * NY + (g.j0 + (c / w.mesh().nx) % w.mesh().ny)) * NX + (g.i0 + c % w.mesh().nx));
            return z;
        };
        const bool same_zone = zone(ea) == zone(eb);
        std::printf("    %s: %d band remeshes, %d new windows; %d finest leaves compared: cells %s, ghost table %s, zone %s\n", box ? "box" : "sphere", remeshes, windows,
                    compared, same_cells ? "same" : "DIFFERENT", same_ghosts ? "same" : "DIFFERENT", same_zone ? "same" : "DIFFERENT");
        CHECK(remeshes > 0);
        CHECK(windows > 0);
        CHECK(compared > 100);
        CHECK(same_cells);
        CHECK(same_ghosts);
        CHECK(same_zone);
    }
}

namespace {

// The volume defect per cell of a translation by (Tx, Ty) of the body from geometry a to b with the face apertures `bbar` averaged over the
// move: alpha_b - alpha_a + (sum over the faces of bbar A (T . n_out)) / (cell area); the largest |defect| over the mesh and their sum.
void move_defect(const Mesh& m, const CutGeometry& a, const CutGeometry& b, const std::vector<double>& bbar, double Tx, double Ty, double& worst,
                 double& sum) {
    worst = sum = 0.0;
    for (int j = 0; j < m.ny; ++j)
        for (int i = 0; i < m.nx; ++i) {
            const int c = m.cell(i, j);
            const double flow = (bbar[static_cast<size_t>(m.xface(i + 1, j))] - bbar[static_cast<size_t>(m.xface(i, j))]) * m.dy * Tx +
                                (bbar[static_cast<size_t>(m.yface(i, j + 1))] - bbar[static_cast<size_t>(m.yface(i, j))]) * m.dx * Ty;
            const double d = b.alpha[static_cast<size_t>(c)] - a.alpha[static_cast<size_t>(c)] + flow / m.cell_area();
            worst = std::max(worst, std::abs(d));
            sum += d;
        }
}

}  // namespace

TEST(cutcell_swept_apertures_make_a_translation_conserve_volume) {
    // A body translated by less than half a cell: its geometries at the two poses and the apertures of the faces of their cut cells averaged
    // over the move (swept_apertures, exact for a translation) give every cell its exact change of fluid volume; the trapezoid rule on the
    // two poses' apertures does not where a grid node enters or leaves the body during the move
    const Mesh m = generate_cartesian_mesh(1.0, 1.0, 40, 40);
    Polygon2D tri;
    tri.pts = {{0.25, 0.3}, {0.75, 0.325}, {0.4, 0.7}};   // (its first vertex on a grid node)
    Polygon2D square;   // (its sides parallel to the grid lines: a side crosses a line all at once)
    square.pts = {{0.303, 0.307}, {0.703, 0.307}, {0.703, 0.707}, {0.303, 0.707}};
    for (const Polygon2D& body : {circle_polygon(0.5, 0.5, 0.2), tri, square}) {
        for (const std::array<double, 2> T : {std::array<double, 2>{0.3 * m.dx, 0.17 * m.dy}, std::array<double, 2>{-0.45 * m.dx, 0.0}}) {
            Polygon2D moved = body;
            for (auto& p : moved.pts) p = {p[0] + T[0], p[1] + T[1]};
            const CutGeometry a = build_cut_geometry(m, body), b = build_cut_geometry(m, moved);
            std::vector<SweptFace> sf;
            std::vector<int> fid;
            std::vector<char> seen(static_cast<size_t>(m.num_faces()), 0);
            const auto add = [&](int f, int axis, int i, int j) {
                if (seen[static_cast<size_t>(f)]) return;
                seen[static_cast<size_t>(f)] = 1;
                fid.push_back(f);
                sf.push_back({axis, i, j, 0, a.beta[static_cast<size_t>(f)], b.beta[static_cast<size_t>(f)]});
            };
            for (const CutGeometry* g : {&a, &b})
                for (const int c : g->cut) {
                    const int i = c % m.nx, j = c / m.nx;
                    add(m.xface(i, j), 0, i, j);
                    add(m.xface(i + 1, j), 0, i + 1, j);
                    add(m.yface(i, j), 1, i, j);
                    add(m.yface(i, j + 1), 1, i, j + 1);
                }
            const std::vector<double> avg = swept_apertures(m, body, T[0], T[1], 0.0, 0.0, 0.0, sf);
            std::vector<double> bbar = a.beta, trap = a.beta;
            for (size_t k = 0; k < fid.size(); ++k) {
                bbar[static_cast<size_t>(fid[k])] = avg[k];
                trap[static_cast<size_t>(fid[k])] = 0.5 * (sf[k].b0 + sf[k].b1);
            }
            double w, s, wt, st;
            move_defect(m, a, b, bbar, T[0], T[1], w, s);
            move_defect(m, a, b, trap, T[0], T[1], wt, st);
            std::printf("    %s, move (%.2f, %.2f) cells: largest volume defect %.2e (trapezoid %.2e), sum %.1e\n",
                        body.pts.size() == 3 ? "triangle" : body.pts.size() == 4 ? "square" : "circle", T[0] / m.dx, T[1] / m.dy, w, wt, s);
            CHECK(w < 1e-12);
            CHECK(std::abs(s) < 1e-12);
            if (body.pts.size() != 4) CHECK(wt > 1e-6);   // (the defect the averages remove; a square may cross no line)
        }
    }
}

namespace {

// The length of a face outside the body, read from every edge of the polygon and Polygon2D::contains: what the solver finds from the few edges
// near the face (the face runs along `axis` from (x, y) over `len`).
double open_length_by_scan(const Polygon2D& body, int axis, double x, double y, double len) {
    const size_t n = body.pts.size(), a = static_cast<size_t>(axis), f = 1 - a;
    const double fixed = axis == 0 ? y : x, start = axis == 0 ? x : y;
    std::vector<double> ts = {0.0, 1.0};
    std::vector<std::array<double, 2>> on;
    for (size_t k = 0; k < n; ++k) {
        const auto &p = body.pts[k], &q = body.pts[(k + 1) % n];
        const double dp = p[f] - fixed, dq = q[f] - fixed;
        if (dp == 0.0 && dq == 0.0) {
            const double tp = (p[a] - start) / len, tq = (q[a] - start) / len;
            on.push_back({std::min(tp, tq), std::max(tp, tq)});
            for (const double t : {tp, tq})
                if (t > 0.0 && t < 1.0) ts.push_back(t);
        } else if ((dp > 0.0) != (dq > 0.0)) {
            const double t = (p[a] + dp / (dp - dq) * (q[a] - p[a]) - start) / len;
            if (t > 0.0 && t < 1.0) ts.push_back(t);
        }
    }
    std::sort(ts.begin(), ts.end());
    double out = 0.0;
    for (size_t k = 0; k + 1 < ts.size(); ++k) {
        const double tm = 0.5 * (ts[k] + ts[k + 1]);
        bool open = ts[k + 1] > ts[k] && !body.contains(axis == 0 ? x + tm * len : x, axis == 0 ? y : y + tm * len);
        for (const auto& w : on) open = open && !(tm > w[0] && tm < w[1]);
        if (open) out += ts[k + 1] - ts[k];
    }
    return out;
}

}  // namespace

TEST(cutcell_apertures_from_the_edges_near_a_face_equal_a_scan_of_every_edge_bit_for_bit) {
    // The apertures of a geometry and those averaged over a turn (the trapezoid rule on the same poses) and over a translation (the same events)
    // against a plain scan of the whole polygon for every face and pose: random bodies that are not convex, with vertices and whole sides on
    // grid lines, on a mesh that does not start at the origin
    const Mesh m = generate_cartesian_mesh(1.0, 1.2, 30, 24, -0.4, 0.3);
    std::mt19937 rng(20261228);
    const auto draw = [&](double a, double b) { return a + (b - a) * (static_cast<double>(rng()) / 4294967296.0); };
    int faces = 0, partly = 0, differ = 0;
    for (int body_no = 0; body_no < 30; ++body_no) {
        Polygon2D body;
        const int nv = 3 + static_cast<int>(rng() % 40);
        const double pi = std::acos(-1.0), cx = 0.1, cy = 0.9;
        for (int k = 0; k < nv; ++k) {
            const double r = draw(0.12, 0.3), at = 2.0 * pi * (k + draw(0.0, 0.8)) / nv;
            body.pts.push_back({cx + r * std::cos(at), cy + r * std::sin(at)});
        }
        if (body_no % 3 == 1)   // vertices on nodes: sides along grid lines and along diagonals
            for (auto& p : body.pts) p = {m.x0 + std::floor((p[0] - m.x0) / m.dx + 0.5) * m.dx, m.y0 + std::floor((p[1] - m.y0) / m.dy + 0.5) * m.dy};
        const double turn = draw(-0.1, 0.1), tx = body_no % 5 == 0 ? 0.0 : draw(-0.4, 0.4) * m.dx, ty = draw(-0.4, 0.4) * m.dy, px = cx + 0.05, py = cy;
        const auto placed = [&](double s, double a) {
            Polygon2D q = body;
            const double ca = std::cos(s * a), sa = std::sin(s * a);
            for (auto& p : q.pts) {
                const double ex = p[0] - px, ey = p[1] - py;
                if (a == 0.0) p = {p[0] + s * tx, p[1] + s * ty};
                else p = {px + ca * ex - sa * ey + s * tx, py + sa * ex + ca * ey + s * ty};
            }
            return q;
        };
        std::vector<SweptFace> sf;
        for (int j = 0; j < m.ny; ++j)
            for (int i = 0; i < m.nx; ++i)
                for (const int axis : {0, 1}) sf.push_back({axis, i, j, 0, 0.0, 0.0});   // (ends of 0: the rule takes the body's own aperture there)
        const std::vector<double> turned = swept_apertures(m, body, tx, ty, turn, px, py, sf), moved = swept_apertures(m, body, tx, ty, 0.0, px, py, sf);
        for (size_t k = 0; k < sf.size(); ++k) {
            const int along = 1 - sf[k].axis;
            const double x = m.x0 + sf[k].i * m.dx, y = m.y0 + sf[k].j * m.dy, len = along == 1 ? m.dy : m.dx;
            const auto open = [&](double s, double a) { return open_length_by_scan(placed(s, a), along, x, y, len); };
            double sum = 0.0, s0 = 0.0, b0 = open(0.0, turn);
            const double last = open(1.0, turn);
            for (int q = 1; q < kCutSweepSamples; ++q) {
                const double s = static_cast<double>(q) / kCutSweepSamples, b = open(s, turn);
                sum += 0.5 * (s - s0) * (b0 + b);
                s0 = s;
                b0 = b;
            }
            sum += 0.5 * (1.0 - s0) * (b0 + last);
            // the events of the translation: a vertex crosses the face's line, an edge passes an end of the face
            std::vector<double> ev;
            const double d = along == 1 ? tx : ty;
            const size_t f = along == 1 ? 0 : 1, n = body.pts.size();
            for (size_t v = 0; v < n; ++v) {
                const auto &a = body.pts[v], &b = body.pts[(v + 1) % n];
                const double s = d != 0.0 ? ((f == 0 ? x : y) - a[f]) / d : 0.0;
                if (s > 0.0 && s < 1.0) ev.push_back(s);
                const double ex = b[0] - a[0], ey = b[1] - a[1], den = tx * ey - ty * ex, ee = ex * ex + ey * ey;
                if (den == 0.0 || !(ee > 0.0)) continue;
                for (const double e : {0.0, len}) {
                    const double qx = f == 0 || e == 0.0 ? x : x + len, qy = f == 1 || e == 0.0 ? y : y + len;
                    const double at = ((qx - a[0]) * ey - (qy - a[1]) * ex) / den;
                    if (!(at > 0.0 && at < 1.0)) continue;
                    const double lam = ((qx - a[0] - at * tx) * ex + (qy - a[1] - at * ty) * ey) / ee;
                    if (lam >= -1e-12 && lam <= 1.0 + 1e-12) ev.push_back(at);
                }
            }
            ev.push_back(1.0);
            std::sort(ev.begin(), ev.end());
            ev.erase(std::unique(ev.begin(), ev.end()), ev.end());
            double exact = 0.0, from = 0.0;
            for (const double s : ev) {
                exact += (s - from) * open(0.5 * (from + s), 0.0);
                from = s;
            }
            ++faces;
            partly += turned[k] > 0.0 && turned[k] < 1.0;
            differ += turned[k] != sum || moved[k] != exact;
        }
        // the geometry's own apertures: of the faces of the cut cells between two cells with fluid
        const CutGeometry g = build_cut_geometry(m, body);
        for (const int c : g.cut) {
            const int i = c % m.nx, j = c / m.nx;
            if (g.alpha[static_cast<size_t>(c - 1)] > 0.0) differ += g.beta[static_cast<size_t>(m.xface(i, j))] != open_length_by_scan(body, 1, m.x0 + i * m.dx, m.y0 + j * m.dy, m.dy);
            if (g.alpha[static_cast<size_t>(c - m.nx)] > 0.0) differ += g.beta[static_cast<size_t>(m.yface(i, j))] != open_length_by_scan(body, 0, m.x0 + i * m.dx, m.y0 + j * m.dy, m.dx);
        }
    }
    std::printf("    %d faces, %d partly open over the turn, %d differ\n", faces, partly, differ);
    CHECK(partly > 1000);
    CHECK(differ == 0);
}

TEST(cutcell3d_swept_apertures_account_for_the_volume_change_of_a_moving_body) {
    // A sphere, a cube along the axes and a block with edges parallel to the y planes only, translated obliquely by less than half a cell: with its faces' open fractions averaged over the move (swept_apertures3, exact
    // for a translation) every change of a cell's fluid volume is accounted for by its faces, to the geometries' own rounding of the fluid
    // volume (the body of the second pose is built at its centre, not moved); the trapezoid rule on the two poses misses 8e-2 of a cell
    const Mesh m = generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 16, 16, 16);
    const double r = 0.27, edge = 0.25 * m.dx, T[3] = {0.31 * m.dx, -0.22 * m.dy, 0.13 * m.dz};
    const double c1 = std::cos(0.4), s1 = std::sin(0.4), I3[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    // (the block turned about its own x axis first: its edges along x stay in planes of constant y)
    const double c2 = std::cos(0.5), s2 = std::sin(0.5), Rb[3][3] = {{c1, s1 * s2, s1 * c2}, {0, c2, -s2}, {-s1, c1 * s2, c1 * c2}};
    for (const int kind : {0, 1, 2}) {
        const char* name = kind == 0 ? "sphere" : kind == 1 ? "cube along the axes" : "tilted block";
        const auto body = [&](double x, double y, double z) { return kind == 0 ? sphere_tri_mesh(x, y, z, r, edge) : cube_mesh(x, y, z, 0.207, kind == 1 ? I3 : Rb); };
        const TriMesh b0 = body(0.5, 0.5, 0.5), b1 = body(0.5 + T[0], 0.5 + T[1], 0.5 + T[2]);
        const CutGeometry3 a = build_cut_geometry3(m, b0), b = build_cut_geometry3(m, b1);
        const int nx = m.nx, ny = m.ny, nz = m.nz, stride[3] = {1, nx, nx * ny};
        std::vector<long long> faces;
        for (const CutGeometry3* g : {&a, &b})
            for (const int c : g->cut) {
                const int idx[3] = {c % nx, (c / nx) % ny, c / (nx * ny)}, nd[3] = {nx, ny, nz};
                for (int d = 0; d < 3; ++d) {
                    if (idx[d] > 0) faces.push_back(3LL * (c - stride[d]) + d);
                    if (idx[d] < nd[d] - 1) faces.push_back(3LL * c + d);
                }
            }
        std::sort(faces.begin(), faces.end());
        faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
        std::vector<SweptFace> sf;
        for (const long long f : faces) {
            const int lo = static_cast<int>(f / 3), d = static_cast<int>(f % 3);
            const int idx[3] = {lo % nx, (lo / nx) % ny, lo / (nx * ny)};
            sf.push_back({d, idx[0] + (d == 0 ? 1 : 0), idx[1] + (d == 1 ? 1 : 0), idx[2] + (d == 2 ? 1 : 0), a.face_beta(m, lo, 2 * d + 1),
                          b.face_beta(m, lo, 2 * d + 1)});
        }
        // from the new pose back to the old one (as the moves do)
        const std::vector<double> avg = swept_apertures3(m, b1, {-T[0], -T[1], -T[2]}, sf);
        const double A[3] = {m.dy * m.dz, m.dx * m.dz, m.dx * m.dy}, V = m.cell_volume();
        const auto defects = [&](bool trapezoid, double& worst, double& sum) {
            std::map<long long, double> bb;   // (lower cell, axis) -> averaged open fraction
            for (size_t k = 0; k < faces.size(); ++k) bb[faces[k]] = trapezoid ? 0.5 * (sf[k].b0 + sf[k].b1) : avg[k];
            worst = sum = 0.0;
            for (int c = 0; c < m.num_cells(); ++c) {
                const int idx[3] = {c % nx, (c / nx) % ny, c / (nx * ny)}, nd[3] = {nx, ny, nz};
                double flow = 0.0;
                for (int d = 0; d < 3; ++d) {
                    const auto beta = [&](int lo) {
                        const auto it = bb.find(3LL * lo + d);
                        return it != bb.end() ? it->second : a.face_beta(m, lo, 2 * d + 1);
                    };
                    const double up = idx[d] < nd[d] - 1 ? beta(c) : 1.0, down = idx[d] > 0 ? beta(c - stride[d]) : 1.0;
                    flow += (up - down) * A[d] * T[d];
                }
                const double dd = b.alpha_of(c) - a.alpha_of(c) + flow / V;
                worst = std::max(worst, std::abs(dd));
                sum += dd;
            }
        };
        double w, s, wt, st;
        defects(false, w, s);
        defects(true, wt, st);
        std::printf("    %s: largest volume defect %.2e (trapezoid on the two poses %.2e), sums %.1e, %.1e\n", name, w, wt, s, st);
        CHECK(w < 1e-9);
        if (kind != 1) CHECK(wt > 1e-2);   // (the defect the averages remove; the cube's sides cross no plane)
        // (the faces cancel in the sum: what is left is the geometries' own rounding of the fluid volume, the same for both)
        CHECK(std::abs(s - st) < 1e-11 && std::abs(s) < 1e-9);
    }
}

TEST(cellcut_partition_weight_covers_the_wall_band) {
    // The cost weight of the ranks' partition (CellFluxEngine::partition_weight, geometry only) marks every band cell of the wall (the cut
    // cells and their fluid neighbours, whose fits, face states and balances a rank computes) and not many more, on the quadtree and the
    // octree; after a move of the body it follows the new pose.
    for (const int dim : {2, 3}) {
        Simulation a;
        if (dim == 2) {
            amr_cut_setup(a, "IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "40"}, {"ny", "20"}, {"use_mpi", "false"}, {"use_amr", "true"},
                                                         {"amr_max_level", "2"}});
        } else {
            SimParams sp = moving_cut3_params(false, "wall", "16", "8", "8");
            sp.use_amr = true;
            sp.amr_max_level = 2;
            a.setup(sp, false);
            a.initialize_field();
            CHECK(a.cell_engine->cut_ready());
        }
        CellMesh& cm = *a.cells;
        CellFluxEngine& eng = *a.cell_engine;
        const int M = cm.max_level, K = dim == 3 ? kCutBandWeight3 : kCutBandWeight2;
        const auto check = [&](const char* when) {
            std::set<std::array<int, 3>> band;
            if (dim == 3) {
                const CutWall3& w = *eng.cut_wall3();
                const CutGeometry3& g = w.geometry();
                const Mesh& wm = w.mesh();
                for (const int c : w.band_cells()) band.insert({g.i0 + c % wm.nx, g.j0 + (c / wm.nx) % wm.ny, g.k0 + c / (wm.nx * wm.ny)});
            } else {
                const CutWall2& w = *eng.cut_wall2();
                const CutGeometry& g = w.geometry();
                const Mesh& wm = w.mesh();
                for (const int c : w.band_cells()) band.insert({g.i0 + c % wm.nx, g.j0 + c / wm.nx, 0});
            }
            int missed = 0, heavy = 0, coarse = 0;
            for (const auto& b : band)
                if (eng.partition_weight(cm, M, b[0], b[1], b[2]) != K) ++missed;
            for (int l = 0; l < cm.num_leaves(); ++l)
                if (eng.partition_weight(cm, cm.level[l], cm.ci[l], cm.cj[l], cm.ck[l]) != 1) {
                    ++heavy;
                    if (cm.level[l] != M) ++coarse;
                }
            std::printf("    %d-D, %s: %zu band cells, %d missed; %d leaves weighted %d (%d not at the finest level)\n", dim, when, band.size(), missed,
                        heavy, K, coarse);
            CHECK(band.size() > 20);
            CHECK(missed == 0);
            CHECK(coarse == 0);
            CHECK(heavy >= static_cast<int>(band.size()));
            CHECK(heavy <= 2 * static_cast<int>(band.size()));
        };
        check("at the start");
        if (dim == 3) {
            const double h = cm.dx(M);
            amr_cut_move(a, a.prescribed_pose(0.9 * h), 0.9 * h);
            CHECK(eng.cut_ready());
            check("after a move");
        }
    }
}

TEST(cutcell_circle_on_a_grid_node_is_mirror_symmetric) {
    // A circle centred on a grid node of a 160 x 80 mesh (radius 4 cells): fluid fractions, apertures and merge roots of a cell and its
    // mirror about the horizontal axis through the centre agree (fractions to roundoff, choices exactly).
    const Mesh m = generate_cartesian_mesh(4.0, 2.0, 160, 80);
    const CutGeometry g = build_cut_geometry(m, circle_polygon(1.0, 1.0, 0.1));
    const int nx = m.nx, ny = m.ny;
    int bad = 0;
    const auto mirror = [&](int c) { return m.cell(c % nx, ny - 1 - c / nx); };
    for (int c = 0; c < m.num_cells(); ++c) {
        const int d = mirror(c);
        const bool frac = std::abs(g.alpha[c] - g.alpha[d]) > 1e-12;
        const int rc = g.root[c], rd = g.root[d];
        const bool root = (rc == c) != (rd == d) || (rc != c && mirror(rc) != rd);
        if ((frac || root) && bad++ < 12)
            std::printf("    cell (%d, %d): alpha %.17g vs %.17g, root %d vs mirror %d\n", c % nx, c / nx, g.alpha[c], g.alpha[d], rc, rd);
    }
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            const double a = g.beta[m.xface(i, j)], b = g.beta[m.xface(i, ny - 1 - j)];
            if (std::abs(a - b) > 1e-12 && bad++ < 24) std::printf("    x-face (%d, %d): beta %.17g vs %.17g\n", i, j, a, b);
        }
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const double a = g.beta[m.yface(i, j)], b = g.beta[m.yface(i, ny - j)];
            if (std::abs(a - b) > 1e-12 && bad++ < 24) std::printf("    y-face (%d, %d): beta %.17g vs %.17g\n", i, j, a, b);
        }
    CHECK(bad == 0);
}

namespace {
// A square body in a no-slip box of 20 x 20 cells (h = 2.5 / 64, cells 7 .. 12), its four edges leaving the fluid fraction f in the edge cells.
SimParams square_in_box_params(double f, double mu, int nz, const fs::path& file) {
    const double h = 2.5 / 64.0, x0 = (7 + f) * h, side = (13 - f - (7 + f)) * h;
    char sx[64], scx[64], sc[64], sh[64], smu[64], sn[16], snz[16], sLz[64];
    std::snprintf(sx, sizeof sx, "%.17g", x0);
    std::snprintf(sc, sizeof sc, "%.17g", side);
    std::snprintf(scx, sizeof scx, "%.17g", x0 + 0.25 * side);   // (the file's origin sits at the quarter chord)
    std::snprintf(sh, sizeof sh, "%.17g", 20 * h);
    std::snprintf(smu, sizeof smu, "%.17g", mu);
    std::snprintf(sn, sizeof sn, "%d", 20);
    std::snprintf(snz, sizeof snz, "%d", nz);
    std::snprintf(sLz, sizeof sLz, "%.17g", nz * h);
    const std::string fp = file.string();
    return params_for("IBM Flow over Cylinder",
                      {{"ibm_wall", "cut"}, {"ibm_shape", "Airfoil"}, {"ibm_file", fp.c_str()}, {"ibm_chord", sc}, {"ibm_aoa", "0"},
                       {"ibm_cx", scx}, {"ibm_cy", sx}, {"nx", sn}, {"ny", sn}, {"Lx", sh}, {"Ly", sh}, {"nz", snz}, {"Lz", sLz},
                       {"bc_zmin", "periodic"}, {"bc_zmax", "periodic"}, {"use_mpi", "false"}, {"use_viscous", "true"}, {"mu", smu},
                       {"bc_xmin", "no_slip"}, {"bc_xmax", "no_slip"}, {"bc_ymin", "no_slip"}, {"bc_ymax", "no_slip"},
                       {"reconstruction", "muscl"}, {"time_scheme", "SSP Runge-Kutta 2"}});
}
}   // namespace

TEST(cutcell_implicit_diagonal_equals_the_derivative_of_the_viscous_residual) {
    // The point-implicit treatment of the small cells divides their momentum update by 1 - dt d / rho; d is the own-cell diagonal of the
    // viscous momentum residual (the wall shear and every viscous face), found by unit responses through the wall's own fit. It must equal the
    // central difference of the viscous residual with respect to the cell's own momentum: the difference of the residuals at viscosities 2 mu
    // and mu is the viscous part, the convective one cancels. At the gas at rest and at another density (d / rho).
    const fs::path file = tmp_dir() / "cut_square_unit.dat";
    std::ofstream(file) << "square\n0 0\n1 0\n1 1\n0 1\n";
    const double eps = 1e-6;
    double worst = 0.0;
    int compared = 0;
    for (const double f : {0.05, 0.12, 0.2, 0.3}) {
        for (const double rho : {1.0, 1.7}) {
            Simulation s1, s2;
            s1.setup(square_in_box_params(f, 0.1, 1, file), false);
            s2.setup(square_in_box_params(f, 0.2, 1, file), false);
            const CutWall2& wall = flat_wall2(s1);
            const Mesh& m = s1.mesh;
            const Field U0(static_cast<size_t>(m.num_cells()), s1.fluid.prim_to_cons({rho, 0.0, 0.0, 1.0, 0.0}));
            const auto viscous_part = [&](const Field& U) {
                Field Ra, Rb;
                flat_residual(s1, U, Ra);
                flat_residual(s2, U, Rb);
                for (size_t c = 0; c < Ra.size(); ++c)
                    for (int q = 0; q < kNVar; ++q) Rb[c][q] -= Ra[c][q];
                return Rb;
            };
            for (const CutWall2::ImplicitCell& e : wall.implicit_cells()) {
                const int c = flat_wall_cell(s1, e.cell);
                for (int a = 0; a < 2; ++a) {
                    Field Up = U0, Um = U0;
                    Up[c][1 + a] += eps;
                    Um[c][1 + a] -= eps;
                    const double fd = (viscous_part(Up)[c][1 + a] - viscous_part(Um)[c][1 + a]) / (2.0 * eps);
                    const double mine = e.d[a] / rho;
                    worst = std::max(worst, std::abs(fd - mine) / (std::abs(mine) + 1.0));
                    ++compared;
                }
            }
            std::printf("    f = %.2f, rho = %.1f: %zu cells, worst difference so far %.2e\n", f, rho, wall.implicit_cells().size(), worst);
        }
    }
    CHECK(compared > 0);
    CHECK(worst < 1e-5);
}

TEST(cutcell3d_implicit_diagonal_equals_the_derivative_of_the_viscous_residual) {
    // As the 2-D test, on the 3-D wall: a square extruded over 8 layers with a periodic z (three does not divide eight: the colours of z
    // follow the period), a sphere, and half a sphere on a plane of symmetry (its first small cells touch the plane: a cell and its mirror image move
    // together); the three momentum components, at the gas at rest and at another density.
    const fs::path file = tmp_dir() / "cut_square_unit3.dat";
    std::ofstream(file) << "square\n0 0\n1 0\n1 1\n0 1\n";
    const double eps = 1e-6;
    double worst = 0.0;
    int compared = 0;
    struct Row {
        const char* name;
        double f;
    };
    for (const Row row : {Row{"extruded", 0.05}, Row{"extruded", 0.2}, Row{"sphere", 0.0}, Row{"half sphere", -1.0}}) {
        const bool sphere = row.f <= 0.0, half = row.f < 0.0;
        const auto make = [&](double mu) {
            if (!sphere) return square_in_box_params(row.f, mu, 8, file);
            char smu[64];
            std::snprintf(smu, sizeof smu, "%.17g", mu);
            return params_for("IBM Flow over Cylinder",
                              {{"ibm_wall", "cut"}, {"ibm_shape", "Sphere"}, {"ibm_cx", "0.5"}, {"ibm_cy", "0.5"}, {"ibm_cz", half ? "0" : "0.5"}, {"ibm_radius", "0.2237"},
                               {"nx", "16"}, {"ny", "16"}, {"nz", "16"}, {"Lx", "1.0"}, {"Ly", "1.0"}, {"Lz", "1.0"}, {"use_mpi", "false"},
                               {"use_viscous", "true"}, {"mu", smu}, {"bc_xmin", "no_slip"}, {"bc_xmax", "no_slip"}, {"bc_ymin", "no_slip"},
                               {"bc_ymax", "no_slip"}, {"bc_zmin", half ? "wall" : "no_slip"}, {"bc_zmax", "no_slip"}, {"reconstruction", "muscl"},
                               {"time_scheme", "SSP Runge-Kutta 2"}});
        };
        for (const double rho : {1.0, 1.7}) {
            Simulation s1, s2;
            s1.setup(make(0.1), false);
            s2.setup(make(0.2), false);
            const CutWall3& wall = flat_wall3(s1);
            const Mesh& m = s1.mesh;
            const Field U0(static_cast<size_t>(m.num_cells()), s1.fluid.prim_to_cons({rho, 0.0, 0.0, 1.0, 0.0}));
            const auto viscous_part = [&](const Field& U) {
                Field Ra, Rb;
                flat_residual(s1, U, Ra);
                flat_residual(s2, U, Rb);
                for (size_t c = 0; c < Ra.size(); ++c)
                    for (int q = 0; q < kNVar; ++q) Rb[c][q] -= Ra[c][q];
                return Rb;
            };
            int cells = 0;
            for (const CutWall3::ImplicitCell& e : wall.implicit_cells()) {
                const int c = flat_wall_cell(s1, e.cell);
                if (cells++ >= 12) break;   // (a dozen cells of each wall, each two residual pairs)
                for (int a = 0; a < 3; ++a) {
                    Field Up = U0, Um = U0;
                    Up[c][kMom[a]] += eps;
                    Um[c][kMom[a]] -= eps;
                    const double fd = (viscous_part(Up)[c][kMom[a]] - viscous_part(Um)[c][kMom[a]]) / (2.0 * eps);
                    const double mine = e.d[a] / rho;
                    worst = std::max(worst, std::abs(fd - mine) / (std::abs(mine) + 1.0));
                    ++compared;
                }
            }
            std::printf("    %s f = %.2f, rho = %.1f: %zu small cells, worst difference so far %.2e\n", row.name, row.f, rho,
                        wall.implicit_cells().size(), worst);
        }
    }
    CHECK(compared > 0);
    CHECK(worst < 1e-5);
}

namespace {
// The amplitude of the gas at rest in a no-slip box with a square body, after `steps` of the solver's own step (the full CFL step: the
// viscous budget), from a random 1e-8 perturbation of the cut and band cells; infinity when it is lost.
double implicit_amplitude(Simulation& s, int steps, bool implicit, double* mean_dt = nullptr) {
    const Mesh& m = s.mesh;
    const State rest = s.fluid.prim_to_cons({1.0, 0.0, 0.0, 1.0, 0.0});
    Field U(static_cast<size_t>(m.num_cells()), rest);
    unsigned long long st = 88172645463325252ULL;
    const auto rnd = [&] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return static_cast<double>(st >> 11) / 9007199254740992.0 - 0.5;
    };
    std::vector<int> idx;
    const std::vector<double> alpha = flat_alpha(s);
    for (int c = 0; c < m.num_cells(); ++c)
        if (alpha[static_cast<size_t>(c)] > 0.0 && alpha[static_cast<size_t>(c)] < 1.0) idx.push_back(c);
    for (const int c : idx)
        for (int q = 1; q < 3; ++q) U[c][q] += 1e-8 * rnd();
    // the run's own steps, or (explicit) the same stages without the scaling of the residual
    const ResidualFn res = [&](const Field& V, Field& R) { return flat_residual(s, V, R); };
    FlatRun run(s);
    if (!implicit) s.scheme->post_stage = [&](Field& V) { flat_post_stage(s, V); };
    double t = 0.0;
    for (int k = 0; k < steps; ++k) {
        const StepResult r = implicit ? run.step(U, t, 1e9) : s.scheme->step(U, res, s.dt_length, t, 1e9);
        t += r.dt;
        double a = 0.0;
        for (const int c : idx)
            for (int q = 1; q < 3; ++q) a = std::max(a, std::abs(U[c][q]));
        if (!std::isfinite(a) || a > 1e-2) return std::numeric_limits<double>::infinity();
    }
    if (mean_dt) *mean_dt = t / steps;
    double a = 0.0;
    for (const int c : idx)
        for (int q = 1; q < 3; ++q) a = std::max(a, std::abs(U[c][q]));
    return a;
}
}  // namespace

TEST(cutcell_implicit_small_cells_are_stable_at_the_full_viscous_step_and_the_explicit_control_is_not) {
    // A square in a closed no-slip box (the narrow-gap reproducers' geometry: the faces' fluid fraction f in the edge cells, 0.05 .. 0.2,
    // all under redistribution): from a 1e-8 perturbation the gas at rest must stay at rest for 3000 steps of the solver's own step with
    // the small cells' viscous own-cell diagonal implicit; with the term explicit (the residual not scaled) it grows without bound.
    const fs::path file = tmp_dir() / "cut_square_unit_stab.dat";
    std::ofstream(file) << "square\n0 0\n1 0\n1 1\n0 1\n";
    for (const double f : {0.05, 0.12, 0.2}) {
        double dt_imp = 0.0;
        Simulation s, c;
        s.setup(square_in_box_params(f, 0.1, 1, file), false);
        c.setup(square_in_box_params(f, 0.1, 1, file), false);
        const double a_imp = implicit_amplitude(s, 3000, true, &dt_imp);
        const double a_exp = implicit_amplitude(c, 3000, false);
        std::printf("    f = %.2f: step %.3e, amplitude after 3000 steps %.2e (implicit), %.2e (explicit control)\n", f, dt_imp, a_imp, a_exp);
        CHECK(flat_wall2(s).implicit_cells().size() > 0);
        CHECK(a_imp < 1e-6);
        if (f < 0.15) CHECK(!(a_exp < 1e-4));   // (at 0.2 the redistribution of the stage's change alone holds it)
    }
}

TEST(cutcell_implicit_step_conserves_mass_and_energy_and_leaves_the_inviscid_wall_alone) {
    // The scaling touches only the momentum of the small cells: a step of the viscous wall in a closed box keeps the fluid-fraction weighted
    // mass and energy to roundoff, and the residual of an inviscid wall is not scaled at all.
    const fs::path file = tmp_dir() / "cut_square_unit_cons.dat";
    std::ofstream(file) << "square\n0 0\n1 0\n1 1\n0 1\n";
    Simulation s;
    s.setup(square_in_box_params(0.1, 0.1, 1, file), false);
    const std::vector<double> alpha = flat_alpha(s);
    const Mesh& m = s.mesh;
    Field U(static_cast<size_t>(m.num_cells())), R;
    for (int c = 0; c < m.num_cells(); ++c) U[c] = test_state(s.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
    const auto totals = [&](const Field& V, double& mass, double& energy) {
        mass = energy = 0.0;
        for (int c = 0; c < m.num_cells(); ++c) {
            mass += alpha[static_cast<size_t>(c)] * V[c][0];
            energy += alpha[static_cast<size_t>(c)] * V[c][3];
        }
    };
    double m0, e0, m1, e1;
    totals(U, m0, e0);
    Field V = U;
    FlatRun run(s);
    double t = 0.0;
    for (int k = 0; k < 20; ++k) t += run.step(V, t, 1e9).dt;
    totals(V, m1, e1);
    std::printf("    20 steps: mass change %.2e, energy change %.2e of their totals\n", std::abs(m1 - m0) / m0, std::abs(e1 - e0) / e0);
    CHECK(std::abs(m1 - m0) < 1e-12 * m0);
    CHECK(std::abs(e1 - e0) < 1e-12 * e0);
    // the scaling touches only the momentum of the small cells: the mass and energy rows of a residual are its own, bit for bit
    {
        Field Rr;
        flat_residual(s, U, Rr);
        Field Rs = Rr;
        flat_scale(s, Rs, 1e-3);
        int changed = 0;
        bool rows = true, small_only = true;
        for (size_t c = 0; c < Rr.size(); ++c) {
            rows = rows && Rs[c][0] == Rr[c][0] && Rs[c][3] == Rr[c][3];
            if (Rs[c][1] != Rr[c][1] || Rs[c][2] != Rr[c][2]) {
                ++changed;
                small_only = small_only && alpha[c] < 0.5;
            }
        }
        CHECK(rows);
        CHECK(small_only);
        CHECK(changed > 0);
    }
    // a wall without viscosity
    Simulation inv;
    SimParams ip = square_in_box_params(0.1, 0.1, 1, file);
    ip.use_viscous = false;
    inv.setup(ip, false);
    flat_residual(inv, U, R);
    const Field before = R;
    flat_scale(inv, R, 1e-3);
    CHECK(R == before);
}

TEST(cutcell_implicit_moving_wall_energy_change_is_still_the_work_of_the_wall) {
    // A no-slip cylinder on a prescribed path in a closed box, small cells included: the residual the time scheme scales has the mass and
    // energy sums of the unscaled one (the energy sum equals the wall's power minus the convected part) and the scaling
    // leaves those two rows alone bit for bit, so a step's energy change is the work of the wall.
    SimParams sp = params_for("IBM Flow over Cylinder", {{"ibm_wall", "cut"}, {"nx", "160"}, {"ny", "80"}, {"use_mpi", "false"}});
    sp.bc_xmin = sp.bc_xmax = sp.bc_ymin = sp.bc_ymax = "no_slip";
    sp.use_viscous = true;
    sp.mu = 2e-2;
    sp.reconstruction = "muscl";
    sp.time_scheme = "SSP Runge-Kutta 2";
    sp.ibm_vx = 0.3;
    sp.ibm_vy = -0.2;
    sp.ibm_omega = 0.7;
    Simulation s;
    s.setup(sp, false);
    const Mesh& m = s.mesh;
    ImmersedBoundary::BodyPose pose;
    pose.x = 0.3 * m.dx;
    pose.y = -0.2 * m.dy;
    pose.u = 0.3;
    pose.v = -0.2;
    pose.omega = 0.7;
    flat_place(s, pose);
    Field U(static_cast<size_t>(m.num_cells())), R;
    for (int c = 0; c < m.num_cells(); ++c) U[c] = test_state(s.fluid, 3.0 * m.xc(c % m.nx), 3.0 * m.yc(c / m.nx));
    flat_residual(s, U, R);
    Field Rs = R;
    flat_scale(s, Rs, 1e-3);
    const std::vector<double> alpha = flat_alpha(s);
    double sm = 0.0, se = 0.0, am = 0.0, ae = 0.0;
    int changed = 0;
    bool rows = true;
    for (int c = 0; c < m.num_cells(); ++c) {
        const double a = alpha[static_cast<size_t>(c)] * m.cell_area();
        sm += a * Rs[c][0];
        se += a * Rs[c][3];
        am += a * std::abs(Rs[c][0]);
        ae += a * std::abs(Rs[c][3]);
        rows = rows && Rs[c][0] == R[c][0] && Rs[c][3] == R[c][3];
        changed += Rs[c][1] != R[c][1] || Rs[c][2] != R[c][2];
    }
    double cm = 0.0, ce = 0.0;
    for (const State& t : flat_wall2(s).wall_convected()) {
        cm += t[0];
        ce += t[3];
    }
    const double P = flat_wall2(s).wall_power();
    std::printf("    %d small cells scaled; mass residuals plus the convected part %.2e, energy minus the wall's power %.2e (power %.3e)\n", changed,
                std::abs(sm + cm) / am, std::abs(se + ce - P) / ae, P);
    CHECK(rows);
    CHECK(changed > 0);
    CHECK(std::abs(sm + cm) < 1e-13 * am);
    CHECK(std::abs(se + ce - P) < 1e-13 * ae);
    CHECK(P != 0.0);
}

TEST(cutcell_slivers_have_their_fluid_inside_the_cell) {
    // bodies whose sides lie on grid lines, or off them by a rounding up to 1e-7 of a cell, on cells of 1/16 to 1/4096 of the distance to the
    // origin: the centroid of every cut cell's fluid and the middle of its open faces must lie in the cell. A limit kCutMinFraction below the
    // rounding of the fluid fraction would keep cells whose centroid is noise
    double worst2 = 0.0, worst3 = 0.0, least2 = 1.0, least3 = 1.0;
    int slivers = 0, throws = 0;
    for (const int n : {16, 256, 4096})
        for (const double shift : {0.0, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-7})
            for (const double sign : {-1.0, 1.0})
                for (const double unit : {1.0, 0.3, 1.7}) {   // (0.3 and 1.7: the grid lines are not exact numbers)
                    Mesh m;
                    m.nx = n;
                    m.ny = 12;
                    m.Lx = unit;
                    m.Ly = 12 * (unit / n);
                    m.x0 = m.y0 = unit;
                    m.dx = m.Lx / m.nx;
                    m.dy = m.Ly / m.ny;
                    const double h = m.dx, d = sign * shift * std::max(1.0, shift < 2e-14 ? n : 1.0) * h;
                    // the body: cells n - 8 .. n - 4 along x and 4 .. 8 along y (and z), its sides moved by d
                    const double x0 = m.x0 + (n - 8) * m.dx + d, x1 = m.x0 + (n - 4) * m.dx + 0.37 * d;
                    const double y0 = m.y0 + 4 * m.dy - d, y1 = m.y0 + 8 * m.dy + 0.61 * d;
                    const auto off = [&](double c, double lo, double w) { return std::max({0.0, (lo - c) / w, (c - lo) / w - 1.0}); };
                    try {
                        const Polygon2D square{{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}};
                        const CutGeometry g = build_cut_geometry(m, square);
                        for (size_t q = 0; q < g.cut.size(); ++q) {
                            const int i = g.cut[q] % m.nx, j = g.cut[q] / m.nx;
                            const double a = g.alpha[static_cast<size_t>(g.cut[q])];
                            least2 = std::min(least2, a);
                            slivers += a < 1e-6;
                            worst2 = std::max({worst2, off(g.centroid[q][0], m.x0 + i * m.dx, m.dx), off(g.centroid[q][1], m.y0 + j * m.dy, m.dy)});
                        }
                    } catch (const std::exception&) {
                        ++throws;
                    }
                    Mesh m3 = m;
                    m3.nz = 12;
                    m3.Lz = m.Ly;
                    m3.z0 = unit;
                    m3.dz = m3.Lz / m3.nz;
                    TriMesh box;
                    for (const double z : {m3.z0 + 4 * m3.dz + d, m3.z0 + 8 * m3.dz - 0.83 * d})
                        for (const double y : {y0, y1})
                            for (const double x : {x0, x1}) box.v.push_back({x, y, z});
                    for (const std::array<int, 3>& t : std::array<std::array<int, 3>, 12>{{{0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}, {0, 1, 5}, {0, 5, 4},
                                                                                        {2, 6, 7}, {2, 7, 3}, {0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}}})
                        box.t.push_back(t);
                    try {
                        const CutGeometry3 g = build_cut_geometry3(m3, box);
                        for (size_t q = 0; q < g.cut.size(); ++q) {
                            const int c = g.cut[q], i = c % m3.nx, j = c / m3.nx % m3.ny, k = c / (m3.nx * m3.ny);
                            least3 = std::min(least3, g.alpha[q]);
                            slivers += g.alpha[q] < 1e-6;
                            worst3 = std::max({worst3, off(g.centroid[q][0], m3.x0 + i * m3.dx, m3.dx), off(g.centroid[q][1], m3.y0 + j * m3.dy, m3.dy),
                                               off(g.centroid[q][2], m3.z0 + k * m3.dz, m3.dz)});
                            for (size_t f = 0; f < 12; ++f) worst3 = std::max(worst3, g.beta[q][f / 2] * off(g.face_mid[q][f], 0.0, 1.0));   // (weighted: a face open by a rounding has no centroid)
                        }
                    } catch (const std::exception&) {
                        ++throws;
                    }
                }
    std::printf("    slivers %d, throws %d; centroid out of its cell by at most %.2e (2-D, least fraction %.1e), %.2e (3-D, %.1e) of a cell\n", slivers, throws,
                worst2, least2, worst3, least3);
    CHECK(slivers > 100);
    CHECK(throws == 0);
    CHECK(worst2 < 0.01);
    CHECK(worst3 < 0.01);
}

TEST(cutcell_a_body_that_touches_a_grid_line_does_not_cross_it) {
    // a circle about a grid node, its radius a whole number of cells: its extreme points touch grid lines. It crosses 8 R - 4 cells, whatever the
    // roundings of its coordinates at that scale and place; and it has the same fluid in a cell and in the cell's mirror
    for (const int R : {2, 5, 10})
        for (int s = 1; s <= 40; ++s) {
            const double h = 0.001 * s + 0.0003 * (s % 7);
            const int n = 8 * R, ic = 3 * R + s % 5, jc = 4 * R - s % 3;
            const Mesh m = generate_cartesian_mesh(n * h, n * h, n, n);
            const Polygon2D circle = circle_polygon(ic * h, jc * h, R * h);
            const CutGeometry g = build_cut_geometry(m, circle);
            CHECK(static_cast<int>(g.cut.size()) == 8 * R - 4);
            double most = 0.0, uneven = 0.0;
            for (const int c : g.cut) {
                const int i = c % n, j = c / n;
                most = std::max(most, g.alpha[static_cast<size_t>(c)]);
                uneven = std::max(uneven, std::abs(g.alpha[static_cast<size_t>(c)] - g.alpha[static_cast<size_t>(m.cell(i, 2 * jc - 1 - j))]));
            }
            CHECK(most < 1.0 - 1e-9);
            CHECK(uneven < 1e-10);
            // the window round the body has the same cells
            int i0 = 0, j0 = 0;
            const Mesh w = cut_window(m, circle, i0, j0);
            const CutGeometry gw = build_cut_geometry(w, circle, i0, j0);
            CHECK(gw.cut.size() == g.cut.size());
            for (size_t k = 0; k < std::min(gw.cut.size(), g.cut.size()); ++k)
                CHECK(gw.alpha[static_cast<size_t>(gw.cut[k])] == g.alpha[static_cast<size_t>(g.cut[k])]);
        }
    // a square with its sides on grid lines, moved by a rounding either way: the same whole cells
    const Mesh m = generate_cartesian_mesh(2.1, 2.1, 21, 21);
    for (const double e : {-2e-16, 0.0, 2e-16}) {
        const double a = 0.7 + e, b = 1.4 + e;
        const CutGeometry g = build_cut_geometry(m, Polygon2D{{{a, a}, {b, a}, {b, b}, {a, b}}});
        int solid = 0;
        double part = 0.0;
        for (int c = 0; c < m.num_cells(); ++c) {
            const double al = g.alpha[static_cast<size_t>(c)];
            solid += al == 0.0;
            if (al > 0.0) part = std::max(part, 1.0 - al);
        }
        CHECK(solid == 49);
        CHECK(part == 0.0);
    }
}

TEST(cellcut_blocks_round_the_wall_equal_the_face_list_bit_for_bit) {
    // The regular blocks of a run with a body keep clear of its wall (CellFluxEngine::mark_wall): speed bound, residual, states and wall work of a
    // body that crosses a finest region much wider than its band, against the same run on a mesh with all faces and the face list alone. No leaf
    // changes on the way: only CellAdaptor::follow_body moves the blocks. A quadtree and an octree, a fixed and a moving body, MUSCL and WENO5-Z.
    for (const int dim : {2, 3})
        for (const bool moving : {false, true})
            for (const bool weno : {false, true}) {
                SimParams p = dim == 2 ? moving_cut_params(false, true, "no_slip", "64", "32") : moving_cut3_params(true, "no_slip", "32", "16", "8");
                p.use_amr = true;
                p.amr_max_level = dim == 2 ? 2 : 1;
                p.amr_force_box = dim == 2 ? "0.3 3.5 0.2 1.8" : "0.2 3.6 0 2 0 1";
                if (dim == 3) {
                    p.ibm_radius = 0.2;
                    p.bc_ymin = p.bc_ymax = p.bc_zmin = p.bc_zmax = "periodic";
                }
                if (weno) {
                    p.reconstruction = "weno5";
                    p.time_scheme = "SSP Runge-Kutta 3";
                }
                p.ibm_vx = moving ? 1.0 : 0.0;
                p.ibm_vy = moving ? -0.4 : 0.0;
                if (!moving) p.ibm_vz = p.ibm_omega = 0.0;
                Simulation a, b;
                a.setup(p, false);
                b.setup(p, false);
                CHECK(a.cells->block_rule.on());
                b.cells->block_rule = BlockRule{};   // all faces: the engine takes the face list
                a.initialize_field();
                b.initialize_field();
                CellMesh &ma = *a.cells, &mb = *b.cells;
                CellFluxEngine &ea = *a.cell_engine, &eb = *b.cell_engine;
                CHECK(ma.level == mb.level && ma.ci == mb.ci && ma.cj == mb.cj && ma.ck == mb.ck && ma.faces.size() < mb.faces.size() && mb.blocks.empty());
                for (int l = 0; l < ma.num_leaves(); ++l)
                    ma.U[static_cast<size_t>(l)] = dim == 2 ? test_state(a.fluid, 3.0 * ma.xc(l), 3.0 * ma.yc(l)) : test_state3(a.fluid, ma.xc(l), ma.yc(l), ma.zc(l));
                mb.U = ma.U;
                const std::vector<int> leaves = ma.level;
                const auto count = [&] { return std::count(ma.inner.begin(), ma.inner.end(), char(1)); };
                const long long inner0 = count(), n = ma.num_leaves();
                const double h = ma.dx(ma.max_level);
                int again = 0;
                bool same = true, stale = false;
                Field ra, rb;
                int left = 3;   // moves after the blocks have been found again
                for (int k = 0; k < (moving ? 30 : 1) && same && left > 0; ++k) {
#ifdef _OPENMP
                    omp_set_num_threads(k % 3 == 0 ? 1 : k % 3 == 1 ? 3 : 7);
#endif
                    CHECK(ea.cut_band_holds(ma));
                    if (!ea.wall_clears_blocks(ma) && !stale) {   // what follow_body is for: a wall that comes to the blocks is an error, not a wrong flux
                        Simulation c;
                        c.setup(p, false);
                        c.initialize_field();
                        c.cells->U = Field(c.cells->U.size(), test_state(c.fluid, 0.3, 0.3));
                        try {
                            for (int q = 1; q < 40; ++q) amr_cut_move(c, c.prescribed_pose(0.4 * h * q), 0.4 * h);
                        } catch (const std::runtime_error& e) {
                            stale = std::string(e.what()).find("inside a regular block") != std::string::npos;   // (not the check of the travel of one move)
                        }
                        CHECK(stale);
                    }
                    again += a.cell_adaptor->follow_body() ? 1 : 0;
                    left -= again > 0 ? 1 : 0;
                    CHECK(!b.cell_adaptor->follow_body());
                    const double sa = ea.residual(ma, ma.U, ra), sb = eb.residual(mb, mb.U, rb);
                    same = sa == sb && sa > 0.0 && ra.size() == rb.size() && std::memcmp(ra.data(), rb.data(), ra.size() * sizeof(State)) == 0;
                    if (moving) {
                        amr_cut_move(a, a.prescribed_pose(0.4 * h * (k + 1)), 0.4 * h);
                        amr_cut_move(b, b.prescribed_pose(0.4 * h * (k + 1)), 0.4 * h);
                        same = same && std::memcmp(ma.U.data(), mb.U.data(), ma.U.size() * sizeof(State)) == 0 && ea.cut_work() == eb.cut_work();
                    }
                }
#ifdef _OPENMP
                omp_set_num_threads(omp_get_num_procs());
#endif
                CHECK(same);
                CHECK(ma.level == leaves);
                const long long inner1 = count();
                // found again over the tables of the way, against a mesh and an engine built from nothing at the last pose
                ma.refind_blocks();
                ea.build(ma);
                CellMesh anew(ma);
                if (dim == 2) anew.assign_leaves(std::vector<int>(ma.level), std::vector<int>(ma.ci), std::vector<int>(ma.cj));
                else anew.assign_leaves(std::vector<int>(ma.level), std::vector<int>(ma.ci), std::vector<int>(ma.cj), std::vector<int>(ma.ck));
                CellFluxEngine fresh(ea);
                fresh.build(anew);
                CHECK(anew.same_arrays(ma) && fresh.same_tables(ea));
                std::printf("    %d-D, %s, %s: %lld leaves, %lld -> %lld in blocks, blocks found again %d times\n", dim, moving ? "moving" : "fixed",
                            weno ? "WENO5-Z" : "MUSCL", n, inner0, inner1, again);
                CHECK(inner0 > n / 8 && inner1 > n / 8);
                CHECK(moving ? again > 0 && stale : again == 0);
            }
}

TEST(cellcut_blocks_follow_a_moving_wall_on_ranks) {
    // CellParallel::follow_body: the wall of a body that crosses a refined region comes to the regular blocks of the ranks' shares, which are then
    // built again over the same leaves. Steps with the wall moved after every finest substep and one remesh for the body on the way, on ranks
    // emulated by threads, against the serial run with all faces: the same state and wall work. The shadow check runs at every new share.
    for (const int dim : {2, 3})
        for (const bool weno : {false, true}) {
            if (dim == 3 && weno) continue;
            SimParams p = dim == 2 ? moving_cut_params(false, true, "no_slip", "64", "32") : moving_cut3_params(true, "no_slip", "32", "16", "8");
            p.use_amr = true;
            p.amr_max_level = 1;
            p.amr_force_box = dim == 2 ? "0.3 3.5 0.2 1.8" : "0.2 3.6 0 2 0 1";
            if (dim == 3) {
                p.ibm_radius = 0.2;
                p.bc_ymin = p.bc_ymax = p.bc_zmin = p.bc_zmax = "periodic";
            }
            if (weno) {
                p.reconstruction = "weno5";
                p.time_scheme = "SSP Runge-Kutta 3";
            }
            p.ibm_vx = 3.0;
            p.ibm_vy = -0.6;
            const int steps = dim == 2 ? 40 : 34;
            Field serial;
            double work = 0.0;
            for (const int ranks : {0, 2, 3, 5}) {
                if (dim == 3 && ranks == 5) continue;
                const int R = std::max(ranks, 1);
                std::vector<std::unique_ptr<Simulation>> sims;
                for (int r = 0; r < R; ++r) {   // (made here, not on the ranks' threads)
                    sims.push_back(std::make_unique<Simulation>());
                    sims.back()->setup(p, false);
                    if (ranks == 0) sims.back()->cells->block_rule = BlockRule{};   // the reference: all faces
                    sims.back()->initialize_field();
                }
                FakeHub hub(R);
                std::vector<Field> state(static_cast<size_t>(R));
                std::vector<double> works(static_cast<size_t>(R), 0.0);
                std::vector<int> again(static_cast<size_t>(R), 0);
                std::vector<long long> inner(static_cast<size_t>(R), 0);
                std::vector<std::string> error(static_cast<size_t>(R));
                const auto body = [&](int rank) {
                    try {
                        const size_t sr = static_cast<size_t>(rank);
                        Simulation& a = *sims[sr];
                        CellMesh& m = *a.cells;
                        CellFluxEngine& eng = *a.cell_engine;
                        const auto fill = [&](CellMesh& x) {
                            for (int c = 0; c < x.num_leaves(); ++c)
                                x.U[static_cast<size_t>(c)] = dim == 2 ? test_state(a.fluid, 3.0 * x.xc(c), 3.0 * x.yc(c)) : test_state3(a.fluid, x.xc(c), x.yc(c), x.zc(c));
                        };
                        std::unique_ptr<CellParallel> par;
                        if (ranks > 0) {
                            par = std::make_unique<CellParallel>(m, eng, hub.comm(rank));
                            par->poison = par->shadow = true;
                            CellMesh topo(m);
                            topo.block_rule = BlockRule{};
                            topo.set_faceless(true);
                            par->resume_share(topo, fill);
                        } else {
                            fill(m);
                        }
                        std::unique_ptr<TimeScheme> ts = make_time_scheme(parse_time_scheme(p.time_scheme), 0.4);
                        CellAdvance adv(m, eng, *ts);
                        adv.par = par.get();
                        adv.finest_moved = [&](double t_end, double dt_sub) {
                            a.amr_body_->geo = a.prescribed_pose(t_end);
                            eng.cut_move(m, m.U, dt_sub, ts->stage_weights());
                        };
                        const double dt = 0.1 * m.dx(1);   // 0.15 finest cells of travel per finest substep
                        for (int k = 0; k < steps; ++k) {
                            if (k == 3) {   // as Simulation does when the band has to follow the body
                                a.cell_adaptor->body_changed();
                                if (par) par->remesh(*a.cell_adaptor, true, false);
                                else a.cell_adaptor->remesh(true, false);
                                adv.follow_mesh();
                            }
                            CHECK(!par || eng.cut_band_holds(m));
                            if (par && par->follow_body()) {
                                ++again[sr];
                                adv.follow_mesh();
                            }
                            adv.step(dt, k * dt);
                            eng.solid_reset(m, m.U);
                            if (par) par->exchange_solid();
                        }
                        works[sr] = eng.cut_work();
                        if (par) {
                            inner[sr] = std::count(m.inner.begin(), m.inner.end(), char(1));
                            m.block_rule = BlockRule{};
                            par->globalize();
                        }
                        state[sr] = m.U;
                    } catch (const std::exception& e) {
                        error[static_cast<size_t>(rank)] = e.what();
                    }
                };
                std::vector<std::thread> threads;
                for (int r = 0; r < R; ++r) threads.emplace_back(body, r);
                for (std::thread& th : threads) th.join();
                for (const std::string& e : error) {
                    CHECK(e.empty());
                    if (!e.empty()) std::printf("    %s\n", e.c_str());
                }
                if (ranks == 0) {
                    serial = state[0];
                    work = works[0];
                    CHECK(std::isfinite(work) && work != 0.0);   // (a run that broke down would compare nothing)
                    continue;
                }
                bool same = true;
                for (int r = 0; r < R; ++r) {
                    const Field& u = state[static_cast<size_t>(r)];
                    same = same && u.size() == serial.size() && std::memcmp(u.data(), serial.data(), u.size() * sizeof(State)) == 0 && works[static_cast<size_t>(r)] == work;
                    CHECK(again[static_cast<size_t>(r)] == again[0]);
                }
                CHECK(same);
                CHECK(again[0] > 0);
                long long n = 0;
                for (const long long k : inner) n += k;
                CHECK(n > static_cast<long long>(serial.size()) / 10);
                std::printf("    %d-D, %s, %d ranks: %s, %lld of %zu leaves in blocks, shares built again %d times\n", dim, weno ? "WENO5-Z" : "MUSCL", ranks,
                            same ? "same bits" : "DIFFERS", n, serial.size(), again[0]);
            }
        }
}
