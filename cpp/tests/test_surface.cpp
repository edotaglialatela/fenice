// Bodies given by a triangulated surface: the STL reader, the checks, the inside test, the closest point, and the cut-cell wall of such a body
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_common.hpp"

#include "fv/CutCell.hpp"
#include "fv/CutWall.hpp"
#include "fv/Surface.hpp"

#include <cstdint>
#include <fstream>

namespace {

using V3 = std::array<double, 3>;

void write_stl_binary(const std::string& path, const TriMesh& b) {
    std::ofstream f(path, std::ios::binary);
    const std::string head(80, ' ');
    const std::uint32_t n = static_cast<std::uint32_t>(b.t.size());
    f.write(head.data(), 80);
    f.write(reinterpret_cast<const char*>(&n), 4);
    for (const auto& t : b.t) {
        float v[12] = {};
        for (int q = 0; q < 3; ++q)
            for (int d = 0; d < 3; ++d) v[3 + 3 * q + d] = static_cast<float>(b.v[static_cast<size_t>(t[static_cast<size_t>(q)])][static_cast<size_t>(d)]);
        const std::uint16_t attribute = 0;
        f.write(reinterpret_cast<const char*>(v), 48);
        f.write(reinterpret_cast<const char*>(&attribute), 2);
    }
}

void write_stl_text(const std::string& path, const TriMesh& b) {
    std::ofstream f(path);
    f.precision(17);
    f << "solid body\n";
    for (const auto& t : b.t) {
        f << " facet normal 0 0 0\n  outer loop\n";
        for (const int v : t) f << "   vertex " << b.v[static_cast<size_t>(v)][0] << " " << b.v[static_cast<size_t>(v)][1] << " " << b.v[static_cast<size_t>(v)][2] << "\n";
        f << "  endloop\n endfacet\n";
    }
    f << "endsolid body\n";
}

// a box [lo, hi] as 12 triangles, outward
TriMesh box_mesh(const V3& lo, const V3& hi) {
    TriMesh b;
    for (int k = 0; k < 8; ++k) b.v.push_back({(k & 1) ? hi[0] : lo[0], (k & 2) ? hi[1] : lo[1], (k & 4) ? hi[2] : lo[2]});
    const int q[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
    for (const auto& f : q) {
        b.t.push_back({f[0], f[1], f[2]});
        b.t.push_back({f[0], f[2], f[3]});
    }
    return b;
}

TriMesh joined(TriMesh a, const TriMesh& b) {
    const int n = static_cast<int>(a.v.size());
    a.v.insert(a.v.end(), b.v.begin(), b.v.end());
    for (const auto& t : b.t) a.t.push_back({t[0] + n, t[1] + n, t[2] + n});
    return a;
}

bool refused(const TriMesh& b, const char* what) {
    try {
        Surface s(b);
    } catch (const std::runtime_error& e) {
        std::printf("    %s: %s\n", what, e.what());
        return true;
    }
    return false;
}

double uniform(unsigned& seed) {   // the same numbers on every platform
    seed = seed * 1664525u + 1013904223u;
    return seed / 4294967296.0;
}

}  // namespace

TEST(surface_file_text_and_binary_give_back_the_surface) {
    const TriMesh b = sphere_tri_mesh(0.0, 0.0, 0.0, 0.5, 0.2);
    const std::string t = (tmp_dir() / "ball_text.stl").string(), x = (tmp_dir() / "ball_binary.stl").string();
    write_stl_text(t, b);
    write_stl_binary(x, b);
    const TriMesh bt = load_stl(t), bx = load_stl(x);
    CHECK(bt.t.size() == b.t.size() && bt.v.size() == b.v.size());   // the corners merged again
    CHECK(bx.t.size() == b.t.size() && bx.v.size() == b.v.size());
    CHECK(tri_mesh_volume(bt) == tri_mesh_volume(b) || std::abs(tri_mesh_volume(bt) / tri_mesh_volume(b) - 1.0) < 1e-14);
    CHECK_NEAR(tri_mesh_volume(bx) / tri_mesh_volume(b), 1.0, 1e-6);   // single precision
    {
        std::ofstream f(t, std::ios::app);
        f << "vertex 0 0\n";
    }
    bool threw = false;
    try {
        load_stl(t);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

TEST(surface_check_refuses_open_and_twisted_surfaces_and_turns_inverted_parts) {
    const TriMesh box = box_mesh({0, 0, 0}, {1, 2, 3});
    CHECK_NEAR(tri_mesh_volume(box), 6.0, 1e-14);
    TriMesh open = box, twisted = box, inverted = box;
    open.t.pop_back();
    std::swap(twisted.t[4][0], twisted.t[4][1]);
    for (auto& t : inverted.t) std::swap(t[1], t[2]);
    CHECK(refused(open, "a hole"));
    CHECK(refused(twisted, "a turned triangle"));
    CHECK(refused(joined(box, box), "the same part twice"));
    CHECK_NEAR(tri_mesh_volume(Surface(inverted).mesh()), 6.0, 1e-14);
    // two parts, one of them inside out, and a hollow body whose inner wall is given outwards
    const Surface two(joined(inverted, box_mesh({2, 0, 0}, {3, 1, 1})));
    CHECK_NEAR(tri_mesh_volume(two.mesh()), 7.0, 1e-14);
    const Surface hollow(joined(box, box_mesh({0.25, 0.25, 0.25}, {0.75, 0.75, 0.75})));
    CHECK_NEAR(tri_mesh_volume(hollow.mesh()), 6.0 - 0.125, 1e-14);
    CHECK(!hollow.contains(0.5, 0.5, 0.5) && hollow.contains(0.1, 0.1, 0.1) && !hollow.contains(1.1, 0.1, 0.1));
}

TEST(surface_inside_test_and_closest_point_match_the_formulas) {
    // a sphere: the facets lie at most the sagitta inside it, so farther from it than that no point is on the wrong side and the distances
    // agree within the sagitta; a box: exact, also for rays through edges, corners and faces
    const double r = 0.5, edge = 0.05;
    const TriMesh b = sphere_tri_mesh(0.1, -0.2, 0.3, r, edge);
    const Surface s(b);
    double sag = 0.0;
    for (const auto& t : b.t) {
        V3 m{};
        for (const int v : t)
            for (size_t d = 0; d < 3; ++d) m[d] += b.v[static_cast<size_t>(v)][d] / 3.0;
        sag = std::max(sag, r - std::sqrt((m[0] - 0.1) * (m[0] - 0.1) + (m[1] + 0.2) * (m[1] + 0.2) + (m[2] - 0.3) * (m[2] - 0.3)));
    }
    unsigned seed = 7;
    int wrong = 0;
    double off = 0.0, tilt = 0.0;
    for (int k = 0; k < 20000; ++k) {
        const V3 p = {0.1 + 1.6 * (uniform(seed) - 0.5), -0.2 + 1.6 * (uniform(seed) - 0.5), 0.3 + 1.6 * (uniform(seed) - 0.5)};
        const V3 e = {p[0] - 0.1, p[1] + 0.2, p[2] - 0.3};
        const double q = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]), d = q - r;
        if (std::abs(d) > 1.01 * sag && s.contains(p[0], p[1], p[2]) != (d < 0.0)) ++wrong;
        V3 w, n;
        s.closest(p, w, n);
        const double ds = std::sqrt((p[0] - w[0]) * (p[0] - w[0]) + (p[1] - w[1]) * (p[1] - w[1]) + (p[2] - w[2]) * (p[2] - w[2]));
        off = std::max(off, std::abs(ds - std::abs(d)));
        if (d > 0.1) tilt = std::max(tilt, 1.0 - (n[0] * e[0] + n[1] * e[1] + n[2] * e[2]) / q);
    }
    std::printf("    sphere: sagitta %.2e, %d points on the wrong side, distance off by at most %.2e, 1 - cos of the normal's tilt %.1e\n", sag, wrong, off, tilt);
    CHECK(wrong == 0);
    CHECK(off <= 1.01 * sag);
    CHECK(tilt < 5e-3);

    const Surface box(box_mesh({0, 0, 0}, {1, 1, 1}));
    int bad = 0;
    double worst = 0.0;
    for (int k = -1; k <= 5; ++k)   // (points in the planes and on the diagonals of the faces included)
        for (int j = -1; j <= 5; ++j)
            for (int i = -1; i <= 5; ++i) {
                const V3 p = {0.25 * i, 0.25 * j, 0.25 * k};
                const bool in = i > 0 && i < 4 && j > 0 && j < 4 && k > 0 && k < 4, out = i < 0 || i > 4 || j < 0 || j > 4 || k < 0 || k > 4;
                if ((in || out) && box.contains(p[0], p[1], p[2]) != in) ++bad;
                double d2 = 0.0, inner = 1e300;
                for (const double x : p) {
                    const double g = std::max({-x, x - 1.0, 0.0});
                    d2 += g * g;
                    inner = std::min({inner, x, 1.0 - x});
                }
                V3 w, n;
                box.closest(p, w, n);
                const double ds = std::sqrt((p[0] - w[0]) * (p[0] - w[0]) + (p[1] - w[1]) * (p[1] - w[1]) + (p[2] - w[2]) * (p[2] - w[2]));
                worst = std::max(worst, std::abs(ds - (in ? inner : std::sqrt(d2))));
                worst = std::max(worst, std::abs(n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0));
            }
    CHECK(bad == 0);
    CHECK(worst < 1e-14);
}

TEST(surface_curvature_of_a_sphere_and_a_flat_face) {
    // 1 / r in both tangential directions on a finely triangulated sphere, nothing along the normal; zero on a flat face
    const double r = 0.4;
    const Surface s(sphere_tri_mesh(0.0, 0.0, 0.0, r, 0.01));
    unsigned seed = 3;
    double worst = 0.0;
    for (int k = 0; k < 200; ++k) {
        V3 p = {uniform(seed) - 0.5, uniform(seed) - 0.5, uniform(seed) - 0.5}, w, n;
        const double l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        for (double& x : p) x *= 0.6 / l;
        s.closest(p, w, n);
        double K[6];
        s.curvature(w, n, 0.1, K);
        const double ref[6] = {(1 - n[0] * n[0]) / r, -n[0] * n[1] / r, -n[0] * n[2] / r, (1 - n[1] * n[1]) / r, -n[1] * n[2] / r, (1 - n[2] * n[2]) / r};
        for (int q = 0; q < 6; ++q) worst = std::max(worst, std::abs(K[q] - ref[q]) * r);
    }
    std::printf("    sphere: curvature off by at most %.3f of 1 / r\n", worst);
    CHECK(worst < 0.1);
    const Surface box(box_mesh({0, 0, 0}, {1, 1, 1}));
    double K[6];
    box.curvature({1.0, 0.5, 0.45}, {1.0, 0.0, 0.0}, 0.1, K);
    for (const double v : K) CHECK(std::abs(v) < 1e-12);
}

TEST(surface_thin_parts_are_counted) {
    // a plate of a third of a cell inside one layer of cells: every cell it crosses holds both faces; a thick box has none but at its edges
    const Mesh m = generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 20, 20, 20);
    const CutGeometry3 plate = build_cut_geometry3(m, Surface(box_mesh({0.2, 0.2, 0.51}, {0.8, 0.8, 0.527})).mesh());
    const CutGeometry3 box = build_cut_geometry3(m, Surface(box_mesh({0.21, 0.21, 0.21}, {0.79, 0.79, 0.79})).mesh());
    std::printf("    plate: %d of %zu cut cells, box: %d of %zu\n", cut_thin_cells3(plate), plate.cut.size(), cut_thin_cells3(box), box.cut.size());
    CHECK(cut_thin_cells3(plate) >= 100);
    CHECK(cut_thin_cells3(box) == 0);
}

TEST(surface_body_keeps_a_gas_at_rest_uniform_and_octree) {
    // a turned box read from a file, slip and no-slip: the residual of a gas at rest vanishes on the uniform mesh and across level jumps
    const std::string file = (tmp_dir() / "box.stl").string();
    TriMesh b = box_mesh({-0.21, -0.17, -0.19}, {0.21, 0.17, 0.19});
    for (V3& p : b.v) {   // a turn about x; ibm_aoa adds one about z
        const double y = p[1], z = p[2];
        p[1] = 0.8 * y - 0.6 * z;
        p[2] = 0.6 * y + 0.8 * z;
    }
    write_stl_text(file, b);
    for (const char* visc : {"false", "true"})
        for (const char* amr : {"false", "true"}) {
            const char* w = visc[0] == 't' ? "no_slip" : "wall";
            const bool ad = amr[0] == 't';
            Params pr = baseline_defaults();
            pr.merge(get_test_case("IBM Flow over Cylinder").defaults);
            pr.set("test_case", "IBM Flow over Cylinder");
            pr.set("output_root", tmp_dir().string());
            const std::vector<std::pair<const char*, const char*>> kv = {
                {"ibm_shape", "Surface"}, {"ibm_file", file.c_str()}, {"ibm_aoa", "20"}, {"ibm_cx", "1.013"}, {"ibm_cy", "0.497"}, {"ibm_cz", "0.504"},
                {"ibm_chord", "0.42"}, {"Lx", "2"}, {"Ly", "1"}, {"Lz", "1"}, {"nx", ad ? "16" : "64"}, {"ny", ad ? "8" : "32"}, {"nz", ad ? "8" : "32"},
                {"use_viscous", visc}, {"use_mpi", "false"}, {"use_amr", amr}, {"amr_max_level", "2"}, {"reconstruction", "muscl"}, {"bc_xmin", w},
                {"bc_xmax", w}, {"bc_ymin", w}, {"bc_ymax", w}, {"bc_zmin", w}, {"bc_zmax", w}};
            for (const auto& [k, v] : kv) pr.set(k, v);
            Simulation s;
            s.setup(SimParams::from(pr), false);
            double worst = 0.0;
            Field R;
            if (ad) {
                s.initialize_field();
                CellMesh& cm = *s.cells;
                CHECK(s.cell_engine->cut_ready());
                for (State& u : cm.U) u = s.fluid.prim_to_cons({1.0, 0.0, 0.0, 100.0, 0.0});
                s.cell_engine->residual(cm, cm.U, R);
                for (int l = 0; l < cm.num_leaves(); ++l)
                    if (s.cell_engine->fluid_fraction(cm, l) > 0.0)
                        for (const double q : R[static_cast<size_t>(l)]) worst = std::max(worst, std::abs(q));
            } else {
                Field U(static_cast<size_t>(s.mesh.num_cells()), s.fluid.prim_to_cons({1.0, 0.0, 0.0, 100.0, 0.0}));
                s.residual(U, R);
                const CutGeometry3 g = build_cut_geometry3(s.mesh, s.ibm->surface()->mesh());
                for (int c = 0; c < s.mesh.num_cells(); ++c)
                    if (!g.solid[static_cast<size_t>(c)])
                        for (const double q : R[static_cast<size_t>(c)]) worst = std::max(worst, std::abs(q));
            }
            std::printf("    %s, %s: worst residual at rest %.2e\n", visc[0] == 't' ? "no-slip" : "slip", ad ? "octree" : "uniform", worst);
            CHECK(worst < 1e-9);
        }
}
