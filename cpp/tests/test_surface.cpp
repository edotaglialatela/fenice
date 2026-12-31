// Bodies given by a triangulated surface: the STL reader, the checks, the inside test, the closest point, and the cut-cell wall of such a body
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_common.hpp"

#include "fv/CutCell.hpp"
#include "fv/CutWall.hpp"
#include "fv/Surface.hpp"

#include <cstdint>
#include <fstream>
#include <map>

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

// A hollow body leaves only roundings on the faces of the air inside its pocket: no cell there may count as cut. (A cell without a piece of
// the wall is cut only by a face that is closed, whole or in part, by more than roundings: a solid neighbour, a side on the grid plane.)
TEST(surface_hollow_body_makes_no_cut_cells_in_its_pocket) {
    // a block of 5 x 4 x 4 with a pocket of 3 x 3 x 2 open at the top, made of cubes a sixth of that: many small triangles, whose slices
    // are loops of many points (with a few large triangles the areas cancel exactly)
    const int fine = 6, n[3] = {5 * fine, 4 * fine, 4 * fine};
    const auto in = [&](int i, int j, int k) {
        if (i < 0 || j < 0 || k < 0 || i >= n[0] || j >= n[1] || k >= n[2]) return false;
        return !(i >= fine && i < 4 * fine && j >= fine && k >= fine && k < 3 * fine);
    };
    TriMesh block;
    std::map<std::array<int, 3>, int> number;
    const auto vertex = [&](const std::array<int, 3>& q) {
        const auto it = number.emplace(q, static_cast<int>(block.v.size()));
        if (it.second) block.v.push_back({double(q[0]), double(q[1]), double(q[2])});
        return it.first->second;
    };
    for (int k = 0; k < n[2]; ++k)
        for (int j = 0; j < n[1]; ++j)
            for (int i = 0; i < n[0]; ++i)
                for (int sd = 0; sd < 6 && in(i, j, k); ++sd) {
                    const size_t d = static_cast<size_t>(sd / 2), u = (d + 1) % 3, w = (d + 2) % 3;
                    std::array<int, 3> nb = {i, j, k};
                    nb[d] += sd % 2 ? 1 : -1;
                    if (in(nb[0], nb[1], nb[2])) continue;
                    std::array<int, 3> c[4];
                    for (size_t q = 0; q < 4; ++q) {
                        c[q] = {i, j, k};
                        c[q][d] += sd % 2;
                        c[q][u] += q == 1 || q == 2;
                        c[q][w] += q >= 2;
                    }
                    int id[4];
                    for (size_t q = 0; q < 4; ++q) id[q] = vertex(c[sd % 2 ? q : 3 - q]);
                    block.t.push_back({id[0], id[1], id[2]});
                    block.t.push_back({id[0], id[2], id[3]});
                }
    const Mesh m = generate_cartesian_mesh_3d(2.0, 2.0, 2.0, 40, 40, 40, 0.0, 0.0, 0.0);
    long long cut = 0, fake = 0;
    for (int pose = 0; pose < 6; ++pose) {
        const double a = 0.31 * pose + 0.1, b = 0.23 * pose + 0.2, ca = std::cos(a), sa = std::sin(a), cb = std::cos(b), sb = std::sin(b);
        TriMesh body = block;
        for (V3& q : body.v) {
            const double x = 0.21 * (q[0] / fine - 2.5), y = 0.21 * (q[1] / fine - 2.0), z = 0.21 * (q[2] / fine - 2.0), x1 = ca * x - sa * y, y1 = sa * x + ca * y;
            q = {1.0 + x1, 1.0 + cb * y1 - sb * z, 1.0 + sb * y1 + cb * z};
        }
        const Surface surface(body);
        const CutGeometry3 g = build_cut_geometry3(m, surface.mesh());
        cut += static_cast<long long>(g.cut.size());
        for (size_t k = 0; k < g.cut.size(); ++k) {
            const int c = g.cut[k];
            const std::array<double, 3> x = {m.xc(c % m.nx), m.yc(c / m.nx % m.ny), m.zc(c / (m.nx * m.ny))};
            std::array<double, 3> w{}, normal{};
            surface.closest(x, w, normal);
            const double far = std::max({std::abs(x[0] - w[0]) / m.dx, std::abs(x[1] - w[1]) / m.dy, std::abs(x[2] - w[2]) / m.dz});
            double closed = 0.0;
            for (const double open : g.beta[k]) closed = std::max(closed, 1.0 - open);
            if (far > 0.5 + 1e-9 && closed < cut_min_fraction(m)) ++fake;   // the nearest wall is outside the cell
        }
    }
    std::printf("    %lld cut cells, %lld of them closed by roundings only\n", cut, fake);
    CHECK(cut > 10000);
    CHECK(fake == 0);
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

TEST(surface_sparse_ghosts_equal_the_dense_table_with_overlapping_neighbourhoods) {
    const Mesh m = generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 48, 19, 17);
    const auto surface = std::make_shared<Surface>(box_mesh({0.07, 0.13, 0.17}, {0.92, 0.81, 0.78}));
    ImmersedBoundary dense(m, surface, 1.0, 1.0), sparse = dense;
    dense.enable_ghost_cells(m, false, false);
    std::vector<int> candidates;
    for (int c = 0; c < m.num_cells(); ++c)
        if (dense.mask()[static_cast<size_t>(c)] || c % 5 == 0) candidates.push_back(c);
    sparse.enable_ghost_cells_sparse(m, false, false, candidates);
    CHECK(!dense.ghost_cell_list().empty());
    CHECK(sparse.ghost_cell_list() == dense.ghost_cell_list());
    CHECK(sparse.ghost_ratios() == dense.ghost_ratios());
    CHECK(sparse.ghost_reads() == dense.ghost_reads());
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
                flat_residual(s, U, R);
                const CutGeometry3 g = build_cut_geometry3(s.mesh, s.ibm->surface()->mesh());
                for (int c = 0; c < s.mesh.num_cells(); ++c)
                    if (!g.solid[static_cast<size_t>(c)])
                        for (const double q : R[static_cast<size_t>(c)]) worst = std::max(worst, std::abs(q));
            }
            std::printf("    %s, %s: worst residual at rest %.2e\n", visc[0] == 't' ? "no-slip" : "slip", ad ? "octree" : "uniform", worst);
            CHECK(worst < 1e-9);
        }
}

namespace {

// v turned by the vector w (its length the angle, its direction the axis; the formula of the rotation about an axis)
V3 turned(const V3& v, const V3& w) {
    const double a = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (a == 0.0) return v;
    const V3 e = {w[0] / a, w[1] / a, w[2] / a};
    const V3 x = {e[1] * v[2] - e[2] * v[1], e[2] * v[0] - e[0] * v[2], e[0] * v[1] - e[1] * v[0]};
    const double dot = e[0] * v[0] + e[1] * v[1] + e[2] * v[2], c = std::cos(a), s = std::sin(a);
    return {c * v[0] + s * x[0] + (1.0 - c) * dot * e[0], c * v[1] + s * x[1] + (1.0 - c) * dot * e[1], c * v[2] + s * x[2] + (1.0 - c) * dot * e[2]};
}

// every face of the cut cells of a or b (lower cell, axis), and as swept_apertures3 takes them
void faces_of(const Mesh& m, const CutGeometry3& a, const CutGeometry3& b, std::vector<std::array<int, 2>>& at, std::vector<SweptFace>& sf) {
    const int stride[3] = {1, m.nx, m.nx * m.ny}, nd[3] = {m.nx, m.ny, m.nz};
    for (const CutGeometry3* g : {&a, &b})
        for (const int c : g->cut) {
            const int idx[3] = {c % m.nx, (c / m.nx) % m.ny, c / (m.nx * m.ny)};
            for (int d = 0; d < 3; ++d) {
                if (idx[d] > 0) at.push_back({c - stride[d], d});
                if (idx[d] < nd[d] - 1) at.push_back({c, d});
            }
        }
    std::sort(at.begin(), at.end());
    at.erase(std::unique(at.begin(), at.end()), at.end());
    for (const auto& [lo, d] : at) {
        const int idx[3] = {lo % m.nx, (lo / m.nx) % m.ny, lo / (m.nx * m.ny)};
        sf.push_back({d, idx[0] + (d == 0 ? 1 : 0), idx[1] + (d == 1 ? 1 : 0), idx[2] + (d == 2 ? 1 : 0), a.face_beta(m, lo, 2 * d + 1), b.face_beta(m, lo, 2 * d + 1)});
    }
}

}  // namespace

TEST(surface_body_at_a_pose_equals_the_surface_built_there) {
    // a body moving and turning about a tilted axis through a point that is not its centre: the inside test, the closest wall point, the
    // curvature and the wall's velocity at a pose are those of a surface built from the vertices carried there by the formula of the rotation
    const std::string file = (tmp_dir() / "posed_box.stl").string();
    write_stl_text(file, box_mesh({-0.27, -0.2, -0.18}, {0.21, 0.24, 0.23}));
    SimParams sp = params_for("IBM Flow over Cylinder", {{"ibm_shape", "Surface"}, {"ibm_file", file.c_str()}, {"ibm_cx", "1.01"}, {"ibm_cy", "0.98"}, {"ibm_cz", "0.97"},
                                                         {"ibm_vx", "0.3"}, {"ibm_vy", "-0.2"}, {"ibm_vz", "0.15"}, {"ibm_omega_x", "0.9"}, {"ibm_omega_y", "-0.6"},
                                                         {"ibm_omega", "1.3"}, {"Lx", "2"}, {"Ly", "2"}, {"Lz", "2"}, {"nx", "24"}, {"ny", "24"}, {"nz", "24"},
                                                         {"use_viscous", "false"}, {"use_mpi", "false"}});
    sp.bc_xmin = sp.bc_xmax = sp.bc_ymin = sp.bc_ymax = sp.bc_zmin = sp.bc_zmax = "wall";
    Simulation s;
    s.setup(sp, false);
    const TriMesh start = s.ibm->surface()->mesh();
    V3 lo = start.v[0], hi = lo;
    for (const V3& v : start.v)
        for (size_t d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], v[d]);
            hi[d] = std::max(hi[d], v[d]);
        }
    const V3 pivot = {1.01, 0.98, 0.97}, om = {0.9, -0.6, 1.3}, vel = {0.3, -0.2, 0.15};
    const double t = 0.7;
    const auto carried = [&](double tt) {
        TriMesh b = start;
        for (V3& v : b.v) {
            v = turned({v[0] - pivot[0], v[1] - pivot[1], v[2] - pivot[2]}, {om[0] * tt, om[1] * tt, om[2] * tt});
            for (size_t d = 0; d < 3; ++d) v[d] += pivot[d] + vel[d] * tt;
        }
        return b;
    };
    const Surface ref(carried(t));
    s.ibm->set_pose(s.mesh, s.prescribed_pose(t));
    double verts = 0.0, speed = 0.0, half = 0.0, wall = 0.0, bend = 0.0;
    const TriMesh now = s.ibm->surface_mesh(s.prescribed_pose(t)), back = carried(t - 1e-4), on = carried(t + 1e-4), mid = carried(0.35);
    const TriMesh between = s.ibm->surface_mesh(ImmersedBoundary::between(s.prescribed_pose(0.2), s.prescribed_pose(0.5), 0.5));
    double fastest = 0.0;
    for (size_t k = 0; k < now.v.size(); ++k) {
        double u, v, w;
        s.ibm->rigid_velocity(now.v[k][0], now.v[k][1], now.v[k][2], u, v, w);
        const V3 b = {u, v, w};
        double spin2 = 0.0;
        for (size_t d = 0; d < 3; ++d) {
            verts = std::max(verts, std::abs(now.v[k][d] - ref.mesh().v[k][d]));
            half = std::max(half, std::abs(between.v[k][d] - mid.v[k][d]));
            speed = std::max(speed, std::abs(b[d] - (on.v[k][d] - back.v[k][d]) / 2e-4));
            spin2 += (b[d] - vel[d]) * (b[d] - vel[d]);
        }
        fastest = std::max(fastest, std::sqrt(spin2));
    }
    unsigned seed = 11;
    int wrong = 0, inside = 0, flat = 0, compared = 0;
    for (int k = 0; k < 4000; ++k) {
        const V3 p = {0.6 + 1.2 * uniform(seed), 0.4 + 1.2 * uniform(seed), 0.5 + 1.2 * uniform(seed)};
        V3 w, n, wr, nr;
        s.ibm->closest_wall_point3(p[0], p[1], p[2], w[0], w[1], w[2], n[0], n[1], n[2]);
        ref.closest(p, wr, nr);
        const auto far = [&](const V3& q) { return std::sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2])); };
        wall = std::max(wall, std::abs(far(w) - far(wr)));   // (two walls at the same distance: either point)
        const bool in = ref.contains(p[0], p[1], p[2]);
        inside += in;
        if (s.ibm->solid_at(p[0], p[1], p[2]) != in) ++wrong;
        if (std::max({std::abs(w[0] - wr[0]), std::abs(w[1] - wr[1]), std::abs(w[2] - wr[2])}) > 1e-10) continue;
        // the curvature tensor of the start body at the point carried back, along three directions that turn with the body
        // (Surface::curvature picks its two tangents by the axes, so at an edge a surface built at the pose may see other neighbours)
        double K[6], K0[6];
        s.ibm->surface_curvature(w, n, 0.1, K);
        const V3 wt = {-om[0] * t, -om[1] * t, -om[2] * t};
        V3 w0 = turned({w[0] - pivot[0] - vel[0] * t, w[1] - pivot[1] - vel[1] * t, w[2] - pivot[2] - vel[2] * t}, wt);
        int sides = 0;   // (a point on an edge: a probe along the edge meets the normal of either face, by rounding)
        for (size_t d = 0; d < 3; ++d) {
            w0[d] += pivot[d];
            sides += std::min(std::abs(w0[d] - lo[d]), std::abs(w0[d] - hi[d])) < 1e-9;
        }
        if (sides > 1) continue;
        ++compared;
        s.ibm->surface()->curvature(w0, turned(n, wt), 0.1, K0);
        const auto along = [](const double (&T)[6], const V3& a) {
            return T[0] * a[0] * a[0] + T[3] * a[1] * a[1] + T[5] * a[2] * a[2] + 2.0 * (T[1] * a[0] * a[1] + T[2] * a[0] * a[2] + T[4] * a[1] * a[2]);
        };
        for (const V3& a : {V3{1.0, 0.0, 0.0}, V3{0.3, 0.8, -0.5}, V3{-0.4, 0.1, 0.9}})
            bend = std::max(bend, std::abs(along(K, a) - along(K0, turned(a, wt))) * 0.1);
        flat += std::abs(K[0]) + std::abs(K[3]) + std::abs(K[5]) < 1e-9;
    }
    std::printf("    vertices %.1e, wall distance %.1e, curvature %.1e of 1 / 0.1, half-way pose %.1e, wall velocity %.1e; %d of 4000 points inside, %d wrong\n", verts,
                wall, bend, half, speed, inside, wrong);
    CHECK(verts < 1e-13);
    CHECK(half < 1e-13);
    CHECK(wall < 1e-12);
    CHECK(bend < 1e-8);
    CHECK(compared > 1000 && flat < compared - 100);   // (points near an edge, where the tensor is not zero, take part)
    CHECK(speed < 1e-6);   // (the difference quotient's own error)
    CHECK_NEAR(s.ibm->spin_speed(s.prescribed_pose(t)), fastest, 1e-12);
    CHECK(inside > 100 && wrong == 0);
}

TEST(surface_turning_sweep_equals_the_2d_one_and_does_not_prefer_an_axis) {
    // A prism turning about its axis while it moves across it: the x and y faces of its middle layers sweep what the faces of its 2-D section
    // do. The same motion with the axes relabelled gives the same numbers on the relabelled faces, for a motion in space too.
    const Mesh m = generate_cartesian_mesh_3d(1.0, 1.0, 1.0, 24, 24, 24), m2 = generate_cartesian_mesh(1.0, 1.0, 24, 24);
    const double h = m.dx;
    const V3 lo = {0.28, 0.36, 0.2}, hi = {0.71, 0.63, 0.8}, pivot = {0.45, 0.52, 0.5};
    const TriMesh prism = box_mesh(lo, hi);
    const auto at = [&](const TriMesh& b0, const V3& T, const V3& w, const V3& c, double s) {
        TriMesh b = b0;
        for (V3& v : b.v) {
            v = turned({v[0] - c[0], v[1] - c[1], v[2] - c[2]}, {s * w[0], s * w[1], s * w[2]});
            for (size_t d = 0; d < 3; ++d) v[d] += c[d] + s * T[d];
        }
        return b;
    };
    const auto axes = [](const V3& v, int r) { return V3{v[static_cast<size_t>((3 - r) % 3)], v[static_cast<size_t>((4 - r) % 3)], v[static_cast<size_t>((5 - r) % 3)]}; };   // (component d goes to d + r)
    const V3 turn0 = {0.0, 0.0, 0.3};   // (the first pose is already turned: no side along a grid line)
    struct Motion {
        const char* name;
        V3 T, w;
    };
    const Motion motions[] = {{"about z", {0.2 * h, -0.15 * h, 0.0}, {0.0, 0.0, 0.05}}, {"in space", {0.1 * h, -0.1 * h, 0.12 * h}, {0.03, -0.025, 0.035}}};
    for (const Motion& mo : motions) {
        const bool plane = mo.w[0] == 0.0;
        const TriMesh first = at(prism, {0, 0, 0}, plane ? turn0 : V3{0.2, 0.25, 0.3}, pivot, 1.0);
        std::vector<double> ref;
        std::vector<std::array<int, 2>> ref_at;
        for (int r = 0; r < 3; ++r) {   // the axes relabelled: x -> y -> z -> x, r times
            TriMesh b0 = first;
            for (V3& v : b0.v) v = axes(v, r);
            const V3 T = axes(mo.T, r), w = axes(mo.w, r), c = axes(pivot, r);
            const CutGeometry3 a = build_cut_geometry3(m, b0), b = build_cut_geometry3(m, at(b0, T, w, c, 1.0));
            std::vector<std::array<int, 2>> fa;
            std::vector<SweptFace> sf;
            faces_of(m, a, b, fa, sf);
            const std::vector<double> avg = swept_apertures3(m, [&](double s) { return at(b0, T, w, c, s); }, sf);
            // three ranks' parts give the same bits
            bool parts = true;
            std::vector<double> joined3(sf.size(), std::nan(""));
            for (int part = 0; part < 3; ++part) {
                const std::vector<double> q = swept_apertures3(m, [&](double s) { return at(b0, T, w, c, s); }, sf, 0, 0, 0, part, 3);
                for (size_t k = 0; k < q.size(); ++k)
                    if (!std::isnan(q[k])) {
                        parts = parts && std::isnan(joined3[k]);
                        joined3[k] = q[k];
                    }
            }
            parts = parts && joined3 == avg;
            CHECK(parts);
            if (r == 0) {
                ref = avg;
                ref_at = fa;
                if (plane) {   // against the 2-D sweep of the section
                    Polygon2D sec;
                    for (const V3& q : {V3{lo[0], lo[1], 0.5}, V3{hi[0], lo[1], 0.5}, V3{hi[0], hi[1], 0.5}, V3{lo[0], hi[1], 0.5}}) {
                        const V3 p = turned({q[0] - pivot[0], q[1] - pivot[1], 0.0}, turn0);
                        sec.pts.push_back({p[0] + pivot[0], p[1] + pivot[1]});
                    }
                    std::vector<SweptFace> s2;
                    std::vector<double> got;
                    for (size_t k = 0; k < sf.size(); ++k)
                        if (sf[k].axis < 2 && sf[k].k == 12) {
                            s2.push_back({sf[k].axis, sf[k].i, sf[k].j, 0, sf[k].b0, sf[k].b1});
                            got.push_back(avg[k]);
                        }
                    const std::vector<double> two = swept_apertures(m2, sec, T[0], T[1], w[2], c[0], c[1], s2);
                    double worst = 0.0;
                    for (size_t k = 0; k < two.size(); ++k) worst = std::max(worst, std::abs(two[k] - got[k]));
                    std::printf("    %zu faces of a middle layer against the 2-D sweep: %.1e\n", two.size(), worst);
                    CHECK(two.size() > 40);
                    CHECK(worst < 1e-12);
                }
                continue;
            }
            std::map<std::array<int, 2>, double> here;
            for (size_t k = 0; k < fa.size(); ++k) here[fa[k]] = avg[k];
            double worst = 0.0;
            int missing = 0;
            for (size_t k = 0; k < ref_at.size(); ++k) {
                const int l = ref_at[k][0], i0[3] = {l % 24, (l / 24) % 24, l / 576};
                int i1[3];
                for (int d = 0; d < 3; ++d) i1[(d + r) % 3] = i0[d];
                const auto it = here.find({(i1[2] * 24 + i1[1]) * 24 + i1[0], (ref_at[k][1] + r) % 3});
                if (it == here.end())
                    ++missing;
                else
                    worst = std::max(worst, std::abs(it->second - ref[k]));
            }
            std::printf("    %s, axes relabelled %d times: %zu faces, %d missing, %.1e\n", mo.name, r, ref_at.size(), missing, worst);
            CHECK(missing == 0);
            CHECK(worst < 1e-12);
        }
        // the volume every cell gains is what its faces sweep, to the second order of the step (exact for a translation only)
        double defect[2];
        for (int half = 0; half < 2; ++half) {
            const double f = half ? 0.5 : 1.0;
            const V3 T = {f * mo.T[0], f * mo.T[1], f * mo.T[2]}, w = {f * mo.w[0], f * mo.w[1], f * mo.w[2]};
            const CutGeometry3 a = build_cut_geometry3(m, first), b = build_cut_geometry3(m, at(first, T, w, pivot, 1.0));
            std::vector<std::array<int, 2>> fa;
            std::vector<SweptFace> sf;
            faces_of(m, a, b, fa, sf);
            const std::vector<double> avg = swept_apertures3(m, [&](double s) { return at(first, T, w, pivot, s); }, sf);
            std::vector<double> gain(static_cast<size_t>(m.num_cells()));
            for (int q = 0; q < m.num_cells(); ++q) gain[static_cast<size_t>(q)] = b.alpha_of(q) - a.alpha_of(q);
            const int stride[3] = {1, m.nx, m.nx * m.ny};
            for (size_t k = 0; k < fa.size(); ++k) {
                const double flow = avg[k] * swept_face_velocity(m, a, b, fa[k][0], fa[k][1], T.data(), w.data(), pivot.data()) / h;
                gain[static_cast<size_t>(fa[k][0])] += flow;
                gain[static_cast<size_t>(fa[k][0] + stride[fa[k][1]])] -= flow;
            }
            defect[half] = 0.0;
            for (size_t q = 0; q < gain.size(); ++q)
                if (a.cut_index(static_cast<int>(q)) >= 0 && b.cut_index(static_cast<int>(q)) >= 0) defect[half] = std::max(defect[half], std::abs(gain[q]));
        }
        std::printf("    %s: largest volume defect of a cell %.2e, %.2e with half the step\n", mo.name, defect[0], defect[1]);
        CHECK(defect[0] < 0.02);
        CHECK(defect[1] < 0.5 * defect[0]);
    }
}

TEST(surface_body_motion_that_is_not_available_is_refused) {
    // a prescribed motion along and about every axis, a translation driven by the flow (ibm_mass) and a free body (ibm_density) are read; a scalar inertia and a 2-D mesh are not
    const auto read = [](std::initializer_list<std::pair<const char*, const char*>> more) {
        Params p = baseline_defaults();
        p.merge(get_test_case("IBM Flow over Cylinder").defaults);
        for (const auto& [k, v] : {std::pair<const char*, const char*>{"ibm_shape", "Surface"}, {"ibm_file", "body.stl"}, {"nz", "8"}, {"bc_zmin", "wall"}, {"bc_zmax", "wall"}}) p.set(k, v);
        for (const auto& [k, v] : more) p.set(k, v);
        try {
            return SimParams::from(p).ibm_moving() ? 1 : 0;
        } catch (const std::invalid_argument&) {
            return -1;
        }
    };
    CHECK(read({}) == 0);
    CHECK(read({{"ibm_vz", "0.1"}, {"ibm_omega_x", "1"}, {"ibm_omega_y", "2"}, {"ibm_omega_until", "0.5"}}) == 1);
    CHECK(read({{"ibm_mass", "0.1"}, {"ibm_vz", "0.1"}}) == 1);
    CHECK(read({{"ibm_density", "2"}, {"ibm_vz", "0.1"}, {"ibm_omega_x", "1"}, {"ibm_damp_theta", "0.1"}, {"ibm_stiff_x", "1"}}) == 1);
    CHECK(read({{"ibm_mass", "0.1"}, {"ibm_inertia", "0.1"}}) == -1);
    CHECK(read({{"ibm_density", "2"}, {"ibm_mass", "0.1"}}) == -1);
    CHECK(read({{"ibm_density", "2"}, {"ibm_stiff_theta", "0.1"}}) == -1);
    CHECK(read({{"ibm_density", "2"}, {"ibm_shape", "Sphere"}}) == -1);
    CHECK(read({{"ibm_vx", "0.1"}, {"nz", "1"}}) == -1);
}

TEST(surface_mass_properties_are_exact) {
    const auto near3 = [](const V3& a, const V3& b, double tol) { return std::abs(a[0] - b[0]) < tol && std::abs(a[1] - b[1]) < tol && std::abs(a[2] - b[2]) < tol; };
    // a box off the origin: a b c, its middle, a b c (b^2 + c^2) / 12
    const MassProperties box = mass_properties(box_mesh({3.0, -2.0, 5.0}, {3.4, -1.0, 7.0}));
    CHECK_NEAR(box.volume, 0.8, 1e-14);
    CHECK(near3(box.centre, {3.2, -1.5, 6.0}, 1e-14));
    CHECK_NEAR(box.inertia[0][0], 0.8 * (1.0 + 4.0) / 12.0, 1e-14);
    CHECK_NEAR(box.inertia[1][1], 0.8 * (0.16 + 4.0) / 12.0, 1e-14);
    CHECK_NEAR(box.inertia[2][2], 0.8 * (0.16 + 1.0) / 12.0, 1e-14);
    CHECK(std::abs(box.inertia[0][1]) + std::abs(box.inertia[0][2]) + std::abs(box.inertia[1][2]) < 1e-14);
    // two separate boxes: the parallel-axis sum of the two, with products of inertia
    const MassProperties one = mass_properties(box_mesh({0, 0, 0}, {1, 1, 1})), two = mass_properties(box_mesh({2, 1.5, 3}, {2.5, 3.5, 4}));
    const MassProperties both = mass_properties(joined(box_mesh({0, 0, 0}, {1, 1, 1}), box_mesh({2, 1.5, 3}, {2.5, 3.5, 4})));
    CHECK_NEAR(both.volume, one.volume + two.volume, 1e-14);
    for (size_t i = 0; i < 3; ++i) {
        CHECK_NEAR(both.centre[i], (one.volume * one.centre[i] + two.volume * two.centre[i]) / both.volume, 1e-14);
        for (size_t j = 0; j < 3; ++j) {
            double want = 0.0;
            for (const MassProperties& q : {one, two}) {
                const V3 d = {q.centre[0] - both.centre[0], q.centre[1] - both.centre[1], q.centre[2] - both.centre[2]};
                want += q.inertia[i][j] + q.volume * ((i == j ? d[0] * d[0] + d[1] * d[1] + d[2] * d[2] : 0.0) - d[i] * d[j]);
            }
            CHECK_NEAR(both.inertia[i][j], want, 1e-13);
        }
    }
    // the inverse, and a sphere far from the origin (its polyhedron: 2 / 5 m r^2 about every axis to the error of the facets)
    const Matrix3 inv = inverse_symmetric(both.inertia);
    for (size_t j = 0; j < 3; ++j) {
        const V3 e = times(inv, {both.inertia[0][j], both.inertia[1][j], both.inertia[2][j]});
        CHECK(near3(e, {j == 0 ? 1.0 : 0.0, j == 1 ? 1.0 : 0.0, j == 2 ? 1.0 : 0.0}, 1e-13));
    }
    const MassProperties ball = mass_properties(sphere_tri_mesh(100.0, -50.0, 20.0, 0.5, 0.02));
    CHECK(near3(ball.centre, {100.0, -50.0, 20.0}, 1e-12));
    for (size_t i = 0; i < 3; ++i) CHECK_NEAR(ball.inertia[i][i] / (0.4 * ball.volume * 0.25), 1.0, 1e-3);
}

TEST(surface_free_turn_follows_the_torque_free_top) {
    // a symmetric body without a torque: its angular momentum l stands still and its axis goes round l at |l| / I1 while the body spins about the
    // axis (exact). Seen from other axes (the same body placed turned) the numbers must be the same motion
    const double i1 = 0.7, i3 = 0.3, pi = std::acos(-1.0);
    const V3 l = {0.4, -0.2, 0.9};
    const double ln = std::sqrt(l[0] * l[0] + l[1] * l[1] + l[2] * l[2]), t_end = 7.0;
    const Matrix3 inv = {{{1.0 / i1, 0.0, 0.0}, {0.0, 1.0 / i1, 0.0}, {0.0, 0.0, 1.0 / i3}}};
    // exact: the turn about l by |l| t / I1 after the spin about the body's axis z by l_z (1 / I3 - 1 / I1) t
    const double s = l[2] * (1.0 / i3 - 1.0 / i1) * t_end;
    const Quaternion exact = compose(rotation_by({l[0] * t_end / i1, l[1] * t_end / i1, l[2] * t_end / i1}), rotation_by({0.0, 0.0, s}));
    const auto distance = [](const Quaternion& a, const Quaternion& b) {
        const V3 v = rotation_vector(compose(a, inverse(b)));
        return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    };
    double err[3];
    for (int k = 0; k < 3; ++k) {
        const int n = 200 << k;
        Quaternion q = {1.0, 0.0, 0.0, 0.0};
        for (int i = 0; i < n; ++i) q = advance_turn(q, l, l, t_end / n, inv);
        err[k] = distance(q, exact);
    }
    std::printf("    error of the turn %.2e %.2e %.2e rad, orders %.2f %.2f (the axis went round %.1f times)\n", err[0], err[1], err[2], std::log2(err[0] / err[1]),
                std::log2(err[1] / err[2]), ln * t_end / i1 / (2.0 * pi));
    CHECK(err[2] < 1e-3);
    CHECK(std::log2(err[1] / err[2]) > 1.9);
    // a body whose inertia is the same about every axis turns by the trapezoid rule, whatever its turn was
    const Matrix3 same = {{{2.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 2.0}}};
    const Quaternion q0 = rotation_by({0.3, 1.1, -0.4});
    const V3 l1 = {0.5, 0.1, 0.7};
    CHECK(distance(advance_turn(q0, l, l1, 0.1, same), compose(rotation_by({0.1 * (l[0] + l1[0]), 0.1 * (l[1] + l1[1]), 0.1 * (l[2] + l1[2])}), q0)) < 1e-14);
    // three different inertias, and the same body placed turned by p: the same motion in space
    const Matrix3 three = {{{1.0 / 0.2, 0.0, 0.0}, {0.0, 1.0 / 0.5, 0.0}, {0.0, 0.0, 1.0 / 0.6}}};
    const Quaternion place = rotation_by({0.9, -0.3, 0.5});
    const RotationMatrix rp(place);
    Matrix3 turned{};   // R three R^T
    for (size_t j = 0; j < 3; ++j) {
        const V3 c = rp.turn(times(three, rp.back({j == 0 ? 1.0 : 0.0, j == 1 ? 1.0 : 0.0, j == 2 ? 1.0 : 0.0})));
        for (size_t i = 0; i < 3; ++i) turned[i][j] = c[i];
    }
    Quaternion a = place, b = {1.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < 300; ++i) {
        a = advance_turn(a, l, l, 0.02, three);
        b = advance_turn(b, l, l, 0.02, turned);
    }
    CHECK(distance(a, compose(b, place)) < 1e-11);
}
