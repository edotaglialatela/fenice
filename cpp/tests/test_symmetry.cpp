// A 3-D body cut by a slip z side of the domain (its plane of symmetry): the half domain gives what the whole symmetric body gives.
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_amr_common.hpp"

#include "fv/CutCell.hpp"
#include "fv/CutWall.hpp"
#include "fv/Surface.hpp"
#include "../src/WallArrays.hpp"

namespace {

using V3 = std::array<double, 3>;

// A body turned about the z axis from a profile r(z), z from -a to a, even in z: `waist` > 0 draws the middle in, so that its walls near the plane
// z = 0 face it. Triangles of about the given edge; vertices in z layers symmetric about 0 (none on it).
TriMesh turned_body(double cx, double cy, double cz, double a, double r0, double waist, int layers, int around, double sharp = 16.0) {
    TriMesh b;
    const double pi = std::acos(-1.0);
    const auto radius = [&](double z) {
        const double s = z / a;
        return r0 * std::sqrt(std::max(0.0, 1.0 - s * s)) * (1.0 - waist * std::exp(-sharp * s * s));
    };
    for (int k = 0; k < layers; ++k) {
        const double z = a * std::sin(0.5 * pi * (2.0 * (k + 0.5) / layers - 1.0));
        for (int q = 0; q < around; ++q) {
            const double t = 2.0 * pi * (q + 0.25) / around;
            b.v.push_back({cx + radius(z) * std::cos(t), cy + radius(z) * std::sin(t), cz + z});
        }
    }
    const int lo = static_cast<int>(b.v.size()), hi = lo + 1;
    b.v.push_back({cx, cy, cz - a});
    b.v.push_back({cx, cy, cz + a});
    for (int q = 0; q < around; ++q) {
        const int n = (q + 1) % around;
        for (int k = 0; k + 1 < layers; ++k) {
            const int p = k * around;
            b.t.push_back({p + q, p + n, p + around + n});
            b.t.push_back({p + q, p + around + n, p + around + q});
        }
        b.t.push_back({lo, n, q});
        b.t.push_back({hi, (layers - 1) * around + q, (layers - 1) * around + n});
    }
    return b;
}

std::string write_stl(const char* name, const TriMesh& b) {
    const std::string path = (tmp_dir() / name).string();
    std::ofstream f(path);
    f.precision(17);
    f << "solid body\n";
    for (const auto& t : b.t) {
        f << " facet normal 0 0 0\n  outer loop\n";
        for (const int v : t) f << "   vertex " << b.v[static_cast<size_t>(v)][0] << " " << b.v[static_cast<size_t>(v)][1] << " " << b.v[static_cast<size_t>(v)][2] << "\n";
        f << "  endloop\n endfacet\n";
    }
    f << "endsolid body\n";
    return path;
}

using Keys = std::vector<std::pair<std::string, std::string>>;

// The box 2 x 2 x 2 with a body in its middle, or its upper half (z above the body's middle), n cells per length 2.
SimParams box_params(bool whole, int n, const Keys& more) {
    Params p = baseline_defaults();
    p.merge(get_test_case("IBM Sphere").defaults);
    p.set("test_case", "IBM Sphere");
    p.set("output_root", tmp_dir().string());
    const std::string cells = std::to_string(n), layers = std::to_string(whole ? n : n / 2);
    for (const auto& [k, v] : Keys{{"use_amr", "false"}, {"Lx", "2"}, {"Ly", "2"}, {"Lz", whole ? "2" : "1"}, {"nx", cells}, {"ny", cells}, {"nz", layers}, {"ibm_cx", "1.013"},
                                   {"ibm_cy", "0.987"}, {"ibm_cz", whole ? "1" : "0"}, {"ibm_radius", "0.47"}, {"p_out", "17.857142857142858"}, {"mu", "0.02"}})
        p.set(k, v);
    for (const auto& [k, v] : more) p.set(k, v);
    return SimParams::from(p);
}

// A smooth state that is its own mirror image in the plane z = 0 (w odd, the rest even). `diverging`: with du/dx and dv/dy, and of constant density (on a
// side of the domain the viscous flux takes these two from the velocities, between cells from the conserved variables: the same for a constant density only).
Field mirror_state(const Simulation& s, double plane, bool diverging = false) {
    Field U(static_cast<size_t>(s.mesh.num_cells()));
    for (int k = 0; k < s.mesh.nz; ++k)
        for (int j = 0; j < s.mesh.ny; ++j)
            for (int i = 0; i < s.mesh.nx; ++i) {
                const double x = s.mesh.xc(i), y = s.mesh.yc(j), z = s.mesh.zc(k) - plane, c = std::cos(1.3 * z);
                State W = {1.0 + 0.1 * std::sin(1.3 * x) * std::cos(0.9 * y) * c, 1.0 + 0.2 * std::sin(0.7 * y) * c, 0.15 * std::cos(1.1 * x) * c,
                           17.0 + 0.5 * std::cos(0.6 * x + 0.4 * y) * c, 0.3 * std::sin(1.1 * z) * std::cos(0.8 * x)};
                if (diverging) {
                    W[0] = 1.0;
                    W[1] += 0.2 * std::sin(1.2 * x) * c;
                    W[2] += 0.1 * std::sin(1.4 * y) * c;
                }
                U[static_cast<size_t>(s.mesh.cell(i, j, k))] = s.fluid.prim_to_cons(W);
            }
    return U;
}

// The largest difference of two fields between the cells of the half (the `upper` one: those above the plane) and the same cells of the whole, relative to
// the largest entry of each quantity in the whole. With `skip` the cells on the edges where the plane meets the x sides are left out: the
// ghost cells there have another density (see mirror_state).
double half_difference(Simulation& w, const Field& W, const Field& H, bool upper = true, bool skip = false) {
    const std::vector<double> alpha = flat_alpha(w);
    const size_t shift = upper ? W.size() - H.size() : 0;
    double size[kNVar] = {}, worst = 0.0;
    for (size_t c = 0; c < W.size(); ++c)
        if (alpha[c] > 0.0)
            for (size_t q = 0; q < kNVar; ++q) size[q] = std::max(size[q], std::abs(W[c][q]));
    for (size_t c = 0; c < H.size(); ++c) {
        const int i = static_cast<int>(c) % w.mesh.nx, k = static_cast<int>(c) / (w.mesh.nx * w.mesh.ny);
        const bool edge = k == (upper ? 0 : w.mesh.nz / 2 - 1) && (i == 0 || i == w.mesh.nx - 1);
        if (!(alpha[c + shift] > 0.0) || (skip && edge)) continue;
        for (size_t q = 0; q < kNVar; ++q)
            if (const double d = std::abs(W[c + shift][q] - H[c][q]); size[q] > 0.0 && !(d <= worst * size[q])) worst = d / size[q];
    }
    return worst;
}

// k and omega of the SST model, even about the plane, and their residual row by row.
void put_eddies(Simulation& s, double plane) {
    flat_ready(s);
    const CellMesh& m = *s.cells;
    s.cells->T.assign(static_cast<size_t>(m.num_leaves()), State{});
    for (int c = 0; c < m.num_leaves(); ++c)
        s.cells->T[static_cast<size_t>(c)] = {0.02 * (1.0 + 0.4 * std::sin(1.7 * m.xc(c)) * std::cos(1.9 * (m.zc(c) - plane))), 40.0 * (1.0 + 0.3 * std::cos(1.2 * m.yc(c)) * std::cos(1.1 * (m.zc(c) - plane))), 0.0, 0.0, 0.0};
}
Field eddy_residual(const Simulation& s) {
    Field rows(static_cast<size_t>(s.cells->num_leaves()), State{});
    for (int c = 0; c < s.cells->num_leaves(); ++c) {
        const auto& r = s.cell_engine->sst_residual()[static_cast<size_t>(c)];
        rows[flat_cell(s, c)] = {r[0], r[1], 0.0, 0.0, 0.0};
    }
    return rows;
}

}  // namespace

TEST(symmetry_geometry_of_a_body_cut_by_the_domain_is_that_of_the_whole_body) {
    // the domain z in [-1, 1] and its half z in [0, 1]: the same cut cells, apertures, centroids, moments and walls in the half
    const int n = 24;
    const Mesh whole = generate_cartesian_mesh_3d(2.0, 2.0, 2.0, n, n, n, 0.0, 0.0, -1.0), half = generate_cartesian_mesh_3d(2.0, 2.0, 1.0, n, n, n / 2, 0.0, 0.0, 0.0);
    const std::vector<std::pair<const char*, TriMesh>> bodies = {{"sphere", sphere_tri_mesh(1.013, 0.987, 0.0, 0.47, 0.25 * whole.dx)},
                                                                 {"waisted body", turned_body(1.013, 0.987, 0.0, 0.7, 0.55, 0.5, 40, 48)}};
    for (const auto& [name, body] : bodies) {
        const CutGeometry3 g = build_cut_geometry3(whole, body), h = build_cut_geometry3(half, body);
        const int shift = whole.nx * whole.ny * (n / 2);
        std::map<int, size_t> at;
        for (size_t k = 0; k < h.cut.size(); ++k) at[h.cut[k]] = k;
        size_t cut = 0, missing = 0, solid = 0;
        double worst = 0.0;
        for (int c = 0; c < half.num_cells(); ++c) solid += h.solid[static_cast<size_t>(c)] != g.solid[static_cast<size_t>(c + shift)];
        const auto differ = [&](const auto& a, const auto& b, double scale) {
            for (size_t q = 0; q < a.size(); ++q) worst = std::max(worst, std::abs(a[q] - b[q]) / scale);
        };
        const double d = whole.dx, A = d * d;
        for (size_t k = 0; k < g.cut.size(); ++k) {
            if (g.cut[k] < shift) continue;
            ++cut;
            const auto it = at.find(g.cut[k] - shift);
            if (it == at.end()) {
                ++missing;
                continue;
            }
            const size_t q = it->second;
            differ(std::array<double, 1>{g.alpha[k]}, std::array<double, 1>{h.alpha[q]}, 1.0);
            differ(std::array<double, 1>{g.wall_area[k]}, std::array<double, 1>{h.wall_area[q]}, A);
            differ(g.beta[k], h.beta[q], 1.0);
            differ(g.wall_vec[k], h.wall_vec[q], A);
            if (g.alpha[k] < 1e-6) continue;   // (the centroid of next to nothing is rounding)
            differ(g.wall_mid[k], h.wall_mid[q], d);
            differ(g.centroid[k], h.centroid[q], d);
            differ(g.moment[k], h.moment[q], A);
        }
        std::printf("    %s: %zu cut cells of the half, %zu missing, %zu other solid cells, largest difference %.1e\n", name, cut, missing, solid, worst);
        CHECK(cut > 100 && missing == 0 && solid == 0 && cut == h.cut.size());
        CHECK(worst < 1e-8);
    }
}

TEST(symmetry_residual_and_loads_of_the_half_body_are_those_of_the_whole) {
    // one residual of a symmetric state, the redistribution after a stage and the loads, for each wall and scheme
    const int n = 24;
    const std::string file = write_stl("symmetry_waisted.stl", turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.5, 40, 48)),
                      narrow = write_stl("symmetry_grooved.stl", turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.6, 80, 48, 60.0));
    const Keys sphere = {}, surface = {{"ibm_shape", "Surface"}, {"ibm_file", file}}, groove = {{"ibm_shape", "Surface"}, {"ibm_file", narrow}};
    const Keys slip = {{"use_viscous", "false"}}, stick = {{"use_viscous", "true"}}, les = {{"use_viscous", "true"}, {"use_les", "true"}},
               wale = {{"use_viscous", "true"}, {"use_les", "true"}, {"les_model", "wale"}},
               wall_law = {{"use_viscous", "true"}, {"use_les", "true"}, {"ibm_wall_model", "equilibrium"}},
               sst = {{"use_viscous", "true"}, {"turbulence_model", "sst"}},
               fine = {{"use_viscous", "true"}, {"reconstruction", "weno5"}, {"time_scheme", "SSP Runge-Kutta 3"}};
    struct Row {
        const char* name;
        Keys body, flow;
        bool upper = true, diverging = false;
    };
    const std::vector<Row> rows = {{"sphere, slip", sphere, slip},          {"sphere, no slip", sphere, stick},        {"sphere, eddy viscosity", sphere, les},
                                   {"sphere, wall law", sphere, wall_law},  {"sphere, SST", sphere, sst},              {"waisted body, slip", surface, slip},
                                   {"waisted body, no slip", surface, stick}, {"waisted body, eddy viscosity", surface, les}, {"waisted body, wall law", surface, wall_law},
                                   {"waisted body, SST", surface, sst},     {"waisted body, WENO5-Z", surface, fine},  {"grooved body, slip", groove, slip},
                                   {"grooved body, no slip", groove, stick}, {"grooved body, SST", groove, sst},
                                   {"sphere, no slip, lower", sphere, stick, false}, {"waisted body, no slip, lower", surface, stick, false},
                                   {"sphere, no slip, diverging", sphere, stick, true, true}, {"waisted body, WALE, diverging", surface, wale, true, true},
                                   {"waisted body, SST, diverging", surface, sst, true, true}, {"waisted body, diverging, lower", surface, stick, false, true}};
    for (const Row& row : rows) {
        Keys more = row.body;
        more.insert(more.end(), row.flow.begin(), row.flow.end());
        Simulation w, h;
        w.setup(box_params(true, n, more), false);
        if (!row.upper) more.push_back({"ibm_cz", "1"});
        h.setup(box_params(false, n, more), false);
        const bool model = w.p.turbulence_model == "sst", viscous = w.p.use_viscous;
        const double plane = row.upper ? 0.0 : 1.0;
        if (model) {
            put_eddies(w, 1.0);
            put_eddies(h, plane);
        }
        Field R, r, U = mirror_state(w, 1.0, row.diverging), u = mirror_state(h, plane, row.diverging);
        const double S = flat_residual(w, U, R), s = flat_residual(h, u, r);
        const std::array<double, 3> L = w.cell_engine->cut_loads(), l = h.cell_engine->cut_loads();
        const double diff = half_difference(w, R, r, row.upper, viscous), eddies = model ? half_difference(w, eddy_residual(w), eddy_residual(h), row.upper, true) : 0.0;
        const double off = std::max(std::abs(2.0 * l[0] - L[0]), std::abs(2.0 * l[1] - L[1])) / (std::abs(L[0]) + std::abs(L[1]));
        const Field before = U;
        flat_post_stage(w, U);
        flat_post_stage(h, u);
        const double stage = half_difference(w, U, u, row.upper);
        std::printf("    %-30s residual %.1e, k and omega %.1e, wave speed %.1e, loads %.1e, redistributed %.1e\n", row.name, diff, eddies, std::abs(S - s) / S, off, stage);
        CHECK(diff < 1e-8);
        CHECK(eddies < 1e-8);
        CHECK(std::abs(S - s) < 1e-9 * S);
        CHECK(off < 1e-9);
        CHECK(half_difference(w, before, Field(U.end() - static_cast<long>(u.size()), U.end())) > 1e-4);   // (small cells took part)
        CHECK(stage < 1e-12);
    }
}

TEST(symmetry_body_completed_with_its_mirror_image_is_the_whole_body) {
    // a file of the whole body, of its half open at the plane, and of its half closed there by a flat cap: the same closed surface
    const TriMesh whole = turned_body(0.3, -0.2, 0.5, 0.7, 0.55, 0.5, 40, 48);
    const double volume = tri_mesh_volume(whole), slice = tri_mesh_slice_area(whole, 2, 0.5);
    for (const bool above : {true, false}) {
        const TriMesh full = mirrored_body(whole, 2, 0.5, above);
        TriMesh open;   // the triangles on one side, their points on the plane
        open.v = full.v;
        for (const auto& t : full.t) {
            double z = 0.0;
            for (const int v : t) z += full.v[static_cast<size_t>(v)][2] - 0.5;
            if ((z > 0.0) == above) open.t.push_back(t);
        }
        TriMesh capped = open;   // a fan over the ring on the plane, its points a rounding off it as in a file
        capped.v.push_back({0.3, -0.2, 0.5});
        std::map<std::pair<int, int>, int> edges;
        for (const auto& t : open.t)
            for (size_t q = 0; q < 3; ++q) ++edges[{t[q], t[(q + 1) % 3]}];
        for (const auto& [e, count] : edges)
            if (!edges.count({e.second, e.first})) capped.t.push_back({e.second, e.first, static_cast<int>(capped.v.size()) - 1});
        CHECK(capped.t.size() > open.t.size() && Surface(capped).mesh().t.size() == capped.t.size());   // (closed)
        for (size_t k = 0; k < capped.v.size(); ++k)
            if (capped.v[k][2] == 0.5) capped.v[k][2] += (k % 2 ? 1e-8 : -1e-8);
        for (const TriMesh* half : {&full, static_cast<const TriMesh*>(&open), static_cast<const TriMesh*>(&capped)}) {
            const TriMesh made = mirrored_body(*half, 2, 0.5, above);
            const Surface s(made);   // (throws if it is not closed)
            CHECK_NEAR(tri_mesh_volume(s.mesh()) / volume, 1.0, 1e-7);
            CHECK_NEAR(tri_mesh_slice_area(s.mesh(), 2, 0.5) / slice, 1.0, 1e-7);
            CHECK_NEAR(s.lo()[2] + s.hi()[2], 1.0, 1e-12);
        }
    }
    CHECK(mirrored_body(whole, 2, 3.0, true).t.empty());
}

TEST(symmetry_only_a_slip_z_side_may_cut_a_body_at_rest) {
    const std::string file = write_stl("symmetry_waisted.stl", turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.5, 40, 48));
    const Keys surface = {{"ibm_shape", "Surface"}, {"ibm_file", file}};
    const auto runs = [&](const Keys& body, const Keys& more) {
        Keys all = body;
        all.insert(all.end(), more.begin(), more.end());
        try {
            Simulation s;
            s.setup(box_params(false, 24, all), false);
            flat_ready(s);
            return true;
        } catch (const std::invalid_argument&) {
            return false;
        }
    };
    CHECK(runs(surface, {}));
    CHECK(runs({}, {}));
    CHECK(runs(surface, {{"ibm_cz", "1"}}));                                   // the upper side
    CHECK(!runs(surface, {{"bc_zmin", "no_slip"}}));                           // no plane of symmetry
    CHECK(!runs({}, {{"bc_zmin", "no_slip"}}));
    CHECK(!runs(surface, {{"bc_zmin", "periodic"}, {"bc_zmax", "periodic"}}));
    CHECK(!runs(surface, {{"ibm_cx", "0.1"}}));                                // an x side
    CHECK(!runs(surface, {{"ibm_scale", "1.6"}, {"ibm_cz", "0.5"}}));          // both z sides
    CHECK(!runs(surface, {{"ibm_vx", "0.1"}}));                                // a moving body
    CHECK(!runs({}, {{"ibm_vx", "0.1"}}));
    CHECK(!runs({}, {{"ibm_cz", "0.1"}}));                                     // a sphere cut off its middle has no mirror image that continues it
    // the graphics card's tables do not hold the plane yet
    Simulation s;
    s.setup(box_params(false, 24, {}), false);
    CHECK(flat_wall3(s).reaches_symmetry());
    bool refused = false;
    try {
        WallArrays tables(flat_wall3(s));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused);
}

TEST(symmetry_residual_on_a_refined_mesh_is_that_of_the_whole_body) {
    // the octree round the whole body and round its half: the same leaves, and the same residual at every leaf, also where a level jump
    // meets the plane (the viscous rows at a constant density: see mirror_state)
    const std::string file = write_stl("symmetry_waisted.stl", turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.5, 40, 48));
    const Keys tree = {{"use_amr", "true"}, {"amr_max_level", "1"}, {"Lx", "4"}, {"nx", "32"}, {"ibm_shape", "Surface"}, {"ibm_file", file}};
    for (const char* model : {"inviscid", "viscous", "sst"}) {
        const bool sst = std::string(model) == "sst", viscous = std::string(model) != "inviscid";
        Keys more = tree;
        more.push_back({"use_viscous", viscous ? "true" : "false"});
        more.push_back({"turbulence_model", sst ? "sst" : "none"});
        struct Leaves {
            std::map<std::array<int, 4>, std::array<double, 7>> R;   // per leaf (level, i, j, k from the plane)
            std::set<std::array<int, 4>> jump;                       // those within two cells of a level jump
            std::array<double, 3> loads{};
        };
        const auto residual = [&](bool whole) {
            Simulation s;
            s.setup(box_params(whole, 16, more), false);
            s.initialize_field();
            CellMesh& m = *s.cells;
            const double plane = whole ? 1.0 : 0.0;
            for (int c = 0; c < m.num_leaves(); ++c) {
                const double x = m.xc(c), y = m.yc(c), z = m.zc(c) - plane, f = std::cos(1.3 * z);
                m.U[static_cast<size_t>(c)] = s.fluid.prim_to_cons({viscous ? 1.0 : 1.0 + 0.1 * std::sin(1.3 * x) * std::cos(0.9 * y) * f, 1.0 + 0.2 * std::sin(0.7 * y + 0.5 * x) * f, 0.15 * std::cos(1.1 * x) * f,
                                                                    17.0 + 0.5 * std::cos(0.6 * x + 0.4 * y) * f, 0.3 * std::sin(1.1 * z) * std::cos(0.8 * x)});
                if (sst) m.T[static_cast<size_t>(c)] = {0.02 * (1.0 + 0.4 * std::sin(1.7 * x) * std::cos(1.9 * z)), 40.0 * (1.0 + 0.3 * std::cos(1.2 * y) * std::cos(1.1 * z)), 0.0, 0.0, 0.0};
            }
            Field R;
            s.update_boundary_values(0.0, s.boundaries);
            s.cell_engine->residual(m, m.U, R);
            Leaves out;
            out.loads = s.cell_engine->cut_loads();
            const auto key = [&](int c) {
                const size_t q = static_cast<size_t>(c);
                const int l = static_cast<int>(m.level[q]);
                return std::array<int, 4>{l, m.ci[q], m.cj[q], m.ck[q] - (whole ? m.nz_at(l) / 2 : 0)};
            };
            std::vector<char> near(static_cast<size_t>(m.num_leaves()), 0);
            for (int pass = 0; pass < 3; ++pass) {
                std::vector<char> next = near;
                for (const CellFace& f : m.faces) {
                    if (f.left < 0 || f.right < 0) continue;
                    const size_t a = static_cast<size_t>(f.left), b = static_cast<size_t>(f.right);
                    if (m.level[a] != m.level[b] || near[a] || near[b]) next[a] = next[b] = 1;
                }
                near = next;
            }
            for (int c = 0; c < m.num_leaves(); ++c) {
                const size_t q = static_cast<size_t>(c);
                if (!(s.cell_engine->fluid_fraction(m, c) > 0.0) || key(c)[3] < 0) continue;
                const State& r = R[q];
                out.R[key(c)] = {r[0], r[1], r[2], r[3], r[4], sst ? s.cell_engine->sst_residual()[q][0] : 0.0, sst ? s.cell_engine->sst_residual()[q][1] : 0.0};
                if (near[q]) out.jump.insert(key(c));
            }
            return out;
        };
        const Leaves w = residual(true), h = residual(false);
        double size[7] = {}, clear = 0.0, beside = 0.0;
        size_t missing = 0, compared = 0;
        for (const auto& [k, r] : w.R)
            for (size_t q = 0; q < 7; ++q) size[q] = std::max(size[q], std::abs(r[q]));
        for (const auto& [k, r] : w.R) {
            const auto it = h.R.find(k);
            if (it == h.R.end()) {
                ++missing;
                continue;
            }
            const bool edge = k[3] == 0 && (k[1] == 0 || k[1] == (32 << k[0]) - 1);   // (as half_difference)
            if (edge) continue;
            double d = 0.0;
            for (size_t q = 0; q < 7; ++q)
                if (size[q] > 0.0) d = std::max(d, std::abs(r[q] - it->second[q]) / size[q]);
            (w.jump.count(k) ? beside : clear) = std::max(w.jump.count(k) ? beside : clear, d);
            compared += !w.jump.count(k);
        }
        const double off = std::abs(2.0 * h.loads[0] - w.loads[0]) / std::abs(w.loads[0]);
        std::printf("    %s: %zu leaves above the plane, %zu clear of the level jumps differ by %.1e, the others by %.1e; loads %.1e\n", model, w.R.size(), compared, clear, beside, off);
        CHECK(missing == 0 && w.R.size() == h.R.size() && compared > 2000);
        CHECK(clear < 1e-8 && beside < 1e-8);
        CHECK(off < 1e-9);
    }
}
