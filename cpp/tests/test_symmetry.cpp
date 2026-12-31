// A 3-D body cut by a slip y or z side of the domain (a plane of symmetry), or by one of each: the part inside gives what the whole symmetric body gives.
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_amr_common.hpp"

#include "fv/CutCell.hpp"
#include "fv/CutWall.hpp"
#include "fv/Surface.hpp"
#include "../src/CutWall3Data.hpp"
#include "../src/WallArrays.hpp"

namespace {

using V3 = std::array<double, 3>;
constexpr unsigned kY = 2, kZ = 4;   // the planes of symmetry of a test: normal to y, to z, or both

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

// The body with y and z exchanged (its axis along y), still facing outwards.
TriMesh along_y(TriMesh b) {
    for (V3& v : b.v) std::swap(v[1], v[2]);
    for (auto& t : b.t) std::swap(t[1], t[2]);
    return b;
}

TriMesh moved(TriMesh b, double dy) {
    for (V3& v : b.v) v[1] += dy;
    return b;
}

TriMesh both(TriMesh a, const TriMesh& b) {
    const int n = static_cast<int>(a.v.size());
    a.v.insert(a.v.end(), b.v.begin(), b.v.end());
    for (const auto& t : b.t) a.t.push_back({t[0] + n, t[1] + n, t[2] + n});
    return a;
}

// A wheel of radius r and width 2 w at the tread, its axis along z at the height `axle` < r, cut flat at y = 0 where it stands on the road. Its sides bulge a
// little: 1.5 cells below a point of a flat upright side, where the curvature is measured, may lie the road itself, as far from the wheel as from its image.
TriMesh wheel(double r, double axle, double w, int around) {
    TriMesh b;
    const double from = -std::asin(axle / r), to = std::acos(-1.0) - from;
    for (const double z : {-w, w}) {
        for (int q = 0; q <= around; ++q) {
            const double t = from + (to - from) * q / around;
            b.v.push_back({r * std::cos(t), q == 0 || q == around ? 0.0 : axle + r * std::sin(t), z});
        }
        b.v.push_back({0.0, axle, 1.1 * z});
    }
    const int m = around + 2;
    for (int q = 0; q <= around; ++q) {
        const int n = (q + 1) % (around + 1);
        b.t.push_back({q, n, m + n});
        b.t.push_back({q, m + n, m + q});
        b.t.push_back({around + 1, n, q});
        b.t.push_back({m + around + 1, m + q, m + n});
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

// The box 2 x 2 x 2 with a body in its middle, or its part above the planes of symmetry `planes` through the body's middle, n cells per length 2.
SimParams box_params(bool whole, int n, const Keys& more, unsigned planes = kZ) {
    const bool cut_y = !whole && (planes & kY), cut_z = !whole && (planes & kZ);
    Params p = baseline_defaults();
    p.merge(get_test_case("IBM Sphere").defaults);
    p.set("test_case", "IBM Sphere");
    p.set("output_root", tmp_dir().string());
    const std::string cells = std::to_string(n), half = std::to_string(n / 2);
    for (const auto& [k, v] : Keys{{"use_amr", "false"}, {"Lx", "2"}, {"Ly", cut_y ? "1" : "2"}, {"Lz", cut_z ? "1" : "2"}, {"nx", cells}, {"ny", cut_y ? half : cells}, {"nz", cut_z ? half : cells}, {"ibm_cx", "1.013"},
                                   {"ibm_cy", !(planes & kY) ? "0.987" : whole ? "1" : "0"}, {"ibm_cz", !(planes & kZ) ? "0.987" : whole ? "1" : "0"}, {"ibm_radius", "0.47"}, {"p_out", "17.857142857142858"}, {"mu", "0.02"}})
        p.set(k, v);
    for (const auto& [k, v] : more) p.set(k, v);
    return SimParams::from(p);
}

// A smooth state that is its own mirror image in the plane z = 0 (w odd, the rest even). `diverging`: with du/dx and dv/dy, and of constant density (on a
// side of the domain the viscous flux takes these two from the velocities, between cells from the conserved variables: the same for a constant density only).
// With `planes` = kY it is its own image in y = plane instead, with both in y = plane_y and z = plane (then of constant density).
Field mirror_state(const Simulation& s, double plane, bool diverging = false, unsigned planes = kZ, double plane_y = 0.0) {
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
                if (planes & kY) {
                    const double e = y - plane_y, d = std::cos(1.1 * e) * c, odd = std::sin(1.2 * e);
                    const bool both_planes = (planes & kZ) != 0, flat = both_planes || diverging;
                    W = {flat ? 1.0 : 1.0 + 0.1 * std::sin(1.3 * x) * d, 1.0 + 0.2 * d + (flat ? 0.2 * std::sin(1.2 * x) * d : 0.0), 0.25 * odd * std::cos(0.7 * x) * c,
                         17.0 + 0.5 * std::cos(0.6 * x) * d, both_planes ? 0.3 * std::sin(1.1 * z) * std::cos(0.8 * x) * std::cos(1.1 * e) : 0.2 * std::cos(0.8 * x) * std::cos(1.1 * e)};
                }
                U[static_cast<size_t>(s.mesh.cell(i, j, k))] = s.fluid.prim_to_cons(W);
            }
    return U;
}

// The largest difference of two fields between the cells of the half (the `upper` one: those above the plane) and the same cells of the whole, relative to
// the largest entry of each quantity in the whole. With `skip` the cells on the edges where the plane meets the x sides are left out: the
// ghost cells there have another density (see mirror_state).
double half_difference(Simulation& w, const Field& W, const Field& H, bool upper = true, bool skip = false, unsigned planes = kZ) {
    const std::vector<double> alpha = flat_alpha(w);
    const int nx = w.mesh.nx, ny = planes & kY ? w.mesh.ny / 2 : w.mesh.ny, nz = planes & kZ ? w.mesh.nz / 2 : w.mesh.nz;   // of the part
    const int dj = planes & kY && upper ? ny : 0, dk = planes & kZ && upper ? nz : 0;
    CHECK(H.size() == static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz));
    double size[kNVar] = {}, worst = 0.0;
    for (size_t c = 0; c < W.size(); ++c)
        if (alpha[c] > 0.0)
            for (size_t q = 0; q < kNVar; ++q) size[q] = std::max(size[q], std::abs(W[c][q]));
    for (size_t c = 0; c < H.size(); ++c) {
        const int i = static_cast<int>(c) % nx, j = static_cast<int>(c) / nx % ny, k = static_cast<int>(c) / (nx * ny);
        const size_t at = static_cast<size_t>(w.mesh.cell(i, j + dj, k + dk));
        const bool edge = ((planes & kZ && k == (upper ? 0 : nz - 1)) || (planes & kY && j == (upper ? 0 : ny - 1))) && (i == 0 || i == nx - 1);
        if (!(alpha[at] > 0.0) || (skip && edge)) continue;
        for (size_t q = 0; q < kNVar; ++q)
            if (const double d = std::abs(W[at][q] - H[c][q]); size[q] > 0.0 && !(d <= worst * size[q])) worst = d / size[q];
    }
    return worst;
}

// k and omega of the SST model, even about the planes, and their residual row by row.
void put_eddies(Simulation& s, double plane, double plane_y = 0.0) {
    flat_ready(s);
    const CellMesh& m = *s.cells;
    s.cells->T.assign(static_cast<size_t>(m.num_leaves()), State{});
    for (int c = 0; c < m.num_leaves(); ++c)
        s.cells->T[static_cast<size_t>(c)] = {0.02 * (1.0 + 0.4 * std::sin(1.7 * m.xc(c)) * std::cos(1.9 * (m.zc(c) - plane))), 40.0 * (1.0 + 0.3 * std::cos(1.2 * (m.yc(c) - plane_y)) * std::cos(1.1 * (m.zc(c) - plane))), 0.0, 0.0, 0.0};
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
               road = {{"use_viscous", "true"}, {"turbulence_model", "sst"}, {"bc_ymin", "moving_wall"}, {"v_in", "0"}, {"ibm_cy", "0.76"}},   // (3 to 4 cells over it)
               still = {{"use_viscous", "true"}, {"turbulence_model", "sst"}, {"bc_ymin", "no_slip"}, {"ibm_cy", "0.76"}},
               standing = {{"use_viscous", "true"}, {"turbulence_model", "sst"}, {"bc_ymin", "moving_wall"}, {"v_in", "0"}, {"ibm_cy", "0.25"}},   // (cut by it: a surface)
               standing_laminar = {{"use_viscous", "true"}, {"bc_ymin", "moving_wall"}, {"v_in", "0"}, {"ibm_cy", "0.25"}},
               fine = {{"use_viscous", "true"}, {"reconstruction", "weno5"}, {"time_scheme", "SSP Runge-Kutta 3"}};
    struct Row {
        const char* name;
        Keys body, flow;
        bool upper = true, diverging = false;
        unsigned planes = kZ;
        Keys part = {};   // the file of the part, where the whole one is another
    };
    // the planes normal to y: the waisted body turned towards the plane, two bodies face to face (the part holds one, 1.5 cells above the plane), a wheel on its
    // flat patch; cut by both planes the first body with its walls facing each in turn
    const auto of_file = [](const std::string& f) { return Keys{{"ibm_shape", "Surface"}, {"ibm_file", f}}; };
    const auto complete = [](const TriMesh& b) { return mirrored_body(mirrored_body(b, 2, 0.0, true), 1, 0.0, true); };
    const TriMesh lying = along_y(turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.5, 40, 48)), small = moved(along_y(turned_body(0.0, 0.0, 0.0, 0.35, 0.3, 0.3, 40, 48)), 0.35 + 1.5 * 2.0 / n),
                  tyre = wheel(0.5, 0.44, 0.23, 60);
    TriMesh image = small;
    for (V3& v : image.v) v[1] = -v[1];
    for (auto& t : image.t) std::swap(t[1], t[2]);
    const Keys grooved = of_file(write_stl("symmetry_lying_grooved.stl", mirrored_body(along_y(turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.6, 80, 48, 60.0)), 1, 0.0, true)));
    const Keys turned = of_file(write_stl("symmetry_lying.stl", mirrored_body(lying, 1, 0.0, true))), corner = of_file(write_stl("symmetry_corner.stl", complete(lying))),
               corner2 = of_file(write_stl("symmetry_corner2.stl", complete(turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.5, 40, 48)))),
               pair = of_file(write_stl("symmetry_pair.stl", both(small, image))),
               single = of_file(write_stl("symmetry_single.stl", small)), wheels = of_file(write_stl("symmetry_wheels.stl", mirrored_body(tyre, 1, 0.0, true))),
               one_wheel = of_file(write_stl("symmetry_wheel.stl", tyre));
    const Keys rolling = {{"use_viscous", "true"}, {"turbulence_model", "sst"}, {"bc_ymin", "moving_wall"}, {"v_in", "0"}, {"ibm_cy", "0"}},   // (a wheel on its flat patch)
               rolling_laminar = {{"use_viscous", "true"}, {"bc_ymin", "moving_wall"}, {"v_in", "0"}, {"ibm_cy", "0"}};
    const std::vector<Row> rows = {{"sphere, slip", sphere, slip},          {"sphere, no slip", sphere, stick},        {"sphere, eddy viscosity", sphere, les},
                                   {"sphere, wall law", sphere, wall_law},  {"sphere, SST", sphere, sst},              {"waisted body, slip", surface, slip},
                                   {"waisted body, no slip", surface, stick}, {"waisted body, eddy viscosity", surface, les}, {"waisted body, wall law", surface, wall_law},
                                   {"waisted body, SST", surface, sst},     {"waisted body, WENO5-Z", surface, fine},  {"grooved body, slip", groove, slip},
                                   {"grooved body, no slip", groove, stick}, {"grooved body, SST", groove, sst},
                                   {"sphere over a road, SST, diverging", sphere, road, true, true}, {"waisted body over a road, SST, diverging", surface, road, true, true},
                                   {"sphere over a no-slip side, SST, diverging", sphere, still, true, true},
                                   {"waisted body on a road, SST, diverging", surface, standing, true, true}, {"waisted body on a road, no SST", surface, standing_laminar, true, true},
                                   {"sphere on a road, SST, diverging", sphere, rolling, true, true}, {"sphere on a road, no SST", sphere, rolling_laminar, true, true},
                                   {"wheel on a road, SST, diverging", one_wheel, rolling, true, true}, {"wheel on a road, no SST", one_wheel, rolling_laminar, true, true},
                                   {"sphere, no slip, lower", sphere, stick, false}, {"waisted body, no slip, lower", surface, stick, false},
                                   {"sphere, no slip, diverging", sphere, stick, true, true}, {"waisted body, WALE, diverging", surface, wale, true, true},
                                   {"waisted body, SST, diverging", surface, sst, true, true}, {"waisted body, diverging, lower", surface, stick, false, true},
                                   {"y: sphere, slip", sphere, slip, true, false, kY}, {"y: sphere, no slip", sphere, stick, true, false, kY}, {"y: sphere, SST, diverging", sphere, sst, true, true, kY},
                                   {"y: waisted body, slip", turned, slip, true, false, kY}, {"y: waisted body, no slip", turned, stick, true, false, kY},
                                   {"y: waisted body, no slip, upper side", turned, stick, false, false, kY}, {"y: waisted body, wall law", turned, wall_law, true, false, kY},
                                   {"y: waisted body, WALE, diverging", turned, wale, true, true, kY}, {"y: waisted body, SST", turned, sst, true, false, kY},
                                   {"y: waisted body, WENO5-Z", turned, fine, true, false, kY},
                                   {"y: grooved body, slip", grooved, slip, true, false, kY}, {"y: grooved body, no slip", grooved, stick, true, false, kY},
                                   {"y: grooved body, wall law", grooved, wall_law, true, false, kY}, {"y: grooved body, SST", grooved, sst, true, false, kY},
                                   {"y: above the road, slip", pair, slip, true, false, kY, single}, {"y: above the road, no slip", pair, stick, true, false, kY, single},
                                   {"y: above the road, SST", pair, sst, true, false, kY, single},
                                   {"y: wheel, slip", wheels, slip, true, false, kY, one_wheel}, {"y: wheel, no slip", wheels, stick, true, false, kY, one_wheel},
                                   {"y: wheel, no slip, diverging", wheels, stick, true, true, kY, one_wheel}, {"y: wheel, SST", wheels, sst, true, false, kY, one_wheel},
                                   {"y and z: sphere, no slip", sphere, stick, true, false, kY | kZ}, {"y and z: waisted body, slip", corner, slip, true, false, kY | kZ},
                                   {"y and z: waisted body, no slip", corner, stick, true, false, kY | kZ}, {"y and z: waisted body, SST", corner, sst, true, false, kY | kZ},
                                   {"y and z: along z, no slip", corner2, stick, true, false, kY | kZ}, {"y and z: along z, wall law", corner2, wall_law, true, false, kY | kZ},
                                   {"y and z: along z, no slip, upper", corner2, stick, false, false, kY | kZ}};
    for (const Row& row : rows) {
        Keys more = row.body;
        more.insert(more.end(), row.flow.begin(), row.flow.end());
        Simulation w, h;
        w.setup(box_params(true, n, more, row.planes), false);
        more.insert(more.end(), row.part.begin(), row.part.end());
        if (!row.upper && row.planes & kZ) more.push_back({"ibm_cz", "1"});
        if (!row.upper && row.planes & kY) more.push_back({"ibm_cy", "1"});
        h.setup(box_params(false, n, more, row.planes), false);
        const bool model = w.p.turbulence_model == "sst", viscous = w.p.use_viscous;
        const double plane = row.upper ? 0.0 : 1.0;
        if (model) {
            put_eddies(w, 1.0, 1.0);
            put_eddies(h, row.planes & kZ ? plane : 1.0, row.planes & kY ? plane : 1.0);
        }
        Field R, r, U = mirror_state(w, 1.0, row.diverging, row.planes, 1.0), u = mirror_state(h, row.planes & kZ ? plane : 1.0, row.diverging, row.planes, row.planes & kY ? plane : 1.0);
        if (w.p.bc_ymin != "wall" && !(row.planes & kY)) {
            // over a wall no gas goes through the side: v grows from zero there, linearly (dv/dy beside a wall is one-sided on a side of the domain, taken
            // through the wall's own value between cells: the same for a linear v)
            const auto lift = [](const Simulation& s, Field& F, double at) {
                for (int k = 0; k < s.mesh.nz; ++k)
                    for (int j = 0; j < s.mesh.ny; ++j)
                        for (int i = 0; i < s.mesh.nx; ++i) {
                            State& c = F[static_cast<size_t>(s.mesh.cell(i, j, k))];
                            State W = s.fluid.cons_to_prim(c);
                            W[2] = 0.3 * s.mesh.yc(j) * std::cos(1.1 * s.mesh.xc(i)) * std::cos(1.3 * (s.mesh.zc(k) - at));
                            c = s.fluid.prim_to_cons(W);
                        }
            };
            lift(w, U, 1.0);
            lift(h, u, plane);
        }
        const double S = flat_residual(w, U, R), s = flat_residual(h, u, r);
        const std::array<double, 3> L = w.cell_engine->cut_loads(), l = h.cell_engine->cut_loads();
        const double diff = half_difference(w, R, r, row.upper, viscous, row.planes), eddies = model ? half_difference(w, eddy_residual(w), eddy_residual(h), row.upper, true, row.planes) : 0.0;
        // (of the whole body cut across y the lift is zero: symmetry_lift_of_a_body_that_stands_on_a_side)
        const double parts = row.planes == (kY | kZ) ? 4.0 : 2.0;
        const double off = std::max(std::abs(parts * l[0] - L[0]), row.planes & kY ? 0.0 : std::abs(parts * l[1] - L[1])) / (std::abs(L[0]) + std::abs(L[1]));
        const Field before = U;
        flat_post_stage(w, U);
        flat_post_stage(h, u);
        const double stage = half_difference(w, U, u, row.upper, false, row.planes);
        std::printf("    %-36s residual %.1e, k and omega %.1e, wave speed %.1e, loads %.1e, redistributed %.1e\n", row.name, diff, eddies, std::abs(S - s) / S, off, stage);
        // (the walls the gas slides along read the curvature, a difference of normals over 3 cells; where a wall point lies some 1e-11 off a flat facet of the
        // wheel its normal is good to 1e-5 only)
        // (cut by the z plane and standing on its patch the wheel is 1.2e-5 off with the model, on a slip floor as on the road: its curvature)
        const bool standing_wheel = std::string(row.name).rfind("wheel on a road, SST", 0) == 0;
        const double mark = std::string(row.name).find("wheel") != std::string::npos && (model || !viscous) ? (standing_wheel ? 2e-5 : 1e-5) : 1e-8;
        CHECK(diff < mark);
        CHECK(eddies < mark);
        CHECK(std::abs(S - s) < 1e-9 * S);
        CHECK(off < 0.1 * mark);
        double shared = 0.0;
        for (size_t c = 0; c < U.size(); ++c) shared = std::max(shared, std::abs(U[c][1] - before[c][1]));
        CHECK(shared > 1e-4);   // (small cells took part)
        CHECK(stage < 1e-12);
        // the part does read images: across y in the fits and, where walls face the plane, in the neighbourhoods of the small cells
        if (row.planes & kY) {
            size_t fits = 0, members = 0;
            for (const Band3& b : flat_wall3(h).data().band) fits += std::any_of(b.nm, b.nm + b.n, [](unsigned char a) { return (a & kMirrorY) != 0; });
            for (const Srd3& e : flat_wall3(h).data().srd) members += std::any_of(e.mf, e.mf + e.nm, [](unsigned char a) { return (a & kMirrorY) != 0; });
            CHECK(fits > 0);
            if (std::string(row.name).find("grooved") != std::string::npos || std::string(row.name).find("wheel") != std::string::npos) CHECK(members > 0);
        }
    }
}

TEST(symmetry_lift_of_a_body_that_stands_on_a_side) {
    // no gas under the flat patch of a wheel: the lift is that of the pressure above p_out. Gas at rest at p_out: no force. A pressure p_out + b y^2, even about
    // the road: the integral over the wetted surface is that of its gradient over the wheel
    const int n = 48;
    const TriMesh tyre = wheel(0.5, 0.44, 0.23, 120);
    Simulation s;
    s.setup(box_params(false, n, {{"ibm_shape", "Surface"}, {"ibm_file", write_stl("symmetry_wheel.stl", tyre)}, {"use_viscous", "false"}}, kY), false);
    const double b = 2.0, p0 = s.p.p_out;
    double ref = 0.0;   // -(integral of 2 b y over the wheel), by thin layers
    for (int k = 0; k < 400; ++k) {
        const double dy = 0.94 / 400, y = (k + 0.5) * dy;
        ref -= 2.0 * b * y * tri_mesh_slice_area(tyre, 1, y) * dy;
    }
    std::array<double, 3> rest{}, load{};
    for (const bool still : {true, false}) {
        Field U(static_cast<size_t>(s.mesh.num_cells())), R;
        for (size_t c = 0; c < U.size(); ++c) {
            const double y = s.mesh.yc(static_cast<int>(c) / s.mesh.nx % s.mesh.ny);
            U[c] = s.fluid.prim_to_cons({1.0, 0.0, 0.0, p0 + (still ? 0.0 : b * y * y), 0.0});
        }
        flat_residual(s, U, R);
        (still ? rest : load) = s.cell_engine->cut_loads();
    }
    std::printf("    at rest (%.1e, %.1e, %.1e); under p_out + b y^2: Fx %.1e, Fy %.5f, exact %.5f\n", rest[0], rest[1], rest[2], load[0], load[1], ref);
    CHECK(std::max({std::abs(rest[0]), std::abs(rest[1]), std::abs(rest[2])}) < 1e-12 * p0);
    CHECK_NEAR(load[1] / ref, 1.0, 0.01);
    CHECK(std::abs(load[0]) < 1e-3 * std::abs(ref));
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

TEST(symmetry_only_a_slip_y_or_z_side_may_cut_a_body_at_rest) {
    const std::string file = write_stl("symmetry_waisted.stl", turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.5, 40, 48));
    const Keys surface = {{"ibm_shape", "Surface"}, {"ibm_file", file}};
    const auto runs = [&](const Keys& body, const Keys& more, unsigned planes = kZ) {
        Keys all = body;
        all.insert(all.end(), more.begin(), more.end());
        try {
            Simulation s;
            s.setup(box_params(false, 24, all, planes), false);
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
    for (const Keys& body : {surface, Keys{}}) {   // a y side, and one of each
        CHECK(runs(body, {}, kY));
        CHECK(runs(body, {{"ibm_cy", "1"}}, kY));
        CHECK(runs(body, {}, kY | kZ));
        CHECK(!runs(body, {{"bc_ymin", "no_slip"}}, kY));
        CHECK(runs(body, {{"bc_ymin", "moving_wall"}, {"v_in", "0"}}, kY));   // a road that moves along x
        CHECK(!runs(body, {{"bc_ymin", "moving_wall"}, {"v_in", "0.1"}}, kY));
        CHECK(!runs(body, {{"bc_ymin", "moving_wall"}, {"v_in", "0"}, {"use_bodyforce", "true"}, {"gy", "-1"}}, kY));
        CHECK(!runs(body, {{"bc_zmin", "moving_wall"}, {"v_in", "0"}}, kZ));
        CHECK(!runs(body, {{"bc_ymin", "moving_wall"}, {"v_in", "0"}, {"use_viscous", "false"}}, kY));
        CHECK(!runs(body, {{"ibm_vx", "0.1"}}, kY));
        CHECK(!runs(body, {{"use_bodyforce", "true"}, {"gy", "-1"}}, kY));   // a force across the side: the flow is not its own mirror image there
        CHECK(runs(body, {{"use_bodyforce", "true"}, {"gx", "1"}, {"gy", "0"}}, kY));
        CHECK(!runs(body, {{"use_bodyforce", "true"}, {"gy", "0"}, {"gz", "-1"}}, kZ));
        CHECK(!runs(body, {{"bc_ymin", "periodic"}, {"bc_ymax", "periodic"}}, kY));
    }
    CHECK(!runs({}, {{"ibm_cy", "0.1"}}, kY));
}

TEST(symmetry_shear_between_a_plate_and_a_moving_road_is_exact) {
    // a thick plate at rest over a road that moves at V, g cells below it: u falls linearly from V on the road to 0 at the plate. Away from the plate's edges the
    // gas is in balance along x, the energy grows by the heating mu (V / g)^2, and the stress on the plate is mu V / g; also where the plate's image lies in the fits
    const auto plate = [](double from, double to) {
        TriMesh b;
        for (int k = 0; k < 8; ++k) b.v.push_back({k & 1 ? 0.71 : -0.71, k & 2 ? to : from, k & 4 ? 0.71 : -0.71});
        for (const auto& t : std::vector<std::array<int, 3>>{{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4}, {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}}) b.t.push_back({t[0], t[1], t[2]});
        return b;
    };
    const int n = 24;
    const double h = 2.0 / n, V = 0.7;
    for (const double cells : {0.6, 0.93, 1.4, 2.37})
        for (const bool upper : {false, true}) {   // the road below or above
            const double g = cells * h;
            const std::string file = write_stl("symmetry_plate.stl", upper ? plate(-0.6, -g) : plate(g, 0.6)), side = upper ? "bc_ymax" : "bc_ymin";
            Simulation s;
            s.setup(box_params(false, n, {{"ibm_shape", "Surface"}, {"ibm_file", file}, {side, "moving_wall"}, {"u_in", std::to_string(V)}, {"v_in", "0"}, {"ibm_cy", upper ? "1" : "0"}}, kY), false);
            const double mu = s.p.mu;
            Field U(static_cast<size_t>(s.mesh.num_cells())), R;
            const CutGeometry3& geo = flat_wall3(s).geometry();
            const Mesh& wm = flat_wall3(s).mesh();
            const auto depth = [&](double y) { return upper ? 1.0 - y : y; };
            for (int k = 0; k < s.mesh.nz; ++k)
                for (int j = 0; j < s.mesh.ny; ++j)
                    for (int i = 0; i < s.mesh.nx; ++i) {
                        double y = s.mesh.yc(j);
                        const int wi = i - geo.i0, wj = j - geo.j0, wk = k - geo.k0;
                        if (wi >= 0 && wj >= 0 && wk >= 0 && wi < wm.nx && wj < wm.ny && wk < wm.nz)
                            if (const int kc = geo.cut_index(wm.cell(wi, wj, wk)); kc >= 0) y = geo.centroid[static_cast<size_t>(kc)][1];
                        U[static_cast<size_t>(s.mesh.cell(i, j, k))] = s.fluid.prim_to_cons({1.0, V * std::max(0.0, 1.0 - depth(y) / g), 0.0, 17.0, 0.0});
                    }
            flat_residual(s, U, R);
            const CutWall3::Cut3& C = flat_wall3(s).data();
            double momentum = 0.0, across = 0.0;
            int seen = 0, images = 0;
            for (const Band3& b : C.band) {
                const int i = b.cell % wm.nx + geo.i0, j = b.cell / wm.nx % wm.ny + geo.j0, k = b.cell / (wm.nx * wm.ny) + geo.k0;
                if (std::abs(s.mesh.xc(i) - 1.013) > 0.5 || std::abs(s.mesh.zc(k) - 0.987) > 0.5 || !(depth(s.mesh.yc(j)) - 0.5 * h < g) || !(C.alpha[static_cast<size_t>(b.slot)] > 0.0)) continue;
                const State& r = R[static_cast<size_t>(s.mesh.cell(i, j, k))];
                ++seen;
                for (int e = 0; e < b.nw; ++e) images += b.wr[e];
                momentum = std::max(momentum, std::abs(r[1]) / (mu * V / (g * h)));
                across = std::max({across, std::abs(r[2]), std::abs(r[4])});
            }
            std::printf("    gap of %.2f cells, road %s: %d cells, %d walls of the image; balance along x %.1e of the stress over a cell, across %.1e\n", cells, upper ? "above" : "below", seen, images, momentum, across);
            CHECK(seen > 50);
            CHECK((cells < 1.0) == (images > 0));
            CHECK(momentum < 1e-10);
            CHECK(across < 1e-10);
        }
}

TEST(symmetry_a_moving_road_does_the_work_of_its_force_on_the_gas) {
    // periodic along x and z, a slip side above: no mass enters, along x only the road and the body act on the gas, and only the road does work, its speed times its force
    const std::string tyre = write_stl("symmetry_wheel.stl", wheel(0.5, 0.44, 0.23, 60));
    for (const bool model : {false, true})
        for (const Keys& body : {Keys{}, Keys{{"ibm_shape", "Surface"}, {"ibm_file", tyre}}}) {
            const double V = 0.7;
            Keys more = body;
            more.insert(more.end(), {{"bc_ymin", "moving_wall"}, {"bc_ymax", "wall"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_zmin", "periodic"}, {"bc_zmax", "periodic"}, {"u_in", std::to_string(V)}, {"v_in", "0"}});
            if (model) more.push_back({"turbulence_model", "sst"});
            Simulation s;
            s.setup(box_params(false, 24, more, kY), false);
            if (model) put_eddies(s, 0.0, 0.0);
            const Field U = mirror_state(s, 0.0, true, kY);
            Field R;
            flat_residual(s, U, R);
            const CutGeometry3& geo = flat_wall3(s).geometry();
            const Mesh& wm = flat_wall3(s).mesh();
            const double cell = s.mesh.dx * s.mesh.dy * s.mesh.dz;
            const auto in_window = [&](int i, int j, int k) {
                const int wi = i - geo.i0, wj = j - geo.j0, wk = k - geo.k0;
                return wi >= 0 && wj >= 0 && wk >= 0 && wi < wm.nx && wj < wm.ny && wk < wm.nz ? wm.cell(wi, wj, wk) : -1;
            };
            double sum[3] = {0.0, 0.0, 0.0}, size = 0.0;   // mass, momentum along x, energy of all the gas
            for (int k = 0; k < s.mesh.nz; ++k)
                for (int j = 0; j < s.mesh.ny; ++j)
                    for (int i = 0; i < s.mesh.nx; ++i) {
                        const int w = in_window(i, j, k);
                        const double volume = cell * (w >= 0 ? geo.alpha_of(w) : 1.0);
                        const State& r = R[static_cast<size_t>(s.mesh.cell(i, j, k))];
                        sum[0] += volume * r[0];
                        sum[1] += volume * r[1];
                        sum[2] += volume * r[3];
                        size += volume * std::abs(r[3]);
                    }
            const double force = sum[1] + s.cell_engine->cut_loads()[0];   // of the road on the gas
            std::printf("    %s%s: force of the road %.4e, its work %.6e, energy of the gas %.6e, off by %.1e of all the exchanges; mass %.1e\n", body.empty() ? "sphere" : "wheel", model ? ", SST" : "",
                        force, V * force, sum[2], std::abs(sum[2] - V * force) / size, std::abs(sum[0]) / size);
            CHECK(std::abs(force) > 1e-4);
            CHECK(std::abs(sum[2] - V * force) < 1e-12 * size);
            CHECK(std::abs(sum[0]) < 1e-12 * size);
            if (!model) continue;
            // that force is the wall law's on the part of the road the body leaves open, in the wall's band as elsewhere
            flat_put(s, U);
            const CellMesh& m = *s.cells;
            std::map<int, double> tau;   // per leaf of the road the first entry: the road's (those of the body's wall follow)
            for (const auto& [leaf, w] : s.cell_engine->sst_wall_samples(m, m.U))
                if (m.cj[static_cast<size_t>(leaf)] == 0) tau.emplace(leaf, w.tx);
            double law = 0.0;
            int band = 0, part = 0;   // faces of the road in the wall's band, those a body covers in part
            for (const auto& [leaf, tx] : tau) {
                const int c = static_cast<int>(flat_cell(s, leaf)), w = in_window(c % s.mesh.nx, c / s.mesh.nx % s.mesh.ny, c / (s.mesh.nx * s.mesh.ny));
                const double open = w >= 0 ? geo.face_beta(wm, w, 2) : 1.0;
                law += tx * s.mesh.dx * s.mesh.dz * open;
                if (w >= 0 && geo.alpha_of(w) > 0.0 && geo.alpha_of(w) < 1.0) ++band, part += open < 1.0;
            }
            std::printf("    the law's force on the open road %.6e (off by %.1e), %d cut cells on it, %d under the body in part\n", law, std::abs(law - force) / std::abs(force), band, part);
            CHECK(band > 4 && part > 4);
            CHECK(std::abs(law - force) < 1e-12 * std::abs(force));
        }
}

TEST(symmetry_a_moving_road_has_no_friction_in_a_stream_at_its_speed) {
    // on no face of the road, those the body covers in part included; and nothing happens on the road away from the body
    const std::string tyre = write_stl("symmetry_wheel.stl", wheel(0.5, 0.44, 0.23, 60));
    for (const Keys& body : {Keys{}, Keys{{"ibm_shape", "Surface"}, {"ibm_file", tyre}}}) {
        Keys more = body;
        more.insert(more.end(), {{"bc_ymin", "moving_wall"}, {"bc_ymax", "wall"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_zmin", "periodic"}, {"bc_zmax", "periodic"}, {"u_in", "0.7"}, {"v_in", "0"},
                                 {"turbulence_model", "sst"}});
        Simulation s;
        s.setup(box_params(false, 24, more, kY), false);
        put_eddies(s, 0.0, 0.0);
        const Field U(static_cast<size_t>(s.mesh.num_cells()), s.fluid.prim_to_cons({1.0, 0.7, 0.0, 17.0, 0.0}));
        Field R;
        flat_residual(s, U, R);
        const std::vector<double> alpha = flat_alpha(s);
        flat_put(s, U);
        const int nx = s.mesh.nx, nz = s.mesh.nz;
        std::map<int, double> tau;   // per leaf of the road the first entry: the road's
        for (const auto& [leaf, w] : s.cell_engine->sst_wall_samples(*s.cells, s.cells->U))
            if (s.cells->cj[static_cast<size_t>(leaf)] == 0) tau.emplace(leaf, std::abs(w.tau));
        double most = 0.0, moved = 0.0;
        for (const auto& [leaf, t] : tau) most = std::max(most, t);
        int under = 0, away = 0, missed = 0;   // missed: road faces with an open part and no law
        std::vector<char> has(static_cast<size_t>(s.mesh.num_cells()), 0);
        for (const auto& [leaf, t] : tau) has[flat_cell(s, leaf)] = 1;
        const CutGeometry3& geo = flat_wall3(s).geometry();
        const Mesh& wm = flat_wall3(s).mesh();
        for (int k = 0; k < nz; ++k)
            for (int i = 0; i < nx; ++i) {
                const int wi = i - geo.i0, wk = k - geo.k0;
                const double open = wi >= 0 && wk >= 0 && geo.j0 == 0 && wi < wm.nx && wk < wm.nz ? geo.face_beta(wm, wm.cell(wi, 0, wk), 2) : 1.0;
                missed += open > 0.0 && !has[static_cast<size_t>(s.mesh.cell(i, 0, k))];
                under += alpha[static_cast<size_t>(s.mesh.cell(i, 0, k))] < 1.0;
                bool clear = true;
                for (int c = -2; c <= 2; ++c)
                    for (int a = -2; a <= 2; ++a)
                        for (int j = 0; j <= 2; ++j) clear = clear && alpha[static_cast<size_t>(s.mesh.cell((i + a + nx) % nx, j, (k + c + nz) % nz))] == 1.0;
                if (!clear) continue;
                ++away;
                for (int q = 0; q < 5; ++q) moved = std::max(moved, std::abs(R[static_cast<size_t>(s.mesh.cell(i, 0, k))][static_cast<size_t>(q)]));
            }
        std::printf("    %s: %zu road faces, %d under the body in part or whole, largest shear %.1e; %d cells away from it, largest residual %.1e\n", body.empty() ? "sphere" : "wheel", tau.size(), under, most, away,
                    moved);
        CHECK(missed == 0 && static_cast<int>(tau.size()) > nx * nz / 2);
        CHECK(under > 4 && away > nx);
        CHECK(most < 1e-24);
        CHECK(moved < 1e-12);
    }
}

TEST(symmetry_a_body_on_a_moving_road_keeps_the_mass_and_gains_the_roads_work) {
    // twenty steps in a box with nothing but the road, a slip side above and a tyre on the road: the mass stays, the gas gains the work of the law's force on the open road
    const std::string tyre = write_stl("symmetry_wheel.stl", wheel(0.5, 0.44, 0.23, 60));
    const double V = 0.7;
    const Keys more = {{"ibm_shape", "Surface"}, {"ibm_file", tyre}, {"bc_ymin", "moving_wall"}, {"bc_ymax", "wall"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}, {"bc_zmin", "periodic"}, {"bc_zmax", "periodic"},
                       {"u_in", std::to_string(V)}, {"v_in", "0"}, {"turbulence_model", "sst"}};
    Simulation s;
    s.setup(box_params(false, 24, more, kY), false);
    put_eddies(s, 0.0, 0.0);
    const Field start = mirror_state(s, 0.0, true, kY);
    flat_ready(s);
    flat_put(s, start);
    CellMesh& m = *s.cells;
    const CutGeometry3& geo = flat_wall3(s).geometry();
    const Mesh& wm = flat_wall3(s).mesh();
    const std::vector<double> alpha = flat_alpha(s);
    const auto totals = [&] {
        std::array<double, 2> out{};
        for (int c = 0; c < m.num_leaves(); ++c) {
            const double volume = alpha[flat_cell(s, c)] * s.mesh.dx * s.mesh.dy * s.mesh.dz;
            out[0] += volume * m.U[static_cast<size_t>(c)][0];
            out[1] += volume * m.U[static_cast<size_t>(c)][3];
        }
        return out;
    };
    const std::unique_ptr<TimeScheme> ts = make_time_scheme(TimeSchemeType::ExplicitEuler, 0.4);
    CellAdvance adv(m, *s.cell_engine, *ts);
    double S = s.cell_engine->wave_speed(m, m.U), t = 0.0, work = 0.0;
    // (as at the start of a run: the linked slivers of the hand-made states take their control volume's average)
    s.cell_engine->cut_link_states(m, m.U);
    const std::array<double, 2> before = totals();
    for (int step = 0; step < 20; ++step) {
        const double dt = 0.4 * (2.0 / 3.0) * s.mesh.dx / S;
        std::map<int, double> tau;
        for (const auto& [leaf, w] : s.cell_engine->sst_wall_samples(m, m.U))
            if (m.cj[static_cast<size_t>(leaf)] == 0) tau.emplace(leaf, w.tx);
        for (const auto& [leaf, tx] : tau) {
            const size_t c = flat_cell(s, leaf);
            const int i = static_cast<int>(c) % s.mesh.nx - geo.i0, k = static_cast<int>(c) / (s.mesh.nx * s.mesh.ny) - geo.k0;
            const double open = i >= 0 && k >= 0 && geo.j0 == 0 && i < wm.nx && k < wm.nz ? geo.face_beta(wm, wm.cell(i, 0, k), 2) : 1.0;
            work += dt * V * tx * s.mesh.dx * s.mesh.dz * open;
        }
        S = adv.step(dt, t);
        t += dt;
    }
    const std::array<double, 2> after = totals();
    std::printf("    mass moves by %.1e of itself; energy gained %.10e, the road's work %.10e, apart by %.1e of it\n", std::abs(after[0] / before[0] - 1.0), after[1] - before[1], work,
                std::abs(after[1] - before[1] - work) / std::abs(work));
    CHECK(std::abs(work) > 1e-5);
    CHECK(std::abs(after[0] / before[0] - 1.0) < 1e-12);
    CHECK(std::abs(after[1] - before[1] - work) < 1e-13 * before[1]);   // (the rounding of the energy the gas holds)
}

TEST(symmetry_small_cells_beside_a_moving_road_do_not_depend_on_its_speed) {
    // the implicit terms are made at the set-up, after a remesh, on every new share and after a resume, at whatever speed the road had last
    const std::string tyre = write_stl("symmetry_wheel.stl", wheel(0.5, 0.44, 0.23, 60));
    Simulation s;
    s.setup(box_params(false, 24, {{"ibm_shape", "Surface"}, {"ibm_file", tyre}, {"bc_ymin", "moving_wall"}, {"v_in", "0"}}, kY), false);
    CutWall3& wall = flat_wall3(s);
    std::vector<std::array<double, 3>> first;
    int beside = 0;
    for (const double speed : {0.0, 0.7, 34.56789}) {
        wall.set_road_speed(speed);
        wall.implicit_setup(*s.ns);
        std::vector<std::array<double, 3>> d;
        for (const CutWall2::ImplicitCell& e : wall.implicit_cells()) d.push_back({e.d[0], e.d[1], e.d[2]});
        if (first.empty()) first = d;
        CHECK(d == first);
    }
    for (const Band3& b : wall.data().band) beside += std::any_of(b.wr, b.wr + b.nw, [](bool on) { return on; });
    CHECK(first.size() > 20 && beside > 10);
}

TEST(symmetry_on_the_graphics_card_equals_the_wall_bit_for_bit) {
    // bodies whose fits, small cells' neighbourhoods and viscous faces reach the mirror images across y, z and both
    const TriMesh groove = turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.6, 80, 48, 60.0), tyre = wheel(0.5, 0.44, 0.23, 60);
    const auto of_file = [](const std::string& file) { return Keys{{"ibm_shape", "Surface"}, {"ibm_file", file}}; };
    const Keys standing = of_file(write_stl("symmetry_grooved.stl", groove)), lying = of_file(write_stl("symmetry_lying_grooved.stl", along_y(groove))), wheels = of_file(write_stl("symmetry_wheel.stl", tyre));
    struct Row {
        const char* name;
        const Keys* body;
        unsigned planes;
        bool road = false;
    };
    int fits = 0, members = 0, nearby = 0, faces = 0, corners = 0;
    const Keys sphere;
    for (const Row& row : {Row{"half a sphere, z", &sphere, kZ}, Row{"half a sphere, y", &sphere, kY}, Row{"a quarter of a sphere", &sphere, kY | kZ}, Row{"grooved, z", &standing, kZ}, Row{"grooved, y", &lying, kY},
                           Row{"grooved, y and z", &standing, kY | kZ}, Row{"wheel, y", &wheels, kY}, Row{"wheel, y and z", &wheels, kY | kZ},
                           Row{"wheel on a moving road", &wheels, kY, true}, Row{"wheel on a moving road, z", &wheels, kY | kZ, true}, Row{"grooved on a moving road, z", &standing, kY | kZ, true}})
        for (const char* viscous : {"false", "true"}) {
            Keys more = *row.body;
            more.push_back({"use_viscous", viscous});
            if (row.road && std::string(viscous) == "false") continue;
            if (row.road) more.insert(more.end(), {{"bc_ymin", "moving_wall"}, {"v_in", "0"}});
            Simulation s;
            s.setup(box_params(false, 24, more, row.planes), false);
            const Field U = mirror_state(s, 0.0, true, row.planes);
            Field R;
            flat_residual(s, U, R);
            const CutWall3::Cut3& C = flat_wall3(s).data();
            for (const Band3& b : C.band)
                for (int e = 0; e < b.n; ++e) {
                    fits += (b.nf[e] & kMirrorY) != 0;
                    corners += b.nf[e] == (kMirrorY | kMirrorZ);
                }
            for (const Srd3& e : C.srd) {
                for (int t = 0; t < e.nm; ++t) members += (e.mf[t] & kMirrorY) != 0;
                for (int t = 0; e.grad && t < e.nk; ++t) nearby += (e.kf[t] & kMirrorY) != 0;
            }
            const WallArrays tables(flat_wall3(s));
            faces += tables.table.faces - tables.table.pairs;
            check_wall_kernels(s, std::string(row.name) + (s.p.use_viscous ? ", no slip" : ", slip"));
        }
    CHECK(fits > 100 && members > 10 && nearby > 10 && faces > 100 && corners > 5);
}

TEST(symmetry_residual_on_a_refined_mesh_is_that_of_the_whole_body) {
    // the octree round the whole body and round its half: the same leaves, and the same residual at every leaf, also where a level jump
    // meets the plane (the viscous rows at a constant density: see mirror_state)
    const std::string file = write_stl("symmetry_waisted.stl", turned_body(0.0, 0.0, 0.0, 0.7, 0.55, 0.5, 40, 48));
    const Keys tree = {{"use_amr", "true"}, {"amr_max_level", "1"}, {"Lx", "4"}, {"nx", "32"}, {"ibm_shape", "Surface"}, {"ibm_file", file}};
    // cut across y: a wheel standing on the side
    const TriMesh tyre = wheel(0.5, 0.44, 0.23, 60);
    const Keys road = {{"use_amr", "true"}, {"amr_max_level", "1"}, {"Lx", "4"}, {"nx", "32"}, {"ibm_shape", "Surface"}, {"ibm_file", write_stl("symmetry_wheels.stl", mirrored_body(tyre, 1, 0.0, true))}};
    for (const auto& [model, planes] : std::vector<std::pair<std::string, unsigned>>{{"inviscid", kZ}, {"viscous", kZ}, {"sst", kZ}, {"sst, a wheel on the road", kZ}, {"viscous, a wheel on the road", kZ}, {"inviscid", kY}, {"viscous", kY}, {"sst", kY}}) {
        const bool on_road = model.find("wheel") != std::string::npos, sst = model.rfind("sst", 0) == 0, viscous = model != "inviscid", on_y = planes == kY;
        const unsigned cut = planes;
        Keys more = on_y ? road : tree;
        more.push_back({"use_viscous", viscous ? "true" : "false"});
        more.push_back({"turbulence_model", sst ? "sst" : "none"});
        if (on_road)
            for (const auto& kv : Keys{{"bc_ymin", "moving_wall"}, {"v_in", "0"}, {"u_in", "0.7"}, {"ibm_cy", "0"}, {"ibm_file", write_stl("symmetry_wheel.stl", tyre)}}) more.push_back(kv);
        struct Leaves {
            std::map<std::array<int, 4>, std::array<double, 7>> R;   // per leaf (level, i, the index along the plane, that from the plane)
            std::set<std::array<int, 4>> jump;                       // those within two cells of a level jump
            std::array<double, 3> loads{};
        };
        const auto residual = [&](bool whole) {
            Simulation s;
            s.setup(box_params(whole, 16, more, cut), false);
            s.initialize_field();
            CellMesh& m = *s.cells;
            const double plane = whole ? 1.0 : 0.0;
            for (int c = 0; c < m.num_leaves(); ++c) {
                const double x = m.xc(c), y = m.yc(c), z = m.zc(c) - plane, f = std::cos(1.3 * z);
                m.U[static_cast<size_t>(c)] = s.fluid.prim_to_cons({viscous ? 1.0 : 1.0 + 0.1 * std::sin(1.3 * x) * std::cos(0.9 * y) * f, 1.0 + 0.2 * std::sin(0.7 * y + 0.5 * x) * f, 0.15 * std::cos(1.1 * x) * f,
                                                                    17.0 + 0.5 * std::cos(0.6 * x + 0.4 * y) * f, 0.3 * std::sin(1.1 * z) * std::cos(0.8 * x)});
                if (on_y) {   // even about y = plane
                    const double e = y - plane, d = std::cos(1.1 * e), r = std::cos(1.3 * m.zc(c));
                    m.U[static_cast<size_t>(c)] = s.fluid.prim_to_cons({viscous ? 1.0 : 1.0 + 0.1 * std::sin(1.3 * x) * d * r, 1.0 + 0.2 * std::sin(0.5 * x) * d * r, 0.25 * std::sin(1.2 * e) * std::cos(0.7 * x) * r,
                                                                        17.0 + 0.5 * std::cos(0.6 * x) * d * r, 0.2 * std::cos(0.8 * x + 0.6 * m.zc(c)) * d});
                }
                if (on_road) {   // (as over a wall in the rows of the uniform mesh: no gas goes through the side, v grows from zero there, linearly)
                    State W = s.fluid.cons_to_prim(m.U[static_cast<size_t>(c)]);
                    W[2] = 0.3 * y * std::cos(1.1 * x) * f;
                    m.U[static_cast<size_t>(c)] = s.fluid.prim_to_cons(W);
                }
                if (sst) m.T[static_cast<size_t>(c)] = {0.02 * (1.0 + 0.4 * std::sin(1.7 * x) * std::cos(1.9 * (on_y ? y - plane : z))), 40.0 * (1.0 + 0.3 * std::cos(1.2 * (on_y ? m.zc(c) : y)) * std::cos(1.1 * (on_y ? y - plane : z))), 0.0, 0.0, 0.0};
            }
            Field R;
            s.update_boundary_values(0.0, s.boundaries);
            s.cell_engine->residual(m, m.U, R);
            Leaves out;
            out.loads = s.cell_engine->cut_loads();
            const auto key = [&](int c) {
                const size_t q = static_cast<size_t>(c);
                const int l = static_cast<int>(m.level[q]);
                return on_y ? std::array<int, 4>{l, m.ci[q], m.ck[q], m.cj[q] - (whole ? m.ny_at(l) / 2 : 0)} : std::array<int, 4>{l, m.ci[q], m.cj[q], m.ck[q] - (whole ? m.nz_at(l) / 2 : 0)};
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
        std::printf("    %s, normal to %s: %zu leaves above the plane, %zu clear of the level jumps differ by %.1e, the others by %.1e; loads %.1e\n", model.c_str(), on_y ? "y" : "z", w.R.size(), compared, clear, beside, off);
        CHECK(missing == 0 && w.R.size() == h.R.size() && compared > 2000);
        const double mark = (on_y && (sst || !viscous)) || (on_road && sst) ? 1e-4 : 1e-8;   // (a wheel's curvature: see the rows of the uniform mesh)
        // (on a road with the model, beside a level jump: 3.1e-6 in the w momentum of one road-row leaf beside the plane, where dv/dy is one-sided on the side;
        // a wheel held above the road, not touching it, gives the same kind of difference, 3.8e-6)
        CHECK(clear < mark && beside < (on_road ? 1e-5 : 1e-8));
        CHECK(off < 0.1 * mark);
    }
}
