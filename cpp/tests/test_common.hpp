// Harness of the unit tests, shared by the test_*.cpp files: the registry, CHECK / CHECK_NEAR / TEST, and a few helpers.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <filesystem>
#include <fstream>
#include <functional>
#include <condition_variable>
#include <iterator>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <mutex>
#include <numeric>
#include <random>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "fv/CaseCheck.hpp"
#include "fv/CellAdvance.hpp"
#include "fv/CellFlux.hpp"
#include "fv/CellMesh.hpp"
#include "fv/CellParallel.hpp"
#include "fv/CellRemesh.hpp"
#include "fv/ParallelScan.hpp"
#include "fv/Simulation.hpp"
#include "fv/SolutionMapping.hpp"
#include "fv/Switches.hpp"
#include "../src/SchemesSimd.hpp"   // detail::simd_available: which path the bit-for-bit tests exercised

using namespace fv;
namespace fs = std::filesystem;

extern int g_fail, g_checks;   // defined in test_main.cpp

struct TestCaseReg {
    const char* name;
    void (*fn)();
};
std::vector<TestCaseReg>& registry();   // defined in test_main.cpp
struct Registrar {
    Registrar(const char* n, void (*f)()) { registry().push_back({n, f}); }
};

#define TEST(name)                                                                                                     \
    static void name();                                                                                                \
    static Registrar reg_##name(#name, &name);                                                                         \
    static void name()

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        ++g_checks;                                                                                                    \
        if (!(cond)) {                                                                                                 \
            ++g_fail;                                                                                                  \
            std::printf("    FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                                            \
        }                                                                                                              \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                                          \
    do {                                                                                                               \
        ++g_checks;                                                                                                    \
        const double va_ = (a), vb_ = (b);                                                                             \
        if (!(std::abs(va_ - vb_) <= (tol))) {                                                                         \
            ++g_fail;                                                                                                  \
            std::printf("    FAIL %s:%d  %s = %.15g, expected %.15g (tol %g)\n", __FILE__, __LINE__, #a, va_, vb_,     \
                        (double)(tol));                                                                                \
        }                                                                                                              \
    } while (0)

inline fs::path tmp_dir() {
    fs::path d = fs::temp_directory_path() / "fv_cpp_tests";
    fs::create_directories(d);
    return d;
}

inline SimParams params_for(const std::string& tc, std::initializer_list<std::pair<const char*, const char*>> kv) {
    Params p = baseline_defaults();
    p.merge(get_test_case(tc).defaults);
    p.set("test_case", tc);
    p.set("output_root", tmp_dir().string());
    for (const auto& e : kv) p.set(e.first, e.second);
    return SimParams::from(p);
}

inline Field uniform_field(const EOS& eos, int n, double rho, double u, double v, double p) {
    return Field(static_cast<size_t>(n), eos.prim_to_cons({rho, u, v, p}));
}

// Smooth, non-trivial state with nonzero velocity everywhere (also inside an immersed body)
inline State test_state(const EOS& eos, double x, double y) {
    return eos.prim_to_cons({1.0 + 0.1 * std::sin(1.3 * x) * std::cos(0.9 * y), 1.0 + 0.2 * std::sin(0.7 * y),
                             0.15 * std::cos(1.1 * x), 17.0 + 0.5 * std::cos(0.6 * x + 0.4 * y)});
}

inline SimParams airfoil_params(std::initializer_list<std::pair<const char*, const char*>> kv) {
    Params pr = baseline_defaults();
    pr.merge(get_test_case("IBM Airfoil").defaults);
    pr.set("test_case", "IBM Airfoil");
    pr.set("output_root", tmp_dir().string());
    pr.set("use_mpi", "false");
    for (const auto& e : kv) pr.set(e.first, e.second);
    return SimParams::from(pr);
}

inline double max_abs(const Field& R) {
    double m = 0.0;
    for (const State& r : R)
        for (double x : r) m = std::max(m, std::abs(x));
    return m;
}

inline bool bits_equal(const Field& a, const Field& b) {
    if (a.size() != b.size()) return false;
    for (size_t c = 0; c < a.size(); ++c)
        for (int q = 0; q < kNVar; ++q)
            if (!(a[c][q] == b[c][q])) return false;
    return true;
}

// The level passes with tiles against the residual R and speed S of the whole face list (CellFluxEngine::residual, which has no tiles), bit
// for bit; `tiled` is raised by the leaves in tiles. With FENICE_CHECK_HALO, on in the tests, a read of a flux left out gives NaN.
inline bool tiled_levels_equal(CellFluxEngine& eng, const CellMesh& m, const Field& R, double S, int& tiled) {
    double s = 0.0;
    bool same = true;
    for (int l = 0; l <= m.max_level; ++l) {
        if (m.level_begin[l + 1] == m.level_begin[l]) continue;
        Field Rl;
        s = std::max(s, eng.compute_level_fluxes(m, m.U, l, &Rl));
        eng.gather_level(m, l, false, Rl);
        same = same && bits_equal(Rl, Field(R.begin() + m.level_begin[l], R.begin() + m.level_begin[l + 1]));
        tiled += eng.tiled_leaves(m, l);
    }
    return same && s == S && eng.wave_speed(m, m.U) == S;
}

// ---------------------------------------------------------------------------
// A uniform run's own engine on states given row by row (after Simulation::setup, no initialize_field needed): what a run evaluates, with the
// leaves in tiles and regular blocks and the body forced in place.
// ---------------------------------------------------------------------------
inline void flat_ready(Simulation& s, bool again = false) {   // the tables of the engine, as at the start of a run
    CellMesh& m = *s.cells;
    if (!again && static_cast<int>(m.U.size()) == m.num_leaves() && s.cell_engine->forced_in_place) return;
    if (m.block_rule.marks) m.refind_blocks();
    m.U.resize(static_cast<size_t>(m.num_leaves()));
    s.cell_engine->build(m);
    s.cell_engine->forced_in_place = true;
}
inline size_t flat_cell(const Simulation& s, int leaf) {
    const CellMesh& m = *s.cells;
    const size_t c = static_cast<size_t>(leaf);
    return static_cast<size_t>(s.mesh.cell(m.ci[c], m.cj[c], m.dim == 3 ? m.ck[c] : 0));
}
inline void flat_put(Simulation& s, const Field& U) {   // the states of the leaves
    for (int c = 0; c < s.cells->num_leaves(); ++c) s.cells->U[static_cast<size_t>(c)] = U[flat_cell(s, c)];
}
inline void flat_rows(const Simulation& s, const Field& from, Field& to) {
    to.resize(from.size());
    for (int c = 0; c < s.cells->num_leaves(); ++c) to[flat_cell(s, c)] = from[static_cast<size_t>(c)];
}
// R(U) of a stage at the scheme's stage time and the largest wave speed.
inline double flat_residual(Simulation& s, const Field& U, Field& R) {
    flat_ready(s);
    flat_put(s, U);
    s.cell_engine->stage_time = s.scheme->stage_time;
    s.update_boundary_values(s.scheme->stage_time, s.boundaries);
    Field Rl;
    const double speed = s.cell_engine->compute_level_fluxes(*s.cells, s.cells->U, 0, &Rl);
    s.cell_engine->gather_level(*s.cells, 0, true, Rl);
    flat_rows(s, Rl, R);
    return speed;
}
// The fluid fraction of every cell (1 without a body, 0 for the cells the residual and the state of which mean nothing).
inline std::vector<double> flat_alpha(Simulation& s) {
    flat_ready(s);
    std::vector<double> a(static_cast<size_t>(s.cells->num_leaves()));
    for (int c = 0; c < s.cells->num_leaves(); ++c) a[flat_cell(s, c)] = s.cell_engine->fluid_fraction(*s.cells, c);
    return a;
}
// The cut-cell wall of the engine, and the mesh cell of a cell of its window.
inline CutWall2& flat_wall2(Simulation& s) {
    flat_ready(s);
    return const_cast<CutWall2&>(*s.cell_engine->cut_wall2());
}
inline CutWall3& flat_wall3(Simulation& s) {
    flat_ready(s);
    return const_cast<CutWall3&>(*s.cell_engine->cut_wall3());
}
inline int flat_wall_cell(const Simulation& s, int c) {
    if (const CutWall3* w = s.cell_engine->cut_wall3()) {
        const Mesh& v = w->mesh();
        const CutGeometry3& g = w->geometry();
        return s.mesh.cell(g.i0 + c % v.nx, g.j0 + (c / v.nx) % v.ny, g.k0 + c / (v.nx * v.ny));
    }
    const CutWall2& w = *s.cell_engine->cut_wall2();
    return s.mesh.cell(w.geometry().i0 + c % w.mesh().nx, w.geometry().j0 + c / w.mesh().nx);
}
// What follows a stage: the small cells redistributed, a sliver's state its master's.
inline void flat_post_stage(Simulation& s, Field& U) {
    flat_ready(s);
    flat_put(s, U);
    s.cell_engine->cut_post_stage(*s.cells, s.cells->U, 0);
    flat_rows(s, s.cells->U, U);
}
// Compares the graphics card's kernels of the 3-D wall with the wall, from the states of the last flat_residual (test_device.cpp).
void check_wall_kernels(Simulation& s, const std::string& name);
// The residual of the last flat_residual with the small cells' own viscous momentum terms implicit over dt.
inline void flat_scale(Simulation& s, Field& R, double dt) {
    Field Rl(R.size());
    for (int c = 0; c < s.cells->num_leaves(); ++c) Rl[static_cast<size_t>(c)] = R[flat_cell(s, c)];
    s.cell_engine->cut_scale_residual(*s.cells, Rl, dt, 0);
    flat_rows(s, Rl, R);
}
// The same residual from the face list alone, on a mesh with every face: the reference of the tiles and blocks.
inline double flat_faces(Simulation& s, const Field& U, Field& R) {
    const CellMesh& f = *s.cells;
    CellMesh m = f.dim == 3 ? CellMesh::make_3d(f.Lx, f.Ly, f.Lz, f.nx, f.ny, f.nz, 0, f.periodic_x, f.periodic_y, f.periodic_z, f.x0, f.y0, f.z0)
                            : CellMesh(f.Lx, f.Ly, f.nx, f.ny, 0, f.periodic_x, f.periodic_y, f.x0, f.y0);
    CellFluxEngine e(s.fluid, s.riemann, s.muscl.get(), s.boundaries);
    e.fourth_flux = s.p.fourth_flux();
    e.set_physics(s.cell_physics);
    e.build(m);
    e.forced_in_place = true;
    e.use_tiles = false;
    e.stage_time = s.scheme->stage_time;
    s.update_boundary_values(s.scheme->stage_time, s.boundaries);
    m.U.resize(U.size());
    for (int c = 0; c < m.num_leaves(); ++c) m.U[static_cast<size_t>(c)] = U[flat_cell(s, c)];
    Field Rl;
    const double speed = e.compute_level_fluxes(m, m.U, 0, &Rl);
    e.gather_level(m, 0, true, Rl);
    flat_rows(s, Rl, R);
    return speed;
}
// A moving body placed at `pose` (no state is carried over).
inline void flat_place(Simulation& s, const ImmersedBoundary::BodyPose& pose) {
    s.amr_body_->geo = pose;
    flat_ready(s, true);
}
// One step of one stage's length for the wall alone: a residual (its records), then the move to `pose` with the states carried over.
inline void flat_move(Simulation& s, const ImmersedBoundary::BodyPose& pose, double dt, Field& U) {
    flat_ready(s);
    s.cell_adaptor->follow_body();
    Field R;
    s.cell_engine->cut_record(true);
    flat_residual(s, U, R);
    s.cell_engine->cut_record(false);
    s.amr_body_->geo = pose;
    s.cell_engine->cut_move(*s.cells, s.cells->U, dt, {1.0});
    flat_rows(s, s.cells->U, U);
}
// The initial state of a run, row by row.
inline Field flat_start(Simulation& s) {
    s.initialize_field();
    s.cell_engine->forced_in_place = true;
    Field U;
    flat_rows(s, s.cells->U, U);
    return U;
}
// The time steps of a uniform run: the stepper of the engine, the body reset after every step.
class FlatRun {
public:
    explicit FlatRun(Simulation& sim) : s(sim) {
        flat_ready(s);
        adv = std::make_unique<CellAdvance>(*s.cells, *s.cell_engine, *s.scheme);
        if (s.p.positivity_fallback) adv->enable_positivity_fallback([this](const State& u) { return s.admissible(u); });
        adv->stage_hook = [this](int, double time) { s.update_boundary_values(time, s.boundaries); };
    }
    StepResult step(Field& U, double t, double t_max) {
        flat_put(s, U);
        const StepResult r = adv->step_cfl(s.dt_length, t, t_max, s.p.dt_max);
        if (s.p.use_ibm) s.cell_engine->solid_reset(*s.cells, s.cells->U);
        flat_rows(s, s.cells->U, U);
        return r;
    }
    double fixed_step(Field& U, double dt, double t) {   // a step of the length given; the wave speed
        flat_put(s, U);
        const double speed = adv->step(dt, t);
        if (s.p.use_ibm) s.cell_engine->solid_reset(*s.cells, s.cells->U);
        flat_rows(s, s.cells->U, U);
        return speed;
    }
    long long repairs() const { return adv->positivity_repairs(); }

private:
    Simulation& s;
    std::unique_ptr<CellAdvance> adv;
};
