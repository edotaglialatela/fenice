// Case files
// Part of the unit tests: see test_common.hpp for the harness; test_main.cpp holds main().
#include "test_common.hpp"

// ---------------------------------------------------------------------------
// Case files
// ---------------------------------------------------------------------------

namespace {
// Write `text` as <tmp>/<name>/case.toml and return the folder.
std::string write_case(const std::string& name, const std::string& text) {
    const fs::path d = tmp_dir() / "casefiles" / name;
    fs::create_directories(d);
    std::ofstream(d / "case.toml", std::ios::binary) << text;
    return d.string();
}

// The error message load_case_file throws for `text`, or "" if it loads.
std::string case_error(const std::string& name, const std::string& text) {
    try {
        load_case_file(write_case(name, text));
    } catch (const std::exception& e) { return e.what(); }
    return "";
}

const char* kMinimalCase = R"toml(
[case]
name = "Minimal"
[initial]
state = { rho = 1.0, p = 1.0 }
)toml";
}   // namespace

TEST(every_parameter_has_a_case_section) {
    const Params base = baseline_defaults();
    for (const auto& [k, v] : base.values()) {
        if (k == "test_case") continue;
        const bool ok = !param_section(k).empty();
        if (!ok) std::printf("    parameter '%s' has no case-file section\n", k.c_str());
        CHECK(ok);
    }
}

// WENO5-Z runs with AMR (also on MPI ranks) and SSP-RK3; rejected: SSP-RK2, a periodic axis shorter than three base cells with AMR,
// MPI ranks on the uniform mesh.
namespace {
// The remarks check_case makes about a case that sets `case_keys` (over the baseline), with `overrides` from --set.
std::vector<CaseFinding> findings(const std::map<std::string, std::string>& case_keys,
                                  const std::map<std::string, std::string>& overrides = {}) {
    ParamLayers layers;
    layers.baseline = baseline_defaults();
    for (const auto& kv : case_keys) layers.case_file.set(kv.first, kv.second);
    for (const auto& kv : overrides) layers.overrides.set(kv.first, kv.second);
    return check_case(layers);
}

bool mentions(const std::vector<CaseFinding>& f, const std::string& key, CaseFinding::Level level) {
    for (const CaseFinding& x : f)
        if (x.key == key && x.level == level) return true;
    return false;
}
}   // namespace

TEST(check_case_flags_keys_without_effect_and_restated_defaults) {
    // a clean case: nothing to say
    CHECK(findings({{"nx", "200"}, {"t_end", "0.2"}}).empty());
    // switched off: the keys behind the switch do nothing
    auto f = findings({{"gx", "0.5"}, {"mu", "0.01"}, {"amr_max_level", "3"}, {"ibm_radius", "0.3"}, {"n_cpus", "4"}});
    for (const char* k : {"gx", "mu", "amr_max_level", "ibm_radius", "n_cpus"}) CHECK(mentions(f, k, CaseFinding::Unused));
    // switched on: no warning
    f = findings({{"use_viscous", "true"}, {"mu", "0.01"}, {"use_amr", "true"}, {"amr_max_level", "3"}});
    CHECK(f.empty());
    // 2-D: the z keys do nothing; 3-D: they do
    CHECK(mentions(findings({{"Lz", "2.0"}, {"bc_zmin", "wall"}}), "Lz", CaseFinding::Unused));
    CHECK(findings({{"nz", "8"}, {"Lz", "2.0"}, {"bc_zmin", "wall"}, {"bc_zmax", "wall"}}).empty());
    // reconstruction-dependent keys
    CHECK(mentions(findings({{"muscl_limiter", "Minmod"}}), "muscl_limiter", CaseFinding::Unused));
    CHECK(findings({{"reconstruction", "muscl"}, {"muscl_limiter", "Minmod"}}).empty());
    CHECK(mentions(findings({{"reconstruction", "muscl"}, {"weno_epsilon", "1e-8"}}), "weno_epsilon", CaseFinding::Unused));
    // a value equal to the baseline default is a note, numerically ("1.0" is "1.00")
    f = findings({{"cfl", "0.50"}, {"gamma", "1.4"}});
    CHECK(mentions(f, "cfl", CaseFinding::Note) && mentions(f, "gamma", CaseFinding::Note));
    // an explicit mu next to reynolds is overridden
    CHECK(mentions(findings({{"use_viscous", "true"}, {"reynolds", "100"}, {"mu", "0.01"}}), "mu", CaseFinding::Unused));
    // inlet at rest, body across the edge or outside, 3-D case on a 2-D mesh, cfl, resolution
    CHECK(mentions(findings({{"bc_xmin", "vel_inlet"}}), "u_in", CaseFinding::Warning));
    CHECK(!mentions(findings({{"bc_xmin", "vel_inlet"}, {"u_in", "1.0"}}), "u_in", CaseFinding::Warning));
    CHECK(!mentions(findings({{"bc_xmin", "vel_inlet"}, {"u_in", "0.3*sqrt(gamma*p_out/rho_in)"}}), "u_in", CaseFinding::Warning));
    CHECK(mentions(findings({{"use_ibm", "true"}, {"ibm_cx", "2.0"}}), "ibm_cx", CaseFinding::Warning));
    CHECK(mentions(findings({{"use_ibm", "true"}, {"ibm_cx", "0.05"}}), "ibm_radius", CaseFinding::Warning));
    CHECK(mentions(findings({{"use_ibm", "true"}, {"ibm_radius", "0.02"}}), "ibm_radius", CaseFinding::Note));   // 4 cells across
    CHECK(mentions(findings({{"cfl", "1.5"}}), "cfl", CaseFinding::Warning));
    {
        ParamLayers l;
        l.baseline = baseline_defaults();
        l.requires_3d = true;
        l.requires_viscous = true;
        CHECK(mentions(check_case(l), "nz", CaseFinding::Error) && mentions(check_case(l), "use_viscous", CaseFinding::Warning));
    }
    {   // a start state far from the inlet's: other units; not judged when it is not known, or without an inlet
        ParamLayers l;
        l.baseline = baseline_defaults();
        l.case_file.set("bc_xmin", "vel_inlet");
        l.case_file.set("u_in", "30");
        l.case_file.set("rho_in", "1.2");
        l.case_file.set("p_out", "101325");
        CHECK(!mentions(check_case(l), "rho_in", CaseFinding::Warning));
        l.start_rho = 1.0;
        l.start_p = 100.0;
        CHECK(mentions(check_case(l), "rho_in", CaseFinding::Warning));
        l.start_p = 101325.0;
        CHECK(!mentions(check_case(l), "rho_in", CaseFinding::Warning));
        l.start_p = 100.0;
        l.case_file.set("bc_xmin", "wall");
        CHECK(!mentions(check_case(l), "rho_in", CaseFinding::Warning));
    }
    // a sphere cut by its plane of symmetry or on the road is meant; one cut by an open side is not, nor a cylinder across a side
    {
        const std::map<std::string, std::string> half = {{"use_ibm", "true"}, {"ibm_shape", "Sphere"}, {"nz", "50"}, {"ibm_cz", "0"}, {"bc_zmin", "wall"}, {"bc_zmax", "wall"}};
        auto with = [&](const char* key, const char* value) { auto keys = half; keys[key] = value; return keys; };
        CHECK(!mentions(findings(half), "ibm_radius", CaseFinding::Warning));
        CHECK(mentions(findings(with("bc_zmin", "transmissive")), "ibm_radius", CaseFinding::Warning));
        CHECK(mentions(findings(with("ibm_cx", "0.05")), "ibm_radius", CaseFinding::Warning));
        CHECK(mentions(findings(with("ibm_vx", "1.0")), "ibm_radius", CaseFinding::Warning));
        CHECK(mentions(findings(with("bc_zmin", "moving_wall")), "ibm_radius", CaseFinding::Warning));   // a road is a y side
        CHECK(mentions(findings(with("ibm_radius", "2.0")), "ibm_radius", CaseFinding::Warning));        // both z sides
        auto viscous = with("use_viscous", "true");
        CHECK(!mentions(findings(viscous), "ibm_radius", CaseFinding::Warning));
        viscous["ibm_cz"] = "0.05";   // off its plane of symmetry
        CHECK(mentions(findings(viscous), "ibm_radius", CaseFinding::Warning));
        std::map<std::string, std::string> wheel = {{"use_ibm", "true"}, {"ibm_shape", "Sphere"}, {"nz", "50"}, {"ibm_cz", "0.5"}, {"ibm_cy", "0"}, {"bc_ymin", "moving_wall"}, {"bc_ymax", "wall"},
                                                    {"use_viscous", "true"}, {"u_in", "1"}};
        CHECK(!mentions(findings(wheel), "ibm_radius", CaseFinding::Warning));
        auto modelled = wheel;   // with the SST model too
        modelled["turbulence_model"] = "sst";
        CHECK(!mentions(findings(modelled), "ibm_radius", CaseFinding::Warning));
        for (const auto& [key, value] : {std::pair<const char*, const char*>{"use_viscous", "false"}, {"v_in", "0.1"}}) {
            auto refused = wheel;
            refused[key] = value;
            CHECK(mentions(findings(refused), "ibm_radius", CaseFinding::Warning));
        }
    }
    // the graphics card: what a run on it does not cover is an error before the run
    CHECK(mentions(findings({{"device", "gpu"}, {"use_mpi", "true"}}), "device", CaseFinding::Error));
    CHECK(mentions(findings({{"device", "gpu"}, {"source_rho", "t"}}), "device", CaseFinding::Error));
    CHECK(!mentions(findings({{"use_mpi", "true"}, {"source_rho", "t"}}), "device", CaseFinding::Error));
    // --set is examined too, and the origin of each value is reported
    CHECK(mentions(findings({}, {{"gx", "1"}}), "gx", CaseFinding::Unused));
    ParamLayers layers;
    layers.baseline = baseline_defaults();
    layers.case_file.set("nx", "50");
    layers.config.set("ny", "60");
    layers.overrides.set("nx", "70");
    CHECK(param_origin(layers, "nx") == "--set" && param_origin(layers, "ny") == "config");
    CHECK(param_origin(layers, "cfl") == "baseline" && param_origin(layers, "no_such_key").empty());
}

TEST(shipped_cases_have_no_keys_without_effect) {
    for (const TestCase& tc : test_registry()) {
        ParamLayers layers;
        layers.baseline = baseline_defaults();
        layers.case_file = tc.defaults;
        layers.requires_3d = tc.three_d;
        layers.requires_viscous = tc.requires_viscosity;
        for (const CaseFinding& f : check_case(layers))
            if (f.level != CaseFinding::Note) {
                std::printf("    %s: %s\n", tc.key.c_str(), f.message.c_str());
                CHECK(false);
            }
    }
}

TEST(starter_templates_load_validate_and_are_clean) {
    const std::vector<std::string> names = template_names();
    CHECK(names.size() >= 5);
    for (const std::string& n : names) {
        const std::string key = "template:" + n;
        const TestCase& tc = get_test_case(key);
        ParamLayers layers;
        layers.baseline = baseline_defaults();
        layers.case_file = tc.defaults;
        layers.requires_3d = tc.three_d;
        layers.requires_viscous = tc.requires_viscosity;
        Params run = layers.baseline;
        run.merge(layers.case_file);
        run.set("test_case", tc.key);
        bool valid = true;
        try {
            SimParams::from(run);
        } catch (const std::exception& e) {
            std::printf("    template %s: %s\n", n.c_str(), e.what());
            valid = false;
        }
        CHECK(valid);
        CHECK(!tc.description.empty());
        // a template states the walls and sizes it is built on even where the default would do: notes are fine, warnings are not
        for (const CaseFinding& f : check_case(layers))
            if (f.level != CaseFinding::Note) {
                std::printf("    template %s: %s\n", n.c_str(), f.message.c_str());
                CHECK(false);
            }
    }
    bool refused = false;
    try {
        get_test_case("template:no_such_template");
    } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
}

TEST(weno5_combinations) {
    auto ok = [](std::initializer_list<std::pair<const char*, const char*>> sets) {
        Params p = baseline_defaults();
        p.set("reconstruction", "weno5");
        for (const auto& kv : sets) p.set(kv.first, kv.second);
        try {
            SimParams::from(p);
        } catch (const std::invalid_argument&) { return false; }
        return true;
    };
    const char* rk3 = "SSP Runge-Kutta 3";
    CHECK(ok({{"time_scheme", rk3}, {"use_mpi", "false"}}));
    CHECK(ok({{"time_scheme", rk3}, {"use_amr", "true"}, {"use_mpi", "false"}}));
    CHECK(ok({{"time_scheme", rk3}, {"use_amr", "true"}, {"use_mpi", "true"}}));
    CHECK(ok({{"time_scheme", rk3}, {"use_amr", "true"}, {"use_mpi", "true"}, {"flux_quadrature", "fourth"}}));
    CHECK(!ok({{"time_scheme", rk3}, {"use_amr", "true"}, {"use_mpi", "true"}, {"flux_quadrature", "fourth"}, {"use_ibm", "true"}}));
    CHECK(ok({{"time_scheme", rk3}, {"use_amr", "true"}, {"nz", "4"}, {"use_mpi", "false"}}));
    CHECK(!ok({{"time_scheme", "SSP Runge-Kutta 2"}, {"use_amr", "true"}, {"use_mpi", "false"}}));
    CHECK(ok({{"time_scheme", rk3}, {"use_mpi", "true"}}));
    CHECK(!ok({{"time_scheme", rk3}, {"use_amr", "true"}, {"use_mpi", "false"}, {"ny", "2"}, {"bc_ymin", "periodic"}, {"bc_ymax", "periodic"}}));
    CHECK(ok({{"time_scheme", rk3}, {"use_amr", "true"}, {"use_mpi", "false"}, {"ny", "3"}, {"bc_ymin", "periodic"}, {"bc_ymax", "periodic"}}));
}

// boundary_order is 2 by default, is 1 with a first-order scheme (nothing to extend) whatever was asked, and an explicit 1 is kept.
TEST(boundary_order_default) {
    auto order_of = [](std::initializer_list<std::pair<const char*, const char*>> sets) {
        Params p = baseline_defaults();
        for (const auto& kv : sets) p.set(kv.first, kv.second);
        return SimParams::from(p).boundary_order;
    };
    CHECK(order_of({{"reconstruction", "muscl"}}) == 2);
    CHECK(order_of({{"reconstruction", "weno5"}, {"time_scheme", "SSP Runge-Kutta 3"}}) == 2);
    CHECK(order_of({{"reconstruction", "muscl"}, {"use_amr", "true"}}) == 2);
    CHECK(order_of({{"reconstruction", "muscl"}, {"boundary_order", "1"}}) == 1);
    CHECK(order_of({{"reconstruction", "none"}}) == 1);
    CHECK(order_of({{"reconstruction", "none"}, {"boundary_order", "2"}}) == 1);
    CHECK(order_of({}) == 1);   // the baseline scheme is first order
    bool threw = false;
    try {
        order_of({{"reconstruction", "muscl"}, {"boundary_order", "3"}});
    } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

// reconstruction is the one key of the face reconstruction (none, muscl, weno5); the retired use_muscl is read as an alias
// with its old meaning, so every old input means what it meant: false (with reconstruction absent or its old default muscl) is first
// order, true with reconstruction absent is muscl, true with a reconstruction keeps it, false with a WENO scheme is an error as before.
TEST(retired_ibm_keys_are_read_and_refuse_the_removed_choices) {
    // ibm_method, ibm_wall, ibm_curvature and amr_refine_ibm are retired: an immersed body always has the cut-cell wall (its ghost values
    // follow the wall's curvature), kept at the finest level of an adaptive mesh. Old case files that say so still load; the removed
    // choices (the ghost-cell wall, the mask, no curvature, no body band) are an error.
    const auto throws = [](std::initializer_list<std::pair<const char*, const char*>> sets) {
        Params p = baseline_defaults();
        p.merge(get_test_case("IBM Flow over Cylinder").defaults);
        for (const auto& kv : sets) p.set(kv.first, kv.second);
        try {
            SimParams::from(p);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    CHECK(!throws({}));
    CHECK(!throws({{"ibm_method", "auto"}}));
    CHECK(throws({{"ibm_method", "Ghost"}}));
    CHECK(throws({{"ibm_method", "mask"}}));
    CHECK(!throws({{"ibm_wall", "cut"}}));
    CHECK(!throws({{"ibm_wall", "Cut"}}));
    CHECK(throws({{"ibm_wall", "ghost"}}));
    CHECK(!throws({{"ibm_curvature", "true"}}));
    CHECK(throws({{"ibm_curvature", "false"}}));
    CHECK(!throws({{"use_amr", "true"}, {"amr_refine_ibm", "true"}}));
    CHECK(throws({{"use_amr", "true"}, {"amr_refine_ibm", "false"}}));
}

TEST(use_muscl_is_read_as_reconstruction) {
    auto rec = [](std::initializer_list<std::pair<const char*, const char*>> sets, bool* alias = nullptr) {
        Params p = baseline_defaults();
        p.set("time_scheme", "SSP Runge-Kutta 3");
        for (const auto& kv : sets) p.set(kv.first, kv.second);
        const SimParams s = SimParams::from(p);
        if (alias) *alias = s.use_muscl_alias;
        return s.reconstruction;
    };
    bool alias = true;
    CHECK(rec({}, &alias) == "none" && !alias);
    CHECK(rec({{"use_muscl", "false"}}, &alias) == "none" && alias);
    CHECK(rec({{"use_muscl", "false"}, {"reconstruction", "muscl"}}) == "none");
    CHECK(rec({{"use_muscl", "true"}}) == "muscl");
    CHECK(rec({{"use_muscl", "true"}, {"reconstruction", "weno5"}}) == "weno5");
    CHECK(rec({{"use_muscl", "true"}, {"reconstruction", "muscl"}}) == "muscl");
    const auto throws = [&](std::initializer_list<std::pair<const char*, const char*>> sets) {
        try {
            rec(sets);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(throws({{"use_muscl", "false"}, {"reconstruction", "weno5"}}));
    CHECK(throws({{"reconstruction", "muscl3"}}));
    CHECK(throws({{"reconstruction", "weno3"}}));   // retired
    CHECK(!throws({{"reconstruction", "none"}}));
    // the reconstruction (not the alias) decides the scheme the solver builds
    Simulation sim;
    Params p = baseline_defaults();
    p.merge(get_test_case("Sod Shock Tube").defaults);
    p.set("test_case", "Sod Shock Tube");
    p.set("output_root", tmp_dir().string());
    p.set("use_mpi", "false");
    p.set("use_muscl", "true");
    sim.setup(SimParams::from(p), false);
    CHECK(sim.muscl != nullptr && sim.p.reconstruction == "muscl");
    p.set("use_muscl", "false");
    Simulation first;
    first.setup(SimParams::from(p), false);
    CHECK(first.muscl == nullptr && first.p.reconstruction == "none");
}

// Bad --set / --config values fail up front instead of being silently ignored or truncated.
TEST(parameter_validation) {
    auto error_of = [](std::initializer_list<std::pair<const char*, const char*>> sets) -> std::string {
        Params p = baseline_defaults();
        for (const auto& kv : sets) p.set(kv.first, kv.second);
        try {
            check_parameter_keys(p, "--set");
            SimParams::from(p);
        } catch (const std::invalid_argument& e) { return e.what(); }
        return "";
    };
    CHECK(error_of({}).empty());
    CHECK(error_of({{"nx", "200.0"}, {"cfl", " 0.4 "}, {"eos_type", "stiffened gas"}}).empty());
    CHECK(error_of({{"nX", "200"}}).find("did you mean 'nx'") != std::string::npos);
    CHECK(error_of({{"nx", "200.5"}}).find("not an integer") != std::string::npos);
    CHECK(error_of({{"cfl", "0.5x"}}).find("not a number") != std::string::npos);
    CHECK(error_of({{"cfl", "0"}}).find("cfl") != std::string::npos);
    CHECK(error_of({{"eos_type", "ideal"}}).find("eos_type") != std::string::npos);
    CHECK(error_of({{"bc_xmin", "periodic"}}).find("in pairs") != std::string::npos);
    CHECK(error_of({{"bc_xmin", "Periodic"}, {"bc_xmax", "periodic"}}).empty());
    // adaptive mesh: any base mesh, resume, periodic and mass-flow boundaries and sources are fine now
    CHECK(error_of({{"use_amr", "true"}, {"resume", "true"}}).empty());
    CHECK(error_of({{"use_amr", "true"}, {"nx", "100"}}).empty());
    CHECK(error_of({{"use_amr", "true"}, {"nx", "96"}, {"ny", "96"}, {"bc_xmin", "periodic"}, {"bc_xmax", "periodic"}}).empty());
    CHECK(error_of({{"use_amr", "true"}, {"bc_xmin", "massflow_inlet"}}).empty());
    CHECK(error_of({{"amr_patch_nx", "16"}}).find("removed") != std::string::npos);
    CHECK(error_of({{"amr_patch_ny", "16"}}).find("level-0 grid") != std::string::npos);
    CHECK(error_of({{"amr_buffer_layers", "1"}}).find("amr_diffusion") != std::string::npos);
    CHECK(error_of({{"amr_indicator", "density+vorticity"}}).find("amr_indicator") != std::string::npos);
    CHECK(error_of({{"amr_indicator", "pressure+density+velocity"}}).empty());
    CHECK(error_of({{"amr_derefine_threshold", "0.3"}, {"amr_refine_threshold", "0.2"}}).find("derefine") != std::string::npos);
    CHECK(error_of({{"use_amr", "true"}, {"amr_criterion", "0"}}).find("amr_criterion") != std::string::npos);
    CHECK(error_of({{"use_amr", "true"}, {"nx", "96"}, {"ny", "96"}}).empty());
    CHECK(parse_limiter("sUpErBeE") == Limiter::Superbee);
    bool threw = false;
    try {
        parse_limiter("unknown");
    } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(case_file_parsing) {
    const CaseFile cf = load_case_file(write_case("parse", R"toml(
[case]
name = "Parse test"
description = "all value types"
order = 7
requires_viscous = true

[mesh]
Lx = 2.5
nx = 40

[physics]
use_viscous = true
mu = 2.5e-3

[numerics]
riemann_solver = "HLLC (Low-Mach Thornber)"

[initial]
state = { rho = 1.0, u = "0.5*x", p = 1.0 }

[[initial.region]]
shape = "sphere"
center = ["Lx/2", 0.5]
radius = 0.25
state = { rho = 0.1 }
)toml"));
    CHECK(cf.name == "Parse test");
    CHECK(cf.description == "all value types");
    CHECK(cf.order == 7);
    CHECK(cf.requires_viscous);
    CHECK(!cf.requires_3d);
    CHECK(cf.params.str("Lx") == "2.5");
    CHECK(cf.params.str("nx") == "40");
    CHECK(cf.params.str("use_viscous") == "true");
    CHECK(cf.params.num("mu") == 2.5e-3);
    CHECK(cf.params.str("riemann_solver") == "HLLC (Low-Mach Thornber)");
    CHECK(cf.initial.state.at("u") == "0.5*x");
    CHECK(cf.initial.regions.size() == 1);
    CHECK(cf.initial.regions[0].center[0] == "Lx/2");
    CHECK(cf.initial.regions[0].state.at("rho") == "0.1");
}

TEST(case_file_errors_are_helpful) {
    const std::string base = kMinimalCase;
    auto has = [](const std::string& msg, const char* needle) {
        const bool ok = msg.find(needle) != std::string::npos;
        if (!ok) std::printf("    expected '%s' in: %s\n", needle, msg.c_str());
        return ok;
    };
    CHECK(has(case_error("e1", base + "[thermo]\ngama = 1.4\n"), "did you mean 'gamma'"));
    CHECK(has(case_error("e2", base + "[run]\nnx = 10\n"), "'nx' belongs in [mesh], not [run]"));
    CHECK(has(case_error("e3", base + "[numeric]\ncfl = 0.5\n"), "did you mean 'numerics'"));
    CHECK(has(
        case_error("e4",
                   base + "[[initial.region]]\nshape = \"sphear\"\ncenter = [0, 0]\nradius = 1\nstate = { rho = 2 }\n"),
        "did you mean 'sphere'"));
    CHECK(has(case_error("e5", base + "[[initial.region]]\nshape = \"box\"\nmin = [0, 0]\nstate = { rho = 2 }\n"),
              "a box needs 'min' and 'max'"));
    CHECK(has(case_error("e6", "[case]\nname = \"x\"\n[initial]\nstate = { rho = 1.0 }\n"), "at least rho and p"));
    CHECK(has(case_error("e7", "[case]\nname = \"x\"\n[initial]\nstate = { rho = \"1 + sin(xx)\", p = 1.0 }\n"),
              "did you mean 'x'"));
    CHECK(has(case_error("e8", "[case]\nname = \"x\"\n[initial]\nstate = { rh = 1.0, p = 1.0 }\n"),
              "did you mean 'rho'"));
    CHECK(has(case_error("e9", base + "[mesh]\nnx = = 3\n"), "case.toml:"));   // TOML syntax, with a line
    CHECK(has(case_error("e10", base + "[mesh]\ntest_case = \"Sod\"\n"), "cannot be set in a case file"));
    CHECK(has(case_error("e11", "[initial]\nstate = { rho = 1.0, p = 1.0 }\n"), "missing [case] name"));
    CHECK(case_error("ok", base).empty());
}

TEST(start_state_reads_an_inlet_speed_that_is_an_expression) {
    // u_in from other parameters, or of time: its value at t = 0
    const Mesh m = generate_cartesian_mesh(1.0, 1.0, 4, 4);
    const EOS eos = EOS::ideal(1.4);
    Params run = baseline_defaults();
    run.set("rho_in", "2.0");
    run.set("p_out", "3.5*(1 + t)");
    InitialSpec spec;
    spec.state = {{"rho", "rho_in"}, {"u", "u_in"}, {"v", "0.0"}, {"p", "p_out"}};
    for (const char* u : {"0.3*sqrt(gamma*p_out/rho_in)", "0.3*sqrt(gamma*3.5/rho_in) + sin(t)"}) {
        run.set("u_in", u);
        const State W = eos.cons_to_prim(evaluate_initial(spec, m, eos, run)[5]);
        CHECK_NEAR(W[0], 2.0, 1e-14);
        CHECK_NEAR(W[1], 0.3 * std::sqrt(1.4 * 3.5 / 2.0), 1e-14);
        CHECK_NEAR(W[3], 3.5, 1e-13);
    }
    // through the case loader, which checks every formula: the channel template starts from its inlet, at Mach 0.3
    const std::string key = "template:channel";
    const TestCase& channel = get_test_case(key);
    Params resolved = baseline_defaults();
    resolved.merge(channel.defaults);
    const State C = eos.cons_to_prim(channel.initialize(m, eos, resolved)[5]);
    CHECK_NEAR(C[1], 0.3 * std::sqrt(1.4), 1e-14);
    CHECK_NEAR(C[3], 1.0, 1e-14);
    // a source term would keep the value of t = 0 for the whole run: refused
    run.set("source_mx", "u_in");
    bool refused = false;
    try {
        const double x = 0.5, y = 0.5;
        State S{};
        evaluate_source_points(m, run, 1.0, &x, &y, 1, &S);
    } catch (const std::runtime_error&) { refused = true; }
    CHECK(refused);
}

TEST(initial_regions_and_expressions) {
    // 10 x 10 cells on [0, 1]^2: centres at 0.05, 0.15, ..., 0.95
    const Mesh m = generate_cartesian_mesh(1.0, 1.0, 10, 10);
    const EOS eos = EOS::ideal(1.4);
    Params run = baseline_defaults();
    run.set("u_in", "0.75");
    InitialSpec spec;
    spec.state = {{"rho", "1 + 0.5*x"}, {"u", "u_in"}, {"v", "0.0"}, {"p", "2.0"}};
    InitialRegion box;   // later regions override earlier ones
    box.shape = "box";
    box.min = {"0.0", "0.0"};
    box.max = {"0.5", "0.5"};
    box.state = {{"rho", "3.0"}};
    InitialRegion half;
    half.shape = "halfspace";
    half.point = {"0.0", "0.8"};
    half.normal = {"0.0", "1.0"};   // y >= 0.8
    half.state = {{"p", "5.0"}, {"v", "-1.0"}};
    InitialRegion circle;
    circle.shape = "sphere";
    circle.center = {"0.3", "0.3"};   // a grid vertex: the 4 cells around it are inside
    circle.radius = "0.08";
    circle.state = {{"rho", "9.0"}};
    InitialRegion cyl;
    cyl.shape = "cylinder";
    cyl.center = {"0.7", "0.2"};
    cyl.radius = "Lx/12";
    cyl.state = {{"rho", "7.0"}};
    spec.regions = {box, half, circle, cyl};
    const Field U = evaluate_initial(spec, m, eos, run);

    bool ok = true;
    for (int j = 0; j < 10; ++j)
        for (int i = 0; i < 10; ++i) {
            const double x = m.xc(i), y = m.yc(j);
            State W{1.0 + 0.5 * x, 0.75, 0.0, 2.0, 0.0};
            if (x <= 0.5 && y <= 0.5) W[0] = 3.0;
            if (y >= 0.8) {
                W[3] = 5.0;
                W[2] = -1.0;
            }
            if ((x - 0.3) * (x - 0.3) + (y - 0.3) * (y - 0.3) <= 0.08 * 0.08) W[0] = 9.0;
            if ((x - 0.7) * (x - 0.7) + (y - 0.2) * (y - 0.2) <= (1.0 / 12) * (1.0 / 12)) W[0] = 7.0;
            const State E = eos.prim_to_cons(W);
            for (int q = 0; q < kNVar; ++q) ok = ok && U[j * 10 + i][q] == E[q];
        }
    CHECK(ok);
    // The circle and the cylinder each cover the 4 cells around their centre
    int n9 = 0, n7 = 0;
    for (const State& s : U) {
        n9 += s[0] == 9.0;
        n7 += s[0] == 7.0;
    }
    CHECK(n9 == 4);
    CHECK(n7 == 4);

    // A profile with a region on top: untouched cells keep the profile's state bit for bit
    InitialSpec ps;
    InitialRegion bubble = circle;
    bubble.state = {{"rho", "0.5"}};
    ps.regions = {bubble};
    Field base(static_cast<size_t>(m.num_cells()));
    for (int c = 0; c < m.num_cells(); ++c) base[c] = eos.prim_to_cons({1.0 + 0.01 * c, 0.1, 0.2, 3.0, 0.0});
    const Field P = evaluate_initial(ps, m, eos, run, &base);
    int kept = 0, changed = 0;
    for (int c = 0; c < m.num_cells(); ++c) {
        if (P[c] == base[c])
            ++kept;
        else if (std::abs(eos.cons_to_prim(P[c])[0] - 0.5) < 1e-14)
            ++changed;
    }
    CHECK(kept == 96);
    CHECK(changed == 4);

    // Usual precedence: -a^2 = -(a^2) (a Gaussian must not become exp(+x^2)), a^b^c = a^(b^c)
    InitialSpec pr;
    pr.state = {{"rho", "2^3^2"}, {"u", "-2^2"}, {"v", "exp(-x^2)"}, {"p", "1.0"}};
    const Field Q = evaluate_initial(pr, m, eos, run);
    const State Wq = eos.cons_to_prim(Q[3]);   // cell (3, 0): x = 0.35
    CHECK(Wq[0] == 512.0);
    CHECK_NEAR(Wq[1], -4.0, 1e-12);
    CHECK_NEAR(Wq[2], std::exp(-0.35 * 0.35), 1e-12);
}

TEST(case_file_save_load_round_trip) {
    CaseFile cf = load_case_file(write_case("rt_src", R"toml(
[case]
name = "Round trip"
description = "quote \" and backslash \\ survive"
order = 3
requires_3d = true

[mesh]
Lx = 6.283185307179586
nz = 8

[boundaries]
bc_zmin = "wall"
p_out = 0.7142857142857143

[numerics]
cfl = 0.4

[initial]
state = { rho = 1.0, u = "sin(x)*cos(y)", w = 0.25, p = "1/(gamma*0.1*0.1)" }

[[initial.region]]
shape = "cylinder"
center = ["Lx/2", 1.0, 0.0]
radius = 0.5
axis = "x"
state = { rho = 2.0 }

[[initial.region]]
shape = "halfspace"
point = [0.0, 0.0, "Lz/2"]
normal = [0.0, 0.0, 1.0]
state = { p = 9.0 }
)toml"));
    const std::string out = (tmp_dir() / "casefiles" / "rt_saved").string();
    save_case_file(cf, out);
    const CaseFile back = load_case_file(out);
    CHECK(back.name == cf.name);
    CHECK(back.description == cf.description);
    CHECK(back.order == 3 && back.requires_3d && !back.requires_viscous);
    CHECK(back.params.values().size() == cf.params.values().size());
    for (const auto& [k, v] : cf.params.values()) {
        const std::string w = back.params.str(k);
        char* e1 = nullptr;
        char* e2 = nullptr;
        const double a = std::strtod(v.c_str(), &e1), b = std::strtod(w.c_str(), &e2);
        CHECK(w == v || (*e1 == '\0' && *e2 == '\0' && a == b));
    }
    CHECK(back.initial.state == cf.initial.state);
    CHECK(back.initial.regions.size() == 2);
    CHECK(back.initial.regions[0].axis == "x");
    CHECK(back.initial.regions[1].point == cf.initial.regions[1].point);
    // Same initial field, bit for bit
    const Mesh m = generate_cartesian_mesh_3d(6.283185307179586, 2.0, 1.0, 12, 6, 8);
    Params run = baseline_defaults();
    run.merge(cf.params);
    const Field a = evaluate_initial(cf.initial, m, EOS::ideal(1.4), run);
    const Field b = evaluate_initial(back.initial, m, EOS::ideal(1.4), run);
    CHECK(a == b);
}

TEST(builtin_cases_and_save_case) {
    // The shipped case files: names, order and flags
    const std::vector<std::string> names = {
        "Sod Shock Tube",      "Poiseuille Flow",   "Lid Driven Cavity",     "IBM Flow over Cylinder",
        "IBM Airfoil",         "IBM Airfoil AMR",   "Shu-Osher Test",        "IBM Supersonic Flow over Cylinder",
        "Taylor-Green Vortex", "Isentropic Vortex", "Taylor-Green Vortex 3D"};
    std::vector<std::string> got;
    for (const TestCase& tc : test_registry()) got.push_back(tc.key);
    CHECK(std::search(got.begin(), got.end(), names.begin(), names.end()) == got.begin());
    CHECK(get_test_case("Taylor-Green Vortex 3D").three_d);
    CHECK(get_test_case("Lid Driven Cavity").requires_viscosity);
    CHECK(!get_test_case("Sod Shock Tube").requires_viscosity);
    CHECK(&get_test_case("sod_shock_tube") == &get_test_case("Sod Shock Tube"));   // folder name
    bool threw = false;
    try {
        get_test_case("Sod Shok Tube");
    } catch (const std::invalid_argument& e) {
        threw = std::string(e.what()).find("did you mean 'Sod Shock Tube'") != std::string::npos;
    }
    CHECK(threw);
    CHECK(case_folder_name("IBM Flow over Cylinder") == "ibm_flow_over_cylinder");
    CHECK(case_folder_name("Re = 1600 (3-D)") == "re_1600_3_d");

    // save_case keeps the source's parameters and anything changed; it never overwrites
    Params run = baseline_defaults();
    run.merge(get_test_case("Lid Driven Cavity").defaults);
    run.set("nx", "48");
    run.set("output_root", "somewhere");
    const std::string dir = (tmp_dir() / "casefiles" / "saved_cavity").string();
    fs::remove_all(dir);
    const std::string file = save_case(get_test_case("Lid Driven Cavity"), run, dir, "Saved cavity");
    const TestCase& saved = get_test_case(dir);
    CHECK(saved.key == "Saved cavity");
    CHECK(saved.defaults.str("nx") == "48");
    CHECK(saved.defaults.str("bc_ymax") == "moving_wall");
    CHECK(!saved.defaults.has("output_root"));
    CHECK(saved.requires_viscosity);
    bool refused = false;
    try {
        save_case(get_test_case("Lid Driven Cavity"), run, dir, "Saved cavity 2");
    } catch (const std::runtime_error&) { refused = true; }
    CHECK(refused);
    CHECK(fs::exists(file));
}


// ---------------------------------------------------------------------------
// Post-processing tables and time-dependent boundary values
// ---------------------------------------------------------------------------

namespace {
const std::string kPostTables = R"toml(
[[probe]]
name = "p1"
x = 0.25
y = 0.5
interval = 3

[[sample]]
name = "line"
from = [0.0, 0.5]
to = [1.0, 0.5]
points = 5

[[force]]
name = "body"
reference_length = 0.2
reference_density = 1.5
reference_velocity = 2.0
interval = 4

[[average]]
name = "mean"
variables = ["rho", "u", "u", "p"]
interval = 2
)toml";
}   // namespace

TEST(post_processing_tables_parse_and_round_trip) {
    const CaseFile cf = load_case_file(write_case("post_ok", std::string(kMinimalCase) + kPostTables));
    CHECK(cf.probes.size() == 1 && cf.samples.size() == 1 && cf.forces.size() == 1 && cf.averages.size() == 1);
    CHECK(cf.probes[0].name == "p1" && cf.probes[0].x == 0.25 && cf.probes[0].interval == 3 && !cf.probes[0].has_z);
    CHECK(cf.samples[0].points == 5 && cf.samples[0].interval == 1 && cf.samples[0].to[0] == 1.0);
    CHECK(cf.forces[0].reference_density == 1.5 && cf.forces[0].interval == 4);
    CHECK(cf.averages[0].variables == std::vector<std::string>({"rho", "u", "p"}));   // a repeated variable is kept once
    // the generated names of unnamed entries
    const CaseFile anon =
        load_case_file(write_case("post_anon", std::string(kMinimalCase) + "\n[[probe]]\nx = 0.1\ny = 0.2\n"));
    CHECK(anon.probes[0].name == "probe_1" && anon.probes[0].interval == 1);

    const std::string saved = (tmp_dir() / "casefiles" / "post_saved").string();
    save_case_file(cf, saved);
    const CaseFile back = load_case_file(saved);
    CHECK(back.probes.size() == 1 && back.probes[0].name == "p1" && back.probes[0].y == 0.5 && back.probes[0].interval == 3);
    CHECK(back.samples.size() == 1 && back.samples[0].from == cf.samples[0].from && back.samples[0].to == cf.samples[0].to &&
          back.samples[0].points == 5);
    CHECK(back.forces.size() == 1 && back.forces[0].reference_velocity == 2.0 && back.forces[0].interval == 4);
    CHECK(back.averages.size() == 1 && back.averages[0].variables == cf.averages[0].variables &&
          back.averages[0].interval == 2);
}

TEST(post_processing_tables_reject_bad_input) {
    const auto rejected = [&](const char* name, const std::string& table, const char* what) {
        const std::string e = case_error(name, std::string(kMinimalCase) + table);
        if (e.find(what) == std::string::npos) std::printf("    %s: got '%s', wanted '%s'\n", name, e.c_str(), what);
        return e.find(what) != std::string::npos;
    };
    CHECK(rejected("bad_interval0", "\n[[probe]]\nx = 0.1\ny = 0.2\ninterval = 0\n", "positive integer"));
    CHECK(rejected("bad_interval_f", "\n[[probe]]\nx = 0.1\ny = 0.2\ninterval = 2.5\n", "positive integer"));
    CHECK(rejected("bad_probe_y", "\n[[probe]]\nx = 0.1\n", "needs both x and y"));
    CHECK(rejected("bad_probe_key", "\n[[probe]]\nx = 0.1\ny = 0.2\nintervall = 2\n", "unknown key"));
    CHECK(rejected("bad_points", "\n[[sample]]\nfrom = [0.0, 0.0]\nto = [1.0, 0.0]\npoints = 1\n", "points"));
    CHECK(rejected("bad_sample_dim", "\n[[sample]]\nfrom = [0.0, 0.0]\nto = [1.0, 0.0, 0.0]\n",
                   "same number of coordinates"));
    CHECK(rejected("bad_sample_dim1", "\n[[sample]]\nfrom = [0.0]\nto = [1.0]\n", "2 or 3 entries"));
    CHECK(rejected("bad_variable", "\n[[average]]\nvariables = [\"rh0\"]\n", "unknown average variable"));
    CHECK(rejected("bad_variables_empty", "\n[[average]]\nvariables = []\n", "non-empty array"));
    CHECK(rejected("bad_name", "\n[[probe]]\nname = \"a b\"\nx = 0.1\ny = 0.2\n", "may contain only"));
    CHECK(rejected("bad_name_path", "\n[[probe]]\nname = \"../x\"\nx = 0.1\ny = 0.2\n", "filename-safe"));
    CHECK(rejected("bad_duplicate",
                   "\n[[probe]]\nname = \"a\"\nx = 0.1\ny = 0.2\n[[probe]]\nname = \"a\"\nx = 0.3\ny = 0.2\n",
                   "duplicate probe name"));
    CHECK(rejected("bad_force_ref",
                   "\n[[force]]\nreference_length = 1.0\nreference_density = 0.0\nreference_velocity = 1.0\n",
                   "must be positive"));
    CHECK(rejected("bad_force_missing", "\n[[force]]\nreference_length = 1.0\n", "needs reference_length"));
}

TEST(post_processing_domain_checks_at_setup) {
    const auto refused = [&](const char* name, const std::string& tables, const char* what) {
        const std::string dir = write_case(name, std::string(R"toml(
[case]
name = "Post domain"
[mesh]
nx = 8
ny = 4
Ly = 0.5
[initial]
state = { rho = 1.0, p = 1.0 }
)toml") + tables);
        try {
            Simulation sim;
            Params p = baseline_defaults();
            p.merge(load_case_file(dir).params);
            p.set("test_case", dir);
            p.set("output_root", tmp_dir().string());
            sim.setup(SimParams::from(p), false);
        } catch (const std::exception& e) { return std::string(e.what()).find(what) != std::string::npos; }
        return false;
    };
    CHECK(refused("dom_probe_x", "\n[[probe]]\nx = 5.0\ny = 0.1\n", "inside the simulation domain"));
    CHECK(refused("dom_probe_z", "\n[[probe]]\nx = 0.5\ny = 0.1\nz = 3.0\n", "inside the simulation domain"));
    CHECK(refused("dom_sample", "\n[[sample]]\nfrom = [0.0, 0.1]\nto = [1.0, 0.9]\npoints = 3\n", "inside the simulation domain"));
    CHECK(refused("dom_sample_dim", "\n[[sample]]\nfrom = [0.0, 0.1, 0.0]\nto = [1.0, 0.2, 0.0]\npoints = 3\n", "coordinates"));
    CHECK(refused("dom_force", "\n[[force]]\nreference_length = 1.0\nreference_density = 1.0\nreference_velocity = 1.0\n",
                  "use_ibm"));
}

TEST(time_dependent_boundary_values) {
    const auto lid = [&](std::initializer_list<std::pair<const char*, const char*>> kv) {
        Params p = baseline_defaults();
        p.merge(get_test_case("Lid Driven Cavity").defaults);
        p.set("test_case", "Lid Driven Cavity");
        p.set("output_root", tmp_dir().string());
        p.set("nx", "8");
        p.set("ny", "8");
        for (const auto& e : kv) p.set(e.first, e.second);
        return SimParams::from(p);
    };
    const auto write_table = [&](const char* name, const std::string& text) {
        const fs::path f = tmp_dir() / "casefiles" / name;
        fs::create_directories(f.parent_path());
        std::ofstream(f, std::ios::binary) << text;
        return f.string();
    };
    // expression of t: evaluated at the stage time
    {
        Simulation sim;
        sim.setup(lid({{"u_in", "1 + 2*t"}}), false);
        CHECK(sim.boundaries.params().u_in == 1.0);
        sim.update_boundary_values(0.5, sim.boundaries);
        CHECK_NEAR(sim.boundaries.params().u_in, 2.0, 1e-14);
    }
    // table: BOM, header and comments accepted, linear inside, the end values held outside
    {
        const std::string table = write_table("bc_table.csv", "\xEF\xBB\xBFt,value\n0.0,1.0\n# a comment\n1.0,3.0\n2.0,3.0\n");
        Simulation sim;
        sim.setup(lid({{"u_in_table", table.c_str()}}), false);
        CHECK(sim.boundaries.params().u_in == 1.0);
        sim.update_boundary_values(0.25, sim.boundaries);
        CHECK_NEAR(sim.boundaries.params().u_in, 1.5, 1e-14);
        sim.update_boundary_values(9.0, sim.boundaries);
        CHECK(sim.boundaries.params().u_in == 3.0);
        sim.update_boundary_values(-1.0, sim.boundaries);
        CHECK(sim.boundaries.params().u_in == 1.0);
    }
    // an expression and a table for the same value; bad tables; a missing file
    const auto refused = [&](std::initializer_list<std::pair<const char*, const char*>> kv, const char* what) {
        try {
            Simulation sim;
            sim.setup(lid(kv), false);
        } catch (const std::exception& e) { return std::string(e.what()).find(what) != std::string::npos; }
        return false;
    };
    const std::string good = write_table("bc_good.csv", "0,1\n1,2\n");
    const std::string down = write_table("bc_down.csv", "0,1\n1,2\n1,3\n");
    const std::string one = write_table("bc_one.csv", "0,1\n");
    const std::string three = write_table("bc_three.csv", "0,1,2\n1,2,3\n");
    CHECK(refused({{"u_in", "1+t"}, {"u_in_table", good.c_str()}}, "cannot both be set"));
    CHECK(refused({{"u_in_table", down.c_str()}}, "strictly increasing"));
    CHECK(refused({{"u_in_table", one.c_str()}}, "at least two"));
    CHECK(refused({{"u_in_table", three.c_str()}}, "more than two columns"));
    CHECK(refused({{"u_in_table", "no_such_file.csv"}}, "not found"));
    // a density that is positive at t = 0 is accepted, and refused once it has crossed zero
    {
        Simulation sim;
        sim.setup(lid({{"rho_in", "1 - t"}}), false);
        bool threw = false;
        try {
            sim.update_boundary_values(2.0, sim.boundaries);
        } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    }
}

TEST(save_case_copies_boundary_tables) {
    // a relative table (here found from the current folder) is copied next to the saved case file; a missing one is refused
    const fs::path work = tmp_dir() / "save_tables";
    fs::remove_all(work);
    fs::create_directories(work);
    std::ofstream(work / "lid.csv") << "t,value\n0,1\n1,2\n";
    const fs::path previous = fs::current_path();
    fs::current_path(work);
    Params run = baseline_defaults();
    run.merge(get_test_case("Lid Driven Cavity").defaults);
    run.set("u_in_table", "lid.csv");
    const std::string saved = save_case(get_test_case("Lid Driven Cavity"), run, (work / "saved").string(), "Saved With Table");
    CHECK(fs::exists(work / "saved" / "lid.csv"));
    const CaseFile back = load_case_file((work / "saved").string());
    CHECK(back.params.str("u_in_table") == "lid.csv");
    run.set("u_in_table", "absent.csv");
    bool refused = false;
    try {
        save_case(get_test_case("Lid Driven Cavity"), run, (work / "saved2").string(), "Saved With Table 2");
    } catch (const std::runtime_error& e) { refused = std::string(e.what()).find("not found") != std::string::npos; }
    CHECK(refused);
    CHECK(!fs::exists(work / "saved2" / "case.toml"));
    fs::current_path(previous);
    (void)saved;
}

TEST(save_case_copies_the_file_of_the_body) {
    const fs::path work = tmp_dir() / "save_body";
    fs::remove_all(work);
    fs::create_directories(work);
    const std::string plate = "Example Tumbling Body";
    const TestCase& source = get_test_case(plate);
    Params run = baseline_defaults();
    run.merge(source.defaults);
    save_case(source, run, (work / "copy").string(), "Copied plate");
    CHECK(fs::exists(work / "copy" / "plate.stl"));
    CHECK(load_case_file((work / "copy").string()).params.str("ibm_file") == "plate.stl");
}

// A run that does not end in a solution says so, and writes no final state that a later study could take for a good one.
TEST(run_that_ends_without_a_solution_is_an_error) {
    const auto run = [](const std::string& tag, std::initializer_list<std::pair<const char*, const char*>> sets) {
        Params p = baseline_defaults();
        p.merge(get_test_case("Sod Shock Tube").defaults);
        p.set("test_case", "Sod Shock Tube");
        p.set("output_root", (tmp_dir() / "state_check" / tag).string());
        p.set("use_mpi", "false");
        p.set("nx", "64");
        p.set("ny", "4");
        p.set("dump_state", (tmp_dir() / "state_check" / (tag + ".npz")).string());
        for (const auto& kv : sets) p.set(kv.first, kv.second);
        Simulation sim;
        sim.setup(SimParams::from(p), false);
        sim.initialize_field();
        try {
            sim.solve();
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    // one step far past the stability limit: finite, with negative density and pressure, at t_end
    CHECK(run("uniform", {{"cfl", "50"}}));
    CHECK(!fs::exists(tmp_dir() / "state_check" / "uniform.npz"));
    // the checkpoint is written (a long run keeps its restart); resumed at t_end, with no step to take, it says the same
    CHECK(run("uniform", {{"cfl", "50"}, {"resume", "true"}}));
    CHECK(!fs::exists(tmp_dir() / "state_check" / "uniform.npz"));
    CHECK(run("amr", {{"cfl", "50"}, {"use_amr", "true"}, {"amr_max_level", "1"}}));
    CHECK(!fs::exists(tmp_dir() / "state_check" / "amr.npz"));
    // the same state where max_steps stops the run before t_end: a warning (the run may be in a transient it recovers from)
    CHECK(!run("limited", {{"cfl", "50"}, {"t_end", "100"}, {"max_steps", "1"}}));
    CHECK(!run("good", {}));
}

// The record of a run is a case that runs again to the same bits.
TEST(run_record_reproduces_the_run) {
    const fs::path root = tmp_dir() / "run_record";
    fs::remove_all(root);
    const auto run = [&](const std::string& test_case, const std::string& tag, Params p) {   // (a name or a path)
        p.set("test_case", test_case);
        p.set("output_root", (root / tag).string());
        p.set("dump_state", (root / (tag + ".npz")).string());
        p.set("use_mpi", "false");
        Simulation sim;
        sim.setup(SimParams::from(p), false);
        sim.initialize_field();
        sim.solve();
        return sim.U;
    };
    Params p = baseline_defaults();
    p.merge(get_test_case("Sod Shock Tube").defaults);
    p.set("nx", "64");
    p.set("ny", "4");
    p.set("cfl", "0.4");
    const Field first = run("Sod Shock Tube", "first", p);
    fs::path record;
    for (const auto& e : fs::recursive_directory_iterator(root / "first"))
        if (e.path().filename() == "case.toml") record = e.path();
    CHECK(!record.empty() && record.parent_path().filename() == "run_record");
    if (record.empty()) return;
    Params q = baseline_defaults();
    q.merge(get_test_case(record.string()).defaults);
    const Field second = run(record.string(), "second", q);
    CHECK(first.size() == second.size() && std::memcmp(first.data(), second.data(), first.size() * sizeof(State)) == 0);
}

// A saved case keeps what is not a parameter of the table: the [[patch]] boundaries of a file mesh.
TEST(saved_file_mesh_case_keeps_its_patches) {
    const std::string key = "Unstructured wedge Mach 2";   // (a name, not a temporary: GCC takes the reference for dangling)
    const TestCase& src = get_test_case(key);
    Params p = baseline_defaults();
    p.merge(src.defaults);
    p.set("test_case", src.key);
    const fs::path dir = tmp_dir() / "casefiles" / "saved_patches";
    fs::remove_all(dir);
    const std::string file = save_case(src, p, dir.string(), "Saved patches");
    const Params saved = load_case_file(file).params;
    int patches = 0;
    for (const auto& kv : src.defaults.values())
        if (kv.first.rfind("patch.", 0) == 0) {
            ++patches;
            CHECK(saved.has(kv.first) && saved.str(kv.first) == kv.second);
        }
    CHECK(patches > 0);
}

// The files are looked for above the executable (a release is unpacked anywhere), and in the build's own repository if nothing is there.
TEST(project_root_is_the_folder_above_the_executable) {
    const fs::path base = tmp_dir() / "a release";
    fs::remove_all(base);
    fs::create_directories(base / "cases");
    fs::create_directories(base / "cpp");
    fs::create_directories(base / "bin");
    const std::string exe = (base / "bin" / "fenice").string();
    CHECK(find_project_root(exe) != base.generic_string());   // cases/ alone is not enough
    std::ofstream(base / "cpp" / "logo.txt") << "logo";
    CHECK(find_project_root(exe) == base.generic_string());
    CHECK(fs::is_directory(fs::path(project_root()) / "cases"));
}

// A case in a folder whose name is not plain ASCII is read and saved (on Windows this needs the UTF-8 manifest of the program).
TEST(case_in_a_folder_with_an_accent_loads) {
    const std::string dir = write_case("cartella pr\xC3\xB3va", kMinimalCase);
    CHECK(load_case_file(dir).name == "Minimal");
}
