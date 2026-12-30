// fenice - command-line driver for the C++ FV solver.
//
// Parameters resolve in this order (later wins):
//   baseline defaults -> test-case DEFAULTS -> --config file -> --set overrides
//
// Examples
//   fenice --case "Sod Shock Tube"
//   fenice --case "Shu-Osher Test" --set nx=2000 --set reconstruction=muscl
//   fenice --config run.cfg               (as written by the GUI launcher)
//   mpiexec -n 8 fenice --case "IBM Supersonic Flow over Cylinder"
#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <io.h>
#include <windows.h>
#define FV_ISATTY_STDOUT() _isatty(_fileno(stdout))
#define FV_NULL_DEVICE "NUL"
#else
#include <unistd.h>
#define FV_ISATTY_STDOUT() isatty(fileno(stdout))
#define FV_NULL_DEVICE "/dev/null"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef FV_USE_MPI
#include <mpi.h>
#endif

#include "fv/CaseCheck.hpp"
#include "fv/IO.hpp"
#include "fv/Simulation.hpp"
#include "fv/Switches.hpp"
#include "fv/ThreadPlacement.hpp"
#include "fv/Unstructured.hpp"

namespace {

void on_sigint(int) {
    if (fv::g_stop_requested.exchange(true)) std::_Exit(130);   // second Ctrl+C: hard stop
    std::signal(SIGINT, on_sigint);
}

void usage() {
    std::printf("Usage: fenice [options]\n"
                "  --case NAME|PATH   test case: a name from --list-cases, or a case folder / case.toml\n"
                "  --config FILE      'key = value' parameter file\n"
                "  --set KEY=VALUE    override one parameter (repeatable)\n"
                "  --threads N        OpenMP threads (default, or 0: all cores; 1 per rank under MPI, at most cores / ranks)\n"
                "  --version          print the commit and the build of the solver and exit\n"
                "  --list-cases       list the built-in test cases\n"
                "  --list-gui-cases   list the cases the GUI offers (the others are run from the command line)\n"
                "  --print-switches   list the FENICE_* environment switches and exit (--all: also the developer ones)\n"
                "  --print-config     print the resolved parameters and exit\n"
                "  --print-parameters list every parameter (key, case-file section, baseline default; tab separated) and exit\n"
                "  --print-case-defaults  print only the test case's own defaults and exit\n"
                "  --list-templates   list the starter templates (use one as --from template:NAME with --new-case)\n"
                "  --explain          with --print-config: show which layer (baseline, case, config, --set) sets each key\n"
                "  --check-case       list keys that have no effect or restate the baseline, then exit (1 if there is a warning or an error)\n"
                "  --no-logo         do not print the banner\n"
                "  --new-case NAME    create cases/<name>/case.toml from --from CASE (default: --case), then exit\n"
                "  --from CASE        source case for --new-case\n"
                "  --save-case TARGET save the resolved run (case + --config + --set) as a new case and exit;\n"
                "                     TARGET is a case name (written under cases/) or a folder path\n"
                "  --case-name NAME   [case] name for --save-case (default: from TARGET)\n"
                "Keys: nx, ny, t_end, reconstruction, bc_xmin, ... (see the Parameters page of the docs),\n"
                "plus output_root, dump_state and max_steps.\n");
}

bool launched_by_mpiexec() {
    for (const char* v : {"PMI_SIZE", "PMI_RANK", "OMPI_COMM_WORLD_SIZE", "MPI_LOCALNRANKS"})
        if (std::getenv(v)) return true;
    return false;
}

[[maybe_unused]] std::string self_path(const char* argv0) {
#ifdef _WIN32
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return std::string(buf, n);
#endif
    return argv0;
}

// Colour depth for the banner: 0 (plain), 256 or 24 (24-bit).  Colour only on a terminal
// (or with FORCE_COLOR, which the MPI relaunch sets for its piped ranks); NO_COLOR and
// TERM=dumb turn it off (https://no-color.org).
int terminal_colors() {
    if (std::getenv("NO_COLOR")) return 0;
    const char* term = std::getenv("TERM");
    if (term && std::string(term) == "dumb") return 0;
    const bool tty = FV_ISATTY_STDOUT() != 0;
    if (!tty && !std::getenv("FORCE_COLOR")) return 0;
#ifdef _WIN32
    if (tty) {   // the console interprets escape sequences only with VT processing on
        const HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode = 0;
        if (!GetConsoleMode(h, &mode) || !SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) return 0;
    }
    return 24;   // Windows Terminal and conhost (Windows 10+) both render 24-bit colour
#else
    const char* ct = std::getenv("COLORTERM");
    if (ct && (std::string(ct) == "truecolor" || std::string(ct) == "24bit")) return 24;
    return 256;   // e.g. macOS Terminal.app
#endif
}

std::string quote(const std::string& s) { return "\"" + s + "\""; }

// Re-launch this executable under mpiexec with n ranks.  Returns
// the exit code, or -1 if no MPI launcher is available.
[[maybe_unused]] int relaunch_under_mpiexec(int n, const std::string& exe, const std::vector<std::string>& args) {
    std::string mpiexec;
    if (const char* bin = std::getenv("MSMPI_BIN"))
        mpiexec = std::string(bin) + "mpiexec.exe";
    else
        mpiexec = "mpiexec";
    std::string cmd = quote(mpiexec) + " -n " + std::to_string(n) + " " + quote(exe);
    for (const auto& a : args) cmd += " " + quote(a);
    cmd += " --mpi-child";
    std::printf("[MPI] Launching %d workers: %s\n", n, cmd.c_str());
    std::fflush(stdout);
#ifdef _WIN32
    cmd = "\"" + cmd + "\"";   // cmd.exe strips one level of outer quotes
#endif
    const int rc = std::system(cmd.c_str());
    if (rc != 0) std::printf("[MPI] Workers exited with code %d.\n", rc);
    return rc;
}

}   // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::vector<std::string> raw(argv + 1, argv + argc);
    std::string case_name, config_file, save_target, save_name, from_case;
    std::vector<std::string> sets;
    bool list_gui_cases = false, list_cases = false, print_switches = false, print_all = false, print_parameters = false, print_config = false, print_case_defaults = false, explain = false, check_case = false, list_templates = false, logo = true, mpi_child = false;
    int threads = 0;

    for (size_t k = 0; k < raw.size(); ++k) {
        const std::string& a = raw[k];
        auto next = [&]() -> std::string {
            if (k + 1 >= raw.size()) {
                std::fprintf(stderr, "Missing value after %s\n", a.c_str());
                std::exit(2);
            }
            return raw[++k];
        };
        if (a == "--version") {
            std::printf("%s\n", fv::solver_version().c_str());
            return 0;
        }
        if (a == "--case")
            case_name = next();
        else if (a == "--config")
            config_file = next();
        else if (a == "--set")
            sets.push_back(next());
        else if (a == "--threads") {
            const std::string v = next();
            if (v.empty() || v.size() > 6 || v.find_first_not_of("0123456789") != std::string::npos) {
                std::fprintf(stderr, "--threads needs a number of threads (0: the default), got '%s'\n", v.c_str());
                return 2;
            }
            threads = std::atoi(v.c_str());
        }
        else if (a == "--list-cases")
            list_cases = true;
        else if (a == "--list-gui-cases")
            list_cases = list_gui_cases = true;
        else if (a == "--print-switches")
            print_switches = true;
        else if (a == "--all")
            print_all = true;
        else if (a == "--print-config")
            print_config = true;
        else if (a == "--print-parameters")
            print_parameters = true;
        else if (a == "--print-case-defaults")
            print_case_defaults = true;
        else if (a == "--list-templates")
            list_templates = true;
        else if (a == "--explain")
            explain = true;
        else if (a == "--check-case")
            check_case = true;
        else if (a == "--no-logo")
            logo = false;
        else if (a == "--mpi-child")
            mpi_child = true;
        else if (a == "--save-case")
            save_target = next();
        else if (a == "--new-case")
            save_target = save_name = next();
        else if (a == "--from")
            from_case = next();
        else if (a == "--case-name")
            save_name = next();
        else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument '%s'\n", a.c_str());
            usage();
            return 2;
        }
    }
    std::vector<std::string> forward;   // arguments to pass to MPI children
    for (const auto& a : raw)
        if (a != "--mpi-child") forward.push_back(a);

    if (print_switches) {
        fv::print_env_switches(stdout, print_all);
        return 0;
    }
    if (print_parameters) {
        for (const auto& s : fv::parameter_table())
            std::printf("%s\t%s\t%s\n", s.key, s.section, s.default_value ? s.default_value : "");
        return 0;
    }
    if (list_templates) {
        for (const std::string& n : fv::template_names()) {
            const std::string key = "template:" + n;   // a named string: the case returned by reference must not point into a temporary
            const fv::TestCase& t = fv::get_test_case(key);
            std::printf("%s\t%s\n", n.c_str(), t.description.c_str());
        }
        return 0;
    }
    if (list_cases) {
        for (const auto& tc : fv::test_registry())
            if (!list_gui_cases || tc.gui) std::printf("%s\n", tc.key.c_str());
        return 0;
    }

    if (!from_case.empty()) {
        if (save_target.empty()) {
            std::fprintf(stderr, "--from needs --new-case NAME\n");
            return 2;
        }
        case_name = from_case;
    }

    fv::SimParams sp;
    fv::Params merged;
    fv::ParamLayers layers;
    try {
        fv::Params cfg, ov;
        if (!config_file.empty()) cfg.load_file(config_file);
        for (const auto& s : sets) ov.set_assignment(s);
        fv::check_parameter_keys(cfg, config_file);
        fv::check_parameter_keys(ov, "--set");
        merged = fv::baseline_defaults();
        if (case_name.empty()) case_name = ov.str("test_case", cfg.str("test_case", merged.str("test_case")));
        layers.baseline = merged;
        layers.case_file = fv::get_test_case(case_name).defaults;
        layers.requires_3d = fv::get_test_case(case_name).three_d;
        layers.requires_viscous = fv::get_test_case(case_name).requires_viscosity;
        layers.config = cfg;
        layers.overrides = ov;
        merged.merge(layers.case_file);
        merged.merge(cfg);
        merged.merge(ov);
        merged.set("test_case", case_name);
        sp = fv::SimParams::from(merged);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] %s\n", e.what());
        return 2;
    }
    if (!save_target.empty()) {
        try {
            const fv::TestCase& src = fv::get_test_case(case_name);
            const std::string file = fv::save_case(src, merged, save_target, save_name);
            std::printf("[CASE] Wrote %s (from '%s')\n", file.c_str(), src.key.c_str());
            const std::string name = fv::load_case_file(file).name;
            std::printf("[CASE] Edit it, check it with: fenice --case \"%s\" --check-case\n", name.c_str());
            std::printf("[CASE] then run: fenice --case \"%s\"\n", name.c_str());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ERROR] %s\n", e.what());
            return 2;
        }
        return 0;
    }
    if (print_case_defaults) {
        for (const auto& kv : fv::get_test_case(case_name).defaults.values())
            std::printf("%s = %s\n", kv.first.c_str(), kv.second.c_str());
        return 0;
    }
    if (check_case) {
        int warnings = 0, notes = 0;
        if (sp.source.str("mesh_file").empty()) {
            try {   // the start state on a coarse mesh of the domain, in the middle of the left side
                const fv::Mesh coarse = layers.requires_3d ? fv::generate_cartesian_mesh_3d(sp.Lx, sp.Ly, sp.Lz, 8, 8, 8)
                                                           : fv::generate_cartesian_mesh(sp.Lx, sp.Ly, 8, 8);
                const fv::EOS eos = sp.p_inf > 0.0 ? fv::EOS::stiffened(sp.gamma, sp.p_inf) : fv::EOS::ideal(sp.gamma);
                const fv::State start = eos.cons_to_prim(fv::get_test_case(case_name).initialize(coarse, eos, merged)[layers.requires_3d ? (4 * 8 + 4) * 8 : 4 * 8]);
                layers.start_rho = start[0];
                layers.start_p = start[3];
            } catch (const std::exception&) {}   // the run itself reports a start state that cannot be read
        }
        for (const fv::CaseFinding& f : fv::check_case(layers)) {
            (f.level == fv::CaseFinding::Note ? notes : warnings) += 1;
            const char* const label[] = {"note", "unused", "warning", "error"};
            std::printf("%s: %s\n", label[f.level], f.message.c_str());
        }
        // A file mesh is read and set up here: its refusals (the mesh, the patches, what the engine excludes) are those of the run.
        if (!sp.source.str("mesh_file").empty()) {
            try {
                const fv::TestCase& test = fv::get_test_case(case_name);
                fv::require_file_mesh_case(test);
                fv::Unstructured probe(sp, test.source);
            } catch (const std::exception& e) {
                std::printf("error: %s\n", e.what());
                warnings += 1;
            }
        }
        std::printf("[CHECK] %s: %d warning(s) or error(s), %d note(s)\n", case_name.c_str(), warnings, notes);
        return warnings > 0 ? 1 : 0;
    }
    if (print_config) {
        merged.set("shock_blend", sp.source.str("shock_blend"));
        for (const auto& kv : merged.values()) {
            if (explain) std::printf("%s = %s   # %s\n", kv.first.c_str(), kv.second.c_str(), fv::param_origin(layers, kv.first).c_str());
            else std::printf("%s = %s\n", kv.first.c_str(), kv.second.c_str());
        }
        return 0;
    }

    const bool under_mpi = mpi_child || launched_by_mpiexec();
    if (sp.use_amr && sp.use_mpi && !under_mpi)
        std::printf(
            "[AMR] Under MPI the leaves of each level and the remesh are distributed over the ranks: the result is identical\n"
            "      to serial, but on one node OpenMP threads (use_mpi = false) are usually faster.\n");
#ifdef FV_USE_MPI
    if (sp.use_mpi && sp.n_cpus > 1 && !under_mpi) {
        // The ranks write to mpiexec's pipe: pass the colour decision down to them
        if (logo && terminal_colors() && !std::getenv("FORCE_COLOR")) {
#ifdef _WIN32
            _putenv_s("FORCE_COLOR", "1");
#else
            setenv("FORCE_COLOR", "1", 0);
#endif
        }
        return relaunch_under_mpiexec(sp.n_cpus, self_path(argv[0]), forward);
    }
#else
    if (sp.use_mpi && sp.n_cpus > 1 && !under_mpi)
        std::printf("[MPI] This build has no MPI support - running on one process with OpenMP threads instead.\n");
#endif

    int rank = 0, size = 1;
#ifdef FV_USE_MPI
#ifdef _WIN32
    // Initializing MPI opens a listening socket even for a standalone run.
    const bool start_mpi = under_mpi;
#else
    // Other launchers may supply no environment marker we recognise.
    constexpr bool start_mpi = true;
#endif
    if (start_mpi) {
        MPI_Init(&argc, &argv);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
    }
    // only rank 0 writes to the console (errors still go to stderr)
    if (rank > 0 && !std::freopen(FV_NULL_DEVICE, "w", stdout))
        std::fprintf(stderr, "[MPI] rank %d: the console output could not be silenced\n", rank);
#endif
#ifdef _OPENMP
    if (size > 1) {
        // ranks x threads must not exceed the logical cores (16 ranks x 16 threads ran five times slower than 16 threads): a request
        // above the share of a rank is cut to it. Default: one thread per rank, or OMP_NUM_THREADS.
        const int procs = omp_get_num_procs(), share = std::max(1, procs / size);
        const char* env = std::getenv("OMP_NUM_THREADS");
        const int asked = threads > 0 ? threads : (env && std::atoi(env) > 0 ? std::atoi(env) : 1);
        const int use = std::min(asked, share);
        omp_set_num_threads(use);
        if (rank == 0 && use < asked)
            std::printf("[PARALLEL] %d ranks x %d threads would exceed the %d logical cores: using %d thread(s) per rank\n", size,
                        asked, procs, use);
        if (rank == 0 && size > procs)
            std::printf("[PARALLEL] %d ranks on %d logical cores: the ranks outnumber the cores (slower than fewer ranks)\n", size,
                        procs);
    } else if (threads > 0) {
        omp_set_num_threads(threads);
    }
#endif
    std::signal(SIGINT, on_sigint);
    if (logo && rank == 0) fv::print_logo(terminal_colors());
#ifdef _OPENMP
    if (size == 1) {   // under MPI the ranks of a node would overlap: left to mpiexec
        const fv::Placement placement = fv::place_threads(omp_get_max_threads());
        if (!placement.note.empty()) std::printf("%s\n", placement.note.c_str());
    }
#endif

    int rc = 0;
    try {
        fv::Simulation sim;
        sim.setup(sp, rank == 0);   // (several ranks: the cells are distributed over them inside)
        sim.initialize_field();
        sim.solve();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] %s\n", e.what());
        rc = 1;
#ifdef FV_USE_MPI
        if (size > 1) MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    }
    std::fflush(stdout);   // (after a run on a graphics card what is still in the buffer at the end of the process is sometimes lost)
#ifdef FV_USE_MPI
    if (start_mpi) MPI_Finalize();
#endif
    return rc;
}
