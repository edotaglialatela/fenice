#include "fv/Switches.hpp"
#include "fv/TestCases.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>

namespace fs = std::filesystem;

namespace fv {

namespace {

// --- Built-in profiles: analytic fields kept in C++ (bit-identical to the validated runs) ---

Field taylor_green_profile(const Mesh& m, const EOS& eos, const Params& run) {
    const double mu = run.num("mu", 0.0);
    Field U(static_cast<size_t>(m.window_cells()));
    for (int j = m.win_j0; j < m.window_j1(); ++j)
        for (int i = m.win_i0; i < m.window_i1(); ++i)
            U[m.window_cell(i, j)] = eos.prim_to_cons(taylor_green_exact(m.xc(i), m.yc(j), 0.0, m.Lx, mu));
    return U;
}

Field isentropic_vortex_profile(const Mesh& m, const EOS& eos, const Params&) {
    Field U(static_cast<size_t>(m.window_cells()));
    for (int j = m.win_j0; j < m.window_j1(); ++j)
        for (int i = m.win_i0; i < m.window_i1(); ++i)
            U[m.window_cell(i, j)] = eos.prim_to_cons(isentropic_vortex_exact(m.xc(i), m.yc(j), 0.0, m.Lx, m.Ly, eos.gamma));
    return U;
}

Field taylor_green_3d_profile(const Mesh& m, const EOS& eos, const Params&) {
    // the cells of the window (the whole mesh by default; the leaves of an adaptive level: Simulation::fill_cells)
    Field U(static_cast<size_t>(m.window_cells()));
    for (int k = 0; k < m.nz; ++k)
        for (int j = m.win_j0; j < m.window_j1(); ++j)
            for (int i = m.win_i0; i < m.window_i1(); ++i)
                U[m.window_cell(i, j, k)] = eos.prim_to_cons(taylor_green_3d_initial(m.xc(i), m.yc(j), m.zc(k), eos.gamma));
    return U;
}

// Decaying compressible HIT: the solenoidal Fourier synthesis of Saad et al. (AIAA J. 2017) for
// E(k) ~ k^4 exp(-2 (k/k0)^2), with M log-spaced shells from k = 1 to kmax, one mode per shell of random direction,
// polarisation and phase. Each wave vector is moved to the nearest integer one, so the field is periodic in the box.
// A cell holds the exact average of the field over it: every grid starts from the same field, filtered to its cells.
Field compressible_hit_profile(const Mesh& m, const EOS& eos, const Params&) {
    constexpr double pi = 3.14159265358979323846, k0 = 4.0, Mt = 0.6;
    constexpr double p0 = 101320.0, T0 = 1200.0, Cp = 1173.0;
    constexpr int M = 8000, kmax = 32;
    const double rho = p0 / (T0 * Cp * (eos.gamma - 1.0) / eos.gamma);
    if (std::abs(m.Lx - 2 * pi) > 1e-10 || std::abs(m.Ly - 2 * pi) > 1e-10 || std::abs(m.Lz - 2 * pi) > 1e-10)
        throw std::invalid_argument("compressible_hit needs a periodic box of side 2 pi");
    using Complex = std::complex<double>;
    using Vector = std::array<Complex, 3>;
    struct Mode {
        int x, y, z;
        Vector amplitude;
    };
    // Uniform in [0, 1) from two raw draws: the same numbers with every standard library.
    std::mt19937 rng(42);
    const auto uniform = [&]() {
        const double lo = static_cast<double>(rng());
        const double hi = static_cast<double>(rng());
        return (lo + hi * 4294967296.0) / 18446744073709551616.0;
    };
    // Amplitudes by lattice wave vector (one of each pair +/-n), since several shells can share one.
    constexpr int limit = kmax, width = 2 * limit + 1;
    std::vector<Vector> table(static_cast<size_t>(limit + 1) * width * width, Vector{});
    for (int s = 0; s < M; ++s) {
        const double left = std::pow(kmax, static_cast<double>(s) / M), right = std::pow(kmax, static_cast<double>(s + 1) / M);
        const double kappa = std::sqrt(left * right), ratio = kappa / k0;
        const double q = std::sqrt(std::pow(kappa, 4) * std::exp(-2.0 * ratio * ratio) * (right - left));
        const double phi = 2 * pi * uniform();
        const double theta = std::acos(2 * uniform() - 1);
        const double alfa = 2 * pi * uniform();
        const double psi = pi * uniform() - 0.5 * pi;
        int x = static_cast<int>(std::lround(kappa * std::sin(theta) * std::cos(phi)));
        int y = static_cast<int>(std::lround(kappa * std::sin(theta) * std::sin(phi)));
        int z = static_cast<int>(std::lround(kappa * std::cos(theta)));
        // the polarisation normal to the lattice vector, with the same angle alfa
        const double tn = std::acos(z / std::sqrt(static_cast<double>(x * x + y * y + z * z)));
        const double fn = std::atan2(static_cast<double>(y), static_cast<double>(x));
        const double sigma[3] = {std::cos(fn) * std::cos(tn) * std::cos(alfa) - std::sin(fn) * std::sin(alfa),
                                 std::sin(fn) * std::cos(tn) * std::cos(alfa) + std::cos(fn) * std::sin(alfa),
                                 -std::sin(tn) * std::cos(alfa)};
        Complex amplitude = std::polar(2.0 * q, psi);
        if (z < 0 || (z == 0 && (y < 0 || (y == 0 && x < 0)))) {   // Re(A e^{-inx}) = Re(conj(A) e^{inx})
            x = -x;
            y = -y;
            z = -z;
            amplitude = std::conj(amplitude);
        }
        Vector& sum = table[(static_cast<size_t>(z) * width + y + limit) * width + x + limit];
        for (int a = 0; a < 3; ++a) sum[a] += amplitude * sigma[a];
    }
    // The amplitudes set the turbulent Mach number of the unfiltered field (Parseval); a cell average multiplies
    // each mode by the sinc of its half wave across the cell, per axis.
    const auto sinc = [](double t) { return t == 0.0 ? 1.0 : std::sin(t) / t; };
    std::vector<Mode> modes;
    double mean_square = 0.0;
    for (int z = 0; z <= limit; ++z)
        for (int y = -limit; y <= limit; ++y)
            for (int x = -limit; x <= limit; ++x) {
                Vector A = table[(static_cast<size_t>(z) * width + y + limit) * width + x + limit];
                const double energy = std::norm(A[0]) + std::norm(A[1]) + std::norm(A[2]);
                if (energy == 0.0) continue;
                mean_square += 0.5 * energy;
                const double filter = sinc(0.5 * x * m.dx) * sinc(0.5 * y * m.dy) * sinc(0.5 * z * m.dz);
                for (Complex& c : A) c *= filter;
                modes.push_back({x + limit, y + limit, z, A});
            }
    // The scale does not depend on the window or the thread count.
    const double scale = Mt * eos.sound_speed(p0, rho) / std::sqrt(mean_square);
    Field U(static_cast<size_t>(m.window_cells()));
    // Sum z first, then y, then x so each cell only needs one short trigonometric series.
    std::vector<Complex> ex(static_cast<size_t>(m.nx) * width);
    for (int i = m.win_i0; i < m.window_i1(); ++i)
        for (int x = 0; x < width; ++x) ex[i * width + x] = std::polar(1.0, (x - limit) * m.xc(i));
#pragma omp parallel for schedule(static) if (m.window_cells() >= kOmpMinWork)
    for (int k = 0; k < m.nz; ++k) {
        std::vector<Vector> xy(width * width), row(width);
        for (const Mode& mode : modes) {
            const Complex ez = std::polar(1.0, mode.z * m.zc(k));
            for (int a = 0; a < 3; ++a) xy[mode.y * width + mode.x][a] += mode.amplitude[a] * ez;
        }
        for (int j = m.win_j0; j < m.window_j1(); ++j) {
            std::fill(row.begin(), row.end(), Vector{});
            for (int y = 0; y < width; ++y) {
                const Complex ey = std::polar(1.0, (y - limit) * m.yc(j));
                for (int x = 0; x < width; ++x)
                    for (int a = 0; a < 3; ++a) row[x][a] += xy[y * width + x][a] * ey;
            }
            for (int i = m.win_i0; i < m.window_i1(); ++i) {
                double v[3] = {};
                for (int x = 0; x < width; ++x)
                    for (int a = 0; a < 3; ++a) v[a] += (row[x][a] * ex[i * width + x]).real();
                U[m.window_cell(i, j, k)] = eos.prim_to_cons({rho, scale * v[0], scale * v[1], p0, scale * v[2]});
            }
        }
    }
    return U;
}

const std::map<std::string, Profile>& profiles() {
    static const std::map<std::string, Profile> p = {
        {"taylor_green", taylor_green_profile},
        {"isentropic_vortex", isentropic_vortex_profile},
        {"taylor_green_3d", taylor_green_3d_profile},
        {"compressible_hit", compressible_hit_profile},
    };
    return p;
}

TestCase make_test_case(const CaseFile& cf) {
    TestCase tc;
    tc.key = cf.name;
    tc.description = cf.description;
    tc.source = cf.path;
    tc.requires_viscosity = cf.requires_viscous;
    tc.three_d = cf.requires_3d;
    tc.gui = cf.gui;
    tc.defaults = cf.params;
    tc.initial = cf.initial;
    tc.probes = cf.probes;
    tc.samples = cf.samples;
    tc.forces = cf.forces;
    tc.averages = cf.averages;
    const Profile* prof = nullptr;
    if (!cf.initial.profile.empty()) {
        prof = find_profile(cf.initial.profile);
        if (!prof) {
            const std::string m = closest_match(cf.initial.profile, profile_names());
            throw std::runtime_error(cf.path + ": unknown profile '" + cf.initial.profile + "'" +
                                     (m.empty() ? "" : " (did you mean '" + m + "'?)"));
        }
    }
    const std::string name = cf.name;
    const InitialSpec spec = cf.initial;
    tc.initialize = [name, spec, prof](const Mesh& m, const EOS& eos, const Params& run) {
        static std::string announced;   // an adaptive run initialises once per adaptation round: say it once
        if (announced != name) {
            std::printf("[TEST CASE] Initialising %s...\n", name.c_str());
            announced = name;
        }
        if (!prof) return evaluate_initial(spec, m, eos, run);
        const Field base = (*prof)(m, eos, run);
        return spec.regions.empty() ? base : evaluate_initial(spec, m, eos, run, &base);
    };
    return tc;
}

std::vector<TestCase> load_registry() {
    std::vector<TestCase> reg;
    const fs::path dir(cases_directory());
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        std::fprintf(stderr, "[CASES] Case folder not found: %s\n", dir.generic_string().c_str());
        return reg;
    }
    std::vector<std::pair<int, TestCase>> found;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_directory() || !fs::exists(entry.path() / "case.toml")) continue;
        try {
            const CaseFile cf = load_case_file(entry.path().string());
            found.push_back({cf.order, make_test_case(cf)});
        } catch (const std::exception& e) { std::fprintf(stderr, "[CASES] Skipping %s\n", e.what()); }
    }
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first < b.first : a.second.key < b.second.key;
    });
    for (auto& f : found) {
        for (const TestCase& prev : reg)
            if (prev.key == f.second.key)
                throw std::runtime_error("Two case files use the name '" + f.second.key + "': " + prev.source +
                                         " and " + f.second.source);
        reg.push_back(std::move(f.second));
    }
    return reg;
}

}   // namespace

std::string cases_directory() {
    const std::string env = switch_value("FENICE_CASES");
    if (!env.empty()) return env;
    return project_root() + "/cases";
}

const std::vector<TestCase>& test_registry() {
    static const std::vector<TestCase> reg = load_registry();
    return reg;
}

std::vector<std::string> template_names() {
    std::vector<std::string> names;
    std::error_code ec;
    const fs::path dir = fs::path(cases_directory()) / "templates";
    if (!fs::is_directory(dir, ec)) return names;
    for (const auto& entry : fs::directory_iterator(dir, ec))
        if (entry.is_directory() && fs::exists(entry.path() / "case.toml")) names.push_back(entry.path().filename().string());
    std::sort(names.begin(), names.end());
    return names;
}

const TestCase& get_test_case(const std::string& key) {
    for (const auto& tc : test_registry())
        if (tc.key == key) return tc;
    for (const auto& tc : test_registry())
        if (fs::path(tc.source).parent_path().filename().string() == key) return tc;

    // A starter template ("template:NAME"), or a case folder / case.toml outside the registry
    std::error_code ec;
    const bool is_template = key.rfind("template:", 0) == 0;
    const std::string target = is_template ? (fs::path(cases_directory()) / "templates" / key.substr(9)).string() : key;
    if (fs::exists(fs::path(target), ec)) {
        static std::map<std::string, std::unique_ptr<TestCase>> loaded;
        const std::string id = fs::weakly_canonical(fs::path(target), ec).generic_string();
        auto it = loaded.find(id);
        if (it == loaded.end())
            it = loaded.emplace(id, std::make_unique<TestCase>(make_test_case(load_case_file(target)))).first;
        return *it->second;
    }
    if (is_template) {
        const std::vector<std::string> names = template_names();
        std::string list;
        for (const std::string& n : names) list += (list.empty() ? "" : ", ") + n;
        throw std::invalid_argument("Unknown template: '" + key.substr(9) + "'. Available: " + (list.empty() ? "none" : list));
    }

    std::vector<std::string> names;
    for (const auto& tc : test_registry()) names.push_back(tc.key);
    const std::string m = closest_match(key, names);
    throw std::invalid_argument("Unknown test case: '" + key + "'" + (m.empty() ? "" : " (did you mean '" + m + "'?)") +
                                ". Run --list-cases for the available cases, or give a path to a case folder.");
}

std::string case_folder_name(const std::string& name) {
    std::string s;
    for (unsigned char c : name) {
        if (std::isalnum(c))
            s += static_cast<char>(std::tolower(c));
        else if (!s.empty() && s.back() != '_')
            s += '_';
    }
    while (!s.empty() && s.back() == '_') s.pop_back();
    return s.empty() ? "case" : s;
}

std::string save_case(const TestCase& source, const Params& run, const std::string& target, const std::string& name) {
    const bool is_path = target.find_first_of("/\\") != std::string::npos || fs::path(target).extension() == ".toml";
    fs::path dir = is_path ? fs::path(target) : fs::path(cases_directory()) / case_folder_name(target);
    if (dir.extension() == ".toml") dir = dir.parent_path();
    const fs::path file = dir / "case.toml";
    if (fs::exists(file)) throw std::runtime_error("A case already exists at " + file.generic_string());

    CaseFile cf;
    cf.name = !name.empty() ? name : (is_path ? dir.filename().string() : target);
    for (const auto& tc : test_registry())
        if (tc.key == cf.name)
            throw std::runtime_error("A case named '" + cf.name + "' already exists (" + tc.source + ")");
    cf.description = "Created from '" + source.key + "'";
    cf.requires_viscous = source.requires_viscosity;
    cf.requires_3d = source.three_d;
    cf.initial = source.initial;
    cf.probes = source.probes;
    cf.samples = source.samples;
    cf.forces = source.forces;
    cf.averages = source.averages;

    // Parameters: those the source case sets, plus anything that differs from the baseline
    const Params base = baseline_defaults();
    auto same = [](const std::string& a, const std::string& b) {
        if (a == b) return true;
        char* ea = nullptr;
        char* eb = nullptr;
        const double da = std::strtod(a.c_str(), &ea), db = std::strtod(b.c_str(), &eb);
        return !a.empty() && !b.empty() && *ea == '\0' && *eb == '\0' && da == db;
    };
    for (const auto& [k, v] : run.values()) {
        const bool patch = k.rfind("patch.", 0) == 0;   // the boundaries of a file mesh ([[patch]]), named by the mesh
        if (!patch && (param_section(k).empty() || k == "output_root" || k == "dump_state" || k == "max_steps" || k == "resume"))
            continue;
        if (source.defaults.has(k) || !base.has(k) || !same(v, base.str(k))) cf.params.set(k, v);
    }

    // A boundary table, the file of the body or of the mesh is found beside the case file (or from the current folder): copy the ones the run
    // reads next to the new case file, so that the saved case does not lose them (an absolute path stays as it is).
    std::vector<std::pair<fs::path, fs::path>> tables;
    for (const auto& [k, v] : cf.params.values()) {
        const bool shape = k == "ibm_file" || k == "mesh_file", table = k.size() >= 7 && k.compare(k.size() - 6, 6, "_table") == 0;
        if (!(shape || table) || v.empty() || fs::path(v).is_absolute()) continue;
        std::error_code ec;
        const fs::path beside = fs::path(source.source).parent_path() / v;
        const fs::path from = fs::exists(beside, ec) ? beside : fs::path(v);
        if (shape && !fs::exists(from, ec)) continue;   // (a name left over from another shape: the run says so if it needs it)
        if (!fs::exists(from, ec)) throw std::runtime_error("Table '" + v + "' of " + k + " not found next to " + source.source + " or in the current folder");
        tables.emplace_back(from, dir / v);
    }
    save_case_file(cf, file.string());
    for (const auto& [from, to] : tables) {
        std::error_code ec;
        if (to.has_parent_path()) fs::create_directories(to.parent_path());
        if (fs::exists(to) && fs::equivalent(from, to, ec)) continue;   // (a file the two cases share, "../shapes/wing.dat")
        fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec);
        if (ec) throw std::runtime_error("Cannot copy " + from.string() + " to " + to.string() + ": " + ec.message());
    }
    return file.generic_string();
}

const Profile* find_profile(const std::string& name) {
    auto it = profiles().find(name);
    return it == profiles().end() ? nullptr : &it->second;
}

std::vector<std::string> profile_names() {
    std::vector<std::string> n;
    for (const auto& kv : profiles()) n.push_back(kv.first);
    return n;
}

State taylor_green_3d_initial(double x, double y, double z, double gamma) {
    constexpr double U0 = 1.0, rho0 = 1.0, Ma = 0.1;
    const double p0 = rho0 * U0 * U0 / (gamma * Ma * Ma);
    const double u = U0 * std::sin(x) * std::cos(y) * std::cos(z);
    const double v = -U0 * std::cos(x) * std::sin(y) * std::cos(z);
    const double p = p0 + rho0 * U0 * U0 / 16.0 * (std::cos(2.0 * x) + std::cos(2.0 * y)) * (std::cos(2.0 * z) + 2.0);
    return {rho0, u, v, p, 0.0};
}

State taylor_green_exact(double x, double y, double t, double L, double mu) {
    constexpr double PI = 3.14159265358979323846, U0 = 1.0, rho0 = 1.0, p0 = 100.0;
    const double k = 2.0 * PI / L;
    const double F = std::exp(-2.0 * (mu / rho0) * k * k * t);
    const double u = -U0 * std::cos(k * x) * std::sin(k * y) * F;
    const double v = U0 * std::sin(k * x) * std::cos(k * y) * F;
    const double p = p0 - 0.25 * rho0 * U0 * U0 * (std::cos(2.0 * k * x) + std::cos(2.0 * k * y)) * F * F;
    return {rho0, u, v, p};
}

State isentropic_vortex_exact(double x, double y, double t, double Lx, double Ly, double gamma) {
    constexpr double PI = 3.14159265358979323846, beta = 5.0, u_inf = 1.0, v_inf = 1.0;
    // Vortex centre advected with the free stream; minimum-image distance on the torus
    auto wrap = [](double d, double L) { return d - L * std::round(d / L); };
    const double dx = wrap(x - (0.5 * Lx + u_inf * t), Lx);
    const double dy = wrap(y - (0.5 * Ly + v_inf * t), Ly);
    const double r2 = dx * dx + dy * dy;
    const double g = beta / (2.0 * PI) * std::exp(0.5 * (1.0 - r2));
    const double T = 1.0 - (gamma - 1.0) * beta * beta / (8.0 * gamma * PI * PI) * std::exp(1.0 - r2);
    const double rho = std::pow(T, 1.0 / (gamma - 1.0));
    return {rho, u_inf - g * dy, v_inf + g * dx, rho * T};
}

}   // namespace fv
