#pragma once
// Internal helpers of the Simulation translation units (Simulation.cpp, SimulationRestart.cpp, SimulationRun.cpp): moved out of the
// anonymous namespaces of the old single file, unchanged. Not part of the public API.

#include "fv/Simulation.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <map>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "fv/Geometry.hpp"

namespace fs = std::filesystem;

namespace fv {
namespace sim_detail {


using Clock = std::chrono::steady_clock;

// Says at setup that `cells` cut cells (cut_thin_cells3) hold both faces of a thin part of the body.
inline void warn_thin_body(int cells) {
    if (cells > 0)
        std::printf("[WARNING] %d cut cells hold both faces of a part of the body thinner than a cell, or an edge sharper than 30 degrees: the fluid "
                    "on its two sides shares one state there; refine the mesh round it\n", cells);
}

inline double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

inline std::string to_prefix(std::string s) {
    for (auto& c : s) c = (c == ' ') ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline double next_time_output(double time, double interval) {
    if (!(interval > 0.0)) return std::numeric_limits<double>::infinity();
    const double quotient = time / interval;
    const double tolerance = 8.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(quotient));
    return (std::floor(quotient + tolerance) + 1.0) * interval;
}

inline bool reached_time_output(double time, double target, double interval) {
    if (!std::isfinite(target)) return false;
    const double tolerance = 8.0 * std::numeric_limits<double>::epsilon() *
                             std::max({std::abs(time), std::abs(target), std::abs(interval)});
    return std::abs(time - target) <= tolerance;
}

inline std::vector<std::pair<double, double>> read_time_table(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot read boundary time table " + path.string());
    std::vector<std::pair<double, double>> values;
    std::string line;
    int line_number = 0;
    while (std::getline(in, line)) {
        ++line_number;
        if (line_number == 1 && line.size() >= 3 && static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB && static_cast<unsigned char>(line[2]) == 0xBF)
            line.erase(0, 3);   // UTF-8 BOM, commonly emitted by spreadsheet CSV exports
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        for (char& c : line)
            if (c == ',') c = ' ';
        std::istringstream row(line);
        double time = 0.0, value = 0.0;
        if (!(row >> time >> value)) {
            if (values.empty()) {
                std::istringstream header(line);
                std::string first, second, extra;
                if ((header >> first >> second) && !(header >> extra) &&
                    (lower(first) == "t" || lower(first) == "time") && lower(second) == "value")
                    continue;   // optional CSV header, also accepted after blank/comment lines
            }
            throw std::runtime_error(path.string() + ":" + std::to_string(line_number) + " must contain t,value");
        }
        std::string extra;
        if (row >> extra) throw std::runtime_error(path.string() + ":" + std::to_string(line_number) + " has more than two columns");
        if (!std::isfinite(time) || !std::isfinite(value))
            throw std::runtime_error(path.string() + ":" + std::to_string(line_number) + " values must be finite");
        if (!values.empty() && !(time > values.back().first))
            throw std::runtime_error(path.string() + ": times must be strictly increasing");
        values.push_back({time, value});
    }
    if (values.size() < 2) throw std::runtime_error(path.string() + " must contain at least two (t,value) rows");
    return values;
}

inline double table_value(const std::vector<std::pair<double, double>>& values, double time) {
    if (!std::isfinite(time)) throw std::runtime_error("boundary table time must be finite");
    if (time <= values.front().first) return values.front().second;
    if (time >= values.back().first) return values.back().second;
    const auto hi = std::upper_bound(values.begin(), values.end(), time,
                                     [](double t, const auto& item) { return t < item.first; });
    const auto lo = hi - 1;
    const double f = (time - lo->first) / (hi->first - lo->first);
    return lo->second + f * (hi->second - lo->second);
}

// BC parameters of a run (the same on every MPI rank: global domain lengths).
inline BCParams bc_params(const SimParams& p) {
    BCParams b;
    b.boundary_order = p.boundary_order;
    b.u_in = p.u_in;
    b.v_in = p.v_in;
    b.rho_in = p.rho_in;
    b.p_out = p.p_out;
    b.nrbc_sigma = p.nrbc_sigma;
    b.nrbc_beta = p.nrbc_beta;
    b.length[0] = p.Lx;
    b.length[1] = p.Ly;
    b.length[2] = p.Lz;
    return b;
}

// A step whose wave speed is not finite, or whose time step is below the resolution of t, means the solution has diverged
// (a non-finite state, or a speed so large that t no longer advances: the loop would never end). Every rank sees the same
// speed (it is reduced), so under MPI all ranks stop together.
inline void check_progress(double t, double dt, double smax, int step, const char* scheme) {
    if (std::isfinite(smax) && std::isfinite(dt) && t + dt > t) return;
    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "the solution diverged at step %d (t = %.6g, dt = %.3g, largest wave speed = %.3g) with %s: lower the CFL number, "
                  "or use a more robust scheme (reconstruction, time integrator) for this problem",
                  step, t, dt, smax, scheme);
    throw std::runtime_error(msg);
}

}  // namespace sim_detail
}  // namespace fv
