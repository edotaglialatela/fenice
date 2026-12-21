#include "fv/Core.hpp"

#include <cstdio>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#elif !defined(__linux__)
#include <sys/resource.h>
#endif

namespace fv {

Mesh generate_cartesian_mesh(double Lx, double Ly, int nx, int ny, double x0, double y0) {
    Mesh m;
    m.nx = nx;
    m.ny = ny;
    m.Lx = Lx;
    m.Ly = Ly;
    m.dx = Lx / nx;
    m.dy = Ly / ny;
    m.x0 = x0;
    m.y0 = y0;
    return m;
}

Mesh generate_cartesian_mesh_3d(double Lx, double Ly, double Lz, int nx, int ny, int nz, double x0, double y0,
                                double z0) {
    Mesh m = generate_cartesian_mesh(Lx, Ly, nx, ny, x0, y0);
    m.nz = nz;
    m.Lz = Lz;
    m.dz = Lz / nz;
    m.z0 = z0;
    return m;
}

void scan_states(const EOS& eos, const State* U, int begin, int end, bool admissibility, const char* solid, StateScan& out) {
    const double p_inf = eos.type == EOS::Type::IdealGas ? 0.0 : eos.p_inf;
    const EOS::PressureLaw law = eos.pressure_law();
    // 0: fine, 1: not finite, 2: rho <= 0 or p + p_inf <= 0
    const auto fault = [&](int c) {
        const State& s = U[c];
        for (const double x : s)
            if (!std::isfinite(x)) return 1;
        if (!admissibility || (solid && solid[c])) return 0;
        if (!(s[0] > 0.0)) return 2;
        const double e_kin = 0.5 * (s[1] * s[1] + s[2] * s[2] + s[4] * s[4]) / s[0];
        return law.from_internal_energy_density(s[3] - e_kin) + p_inf > 0.0 ? 0 : 2;
    };
    long long nonfinite = 0, inadmissible = 0;
#pragma omp parallel for schedule(static) reduction(+ : nonfinite, inadmissible) if (end - begin >= kOmpMinWork)
    for (int c = begin; c < end; ++c) {
        const int f = fault(c);
        nonfinite += f == 1;
        inadmissible += f == 2;
    }
    out.nonfinite += nonfinite;
    out.inadmissible += inadmissible;
}

void cons_to_prim(const EOS& eos, const Field& U, Field& W) {
    const int n = static_cast<int>(U.size());
    W.resize(U.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) W[c] = eos.cons_to_prim(U[c]);
}

void prim_to_cons(const EOS& eos, const Field& W, Field& U) {
    const int n = static_cast<int>(W.size());
    U.resize(W.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) U[c] = eos.prim_to_cons(W[c]);
}

MemoryUsage memory_usage() {
    MemoryUsage m;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        m.current = static_cast<double>(pmc.WorkingSetSize);
        m.peak = static_cast<double>(pmc.PeakWorkingSetSize);
    }
#elif defined(__linux__)
    if (std::FILE* f = std::fopen("/proc/self/status", "r")) {   // VmRSS / VmHWM in kB
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            double kb = 0.0;
            if (std::sscanf(line, "VmRSS: %lf", &kb) == 1) m.current = kb * 1024.0;
            if (std::sscanf(line, "VmHWM: %lf", &kb) == 1) m.peak = kb * 1024.0;
        }
        std::fclose(f);
    }
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) m.peak = static_cast<double>(ru.ru_maxrss);   // bytes on macOS
#endif
    return m;
}

}   // namespace fv
