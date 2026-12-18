// Temporary reconstruction comparison. Run through cases/validation/unstructured/reconstruction.py.
#include "fv/Unstructured.hpp"
#include "fv/TimeScheme.hpp"
#include "fv/TestCases.hpp"
#include "fv/IO.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace fv;

int main(int argc, char** argv) try {
    if (argc != 7) throw std::invalid_argument("expected problem mesh candidate final_time threads dump");
    const std::string problem = argv[1];
    const double end = std::stod(argv[4]);
#ifdef _OPENMP
    omp_set_num_threads(std::stoi(argv[5]));
#endif
    using C = Unstructured::Candidate;
    const std::map<std::string,C> choices{{"first",C::First},{"ls-bj",C::LeastBarth},{"ls-vk",C::LeastVenkat},
                                          {"gg-bj",C::GaussBarth},{"gg-vk",C::GaussVenkat}};
    const bool wedge = problem == "wedge", cylinder = problem == "cylinder";
    const bool vortex = problem == "vortex", sod = problem == "sod";
    if (!(wedge || cylinder || vortex || sod)) throw std::invalid_argument("unknown problem");
    Params raw = baseline_defaults();
    raw.set("mesh_file",argv[2]);
    raw.set("patch.left",cylinder ? "wall" : wedge ? "vel_inlet" : "transmissive");
    raw.set("patch.right","transmissive");
    raw.set("patch.bottom",vortex ? "transmissive" : "wall");
    raw.set("patch.top",sod ? "wall" : "transmissive");
    Unstructured engine(SimParams::from(raw), "");
    engine.select_candidate(choices.at(argv[3]));
    const auto& m = engine.grid;
    const int n = static_cast<int>(m.volume.size());
    const EOS eos = EOS::ideal(1.4);
    const RiemannSolver solver(eos, parse_riemann("HLLC"), .2);
    BCParams bc{};
    bc.u_in = cylinder ? 3. : 2.;
    Field u(n);
    for (int i = 0; i < n; ++i) {
        State w{1.,bc.u_in,0.,1./1.4,0.};
        if (vortex) w = isentropic_vortex_exact(m.centre.x[i], m.centre.y[i], 0., 14., 14., 1.4);
        if (sod) w = m.centre.x[i] < .5 ? State{1.,0.,0.,1.,0.} : State{.125,0.,0.,.1,0.};
        u[i] = eos.prim_to_cons(w);
    }
    const ResidualFn residual = [&](const Field& state, Field& rhs) {
        return engine.residual(state,rhs,eos,solver,bc);
    };
    auto scheme = make_time_scheme(TimeSchemeType::SSPRK2,.35);
    double t = 0;
    int steps = 0;
    while (t < end) {
        const auto result = scheme->step(u,residual,1.,t,end);
        if (!(result.dt > 0) || ++steps > 100000) throw std::runtime_error("invalid time step");
        t += result.dt;
    }
    Field rhs;
    residual(u,rhs);
    std::array<double,5> samples{};
    for (double& cost : samples) {
        const auto start = std::chrono::steady_clock::now();
        for (int k = 0; k < 8; ++k) residual(u,rhs);
        cost = std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/(8.*n);
    }
    std::sort(samples.begin(),samples.end());
    std::vector<double> exact(n);
    Field primitive(n);
    for (int i = 0; i < n; ++i) {
        primitive[i] = eos.cons_to_prim(u[i]);
        if (vortex) exact[i] = isentropic_vortex_exact(m.centre.x[i],m.centre.y[i],t,14.,14.,1.4)[0];
        if (!(u[i][0] > 0 && primitive[i][3] > 0)) throw std::runtime_error("inadmissible final state");
        for (double v : u[i]) if (!std::isfinite(v)) throw std::runtime_error("nonfinite final state");
    }
    write_npz(argv[6], {{"U", field_to_npy(u,5)}, {"W",field_to_npy(primitive,5)},
        {"x",NpyArray::from_doubles(m.centre.x,{n})},{"y",NpyArray::from_doubles(m.centre.y,{n})},
        {"area",NpyArray::from_doubles(m.volume,{n})},{"exact",NpyArray::from_doubles(exact,{n})},
        {"steps",NpyArray::from_int(steps)},{"ns",NpyArray::from_double(samples[2])}});
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
