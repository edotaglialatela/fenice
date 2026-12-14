// Frozen velocity diagnostic. The same field at constant pressure and density has
// zero integrated inviscid kinetic-energy rate in the continuum with impermeable walls.
#include "fv/Simulation.hpp"
#include <cstdio>
#include <fstream>
#include <stdexcept>

using namespace fv;

static double rate(const Field& u, const Field& r) {
    double sum = 0;
    for (size_t c = 0; c < u.size(); ++c) {
        for (int a : {1, 2, 4}) {
            const double v = u[c][a] / u[c][0];
            sum += v * (r[c][a] - 0.5 * v * r[c][0]);
        }
    }
    return -sum / static_cast<double>(u.size());
}

int main(int argc, char** argv) {
    try {
        if (argc != 7) throw std::invalid_argument("channel_decay nx nz Lx Lz velocity.bin output_root");
        const std::string name = "LES Turbulent Channel";
        Params p = baseline_defaults();
        p.merge(get_test_case(name).defaults);
        p.set("test_case", name);
        p.set("nx", argv[1]);
        p.set("nz", argv[2]);
        p.set("Lx", argv[3]);
        p.set("Lz", argv[4]);
        p.set("output_root", argv[6]);
        p.set("use_bodyforce", "false");
        p.set("source_E", "0");
        Simulation sim;
        sim.setup(SimParams::from(p), false);
        Field u(sim.mesh.num_cells()), r;
        std::ifstream input(argv[5], std::ios::binary);
        for (auto& cell : u) {
            double v[3];
            if (!input.read(reinterpret_cast<char*>(v), sizeof(v))) throw std::runtime_error("Short velocity field");
            cell = sim.fluid.prim_to_cons({1., v[0], v[1], 25. / sim.fluid.gamma, v[2]});
        }
        if (input.peek() != EOF) throw std::runtime_error("Long velocity field");
        sim.residual(u, r);
        const double total = rate(u, r);
        sim.ns.reset();   // the identical convective operator, without the viscous sweep
        sim.residual(u, r);
        const double convective = rate(u, r);
        std::printf("%.17g %.17g\n", convective, total - convective);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
