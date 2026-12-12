#pragma once
#include "fv/Physics.hpp"

#include <memory>

namespace fv::detail {
struct Similarity {
    std::array<double, 6> stress;
    std::array<double, 3> heat, triple;
};

struct DynamicLES {
    std::vector<Similarity> cells, lo, hi;
    double viscosity = 0, diffusivity = 0, diffusion = 0;

    // Fit C, C/Pr_t and C_J over the periodic box for this residual.
    void compute(const Mesh& m, const Field& padded, double* const (*G)[3], double delta2, const MPIDecomposition* part);
    // Add the mixed stress, heat flux and turbulent diffusion to one viscous face.
    void add_flux(State& flux, int d, double area, double cp, double scale, const double dev[3],
                  const double vf[3], double dT, int left, int right, int slab, bool low, bool high) const;

    struct Work;                  // the arrays of compute(), kept between stages
    std::shared_ptr<Work> work;
};
}  // namespace fv::detail
