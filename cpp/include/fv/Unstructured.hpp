#pragma once
#include "fv/UnstructuredMesh.hpp"
#include "fv/Boundaries.hpp"
#include "fv/Params.hpp"
#include "fv/Schemes.hpp"

namespace fv {
// Euler operator with persistent work arrays.
struct Unstructured {
    // Temporary choices for the reconstruction study only.
    enum class Candidate { First, LeastBarth, LeastVenkat, GaussBarth, GaussVenkat };
    // Precompute per-incidence gradient weights for the selected study.
    void select_candidate(Candidate choice);
    // Static geometry.
    UnstructuredMesh grid;
    // Boundary conditions indexed by physical name.
    std::vector<BCType> conditions;
    // Boundary face indices.
    std::vector<int> exterior;
    // Fluxes and boundary states.
    Field flux, ghost;
    // Face wave speeds.
    std::vector<double> speed;
    // Mesh identity saved in checkpoints.
    std::string fingerprint;
    // Load the mesh and validate the run.
    Unstructured(const SimParams& params, const std::string& case_path);
    // Gather the residual and return the largest local wave speed divided by cell length.
    double residual(const Field& u, Field& rhs, const EOS& eos, const RiemannSolver& solver, const BCParams& params);
    // Write a restart archive atomically.
    void save(const std::string& path, const Field& u, double time, int step) const;
    // Restore only a checkpoint on this mesh.
    int restore(const std::string& path, Field& u, double& time) const;

private:
    Candidate candidate = Candidate::First;
    std::vector<double> weight_x, weight_y;
    Field primitive, grad_x, grad_y, left_state, right_state;
    void reconstruct(const Field& u, const EOS& eos, const BCParams& p);
};

// Write a snapshot with shared vertices.
void write_unstructured(const std::string& path, const UnstructuredMesh& m, const Field& u, const EOS& eos, bool binary);
}
