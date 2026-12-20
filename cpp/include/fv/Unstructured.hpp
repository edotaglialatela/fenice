#pragma once
#include "fv/UnstructuredMesh.hpp"
#include "fv/Boundaries.hpp"
#include "fv/CellParallel.hpp"
#include "fv/Params.hpp"
#include "fv/Schemes.hpp"

#include <memory>

namespace fv {
struct TestCase;

// The limiter coefficient a file-mesh face allows, from r = (largest change to a neighbour on the side of the face) /
// (unlimited change from the cell centre to the face midpoint), r >= 0. A cell takes the smallest over its faces. On a
// uniform 1-D stencil with the central gradient this gives the Cartesian MC, Minmod and Van Leer slopes.
inline double file_mesh_limiter(Limiter limiter, double r) {
    if (limiter == Limiter::MC) return r;
    if (limiter == Limiter::Minmod) return .5*r;
    return r < 2 ? .25*r*(4 - r) : 1.;
}

// Throws where a case needs what a file-mesh run does not do: a built-in initial profile, or sampling outputs.
void require_file_mesh_case(const TestCase& test);

// Euler and laminar Navier-Stokes operator on a file mesh, 2-D or 3-D, on one rank's part of it.
struct Unstructured {
    // Static geometry of this rank's cells and faces (the whole mesh on one rank). The own cells come first.
    UnstructuredMesh grid;
    // Boundary conditions indexed by physical name.
    std::vector<BCType> conditions;
    // Boundary face indices.
    std::vector<int> exterior;
    // Fluxes and boundary states.
    Field flux, ghost;
#ifdef FV_TRACE_CELL
    // Actual component limiters and face-frame states supplied to the flux kernel.
    Field stage_phi, stage_left, stage_right;
#endif
    // Face wave speeds.
    std::vector<double> speed;
    // Identity of the whole mesh, saved in checkpoints.
    std::string fingerprint;
    // Number of own cells (the length of the fields passed to residual), and of cells in the whole mesh.
    int owned = 0, cells = 0;
    // Load the mesh, take this rank's part and validate the run.
    Unstructured(const SimParams& params, const std::string& case_path, CellComm comm = {});
    // Gather the residual of the own cells and return the largest wave speed divided by cell length. Collective.
    double residual(const Field& u, Field& rhs, const EOS& eos, const RiemannSolver& solver, const BCParams& params);
    // The own cells of every rank, in the order of the whole mesh. Collective.
    void gather(const Field& u, Field& all) const;
    // The whole mesh, for output: kept by rank 0 only.
    const UnstructuredMesh& whole() const { return full ? *full : grid; }
    // This rank and the number of ranks.
    const CellComm& ranks() const { return comm; }
    // Write a restart archive atomically from the gathered field (rank 0).
    void save(const std::string& path, const Field& all, double time, int step) const;
    // Restore the own cells from a checkpoint on this mesh, written by any number of ranks.
    int restore(const std::string& path, Field& u, double& time) const;

private:
    double inlet_pressure = 1., inlet_temperature = 1.;
    CellComm comm;
    // Kept by rank 0 of a distributed run for output.
    std::shared_ptr<const UnstructuredMesh> full;
    // Cells whose gradient is needed (own and first layer) and faces whose flux is needed (those of own cells).
    int inner = 0, flux_faces = 0;
    // Exchange lists of the halo cells and their buffers.
    std::vector<std::vector<int>> send, receive;
    std::vector<std::vector<double>> outgoing, incoming;
    Field halo;
    const Field& exchange(const Field& u);

    bool linear = false;
    // MUSCL limiter: Minmod, Van Leer or MC, as one coefficient per cell and component.
    Limiter limiter = Limiter::MC;
    bool reconstruct_boundary = false;
    bool viscous = false;
    double mu = 0, pr = 0;
    std::shared_ptr<struct ViscousQuadratic> quadratic;
    int viscous_index(int cell) const;
    // Unlimited linear velocity and temperature gradients, with T in slot 3.
    Field visc_x, visc_y, visc_z;
    std::vector<double> diffusion, inv_d2, inv_dn;
    void prepare_viscous();
    void subtract_viscous(const BCParams& params, double conductivity);
    void subtract_viscous_3d(const BCParams& params, double conductivity);
    void prepare_least_squares();
    std::vector<double> weight_x, weight_y, weight_z;
    Field primitive, grad_x, grad_y, grad_z, left_state, right_state;
    bool two_pass = false;
    template<bool D3> void gradients(const Field& u, const EOS& eos);
    template<bool D3> void convective(const Field& u, const EOS& eos, const RiemannSolver& solver, const BCParams& p);
};

// Encode shared points and connectivity once for all snapshots of a fixed mesh.
std::string unstructured_header(const UnstructuredMesh& mesh, bool binary);
// Write the cell fields with the matching mesh header.
void write_unstructured(const std::string& path, const std::string& header, const Field& u, const EOS& eos, bool binary);
}
