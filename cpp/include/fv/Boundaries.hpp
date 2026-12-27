// Ghost-cell boundary conditions.
//
// Convective ghosts fill the U_L / U_R face arrays fed to the Riemann solver;
// diffusive ghosts fill a (ny+2) x (nx+2) padded array consumed by the gradient
// calculator and the viscous flux.
#pragma once

#include <algorithm>
#include <functional>

#include "fv/Core.hpp"
#include "fv/GhostStates.hpp"

namespace fv {

// Accepts both internal names ("no_slip") and GUI labels ("Viscous Wall (No-Slip)").
BCType parse_bc(const std::string& s);
// Internal name of a BC type ("no_slip", "vel_inlet", ...).
std::string bc_name(BCType t);

// Builds the ghost states of one (sub)domain from its boundary types (four sides in
// 2-D, six in 3-D).  Defaults: transmissive left/right, slip walls bottom/top,
// periodic front/back.
class BoundaryManager {
public:
    BoundaryManager() = default;
    // Manager for `mesh`; ghost states use `eos` for primitive <-> conservative conversions.
    BoundaryManager(const Mesh& mesh, const EOS& eos) : mesh_(mesh), eos_(eos) {}

    // Set the BC type of each in-plane side (front / back keep theirs).
    void set_boundary_types(BCType left, BCType right, BCType bottom, BCType top);
    // Set the inlet / outlet / moving-wall parameters.
    void set_params(const BCParams& p) { rules_.params = p; }

    // BC type of side f.
    BCType type(Face f) const { return rules_.types[static_cast<int>(f)]; }
    // Change the BC type of one side.
    void set_type(Face f, BCType t) { rules_.types[static_cast<int>(f)] = t; }
    // Current BC parameters.
    const BCParams& params() const { return rules_.params; }
    // Types and parameters together, as the kernels of the graphics card take them.
    const SideRules& rules() const { return rules_; }
    // Mesh the manager was built for.
    const Mesh& mesh() const { return mesh_; }

    // First-order face states for every face of the mesh (UL/UR resized to num_faces).
    // `interior = false` leaves the faces between two cells unset (resized only) for a caller that overwrites every one of them, such as a MUSCL / WENO reconstruction.
    void apply_boundary_conditions(const Field& U, FaceField& UL, FaceField& UR, bool interior = true) const;

    // Ghost state across a physical boundary `side` for the interior state Ui (every type but periodic and
    // non-reflecting, which need more than one cell); `u_target` is the mass-flow inlet velocity. The same
    // function builds the ghosts of apply_boundary_conditions.
    State ghost_state(Face side, const State& Ui, double u_target = 0.0) const;

    using NrbcTangent = TangentStates<State>;
    // Averages over a non-reflecting side, the motion that carries a pattern across it: the Mach number out of the domain and the velocity.
    // The cells beside the side are added with their weights (in the order of the side's cells, whatever the partition), then `finish`.
    struct NrbcMean : SideMotion {
        double weight = 0.0;
        void add(const BoundaryManager& bc, Face side, const State& Ui, double w);
        // The averages from the sums; the size of the Mach number, at most 1.
        void finish();
    };
    // Whether the ghosts of a non-reflecting side read these averages (the transverse terms are on).
    bool nrbc_averages() const { return rules_.params.nrbc_beta < 1.0; }
    // Ghost state of the non-reflecting outlet for the interior state Ui; `hs` are the cell sizes per axis.
    State nonreflecting_ghost(Face side, const State& Ui, const NrbcTangent& tg, const double* hs, const NrbcMean& mean) const;
    // Ghost layers of a physical side in the slab layout of Halos (Schemes.hpp: b/t [(d*nz + k)*nx + i],
    // l/r [(k*ny + j)*depth + d], f/bk [(d*ny + j)*nx + i]; d grows with the coordinate): layer l (l = 0 next to the
    // boundary) is the ghost state of the interior cell l cells from the boundary, i.e. the even / odd extension of
    // the solution across the boundary that the first-order ghost states are the first layer of. Reconstructing
    // through them gives the faces on the boundary a second-order state. Not for periodic or non-reflecting sides;
    // needs the side's mass-flow target of the latest apply_boundary_conditions. Returns false (slab untouched)
    // when the side has fewer than `depth` cells.
    // boundary_order = 2, 2-D: rebuild the four corner entries of the padded state (rows 0 and ny+1, columns 0 and
    // nx+1) as the left / right boundary ghost of the cell in the ghost row, so the tangential differences of the
    // face values on a left / right boundary face see the wrapped (periodic) or mirrored value instead of an edge
    // copy. 3-D: the same for the edge entries (ghost along two axes). No effect with boundary_order = 1. Both work on the ghost entries of
    // get_padded_frame.
    void fix_frame_corners(PaddedFrame& F) const;
    void fix_frame_corners(PaddedFrame3& F) const;
    bool fill_ghost_slab(const Field& U, Face side, int depth, Field& slab) const;

    // Ghost cell of the diffusive (viscous) stencil next to a physical side `side` for the interior state `in`:
    // the zero-gradient copy with the momentum rules of get_padded_U (2-D); at a velocity inlet the ghost of the convective fluxes
    // (ghost_state). Periodic sides use the opposite cell.
    State viscous_ghost(Face side, const State& in) const;
    // The same for a 3-D mesh: the face-ghost entry of the 3-D padded state (no-slip negates the three momenta, a slip wall the
    // normal one, a moving wall moves along x and y with u_in, v_in).
    State viscous_ghost_3d(Face side, const State& in) const;

    // 2-D: U padded with BC-consistent ghost cells, (ny+2)*(nx+2) (row-major).
    void get_padded_U(const Field& U, Field& U_pad) const;
    // Only the ghost entries of the padded state (2-D: the ring of get_padded_U, the same bits; the interior is U). What the solver's
    // viscous sweeps use, so that the padded array is never built.
    void get_padded_frame(const Field& U, PaddedFrame& F) const;
    void get_padded_frame(const Field& U, PaddedFrame3& F) const;

private:
    void apply_side(const Field& U, FaceField& UL, FaceField& UR, Face side) const;

    Mesh mesh_;
    EOS eos_;
    SideRules rules_;
    mutable double u_target_[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // mass-flow inlet velocity per side (apply_side)
};

}   // namespace fv
