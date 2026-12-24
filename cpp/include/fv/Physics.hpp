// Additional physics: cell gradients, Navier-Stokes viscous residual, body
// forces and the immersed boundary method (ports of gradientCalculation.py,
// addPhys.py, sourceTerms.py, IBM.py).
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <utility>
#include <unordered_set>
#include <vector>

#include "fv/Core.hpp"
#include "fv/Geometry.hpp"
#include "fv/Rotation.hpp"

namespace fv {

class CellMesh;
class MPIDecomposition;
class Surface;
struct TriMesh;
namespace detail {
struct DynamicLES;
struct Similarity;
}

// Contribution to the right-hand side of dU/dt = R.  A term is called once per mesh/range; its implementation owns the cell loop,
// so adding new source types does not add virtual dispatch inside a face or cell kernel.
struct RhsSourceTerm {
    using UniformApply = std::function<void(const Mesh&, const Field&, Field&, double stage_time)>;
    using AdaptiveApply =
        std::function<void(const CellMesh&, const Field&, State* R, int begin, int end, double stage_time, const Field* cached)>;   // R: the entry of leaf `begin`
    UniformApply uniform;
    AdaptiveApply adaptive;
};

// The ordered source terms of a run; each apply call adds every term's contribution in turn.
class RhsSourceTerms {
public:
    void add(RhsSourceTerm term) { terms_.push_back(std::move(term)); }
    void clear() { terms_.clear(); }
    bool empty() const { return terms_.empty(); }

    // Adds every term on a uniform mesh at `stage_time`.
    void apply_uniform(const Mesh& mesh, const Field& U, Field& R, double stage_time) const {
        for (const RhsSourceTerm& term : terms_)
            if (term.uniform) term.uniform(mesh, U, R, stage_time);
    }
    // Adds every term to the leaves [begin, end) of an adaptive mesh; R points to the entry of leaf `begin`.
    void apply_adaptive(const CellMesh& mesh, const Field& U, State* R, int begin, int end, double stage_time,
                        const Field* cached = nullptr) const {
        for (const RhsSourceTerm& term : terms_)
            if (term.adaptive) term.adaptive(mesh, U, R, begin, end, stage_time, cached);
    }

private:
    std::vector<RhsSourceTerm> terms_;
};

// Central-difference cell-centre gradients from a (ny+2)*(nx+2) padded state.
void compute_gradients(const Field& U_pad, int nx, int ny, double dx, double dy, Field& grad_x, Field& grad_y);

// Tangential velocity derivatives in the ghost cells across MPI interfaces, so
// the cross-derivative face averages match the serial stencil.
//   dir 'y': a = du/dx, b = dv/dx, c = dw/dz, d = dv/dz of the bottom (lo) / top (hi)
//            ghost slab, index k*nx + i  (2-D: a, b only, index i)
//   dir 'x': a = du/dy, b = dv/dy, c = dw/dz, d = du/dz of the left (lo) / right (hi)
//            ghost slab, index k*ny + j  (2-D: a, b only, index j)
struct CrossGhosts {
    char dir = 'y';                 // decomposition direction
    const double* lo_a = nullptr;   // low side (see above)
    const double* lo_b = nullptr;
    const double* lo_c = nullptr;   // 3-D only
    const double* lo_d = nullptr;   // 3-D only
    const double* hi_a = nullptr;   // high side
    const double* hi_b = nullptr;
    const double* hi_c = nullptr;
    const double* hi_d = nullptr;
    // LES also needs the shear in the tangential plane, dw/dt and du_t/dz (t = x for y strips, y for x strips).
    const double* lo_e = nullptr;
    const double* lo_f = nullptr;
    const double* hi_e = nullptr;
    const double* hi_f = nullptr;
    // Periodic axes inside this (sub)domain: boundary faces take the opposite edge cell.
    bool periodic_x = false, periodic_y = false, periodic_z = false;
    const MPIDecomposition* decomposition = nullptr;  // filter halos and global averages
};

// The cells lo <= (i, j, k) < hi of a mesh. `keep`: per cell of the mesh, whether its residual is wanted (null: all of them); the speed
// bound an eddy viscosity gives at a face between two others does not count. The dynamic model (dmm1): its coefficients and the similarity
// terms of the cells of the mesh.
struct SweepBox {
    int lo[3], hi[3];
    const char* keep = nullptr;
    const detail::DynamicLES* model = nullptr;
    const detail::Similarity* similar = nullptr;
    // Per side of the box (2 axis + upper) that lies on a side of the domain: the viscous fluxes of its faces, row by row in the order x, y, z
    // of the other axes (null: a side between cells). The cells beyond it hold the viscous ghost states.
    const State* wall[6] = {};
};

// Viscous (parabolic) part of the compressible Navier-Stokes residual: Newtonian
// stress tensor (Stokes hypothesis) and Fourier heat flux, k = mu gamma / (Pr (gamma-1)).
class NavierStokes {
public:
    // Molecular viscosity [Pa s], Prandtl number and optional compressible LES closure for the 3-D sweep: Smagorinsky, or the dynamic
    // mixed model (dmm), or WALE (wale).
    NavierStokes(const EOS& eos, double mu, double Pr, bool les = false, bool dmm = false, bool wale = false)
        : eos_(eos), mu_(mu), Pr_(Pr), les_(les), dmm_(les && dmm), wale_(les && wale) {}

    // Writes the viscous residual into R_visc and returns the wave speed that bounds the explicit time
    // step: the maximum over cells of |u| + c + 2 L D sum 1/h^2, with D = max(4/3 nu, kappa / (rho c_v))
    // the diffusivity of the viscous stencil's fastest mode. The solver takes S = max(S_convective, this), so the convective and the viscous eigenvalues
    // share one stability budget. U_pad is the BC-aware padded state. `accumulate`: R_visc already holds the other terms of
    // the residual (one entry per cell) and the viscous residual is added to it instead of replacing it.
    double viscous_residual(const Field& U, const Field& grad_x, const Field& grad_y, const Mesh& mesh,
                            const Field& U_pad, Field& R_visc, const CrossGhosts* cross = nullptr,
                            bool accumulate = false) const;
    // The same residual and wave speed as viscous_residual, bit for bit, without the gradient field: the cell quantities
    // are computed row by row in cache as the faces need them, from the cell field U and the ghost ring `frame` alone
    // (BoundaryManager::get_padded_frame): the padded state and its primitive copy are never built, a cell's primitive
    // state is converted with its row. The 2-D solver uses this one; the gradient version is the reference of the tests.
    double viscous_residual_rows(const Field& U, const PaddedFrame& frame, const Mesh& mesh, Field& R_visc,
                                 const CrossGhosts* cross = nullptr, bool accumulate = false, const SweepBox* box = nullptr) const;
    // 3-D version: full stress tensor tau_ij = mu (du_i/dx_j + du_j/dx_i) - 2/3 mu delta_ij div u. `length`
    // is the time-step length L of the solver (0: 2 / sum(1/h)). `ghosts` are the ghost entries of the padded state
    // (BoundaryManager::get_padded_frame), its interior is U; the cell-centre gradients are the central differences of it, computed in the
    // sweep. `skip`: faces left out (zero flux), per axis and row of
    // faces (row k ny + j of the x and z faces, k (ny + 1) + j of the y faces), the face's index along x in the row (the cut-cell wall
    // computes those faces itself).
    double viscous_residual_3d(const Field& U, const Mesh& mesh, const PaddedFrame3& ghosts, Field& R_visc,
                               const CrossGhosts* cross = nullptr, double length = 0.0, bool accumulate = false,
                               const std::array<std::vector<std::vector<int>>, 3>* skip = nullptr, const SweepBox* box = nullptr) const;
    // The same sweeps over a box of cells only (`box` above), on the calling thread, added to R. The box ends at least two cells inside the
    // sides of `mesh`: no ghost entry is read, but the two cells beyond each of its faces and the cells next to its edges are.
    // Not for the dynamic model, which filters the whole mesh.
    double viscous_residual_box(const Field& U, const Mesh& mesh, const SweepBox& box, Field& R) const;

    // Second-order physical-boundary faces (boundary_order = 2): the cross derivatives on a face on a physical
    // boundary are the tangential differences of the face values (ghost and cell average) instead of the
    // first-cell value, which is O(h) away from the wall.
    void set_second_order_boundary(bool on) { bface2_ = on; }

    // The 3-D sweep by tiles (default on): the cell quantities and the face fluxes of a few rows of one plane at a time, balanced at once,
    // instead of arrays of the whole mesh and one pass per axis (the dynamic model keeps the cell quantities of the whole mesh, which it
    // filters). The same bits; off gives the passes (the reference of the tests, FENICE_NO_FUSED = 1).
    void set_fused_sweep(bool on) { fused3d_ = on; }

    // Smagorinsky coefficient Cs of the eddy viscosity mu_t = rho (Cs Delta)^2 |S|.
    static constexpr double kSmagorinskyCs = 0.18;
    // WALE coefficient Cw of the eddy viscosity mu_t = rho (Cw Delta)^2 wale_rate(G).
    static constexpr double kWaleCw = 0.5;
    // The rate [1/s] of the WALE eddy viscosity for the velocity gradient G[a][b] = du_a/dx_b; zero in a plain shear.
    static double wale_rate(const double (*G)[3]);
    // The channel wall model reads the third cell from each wall (index 2 from the wall), 2.5 cells out: the cells next to
    // a wall are under-resolved, and a model that reads them shifts the mean profile off the log law.
    static constexpr int kChannelSampleCell = 2;
    // Wall distance of that cell's centre on cells of height dy.
    static double channel_sample_height(double dy) { return (kChannelSampleCell + 0.5) * dy; }

    // True with a closure that is a local eddy viscosity (Smagorinsky, WALE): these also run on the octree and at immersed walls.
    bool eddy_viscosity() const { return les_ && !dmm_; }
    // True with a closure; its viscosity enters the time step bound of the cells beside each face.
    bool closure() const { return les_; }
    // True with the dynamic mixed model.
    bool dynamic_model() const { return dmm_; }
    // Heat capacity divided by the turbulent Prandtl number.
    double turbulent_heat_factor() const { return eos_.transport_law().thermal_conductivity(1.0, 0.71); }
    // Add the subgrid momentum and energy fluxes of that closure on a face normal to axis d and return the eddy viscosity. s2 = 2 S:S and G
    // are of the velocity gradient on the face (du_a/dx_b), dev is the column d of twice its deviatoric strain.
    double add_closure_flux(State& flux, int d, double area, double rho, double delta2, double cp_over_prt, double s2, const double (*G)[3],
                            const double dev[3], const double vf[3], double dT) const;

    // Use equilibrium tangential stress at the two stationary y walls of a periodic channel.
    void set_channel_wall_model(bool on);   // (on: the table of the wall shear is made here, not in the first step)
    bool channel_wall_model() const { return channel_wall_; }
    // That stress on a face of a wall: the model's shear for the primitive state w of the sampled cell, along its velocity, no work and no
    // heat; the normal momentum flux stays. Cells of height dy; signed_area: the face's area, negative at the upper wall. Returns the
    // viscosity that bounds the time step of the cell at the wall.
    double channel_wall_flux(State& flux, const State& w, double dy, double signed_area) const;

    // Dynamic viscosity.
    double mu() const { return mu_; }
    // Prandtl number.
    double prandtl() const { return Pr_; }

private:
    EOS eos_;
    double mu_, Pr_;
    bool les_, dmm_, wale_;
    bool channel_wall_ = false;
    bool bface2_ = false;
    bool fused3d_ = true;
    mutable Field W_, W_pad_;
    mutable std::shared_ptr<detail::DynamicLES> dynamic_;   // dmm1: the model and its work arrays
    mutable std::vector<double> scratch_;
};

// Uniform body-force acceleration (gravity or imposed pressure gradient).
struct ConstantBodyForce {
    double gx = 0.0, gy = 0.0;   // acceleration [m/s^2]; gy < 0 for downward gravity
    double gz = 0.0;             // z-acceleration (3-D)
    // Add S = [0, rho gx, rho gy, rho u.g, rho gz] to the residual R.
    void add_to(const Field& U, Field& R) const;
};

// Immersed body: a cell is solid when its centre lies inside the body, and the solid cells the fluid
// stencils read are ghost cells that carry the wall condition of the true surface (enable_ghost_cells).
class ImmersedBoundary {
public:
    ImmersedBoundary() = default;
    // Obstacle of `radius` centred at (cx, cy[, cz]); deep solid cells are frozen to
    // (rho_ref, p_ref).  2-D: "Cylinder" and "Sphere" are both a circle.  3-D: "Sphere"
    // is a sphere, "Cylinder" an infinite cylinder along z.  Case-insensitive; other shapes throw.
    ImmersedBoundary(const Mesh& mesh, const std::string& shape, double radius, double cx, double cy, double rho_ref,
                     double p_ref, double cz = 0.0);
    // Body bounded by a closed polygon in the x-y plane (an airfoil section): a cell is solid
    // when its centre is inside. 3-D: the section extruded along z (a wing of infinite span).
    ImmersedBoundary(const Mesh& mesh, const Polygon2D& section, double rho_ref, double p_ref);
    // Body bounded by a closed triangulated surface (3-D meshes).
    ImmersedBoundary(const Mesh& mesh, std::shared_ptr<const Surface> surface, double rho_ref, double p_ref);
    // From a precomputed mask (an MPI strip cut from the global mask): the solid cells only, for the loads; no wall.
    ImmersedBoundary(int nx, int ny, std::vector<char> mask, double rho_ref, double p_ref, int nz = 1)
        : nx_(nx), ny_(ny), nz_(nz), rho_ref_(rho_ref), p_ref_(p_ref), mask_(std::move(mask)) {}

    // Inside every residual (safe in RK stages): the ghost cells from the fluid, the deeper solid cells stopped. After
    // enable_ghost_cells only.
    void apply_forcing(Field& U, const EOS& eos) const;
    // apply_forcing on U itself, after saving the states of the cells it writes (ghost cells and deeper solid cells) in `saved`;
    // restore_forced puts them back. The same bits as forcing a copy of U, without the copy.
    void force_in_place(Field& U, const EOS& eos, std::vector<State>& saved) const;
    void restore_forced(Field& U, const std::vector<State>& saved) const;
    // Once per complete step: the ghost cells from the fluid, the deeper solid cells reset to the reference state (energy from the EOS).
    void apply_solid_reset(Field& U, const EOS& eos) const;

    // Reference density / pressure the deep solid cells are reset to.
    double rho_ref() const { return rho_ref_; }
    double p_ref() const { return p_ref_; }

    // Number of solid cells.
    int solid_count() const;
    // Replace the solid mask (dense, same mesh) before enable_ghost_cells: the cut-cell wall makes solid only the cells with no fluid
    // in them, so the ghost fill and the solid reset never overwrite a cell the wall crosses.
    void set_mask(const std::vector<char>& mask);
    // The boundary of a 2-D body as a closed polygon: the polygon itself, or the regular polygon of a circle (circle_polygon).
    Polygon2D boundary_polygon() const;
    // Solid mask, one entry per cell (1 = solid).
    const std::vector<char>& mask() const { return mask_; }

    // Ghost values of the solid cells, for a body built from its geometry (cylinder, sphere or polygon): the cut-cell wall's solid cells
    // (no fluid in them) that the fluid stencils read (a fluid cell within two cells) become ghost cells: each gets the state mirrored
    // across the true wall from an image point in the fluid (bilinear in the fluid cells around it): density and pressure with zero normal
    // gradient, the velocity reflected (no-slip) or only its normal component (slip). They are what a reconstruction stencil reaching
    // into the body reads; the wall flux itself is the cut-cell wall's. apply_forcing fills the ghost cells (and stops the deeper solid
    // cells) and apply_solid_reset does the same plus the deep-solid reset (energy from the EOS). Throws for a mask-only body.
    // A ghost cell with no fluid around any image point takes the nearest fluid cell (ghost_fallback_count).
    // 3-D: a sphere (trilinear image points over eight cells), or the infinite cylinder / extruded section (the 2-D image point of the
    // ghost cell's own layer); curvature is 2-D only.
    // curvature (slip wall only): the ghost pressure follows the normal momentum equation at the wall, dp/dn = rho kappa u_t^2 (kappa:
    // curvature of the wall, positive for a convex body), and the density follows constant entropy along the normal, instead of a zero
    // normal gradient of both; without it a curved wall carries a first-order pressure error.
    void enable_ghost_cells(const Mesh& mesh, bool slip, bool curvature = false);
    // The same wall on a mesh `fine` that is never stored (the finest level of an adaptive mesh): solidity is solid_at at the cell
    // centres (the mask by construction) and only the `candidates` are visited (cell indices of `fine` in increasing order, e.g. the
    // solid finest leaves); where they include every ghost cell of `fine` the table is that of enable_ghost_cells(fine) bit for bit.
    // No array over `fine`; for a body built from its geometry; `fine` must have fewer than 2^31 cells.
    void enable_ghost_cells_sparse(const Mesh& fine, bool slip, bool curvature, const std::vector<int>& candidates);
    // The same with the solidity of the box of `fine` of first cell (i0, j0) and size w x h given (`solid`, row by row: the cut-cell wall's
    // cells with no fluid), solid_at outside it; any 2-D shape. Where the candidates include every ghost cell, the table is that of
    // enable_ghost_cells(fine) with that mask, bit for bit.
    void enable_ghost_cells_sparse_box(const Mesh& fine, bool slip, bool curvature, const std::vector<int>& candidates, int i0, int j0, int w,
                                       int h, const std::vector<char>& solid);
    // The same on a 3-D mesh (a sphere, or a section extruded along z): the box {i0, j0, k0, w, h, d} (`solid` layer by layer, row by row).
    void enable_ghost_cells_sparse_box3(const Mesh& fine, bool slip, const std::vector<int>& candidates, const std::array<int, 6>& box,
                                        const std::vector<char>& solid);
    // True after enable_ghost_cells.
    bool ghost_cells() const { return ghost_on_; }
    // Number of ghost cells.
    int ghost_count() const { return static_cast<int>(ghost_.size()); }
    // Ghost cells with no fluid cell around any image point (a slot, or a part of the body thinner than the stencil): they take the
    // density and pressure of the nearest fluid cell and stay at rest (no-slip) or keep its tangential velocity (slip).
    int ghost_fallback_count() const { return fallback_; }
    // Ghost values on a part of the mesh (MPI strips), on an object built for the whole mesh. local(c): index of global
    // cell c in the part's field, -1 outside it; in(c): input state of global cell c (any cell an owned ghost reads, see
    // ghost_inputs). Fills the ghost cells of the part and stops (reset = false) or resets (reset = true) its deeper solid
    // cells, as apply_forcing / apply_solid_reset do on the whole mesh, with the same bits.
    using CellIndex = std::function<int(int)>;
    using CellState = std::function<const State&(int)>;
    void fill_ghosts_part(const CellIndex& local, const CellState& in, Field& U_part, const EOS& eos, bool reset) const;
    // Only the ghost cells of fill_ghosts_part (the deeper solid cells untouched).
    void fill_ghost_cells(const CellIndex& local, const CellState& in, Field& U_part, const EOS& eos) const;
    // The global cells the ghost cells of the part read.
    std::vector<int> ghost_inputs(const CellIndex& local) const;
    // (ghost cell, cell it reads) pairs, the ghost cells, and every cell the ghost fill reads.
    std::vector<std::pair<int, int>> ghost_reads() const;
    std::vector<int> ghost_cell_list() const;
    // Per ghost cell (same order): distance ghost-wall over distance image-wall (the ghost state scales the image state by minus this).
    std::vector<double> ghost_ratios() const;
    std::vector<int> referenced_cells() const;
    // Bytes of the mask and the ghost-cell tables.
    double memory_bytes() const;
    // Largest distance, in cells (max norm), from the solid cells to a cell the ghost fill reads, plus one:
    // the width a band of uniform cells around the body needs (AMR: the finest-level band).
    int ghost_reach() const;
    // Closest point of the body surface to (x, y) and the outward unit normal there (2-D; geometry constructors only).
    void closest_wall_point(double x, double y, double& wx, double& wy, double& nx, double& ny) const;
    // Curvature of the wall at the wall point (wx, wy) with outward normal (nx, ny), signed (convex > 0): 1 / r for a circle; for a
    // polygon the turning of the normal over the arc between the wall points w away along the tangent (zero on a straight edge).
    double wall_curvature(double wx, double wy, double nx, double ny, double w) const;
    // The same in 3-D: a sphere, a triangulated surface, or a cylinder / section extruded along z (then wz = z and the normal has no z-component).
    void closest_wall_point3(double x, double y, double z, double& wx, double& wy, double& wz, double& nx, double& ny, double& nz) const;
    // The triangulated surface of the body where it was placed (a moving one: at its reference pose), null for the other shapes.
    const Surface* surface() const { return surface_.get(); }
    // True for a body built from its geometry (a shape, a polygon or a surface), false for a mask-only one.
    bool has_geometry() const { return shape_ != Shape::None; }
    // Bounding box of a 2-D body (circle or polygon; false for the others).
    bool bounds(double& x0, double& x1, double& y0, double& y1) const;
    // The solid cells of `fine` (ascending index) found inside the bounding box, with no array over the mesh: the candidates of
    // enable_ghost_cells_sparse for a 2-D body, or a sphere on a 3-D mesh.
    std::vector<int> solid_cells_near(const Mesh& fine) const;

    // Pose of a moving body relative to the geometry it was built with: translation (x, y, z), rotation `angle` [rad, counter-clockwise
    // in the x-y plane] about the pivot given to enable_motion, and the velocities of the pivot (u, v, w) and the angular velocity omega (about z).
    // A sphere in 3-D may also spin about x and y: omega_x, omega_y (its geometry does not change, only the wall velocity omega x r about its centre),
    // and a triangulated surface turns about any axis through the pivot (its geometry with it).
    struct BodyPose {
        double x = 0.0, y = 0.0, z = 0.0;
        double angle = 0.0;
        double u = 0.0, v = 0.0, w = 0.0;
        double omega = 0.0;
        double omega_x = 0.0, omega_y = 0.0;
        Quaternion q{1.0, 0.0, 0.0, 0.0};   // a triangulated surface: its turn about the pivot, in any direction (`angle` is not used)
    };
    // Switch the wall to a moving one (after enable_ghost_cells; uniform meshes, geometry bodies). The geometry at this moment is the
    // reference; (px, py, pz) is the pivot of the rotation (pz: read for a triangulated surface; a sphere turns about its centre). Until
    // this call nothing changes: a static body runs the static code and its bits are unchanged.
    void enable_motion(double px, double py, double pz = 0.0);
    // True after enable_motion.
    bool moving() const { return moving_; }
    // Change the translational velocity of the pose without moving the geometry: the wall velocities of the ghost table follow (a body driven by the
    // flow on an adaptive mesh, whose table stays between geometry updates).
    void set_velocity(double u, double v, double w = 0.0);
    // The same for the angular velocity (about z; omega_x, omega_y of a sphere): a body whose rotation is driven by the flow.
    void set_angular_velocity(double omega, double omega_x = 0.0, double omega_y = 0.0);
    // The pose the geometry was last built at (a checkpoint keeps it), and the way back: build the geometry (mask and ghost table) at `built`
    // on a mesh, as a resumed run does before its first step.
    const BodyPose& built_pose() const { return built_; }
    void restore_geometry(const Mesh& mesh, const BodyPose& built);
    // Place the body (the mask only, no ghost table) at the pose: for a body made by a factory at the pose of the moment, before
    // its ghost table is built (the adaptive mesh); the ghost cells then carry the wall velocity of the pose. Without `mask` only the geometry
    // moves (the mask is the caller's: rebuild_with_solid_cells).
    void set_pose(const Mesh& mesh, const BodyPose& pose, bool mask = true);
    // The pose of the last placement (the identity before it).
    const BodyPose& pose() const { return pose_; }
    // A dense ghost table: replace the mask (a body whose solid cells are not the centre test's: the cut-cell wall of a moving body) and
    // build the ghost table on it again, with the slip and curvature rule it was enabled with.
    void rebuild_with_mask(const Mesh& mesh, const std::vector<char>& mask);
    // The same without a pass over the mesh: the mask cleared at `clear` (the previous solid cells) and set at `solid` (every solid cell now,
    // ascending), the ghost table built visiting only `solid`: the table of rebuild_with_mask with that mask, bit for bit.
    void rebuild_with_solid_cells(const Mesh& mesh, const std::vector<int>& clear, const std::vector<int>& solid);
    // The rigid velocity of the pose at a point (the velocities of the pose about the pivot where the geometry was built); zero for a body
    // that does not move.
    void rigid_velocity(double x, double y, double z, double& u, double& v, double& w) const { body_velocity(x, y, z, u, v, w); }
    // Largest distance of the body from its pivot (a rotation by an angle moves the body by at most angle times this; 0 for a circle).
    double rotation_reach() const { return reach_; }
    // Largest speed the rotation of a pose gives a point of the body (0 for a circle or a sphere: their turn moves the wall along itself).
    double spin_speed(const BodyPose& pose) const;
    // A triangulated surface: its triangles at a pose, the largest move of a vertex between two poses along an axis in cells of size (hx, hy,
    // hz), and the pose at the fraction s of the way between two poses (the pivot on a line, the turn at a constant rate).
    TriMesh surface_mesh(const BodyPose& pose) const;
    double surface_travel(const BodyPose& from, const BodyPose& to, double hx, double hy, double hz) const;
    static BodyPose between(const BodyPose& from, const BodyPose& to, double s);
    // A triangulated surface: Surface::curvature of the body where it is now.
    void surface_curvature(const std::array<double, 3>& w, const std::array<double, 3>& n, double s, double (&K)[6]) const;
    // The test the mask is made of: whether a cell centred at (x, y, z) is solid (z is read by the sphere only); the mask of
    // any mesh is this test at its cell centres (the adaptive mesh classifies its leaves with it). Throws for a mask-only body.
    bool solid_at(double x, double y, double z) const;
    // The acceleration of the body force of the run. Not zero: the ghost pressure follows the hydrostatic gradient between the image point and
    // the ghost cell, p_ghost = p_image - rho_image span (g . n) (span = their distance, n the wall normal pointing into the fluid), instead of
    // copying the image pressure (zero normal gradient), so that a gas at rest under gravity keeps the pressure it has on the wall.
    void set_gravity(double gx, double gy, double gz) {
        gx_ = gx;
        gy_ = gy;
        gz_ = gz;
        hydro_ = gx != 0.0 || gy != 0.0 || gz != 0.0;
    }

private:
    int nx_ = 0, ny_ = 0, nz_ = 1;
    double rho_ref_ = 1.0, p_ref_ = 1.0;
    double gx_ = 0.0, gy_ = 0.0, gz_ = 0.0;   // gravity of the run (set_gravity)
    bool hydro_ = false;                      // a nonzero gravity: the hydrostatic ghost pressure
    std::vector<char> mask_;
    // geometry (constructors from a shape or a polygon)
    enum class Shape { None, Circle, Ball, Polygon, Surface } shape_ = Shape::None;
    double cx_ = 0.0, cy_ = 0.0, cz_ = 0.0, r_ = 0.0;
    Polygon2D poly_;
    std::shared_ptr<const Surface> surface_;   // (shared by the copies: it never changes)
    double px0_ = 0.0, px1_ = 0.0, py0_ = 0.0, py1_ = 0.0;   // bounding box of the polygon (the far cells skip the inside test)
    // ghost values: interpolation of the primitive state at a point from up to four fluid cells
    struct Probe {
        int cell[8] = {0, 0, 0, 0, 0, 0, 0, 0};       // 2-D (and bodies extruded along z): the first four, bilinear in the layer
        double w[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // sphere, surface: all eight, trilinear
        State at(const CellState& in, const EOS& eos) const;
    };
    struct Ghost {
        int cell = 0;
        double ratio = 0.0;   // distance ghost-wall / distance image-wall (Dirichlet values scale by -ratio)
        double nx = 0.0, ny = 0.0, nz = 0.0;
        double kappa = 0.0, span = 0.0;   // wall curvature (convex > 0) and distance image-ghost along the normal
        double wu = 0.0, wv = 0.0, ww = 0.0;   // wall velocity at the closest wall point (moving body only)
        double wx = 0.0, wy = 0.0, wz = 0.0;   // the closest wall point
        Probe image;
    };
    BodyPose built_;                 // the pose of the last geometry build
    double reach_ = 0.0;             // largest distance of the body from the pivot (rotation moves the polygon by angle * reach_)
    void refresh_wall_velocity();   // the ghost cells' wall velocities from the current pose on the built geometry
    void place_geometry(const Mesh& m, const BodyPose& pose, bool mask = true);   // the shape and (with mask) the mask at the pose
    // motion (enable_motion, set_pose): the reference geometry, the pivot, the current pose and the mesh of the last placement
    bool moving_ = false;
    double ref_cx_ = 0.0, ref_cy_ = 0.0, ref_cz_ = 0.0, pivot_x_ = 0.0, pivot_y_ = 0.0;   // (ref_cz_: a surface's pivot along z)
    // a moving surface: surface_ stays the reference and a point is carried back to it (the tree is built once, and a pose never depends on the
    // poses before it)
    RotationMatrix rot_;
    std::array<double, 3> to_reference(double x, double y, double z) const;
    Polygon2D ref_poly_;
    BodyPose pose_;
    Mesh mesh_;
    void body_velocity(double x, double y, double z, double& bu, double& bv, double& bw) const;   // rigid velocity of the pose at a point
    bool ghost_on_ = false, slip_ = false, curvature_ = false;
    int fallback_ = 0;      // ghost cells without an image point (ghost_fallback_count)
    // sparse ghost table of a polygon: the solidity of the cells around the body, tested once (the point-in-polygon test costs the number of edges)
    std::vector<char> sbox_;
    int sb_i0_ = 0, sb_j0_ = 0, sb_w_ = 0, sb_h_ = 0, sb_k0_ = 0, sb_d_ = 1;
    bool sbox_on_ = false;
    bool sparse_ = false;   // the ghost table of enable_ghost_cells_sparse: solidity from solid_at, no arrays over the mesh
    bool is_solid(const Mesh& m, int i, int j, int k) const;   // mask_ (dense) or solid_at of the centre (sparse)
    void build_ghosts(const Mesh& m, bool slip, bool curvature, const std::vector<int>* candidates);
    std::vector<Ghost> ghost_;
    std::vector<char> ghost_mask_;
    mutable std::vector<int> forced_cells_;   // the cells apply_forcing writes with the ghost table (built on first use)
    mutable bool forced_built_ = false;
    bool make_probe(const Mesh& m, double x, double y, Probe& pr, int layer = 0) const;   // bilinear in the layer `layer`
    bool make_probe3(const Mesh& m, double x, double y, double z, Probe& pr) const;       // trilinear (sphere, surface)
};

}   // namespace fv
