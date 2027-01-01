// The 2-D cut-cell wall: the operations on the cells the wall crosses and their neighbourhood, at the finest
// level of the mesh (CellFluxEngine). It works on a WINDOW of a uniform mesh: a box of that level round the body (cut_window, cut_move_window); its cells and faces are numbered like a Mesh of
// the window's size, its coordinates are the whole mesh's (the geometry's window offset added to every index). The host owns the states and the face data: it loads the states of the zone
// (every cell the operations read) into states(), and the operations hand their results back through the callbacks, so a host that
// holds only part of the mesh (a rank's share) writes only its own cells and faces while every rank runs the whole wall
// in the same order.
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "fv/Core.hpp"
#include "fv/CutCell.hpp"

namespace fv {

class RiemannSolver;
class NavierStokes;
class ImmersedBoundary;

// Cells a window keeps beyond the body's box of cells on every side (inside the domain): the wall's operations read at most a few cells
// beyond the cells the body crosses (the zone, three cells), so none of them reaches a side of the window that is not a side of the domain.
constexpr int kCutWindowMargin = 8;
// A moving body: the cells its window (and on the adaptive mesh its body band) keeps beyond those of its pose, so the wall can follow the body
// for several cells before the window is taken again (and the band remeshed) (fixed constant).
constexpr int kCutMoveSlack = 4;
// The cost of a finest leaf of the wall's band against an ordinary leaf of its level, in the partition of the ranks of an adaptive mesh
// (CellFluxEngine::partition_weight; fixed constants): each rank fits the band cells its own leaves read, in 2-D and on the octree. A fit of
// the ranks' busy times puts an octree band leaf at about 5.6 ordinary ones (the 2-D fit is not good enough to say), but no timing of
// other values beats these by more than the run-to-run noise.
constexpr int kCutBandWeight2 = 2;
constexpr int kCutBandWeight3 = 4;
// The redistribution of the small cells keeps density and pressure: a neighbourhood's limited slopes are scaled, all components by one
// factor, until at every member's position both stay above this fraction of the neighbourhood average's (fixed constant).
constexpr double kCutPositiveMargin = 0.5;
// That factor, in [0, 1]: change[t] is what the slopes add to the neighbourhood average Q at the t-th of n positions. 0 when Q itself has
// no density or pressure. "Pressure" is p + p_inf for a stiffened gas.
double cut_positive_scale(const EOS& fluid, const State& Q, const State* change, int n);

// The window of the uniform mesh `m` round the polygon `body`: `m` with the window's cell counts (origin, spacing and extent kept), and its
// first column and row in `m` (build_cut_geometry takes them); the whole mesh when the window covers it.
Mesh cut_window(const Mesh& m, const Polygon2D& body, int& i0, int& j0);
// The window of a moving body: cut_window with kCutMoveSlack cells more on every side (inside the mesh).
Mesh cut_move_window(const Mesh& m, const Polygon2D& body, int& i0, int& j0);


// A new number at every call (in the whole process): the walls' share epochs, so that no two shares of any walls have the same one.
long long cut_next_share_epoch();

struct WallArrays;

// The 2-D cut-cell wall described in the file header.
class CutWall2 {
    friend struct WallArrays;   // (its tables for the graphics card)
public:
    // The wall's options, fixed for the life of the wall.
    struct Options {
        bool viscous = false;        // no-slip adiabatic wall (use_viscous), else slip
        bool slide = false;          // viscous, with a wall model: the fits are the slip wall's (zero normal velocity) and the shear is set_shear's
        double shock_blend = 0.2;    // the wall pressure's shock sensor (0: always the star pressure)
        double cx = 0.0, cy = 0.0;   // the point the body's moment is taken about
        // a moving wall: its velocity is the rigid velocity of the body's pose (ImmersedBoundary::rigid_velocity). The walled fits work on the
        // velocity relative to that rigid field (zero normal / zero velocity at the walls) and add its gradient back; the wall pressure takes the
        // normal velocity relative to the wall; the wall's pressure and shear do work on the fluid. False: a wall at rest (the static bits).
        bool moving = false;
        // a moving circle (its rotation is about its centre): the rotation moves the wall along itself, so its normal part is zero on the true
        // surface; only the translation moves the wall along its normal (the cut polygon's own normals would make a spinning circle push fluid)
        bool round = false;
    };
    // The wall of geometry `g` (built on the window mesh `wm` and its offset); `body` gives the closest wall point and the curvature (any mesh). The
    // referenced objects must outlive the wall. Throws if an operation would read outside the zone.
    CutWall2(const Mesh& wm, std::shared_ptr<const CutGeometry> g, const ImmersedBoundary& body, const EOS& fluid,
             const RiemannSolver& riemann, const Options& opt);

    // The window mesh and the geometry on it.
    const Mesh& mesh() const { return m_; }
    const CutGeometry& geometry() const { return *g_; }
    // The zone: every cell the operations read (window cells, ascending); states() holds the states of the window's cells, valid on the
    // zone after the host loaded them (NaN elsewhere).
    const std::vector<int>& zone() const { return zone_; }
    Field& states() { return Ug_; }
    // The cells a host must hold the residual of for link_residuals (the members of the link groups), and the groups (master first).
    const std::vector<std::vector<int>>& link_groups() const { return link_groups_; }
    // The band: the cut cells and their fluid neighbours (window cells, ascending), whose faces the band fits give and whose residuals the
    // wall sets (fluxes: the cut cells; viscous: all of them).
    std::vector<int> band_cells() const;
    // True for a cut cell (fluid with a wall in it).
    bool is_cut(int c) const { return g_->cut_index(c) >= 0; }
    // The cells post_stage changes besides the slivers: the redistribution's (ascending order of first use).
    const std::vector<int>& touched() const { return srd_touched_; }

    // Callbacks. A cell or a face the host does not hold: held() false / face_flux null; it never receives a write.
    using Held = std::function<bool(int cell)>;
    using FaceState = std::function<void(int face, bool right, const State& s)>;
    using FaceFlux = std::function<const State*(int face)>;
    using CellWrite = std::function<void(int cell, const State& r)>;
    using CellRead = std::function<const State&(int cell)>;
    // The viscous flux (times the face length) of a face a band cell shares with an ordinary cell, a: left / bottom cell, b: right / top;
    // null: the uniform sweep's formula from the zone's states.
    using OrdinaryViscous = std::function<State(int a, int b, bool xface)>;

    // The band fit of the zone's states (the unlimited gradients, the quadratic velocity fit).
    void fit();
    // fit() and the limited gradients, and the states of each band cell's sides of its wetted faces at their wetted midpoints (not the sides
    // on the domain's boundary).
    // positivity_fallback: with `first_order` (one entry per cell of the mesh, set over the zone; a link group flagged as a whole) a band
    // cell's side of a face next to a flagged cell is its cell value, and a flagged cut cell's wall state too (in fluxes()).
    // `fitted`: fit() has been called for these states.
    void reconstruct(const FaceState& set_face_state, const std::vector<char>* first_order = nullptr, bool fitted = false);
    // The cut cells' balances from their wetted faces (the host's convective fluxes per unit length) and the wall pressure: set_R gets
    // -(sum of the face fluxes x wetted length + wall) / fluid volume. The wall pressure's state is the band gradient's value at the wall
    // midpoint when `reconstructed` (after reconstruct), else the cell's. S takes the wall's and the small cells' wave speeds. Sets loads().
    void fluxes(bool reconstructed, const Held& held, const FaceFlux& face_flux, const CellWrite& set_R, double& S);
    // use_viscous: the band's residual before the viscous term (R_of for the cells the host holds), then the viscous pass: every band
    // cell's residual is that plus its viscous fluxes (band-band faces from the fits, faces with ordinary cells from `ordinary`, the wall
    // shear) over its fluid volume. Adds the wall shear to loads(); returns the cut cells' viscous time-step speed.
    void keep_residuals(const Held& held, const CellRead& R_of);
    double viscous(const NavierStokes& ns, const OrdinaryViscous& ordinary, const Held& held, const CellWrite& set_R);
    // Options::slide, before viscous(): the wall shear of a cut cell (index in geometry().cut; force per unit wall length along the tangential
    // velocity `u`, `v` of the gas) and the eddy viscosity of a window cell, whose heat conductivity is heat_factor times it.
    struct Shear {
        double tau = 0.0, u = 0.0, v = 0.0;   // the traction on the fluid: -tau (u, v) / |(u, v)|
    };
    void set_shear(std::function<Shear(int kc)> shear, std::function<double(int cell)> eddy, double heat_factor);
    // Options::slide: per cut cell (order of geometry().cut) the fluid cell its wall law reads, -1 where there is none, and that cell's distance
    // from the wall along the normal: the cell nearest to the point `kWallSampleCells` cells out from the wall's midpoint.
    const std::vector<std::pair<int, double>>& samples() const { return samples_; }
    static constexpr double kWallSampleCells = 2.5;
    // The gradient of the band fit (primitive variables, x then y) of a band cell after fit(), without limiter.
    std::pair<State, State> band_gradient(int cell) const {
        const size_t k = static_cast<size_t>(band_of_[static_cast<size_t>(cell)]);
        return {ugx_[k], ugy_[k]};
    }
    // True for a band cell whose fit this rank makes.
    bool fitted(int cell) const {
        const int k = band_of_[static_cast<size_t>(cell)];
        return k >= 0 && on(k);
    }
    // The centroid of a cell's fluid (a sliver: its master's).
    std::array<double, 2> position(int cell) const;
    // A sliver and its master as one control volume: the volume-weighted mean of the group's residuals (residual_of may read cells other
    // hosts own, fetched), written to the held members of every group with a held member.
    void link_residuals(const Held& held, const CellRead& residual_of, const CellWrite& set_R) const;
    // After every stage, on states(): the small cells' states redistributed, a sliver's state its master's; the host writes back touched()
    // and every sliver (the link groups' members after the first).
    // `keep` (a rank's share): only the cells it holds (window cells) are wanted; then only the neighbourhoods they need are computed (theirs,
    // and those whose averages their gradients read), each as without `keep`: the same bits for the kept cells, the others left as they were.
    // `start` (window cells): the states the stage began with. Only the change since then is redistributed, start + the redistributed (states - start), so a
    // steady flow is not mixed stage after stage and its answer does not depend on the time step. A neighbourhood in which that would leave a cell with half the
    // average's density or pressure (kCutPositiveMargin) redistributes the whole states instead, as without `start`; each neighbourhood's exchange conserves by itself.
    // `scalars`: quantities per unit volume carried with the mass (two slots, indexed by window cells): with the whole states each neighbourhood gives its cells
    // mass with its mean value per unit mass; with `start` (and `start_scalars`) their change is redistributed as the state's, and a neighbourhood does both the same way.
    void post_stage(const Held& keep = nullptr, Field* scalars = nullptr, const Field* start = nullptr, const Field* start_scalars = nullptr);
    // U indexed by window cells (the hosts copy the window's states in and out): a linked sliver's control volume one state (the volume
    // average), or with from_master the master's state.
    void link_states(Field& U, bool from_master = false) const;
    // The redistribution of the small cells' whole states alone, on U indexed by window cells (post_stage without `start`, its first half); `keep` as post_stage's.
    void redistribute(Field& U, const Held& keep = nullptr, Field* scalars = nullptr);
    // The master a cell is linked to as a sliver, or -1.
    int link_of(int c) const { return link_[static_cast<size_t>(c)]; }
    // The point-implicit treatment of the small cells' viscous momentum terms (use_viscous). A small cell (under redistribution, with an own fit
    // and no sliver attached) has an own-cell stiffness that grows as 1 / f^2 with its fluid fraction f (the wall shear) and that the redistribution
    // only partly holds: d = d(momentum residual a) / d(momentum a) of the same cell per unit density (a = x, y), the net of the wall shear and every
    // viscous face (band faces from the fits, faces with ordinary cells), clamped to <= 0. The time scheme divides the cell's momentum update by
    // 1 - dt d / rho (TimeScheme::scale_residual); mass and energy stay explicit, so they stay conserved to roundoff.
    // implicit_setup computes d by unit responses through fit() and viscous() (nine colours of cells three apart, one component at a time, the
    // sweep's own flux at the faces with ordinary cells, no states of the flow involved: geometry and viscosity only), for the cells `held`
    // holds (null: all). It overwrites the fits and the states of the zone, so it runs before a residual (collective with a share).
    struct ImplicitCell {
        int cell = 0;
        double d[3] = {0.0, 0.0, 0.0};   // per momentum component (x, y, z); z is 0 in 2-D
    };
    void implicit_setup(const NavierStokes& ns, const Held& held = nullptr);
    bool implicit_ready() const { return imp_ready_; }
    const std::vector<ImplicitCell>& implicit_cells() const { return imp_; }
    // Several ranks: the band cells a rank needs (per band cell, band_cells() order): those `held` holds, those with a wetted face that
    // `needed` asks for (reconstruct writes its states), the partners across a viscous face between two band cells of a held one, and the
    // masters of the slivers among them.
    std::vector<char> share_of(const Held& held, const std::function<bool(int face)>& needed) const;
    // A rank's share of the wall (empty `active`: the whole wall). fit() and reconstruct() then fit, limit and write only the active band
    // cells, and fluxes() / viscous() compute only the cut cells `held` holds (and the band faces next to a held cell); `gather` gives every
    // rank the others' per-cut-cell results (wall pressure, transpiration, traction, speed bounds), then summed in the cut cells' order:
    // the same loads on every rank. With FENICE_CHECK_HALO the fits of the inactive band cells are NaN.
    void set_share(std::vector<char> active, CutGather gather);
    // A rank's share (set_share): per zone position (zone() order), whether its state is read by what this rank computes with the share:
    // the fits of the active band cells (their fit neighbours, the cells across their wetted faces, a sliver's master), the cut cells `held`
    // holds, post_stage(`held`), and link_states() of the link groups with a held cell. Every other zone state may be anything (a rank
    // fetches only these). The viscous pass is taken to get the faces shared with ordinary cells from the host (`ordinary` not null): its
    // central differences are not counted. Empty without a share.
    std::vector<char> needed_slots(const Held& held) const;
    // Changes with every set_share() of any wall (CutWall2 or CutWall3): a plan made from needed_slots holds while it is unchanged.
    long long share_epoch() const { return share_epoch_; }

    // The force (x, y) and moment of the fluid on the body from the last fluxes (+ viscous) pass.
    const std::array<double, 3>& loads() const { return loads_; }
    // A moving wall: the rate of work of the wall's pressure and shear on the fluid from the last fluxes (+ viscous) pass (zero at rest).
    double wall_power() const { return power_; }
    // A moving wall: per cut cell (order of geometry().cut) the convected part of its transpiration from the last fluxes pass, the cell's state times
    // the volume the wall sweeps per unit time; the host gives it back to the cell, weighted over the stages, when the wall moves on.
    const std::vector<State>& wall_convected() const { return conv_; }
    // Counts for the run's report.
    size_t num_cut() const { return g_->cut.size(); }
    size_t num_band() const { return band_.size(); }
    size_t num_small() const { return srd_.size(); }
    // The neighbourhoods of the last post_stage with `start` that redistributed the whole states (with `keep`: of those this rank computes).
    int num_whole() const { return num_whole_; }
    size_t num_linked() const;
    int num_fallback() const { return fallback_; }
    int num_linear() const { return linear_; }
    // positivity_fallback: band cells reconstructed first order so far (one per cell and reconstruct)
    long long num_first_order() const { return first_order_; }

private:
    // A cell of the band (the cut cells and their fluid neighbours): its position (fluid centroid or centre), its 3 x 3 neighbours, the
    // inverse of its least-squares matrix; and, per residual, its primitive state and its limited gradient (x, y).
    struct BandCell {
        int cell = 0;
        double x = 0.0, y = 0.0;
        int nb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        double dx[8] = {}, dy[8] = {}, w[8] = {};
        int n = 0;
        double inv[3] = {0.0, 0.0, 0.0};   // the inverse of [[a, b], [b, c]] as (a', b', c')
        // the wall-constrained fit (walled): fluid neighbours only, plus the walls of the cut cells of the 3 x 3 block. Per wall: the unit
        // normal into the fluid, the offset of its midpoint from the centroid, the weight of its zero normal velocity, its curvature
        bool walled = false;
        int nw = 0;
        double wnx[9] = {}, wny[9] = {}, wdx[9] = {}, wdy[9] = {}, wv[9] = {}, wk[9] = {};
        double invs[3] = {0.0, 0.0, 0.0};   // density and pressure: the neighbours plus one normal-gradient row per wall
        // velocity (du/dx, du/dy, dv/dx, dv/dy): the neighbours plus u.n = 0 at each wall midpoint (slip), or u = 0 and v = 0 there
        // (no-slip, use_viscous)
        double invv[16] = {};
        // use_viscous: the velocity's quadratic fit (quad), mean preserving about the position, u = u_avg + a.r + H:(r r - M) / 2, M the
        // cell's second moments (per unit area); its unknowns (a h, H h^2) = sum over the neighbours of qn[e] (u_e - u_avg) - u_avg qs (the
        // wall rows, and for a cut cell that is not merged the exact u = 0 at its own wall midpoint)
        bool quad = false;
        double M[3] = {0.0, 0.0, 0.0};
        double qn[8][5] = {}, qs[5] = {};
    };
    // Weighted state redistribution of the small cut cells (volume below half a cell), applied to every stage's forward-Euler part.
    // A small cell's neighbourhood is itself and the neighbours toward the fluid along its wall normal (the nearer direction first, then
    // the other and the diagonal: a 2 x 2 block), or its 3 x 3 block when those do not reach half a cell. The cell keeps the weight alpha
    // in its own neighbourhood, the others enter with beta (so the neighbourhood counts like half a cell); every cell gets alpha times its
    // own neighbourhood's linear state plus the mean of beta times the others' at its position (conservative to roundoff, a uniform and
    // a linear state unchanged).
    struct Srd {
        int cell = 0;
        int nm = 0;
        int mem[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // the other members
        double beta = 0.0, vhat = 0.0, x = 0.0, y = 0.0;   // weight of the others, weighted volume and centroid
        int nk = 0;
        int k[24] = {};   // the cells whose neighbourhoods give the gradient (the 3 x 3 block, or up to 5 x 5)
        double dx[24] = {}, dy[24] = {}, w[24] = {};
        double inv[3] = {0.0, 0.0, 0.0};
        bool grad = false;
        double wp[2] = {0.0, 0.0};   // the wall point of the small cell: its rigid velocity is the wall's momentum in the limiter's range
    };

    Mesh m_;
    std::shared_ptr<const CutGeometry> g_;
    const ImmersedBoundary& body_;
    const EOS& fluid_;
    const RiemannSolver& riemann_;
    Options opt_;
    bool no_slip() const { return opt_.viscous && !opt_.slide; }   // the fits hold the gas at the wall
    // What the viscous fluxes read of a band cell at each of its faces: the temperature with its gradient, the velocity its fit gives at the
    // cell's own position, the eddy viscosity.
    struct ViscousPoint {
        double T, Tx, Ty, u, v, mu_t;
    };

    std::vector<std::pair<int, double>> samples_;
    std::function<Shear(int kc)> shear_;
    std::function<double(int cell)> eddy_;
    double eddy_heat_ = 0.0;
    std::vector<BandCell> band_;
    std::vector<int> band_of_;   // cell -> band index, -1 outside
    std::vector<Srd> srd_;
    std::vector<int> srd_of_, srd_count_;   // cell -> its small neighbourhood (-1: none); neighbourhoods a cell is in
    std::vector<double> srd_alpha_;         // a cell's weight in its own neighbourhood (1 unless others hold it)
    std::vector<int> srd_touched_, srd_slot_;   // the cells the redistribution changes, and cell -> its slot there (-1: none)
    std::vector<ImplicitCell> imp_;             // implicit_setup's cells
    bool imp_ready_ = false;
    // What the neighbourhoods give their cells: averages, limited slopes, the scalars' means per unit mass. Of the whole states (the slopes keep density and
    // pressure positive and see the wall's momentum), of a stage's change of them, or of the change of the scalars (two slots).
    enum class SrdOf { States, Change, Scalars };
    struct SrdLinear {
        std::vector<State> Q, gx, gy;
        std::vector<std::array<double, 2>> mean;
    };
    SrdLinear srd_states_, srd_change_, srd_scalars_;
    std::vector<State> srd_acc_;
    Field srd_D_, srd_DT_;   // the change of a stage (window cells, valid on the zone)
    std::array<double, 2> srd_place(int c) const;   // the centroid of a cell's own fluid
    void srd_linear(SrdOf of, const Field& U, const Field* scalars, const std::vector<char>& grad_on, const std::vector<char>& avg_on, SrdLinear& L) const;
    // sums[t] = what touched cell t takes from the neighbourhoods round it (cells `cell_on`), and of the scalars per unit mass
    void srd_sums(const SrdLinear& L, const Field& U, const Field* scalars, const std::vector<char>& cell_on, const std::vector<char>& grad_on, std::vector<State>& sums,
                  std::vector<std::array<double, 2>>& carried) const;
    void redistribute_change(const Field& start, const Held& keep, Field* scalars, const Field* start_scalars);
    int num_whole_ = 0;
    // Slivers (fluid fraction below kCutLinkFraction) linked to their partner as one control volume: per cell its master (-1: none),
    // the groups (master first), the master's fluid fraction with its slivers'.
    std::vector<int> link_;
    std::vector<std::vector<int>> link_groups_;
    std::vector<double> link_alpha_;
    std::vector<std::array<double, 6>> H_;   // per band cell: the quadratic fit's H of u then v (xx, xy, yy), zero for a linear fit
    int linear_ = 0;                         // use_viscous: walled band cells whose quadratic fit is ill-posed (they keep the linear one)
    // per band cell: the primitive state, its limited gradient (the convective face states) and its unlimited one (the viscous fluxes)
    std::vector<State> W_, gx_, gy_, ugx_, ugy_;
    std::vector<State> lo_, hi_;   // the range of the cell and its neighbours, for the limiter
    std::vector<ViscousPoint> vp_;
    std::vector<State> Rpre_, Rv_;   // the viscous pass: the band's residual before the viscous term, and its viscous fluxes
    std::vector<State> vface_;       // the viscous pass: per band cell and side (left, right, bottom, top) the flux of a face computed there,
    std::vector<char> vface_on_;     // and whether it is (work arrays, kept between the calls)
    std::vector<char> fo_;   // positivity_fallback: per band cell, its states are its cell value (empty: none)
    std::vector<char> active_;   // a rank's share: the band cells it fits (empty: all)
    CutGather gather_;
    bool poison_ = false;        // FENICE_CHECK_HALO: the inactive band cells' fits NaN
    bool on(int k) const { return active_.empty() || active_[static_cast<size_t>(k)]; }
    long long share_epoch_ = cut_next_share_epoch();
    // post_stage's work for `keep` (null: all): the touched cells (index in touched()), the neighbourhoods whose gradients it takes and
    // those whose averages it takes. srd_widen: the same for every cell of the neighbourhoods `grads` (the guard of a stage's change looks at them).
    void srd_closure(const Held& keep, std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const;
    void srd_widen(std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const;
    void srd_sources(const std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const;
    void srd_averages(const std::vector<char>& grad_on, std::vector<char>& avg_on) const;
    long long first_order_ = 0;
    State point_state(const State& W) const { return fluid_.prim_to_cons(W); }   // the conservative state at a point where the primitive value is W
    bool grad_ = false;
    int fallback_ = 0;   // band cells whose fluid neighbours do not span the plane: they keep the ghost-value stencil
    std::vector<int> zone_;
    Field Ug_;
    std::array<double, 3> loads_{};
    double power_ = 0.0;
    std::vector<State> conv_;

    void link_setup();
    void band_setup();
    void srd_setup();
    void sample_setup();
    void zone_setup();
};

// A moving body: the conservative remap of the states from the geometry `from` to `to` (the same window of `m`), U indexed by window cells.
// Every cell keeps its amount (fluid fraction x volume x state): a cell still fluid takes its amount over its new fluid volume; a cell the
// body covers gives its amount to its neighbour across its most wetted face (at `from`) that is fluid at `to` (else the most fluid diagonal
// neighbour); a cell the body uncovers is pooled with a donor, its neighbour across its most wetted face (at `to`) that was fluid at `from`
// (else the most fluid diagonal one): the donor and the cells it gives to share the state of their pooled amount over their pooled volume.
// `extra`: amounts added to cells first (the transpiration's convected part, the face exchanges of the step's swept volume); a cell without
// fluid at `to` that holds an amount gives it on like a covered cell. Mass, momentum and energy (with the extra amounts) are kept to
// roundoff; the cells whose fluid did not change and that receive nothing keep their bits. Throws if a covered cell has no receiver or an
// uncovered one no donor (the body travelled too far in a step). `orphans`: the swept volumes between two cells without fluid at `from` (no
// state of their own to carry): exchanged with the state of the giving cell's donor, else of the gaining cell's, before the covered cells give
// on (a uniform state then fills every pooled volume exactly); skipped when neither cell is fluid at `to` (the volume only passed through).
struct CutRemapCount {
    int changed = 0, covered = 0, uncovered = 0;
};
// A swept volume between two cells that had no fluid at `from`: `gain` takes `volume`, `give` loses it.
struct CutOrphanVolume {
    int gain = -1, give = -1;
    double volume = 0.0;
};
// Returns the numbers of cells whose fluid changed, of covered and of uncovered cells.
CutRemapCount cut_remap(const Mesh& m, const CutGeometry& from, const CutGeometry& to, Field& U,
                        const std::vector<std::pair<int, State>>* extra = nullptr, const std::vector<CutOrphanVolume>* orphans = nullptr);
struct CutGeometry3;
// The same on a 3-D uniform mesh (whole-mesh geometries): the six face neighbours first, then the others of the 3 x 3 x 3 block.
CutRemapCount cut_remap3(const Mesh& m, const CutGeometry3& from, const CutGeometry3& to, Field& U,
                         const std::vector<std::pair<int, State>>* extra = nullptr, const std::vector<CutOrphanVolume>* orphans = nullptr);

// The window of the 3-D mesh `m` round the box [lo, hi] (the body's bounding box): `m` with the window's cell counts (origin, spacing and
// extent kept) and its first cell and counts along x, y, z in `win`. The window keeps kCutWindowMargin cells beyond the body's cells; it spans
// the whole of z for a body extruded along z, and whenever it reaches a z side (so the wall's z images and the periodic seam are the mesh's).
Mesh cut_window3(const Mesh& m, const double* lo, const double* hi, bool extruded, std::array<int, 6>& win);

// The 3-D cut-cell wall (the operations of CutWall2 with a 3 x 3 x 3 block, on tables stored per zone cell), at the finest level of
// the mesh, on a window of a uniform mesh (cut_window3): cells and faces numbered like a Mesh of the window's size,
// every position the whole mesh's (the geometry's offsets added). Beyond a z side of the domain a stencil sees the periodic image of a cell
// or its mirror image (on a wall with w reversed), as the solver's ghost layers do; the x and y sides clip the stencils. The host loads the
// zone's states and receives the results through callbacks, as for CutWall2.
struct Band3;
class CutWall3 {
public:
    // Wall stress on the fluid (magnitude and signed x component), density and matching distance.
    struct WallSample {
        double tau = 0, tx = 0, rho = 0, h = 0;
        bool fallback = false;
    };
    // Equilibrium traction for stationary channel walls from the state w at wall distance h.
    static WallSample channel_sample(const State& w, double h, double mu, double cp, double pr);
    // Adiabatic equilibrium shear magnitude for a tangential speed at distance h, T = p/rho. Read from a table of the shooting
    // solve over the matching Reynolds number and the recovery ratio; solved directly outside the table's range.
    static double equilibrium_shear(double speed, double h, double rho, double T, double mu, double cp, double pr);
    // The same from the shooting solve itself (the table's source, and the reference of its test).
    static double equilibrium_shear_direct(double speed, double h, double rho, double T, double mu, double cp, double pr);
    // The wall's options, fixed for the life of the wall (as CutWall2::Options).
    struct Options {
        bool equilibrium = false;    // replace tangential traction with modeled shear
        bool viscous = false;        // no-slip adiabatic wall (use_viscous), else slip
        bool slide = false;          // viscous, with a wall model: as CutWall2::Options::slide, the shear is set_shear's
        double shock_blend = 0.2;    // the wall pressure's shock sensor
        double cx = 0.0, cy = 0.0;   // the point the body's moment is taken about
        bool sphere = false;         // a sphere (its exact curvature, 1 / radius); else a section extruded along z (curvature in the layer)
        double radius = 0.0;
        bool surface = false;        // a body given by its triangulated surface (the curvature from the turning of its normal)
        int domain[3] = {0, 0, 0};   // the cell counts of the mesh the window is cut from (its sides are the domain's)
        bool zper = false;           // periodic along z
        bool wall_lo = false, wall_hi = false;   // the z sides are walls (a mirror image's z velocity reversed)
        // the side (x-, x+, y-, y+, z-, z+) is a slip wall and the body a sphere or a surface at rest: the side is a plane of symmetry the body may reach
        // or be cut by, and the wall computes the viscous fluxes of its band's faces there, against the mirror image of the cell's own fit (y and z sides)
        bool mirror[6] = {};
        // of those a no-slip side that moves along x at set_road_speed (y sides, with viscous): the fits and the viscous fluxes there see the velocity reversed about the
        // side's, as its ghost cells hold it; the body, its small cells' neighbourhoods and the pressure still see a mirror
        bool road[6] = {};
        double load_pressure = 0.0;   // taken off the wall's pressure in the loads only (a surface that is open where a side of the domain cuts it)
        // a moving body (as CutWall2::Options::moving, round): the wall's velocity is the rigid velocity of the body's pose. `round` (a sphere,
        // or a circle extruded along z): its spin moves the wall along itself, only the translation along its normal; otherwise (a section
        // extruded along z that turns about z) the wall moves with the rigid velocity at the wall point. cz: the z of the point the moments
        // are taken about
        bool moving = false;
        bool round = true;
        double cz = 0.0;
    };
    // `body` gives the closest wall point and the curvature of an extruded section; the referenced objects must outlive the wall.
    CutWall3(const Mesh& wm, CutGeometry3 g, const ImmersedBoundary& body, const EOS& fluid, const RiemannSolver& riemann, const Options& opt);
    ~CutWall3();
    CutWall3(const CutWall3&) = delete;
    CutWall3& operator=(const CutWall3&) = delete;

    // The window mesh and the geometry on it.
    const Mesh& mesh() const { return m_; }
    const CutGeometry3& geometry() const;
    // The zone (window cells, ascending) and its states (states()[t] is the state of zone()[t]), loaded by the host.
    const std::vector<int>& zone() const;
    Field& states();
    // The link groups (window cells, master first), the cells post_stage changes besides the slivers, the band cells.
    const std::vector<std::vector<int>>& link_groups() const;
    std::vector<int> touched_cells() const;
    std::vector<int> band_cells() const;
    bool is_cut(int c) const;
    // The position of window cell c in zone() (throws outside it).
    int slot(int c) const;
    // True if the wall gives the states of its band's faces on this side of the domain (Face): the z sides, which an extruded body reaches, and planes of symmetry.
    bool gives_side(int side) const { return side >= 4 || opt_.mirror[side]; }

    // The callback types of CutWall2.
    using Held = CutWall2::Held;
    using FaceState = CutWall2::FaceState;
    using FaceFlux = CutWall2::FaceFlux;
    using CellWrite = CutWall2::CellWrite;
    using CellRead = CutWall2::CellRead;
    // The outer state of a side of the domain (Face) for an inner state (the side's ghost rule).
    using Ghost = std::function<State(int side, const State& inner)>;

    // Several ranks: the band cells a rank needs (per band cell, band_cells() order): those `held` holds, those that write a face state
    // into a window face `needed` asks for (their wetted faces and, on a z side, the seam twin or the ghost), the band cells across a
    // viscous face from a held one, and the masters of the slivers among them.
    std::vector<char> share_of(const Held& held, const std::function<bool(int face)>& needed) const;
    // A rank's share of the wall (empty `active`: the whole wall). reconstruct() then fits and limits only the active band cells, and
    // fluxes() / viscous() compute only the cut cells `held` holds; `gather` gives every rank the others' per-cut-cell results (wall
    // pressure, transpiration, traction, speed bounds), which are then summed in the cut cells' order: the same loads on every rank.
    // With FENICE_CHECK_HALO the fits of the inactive band cells are NaN.
    void set_share(std::vector<char> active, CutGather gather);
    // The band cells (band_cells() positions) of this rank's share, ascending (every one without a share), and their window cells: every
    // cell a `held` of fluxes() / viscous() / keep_residuals() holds is among them (share_of; checked with FENICE_CHECK_HALO).
    const std::vector<int>& share_band() const;
    std::vector<int> share_band_cells() const;
    void fit();
    // fit(), the limited gradients and the states of each band cell's sides of its wetted faces (window faces); a face on a z side of the
    // domain takes the fit's value too, with periodic z also its twin across the seam, otherwise the side's ghost on the outer side.
    // positivity_fallback: `first_order` per zone slot (as CutWall2::reconstruct, which takes it per cell); fits_made: fit() was called on these states
    void reconstruct(const FaceState& set_face_state, const Ghost& ghost, const std::vector<char>* first_order = nullptr, bool fits_made = false);
    void fluxes(bool reconstructed, const Held& held, const FaceFlux& face_flux, const CellWrite& set_R, double& S);
    void keep_residuals(const Held& held, const CellRead& R_of);
    // The point-implicit treatment of the small cells (as CutWall2::implicit_setup, ImplicitCell is the same type): per small cell with an own fit,
    // the own-cell diagonal of its three momentum residuals per unit density (fits' faces and wall by unit responses of the wall's own fit and
    // viscous pass, the faces the host's sweep keeps analytically), clamped to <= 0. An equilibrium wall model keeps the small cells explicit.
    using ImplicitCell = CutWall2::ImplicitCell;
    void implicit_setup(const NavierStokes& ns, const Held& held = nullptr);
    bool implicit_ready() const { return imp_ready_; }
    const std::vector<ImplicitCell>& implicit_cells() const { return imp_; }
    // Gives back what fit(), viscous() and the redistribution write for their own pass; the next one makes it again.
    void release_work();
    // The window faces the host's viscous pass leaves out (the wall computes them): the faces between two band cells and the closed faces,
    // with periodic z the two faces of the seam where the cell across it is a band cell too (with repetitions), and the faces on a plane of symmetry.
    std::vector<int> skipped_faces() const;
    // The band's viscous residual: the band's residual before the viscous term, plus `sweep` (the host's viscous residual of the cell over
    // the faces it keeps, per unit volume of the whole cell) over the fluid fraction, plus the fits' faces and the wall shear over the fluid
    // volume. Adds the wall shear to loads(); returns the cut cells' viscous time-step speed.
    double viscous(const NavierStokes& ns, const CellRead& sweep, const Held& held, const CellWrite& set_R,
                   std::vector<WallSample>* snapshot = nullptr);
    void link_residuals(const Held& held, const CellRead& residual_of, const CellWrite& set_R) const;
    // Options::slide, before viscous(): the wall shear of a cut cell (index in geometry().cut; force per unit wall area against the tangential velocity
    // `u` of the gas) and the eddy viscosity of a window cell, whose heat conductivity is heat_factor times it.
    struct Shear {
        double tau = 0.0;
        std::array<double, 3> u{};
    };
    void set_shear(std::function<Shear(int kc)> shear, std::function<double(int cell)> eddy, double heat_factor);
    // Options::slide: per cut cell the fluid cell its wall law reads and that cell's distance from the wall along the normal (as CutWall2::samples).
    const std::vector<std::pair<int, double>>& samples() const { return samples_; }
    // The speed along x of the sides of Options::road, for the passes that follow.
    void set_road_speed(double u) { road_speed_ = u; }
    // Reverses the velocity components of W that change sign where that is the cell's mirror image in a plane of symmetry; beyond a road
    // (its speed `road`) all of them, about the road's.
    void mirror_sample(int kc, State& W, double road) const;
    // The share of a cut cell's volume by which the time step divides what a shear does on it (1 where its neighbourhood takes the change).
    double speed_fraction(int cell) const;
    // The axes along which the sample of a cut cell's wall law is mirrored (bit a: axis a).
    unsigned char sample_mirror(int kc) const { return sample_flip_[static_cast<size_t>(kc)]; }
    // The table equilibrium_shear reads (WallTables.hpp), made at the first call.
    static const std::vector<double>& wall_ratios();
    // The gradient of the band fit (primitive variables, per axis) of a band cell after fit(), without limiter.
    std::array<State, 3> band_gradient(int cell) const;
    // True for a band cell whose fit this rank makes.
    bool fitted(int cell) const;
    // The centroid of a cell's fluid (a sliver: its master's).
    std::array<double, 3> position(int cell) const;
    // On states(): the small cells redistributed and a sliver's state its master's (post_stage), or every link group one state (the
    // volume average: a fresh start).
    // `keep` (a rank's share): only the cells it holds (window cells) are wanted; then only the neighbourhoods they need are computed (theirs,
    // and those whose averages their gradients read), each as without `keep`: the same bits for the kept cells, the others left as they were.
    // `scalars`: quantities per unit volume carried with the mass (two slots, by zone slot), `start` and `start_scalars` (by zone slot): the change of
    // the stage redistributed instead of the whole states, all as CutWall2::post_stage.
    void post_stage(const Held& keep = nullptr, Field* scalars = nullptr, const Field* start = nullptr, const Field* start_scalars = nullptr);
    // A rank's share (set_share): per zone slot, whether its state is read by what this rank computes with the share: the fits of the
    // active band cells and their wetted faces, the cut cells `held` holds, post_stage(`held`), and link_states() of the link groups
    // with a held cell. Every other slot's state may be anything (a rank fetches only these). Empty without a share.
    std::vector<char> needed_slots(const Held& held) const;
    // Changes with every set_share() of any wall (as CutWall2::share_epoch): a plan made from needed_slots holds while it is unchanged.
    long long share_epoch() const { return share_epoch_; }
    void link_states();

    // The force (x, y) and moment of the last pass, as CutWall2::loads.
    const std::array<double, 3>& loads() const { return loads_; }
    // A moving sphere: the force and moment of the fluid on the body (Fx, Fy, Fz, Mx, My, Mz about (cx, cy, cz)) from the last fluxes
    // (+ viscous) pass, the wall's power, and per cut cell (order of geometry().cut) the convected part of its transpiration (as CutWall2).
    const std::array<double, 6>& loads6() const { return loads6_; }
    double wall_power() const { return power_; }
    const std::vector<State>& wall_convected() const { return conv_; }
    size_t num_cut() const;
    size_t num_small() const;
    // The neighbourhoods of the last post_stage with `start` that redistributed the whole states (with `keep`: of those this rank computes).
    int num_whole() const { return num_whole_; }
    size_t num_band() const;
    int num_fallback() const;
    int num_linear() const;
    long long num_first_order() const { return first_order_; }   // positivity_fallback: as CutWall2::num_first_order

    struct Cut3;
    // The wall's tables and the fields of its last pass (src/CutWall3Data.hpp), and its options.
    const Cut3& data() const { return *c_; }
    const Options& options() const { return opt_; }

private:
    Mesh m_;
    const ImmersedBoundary& body_;
    const EOS& fluid_;
    const RiemannSolver& riemann_;
    Options opt_;
    std::unique_ptr<Cut3> c_;
    bool no_slip() const { return opt_.viscous && !opt_.slide; }   // the fits hold the gas at the wall
    std::vector<std::pair<int, double>> samples_;
    double road_speed_ = 0.0;
    std::vector<unsigned char> sample_flip_;   // the axes the sample is mirrored along (bit a: axis a)
    std::function<Shear(int kc)> shear_;
    std::function<double(int cell)> eddy_;
    double eddy_heat_ = 0.0;
    std::array<double, 3> loads_{};
    std::array<double, 6> loads6_{};
    double power_ = 0.0;
    std::vector<State> conv_;
    std::vector<char> fo_;   // positivity_fallback (as CutWall2)
    long long first_order_ = 0;
    std::vector<ImplicitCell> imp_;   // implicit_setup's cells
    bool imp_ready_ = false;
    std::vector<char> active_;   // a rank's share: the band cells it fits (empty: all)
    CutGather gather_;
    bool poison_ = false;        // FENICE_CHECK_HALO: the inactive band cells' fits NaN
    bool on(int kb) const { return active_.empty() || active_[static_cast<size_t>(kb)]; }
    std::vector<int> share_kb_;           // share_band() with a share
    mutable std::vector<int> all_kb_;     // share_band() without: 0 .. band size - 1
    void check_share(const Held& held) const;   // FENICE_CHECK_HALO: throws if `held` holds a band cell outside the share
    const std::vector<int>* pass_cut_ = nullptr;   // implicit_setup's passes: the cut cells (index in cut) viscous() takes; null: all
    bool mirrored(const Band3& b, int side) const;   // the face of the band cell on side `side` lies on a plane of symmetry (Options::mirror)
    int pair_above(int ka, int d) const;   // the band cell across band cell ka's open upper face of axis d (the periodic seam too), or -1
    long long share_epoch_ = cut_next_share_epoch();
    // post_stage's work and its parts, as in CutWall2 (cells by index in touched)
    enum class SrdOf { States, Change, Scalars };
    struct SrdLinear;
    void srd_closure(const Held& keep, std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const;
    void srd_widen(std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const;
    void srd_sources(const std::vector<char>& cell_on, std::vector<char>& grad_on, std::vector<char>& avg_on) const;
    void srd_averages(const std::vector<char>& grad_on, std::vector<char>& avg_on) const;
    void srd_linear(SrdOf of, const Field& U, const Field* scalars, const std::vector<char>& grad_on, const std::vector<char>& avg_on, SrdLinear& L) const;
    void srd_sums(const SrdLinear& L, const Field& U, const Field* scalars, const std::vector<char>& cell_on, const std::vector<char>& grad_on, std::vector<State>& sums,
                  std::vector<std::array<double, 2>>& carried) const;
    void redistribute_change(const Field& start, const Held& keep, Field* scalars, const Field* start_scalars);
    int num_whole_ = 0;
    State point_state(const State& W) const { return fluid_.prim_to_cons(W); }   // the conservative state at a point where the primitive value is W
    void setup();
    void rigid(const double* x, double* u) const;    // the body's rigid velocity at the point x
    void position(int kb, double* x) const;          // where band cell kb's average sits (absolute)
    State neighbour(const Band3& b, int e) const;
    State value(int kb, const double* off) const;
};

}  // namespace fv
