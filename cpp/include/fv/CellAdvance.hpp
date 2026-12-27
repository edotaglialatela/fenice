// Recursive subcycled time stepping of a CellMesh with flux replacement at the coarse-fine faces.
//
// Level l advances with dt_l = dt_0 / 2^l; before a level advances, the level above it (finer) does its two
// substeps, and registers its coarse-fine fluxes (see below). The coarse level reads the final fine state, except with
// fourth-order quadrature where it reads fine neighbours at its stage times. With reconstruction, the fine level reads
// coarse neighbours extrapolated to its stage times (see Extrap). First order holds the initial coarse state.
// The leaves of one level are one contiguous run
// of the leaf arrays and form one ODE system for TimeScheme::advance_fixed_dt.
//
// Flux replacement: every stage of a fine level computes the flux of its coarse-fine faces and adds
// (dt_fine / dt_coarse) * b_i * F_i to the face's register (b_i = TimeScheme::stage_weights).  The coarse cell
// then uses the registered time-average in every stage of its own advance, so what it loses through the face is
// exactly what the fine cells gained: conservation to roundoff for every explicit scheme.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "fv/CellFlux.hpp"
#include "fv/CellMesh.hpp"
#include "fv/CellParallel.hpp"
#include "fv/LeafHistory.hpp"
#include "fv/TimeScheme.hpp"

namespace fv {

// Subcycled time stepping of a CellMesh; see the file header.
class CellAdvance {
public:
    // The mesh, engine (built for this mesh) and scheme must outlive the object.  Explicit schemes only.
    CellAdvance(CellMesh& mesh, CellFluxEngine& engine, TimeScheme& scheme)
        : mesh_(mesh), engine_(engine), scheme_(scheme) {}

    // Advance the whole hierarchy by dt from time t (dt is never split unevenly: clamp it before the call);
    // returns the largest wave speed seen by the first stage of every level.
    double step(double dt, double t);
    // One step of a mesh that cannot refine (max_level 0), the CFL time step taken from the step's own first stage, as TimeScheme::step does
    // (step() above is given its dt: a hierarchy's comes from the wave speed of the step before). Returns the time step and the largest
    // wave speed of its stages, the same on every rank.
    StepResult step_cfl(double min_delta, double t, double t_max, double dt_max);
    // The residual of the state the next step_cfl() starts from, of the leaves this rank owns, and its wave speed over all ranks: the monitor
    // has just evaluated it, the first stage takes it (swapped in). The same bits, one residual less. Not with a moving wall.
    void offer_first_residual(Field& R, double s) {
        offer_R_.swap(R);
        offer_s_ = s;
        offered_ = true;
    }

    // Distributed run: set before the first step (after CellParallel::partition, which must be repeated after every
    // adapt). The recursion is the same on every rank: each level advances the owned leaves, the owners exchange the stage
    // states, and the fine owners send the registers before the coarse level advances.
    CellParallel* par = nullptr;
    // Test hook: false makes a coarse cell read the last computed flux of a coarse-fine face instead of the
    // register (the conservation test must then fail).
    bool flux_replacement = true;
    // positivity_fallback (opt-in): after each stage of a level the new state of the owned leaves is scanned with `admissible`; where
    // a leaf is not admissible, it joins the flagged set and the stage is repeated with first-order faces around the set (the face
    // kernels of CellFluxEngine), until no new leaf turns up (TimeScheme::kMaxRepairs). A repeated stage replaces its registers, it
    // does not add to them, so the flux replacement stays conservative. Without the call nothing is scanned.
    // A leaf flagged in its own stage repairs its same-level and boundary faces; a coarse-fine face is computed by the finer level
    // and enters the coarse leaf through the register, so it keeps the flux of the fine stage.
    void enable_positivity_fallback(std::function<bool(const State&)> admissible);
    long long positivity_repairs() const { return repairs_; }   // repeated passes, counted on every rank (the same number)
    long long positivity_flags() const { return flagged_; }     // leaves flagged over the run on this rank (owned leaves)
    ~CellAdvance();
    // Test hook, called before every stage residual with the level and the stage time set in the scheme.
    std::function<void(int level, double stage_time)> stage_hook;
    // A moving cut-cell wall (CellFluxEngine::cut_moving): called after every substep of the finest level, its new states in the mesh, with the
    // time at its end and its length (the host moves the body and calls CellFluxEngine::cut_move); the stages of the substep keep the wall's
    // records for it. The level's body forcing follows the call.
    std::function<void(double t_end, double dt)> finest_moved;

private:
    double advance(int level, double dt, double t);

    CellMesh& mesh_;
    CellFluxEngine& engine_;
    TimeScheme& scheme_;
    // per level: the state of the owned leaves being advanced and the work fields of the scheme (kept between the steps: a
    // level's fields keep their size, nothing is allocated or filled in a step)
    std::vector<Field> ul_;
    std::vector<std::array<Field, 5>> work_;
    // positivity_fallback
    StageGuard guard_;
    std::function<bool(const State&)> admissible_;
    bool repeat_ = false;     // the next residual call repeats the stage just scanned
    int cur_level_ = 0, cur_first_ = 0;   // the level a scheme's step is for and the leaf of the first entry of its fields
    Field reg_conv_, reg_visc_;   // the registers of the level before its current stage
    // Time at the jumps (with a reconstruction, CellFluxEngine::reconstructs): while the finer levels of level k advance, the leaves of level k they read hold
    // S + (tau - t) R, S the state at the start t of level k's step and R = (S - P) / (t - tp) its rate over its previous step (P the
    // state at that step's start tp, hist_), tau the time of the finer stage: the finer levels read their coarse neighbours at their own stage
    // times (a leaf whose extrapolated state is not admissible keeps S). Restored before level k advances. No history (first step,
    // a leaf a remesh has just made): the leaf keeps S. A checkpoint holds the history (time_history / set_time_history).
    struct Extrap {
        bool on = false;
        double t = 0.0, tp = 0.0;
        long long version = -1;
        int b = 0, n = 0;        // the owned leaves of the level
        std::vector<int> band;   // the leaves (offsets from b) the finer levels read; every owned leaf with a partition
        Field S, R;              // S: every owned leaf of the level; R: the band
        std::vector<int> finer;  // finer leaves read by this level, including halo copies (fourth-order quadrature)
        Field fine[2];           // their states at the start of each half-step
        Field T;                 // the SST model: rho k and rho omega with S; tau's hold the k and omega of S with the density at tau
    };
    std::vector<Extrap> ext_;
    double advance_own(int level, double dt, double t, Extrap* fine, StepResult* cfl = nullptr);
    double min_delta_ = 0.0, t_max_ = 0.0, dt_max_ = 0.0;   // step_cfl: the limits of the step
    Field offer_R_;
    double offer_s_ = 0.0;
    bool offered_ = false;
    bool halo_is_new_ = false;   // step_cfl: the last step left the halo of its result (no body changes it since)
    // P per level, every owned leaf (a checkpoint holds it, whatever the rank count); with ranks, CellParallel moves it with the leaves
    LeafHistory hist_;
    void size_levels();
    void extrapolate_coarser(int l, double tau);
    void time_band(int k, Extrap& X);
    void limit_turbulence();   // CellFluxEngine::sst_limit on every level

public:
    // Forget the rates of the coarse levels (the same on every rank).
    void reset_time_history() {
        for (LeafHistory::Level& h : hist_.level) h.have = false;
    }
    // Call after a remesh (and, with ranks, after the new partition): the history takes the order of the new leaves. A leaf that
    // stayed keeps its previous state; a new one has none and keeps S for one step.
    void follow_mesh();
    // The history of level l for a checkpoint: false without one; else the time tp of the start of its previous step and the state P
    // of its owned leaves then (in leaf order; rho = 0: none). With it a resume continues as the run that wrote the checkpoint, bit
    // for bit.
    bool time_history(int l, double& tp, const Field*& P);
    // A resume: the history of level l (P: one state per owned leaf of level l, in leaf order, at time tp).
    void set_time_history(int l, double tp, Field P);
    // Level l has none (its next step starts without a rate).
    void forget_time_history(int l);

private:
    long long repairs_ = 0, flagged_ = 0;
};

}   // namespace fv
