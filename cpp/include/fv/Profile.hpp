// A coarse profile of an AMR run, off by default (FENICE_PROFILE=1 prints it at the end): the wall time of the time step, the output
// and each part of the remesh, one number per part and rank. Sections are timed once per step or per remesh, never per face or
// cell; a section nested in another (Fetch and the Share* parts in RemeshRebuild) is counted in both.
#pragma once

#include <chrono>
#include <cstdio>
#include <vector>

namespace fv {

// The timed sections of a run (FENICE_PROFILE=1).
enum class Section {
    Step,               // one uniform time step or one time step of all AMR levels (the recursion with subcycling)
    Output,             // the snapshot and checkpoint written at a save interval
    AmrStage,           // AMR (nested in Step): the stage state copied back and the stage time set
    AmrFluxes,          // AMR: the face fluxes of a level (convective and viscous)
    AmrTiles,           // AMR (nested in AmrFluxes): the search for the blocks of leaves the uniform sweeps take, after a remesh
    AmrPrepare,         // AMR (nested in AmrFluxes): the primitive state of the cells a level reads, the virtual cells
    AmrConvective,      // AMR (nested in AmrFluxes): reconstruction and Riemann solver on the faces of a level
    AmrDynamicModel,    // AMR (nested in AmrFluxes): the coefficients and similarity terms of the dynamic model (les_model = dmm1)
    AmrViscousCells,    // AMR (nested in AmrFluxes): the velocity gradients and temperature of the cells
    AmrViscousFaces,    // AMR (nested in AmrFluxes): the viscous face fluxes and the viscous time-step bound
    AmrSstCells,        // AMR (nested in AmrViscousCells): k, omega, the eddy viscosity and the sources of the cells
    AmrSstFaces,        // AMR (nested in AmrViscousFaces): the fluxes of k and omega and the time-step bound with the eddy viscosity
    AmrSstUpdate,       // AMR: k and omega advanced over a stage, limited and set beside the walls
    AmrRegisters,       // AMR: the flux registers of the coarse-fine faces
    AmrGather,          // AMR: the fluxes summed into the residual of the cells
    AmrForce,           // AMR: the body forcing / ghost fill before the first pass and after each level
    AmrExchange,        // AMR: the halo exchanges of an MPI run (stage, final, registers)
    AmrLoads,           // AMR: the residual and the load sum of a body driven by the flow, once per step
    Remesh,             // the whole remesh, with the wave-speed bound recomputed after it
    RemeshRegion,       // the region of the mesh the indicator reads, fetched with its state
    RemeshFlags,        // the indicator on the owned leaves and the exchange of the flags
    RemeshTopology,     // the adaptation of the topology (ripple, merges)
    RemeshMigrate,      // the state of the new leaves and their move to their owners
    RemeshRebuild,      // the share of the new mesh and its engine tables (contains the Share* parts)
    RemeshPartition,    // the partition, the localisation and the halo lists after the build
    Fetch,              // fetch_leaves: the leaves around a region asked from their owners
    FetchFrontier,      // fetch_leaves (nested in Fetch): the cells of each level asked about, sorted and merged
    FetchClassify,      // fetch_leaves: which of them are covered, local, or asked of an owner
    FetchExchange,      // fetch_leaves: the exchange of the asks and of the replies (includes waiting for the other ranks)
    FetchServe,         // fetch_leaves: finding the leaves asked of this rank
    FetchCollect,       // fetch_leaves: the replies and the local leaves taken in, the split cells, the partial mesh
    ShareRegion,        // the mask of the leaves a share keeps
    ShareMesh,          // the partial mesh built from the kept leaves
    ShareEngine,        // CellFluxEngine::build on the partial mesh
    SharePartition,     // partition_local: the owners, the splitters and the lists
    ShareLocalize,      // the re-indexing of the engine and the halo to the share
    Boundary,           // uniform mesh, one residual: the first-order face states of the sides
    Reconstruct,        // uniform mesh: the MUSCL / WENO face states
    Flux,               // uniform mesh: the Riemann solver on every face
    Divergence,         // uniform mesh: the flux balance of the cells
    Viscous,            // uniform mesh: the Navier-Stokes terms (gradients and viscous fluxes)
    PadCopy,            // uniform mesh: ghost entries of the padded state for the viscous terms
    PadCornerFix,       // uniform mesh: padded corner and MPI halo fixes
    ViscousConversion,  // uniform mesh, dynamic subgrid model: the padded primitive state
    ViscousSweep,       // uniform mesh: viscous residual calculation after conversion
    UpdateAxpy,         // time scheme: out = a + s * b
    UpdateSspCombine,   // time scheme: SSP-RK2 update
    UpdateSsp3Combine,  // time scheme: SSP-RK3 update
    IBMForcing,         // uniform mesh: immersed-boundary forcing of the input field
    BodyForce,          // uniform mesh: body force added to the residual
    Source,             // uniform mesh: source terms added to the residual
    Snapshot,           // uniform mesh: the VTK file of a save interval
    Checkpoint,         // uniform mesh: the .npz checkpoint
    CutResidual,        // the cut-cell wall's part of a residual (nested in the sections round it: the zone's states, the band's fits and
                        // face states, the cut cells' balances, the wall's viscous pass, the links; AMR: the finest level's cut pass)
    CutStage,           // the cut-cell wall after each stage: the small cells' redistribution and the links
    CutMove,            // a moving cut-cell wall: the geometry, the wall and its band built again at the new pose, the swept cells
    CutGather,          // adaptive mesh: the cut-cell wall's zone states gathered from their owners (nested in the sections above)
    kCount
};

// The name printed for a section.
const char* section_name(Section s);

// Whether FENICE_PROFILE is on (read once). When it is off, nothing below costs more than this test.
bool profile_enabled();

// Add `seconds` to a section (one call).
void profile_add(Section s, double seconds);

// Times its own scope into a section.
class ProfileScope {
public:
    explicit ProfileScope(Section s) : section_(s), on_(profile_enabled()) {
        if (on_) start_ = std::chrono::steady_clock::now();
    }
    ~ProfileScope() { stop(); }
    // Ends the section before the scope does (a second call, and the destructor after it, add nothing).
    void stop() {
        if (!on_) return;
        on_ = false;
        profile_add(section_, std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count());
    }
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;

private:
    Section section_;
    bool on_;
    std::chrono::steady_clock::time_point start_;
};

// The accumulated numbers of this rank, flat: seconds of every section, then the number of calls of every section
// (2 * kCount values), in the order of Section. Empty when the profile is off.
std::vector<double> profile_values();

// Print the profile of all ranks: `all` holds profile_values() of every rank one after the other (what an all-gather of them
// gives), `nranks` is their count. One line per section that ran: calls on rank 0, seconds min / max over the ranks.
void print_profile(std::FILE* out, const std::vector<double>& all, int nranks);

// Forget the numbers (the profile of a run starts after the setup).
void profile_reset();

}   // namespace fv
