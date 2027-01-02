// Internal: the time steps of a Cartesian mesh, uniform or refined, on the graphics card or on the CPU in its place (Device.hpp). The state lives
// there between the steps; whoever reads it on the CPU downloads it first. In double the result has the bits of CellAdvance.
#pragma once

#include <functional>
#include <memory>

#include "Device.hpp"
#include "fv/Boundaries.hpp"
#include "fv/CellFlux.hpp"
#include "fv/TimeScheme.hpp"

namespace fv {

class DeviceFlow {
public:
    // What a run is made of. The referenced objects must outlive the DeviceFlow; follow_mesh after a change of the leaves.
    struct Run {
        const CellMesh& mesh;
        const CellFluxEngine& engine;       // its neighbour codes
        const EOS& eos;
        const RiemannSolver& riemann;
        const MusclReconstruction* muscl;   // null: first order
        const BoundaryManager& sides;
        const NavierStokes* ns;             // null: inviscid
        const ConstantBodyForce* body;      // null: none
        const Field* source;                // steady source per leaf (null: none)
        const TimeScheme& scheme;
        TimeSchemeType type;
        double pressure = 0.0;
        const SstModel* sst = nullptr;      // with ns; the engine's tables are made (CellFluxEngine::sst_prepare)
    };
    // `mixed`: the fluxes in single precision (the state, the differences of the fluxes and the update stay in double). They count the pressure
    // from Run::pressure, any number not above the pressures of the flow; the bits of a run depend on it.
    static std::unique_ptr<DeviceFlow> make(std::unique_ptr<Device> device, const Run& run, bool mixed);
    virtual ~DeviceFlow() = default;

    virtual void upload(const Field& U) = 0;
    virtual void download(Field& U) = 0;
    // rho k and rho omega (CellMesh::T), with the SST model.
    virtual void upload_turbulence(const Field& T) = 0;
    virtual void download_turbulence(Field& T) = 0;
    // One step of the scheme from time t on a mesh of one level (TimeScheme::step).
    virtual StepResult step(double min_delta, double t, double t_max, double dt_max) = 0;
    // One step of length dt with subcycled levels (CellAdvance::step): the largest wave speed.
    virtual double advance(double dt, double t) = 0;
    // The end of a complete step with a body: its solid leaves made again (CellFluxEngine::solid_reset).
    virtual void solid_reset() = 0;
    // The largest wave speed of the state as it is (CellFluxEngine::wave_speed).
    virtual double wave_speed() = 0;
    // The mesh has other leaves and its engine is built for them: upload the state and the time history after it.
    virtual void follow_mesh() = 0;
    // The time history of level l (CellAdvance::time_history, set_time_history): the state of its leaves at the start of the step before, and
    // that time. False: the level has none.
    virtual bool history(int l, double& t, Field& P) = 0;
    virtual void set_history(int l, double t, const Field& P) = 0;
    // The memory of the device in bytes: what the arrays of the flow and those of a body's wall take, the most both took together, and the size of it all (0: not known);
    // and what the flow keeps in the computer's memory for want of room.
    struct Memory {
        size_t flow = 0, wall = 0, most = 0, capacity = 0, lent = 0;
    };
    virtual Memory memory() const = 0;
    // Called before each stage of each level with its time: the values given at the sides may depend on it.
    std::function<void(double stage_time)> before_stage;
};

}   // namespace fv
