// Internal: the time steps of a uniform mesh on the graphics card, or on the CPU in its place (Device.hpp). The state lives there between the
// steps; whoever reads it on the CPU downloads it first. In double the result has the bits of CellAdvance::step_cfl.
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
    // What a run is made of. The referenced objects must outlive the DeviceFlow; the mesh keeps its leaves.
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
    };
    // `mixed`: the fluxes in single precision (the state, the differences of the fluxes and the update stay in double). They count the pressure
    // from Run::pressure, any number not above the pressures of the flow; the bits of a run depend on it.
    static std::unique_ptr<DeviceFlow> make(std::unique_ptr<Device> device, const Run& run, bool mixed);
    virtual ~DeviceFlow() = default;

    virtual void upload(const Field& U) = 0;
    virtual void download(Field& U) = 0;
    // One step of the scheme from time t (TimeScheme::step).
    virtual StepResult step(double min_delta, double t, double t_max, double dt_max) = 0;
    // Called before each stage with its time: the values given at the sides may depend on it.
    std::function<void(double stage_time)> before_stage;
};

}   // namespace fv
