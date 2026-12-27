#include "DeviceFlow.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fv/ViscousBound.hpp"

namespace fv {

namespace {

constexpr int kReduce = 256;   // numbers one item of LargestArgs looks at
constexpr int kMaxStages = 3;
constexpr int kLayers = 3;   // of ghost cells beyond a side: what the widest stencil reads

template <class K>
class Flow : public DeviceFlow {
    using Real = typename K::Number;

public:
    Flow(std::unique_ptr<Device> device, const Run& run) : dev_(std::move(device)), run_(run), gas_(K::Gas::counted_from(run.eos.gas_law(), sizeof(Real) == sizeof(double) ? 0.0 : run.pressure)) {
        side_gas_.law = detail::one_double::VEos(run.eos.gas_law());
        const CellMesh& m = run.mesh;
        g_.dim = m.dim;
        g_.cells = m.num_leaves();
        const size_t n = static_cast<size_t>(g_.cells), sides = static_cast<size_t>(m.sides());
        // the neighbours; beyond a side of the domain the ghost cells, in the order of the sums over a side (CellFluxEngine::side_averages)
        std::vector<int> neighbour(sides * n), side_cell;
        const std::vector<int>& codes = run.engine.neighbour_codes();
        const bool layers = run.muscl && run.sides.params().boundary_order == 2;
        const int plain_sides = CellFluxEngine::plain_sides(run.sides, run.riemann);
        std::vector<char> plain(plain_sides ? n : 0, 0);
        std::vector<int> averaged;
        for (size_t s = 0; s < sides; ++s) {
            std::vector<int> beside;
            for (size_t c = 0; c < n; ++c) {
                const int code = codes[sides * c + s];
                if (code >= g_.cells) throw std::logic_error("DeviceFlow: a refined mesh");
                neighbour[s * n + c] = code;
                if (code < 0) beside.push_back(static_cast<int>(c));
            }
            const auto position = [&](int c) {
                const size_t i = static_cast<size_t>(c);
                const int k = m.dim == 3 ? m.ck[i] : 0;
                return s < 2 ? std::make_pair(k, m.cj[i]) : (s < 4 ? std::make_pair(k, m.ci[i]) : std::make_pair(m.cj[i], m.ci[i]));
            };
            std::sort(beside.begin(), beside.end(), [&](int a, int b) { return position(a) < position(b); });
            const BCType type = run.sides.type(static_cast<Face>(s));
            g_.beside[s] = static_cast<int>(beside.size());
            g_.first_ghost[s] = g_.cells + static_cast<int>(side_cell.size());
            g_.layered[s] = layers && type != BCType::Periodic && type != BCType::NonReflecting;
            if (beside.empty()) continue;
            if (run.engine.averaged_side(static_cast<int>(s))) {
                averaged_.push_back({static_cast<int>(s), averaged.size(), beside.size()});
                averaged.insert(averaged.end(), beside.begin(), beside.end());
            }
            for (size_t k = 0; k < beside.size(); ++k) {
                neighbour[s * n + static_cast<size_t>(beside[k])] = g_.first_ghost[s] + static_cast<int>(k);
                if (plain_sides >> s & 1) plain[static_cast<size_t>(beside[k])] = 1;
            }
            for (int l = 0; l < kLayers; ++l) {
                side_cell.insert(side_cell.end(), beside.begin(), beside.end());
                if (l + 1 < kLayers)
                    for (int& c : beside) c = codes[sides * static_cast<size_t>(c) + (s ^ 1)];
            }
        }
        ghosts_ = static_cast<int>(side_cell.size());
        stride_ = static_cast<long long>(n + side_cell.size());
        g_.neighbour = put(neighbour);
        g_.side_cell = put(side_cell);
        plain_ = put(plain);
        average_list_ = put(averaged);
        if (!averaged.empty()) {
            beside_.resize(averaged.size());
            average_states_ = dev_->array<double>(5 * averaged.size());
        }
        if (run.source) {
            std::vector<double> per_variable(5 * n);
            for (size_t c = 0; c < n; ++c)
                for (size_t q = 0; q < 5; ++q) per_variable[q * n + c] = (*run.source)[c][q];
            source_ = put(per_variable);
        }
        const size_t cells = static_cast<size_t>(stride_), dim = static_cast<size_t>(m.dim);
        h_[0] = m.dx(0);
        h_[1] = m.dy(0);
        h_[2] = m.dim == 3 ? m.dz(0) : 0.0;
        if (m.dim == 3) {
            area_[0] = h_[1] * h_[2];
            area_[1] = h_[0] * h_[2];
            area_[2] = h_[0] * h_[1];
        } else {
            area_[0] = h_[1];
            area_[1] = h_[0];
        }
        U_ = dev_->array<double>(5 * cells);
        if (run.type != TimeSchemeType::ExplicitEuler) V_ = dev_->array<double>(5 * cells);
        W_ = dev_->array<Real>(5 * cells);
        F_ = dev_->array<Real>(5 * dim * cells);
        speeds_ = (dim + (run.ns ? 1 : 0)) * cells;
        speed_ = dev_->array<Real>(speeds_);
        const std::vector<Real> zero(speeds_);   // (the entries no kernel writes)
        dev_->upload(speed_, zero.data(), speeds_ * sizeof(Real));
        size_t left = speeds_;
        while (left > 1) {
            left = (left + kReduce - 1) / kReduce;
            for (int k = 0; k < kMaxStages; ++k) largest_[k].push_back(dev_->array<Real>(left));
        }
        if (run.ns) {
            G_ = dev_->array<Real>(9 * cells);
            if (ghosts_) Uvisc_ = dev_->array<double>(5 * side_cell.size());
            if (sizeof(Real) == sizeof(double)) Fv_ = dev_->array<Real>(4 * dim * cells);
            k_cond_ = run.eos.transport_law().thermal_conductivity(run.ns->mu(), run.ns->prandtl());
            law_.mu = static_cast<Real>(run.ns->mu());
            law_.k_cond = static_cast<Real>(k_cond_);
        }
    }

    void upload(const Field& U) override {
        staging_.resize(5 * static_cast<size_t>(stride_));
        const int n = g_.cells;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = 0; c < n; ++c)
            for (int q = 0; q < 5; ++q) staging_[static_cast<size_t>(q * stride_ + c)] = U[static_cast<size_t>(c)][static_cast<size_t>(q)];
        dev_->upload(U_, staging_.data(), staging_.size() * sizeof(double));
        typename K::Primitives w{};
        w.U = U_;
        w.W = W_;
        w.stride = stride_;
        w.gas = run_.eos.gas_law();
        w.shift = run_.pressure;
        dev_->run(w, n);
    }
    void download(Field& U) override {
        staging_.resize(5 * static_cast<size_t>(stride_));
        dev_->download(staging_.data(), U_, staging_.size() * sizeof(double));
        const int n = g_.cells;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = 0; c < n; ++c)
            for (int q = 0; q < 5; ++q) U[static_cast<size_t>(c)][static_cast<size_t>(q)] = staging_[static_cast<size_t>(q * stride_ + c)];
    }

    StepResult step(double min_delta, double t, double t_max, double dt_max) override {
        fluxes(U_, t, 0);
        const double s = speed(0);
        const double dt = run_.scheme.step_size(s, min_delta, t, t_max, dt_max);
        if (run_.type == TimeSchemeType::ExplicitEuler) {
            update(U_, nullptr, 0.0, U_, 1.0, dt);
            return {dt, s};
        }
        update(V_, nullptr, 0.0, U_, 1.0, dt);
        fluxes(V_, t + dt, 1);
        if (run_.type == TimeSchemeType::SSPRK2) {
            update(U_, U_, 0.5, V_, 0.5, dt);
            return {dt, std::max(s, speed(1))};
        }
        update(V_, U_, 0.75, V_, 0.25, dt);
        fluxes(V_, t + 0.5 * dt, 2);
        update(U_, U_, 1.0 / 3.0, V_, 2.0 / 3.0, dt);
        return {dt, std::max(s, std::max(speed(1), speed(2)))};
    }

private:
    template <class T>
    T* put(const std::vector<T>& v) {
        if (v.empty()) return nullptr;
        T* const p = dev_->array<T>(v.size());
        dev_->upload(p, v.data(), v.size() * sizeof(T));
        return p;
    }

    // The ghost cells of the state U, from the rules of the sides as they are now.
    void ghosts(double* U) {
        if (!ghosts_) return;
        typename K::Ghost a{};
        if (!averaged_.empty()) {   // the sums over a side, in the order of the CPU (CellFluxEngine::side_averages)
            typename K::Beside b{};
            b.U = U;
            b.list = average_list_;
            b.to = average_states_;
            b.stride = stride_;
            dev_->run(b, static_cast<int>(beside_.size()));
            dev_->download(beside_.data(), average_states_, beside_.size() * sizeof(State));
            const BCParams& values = run_.sides.params();
            for (const Averaged& side : averaged_) {
                const State *const first = beside_.data() + side.first, *const last = first + side.count;
                const Face face = static_cast<Face>(side.side);
                if (run_.sides.type(face) == BCType::NonReflecting) {
                    BoundaryManager::NrbcMean mean;
                    for (const State* u = first; u != last; ++u) mean.add(run_.sides, face, *u, 1.0);
                    mean.finish();
                    a.motion[side.side] = mean;
                } else {
                    double sum = 0.0;
                    for (const State* u = first; u != last; ++u) sum += run_.eos.cons_to_prim(*u)[0];
                    a.u_target[side.side] = (values.rho_in * values.u_in) / std::max(sum / static_cast<double>(side.count), 1e-5);
                }
            }
        }
        a.cells = g_;
        a.rules = run_.sides.rules();
        for (int d = 0; d < 3; ++d) a.h[d] = h_[d];
        a.gas = side_gas_;
        a.shift = run_.pressure;
        a.U = U;
        a.Uvisc = Uvisc_;
        a.W = W_;
        a.stride = stride_;
        a.ghosts = ghosts_;
        a.conserved = !run_.muscl;
        dev_->run(a, ghosts_);
    }
    // The viscous fluxes of the faces on the sides.
    void side_fluxes(const double* U) {
        typename K::SideFlux a{};
        a.cells = g_;
        a.rules = run_.sides.rules();
        a.gas = side_gas_;
        a.U = U;
        a.G = G_;
        a.F = F_;
        a.Fv = Fv_;
        a.stride = stride_;
        for (int d = 0; d < 3; ++d) {
            a.h[d] = h_[d];
            a.area[d] = area_[d];
        }
        a.mu = run_.ns->mu();
        a.k_cond = k_cond_;
        dev_->run(a, ghosts_);
    }

    // The fluxes of the state U, whose primitives are at hand, and, started but not waited for, the largest speed of stage k.
    void fluxes(double* U, double stage_time, int k) {
        if (before_stage) before_stage(stage_time);
        ghosts(U);
        if (run_.ns) gradients(U);
        typename K::Flux f{};
        f.cells = g_;
        f.U = U;
        f.W = W_;
        f.stride = stride_;
        f.gas = gas_;
        f.blend = run_.riemann.shock_blend();
        f.states = FaceStates::Cells;
        if (run_.muscl) {
            f.limiter = run_.muscl->limiter();
            f.states = run_.muscl->scheme() == Reconstruction::Weno5 ? FaceStates::Weno5 : FaceStates::Muscl;
            f.weno_eps = run_.muscl->weno_eps();
        }
        f.plain = plain_;
        f.lowmach = run_.riemann.type() == RiemannType::LowMachHLLC;
        for (int d = 0; d < g_.dim; ++d) {
            f.axis = d;
            f.F = F_ + 5 * d * stride_;
            f.smax = speed_ + d * stride_;
            f.h = static_cast<Real>(h_[d]);
            f.area = static_cast<Real>(area_[d]);
            if (run_.ns) {
                f.G = G_;
                f.Fv = Fv_ ? Fv_ + 4 * d * stride_ : nullptr;
                f.law = law_;
            }
            dev_->run(f, g_.cells + g_.beside[2 * d]);
        }
        if (run_.ns && ghosts_) side_fluxes(U);
        size_t count = speeds_;
        const Real* from = speed_;
        for (Real* to : largest_[k]) {
            typename K::Largest r{};
            r.from = from;
            r.to = to;
            r.count = static_cast<long long>(count);
            count = (count + kReduce - 1) / kReduce;
            r.parts = static_cast<int>(count);
            dev_->run(r, r.parts);
            from = to;
        }
    }
    // The velocity gradients and the viscous bound of the time step of every cell, from the state U and its primitives.
    void gradients(const double* U) {
        typename K::Gradient a{};
        a.cells = g_;
        a.U = U;
        a.Ughost = Uvisc_;
        a.ghosts = ghosts_;
        a.W = W_;
        a.G = G_;
        a.speed = speed_ + g_.dim * stride_;
        a.stride = stride_;
        for (int d = 0; d < 3; ++d) a.two_h[d] = static_cast<Real>(2.0 * h_[d]);
        a.gas = gas_;
        a.mu = law_.mu;
        a.heat = static_cast<Real>(k_cond_ * (run_.eos.gamma - 1.0));
        const double length = g_.dim == 3 ? step_length_3d(h_[0], h_[1], h_[2]) : step_length_2d(h_[0], h_[1]);
        a.reach = static_cast<Real>(2.0 * length * (g_.dim == 3 ? inv_h2_3d(h_[0], h_[1], h_[2]) : inv_h2_2d(h_[0], h_[1])));
        dev_->run(a, g_.cells);
    }
    double speed(int k) {
        Real s = 0;
        dev_->download(&s, largest_[k].back(), sizeof s);
        return static_cast<double>(s);
    }
    // out = v + dt R of the fluxes at hand, or with u0 a u0 + b (v + dt R)
    void update(double* out, const double* u0, double a, const double* v, double b, double dt) {
        typename K::Update u{};
        u.cells = g_;
        u.F = F_;
        u.Fv = Fv_;
        u.u0 = u0;
        u.v = v;
        u.source = source_;
        u.out = out;
        u.W = W_;
        u.gas = run_.eos.gas_law();
        u.shift = run_.pressure;
        u.stride = stride_;
        u.a = a;
        u.b = b;
        u.dt = dt;
        for (int d = 0; d < 3; ++d) u.area[d] = area_[d];
        u.inv_volume = 1.0 / (g_.dim == 3 ? h_[0] * h_[1] * h_[2] : h_[0] * h_[1]);
        u.combine = u0 != nullptr;
        if (run_.body) {
            u.body = true;
            u.g[0] = run_.body->gx;
            u.g[1] = run_.body->gy;
            u.g[2] = run_.body->gz;
        }
        dev_->run(u, g_.cells);
    }

    std::unique_ptr<Device> dev_;
    const Run run_;
    CellTable g_{};
    long long stride_ = 0;   // leaves and ghost cells
    double h_[3] = {}, area_[3] = {};
    typename K::Law law_{};
    typename K::Gas gas_;
    typename K::GasOfSides side_gas_;
    int ghosts_ = 0;
    struct Averaged {   // a side with an average: its cells in average_list_
        int side;
        size_t first, count;
    };
    std::vector<Averaged> averaged_;
    Field beside_;
    int* average_list_ = nullptr;
    char* plain_ = nullptr;
    double k_cond_ = 0.0;
    double *U_ = nullptr, *V_ = nullptr, *source_ = nullptr, *Uvisc_ = nullptr, *average_states_ = nullptr;
    Real *W_ = nullptr, *F_ = nullptr, *speed_ = nullptr, *G_ = nullptr, *Fv_ = nullptr;
    size_t speeds_ = 0;
    std::vector<Real*> largest_[kMaxStages];   // the passes of the reduction, one number at the end
    std::vector<double> staging_;
};

}   // namespace

std::unique_ptr<DeviceFlow> DeviceFlow::make(std::unique_ptr<Device> device, const Run& run, bool mixed) {
    if (mixed) return std::make_unique<Flow<detail::one_single::FlowKernels>>(std::move(device), run);
    return std::make_unique<Flow<detail::one_double::FlowKernels>>(std::move(device), run);
}

}   // namespace fv
