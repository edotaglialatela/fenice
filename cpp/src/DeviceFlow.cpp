#include "DeviceFlow.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "DeviceTables.hpp"
#include "fv/ViscousBound.hpp"

namespace fv {

namespace {

constexpr int kReduce = 256;   // numbers one item of LargestArgs looks at

template <class K>
class Flow : public DeviceFlow {
    using Real = typename K::Number;
    static constexpr bool kMixed = sizeof(Real) != sizeof(double);

public:
    Flow(std::unique_ptr<Device> device, const Run& run) : dev_(std::move(device)), run_(run), gas_(K::Gas::counted_from(run.eos.gas_law(), kMixed ? run.pressure : 0.0)) {
        side_gas_.law = detail::one_double::VEos(run.eos.gas_law());
        if (run.ns) {
            k_cond_ = run.eos.transport_law().thermal_conductivity(run.ns->mu(), run.ns->prandtl());
            law_.mu = static_cast<Real>(run.ns->mu());
            law_.k_cond = static_cast<Real>(k_cond_);
        }
        weights_ = run.scheme.stage_weights();
        offsets_ = run.scheme.stage_offsets();
        follow_mesh();
    }

    void follow_mesh() override {
        const CellMesh& m = run_.mesh;
        const bool layers = run_.muscl && run_.sides.params().boundary_order == 2;
        t_.build(m, run_.engine, run_.sides, layers, CellFluxEngine::plain_sides(run_.sides, run_.riemann));
        const size_t n = static_cast<size_t>(t_.leaves), cells = static_cast<size_t>(t_.cells()), dim = static_cast<size_t>(m.dim), jumps = static_cast<size_t>(t_.jumps);
        stride_ = static_cast<long long>(cells);
        g_ = CellTable{};
        g_.dim = m.dim;
        g_.cells = t_.leaves;
        g_.jumps = t_.first_jump();
        g_.means = t_.first_mean();
        g_.ghosts = t_.first_ghost();
        g_.refined = t_.slots > 0;
        g_.neighbour = put(neighbour_, t_.neighbour);
        g_.stands_for = put(stands_for_, t_.stands_for);
        g_.fine = put(fine_, t_.fine);
        g_.ghost_kind = put(ghost_kind_, t_.ghost_kind);
        for (int s = 0; s < 6; ++s) g_.layered[s] = t_.layered[s];
        put(around_, t_.around);
        put(child_, t_.child);
        put(slot_of_, t_.slot_of);
        put(finer_, t_.finer);
        put(plain_, t_.plain);
        put(coarse_list_, t_.coarse_list);
        put(band_list_, t_.band_list);
        put(average_list_, t_.average_list);
        beside_.resize(t_.average_list.size());
        need(average_states_, 5 * beside_.size());
        if (run_.source) {
            staging_.resize(5 * n);
            double* const to = staging_.data();
#pragma omp parallel for schedule(static) if (t_.leaves >= kOmpMinWork)
            for (int c = 0; c < t_.leaves; ++c)
                for (size_t q = 0; q < 5; ++q) to[q * n + static_cast<size_t>(c)] = (*run_.source)[static_cast<size_t>(c)][q];
            need(source_, 5 * n);
            dev_->upload(source_.p, staging_.data(), 5 * n * sizeof(double));
        }
        sizes_.clear();
        for (int l = 0; l <= m.max_level; ++l) {
            Sizes z;
            z.h[0] = m.dx(l);
            z.h[1] = m.dy(l);
            z.h[2] = m.dim == 3 ? m.dz(l) : 0.0;
            if (m.dim == 3) {
                z.area[0] = z.h[1] * z.h[2];
                z.area[1] = z.h[0] * z.h[2];
                z.area[2] = z.h[0] * z.h[1];
            } else {
                z.area[0] = z.h[1];
                z.area[1] = z.h[0];
            }
            sizes_.push_back(z);
        }
        need(U_, 5 * cells);
        const bool history = run_.muscl && m.max_level > 0;
        if (weights_.size() > 1 || history) need(P_, 5 * cells);
        rates_ = history ? t_.level[static_cast<size_t>(t_.top)].first : 0;
        need(R_, 5 * static_cast<size_t>(rates_));
        need(W_, 5 * cells);
        need(F_, 5 * dim * cells);
        need(side_, run_.muscl ? 5 * jumps : 0);
        need(sum_, 5 * jumps);
        size_t speeds = 0;
        for (const DeviceTables::Level& L : t_.level) speeds = std::max(speeds, speeds_of(L));
        need(speed_, speeds);
        need(part_[0], speeds / kReduce + 1);
        need(part_[1], speeds / kReduce / kReduce + 1);
        need(part_[2], speeds / kReduce / kReduce / kReduce + 1);
        passes_ = std::max(weights_.size(), static_cast<size_t>(1) << (m.max_level + 1));
        need(largest_, passes_);
        if (run_.ns) {
            need(G_, 9 * cells);
            need(Uvisc_, 5 * static_cast<size_t>(t_.ghosts));
            if (!kMixed) {
                need(Fv_, 4 * dim * cells);
                need(sum_visc_, 4 * jumps);
            }
        }
        time_.assign(static_cast<size_t>(m.max_level) + 1, Time{});
        fresh_.assign(time_.size(), 0);
    }

    void upload(const Field& U) override {
        copy_in(U.data(), U_.p, 0, t_.leaves);
        typename K::Primitives w{};
        w.U = U_.p;
        w.W = W_.p;
        w.stride = stride_;
        w.gas = run_.eos.gas_law();
        w.shift = run_.pressure;
        dev_->run(w, t_.leaves);
    }
    void download(Field& U) override { copy_out(U_.p, U.data(), 0, t_.leaves); }

    bool history(int l, double& t, Field& P) override {
        const Time& x = time_[static_cast<size_t>(l)];
        if (!x.have) return false;
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        t = x.kept;
        P.resize(static_cast<size_t>(L.count));
        copy_out(P_.p, P.data(), L.first, L.count);
        return true;
    }
    void set_history(int l, double t, const Field& P) override {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        if (P.size() != static_cast<size_t>(L.count) || !P_.p) throw std::logic_error("DeviceFlow: the time history is not that of the level's leaves");
        copy_in(P.data(), P_.p, L.first, L.count);
        time_[static_cast<size_t>(l)] = {true, false, t};
    }

    StepResult step(double min_delta, double t, double t_max, double dt_max) override {
        StepResult r;
        const int stages = static_cast<int>(weights_.size());
        for (int st = 0; st < stages; ++st) {
            stage(0, stage_time(st, t, r.dt), true, true, static_cast<size_t>(st));
            if (st == 0) {
                r.s_max = speed(0, 1);
                r.dt = run_.scheme.step_size(r.s_max, min_delta, t, t_max, dt_max);
            }
            update(0, st, r.dt);
        }
        if (stages > 1) r.s_max = std::max(r.s_max, speed(1, static_cast<size_t>(stages) - 1));
        return r;
    }

    double advance(double dt, double t) override {
        pass_ = 0;
        advance(0, dt, t);
        return speed(0, pass_);
    }

    double wave_speed() override {
        side_averages();
        for (int l = static_cast<int>(t_.level.size()) - 1; l >= 0; --l) means(l);
        size_t k = 0;
        for (int l = 0; l < static_cast<int>(t_.level.size()); ++l)
            if (t_.level[static_cast<size_t>(l)].count > 0) {
                fluxes(l);
                largest(l, k++);
            }
        return speed(0, k);
    }

private:
    // Memory of the device that is kept from one mesh to the next while it is large enough.
    template <class T>
    struct Array {
        T* p = nullptr;
        size_t size = 0;
    };
    template <class T>
    void need(Array<T>& a, size_t n) {
        if (n <= a.size) return;
        const bool first = !a.p;
        if (a.p) {
            dev_->wait();
            dev_->release(a.p);
        }
        a = {};
        const size_t size = first ? n : n + n / 4;   // (a mesh that grows goes on growing)
        a.p = dev_->array<T>(size);
        a.size = size;
    }
    template <class T>
    T* put(Array<T>& a, const std::vector<T>& v) {
        if (v.empty()) return a.p;
        need(a, v.size());
        dev_->upload(a.p, v.data(), v.size() * sizeof(T));
        return a.p;
    }
    // The states of the leaves first .. first + count - 1, one after the other on the CPU, by variable on the device.
    void copy_in(const State* from, double* to, int first, int count) {
        const size_t n = static_cast<size_t>(count);
        staging_.resize(std::max(staging_.size(), 5 * n));
        double* const s = staging_.data();
#pragma omp parallel for schedule(static) if (count >= kOmpMinWork)
        for (int c = 0; c < count; ++c)
            for (size_t q = 0; q < 5; ++q) s[q * n + static_cast<size_t>(c)] = from[c][q];
        for (int q = 0; q < 5; ++q) dev_->upload(to + q * stride_ + first, s + static_cast<size_t>(q) * n, n * sizeof(double));
    }
    void copy_out(const double* from, State* to, int first, int count) {
        const size_t n = static_cast<size_t>(count);
        staging_.resize(std::max(staging_.size(), 5 * n));
        double* const s = staging_.data();
        for (int q = 0; q < 5; ++q) dev_->download(s + static_cast<size_t>(q) * n, from + q * stride_ + first, n * sizeof(double));
#pragma omp parallel for schedule(static) if (count >= kOmpMinWork)
        for (int c = 0; c < count; ++c)
            for (size_t q = 0; q < 5; ++q) to[c][q] = s[q * n + static_cast<size_t>(c)];
    }

    // The cells as a pass over level l sees them.
    CellTable cells_of(int l) const {
        CellTable g = g_;
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        g.first = L.first;
        g.count = L.count;
        for (int s = 0; s < 6; ++s) {
            g.beside[s] = L.beside[s];
            g.first_ghost[s] = L.side_ghost[s];
        }
        for (int d = 0; d < 3; ++d) {
            g.low_jump[d] = L.low_jump[d];
            g.low_jumps[d] = L.low_jumps[d];
        }
        return g;
    }
    static int faces_of(const DeviceTables::Level& L, int axis) { return L.count + L.beside[2 * axis] + L.low_jumps[axis]; }
    size_t speeds_of(const DeviceTables::Level& L) const {
        size_t n = run_.ns ? static_cast<size_t>(L.count) : 0;
        for (int d = 0; d < g_.dim; ++d) n += static_cast<size_t>(faces_of(L, d));
        return n;
    }

    double stage_time(int st, double t, double dt) const {   // (as TimeScheme::step sets it)
        const double o = offsets_[static_cast<size_t>(st)];
        return o == 0.0 ? t : (o == 1.0 ? t + dt : t + o * dt);
    }

    // CellAdvance::advance
    void advance(int l, double dt, double t) {
        const auto present = [&](int k) { return k < static_cast<int>(t_.level.size()) && t_.level[static_cast<size_t>(k)].count > 0; };
        Time& x = time_[static_cast<size_t>(l)];
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        if (l < t_.top) {
            if (run_.muscl && present(l)) {
                typename K::Keep a{};
                a.U = U_.p;
                a.P = P_.p;
                a.stride = stride_;
                a.rates = rates_;
                a.first = L.first;
                x.on = x.have && t > x.kept;
                if (x.on) {
                    a.R = R_.p;
                    a.per_time = 1.0 / (t - x.kept);
                }
                dev_->run(a, L.count);
                x.have = true;
                x.kept = t;
            } else {
                x.have = false;
            }
            fresh_[static_cast<size_t>(l) + 1] = 1;
            for (int sub = 0; sub < 2; ++sub) advance(l + 1, dt / 2, t + sub * (dt / 2));
            if (x.on) extrapolate(l, 0.0, false);   // back to the state at t
            x.on = false;
        } else {
            x.have = false;
        }
        if (!present(l)) return;
        for (int st = 0; st < static_cast<int>(weights_.size()); ++st) {
            const double tau = stage_time(st, t, dt);
            for (int k = 0; k < l; ++k)
                if (time_[static_cast<size_t>(k)].on) extrapolate(k, tau - time_[static_cast<size_t>(k)].kept, true);
            stage(l, tau, st == 0, st == 0, pass_);
            if (st == 0) ++pass_;
            if (l > 0) registers(l, 0.5 * weights_[static_cast<size_t>(st)]);
            update(l, st, dt);
        }
    }

    // The fluxes of a stage of level l, and (`ask`) the start of the search for the largest speed. `first`: the finer leaves have moved on.
    void stage(int l, double time, bool first, bool ask, size_t k) {
        if (before_stage) before_stage(time);
        side_averages();
        if (first) {
            int from = l;   // (with the levels between that have no leaves, whose means nobody has made)
            while (from + 1 < static_cast<int>(t_.level.size()) && t_.level[static_cast<size_t>(from) + 1].count == 0) ++from;
            for (; from >= l; --from) means(from);
        }
        if (l > 0) means(l - 1);
        if (l > 1 && run_.ns) means(l - 2);
        fluxes(l);
        if (ask) largest(l, k);
    }

    // The leaves of level l that finer levels read, `time` after the start of its step, or (`forward` false) at its start.
    void extrapolate(int l, double time, bool forward) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        typename K::Extrapolate a{};
        a.list = band_list_.p + L.first_band;
        a.P = P_.p;
        a.R = forward ? R_.p : nullptr;
        a.U = U_.p;
        a.W = W_.p;
        a.stride = stride_;
        a.rates = rates_;
        a.time = time;
        a.gas = run_.eos.gas_law();
        a.shift = run_.pressure;
        dev_->run(a, L.band);
    }

    // The averages of the sides that need one, over the leaves of every level (CellFluxEngine::side_averages).
    void side_averages() {
        if (t_.averaged.empty()) return;
        typename K::Beside b{};
        b.U = U_.p;
        b.list = average_list_.p;
        b.to = average_states_.p;
        b.stride = stride_;
        dev_->run(b, static_cast<int>(beside_.size()));
        dev_->download(beside_.data(), average_states_.p, beside_.size() * sizeof(State));
        const BCParams& values = run_.sides.params();
        for (const DeviceTables::Averaged& side : t_.averaged) {
            const Face face = static_cast<Face>(side.side);
            if (run_.sides.type(face) == BCType::NonReflecting) {
                BoundaryManager::NrbcMean mean;
                for (size_t k = side.first; k < side.first + side.count; ++k) mean.add(run_.sides, face, beside_[k], t_.average_weight[k]);
                mean.finish();
                motion_[side.side] = mean;
            } else {
                double sum = 0.0, count = 0.0;
                for (size_t k = side.first; k < side.first + side.count; ++k) {
                    sum += run_.eos.cons_to_prim(beside_[k])[0] * t_.average_weight[k];
                    count += t_.average_weight[k];
                }
                u_target_[side.side] = (values.rho_in * values.u_in) / std::max(sum / count, 1e-5);
            }
        }
    }

    // The mean cells of the size of level l.
    void means(int l) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        typename K::Mean a{};
        a.child = child_.p;
        a.count = t_.means;
        a.means = g_.means;
        a.first = L.first_mean;
        a.U = U_.p;
        a.W = W_.p;
        a.stride = stride_;
        a.gas = run_.eos.gas_law();
        a.shift = run_.pressure;
        a.dim = g_.dim;
        dev_->run(a, L.means);
    }

    // The jump cells of the leaves of level l, and with viscous terms of the coarser ones, for the gradients of the leaves across a jump.
    void jumps(int l) {
        const DeviceTables::Level &L = t_.level[static_cast<size_t>(l)], &from = l > 0 && run_.ns && L.slots > 0 ? t_.level[static_cast<size_t>(l) - 1] : L;
        const int count = L.first_slot + L.slots - from.first_slot;
        if (count == 0) return;
        typename K::Jump a{};
        a.cells = g_;
        a.around = around_.p;
        a.slots = t_.slots;
        a.first = from.first_slot;
        a.rules = run_.sides.rules();
        for (int s = 0; s < 6; ++s) a.u_target[s] = u_target_[s];
        a.gas = side_gas_;
        a.shift = run_.pressure;
        a.U = U_.p;
        a.W = W_.p;
        a.coarse_side = side_.p;
        a.stride = stride_;
        a.reconstruct = run_.muscl != nullptr;
        if (run_.muscl) {
            a.limiter = run_.muscl->limiter();
            a.weno = run_.muscl->scheme() == Reconstruction::Weno5;
            a.weno_eps = run_.muscl->weno_eps();
        }
        dev_->run(a, count);
    }

    // The ghost cells of the leaves of level l (and as above), from the rules of the sides as they are now.
    void ghosts(int l) {
        const DeviceTables::Level &L = t_.level[static_cast<size_t>(l)], &from = l > 0 && run_.ns && L.slots > 0 ? t_.level[static_cast<size_t>(l) - 1] : L;
        const int count = L.first_ghost + L.ghosts - from.first_ghost;
        if (count == 0) return;
        typename K::Ghost a{};
        a.cells = g_;
        a.rules = run_.sides.rules();
        for (int s = 0; s < 6; ++s) {
            a.motion[s] = motion_[s];
            a.u_target[s] = u_target_[s];
        }
        for (int d = 0; d < 3; ++d) a.h[d] = sizes_[static_cast<size_t>(l)].h[d];   // (of a coarser leaf only the viscous state is read)
        a.gas = side_gas_;
        a.shift = run_.pressure;
        a.U = U_.p;
        a.Uvisc = Uvisc_.p;
        a.W = W_.p;
        a.stride = stride_;
        a.count = t_.ghosts;
        a.first = from.first_ghost;
        a.conserved = !run_.muscl;
        dev_->run(a, count);
    }

    // The velocity gradients of the leaves of level l, or of the coarser leaves across its jumps; of its own leaves also the viscous bound of the
    // time step (to `speed`).
    void gradients(int l, bool across, Real* speed) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        const double* const h = sizes_[static_cast<size_t>(across ? l - 1 : l)].h;
        typename K::Gradient a{};
        a.cells = cells_of(l);
        a.list = across ? coarse_list_.p + L.first_coarse : nullptr;
        a.U = U_.p;
        a.Ughost = Uvisc_.p;
        a.ghosts = t_.ghosts;
        a.W = W_.p;
        a.G = G_.p;
        a.speed = speed;
        a.stride = stride_;
        for (int d = 0; d < 3; ++d) a.two_h[d] = static_cast<Real>(2.0 * h[d]);
        a.gas = gas_;
        a.mu = law_.mu;
        a.heat = static_cast<Real>(k_cond_ * (run_.eos.gamma - 1.0));
        const double length = g_.dim == 3 ? step_length_3d(h[0], h[1], h[2]) : step_length_2d(h[0], h[1]);
        a.reach = static_cast<Real>(2.0 * length * (g_.dim == 3 ? inv_h2_3d(h[0], h[1], h[2]) : inv_h2_2d(h[0], h[1])));
        dev_->run(a, across ? L.coarse : L.count);
    }

    // The viscous fluxes of the faces on the sides.
    void side_fluxes(int l) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        if (L.ghosts == 0) return;
        typename K::SideFlux a{};
        a.cells = g_;
        a.rules = run_.sides.rules();
        a.gas = side_gas_;
        a.U = U_.p;
        a.G = G_.p;
        a.F = F_.p;
        a.Fv = Fv_.p;
        a.stride = stride_;
        a.first = L.first_ghost;
        for (int d = 0; d < 3; ++d) {
            a.h[d] = sizes_[static_cast<size_t>(l)].h[d];
            a.area[d] = sizes_[static_cast<size_t>(l)].area[d];
        }
        a.mu = run_.ns->mu();
        a.k_cond = k_cond_;
        dev_->run(a, L.ghosts);
    }

    // The fluxes of the faces of level l and their speeds, from the state as it is.
    void fluxes(int l) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        const Sizes& z = sizes_[static_cast<size_t>(l)];
        jumps(l);
        ghosts(l);
        typename K::Flux f{};
        f.cells = cells_of(l);
        Real* speed = speed_.p;
        if (run_.ns) {
            gradients(l, false, speed);
            speed += L.count;
            if (L.coarse > 0) gradients(l, true, nullptr);
        }
        f.U = U_.p;
        f.W = W_.p;
        f.coarse_side = side_.p;
        f.stride = stride_;
        f.gas = gas_;
        f.blend = run_.riemann.shock_blend();
        f.states = FaceStates::Cells;
        if (run_.muscl) {
            f.limiter = run_.muscl->limiter();
            f.states = run_.muscl->scheme() == Reconstruction::Weno5 ? FaceStates::Weno5 : FaceStates::Muscl;
            f.weno_eps = run_.muscl->weno_eps();
        }
        f.plain = t_.plain.empty() ? nullptr : plain_.p;
        f.lowmach = run_.riemann.type() == RiemannType::LowMachHLLC;
        for (int d = 0; d < g_.dim; ++d) {
            f.axis = d;
            f.F = F_.p + 5 * d * stride_;
            f.smax = speed;
            f.h = static_cast<Real>(z.h[d]);
            // (first order: the coarse leaf's own velocities, at its centre)
            f.jump_h = run_.muscl || l == 0 ? f.h : static_cast<Real>(0.5 * (z.h[d] + sizes_[static_cast<size_t>(l) - 1].h[d]));
            f.area = static_cast<Real>(z.area[d]);
            if (run_.ns) {
                f.G = G_.p;
                f.Fv = Fv_.p ? Fv_.p + 4 * d * stride_ : nullptr;
                f.law = law_;
            }
            if (g_.refined) dev_->run(typename K::RefinedFlux{f}, faces_of(L, d));
            else dev_->run(f, faces_of(L, d));
            speed += faces_of(L, d);
        }
        if (run_.ns) side_fluxes(l);
    }

    // Starts the search for the largest speed of the fluxes just made, for speed(k, 1).
    void largest(int l, size_t k) {
        size_t count = speeds_of(t_.level[static_cast<size_t>(l)]);
        const Real* from = speed_.p;
        for (int part = 0; count > 1 || part == 0; ++part) {
            typename K::Largest r{};
            r.from = from;
            r.count = static_cast<long long>(count);
            count = (count + kReduce - 1) / kReduce;
            r.to = count == 1 ? largest_.p + k : part_[part].p;
            r.parts = static_cast<int>(count);
            dev_->run(r, r.parts);
            from = r.to;
        }
    }
    // The largest of the results first .. first + count - 1; waits for the device.
    double speed(size_t first, size_t count) {
        speeds_.resize(count);
        dev_->download(speeds_.data(), largest_.p + first, count * sizeof(Real));
        return count ? static_cast<double>(*std::max_element(speeds_.begin(), speeds_.end())) : 0.0;
    }

    // The fluxes of level l at its jumps, `weight` of them, into the sums of the coarser leaves.
    void registers(int l, double weight) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        typename K::Register a{};
        a.cells = g_;
        a.around = around_.p;
        a.slots = t_.slots;
        a.first = L.first_slot * t_.per_slot;
        a.F = F_.p;
        a.Fv = Fv_.p;
        a.sum = sum_.p;
        a.sum_visc = sum_visc_.p;
        a.stride = stride_;
        a.weight = weight;
        a.fresh = fresh_[static_cast<size_t>(l)] != 0;
        fresh_[static_cast<size_t>(l)] = 0;
        dev_->run(a, L.slots * t_.per_slot);
    }

    // The end of stage st of level l.
    void update(int l, int st, double dt) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        const Sizes& z = sizes_[static_cast<size_t>(l)];
        typename K::Update u{};
        u.cells = cells_of(l);
        u.F = F_.p;
        u.Fv = Fv_.p;
        u.U = U_.p;
        // one level alone: its first stage leaves the start of the step where it is and the new state goes to the other array
        const bool swap = weights_.size() > 1 && st == 0 && t_.level.size() == 1;
        u.to = swap ? P_.p : U_.p;
        u.u0 = weights_.size() > 1 && !swap ? P_.p : nullptr;
        u.source = run_.source ? source_.p : nullptr;
        u.W = W_.p;
        u.gas = run_.eos.gas_law();
        u.shift = run_.pressure;
        u.stride = stride_;
        u.combine = st > 0;
        if (st > 0) {
            u.a = run_.type == TimeSchemeType::SSPRK2 ? 0.5 : (st == 1 ? 0.75 : 1.0 / 3.0);
            u.b = run_.type == TimeSchemeType::SSPRK2 ? 0.5 : (st == 1 ? 0.25 : 2.0 / 3.0);
        }
        u.dt = dt;
        for (int d = 0; d < 3; ++d) u.area[d] = z.area[d];
        u.inv_volume = 1.0 / (g_.dim == 3 ? z.h[0] * z.h[1] * z.h[2] : z.h[0] * z.h[1]);
        if (run_.body) {
            u.body = true;
            u.g[0] = run_.body->gx;
            u.g[1] = run_.body->gy;
            u.g[2] = run_.body->gz;
        }
        if (static_cast<size_t>(l) + 1 < t_.level.size() && t_.level[static_cast<size_t>(l) + 1].slots > 0) {
            u.finer = finer_.p;
            u.slot_of = slot_of_.p;
            u.sum = sum_.p;
            u.sum_visc = sum_visc_.p;
            for (int d = 0; d < 3; ++d) u.fine_area[d] = sizes_[static_cast<size_t>(l) + 1].area[d];
        }
        if (u.finer) dev_->run(typename K::RefinedUpdate{u}, L.count);
        else dev_->run(u, L.count);
        if (swap) std::swap(U_, P_);
    }

    std::unique_ptr<Device> dev_;
    const Run run_;
    DeviceTables t_;
    CellTable g_{};          // without the numbers of a level
    long long stride_ = 0;   // of the arrays per cell: every cell of the tables
    struct Sizes {           // of the cells of a level
        double h[3] = {}, area[3] = {};
    };
    std::vector<Sizes> sizes_;
    std::vector<double> weights_, offsets_;
    struct Time {            // the time history of a level (CellAdvance::Extrap, LeafHistory)
        bool have = false;   // P_ holds the state of its leaves at the time `kept`, the start of its last step
        bool on = false;     // R_ holds the rates: its leaves follow the time of the finer levels
        double kept = 0.0;
    };
    std::vector<Time> time_;
    std::vector<char> fresh_;   // per level: its next fluxes begin the sums over its jumps
    size_t pass_ = 0, passes_ = 0;
    typename K::Law law_{};
    typename K::Gas gas_;
    typename K::GasOfSides side_gas_;
    double k_cond_ = 0.0;
    double u_target_[6] = {};
    SideMotion motion_[6];
    Field beside_;
    Array<int> neighbour_, stands_for_, fine_, around_, child_, slot_of_, coarse_list_, band_list_, average_list_;
    Array<unsigned char> ghost_kind_, finer_;
    Array<char> plain_;
    Array<double> U_, P_, R_, source_, Uvisc_, average_states_, sum_, sum_visc_;   // P_: the state at the start of a level's step
    long long rates_ = 0;    // of R_: the leaves coarser than the finest ones
    Array<Real> W_, F_, speed_, G_, Fv_, side_, part_[3], largest_;
    std::vector<Real> speeds_;
    std::vector<double> staging_;
};

}   // namespace

std::unique_ptr<DeviceFlow> DeviceFlow::make(std::unique_ptr<Device> device, const Run& run, bool mixed) {
    if (mixed) return std::make_unique<Flow<detail::one_single::FlowKernels>>(std::move(device), run);
    return std::make_unique<Flow<detail::one_double::FlowKernels>>(std::move(device), run);
}

}   // namespace fv
