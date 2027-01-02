#include "DeviceFlow.hpp"
#include "fv/Switches.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "DeviceTables.hpp"
#include "WallArrays.hpp"
#include "fv/CutCell.hpp"
#include "fv/Sst.hpp"
#include "fv/ViscousBound.hpp"

namespace fv {

namespace {

namespace one = detail::one_double;   // (the wall is computed in double whatever the precision)

constexpr int kReduce = 256;   // numbers one item of LargestArgs looks at

template <class K>
class Flow : public DeviceFlow {
    using Real = typename K::Number;
    static constexpr bool kMixed = sizeof(Real) != sizeof(double);

public:
    Flow(std::unique_ptr<Device> device, const Run& run) : dev_(std::move(device)), run_(run), gas_(K::Gas::counted_from(run.eos.gas_law(), kMixed ? run.pressure : 0.0)), body_(run.engine.has_body()) {
        side_gas_.law = detail::one_double::VEos(run.eos.gas_law());
        if (run.ns) {
            k_cond_ = run.eos.transport_law().thermal_conductivity(run.ns->mu(), run.ns->prandtl());
            law_.mu = static_cast<Real>(run.ns->mu());
            law_.k_cond = static_cast<Real>(k_cond_);
        }
        if (run.sst) {
            const SstModel& m = *run.sst;
            const auto law = run.eos.transport_law();
            turbulent_heat_ = law.thermal_conductivity(1.0, SstModel::kPrandtl);
            cp_ = law.thermal_conductivity(1.0, 1.0);
            sst_ = {m.mu, m.k_in, m.omega_in, SstModel::kBetaStar, SstModel::kA1, SstModel::kProductionLimit, SstModel::kMaxRatio, SstModel::kKappa, SstModel::kWallShare, {}, {}, {}, {}};
            for (int q = 0; q < 2; ++q) {
                sst_.sigma_k[q] = SstModel::kSigmaK[q];
                sst_.sigma_w[q] = SstModel::kSigmaW[q];
                sst_.beta[q] = SstModel::kBeta[q];
                sst_.gamma[q] = SstModel::gamma(q);
            }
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
        if (body_) follow_body();
        if (run_.sst) follow_turbulence();
        size_t speeds = 0;
        for (int l = 0; l <= m.max_level; ++l) speeds = std::max(speeds, speeds_of(l));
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

    Memory memory() const override {
        Memory m = memory_;
        m.capacity = dev_->capacity();
        return m;
    }

    void upload(const Field& U) override {
        copy_in(U.data(), U_.p, 0, t_.leaves);
        if (body_) return;   // (what the stencils see is made before each pass)
        typename K::Primitives w{};
        w.U = U_.p;
        w.W = W_.p;
        w.stride = stride_;
        w.gas = run_.eos.gas_law();
        w.shift = run_.pressure;
        dev_->run(w, t_.leaves);
    }
    void download(Field& U) override { copy_out(U_.p, U.data(), 0, t_.leaves); }
    void upload_turbulence(const Field& T) override { copy_in(T.data(), T_.p, 0, t_.leaves, 2); }
    void download_turbulence(Field& T) override { copy_out(T_.p, T.data(), 0, t_.leaves, 2); }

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
            end_of_stage(0, st, r.dt);
        }
        if (stages > 1) r.s_max = std::max(r.s_max, speed(1, static_cast<size_t>(stages) - 1));
        return r;
    }

    double advance(double dt, double t) override {
        pass_ = 0;
        force_all();
        advance(0, dt, t);
        return speed(0, pass_);
    }

    void solid_reset() override {
        if (!body_) return;
        fill_ghosts(U_.p, nullptr);
        typename K::Reset a{};
        a.list = deep_leaves_.p;
        a.U = U_.p;
        a.stride = stride_;
        const State deep = run_.engine.deep_solid_state();
        for (size_t q = 0; q < 5; ++q) a.state[q] = deep[q];
        dev_->run(a, deep_);
    }

    double wave_speed() override {
        force_all();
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
        bool of_wall = false;
        bool lent = false;   // in the computer's memory (lend_one)
    };
    // (`bytes` more, or less, for the wall or the flow)
    void count(bool wall, size_t more, size_t less) {
        size_t& part = wall ? memory_.wall : memory_.flow;
        part = part + more - less;
        memory_.most = std::max(memory_.most, memory_.flow + memory_.wall);
    }
    // What `make()` takes from the device, `bytes` of it. Where it has not enough, the states at the start of a step, which it reads least, go to the
    // computer's memory, and lose what they hold: only while the mesh is followed, after which the caller brings the states back. (Any other array there
    // makes the steps as slow as the CPU's; a uniform mesh swaps the two states, and pays more.) With none left: a DeviceMemoryError. Null if the array the memory is for, `wanted`, was the one to go.
    template <class Make>
    auto fitted(size_t bytes, const void* wanted, Make&& make) -> decltype(make()) {
        for (;;) {
            try {
                if (limit_ > 0.0 && static_cast<double>(memory_.flow + memory_.wall + bytes) > limit_) throw DeviceMemoryError("the run needs more than FENICE_GPU_MEMORY gives it");
                return make();
            } catch (const DeviceMemoryError&) {
                Array<double>* to_lend = nullptr;
                for (Array<double>* a : {&P_, &T0_})
                    if (!to_lend && !a->lent && (a->p || a == wanted)) to_lend = a;
                if (!to_lend) throw;
                to_lend->lent = true;
                if (to_lend == wanted) return {};
                const size_t size = to_lend->size;
                drop(*to_lend, false);
                hold(*to_lend, size);
            }
        }
    }
    // Gives the memory of an array back, on the device or (`lent`) the computer's.
    template <class T>
    void drop(Array<T>& a, bool lent) {
        if (!a.p) return;
        dev_->wait();
        dev_->release(a.p);
        if (lent) memory_.lent -= a.size * sizeof(T);
        else count(a.of_wall, 0, a.size * sizeof(T));
        a.p = nullptr;
        a.size = 0;
    }
    template <class T>
    void hold(Array<T>& a, size_t size) {
        if (!a.lent) a.p = fitted(size * sizeof(T), &a, [&] { return dev_->array<T>(size); });
        if (a.lent) a.p = static_cast<T*>(dev_->lend(size * sizeof(T)));
        a.size = size;
        if (a.lent) memory_.lent += size * sizeof(T);
        else count(a.of_wall, size * sizeof(T), 0);
    }
    template <class T>
    void need(Array<T>& a, size_t n) {
        if (n <= a.size) return;
        const bool first = !a.p;
        drop(a, a.lent);
        a.of_wall = wall_part_;
        hold(a, first || wall_part_ ? n : n + n / 16);   // (a mesh that grows goes on growing; the wall of a body at rest keeps its size)
    }
    template <class T>
    T* put(Array<T>& a, const std::vector<T>& v) {
        if (v.empty()) return a.p;
        need(a, v.size());
        dev_->upload(a.p, v.data(), v.size() * sizeof(T));
        return a.p;
    }
    // The states of the leaves first .. first + count - 1, one after the other on the CPU, by variable on the device.
    // `variables`: the first ones of a state.
    void copy_in(const State* from, double* to, int first, int count, size_t variables = 5) {
        const size_t n = static_cast<size_t>(count);
        staging_.resize(std::max(staging_.size(), 5 * n));
        double* const s = staging_.data();
#pragma omp parallel for schedule(static) if (count >= kOmpMinWork)
        for (int c = 0; c < count; ++c)
            for (size_t q = 0; q < variables; ++q) s[q * n + static_cast<size_t>(c)] = from[c][q];
        for (int q = 0; q < static_cast<int>(variables); ++q) dev_->upload(to + q * stride_ + first, s + static_cast<size_t>(q) * n, n * sizeof(double));
    }
    void copy_out(const double* from, State* to, int first, int count, size_t variables = 5) {
        const size_t n = static_cast<size_t>(count);
        staging_.resize(std::max(staging_.size(), 5 * n));
        double* const s = staging_.data();
        for (int q = 0; q < static_cast<int>(variables); ++q) dev_->download(s + static_cast<size_t>(q) * n, from + q * stride_ + first, n * sizeof(double));
#pragma omp parallel for schedule(static) if (count >= kOmpMinWork)
        for (int c = 0; c < count; ++c)
            for (size_t q = 0; q < variables; ++q) to[c][q] = s[q * n + static_cast<size_t>(c)];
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
    // (with the faces and the cells of the wall's band)
    size_t speeds_of(int l) const {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        size_t n = body_ && l == t_.top ? static_cast<size_t>(wall_faces_.count) + static_cast<size_t>(wall_.bands) : 0;
        n += run_.ns ? static_cast<size_t>(L.count) : 0;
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
                x.on = !body_ && x.have && t > x.kept;   // (with a body the finer levels read what the stencils saw at t)
                if (x.on) {
                    a.R = R_.p;
                    a.per_time = 1.0 / (t - x.kept);
                }
                dev_->run(a, L.count);
                if (run_.sst && x.on) turbulence_in_time(l, true);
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
            end_of_stage(l, st, dt);
        }
        if (body_) force(l);   // for the passes of the other levels
    }

    // The fluxes of a stage of level l, and (`ask`) the start of the search for the largest speed. `first`: the finer leaves have moved on.
    void stage(int l, double time, bool first, bool ask, size_t k) {
        if (before_stage) before_stage(time);
        if (body_ && (!first || t_.level.size() == 1)) force(l);   // (else it was forced at the end of the step before)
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
        if (run_.sst) turbulence_in_time(l, false);
    }

    // The averages of the sides that need one, over the leaves of every level (CellFluxEngine::side_averages).
    void side_averages() {
        if (t_.averaged.empty()) return;
        typename K::Beside b{};
        b.U = seen();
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
        a.U = seen();
        a.W = W_.p;
        a.stride = stride_;
        a.gas = run_.eos.gas_law();
        a.shift = run_.pressure;
        a.dim = g_.dim;
        if (!run_.sst) {
            dev_->run(a, L.means);
            return;
        }
        typename K::SstMean s{};
        s.flow = a;
        s.T = T_.p;
        s.values = values_.p;
        dev_->run(s, L.means);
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
        a.U = seen();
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
        a.U = seen();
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
        a.U = seen();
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
        a.body = body_ ? marks_.p : nullptr;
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
        a.U = seen();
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
        a.eddy = run_.sst ? eddy_.p : nullptr;
        a.turbulent_heat = turbulent_heat_;
        for (int s = 0; s < 6; ++s) a.slides[s] = slides(s);
        dev_->run(a, L.ghosts);
    }
    // With the SST model the flow slides along a no-slip side and a road, with the wall law (CellFluxEngine::sst_slides).
    bool slides(int side) const {
        if (!run_.sst || side >= 2 * g_.dim) return false;
        const BCType t = run_.sides.type(static_cast<Face>(side));
        return t == BCType::NoSlip || t == BCType::MovingWall;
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
            gradients(l, false, run_.sst ? nullptr : speed);
            if (L.coarse > 0) gradients(l, true, nullptr);
            if (body_ && l == t_.top) wall_fits();
            if (run_.sst) turbulence(l, speed);
            model_speed_ = speed;
            speed += L.count;
        } else if (body_ && l == t_.top) {
            wall_fits();
        }
        f.U = seen();
        f.W = W_.p;
        f.body = body_ || run_.sst ? marks_.p : nullptr;
        f.eddy = eddy_.p;
        f.turbulent_heat = static_cast<Real>(turbulent_heat_);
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
            for (int s = 0; s < 2; ++s) {
                f.closed[s] = closed_side(run_.sides.rules(), 2 * d + s);
                f.slides[s] = slides(2 * d + s);
            }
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
            if (run_.sst) dev_->run(typename K::TurbulentFlux{f}, faces_of(L, d));
            else if (body_ && g_.refined) dev_->run(typename K::WalledRefinedFlux{f}, faces_of(L, d));
            else if (body_) dev_->run(typename K::WalledFlux{f}, faces_of(L, d));
            else if (g_.refined) dev_->run(typename K::RefinedFlux{f}, faces_of(L, d));
            else dev_->run(f, faces_of(L, d));
            speed += faces_of(L, d);
        }
        if (run_.ns) side_fluxes(l);
        if (run_.sst) wall_law_fluxes(l);
        if (body_ && l == t_.top) wall_fluxes(l, speed);
        if (run_.sst) turbulent_fluxes(l);
    }

    // Starts the search for the largest speed of the fluxes just made, for speed(k, 1).
    void largest(int l, size_t k) {
        size_t count = speeds_of(l);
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
        if (run_.sst && (body_ || !side_first_.empty()) && std::find(speeds_.begin(), speeds_.end(), static_cast<Real>(kNoWallSpeed)) != speeds_.end())
            throw std::runtime_error("device = gpu: the flow at a wall has left the range of the wall law's table (Reynolds number of the sample below 1e7, recovery "
                                     "temperature at most twice its own): run it with device = cpu");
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
        if (!run_.sst) return;
        typename K::SstRegister s{};
        s.cells = g_;
        s.around = around_.p;
        s.slots = t_.slots;
        s.first = a.first;
        s.flux = sst_flux_.p;
        s.sum = sst_sum_.p;
        s.stride = stride_;
        s.weight = weight;
        s.fresh = a.fresh;
        dev_->run(s, L.slots * t_.per_slot);
    }

    // The end of stage st of level l: its new state, at the finest level round a body with the redistribution of the wall's small cells.
    void end_of_stage(int l, int st, double dt) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        // one level alone: its first stage leaves the start of the step where it is and the new state goes to the other array
        const bool swap = weights_.size() > 1 && st == 0 && t_.level.size() == 1;
        const typename K::Update u = update(l, st, dt, swap);
        if (run_.sst) advance_turbulence(l, u);
        if (!body_) {
            if (u.finer) dev_->run(typename K::RefinedUpdate{u}, L.count);
            else dev_->run(u, L.count);
        } else {
            typename K::WalledUpdate w{u};
            w.finer = finer_.p;
            w.leaf_in_body = marks_.p;
            w.seen = V_.p;
            const bool top = l == t_.top;
            if (top) redistribution(w, dt);
            dev_->run(w, L.count);
            if (top) {
                one::WallWriteArgs x{};
                x.t = wall_;
                x.f = fields_;
                x.leaf = wall_leaves_.p;
                x.U = u.to;
                x.u0 = u.combine ? u.u0 : nullptr;
                x.stride = stride_;
                x.a = u.a;
                x.b = u.b;
                dev_->run(x, wall_.writes);
            }
        }
        if (run_.sst && body_ && l == t_.top) redistribute_turbulence(u);
        if (swap) std::swap(U_, P_);
        if (run_.sst) limit_turbulence(l);
    }
    typename K::Update update(int l, int st, double dt, bool swap) const {
        const Sizes& z = sizes_[static_cast<size_t>(l)];
        typename K::Update u{};
        u.cells = cells_of(l);
        u.F = F_.p;
        u.Fv = Fv_.p;
        u.U = U_.p;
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
        return u;
    }

    // ---- the k-omega SST model (CellSst.cpp) ----

    // Its arrays and tables for the leaves of the mesh.
    void follow_turbulence() {
        const size_t n = static_cast<size_t>(t_.leaves), cells = static_cast<size_t>(t_.cells()), dim = static_cast<size_t>(g_.dim), jumps = static_cast<size_t>(t_.jumps);
        need(T_, 2 * cells);
        need(T0_, 2 * cells);
        need(values_, 2 * cells);
        need(eddy_, 3 * cells);
        need(rate_, 4 * n);
        need(sst_flux_, 2 * dim * cells);
        need(sst_side_, 2 * jumps);
        need(sst_sum_, 2 * jumps);
        const CellFluxEngine::SstTables tables = run_.engine.sst_tables(run_.mesh);
        std::vector<Real> away_from_walls(tables.distance->size());
        std::transform(tables.distance->begin(), tables.distance->end(), away_from_walls.begin(), [](double d) { return static_cast<Real>(d); });
        put(distance_, away_from_walls);
        follow_sides(tables);
        if (!body_) {
            put(marks_, std::vector<unsigned char>(n, 0));
            return;
        }
        const WallTable& t = arrays_->table;
        if (!t.wall_law) throw std::logic_error("DeviceFlow: the SST model needs a wall with the option slide");
        const size_t bands = static_cast<size_t>(t.bands);
        need_ratios();
        const WallPart part(*this);
        need(law_of_wall_, 5 * bands);
        need(band_eddy_, bands);
        need(band_rate_, 3 * bands);
        need(sst_moved_, 2 * static_cast<size_t>(t.zone));
        need(sst_start_, 2 * static_cast<size_t>(t.zone));
        const size_t smalls = static_cast<size_t>(t.smalls);
        shared_.start = sst_start_.p;
        shared_.moved = sst_moved_.p;
        shared_.mean = room(sst_mean_, 2 * smalls);
        shared_.average = room(sst_average_, 2 * smalls);
        shared_.incline = room(sst_incline_, 6 * smalls);
        std::vector<int> leaf, cut, left, right, face;
        std::vector<double> away, wet, across;
        std::vector<unsigned char> axis, road;
        for (const auto& w : tables.beside) {
            const int k = arrays_->band_of_cut[static_cast<size_t>(w.cut)];
            if (k < 0) throw std::logic_error("DeviceFlow: a cut cell outside the wall's band");
            leaf.push_back(w.leaf);
            cut.push_back(k);
            away.push_back(w.distance);
            road.push_back(w.road ? 1 : 0);
        }
        const std::vector<int>& leaf_of = run_.engine.wall_leaves();
        std::vector<int> band_at(leaf_of.size(), -1);   // of a cell of the wall's window
        for (size_t k = 0; k < bands; ++k) band_at[static_cast<size_t>(arrays_->cells[static_cast<size_t>(t.cell[k])])] = static_cast<int>(k);
        for (const auto& f : tables.faces) {
            const size_t cell = static_cast<size_t>(f.index / 6), s = static_cast<size_t>(f.index % 6);
            const int k = band_at[cell], c = leaf_of[cell], other = t_.neighbour[s * n + static_cast<size_t>(c)];
            if (k < 0) throw std::logic_error("DeviceFlow: a face of the wall's band without a cell of it");
            left.push_back(s & 1 ? c : other);
            right.push_back(s & 1 ? other : c);
            face.push_back(std::max(wall_of_host_[s * bands + static_cast<size_t>(k)], -1));
            axis.push_back(static_cast<unsigned char>(s / 2));
            wet.push_back(f.wet);
            across.push_back(f.h);
        }
        std::vector<int> sample(bands, -1);
        for (size_t k = 0; k < bands; ++k) {
            if (!t.is_cut[k] || arrays_->sample[k] < 0) continue;   // (a wall without area: no shear)
            sample[k] = leaf_of[static_cast<size_t>(arrays_->sample[k])];
            if (sample[k] < 0) throw std::logic_error("DeviceFlow: the wall law of a cut cell reads no leaf");
        }
        put(sample_leaf_, sample);
        near_ = static_cast<int>(leaf.size());
        put(near_leaf_, leaf);
        put(near_cut_, cut);
        put(near_distance_, away);
        put(near_road_, road);
        band_faces_ = static_cast<int>(left.size());
        put(band_left_, left);
        put(band_right_, right);
        put(band_face_, face);
        put(band_axis_, axis);
        put(band_wet_, wet);
        put(band_across_, across);
    }

    void need_ratios() {
        if (!ratios_.p) put(ratios_, CutWall3::wall_ratios());
    }
    // The leaves at the sides with the wall law. side_first_: per level the first of them, then their number (empty: no such side).
    void follow_sides(const CellFluxEngine::SstTables& tables) {
        side_first_.clear();
        if (tables.sides.empty()) return;
        need_ratios();
        std::vector<int> leaf, side, from, n, at;
        std::vector<double> height, distance, open, share;
        for (const auto& w : tables.sides) {
            leaf.push_back(w.leaf);
            side.push_back(w.side);
            from.push_back(w.from);
            n.push_back(w.n);
            at.insert(at.end(), w.at.begin(), w.at.end());
            height.push_back(w.height);
            distance.push_back(w.distance);
            open.push_back(w.open);
            share.push_back(w.share);
        }
        for (const DeviceTables::Level& L : t_.level) side_first_.push_back(static_cast<int>(std::lower_bound(leaf.begin(), leaf.end(), L.first) - leaf.begin()));
        side_first_.push_back(static_cast<int>(leaf.size()));
        put(side_leaf_, leaf);
        put(side_side_, side);
        put(side_from_, from);
        put(side_n_, n);
        put(side_at_, at);
        put(side_height_, height);
        put(side_distance_, distance);
        put(side_open_, open);
        put(side_share_, share);
        law_leaves_ = {side_leaf_.p, side_side_.p, side_from_.p, side_n_.p, side_at_.p, side_height_.p, side_distance_.p, static_cast<int>(leaf.size()), side_open_.p, side_share_.p};
    }
    int sides_of(int l) const { return side_first_.empty() ? 0 : side_first_[static_cast<size_t>(l) + 1] - side_first_[static_cast<size_t>(l)]; }
    typename K::SideWall side_wall(const double* U) const {
        typename K::SideWall w{};
        w.U = U;
        w.stride = stride_;
        w.gas = run_.eos.gas_law();
        w.mu = run_.ns->mu();
        w.cp = cp_;
        w.prandtl = run_.ns->prandtl();
        w.u_road = run_.sides.params().u_in;
        w.ratios = ratios_.p;
        for (int s = 0; s < 6; ++s) w.types[s] = run_.sides.type(static_cast<Face>(s));
        return w;
    }
    // The gradients of the leaves of level l beside such a side.
    void side_slopes(int l) {
        if (sides_of(l) == 0) return;
        typename K::SstSideSlope a{};
        a.cells = cells_of(l);
        a.t = law_leaves_;
        a.first = side_first_[static_cast<size_t>(l)];
        a.U = seen();
        a.G = G_.p;
        a.stride = stride_;
        for (int d = 0; d < 3; ++d) a.h[d] = sizes_[static_cast<size_t>(l)].h[d];
        dev_->run(a, sides_of(l));
    }
    // The shear at its faces, after all other fluxes of the sides.
    void wall_law_fluxes(int l) {
        if (sides_of(l) == 0) return;
        typename K::SstSideFlux a{};
        a.cells = cells_of(l);
        a.t = law_leaves_;
        a.wall = side_wall(seen());
        a.first = side_first_[static_cast<size_t>(l)];
        a.F = F_.p;
        a.Fv = Fv_.p;
        a.speed = model_speed_;
        a.stride = stride_;
        for (int d = 0; d < 3; ++d) a.area[d] = sizes_[static_cast<size_t>(l)].area[d];
        a.reach = reach(sizes_[static_cast<size_t>(l)].h);
        a.k_cond = k_cond_;
        a.gm1 = run_.eos.gamma - 1.0;
        dev_->run(a, sides_of(l));
    }

    // k and omega of level l in their range, and omega beside the sides and the body, for the state as it is (CellFluxEngine::sst_limit).
    void limit_turbulence(int l) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        typename K::SstLimit a{};
        a.U = U_.p;
        a.T = T_.p;
        a.stride = stride_;
        a.first = L.first;
        a.law = sst_;
        dev_->run(a, L.count);
        if (sides_of(l) > 0) {
            typename K::SstSideOmega s{};
            s.t = law_leaves_;
            s.wall = side_wall(U_.p);
            s.first = side_first_[static_cast<size_t>(l)];
            s.T = T_.p;
            s.law = sst_;
            dev_->run(s, sides_of(l));
        }
        if (!body_ || l != t_.top) return;
        wall_law(U_.p);
        typename K::SstNearWall w{};
        w.leaf = near_leaf_.p;
        w.cut = near_cut_.p;
        w.distance = near_distance_.p;
        w.road = near_road_.p;
        w.U = U_.p;
        w.shear = law_of_wall_.p;
        w.T = T_.p;
        w.stride = stride_;
        w.bands = wall_.bands;
        w.law = sst_;
        dev_->run(w, near_);
    }
    // The wall law of the cut cells from the states U.
    void wall_law(const double* U) {
        typename K::SstWallLaw a{};
        a.t = wall_;
        a.sample = sample_leaf_.p;
        a.U = U;
        a.stride = stride_;
        a.gas = run_.eos.gas_law();
        a.mu = run_.ns->mu();
        a.cp = cp_;
        a.prandtl = run_.ns->prandtl();
        a.ratios = ratios_.p;
        a.law = law_of_wall_.p;
        a.u_road = run_.sides.params().u_in;
        dev_->run(a, wall_.bands);
    }

    // T of the leaves of level l as finer levels read it: their state at the start of the step kept (`keep`), or following the density since then.
    void turbulence_in_time(int l, bool keep) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        typename K::SstExtrapolate a{};
        a.list = band_list_.p + L.first_band;
        a.U = U_.p;
        a.P = P_.p;
        a.T = T_.p;
        a.T0 = T0_.p;
        a.stride = stride_;
        a.first = L.first;
        a.keep = keep;
        dev_->run(a, keep ? L.count : L.band);
    }

    // The model for a pass over level l: k and omega of every cell its leaves see, the eddy viscosity, the sources, the speeds of the leaves.
    void turbulence(int l, Real* speed) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        for (int k = l; k >= std::max(l - 1, 0); --k) {
            typename K::SstValue a{};
            a.U = seen();
            a.T = T_.p;
            a.values = values_.p;
            a.body = marks_.p;
            a.stride = stride_;
            a.first = t_.level[static_cast<size_t>(k)].first;
            a.law = sst_;
            dev_->run(a, t_.level[static_cast<size_t>(k)].count);
        }
        const DeviceTables::Level& from = l > 0 && L.slots > 0 ? t_.level[static_cast<size_t>(l) - 1] : L;
        if (const int count = L.first_slot + L.slots - from.first_slot; count > 0) {
            typename K::SstJump a{};
            a.cells = g_;
            a.around = around_.p;
            a.slots = t_.slots;
            a.first = from.first_slot;
            a.U = seen();
            a.T = T_.p;
            a.values = values_.p;
            a.coarse_side = sst_side_.p;
            a.stride = stride_;
            a.reconstruct = run_.muscl != nullptr;
            if (run_.muscl) a.limiter = run_.muscl->limiter();
            dev_->run(a, count);
        }
        side_slopes(l);
        if (L.coarse > 0) side_slopes(l - 1);
        const bool wall = body_ && l == t_.top;
        if (wall) {
            typename K::SstBandSlope a{};
            a.t = wall_;
            a.slope = fields_.slope;
            a.leaf = wall_leaves_.p;
            a.G = G_.p;
            a.stride = stride_;
            dev_->run(a, wall_.bands);
        }
        typename K::SstCell a{};
        a.cells = cells_of(l);
        a.values = values_.p;
        a.W = W_.p;
        a.G = G_.p;
        a.distance = distance_.p;
        a.eddy = eddy_.p;
        a.stride = stride_;
        a.gas = gas_;
        a.k_cond = static_cast<Real>(k_cond_);
        a.turbulent_heat = static_cast<Real>(turbulent_heat_);
        a.gm1 = static_cast<Real>(run_.eos.gamma - 1.0);
        for (int s = 0; s < 2 * g_.dim; ++s) a.types[s] = run_.sides.type(static_cast<Face>(s));
        a.body = marks_.p;
        a.law = sst_;
        for (const bool across : {true, false}) {
            if (across && L.coarse == 0) continue;
            const double* const h = sizes_[static_cast<size_t>(across ? l - 1 : l)].h;
            for (int d = 0; d < 3; ++d) a.two_h[d] = static_cast<Real>(2.0 * h[d]);
            a.reach = static_cast<Real>(reach(h));
            a.list = across ? coarse_list_.p + L.first_coarse : nullptr;
            a.rate = across ? nullptr : rate_.p;
            a.speed = across ? nullptr : speed;
            dev_->run(a, across ? L.coarse : L.count);
        }
        if (wall) {
            typename K::SstBandEddy e{};
            e.t = wall_;
            e.leaf = wall_leaves_.p;
            e.eddy = eddy_.p;
            e.to = band_eddy_.p;
            dev_->run(e, wall_.bands);
        }
    }
    // 2 L sum(1/h^2) of a cell (viscous_speed_bound).
    double reach(const double* h) const {
        return g_.dim == 3 ? 2.0 * step_length_3d(h[0], h[1], h[2]) * inv_h2_3d(h[0], h[1], h[2]) : 2.0 * step_length_2d(h[0], h[1]) * inv_h2_2d(h[0], h[1]);
    }

    // The fluxes of rho k and rho omega of level l, after those of the flow.
    void turbulent_fluxes(int l) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        const Sizes& z = sizes_[static_cast<size_t>(l)];
        typename K::SstFlux a{};
        a.cells = cells_of(l);
        a.values = values_.p;
        a.coarse_side = sst_side_.p;
        a.eddy = eddy_.p;
        a.stride = stride_;
        a.reconstruct = run_.muscl != nullptr;
        if (run_.muscl) a.limiter = run_.muscl->limiter();
        a.body = marks_.p;
        a.k_in = static_cast<Real>(sst_.k_in);
        a.omega_in = static_cast<Real>(sst_.omega_in);
        for (int d = 0; d < g_.dim; ++d) {
            a.axis = d;
            a.mass = F_.p + 5 * d * stride_;
            a.to = sst_flux_.p + 2 * d * stride_;
            a.h = static_cast<Real>(z.h[d]);
            a.area = static_cast<Real>(z.area[d]);
            for (int s = 0; s < 2; ++s) a.types[s] = run_.sides.type(static_cast<Face>(2 * d + s));
            dev_->run(a, faces_of(L, d));
        }
        if (!body_ || l != t_.top) return;
        typename K::SstBandFlux b{};
        b.cells = a.cells;
        b.left = band_left_.p;
        b.right = band_right_.p;
        b.face = band_face_.p;
        b.axis = band_axis_.p;
        b.wet = band_wet_.p;
        b.across = band_across_.p;
        b.values = values_.p;
        b.eddy = eddy_.p;
        b.F = F_.p;
        b.made = wall_made_.p;
        b.made_count = wall_faces_.count;
        b.to = sst_flux_.p;
        b.stride = stride_;
        for (int d = 0; d < 3; ++d) b.area[d] = z.area[d];
        b.limiter = a.limiter;
        b.reconstruct = a.reconstruct;
        b.body = marks_.p;
        dev_->run(b, band_faces_);
        typename K::SstBandRate r{};
        r.t = wall_;
        r.leaf = wall_leaves_.p;
        r.neighbour = neighbour_.p;
        r.flux = sst_flux_.p;
        r.density = fields_.rate;
        r.to = band_rate_.p;
        r.stride = stride_;
        r.leaves = t_.leaves;
        r.volume = z.h[0] * z.h[1] * z.h[2];
        dev_->run(r, wall_.bands);
    }

    // The end of a stage of level l, `u` that of the flow, which comes after it.
    void advance_turbulence(int l, const typename K::Update& u) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        typename K::SstUpdate a{};
        static_cast<typename K::Update&>(a) = u;
        if (!u.combine) {
            a.a = 0.0;
            a.b = 1.0;
        }
        a.finer = finer_.p;
        a.leaf_in_body = marks_.p;
        a.seen = seen();
        a.flux = sst_flux_.p;
        a.rate = rate_.p;
        a.sum_flux = sst_sum_.p;
        a.T = T_.p;
        a.T0 = T0_.p;
        if (body_ && l == t_.top) {
            typename K::SstWallStep s{};
            s.t = wall_;
            s.leaf = wall_leaves_.p;
            s.balance = band_rate_.p;
            s.T = T_.p;
            s.seen = V_.p;
            s.rate = rate_.p;
            s.start = sst_start_.p;
            s.moved = sst_moved_.p;
            s.stride = stride_;
            s.leaves = t_.leaves;
            s.dt = u.dt;
            dev_->run(s, wall_.bands);
            typename K::SstBeside o{};
            static_cast<typename K::SstUpdate&>(o) = a;
            o.list = outer_.p;
            o.leaf = wall_leaves_.p;
            o.start = sst_start_.p;
            o.moved = sst_moved_.p;
            o.zone = wall_.zone;
            dev_->run(o, static_cast<int>(arrays_->outer.size()));
        }
        dev_->run(a, L.count);
    }
    // The cells of the wall after redistribution() of the flow.
    void redistribute_turbulence(const typename K::Update& u) {
        typename K::SstWallAverage a{};
        a.t = wall_;
        a.f = shared_;
        a.density = fields_.moved;
        dev_->run(a, wall_.smalls);
        typename K::SstWallIncline g{};
        g.t = wall_;
        g.f = shared_;
        dev_->run(g, wall_.smalls);
        typename K::SstWallWrite w{};
        w.t = wall_;
        w.f = fields_;
        w.leaf = wall_leaves_.p;
        w.share = shared_;
        w.T0 = T0_.p;
        w.T = T_.p;
        w.stride = stride_;
        w.a = u.combine ? u.a : 0.0;
        w.b = u.combine ? u.b : 1.0;
        dev_->run(w, wall_.writes);
    }

    // ---- a body at rest ----

    // What the stencils read: with a body its solid leaves are at rest or hold ghost values.
    double* seen() const { return body_ ? V_.p : U_.p; }

    // The tables of the body and its wall for the leaves of the mesh.
    void follow_body() {
        const CellFluxEngine& engine = run_.engine;
        const size_t n = static_cast<size_t>(t_.leaves);
        need(V_, 5 * static_cast<size_t>(t_.cells()));
        const std::vector<unsigned char> mark = engine.body_marks();
        put(marks_, mark);
        const WallPart part(*this);
        // the ghost leaves and the other solid ones
        const std::vector<int>& slots = engine.ghost_leaves();
        const size_t ghosts = slots.size() / 9;
        ghost_leaves_ = static_cast<int>(ghosts);
        std::vector<int> by_entry(slots.size()), deep;
        std::vector<char> made(n, 0);
        for (size_t k = 0; k < ghosts; ++k)
            for (size_t s = 0; s < 9; ++s) by_entry[s * ghosts + k] = slots[9 * k + s];
        for (size_t k = 0; k < ghosts; ++k)
            if (slots[9 * k] >= 0) made[static_cast<size_t>(slots[9 * k])] = 1;
        for (size_t c = 0; c < n; ++c)
            if ((mark[c] & 1) && !made[c]) deep.push_back(static_cast<int>(c));
        put(ghost_slots_, by_entry);
        if (const ImmersedBoundary& ib = *engine.ghost_table(); ib.ghost_table() != ghost_table_) {
            ghost_table_ = ib.ghost_table();
            put(ghost_numbers_, ib.ghost_numbers());
        }
        deep_ = static_cast<int>(deep.size());
        put(deep_leaves_, deep);

        // the wall: its own tables as long as it is the same, then the leaves of its cells
        const std::shared_ptr<const CutWall3> wall3 = engine.shared_wall3();
        const std::shared_ptr<const CutWall2> wall2 = engine.shared_wall2();
        if (!wall3 && !wall2) throw std::logic_error("DeviceFlow: the body has no wall on this mesh");
        if (const std::shared_ptr<const void> wall = wall3 ? std::shared_ptr<const void>(wall3) : wall2; wall != wall_made_of_) {
            wall_made_of_ = wall;
            arrays_ = wall3 ? std::make_unique<WallArrays>(*wall3) : std::make_unique<WallArrays>(*wall2);
            count(true, 0, wall_bytes_);
            const size_t bytes = arrays_->bytes();
            wall_ = fitted(std::max(bytes, wall_bytes_), nullptr, [&] { return arrays_->on(*dev_, wall_block_, wall_bytes_); });
            count(true, wall_bytes_, 0);
            arrays_->release_uploaded();
            put(outer_, arrays_->outer);
            const size_t zone = arrays_->cells.size(), bands = static_cast<size_t>(wall_.bands), smalls = static_cast<size_t>(wall_.smalls);
            fields_.zone = room(field_[0], 5 * zone);
            fields_.moved = room(field_[1], 5 * zone);
            fields_.W = room(field_[2], 5 * bands);
            fields_.slope = room(field_[3], 15 * bands);
            fields_.limited = room(field_[4], 15 * bands);
            fields_.rate = room(field_[5], 5 * bands);
            fields_.average = room(field_[6], 5 * smalls);
            fields_.incline = room(field_[7], 15 * smalls);
            fields_.change = room(field_[11], 5 * zone);
            fields_.given = room(field_[12], 5 * zone);
            fields_.change_average = room(field_[13], 5 * smalls);
            fields_.change_incline = room(field_[14], 15 * smalls);
            fields_.low = room(low_, smalls);
            if (run_.ns) {
                fields_.H = wall_.quadratic ? room(field_[8], 18 * bands) : nullptr;
                fields_.point = room(field_[9], 7 * bands);
                fields_.visc = room(field_[10], 5 * static_cast<size_t>(wall_.faces));
            }
        }
        const std::vector<int>& leaf_of = engine.wall_leaves();
        std::vector<int> leaf(arrays_->cells.size());
        for (size_t k = 0; k < leaf.size(); ++k) {
            leaf[k] = leaf_of[static_cast<size_t>(arrays_->cells[k])];
            if (leaf[k] < 0) throw std::logic_error("DeviceFlow: a cell of the wall's zone is no leaf");
        }
        put(wall_leaves_, leaf);
        faces_of_wall(leaf);
    }
    template <class T>
    T* room(Array<T>& a, size_t n) {
        need(a, n);
        return a.p;
    }

    // The faces of the band cells that the wall computes: between two leaves, or on a side of the domain (WallArrays::given).
    void faces_of_wall(const std::vector<int>& leaf) {
        const WallTable& t = arrays_->table;
        const size_t n = static_cast<size_t>(t.bands), leaves = static_cast<size_t>(t_.leaves);
        std::vector<int> band_at(leaves, -1), left, right, fit_left, fit_right, of(6 * n);
        std::vector<unsigned char> axis, parted;
        for (size_t k = 0; k < n; ++k) band_at[static_cast<size_t>(leaf[static_cast<size_t>(t.cell[k])])] = static_cast<int>(k);
        const auto across = [&](size_t k, size_t s) { return t_.neighbour[s * leaves + static_cast<size_t>(leaf[static_cast<size_t>(t.cell[k])])]; };
        const size_t sides = 2 * static_cast<size_t>(g_.dim);
        const auto fit = [&](size_t k, size_t s) { return run_.muscl && t.wet[s * n + k] > 0.0 ? static_cast<int>(k) : -1; };
        for (int round = 0; round < 2; ++round)   // (a lower side takes the face of the band cell below it, where there is one)
            for (size_t k = 0; k < n; ++k)
                for (size_t s = 0; s < sides; ++s) {
                    const bool upper = s & 1;
                    const int c = leaf[static_cast<size_t>(t.cell[k])], other = across(k, s), owner = upper ? c : other;
                    const bool ghost = other >= t_.first_ghost();
                    if (!ghost && other >= t_.leaves) throw std::logic_error("DeviceFlow: a cell of the wall beside another level");
                    const int band = ghost ? -1 : band_at[static_cast<size_t>(other)];
                    if (round == (!upper && band >= 0 ? 0 : 1)) continue;
                    int& at = of[s * n + k];
                    if (ghost && !arrays_->given[s]) {
                        at = -1 - owner;
                        continue;
                    }
                    if (round == 1) {
                        at = of[(s + 1) * n + static_cast<size_t>(band)];
                        continue;
                    }
                    at = static_cast<int>(left.size());
                    left.push_back(owner);
                    right.push_back(upper ? other : c);
                    fit_left.push_back(upper ? fit(k, s) : -1);
                    fit_right.push_back(upper ? (band >= 0 ? fit(static_cast<size_t>(band), s - 1) : -1) : fit(k, s));
                    axis.push_back(static_cast<unsigned char>(s / 2));
                    parted.push_back(arrays_->parted[s * n + k] ? 1 : ghost ? 2 : 0);
                }
        // Keep faces taking the same branches together, retaining their original order within each group.
        if (g_.dim == 3 && !left.empty()) {
            const size_t total = left.size();
            const auto group = [&](size_t i) {
                return static_cast<size_t>(((axis[i] * 3 + parted[i]) * 2 + (fit_left[i] >= 0)) * 2 + (fit_right[i] >= 0));
            };
            size_t next[36]{};
            for (size_t i = 0; i < total; ++i) ++next[group(i)];
            size_t pos = 0;
            for (size_t& b : next) {
                const size_t count = b;
                b = pos;
                pos += count;
            }
            std::vector<int> dest(total);
            for (size_t i = 0; i < total; ++i) dest[i] = static_cast<int>(next[group(i)]++);
            const auto reorder = [&](auto& v) {
                auto sorted = v;
                for (size_t i = 0; i < total; ++i) sorted[static_cast<size_t>(dest[i])] = v[i];
                v.swap(sorted);
            };
            reorder(left);
            reorder(right);
            reorder(fit_left);
            reorder(fit_right);
            reorder(axis);
            reorder(parted);
            for (int& id : of)
                if (id >= 0) id = dest[static_cast<size_t>(id)];
        }
        wall_of_host_ = of;
        wall_faces_.count = static_cast<int>(left.size());
        wall_faces_.left = put(wall_left_, left);
        wall_faces_.right = put(wall_right_, right);
        wall_faces_.fit_left = put(wall_fit_left_, fit_left);
        wall_faces_.fit_right = put(wall_fit_right_, fit_right);
        wall_faces_.axis = put(wall_axis_, axis);
        wall_faces_.parted = put(wall_parted_, parted);
        wall_faces_.of = put(wall_of_, of);
        if (kMixed) need(wall_made_, 5 * left.size());
    }

    // The states the stencils see, of level l or of every level (CellFluxEngine::force_level, force_solid).
    void force(int l) {
        const DeviceTables::Level& L = t_.level[static_cast<size_t>(l)];
        typename K::Force a{};
        a.U = U_.p;
        a.seen = V_.p;
        a.W = W_.p;
        a.body = marks_.p;
        a.stride = stride_;
        a.first = L.first;
        a.in_place = run_.engine.forced_in_place;
        a.gas = run_.eos.gas_law();
        a.shift = run_.pressure;
        dev_->run(a, L.count);
        if (l == t_.top) fill_ghosts(V_.p, W_.p);
    }
    void force_all() {
        if (!body_) return;
        for (int l = 0; l < static_cast<int>(t_.level.size()); ++l) force(l);
    }
    void fill_ghosts(double* to, Real* W) {
        const ImmersedBoundary& ib = *run_.engine.ghost_table();
        typename K::GhostLeaf a{};
        a.leaves = ghost_slots_.p;
        a.numbers = ghost_numbers_.p;
        a.count = ghost_leaves_;
        a.stride = stride_;
        a.U = U_.p;
        a.to = to;
        a.W = W;
        a.gas = run_.eos.gas_law();
        a.shift = run_.pressure;
        if (run_.body) {
            a.g[0] = run_.body->gx;
            a.g[1] = run_.body->gy;
            a.g[2] = run_.body->gz;
        }
        a.gravity = a.g[0] != 0.0 || a.g[1] != 0.0 || a.g[2] != 0.0;
        a.dim = g_.dim;
        a.slip = ib.ghost_slip();
        a.curved = ib.ghost_curved();
        dev_->run(a, ghost_leaves_);
    }

    // The wall's part of a pass over the finest level (CellFluxEngine::cut_pass): the fits, the fluxes through the faces of the band, its balances.
    void wall_fits() {
        one::WallZoneArgs v{};
        v.leaf = wall_leaves_.p;
        v.U = V_.p;
        v.zone = fields_.zone;
        v.stride = stride_;
        v.count = wall_.zone;
        v.gas = run_.eos.gas_law();
        dev_->run(v, wall_.zone);
        if (run_.muscl || run_.ns) {
            one::WallFitArgs a{};
            a.t = wall_;
            a.f = fields_;
            a.gas = v.gas;
            a.bend_from = kCutCurvAlpha;
            a.road = run_.sides.params().u_in;
            dev_->run(a, wall_.bands);
        }
    }
    void wall_fluxes(int l, Real* speed) {
        const Sizes& z = sizes_[static_cast<size_t>(l)];
        typename K::WallFace f{};
        f.cells = cells_of(l);
        f.faces = wall_faces_;
        f.t = wall_;
        f.f = fields_;
        f.U = V_.p;
        f.W = W_.p;
        f.F = F_.p;
        f.made = wall_made_.p;
        f.smax = speed;
        f.stride = stride_;
        f.body = marks_.p;
        f.rules = run_.sides.rules();
        f.side_gas = side_gas_;
        f.gas = run_.eos.gas_law();
        f.shift = run_.pressure;
        f.blend = run_.riemann.shock_blend();
        f.lowmach = run_.riemann.type() == RiemannType::LowMachHLLC;
        for (int d = 0; d < 3; ++d) f.area[d] = z.area[d];
        f.states = FaceStates::Cells;
        if (run_.muscl) {
            f.limiter = run_.muscl->limiter();
            f.states = run_.muscl->scheme() == Reconstruction::Weno5 ? FaceStates::Weno5 : FaceStates::Muscl;
            f.weno_eps = run_.muscl->weno_eps();
        }
        for (int s = 0; s < 6; ++s) f.slides[s] = slides(s);
        dev_->run(f, wall_faces_.count);
        if (run_.ns) {
            one::WallViscousArgs a{};
            a.t = wall_;
            a.f = fields_;
            a.mu = run_.ns->mu();
            a.k_cond = k_cond_;
            a.eddy = run_.sst ? band_eddy_.p : nullptr;
            a.turbulent_heat = turbulent_heat_;
            dev_->run(a, wall_.pairs);
            if (wall_.faces > wall_.pairs) {
                one::WallMirrorArgs m{};
                m.t = wall_;
                m.f = fields_;
                m.mu = a.mu;
                m.k_cond = a.k_cond;
                m.road = run_.sides.params().u_in;
                m.eddy = a.eddy;
                m.turbulent_heat = a.turbulent_heat;
                dev_->run(m, wall_.faces - wall_.pairs);
            }
        }
        typename K::WallBalance b{};
        b.faces = wall_faces_;
        b.t = wall_;
        b.f = fields_;
        b.leaf = wall_leaves_.p;
        b.U = V_.p;
        b.source = run_.source ? source_.p : nullptr;
        b.F = F_.p;
        b.Fv = Fv_.p;
        b.made = wall_made_.p;
        b.speed = speed + wall_faces_.count;
        b.stride = stride_;
        b.leaves = t_.leaves;
        b.shift = run_.pressure;
        for (int d = 0; d < 3; ++d) b.area[d] = z.area[d];
        b.inv_volume = 1.0 / (g_.dim == 3 ? z.h[0] * z.h[1] * z.h[2] : z.h[0] * z.h[1]);
        if (run_.body) {
            b.body = true;
            b.g[0] = run_.body->gx;
            b.g[1] = run_.body->gy;
            b.g[2] = run_.body->gz;
        }
        b.gas = f.gas;
        if (run_.ns) {
            b.mu = run_.ns->mu();
            b.heat = k_cond_ * (run_.eos.gamma - 1.0);
            b.reach = reach(z.h);
        }
        if (run_.sst) {
            wall_law(V_.p);
            b.law = law_of_wall_.p;
            b.eddy = band_eddy_.p;
            b.k_cond = k_cond_;
            b.turbulent_heat = turbulent_heat_;
            b.gm1 = run_.eos.gamma - 1.0;
            b.length = step_length_3d(z.h[0], z.h[1], z.h[2]);
        }
        b.reconstructed = run_.muscl != nullptr;
        b.lowmach = f.lowmach;
        b.blend = f.blend;
        dev_->run(b, wall_.bands);
    }

    // The states of the wall's zone after the flux step, and with the redistributed change of the stage; then the neighbourhoods that exchange the whole states
    // instead (CutWall3::redistribute_change, whose last part WallWriteArgs is). The stage began with what the stencils see, V_.
    void redistribution(const typename K::WalledUpdate& u, double dt) {
        one::WallStepArgs s{};
        s.t = wall_;
        s.f = fields_;
        s.leaf = wall_leaves_.p;
        s.U = U_.p;
        s.stride = stride_;
        s.dt = dt;
        s.implicit = arrays_->implicit;
        dev_->run(s, wall_.bands);
        typename K::BesideWall o{};
        static_cast<typename K::Update&>(o) = u;
        o.list = outer_.p;
        o.leaf = wall_leaves_.p;
        o.moved = fields_.moved;
        o.zone = wall_.zone;
        dev_->run(o, static_cast<int>(arrays_->outer.size()));
        one::WallChangeArgs c{};
        c.t = wall_;
        c.f = fields_;
        c.leaf = wall_leaves_.p;
        c.seen = V_.p;
        c.stride = stride_;
        dev_->run(c, wall_.zone);
        one::WallInclineArgs g{};
        g.t = wall_;
        g.margin = kCutPositiveMargin;
        g.p_inf = run_.eos.p_inf;
        const auto average = [&](const double* from, double* to) {
            one::WallAverageArgs a{};
            a.t = wall_;
            a.from = g.from = from;
            a.average = to;
            g.average = to;
            dev_->run(a, wall_.smalls);
        };
        average(fields_.change, fields_.change_average);
        g.incline = fields_.change_incline;
        dev_->run(g, wall_.smalls);
        one::WallGiveArgs give{};
        give.t = wall_;
        give.f = fields_;
        give.leaf = wall_leaves_.p;
        give.seen = V_.p;
        give.stride = stride_;
        dev_->run(give, wall_.writes);
        average(fields_.moved, fields_.average);
        one::WallGuardArgs l{};
        l.t = wall_;
        l.f = fields_;
        l.margin = g.margin;
        l.p_inf = g.p_inf;
        dev_->run(l, wall_.smalls);
        g.incline = fields_.incline;
        g.only = fields_.low;
        dev_->run(g, wall_.smalls);
    }

    struct WallPart {   // while it lives the arrays made belong to the wall
        Flow& flow;
        explicit WallPart(Flow& f) : flow(f) { flow.wall_part_ = true; }
        ~WallPart() { flow.wall_part_ = false; }
        WallPart(const WallPart&) = delete;
        WallPart& operator=(const WallPart&) = delete;
    };

    std::unique_ptr<Device> dev_;
    Memory memory_;
    const double limit_ = 1e6 * switch_number("FENICE_GPU_MEMORY");   // bytes (0: what the card has)
    bool wall_part_ = false;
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
    // the SST model
    SstNumbers sst_{};
    double turbulent_heat_ = 0.0, cp_ = 0.0;   // turbulent_heat_: the conductivity of a unit eddy viscosity
    Array<double> T_, T0_, sst_sum_, ratios_, law_of_wall_, band_eddy_, band_rate_, sst_start_, sst_moved_, sst_mean_, sst_average_, sst_incline_, near_distance_, band_wet_, band_across_;
    typename K::SstShare shared_{};
    Array<Real> values_, eddy_, rate_, sst_flux_, sst_side_, distance_;   // values_: k and omega
    int near_ = 0, band_faces_ = 0;
    Array<int> sample_leaf_, near_leaf_, near_cut_, band_left_, band_right_, band_face_;
    Array<unsigned char> band_axis_;
    std::vector<int> side_first_;
    typename K::SideEntries law_leaves_{};
    Array<int> side_leaf_, side_side_, side_from_, side_n_, side_at_;
    Array<double> side_height_, side_distance_, side_open_, side_share_;
    Array<unsigned char> near_road_;
    Real* model_speed_ = nullptr;   // the bounds of the leaves of the level in hand (SstCellArgs::speed)
    std::vector<int> wall_of_host_;   // WallFaceTable::of
    std::vector<double> staging_;
    // a body at rest
    const bool body_;
    Array<double> V_;                  // the states the stencils see
    Array<unsigned char> marks_;       // CellFluxEngine::body_marks
    unsigned long long ghost_table_ = 0;
    int ghost_leaves_ = 0, deep_ = 0;
    Array<int> ghost_slots_, deep_leaves_, wall_leaves_, outer_, wall_left_, wall_right_, wall_fit_left_, wall_fit_right_, wall_of_;
    Array<unsigned char> wall_axis_, wall_parted_, low_;
    Array<double> ghost_numbers_, wall_made_, field_[15];
    std::shared_ptr<const void> wall_made_of_;
    std::unique_ptr<WallArrays> arrays_;
    WallTable wall_{};
    void* wall_block_ = nullptr;
    size_t wall_bytes_ = 0;
    one::WallFields fields_{};
    WallFaceTable wall_faces_{};
};

}   // namespace

std::unique_ptr<DeviceFlow> DeviceFlow::make(std::unique_ptr<Device> device, const Run& run, bool mixed) {
    if (mixed) return std::make_unique<Flow<detail::one_single::FlowKernels>>(std::move(device), run);
    return std::make_unique<Flow<detail::one_double::FlowKernels>>(std::move(device), run);
}

}   // namespace fv
