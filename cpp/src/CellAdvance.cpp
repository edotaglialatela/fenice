#include "fv/CellAdvance.hpp"

#include "fv/Profile.hpp"

#include <algorithm>
#include <utility>
#include <stdexcept>

namespace fv {

namespace {

// dst[0, n) = src[0, n), on the threads of the face loops (a level's state is a memory-bound copy)
void copy_states(const State* src, int n, State* dst) {
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) dst[c] = src[c];
}

}   // namespace

void CellAdvance::enable_positivity_fallback(std::function<bool(const State&)> admissible) {
    admissible_ = std::move(admissible);
    guard_.mark = [this](const Field& cand) {
        std::vector<char>& fl = engine_.fallback_flags;
        if (static_cast<int>(fl.size()) != mesh_.num_leaves()) fl.assign(static_cast<size_t>(mesh_.num_leaves()), 0);
        const int c0 = engine_.owned_begin(cur_level_), n = engine_.owned_end(cur_level_) - c0;
        const State* const own = cand.data() + (c0 - cur_first_);
        bool grew = false;
        // the cut-cell wall: the solid leaves are no part of the solution, so they are not checked
        const std::vector<char>* solid = engine_.cut_wall() && static_cast<int>(engine_.solid().size()) == mesh_.num_leaves() ? &engine_.solid() : nullptr;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = 0; c < n; ++c) {
            const size_t leaf = static_cast<size_t>(c0 + c);
            if (solid && (*solid)[leaf]) continue;
            if (!fl[leaf] && !admissible_(own[c])) {
                fl[leaf] = 1;
#pragma omp critical(fenice_amr_fallback_grew)
                grew = true;
            }
        }
        // every rank takes the same decision: the stage has collectives (exchange_stage), so the ranks repeat it together
        if (par) grew = par->reduce_max(grew ? 1.0 : 0.0) > 0.0;
        if (grew) {
            if (par) par->exchange_flags(cur_level_, fl);   // the flags of the halo leaves of a face this rank computes too
            engine_.fallback_on = true;
            repeat_ = true;
            ++repairs_;
        }
        return grew;
    };
    guard_.clear = [this]() {
        repeat_ = false;
        if (!engine_.fallback_on) return;
        std::vector<char>& fl = engine_.fallback_flags;
        for (int c = engine_.owned_begin(cur_level_); c < engine_.owned_end(cur_level_); ++c) flagged_ += fl[static_cast<size_t>(c)] ? 1 : 0;
        std::fill(fl.begin(), fl.end(), char(0));
        engine_.fallback_on = false;
    };
    scheme_.set_guard(&guard_);
}

CellAdvance::~CellAdvance() {
    if (admissible_) scheme_.set_guard(nullptr);
    if (par && par->history == &hist_) par->history = nullptr;
}

void CellAdvance::size_levels() {
    const size_t n = static_cast<size_t>(mesh_.max_level) + 1;
    if (ext_.size() != n) ext_.assign(n, Extrap{});
    if (hist_.level.size() != n) hist_.level.assign(n, LeafHistory::Level{});
    if (par) par->history = &hist_;
}

void CellAdvance::follow_mesh() {
    halo_is_new_ = false;
    for (int l = 0; l < static_cast<int>(hist_.level.size()); ++l)
        if (hist_.level[static_cast<size_t>(l)].have) hist_.align(mesh_, l, engine_.owned_begin(l), engine_.owned_end(l));
    if (engine_.sst_on()) limit_turbulence();   // (the new leaves beside the walls)
}

void CellAdvance::limit_turbulence() {
    for (int l = 0; l <= mesh_.max_level; ++l) {
        engine_.sst_limit(mesh_, mesh_.U, l);
        if (par) par->exchange_final(l, mesh_.T);
    }
}

double CellAdvance::step(double dt, double t) {
    if (static_cast<int>(mesh_.U.size()) != mesh_.num_leaves())
        throw std::logic_error("CellAdvance::step: the mesh has no state");
    {
        ProfileScope ps(Section::AmrForce);
        engine_.force_state(mesh_, mesh_.U);   // body forcing of every level before the first pass
    }
    const double S = advance(0, dt, t);
    return par ? par->reduce_max(S) : S;
}

StepResult CellAdvance::step_cfl(double min_delta, double t, double t_max, double dt_max) {
    if (mesh_.max_level != 0) throw std::logic_error("CellAdvance::step_cfl: the mesh has more than one level");
    if (static_cast<int>(mesh_.U.size()) != mesh_.num_leaves()) throw std::logic_error("CellAdvance::step: the mesh has no state");
    min_delta_ = min_delta;   // (every stage forces the state it reads itself: no other level does)
    t_max_ = t_max;
    dt_max_ = dt_max;
    StepResult r;
    advance_own(0, 0.0, t, nullptr, &r);
    if (par) r.s_max = par->reduce_max(r.s_max);
    return r;
}

double CellAdvance::advance(int l, double dt, double t) {
    const int max_l = mesh_.max_level;
    double S = 0.0;
    // a level that exists on any rank is advanced by every rank (the exchanges are collective): the whole mesh decides, not the
    // leaves a rank keeps
    const auto present = [&](int k) { return par ? par->level_present(k) : mesh_.level_begin[k + 1] > mesh_.level_begin[k]; };
    Extrap* fine = nullptr;
    bool finer = false;   // (a mesh refined everywhere has empty levels above its leaves)
    for (int k = l + 1; k <= max_l; ++k) finer = finer || present(k);
    if (finer) {
        size_levels();
        Extrap& X = ext_[static_cast<size_t>(l)];
        LeafHistory::Level& H = hist_.level[static_cast<size_t>(l)];
        bool ex = false;
        if (engine_.reconstructs() && present(l)) {   // the rate of level l over its previous step (first order: the frozen state)
            const int b = engine_.owned_begin(l), e = engine_.owned_end(l);
            // the same on every rank (not the owned range): X.on leads to the collective exchange_final of extrapolate_coarser
            // (with a body the finer levels read the engine's forced copy, which holds level l at t: then nothing may read a later state)
            const bool rate = H.have && t > X.tp && (!engine_.has_body() || engine_.forced_in_place);
            if (X.version != mesh_.version || X.b != b || X.n != e - b) {
                X.b = b;
                X.n = e - b;
                X.version = mesh_.version;
                time_band(l, X);
            }
            if (!X.finer.empty()) fine = &X;
            hist_.align(mesh_, l, b, e);
            X.S.assign(mesh_.U.begin() + b, mesh_.U.begin() + e);
            if (engine_.sst_on()) X.T.assign(mesh_.T.begin() + b, mesh_.T.begin() + e);
            X.t = t;
            if (rate) {
                const size_t nb = X.band.size();
                X.R.resize(nb);
                const double inv = 1.0 / (t - X.tp);
                for (size_t i = 0; i < nb; ++i) {
                    const size_t c = static_cast<size_t>(X.band[i]);
                    const bool held = H.P[c][0] > 0.0;   // (a new leaf has no previous state)
                    for (int q = 0; q < kNVar; ++q) X.R[i][q] = held ? (X.S[c][q] - H.P[c][q]) * inv : 0.0;
                }
                X.on = true;
                ex = true;
            }
            H.P = X.S;   // the start of this step, for the next one (every owned leaf: a checkpoint holds it whatever the rank count)
            X.tp = t;
            H.have = true;
        } else {
            H.have = false;
        }
        {
            ProfileScope ps(Section::AmrRegisters);
            engine_.clear_registers(mesh_, l + 1);
        }
        for (int sub = 0; sub < 2; ++sub) {
            if (fine) {
                X.fine[sub].resize(X.finer.size());
                for (size_t j = 0; j < X.finer.size(); ++j) X.fine[sub][j] = mesh_.U[X.finer[j]];
            }
            S = std::max(S, advance(l + 1, dt / 2, t + sub * (dt / 2)));
        }
        if (ex) {   // back to the state at t before level l advances
            for (const int i : X.band) mesh_.U[static_cast<size_t>(X.b + i)] = X.S[static_cast<size_t>(i)];
            if (engine_.sst_on())
                for (const int i : X.band) mesh_.T[static_cast<size_t>(X.b + i)] = X.T[static_cast<size_t>(i)];
            X.on = false;
        }
        if (par) {
            ProfileScope ps(Section::AmrExchange);
            par->exchange_registers(l + 1);   // the coarse owners get the fine fluxes of their coarse-fine faces
        }
    } else if (static_cast<size_t>(l) < hist_.level.size()) {
        hist_.level[static_cast<size_t>(l)].have = false;   // no finer level: a later one starts without a rate
    }
    if (present(l)) S = std::max(S, advance_own(l, dt, t, fine));
    return S;
}

void CellAdvance::extrapolate_coarser(int l, double tau) {
    const bool sst = engine_.sst_on();
    for (int k = 0; k < l && k < static_cast<int>(ext_.size()); ++k) {
        Extrap& X = ext_[static_cast<size_t>(k)];
        if (!X.on) continue;
        const double s = tau - X.t;
        const int n = static_cast<int>(X.band.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
        for (int i = 0; i < n; ++i) {
            State u;
            const size_t c = static_cast<size_t>(X.band[static_cast<size_t>(i)]);
            for (int q = 0; q < kNVar; ++q) u[q] = X.S[c][q] + s * X.R[static_cast<size_t>(i)][q];
            const double ke = 0.5 * (u[1] * u[1] + u[2] * u[2] + u[4] * u[4]) / (u[0] > 0.0 ? u[0] : 1.0);
            const bool ok = admissible_ ? admissible_(u) : (u[0] > 0.0 && u[3] - ke > 0.0);
            mesh_.U[static_cast<size_t>(X.b) + c] = ok ? u : X.S[c];
            if (sst) {
                const double ratio = ok ? u[0] / X.S[c][0] : 1.0;
                State& T = mesh_.T[static_cast<size_t>(X.b) + c];
                for (size_t q = 0; q < 2; ++q) T[q] = X.T[c][q] * ratio;
            }
        }
        if (par && sst) par->exchange_final(k, mesh_.T);
        if (par) par->exchange_final(k);   // to every rank that reads them (the stage lists hold the readers of level k's own faces only)
    }
}

bool CellAdvance::time_history(int l, double& tp, const Field*& P) {
    if (l < 0 || static_cast<size_t>(l) >= hist_.level.size() || !hist_.level[static_cast<size_t>(l)].have) return false;
    hist_.align(mesh_, l, engine_.owned_begin(l), engine_.owned_end(l));
    tp = ext_[static_cast<size_t>(l)].tp;
    P = &hist_.level[static_cast<size_t>(l)].P;
    return true;
}

void CellAdvance::set_time_history(int l, double tp, Field P) {
    size_levels();
    const int b = engine_.owned_begin(l), e = engine_.owned_end(l);
    if (P.size() != static_cast<size_t>(e - b)) throw std::logic_error("CellAdvance::set_time_history: one state per owned leaf of the level");
    LeafHistory::Level& H = hist_.level[static_cast<size_t>(l)];
    H.key.clear();
    H.version = -1;
    hist_.align(mesh_, l, b, e);   // the keys of the leaves
    H.P = std::move(P);
    H.have = true;
    ext_[static_cast<size_t>(l)].tp = tp;
}

void CellAdvance::forget_time_history(int l) {
    if (static_cast<size_t>(l) < hist_.level.size()) hist_.level[static_cast<size_t>(l)].have = false;
}

void CellAdvance::time_band(int k, Extrap& X) {
    X.band.clear();
    X.finer.clear();
    if (engine_.fourth_flux) {
        std::vector<char> fine(static_cast<size_t>(mesh_.num_leaves()), 0);
        for (const int f : engine_.level_faces(k)) engine_.face_dependencies(mesh_, f, fine);
        // The inlet average and outlet reference can also read boundary leaves away from the face stencil.
        for (const CellFace& face : mesh_.faces)
            if (face.kind == CellFaceKind::Boundary) fine[static_cast<size_t>(face.left >= 0 ? face.left : face.right)] = 1;
        for (int c = mesh_.level_begin[k + 1]; c < mesh_.num_leaves(); ++c)
            if (fine[c]) X.finer.push_back(c);
    }
    if (par) {   // every owned leaf: what the other ranks' finer faces read from them is not known here (the bits are the same)
        for (int i = 0; i < X.n; ++i) X.band.push_back(i);
        return;
    }
    // the leaves the faces of the finer levels read, and the leaves on a physical side (the mass-flow average, the outlet reference)
    std::vector<char> mask(static_cast<size_t>(mesh_.num_leaves()), 0);
    for (int l = k + 1; l <= mesh_.max_level; ++l)
        for (const int f : engine_.level_faces(l)) engine_.face_dependencies(mesh_, f, mask);
    for (const CellFace& face : mesh_.faces)
        if (face.kind == CellFaceKind::Boundary) mask[static_cast<size_t>(face.left >= 0 ? face.left : face.right)] = 1;
    for (int i = 0; i < X.n; ++i)
        if (mask[static_cast<size_t>(X.b + i)]) X.band.push_back(i);
}

double CellAdvance::advance_own(int l, double dt, double t, Extrap* fine, StepResult* cfl) {
    const int b = engine_.owned_begin(l), e = engine_.owned_end(l);   // the leaves of this level this rank advances
    const std::vector<double> weights = scheme_.stage_weights(), offsets = scheme_.stage_offsets();
    if (weights.size() != offsets.size()) throw std::logic_error("CellAdvance: inconsistent stage tables");
    size_t stage = 0;
    if (ul_.size() != static_cast<size_t>(mesh_.max_level) + 1) {
        ul_.assign(static_cast<size_t>(mesh_.max_level) + 1, {});
        work_.assign(static_cast<size_t>(mesh_.max_level) + 1, {});
    }
    cur_level_ = l;
    // One level holds the whole mesh (one rank; with a wall the engine forces the solid leaves in place): the scheme works on the state of the mesh itself and the engine reads the stage
    // states where they are, without the copies that show a level's stage to its neighbours.
    // A rank's share of such a mesh: the same with the halo, which the exchange fills in the stage state itself.
    const bool share = par && engine_.residual_by_leaf;
    if (share && (l != 0 || mesh_.max_level != 0 || (engine_.has_body() && !engine_.forced_in_place)))
        throw std::logic_error("CellAdvance: residual_by_leaf needs one level and a body forced in place");
    const bool whole = share || (!par && b == 0 && e == mesh_.num_leaves() && (!engine_.has_body() || engine_.forced_in_place));
    const int first = share ? 0 : b;   // the leaf of the first entry of the level's fields
    cur_first_ = first;
    Field& Ul = whole ? mesh_.U : ul_[static_cast<size_t>(l)];
    if (!whole) {
        Ul.resize(static_cast<size_t>(e - b));
        copy_states(mesh_.U.data() + b, e - b, Ul.data());
    }
    // the SST model: k and omega take the stages of the flow; after each, with the halo of its new state in place, they are limited and set beside
    // the walls, then sent to the ranks that read them
    const bool sst = engine_.sst_on();
    const auto sst_ready = [&](const Field& Unow, bool final) {
        {
            ProfileScope ps(Section::AmrSstUpdate);
            engine_.sst_limit(mesh_, Unow, l);
        }
        if (!par) return;
        if (final) par->exchange_final(l, mesh_.T);
        else par->exchange_stage(l, mesh_.T);
    };
    struct StageDone {
        std::function<void(double, double, double)>& hook;
        ~StageDone() { hook = nullptr; }
    } stage_done{scheme_.stage_done};
    if (sst) {
        {
            ProfileScope ps(Section::AmrSstUpdate);
            engine_.sst_begin(mesh_, l);
        }
        const bool with_wall = engine_.cut_ready() && l == mesh_.max_level;   // (its post_stage makes the forward-Euler part)
        scheme_.stage_done = [this, l, with_wall](double a, double b_, double h) {
            ProfileScope ps(Section::AmrSstUpdate);
            if (with_wall) engine_.sst_combine(mesh_, l, a, b_);
            else engine_.sst_update(mesh_, l, a, b_, h);
        };
    }
    const ResidualFn res = [&](const Field& Uin, Field& R) {
        // a stage the guard repeats: the same stage again (same time, same weight), its registers replace the first pass's
        const bool again = repeat_;
        repeat_ = false;
        if (again && stage == 0) throw std::logic_error("CellAdvance: a repeat before the first stage");
        const size_t st = again ? stage - 1 : stage;
        if (st >= weights.size()) throw std::logic_error("CellAdvance: the scheme made more stages than it declares");
        if (st == 0 && !again && offered_) {   // (offer_first_residual)
            R.swap(offer_R_);
            offered_ = false;
            ++stage;
            return offer_s_;
        }
        ProfileScope ps_stage(Section::AmrStage);
        // this level's stage state, seen by its neighbours (the first stage's is the state the mesh holds already)
        if (!whole && &Uin != &Ul) copy_states(Uin.data(), e - b, mesh_.U.data() + b);
        ps_stage.stop();
        if (par) {                                                // ... including the ones on other ranks
            ProfileScope ps(Section::AmrExchange);
            if (st == 0 && !again && halo_is_new_) {}   // (the last step's result: exchange_final sent the same leaves)
            else par->exchange_stage(l, whole ? const_cast<Field&>(Uin) : mesh_.U);   // (the scheme's own stage field)
            halo_is_new_ = false;
        }
        // (the ranks still hold the k and omega the finer levels read, at their own times)
        if (sst && st == 0 && par && mesh_.max_level > 0) par->exchange_stage(l, mesh_.T);
        if (sst && st > 0) sst_ready(whole ? Uin : mesh_.U, false);   // (at the first stage they are: the last step or the start did it)
        ProfileScope ps_time(Section::AmrStage);
        // stage time as TimeScheme::step() sets it
        const double o = offsets[st];
        if (!cfl) scheme_.stage_time = o == 0.0 ? t : (o == 1.0 ? t + dt : t + o * dt);   // (with cfl step() has set it)
        engine_.stage_time = scheme_.stage_time;
        extrapolate_coarser(l, scheme_.stage_time);
        // Both half-steps are complete. Supply the start or midpoint snapshot to the coarse stencil,
        // then put the final fine solution back. The register still holds the time-integrated face flux.
        double s;
        {
            struct FineStage {
                Field& U;
                Extrap* x;
                int sub;
                void exchange() {
                    if (x)
                        for (size_t j = 0; j < x->finer.size(); ++j) std::swap(U[x->finer[j]], x->fine[sub][j]);
                }
                ~FineStage() { exchange(); }
            } snapshot{mesh_.U, o == 1.0 ? nullptr : fine, o == 0.0 ? 0 : 1};
            snapshot.exchange();
            if (stage_hook) stage_hook(l, scheme_.stage_time);
            ps_time.stop();
            ProfileScope ps(Section::AmrFluxes);
            s = engine_.compute_level_fluxes(mesh_, whole ? Uin : mesh_.U, l, &R);
        }
        if (l > 0) {
            ProfileScope ps(Section::AmrRegisters);
            if (admissible_) {
                if (again) engine_.restore_registers(l, reg_conv_, reg_visc_);
                else engine_.save_registers(l, reg_conv_, reg_visc_);
            }
            engine_.accumulate_registers(mesh_, l, 0.5 * weights[st]);
        }
        {
            ProfileScope ps(Section::AmrGather);
            engine_.gather_level(mesh_, l, flux_replacement, R);
        }
        if (!again) ++stage;
        if (cfl && par && st == 0) s = par->reduce_max(s);   // the time step comes from it
        return s;
    };
    scheme_.swap_work(work_[static_cast<size_t>(l)]);   // the work fields of this level's size
    // the cut-cell wall: after every stage of the finest level, its small cells redistributed (the level's own stage states)
    const bool cut = engine_.cut_ready() && l == mesh_.max_level;
    std::function<void(Field&)> outer;
    std::function<void(Field&, double)> outer_scale;
    double stage_dt = 0.0;
    if (cut) {
        outer = scheme_.post_stage;
        scheme_.post_stage = [this, first, l, sst, &stage_dt](Field& Us) {
            if (!engine_.cut_start_kept()) throw std::logic_error("CellAdvance: the wall does not hold the states the stage began with");
            if (sst) engine_.cut_keep_turbulence(mesh_.T);
            if (sst) engine_.sst_euler(mesh_, l, stage_dt);   // k and omega with the density the redistribution starts from
            engine_.cut_post_stage(mesh_, Us, first, sst ? &mesh_.T : nullptr);
        };
        outer_scale = scheme_.scale_residual;
        scheme_.scale_residual = [this, first, &stage_dt](Field& Rs, double sdt) {
            stage_dt = sdt;
            engine_.cut_scale_residual(mesh_, Rs, sdt, first);
        };
    }
    // a moving cut-cell wall: the stages of this substep keep the wall's power and transpiration (for finest_moved)
    const bool move = cut && engine_.cut_moving() && static_cast<bool>(finest_moved);
    if (move) engine_.cut_record(true);
    double S;
    try {
        if (cfl) {
            *cfl = scheme_.step(Ul, res, min_delta_, t, t_max_, dt_max_);
            dt = cfl->dt;
            S = cfl->s_max;
        } else {
            S = scheme_.advance_fixed_dt(Ul, res, dt);
        }
    } catch (...) {
        if (cut) scheme_.post_stage = outer;
        if (cut) scheme_.scale_residual = outer_scale;
        if (move) engine_.cut_record(false);
        throw;
    }
    if (cut) scheme_.post_stage = outer;
    if (cut) scheme_.scale_residual = outer_scale;
    if (move) engine_.cut_record(false);
    scheme_.swap_work(work_[static_cast<size_t>(l)]);
    if (stage != weights.size()) throw std::logic_error("CellAdvance: the scheme made fewer stages than it declares");
    if (!whole) copy_states(Ul.data(), e - b, mesh_.U.data() + b);   // the result, not the last stage's input
    if (par) {
        ProfileScope ps(Section::AmrExchange);
        par->exchange_final(l);
        halo_is_new_ = cfl != nullptr && !engine_.has_body();
    }
    if (move) finest_moved(t + dt, dt);   // the wall follows the body (before the forcing: the ghost fill of the new pose)
    if (sst) sst_ready(mesh_.U, true);
    if (!cfl) {   // for the passes of the other levels
        ProfileScope ps(Section::AmrForce);
        engine_.force_level(mesh_, mesh_.U, l);
    }
    return S;
}

}   // namespace fv
