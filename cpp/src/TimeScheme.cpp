#include "fv/TimeScheme.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <cctype>
#include <cstdint>
#include <stdexcept>

#include "SchemesSimd.hpp"
#include "fv/Profile.hpp"

namespace fv {

namespace {

// Guard against S_max -> 0 in the CFL time-step formula.
constexpr double kDtEps = 1e-10;

inline int isize(const Field& f) { return static_cast<int>(f.size()); }

// A field of at least this many bytes is not kept in the last-level cache between two passes: its pure outputs are written past the caches.
constexpr size_t kStreamBytes = size_t(32) << 20;

// out = a + s * b
void axpy(Field& out, const Field& a, double s, const Field& b) {
    ProfileScope profile(Section::UpdateAxpy);
    const int n = isize(a);
    out.resize(a.size());
#ifdef FV_SIMD
    // A separate output that does not fit the cache (the first stage of SSP-RK2 / RK3): the old values of `out` are never read, so the
    // stores skip the write-allocate read. Same operations per element, so the same bits; any split of the range gives them.
    if (&out != &a && &out != &b && out.size() * sizeof(State) >= kStreamBytes && detail::simd_available()) {
        double* o = out[0].data();
        const double* pa = a[0].data();
        const double* pb = b[0].data();
        const long total = static_cast<long>(n) * kNVar;
#pragma omp parallel
        {
#ifdef _OPENMP
            const long nt = omp_get_num_threads(), t = omp_get_thread_num();
#else
            const long nt = 1, t = 0;
#endif
            const long lo = total * t / nt, hi = total * (t + 1) / nt;
            long i = lo;
            for (; i < hi && (reinterpret_cast<std::uintptr_t>(o + i) & 31) != 0; ++i) o[i] = pa[i] + s * pb[i];
            const long m = (hi - i) & ~3L;
            if (m > 0) detail::axpy_stream_simd(o + i, pa + i, s, pb + i, static_cast<size_t>(m));
            for (i += m; i < hi; ++i) o[i] = pa[i] + s * pb[i];
        }
        return;
    }
#endif
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c)
        for (int q = 0; q < kNVar; ++q) out[c][q] = a[c][q] + s * b[c][q];
}

// out = a * u0 + b * e: a stage's combination with its (redistributed) forward-Euler part e
void euler_combine(Field& out, const Field& u0, double a, const Field& e, double b) {
    const int n = isize(out);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c)
        for (int q = 0; q < kNVar; ++q) out[c][q] = a * u0[c][q] + b * e[c][q];
}

// out = a * u0 + b * (v + dt * R) into a separate field: the guarded stages keep their inputs for a repeat. The expression is that of
// ssp_combine / ssp3_combine, so a stage nothing was repaired in has the same bits as the unguarded one.
void stage_combine(Field& out, const Field& u0, double a, const Field& v, double b, double dt, const Field& R) {
    const int n = isize(u0);
    out.resize(u0.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c)
        for (int q = 0; q < kNVar; ++q) out[c][q] = a * u0[c][q] + b * (v[c][q] + dt * R[c][q]);
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}   // namespace

TimeSchemeType parse_time_scheme(const std::string& s_in) {
    const std::string s = lower(s_in);
    if (s == "explicit euler" || s == "euler" || s == "explicit_euler") return TimeSchemeType::ExplicitEuler;
    if (s == "ssp runge-kutta 2" || s == "ssprk2" || s == "rk2") return TimeSchemeType::SSPRK2;
    if (s == "ssp runge-kutta 3" || s == "ssprk3" || s == "rk3") return TimeSchemeType::SSPRK3;
    throw std::invalid_argument("Unknown time scheme: '" + s_in + "'");
}

void TimeScheme::stage_axpy(Field& out, const Field& v, double dt, Field& R) {
    if (scale_residual) scale_residual(R, dt);
    axpy(out, v, dt, R);
}

void TimeScheme::repair(const Field& cand, const std::function<void()>& again) {
    for (int it = 0; it < kMaxRepairs && guard_->mark(cand); ++it) again();
    guard_->clear();
}

void TimeScheme::guard_euler(Field& out, const Field& v, double dt, Field& R, const std::function<void()>& rerun) {
    stage_axpy(out, v, dt, R);
    if (!post_stage) {
        repair(out, [&] {
            rerun();
            stage_axpy(out, v, dt, R);
        });
        return;
    }
    post_stage(out);
    repair(out, [&] {
        rerun();
        stage_axpy(out, v, dt, R);
        post_stage(out);
    });
}

void TimeScheme::guard_combine(Field& out, const Field& u0, double a, const Field& v, double b, double dt, Field& R,
                               const std::function<void()>& rerun) {
    if (!post_stage) {
        stage_combine(out, u0, a, v, b, dt, R);
        repair(out, [&] {
            rerun();
            stage_combine(out, u0, a, v, b, dt, R);
        });
        return;
    }
    const auto make = [&] {   // (the operations of the unguarded stage with post_stage)
        stage_axpy(h_, v, dt, R);
        post_stage(h_);
        out.resize(u0.size());
        euler_combine(out, u0, a, h_, b);
    };
    make();
    repair(out, [&] {
        rerun();
        make();
    });
}

double TimeScheme::step_size(double s, double min_delta, double t, double t_max, double dt_max) const {
    double dt = cfl * min_delta / (s + kDtEps);
    dt = std::min(dt, t_max - t);
    if (dt_max > 0.0) dt = std::min(dt, dt_max);
    return dt;
}

double TimeScheme::first_stage(const Field& U, const ResidualFn& res) {
    const bool use = offered_ && !guard_ && offer_time_ == stage_time && offer_R_.size() == U.size();
    offered_ = false;
    if (!use) return res(U, R1_);
    R1_.swap(offer_R_);
    return offer_s_;
}

double TimeScheme::advance_fixed_dt(Field& U, const ResidualFn& res, double dt) {
    const double s = res(U, R1_);
    stage_axpy(U, U, dt, R1_);
    if (post_stage) post_stage(U);
    done(0.0, 1.0, dt);
    return s;
}

// ---------------------------------------------------------------------------
// Explicit Euler
// ---------------------------------------------------------------------------

StepResult ExplicitEuler::step(Field& U, const ResidualFn& res, double min_delta, double t, double t_max, double dt_max) {
    stage_time = t;
    const double s = first_stage(U, res);
    const double dt = step_size(s, min_delta, t, t_max, dt_max);
    if (guard_) {
        guard_euler(g_, U, dt, R1_, [&] { res(U, R1_); });
        U.swap(g_);
        done(0.0, 1.0, dt);
        return {dt, s};
    }
    stage_axpy(U, U, dt, R1_);
    if (post_stage) post_stage(U);
    done(0.0, 1.0, dt);
    return {dt, s};
}

double ExplicitEuler::advance_fixed_dt(Field& U, const ResidualFn& res, double dt) {
    const double s = res(U, R1_);
    if (guard_) {
        guard_euler(g_, U, dt, R1_, [&] { res(U, R1_); });
        U.swap(g_);
        done(0.0, 1.0, dt);
        return s;
    }
    stage_axpy(U, U, dt, R1_);
    if (post_stage) post_stage(U);   // (as step(): the stage's new state, e.g. the cut-cell wall's small cells redistributed)
    done(0.0, 1.0, dt);
    return s;
}

// ---------------------------------------------------------------------------
// SSP-RK2 (Shu-Osher form)
// ---------------------------------------------------------------------------

namespace {
// U <- 0.5*U + 0.5*(U1 + dt*R2)
void ssp_combine(Field& U, const Field& U1, double dt, const Field& R2) {
    ProfileScope profile(Section::UpdateSspCombine);
    const int n = isize(U);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c)
        for (int q = 0; q < kNVar; ++q) U[c][q] = 0.5 * U[c][q] + 0.5 * (U1[c][q] + dt * R2[c][q]);
}
}   // namespace

StepResult SSPRK2::step(Field& U, const ResidualFn& res, double min_delta, double t, double t_max, double dt_max) {
    stage_time = t;
    const double s1 = first_stage(U, res);
    const double dt = step_size(s1, min_delta, t, t_max, dt_max);
    if (guard_) {
        guard_euler(tmp_, U, dt, R1_, [&] { res(U, R1_); });
    } else {
        stage_axpy(tmp_, U, dt, R1_);
        if (post_stage) post_stage(tmp_);
    }
    done(0.0, 1.0, dt);
    stage_time = t + dt;
    const double s2 = res(tmp_, R2_);
    if (guard_) {
        guard_combine(g_, U, 0.5, tmp_, 0.5, dt, R2_, [&] { res(tmp_, R2_); });
        U.swap(g_);
        done(0.5, 0.5, dt);
        return {dt, std::max(s1, s2)};
    }
    if (post_stage) {   // the stage's forward-Euler part redistributed, then the combination
        stage_axpy(g_, tmp_, dt, R2_);
        post_stage(g_);
        euler_combine(U, U, 0.5, g_, 0.5);
        done(0.5, 0.5, dt);
        return {dt, std::max(s1, s2)};
    }
    ssp_combine(U, tmp_, dt, R2_);
    done(0.5, 0.5, dt);
    return {dt, std::max(s1, s2)};
}

double SSPRK2::advance_fixed_dt(Field& U, const ResidualFn& res, double dt) {
    const double s = res(U, R1_);
    if (guard_) {
        guard_euler(tmp_, U, dt, R1_, [&] { res(U, R1_); });
    } else {
        stage_axpy(tmp_, U, dt, R1_);
        if (post_stage) post_stage(tmp_);   // (the post_stage calls of step())
    }
    done(0.0, 1.0, dt);
    res(tmp_, R2_);
    if (guard_) {
        guard_combine(g_, U, 0.5, tmp_, 0.5, dt, R2_, [&] { res(tmp_, R2_); });
        U.swap(g_);
        done(0.5, 0.5, dt);
        return s;
    }
    if (post_stage) {
        stage_axpy(g_, tmp_, dt, R2_);
        post_stage(g_);
        euler_combine(U, U, 0.5, g_, 0.5);
        done(0.5, 0.5, dt);
        return s;
    }
    ssp_combine(U, tmp_, dt, R2_);
    done(0.5, 0.5, dt);
    return s;
}

// ---------------------------------------------------------------------------
// SSP-RK3 (Shu-Osher form)
//   U1 = U + dt R(U);  U2 = 3/4 U + 1/4 (U1 + dt R(U1));  U^{n+1} = 1/3 U + 2/3 (U2 + dt R(U2))
// ---------------------------------------------------------------------------

namespace {
// out = a * u0 + b * (v + dt * R); out may be v or u0 (element-wise)
void ssp3_combine(Field& out, const Field& u0, double a, const Field& v, double b, double dt, const Field& R) {
    ProfileScope profile(Section::UpdateSsp3Combine);
    const int n = isize(out);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c)
        for (int q = 0; q < kNVar; ++q) out[c][q] = a * u0[c][q] + b * (v[c][q] + dt * R[c][q]);
}
}   // namespace

StepResult SSPRK3::step(Field& U, const ResidualFn& res, double min_delta, double t, double t_max, double dt_max) {
    stage_time = t;
    const double s1 = first_stage(U, res);
    const double dt = step_size(s1, min_delta, t, t_max, dt_max);
    if (guard_) {
        guard_euler(tmp_, U, dt, R1_, [&] { res(U, R1_); });
    } else {
        stage_axpy(tmp_, U, dt, R1_);
        if (post_stage) post_stage(tmp_);
    }
    done(0.0, 1.0, dt);
    stage_time = t + dt;
    const double s2 = res(tmp_, R2_);
    if (guard_) {
        guard_combine(g_, U, 0.75, tmp_, 0.25, dt, R2_, [&] { res(tmp_, R2_); });
        tmp_.swap(g_);
    } else if (post_stage) {
        stage_axpy(g_, tmp_, dt, R2_);
        post_stage(g_);
        euler_combine(tmp_, U, 0.75, g_, 0.25);
    } else {
        ssp3_combine(tmp_, U, 0.75, tmp_, 0.25, dt, R2_);
    }
    done(0.75, 0.25, dt);
    stage_time = t + 0.5 * dt;
    const double s3 = res(tmp_, R2_);
    if (guard_) {
        guard_combine(g_, U, 1.0 / 3.0, tmp_, 2.0 / 3.0, dt, R2_, [&] { res(tmp_, R2_); });
        U.swap(g_);
        done(1.0 / 3.0, 2.0 / 3.0, dt);
        return {dt, std::max(s1, std::max(s2, s3))};
    }
    if (post_stage) {
        stage_axpy(g_, tmp_, dt, R2_);
        post_stage(g_);
        euler_combine(U, U, 1.0 / 3.0, g_, 2.0 / 3.0);
        done(1.0 / 3.0, 2.0 / 3.0, dt);
        return {dt, std::max(s1, std::max(s2, s3))};
    }
    ssp3_combine(U, U, 1.0 / 3.0, tmp_, 2.0 / 3.0, dt, R2_);
    done(1.0 / 3.0, 2.0 / 3.0, dt);
    return {dt, std::max(s1, std::max(s2, s3))};
}

double SSPRK3::advance_fixed_dt(Field& U, const ResidualFn& res, double dt) {
    const double s = res(U, R1_);
    if (guard_) {
        guard_euler(tmp_, U, dt, R1_, [&] { res(U, R1_); });
    } else {
        stage_axpy(tmp_, U, dt, R1_);
        if (post_stage) post_stage(tmp_);   // (the post_stage calls of step())
    }
    done(0.0, 1.0, dt);
    res(tmp_, R2_);
    if (guard_) {
        guard_combine(g_, U, 0.75, tmp_, 0.25, dt, R2_, [&] { res(tmp_, R2_); });
        tmp_.swap(g_);
    } else if (post_stage) {
        stage_axpy(g_, tmp_, dt, R2_);
        post_stage(g_);
        euler_combine(tmp_, U, 0.75, g_, 0.25);
    } else {
        ssp3_combine(tmp_, U, 0.75, tmp_, 0.25, dt, R2_);
    }
    done(0.75, 0.25, dt);
    res(tmp_, R2_);
    if (guard_) {
        guard_combine(g_, U, 1.0 / 3.0, tmp_, 2.0 / 3.0, dt, R2_, [&] { res(tmp_, R2_); });
        U.swap(g_);
        done(1.0 / 3.0, 2.0 / 3.0, dt);
        return s;
    }
    if (post_stage) {
        stage_axpy(g_, tmp_, dt, R2_);
        post_stage(g_);
        euler_combine(U, U, 1.0 / 3.0, g_, 2.0 / 3.0);
        done(1.0 / 3.0, 2.0 / 3.0, dt);
        return s;
    }
    ssp3_combine(U, U, 1.0 / 3.0, tmp_, 2.0 / 3.0, dt, R2_);
    done(1.0 / 3.0, 2.0 / 3.0, dt);
    return s;
}

std::unique_ptr<TimeScheme> make_time_scheme(TimeSchemeType type, double cfl) {
    switch (type) {
    case TimeSchemeType::SSPRK2: return std::make_unique<SSPRK2>(cfl);
    case TimeSchemeType::SSPRK3: return std::make_unique<SSPRK3>(cfl);
    default: return std::make_unique<ExplicitEuler>(cfl);
    }
}

}   // namespace fv
