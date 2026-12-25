// The k-omega SST model on the leaves (Sst.hpp): eddy viscosity, fluxes and sources of rho k and rho omega, and the wall model of the
// no-slip sides of the domain. On the face list, a mesh of one level, 2-D.
//
// At a no-slip side the wall law gives the shear from the leaf 2.5 cells out (NavierStokes::kChannelSampleCell). The flow slides along
// the wall: the velocity gradient of the leaf beside it is the difference with its neighbour. omega is set in the leaves below the
// sample; k is free, with no flux through the wall.
#include "fv/CellFlux.hpp"
#include "fv/ViscousBound.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fv {

namespace {

constexpr int kSample = NavierStokes::kChannelSampleCell;

bool is_inlet(BCType t) { return t == BCType::VelInlet || t == BCType::MassflowInlet || t == BCType::TotalInlet; }

}   // namespace

// The leaf `steps` cells further from the side `side` than leaf c.
int CellFluxEngine::inward_leaf(int c, Face side, int steps) const {
    for (int q = 0; q < steps; ++q) {
        c = nbr_[static_cast<size_t>(ns_) * c + (static_cast<int>(side) ^ 1)];
        if (c < 0 || c >= nleaf_) throw std::logic_error("CellFluxEngine: the sampled cell of the wall model is not in the mesh");
    }
    return c;
}

// The wall law at a no-slip side from the state W of the sampled leaf, whose cells have the width h across the side.
CutWall3::WallSample CellFluxEngine::sst_wall(const State& W, int axis, double h) const {
    const double cp = eos_.transport_law().thermal_conductivity(1.0, 1.0);
    State along{};   // (channel_sample takes the tangential velocity from the slots 1 and 4)
    along[0] = W[0];
    along[1] = W[axis == 0 ? 2 : 1];
    along[3] = W[3];
    return CutWall3::channel_sample(along, NavierStokes::channel_sample_height(h), phys_.sst->mu, cp, phys_.ns->prandtl());
}

// The distances to the wall and the leaves below the samples; again after every change of the leaves this engine holds.
void CellFluxEngine::sst_setup(const CellMesh& m) {
    if (sst_leaf_.size() == static_cast<size_t>(nleaf_) && sst_version_ == m.version) return;
    if (m.max_level != 0 || m.dim != 2 || has_body()) throw std::logic_error("the SST model runs on a uniform 2-D mesh without a body");
    sst_version_ = m.version;
    sst_leaf_.assign(static_cast<size_t>(nleaf_), SstLeaf{});
    sst_near_.clear();
    const int n[2] = {m.nx, m.ny};
    const double h[2] = {m.dx(0), m.dy(0)};
    for (int c = 0; c < nleaf_; ++c) {
        const int at[2] = {m.ci[static_cast<size_t>(c)], m.cj[static_cast<size_t>(c)]};
        double d = std::numeric_limits<double>::infinity();
        for (int s = 0; s < 4; ++s) {
            if (bc_.type(static_cast<Face>(s)) != BCType::NoSlip) continue;
            const int axis = s / 2, from = s % 2 ? n[axis] - 1 - at[axis] : at[axis];
            d = std::min(d, (from + 0.5) * h[axis]);
            if (from < kSample) sst_near_.push_back({c, s, from});
        }
        sst_leaf_[static_cast<size_t>(c)].d = phys_.sst->distance ? phys_.sst->distance(m.xc(c), m.yc(c)) : d;
    }
}

// Put k and omega back into their range after an update and set omega below the samples (the owned leaves of level l). U: the flow at
// the same stage, valid on the halo too.
void CellFluxEngine::sst_limit(CellMesh& m, const Field& U, int l) {
    sst_setup(m);
    const SstModel& sst = *phys_.sst;
    const int cb = owned_begin(l), ce = owned_end(l);
#pragma omp parallel for schedule(static) if (ce - cb >= kOmpMinWork)
    for (int c = cb; c < ce; ++c) {
        State& T = m.T[static_cast<size_t>(c)];
        const double rho = U[static_cast<size_t>(c)][0];
        if (T[0] < 0.0) T[0] = 0.0;   // (a NaN stays, for the scan)
        const double least = std::max(rho * T[0] / (SstModel::kMaxRatio * sst.mu), 1e-10 * sst.omega_in) * rho;
        if (T[1] < least) T[1] = least;
    }
    for (int pass = 0; pass < 2; ++pass)   // (a leaf near two walls takes the larger value: the first pass clears, the second one raises)
        for (const SstNear& w : sst_near_) {
            if (w.leaf < cb || w.leaf >= ce) continue;
            double& t = m.T[static_cast<size_t>(w.leaf)][1];
            if (pass == 0) {
                t = 0.0;
                continue;
            }
            const int axis = w.side / 2;
            const double h = axis == 0 ? m.dx(l) : m.dy(l), rho = U[static_cast<size_t>(w.leaf)][0];
            const State W = eos_.cons_to_prim(U[static_cast<size_t>(inward_leaf(w.leaf, static_cast<Face>(w.side), kSample - w.from))]);
            const CutWall3::WallSample s = sst_wall(W, axis, h);
            t = std::max(t, rho * SstModel::wall_omega(sst.mu / rho, std::sqrt(s.tau / s.rho), (w.from + 0.5) * h));
        }
}

// k, omega, the eddy viscosity and the sources of `cells`; it follows cell_quantities on the same leaves. The velocity gradients of the
// leaves beside a no-slip side become those of a flow that slides along it.
void CellFluxEngine::sst_cells(const CellMesh& m, const std::vector<int>& cells) {
    sst_setup(m);
    const SstModel& sst = *phys_.sst;
    const Field &U = *us_, &T = m.T;
    if (T.size() != static_cast<size_t>(nleaf_)) throw std::logic_error("CellFluxEngine: the mesh has no k and omega");
    for (const SstNear& w : sst_near_) {
        if (w.from != 0) continue;
        const int in = nbr_[4 * static_cast<size_t>(w.leaf) + (w.side ^ 1)];
        if (in < 0 || in >= nleaf_) continue;   // (a leaf at the edge of this rank's share: nothing of this rank reads it)
        const double sign = w.side % 2 ? -1.0 : 1.0;
        const auto velocity = [&](int c, int q) { return U[static_cast<size_t>(c)][static_cast<size_t>(q)] / U[static_cast<size_t>(c)][0]; };
        if (w.side < 2) dvdx_[static_cast<size_t>(w.leaf)] = sign * (velocity(in, 2) - velocity(w.leaf, 2)) / m.dx(0);
        else dudy_[static_cast<size_t>(w.leaf)] = sign * (velocity(in, 1) - velocity(w.leaf, 1)) / m.dy(0);
    }
    const int n = static_cast<int>(cells.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int i = 0; i < n; ++i) {
        const size_t c = static_cast<size_t>(cells[static_cast<size_t>(i)]);
        SstLeaf& L = sst_leaf_[c];
        const double rho = U[c][0], k = T[c][0] / rho, w = T[c][1] / rho;
        double kn[4], wn[4];
        for (int s = 0; s < 4; ++s) {
            const int code = nbr_[4 * c + static_cast<size_t>(s)];
            if (code >= 0 && code < nleaf_) {
                const size_t q = static_cast<size_t>(code);
                kn[s] = T[q][0] / U[q][0];
                wn[s] = T[q][1] / U[q][0];
            } else {
                kn[s] = wn[s] = std::numeric_limits<double>::quiet_NaN();
            }
        }
        for (int s = 0; s < 4; ++s) {
            if (nbr_[4 * c + static_cast<size_t>(s)] != -1) continue;   // a side of the domain
            const BCType t = bc_.type(static_cast<Face>(s));
            // an inlet holds the free stream on the side, a wall gives the one-sided difference, the others no gradient
            kn[s] = is_inlet(t) ? 2.0 * sst.k_in - k : t == BCType::NoSlip ? 2.0 * k - kn[s ^ 1] : k;
            wn[s] = is_inlet(t) ? 2.0 * sst.omega_in - w : t == BCType::NoSlip ? 2.0 * w - wn[s ^ 1] : w;
        }
        const double hx = 2.0 * m.dx(0), hy = 2.0 * m.dy(0);
        const double grad = (kn[1] - kn[0]) / hx * ((wn[1] - wn[0]) / hx) + (kn[3] - kn[2]) / hy * ((wn[3] - wn[2]) / hy);
        L.k = k;
        L.w = w;
        L.p = sst.evaluate(rho, k, w, L.d, std::abs(dvdx_[c] - dudy_[c]), grad);
    }
}

// The viscous fluxes of the no-slip sides: the shear of the wall law, no heat flux. Returns the time-step speed of their leaves with the
// viscosity that shear stands for.
double CellFluxEngine::sst_wall_fluxes(const CellMesh& m, const std::vector<int>& faces) {
    double s_max = 0.0;
    const double mu = phys_.sst->mu, k_cond = eos_.transport_law().thermal_conductivity(mu, phys_.ns->prandtl());
    for (const int f : faces) {
        const CellFace& face = m.faces[static_cast<size_t>(f)];
        if (face.kind != CellFaceKind::Boundary || bc_.type(face.side) != BCType::NoSlip) continue;
        const bool low = face.left < 0;
        const int c = low ? face.right : face.left, axis = face.axis;
        const double h = axis == 0 ? m.dx(face.level) : m.dy(face.level);
        const State W = eos_.cons_to_prim((*us_)[static_cast<size_t>(inward_leaf(c, face.side, kSample))]);
        const CutWall3::WallSample s = sst_wall(W, axis, h);
        const double u = W[axis == 0 ? 2 : 1], drag = u != 0.0 ? s.tau / std::abs(u) : mu / s.h;
        State F{};
        F[axis == 0 ? 2 : 1] = (low ? 1.0 : -1.0) * drag * u * face.length;
        Fv_[static_cast<size_t>(f)] = F;
        s_max = std::max(s_max, viscous_cell_speed(eos_, std::max(mu, drag * s.h), k_cond, (*us_)[static_cast<size_t>(c)], m.dx(face.level), m.dy(face.level)));
    }
    return s_max;
}

// The time-step speed of the leaves cb .. ce - 1 with the eddy viscosity (viscous_speed without the model).
double CellFluxEngine::sst_speed(const CellMesh& m, int cb, int ce) const {
    const double mu = phys_.sst->mu;
    const double k_cond = eos_.transport_law().thermal_conductivity(mu, phys_.ns->prandtl()), k_turb = eos_.transport_law().thermal_conductivity(1.0, SstModel::kPrandtl);
    double s_max = 0.0;
#pragma omp parallel if (ce - cb >= kOmpMinWork)
    {
        double local = 0.0;
#pragma omp for schedule(static) nowait
        for (int c = cb; c < ce; ++c) {
            const size_t q = static_cast<size_t>(c);
            const double mu_t = sst_leaf_[q].p.mu_t;
            local = std::max(local, viscous_cell_speed(eos_, mu + mu_t, k_cond + mu_t * k_turb, (*us_)[q], m.dx(m.level[q]), m.dy(m.level[q])));
        }
#pragma omp critical(fv_cellsst_speed)
        s_max = std::max(s_max, local);
    }
    return s_max;
}

// The fluxes of rho k and rho omega (times the face's length): carried by the mass flux of the Riemann solver, so that a uniform k or
// omega stays uniform, with the limited value of the side the flow comes from; diffused with the mean diffusivity of the two leaves.
void CellFluxEngine::sst_fluxes(const CellMesh& m, const std::vector<int>& faces) {
    const SstModel& sst = *phys_.sst;
    const Limiter lim = muscl_ ? muscl_->limiter() : Limiter::Minmod;
    const Field &U = *us_, &T = m.T;
    if (sst_flux_.size() != m.faces.size()) sst_flux_.resize(m.faces.size());
    const int n = static_cast<int>(faces.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int i = 0; i < n; ++i) {
        const size_t f = static_cast<size_t>(faces[static_cast<size_t>(i)]);
        const CellFace& face = m.faces[f];
        const double mass = F_[f][0], h = face.axis == 0 ? m.dx(face.level) : m.dy(face.level);
        std::array<double, 2>& F = sst_flux_[f];
        if (face.kind == CellFaceKind::Boundary) {
            const bool low = face.left < 0;
            const SstLeaf& L = sst_leaf_[static_cast<size_t>(low ? face.right : face.left)];
            const bool inlet = is_inlet(bc_.type(face.side)), enters = inlet && (low ? mass > 0.0 : mass < 0.0);
            const double out[2] = {sst.k_in, sst.omega_in}, in[2] = {L.k, L.w}, g[2] = {L.p.gk, L.p.gw};
            for (int q = 0; q < 2; ++q) {
                const double slope = inlet ? (low ? in[q] - out[q] : out[q] - in[q]) / (0.5 * h) : 0.0;   // (elsewhere no diffusion through the side)
                F[static_cast<size_t>(q)] = (mass * (enters ? out[q] : in[q]) - g[q] * slope) * face.length;
            }
            continue;
        }
        const std::array<int, 4>& s = stencil_[f];
        const SstLeaf &L = sst_leaf_[static_cast<size_t>(face.left)], &R = sst_leaf_[static_cast<size_t>(face.right)];
        for (int q = 0; q < 2; ++q) {
            const auto at = [&](int j) {
                const size_t c = static_cast<size_t>(s[static_cast<size_t>(j)]);
                return T[c][static_cast<size_t>(q)] / U[c][0];
            };
            const double a = q == 0 ? L.k : L.w, b = q == 0 ? R.k : R.w;
            double carried = mass > 0.0 ? a : b;
            if (muscl_) carried = mass > 0.0 ? a + 0.5 * apply_limiter(lim, a - at(0), b - a) : b - 0.5 * apply_limiter(lim, at(3) - b, b - a);
            const double g = q == 0 ? 0.5 * (L.p.gk + R.p.gk) : 0.5 * (L.p.gw + R.p.gw);
            F[static_cast<size_t>(q)] = (mass * carried - g * (b - a) / h) * face.length;
        }
    }
}

// The residual of rho k and rho omega without their sources (slots 0 and 1 of sst_R_) from the fluxes of the last pass, and that of the
// density (slot 2) from the residual of the flow, `flow` = its entry of the first owned leaf.
void CellFluxEngine::sst_gather(const CellMesh& m, int l, const State* flow) {
    const int cb = owned_begin(l), ce = owned_end(l);
    sst_R_.resize(static_cast<size_t>(nleaf_));
#pragma omp parallel for schedule(static) if (ce - cb >= kOmpMinWork)
    for (int c = cb; c < ce; ++c) {
        const double inv = 1.0 / m.area(c);
        for (size_t q = 0; q < 2; ++q) {
            const auto flux = [&](int s) { return sst_flux_[static_cast<size_t>(m.side_face[static_cast<size_t>(m.side_ptr[static_cast<size_t>(4 * c + s)])])][q]; };
            sst_R_[static_cast<size_t>(c)][q] = ((0.0 - (flux(1) - flux(0))) - (flux(3) - flux(2))) * inv;
        }
        sst_R_[static_cast<size_t>(c)][2] = flow[c - cb][0];
        if (phys_.sst->source) {
            double add[2] = {0.0, 0.0};
            phys_.sst->source(m.xc(c), m.yc(c), add);
            for (size_t q = 0; q < 2; ++q) sst_R_[static_cast<size_t>(c)][q] += add[q];
        }
    }
}

void CellFluxEngine::sst_begin(const CellMesh& m, int l) {
    if (m.T.size() != static_cast<size_t>(nleaf_)) throw std::logic_error("CellFluxEngine: the mesh has no k and omega");
    sst_T0_.assign(m.T.begin() + owned_begin(l), m.T.begin() + owned_end(l));
}

void CellFluxEngine::sst_update(CellMesh& m, int l, double a, double b, double dt) {
    const int cb = owned_begin(l), ce = owned_end(l);
#pragma omp parallel for schedule(static) if (ce - cb >= kOmpMinWork)
    for (int c = cb; c < ce; ++c) {
        State& T = m.T[static_cast<size_t>(c)];
        const State &T0 = sst_T0_[static_cast<size_t>(c - cb)], &R = sst_R_[static_cast<size_t>(c)];
        const SstModel::Point& p = sst_leaf_[static_cast<size_t>(c)].p;
        // d(rho k)/dt = k d(rho)/dt + rho dk/dt, the destruction implicit in the second part only: without sources a uniform k follows rho, and
        // a steady state (fluxes + sources = 0) does not depend on dt
        const double S[2] = {p.sk, p.sw}, J[2] = {p.jk, p.jw}, value[2] = {sst_leaf_[static_cast<size_t>(c)].k, sst_leaf_[static_cast<size_t>(c)].w};
        for (size_t q = 0; q < 2; ++q) {
            const double with_rho = value[q] * R[2];
            T[q] = a * T0[q] + b * (T[q] + dt * (with_rho + (R[q] - with_rho + S[q]) / (1.0 + dt * J[q])));
        }
    }
}

std::vector<std::pair<int, CutWall3::WallSample>> CellFluxEngine::sst_wall_samples(const CellMesh& m, const Field& U) {
    sst_setup(m);
    std::vector<std::pair<int, CutWall3::WallSample>> out;
    for (const SstNear& w : sst_near_) {
        if (w.from != 0 || w.leaf < owned_begin(0) || w.leaf >= owned_end(0)) continue;
        const int axis = w.side / 2;
        const State W = eos_.cons_to_prim(U[static_cast<size_t>(inward_leaf(w.leaf, static_cast<Face>(w.side), kSample))]);
        out.push_back({w.leaf, sst_wall(W, axis, axis == 0 ? m.dx(0) : m.dy(0))});
    }
    return out;
}

}   // namespace fv
