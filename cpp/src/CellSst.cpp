// The k-omega SST model on the leaves (Sst.hpp): eddy viscosity, fluxes and sources of rho k and rho omega, and the wall model of the
// no-slip sides of the domain and of an immersed body. The leaves in tiles (CellTiles.cpp) get their fluxes there, the others here.
//
// At a no-slip side the wall law gives the shear from the leaf 2.5 cells out (NavierStokes::kChannelSampleCell). The flow slides along
// the wall: the velocity gradient of the leaf beside it is the difference with its neighbour. omega is set in the leaves below the
// sample; k is free, with no flux through the wall. On an adaptive mesh the leaves within kSstWallCells of such a side are at the finest
// level (CellAdaptor::set_wall_sides), so the sample is a leaf of the same size.
//
// A side that moves along itself (moving_wall, a road) is such a wall too, with the velocity seen from it. It is not refined: far from a body the stream moves with
// it. The law then reads the third cell of the leaf's own level, or what the mesh has there: finer leaves (the mean of those nearest to the road) or a coarser one.
//
// At a body the cut-cell wall slides (CutWall2::Options::slide): each cut cell reads the wall law in a fluid cell about 2.5 cells out along its
// normal, the leaves nearer than two cells get omega from the nearest cut cell's shear, k and omega cross the wetted part of the faces alone, and
// the small cells are redistributed with their mass.
//
// At a level jump a virtual cell holds the mean of its finer leaves, or the coarse leaf's k and omega with its limited slopes.
#include "SchemesSimd.hpp"
#include "fv/CellFlux.hpp"
#include "fv/ParallelScan.hpp"
#include "fv/Switches.hpp"
#include "fv/ViscousBound.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fv {

namespace {

constexpr int kSample = NavierStokes::kChannelSampleCell;

// The width of a leaf of level l along the axis.
double width(const CellMesh& m, int axis, int l) { return axis == 0 ? m.dx(l) : axis == 1 ? m.dy(l) : m.dz(l); }

// The z of a leaf's centre, 0 in 2-D (the hooks of the tests).
double height(const CellMesh& m, int c) { return m.dim == 3 ? m.zc(c) : 0.0; }

bool is_inlet(BCType t) { return t == BCType::VelInlet || t == BCType::MassflowInlet || t == BCType::TotalInlet; }

// Points of the model gathered to be evaluated together (four at a time where the CPU can), each as SstModel::evaluate does it.
struct SstBatch {
    static constexpr int kSize = 64;
    int n = 0, leaf[kSize];
    double in[6][kSize];    // rho, k, omega, distance, vorticity, grad k . grad omega
    double f1[kSize], f2[kSize], cross[kSize];
    double out[7][kSize];   // mu_t, gk, gw, sk, sw, jk, jw
    void put(int c, double rho, double k, double w, double d, double vorticity, double grad) {
        const double v[6] = {rho, k, w, d, vorticity, grad};
        leaf[n] = c;
        for (int q = 0; q < 6; ++q) in[q][n] = v[q];
        ++n;
    }
    void evaluate(const SstModel& sst) {
        int done = 0;
#ifdef FV_SIMD
        if (detail::simd_available()) {
            const detail::SstConstants c = sst_constants(sst);
            done = n & ~3;
            const double* const v[6] = {in[0], in[1], in[2], in[3], in[4], in[5]};
            double* const o[7] = {out[0], out[1], out[2], out[3], out[4], out[5], out[6]};
            detail::sst_arguments_simd(c, v, done, f1, f2, cross);
            for (int q = 0; q < done; ++q) f1[q] = std::tanh(f1[q]);
            for (int q = 0; q < done; ++q) f2[q] = in[4][q] <= SstModel::kA1 * in[2][q] ? 1.0 : std::tanh(f2[q]);   // (as SstModel::evaluate)
            detail::sst_points_simd(c, v, f1, f2, cross, done, o);
        }
#endif
        for (int q = done; q < n; ++q) {
            const SstModel::Point p = sst.evaluate(in[0][q], in[1][q], in[2][q], in[3][q], in[4][q], in[5][q]);
            const double v[7] = {p.mu_t, p.gk, p.gw, p.sk, p.sw, p.jk, p.jw};
            for (int j = 0; j < 7; ++j) out[j][q] = v[j];
            f1[q] = p.f1;
        }
        if (sst.no_sources)
            for (int j = 3; j < 7; ++j) std::fill(out[j], out[j] + n, 0.0);
    }
    void store(std::vector<std::array<double, 4>>& eddy, std::vector<std::array<double, 4>>& rate) const {
        for (int q = 0; q < n; ++q) {
            const size_t c = static_cast<size_t>(leaf[q]);
            eddy[c] = {out[0][q], out[1][q], out[2][q], f1[q]};
            rate[c] = {out[3][q], out[4][q], out[5][q], out[6][q]};
        }
    }
#ifdef FV_SIMD
    static detail::SstConstants sst_constants(const SstModel& s) {
        return {s.mu, SstModel::kBetaStar, SstModel::kA1, SstModel::kProductionLimit, {SstModel::kSigmaK[0], SstModel::kSigmaK[1]}, {SstModel::kSigmaW[0], SstModel::kSigmaW[1]},
                {SstModel::kBeta[0], SstModel::kBeta[1]}, {SstModel::gamma(0), SstModel::gamma(1)}};
    }
#endif
};

}   // namespace

// The leaf `steps` cells further from the side `side` than leaf c.
int CellFluxEngine::inward_leaf(int c, Face side, int steps) const {
    for (int q = 0; q < steps; ++q) {
        c = nbr_[static_cast<size_t>(ns_) * c + (static_cast<int>(side) ^ 1)];
        if (c < 0 || c >= nleaf_) throw std::logic_error("CellFluxEngine: the sampled cell of the wall model is not in the mesh");
    }
    return c;
}

// The wall law at a side normal to `axis` from the state W at the height y over it.
CutWall3::WallSample CellFluxEngine::sst_wall(const State& W, int axis, double y) const {
    const double cp = eos_.transport_law().thermal_conductivity(1.0, 1.0);
    State along{};   // (channel_sample takes the tangential velocity from the slots 1 and 4)
    along[0] = W[0];
    along[3] = W[3];
    const double u = along[1] = W[kMom[transverse1(axis)]];
    if (dim_ == 2) return CutWall3::channel_sample(along, y, phys_.sst->mu, cp, phys_.ns->prandtl());
    // (the speed by a square root, which rounds alike everywhere, the graphics card included: hypot does not)
    const double v = W[kMom[transverse2(axis)]], speed = along[1] = std::sqrt(u * u + v * v);
    CutWall3::WallSample s = CutWall3::channel_sample(along, y, phys_.sst->mu, cp, phys_.ns->prandtl());
    s.tx = speed > 0.0 ? -s.tau * u / speed : 0.0;
    return s;
}

// Leaf c is `from` cells of its size from the road `side`: the leaves its wall law reads. Two cells across the road from a common edge of the mesh on are
// siblings, so the second cell is a leaf of the same level or finer ones, and only the third can be a coarser leaf.
CellFluxEngine::SstRoad CellFluxEngine::sst_road_sample(const CellMesh& m, int c, int side, int from) const {
    SstRoad r;
    r.leaf = c;
    r.side = side;
    r.from = from;
    const int axis = side / 2, l = m.level[static_cast<size_t>(c)];
    const double h = width(m, axis, l);
    const auto one = [&](int leaf, double y) {
        r.n = 1;
        r.at[0] = leaf;
        r.y = y;
    };
    int last = c, row = from;   // row: of `last`
    for (; row < kSample; ++row) {
        const int code = nbr_[static_cast<size_t>(ns_) * last + (side ^ 1)];
        if (code == kOutside) return r;
        if (code < 0) throw std::logic_error("CellFluxEngine: a road needs three cells over it");
        if (code < nleaf_) {
            if (sst_solid(code)) break;   // (a body close over the road: the last fluid cell below it)
            last = code;
            continue;
        }
        if (static_cast<size_t>(code - nleaf_) >= vroot_.size()) {   // a coarser leaf, across from `last`
            int at[3] = {m.ci[static_cast<size_t>(last)], m.cj[static_cast<size_t>(last)], dim_ == 3 ? m.ck[static_cast<size_t>(last)] : 0};
            at[axis] += side % 2 ? -1 : 1;
            const int coarse = m.covering(l, at[0], at[1], at[2]);
            if (coarse >= 0) one(coarse, 3.0 * h);
            return r;
        }
        // finer leaves: those nearest to the road (leaves of the next level: they touch `last`)
        int at[3] = {2 * m.ci[static_cast<size_t>(last)], 2 * m.cj[static_cast<size_t>(last)], dim_ == 3 ? 2 * m.ck[static_cast<size_t>(last)] : 0};
        at[axis] += side % 2 ? -1 : 2;
        const int t1 = transverse1(axis), t2 = transverse2(axis);
        for (int b = 0; b < (dim_ == 3 ? 2 : 1); ++b)
            for (int a = 0; a < 2; ++a) {
                int q[3] = {at[0], at[1], at[2]};
                q[t1] += a;
                if (dim_ == 3) q[t2] += b;
                const int leaf = m.find(l + 1, q[0], q[1], q[2]);
                if (leaf < 0) {
                    r.n = 0;
                    return r;
                }
                r.at[static_cast<size_t>(r.n++)] = leaf;
            }
        r.y = (row + 1.25) * h;
        return r;
    }
    one(last, (row + 0.5) * h);
    if (!leaf_cut_.empty() && leaf_cut_[static_cast<size_t>(last)] >= 0)   // (a cut cell: its state is that at the centroid of its fluid)
        r.y = std::abs(sst_position(m, last)[static_cast<size_t>(axis)] - (side % 2 ? (axis == 0 ? m.x0 + m.Lx : axis == 1 ? m.y0 + m.Ly : m.z0 + m.Lz) : (axis == 0 ? m.x0 : axis == 1 ? m.y0 : m.z0)));
    return r;
}

CutWall3::WallSample CellFluxEngine::sst_road_law(const SstRoad& r, const Field& U, State& relative) const {
    if (r.n == 0) throw std::logic_error("CellFluxEngine: the sampled cell of the road's wall law is not in the mesh");
    State mean = U[static_cast<size_t>(r.at[0])];
    if (r.n > 1) {   // (in pairs: the mirrored flow gives the mirrored mean)
        const auto pair = [&](int a, int b, size_t q) { return U[static_cast<size_t>(r.at[static_cast<size_t>(a)])][q] + U[static_cast<size_t>(r.at[static_cast<size_t>(b)])][q]; };
        for (size_t q = 0; q < mean.size(); ++q) mean[q] = r.n == 2 ? 0.5 * pair(0, 1, q) : 0.25 * (pair(0, 1, q) + pair(2, 3, q));
    }
    relative = eos_.cons_to_prim(mean);
    relative[1] -= bc_.params().u_in;
    return sst_wall(relative, r.side / 2, r.y);
}

// The distances to the wall and the leaves below the samples; again after every change of the leaves this engine holds.
void CellFluxEngine::sst_setup(const CellMesh& m) {
    const bool known = sst_d_.size() == static_cast<size_t>(nleaf_) && sst_version_ == m.version;
    if (known && !sst_moved_ && !sst_coarse_) return;
    const bool finest = !known || sst_moved_, coarser = !known || sst_coarse_;
    const auto skip = [&](int c) { return !(m.level[static_cast<size_t>(c)] == m.max_level ? finest : coarser); };
    sst_version_ = m.version;
    sst_moved_ = sst_coarse_ = false;
    if (!known) {
        sst_d_.assign(static_cast<size_t>(nleaf_), 0.0);
        sst_eddy_.assign(static_cast<size_t>(nleaf_), {});
        sst_rate_.assign(static_cast<size_t>(nleaf_), {});
    }
    if (finest) sst_near_.clear();   // (of finest leaves only)
    sst_road_.clear();
    for (int s = 0; s < ns_; ++s) {
        if (bc_.type(static_cast<Face>(s)) != BCType::MovingWall) continue;
        const int axis = s / 2;
        for (int c = 0; c < nleaf_; ++c) {
            const int l = m.level[static_cast<size_t>(c)], n = axis == 0 ? m.nx_at(l) : axis == 1 ? m.ny_at(l) : m.nz_at(l);
            const int at = axis == 0 ? m.ci[static_cast<size_t>(c)] : axis == 1 ? m.cj[static_cast<size_t>(c)] : m.ck[static_cast<size_t>(c)], from = s % 2 ? n - 1 - at : at;
            if (from < kSample && !sst_solid(c)) sst_road_.push_back(sst_road_sample(m, c, s, from));
        }
    }
    std::stable_sort(sst_road_.begin(), sst_road_.end(), [](const SstRoad& a, const SstRoad& b) { return a.leaf < b.leaf; });
    int slides[6], nslides = 0;
    for (int s = 0; s < ns_; ++s)
        if (sst_slides(static_cast<Face>(s))) slides[nslides++] = s;
    for (int c = 0; c < nleaf_; ++c) {
        if (skip(c)) continue;
        const int l = m.level[static_cast<size_t>(c)];
        const int n[3] = {m.nx_at(l), m.ny_at(l), dim_ == 3 ? m.nz_at(l) : 1};
        const int at[3] = {m.ci[static_cast<size_t>(c)], m.cj[static_cast<size_t>(c)], dim_ == 3 ? m.ck[static_cast<size_t>(c)] : 0};
        double d = std::numeric_limits<double>::infinity();
        for (int q = 0; q < nslides; ++q) {
            const int s = slides[q];
            const int axis = s / 2, from = s % 2 ? n[axis] - 1 - at[axis] : at[axis];
            d = std::min(d, (from + 0.5) * width(m, axis, l));
            if (bc_.type(static_cast<Face>(s)) == BCType::MovingWall) continue;   // (sst_road_)
            if (from < kSample && l != m.max_level) throw std::logic_error("the SST model needs the leaves beside a no-slip side at the finest level");
            if (from < kSample) sst_near_.push_back({c, s, from});
        }
        sst_d_[static_cast<size_t>(c)] = phys_.sst->distance ? phys_.sst->distance(m.xc(c), m.yc(c), height(m, c)) : d;
    }
    if (finest) {
        if (!cut_ready_) sst_body_.clear();
        sst_bface_.clear();
    }
    sst_wall_of_.reset();
    if (!cut_ready_) return;
    // the distance to the body, from the centroid of the fluid of a cut cell
    const bool three = cut_wall3_ != nullptr;
    const Mesh& wm = three ? cut_wall3_->mesh() : cut_wall_->mesh();
    const std::vector<std::pair<int, double>>& samples = cut_samples();
    if (samples.size() != cut_cells().size()) throw std::logic_error("the SST model needs a wall built with the option slide");
    const auto cut_index = [&](int c) { return three ? cut_wall3_->geometry().cut_index(c) : cut_geo_->cut_index(c); };
    const auto wall_mid = [&](int k) {
        if (three) return cut_wall3_->geometry().wall_mid[static_cast<size_t>(k)];
        const auto& p = cut_geo_->wall_mid[static_cast<size_t>(k)];
        return std::array<double, 3>{p[0], p[1], 0.0};
    };
    const auto length = [&](double x, double y, double z) { return three ? std::sqrt(x * x + y * y + z * z) : std::hypot(x, y); };
    const int first[3] = {three ? cut_wall3_->geometry().i0 : cut_geo_->i0, three ? cut_wall3_->geometry().j0 : cut_geo_->j0, three ? cut_wall3_->geometry().k0 : 0};
    // cut_bface_ is sorted and unique. For a face shared by two band leaves keep the smaller wall index.
    std::vector<int> mine(finest ? m.faces.size() : 0, -1);
    if (finest)
        for (const int f : cut_bface_) mine[static_cast<size_t>(f)] = std::numeric_limits<int>::max();
    const auto take = [&](int wall_face, int index) {
        const int f = cut_wface_[static_cast<size_t>(wall_face)];
        if (f >= 0) mine[static_cast<size_t>(f)] = std::min(mine[static_cast<size_t>(f)], index);
    };
    for (const int c : !finest ? std::vector<int>{} : three ? cut_wall3_->band_cells() : cut_wall_->band_cells()) {
        const int i = c % wm.nx, j = (c / wm.nx) % wm.ny, k = c / (wm.nx * wm.ny);
        if (three) {
            const int wf[6] = {wm.xface(i, j, k), wm.xface(i + 1, j, k), wm.yface(i, j, k), wm.yface(i, j + 1, k), wm.zface(i, j, k), wm.zface(i, j, k + 1)};
            for (int s = 0; s < 6; ++s) take(wf[s], 6 * c + s);
        } else {
            for (const int q4 : {wm.xface(i, j), wm.xface(i + 1, j), wm.yface(i, j), wm.yface(i, j + 1)}) take(q4, q4);
        }
    }
    if (finest) {
        for (const int f : cut_bface_) {
            const int index = mine[static_cast<size_t>(f)];
            if (index != std::numeric_limits<int>::max()) sst_bface_.push_back({f, index});
        }
        const auto fluid = [&](int c) { return c >= 0 && c < nleaf_ && !sst_solid(c); };
        const auto position = [&](int leaf, int axis) {
            const int wc = leaf_cut_[static_cast<size_t>(leaf)];
            const size_t a = static_cast<size_t>(axis);
            const int k = wc < 0 ? -1 : cut_wall3_ ? cut_wall3_->geometry().cut_index(wc) : cut_geo_->cut_index(wc);
            if (k >= 0) return cut_wall3_ ? cut_wall3_->geometry().centroid[static_cast<size_t>(k)][a] : cut_geo_->centroid[static_cast<size_t>(k)][a];
            return axis == 0 ? m.xc(leaf) : axis == 1 ? m.yc(leaf) : height(m, leaf);
        };
        sst_bgeom_.resize(sst_bface_.size());
        const int nf = static_cast<int>(sst_bface_.size());
#pragma omp parallel for schedule(static) if (nf >= kOmpMinCellWork)
        for (int f = 0; f < nf; ++f) {
            const size_t k = static_cast<size_t>(f);
            const CellFace& face = m.faces[static_cast<size_t>(sst_bface_[k][0])];
            const int q4 = sst_bface_[k][1];
            const double wet = three ? cut_wall3_->geometry().face_beta(wm, q4 / 6, q4 % 6) : cut_geo_->beta[static_cast<size_t>(q4)];
            double h = 0.0;
            if (face.kind != CellFaceKind::Boundary && wet > 0.0 && fluid(face.left) && fluid(face.right)) {
                double apart = position(face.right, face.axis) - position(face.left, face.axis);
                if (face.axis == 2 && apart < 0.0) apart += m.Lz;   // (across the periodic seam)
                h = std::max(apart, 0.5 * (face.axis == 0 ? wm.dx : face.axis == 1 ? wm.dy : wm.dz));
            }
            sst_bgeom_[k] = {wet, h};
        }
    }
    // Only the finest leaves use the body's wall law. Keep their geometric distance from the parallel
    // search below. The model distance may include a closer domain wall or come from a supplied function.
    const int first_fine = finest ? m.level_begin[m.max_level] : nleaf_;
    const size_t nfine = static_cast<size_t>(nleaf_ - first_fine);
    std::vector<int> near(nfine, -1);
    std::vector<double> body_distance(nfine);
    bool same_samples = false;
    if (finest) {
        // Only this very wall gives the same numbering of cuts and the same eligible samples.
        std::shared_ptr<const void> geometry = cut_wall3_;
        if (!three) geometry = cut_wall_;
        same_samples = !sst_kept_.empty() && sst_geometry_.lock() == geometry;
        if (same_samples) {
            for (const SstBody& b : sst_body_) {
                if (b.leaf < first_fine) continue;   // removed by the remesh
                const size_t slot = static_cast<size_t>(b.leaf - first_fine);
                near[slot] = b.kc;
                body_distance[slot] = b.d;
            }
        }
        sst_geometry_ = geometry;
        sst_body_.clear();
    }
    const double clear = 1.01 * kSample * std::max({wm.dx, wm.dy, three ? wm.dz : 0.0});   // (farther than this is not beside the wall: the test below)
#pragma omp parallel for schedule(static) if (nleaf_ >= kOmpMinHeavyWork)
    for (int c = 0; c < nleaf_; ++c) {
        if (skip(c) || sst_solid(c)) continue;
        const int wc = leaf_cut_[static_cast<size_t>(c)];
        // With identical geometry, a retained leaf without a sample still has none.
        const double was = sst_kept_.empty() ? -1.0 : sst_kept_[static_cast<size_t>(c)];
        if (was >= 0.0 && (same_samples || (wc < 0 && (m.level[static_cast<size_t>(c)] != m.max_level || was > clear)))) {
            sst_d_[static_cast<size_t>(c)] = was;
            continue;
        }
        const std::array<double, 3> at = sst_position(m, c), on = sst_wall_point(at);
        const double d = length(at[0] - on[0], at[1] - on[1], at[2] - on[2]);
        if (!phys_.sst->distance) sst_d_[static_cast<size_t>(c)] = std::min(sst_d_[static_cast<size_t>(c)], d);
        if (m.level[static_cast<size_t>(c)] != m.max_level) continue;
        const double hn = length((at[0] - on[0]) * wm.dx, (at[1] - on[1]) * wm.dy, (at[2] - on[2]) * wm.dz);   // (times d)
        if (wc < 0 && !(d * d < kSample * hn)) continue;
        const size_t slot = static_cast<size_t>(c - first_fine);
        body_distance[slot] = d;
        // the cut cell of the closest wall point: the nearest one of those round it
        const int i = static_cast<int>(std::floor((on[0] - wm.x0) / wm.dx)) - first[0], j = static_cast<int>(std::floor((on[1] - wm.y0) / wm.dy)) - first[1];
        const int kz = three ? static_cast<int>(std::floor((on[2] - wm.z0) / wm.dz)) - first[2] : 0;
        double best = std::numeric_limits<double>::infinity();
        for (int kk = three ? std::max(0, kz - 1) : 0; kk <= (three ? std::min(wm.nz - 1, kz + 1) : 0); ++kk)
            for (int jj = std::max(0, j - 1); jj <= std::min(wm.ny - 1, j + 1); ++jj)
                for (int ii = std::max(0, i - 1); ii <= std::min(wm.nx - 1, i + 1); ++ii) {
                    const int k = cut_index(three ? wm.cell(ii, jj, kk) : wm.cell(ii, jj));
                    if (k < 0 || samples[static_cast<size_t>(k)].first < 0) continue;
                    const std::array<double, 3> mid = wall_mid(k);
                    const double e = length(mid[0] - on[0], mid[1] - on[1], three ? mid[2] - on[2] : 0.0);
                    if (e >= best) continue;
                    best = e;
                    near[slot] = k;
                }
        if (near[slot] < 0 && wc >= 0) near[slot] = -2;
    }
    for (int c = first_fine; c < nleaf_; ++c) {
        const size_t slot = static_cast<size_t>(c - first_fine);
        if (near[slot] == -2) throw std::logic_error("the SST model: no cut cell near the wall point of a leaf beside the wall");
        if (near[slot] < 0) continue;
        const auto road = std::lower_bound(sst_road_.begin(), sst_road_.end(), c, [](const SstRoad& a, int leaf) { return a.leaf < leaf; });
        sst_body_.push_back({c, near[slot], body_distance[slot], road != sst_road_.end() && road->leaf == c});
    }
    sst_kept_.clear();
    sst_wall_of_ = phys_.sst->distance ? nullptr : cut_body_;   // (whose distances these are)
}

bool CellFluxEngine::same_wall_distances(const CellFluxEngine& o) const {
    const auto same = [](const auto& a, const auto& b, const auto& equal) { return std::equal(a.begin(), a.end(), b.begin(), b.end(), equal); };
    return !sst_d_.empty() && sst_d_ == o.sst_d_ && sst_bface_ == o.sst_bface_ && sst_bgeom_ == o.sst_bgeom_ &&
           same(sst_near_, o.sst_near_, [](const SstNear& a, const SstNear& b) { return a.leaf == b.leaf && a.side == b.side && a.from == b.from; }) &&
           same(sst_road_, o.sst_road_, [](const SstRoad& a, const SstRoad& b) { return a.leaf == b.leaf && a.side == b.side && a.from == b.from && a.n == b.n && a.at == b.at && a.y == b.y; }) &&
           same(sst_body_, o.sst_body_, [](const SstBody& a, const SstBody& b) { return a.leaf == b.leaf && a.kc == b.kc && a.d == b.d && a.road == b.road; });
}

CellFluxEngine::SstTables CellFluxEngine::sst_tables(const CellMesh& m) const {
    if (sst_d_.size() != static_cast<size_t>(nleaf_) || sst_version_ != m.version) throw std::logic_error("CellFluxEngine::sst_tables: sst_prepare has not run on this mesh");
    SstTables t;
    t.distance = &sst_d_;
    for (const SstBody& b : sst_body_) t.beside.push_back({b.leaf, b.kc, b.d, b.road});
    for (size_t k = 0; k < sst_bface_.size(); ++k) t.faces.push_back({sst_bface_[k][1], sst_bgeom_[k][0], sst_bgeom_[k][1]});
    for (const SstNear& w : sst_near_) {
        const double h = width(m, w.side / 2, m.max_level);
        t.sides.push_back({w.leaf, w.side, w.from, 1, {inward_leaf(w.leaf, static_cast<Face>(w.side), kSample - w.from)}, NavierStokes::channel_sample_height(h), (w.from + 0.5) * h});
    }
    for (const SstRoad& r : sst_road_) {
        if (r.n == 0) throw std::logic_error("CellFluxEngine: the sampled cell of the road's wall law is not in the mesh");
        t.sides.push_back({r.leaf, r.side, r.from, r.n, r.at, r.y, (r.from + 0.5) * width(m, r.side / 2, m.level[static_cast<size_t>(r.leaf)]),
                           sst_open(r.leaf, r.side), sst_share(r.leaf)});
    }
    std::stable_sort(t.sides.begin(), t.sides.end(), [](const auto& a, const auto& b) { return a.leaf < b.leaf; });
    return t;
}

std::array<double, 3> CellFluxEngine::sst_position(const CellMesh& m, int c) const {
    const int wc = leaf_cut_[static_cast<size_t>(c)];
    if (wc < 0) return {m.xc(c), m.yc(c), height(m, c)};
    if (cut_wall3_) return cut_wall3_->position(wc);
    const std::array<double, 2> p = cut_wall_->position(wc);
    return {p[0], p[1], 0.0};
}

std::array<double, 3> CellFluxEngine::sst_wall_point(const std::array<double, 3>& at) const {
    std::array<double, 3> on = {0.0, 0.0, at[2]}, n;
    if (cut_wall3_ && (phys_.cut_options3.sphere || phys_.cut_options3.surface)) cut_body_->closest_wall_point3(at[0], at[1], at[2], on[0], on[1], on[2], n[0], n[1], n[2]);
    else cut_body_->closest_wall_point(at[0], at[1], on[0], on[1]);   // (3-D: the section extruded along z)
    return on;
}

double CellFluxEngine::sst_open(int c, int side) const {
    const int wc = cut_ready_ && cut_wall3_ ? leaf_cut_[static_cast<size_t>(c)] : -1;
    return wc < 0 ? 1.0 : cut_wall3_->geometry().face_beta(cut_wall3_->mesh(), wc, side);
}

double CellFluxEngine::sst_share(int c) const {
    const int wc = cut_ready_ && cut_wall3_ ? leaf_cut_[static_cast<size_t>(c)] : -1;
    return wc < 0 ? 1.0 : cut_wall3_->speed_fraction(wc);
}

double CellFluxEngine::sst_fraction(int c) const {
    const int wc = cut_ready_ ? leaf_cut_[static_cast<size_t>(c)] : -1;
    return wc < 0 ? 1.0 : cut_wall3_ ? cut_wall3_->geometry().alpha_of(wc) : cut_geo_->alpha[static_cast<size_t>(wc)];
}

CellFluxEngine::SstCut CellFluxEngine::sst_cut_law(int kc, const State& sampled) const {
    State W = eos_.cons_to_prim(sampled);
    if (cut_wall3_) {   // (a body at rest)
        cut_wall3_->mirror_sample(kc, W, bc_.params().u_in);
        const std::array<double, 3>& a = cut_wall3_->geometry().wall_vec[static_cast<size_t>(kc)];
        const double area = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), n[3] = {a[0] / area, a[1] / area, a[2] / area};
        const double un = W[1] * n[0] + W[2] * n[1] + W[4] * n[2], t[3] = {W[1] - un * n[0], W[2] - un * n[1], W[4] - un * n[2]}, h = cut_samples()[static_cast<size_t>(kc)].second;
        const CutWall3::WallSample s = CutWall3::channel_sample({W[0], std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]), 0.0, W[3], 0.0}, h, phys_.sst->mu,
                                                                eos_.transport_law().thermal_conductivity(1.0, 1.0), phys_.ns->prandtl());
        return {s.tau, s.rho, h, t[0], t[1], t[2]};
    }
    const auto& wall = cut_geo_->wall_vec[static_cast<size_t>(kc)];
    if (cut_moving()) {   // the velocity relative to the wall
        const auto& at = cut_geo_->wall_mid[static_cast<size_t>(kc)];
        double u, v, w;
        cut_body_->rigid_velocity(at[0], at[1], 0.0, u, v, w);
        W[1] -= u;
        W[2] -= v;
    }
    const double L = std::hypot(wall[0], wall[1]), nx = wall[0] / L, ny = wall[1] / L, un = W[1] * nx + W[2] * ny;
    const double u = W[1] - un * nx, v = W[2] - un * ny, h = cut_wall_->samples()[static_cast<size_t>(kc)].second;
    State along{};   // (channel_sample takes the tangential velocity from the slots 1 and 4)
    along[0] = W[0];
    along[1] = std::hypot(u, v);
    along[3] = W[3];
    const CutWall3::WallSample s = CutWall3::channel_sample(along, h, phys_.sst->mu, eos_.transport_law().thermal_conductivity(1.0, 1.0), phys_.ns->prandtl());
    return {s.tau, s.rho, h, u, v, 0.0};
}

// The wall law of every cut cell from the flow U, on every rank (collective): the rank that owns the sampled leaf evaluates it.
void CellFluxEngine::sst_cut_samples(const Field& U) {
    sst_cut_.assign(cut_cells().size(), SstCut{});
    const auto sampled = [&](size_t kc) {   // the leaf this rank owns where the cut cell reads the wall law, or -1
        const int cell = cut_samples()[kc].first;
        return cell >= 0 && cut_owns(cell) ? cut_leaf_[static_cast<size_t>(cell)] : -1;
    };
    const int n = static_cast<int>(sst_cut_.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinHeavyWork)
    for (int kc = 0; kc < n; ++kc)
        if (const int leaf = sampled(static_cast<size_t>(kc)); leaf >= 0) sst_cut_[static_cast<size_t>(kc)] = sst_cut_law(kc, U[static_cast<size_t>(leaf)]);
    if (!cut_allgather) return;
    std::vector<double> mine, all;
    for (size_t kc = 0; kc < sst_cut_.size(); ++kc) {
        if (sampled(kc) < 0) continue;
        const SstCut& s = sst_cut_[kc];
        mine.insert(mine.end(), {static_cast<double>(kc), s.tau, s.rho, s.h, s.u, s.v, s.w});
    }
    cut_allgather(mine, all);
    for (size_t r = 0; r + 7 <= all.size(); r += 7) sst_cut_[static_cast<size_t>(all[r])] = {all[r + 1], all[r + 2], all[r + 3], all[r + 4], all[r + 5], all[r + 6]};
}

// Put k and omega back into their range after an update and set omega below the samples (the owned leaves of level l). U: the flow at
// the same stage, valid on the halo too.
void CellFluxEngine::sst_limit(CellMesh& m, const Field& U, int l) {
    sst_setup(m);
    const SstModel& sst = *phys_.sst;
    const int cb = owned_begin(l), ce = owned_end(l);
#pragma omp parallel for schedule(static) if (ce - cb >= kOmpMinCellWork)
    for (int c = cb; c < ce; ++c) {
        State& T = m.T[static_cast<size_t>(c)];
        const double rho = U[static_cast<size_t>(c)][0];
        if (T[0] < 0.0) T[0] = 0.0;   // (a NaN stays, for the scan)
        const double least = std::max(T[0] / (SstModel::kMaxRatio * sst.mu), 1e-10 * sst.omega_in) * rho;
        if (T[1] < least) T[1] = least;
    }
    const int nn = static_cast<int>(sst_near_.size()), nb = static_cast<int>(sst_body_.size());
    std::vector<int> sample(sst_near_.size(), -1);   // (looked up first: the search throws, which a parallel loop must not)
    for (size_t k = 0; k < sst_near_.size(); ++k) {
        const SstNear& w = sst_near_[k];
        if (w.leaf >= cb && w.leaf < ce) sample[k] = inward_leaf(w.leaf, static_cast<Face>(w.side), kSample - w.from);
    }
#pragma omp parallel for schedule(static) if (nn >= kOmpMinHeavyWork)
    for (int k = 0; k < nn; ++k) {   // (the entries of a leaf follow each other: the first one does them all, and a leaf near two walls takes the larger value)
        const int leaf = sst_near_[static_cast<size_t>(k)].leaf;
        if (leaf < cb || leaf >= ce || (k > 0 && sst_near_[static_cast<size_t>(k) - 1].leaf == leaf)) continue;
        double t = 0.0;
        for (int q = k; q < nn && sst_near_[static_cast<size_t>(q)].leaf == leaf; ++q) {
            const SstNear& w = sst_near_[static_cast<size_t>(q)];
            const int axis = w.side / 2;
            const double h = width(m, axis, l), rho = U[static_cast<size_t>(leaf)][0];
            const State W = eos_.cons_to_prim(U[static_cast<size_t>(sample[static_cast<size_t>(q)])]);
            const CutWall3::WallSample s = sst_wall(W, axis, NavierStokes::channel_sample_height(h));
            t = std::max(t, rho * SstModel::wall_omega(sst.mu / rho, std::sqrt(s.tau / s.rho), m.T[static_cast<size_t>(leaf)][0] / rho, (w.from + 0.5) * h));
        }
        m.T[static_cast<size_t>(leaf)][1] = t;
    }
    const int nr = static_cast<int>(sst_road_.size());
    for (const SstRoad& r : sst_road_)   // (here, because a parallel loop must not throw)
        if (r.leaf >= cb && r.leaf < ce && r.n == 0) throw std::logic_error("CellFluxEngine: the sampled cell of the road's wall law is not in the mesh");
#pragma omp parallel for schedule(static) if (nr >= kOmpMinHeavyWork)
    for (int k = 0; k < nr; ++k) {   // (as above: a leaf near two walls takes the larger value)
        const int leaf = sst_road_[static_cast<size_t>(k)].leaf;
        if (leaf < cb || leaf >= ce || (k > 0 && sst_road_[static_cast<size_t>(k) - 1].leaf == leaf)) continue;
        const auto near = std::lower_bound(sst_near_.begin(), sst_near_.end(), leaf, [](const SstNear& a, int c) { return a.leaf < c; });
        double t = near != sst_near_.end() && near->leaf == leaf ? m.T[static_cast<size_t>(leaf)][1] : 0.0;
        for (int q = k; q < nr && sst_road_[static_cast<size_t>(q)].leaf == leaf; ++q) {
            const SstRoad& r = sst_road_[static_cast<size_t>(q)];
            const double rho = U[static_cast<size_t>(leaf)][0];
            State W;
            const CutWall3::WallSample s = sst_road_law(r, U, W);
            t = std::max(t, rho * SstModel::wall_omega(sst.mu / rho, std::sqrt(s.tau / s.rho), m.T[static_cast<size_t>(leaf)][0] / rho, (r.from + 0.5) * width(m, r.side / 2, l)));
        }
        m.T[static_cast<size_t>(leaf)][1] = t;
    }
    if (!cut_ready_ || l != m.max_level || sst.no_sources) return;
    sst_cut_samples(U);
#pragma omp parallel for schedule(static) if (nb >= kOmpMinHeavyWork)
    for (int k = 0; k < nb; ++k) {
        const SstBody& b = sst_body_[static_cast<size_t>(k)];
        if (b.leaf < cb || b.leaf >= ce) continue;
        const SstCut& s = sst_cut_[static_cast<size_t>(b.kc)];
        const double rho = U[static_cast<size_t>(b.leaf)][0];
        const double omega = rho * SstModel::wall_omega(sst.mu / rho, std::sqrt(s.tau / s.rho), m.T[static_cast<size_t>(b.leaf)][0] / rho, b.d);
        double& T = m.T[static_cast<size_t>(b.leaf)][1];
        T = b.road ? std::max(T, omega) : omega;   // (near the road too: the larger value, as near two sides)
    }
}

// k and omega of the leaves of `level` (< 0: of all) for the pass that begins.
void CellFluxEngine::sst_divide(const CellMesh& m, int level) {
    if (m.T.size() != static_cast<size_t>(nleaf_)) throw std::logic_error("CellFluxEngine: the mesh has no k and omega");
    sst_b_ = level < 0 ? 0 : m.level_begin[level];
    const int n = (level < 0 ? nleaf_ : m.level_begin[level + 1]) - sst_b_;
    sst_kw_.resize(static_cast<size_t>(n));
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int i = 0; i < n; ++i) {
        const size_t c = static_cast<size_t>(sst_b_ + i);
        const double rho = (*us_)[c][0];
        if (sst_solid(sst_b_ + i)) sst_kw_[static_cast<size_t>(i)] = {phys_.sst->k_in, phys_.sst->omega_in};   // (inside the body: nothing takes it)
        else sst_kw_[static_cast<size_t>(i)] = {m.T[c][0] / rho, m.T[c][1] / rho};
    }
}

// k (q = 0) or omega (q = 1) of a leaf or a virtual cell of the last pass.
double CellFluxEngine::sst_value(const CellMesh& m, int code, int q) const {
    if (const int i = code - sst_b_; i >= 0 && i < static_cast<int>(sst_kw_.size())) return sst_kw_[static_cast<size_t>(i)][static_cast<size_t>(q)];
    if (code < nleaf_) return m.T[static_cast<size_t>(code)][static_cast<size_t>(q)] / (*us_)[static_cast<size_t>(code)][0];
    return sst_virtual_[static_cast<size_t>(code - nleaf_)][static_cast<size_t>(q)];
}

// k and omega of the virtual cells whose state prepare() has just evaluated: the mean-type ones v0 .. v1 - 1, the interpolated ones i0 .. i1 - 1.
void CellFluxEngine::sst_virtuals(const CellMesh& m, int v0, int v1, int i0, int i1) {
    if (m.T.size() != static_cast<size_t>(nleaf_)) throw std::logic_error("CellFluxEngine: the mesh has no k and omega");
    const size_t nm = vroot_.size();
    static const bool poison = switch_on("FENICE_CHECK_HALO");
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    if (sst_virtual_.size() != nm + interp_.size() || poison) sst_virtual_.assign(nm + interp_.size(), {nan, nan, nan, nan});
#pragma omp parallel for schedule(static) if (v1 - v0 >= kOmpMinCellWork)
    for (int v = v0; v < v1; ++v) {
        const State T = eval(m.T, vroot_[static_cast<size_t>(v)]);
        const double rho = Vc_[static_cast<size_t>(v)][0];
        sst_virtual_[static_cast<size_t>(v)] = {T[0] / rho, T[1] / rho, nan, nan};
    }
    if (i0 >= i1) return;
    const Limiter lim = muscl_->limiter();
#pragma omp parallel for schedule(static) if (i1 - i0 >= kOmpMinHeavyWork)
    for (int i = i0; i < i1; ++i) {
        const InterpVirtual& iv = interp_[static_cast<size_t>(i)];
        std::array<double, 4>& V = sst_virtual_[nm + static_cast<size_t>(i)];
        for (int q = 0; q < 2; ++q) {
            const double own = sst_value(m, iv.coarse, q);
            const auto slope = [&](int axis) {   // (none at a side of the domain)
                const int* code = &nbr_raw_[static_cast<size_t>(ns_) * iv.coarse + 2 * axis];
                const double b = code[0] >= 0 ? sst_value(m, code[0], q) : own, f = code[1] >= 0 ? sst_value(m, code[1], q) : own;
                return apply_limiter(lim, own - b, f - own);
            };
            const double sn = slope(iv.axis), st = slope(transverse1(iv.axis));
            double at = own + iv.dn * sn + iv.dt * st, face = own + 2.0 * iv.dn * sn + iv.dt * st;
            if (dim_ == 3) {
                const double across = iv.dt2 * slope(transverse2(iv.axis));
                at += across;
                face += across;
            }
            V[static_cast<size_t>(q)] = at > 0.0 ? at : own;
            V[static_cast<size_t>(q) + 2] = face > 0.0 ? face : own;   // at the centre of the fine face, a quarter of a coarse cell further
        }
    }
}

// k, omega, the eddy viscosity and the sources of `cells`; it follows cell_quantities on the same leaves. The velocity gradients of the
// leaves beside a no-slip side become those of a flow that slides along it. with_wall: the wall of a body has made its fits for this pass.
void CellFluxEngine::sst_cells(const CellMesh& m, const std::vector<int>& cells, bool with_wall) {
    sst_setup(m);
    const SstModel& sst = *phys_.sst;
    const Field& U = *us_;
    if (m.T.size() != static_cast<size_t>(nleaf_)) throw std::logic_error("CellFluxEngine: the mesh has no k and omega");
    double* const G[3][3] = {{dudx_.data(), dudy_.data(), dudz_.data()}, {dvdx_.data(), dvdy_.data(), dvdz_.data()}, {dwdx_.data(), dwdy_.data(), dwdz_.data()}};   // du_a / dx_b
    for (const SstNear& w : sst_near_) {
        if (w.from != 0) continue;
        const int in = nbr_[static_cast<size_t>(ns_) * w.leaf + (w.side ^ 1)];
        if (in < 0 || in >= nleaf_) continue;   // (a leaf at the edge of this rank's share: nothing of this rank reads it)
        const double sign = w.side % 2 ? -1.0 : 1.0;
        const auto velocity = [&](int c, int q) { return U[static_cast<size_t>(c)][static_cast<size_t>(q)] / U[static_cast<size_t>(c)][0]; };
        if (dim_ == 3) {
            const int axis = w.side / 2;
            for (int a = 0; a < 3; ++a)
                if (a != axis) G[a][axis][w.leaf] = sign * (velocity(in, kMom[a]) - velocity(w.leaf, kMom[a])) / width(m, axis, m.max_level);
        } else if (w.side < 2) dvdx_[static_cast<size_t>(w.leaf)] = sign * (velocity(in, 2) - velocity(w.leaf, 2)) / m.dx(m.max_level);
        else dudy_[static_cast<size_t>(w.leaf)] = sign * (velocity(in, 1) - velocity(w.leaf, 1)) / m.dy(m.max_level);
    }
    if (!sst_road_.empty()) {   // the same over a road, for the leaves of this pass (the neighbour can be the mean of finer leaves)
        const int n = static_cast<int>(cells.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
        for (int i = 0; i < n; ++i) {
            const int c = cells[static_cast<size_t>(i)];
            for (int s = 0; s < ns_; ++s) {
                if (nbr_[static_cast<size_t>(ns_) * c + s] != -1 || bc_.type(static_cast<Face>(s)) != BCType::MovingWall) continue;
                const int in = nbr_[static_cast<size_t>(ns_) * c + (s ^ 1)], axis = s / 2;
                if (in < 0) continue;
                const State &own = U[static_cast<size_t>(c)], &next = cell_state(in);
                const double sign = s % 2 ? -1.0 : 1.0, h = width(m, axis, m.level[static_cast<size_t>(c)]);
                for (int a = 0; a < dim_; ++a) {
                    const size_t q = static_cast<size_t>(kMom[a]);
                    if (a != axis) G[a][axis][c] = sign * (next[q] / next[0] - own[q] / own[0]) / h;
                }
            }
        }
    }
    if (with_wall) {   // beside a body the gradients of the wall's fits: they know where the fluid of a cut cell is
        const std::vector<int> band = cut_wall3_ ? cut_wall3_->band_cells() : cut_wall_->band_cells();
        const int nb = static_cast<int>(band.size());
#pragma omp parallel for schedule(static) if (nb >= kOmpMinHeavyWork)
        for (int k = 0; k < nb; ++k) {
            const int wc = band[static_cast<size_t>(k)], leaf = cut_leaf_[static_cast<size_t>(wc)];
            if (leaf < 0 || !(cut_wall3_ ? cut_wall3_->fitted(wc) : cut_wall_->fitted(wc))) continue;
            if (cut_wall3_) {
                const std::array<State, 3> g = cut_wall3_->band_gradient(wc);
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) G[a][b][leaf] = g[static_cast<size_t>(b)][static_cast<size_t>(kMom[a])];
                continue;
            }
            const auto [gx, gy] = cut_wall_->band_gradient(wc);
            const size_t c = static_cast<size_t>(leaf);
            dudx_[c] = gx[1];
            dudy_[c] = gy[1];
            dvdx_[c] = gx[2];
            dvdy_[c] = gy[2];
        }
    }
    const int n = static_cast<int>(cells.size()), batches = (n + SstBatch::kSize - 1) / SstBatch::kSize;
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int b = 0; b < batches; ++b) {
        SstBatch B;
        for (int i = b * SstBatch::kSize; i < std::min(n, (b + 1) * SstBatch::kSize); ++i) {
            const size_t c = static_cast<size_t>(cells[static_cast<size_t>(i)]);
            if (sst_solid(static_cast<int>(c))) {   // (inside the body: nothing reads it)
                sst_eddy_[c] = sst_rate_[c] = {};
                continue;
            }
            const double rho = U[c][0], k = sst_value(m, static_cast<int>(c), 0), w = sst_value(m, static_cast<int>(c), 1);
            double kn[6], wn[6];
            const int* const nb = &nbr_[static_cast<size_t>(ns_) * c];
            for (int s = 0; s < ns_; ++s) {
                const int code = nb[s];
                kn[s] = code >= 0 ? sst_value(m, code, 0) : std::numeric_limits<double>::quiet_NaN();
                wn[s] = code >= 0 ? sst_value(m, code, 1) : std::numeric_limits<double>::quiet_NaN();
            }
            for (int s = 0; s < ns_; ++s) {
                if (const int code = nb[s]; code >= 0 && code < nleaf_ && sst_solid(code)) {   // the body: no gradient
                    kn[s] = k;
                    wn[s] = w;
                }
                if (nb[s] != -1) continue;   // a side of the domain
                const BCType t = bc_.type(static_cast<Face>(s));
                // an inlet holds the free stream on the side, a wall gives the one-sided difference, the others no gradient
                const bool wall = sst_slides(static_cast<Face>(s));
                kn[s] = is_inlet(t) ? 2.0 * sst.k_in - k : wall ? 2.0 * k - kn[s ^ 1] : k;
                wn[s] = is_inlet(t) ? 2.0 * sst.omega_in - w : wall ? 2.0 * w - wn[s ^ 1] : w;
            }
            const double hx = 2.0 * m.dx(m.level[c]), hy = 2.0 * m.dy(m.level[c]);
            double grad = (kn[1] - kn[0]) / hx * ((wn[1] - wn[0]) / hx) + (kn[3] - kn[2]) / hy * ((wn[3] - wn[2]) / hy);
            double vorticity;
            if (dim_ == 3) {
                const double hz = 2.0 * m.dz(m.level[c]), x = dwdy_[c] - dvdz_[c], y = dudz_[c] - dwdx_[c], z = dvdx_[c] - dudy_[c];
                grad += (kn[5] - kn[4]) / hz * ((wn[5] - wn[4]) / hz);
                vorticity = std::sqrt(x * x + y * y + z * z);
            } else vorticity = std::abs(dvdx_[c] - dudy_[c]);
            B.put(static_cast<int>(c), rho, k, w, sst_d_[c], vorticity, grad);
        }
        B.evaluate(sst);
        B.store(sst_eddy_, sst_rate_);
    }
}

// The same for the leaves in tiles, whose neighbours are leaves of their level: the vorticity comes straight from the states.
void CellFluxEngine::sst_tile_cells(const CellMesh& m, const LevelTiles& T) {
    const SstModel& sst = *phys_.sst;
    const Field& U = *us_;
    const int b = T.begin, n = static_cast<int>(T.in.size()), batches = (n + SstBatch::kSize - 1) / SstBatch::kSize;
    const double h2[3] = {2.0 * m.dx(T.level), 2.0 * m.dy(T.level), dim_ == 3 ? 2.0 * m.dz(T.level) : 1.0};
    const auto one = [&](SstBatch& B, int c) {
        const int* const nb = &nbr_[static_cast<size_t>(ns_) * c];
        const State W = eos_.cons_to_prim(U[static_cast<size_t>(c)]);
        double drho[3], grad = 0.0;
        for (int x = 0; x < dim_; ++x) {
            const std::array<double, 2>&lo = sst_kw_[static_cast<size_t>(nb[2 * x] - sst_b_)], &hi = sst_kw_[static_cast<size_t>(nb[2 * x + 1] - sst_b_)];
            const double part = (hi[0] - lo[0]) / h2[x] * ((hi[1] - lo[1]) / h2[x]);
            grad = x == 0 ? part : grad + part;
            drho[x] = (U[static_cast<size_t>(nb[2 * x + 1])][0] - U[static_cast<size_t>(nb[2 * x])][0]) / h2[x];
        }
        const auto slope = [&](int a, int x) {   // du_a / dx_x
            const int q = kMom[a];
            return ((U[static_cast<size_t>(nb[2 * x + 1])][static_cast<size_t>(q)] - U[static_cast<size_t>(nb[2 * x])][static_cast<size_t>(q)]) / h2[x] - W[static_cast<size_t>(q)] * drho[x]) / W[0];
        };
        double vorticity = slope(1, 0) - slope(0, 1);
        if (dim_ == 3) {
            const double x = slope(2, 1) - slope(1, 2), y = slope(0, 2) - slope(2, 0);
            vorticity = std::sqrt(x * x + y * y + vorticity * vorticity);
        } else vorticity = std::abs(vorticity);
        const std::array<double, 2>& kw = sst_kw_[static_cast<size_t>(c - sst_b_)];
        B.put(c, U[static_cast<size_t>(c)][0], kw[0], kw[1], sst_d_[static_cast<size_t>(c)], vorticity, grad);
    };
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int batch = 0; batch < batches; ++batch) {
        SstBatch B;
        const int end = b + std::min(n, (batch + 1) * SstBatch::kSize);
        const auto taken = [&](int c) { return T.in[static_cast<size_t>(c - b)] && !sst_solid(c); };
        for (int c = b + batch * SstBatch::kSize; c < end;) {
            if (!taken(c)) {
                if (T.in[static_cast<size_t>(c - b)]) sst_eddy_[static_cast<size_t>(c)] = sst_rate_[static_cast<size_t>(c)] = {};
                ++c;
                continue;
            }
            int e = c + 1;
            while (e < end && taken(e)) ++e;
#ifdef FV_SIMD
            if (const int four = (e - c) & ~3; four > 0 && detail::simd_available()) {
                double* const in[6] = {B.in[0] + B.n, B.in[1] + B.n, B.in[2] + B.n, B.in[3] + B.n, B.in[4] + B.n, B.in[5] + B.n};
                detail::sst_leaves_simd(dim_, U.data(), nbr_.data(), sst_kw_.data()->data(), sst_b_, h2, c, four, in);
                for (int q = 0; q < four; ++q) {
                    B.leaf[B.n + q] = c + q;
                    in[3][q] = sst_d_[static_cast<size_t>(c + q)];
                }
                B.n += four;
                c += four;
            }
#endif
            for (; c < e; ++c) one(B, c);
        }
        B.evaluate(sst);
        B.store(sst_eddy_, sst_rate_);
    }
}

// The viscous fluxes of the no-slip sides and of a road: the shear of the wall law, no heat flux; a road does work on the gas. Returns the time-step speed of their leaves with the
// viscosity that shear stands for.
double CellFluxEngine::sst_wall_fluxes(const CellMesh& m, const std::vector<int>& faces) {
    bool any = false;
    for (int s = 0; s < ns_; ++s) any = any || sst_slides(static_cast<Face>(s));
    if (!any) return 0.0;
    double s_max = 0.0;
    const double mu = phys_.sst->mu, k_cond = eos_.transport_law().thermal_conductivity(mu, phys_.ns->prandtl());
    std::vector<int> at;   // (few: found in one pass over the list)
    collect_indices(0, static_cast<int>(faces.size()), [&](int k) {
        const CellFace& face = m.faces[static_cast<size_t>(faces[static_cast<size_t>(k)])];
        return face.kind == CellFaceKind::Boundary && sst_slides(face.side);
    }, at);
    for (const int k : at) {
        const int f = faces[static_cast<size_t>(k)];
        const CellFace& face = m.faces[static_cast<size_t>(f)];
        const bool low = face.left < 0;
        const int c = low ? face.right : face.left, axis = face.axis;
        const double h = width(m, axis, face.level);
        State W;
        CutWall3::WallSample s;
        const bool road = bc_.type(face.side) == BCType::MovingWall;
        if (road) {
            if (sst_solid(c)) continue;   // (inside a body)
            const auto r = std::find_if(std::lower_bound(sst_road_.begin(), sst_road_.end(), c, [](const SstRoad& a, int leaf) { return a.leaf < leaf; }), sst_road_.end(),
                                        [&](const SstRoad& a) { return a.leaf != c || a.side == static_cast<int>(face.side); });
            if (r == sst_road_.end() || r->leaf != c) throw std::logic_error("CellFluxEngine: a leaf on the road without its wall law");
            s = sst_road_law(*r, *us_, W);
        } else {
            W = eos_.cons_to_prim((*us_)[static_cast<size_t>(inward_leaf(c, face.side, kSample))]);
            s = sst_wall(W, axis, NavierStokes::channel_sample_height(h));
        }
        const int q1 = kMom[transverse1(axis)], q2 = kMom[transverse2(axis)];
        const double u = W[q1], speed = dim_ == 3 ? std::sqrt(u * u + W[q2] * W[q2]) : std::abs(u), drag = speed != 0.0 ? s.tau / speed : mu / s.h;
        const double area = road ? face.length * sst_open(c, static_cast<int>(face.side)) : face.length;   // (a body may cover part of a road face)
        State F{};
        F[q1] = (low ? 1.0 : -1.0) * drag * u * area;
        if (dim_ == 3) F[q2] = (low ? 1.0 : -1.0) * drag * W[q2] * area;
        if (road) F[3] = bc_.params().u_in * F[1];   // (it moves along x)
        Fv_[static_cast<size_t>(f)] = F;
        s_max = std::max(s_max, sst_leaf_speed(m, c, std::max(mu, drag * s.h), k_cond) / (road ? sst_share(c) : 1.0));
    }
    return s_max;
}

// The time-step speed of a leaf with the viscosity and conductivity given.
double CellFluxEngine::sst_leaf_speed(const CellMesh& m, int c, double mu, double k_cond) const {
    const size_t q = static_cast<size_t>(c);
    const int l = m.level[q];
    return dim_ == 3 ? viscous_cell_speed_3d(eos_, mu, k_cond, (*us_)[q], m.dx(l), m.dy(l), m.dz(l)) : viscous_cell_speed(eos_, mu, k_cond, (*us_)[q], m.dx(l), m.dy(l));
}

// The time-step speed of the leaves cb .. ce - 1 with the eddy viscosity (viscous_speed without the model).
double CellFluxEngine::sst_speed(const CellMesh& m, int cb, int ce, const char* in) const {
    const double mu = phys_.sst->mu;
    const double k_cond = eos_.transport_law().thermal_conductivity(mu, phys_.ns->prandtl()), k_turb = eos_.transport_law().thermal_conductivity(1.0, SstModel::kPrandtl);
    constexpr int kBlock = 256;
    const int nblock = (ce - cb + kBlock - 1) / kBlock;
    std::vector<double> dx(static_cast<size_t>(m.max_level) + 1), dy(dx.size());
    for (int l = 0; l <= m.max_level; ++l) {
        dx[static_cast<size_t>(l)] = m.dx(l);
        dy[static_cast<size_t>(l)] = m.dy(l);
    }
    double s_max = 0.0;
#pragma omp parallel if (ce - cb >= kOmpMinCellWork)
    {
        double local = 0.0;
#pragma omp for schedule(static) nowait
        for (int b = 0; b < nblock; ++b) {   // (2-D: the runs of leaves outside the body four at a time)
            const int c1 = std::min(ce, cb + (b + 1) * kBlock);
            double mu_t[kBlock];
            for (int c = cb + b * kBlock; c < c1;) {
                int e = c;
                for (; e < c1 && !sst_solid(e) && !(in && in[e - cb]); ++e) {
                    mu_t[e - c] = sst_eddy_[static_cast<size_t>(e)][0];
                    if (dim_ == 3) local = std::max(local, sst_leaf_speed(m, e, mu + mu_t[e - c], k_cond + mu_t[e - c] * k_turb));
                }
                if (dim_ == 2 && e > c) local = std::max(local, viscous_speed_range(eos_, mu, k_cond, us_->data(), m.level.data(), dx.data(), dy.data(), c, e, mu_t, k_turb));
                c = e + 1;
            }
        }
#pragma omp critical(fv_cellsst_speed)
        s_max = std::max(s_max, local);
    }
    return s_max;
}

// k or omega (q) of a stencil's outer cell; inside the body there is none: `own`, the value of the cell before it (no slope).
double CellFluxEngine::sst_behind(const CellMesh& m, int code, int q, double own) const {
    return code >= 0 && code < nleaf_ && sst_solid(code) ? own : sst_value(m, code, q);
}

// The fluxes of rho k and rho omega (times the face's length): carried by the mass flux of the Riemann solver, so that a uniform k or
// omega stays uniform, with the limited value of the side the flow comes from; diffused with the mean diffusivity of the two leaves. The
// coarse side of a coarse-fine face is the fine leaf's virtual cell, as in viscous_fluxes.
void CellFluxEngine::sst_fluxes(const CellMesh& m, const std::vector<int>& faces) {
    const SstModel& sst = *phys_.sst;
    const Limiter lim = muscl_ ? muscl_->limiter() : Limiter::Minmod;
    if (sst_flux_.size() != m.faces.size()) sst_flux_.resize(m.faces.size());
    const int n = static_cast<int>(faces.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int i = 0; i < n; ++i) {
        const size_t f = static_cast<size_t>(faces[static_cast<size_t>(i)]);
        const CellFace& face = m.faces[f];
        const double mass = F_[f][0], h = width(m, face.axis, face.level);
        std::array<double, 2>& F = sst_flux_[f];
        if (face.kind == CellFaceKind::Boundary) {
            const bool low = face.left < 0;
            const int c = low ? face.right : face.left;
            const std::array<double, 4>& L = sst_eddy_[static_cast<size_t>(c)];
            const bool inlet = is_inlet(bc_.type(face.side)), enters = inlet && (low ? mass > 0.0 : mass < 0.0);
            const double out[2] = {sst.k_in, sst.omega_in}, in[2] = {sst_value(m, c, 0), sst_value(m, c, 1)}, g[2] = {L[1], L[2]};
            for (int q = 0; q < 2; ++q) {
                const double slope = inlet ? (low ? in[q] - out[q] : out[q] - in[q]) / (0.5 * h) : 0.0;   // (elsewhere no diffusion through the side)
                F[static_cast<size_t>(q)] = (mass * (enters ? out[q] : in[q]) - g[q] * slope) * face.length;
            }
            continue;
        }
        const std::array<int, 4>& s = stencil_[f];
        const std::array<double, 4>&L = sst_eddy_[static_cast<size_t>(face.left)], &R = sst_eddy_[static_cast<size_t>(face.right)];
        const int jump = face.kind == CellFaceKind::CoarseFine ? jump_virtual(m, face, ns_) : -1;
        if (jump >= 0) {
            const bool fine_left = m.level[static_cast<size_t>(face.left)] > m.level[static_cast<size_t>(face.right)];
            const std::array<double, 4>& V = sst_virtual_[static_cast<size_t>(jump - nleaf_)];
            for (int q = 0; q < 2; ++q) {
                const double own = sst_value(m, fine_left ? face.left : face.right, q), beyond = V[static_cast<size_t>(q)], behind = sst_behind(m, s[fine_left ? 0 : 3], q, own);
                const double carried = (mass > 0.0) == fine_left ? own + 0.5 * apply_limiter(lim, own - behind, beyond - own) : V[static_cast<size_t>(q) + 2];
                const double g = 0.5 * (L[static_cast<size_t>(q) + 1] + R[static_cast<size_t>(q) + 1]);
                F[static_cast<size_t>(q)] = (mass * carried - g * (fine_left ? beyond - own : own - beyond) / h) * face.length;
            }
            continue;
        }
        const double across = face.kind == CellFaceKind::CoarseFine ? 1.5 * h : h;   // (first order: the centres of the two leaves)
        for (int q = 0; q < 2; ++q) {
            const double a = sst_value(m, face.left, q), b = sst_value(m, face.right, q);
            double carried = mass > 0.0 ? a : b;
            if (muscl_) carried = mass > 0.0 ? a + 0.5 * apply_limiter(lim, a - sst_behind(m, s[0], q, a), b - a) : b - 0.5 * apply_limiter(lim, sst_behind(m, s[3], q, b) - b, b - a);
            const double g = 0.5 * (L[static_cast<size_t>(q) + 1] + R[static_cast<size_t>(q) + 1]);
            F[static_cast<size_t>(q)] = (mass * carried - g * (b - a) / across) * face.length;
        }
    }
}

// The same at the faces of the wall's band, on their wetted part, after the wall has solved them (F_). A cell of the body is not read: the value of
// the face is then the cell's own.
void CellFluxEngine::sst_cut_fluxes(const CellMesh& m) {
    const Limiter lim = muscl_ ? muscl_->limiter() : Limiter::Minmod;
    const auto fluid = [&](int c) { return c >= 0 && c < nleaf_ && !sst_solid(c); };
    const int n = static_cast<int>(sst_bface_.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinHeavyWork)
    for (int k = 0; k < n; ++k) {
        const size_t f = static_cast<size_t>(sst_bface_[static_cast<size_t>(k)][0]);
        const CellFace& face = m.faces[f];
        std::array<double, 2>& F = sst_flux_[f];
        const double wet = sst_bgeom_[static_cast<size_t>(k)][0], h = sst_bgeom_[static_cast<size_t>(k)][1];
        if (face.kind == CellFaceKind::Boundary) {   // a z side an extruded body reaches: carried by the mass that passes it
            const int own = face.left < 0 ? face.right : face.left;
            const double mass = fluid(own) ? F_[f][0] * wet * face.length : 0.0;
            F = {mass * sst_value(m, own, 0), mass * sst_value(m, own, 1)};
            continue;
        }
        if (!(wet > 0.0) || !fluid(face.left) || !fluid(face.right)) {
            F = {0.0, 0.0};
            continue;
        }
        const double mass = F_[f][0];
        const std::array<int, 4>& s = stencil_[f];
        const std::array<double, 4>&L = sst_eddy_[static_cast<size_t>(face.left)], &R = sst_eddy_[static_cast<size_t>(face.right)];
        for (int q = 0; q < 2; ++q) {
            const double a = sst_value(m, face.left, q), b = sst_value(m, face.right, q);
            double carried = mass > 0.0 ? a : b;
            if (muscl_) carried = mass > 0.0 ? a + 0.5 * apply_limiter(lim, a - sst_behind(m, s[0], q, a), b - a) : b - 0.5 * apply_limiter(lim, sst_behind(m, s[3], q, b) - b, b - a);
            const double d = 0.5 * (L[static_cast<size_t>(q) + 1] + R[static_cast<size_t>(q) + 1]);
            F[static_cast<size_t>(q)] = (mass * carried - d * (b - a) / h) * wet * face.length;
        }
    }
    if (!cut_moving()) return;
    // a moving wall: the gas its transpiration carries (CutWall2::fluxes) takes the cell's k and omega with it
    const CutGeometry& g = *cut_geo_;
    const std::vector<State>& conv = cut_wall_->wall_convected();
    sst_conv_.assign(g.cut.size(), {0.0, 0.0});
    for (size_t kc = 0; kc < g.cut.size(); ++kc) {
        if (!cut_owns(g.cut[kc])) continue;
        const int leaf = cut_leaf_[static_cast<size_t>(g.cut[kc])];
        sst_conv_[kc] = {conv[kc][0] * sst_value(m, leaf, 0), conv[kc][0] * sst_value(m, leaf, 1)};
    }
    if (cut_rec_) sst_convs_.push_back(sst_conv_);
}

// The residual of rho k and rho omega without their sources (slots 0 and 1 of sst_R_) from the fluxes of the last pass, and that of the
// density (slot 2) from the residual of the flow, `flow` = its entry of leaf cb. replace: the registers at the faces of finer leaves.
void CellFluxEngine::sst_gather(const CellMesh& m, int cb, int ce, bool replace, const State* flow, const LevelTiles* T) {
    sst_R_.resize(static_cast<size_t>(nleaf_));
    const auto source = [&](int c) {
        double add[2] = {0.0, 0.0};
        phys_.sst->source(m.xc(c), m.yc(c), height(m, c), add);
        for (size_t q = 0; q < 2; ++q) sst_R_[static_cast<size_t>(c)][q] += add[q];
    };
    if (T && (phys_.sst->source || phys_.source || phys_.rhs_sources))   // the leaves in tiles: their sources, the flow's have changed the density's residual
        for (int c = cb; c < ce; ++c) {
            if (!T->in[static_cast<size_t>(c - cb)] || sst_solid(c)) continue;
            sst_R_[static_cast<size_t>(c)][2] = flow[c - cb][0];
            if (phys_.sst->source) source(c);
        }
    const int n = T ? static_cast<int>(T->rest.size()) : ce - cb;
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int i = 0; i < n; ++i) {
        const int c = T ? T->rest[static_cast<size_t>(i)] : cb + i;
        if (sst_solid(c)) {
            sst_R_[static_cast<size_t>(c)] = {0.0, 0.0, 0.0};
            continue;
        }
        const double inv = 1.0 / (sst_fraction(c) * m.volume(c));
        double flux[6][2];   // per side
        for (int s = 0; s < ns_; ++s) {
            const int first = m.side_ptr[static_cast<size_t>(ns_) * c + s], end = m.side_ptr[static_cast<size_t>(ns_) * c + s + 1];
            flux[s][0] = flux[s][1] = 0.0;
            for (int k = first; k < end; ++k) {
                const size_t f = static_cast<size_t>(m.side_face[static_cast<size_t>(k)]);
                const bool reg = replace && m.faces[f].level > m.level[static_cast<size_t>(c)];
                const std::array<double, 2>& part = reg ? sst_reg_[static_cast<size_t>(reg_slot_[f])] : sst_flux_[f];
                for (size_t q = 0; q < 2; ++q) flux[s][q] = k == first ? part[q] : flux[s][q] + part[q];
            }
        }
        for (size_t q = 0; q < 2; ++q) {
            double sum = (0.0 - (flux[1][q] - flux[0][q])) - (flux[3][q] - flux[2][q]);
            if (dim_ == 3) sum -= flux[5][q] - flux[4][q];
            sst_R_[static_cast<size_t>(c)][q] = sum * inv;
        }
        sst_R_[static_cast<size_t>(c)][2] = flow[c - cb][0];
        if (phys_.sst->source) source(c);
    }
    if (!cut_ready_ || !cut_moving()) return;
    const CutGeometry& g = *cut_geo_;
    for (size_t kc = 0; kc < g.cut.size(); ++kc) {   // (the density's residual holds the transpiration already)
        const int c = cut_leaf_[static_cast<size_t>(g.cut[kc])];
        if (c < cb || c >= ce || !cut_owns(g.cut[kc])) continue;
        const double inv = 1.0 / (g.alpha[static_cast<size_t>(g.cut[kc])] * m.area(c));
        for (size_t q = 0; q < 2; ++q) sst_R_[static_cast<size_t>(c)][q] -= sst_conv_[kc][q] * inv;
    }
}

void CellFluxEngine::sst_links() {
    // (the cells the wall links are few: their entries alone go through a State)
    const auto groups = [&](const auto& f) {
        for (const std::vector<int>& g : cut_wall3_ ? cut_wall3_->link_groups() : cut_wall_->link_groups())
            for (const int c : g)
                if (const int leaf = cut_leaf_[static_cast<size_t>(c)]; leaf >= 0) f(static_cast<size_t>(leaf));
    };
    sst_links_.resize(static_cast<size_t>(nleaf_));
    groups([&](size_t c) { sst_links_[c] = {sst_R_[c][0], sst_R_[c][1], sst_R_[c][2], 0.0, 0.0}; });
    cut_links(sst_links_, 0, nleaf_);
    groups([&](size_t c) { sst_R_[c] = {sst_links_[c][0], sst_links_[c][1], sst_links_[c][2]}; });
}

void CellFluxEngine::sst_begin(const CellMesh& m, int l) {
    if (m.T.size() != static_cast<size_t>(nleaf_)) throw std::logic_error("CellFluxEngine: the mesh has no k and omega");
    sst_T0_.resize(static_cast<size_t>(owned_end(l) - owned_begin(l)));
    sst_first_ = true;
}

void CellFluxEngine::sst_combine(CellMesh& m, int l, double a, double b) {
    const int cb = owned_begin(l), ce = owned_end(l);
#pragma omp parallel for schedule(static) if (ce - cb >= kOmpMinCellWork)
    for (int c = cb; c < ce; ++c)
        for (size_t q = 0; q < 2; ++q) m.T[static_cast<size_t>(c)][q] = a * sst_T0_[static_cast<size_t>(c - cb)][q] + b * m.T[static_cast<size_t>(c)][q];
}

void CellFluxEngine::sst_euler(CellMesh& m, int l, double dt) { sst_stage<false>(m, l, 0.0, 1.0, dt); }

void CellFluxEngine::sst_update(CellMesh& m, int l, double a, double b, double dt) { sst_stage<true>(m, l, a, b, dt); }

// The forward-Euler part of a stage and, with `Whole`, its combination with the step's start in the same pass. The first stage of a step keeps that start.
template <bool Whole>
void CellFluxEngine::sst_stage(CellMesh& m, int l, double a, double b, double dt) {
    const int cb = owned_begin(l), ce = owned_end(l);
    if (cb < ce && (cb < sst_b_ || ce > sst_b_ + static_cast<int>(sst_kw_.size()))) throw std::logic_error("CellFluxEngine: the last pass was not that of the level to update");
    const bool first = sst_first_;
    sst_first_ = false;
#pragma omp parallel for schedule(static) if (ce - cb >= kOmpMinCellWork)
    for (int c = cb; c < ce; ++c) {
        State& T = m.T[static_cast<size_t>(c)];
        std::array<double, 2>& start = sst_T0_[static_cast<size_t>(c - cb)];
        if (first) start = {T[0], T[1]};
        const std::array<double, 3>& R = sst_R_[static_cast<size_t>(c)];
        const std::array<double, 4>& p = sst_rate_[static_cast<size_t>(c)];
        // d(rho k)/dt = k d(rho)/dt + rho dk/dt, the destruction implicit in the second part only: without sources a uniform k follows rho, and
        // a steady state (fluxes + sources = 0) does not depend on dt
        const double S[2] = {p[0], p[1]}, J[2] = {p[2], p[3]};
        const std::array<double, 2>& value = sst_kw_[static_cast<size_t>(c - sst_b_)];
        for (size_t q = 0; q < 2; ++q) {
            const double with_rho = value[q] * R[2];
            const double next = T[q] + dt * (with_rho + (R[q] - with_rho + S[q]) / (1.0 + dt * J[q]));
            T[q] = Whole ? a * start[q] + b * next : next;
        }
    }
}

std::vector<std::pair<int, CutWall3::WallSample>> CellFluxEngine::sst_wall_samples(const CellMesh& m, const Field& U) {
    sst_setup(m);
    std::vector<std::pair<int, CutWall3::WallSample>> out;
    const int l = m.max_level;   // (sst_setup: these leaves are at the finest level)
    for (const SstNear& w : sst_near_) {
        if (w.from != 0 || w.leaf < owned_begin(l) || w.leaf >= owned_end(l)) continue;
        const int axis = w.side / 2;
        const State W = eos_.cons_to_prim(U[static_cast<size_t>(inward_leaf(w.leaf, static_cast<Face>(w.side), kSample))]);
        out.push_back({w.leaf, sst_wall(W, axis, NavierStokes::channel_sample_height(width(m, axis, l)))});
    }
    for (const SstRoad& r : sst_road_) {
        const int lv = m.level[static_cast<size_t>(r.leaf)];
        State W;
        if (r.from == 0 && r.leaf >= owned_begin(lv) && r.leaf < owned_end(lv)) out.push_back({r.leaf, sst_road_law(r, U, W)});
    }
    if (!cut_ready_) return out;
    sst_cut_samples(U);
    for (size_t kc = 0; kc < sst_cut_.size(); ++kc) {
        const int cell = cut_cells()[kc];
        const SstCut& s = sst_cut_[kc];
        if (!cut_owns(cell) || cut_samples()[kc].first < 0) continue;
        CutWall3::WallSample w;
        w.tau = s.tau;
        w.rho = s.rho;
        w.h = s.h;
        const double speed = dim_ == 3 ? std::sqrt(s.u * s.u + s.v * s.v + s.w * s.w) : std::hypot(s.u, s.v);
        w.tx = speed > 0.0 ? s.tau * s.u / speed : 0.0;
        w.fallback = false;
        out.push_back({cut_leaf_[static_cast<size_t>(cell)], w});
    }
    return out;
}

}   // namespace fv
