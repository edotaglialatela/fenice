// The cut-cell wall on the adaptive mesh: CutWall2 on a window of the finest level round the body. The body band
// keeps every cell the wall reads at the finest level, so the wall's cells are leaves of one size, its faces are faces between two of them,
// and the subcycling never meets it (no coarse-fine face in the band).
//
// Several ranks (cut_allgather set): the wall's share of the rank (CutWall2::share_of): it fits the band cells its leaves and faces read,
// balances its own cut cells, redistributes the small cells its own cells need (post_stage with `keep`), and writes only what it owns:
// the residuals of its band leaves and the faces of the band it computes (a face shared by two ranks is computed by both, from the same
// fits). Its zone states come from their owners: only those its share reads (CutWall2::needed_slots, the zone plan cut_zone_plan, shared
// with the octree's wall), or before a partition the whole zone from every rank. The per-cut-cell wall pressures and tractions are
// gathered and summed in the serial order, the sliver links gather the group members' residuals. So the wall's operations, its loads and
// its wave speed are the serial ones on every rank, for any number of ranks.
#include "fv/Profile.hpp"
#include "fv/CellFlux.hpp"
#include "fv/CellRemesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "fv/Switches.hpp"

namespace fv {

int CellFluxEngine::partition_weight(const CellMesh& m, int level, int i, int j, int k) {
    if (!has_body() || level != m.max_level) return 1;
    const ImmersedBoundary& b = cut_body_ ? *cut_body_ : moving_geometry(m);
    const double dx = m.dx(level), dy = m.dy(level), dz = m.dz(level);
    const double h = m.dim == 3 ? std::max({dx, dy, dz}) : std::max(dx, dy);
    const double reach = 2.0 * h, cut = 0.5 * (m.dim == 3 ? std::sqrt(dx * dx + dy * dy + dz * dz) : std::sqrt(dx * dx + dy * dy));
    const double x = (i + 0.5) * dx + m.x0, y = (j + 0.5) * dy + m.y0;
    double wx, wy, wz = 0.0, nx, ny, nz = 0.0, d, out;
    if (m.dim == 3) {
        const double z = (k + 0.5) * dz + m.z0;
        b.closest_wall_point3(x, y, z, wx, wy, wz, nx, ny, nz);
        d = std::sqrt((x - wx) * (x - wx) + (y - wy) * (y - wy) + (z - wz) * (z - wz));
        out = (x - wx) * nx + (y - wy) * ny + (z - wz) * nz;
    } else {
        double x0, x1, y0, y1;   // (far from the bounding box: an ordinary leaf, without the closest point of a polygon)
        if (b.bounds(x0, x1, y0, y1) && (x < x0 - reach || x > x1 + reach || y < y0 - reach || y > y1 + reach)) return 1;
        b.closest_wall_point(x, y, wx, wy, nx, ny);
        d = std::sqrt((x - wx) * (x - wx) + (y - wy) * (y - wy));
        out = (x - wx) * nx + (y - wy) * ny;
    }
    const bool band = d <= cut || (out > 0.0 && d <= reach);
    return band ? (m.dim == 3 ? kCutBandWeight3 : kCutBandWeight2) : 1;
}

void CellFluxEngine::cut_setup(const CellMesh& m) {
    if (cut_wall_ || cut_wall3_ || !cut_wall()) return;
    // the body's geometry (its polygon, closest wall points and curvature), kept with the wall
    cut_body_ = std::make_shared<ImmersedBoundary>(moving_geometry(m));
    if (m.dim == 3) {   // the octree: CutWall3 (CellCut3.cpp)
        cut3_setup(m);
        return;
    }
    const int M = m.max_level;
    const Mesh fine = generate_cartesian_mesh(m.Lx, m.Ly, m.nx_at(M), m.ny_at(M), m.x0, m.y0);
    const Polygon2D poly = cut_body_->boundary_polygon(std::min(fine.dx, fine.dy));
    int i0 = 0, j0 = 0;
    const Mesh win = cut_moving() ? cut_move_window(m, poly, i0, j0) : cut_window(fine, poly, i0, j0);
    cut_geo_ = std::make_shared<const CutGeometry>(build_cut_geometry(win, poly, i0, j0));
    cut_wall_ = std::make_shared<CutWall2>(win, cut_geo_, *cut_body_, eos_, riemann_, cut_wall_options());
    cut_implicit();
}

CutWall2::Options CellFluxEngine::cut_wall_options() const {
    CutWall2::Options o = phys_.cut_options;
    if (cut_moving()) {   // the moment about the pivot where it is now, the wall's velocity from the pose
        o.moving = true;
        o.round = phys_.cut_round;
        o.cx += cut_body_->built_pose().x;
        o.cy += cut_body_->built_pose().y;
    }
    return o;
}

Mesh CellFluxEngine::cut_move_window(const CellMesh& m, const Polygon2D& poly, int& i0, int& j0) const {
    const int M = m.max_level;
    return ::fv::cut_move_window(generate_cartesian_mesh(m.Lx, m.Ly, m.nx_at(M), m.ny_at(M), m.x0, m.y0), poly, i0, j0);
}

void CellFluxEngine::cut_classify(const CellMesh& m, std::vector<char>& solid) {
    if (cut_wall3_) {
        cut3_classify(m, solid);
        return;
    }
    // a finest leaf of the window is solid when it has no fluid; any other leaf by the centre test (no body near it)
    const ImmersedBoundary& ib = moving_geometry(m);
    const CutGeometry& g = *cut_geo_;
    const Mesh& w = cut_wall_->mesh();
    const int M = m.max_level, n = m.num_leaves();
    solid.assign(static_cast<size_t>(n), 0);
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int c = 0; c < n; ++c) {
        if (m.level[c] == M) {
            const int i = m.ci[c] - g.i0, j = m.cj[c] - g.j0;
            if (i >= 0 && i < w.nx && j >= 0 && j < w.ny) {
                solid[c] = g.alpha[static_cast<size_t>(w.cell(i, j))] == 0.0 ? 1 : 0;
                continue;
            }
        }
        solid[c] = static_cast<char>(ib.solid_at(m.xc(c), m.yc(c), 0.0));
    }
}

void CellFluxEngine::cut_ghost_table(const CellMesh& m) {
    if (cut_wall3_) {
        cut3_ghost_table(m);
        return;
    }
    // the window's cells with no fluid are the solid cells (every one of them: the window covers the body), and the candidates in the order
    // of the finest level; the plain ghost rule (the curved-wall rule assumes a wall at rest)
    const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M);
    const Mesh fine = generate_cartesian_mesh(m.Lx, m.Ly, NX, NY, m.x0, m.y0);
    const CutGeometry& g = *cut_geo_;
    const Mesh& w = cut_wall_->mesh();
    std::vector<char> box(static_cast<size_t>(w.num_cells()), 0);
    std::vector<int> cand;
    for (int c = 0; c < w.num_cells(); ++c)
        if (g.alpha[static_cast<size_t>(c)] == 0.0) {
            box[static_cast<size_t>(c)] = 1;
            cand.push_back((g.j0 + c / w.nx) * NX + (g.i0 + c % w.nx));
        }
    auto ib = std::make_shared<ImmersedBoundary>(*cut_body_);
    ib->enable_ghost_cells_sparse_box(fine, phys_.ibm_slip, false, cand, g.i0, g.j0, w.nx, w.ny, box);
    ghost_ib_ = ib;
}

void CellFluxEngine::cut_record(bool on) {
    if (on) {
        cut_powers_.clear();
        cut_convs_.clear();
        sst_convs_.clear();
    }
    cut_rec_ = on;
}

bool CellFluxEngine::cut_band_holds(const CellMesh& m) {
    if (!cut_wall_ && !cut_wall3_) return false;
    if (m.max_level == 0) return true;   // (one level: every cell is a finest leaf)
    const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M), NZ = m.dim == 3 ? m.nz_at(M) : 1;
    std::vector<int> cells = cut_zone_fine_cells(m);
    if (!ghost_ib_) ghost_referenced_cells(m);
    for (const int c : ghost_ib_->referenced_cells()) cells.push_back(c);
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    std::vector<int> need;   // the cells, dilated by one finest cell (the travel of a coarse step)
    const int dk = m.dim == 3 ? 1 : 0;
    for (const int c : cells) {
        const int i = c % NX, j = (c / NX) % NY, k = c / (NX * NY);
        for (int kk = std::max(0, k - dk); kk <= std::min(NZ - 1, k + dk); ++kk)
            for (int jj = std::max(0, j - 1); jj <= std::min(NY - 1, j + 1); ++jj)
                for (int ii = std::max(0, i - 1); ii <= std::min(NX - 1, i + 1); ++ii) need.push_back((kk * NY + jj) * NX + ii);
    }
    return cut_cells_fine(m, need);
}

std::vector<std::array<int, 3>> CellFluxEngine::cut_wall_cells(const CellMesh& m, bool with_solid) const {
    std::vector<std::array<int, 3>> out;
    const auto take = [&](const auto& wall, int i0, int j0, int k0, const auto& solid) {
        const Mesh& w = wall.mesh();
        std::vector<char> in(static_cast<size_t>(w.num_cells()), 0);
        for (const int c : wall.band_cells()) in[static_cast<size_t>(c)] = 1;
        for (int c = 0; c < w.num_cells(); ++c)
            if (in[static_cast<size_t>(c)] || (with_solid && solid(c))) out.push_back({i0 + c % w.nx, j0 + (c / w.nx) % w.ny, k0 + c / (w.nx * w.ny)});
    };
    if (m.dim == 3) {
        const CutGeometry3& g = cut_wall3_->geometry();
        take(*cut_wall3_, g.i0, g.j0, g.k0, [&](int c) { return g.solid[static_cast<size_t>(c)] != 0; });
    } else {
        const CutGeometry& g = *cut_geo_;
        take(*cut_wall_, g.i0, g.j0, 0, [&](int c) { return g.alpha[static_cast<size_t>(c)] == 0.0; });
    }
    return out;
}

CellBox CellFluxEngine::cut_wall_box(const CellMesh& m, bool with_solid, int r) const {
    const std::vector<std::array<int, 3>> cells = cut_wall_cells(m, with_solid);
    if (cells.empty()) return {};
    const int M = m.max_level;
    if (m.dim == 3) return dilate_cells3(cells, m.nx_at(M), m.ny_at(M), m.nz_at(M), r, m.periodic_x, m.periodic_y, m.periodic_z);
    std::vector<std::array<int, 2>> flat;
    for (const std::array<int, 3>& c : cells) flat.push_back({c[0], c[1]});
    return dilate_cells(flat, m.nx_at(M), m.ny_at(M), r, m.periodic_x, m.periodic_y);
}

void CellFluxEngine::mark_wall(const CellMesh& m, std::vector<BlockMark>& marks) {
    if (!has_body()) return;
    const int n = m.num_leaves(), M = m.max_level;
    marks.assign(static_cast<size_t>(n), BlockMark::None);
    cut_setup(m);   // the wall at the body's present pose
    if (six_cell_stencil()) {   // the solid leaves: the coming build takes them over
        const bool inc = !m.prev_leaf.empty() && built_mesh_ == &m && built_version_ == m.version - 1 && static_cast<int>(m.prev_leaf.size()) == n;
        classify(m, inc ? &solid_ : nullptr, ahead_solid_);
        ahead_mesh_ = &m;
        ahead_version_ = m.version;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = 0; c < n; ++c)
            if (ahead_solid_[static_cast<size_t>(c)]) marks[static_cast<size_t>(c)] = BlockMark::Reach;
    }
    const auto put = [&](int i, int j, int k, BlockMark mark) {
        const int c = m.find(M, i, j, k);
        if (c >= 0 && marks[static_cast<size_t>(c)] != BlockMark::Reach) marks[static_cast<size_t>(c)] = mark;
    };
    if (!cut_moving()) {
        for (const std::array<int, 3>& c : cut_wall_cells(m, false)) put(c[0], c[1], c[2], BlockMark::Beside);
        return;
    }
    // a moving wall: kCutMoveSlack cells more, so that the blocks hold while it travels (wall_clears_blocks)
    const auto put_box = [&](bool with_solid, BlockMark mark) {
        const CellBox b = cut_wall_box(m, with_solid, kCutMoveSlack);
        for (size_t q = 0; q < b.g.size(); ++q)
            if (b.g[q]) put(b.i0 + static_cast<int>(q) % b.w, b.j0 + (static_cast<int>(q) / b.w) % b.h, b.k0 + static_cast<int>(q) / (b.w * b.h), mark);
    };
    if (six_cell_stencil()) put_box(true, BlockMark::Reach);
    else put_box(false, BlockMark::Beside);
    marked_mesh_ = &m;
    marked_travel_ = 0.0;
}

bool CellFluxEngine::wall_clears_blocks(const CellMesh& m) const {
    if (m.blocks.empty() || !cut_moving() || (!cut_wall_ && !cut_wall3_)) return true;
    // One level: the blocks were chosen clear of kCutMoveSlack cells round the wall; with less travel since than that and the cell the test below
    // adds there is nothing to look at. (Whatever this says, a pass that finds the wall in a block stops the run: kWallInBlocks.)
    if (m.max_level == 0 && marked_mesh_ == &m && marked_travel_ <= kCutMoveSlack - 2) return true;
    // Every cell the wall can reach in the coming step (one finest cell of travel), and those the face rule of the blocks keeps clear of it: the
    // one beside it, with WENO5-Z as many as a face reads across a side of a solid leaf.
    const bool six = six_cell_stencil();
    const CellBox b = cut_wall_box(m, six, 1);
    const int M = m.max_level, reach = six ? 3 : 1, ext[3] = {b.w, b.h, b.d}, stride[3] = {1, b.w, b.w * b.h};
    const int size[3] = {m.nx_at(M), m.ny_at(M), m.nz_at(M)};
    const bool per[3] = {m.periodic_x, m.periodic_y, m.dim == 3 && m.periodic_z};
    const auto inner = [&](int i, int j, int k) {
        int x[3] = {i, j, k};
        for (int a = 0; a < m.dim; ++a) {
            if (per[a]) x[a] = (x[a] + size[a]) % size[a];
            else if (x[a] < 0 || x[a] >= size[a]) return false;
        }
        const int c = m.find(M, x[0], x[1], x[2]);
        return c >= 0 && m.inner[static_cast<size_t>(c)] != 0;
    };
    for (int q = 0; q < static_cast<int>(b.g.size()); ++q) {
        if (!b.g[static_cast<size_t>(q)]) continue;
        const int o[3] = {q % b.w, (q / b.w) % b.h, q / (b.w * b.h)};
        const int x[3] = {b.i0 + o[0], b.j0 + o[1], b.k0 + o[2]};
        if (inner(x[0], x[1], x[2])) return false;
        for (int a = 0; a < m.dim; ++a)
            for (int s = -1; s <= 1; s += 2) {
                const int to = o[a] + s;
                if (to >= 0 && to < ext[a] && b.g[static_cast<size_t>(q + s * stride[a])]) continue;   // (that cell looks further itself)
                for (int t = 1; t <= reach; ++t)
                    if (inner(x[0] + (a == 0 ? s * t : 0), x[1] + (a == 1 ? s * t : 0), x[2] + (a == 2 ? s * t : 0))) return false;
            }
    }
    return true;
}

bool CellFluxEngine::cut_cells_fine(const CellMesh& m, std::vector<int> cells) {
    const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M);
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    // several ranks with a partition (the set is the same on every rank): each counts the cells it owns as finest leaves, the sum decides
    const bool shared = cut_allgather && !owned_mask_.empty();
    double have = 0.0;
    for (const int c : cells) {
        const int l = m.dim == 3 ? m.find(M, c % NX, (c / NX) % NY, c / (NX * NY)) : m.find(M, c % NX, c / NX);
        if (l >= 0 && (!shared || owned_mask_[static_cast<size_t>(l)])) have += 1.0;
    }
    if (shared) {
        std::vector<double> all;
        cut_allgather({have}, all);
        have = 0.0;
        for (const double v : all) have += v;
    }
    return have == static_cast<double>(cells.size());
}

void CellFluxEngine::cut_move(const CellMesh& m, Field& U, double dt, const std::vector<double>& weights, Field* turbulence) {
    if (cut_wall3_ && sst_on()) throw std::logic_error("the SST model past a moving body runs in 2-D");
    ProfileScope profile(Section::CutMove);
    if (!cut_moving() || (!cut_wall_ && !cut_wall3_)) throw std::logic_error("CellFluxEngine::cut_move: no moving cut-cell wall");
    if (cut_wall3_) {   // the octree (CellCut3.cpp)
        cut3_move(m, U, dt, weights);
        return;
    }
    const int M = m.max_level, NX = m.nx_at(M);
    const double hx = m.dx(M), hy = m.dy(M), area = hx * hy;
    // the substep's work and transpiration from the records of its stages (the stage weights of the scheme)
    if (cut_powers_.size() != weights.size() || cut_convs_.size() != weights.size())
        throw std::logic_error("cut-cell wall: the stage records do not match the time scheme's stages");
    {
        double wsum = 0.0;
        for (size_t s = 0; s < weights.size(); ++s) wsum += weights[s] * cut_powers_[s];
        cut_work_ += dt * wsum;
    }
    const std::shared_ptr<ImmersedBoundary> old_body = cut_body_;
    const std::shared_ptr<const CutGeometry> old_geo = cut_geo_;
    const std::shared_ptr<CutWall2> old_wall = cut_wall_;
    const Mesh old_win = old_wall->mesh();
    const auto global = [&](const CutGeometry& g, const Mesh& w, int c) { return (g.j0 + c / w.nx) * NX + (g.i0 + c % w.nx); };
    // the step's transpiration, given back: per old cut cell (finest-level cells)
    std::vector<std::pair<int, State>> given;
    for (size_t k = 0; k < old_geo->cut.size(); ++k) {
        State a{};
        for (size_t s = 0; s < weights.size(); ++s)
            for (int q = 0; q < kNVar; ++q) a[q] += weights[s] * cut_convs_[s][k][q];
        for (int q = 0; q < kNVar; ++q) a[q] *= dt;
        given.push_back({global(*old_geo, old_win, old_geo->cut[k]), a});
    }
    std::vector<std::pair<int, State>> given_T;   // the same of rho k and rho omega (slots 0 and 1), from the rank that holds the cell
    if (sst_on()) {
        if (!turbulence || turbulence->size() != U.size() || sst_convs_.size() != weights.size())
            throw std::logic_error("CellFluxEngine::cut_move: no k and omega to carry with the wall");
        std::vector<double> sum(2 * given.size(), 0.0);
        for (size_t k = 0; k < given.size(); ++k)
            for (size_t s = 0; s < weights.size(); ++s)
                for (size_t q = 0; q < 2; ++q) sum[2 * k + q] += dt * weights[s] * sst_convs_[s][k][q];
        if (cut_allgather) {
            std::vector<double> mine, all;
            for (size_t k = 0; k < given.size(); ++k)
                if (cut_owns(old_geo->cut[k])) mine.insert(mine.end(), {static_cast<double>(k), sum[2 * k], sum[2 * k + 1]});
            cut_allgather(mine, all);
            if (all.size() != 3 * given.size()) throw std::logic_error("cut-cell wall: the ranks do not hold every cut cell once");
            for (size_t r = 0; r < all.size(); r += 3)
                for (size_t q = 0; q < 2; ++q) sum[2 * static_cast<size_t>(all[r]) + q] = all[r + 1 + q];
        }
        for (size_t k = 0; k < given.size(); ++k) given_T.push_back({given[k].first, State{sum[2 * k], sum[2 * k + 1], 0.0, 0.0, 0.0}});
    }
    cut_powers_.clear();
    cut_convs_.clear();
    sst_convs_.clear();
    // the leaf of a finest cell (-1: not held here; on one rank every cell the wall reads must be a finest leaf)
    const char* not_fine = "The cut-cell wall of the moving body reads a cell that is not at the finest level (the body band did not follow it)";
    const auto leaf_of = [&](int fc) {
        const int l = m.find(M, fc % NX, fc / NX);
        if (l < 0 && !cut_allgather) throw std::runtime_error(not_fine);
        return l;
    };
    // the body at the new pose (the host moved the factory's body)
    ibm_geo_.reset();
    const ImmersedBoundary& now = moving_geometry(m);
    const ImmersedBoundary::BodyPose& po = old_body->built_pose();
    const ImmersedBoundary::BodyPose& pn = now.built_pose();
    const double travel = std::max(std::abs(pn.x - po.x) / hx, std::abs(pn.y - po.y) / hy) +
                          std::abs(pn.angle - po.angle) * old_body->rotation_reach() / std::min(hx, hy);
    marked_travel_ += travel;
    if (travel == 0.0) {   // the geometry stays (a circle turns about its centre, a body at rest): the wall's velocity, the amounts back
        const auto back = [&](const std::vector<std::pair<int, State>>& amounts, Field& to) {
            for (const auto& e : amounts) {   // (every rank adds the same amounts to the copies it holds)
                const int l = leaf_of(e.first);
                if (l < 0) continue;
                const int c = old_win.cell(e.first % NX - old_geo->i0, e.first / NX - old_geo->j0);
                const double vol = old_geo->alpha[static_cast<size_t>(c)] * area;
                for (int q = 0; q < kNVar; ++q) to[static_cast<size_t>(l)][q] += e.second[q] / vol;
            }
        };
        back(given, U);
        if (sst_on()) back(given_T, *turbulence);
        cut_body_->set_velocity(pn.u, pn.v);
        cut_body_->set_angular_velocity(pn.omega);
        if (ghost_ib_) {
            ghost_ib_->set_velocity(pn.u, pn.v);
            ghost_ib_->set_angular_velocity(pn.omega);
        }
        return;
    }
    if (travel > 0.5) throw std::runtime_error("the cut-cell wall: the moving body travelled more than half a finest cell in a substep (lower the CFL number)");
    // the velocity of the wall during the substep that ends here: the rigid motion of the pose it was built at; a circle's rotation is along
    // the wall, so only its translation sweeps
    const double ub = old_body->pose().u, vb = old_body->pose().v, om = phys_.cut_round ? 0.0 : old_body->pose().omega;
    const double px = phys_.cut_options.cx + po.x, py = phys_.cut_options.cy + po.y;
    const auto wall_velocity = [=](double x, double y, double& u, double& v) {
        u = ub - om * (y - py);
        v = vb + om * (x - px);
    };
    // the window: kept while the new pose's window lies in it, else the window of the new pose (and the old geometry built again on it: the
    // geometry does not depend on its window)
    const Mesh fine = generate_cartesian_mesh(m.Lx, m.Ly, NX, m.ny_at(M), m.x0, m.y0);
    const Polygon2D poly = now.boundary_polygon(std::min(fine.dx, fine.dy));
    int ni0 = 0, nj0 = 0;
    const Mesh need = cut_window(fine, poly, ni0, nj0);
    const auto inside = [](int a0, int b0, const Mesh& a, int c0, int d0, const Mesh& b) {
        return a0 >= c0 && b0 >= d0 && a0 + a.nx <= c0 + b.nx && b0 + a.ny <= d0 + b.ny;
    };
    Mesh win = old_win;
    int i0 = old_geo->i0, j0 = old_geo->j0;
    std::shared_ptr<const CutGeometry> from = old_geo;
    if (!inside(ni0, nj0, need, i0, j0, win)) {
        win = cut_move_window(m, poly, i0, j0);
        int oi0 = 0, oj0 = 0;
        const Polygon2D old_poly = old_body->boundary_polygon(std::min(fine.dx, fine.dy));
        const Mesh old_need = cut_window(fine, old_poly, oi0, oj0);
        if (!inside(oi0, oj0, old_need, i0, j0, win)) throw std::logic_error("cut-cell wall: the new window does not hold the old pose");
        from = std::make_shared<const CutGeometry>(build_cut_geometry(win, old_poly, i0, j0));
    }
    const CutGeometry& a = *from;
    auto g = std::make_shared<const CutGeometry>(build_cut_geometry(win, poly, i0, j0));
    // the apertures of the faces of the cut cells of either pose averaged over the substep (swept_apertures: exact for a translation); the
    // other faces keep theirs
    std::vector<double> bbar(a.beta.begin(), a.beta.end());
    {
        std::vector<char> seen(static_cast<size_t>(win.num_faces()), 0);
        std::vector<SweptFace> sf;
        std::vector<int> bfaces;
        const auto add = [&](int f, int axis, int i, int j) {
            if (seen[static_cast<size_t>(f)]) return;
            seen[static_cast<size_t>(f)] = 1;
            bfaces.push_back(f);
            sf.push_back({axis, i, j, 0, a.beta[static_cast<size_t>(f)], g->beta[static_cast<size_t>(f)]});
        };
        for (const CutGeometry* gg : {&a, g.get()})
            for (const int c : gg->cut) {
                const int i = c % win.nx, j = c / win.nx;
                add(win.xface(i, j), 0, i, j);
                add(win.xface(i + 1, j), 0, i + 1, j);
                add(win.yface(i, j), 1, i, j);
                add(win.yface(i, j + 1), 1, i, j + 1);
            }
        const std::vector<double> avg = swept_apertures(win, old_body->boundary_polygon(std::min(fine.dx, fine.dy)), pn.x - po.x, pn.y - po.y,
                                                        phys_.cut_round ? 0.0 : pn.angle - po.angle, px, py, sf, i0, j0);
        for (size_t k = 0; k < bfaces.size(); ++k) bbar[static_cast<size_t>(bfaces[k])] = avg[k];
    }
    cut_body_ = std::make_shared<ImmersedBoundary>(now);   // (the old body stays alive with the old wall until the end)
    auto wall = std::make_shared<CutWall2>(win, g, *cut_body_, eos_, riemann_, cut_wall_options());
    const auto wcell = [&](int fc) { return win.cell(fc % NX - i0, fc / NX - j0); };
    // the cells the remap, the link states and the redistribution read (window cells): the cells whose fluid changed, the old cut cells
    // (their transpiration given back) and the cells of the faces whose aperture changed, each with its 3 x 3 block, and the new wall's zone
    const int nx = win.nx, ny = win.ny, n = win.num_cells();
    std::vector<char> mark(static_cast<size_t>(n), 0);
    const auto block = [&](int c) {
        const int i = c % nx, j = c / nx;
        for (int jj = std::max(0, j - 1); jj <= std::min(ny - 1, j + 1); ++jj)
            for (int ii = std::max(0, i - 1); ii <= std::min(nx - 1, i + 1); ++ii) mark[static_cast<size_t>(win.cell(ii, jj))] = 1;
    };
    for (int c = 0; c < n; ++c)
        if (a.alpha[static_cast<size_t>(c)] != g->alpha[static_cast<size_t>(c)]) block(c);
    for (const int c : a.cut) block(c);
    for (int j = 0; j < ny; ++j)
        for (int i = 1; i < nx; ++i) {
            const size_t f = static_cast<size_t>(win.xface(i, j));
            if (a.beta[f] != g->beta[f] || bbar[f] != a.beta[f]) {
                block(win.cell(i - 1, j));
                block(win.cell(i, j));
            }
        }
    for (int j = 1; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const size_t f = static_cast<size_t>(win.yface(i, j));
            if (a.beta[f] != g->beta[f] || bbar[f] != a.beta[f]) {
                block(win.cell(i, j - 1));
                block(win.cell(i, j));
            }
        }
    for (const int c : wall->zone()) mark[static_cast<size_t>(c)] = 1;
    for (const std::vector<int>& grp : wall->link_groups())
        for (const int c : grp) mark[static_cast<size_t>(c)] = 1;
    std::vector<int> reads, leaves;
    for (int c = 0; c < n; ++c)
        if (mark[static_cast<size_t>(c)]) {
            reads.push_back(c);
            leaves.push_back(leaf_of(global(*g, win, c)));
        }
    Field Uw(static_cast<size_t>(n), State{}), Tw(sst_on() ? static_cast<size_t>(n) : 0, State{});
    if (cut_allgather) {   // several ranks: the states of the read set from their owners (every rank moves the wall the same way)
        std::vector<double> mine, all;
        for (size_t k = 0; k < reads.size(); ++k) {
            const int l = leaves[k];
            if (l < 0 || (!owned_mask_.empty() && !owned_mask_[static_cast<size_t>(l)])) continue;
            mine.push_back(static_cast<double>(reads[k]));
            mine.insert(mine.end(), U[static_cast<size_t>(l)].begin(), U[static_cast<size_t>(l)].end());
            if (sst_on()) mine.insert(mine.end(), {(*turbulence)[static_cast<size_t>(l)][0], (*turbulence)[static_cast<size_t>(l)][1]});
        }
        cut_allgather(mine, all);
        std::vector<char> filled(static_cast<size_t>(n), 0);
        const size_t width = sst_on() ? 8 : 6;
        for (size_t k = 0; k + width <= all.size(); k += width) {
            const size_t c = static_cast<size_t>(all[k]);
            for (int q = 0; q < kNVar; ++q) Uw[c][static_cast<size_t>(q)] = all[k + 1 + static_cast<size_t>(q)];
            if (sst_on()) Tw[c] = State{all[k + 6], all[k + 7], 0.0, 0.0, 0.0};
            filled[c] = 1;
        }
        for (const int c : reads)
            if (!filled[static_cast<size_t>(c)]) throw std::runtime_error(not_fine);
    } else {
        for (size_t k = 0; k < reads.size(); ++k) Uw[static_cast<size_t>(reads[k])] = U[static_cast<size_t>(leaves[k])];
        for (size_t k = 0; sst_on() && k < reads.size(); ++k) Tw[static_cast<size_t>(reads[k])] = (*turbulence)[static_cast<size_t>(leaves[k])];
    }
    // the substep's swept volume: phi = -dt (bbar - beta_old) A (u_w . n) per face, exchanged with the state of the cell that gives it
    std::vector<std::pair<int, State>> extra, extra_T;
    std::vector<CutOrphanVolume> orphans;
    for (const auto& e : given) extra.push_back({wcell(e.first), e.second});
    for (const auto& e : given_T) extra_T.push_back({wcell(e.first), e.second});
    const auto exchange = [&](int ca, int cb, int f, bool xface, double x, double y) {
        const double db = bbar[static_cast<size_t>(f)] - a.beta[static_cast<size_t>(f)];
        if (db == 0.0) return;
        double u, v;
        wall_velocity(x, y, u, v);
        const double phi = -dt * db * (xface ? hy : hx) * (xface ? u : v);   // the volume cell ca gains (cb loses)
        if (phi == 0.0) return;
        const int gain = phi > 0.0 ? ca : cb, give = phi > 0.0 ? cb : ca;
        const int src = a.alpha[static_cast<size_t>(give)] > 0.0 ? give : a.alpha[static_cast<size_t>(gain)] > 0.0 ? gain : -1;
        if (src < 0) { orphans.push_back({gain, give, std::abs(phi)}); return; }   // (two cells without fluid: their donors' state, in the remap)
        const auto carry = [&](const Field& W, std::vector<std::pair<int, State>>& to) {
            State t, mt;
            for (int q = 0; q < kNVar; ++q) {
                t[q] = W[static_cast<size_t>(src)][q] * std::abs(phi);
                mt[q] = -t[q];
            }
            to.push_back({gain, t});
            to.push_back({give, mt});
        };
        carry(Uw, extra);
        if (sst_on()) carry(Tw, extra_T);
    };
    for (int j = 0; j < ny; ++j)   // the window's inner faces (the window's sides are open faces of whole cells)
        for (int i = 1; i < nx; ++i) {
            const int f = win.xface(i, j);
            const double mid = 0.5 * (a.face_mid[static_cast<size_t>(f)] + g->face_mid[static_cast<size_t>(f)]);
            exchange(win.cell(i - 1, j), win.cell(i, j), f, true, m.x0 + (i0 + i) * hx, m.y0 + (j0 + j + mid) * hy);
        }
    for (int j = 1; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const int f = win.yface(i, j);
            const double mid = 0.5 * (a.face_mid[static_cast<size_t>(f)] + g->face_mid[static_cast<size_t>(f)]);
            exchange(win.cell(i, j - 1), win.cell(i, j), f, false, m.x0 + (i0 + i + mid) * hx, m.y0 + (j0 + j) * hy);
        }
    cut_remap(win, a, *g, Uw, &extra, &orphans);
    if (sst_on()) cut_remap(win, a, *g, Tw, &extra_T, &orphans);   // (the geometries alone decide which cells give and take)
    cut_geo_ = g;
    cut_wall_ = wall;
    cut_implicit();   // (the wall of the new pose: its small cells' diagonals; the zone's states are given back)
    // the remapped states: a sliver's control volume one state, the small cells redistributed; back to the leaves
    cut_wall_->link_states(Uw);
    if (sst_on()) cut_wall_->link_states(Tw);
    cut_wall_->redistribute(Uw, {}, sst_on() ? &Tw : nullptr);
    for (size_t k = 0; k < reads.size(); ++k)   // (every copy this rank holds: owned and halo leaves get the same bits)
        if (leaves[k] >= 0) {
            U[static_cast<size_t>(leaves[k])] = Uw[static_cast<size_t>(reads[k])];
            if (sst_on()) (*turbulence)[static_cast<size_t>(leaves[k])] = Tw[static_cast<size_t>(reads[k])];
        }
    const bool known = sst_on() && sst_version_ == m.version && sst_d_.size() == static_cast<size_t>(nleaf_);
    cut_after_move(m);
    if (known) {   // (the coarser leaves keep the distances of the start of the coarse step: sst_follow_body)
        sst_version_ = m.version;
        sst_moved_ = true;
    }
}

void CellFluxEngine::cut_after_move(const CellMesh& m) {
    // the leaves of the new pose: solid classification, ghost table, the wall's leaves and faces (the lists read the solid leaves with WENO5-Z)
    cut_classify(m, solid_);
    ghost_ib_.reset();
    const bool shared = cut_allgather && !owned_mask_.empty();   // (a rank's share: the readiness is a fact of the whole mesh)
    if (shared) {
        ghost_referenced_cells(m);
        ghost_whole_ready_ = cut_cells_fine(m, ghost_ib_->referenced_cells()) ? 1 : 0;
    }
    map_ghost_cells(m, nullptr);
    map_cut_cells(m, nullptr, shared ? (cut_cells_fine(m, cut_zone_fine_cells(m)) ? 1 : 0) : -1);
    if (six_cell_stencil()) {
        far_cells(m);
        // the wide faces changed with the solid leaves: the W entries each level reads (a rank's share: its own face lists; the halo
        // already holds the outer cells of every face that may be wide, see mark_face)
        if (owned_mask_.empty()) rebuild_lists(m, nullptr);
        else refresh_need(m);
    }
    if (!ghost_ready_ || !cut_ready_)
        throw std::runtime_error("The cut-cell wall of the moving body is no longer on the finest level (the body band did not follow it)");
}

void CellFluxEngine::cut_mask(std::vector<char>& mask, int nx_fine) const {
    const CutGeometry& g = *cut_geo_;
    const Mesh& w = cut_wall_->mesh();
    for (int c = 0; c < w.num_cells(); ++c)
        mask[static_cast<size_t>(g.j0 + c / w.nx) * nx_fine + (g.i0 + c % w.nx)] = g.alpha[static_cast<size_t>(c)] == 0.0 ? 1 : 0;
}

std::vector<int> CellFluxEngine::cut_fine_cells(const CellMesh& m) {
    cut_setup(m);
    std::vector<int> out;
    if (!cut_wall_) return out;
    const CutGeometry& g = *cut_geo_;
    const int nw = cut_wall_->mesh().nx, NX = m.nx_at(m.max_level);
    for (const int c : g.cut) out.push_back((g.j0 + c / nw) * NX + (g.i0 + c % nw));
    return out;
}

std::vector<int> CellFluxEngine::cut_zone_fine_cells(const CellMesh& m) {
    cut_setup(m);
    std::vector<int> out;
    if (cut_wall3_ && cut_moving()) {   // the octree's moving wall (the static one's readiness is map_cut_cells3's)
        const CutGeometry3& g = cut_wall3_->geometry();
        const Mesh& w = cut_wall3_->mesh();
        const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M);
        for (const int c : cut_wall3_->zone())
            out.push_back(((g.k0 + c / (w.nx * w.ny)) * NY + (g.j0 + (c / w.nx) % w.ny)) * NX + (g.i0 + c % w.nx));
        return out;
    }
    if (!cut_wall_) return out;
    const CutGeometry& g = *cut_geo_;
    const int nw = cut_wall_->mesh().nx, NX = m.nx_at(m.max_level);
    for (const int c : cut_wall_->zone()) out.push_back((g.j0 + c / nw) * NX + (g.i0 + c % nw));
    return out;
}

bool CellFluxEngine::cut_owns(int c) const {
    const int l = cut_leaf_[static_cast<size_t>(c)];
    return l >= 0 && (owned_mask_.empty() || owned_mask_[static_cast<size_t>(l)]);
}

// A state per window cell, zero at the band cells (the ones read); the others keep what they held.
void CellFluxEngine::clear_band(FaceField& a, const Mesh& window, const std::vector<int>& band) {
    resize_work(a, static_cast<size_t>(window.num_cells()));
    for (const int c : band) a[static_cast<size_t>(c)] = State{};
}

void CellFluxEngine::map_cut_cells(const CellMesh& m, const CellMesh* whole, int known) {
    cut_ready_ = false;
    leaf_cut_.clear();
    cut_bface_all_.clear();
    cut_bface_.clear();
    cut_wface_.clear();
    sst_version_ = -1;   // (the leaves beside the wall)
    if (!tiles_.empty()) tiles_.back().wall_moved = true;
    drop_outside();
    if (cut_wall3_) {
        map_cut_cells3(m, whole, known);
        return;
    }
    if (!cut_wall_) return;
    const CutWall2& w = *cut_wall_;
    const Mesh& wm = w.mesh();
    const CutGeometry& g = *cut_geo_;
    const int M = m.max_level;
    // ready when every zone cell is a finest-level leaf of the whole mesh: a fact given (the ranks' count, CellParallel), or looked up
    if (known == 0) return;
    if (known < 0) {
        const CellMesh& all = whole ? *whole : m;
        for (const int c : w.zone())
            if (all.find(M, g.i0 + c % wm.nx, g.j0 + c / wm.nx) < 0) return;
    }
    // the zone's leaves this mesh holds (a rank's share holds a part of it)
    cut_leaf_.assign(static_cast<size_t>(wm.num_cells()), -1);
    for (const int c : w.zone()) cut_leaf_[static_cast<size_t>(c)] = m.find(M, g.i0 + c % wm.nx, g.j0 + c / wm.nx);
    leaf_cut_.assign(static_cast<size_t>(nleaf_), -1);
    cut_wface_.assign(static_cast<size_t>(wm.num_faces()), -1);
    for (const int c : w.band_cells()) {
        const int leaf = cut_leaf_[static_cast<size_t>(c)], i = c % wm.nx, j = c / wm.nx;
        if (leaf < 0) continue;
        leaf_cut_[static_cast<size_t>(leaf)] = c;
        const int wf[4] = {wm.xface(i, j), wm.xface(i + 1, j), wm.yface(i, j), wm.yface(i, j + 1)};
        for (int s = 0; s < 4; ++s) {
            const int k0 = m.side_ptr[static_cast<size_t>(4 * leaf + s)], k1 = m.side_ptr[static_cast<size_t>(4 * leaf + s + 1)];
            if (k1 - k0 != 1) continue;   // a side the share does not hold (its leaf is not owned: nothing of it is computed here)
            const int f = m.side_face[static_cast<size_t>(k0)];
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            if (face.kind == CellFaceKind::CoarseFine) throw std::logic_error("cut-cell wall: a face of its band is a coarse-fine face");
            cut_wface_[static_cast<size_t>(wf[s])] = f;
            if (face.kind == CellFaceKind::Interior) cut_bface_all_.push_back(f);
        }
    }
    std::sort(cut_bface_all_.begin(), cut_bface_all_.end());
    cut_bface_all_.erase(std::unique(cut_bface_all_.begin(), cut_bface_all_.end()), cut_bface_all_.end());
    clear_band(cut_R_, wm, w.band_cells());
    cut_ready_ = true;
    cut_filter_faces(m);
}

void CellFluxEngine::cut_refresh_share(const CellMesh& m) {
    if (cut_wall_ || cut_wall3_) cut_filter_faces(m);
}

CutGather CellFluxEngine::cut_gather_hook() {
    // (through this engine: CellParallel may set cut_allgather again, and the wall must not keep an old copy)
    return [this](const std::vector<double>& mine, std::vector<double>& all) { cut_allgather(mine, all); };
}

template <class Wall>
void CellFluxEngine::cut_check_faces(const Wall& w) const {
    const Mesh& wm = w.mesh();
    const auto mapped = [&](int wf) { return cut_wface_[static_cast<size_t>(wf)] >= 0; };
    for (const int c : w.band_cells()) {
        if (!cut_owns(c)) continue;
        const int i = c % wm.nx, j = (c / wm.nx) % wm.ny, k = c / (wm.nx * wm.ny);
        bool ok = mapped(wm.xface(i, j, k)) && mapped(wm.xface(i + 1, j, k)) && mapped(wm.yface(i, j, k)) && mapped(wm.yface(i, j + 1, k));
        if (wm.is3d()) ok = ok && mapped(wm.zface(i, j, k)) && mapped(wm.zface(i, j, k + 1));
        if (!ok) throw std::logic_error("cut-cell wall: a face of the band is not mapped");
    }
}

void CellFluxEngine::cut_filter_faces(const CellMesh& m) {
    sst_version_ = -1;
    cut_bface_.clear();
    if (cut_wall3_) cut_wall3_->set_share({}, {});   // (the whole wall until this rank's faces are known)
    if (cut_wall_) cut_wall_->set_share({}, {});
    // (a build of a rank's share has no lists yet: set_partition makes them, and filters again)
    if (!cut_ready_ || lface_.size() <= static_cast<size_t>(m.max_level)) return;
    if (cut_wall3_) cut_check_faces(*cut_wall3_);
    else cut_check_faces(*cut_wall_);
    // the band faces this rank computes (every one without a partition)
    if (owned_mask_.empty()) {
        cut_bface_ = cut_bface_all_;
        if (cut_wall3_) cut_wall3_->set_share({}, cut_gather_hook());
        return;
    }
    std::vector<int> copy;
    const std::vector<int>& mine = lface_[static_cast<size_t>(m.max_level)];
    if (!std::is_sorted(mine.begin(), mine.end())) {
        copy = mine;
        std::sort(copy.begin(), copy.end());
    }
    const std::vector<int>& sorted = copy.empty() ? mine : copy;
    for (const int f : cut_bface_all_)
        if (std::binary_search(sorted.begin(), sorted.end(), f)) cut_bface_.push_back(f);
    // the octree's wall on a rank's share: it fits only the band cells this rank's cells and faces read, and gathers the loads
    if (cut_wall3_) {
        std::vector<char> active;
        if (cut_allgather)
            active = cut_wall3_->share_of([&](int c) { return cut_owns(c); },
                                          [&](int wf) {
                                              const int f = cut_wface_[static_cast<size_t>(wf)];
                                              return f >= 0 && std::binary_search(sorted.begin(), sorted.end(), f);
                                          });
        cut_wall3_->set_share(std::move(active), cut_gather_hook());
    } else if (cut_wall_ && cut_allgather) {   // the 2-D wall: the same share
        cut_wall_->set_share(cut_wall_->share_of([&](int c) { return cut_owns(c); },
                                                 [&](int wf) {
                                                     const int f = cut_wface_[static_cast<size_t>(wf)];
                                                     return f >= 0 && std::binary_search(sorted.begin(), sorted.end(), f);
                                                 }),
                             cut_gather_hook());
    }
}

bool CellFluxEngine::cut_zone_plan() {
    if (!cut_allgather || !cut_exchange || cut_ranks < 2 || (!cut_wall_ && !cut_wall3_)) return false;
    const long long epoch = cut_wall3_ ? cut_wall3_->share_epoch() : cut_wall_->share_epoch();
    if (zplan_epoch_ == epoch) return !zplan_need_.empty();
    // (collective: every rank's wall and share change at the same points)
    zplan_epoch_ = epoch;
    const auto held = [&](int c) { return cut_owns(c); };
    zplan_need_ = cut_wall3_ ? cut_wall3_->needed_slots(held) : cut_wall_->needed_slots(held);
    zplan_send_.assign(static_cast<size_t>(cut_ranks), {});
    zplan_recv_.assign(static_cast<size_t>(cut_ranks), 0);
    zplan_poison_ = switch_on("FENICE_CHECK_HALO");
    if (zplan_need_.empty()) return false;   // (no share: the same on every rank)
    const std::vector<int>& zone = cut_wall3_ ? cut_wall3_->zone() : cut_wall_->zone();
    // the link groups with a member this rank holds a leaf of (owned or halo): the fallback flags flag such a group as a whole on every
    // rank that holds one of its leaves
    {
        std::vector<int> pos;   // 2-D: window cell -> zone position
        if (!cut_wall3_) {
            pos.assign(static_cast<size_t>(cut_wall_->mesh().num_cells()), -1);
            for (size_t t = 0; t < zone.size(); ++t) pos[static_cast<size_t>(zone[t])] = static_cast<int>(t);
        }
        const auto at = [&](int c) { return static_cast<size_t>(cut_wall3_ ? cut_wall3_->slot(c) : pos[static_cast<size_t>(c)]); };
        for (const std::vector<int>& grp : cut_wall3_ ? cut_wall3_->link_groups() : cut_wall_->link_groups()) {
            bool here = false;
            for (const int c : grp) {
                const int l = cut_leaf_[static_cast<size_t>(c)];
                here = here || (l >= 0 && l < nleaf_);
            }
            if (here)
                for (const int c : grp) zplan_need_[at(c)] = 1;
        }
    }
    // the requests: (rank, count, positions) of every rank; a rank sends the requested positions it holds
    std::vector<double> mine{static_cast<double>(cut_rank), 0.0}, all;
    for (size_t t = 0; t < zplan_need_.size(); ++t)
        if (zplan_need_[t] && !cut_owns(zone[t])) mine.push_back(static_cast<double>(t));
    mine[1] = static_cast<double>(mine.size() - 2);
    cut_allgather(mine, all);
    std::vector<double> counts;
    for (size_t k = 0; k + 2 <= all.size();) {
        const int r = static_cast<int>(all[k]);
        const size_t n = static_cast<size_t>(all[k + 1]);
        if (r != cut_rank)
            for (size_t q = 0; q < n; ++q) {
                const int t = static_cast<int>(all[k + 2 + q]);
                if (cut_owns(zone[static_cast<size_t>(t)])) zplan_send_[static_cast<size_t>(r)].push_back(t);
            }
        k += 2 + n;
    }
    for (int r = 0; r < cut_ranks; ++r)
        if (!zplan_send_[static_cast<size_t>(r)].empty())
            counts.insert(counts.end(), {static_cast<double>(cut_rank), static_cast<double>(r), static_cast<double>(zplan_send_[static_cast<size_t>(r)].size())});
    all.clear();
    cut_allgather(counts, all);
    size_t got = 0;
    for (size_t k = 0; k + 3 <= all.size(); k += 3)
        if (static_cast<int>(all[k + 1]) == cut_rank) {
            zplan_recv_[static_cast<size_t>(all[k])] = static_cast<size_t>(all[k + 2]);
            got += static_cast<size_t>(all[k + 2]);
        }
    if (got != mine.size() - 2) throw std::logic_error("cut-cell wall: a zone state this rank reads has no owner");
    return true;
}

void CellFluxEngine::cut_zone_exchange(const Field& src, int b, int e, Field& dst, bool by_cell) {
    const std::vector<int>& zone = cut_wall3_ ? cut_wall3_->zone() : cut_wall_->zone();
    const auto idx = [&](size_t t) { return by_cell ? static_cast<size_t>(zone[t]) : t; };
    std::vector<std::vector<double>> send(static_cast<size_t>(cut_ranks)), recv(static_cast<size_t>(cut_ranks));
    const auto state_of = [&](size_t t) -> const State& {
        const int l = cut_leaf_[static_cast<size_t>(zone[t])];
        if (l < b || l >= e) throw std::logic_error("cut-cell wall: a zone cell this rank holds is outside the gathered range");
        return src[static_cast<size_t>(l - b)];
    };
    for (int r = 0; r < cut_ranks; ++r) {
        for (const int t : zplan_send_[static_cast<size_t>(r)]) {
            const State& u = state_of(static_cast<size_t>(t));
            send[static_cast<size_t>(r)].push_back(static_cast<double>(t));
            send[static_cast<size_t>(r)].insert(send[static_cast<size_t>(r)].end(), u.begin(), u.end());
        }
        recv[static_cast<size_t>(r)].resize(zplan_recv_[static_cast<size_t>(r)] * 6);
    }
    cut_exchange(send, recv);
    std::vector<char> filled(zone.size(), 0);
    for (size_t t = 0; t < zone.size(); ++t)
        if (cut_owns(zone[t])) {
            dst[idx(t)] = state_of(t);
            filled[t] = 1;
        }
    for (const std::vector<double>& in : recv)
        for (size_t k = 0; k + 6 <= in.size(); k += 6) {
            const size_t t = static_cast<size_t>(in[k]);
            for (int q = 0; q < kNVar; ++q) dst[idx(t)][static_cast<size_t>(q)] = in[k + 1 + static_cast<size_t>(q)];
            filled[t] = 1;
        }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (size_t t = 0; t < zone.size(); ++t) {
        if (zplan_need_[t] && !filled[t]) throw std::logic_error("cut-cell wall: the states of its zone are not all at hand");
        if (!zplan_need_[t] && !filled[t] && zplan_poison_) dst[idx(t)].fill(nan);   // FENICE_CHECK_HALO: a read of a state not fetched shows
    }
}

void CellFluxEngine::cut_gather_zone(const Field& src, int b, int e, Field* into) {
    ProfileScope profile(Section::CutGather);
    CutWall2& w = *cut_wall_;
    if (into && into->size() != w.states().size()) into->assign(w.states().size(), State{});
    Field& Ug = into ? *into : w.states();
    if (cut_zone_plan()) {   // a rank's share: the states it reads, from their owners
        cut_zone_exchange(src, b, e, Ug, true);
        return;
    }
    if (!cut_allgather) {
        const std::vector<int>& zone = w.zone();
        const int nz = static_cast<int>(zone.size());
        int missing = 0;
#pragma omp parallel for schedule(static) reduction(+ : missing) if (nz >= kOmpMinCellWork)
        for (int t = 0; t < nz; ++t) {
            const int c = zone[static_cast<size_t>(t)], l = cut_leaf_[static_cast<size_t>(c)];
            if (!cut_owns(c) || l < b || l >= e) ++missing;
            else Ug[static_cast<size_t>(c)] = src[static_cast<size_t>(l - b)];
        }
        if (missing > 0) throw std::logic_error("cut-cell wall: the states of its zone are not all at hand");
        return;
    }
    std::vector<double> mine, all;
    std::vector<char> filled(Ug.size(), 0);   // (before a partition every rank sends the whole zone: the same states several times)
    for (const int c : w.zone()) {
        const int l = cut_leaf_[static_cast<size_t>(c)];
        if (!cut_owns(c) || l < b || l >= e) continue;
        const State& u = src[static_cast<size_t>(l - b)];
        mine.push_back(static_cast<double>(c));
        mine.insert(mine.end(), u.begin(), u.end());
    }
    cut_allgather(mine, all);
    for (size_t k = 0; k + 6 <= all.size(); k += 6) {
        const size_t c = static_cast<size_t>(all[k]);
        for (int q = 0; q < kNVar; ++q) Ug[c][static_cast<size_t>(q)] = all[k + 1 + static_cast<size_t>(q)];
        filled[c] = 1;
    }
    for (const int c : w.zone())
        if (!filled[static_cast<size_t>(c)]) throw std::logic_error("cut-cell wall: the states of its zone are not all at hand");
}

void CellFluxEngine::cut_gather_inputs() {
    ProfileScope profile(Section::CutResidual);
    if (cut_wall3_)
        cut3_gather_zone(*us_, 0, nleaf_);
    else
        cut_gather_zone(*us_, 0, nleaf_);
    cut_inputs_ = true;
}

void CellFluxEngine::cut_solve_faces(const CellMesh& m, double& s) {
    constexpr int kChunk = 64;   // (the faces go to the solver in chunks, four at a time with vector kernels: the bits of one call per face)
    const int n = static_cast<int>(cut_bface_.size()), nchunk = (n + kChunk - 1) / kChunk;
#pragma omp parallel if (n >= kOmpMinHeavyWork)
    {
        double local = 0.0;
        State UL[kChunk], UR[kChunk], F[kChunk];
        int axis[kChunk];
        double sm[kChunk];
#pragma omp for schedule(static)
        for (int b = 0; b < nchunk; ++b) {
            const int* f = cut_bface_.data() + b * kChunk;
            const int nf = std::min(kChunk, n - b * kChunk);
            for (int t = 0; t < nf; ++t) {
                UL[t] = PL_[static_cast<size_t>(f[t])];
                UR[t] = PR_[static_cast<size_t>(f[t])];
                axis[t] = m.faces[static_cast<size_t>(f[t])].axis;
            }
            riemann_.face_flux_batch(UL, UR, axis, nf, F, sm);
            for (int t = 0; t < nf; ++t) {
                F_[static_cast<size_t>(f[t])] = F[t];
                local = std::max(local, sm[t]);
            }
        }
#pragma omp critical(fv_cutwall_max)
        if (local > s) s = local;
    }
}

const std::vector<int>& CellFluxEngine::cut_plain_faces() {
    const long long epoch = cut_wall3_ ? cut_wall3_->share_epoch() : cut_wall_->share_epoch();   // (a new one with every wall, share and list of faces)
    if (cut_plain_epoch_ == epoch) return cut_plain_;
    cut_plain_epoch_ = epoch;
    std::vector<int> both;
    const Mesh& wm = cut_wall3_ ? cut_wall3_->mesh() : cut_wall_->mesh();
    const int stride[3] = {1, wm.nx, wm.nx * wm.ny};
    const auto look = [&](const auto& wall, int dim, const auto& wet) {
        for (const int c : wall.band_cells()) {
            const int at[3] = {c % wm.nx, (c / wm.nx) % wm.ny, c / stride[2]}, n[3] = {wm.nx, wm.ny, wm.nz};
            for (int a = 0; a < dim; ++a) {   // (each face from its lower cell)
                if (at[a] + 1 >= n[a] || !wall.fitted(c) || !wall.fitted(c + stride[a])) continue;
                const int wf = a == 0 ? wm.xface(at[0] + 1, at[1], at[2]) : a == 1 ? wm.yface(at[0], at[1] + 1, at[2]) : wm.zface(at[0], at[1], at[2] + 1);
                if (wet(c, a, wf) > 0.0 && cut_wface_[static_cast<size_t>(wf)] >= 0) both.push_back(cut_wface_[static_cast<size_t>(wf)]);
            }
        }
    };
    if (cut_wall3_) look(*cut_wall3_, 3, [&](int c, int a, int) { return cut_wall3_->geometry().face_beta(wm, c, 2 * a + 1); });
    else look(*cut_wall_, 2, [&](int, int, int wf) { return cut_geo_->beta[static_cast<size_t>(wf)]; });
    std::sort(both.begin(), both.end());
    cut_plain_.clear();
    for (const int f : cut_bface_)
        if (!std::binary_search(both.begin(), both.end(), f)) cut_plain_.push_back(f);
    return cut_plain_;
}

void CellFluxEngine::cut_pass(const CellMesh& m, const double* u_target, double& s) {
    ProfileScope profile(Section::CutResidual);
    if (cut_wall3_) {
        cut3_pass(m, u_target, s);
        return;
    }
    CutWall2& w = *cut_wall_;
    const Mesh& wm = w.mesh();
    const bool gathered = cut_inputs_;   // (compute_level_fluxes gathered the zone before the ordinary fluxes)
    cut_inputs_ = false;
    if (!gathered) cut_gather_zone(*us_, 0, nleaf_);
    cut_keep_start();
    const auto held = [&](int c) { return cut_owns(c); };
    const auto face_of = [&](int wf) { return cut_wface_[static_cast<size_t>(wf)]; };   // (mapped for every cell held: cut_check_faces)
    if (muscl_) {
        // the faces of the band cells this rank computes: the reconstruction's states (collected, not solved), each band cell's side
        // replaced by its fit's value at the face's wetted midpoint, then the Riemann problems
        collect_ = true;
        collect_level_ = m.max_level;
        fluxes(m, cut_plain_faces(), u_target);
        collect_ = false;
        const long long f0 = w.num_first_order();
        w.reconstruct(
            [&](int wf, bool right, const State& st) {
                const int f = face_of(wf);
                if (f >= 0) (right ? PR_ : PL_)[static_cast<size_t>(f)] = st;
            },
            fallback_on ? &cut_fo_ : nullptr, gathered && phys_.sst != nullptr);   // (the model's gradients: the fits of this pass are made)
        cut_first_order_ += w.num_first_order() - f0;
        cut_solve_faces(m, s);
    }
    // the band cells' convective residuals: the cut cells from their wetted faces and the wall, the others the plain flux balance (as gather)
    w.fluxes(muscl_ != nullptr, held, [&](int wf) { return &F_[static_cast<size_t>(face_of(wf))]; },
             [&](int c, const State& r) { cut_R_[static_cast<size_t>(c)] = r; }, s);
    // (each band cell its own residual: the cells in parallel)
    const std::vector<int> bcells = w.band_cells();
    const int nbc = static_cast<int>(bcells.size());
#pragma omp parallel for schedule(static) if (nbc >= kOmpMinHeavyWork)
    for (int t = 0; t < nbc; ++t) {
        const int c = bcells[static_cast<size_t>(t)];
        if (w.is_cut(c) || !held(c)) continue;
        const int leaf = cut_leaf_[static_cast<size_t>(c)], i = c % wm.nx, j = c / wm.nx;
        const int wf[4] = {wm.xface(i, j), wm.xface(i + 1, j), wm.yface(i, j), wm.yface(i, j + 1)};
        State G[4];
        for (int k = 0; k < 4; ++k) {
            const int f = face_of(wf[k]);
            const double len = m.faces[static_cast<size_t>(f)].length;
            for (int q = 0; q < kNVar; ++q) G[k][q] = F_[static_cast<size_t>(f)][q] * len;
        }
        const double inv_area = 1.0 / m.area(leaf);
        State& r = cut_R_[static_cast<size_t>(c)];
        for (int q = 0; q < kNVar; ++q) r[q] = ((0.0 - (G[1][q] - G[0][q])) - (G[3][q] - G[2][q])) * inv_area;
    }
    if (phys_.ns) {
        // the band's viscous part: the faces between two band cells from their fits, the faces shared with an ordinary leaf with the
        // engine's own viscous flux (the one that leaf receives), the wall shear (the residuals of the band cells this rank does not own
        // are not written: a face it does not hold counts zero there)
        w.keep_residuals(held, [&](int c) -> const State& { return cut_R_[static_cast<size_t>(c)]; });
        if (!muscl_) w.fit();   // (with a reconstruction w.reconstruct made it)
        const auto ordinary = [&](int a, int b, bool xface) -> State {
            (void)b;
            const int i = a % wm.nx, j = a / wm.nx;
            const int f = face_of(xface ? wm.xface(i + 1, j) : wm.yface(i, j + 1));
            return f < 0 ? State{} : Fv_[static_cast<size_t>(f)];
        };
        if (phys_.sst)
            w.set_shear([&](int kc) {
                            const int sample = w.samples()[static_cast<size_t>(kc)].first;
                            if (sample < 0) return CutWall2::Shear{};   // (a cut cell whose wall has no length)
                            const SstCut law = sst_cut_law(kc, w.states()[static_cast<size_t>(sample)]);
                            return CutWall2::Shear{law.tau, law.u, law.v};
                        },
                        [&](int c) { return sst_eddy_[static_cast<size_t>(cut_leaf_[static_cast<size_t>(c)])][0]; }, eos_.transport_law().thermal_conductivity(1.0, SstModel::kPrandtl));
        s = std::max(s, w.viscous(*phys_.ns, ordinary, held, [&](int c, const State& r) { cut_R_[static_cast<size_t>(c)] = r; }));
        if (phys_.sst) w.set_shear(nullptr, nullptr, 0.0);   // (they refer to this pass)
    }
    if (phys_.sst) sst_cut_fluxes(m);
    cut_loads_ = w.loads();
    if (cut_rec_)   // a moving wall, a stage of a finest substep: its power and transpiration (cut_move gives them back)
        cut_record({cut_loads_[0], cut_loads_[1], cut_loads_[2], 0.0, 0.0, 0.0}, w.wall_power(), w.wall_convected());
}

void CellFluxEngine::cut_record(const std::array<double, 6>& sub_loads, double power, const std::vector<State>& convected) {
    if (fallback_on && !cut_powers_.empty()) {   // positivity_fallback: a repeated stage replaces its records
        cut_powers_.pop_back();
        cut_convs_.pop_back();
    }
    if (cut_powers_.empty()) cut_sub_loads_ = sub_loads;   // (the first stage)
    cut_powers_.push_back(power);
    cut_convs_.push_back(convected);
}


void CellFluxEngine::cut_fallback_flags() {
    cut_fo_leaf_.assign(static_cast<size_t>(nleaf_), State{});
    for (int c = 0; c < nleaf_; ++c) cut_fo_leaf_[static_cast<size_t>(c)][0] = fallback_flags[static_cast<size_t>(c)] ? 1.0 : 0.0;
    if (cut_wall3_) cut3_gather_zone(cut_fo_leaf_, 0, nleaf_, &cut_fo_zone_);
    else cut_gather_zone(cut_fo_leaf_, 0, nleaf_, &cut_fo_zone_);
    cut_fo_.assign(cut_fo_zone_.size(), 0);
    for (size_t t = 0; t < cut_fo_zone_.size(); ++t) cut_fo_[t] = cut_fo_zone_[t][0] != 0.0 ? 1 : 0;
    if (cut_zone_plan()) {   // a rank's share: a flag it did not fetch (stale, or NaN with FENICE_CHECK_HALO) is no flag
        const std::vector<int>& zone = cut_wall3_ ? cut_wall3_->zone() : cut_wall_->zone();
        for (size_t t = 0; t < zone.size(); ++t)
            if (!zplan_need_[t]) cut_fo_[cut_wall3_ ? t : static_cast<size_t>(zone[t])] = 0;
    }
    const auto at = [this](int c) -> char& { return cut_fo_[static_cast<size_t>(cut_wall3_ ? cut_wall3_->slot(c) : c)]; };
    for (const std::vector<int>& grp : cut_wall3_ ? cut_wall3_->link_groups() : cut_wall_->link_groups()) {
        if (std::none_of(grp.begin(), grp.end(), [&](int c) { return at(c) != 0; })) continue;
        for (const int c : grp) {   // a sliver and its master are one control volume: all of it first order
            at(c) = 1;
            const int leaf = cut_leaf_[static_cast<size_t>(c)];
            if (leaf >= 0 && leaf < nleaf_) fallback_flags[static_cast<size_t>(leaf)] = 1;
        }
    }
}

void CellFluxEngine::cut_links(Field& R, int cb, int ce) const {
    if (cut_wall3_) cut_links_of(*cut_wall3_, R, cb, ce);
    else cut_links_of(*cut_wall_, R, cb, ce);
}

template <class Wall>
void CellFluxEngine::cut_links_of(const Wall& wall, Field& R, int cb, int ce) const {
    const auto leaf_of = [&](int c) { return cut_leaf_[static_cast<size_t>(c)]; };
    const auto mine = [&](int c) { return cut_owns(c) && leaf_of(c) >= cb && leaf_of(c) < ce; };
    // several ranks: every member's residual, by window cell (zero where none came; kept between the calls and only the written entries
    // cleared after each, so a call costs what it receives, not the window)
    Field& got = cut_links_got_;
    std::vector<int> wrote;
    struct Clear {
        Field& g;
        const std::vector<int>& w;
        ~Clear() {
            for (const int c : w) g[static_cast<size_t>(c)] = State{};
        }
    } clear{got, wrote};
    if (cut_allgather) {
        std::vector<double> send, all;
        for (const std::vector<int>& grp : wall.link_groups())
            for (const int c : grp)
                if (mine(c)) {
                    send.push_back(static_cast<double>(c));
                    const State& r = R[static_cast<size_t>(leaf_of(c) - cb)];
                    send.insert(send.end(), r.begin(), r.end());
                }
        cut_allgather(send, all);
        if (got.size() != static_cast<size_t>(wall.mesh().num_cells())) got.assign(static_cast<size_t>(wall.mesh().num_cells()), State{});
        wrote.reserve(all.size() / 6);
        for (size_t k = 0; k + 6 <= all.size(); k += 6) {
            const int c = static_cast<int>(all[k]);
            wrote.push_back(c);
            for (int q = 0; q < kNVar; ++q) got[static_cast<size_t>(c)][static_cast<size_t>(q)] = all[k + 1 + static_cast<size_t>(q)];
        }
    }
    wall.link_residuals(mine,
                              [&](int c) -> const State& {
                                  if (cut_allgather) return got[static_cast<size_t>(c)];
                                  const int l = leaf_of(c);
                                  if (l < cb || l >= ce) throw std::logic_error("cut-cell wall: a linked cell's residual is not at hand");
                                  return R[static_cast<size_t>(l - cb)];
                              },
                              [&](int c, const State& r) { R[static_cast<size_t>(leaf_of(c) - cb)] = r; });
}

void CellFluxEngine::cut_implicit() {
    if (!phys_.ns) return;
    if (cut_wall3_) cut_wall3_->implicit_setup(*phys_.ns);
    else if (cut_wall_) cut_wall_->implicit_setup(*phys_.ns);
}

void CellFluxEngine::cut_scale_residual(const CellMesh& m, Field& Rl, double dt, int b) const {
    if (!cut_ready_ || !phys_.ns) return;
    const int e = b + static_cast<int>(Rl.size());
    const std::vector<CutWall2::ImplicitCell>& cells = cut_wall3_ ? cut_wall3_->implicit_cells() : cut_wall_->implicit_cells();
    const Field& Us = forced_in_place ? *us_ : m.U;   // the stage state the residual was made of
    for (const CutWall2::ImplicitCell& ic : cells) {
        const int l = cut_leaf_[static_cast<size_t>(ic.cell)];
        if (l < b || l >= e || !cut_owns(ic.cell)) continue;
        const double inv_rho = 1.0 / Us[static_cast<size_t>(l)][0];
        State& r = Rl[static_cast<size_t>(l - b)];
        for (int a = 0; a < 3; ++a) r[static_cast<size_t>(kMom[a])] /= (1.0 - dt * ic.d[a] * inv_rho);
    }
}

void CellFluxEngine::cut_keep_start() {
    cut_start_T_kept_ = false;
    cut_start_kept_ = true;
    if (cut_wall3_) {
        cut_start_ = cut_wall3_->states();
        return;
    }
    const Field& Ug = cut_wall_->states();
    const std::vector<int>& zone = cut_wall_->zone();
    const int nz = static_cast<int>(zone.size());
    cut_start_.resize(Ug.size());
#pragma omp parallel for schedule(static) if (nz >= kOmpMinCellWork)
    for (int t = 0; t < nz; ++t) cut_start_[static_cast<size_t>(zone[static_cast<size_t>(t)])] = Ug[static_cast<size_t>(zone[static_cast<size_t>(t)])];
}

void CellFluxEngine::cut_keep_turbulence(const Field& T) {
    if (!cut_ready_) return;
    if (cut_wall3_) cut3_gather_zone(T, 0, nleaf_, &cut_start_T_);
    else cut_gather_zone(T, 0, nleaf_, &cut_start_T_);
    cut_start_T_kept_ = true;
}

void CellFluxEngine::cut_post_stage(const CellMesh& m, Field& Ul, int b, Field* scalars) {
    ProfileScope profile(Section::CutStage);
    (void)m;
    if (!cut_ready_) return;
    if (cut_wall3_) {
        cut3_post_stage(Ul, b, scalars);
        return;
    }
    CutWall2& w = *cut_wall_;
    const bool change = cut_start_kept_ && (!scalars || cut_start_T_kept_);
    cut_start_kept_ = cut_start_T_kept_ = false;
    const int e = b + static_cast<int>(Ul.size());
    cut_gather_zone(Ul, b, e);
    if (scalars) cut_gather_zone(*scalars, 0, nleaf_, &sst_zone_);
    // (a rank's share: only the redistribution of the cells it writes back)
    w.post_stage(cut_allgather ? CutWall2::Held([&](int c) {
        const int l = cut_leaf_[static_cast<size_t>(c)];
        return cut_owns(c) && l >= b && l < e;
    }) : CutWall2::Held(), scalars ? &sst_zone_ : nullptr, change ? &cut_start_ : nullptr, change && scalars ? &cut_start_T_ : nullptr);
    const Field& Ug = w.states();
    const auto put = [&](int c) {
        const int l = cut_leaf_[static_cast<size_t>(c)];
        if (!cut_owns(c) || l < b || l >= e) return;
        Ul[static_cast<size_t>(l - b)] = Ug[static_cast<size_t>(c)];
        if (scalars) (*scalars)[static_cast<size_t>(l)] = sst_zone_[static_cast<size_t>(c)];
    };
    for (const int c : w.touched()) put(c);
    for (const std::vector<int>& grp : w.link_groups())
        for (size_t t = 1; t < grp.size(); ++t) put(grp[t]);
}

void CellFluxEngine::cut_link_states(const CellMesh& m, Field& U) {
    (void)m;
    if (!cut_ready_) return;
    if (cut_wall3_) {
        cut3_link_states(U);
        return;
    }
    CutWall2& w = *cut_wall_;
    cut_gather_zone(U, 0, nleaf_);
    Field& Ug = w.states();
    w.link_states(Ug);
    for (const std::vector<int>& grp : w.link_groups())
        for (const int c : grp)
            if (cut_owns(c)) U[static_cast<size_t>(cut_leaf_[static_cast<size_t>(c)])] = Ug[static_cast<size_t>(c)];
}

double CellFluxEngine::fluid_fraction(const CellMesh& m, int leaf) const {
    if (!solid_.empty() && solid_[static_cast<size_t>(leaf)]) return 0.0;
    if (m.level[static_cast<size_t>(leaf)] != m.max_level) return 1.0;
    if (cut_wall3_) return cut3_fluid_fraction(m, leaf);
    if (!cut_wall_) return 1.0;
    const CutGeometry& g = *cut_geo_;
    const Mesh& w = cut_wall_->mesh();
    const int i = m.ci[static_cast<size_t>(leaf)] - g.i0, j = m.cj[static_cast<size_t>(leaf)] - g.j0;
    if (i < 0 || i >= w.nx || j < 0 || j >= w.ny) return 1.0;
    return g.alpha[static_cast<size_t>(w.cell(i, j))];
}

}   // namespace fv
