#include "fv/Switches.hpp"
#include "fv/CellFlux.hpp"
#include "fv/ViscousBound.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

#include "SchemesSimd.hpp"
#include "fv/MemoryBytes.hpp"
#include "fv/ParallelScan.hpp"

namespace fv {

namespace {

// A virtual cell whose block is not all there (a partial mesh): not a code of a leaf or a node, and not kOutside (-2 is the node 1)
constexpr int kIncomplete = std::numeric_limits<int>::min();

// Code of the block (l, i, j, k): a leaf, or a node whose children are the 2^D sub-blocks in key order (appended to vnode);
// kIncomplete if a part of the block is not in the mesh (a partial mesh)
int block_code(const CellMesh& m, std::vector<std::array<int, 8>>& vnode, int l, int i, int j, int k) {
    if (l > m.max_level) return kIncomplete;
    const int leaf = m.find(l, i, j, k);
    if (leaf >= 0) return leaf;
    std::array<int, 8> ch;
    ch.fill(kIncomplete);
    bool whole = true;
    for (int q = 0; q < m.children(); ++q) {
        int o[3];
        child_offset(q, o);
        ch[static_cast<size_t>(q)] = block_code(m, vnode, l + 1, 2 * i + o[0], 2 * j + o[1], 2 * k + o[2]);
        whole = whole && ch[static_cast<size_t>(q)] != kIncomplete;
    }
    if (!whole) return kIncomplete;
    vnode.push_back(ch);
    return -static_cast<int>(vnode.size());   // node k <-> code -1 - k
}

}   // namespace

State CellFluxEngine::eval(const Field& U, int code) const {
    if (code >= 0) return U[code];
    const std::array<int, 8>& ch = vnode_[static_cast<size_t>(-1 - code)];
    const State a = eval(U, ch[0]), b = eval(U, ch[1]), c = eval(U, ch[2]), d = eval(U, ch[3]);
    State r;
    if (nch_ == 4) {
        for (int k = 0; k < kNVar; ++k) r[k] = ((a[k] + b[k]) + (c[k] + d[k])) * 0.25;
        return r;
    }
    // 3-D: each z-plane as in 2-D, then the two planes (the order of CellMesh's merge)
    const State e = eval(U, ch[4]), f = eval(U, ch[5]), g = eval(U, ch[6]), h = eval(U, ch[7]);
    for (int k = 0; k < kNVar; ++k) r[k] = (((a[k] + b[k]) + (c[k] + d[k])) + ((e[k] + f[k]) + (g[k] + h[k]))) * 0.125;
    return r;
}

State CellFluxEngine::cell_state(int code) const { return code < nleaf_ ? (*us_)[code] : Vc_[code - nleaf_]; }

void CellFluxEngine::release_work() {
    for (FaceField* a : {&W_, &F_, &Fv_, &cut_R_, &cut_sweep_}) renew_work(*a);
    for (CellArray* a : {&su_, &sv_, &sT_, &dudx_, &dudy_, &dvdx_, &dvdy_, &sw_, &dudz_, &dvdz_, &dwdx_, &dwdy_, &dwdz_}) renew_work(*a);
    for (Field* a : {&forced_, &Vc_, &Wint_, &PL_, &PR_}) Field().swap(*a);   // (sized where a pass begins)
    us_ = nullptr;
    if (cut_wall3_) cut_wall3_->release_work();
}

void CellFluxEngine::size_work_arrays(const CellMesh& m) {
    // Work arrays, sized only: every entry is written before it is read in a step (fluxes and cell quantities by the pass of
    // their level, registers by clear_registers before the subcycles), as for F_; zero-filling them took ~2 % of the loop.
    // Registers only for the coarse-fine faces (slot per face, consecutive in face order, so each level's are one run); the
    // viscous face fluxes only with viscous terms.
    reg_slot_.assign(m.faces.size(), -1);
    reg_level_begin_.assign(static_cast<size_t>(m.max_level) + 2, 0);
    int nreg = 0;
    for (int l = 0; l <= m.max_level; ++l) {
        reg_level_begin_[static_cast<size_t>(l)] = nreg;
        for (int f = m.face_level_begin[l]; f < m.face_level_begin[l + 1]; ++f)
            if (m.faces[static_cast<size_t>(f)].kind == CellFaceKind::CoarseFine) reg_slot_[static_cast<size_t>(f)] = nreg++;
    }
    reg_level_begin_[static_cast<size_t>(m.max_level) + 1] = nreg;
    reg_.resize(static_cast<size_t>(nreg));
    regv_.resize(static_cast<size_t>(nreg));
    if (phys_.sst) sst_reg_.resize(static_cast<size_t>(nreg));
    if (phys_.ns) resize_work(Fv_, m.faces.size());
    else FaceField().swap(Fv_);
    for (CellArray* a : {&su_, &sv_, &sT_, &dudx_, &dudy_, &dvdx_, &dvdy_}) resize_work(*a, static_cast<size_t>(nleaf_));
    for (CellArray* a : {&sw_, &dudz_, &dvdz_, &dwdx_, &dwdy_, &dwdz_}) {
        if (dim_ == 3 && phys_.ns)
            resize_work(*a, static_cast<size_t>(nleaf_));
        else
            CellArray().swap(*a);
    }
}

void CellFluxEngine::build(const CellMesh& m, const CellMesh* whole) {
    const auto per = [&](Face lo, Face hi) {
        const bool a = bc_.type(lo) == BCType::Periodic, b = bc_.type(hi) == BCType::Periodic;
        if (a != b) throw std::invalid_argument("CellFluxEngine: both sides of a periodic axis must be periodic");
        return a;
    };
    if (per(Face::Left, Face::Right) != m.periodic_x || per(Face::Bottom, Face::Top) != m.periodic_y ||
        (m.dim == 3 && per(Face::Front, Face::Back) != m.periodic_z))
        throw std::invalid_argument("CellFluxEngine: the periodic axes of the mesh and the boundary types differ");
    if (built_mesh_ != &m || dim_ != m.dim) built_mesh_ = nullptr;   // no incremental build across a change of dimension
    dim_ = m.dim;
    ns_ = m.sides();
    nch_ = m.children();

    const bool ip = muscl_ && interpolate_jumps;
    // incremental: right after an adapt of the mesh of the last build (CellMesh::prev_leaf), same interpolation setting
    const bool inc = !m.prev_leaf.empty() && built_mesh_ == &m && built_version_ == m.version - 1 && built_ip_ == ip &&
                     static_cast<int>(m.prev_leaf.size()) == m.num_leaves();
    incremental_ = inc;
    const int old_n = nleaf_;
    std::vector<int> old_raw, old_nbr;
    std::vector<std::array<int, 4>> old_st;
    std::vector<std::array<int, 5>> old_ikey;
    std::vector<std::array<int, 4>> old_vkey;
    std::vector<char> old_special;
    if (inc) {   // the tables of the build before last become the buffers of the new ones
        old_raw.swap(nbr_raw_);
        old_nbr.swap(nbr_);
        old_st.swap(stencil_);
        nbr_raw_.swap(nbr_raw_spare_);
        nbr_.swap(nbr_spare_);
        stencil_.swap(stencil_spare_);
        old_vkey.swap(vkey_);
        old_ikey.swap(ikey_);
        old_special.swap(special_);
    }
    nleaf_ = m.num_leaves();
    sst_kept_.clear();
    if (inc && !m.partial && sst_wall_of_ && sst_wall_of_ == cut_body_ && !cut_moving() && sst_version_ == m.version - 1 && !sst_moved_ && !sst_coarse_ && static_cast<int>(sst_d_.size()) == old_n) {
        sst_kept_.resize(static_cast<size_t>(nleaf_));
#pragma omp parallel for schedule(static) if (nleaf_ >= kOmpMinWork)
        for (int c = 0; c < nleaf_; ++c) sst_kept_[static_cast<size_t>(c)] = m.prev_leaf[static_cast<size_t>(c)] >= 0 ? sst_d_[static_cast<size_t>(m.prev_leaf[static_cast<size_t>(c)])] : -1.0;
    }
    sst_d_.clear();   // (made again at the first use)
    // A rank's share built over the one before (CellMesh::build_from with reuse): the old tables are those of a partial mesh, where
    // kOutside stands for what that share did not hold. Such a leaf or face is computed, not copied.
    std::vector<char> stale;
    if (inc && m.partial) {
        stale.assign(static_cast<size_t>(nleaf_), 0);
        for (int c = 0; c < nleaf_; ++c) {
            const int o = m.prev_leaf[static_cast<size_t>(c)];
            if (o < 0) continue;
            for (int s = 0; s < ns_; ++s)
                if (old_raw[static_cast<size_t>(ns_) * o + s] == kOutside || old_nbr[static_cast<size_t>(ns_) * o + s] == kOutside)
                    stale[static_cast<size_t>(c)] = 1;
        }
    }
    const auto clean = [&](int c) {
        return inc && c >= 0 && !m.topo_dirty[static_cast<size_t>(c)] && (stale.empty() || !stale[static_cast<size_t>(c)]);
    };
    // 1) Virtual cells. Only a leaf with a finer side (the mean of the block across it) or, with interpolated jumps, a coarser
    // side (the interpolated cell next to it) needs one; they are numbered by key (block, resp. fine leaf and side), so the
    // numbering depends on the mesh only, and every table below is filled in parallel by lookups (or copied).
    special_.assign(static_cast<size_t>(nleaf_), 0);
#pragma omp parallel for schedule(static) if (nleaf_ >= kOmpMinWork)
    for (int c = 0; c < nleaf_; ++c) {
        if (clean(c)) {
            special_[c] = old_special[static_cast<size_t>(m.prev_leaf[c])];
            continue;
        }
        for (int s = 0; s < ns_; ++s) {
            const CellNeighbour::Kind k = m.neighbour(c, static_cast<Face>(s)).kind;
            if (k == CellNeighbour::Kind::Finer || k == CellNeighbour::Kind::Coarser) special_[c] = 1;
        }
    }
    vkey_.clear();
    ikey_.clear();
    std::vector<int> special_leaves;
    collect_indices(0, nleaf_, [&](int c) { return special_[c] != 0; }, special_leaves);
    for (const int c : special_leaves) {
        for (int s = 0; s < ns_; ++s) {
            const CellNeighbour nb = m.neighbour(c, static_cast<Face>(s));
            if (nb.kind == CellNeighbour::Kind::Finer)
                vkey_.push_back({m.level[nb.a] - 1, m.ci[nb.a] >> 1, m.cj[nb.a] >> 1, m.ck[nb.a] >> 1});
            else if (nb.kind == CellNeighbour::Kind::Coarser && ip)
                ikey_.push_back({m.level[c], m.ci[c], m.cj[c], m.ck[c], s});
        }
    }
    parallel_sort(vkey_);
    vkey_.erase(std::unique(vkey_.begin(), vkey_.end()), vkey_.end());
    parallel_sort(ikey_);
    make_virtual_cells(m);
    // 2) injecting neighbour codes of every leaf (slopes of the coarse leaves), stencils, neighbour codes with the interpolated
    // virtual cells where enabled (gradients, non-reflecting tangential differences). A clean leaf, and a face between two clean
    // leaves made by one of them, keep their old codes, renumbered: leaves by the adapt, virtual cells by key.
    // (every entry is written below: leaf_codes and face_stencil write -1 on the boundary)
    nbr_raw_.resize(static_cast<size_t>(ns_) * nleaf_);
    nbr_.resize(static_cast<size_t>(ns_) * nleaf_);
    stencil_.resize(m.faces.size());
    if (inc) {
        std::vector<int> leaf_map(static_cast<size_t>(old_n), -1);
#pragma omp parallel for schedule(static) if (nleaf_ >= kOmpMinWork)
        for (int c = 0; c < nleaf_; ++c)   // prev_leaf is one-to-one: distinct entries
            if (m.prev_leaf[c] >= 0) leaf_map[static_cast<size_t>(m.prev_leaf[c])] = c;
        const int nmean = static_cast<int>(vkey_.size());
        std::vector<int> virt_map(old_vkey.size() + old_ikey.size(), -1);   // old virtual cell -> new code (-1: gone)
        // Both generations are sorted. Walk the new keys once, leaving removed cells unmapped.
        const auto match = [&](const auto& old, const auto& keys, size_t offset, int first) {
            size_t j = 0;
            for (size_t v = 0; v < old.size(); ++v) {
                while (j < keys.size() && keys[j] < old[v]) ++j;
                if (j == keys.size()) break;
                if (keys[j] == old[v]) virt_map[offset + v] = first + static_cast<int>(j);
            }
        };
        match(old_vkey, vkey_, 0, nleaf_);
        match(old_ikey, ikey_, old_vkey.size(), nleaf_ + nmean);
        if (!sst_kept_.empty())
            for (SstBody& b : sst_body_) b.leaf = leaf_map[static_cast<size_t>(b.leaf)];
        bool lost = false;
        const auto remap = [&](int code) {
            if (code < 0) return code;
            const int r = code < old_n ? leaf_map[static_cast<size_t>(code)] : virt_map[static_cast<size_t>(code - old_n)];
            if (r < 0) lost = true;
            return r;
        };
#pragma omp parallel for schedule(static) if (nleaf_ >= kOmpMinWork)
        for (int c = 0; c < nleaf_; ++c) {
            if (!clean(c)) {
                leaf_codes(m, c);
                continue;
            }
            const size_t o = static_cast<size_t>(ns_) * m.prev_leaf[c], n = static_cast<size_t>(ns_) * c;
            for (int s = 0; s < ns_; ++s) {
                nbr_raw_[n + s] = remap(old_raw[o + s]);
                nbr_[n + s] = remap(old_nbr[o + s]);
            }
        }
#pragma omp parallel for schedule(static) if (m.faces.size() >= static_cast<size_t>(kOmpMinWork))
        for (int f = 0; f < static_cast<int>(m.faces.size()); ++f) {
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            const int pf = m.prev_face[static_cast<size_t>(f)];
            bool copy = face.kind != CellFaceKind::Boundary && pf >= 0 && clean(face.left) && clean(face.right);
            for (int k = 0; copy && k < 4; ++k) copy = old_st[static_cast<size_t>(pf)][k] != kOutside;
            if (!copy) {
                face_stencil(m, f);
                continue;
            }
            for (int k = 0; k < 4; ++k) stencil_[static_cast<size_t>(f)][k] = remap(old_st[static_cast<size_t>(pf)][k]);
        }
        if (lost) throw std::logic_error("CellFluxEngine: a clean leaf refers to a cell that is gone (incremental build)");
        nbr_raw_spare_.swap(old_raw);
        nbr_spare_.swap(old_nbr);
        stencil_spare_.swap(old_st);
    } else {
#pragma omp parallel for schedule(static) if (nleaf_ >= kOmpMinWork)
        for (int c = 0; c < nleaf_; ++c) leaf_codes(m, c);
#pragma omp parallel for schedule(static) if (m.faces.size() >= static_cast<size_t>(kOmpMinWork))
        for (int f = 0; f < static_cast<int>(m.faces.size()); ++f) face_stencil(m, f);
    }

    size_work_arrays(m);

    if (has_body()) {   // the solid leaves (with WENO5-Z the mesh has asked for them already, for its regular blocks)
        if (ahead_mesh_ == &m && ahead_version_ == m.version && static_cast<int>(ahead_solid_.size()) == nleaf_) {
            solid_.swap(ahead_solid_);
        } else {
            std::vector<char> solid;
            classify(m, inc ? &solid_ : nullptr, solid);
            solid_.swap(solid);
        }
        if (cut_moving()) ghost_ib_.reset();   // the ghost table made again for the leaves of this build
        if (!forced_in_place) forced_.resize(static_cast<size_t>(nleaf_));
    } else {
        solid_.clear();
    }
    ahead_mesh_ = nullptr;
    std::vector<char>().swap(ahead_solid_);
    far_cells(m);   // WENO5-Z: after the stencils, the neighbour codes and the solid mask, before the lists (need_ reads it)
    transverse_faces(m);
    if (whole) {   // a partial mesh: the lists come with the partition
        for (auto* v : {&lface_, &lheld_, &need_, &vcells_}) v->clear();
    } else {
        rebuild_lists(m, nullptr);
    }
    map_ghost_cells(m, whole);
    map_cut_cells(m, whole, ghost_whole_ready_);

    // steady sources at the leaf centres (a leaf kept by the adapt keeps its value)
    if (inc && phys_.source && !phys_.source_unsteady && src_.size() == static_cast<size_t>(old_n)) {
        Field old_src;
        old_src.swap(src_);
        src_.assign(static_cast<size_t>(nleaf_), State{});
        std::vector<int> fresh;
        for (int c = 0; c < nleaf_; ++c) {
            if (m.prev_leaf[c] >= 0)
                src_[c] = old_src[static_cast<size_t>(m.prev_leaf[c])];
            else
                fresh.push_back(c);
        }
        std::vector<double> xs(fresh.size()), ys(fresh.size()), zs(m.dim == 3 ? fresh.size() : 0);
        for (size_t k = 0; k < fresh.size(); ++k) {
            xs[k] = m.xc(fresh[k]);
            ys[k] = m.yc(fresh[k]);
            if (m.dim == 3) zs[k] = m.zc(fresh[k]);
        }
        Field sv(fresh.size());
        evaluate_source_points(*phys_.source_mesh, *phys_.source, 0.0, xs.data(), ys.data(), static_cast<int>(fresh.size()),
                               sv.data(), m.dim == 3 ? zs.data() : nullptr);
        for (size_t k = 0; k < fresh.size(); ++k) src_[static_cast<size_t>(fresh[k])] = sv[k];
    } else if (phys_.source) {
        src_.resize(static_cast<size_t>(nleaf_));
#pragma omp parallel for schedule(static) if (nleaf_ >= kOmpMinWork)
        for (int c = 0; c < nleaf_; ++c) src_[c] = State{};
        if (!phys_.source_unsteady) update_source(m, 0, nleaf_);
    } else {
        Field().swap(src_);
    }

    for (int s = 0; s < 6; ++s) {
        avg_face_[s].clear();
        avg_weight_[s].clear();
        if (s >= ns_) continue;
        if (!averaged_side(s)) continue;
        // in the order of Mesh::boundary_cell: the second transverse position (3-D) major, the first minor
        std::vector<std::pair<std::pair<long long, long long>, int>> order;
        int fine = 0;
        for (size_t f = 0; f < m.faces.size(); ++f) {
            const CellFace& face = m.faces[f];
            if (face.kind != CellFaceKind::Boundary || face.side != static_cast<Face>(s)) continue;
            const int sh = m.max_level - face.level;
            order.push_back({{static_cast<long long>(face.tpos2) << sh, static_cast<long long>(face.tpos) << sh}, static_cast<int>(f)});
            fine = std::max(fine, face.level);
        }
        std::sort(order.begin(), order.end());
        for (const auto& o : order) {
            avg_face_[s].push_back(o.second);
            // the finer faces a face covers: 2 per level in 2-D, 4 in 3-D
            avg_weight_[s].push_back(static_cast<double>(1 << ((m.dim - 1) * (fine - m.faces[o.second].level))));
        }
    }
    built_mesh_ = &m;
    built_version_ = m.version;
    built_ip_ = ip;
}

// special_ of a leaf with a side that is not known (a partial mesh's edge) is not defined; nothing active reads it
bool CellFluxEngine::same_special(const CellFluxEngine& o, const CellMesh* edge_mesh) const {
    if (special_.size() != o.special_.size()) return false;
    for (size_t c = 0; c < special_.size(); ++c) {
        if (special_[c] == o.special_[c]) continue;
        if (!edge_mesh) return false;
        // a leaf with a side the partial mesh does not know has no flag worth comparing: no active face reads it (nbr_ and stencil_ are compared)
        bool edge = false;
        for (int s = 0; s < ns_; ++s)
            edge = edge || edge_mesh->neighbour(static_cast<int>(c), static_cast<Face>(s)).kind == CellNeighbour::Kind::Outside;
        if (!edge) return false;
    }
    return true;
}

// The finest-level cells -> leaves of the wall. In 2-D the table is the whole mesh's, cut to the kept leaves: equal. In 3-D a rank's
// table is made from its own solid leaves, so it lacks the cells that only the ghost cells of other ranks read: its entries must be
// among the other's, with the same leaf (the entries it has are the ones its fill and its solid reset look up).
bool CellFluxEngine::same_fine_leaves(const CellFluxEngine& o) const {
    if (dim_ != 3) return ghost_cells_.cells == o.ghost_cells_.cells && fine_leaf_ == o.fine_leaf_;
    for (size_t k = 0; k < fine_leaf_.size(); ++k) {
        if (fine_leaf_[k] < 0) continue;
        const int q = o.ghost_cells_.place(ghost_cells_.cells[k]);
        if (q < 0 || o.fine_leaf_[static_cast<size_t>(q)] != fine_leaf_[k]) return false;
    }
    return true;
}

bool CellFluxEngine::same_tables(const CellFluxEngine& o, const CellMesh* edge_mesh) const {
    const auto same_field = [](const Field& a, const Field& b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(State)) == 0);
    };
    const std::pair<const char*, bool> checks[] = {
        {"nleaf", nleaf_ == o.nleaf_}, {"vkey", vkey_ == o.vkey_}, {"ikey", ikey_ == o.ikey_}, {"vroot", vroot_ == o.vroot_},
        {"vnode", vnode_ == o.vnode_}, {"nbr_raw", nbr_raw_ == o.nbr_raw_}, {"nbr", nbr_ == o.nbr_}, {"stencil", stencil_ == o.stencil_},
        {"far", far_ == o.far_}, {"wide", wide_ == o.wide_}, {"tnb", tnb_ == o.tnb_},
        {"special", same_special(o, edge_mesh)}, {"lface", lface_ == o.lface_}, {"lheld", lheld_ == o.lheld_}, {"need", need_ == o.need_},
        {"vcells", vcells_ == o.vcells_}, {"lown", lown_b_ == o.lown_b_ && lown_e_ == o.lown_e_}, {"solid", solid_ == o.solid_},
        {"src", same_field(src_, o.src_)}, {"interp", interp_.size() == o.interp_.size()}};
    bool ok = true;
    for (const auto& c : checks)
        if (!c.second) {
            if (switch_on("FENICE_DEBUG_TABLES")) std::fprintf(stderr, "same_tables: %s differs\n", c.first);
            ok = false;
        }
    for (size_t k = 0; ok && k < interp_.size(); ++k) {
        const InterpVirtual &a = interp_[k], &b = o.interp_[k];
        ok = a.fine == b.fine && a.coarse == b.coarse && a.side == b.side && a.axis == b.axis &&
             std::memcmp(&a.dn, &b.dn, sizeof(double)) == 0 && std::memcmp(&a.dt, &b.dt, sizeof(double)) == 0 &&
             std::memcmp(&a.dt2, &b.dt2, sizeof(double)) == 0;
    }
    ok = ok && dim_ == o.dim_;
    for (int s = 0; ok && s < 6; ++s) ok = avg_face_[s] == o.avg_face_[s] && avg_weight_[s] == o.avg_weight_[s];
    ok = ok && owned_mask_ == o.owned_mask_ && held_mask_ == o.held_mask_ && all_faces_ == o.all_faces_ && ghost_ready_ == o.ghost_ready_ &&
         (!ghost_ready_ || (same_fine_leaves(o) && ghost_reads_leaf_ == o.ghost_reads_leaf_ && ghost_leaf_mask_ == o.ghost_leaf_mask_));
    return ok;
}

void CellFluxEngine::make_virtual_cells(const CellMesh& m) {
    vroot_.clear();
    vnode_.clear();
    for (const std::array<int, 4>& k : vkey_) vroot_.push_back(block_code(m, vnode_, k[0], k[1], k[2], k[3]));
    interp_.clear();
    for (const std::array<int, 5>& k : ikey_) {
        InterpVirtual iv;
        iv.fine = m.find(k[0], k[1], k[2], k[3]);
        iv.side = static_cast<Face>(k[4]);
        iv.coarse = m.neighbour(iv.fine, iv.side).a;
        iv.axis = face_axis(iv.side);
        iv.dn = (k[4] & 1) ? -0.25 : 0.25;   // the virtual centre lies nearer to the fine leaf
        // transverse halves of the coarse leaf the fine leaf is in (coordinates k[1..3] = i, j, k)
        const int idx_t = k[1 + transverse1(iv.axis)];
        iv.dt = (idx_t & 1) ? 0.25 : -0.25;
        if (m.dim == 3) iv.dt2 = (k[1 + transverse2(iv.axis)] & 1) ? 0.25 : -0.25;
        interp_.push_back(iv);
    }
    jump_tables();
}

void CellFluxEngine::jump_tables() {
    jump_leaf_.clear();
    for (const InterpVirtual& iv : interp_) jump_leaf_.push_back(iv.coarse);
    std::sort(jump_leaf_.begin(), jump_leaf_.end());
    jump_leaf_.erase(std::unique(jump_leaf_.begin(), jump_leaf_.end()), jump_leaf_.end());
    jump_slot_.assign(jump_leaf_.empty() ? 0 : static_cast<size_t>(jump_leaf_.back()) + 1, -1);
    for (size_t k = 0; k < jump_leaf_.size(); ++k) jump_slot_[static_cast<size_t>(jump_leaf_[k])] = static_cast<int>(k);
    jump_.resize(jump_leaf_.size());
    jump_ok_.assign(jump_leaf_.size(), kStale);
}

const CellFluxEngine::JumpQuad* CellFluxEngine::jump_of(const CellMesh& m, int C, JumpQuad& own) const {
    const int k = static_cast<size_t>(C) < jump_slot_.size() ? jump_slot_[static_cast<size_t>(C)] : -1;
    if (k < 0) return jump_quadratic(m, C, own) ? &own : nullptr;
    if (jump_ok_[static_cast<size_t>(k)] == kStale) throw std::logic_error("CellFluxEngine: the quadratic of a coarse leaf was not made for this pass");
    return jump_ok_[static_cast<size_t>(k)] ? &jump_[static_cast<size_t>(k)] : nullptr;
}

int CellFluxEngine::beyond(const CellMesh& m, int c, Face side, bool interpolate) const {
    const CellNeighbour nb = m.neighbour(c, side);
    switch (nb.kind) {
    case CellNeighbour::Kind::Outside: return kOutside;   // a partial mesh: not known here
    case CellNeighbour::Kind::Boundary: return c;   // edge replication
    case CellNeighbour::Kind::Same: return nb.a;
    case CellNeighbour::Kind::Coarser: {
        if (!interpolate) return nb.a;   // injection of the coarse value
        const std::array<int, 5> key = {m.level[c], m.ci[c], m.cj[c], m.ck[c], static_cast<int>(side)};
        const auto it = std::lower_bound(ikey_.begin(), ikey_.end(), key);
        if (it == ikey_.end() || *it != key) throw std::logic_error("CellFluxEngine: missing interpolated virtual cell");
        return nleaf_ + static_cast<int>(vkey_.size()) + static_cast<int>(it - ikey_.begin());
    }
    default: {
        const std::array<int, 4> key = {m.level[nb.a] - 1, m.ci[nb.a] >> 1, m.cj[nb.a] >> 1, m.ck[nb.a] >> 1};
        const auto it = std::lower_bound(vkey_.begin(), vkey_.end(), key);
        if (it == vkey_.end() || *it != key) throw std::logic_error("CellFluxEngine: missing virtual cell");
        return nleaf_ + static_cast<int>(it - vkey_.begin());
    }
    }
}

void CellFluxEngine::leaf_codes(const CellMesh& m, int c) {
    const bool ip = muscl_ && interpolate_jumps;
    for (int s = 0; s < ns_; ++s) {
        if (m.neighbour(c, static_cast<Face>(s)).kind == CellNeighbour::Kind::Boundary) {
            nbr_raw_[static_cast<size_t>(ns_) * c + s] = nbr_[static_cast<size_t>(ns_) * c + s] = -1;
            continue;
        }
        nbr_raw_[static_cast<size_t>(ns_) * c + s] = beyond(m, c, static_cast<Face>(s), false);
        nbr_[static_cast<size_t>(ns_) * c + s] = beyond(m, c, static_cast<Face>(s), ip);
    }
}

void CellFluxEngine::face_stencil(const CellMesh& m, int f) {
    const CellFace& face = m.faces[static_cast<size_t>(f)];
    if (face.kind == CellFaceKind::Boundary) {
        stencil_[static_cast<size_t>(f)] = {-1, -1, -1, -1};
        return;
    }
    if (face.left == kOutside || face.right == kOutside) {   // a partial mesh: a face at the edge of what the rank keeps
        stencil_[static_cast<size_t>(f)] = {kOutside, kOutside, kOutside, kOutside};
        return;
    }
    const bool ip = muscl_ && interpolate_jumps;
    const Face back = static_cast<Face>(2 * face.axis), fwd = static_cast<Face>(2 * face.axis + 1);
    const int l = face.left, r = face.right;
    std::array<int, 4>& s = stencil_[static_cast<size_t>(f)];
    const int ll = m.level[l], lr = m.level[r];
    if (ll > lr) {   // fine leaf on the left: reconstructed against the virtual cell, the coarse state (s[3]) is not
        s[0] = beyond(m, l, back, ip);
        s[1] = l;
        s[2] = beyond(m, l, fwd, ip);
        s[3] = r;
    } else if (lr > ll) {
        s[0] = l;
        s[1] = beyond(m, r, back, ip);
        s[2] = r;
        s[3] = beyond(m, r, fwd, ip);
    } else {
        s[0] = beyond(m, l, back, ip);
        s[1] = l;
        s[2] = r;
        s[3] = beyond(m, r, fwd, ip);
    }
}

// WENO5-Z: face f may take the six-cell stencil only if it is interior and its four stencil cells are fluid leaves of its level.
bool CellFluxEngine::wide_candidate(const CellMesh& m, int f, bool fluid) const {
    const CellFace& face = m.faces[static_cast<size_t>(f)];
    if (face.kind != CellFaceKind::Interior) return false;
    const std::array<int, 4>& s = stencil_[static_cast<size_t>(f)];
    for (int k = 0; k < 4; ++k) {
        const int c = s[static_cast<size_t>(k)];
        if (c < 0 || c >= nleaf_ || m.level[static_cast<size_t>(c)] != face.level) return false;   // (kOutside, a virtual cell, an injected coarse leaf)
        if (fluid && !solid_.empty() && solid_[static_cast<size_t>(c)]) return false;
    }
    return true;
}

// The cell behind stencil_[f][0] (end 0) or beyond stencil_[f][3] (end 1) of a wide_candidate face: the neighbour code of that
// leaf along the normal, or the leaf itself at a physical side (replication twice).
int CellFluxEngine::far_code(int f, int axis, int end) const {
    const std::array<int, 4>& s = stencil_[static_cast<size_t>(f)];
    const int edge = end == 0 ? s[0] : s[3], inner = end == 0 ? s[1] : s[2];
    if (edge == inner) return inner;   // the stencil already replicates the leaf at the side
    const int code = nbr_[static_cast<size_t>(ns_) * edge + 2 * axis + end];
    return code == -1 ? edge : code;
}

void CellFluxEngine::far_cells(const CellMesh& m) {
    far_.clear();
    wide_.clear();
    if (!muscl_ || muscl_->scheme() != Reconstruction::Weno5) return;
    const int NF = static_cast<int>(m.faces.size());
    far_.resize(static_cast<size_t>(NF));
    wide_.resize(static_cast<size_t>(NF));
#pragma omp parallel for schedule(static) if (NF >= kOmpMinWork)
    for (int f = 0; f < NF; ++f) {
        far_[static_cast<size_t>(f)] = {-1, -1};
        wide_[static_cast<size_t>(f)] = 0;
        if (!wide_candidate(m, f)) continue;
        const CellFace& face = m.faces[static_cast<size_t>(f)];
        // a far cell a partial mesh does not know (kOutside) leaves the face wide: whoever computes the face must hold the cell,
        // and reading the code throws (mark_code), as for a stencil entry
        const auto fluid_leaf = [&](int c) {
            return c == kOutside || (c >= 0 && c < nleaf_ && m.level[static_cast<size_t>(c)] == face.level &&
                                     (solid_.empty() || !solid_[static_cast<size_t>(c)]));
        };
        const int a = far_code(f, face.axis, 0), b = far_code(f, face.axis, 1);
        if (!fluid_leaf(a) || !fluid_leaf(b)) continue;
        far_[static_cast<size_t>(f)] = {a, b};
        wide_[static_cast<size_t>(f)] = 1;
    }
}

void CellFluxEngine::transverse_faces(const CellMesh& m) {
    tnb_.clear();
    if (!fourth_flux || !six_cell_stencil()) return;
    const int NF = static_cast<int>(m.faces.size()), nt = dim_ - 1, S = m.sides();
    tnb_.resize(static_cast<size_t>(NF));
#pragma omp parallel for schedule(static) if (NF >= kOmpMinWork)
    for (int f = 0; f < NF; ++f) {
        std::array<int, 4>& t = tnb_[static_cast<size_t>(f)];
        t = {-1, -1, -1, -1};
        const CellFace& face = m.faces[static_cast<size_t>(f)];
        const int a = face.axis, l = face.level;
        // a leaf of the face's level on one side of it, and the side of that leaf the face is on
        const bool use_left = face.left >= 0 && face.left < nleaf_ && m.level[static_cast<size_t>(face.left)] == l;
        const int c = use_left ? face.left : face.right;
        if (c < 0 || c >= nleaf_ || m.level[static_cast<size_t>(c)] != l) continue;
        const int sd = 2 * a + (use_left ? 1 : 0);
        for (int u = 0; u < nt; ++u) {
            const int tax = u == 0 ? transverse1(a) : transverse2(a);
            for (int s = 0; s < 2; ++s) {
                const CellNeighbour nb = m.neighbour(c, static_cast<Face>(2 * tax + s));
                if (nb.kind == CellNeighbour::Kind::Outside) t[2 * u + s] = kOutside;
                if (nb.kind != CellNeighbour::Kind::Same) continue;
                const int n = nb.a;
                const int b0 = m.side_ptr[static_cast<size_t>(S) * n + sd], b1 = m.side_ptr[static_cast<size_t>(S) * n + sd + 1];
                if (b0 == b1) t[2 * u + s] = kOutside;
                if (b1 - b0 != 1) continue;   // missing side or finer leaves across that side
                const int g = m.side_face[static_cast<size_t>(b0)];
                const CellFace& gf = m.faces[static_cast<size_t>(g)];
                if (gf.level != l || gf.axis != a) continue;
                t[static_cast<size_t>(2 * u + s)] = g;
            }
        }
    }
}

namespace {
// Sort v and drop the repeats. `seen` is a zeroed scratch array covering every value of v; it is zero again on return.
// A pass over the marks replaces a comparison sort, which dominated the rebuild after a remesh.
void sort_unique(std::vector<int>& v, std::vector<char>& seen) {
    if (v.size() < 64) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return;
    }
    int lo = v[0], hi = v[0];
    for (const int x : v) {
        seen[static_cast<size_t>(x)] = 1;
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    v.clear();
    for (int x = lo; x <= hi; ++x)
        if (seen[static_cast<size_t>(x)]) {
            v.push_back(x);
            seen[static_cast<size_t>(x)] = 0;
        }
}
}   // namespace

// The W entries read by the stencils of `faces` (of one level), into v.
void CellFluxEngine::level_need(const CellMesh& m, const std::vector<int>& faces, std::vector<int>& v, std::vector<char>& seen) {
    if (!muscl_) return;
    v.clear();
    const auto read_by = [&](int f, const auto& put) {
        if (m.faces[f].kind == CellFaceKind::Boundary) return;
        for (const int code : stencil_[f]) put(code);
        if (wide_face(f))
            for (const int code : far_[static_cast<size_t>(f)])
                if (code >= 0) put(code);
        if (coarse_side_second_order && m.faces[f].kind == CellFaceKind::CoarseFine) {
            const int C = m.level[m.faces[f].left] > m.level[m.faces[f].right] ? stencil_[f][3] : stencil_[f][0];
            for (int s = 0; s < ns_; ++s)
                if (nbr_raw_[static_cast<size_t>(ns_) * C + s] >= 0) put(nbr_raw_[static_cast<size_t>(ns_) * C + s]);
        }
    };
    const auto need_face = [&](int f) { read_by(f, [&](int code) { v.push_back(code); }); };
    const int n = static_cast<int>(faces.size());
    if (tnb_.empty() && n >= kOmpMinWork) {   // many: marked by the threads, then collected
        MarkArray mark(seen.size());
#pragma omp parallel for schedule(static)
        for (int k = 0; k < n; ++k) read_by(faces[static_cast<size_t>(k)], [&](int code) { mark[static_cast<size_t>(code)].store(1, std::memory_order_relaxed); });
        take_marked(mark, 0, static_cast<int>(mark.size()), v);
        return;
    }
    if (tnb_.empty()) {
        for (const int f : faces) need_face(f);
    } else {
        // The extra faces only reconstruct states. They do not contribute a flux to this rank's registers.
        if (faces.empty()) return;
        const size_t sl = static_cast<size_t>(m.faces[static_cast<size_t>(faces.front())].level);
        std::vector<char> used(static_cast<size_t>(m.face_level_begin[sl + 1] - m.face_level_begin[sl]), 0);
        for (const int f : faces)
            flux_stencil(f, [&](int g, bool) {
                char& flag = used[static_cast<size_t>(g - m.face_level_begin[sl])];
                if (!flag) need_face(g);
                flag = 1;
            });
    }
    sort_unique(v, seen);
}

void CellFluxEngine::refresh_need(const CellMesh& m) {
    drop_tiles();
    std::vector<char> seen(static_cast<size_t>(nleaf_) + vroot_.size() + interp_.size() + 1, 0);
    for (size_t l = 0; l < need_.size(); ++l) level_need(m, l, seen);
}

void CellFluxEngine::find_outside(const CellMesh& m, int l, const PassLists& whole, Outside& out) {
    out.found = out.all = true;
    if (!has_body() || !ghost_ready_ || !cut_ready_) return;
    for (int c = m.level_begin[l]; c < m.level_begin[l + 1] && out.all; ++c) out.all = !inside_body(c);
    if (out.all) return;
    const auto inside = [&](int c) { return c < 0 || inside_body(c); };   // (c < 0: beyond a side of the domain)
    const auto outer_faces = [&](const std::vector<int>& from, std::vector<int>& to) {
        to.clear();
        collect_indices(0, static_cast<int>(from.size()), [&](int k) {
            const CellFace& face = m.faces[static_cast<size_t>(from[static_cast<size_t>(k)])];
            return !(inside(face.left) && inside(face.right));
        }, to);
        for (int& k : to) k = from[static_cast<size_t>(k)];
    };
    outer_faces(whole.faces, out.faces);
    if (whole.wall_faces) outer_faces(*whole.wall_faces, out.wall_faces);
    std::vector<char>& mark = tile_read_;
    if (phys_.ns) {   // the inside cells that no face left reads
        mark.assign(static_cast<size_t>(nleaf_), 0);
        for (const int f : out.faces) {
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            if (face.left >= 0) mark[static_cast<size_t>(face.left)] = 1;
            if (face.right >= 0) mark[static_cast<size_t>(face.right)] = 1;
        }
        out.cells.clear();
        for (const int c : whole.cells)
            if (mark[static_cast<size_t>(c)] || !inside_body(c)) out.cells.push_back(c);
    }
    mark.assign(static_cast<size_t>(nleaf_) + vroot_.size() + interp_.size() + 1, 0);
    level_need(m, out.faces, out.need, mark);
}

CellFluxEngine::PassLists CellFluxEngine::pass_lists(const CellMesh& m, int l, LevelTiles* T) {
    const size_t sl = static_cast<size_t>(l);
    if (outside_.size() != lface_.size()) outside_.assign(lface_.size(), {});
    const PassLists whole = T ? PassLists{T->faces, T->cells, T->need, &T->wall_faces, true} : PassLists{lface_[sl], vcells_[sl], need_[sl], nullptr, true};
    Outside& out = T ? T->outside : outside_[sl];
    if (!out.found) find_outside(m, l, whole, out);
    return out.all ? whole : PassLists{out.faces, out.cells, out.need, T ? &out.wall_faces : nullptr, false};
}

void CellFluxEngine::rebuild_lists(const CellMesh& m, const Partition* part) {
    drop_tiles();
    if (!part) {
        rebuild_lists_whole(m);
        return;
    }
    std::vector<char> seen(static_cast<size_t>(nleaf_) + vroot_.size() + interp_.size() + 1, 0);
    const size_t L = static_cast<size_t>(m.max_level) + 1;
    lface_.assign(L, {});
    lheld_.assign(L, {});
    need_.assign(L, {});
    vcells_.assign(L, {});
    lown_b_.assign(L, 0);
    lown_e_.assign(L, 0);
    owned_mask_ = part ? part->leaf_owned : std::vector<char>();
    held_mask_ = part ? part->leaf_held : std::vector<char>();
    all_faces_.resize(m.faces.size());
    for (size_t f = 0; f < m.faces.size(); ++f) all_faces_[f] = static_cast<int>(f);
    for (int l = 0; l <= m.max_level; ++l) {
        const size_t sl = static_cast<size_t>(l);
        lown_b_[sl] = lown_e_[sl] = m.level_begin[l];
        bool first = true;
        for (int c = m.level_begin[l]; c < m.level_begin[l + 1]; ++c) {
            if (!part || part->leaf_owned[c]) {
                if (first) lown_b_[sl] = c;
                first = false;
                lown_e_[sl] = c + 1;
            }
            if (!part || part->leaf_held[c]) lheld_[sl].push_back(c);
        }
        for (int f = m.face_level_begin[l]; f < m.face_level_begin[l + 1]; ++f)
            if (!part || part->face_active[f]) lface_[sl].push_back(f);
        level_need(m, sl, seen);
        // cells whose viscous quantities the faces of this level read
        std::vector<int>& v = vcells_[sl];
        if (!part) {
            for (int c = m.level_begin[l]; c < m.level_begin[l + 1]; ++c) v.push_back(c);
            for (const int f : lface_[sl])
                if (m.faces[f].kind == CellFaceKind::CoarseFine)
                    v.push_back(m.level[m.faces[f].left] < l ? m.faces[f].left : m.faces[f].right);
        } else {
            for (const int f : lface_[sl]) {
                if (m.faces[f].left >= 0) v.push_back(m.faces[f].left);
                if (m.faces[f].right >= 0) v.push_back(m.faces[f].right);
            }
            if (phys_.sst)   // the sources of every owned leaf (a leaf whose neighbours are all finer has no face of its level)
                for (int c = lown_b_[sl]; c < lown_e_[sl]; ++c) v.push_back(c);
        }
        sort_unique(v, seen);
    }
}

void CellFluxEngine::rebuild_lists_whole(const CellMesh& m) {
    // rebuild_lists without a partition, in parallel: every leaf is owned and held, every face active, so the leaf and face
    // lists of a level are its ranges; need_ and vcells_ are sets (sorted, distinct), marked from the faces and compacted.
    const int ncode = nleaf_ + static_cast<int>(vroot_.size() + interp_.size());
    const size_t L = static_cast<size_t>(m.max_level) + 1;
    lface_.assign(L, {});
    lheld_.assign(L, {});
    need_.assign(L, {});
    vcells_.assign(L, {});
    lown_b_.assign(L, 0);
    lown_e_.assign(L, 0);
    owned_mask_.clear();
    held_mask_.clear();
    const int NF = static_cast<int>(m.faces.size());
    all_faces_.resize(m.faces.size());
#pragma omp parallel for schedule(static) if (NF >= kOmpMinWork)
    for (int f = 0; f < NF; ++f) all_faces_[static_cast<size_t>(f)] = f;
    const auto range = [](std::vector<int>& v, int b, int e) {
        v.resize(static_cast<size_t>(e - b));
#pragma omp parallel for schedule(static) if (e - b >= kOmpMinWork)
        for (int k = b; k < e; ++k) v[static_cast<size_t>(k - b)] = k;
    };
    MarkArray seen(static_cast<size_t>(ncode) + 1);
    const auto mark = [&](int x) { seen[static_cast<size_t>(x)].store(1, std::memory_order_relaxed); };
    for (int l = 0; l <= m.max_level; ++l) {
        const size_t sl = static_cast<size_t>(l);
        const int cb = m.level_begin[l], ce = m.level_begin[l + 1], fb = m.face_level_begin[l], fe = m.face_level_begin[l + 1];
        lown_b_[sl] = cb;
        lown_e_[sl] = ce;
        range(lheld_[sl], cb, ce);
        range(lface_[sl], fb, fe);
        // W entries read by the stencils of the faces of this level
        if (muscl_) {
#pragma omp parallel for schedule(static) if (fe - fb >= kOmpMinWork)
            for (int f = fb; f < fe; ++f) {
                const CellFace& face = m.faces[static_cast<size_t>(f)];
                if (face.kind == CellFaceKind::Boundary) continue;
                const std::array<int, 4>& st = stencil_[static_cast<size_t>(f)];
                for (int k = 0; k < 4; ++k) mark(st[k]);
                if (wide_face(f))
                    for (const int code : far_[static_cast<size_t>(f)])
                        if (code >= 0) mark(code);
                if (coarse_side_second_order && face.kind == CellFaceKind::CoarseFine) {
                    const int C = m.level[face.left] > m.level[face.right] ? st[3] : st[0];
                    for (int s = 0; s < ns_; ++s)
                        if (nbr_raw_[static_cast<size_t>(ns_) * C + s] >= 0) mark(nbr_raw_[static_cast<size_t>(ns_) * C + s]);
                }
            }
            take_marked(seen, 0, ncode, need_[sl]);
        }
        // cells whose viscous quantities the faces of this level read: the coarse leaves of its coarse-fine faces (of lower
        // levels, so before the level's own leaves), then the level's leaves
        std::vector<int>& v = vcells_[sl];
        if (l > 0) {
#pragma omp parallel for schedule(static) if (fe - fb >= kOmpMinWork)
            for (int f = fb; f < fe; ++f) {
                const CellFace& face = m.faces[static_cast<size_t>(f)];
                if (face.kind == CellFaceKind::CoarseFine) mark(m.level[face.left] < l ? face.left : face.right);
            }
            take_marked(seen, 0, cb, v);
        }
        if (!m.inner.empty()) {   // without the leaves inside the regular blocks, which no face reads
#pragma omp parallel for schedule(static) if (fe - fb >= kOmpMinWork)
            for (int f = fb; f < fe; ++f) {
                const CellFace& face = m.faces[static_cast<size_t>(f)];
                if (face.left >= cb) mark(face.left);
                if (face.right >= cb) mark(face.right);
            }
            for (int c = cb; phys_.sst && c < ce; ++c)   // (the model's sources: a leaf whose neighbours are all finer has no face of its level)
                if (!m.inner[static_cast<size_t>(c)]) mark(c);
            std::vector<int> own;
            take_marked(seen, cb, ce, own);
            v.insert(v.end(), own.begin(), own.end());
            continue;
        }
        const size_t nc = v.size();
        v.resize(nc + static_cast<size_t>(ce - cb));
#pragma omp parallel for schedule(static) if (ce - cb >= kOmpMinWork)
        for (int c = cb; c < ce; ++c) v[nc + static_cast<size_t>(c - cb)] = c;
    }
}

void CellFluxEngine::set_partition(const CellMesh& m, const Partition& p) {
    rebuild_lists(m, &p);
    if (cut_wall_ || cut_wall3_) cut_filter_faces(m);   // the cut-cell wall: the band faces this rank computes
}

void CellFluxEngine::average_faces(std::vector<char>& mask) const {
    for (int s = 0; s < 6; ++s)
        for (const int f : avg_face_[s]) mask[static_cast<size_t>(f)] = 1;
}

namespace {
// Is every leaf under `code` (a leaf, or a node of vnode) kept?
bool tree_kept(const std::vector<std::array<int, 8>>& vnode, int nch, const std::vector<int>& leaf_map, int code) {
    if (code == kIncomplete) return false;
    if (code >= 0) return leaf_map[static_cast<size_t>(code)] >= 0;
    const std::array<int, 8>& ch = vnode[static_cast<size_t>(-1 - code)];
    for (int k = 0; k < nch; ++k)
        if (!tree_kept(vnode, nch, leaf_map, ch[static_cast<size_t>(k)])) return false;
    return true;
}
// Copy the tree of `code` into `out` with the leaves renumbered (children before their node, like block_code).
int copy_tree(const std::vector<std::array<int, 8>>& vnode, int nch, const std::vector<int>& leaf_map,
              std::vector<std::array<int, 8>>& out, int code) {
    if (code >= 0) return leaf_map[static_cast<size_t>(code)];
    std::array<int, 8> ch;
    ch.fill(kIncomplete);
    const std::array<int, 8>& old = vnode[static_cast<size_t>(-1 - code)];
    for (int k = 0; k < nch; ++k) ch[static_cast<size_t>(k)] = copy_tree(vnode, nch, leaf_map, out, old[static_cast<size_t>(k)]);
    out.push_back(ch);
    return -static_cast<int>(out.size());
}
}   // namespace

void CellFluxEngine::localize(const CellMesh& m, const std::vector<int>& leaf_map, const std::vector<int>& face_map) {
    const int old_n = nleaf_, new_n = m.num_leaves();
    if (static_cast<int>(leaf_map.size()) != old_n || face_map.size() != stencil_.size() || lface_.empty())
        throw std::logic_error("CellFluxEngine::localize: the maps do not match the build / the partition");
    const int nmean = static_cast<int>(vroot_.size()), nip = static_cast<int>(interp_.size());
    // virtual cells: the mean-type ones whose leaves are all kept, then the interpolated ones whose fine leaf, coarse leaf and
    // the codes the coarse leaf's slopes read are all kept; vcode = the new code of each old virtual cell (kOutside: gone)
    std::vector<int> vcode(static_cast<size_t>(nmean + nip), kOutside);
    std::vector<int> new_vroot;
    std::vector<std::array<int, 8>> new_vnode;
    std::vector<std::array<int, 4>> new_vkey;
    for (int v = 0; v < nmean; ++v)
        if (tree_kept(vnode_, nch_, leaf_map, vroot_[static_cast<size_t>(v)])) {
            vcode[static_cast<size_t>(v)] = new_n + static_cast<int>(new_vroot.size());
            new_vroot.push_back(copy_tree(vnode_, nch_, leaf_map, new_vnode, vroot_[static_cast<size_t>(v)]));
            new_vkey.push_back(vkey_[static_cast<size_t>(v)]);
        }
    const int new_nmean = static_cast<int>(new_vroot.size());
    const auto kept_code = [&](int code) {   // an old code of a leaf or a mean-type virtual cell
        if (code == kOutside) return false;
        if (code < 0) return true;
        return code < old_n ? leaf_map[static_cast<size_t>(code)] >= 0 : vcode[static_cast<size_t>(code - old_n)] != kOutside;
    };
    std::vector<InterpVirtual> new_interp;
    std::vector<std::array<int, 5>> new_ikey;
    for (int k = 0; k < nip; ++k) {
        const InterpVirtual& iv = interp_[static_cast<size_t>(k)];
        bool ok = leaf_map[static_cast<size_t>(iv.fine)] >= 0 && leaf_map[static_cast<size_t>(iv.coarse)] >= 0;
        for (int s = 0; ok && s < ns_; ++s) ok = kept_code(nbr_raw_[static_cast<size_t>(ns_) * iv.coarse + s]);
        if (!ok) continue;
        vcode[static_cast<size_t>(nmean + k)] = new_n + new_nmean + static_cast<int>(new_interp.size());
        InterpVirtual n = iv;
        n.fine = leaf_map[static_cast<size_t>(iv.fine)];
        n.coarse = leaf_map[static_cast<size_t>(iv.coarse)];
        new_interp.push_back(n);
        new_ikey.push_back(ikey_[static_cast<size_t>(k)]);
    }
    const auto remap = [&](int code) {
        if (code < 0) return code;   // the edge of the domain (-1), or kOutside
        if (code < old_n) return leaf_map[static_cast<size_t>(code)] >= 0 ? leaf_map[static_cast<size_t>(code)] : kOutside;
        return vcode[static_cast<size_t>(code - old_n)];
    };
    // tables per leaf
    std::vector<int> nraw(static_cast<size_t>(ns_) * new_n), nnbr(static_cast<size_t>(ns_) * new_n);
    std::vector<char> nspecial(static_cast<size_t>(new_n), 0), nsolid, nowned(static_cast<size_t>(new_n), 0),
        nghost(static_cast<size_t>(new_n), 0);
    Field nsrc;
    const bool has_src = src_.size() == static_cast<size_t>(old_n);
    if (!solid_.empty()) nsolid.resize(static_cast<size_t>(new_n));
    if (has_src) nsrc.resize(static_cast<size_t>(new_n));
    for (int c = 0; c < old_n; ++c) {
        const int k = leaf_map[static_cast<size_t>(c)];
        if (k < 0) continue;
        for (int s = 0; s < ns_; ++s) {
            nraw[static_cast<size_t>(ns_) * k + s] = remap(nbr_raw_[static_cast<size_t>(ns_) * c + s]);
            nnbr[static_cast<size_t>(ns_) * k + s] = remap(nbr_[static_cast<size_t>(ns_) * c + s]);
        }
        nspecial[static_cast<size_t>(k)] = special_[static_cast<size_t>(c)];
        if (!nsolid.empty()) nsolid[static_cast<size_t>(k)] = solid_[static_cast<size_t>(c)];
        if (has_src) nsrc[static_cast<size_t>(k)] = src_[static_cast<size_t>(c)];
        nowned[static_cast<size_t>(k)] = owned_mask_.empty() || owned_mask_[static_cast<size_t>(c)];
        if (!ghost_leaf_mask_.empty()) nghost[static_cast<size_t>(k)] = ghost_leaf_mask_[static_cast<size_t>(c)];
    }
    // stencils of the kept faces
    std::vector<std::array<int, 4>> nst(m.faces.size());
    for (size_t f = 0; f < face_map.size(); ++f) {
        if (face_map[f] < 0) continue;
        for (size_t q = 0; q < 4; ++q) nst[static_cast<size_t>(face_map[f])][q] = remap(stencil_[f][q]);
    }
    // the lists of the partition
    const size_t L = static_cast<size_t>(m.max_level) + 1;
    for (size_t l = 0; l < L; ++l) {
        for (std::vector<int>* v : {&lheld_[l], &vcells_[l]})
            for (int& c : *v) {
                c = leaf_map[static_cast<size_t>(c)];
                if (c < 0) throw std::logic_error("CellFluxEngine::localize: a listed leaf is not kept");
            }
        for (int& f : lface_[l]) {
            f = face_map[static_cast<size_t>(f)];
            if (f < 0) throw std::logic_error("CellFluxEngine::localize: a face this rank computes is not kept");
        }
        for (int& code : need_[l]) {
            code = remap(code);
            if (code < 0) throw std::logic_error("CellFluxEngine::localize: a face this rank computes reads a cell that is not kept");
        }
    }
    for (int s = 0; s < 6; ++s)
        for (int& f : avg_face_[s]) {
            f = face_map[static_cast<size_t>(f)];
            if (f < 0) throw std::logic_error("CellFluxEngine::localize: a face of a side's average is not kept");
        }
    // the ghost table: finest-level cells -> kept leaves (the table of the cells stays whole, like the IBM mask of each level)
    for (int& leaf : fine_leaf_)
        if (leaf >= 0) leaf = leaf_map[static_cast<size_t>(leaf)];
    ghost_slots_of_ = 0;
    std::vector<std::pair<int, int>> nreads;
    for (const auto& pr : ghost_reads_leaf_)
        if (leaf_map[static_cast<size_t>(pr.first)] >= 0 && leaf_map[static_cast<size_t>(pr.second)] >= 0)
            nreads.push_back({leaf_map[static_cast<size_t>(pr.first)], leaf_map[static_cast<size_t>(pr.second)]});
    ghost_reads_leaf_.swap(nreads);
    // commit
    nleaf_ = new_n;
    sst_d_.clear();
    sst_kept_.clear();
    nbr_raw_.swap(nraw);
    nbr_.swap(nnbr);
    stencil_.swap(nst);
    special_.swap(nspecial);
    solid_.swap(nsolid);
    if (has_src) src_.swap(nsrc);
    else Field().swap(src_);
    ghost_leaf_mask_.swap(nghost);
    std::vector<char>().swap(ghost_incomplete_);
    vroot_.swap(new_vroot);
    vnode_.swap(new_vnode);
    vkey_.swap(new_vkey);
    interp_.swap(new_interp);
    ikey_.swap(new_ikey);
    jump_tables();
    owned_mask_.swap(nowned);
    held_mask_.assign(static_cast<size_t>(new_n), 1);
    all_faces_.resize(m.faces.size());
    for (size_t f = 0; f < m.faces.size(); ++f) all_faces_[f] = static_cast<int>(f);
    // the owned range of every level must be one run of the local leaves
    for (size_t l = 0; l < L; ++l) {
        const int lv = static_cast<int>(l);
        int b = m.level_begin[lv], e = b;
        bool first = true;
        for (int c = m.level_begin[lv]; c < m.level_begin[lv + 1]; ++c)
            if (owned_mask_[static_cast<size_t>(c)]) {
                if (first) b = c;
                else if (e != c) throw std::logic_error("CellFluxEngine::localize: the owned leaves of a level are not contiguous");
                first = false;
                e = c + 1;
            }
        lown_b_[l] = b;
        lown_e_[l] = e;
    }
    for (std::vector<int>* a : {&nbr_raw_spare_, &nbr_spare_}) std::vector<int>().swap(*a);
    std::vector<std::array<int, 4>>().swap(stencil_spare_);
    tiles_.clear();
    for (Field* a : {&Vc_, &Wint_, &forced_}) Field().swap(*a);
    for (FaceField* a : {&W_, &F_, &Fv_}) FaceField().swap(*a);
    if (has_body() && !forced_in_place) forced_.resize(static_cast<size_t>(new_n));
    far_cells(m);   // from the tables of the kept leaves and faces, as a build of the share gives them
    // The faces linking two transverse neighbours need not themselves be kept. Preserve the links
    // found before keep_partial instead of looking them up through the trimmed side lists.
    if (!tnb_.empty()) {
        std::vector<std::array<int, 4>> local(m.faces.size());
        for (size_t f = 0; f < face_map.size(); ++f) {
            if (face_map[f] < 0) continue;
            auto& t = local[face_map[f]];
            t = tnb_[f];
            for (int& g : t)
                if (g >= 0) g = face_map[g] >= 0 ? face_map[g] : kOutside;
        }
        tnb_.swap(local);
    }
    size_work_arrays(m);
    built_mesh_ = &m;
    built_version_ = m.version;
    if (cut_wall_ || cut_wall3_) map_cut_cells(m, nullptr, cut_ready_ ? 1 : 0);   // the cut-cell wall's leaves and faces in the share (ready as before)
    // FENICE_CHECK_HALO (on in the tests): every read of every face this rank computes is a kept leaf or a kept virtual cell
    // (kOutside throws in mark_code). A second walk of the dependencies the partition was made from, so off in a run.
    if (!switch_on("FENICE_CHECK_HALO")) return;
    std::vector<int> reads;
    for (size_t l = 0; l < L; ++l)
        for (const int f : lface_[l]) {
            reads.clear();
            face_dependencies(m, f, reads);
            for (const int c : reads)
                if (c < 0 || c >= new_n) throw std::logic_error("CellFluxEngine::localize: a face reads a leaf that is not kept");
        }
    for (int c = 0; c < new_n; ++c) {
        if (!owned_mask_[static_cast<size_t>(c)]) continue;
        reads.clear();
        source_dependencies(m, c, reads);
        for (const int r : reads)
            if (r < 0 || r >= new_n) throw std::logic_error("CellFluxEngine::localize: the source of a leaf reads a leaf that is not kept");
    }
}

template <class Mark>
void CellFluxEngine::mark_tree(int code, const Mark& mark) const {
    if (code == kIncomplete) throw std::logic_error("CellFluxEngine: a face reads a virtual cell that is not whole in this rank's partial mesh");
    if (code >= 0) {
        mark(code);
        return;
    }
    const std::array<int, 8>& ch = vnode_[static_cast<size_t>(-1 - code)];
    for (int k = 0; k < nch_; ++k) mark_tree(ch[static_cast<size_t>(k)], mark);
}

template <class Mark>
void CellFluxEngine::mark_code(int code, const Mark& mark) const {
    if (code == kOutside) throw std::logic_error("CellFluxEngine: a face reads a leaf that is not in this rank's partial mesh");
    if (code < 0) return;
    if (code < nleaf_) {
        mark(code);
        return;
    }
    const size_t v = static_cast<size_t>(code - nleaf_);
    if (v < vroot_.size()) {
        mark_tree(vroot_[v], mark);
        return;
    }
    const InterpVirtual& iv = interp_[v - vroot_.size()];
    mark(iv.coarse);
    for (int s = 0; s < ns_; ++s) mark_code(nbr_raw_[static_cast<size_t>(ns_) * iv.coarse + s], mark);
    mark_diagonals(iv.coarse, mark);   // jump_quadratic
}

template <class Mark>
void CellFluxEngine::mark_diagonals(int C, const Mark& mark) const {
    // the diagonal neighbours of jump_quadratic, through either neighbour leaf (whichever the residual reaches)
    for (int a = 0; a < dim_; ++a)
        for (int b = 0; b < dim_; ++b) {
            if (a == b) continue;
            for (int sa = 0; sa < 2; ++sa)
                for (int sb = 0; sb < 2; ++sb) {
                    const int via = nbr_raw_[static_cast<size_t>(ns_) * C + 2 * b + sb];
                    if (via >= 0 && via < nleaf_) mark_code(nbr_raw_[static_cast<size_t>(ns_) * via + 2 * a + sa], mark);
                }
        }
}

template <class Mark>
void CellFluxEngine::mark_face(const CellMesh& m, int f, const Mark& mark) const {
    const CellFace& face = m.faces[static_cast<size_t>(f)];
    if (face.left == kOutside || face.right == kOutside) throw std::logic_error("CellFluxEngine: incomplete face in the share");
    const auto cell = [&](int c) {
        mark(c);
        for (int s = 0; s < ns_; ++s) mark_code(nbr_[static_cast<size_t>(ns_) * c + s], mark);   // gradients, tangential differences
    };
    if (face.kind == CellFaceKind::Boundary) {
        const int c = face.left >= 0 ? face.left : face.right;
        cell(c);
        if (!wide_.empty()) {   // WENO5-Z: the second cell behind the boundary leaf (the third ghost layer mirrors it)
            const int in = static_cast<int>(face.side) ^ 1, n1 = nbr_[static_cast<size_t>(ns_) * c + in];
            if (n1 >= 0 && n1 < nleaf_) mark_code(nbr_[static_cast<size_t>(ns_) * n1 + in], mark);
        }
        if ((phys_.ns && phys_.ns->channel_wall_model() && face.axis == 1) ||
            (sst_on() && bc_.type(face.side) == BCType::NoSlip && m.level[static_cast<size_t>(c)] == m.max_level))
            mark(channel_sample_leaf(c, face.side));   // (the SST model: the side's leaves are at the finest level once the first mesh is refined, sst_setup)
        if (sst_on() && bc_.type(face.side) == BCType::MovingWall && !(m.level[static_cast<size_t>(c)] == m.max_level && sst_solid(c))) {
            const SstRoad r = sst_road_sample(m, c, static_cast<int>(face.side), 0);
            if (r.n == 0) mark_code(kOutside, mark);   // (throws)
            for (int k = 0; k < r.n; ++k) mark(r.at[static_cast<size_t>(k)]);
        }
        return;
    }
    for (int k = 0; k < 4; ++k) mark_code(stencil_[static_cast<size_t>(f)][k], mark);
    // WENO5-Z: the two outer cells, wide or not (what lies there decides whether the face is wide, so whoever computes the face
    // must hold it: a leaf, or the leaves of a virtual cell); whatever the solid leaves, since a moving body changes them between
    // two builds of the halo
    if (!wide_.empty() && wide_candidate(m, f, false))
        for (int end = 0; end < 2; ++end) mark_code(far_code(f, face.axis, end), mark);
    cell(face.left);
    cell(face.right);
    if (face.kind == CellFaceKind::CoarseFine) {   // the coarse leaf's own neighbours (second-order coarse side)
        const int C = m.level[face.left] > m.level[face.right] ? face.right : face.left;
        for (int s = 0; s < ns_; ++s) mark_code(nbr_raw_[static_cast<size_t>(ns_) * C + s], mark);
        if (muscl_ && coarse_side_second_order) mark_diagonals(C, mark);   // jump_quadratic
    }
}

void CellFluxEngine::memory_bytes(double& per_leaf, double& uniform) const {
    per_leaf = container_bytes(stencil_) + container_bytes(nbr_) + container_bytes(vroot_) + container_bytes(vnode_) +
               container_bytes(interp_) + container_bytes(Wint_) + container_bytes(nbr_raw_) + container_bytes(nbr_raw_spare_) +
               container_bytes(nbr_spare_) + container_bytes(stencil_spare_) + container_bytes(far_) + container_bytes(wide_) + container_bytes(vkey_) + container_bytes(ikey_) +
               container_bytes(special_) + container_bytes(lface_) + container_bytes(lheld_) + container_bytes(lown_b_) +
               container_bytes(lown_e_) + container_bytes(all_faces_) + container_bytes(owned_mask_) + container_bytes(forced_) +
               container_bytes(Vc_) + container_bytes(W_) + container_bytes(F_) + container_bytes(Fv_) + container_bytes(reg_) +
               container_bytes(regv_) + container_bytes(need_) + container_bytes(vcells_) + container_bytes(su_) +
               container_bytes(sv_) + container_bytes(sT_) + container_bytes(dudx_) + container_bytes(dudy_) + container_bytes(dvdx_) +
               container_bytes(dvdy_) + container_bytes(sw_) + container_bytes(dudz_) + container_bytes(dvdz_) + container_bytes(dwdx_) +
               container_bytes(dwdy_) + container_bytes(dwdz_) + container_bytes(solid_) + container_bytes(fine_leaf_) + container_bytes(ghost_cells_.cells) + container_bytes(ghost_cells_.slots) + container_bytes(ghost_reads_leaf_) +
               container_bytes(ghost_leaf_mask_) + container_bytes(held_mask_) + container_bytes(src_);
    for (const LevelTiles& t : tiles_)
        per_leaf += container_bytes(t.tiles) + container_bytes(t.ghosts) + container_bytes(t.in) + container_bytes(t.rest) + container_bytes(t.faces) + container_bytes(t.need) + container_bytes(t.cells) +
                    container_bytes(t.outside.faces) + container_bytes(t.outside.cells) + container_bytes(t.outside.need);
    for (const Outside& o : outside_) per_leaf += container_bytes(o.faces) + container_bytes(o.cells) + container_bytes(o.need);
    for (int s = 0; s < 6; ++s) per_leaf += container_bytes(avg_face_[s]) + container_bytes(avg_weight_[s]);
    uniform = container_bytes(level_mask_) + (ghost_ib_ ? ghost_ib_->memory_bytes() : 0.0) + (ibm_geo_ ? ibm_geo_->memory_bytes() : 0.0);
}

void CellFluxEngine::face_dependencies(const CellMesh& m, int f, std::vector<char>& mask) const {
    flux_stencil(f, [&](int g, bool) { mark_face(m, g, [&](int c) { mask[static_cast<size_t>(c)] = 1; }); });
}

void CellFluxEngine::face_dependencies(const CellMesh& m, int f, std::vector<int>& out, std::vector<char>* visited) const {
    flux_stencil(f, [&](int g, bool) {
        if (visited) {
            if ((*visited)[g]) return;
            (*visited)[g] = 1;
        }
        mark_face(m, g, [&](int c) { out.push_back(c); });
    });
}

void CellFluxEngine::source_dependencies(const CellMesh& m, int c, std::vector<int>& out) const {
    if (!sst_on()) return;
    for (int s = 0; s < ns_; ++s) mark_code(nbr_[static_cast<size_t>(ns_) * c + s], [&](int r) { out.push_back(r); });
    const size_t q = static_cast<size_t>(c);
    if (dim_ != 3 || m.level[q] == 0 || (m.ci[q] & 1) || (m.cj[q] & 1) || (m.ck[q] & 1)) return;
    // the first leaf of a group: a rank that joins it needs them all (in 2-D the faces read them)
    for (int child = 1; child < 8; ++child) {
        int o[3];
        child_offset(child, o);
        const int r = m.find(m.level[q], m.ci[q] + o[0], m.cj[q] + o[1], m.ck[q] + o[2]);
        if (r >= 0) out.push_back(r);
    }
}

void CellFluxEngine::average_dependencies(const CellMesh& m, std::vector<char>& mask) const {
    for (int s = 0; s < 6; ++s)
        for (const int f : avg_face_[s]) mask[static_cast<size_t>(m.faces[static_cast<size_t>(f)].left >= 0 ? m.faces[static_cast<size_t>(f)].left : m.faces[static_cast<size_t>(f)].right)] = 1;
}

void CellFluxEngine::update_source(const CellMesh& m, int cb, int ce) {
    if (!phys_.source) return;
    std::vector<double> xs(static_cast<size_t>(ce - cb)), ys(xs.size()), zs(m.dim == 3 ? xs.size() : 0);
    for (int c = cb; c < ce; ++c) {
        xs[static_cast<size_t>(c - cb)] = m.xc(c);
        ys[static_cast<size_t>(c - cb)] = m.yc(c);
        if (m.dim == 3) zs[static_cast<size_t>(c - cb)] = m.zc(c);
    }
    evaluate_source_points(*phys_.source_mesh, *phys_.source, phys_.source_unsteady ? stage_time : 0.0, xs.data(),
                           ys.data(), ce - cb, &src_[static_cast<size_t>(cb)], m.dim == 3 ? zs.data() : nullptr);
}

// A solid leaf at rest (a moving body: with the velocity of the body at its centre).
void CellFluxEngine::stop_solid(const CellMesh& m, int c, State& W) const {
    W[1] = 0.0;
    W[2] = 0.0;
    W[4] = 0.0;
    if (phys_.ibm_velocity) phys_.ibm_velocity(m.xc(c), m.yc(c), m.dim == 3 ? m.zc(c) : 0.0, W[1], W[2], W[4]);
}

void CellFluxEngine::force_state(const CellMesh& m, const Field& U) {
    if (!has_body() || forced_in_place) return;
    forced_.resize(static_cast<size_t>(m.num_leaves()));
    for (int l = 0; l <= m.max_level; ++l) force_level(m, U, l);   // the leaves this rank holds
}

void CellFluxEngine::force_all(const CellMesh& m, const Field& U) {
    if (!has_body()) return;
    forced_.resize(static_cast<size_t>(m.num_leaves()));
    for (int c = 0; c < m.num_leaves(); ++c) {
        State W = eos_.cons_to_prim(U[c]);
        if (solid_[c]) stop_solid(m, c, W);
        forced_[c] = eos_.prim_to_cons(W);
    }
    if (ghost_ready_) fill_ghost_leaves(U, forced_, nullptr);
}

void CellFluxEngine::force_level(const CellMesh& m, const Field& U, int l) {
    if (!has_body() || forced_in_place) return;
    forced_.resize(static_cast<size_t>(m.num_leaves()));
    const std::vector<int>& held = lheld_[static_cast<size_t>(l)];
    const int nh = static_cast<int>(held.size());
#pragma omp parallel for schedule(static) if (nh >= kOmpMinCellWork)
    for (int k = 0; k < nh; ++k) {
        const int c = held[static_cast<size_t>(k)];
        State W = eos_.cons_to_prim(U[c]);
        if (solid_[c]) stop_solid(m, c, W);
        forced_[c] = eos_.prim_to_cons(W);
    }
    if (ghost_ready_ && l == m.max_level) fill_ghost_leaves(U, forced_, held_mask_.empty() ? nullptr : &held_mask_);
}

// The values of the solid leaves (held ones) that force_level gives, into U itself; what they held goes to unforced_.
void CellFluxEngine::force_solid(const CellMesh& m, Field& U) {
    unforced_.clear();
    const char *const s0 = solid_.data(), *const end = s0 + solid_.size();
    for (const char* s = s0; s != end && (s = static_cast<const char*>(std::memchr(s, 1, static_cast<size_t>(end - s)))) != nullptr; ++s) {
        const int c = static_cast<int>(s - s0);
        if (held_mask_.empty() || held_mask_[static_cast<size_t>(c)]) unforced_.push_back({c, U[static_cast<size_t>(c)]});
    }
    for (const auto& e : unforced_) {
        State W = eos_.cons_to_prim(e.second);
        stop_solid(m, e.first, W);
        U[static_cast<size_t>(e.first)] = eos_.prim_to_cons(W);
    }
    if (ghost_ready_) fill_ghost_leaves(U, U, held_mask_.empty() ? nullptr : &held_mask_);   // (the image points read fluid leaves alone)
}

void CellFluxEngine::classify(const CellMesh& m, const std::vector<char>* old, std::vector<char>& solid) {
    const int n = m.num_leaves();
    const auto kept = [&](int c) { return old && m.prev_leaf[static_cast<size_t>(c)] >= 0; };
    if (cut_moving()) {
        // a moving cut-cell wall: the wall of the present pose (built once, then moved by cut_move; a build keeps it), the finest leaves of
        // its window solid when they have no fluid
        moving_geometry(m);
        cut_setup(m);
        cut_classify(m, solid);
        return;
    }
    solid.assign(static_cast<size_t>(n), 0);
    if (m.dim == 3) {
        // per-leaf classification by the centre test of the body's geometry (the uniform mask is that test at the cell centres)
        moving_geometry(m);
        cut_setup(m);   // the cut-cell wall: its geometry (once)
        const ImmersedBoundary& ib = *ibm_geo_;
        const bool cut3 = cut_wall3_ != nullptr;
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
        for (int c = 0; c < n; ++c)   // (the cut-cell wall: a finest leaf in its window is solid when it has no fluid)
            solid[c] = kept(c) ? (*old)[static_cast<size_t>(m.prev_leaf[c])]
                       : cut3  ? static_cast<char>(cut3_solid(m, c, ib.solid_at(m.xc(c), m.yc(c), m.zc(c))))
                               : static_cast<char>(ib.solid_at(m.xc(c), m.yc(c), m.zc(c)));
        return;
    }
    // the mask of every leaf from the uniform mask of its level
    cut_setup(m);   // the cut-cell wall: its geometry (once)
    level_mask_.resize(static_cast<size_t>(m.max_level) + 1);
    for (int l = 0; l <= m.max_level; ++l) {
        if (m.level_begin[l + 1] == m.level_begin[l]) continue;
        if (level_mask_[static_cast<size_t>(l)].empty()) {
            const ImmersedBoundary ib = phys_.ibm_factory(generate_cartesian_mesh(m.Lx, m.Ly, m.nx_at(l), m.ny_at(l), m.x0, m.y0));
            level_mask_[static_cast<size_t>(l)] = ib.mask();
            // the cut-cell wall: the finest level's cells with no fluid (a cut cell is fluid whatever its centre)
            if (cut_wall_ && l == m.max_level) cut_mask(level_mask_[static_cast<size_t>(l)], m.nx_at(l));
            ibm_rho_ref_ = ib.rho_ref();
            ibm_p_ref_ = ib.p_ref();
        }
        const std::vector<char>& mk = level_mask_[static_cast<size_t>(l)];
        const int cb = m.level_begin[l], ce = m.level_begin[l + 1];
#pragma omp parallel for schedule(static) if (ce - cb >= kOmpMinWork)
        for (int c = cb; c < ce; ++c)
            solid[c] = kept(c) ? (*old)[static_cast<size_t>(m.prev_leaf[c])] : mk[static_cast<size_t>(m.cj[c]) * m.nx_at(l) + m.ci[c]];
    }
}

const ImmersedBoundary& CellFluxEngine::moving_geometry(const CellMesh& m) {
    if (!ibm_geo_) {
        // the body's shape follows the mesh it is built on (a sphere on a mesh with nz = 1 is a cylinder): an octree with a single
        // base cell along z still has 3-D levels, so the geometry is built on a mesh with at least two
        ibm_geo_ = std::make_shared<ImmersedBoundary>(
            phys_.ibm_factory(m.dim == 3 ? generate_cartesian_mesh_3d(m.Lx, m.Ly, m.Lz, m.nx, m.ny, std::max(m.nz, 2), m.x0, m.y0, m.z0)
                                         : generate_cartesian_mesh(m.Lx, m.Ly, 2, 2, m.x0, m.y0)));
        if (!ibm_geo_->has_geometry()) throw std::invalid_argument("CellFluxEngine: an adaptive mesh needs a body built from its geometry (not a mask-only body)");
        ibm_rho_ref_ = ibm_geo_->rho_ref();
        ibm_p_ref_ = ibm_geo_->p_ref();
    }
    return *ibm_geo_;
}

std::vector<int> CellFluxEngine::ghost_referenced_cells(const CellMesh& m) {
    if (!has_body()) return {};
    if (!ghost_ib_) {
        const int M = m.max_level;
        const Mesh fine = generate_cartesian_mesh(m.Lx, m.Ly, m.nx_at(M), m.ny_at(M), m.x0, m.y0);
        if (cut_moving()) {   // a moving cut-cell wall: the table of its cells with no fluid
            cut_setup(m);
            cut_ghost_table(m);
        } else {
            ghost_ib_ = std::make_shared<ImmersedBoundary>(phys_.ibm_factory(fine));
            if (cut_wall()) {   // the cut-cell wall: the ghost cells are the cells with no fluid, filled with the curved-wall rule
                cut_setup(m);
                std::vector<char> mk = ghost_ib_->mask();
                cut_mask(mk, m.nx_at(M));
                ghost_ib_->set_mask(mk);
            }
            ghost_ib_->enable_ghost_cells(fine, phys_.ibm_slip, cut_wall());
        }
    }
    const auto& cells = ghost_ib_->referenced_cells();
    std::vector<int> out(cells.begin(), cells.end());
    if (cut_wall()) {   // the cut-cell wall reads its zone: the readiness of the walls covers it too
        const std::vector<int> zone = cut_zone_fine_cells(m);
        out.insert(out.end(), zone.begin(), zone.end());
    }
    return out;
}

void CellFluxEngine::map_ghost_cells(const CellMesh& m, const CellMesh* whole) {
    ghost_ready_ = false;
    fine_leaf_.clear();
    ghost_slots_of_ = 0;
    ghost_reads_leaf_.clear();
    ghost_incomplete_.clear();
    ghost_leaf_mask_.assign(static_cast<size_t>(nleaf_), 0);
    if (!has_body()) return;
    if (m.dim == 3 && !cut_moving()) {   // (a moving cut-cell wall on the octree: the table of its window, as in 2-D)
        map_ghost_cells_3d(m, whole);
        return;
    }
    const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M);
    const auto find_fine = [&](const CellMesh& mm, int fc) {
        return mm.dim == 3 ? mm.find(M, fc % NX, (fc / NX) % NY, fc / (NX * NY)) : mm.find(M, fc % NX, fc / NX);
    };
    ghost_referenced_cells(m);
    // whether the wall is active is a fact of the whole mesh (given, or looked up in `whole`); a rank keeps the cells whose leaf it has
    const bool known = ghost_whole_ready_ >= 0;
    if (known && ghost_whole_ready_ == 0) return;   // not (yet) all finest-level leaves: the wall is not ready
    find_ghost_cells();
    if (!known && whole)
        for (const int fc : ghost_cells_.cells)
            if (find_fine(*whole, fc) < 0) return;   // not (yet) a finest-level leaf: the wall is not ready
    ghost_ready_ = take_ghost_leaves(m, !known && !whole);
}

int CellFluxEngine::GhostCells::place(int cell) const {
    const auto it = std::lower_bound(cells.begin(), cells.end(), cell);
    return it == cells.end() || *it != cell ? -1 : static_cast<int>(it - cells.begin());
}

void CellFluxEngine::find_ghost_cells() {
    if (ghost_cells_.table == ghost_ib_->ghost_table()) return;
    ghost_cells_.table = ghost_ib_->ghost_table();
    ghost_cells_.cells = ghost_ib_->referenced_cells();
    ghost_cells_.slots = ghost_ib_->ghost_slots([](int c) { return c; });
    std::vector<int>& slots = ghost_cells_.slots;
    const int n = static_cast<int>(slots.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinWork)
    for (int k = 0; k < n; ++k)
        if (slots[static_cast<size_t>(k)] >= 0) slots[static_cast<size_t>(k)] = ghost_cells_.place(slots[static_cast<size_t>(k)]);
}

// The leaves of the table's cells, and what follows from them (the ghost leaves, their reads). A cell that is no finest leaf of this mesh: false with `all`,
// else (a rank's share) a ghost leaf that reads it is marked incomplete.
bool CellFluxEngine::take_ghost_leaves(const CellMesh& m, bool all) {
    const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M), n = static_cast<int>(ghost_cells_.cells.size());
    fine_leaf_.resize(static_cast<size_t>(n));
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int k = 0; k < n; ++k) {
        const int fc = ghost_cells_.cells[static_cast<size_t>(k)];
        fine_leaf_[static_cast<size_t>(k)] = m.dim == 3 ? m.find(M, fc % NX, (fc / NX) % NY, fc / (NX * NY)) : m.find(M, fc % NX, fc / NX);
    }
    if (all && std::any_of(fine_leaf_.begin(), fine_leaf_.end(), [](int leaf) { return leaf < 0; })) {
        fine_leaf_.clear();
        return false;
    }
    const std::vector<int>& slots = ghost_cells_.slots;
    for (size_t g = 0; g < slots.size(); g += 9) {
        const int leaf = fine_leaf_[static_cast<size_t>(slots[g])];
        if (leaf < 0) continue;
        ghost_leaf_mask_[static_cast<size_t>(leaf)] = 1;
        for (size_t q = g + 1; q < g + 9; ++q) {
            if (slots[q] < 0) continue;
            const int read = fine_leaf_[static_cast<size_t>(slots[q])];
            if (read >= 0) {
                ghost_reads_leaf_.push_back({leaf, read});
            } else {
                ghost_incomplete_.resize(static_cast<size_t>(nleaf_), 0);
                ghost_incomplete_[static_cast<size_t>(leaf)] = 1;
            }
        }
    }
    return true;
}

bool near_body_surface(const ImmersedBoundary& body, const CellMesh& m, int level, int i, int j, int k, double reach) {
    const int M = m.max_level;
    const double dx = m.dx(level), dy = m.dy(level), dz = m.dz(level);
    const double x = (i + 0.5) * dx + m.x0, y = (j + 0.5) * dy + m.y0, z = (k + 0.5) * dz + m.z0;
    double wx, wy, wz, nx, ny, nz;
    body.closest_wall_point3(x, y, z, wx, wy, wz, nx, ny, nz);
    const double d = std::sqrt((x - wx) * (x - wx) + (y - wy) * (y - wy) + (z - wz) * (z - wz));
    if (level == M) return d <= reach;
    // the finest centres inside lie within (half diagonal of the cell - half diagonal of a finest cell) of its centre
    const double span = 0.5 * std::sqrt(dx * dx + dy * dy + dz * dz) -
                        0.5 * std::sqrt(m.dx(M) * m.dx(M) + m.dy(M) * m.dy(M) + m.dz(M) * m.dz(M));
    if (d - span > reach) return false;
    for (int q = 0; q < 8; ++q)
        if (near_body_surface(body, m, level + 1, 2 * i + (q & 1), 2 * j + ((q >> 1) & 1), 2 * k + ((q >> 2) & 1), reach)) return true;
    return false;
}

bool CellFluxEngine::ghost_band_violated(const CellMesh& m) {
    if (!has_body()) return false;
    moving_geometry(m);   // (the geometry at the present pose, if no build has made it since the body changed)
    const int M = m.max_level;
    // (the cut-cell wall reads up to 6.06 finest widths from the surface: its band is seven wide)
    const double reach = (cut_wall() ? 7.0 : 6.0) * std::max({m.dx(M), m.dy(M), m.dz(M)});
    for (int c = 0; c < m.num_leaves(); ++c)
        if (m.level[static_cast<size_t>(c)] < M && near_body_surface(*ibm_geo_, m, m.level[static_cast<size_t>(c)], m.ci[static_cast<size_t>(c)], m.cj[static_cast<size_t>(c)], m.ck[static_cast<size_t>(c)], reach))
            return true;
    return false;
}

void CellFluxEngine::map_ghost_cells_3d(const CellMesh& m, const CellMesh* whole) {
    // The ghost table on octree leaves: the table of the uniform finest level built sparsely
    // from the solid finest leaves, active when it is that table bit for bit and every cell it reads is a finest leaf.
    const int M = m.max_level, NX = m.nx_at(M), NY = m.ny_at(M), NZ = m.nz_at(M);
    const double hf[3] = {m.dx(M), m.dy(M), m.dz(M)};
    const ImmersedBoundary& geo = *ibm_geo_;
    // 1) no coarser leaf near the surface: a ghost cell (solid, a fluid cell within two finest cells) or a cell its image point reads
    // could lie in it. Every cell the wall reads has its centre within 6 finest widths of the wall (a ghost cell within 2 sqrt 3, an
    // image point at most 4 cells out and its interpolation cells within sqrt 3 of it): a coarser leaf must hold no finest cell whose
    // centre is that near (near_body_surface, the rule of the body band with margin 6).
    // A rank's share (the readiness a collective fact of the whole mesh, given as `ghost_whole_ready_`, or looked up in `whole`) keeps
    // the table entries of the leaves it has; a ghost leaf whose image leaves it lacks is marked incomplete (as in 2-D).
    const bool known = ghost_whole_ready_ >= 0, part = known || whole;
    const bool same_body = incremental_ && ghost_source_.body == ibm_geo_;
    const bool was_clear = same_body && ghost_clear_;
    ghost_clear_ = false;
    if (known && ghost_whole_ready_ == 0) return;   // not (yet) refined: the wall is not ready
    if (!known) {
        const CellMesh& all = whole ? *whole : m;
        const double reach = 6.0 * std::max({hf[0], hf[1], hf[2]});
        const auto near = [&](int c) { return near_body_surface(geo, all, all.level[c], all.ci[c], all.cj[c], all.ck[c], reach); };
        const bool kept = was_clear && !whole;   // (the leaves of the last build were tested: the new ones are left)
        const int coarse = all.level_begin[M];
        if (kept) {
            int close = 0;
#pragma omp parallel for schedule(static) reduction(+ : close) if (coarse >= kOmpMinWork)
            for (int c = 0; c < coarse; ++c)
                if (m.prev_leaf[static_cast<size_t>(c)] < 0 && near(c)) ++close;
            if (close) return;
        } else {
            for (int c = 0; c < coarse; ++c)
                if (near(c)) return;   // not (yet) refined: the wall is not ready
        }
        ghost_clear_ = !whole;
    }
    // 2) the table from the solid finest leaves, in cell order of the finest level
    if (static_cast<long long>(NX) * NY * NZ > 2147483647LL) return;
    std::vector<int> cand;
    for (int c = m.level_begin[M]; c < m.level_begin[M + 1]; ++c)
        if (solid_[c]) cand.push_back((m.ck[c] * NY + m.cj[c]) * NX + m.ci[c]);
    parallel_sort(cand);
    GhostSource src{ibm_geo_, {NX, NY, NZ}, phys_.ibm_slip, std::move(cand)};
    if (!(same_body && ghost_ib_ && src.cells == ghost_source_.cells && src.slip == ghost_source_.slip && src.solid == ghost_source_.solid)) {
        const Mesh fine = generate_cartesian_mesh_3d(m.Lx, m.Ly, m.Lz, NX, NY, NZ, m.x0, m.y0, m.z0);
        auto ib = std::make_shared<ImmersedBoundary>(geo);
        ib->enable_ghost_cells_sparse(fine, phys_.ibm_slip, false, src.solid);
        ghost_ib_ = ib;
    }
    ghost_source_ = std::move(src);
    // 3) every cell the wall reads is a finest leaf (a rank's share does not hold every leaf)
    find_ghost_cells();
    ghost_ready_ = take_ghost_leaves(m, !part);
}

const std::vector<int>& CellFluxEngine::ghost_leaves() const {
    if (ghost_cells_.table != ghost_ib_->ghost_table() || fine_leaf_.size() != ghost_cells_.cells.size()) throw std::logic_error("CellFluxEngine: the leaves of the ghost table are not known");
    if (ghost_slots_of_ != ghost_ib_->ghost_table()) {
        ghost_slots_ = ghost_cells_.slots;
        for (int& c : ghost_slots_)
            if (c >= 0) c = fine_leaf_[static_cast<size_t>(c)];
        ghost_slots_of_ = ghost_ib_->ghost_table();
    }
    return ghost_slots_;
}

std::vector<unsigned char> CellFluxEngine::body_marks() const {
    std::vector<unsigned char> mark(static_cast<size_t>(nleaf_));
#pragma omp parallel for schedule(static) if (nleaf_ >= kOmpMinWork)
    for (int c = 0; c < nleaf_; ++c) mark[static_cast<size_t>(c)] = static_cast<unsigned char>((solid_[static_cast<size_t>(c)] ? 1 : 0) + (inside_body(c) ? 2 : 0));
    return mark;
}

void CellFluxEngine::fill_ghost_leaves(const Field& U, Field& out, const std::vector<char>* only) const {
    // the ghost leaves (of `only`, if given) from the fluid leaves their image points read; the same bits as ImmersedBoundary::apply_forcing
    // In a rank's partial mesh fine_leaf_ holds only the kept leaves: a cell that is not there is not filled (the first function),
    // and one read as an image point is NaN (as the state of a leaf outside the halo is in a replicated run with poisoned halos)
    static const State nan_state = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::quiet_NaN()};
    if (ghost_cells_.table != ghost_ib_->ghost_table() || fine_leaf_.size() != ghost_cells_.cells.size()) throw std::logic_error("CellFluxEngine: the leaves of the ghost table are not known");
    if (!(cut_moving() && static_cast<bool>(cut_allgather))) {
        ghost_ib_->fill_ghost_cells(ghost_leaves(), U, nan_state, only, out, eos_);
        return;
    }
    // A moving cut-cell wall on several ranks: the table follows the body every finest substep, the halo lists do not; the cells the table
    // reads come from their owners (every rank calls this together) and each rank fills the ghost leaves it holds.
    std::unordered_map<int, State> got;
    std::vector<double> mine, all;
    const auto leaf_of = [&](int fc) {
        const int k = ghost_cells_.place(fc);
        return k < 0 ? -1 : fine_leaf_[static_cast<size_t>(k)];
    };
    for (size_t k = 0; k < fine_leaf_.size(); ++k) {
        const int leaf = fine_leaf_[k], fc = ghost_cells_.cells[k];
        if (leaf < 0 || (!owned_mask_.empty() && !owned_mask_[static_cast<size_t>(leaf)])) continue;
        const State& u = U[static_cast<size_t>(leaf)];
        mine.push_back(static_cast<double>(fc));
        mine.insert(mine.end(), u.begin(), u.end());
    }
    cut_allgather(mine, all);
    for (size_t k = 0; k + 6 <= all.size(); k += 6) {
        State u;
        for (int q = 0; q < kNVar; ++q) u[static_cast<size_t>(q)] = all[k + 1 + static_cast<size_t>(q)];
        got[static_cast<int>(all[k])] = u;
    }
    ghost_ib_->fill_ghost_cells(
        [&](int fc) {
            const int leaf = leaf_of(fc);
            return leaf >= 0 && only && !(*only)[static_cast<size_t>(leaf)] ? -1 : leaf;
        },
        [&](int fc) -> const State& {
            const auto g = got.find(fc);
            return g == got.end() ? nan_state : g->second;
        },
        out, eos_);
}

void CellFluxEngine::prepare(const CellMesh& m, const Field& U, int level, const std::vector<int>* need) {
    if (has_body() && !(forced_in_place && level >= 0)) {
        if (level < 0)
            force_all(m, U);
        else
            force_level(m, U, level);
        us_ = &forced_;
    } else {
        us_ = &U;
    }
    if (phys_.sst) sst_divide(m, level);
    Vc_.resize(vroot_.size() + interp_.size());
    Wint_.resize(interp_.size());
    // The virtual cells the pass reads. Those of a level's own size (its stencils and gradients) and of the size below it (round the coarse
    // leaves across its coarse-fine faces); an interpolated one reads the means round its coarse leaf, one size larger still. The keys
    // are sorted by level, so these are ranges of the two kinds; the full residual (level < 0) takes every one.
    int v0 = 0, v1 = static_cast<int>(vroot_.size()), i0 = 0, i1 = static_cast<int>(interp_.size());
    if (level >= 0) {
        const auto from = [](const auto& keys, int l) {
            return static_cast<int>(std::lower_bound(keys.begin(), keys.end(), l, [](const auto& key, int v) { return key[0] < v; }) - keys.begin());
        };
        v0 = from(vkey_, level - 2);
        v1 = from(vkey_, level + 1);
        i0 = from(ikey_, level - 1);
        i1 = from(ikey_, level + 1);
        static const bool poison = switch_on("FENICE_CHECK_HALO");
        if (poison) {   // a read of any other one shows
            const State nan = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
            std::fill(Vc_.begin(), Vc_.end(), nan);
            std::fill(Wint_.begin(), Wint_.end(), nan);
            std::fill(W_.begin(), W_.end(), nan);
        }
    }
#pragma omp parallel for schedule(static) if (v1 - v0 >= kOmpMinCellWork)
    for (int v = v0; v < v1; ++v) Vc_[static_cast<size_t>(v)] = eval(*us_, vroot_[static_cast<size_t>(v)]);
    double u_target[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // mass-flow inlets: the ghost of a coarse leaf on such a side
    if (i1 > i0 && muscl_ && bc_.params().boundary_order == 2) side_averages(m, u_target);
    eval_interp(m, u_target, i0, i1);
    if (phys_.sst) sst_virtuals(m, v0, v1, i0, i1);
    if (muscl_) {
        if (level < 0)
            refresh_all(nleaf_);
        else
            refresh_some(nleaf_, need ? *need : need_[static_cast<size_t>(level)]);
    }
}

bool CellFluxEngine::mirror_side(int side) const {
    if (bc_.type(static_cast<Face>(side)) != BCType::Wall) return false;
    const double g[3] = {phys_.body ? phys_.body->gx : 0.0, phys_.body ? phys_.body->gy : 0.0, phys_.body ? phys_.body->gz : 0.0};
    return g[side / 2] == 0.0;
}

bool CellFluxEngine::jump_quadratic(const CellMesh& m, int C, JumpQuad& q) const {
    const int lc = m.level[static_cast<size_t>(C)];
    const auto leaf_of_level = [&](int code) { return code >= 0 && code < nleaf_ && m.level[static_cast<size_t>(code)] == lc; };
    // a cell of C's size: a leaf of its level or the mean of finer leaves (not an injected coarser leaf, not a side)
    const auto valid = [&](int code) { return leaf_of_level(code) || (code >= nleaf_ && code < nleaf_ + static_cast<int>(vroot_.size())); };
    const FourthEos eos4{eos_.gamma - 1.0, eos_.type == EOS::Type::IdealGas ? 0.0 : eos_.gamma * eos_.p_inf};
    const auto take = [&](const State& v) {
        for (int k = 0; k < kNVar; ++k) {
            q.lo[k] = std::min(q.lo[k], v[k]);
            q.hi[k] = std::max(q.hi[k], v[k]);
        }
        const double pv = eos4.pressure(v);
        q.plo = std::min(q.plo, pv);
        q.phi = std::max(q.phi, pv);
    };
    const auto raw = [&](int c, int side) { return nbr_raw_[static_cast<size_t>(ns_) * static_cast<size_t>(c) + static_cast<size_t>(side)]; };
    bool image[3][2] = {};   // beyond this side of C lies its mirror image
    const auto mirrored = [](State u, int a) {
        u[kMom[a]] = -u[kMom[a]];
        return u;
    };
    q.u0 = (*us_)[static_cast<size_t>(C)];
    q.lo = q.hi = q.u0;
    q.plo = q.phi = eos4.pressure(q.u0);
    for (int a = 0; a < 3; ++a) q.a1[a] = q.a2[a] = q.cr[a] = State{};
    for (int a = 0; a < dim_; ++a) {
        const int cb = raw(C, 2 * a), cf = raw(C, 2 * a + 1);
        image[a][0] = cb == -1 && mirror_side(2 * a);
        image[a][1] = cf == -1 && mirror_side(2 * a + 1);
        if (!(image[a][0] || valid(cb)) || !(image[a][1] || valid(cf))) return false;
        const State ub = image[a][0] ? mirrored(q.u0, a) : cell_state(cb), uf = image[a][1] ? mirrored(q.u0, a) : cell_state(cf);
        take(ub);
        take(uf);
        for (int k = 0; k < kNVar; ++k) {
            q.a1[a][k] = 0.5 * (uf[k] - ub[k]);
            q.a2[a][k] = 0.5 * (uf[k] - 2.0 * q.u0[k] + ub[k]);
        }
        // A refined neighbour supplies two half-width averages along this axis. Match their difference
        // as well as the three whole-cell averages. For x^3 the difference exceeds the quadratic's by
        // 15/16, and the right half of C needs -9/32. Since the halves use +/- a1/4, adjust a1 by
        // -6/5 times the discrepancy. The two corrections cancel in the coarse mean.
        if (fourth_flux && (cb >= nleaf_) != (cf >= nleaf_)) {
            const double sign = cf >= nleaf_ ? 1.0 : -1.0;
            const int root = vroot_[static_cast<size_t>(std::max(cb, cf) - nleaf_)];
            if (root >= 0 || root == kIncomplete) continue;
            const auto& ch = vnode_[static_cast<size_t>(-1 - root)];
            State halves[2] = {};
            for (int h = 0; h < nch_; ++h) {
                int off[3];
                child_offset(h, off);
                const State v = eval(*us_, ch[h]);
                for (int k = 0; k < kNVar; ++k) halves[off[a]][k] += v[k];
            }
            for (int k = 0; k < kNVar; ++k) {
                const double delta = (halves[1][k] - halves[0][k]) * (2.0 / nch_);
                q.a1[a][k] -= (6.0 / 5.0) * (delta - 0.5 * q.a1[a][k] - sign * q.a2[a][k]);
            }
        }
    }
    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int p = 0; p < (dim_ == 3 ? 3 : 1); ++p) {
        const int a = pairs[p][0], b = pairs[p][1];
        State d[2][2];
        for (int sa = 0; sa < 2; ++sa)
            for (int sb = 0; sb < 2; ++sb) {
                const int via_a = raw(C, 2 * a + sa), via_b = raw(C, 2 * b + sb);
                if (image[a][sa] || image[b][sb]) {
                    State u = image[a][sa] && image[b][sb] ? q.u0 : cell_state(image[a][sa] ? via_b : via_a);
                    if (image[a][sa]) u = mirrored(u, a);
                    d[sa][sb] = image[b][sb] ? mirrored(u, b) : u;
                    take(d[sa][sb]);
                    continue;
                }
                int e = leaf_of_level(via_b) ? raw(via_b, 2 * a + sa) : -1;
                if (!valid(e)) e = leaf_of_level(via_a) ? raw(via_a, 2 * b + sb) : -1;
                if (!valid(e)) return false;
                d[sa][sb] = cell_state(e);
                take(d[sa][sb]);
            }
        for (int k = 0; k < kNVar; ++k) q.cr[p][k] = 0.25 * ((d[1][1][k] - d[1][0][k]) - (d[0][1][k] - d[0][0][k]));
    }
    for (int k = 0; k < kNVar; ++k) {
        const double w = q.hi[k] - q.lo[k];
        q.lo[k] -= w;
        q.hi[k] += w;
    }
    const double pw = q.phi - q.plo;
    q.plo -= pw;
    q.phi += pw;
    return true;
}

State CellFluxEngine::quad_value(const JumpQuad& q, const double* x, double sub, int dim) {
    State v = q.u0;
    const double s2 = sub * sub / 12.0 - 1.0 / 12.0;
    for (int a = 0; a < dim; ++a)
        for (int k = 0; k < kNVar; ++k) v[k] += q.a1[a][k] * x[a] + q.a2[a][k] * (x[a] * x[a] + s2);
    for (int k = 0; k < kNVar; ++k) {
        v[k] += q.cr[0][k] * x[0] * x[1];
        if (dim == 3) v[k] += q.cr[1][k] * x[0] * x[2] + q.cr[2][k] * x[1] * x[2];
    }
    return v;
}

bool CellFluxEngine::quad_inside(const JumpQuad& q, const State& v) const {
    const FourthEos eos4{eos_.gamma - 1.0, eos_.type == EOS::Type::IdealGas ? 0.0 : eos_.gamma * eos_.p_inf};
    if (!eos4.positive(v)) return false;
    const double pv = eos4.pressure(v);
    if (!(pv >= q.plo && pv <= q.phi)) return false;
    for (int k = 0; k < kNVar; ++k)
        if (!(v[k] >= q.lo[k] && v[k] <= q.hi[k])) return false;
    return true;
}

void CellFluxEngine::eval_interp(const CellMesh& m, const double* u_target, int first, int last) {
    if (first >= last) return;
    const EOS& eos = eos_;
    const bool bo2 = bc_.params().boundary_order == 2;
    const Limiter lim = muscl_->limiter();
    const size_t nm = vroot_.size();
    // the quadratics of the coarse leaves these cells lie in, each once
    int c0 = nleaf_, c1 = -1;
    for (int k = first; k < last; ++k) {
        c0 = std::min(c0, interp_[static_cast<size_t>(k)].coarse);
        c1 = std::max(c1, interp_[static_cast<size_t>(k)].coarse);
    }
    static const bool poison = switch_on("FENICE_CHECK_HALO");
    if (poison) std::fill(jump_ok_.begin(), jump_ok_.end(), kStale);
    const int j0 = jump_slot_[static_cast<size_t>(c0)], j1 = jump_slot_[static_cast<size_t>(c1)] + 1;
#pragma omp parallel for schedule(static) if (j1 - j0 >= kOmpMinHeavyWork)
    for (int k = j0; k < j1; ++k) jump_ok_[static_cast<size_t>(k)] = jump_quadratic(m, jump_leaf_[static_cast<size_t>(k)], jump_[static_cast<size_t>(k)]);
    // (each virtual cell reads the state and writes its own two entries: the loop is independent, the bits do not depend on the threads)
#pragma omp parallel for schedule(static) if (last - first >= kOmpMinHeavyWork)
    for (int kk = first; kk < last; ++kk) {
        const size_t k = static_cast<size_t>(kk);
        const InterpVirtual& iv = interp_[k];
        const int C = iv.coarse;
        const size_t slot = static_cast<size_t>(jump_slot_[static_cast<size_t>(C)]);
        if (jump_ok_[slot]) {   // the average of the coarse leaf's quadratic over the fine cell that would sit there, where it has one in range
            const JumpQuad& jq = jump_[slot];
            double x[3] = {0.0, 0.0, 0.0};
            x[iv.axis] = iv.dn;
            x[transverse1(iv.axis)] = iv.dt;
            if (dim_ == 3) x[transverse2(iv.axis)] = iv.dt2;
            const State u = quad_value(jq, x, 0.5, dim_);
            if (quad_inside(jq, u)) {
                Vc_[nm + k] = u;
                Wint_[k] = eos.cons_to_prim(u);
                continue;
            }
        }
        const State Wc = eos.cons_to_prim((*us_)[C]);
        // a side of the coarse leaf on a physical boundary: its own state (first order), or with boundary_order = 2 its ghost layer
        const auto prim_at = [&](int code, int side) {
            if (code >= 0) return eos.cons_to_prim(cell_state(code));
            const Face fs = static_cast<Face>(side);
            if (bo2 && bc_.type(fs) != BCType::Periodic && bc_.type(fs) != BCType::NonReflecting)
                return eos.cons_to_prim(bc_.ghost_state(fs, (*us_)[C], u_target[side]));
            return Wc;
        };
        // limited slopes of the coarse leaf: along the normal, the first transverse axis and (3-D) the second one
        State sl3[3] = {};
        for (int pass = 0; pass < dim_; ++pass) {
            const int ax = pass == 0 ? iv.axis : (pass == 1 ? transverse1(iv.axis) : transverse2(iv.axis));
            const State Wb = prim_at(nbr_raw_[static_cast<size_t>(ns_) * C + 2 * ax], 2 * ax);
            const State Wf = prim_at(nbr_raw_[static_cast<size_t>(ns_) * C + 2 * ax + 1], 2 * ax + 1);
            State& sl = sl3[pass];
            for (int q = 0; q < kNVar; ++q) sl[q] = apply_limiter(lim, Wc[q] - Wb[q], Wf[q] - Wc[q]);
        }
        const State &sn = sl3[0], &st = sl3[1], &st2 = sl3[2];
        State w;
        if (dim_ == 2)
            for (int q = 0; q < kNVar; ++q) w[q] = Wc[q] + iv.dn * sn[q] + iv.dt * st[q];
        else
            for (int q = 0; q < kNVar; ++q) w[q] = Wc[q] + iv.dn * sn[q] + iv.dt * st[q] + iv.dt2 * st2[q];
        Wint_[k] = w;
        Vc_[nm + k] = eos.prim_to_cons(w);
    }
}

void CellFluxEngine::refresh_all(int N) {
    resize_work(W_, static_cast<size_t>(N) + vroot_.size() + interp_.size());
    const EOS& eos = eos_;
    const Field& U = *us_;
#pragma omp parallel for schedule(static) if (N >= kOmpMinCellWork)
    for (int c = 0; c < N; ++c) W_[c] = eos.cons_to_prim(U[c]);
    for (size_t v = 0; v < vroot_.size(); ++v) W_[N + v] = eos.cons_to_prim(Vc_[v]);
    for (size_t k = 0; k < interp_.size(); ++k) W_[N + vroot_.size() + k] = Wint_[k];
}

void CellFluxEngine::refresh_some(int N, const std::vector<int>& idx) {
    resize_work(W_, static_cast<size_t>(N) + vroot_.size() + interp_.size());
    const int nm = static_cast<int>(vroot_.size());
    const EOS& eos = eos_;
    const Field& U = *us_;
    const int n = static_cast<int>(idx.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int k = 0; k < n; ++k) {
        const int i = idx[k];
        W_[i] = i < N ? eos.cons_to_prim(U[i])
                      : (i < N + nm ? eos.cons_to_prim(Vc_[static_cast<size_t>(i - N)]) : Wint_[static_cast<size_t>(i - N - nm)]);
    }
}

void CellFluxEngine::side_averages(const CellMesh& m, double* u_target) {
    const BCParams& bp = bc_.params();
    const Field& U = *us_;
    for (int s = 0; s < 6; ++s) {
        u_target[s] = 0.0;
        if (avg_face_[s].empty()) continue;
        const Face side = static_cast<Face>(s);
        const auto beside = [&](size_t k) -> const State& {
            const CellFace& f = m.faces[avg_face_[s][k]];
            return U[f.left >= 0 ? f.left : f.right];
        };
        if (bc_.type(side) == BCType::NonReflecting) {
            outlet_mean_[s] = {};
            for (size_t k = 0; k < avg_face_[s].size(); ++k) outlet_mean_[s].add(bc_, side, beside(k), avg_weight_[s][k]);
            outlet_mean_[s].finish();
            continue;
        }
        double sum = 0.0, count = 0.0;
        for (size_t k = 0; k < avg_face_[s].size(); ++k) {
            sum += eos_.cons_to_prim(beside(k))[0] * avg_weight_[s][k];
            count += avg_weight_[s][k];
        }
        const double rho_avg = std::max(sum / count, 1e-5);
        u_target[s] = (bp.rho_in * bp.u_in) / rho_avg;
    }
}

}   // namespace fv
