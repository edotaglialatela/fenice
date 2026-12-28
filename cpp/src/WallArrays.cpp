#include "WallArrays.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "CutWall3Data.hpp"

namespace fv {

WallArrays3::WallArrays3(const CutWall3& wall) {
    const CutWall3::Cut3& C = wall.data();
    const CutWall3::Options& opt = wall.options();
    const CutGeometry3& g = C.g;
    const Mesh& m = wall.mesh();
    if (opt.moving || opt.slide || opt.equilibrium) throw std::invalid_argument("the wall of a moving body and wall models do not run on the graphics card");
    const size_t n = C.band.size(), nz = C.zone.size(), ns = C.srd.size();
    WallTable3& t = table;
    const auto make = [&](auto& p, size_t count) {   // an array of zeros
        using T = std::remove_const_t<std::remove_pointer_t<std::remove_reference_t<decltype(p)>>>;
        memory.emplace_back((count * sizeof(T) + 7) / 8 + 1, 0.0);
        T* const a = reinterpret_cast<T*>(memory.back().data());
        p = a;
        return a;
    };
    const auto at = [](size_t x, size_t count, size_t k) { return x * count + k; };
    cells = C.zone;
    band_of = C.band_of;
    t.zone = static_cast<int>(nz);
    t.bands = static_cast<int>(n);
    t.smalls = static_cast<int>(ns);
    t.viscous = opt.viscous;
    t.h = std::min({m.dx, m.dy, m.dz});
    t.volume = m.cell_volume();
    t.blend = opt.shock_blend;
    t.area[0] = m.dy * m.dz;
    t.area[1] = m.dx * m.dz;
    t.area[2] = m.dx * m.dy;
    for (const Band3& b : C.band) {
        t.wide = std::max(t.wide, b.n);
        t.wide_walls = std::max(t.wide_walls, b.nw);
    }
    const size_t wide = static_cast<size_t>(t.wide), walls = static_cast<size_t>(t.wide_walls);

    // the fits, the faces and the walls of the band cells
    {
        int *const cell = make(t.cell, n), *const fit_of = make(t.fit_of, n), *const count = make(t.neighbours, n), *const nb = make(t.neighbour, wide * n),
                   *const nw = make(t.walls, n), *const across = make(t.across, 6 * n), *const is_cut = make(t.is_cut, n);
        unsigned char *const mark = make(t.mark, wide * n), *const wall_mark = make(t.wall_mark, walls * n), *const kind = make(t.kind, n);
        double *const pull = make(t.pull, 3 * wide * n), *const inv = make(t.inv, 6 * n), *const invs = make(t.inv_scalar, 6 * n), *const invv = make(t.inv_velocity, 81 * n),
                      *const wn = make(t.wall_normal, 3 * walls * n), *const wd = make(t.wall_offset, 3 * walls * n), *const wv = make(t.wall_weight, walls * n),
                      *const wk = make(t.wall_bend, 6 * walls * n), *const quad = make(t.quad, opt.viscous ? 9 * wide * n : 0), *const self = make(t.quad_self, 9 * n),
                      *const M = make(t.moment, 6 * n), *const wet = make(t.wet, 6 * n), *const fd = make(t.face_offset, 18 * n), *const wdo = make(t.wall_point, 3 * n),
                      *const wall_vector = make(t.wall_vector, 3 * n), *const fluid = make(t.fluid, n), *const fluid_cut = make(t.fluid_cut, n), *const bound = make(t.bound, n),
                      *const bound_viscous = make(t.bound_viscous, n);
        for (size_t k = 0; k < n; ++k) {
            const Band3& b = C.band[k];
            const size_t slot = static_cast<size_t>(b.slot);
            const int master = C.link[slot];
            cell[k] = b.slot;
            fit_of[k] = master >= 0 ? C.band_of[static_cast<size_t>(master)] : static_cast<int>(k);
            count[k] = b.n;
            nw[k] = b.nw;
            kind[k] = static_cast<unsigned char>((b.walled ? 1 : 0) + (b.walled && b.quad ? 2 : 0));
            for (size_t e = 0; e < static_cast<size_t>(b.n); ++e) {
                nb[at(e, n, k)] = b.nb[e];
                mark[at(e, n, k)] = static_cast<unsigned char>((b.pr[e] ? 1 : 0) + (b.nf[e] ? 2 : 0));
                for (size_t a = 0; a < 3; ++a) pull[at(3 * e + a, n, k)] = b.w[e] * b.d[e][a];
                if (opt.viscous)
                    for (size_t p = 0; p < 9; ++p) quad[at(9 * e + p, n, k)] = b.qn[e][p];
            }
            for (size_t e = 0; e < static_cast<size_t>(b.nw); ++e) {
                wall_mark[at(e, n, k)] = b.wpr[e] ? 1 : 0;
                wv[at(e, n, k)] = b.wv[e];
                for (size_t a = 0; a < 3; ++a) {
                    wn[at(3 * e + a, n, k)] = b.wn[e][a];
                    wd[at(3 * e + a, n, k)] = b.wd[e][a];
                }
                for (size_t q = 0; q < 6; ++q) wk[at(6 * e + q, n, k)] = b.wk[e][q];
            }
            for (size_t q = 0; q < 6; ++q) {
                inv[at(q, n, k)] = b.inv[q];
                invs[at(q, n, k)] = b.invs[q];
                M[at(q, n, k)] = b.M[q];
                wet[at(q, n, k)] = b.fb[q];
                across[at(q, n, k)] = b.fn[q] >= 0 ? C.slot[static_cast<size_t>(b.fn[q])] : -1;
                if (b.fn[q] >= 0 && b.fb[q] > 0.0 && C.slot[static_cast<size_t>(b.fn[q])] < 0) throw std::logic_error("WallArrays3: a cell beside the band lies outside the zone");
                for (size_t a = 0; a < 3; ++a) fd[at(3 * q + a, n, k)] = b.fd[q][a];
            }
            for (size_t q = 0; q < 81; ++q) invv[at(q, n, k)] = b.invv[q];
            for (size_t q = 0; q < 9; ++q) self[at(q, n, k)] = b.qs[q];
            fluid[k] = C.alpha[slot];
            if (b.cutk < 0) continue;
            const size_t kc = static_cast<size_t>(b.cutk);
            is_cut[k] = 1;
            for (size_t a = 0; a < 3; ++a) {
                wdo[at(a, n, k)] = b.wdo[a];
                wall_vector[at(a, n, k)] = g.wall_vec[kc][a];
            }
            fluid_cut[k] = g.alpha[kc];
            bound[k] = g.root[kc] == b.cell && g.alpha[kc] < 1.0 ? g.alpha[kc] : 0.0;
            bound_viscous[k] = C.srd_of[slot] < 0 && master < 0 && C.lalpha[slot] < 1.0 ? C.lalpha[slot] : 0.0;
        }
    }

    {
        std::vector<char> skipped(static_cast<size_t>(m.num_faces()), opt.viscous ? 0 : 1);
        if (opt.viscous)
            for (const int f : wall.skipped_faces()) skipped[static_cast<size_t>(f)] = 1;
        parted.resize(6 * n);
        for (size_t k = 0; k < n; ++k)
            for (size_t q = 0; q < 6; ++q) parted[at(q, n, k)] = skipped[static_cast<size_t>(C.band[k].fg[q])];
    }

    // the viscous faces, in the order of CutWall3::viscous
    {
        std::vector<int> lower, upper, axis;
        std::vector<double> area;
        for (size_t k = 0; opt.viscous && k < n; ++k) {
            const Band3& b = C.band[k];
            for (int d = 0; d < 3; ++d) {
                const int sd = 2 * d + 1;
                if (!(b.fb[sd] > 0.0)) continue;
                int other = b.fk[sd];
                if (b.fn[sd] < 0) {
                    if (!(d == 2 && C.zper)) continue;
                    const int st = C.slot[static_cast<size_t>(m.cell(b.cell % m.nx, (b.cell / m.nx) % m.ny, 0))];
                    other = st < 0 ? -1 : C.band_of[static_cast<size_t>(st)];
                }
                if (other < 0) continue;
                const Band3& bb = C.band[static_cast<size_t>(other)];
                const int la = C.link[static_cast<size_t>(b.slot)], lb = C.link[static_cast<size_t>(bb.slot)];
                if (la == bb.slot || lb == b.slot || (la >= 0 && la == lb)) continue;   // inside one control volume
                lower.push_back(static_cast<int>(k));
                upper.push_back(other);
                axis.push_back(d);
                area.push_back(b.fb[sd] * t.area[d]);
            }
        }
        const size_t nf = lower.size();
        t.faces = static_cast<int>(nf);
        std::copy(lower.begin(), lower.end(), make(t.lower, nf));
        std::copy(upper.begin(), upper.end(), make(t.upper, nf));
        std::copy(axis.begin(), axis.end(), make(t.face_axis, nf));
        std::copy(area.begin(), area.end(), make(t.face_area, nf));
        int* const of = make(t.band_faces, 6 * n);
        std::fill(of, of + 6 * n, -1);
        std::vector<int> have(n, 0);
        const auto add = [&](int k, int code) { of[at(static_cast<size_t>(have[static_cast<size_t>(k)]++), n, static_cast<size_t>(k))] = code; };
        for (size_t f = 0; f < nf; ++f) {
            add(lower[f], static_cast<int>(2 * f));
            add(upper[f], static_cast<int>(2 * f + 1));
        }
    }

    // the link groups and the implicit terms
    {
        size_t longest = 0;
        for (const std::vector<int>& group : C.groups) longest = std::max(longest, group.size());
        t.group_size = static_cast<int>(longest);
        int* const of = make(t.group, longest * n);
        double *const volume = make(t.group_volume, longest * n), *const implicit_terms = make(t.implicit, 3 * n);
        std::fill(of, of + longest * n, -1);
        const auto band = [&](int c) {
            const int k = C.band_of[static_cast<size_t>(C.s(c))];
            if (k < 0) throw std::logic_error("WallArrays3: a linked cell outside the band");
            return static_cast<size_t>(k);
        };
        for (const std::vector<int>& group : C.groups)
            for (const int c : group)
                for (size_t e = 0; e < group.size(); ++e) {
                    of[at(e, n, band(c))] = static_cast<int>(band(group[e]));
                    volume[at(e, n, band(c))] = C.alpha[static_cast<size_t>(C.s(group[e]))] * t.volume;
                }
        for (const CutWall3::ImplicitCell& cell : wall.implicit_cells()) {
            implicit = true;
            for (size_t a = 0; a < 3; ++a) implicit_terms[at(a, n, band(cell.cell))] = cell.d[a];
        }
    }

    // the redistribution
    std::vector<char> read(nz, 0);
    {
        for (const Srd3& e : C.srd) {
            t.wide_members = std::max(t.wide_members, e.nm);
            t.wide_nearby = std::max(t.wide_nearby, e.nk);
        }
        const size_t wm = static_cast<size_t>(t.wide_members), wk = static_cast<size_t>(t.wide_nearby);
        int *const slot = make(t.small_cell, ns), *const members = make(t.members, ns), *const member = make(t.member, wm * ns), *const around = make(t.around, ns),
                   *const nearby = make(t.nearby, wk * ns);
        unsigned char *const mark = make(t.nearby_mark, wk * ns), *const sloped = make(t.sloped, ns);
        double *const share_self = make(t.share_self, ns), *const share = make(t.share, wm * ns), *const total = make(t.total, ns), *const d0 = make(t.self_offset, 3 * ns),
                      *const dm = make(t.member_offset, 3 * wm * ns), *const pull = make(t.nearby_pull, 3 * wk * ns), *const inv = make(t.inv_small, 6 * ns);
        for (size_t i = 0; i < ns; ++i) {
            const Srd3& e = C.srd[i];
            slot[i] = e.slot;
            read[static_cast<size_t>(e.slot)] = 1;
            members[i] = e.nm;
            around[i] = e.grad ? e.nk : 0;
            sloped[i] = e.grad ? 1 : 0;
            share_self[i] = C.srd_alpha[static_cast<size_t>(e.slot)] * C.lalpha[static_cast<size_t>(e.slot)] * t.volume;
            total[i] = e.vhat;
            for (size_t a = 0; a < 3; ++a) d0[at(a, ns, i)] = e.d0[a];
            for (size_t q = 0; q < 6; ++q) inv[at(q, ns, i)] = e.inv[q];
            for (size_t j = 0; j < static_cast<size_t>(e.nm); ++j) {
                const size_t c = static_cast<size_t>(e.mem[j]);
                read[c] = 1;
                member[at(j, ns, i)] = e.mem[j];
                share[at(j, ns, i)] = e.beta * C.lalpha[c] * t.volume / C.srd_count[c];
                for (size_t a = 0; a < 3; ++a) dm[at(3 * j + a, ns, i)] = e.dm[j][a];
            }
            for (size_t j = 0; e.grad && j < static_cast<size_t>(e.nk); ++j) {
                const int own = C.srd_of[static_cast<size_t>(e.k[j])];
                nearby[at(j, ns, i)] = own >= 0 ? -1 - own : e.k[j];
                if (own < 0) read[static_cast<size_t>(e.k[j])] = 1;
                mark[at(j, ns, i)] = static_cast<unsigned char>((e.kpr[j] ? 1 : 0) + (e.kf[j] ? 2 : 0));
                for (size_t a = 0; a < 3; ++a) pull[at(3 * j + a, ns, i)] = e.w[j] * e.d[j][a];
            }
        }
    }

    // the cells written after a stage
    {
        std::vector<int> list;
        for (size_t c = 0; c < nz; ++c)
            if (C.band_of[c] >= 0 || C.touched_slot[c] >= 0) list.push_back(static_cast<int>(c));
        const size_t w = list.size();
        t.writes = static_cast<int>(w);
        struct Share {
            int of, member;
        };
        std::vector<std::vector<Share>> shares(nz);   // of the touched cells, in the order of the neighbourhoods
        for (size_t i = 0; i < ns; ++i)
            for (int j = 0; j < C.srd[i].nm; ++j) shares[static_cast<size_t>(C.srd[i].mem[j])].push_back({static_cast<int>(i), j});
        size_t all = 0;
        for (const int c : list) all += shares[static_cast<size_t>(C.link[static_cast<size_t>(c)] >= 0 ? C.link[static_cast<size_t>(c)] : c)].size();
        t.shares = static_cast<int>(all);
        std::copy(list.begin(), list.end(), make(t.write, w));
        int *const source = make(t.source, w), *const own = make(t.own, w), *const begin = make(t.share_begin, w + 1), *const of = make(t.share_of, all);
        double *const keep = make(t.keep, w), *const weight = make(t.share_weight, all), *const offset = make(t.share_offset, 3 * all);
        unsigned char* const touched = make(t.touched, w);
        size_t e = 0;
        for (size_t i = 0; i < w; ++i) {
            const size_t c = static_cast<size_t>(list[i]);
            const size_t from = static_cast<size_t>(C.link[c] >= 0 ? C.link[c] : list[i]);
            source[i] = static_cast<int>(from);
            read[from] = 1;
            own[i] = C.srd_of[from];
            keep[i] = C.srd_alpha[from];
            touched[i] = C.touched_slot[from] >= 0 ? 1 : 0;
            begin[i] = static_cast<int>(e);
            for (const Share& s : shares[from]) {
                const Srd3& x = C.srd[static_cast<size_t>(s.of)];
                of[e] = s.of;
                weight[e] = x.beta / C.srd_count[from];
                for (size_t a = 0; a < 3; ++a) offset[at(a, all, e)] = x.dm[s.member][a];
                ++e;
            }
        }
        begin[w] = static_cast<int>(e);
    }
    for (size_t c = 0; c < nz; ++c)
        if (read[c] && C.band_of[c] < 0) outer.push_back(static_cast<int>(c));
}

WallTable3 WallArrays3::on(Device& d, void*& block, size_t& bytes) const {
    WallTable3 t = table;
    size_t need = 0;
    const auto size = [](auto* p, long long count) { return (static_cast<size_t>(count) * sizeof(*p) + 7) / 8 * 8; };
    t.each([&](auto& p, long long count) { need += size(p, count); });
    if (need > bytes || !block) {
        d.release(block);
        bytes = need + need / 4;
        block = d.allocate(bytes);
    }
    std::vector<char> all(need);
    size_t at = 0;
    t.each([&](auto& p, long long count) {
        using T = std::remove_cv_t<std::remove_pointer_t<std::remove_reference_t<decltype(p)>>>;
        if (count > 0) std::memcpy(all.data() + at, p, static_cast<size_t>(count) * sizeof(T));
        const size_t length = size(p, count);
        p = reinterpret_cast<const T*>(static_cast<char*>(block) + at);
        at += length;
    });
    d.upload(block, all.data(), need);
    return t;
}

}   // namespace fv
