#include "WallArrays.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <type_traits>

#include "CutWall3Data.hpp"

namespace fv {

namespace {
// Entry x of item k of `count` items.
size_t at(size_t x, size_t count, size_t k) { return x * count + k; }
}   // namespace

// An array of zeros for a table's pointer.
template <class P>
auto WallArrays::make(P& p, size_t count) {
    using T = std::remove_const_t<std::remove_pointer_t<P>>;
    memory.emplace_back((count * sizeof(T) + 7) / 8 + 1, 0.0);
    T* const a = reinterpret_cast<T*>(memory.back().data());
    p = a;
    return a;
}

void WallArrays::release_uploaded() {
    WallTable& t = table;
    const void* const keep[] = {t.cell, t.is_cut, t.wet};
    for (std::vector<double>& m : memory)
        if (std::find(std::begin(keep), std::end(keep), static_cast<const void*>(m.data())) == std::end(keep)) std::vector<double>().swap(m);
    t.each([&](auto& p, long long) {
        if (std::find(std::begin(keep), std::end(keep), static_cast<const void*>(p)) == std::end(keep)) p = nullptr;
    });
}

void WallArrays::links(const std::vector<std::vector<std::pair<int, double>>>& groups, const std::vector<std::pair<int, std::array<double, 3>>>& terms) {
    WallTable& t = table;
    const size_t n = static_cast<size_t>(t.bands);
    size_t longest = 0;
    for (const auto& group : groups) longest = std::max(longest, group.size());
    t.group_size = static_cast<int>(longest);
    int* const of = make(t.group, longest * n);
    double *const volume = make(t.group_volume, longest * n), *const implicit_terms = make(t.implicit, 3 * n);
    std::fill(of, of + longest * n, -1);
    const auto known = [](int band) {
        if (band < 0) throw std::logic_error("WallArrays: a linked cell outside the band");
        return static_cast<size_t>(band);
    };
    for (const auto& group : groups)
        for (const auto& c : group)
            for (size_t e = 0; e < group.size(); ++e) {
                of[at(e, n, known(c.first))] = static_cast<int>(known(group[e].first));
                volume[at(e, n, known(c.first))] = group[e].second;
            }
    for (const auto& cell : terms) {
        implicit = true;
        for (size_t a = 0; a < 3; ++a) implicit_terms[at(a, n, known(cell.first))] = cell.second[a];
    }
}

void WallArrays::written(const std::vector<int>& link, const std::vector<int>& own_of, const std::vector<double>& keep_of, const std::vector<int>& count,
                         const std::vector<char>& touched_of, const std::vector<Small>& small, std::vector<char> read) {
    WallTable& t = table;
    const size_t nz = cells.size();
    std::vector<int> list;
    for (size_t c = 0; c < nz; ++c)
        if (band_of[c] >= 0 || touched_of[c]) list.push_back(static_cast<int>(c));
    const size_t w = list.size();
    t.writes = static_cast<int>(w);
    std::vector<std::vector<std::pair<size_t, size_t>>> shares(nz);   // of the touched cells, in the order of the neighbourhoods
    for (size_t i = 0; i < small.size(); ++i)
        for (size_t j = 0; j < small[i].member.size(); ++j) shares[static_cast<size_t>(small[i].member[j])].push_back({i, j});
    const auto source_of = [&](int c) { return static_cast<size_t>(link[static_cast<size_t>(c)] >= 0 ? link[static_cast<size_t>(c)] : c); };
    size_t all = 0;
    for (const int c : list) all += shares[source_of(c)].size();
    t.shares = static_cast<int>(all);
    std::copy(list.begin(), list.end(), make(t.write, w));
    int *const source = make(t.source, w), *const own = make(t.own, w), *const begin = make(t.share_begin, w + 1), *const of = make(t.share_of, all);
    double *const keep = make(t.keep, w), *const weight = make(t.share_weight, all), *const offset = make(t.share_offset, 3 * all);
    unsigned char *const touched = make(t.touched, w), *const mirror = make(t.share_mark, all);
    size_t e = 0;
    for (size_t i = 0; i < w; ++i) {
        const size_t from = source_of(list[i]);
        source[i] = static_cast<int>(from);
        read[from] = 1;
        own[i] = own_of[from];
        keep[i] = keep_of[from];
        touched[i] = touched_of[from] ? 1 : 0;
        if (touched_of[static_cast<size_t>(list[i])] && from != static_cast<size_t>(list[i])) throw std::logic_error("WallArrays: the redistribution changes a linked sliver");
        begin[i] = static_cast<int>(e);
        for (const auto& s : shares[from]) {
            of[e] = static_cast<int>(s.first);
            weight[e] = small[s.first].beta / count[from];
            for (size_t a = 0; a < 3; ++a) offset[at(a, all, e)] = small[s.first].offset[s.second][a];
            mirror[e] = small[s.first].mirror[s.second];
            ++e;
        }
    }
    begin[w] = static_cast<int>(e);
    for (size_t c = 0; c < nz; ++c)
        if (read[c] && band_of[c] < 0) outer.push_back(static_cast<int>(c));
}

WallArrays::WallArrays(const CutWall3& wall) {
    const CutWall3::Cut3& C = wall.data();
    const CutWall3::Options& opt = wall.options();
    const CutGeometry3& g = C.g;
    const Mesh& m = wall.mesh();
    if (opt.moving || opt.equilibrium) throw std::invalid_argument("the wall of a moving body and the wall model of the resolved scales do not run on the graphics card");
    for (int s = 0; s < 6; ++s) given[s] = wall.gives_side(s);
    for (int s = 0; s < 2; ++s) table.road[s] = opt.road[2 + s];
    const size_t n = C.band.size(), nz = C.zone.size(), ns = C.srd.size();
    WallTable& t = table;
    cells = C.zone;
    band_of = C.band_of;
    t.dim = 3;
    t.zone = static_cast<int>(nz);
    t.bands = static_cast<int>(n);
    t.smalls = static_cast<int>(ns);
    t.viscous = opt.viscous;
    t.wall_law = opt.slide;
    t.no_slip = opt.viscous && !opt.slide;
    t.h = std::min({m.dx, m.dy, m.dz});
    t.volume = m.cell_volume();
    t.blend = opt.shock_blend;
    t.side[0] = m.dx;
    t.side[1] = m.dy;
    t.side[2] = m.dz;
    t.area[0] = m.dy * m.dz;
    t.area[1] = m.dx * m.dz;
    t.area[2] = m.dx * m.dy;
    for (const Band3& b : C.band) {
        t.wide = std::max(t.wide, b.n);
        t.wide_walls = std::max(t.wide_walls, b.nw);
        t.quadratic = t.quadratic || (b.walled && b.quad);
    }
    t.cuts = static_cast<int>(g.cut.size());
    const size_t wide = static_cast<size_t>(t.wide), walls = static_cast<size_t>(t.wide_walls), cuts = g.cut.size();

    // the fits, the faces and the walls of the band cells
    {
        int* const wall_at = make(t.wall, walls * n);
        int *const cell = make(t.cell, n), *const fit_of = make(t.fit_of, n), *const count = make(t.neighbours, n), *const nb = make(t.neighbour, wide * n),
                   *const nw = make(t.walls, n), *const across = make(t.across, 6 * n), *const is_cut = make(t.is_cut, n);
        unsigned char *const mark = make(t.mark, wide * n), *const wall_mark = make(t.wall_mark, walls * n), *const kind = make(t.kind, n);
        unsigned char *const step = make(t.step, wide * n), *const wall_step = make(t.wall_step, walls * n);
        double *const weight = make(t.weight, wide * n), *const position = make(t.position, 3 * nz), *const place = make(t.wall_place, 3 * cuts);
        make(t.pull, 0);
        make(t.wall_offset, 0);
        double *const inv = make(t.inv, 6 * n), *const invs = make(t.inv_scalar, 6 * n), *const invv = make(t.inv_velocity, 81 * n),
                      *const wn = make(t.wall_normal, 3 * cuts), *const wv = make(t.wall_weight, walls * n),
                      *const wk = make(t.wall_bend, t.no_slip ? 0 : 6 * cuts), *const quad = make(t.quad, t.quadratic ? 9 * wide * n : 0), *const self = make(t.quad_self, t.quadratic ? 9 * n : 0),
                      *const M = make(t.moment, 6 * n), *const wet = make(t.wet, 6 * n), *const fd = make(t.face_offset, 18 * n), *const wdo = make(t.wall_point, 3 * n),
                      *const wall_vector = make(t.wall_vector, 3 * n), *const fluid = make(t.fluid, n), *const fluid_cut = make(t.fluid_cut, n), *const bound = make(t.bound, n),
                      *const bound_viscous = make(t.bound_viscous, n);
        const size_t laws = opt.slide ? n : 0;
        double* const sample_height = make(t.sample_height, laws);
        unsigned char* const sample_mark = make(t.sample_mark, laws);
        sample.assign(laws, -1);
        double* const beyond = make(t.quad_road, t.quadratic && (t.road[0] || t.road[1]) ? 9 * n : 0);
        band_of_cut.assign(g.alpha.size(), -1);
        for (size_t kc = 0; kc < cuts; ++kc) {
            const std::array<double, 3>& v = g.wall_vec[kc];
            const double L = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            for (size_t a = 0; a < 3 && L > 0.0; ++a) wn[at(a, cuts, kc)] = -v[a] / L;   // (as CutWall3::setup has it; without area no fit reads it)
            for (size_t q = 0; q < 6 && !t.no_slip; ++q) wk[at(q, cuts, kc)] = C.bend[kc][q];
            const int c = g.cut[kc];
            const double centre[3] = {m.xc(c % m.nx + g.i0), m.yc((c / m.nx) % m.ny + g.j0), m.zc(c / (m.nx * m.ny) + g.k0)};
            for (size_t a = 0; a < 3; ++a) place[3 * kc + a] = g.wall_mid[kc][a] - centre[a];
        }
        for (size_t z = 0; z < nz; ++z)
            for (size_t a = 0; a < 3; ++a) position[3 * z + a] = C.rel[z][a];
        // whether the kernels make the offset `d` of a fit from these tables, to the last bit (fit_offset of WallKernels.inl)
        const auto check = [&](const double* from, int which, int steps, int slot, const double* d) {
            for (int a = 0; a < 3; ++a) {
                const double r = from[3 * static_cast<size_t>(which) + static_cast<size_t>(a)], own = C.rel[static_cast<size_t>(slot)][static_cast<size_t>(a)];
                if (((steps >> (5 + a) & 1 && a > 0 ? -r : r) - own) + ((steps >> 2 * a & 3) - 1) * t.side[a] != d[a]) throw std::logic_error("WallArrays: an offset of a fit is not the one of its cells");
            }
        };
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
                mark[at(e, n, k)] = static_cast<unsigned char>((b.pr[e] ? 1 : 0) + 2 * b.nf[e]);
                step[at(e, n, k)] = b.ns[e];
                weight[at(e, n, k)] = b.w[e];
                check(position, b.nb[e], b.ns[e], b.slot, b.d[e]);
                if (t.quadratic)
                    for (size_t p = 0; p < 9; ++p) quad[at(9 * e + p, n, k)] = C.quad[k].qn[e][p];
            }
            for (size_t e = 0; e < static_cast<size_t>(b.nw); ++e) {
                wall_mark[at(e, n, k)] = static_cast<unsigned char>((b.wpr[e] ? 1 : 0) + 2 * ((b.wr[e] ? kRoad : 0) + b.wm[e]));
                wall_at[at(e, n, k)] = b.wc[e];
                wv[at(e, n, k)] = b.wv[e];
                wall_step[at(e, n, k)] = b.ws[e];
                check(place, b.wc[e], b.ws[e], b.slot, b.wd[e]);
            }
            for (size_t q = 0; q < 6; ++q) {
                inv[at(q, n, k)] = b.inv[q];
                invs[at(q, n, k)] = b.invs[q];
                M[at(q, n, k)] = b.M[q];
                wet[at(q, n, k)] = b.fb[q];
                across[at(q, n, k)] = b.fn[q] >= 0 ? C.slot[static_cast<size_t>(b.fn[q])] : -1;
                if (b.fn[q] >= 0 && b.fb[q] > 0.0 && C.slot[static_cast<size_t>(b.fn[q])] < 0) throw std::logic_error("WallArrays: a cell beside the band lies outside the zone");
                for (size_t a = 0; a < 3; ++a) fd[at(3 * q + a, n, k)] = b.fd[q][a];
            }
            for (size_t q = 0; q < 81; ++q) invv[at(q, n, k)] = b.invv[q];
            for (size_t q = 0; q < 9 && t.quadratic; ++q) self[at(q, n, k)] = C.quad[k].qs[q];
            for (size_t q = 0; q < 9 && t.quadratic && (t.road[0] || t.road[1]); ++q) beyond[at(q, n, k)] = C.quad[k].qr[q];
            fluid[k] = C.alpha[slot];
            if (b.cutk < 0) continue;
            const size_t kc = static_cast<size_t>(b.cutk);
            is_cut[k] = 1;
            for (size_t a = 0; a < 3; ++a) {
                wdo[at(a, n, k)] = b.wdo[a];
                wall_vector[at(a, n, k)] = g.wall_vec[kc][a];
            }
            fluid_cut[k] = g.alpha[kc];
            band_of_cut[kc] = static_cast<int>(k);
            if (laws > 0) {
                const std::pair<int, double>& s = wall.samples()[kc];
                sample[k] = s.first;
                sample_height[k] = s.second;
                sample_mark[k] = wall.sample_mirror(b.cutk);
            }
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

    // the viscous faces, in the order of CutWall3::viscous (`all`: a band cell adds its faces in that order); in the table those on a plane of symmetry come last
    {
        struct Face {
            int lower, upper, axis;
            double area;
        };
        std::vector<Face> all;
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
                all.push_back({static_cast<int>(k), other, d, b.fb[sd] * t.area[d]});
            }
            for (int sd = 0; sd < 6; ++sd)
                if (b.fn[sd] < 0 && opt.mirror[sd] && !(opt.slide && opt.road[sd]) && b.fb[sd] > 0.0)   // (CutWall3::mirrored)
                    all.push_back({sd % 2 ? static_cast<int>(k) : -1, sd % 2 ? -1 : static_cast<int>(k), sd / 2, b.fb[sd] * t.area[sd / 2]});
        }
        const size_t nf = all.size();
        const auto pair = [](const Face& f) { return f.lower >= 0 && f.upper >= 0; };
        t.faces = static_cast<int>(nf);
        t.pairs = static_cast<int>(std::count_if(all.begin(), all.end(), pair));
        int *const lower = make(t.lower, nf), *const upper = make(t.upper, nf), *const axis = make(t.face_axis, nf);
        double* const area = make(t.face_area, nf);
        int* const of = make(t.band_faces, 6 * n);
        std::fill(of, of + 6 * n, -1);
        std::vector<int> have(n, 0);
        const auto add = [&](int k, int code) { of[at(static_cast<size_t>(have[static_cast<size_t>(k)]++), n, static_cast<size_t>(k))] = code; };
        int next[2] = {0, t.pairs};
        for (const Face& face : all) {
            const int f = next[pair(face) ? 0 : 1]++;
            lower[f] = face.lower;
            upper[f] = face.upper;
            axis[f] = face.axis;
            area[f] = face.area;
            if (face.lower >= 0) add(face.lower, 2 * f);
            if (face.upper >= 0) add(face.upper, 2 * f + 1);
        }
    }

    {
        const auto band = [&](int c) { return C.band_of[static_cast<size_t>(C.s(c))]; };
        std::vector<std::vector<std::pair<int, double>>> groups;
        for (const std::vector<int>& group : C.groups) {
            groups.emplace_back();
            for (const int c : group) groups.back().push_back({band(c), C.alpha[static_cast<size_t>(C.s(c))] * t.volume});
        }
        std::vector<std::pair<int, std::array<double, 3>>> terms;
        for (const CutWall3::ImplicitCell& cell : wall.implicit_cells()) terms.push_back({band(cell.cell), {cell.d[0], cell.d[1], cell.d[2]}});
        links(groups, terms);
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
        unsigned char *const mark = make(t.nearby_mark, wk * ns), *const sloped = make(t.sloped, ns), *const mirror = make(t.member_mark, wm * ns);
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
                mirror[at(j, ns, i)] = e.mf[j];
                share[at(j, ns, i)] = e.beta * C.lalpha[c] * t.volume / C.srd_count[c];
                for (size_t a = 0; a < 3; ++a) dm[at(3 * j + a, ns, i)] = e.dm[j][a];
            }
            for (size_t j = 0; e.grad && j < static_cast<size_t>(e.nk); ++j) {
                const int own = C.srd_of[static_cast<size_t>(e.k[j])];
                nearby[at(j, ns, i)] = own >= 0 ? -1 - own : e.k[j];
                if (own < 0) read[static_cast<size_t>(e.k[j])] = 1;
                mark[at(j, ns, i)] = static_cast<unsigned char>((e.kpr[j] ? 1 : 0) + 2 * e.kf[j]);
                for (size_t a = 0; a < 3; ++a) pull[at(3 * j + a, ns, i)] = e.w[j] * e.d[j][a];
            }
        }
    }

    std::vector<Small> small(ns);
    for (size_t i = 0; i < ns; ++i) {
        const Srd3& e = C.srd[i];
        small[i].beta = e.beta;
        for (int j = 0; j < e.nm; ++j) {
            small[i].member.push_back(e.mem[j]);
            small[i].offset.push_back({e.dm[j][0], e.dm[j][1], e.dm[j][2]});
            small[i].mirror.push_back(e.mf[j]);
        }
    }
    std::vector<char> touched(nz);
    for (size_t c = 0; c < nz; ++c) touched[c] = C.touched_slot[c] >= 0 ? 1 : 0;
    written(C.link, C.srd_of, C.srd_alpha, C.srd_count, touched, small, std::move(read));
}

WallArrays::WallArrays(const CutWall2& wall) {
    const CutGeometry& g = *wall.g_;
    const Mesh& m = wall.m_;
    const CutWall2::Options& opt = wall.opt_;
    if (opt.moving || opt.slide) throw std::invalid_argument("the wall of a moving body and wall models do not run on the graphics card");
    cells = wall.zone_;
    const size_t n = wall.band_.size(), nz = cells.size(), ns = wall.srd_.size(), window = static_cast<size_t>(m.num_cells());
    WallTable& t = table;
    const double area = m.cell_area();
    const auto cell_of = [](int c) { return static_cast<size_t>(c); };
    std::vector<int> place(window, -1);   // window cell -> place in the zone
    for (size_t c = 0; c < nz; ++c) place[cell_of(cells[c])] = static_cast<int>(c);
    const auto in_zone = [&](int c) {
        const int p = place[cell_of(c)];
        if (p < 0) throw std::logic_error("WallArrays: a cell the wall reads lies outside its zone");
        return p;
    };
    const auto position = [&](int c) {   // where a cell's average sits
        const int k = g.cut_index(c);
        return k >= 0 ? g.centroid[cell_of(k)] : std::array<double, 2>{m.xc(c % m.nx + g.i0), m.yc(c / m.nx + g.j0)};
    };
    band_of.resize(nz);
    for (size_t c = 0; c < nz; ++c) band_of[c] = wall.band_of_[cell_of(cells[c])];
    t.dim = 2;
    t.zone = static_cast<int>(nz);
    t.bands = static_cast<int>(n);
    t.smalls = static_cast<int>(ns);
    t.viscous = t.no_slip = opt.viscous;
    t.h = std::min(m.dx, m.dy);
    t.volume = area;
    t.blend = opt.shock_blend;
    t.area[0] = m.dy;
    t.area[1] = m.dx;
    for (const CutWall2::BandCell& b : wall.band_) {
        t.wide = std::max(t.wide, b.n);
        t.wide_walls = std::max(t.wide_walls, b.nw);
        t.quadratic = t.quadratic || (b.walled && b.quad);
        t.cuts += b.nw;
    }
    const size_t wide = static_cast<size_t>(t.wide), walls = static_cast<size_t>(t.wide_walls), cuts = static_cast<size_t>(t.cuts);
    constexpr size_t kSix[3] = {0, 1, 3}, kNine[5] = {0, 1, 3, 4, 6}, kFour[4] = {0, 1, 3, 4};   // xx, xy, yy of the six; the unknowns of the quadratic and linear fits
    const auto six = [&](double* to, size_t count, size_t k, const double* v) {
        for (size_t q = 0; q < 3; ++q) to[at(kSix[q], count, k)] = v[q];
    };
    const auto faces_of = [&](int c) {
        const int i = c % m.nx, j = c / m.nx;
        return std::array<size_t, 4>{cell_of(m.xface(i, j)), cell_of(m.xface(i + 1, j)), cell_of(m.yface(i, j)), cell_of(m.yface(i, j + 1))};
    };
    const auto across_of = [&](int c) {
        const int i = c % m.nx, j = c / m.nx;
        return std::array<int, 4>{i > 0 ? c - 1 : -1, i < m.nx - 1 ? c + 1 : -1, j > 0 ? c - m.nx : -1, j < m.ny - 1 ? c + m.nx : -1};
    };
    const auto one_volume = [&](int a, int b) {   // a sliver and its master, or two slivers of one master
        const int la = wall.link_[cell_of(a)], lb = wall.link_[cell_of(b)];
        return la == b || lb == a || (la >= 0 && la == lb);
    };
    parted.assign(6 * n, 1);
    {
        int *const cell = make(t.cell, n), *const fit_of = make(t.fit_of, n), *const count = make(t.neighbours, n), *const nb = make(t.neighbour, wide * n),
                   *const nw = make(t.walls, n), *const across = make(t.across, 6 * n), *const is_cut = make(t.is_cut, n);
        int* const wall_at = make(t.wall, walls * n);
        size_t walls_before = 0;
        make(t.mark, wide * n);
        make(t.quad_road, 0);
        make(t.step, 0);
        make(t.wall_step, 0);
        make(t.weight, 0);
        make(t.position, 0);
        make(t.wall_place, 0);
        make(t.wall_mark, walls * n);
        unsigned char* const kind = make(t.kind, n);
        double *const pull = make(t.pull, 3 * wide * n), *const inv = make(t.inv, 6 * n), *const invs = make(t.inv_scalar, 6 * n), *const invv = make(t.inv_velocity, 81 * n),
                      *const wn = make(t.wall_normal, 3 * cuts), *const wd = make(t.wall_offset, 3 * walls * n), *const wv = make(t.wall_weight, walls * n),
                      *const wk = make(t.wall_bend, t.no_slip ? 0 : 6 * cuts), *const quad = make(t.quad, t.quadratic ? 9 * wide * n : 0), *const self = make(t.quad_self, t.quadratic ? 9 * n : 0),
                      *const M = make(t.moment, 6 * n), *const wet = make(t.wet, 6 * n), *const fd = make(t.face_offset, 18 * n), *const wdo = make(t.wall_point, 3 * n),
                      *const wall_vector = make(t.wall_vector, 3 * n), *const wall_length = make(t.wall_length, n), *const fluid = make(t.fluid, n),
                      *const fluid_cut = make(t.fluid_cut, n), *const bound = make(t.bound, n), *const bound_viscous = make(t.bound_viscous, n);
        for (size_t k = 0; k < n; ++k) {
            const CutWall2::BandCell& b = wall.band_[k];
            const int c = b.cell, master = wall.link_[cell_of(c)];
            cell[k] = in_zone(c);
            fit_of[k] = master >= 0 ? wall.band_of_[cell_of(master)] : static_cast<int>(k);
            count[k] = b.n;
            nw[k] = b.nw;
            kind[k] = static_cast<unsigned char>((b.walled ? 1 : 0) + (b.walled && b.quad ? 2 : 0));
            for (size_t e = 0; e < static_cast<size_t>(b.n); ++e) {
                nb[at(e, n, k)] = in_zone(b.nb[e]);
                pull[at(3 * e, n, k)] = b.w[e] * b.dx[e];
                pull[at(3 * e + 1, n, k)] = b.w[e] * b.dy[e];
                if (t.quadratic)
                    for (size_t p = 0; p < 5; ++p) quad[at(9 * e + kNine[p], n, k)] = b.qn[e][p];
            }
            for (size_t e = 0; e < static_cast<size_t>(b.nw); ++e) {
                const size_t w = walls_before++;
                wall_at[at(e, n, k)] = static_cast<int>(w);
                wv[at(e, n, k)] = b.wv[e];
                wn[at(0, cuts, w)] = b.wnx[e];
                wn[at(1, cuts, w)] = b.wny[e];
                wd[at(3 * e, n, k)] = b.wdx[e];
                wd[at(3 * e + 1, n, k)] = b.wdy[e];
                if (!t.no_slip) wk[at(0, cuts, w)] = b.wk[e];
            }
            six(inv, n, k, b.inv);
            six(invs, n, k, b.invs);
            six(M, n, k, b.M);
            for (size_t p = 0; p < 4; ++p)
                for (size_t q = 0; q < 4; ++q) invv[at(9 * kFour[p] + kFour[q], n, k)] = b.invv[4 * p + q];
            for (size_t p = 0; p < 5 && t.quadratic; ++p) self[at(kNine[p], n, k)] = b.qs[p];
            const std::array<size_t, 4> f = faces_of(c);
            const std::array<int, 4> beyond = across_of(c);
            const int i = c % m.nx, j = c / m.nx;
            for (size_t s = 0; s < 4; ++s) {
                wet[at(s, n, k)] = g.beta[f[s]];
                across[at(s, n, k)] = beyond[s] >= 0 ? place[cell_of(beyond[s])] : -1;
                if (beyond[s] >= 0 && g.beta[f[s]] > 0.0) in_zone(beyond[s]);
                const int upper = static_cast<int>(s & 1);
                const double x = s < 2 ? m.x0 + (i + upper + g.i0) * m.dx : m.x0 + (i + g.i0 + g.face_mid[f[s]]) * m.dx;
                const double y = s < 2 ? m.y0 + (j + g.j0 + g.face_mid[f[s]]) * m.dy : m.y0 + (j + upper + g.j0) * m.dy;
                fd[at(3 * s, n, k)] = x - b.x;
                fd[at(3 * s + 1, n, k)] = y - b.y;
                if (opt.viscous && g.beta[f[s]] > 0.0 && beyond[s] >= 0 && wall.band_of_[cell_of(beyond[s])] < 0) parted[at(s, n, k)] = 0;
            }
            fluid[k] = g.alpha[cell_of(c)];
            const int kc = g.cut_index(c);
            if (kc < 0) continue;
            is_cut[k] = 1;
            const std::array<double, 2>&mid = g.wall_mid[cell_of(kc)], &v = g.wall_vec[cell_of(kc)];
            wdo[at(0, n, k)] = mid[0] - b.x;
            wdo[at(1, n, k)] = mid[1] - b.y;
            wall_vector[at(0, n, k)] = v[0];
            wall_vector[at(1, n, k)] = v[1];
            wall_length[k] = std::hypot(v[0], v[1]);
            fluid_cut[k] = g.alpha[cell_of(c)];
            bound[k] = g.root[cell_of(c)] == c && g.alpha[cell_of(c)] < 1.0 ? g.alpha[cell_of(c)] : 0.0;
            bound_viscous[k] = wall.srd_of_[cell_of(c)] < 0 && master < 0 && wall.link_alpha_[cell_of(c)] < 1.0 ? wall.link_alpha_[cell_of(c)] : 0.0;
        }
    }

    // the viscous faces between two band cells, and the terms of a band cell's sum in the order of CutWall2::viscous: the faces below and on its left,
    // then its four sides, those towards ordinary cells with the flux of the flow
    {
        std::vector<int> lower, upper, axis, face_at(4 * n, -1);
        std::vector<double> length;
        for (size_t k = 0; opt.viscous && k < n; ++k) {
            const int c = wall.band_[k].cell;
            const std::array<size_t, 4> f = faces_of(c);
            const std::array<int, 4> beyond = across_of(c);
            for (size_t s = 1; s < 4; s += 2) {
                if (!(g.beta[f[s]] > 0.0)) continue;
                const int other = wall.band_of_[cell_of(beyond[s])];
                if (other < 0 || one_volume(c, beyond[s])) continue;
                face_at[4 * k + s] = static_cast<int>(lower.size());
                lower.push_back(static_cast<int>(k));
                upper.push_back(other);
                axis.push_back(static_cast<int>(s / 2));
                length.push_back(g.beta[f[s]] * t.area[s / 2]);
            }
        }
        const size_t nf = lower.size();
        t.faces = t.pairs = static_cast<int>(nf);
        std::copy(lower.begin(), lower.end(), make(t.lower, nf));
        std::copy(upper.begin(), upper.end(), make(t.upper, nf));
        std::copy(axis.begin(), axis.end(), make(t.face_axis, nf));
        std::copy(length.begin(), length.end(), make(t.face_area, nf));
        double* const between = make(t.between, 9 * nf);
        for (size_t f = 0; f < nf; ++f) {
            const CutWall2::BandCell &A = wall.band_[cell_of(lower[f])], &B = wall.band_[cell_of(upper[f])];
            const std::array<size_t, 4> face = faces_of(A.cell);
            const int i = A.cell % m.nx, j = A.cell / m.nx;
            const double x = axis[f] == 0 ? m.x0 + (i + g.i0 + 1) * m.dx : m.x0 + (i + g.i0 + g.face_mid[face[3]]) * m.dx;
            const double y = axis[f] == 0 ? m.y0 + (j + g.j0 + g.face_mid[face[1]]) * m.dy : m.y0 + (j + g.j0 + 1) * m.dy;
            const double ex = B.x - A.x, ey = B.y - A.y, len = std::hypot(ex, ey), sx = 0.5 * (A.x + B.x), sy = 0.5 * (A.y + B.y);
            const double v[9] = {sx - A.x, sy - A.y, sx - B.x, sy - B.y, x - sx, y - sy, ex / len, ey / len, len};
            for (size_t q = 0; q < 9; ++q) between[at(q, nf, f)] = v[q];
        }
        int* const of = make(t.band_faces, 6 * n);
        std::fill(of, of + 6 * n, -1);
        for (size_t k = 0; opt.viscous && k < n; ++k) {
            const std::array<int, 4> beyond = across_of(wall.band_[k].cell);
            const auto from = [&](size_t place_in_sum, int other, size_t side) {   // the face a lower band cell made
                const int b = other >= 0 ? wall.band_of_[cell_of(other)] : -1;
                if (b >= 0 && face_at[4 * cell_of(b) + side] >= 0) of[at(place_in_sum, n, k)] = 2 * face_at[4 * cell_of(b) + side] + 1;
            };
            from(0, beyond[2], 3);
            from(1, beyond[0], 1);
            for (size_t s = 0; s < 4; ++s) {
                if (!parted[at(s, n, k)]) of[at(2 + s, n, k)] = -2 - static_cast<int>(s);
                else if (face_at[4 * k + s] >= 0) of[at(2 + s, n, k)] = 2 * face_at[4 * k + s];
            }
        }
    }

    {
        std::vector<std::vector<std::pair<int, double>>> groups;
        for (const std::vector<int>& group : wall.link_groups_) {
            groups.emplace_back();
            for (const int c : group) groups.back().push_back({wall.band_of_[cell_of(c)], g.alpha[cell_of(c)] * area});
        }
        std::vector<std::pair<int, std::array<double, 3>>> terms;
        for (const CutWall2::ImplicitCell& cell : wall.imp_) terms.push_back({wall.band_of_[cell_of(cell.cell)], {cell.d[0], cell.d[1], cell.d[2]}});
        links(groups, terms);
    }

    // the redistribution
    std::vector<char> read(nz, 0);
    std::vector<Small> small(ns);
    {
        for (const CutWall2::Srd& e : wall.srd_) {
            t.wide_members = std::max(t.wide_members, e.nm);
            t.wide_nearby = std::max(t.wide_nearby, e.nk);
        }
        const size_t wm = static_cast<size_t>(t.wide_members), wk = static_cast<size_t>(t.wide_nearby);
        int *const slot = make(t.small_cell, ns), *const members = make(t.members, ns), *const member = make(t.member, wm * ns), *const around = make(t.around, ns),
                   *const nearby = make(t.nearby, wk * ns);
        make(t.nearby_mark, wk * ns);
        make(t.member_mark, wm * ns);
        unsigned char* const sloped = make(t.sloped, ns);
        double *const share_self = make(t.share_self, ns), *const share = make(t.share, wm * ns), *const total = make(t.total, ns), *const d0 = make(t.self_offset, 3 * ns),
                      *const dm = make(t.member_offset, 3 * wm * ns), *const pull = make(t.nearby_pull, 3 * wk * ns), *const inv = make(t.inv_small, 6 * ns);
        for (size_t i = 0; i < ns; ++i) {
            const CutWall2::Srd& e = wall.srd_[i];
            slot[i] = in_zone(e.cell);
            read[cell_of(slot[i])] = 1;
            members[i] = e.nm;
            around[i] = e.grad ? e.nk : 0;
            sloped[i] = e.grad ? 1 : 0;
            share_self[i] = wall.srd_alpha_[cell_of(e.cell)] * wall.link_alpha_[cell_of(e.cell)] * area;
            total[i] = e.vhat;
            const std::array<double, 2> own = position(e.cell);
            d0[at(0, ns, i)] = own[0] - e.x;
            d0[at(1, ns, i)] = own[1] - e.y;
            six(inv, ns, i, e.inv);
            small[i].beta = e.beta;
            for (size_t j = 0; j < static_cast<size_t>(e.nm); ++j) {
                const int c = e.mem[j], p = in_zone(c);
                const std::array<double, 2> x = position(c);
                read[cell_of(p)] = 1;
                member[at(j, ns, i)] = p;
                share[at(j, ns, i)] = e.beta * wall.link_alpha_[cell_of(c)] * area / wall.srd_count_[cell_of(c)];
                dm[at(3 * j, ns, i)] = x[0] - e.x;
                dm[at(3 * j + 1, ns, i)] = x[1] - e.y;
                small[i].member.push_back(p);
                small[i].offset.push_back({x[0] - e.x, x[1] - e.y, 0.0});
                small[i].mirror.push_back(0);
            }
            for (size_t j = 0; e.grad && j < static_cast<size_t>(e.nk); ++j) {
                const int own_of = wall.srd_of_[cell_of(e.k[j])], p = in_zone(e.k[j]);
                nearby[at(j, ns, i)] = own_of >= 0 ? -1 - own_of : p;
                if (own_of < 0) read[cell_of(p)] = 1;
                pull[at(3 * j, ns, i)] = e.w[j] * e.dx[j];
                pull[at(3 * j + 1, ns, i)] = e.w[j] * e.dy[j];
            }
        }
    }
    std::vector<int> link(nz, -1), own(nz), count(nz);
    std::vector<double> keep(nz);
    std::vector<char> touched(nz);
    for (size_t p = 0; p < nz; ++p) {
        const size_t c = cell_of(cells[p]);
        if (wall.link_[c] >= 0) link[p] = in_zone(wall.link_[c]);
        own[p] = wall.srd_of_[c];
        count[p] = wall.srd_count_[c];
        keep[p] = wall.srd_alpha_[c];
        touched[p] = wall.srd_slot_[c] >= 0 ? 1 : 0;
    }
    written(link, own, keep, count, touched, small, std::move(read));
}

namespace {
// (a table that starts where the card's reads do is read in fewer of them)
template <class T>
size_t rounded(const T*, long long count) { return (static_cast<size_t>(count) * sizeof(T) + 255) / 256 * 256; }
}   // namespace

size_t WallArrays::bytes() const {
    WallTable t = table;
    size_t n = 0;
    t.each([&](auto& p, long long count) { n += rounded(p, count); });
    return n;
}

WallTable WallArrays::on(Device& d, void*& block, size_t& bytes) const {
    WallTable t = table;
    const size_t need = this->bytes();
    if (need > bytes || !block) {   // (no room to grow: the wall of a body at rest keeps its size)
        d.release(block);
        block = nullptr;
        bytes = 0;
        block = d.allocate(need);
        bytes = need;
    }
    size_t at = 0;
    t.each([&](auto& p, long long count) {
        using T = std::remove_cv_t<std::remove_pointer_t<std::remove_reference_t<decltype(p)>>>;
        T* const to = reinterpret_cast<T*>(static_cast<char*>(block) + at);
        if (count > 0) d.upload(to, p, static_cast<size_t>(count) * sizeof(T));
        at += rounded(p, count);
        p = to;
    });
    return t;
}

}   // namespace fv
