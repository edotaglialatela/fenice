#include "fv/Switches.hpp"
#include "fv/CellFlux.hpp"
#include "fv/Profile.hpp"
#include "fv/ViscousBound.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "DynamicLES.hpp"
#include "SchemesSimd.hpp"
#include "fv/MemoryBytes.hpp"
#include "fv/ParallelScan.hpp"

namespace fv {

double CellFluxEngine::fluxes(const CellMesh& m, const std::vector<int>& faces, const double* u_target, const LevelTiles* tiles, Field* R) {
    if (fourth_flux && !states_only_ && !tnb_.empty()) {
        double s_max = fluxes_fourth(m, faces, u_target);
        if (tiles) {
            [[maybe_unused]] const bool par = tiles->leaves >= kOmpMinCellWork;
#pragma omp parallel if (par)
            {
                const double local = tiles_of_thread(m, *tiles, u_target, R);
#pragma omp critical(fv_cellflux_max)
                if (local > s_max) s_max = local;
            }
        }
        return s_max;
    }
    const bool st4 = states_only_;   // the states pass of fluxes_fourth
    const int nlist = static_cast<int>(faces.size());
    const EOS& eos = eos_;
    const Field& U = *us_;
    const Limiter lim = muscl_ ? muscl_->limiter() : Limiter::Minmod;
    if (F_.size() != m.faces.size()) resize_work(F_, m.faces.size());
    const bool collect = collect_;
    if (collect && PL_.size() != m.faces.size()) {
        PL_.resize(m.faces.size());
        PR_.resize(m.faces.size());
    }
    double smax_all = 0.0;
    auto roundtrip = [&](State& u) { u = eos.prim_to_cons(eos.cons_to_prim(u)); };
    // non-reflecting ghost of leaf c across `side`: central differences along the other axis from the neighbour codes
    auto nrbc = [&](int c, Face side, const State& Ui) {
        BoundaryManager::NrbcTangent tg;
        const int axis = face_axis(side), l = m.level[c];
        const int nbase[3] = {m.nx, m.ny, m.nz};
        for (int t = 0; t < dim_; ++t) {   // the tangential axes, in the order of BoundaryManager::apply_side
            if (t == axis) continue;
            if (dim_ == 3 && l == 0 && nbase[t] == 1) continue;   // a single cell across: no tangential difference
            const int cl = nbr_[static_cast<size_t>(ns_) * c + 2 * t], ch = nbr_[static_cast<size_t>(ns_) * c + 2 * t + 1];
            double span = 2.0;
            if (cl < 0) span -= 1.0;
            if (ch < 0) span -= 1.0;
            if (span <= 0.0) continue;
            tg.use[t] = true;
            tg.Wlo[t] = cl < 0 ? eos.cons_to_prim(Ui) : eos.cons_to_prim(cell_state(cl));
            tg.Whi[t] = ch < 0 ? eos.cons_to_prim(Ui) : eos.cons_to_prim(cell_state(ch));
            tg.span[t] = span;
        }
        const double hs[3] = {m.dx(l), m.dy(l), dim_ == 3 ? m.dz(l) : 0.0};
        return bc_.nonreflecting_ghost(side, Ui, tg, hs, outlet_mean_[static_cast<int>(side)]);
    };
    const int plain_side = plain_sides(bc_, riemann_);
    // boundary_order = 2: the faces on a physical side and the interior faces next to it are reconstructed through ghost layers (the
    // boundary condition's own extension of the leaf, as BoundaryManager::fill_ghost_slab builds them). A periodic or non-reflecting
    // side keeps the first-order treatment.
    const bool bo2 = muscl_ && bc_.params().boundary_order == 2;
    // The primitive path takes WENO5-Z on a wide face and WENO3-Z on the four-cell stencil.
    const bool weno5 = muscl_ && muscl_->scheme() == Reconstruction::Weno5;
    const bool weno = weno5;   // (the four-cell faces of the adaptive engine take the WENO3-Z formula)
    const auto side_ok = [&](Face side) { return bc_.type(side) != BCType::Periodic && bc_.type(side) != BCType::NonReflecting; };
    const auto ghost_w = [&](Face side, const State& Ui) {   // primitive ghost state of a cell next to `side`
        return eos.cons_to_prim(bc_.ghost_state(side, Ui, u_target[static_cast<int>(side)]));
    };
    // With the SST model the flow slides along a no-slip side: the velocities along it of ghost layer `layer` (0: next to the side) go on
    // linearly from the first leaf and the one behind it, instead of through zero at the wall
    const auto slide = [&](State& g, Face side, int first, int behind, int layer) {
        if (!phys_.sst || bc_.type(side) != BCType::NoSlip) return;
        for (int a = 0; a < dim_; ++a)
            if (const int q = kMom[a]; a != static_cast<int>(side) / 2) g[q] = W_[first][q] - (layer + 1) * (W_[behind][q] - W_[first][q]);
    };
    // the two face states from four consecutive primitive cells along the normal (the formulas of the interior faces)
    const auto recon4 = [&](const State& a, const State& b, const State& c, const State& d, State& wl, State& wr) {
        for (int q = 0; q < kNVar; ++q) {
            const double c0 = a[q], c1 = b[q], c2 = c[q], c3 = d[q];
            if (weno) {
                wl[q] = muscl_->weno3_value(c0, c1, c2);
                wr[q] = muscl_->weno3_value(c3, c2, c1);
            } else {
                const double bb = c2 - c1;
                wl[q] = c1 + 0.5 * apply_limiter(lim, c1 - c0, bb);
                wr[q] = c2 - 0.5 * apply_limiter(lim, c3 - c2, bb);
            }
        }
        if (weno) {   // the positivity of the face states (the batched kernel does the same)
            keep_positive(wl, b, eos.p_inf);
            keep_positive(wr, c, eos.p_inf);
        }
    };
    // the two face states from six consecutive primitive cells along the normal (WENO5-Z, the loop of the uniform reconstruction)
    const auto recon6 = [&](const State& a, const State& b, const State& c, const State& d, const State& e, const State& g, State& wl,
                            State& wr) {
        for (int q = 0; q < kNVar; ++q) {
            wl[q] = muscl_->weno5_value(a[q], b[q], c[q], d[q], e[q]);
            wr[q] = muscl_->weno5_value(g[q], e[q], d[q], c[q], b[q]);
        }
        keep_positive(wl, c, eos.p_inf);
        keep_positive(wr, d, eos.p_inf);
    };
    // flux_quadrature = fourth: the states of a face from six consecutive conserved cells along the normal, with the admissibility guard of
    // the uniform conserved reconstruction; a ghost layer is the boundary condition's conserved ghost state (the uniform ghost slabs)
    const FourthEos eos4{eos.gamma - 1.0, eos.type == EOS::Type::IdealGas ? 0.0 : eos.gamma * eos.p_inf};
    // A short stencil at a level jump: each side uses its upwind quadratic in conserved cell averages.
    // Keep the limited primitive reconstruction if the face fails the pressure jump or positivity check.
    const auto short_face = [&](int f, const State& a, const State& b, const State& c, const State& d) {
        if (!eos4.positive(a) || !eos4.positive(b) || !eos4.positive(c) || !eos4.positive(d)) return false;
        const double sb = riemann_.shock_blend();
        State& left = S4L_[f];
        State& right = S4R_[f];
        for (int q = 0; q < kNVar; ++q) {
            left[q] = (-a[q] + 5.0 * b[q] + 2.0 * c[q]) / 6.0;
            right[q] = (-d[q] + 5.0 * c[q] + 2.0 * b[q]) / 6.0;
        }
        if (!eos4.quiet(left, right, sb)) return false;
        rec4_[f] = 1;
        return true;
    };
    const auto cons6 = [&](const State* const c[6], State& ul, State& ur) {
        for (int q = 0; q < kNVar; ++q) {
            ul[q] = muscl_->weno5_value((*c[0])[q], (*c[1])[q], (*c[2])[q], (*c[3])[q], (*c[4])[q]);
            ur[q] = muscl_->weno5_value((*c[5])[q], (*c[4])[q], (*c[3])[q], (*c[2])[q], (*c[1])[q]);
        }
        fourth_admissible(eos4, [&](int k) { return *c[k]; }, ul, ur);
    };
    const auto ghost_c = [&](Face side, const State& Ui) { return bc_.ghost_state(side, Ui, u_target[static_cast<int>(side)]); };
    const bool fb_on = fallback_on && static_cast<int>(fallback_flags.size()) == nleaf_;
    const auto fb_leaf = [&](int code) { return code >= 0 && code < nleaf_ && fallback_flags[static_cast<size_t>(code)] != 0; };
    const auto fluid_leaf_of = [&](int code, int level) {   // a leaf of `level` that is not in the body
        return code >= 0 && code < nleaf_ && m.level[static_cast<size_t>(code)] == level &&
               (solid_.empty() || !solid_[static_cast<size_t>(code)]);
    };
#pragma omp parallel if (nlist + (tiles ? tiles->leaves : 0) >= (collect ? kOmpMinHeavyWork : kOmpMinCellWork))
    {
        double local = 0.0;
        // The Riemann problems of the faces go to the solver in chunks (four at a time with AVX2); the results are the same as
        // one call per face.
        constexpr int kChunk = 256;
        State bUL[kChunk] = {}, bUR[kChunk] = {}, bF[kChunk];   // zeroed: the compiler cannot see that a flush reads only what was filled
        int bax[kChunk] = {}, bface[kChunk];
        double bsm[kChunk];
        int nb = 0;
        const auto flush = [&]() {
            riemann_.face_flux_batch(bUL, bUR, bax, nb, bF, bsm);
            for (int k = 0; k < nb; ++k) {
                F_[bface[k]] = bF[k];
                if (bsm[k] > local) local = bsm[k];
            }
            nb = 0;
        };
        // faces with an ordinary four-point MUSCL stencil: reconstruction and Riemann solver together
        int mst[4 * kChunk], max_[kChunk], mface[kChunk];
        State mF[kChunk];
        double msm[kChunk];
        int nm = 0;
        // faces with an ordinary WENO stencil (four cells with WENO3-Z, six with WENO5-Z on a wide face, none of them a ghost layer):
        // the face states by the vector kernels, then the Riemann batch above
        int wst4[4 * kChunk], wst6[6 * kChunk], wface4[kChunk], wface6[kChunk], wax4[kChunk], wax6[kChunk];
        int nw4 = 0, nw6 = 0;
        State cL[kChunk], cR[kChunk];   // the collected states of a chunk (collect_)
        const auto flush_weno = [&](bool five) {
            int& nw = five ? nw6 : nw4;
            if (nw == 0) return;   // also: without a reconstruction muscl_ is null
            const int* wst = five ? wst6 : wst4;
            const int* wface = five ? wface6 : wface4;
            const int* wax = five ? wax6 : wax4;
            if (st4) {   // the states pass of fluxes_fourth: the states only
                // Six-cell batches use conserved averages. The fallback four-cell batches still use primitives.
                muscl_->weno_face_states(five, five ? U.data() : W_.data(), wst, nw, cL, cR, five);
                for (int k = 0; k < nw; ++k) {
                    if (five) {
                        fourth_admissible(eos4, [&](int i) { return U[wst[6 * k + i]]; }, cL[k], cR[k]);
                        rec4_[wface[k]] = 1;
                    }
                    S4L_[static_cast<size_t>(wface[k])] = cL[k];
                    S4R_[static_cast<size_t>(wface[k])] = cR[k];
                }
                nw = 0;
                return;
            }
            if (collect) {   // the cut-cell wall's band pass: store the states of the leaves of the level asked for, no Riemann problem
                muscl_->weno_face_states(five, W_.data(), wst, nw, cL, cR);
                for (int k = 0; k < nw; ++k) {
                    const CellFace& fc = m.faces[wface[k]];
                    if (m.level[static_cast<size_t>(fc.left)] == collect_level_) PL_[static_cast<size_t>(wface[k])] = cL[k];
                    if (m.level[static_cast<size_t>(fc.right)] == collect_level_) PR_[static_cast<size_t>(wface[k])] = cR[k];
                }
                nw = 0;
                return;
            }
            // the face states go straight into the Riemann batch (nw <= kChunk, so after a flush they fit)
            if (nb + nw > kChunk) flush();
            muscl_->weno_face_states(five, W_.data(), wst, nw, bUL + nb, bUR + nb);
            for (int k = 0; k < nw; ++k) {
                bax[nb + k] = wax[k];
                bface[nb + k] = wface[k];
            }
            nb += nw;
            if (nb == kChunk) flush();
            nw = 0;
        };
        const auto flush_muscl = [&]() {
            riemann_.muscl_face_flux_batch(lim, W_.data(), mst, max_, nm, mF, msm, dim_ == 2);
            for (int k = 0; k < nm; ++k) {
                F_[mface[k]] = mF[k];
                if (msm[k] > local) local = msm[k];
            }
            nm = 0;
        };
#pragma omp for schedule(static) nowait
        for (int fi = 0; fi < nlist; ++fi) {
            const int f = faces[static_cast<size_t>(fi)];
            const CellFace& face = m.faces[f];
            State UL, UR;
            if (st4) rec4_[static_cast<size_t>(f)] = 0;
            // positivity_fallback: a face next to a flagged leaf is first order (the two leaf values), a boundary face too
            const bool fb_face = fb_on && (fb_leaf(face.left) || fb_leaf(face.right));
            const bool plain = plain_side && !st4 && plain_face(m, face, plain_side);
            if (face.kind == CellFaceKind::Boundary) {
                const bool ghost_right = face.left >= 0;
                const int c = ghost_right ? face.left : face.right;
                const State Ui = U[c];
                int n1 = -1;   // the leaf (or virtual cell) behind the boundary leaf: the second ghost layer mirrors it
                if (bo2 && side_ok(face.side) && !fb_face) {
                    n1 = nbr_[static_cast<size_t>(ns_) * c + (static_cast<int>(face.side) ^ 1)];
                    if (n1 == kOutside) throw std::logic_error("CellFluxEngine: a boundary face reads a leaf that is not in this rank's partial mesh");
                }
                if (n1 >= 0) {   // second-order boundary face: cells (n1, c, g0, g1) towards the boundary
                    const State Un = cell_state(n1);
                    const State Wc = eos.cons_to_prim(Ui), Wn = eos.cons_to_prim(Un);
                    const State g0 = ghost_w(face.side, Ui), g1 = ghost_w(face.side, Un);
                    State wl, wr;
                    // WENO5-Z: three ghost layers when the two cells behind the boundary leaf are fluid leaves of its level
                    // (cells n2, n1, c, g0, g1, g2 towards the boundary); else the four cells, as the faces that are not wide
                    int n2 = -1;
                    if (weno5 && fluid_leaf_of(c, face.level) && fluid_leaf_of(n1, face.level)) {
                        n2 = nbr_[static_cast<size_t>(ns_) * n1 + (static_cast<int>(face.side) ^ 1)];
                        if (n2 == kOutside) throw std::logic_error("CellFluxEngine: a boundary face reads a leaf that is not in this rank's partial mesh");
                        if (!fluid_leaf_of(n2, face.level)) n2 = -1;
                    }
                    bool conserved = false;
                    if (n2 >= 0 && st4) {   // flux_quadrature = fourth: the six cells in conserved variables
                        const State Un2 = cell_state(n2);
                        const State G0 = ghost_c(face.side, Ui), G1 = ghost_c(face.side, Un), G2 = ghost_c(face.side, Un2);
                        const State* lo6[6] = {&Un2, &Un, &Ui, &G0, &G1, &G2};
                        const State* hi6[6] = {&G2, &G1, &G0, &Ui, &Un, &Un2};
                        cons6(ghost_right ? lo6 : hi6, UL, UR);
                        rec4_[static_cast<size_t>(f)] = 1;
                        conserved = true;
                    } else if (n2 >= 0) {
                        const State Un2 = cell_state(n2);
                        const State Wn2 = eos.cons_to_prim(Un2), g2 = ghost_w(face.side, Un2);
                        if (ghost_right)
                            recon6(Wn2, Wn, Wc, g0, g1, g2, wl, wr);
                        else
                            recon6(g2, g1, g0, Wc, Wn, Wn2, wl, wr);
                    } else if (ghost_right) {
                        recon4(Wn, Wc, g0, g1, wl, wr);
                    } else {
                        recon4(g1, g0, Wc, Wn, wl, wr);
                    }
                    if (!conserved) {
                        UL = eos.prim_to_cons(wl);
                        UR = eos.prim_to_cons(wr);
                    }
                } else {
                    const State Ug = bc_.type(face.side) == BCType::NonReflecting
                                         ? nrbc(c, face.side, Ui)
                                         : bc_.ghost_state(face.side, Ui, u_target[static_cast<int>(face.side)]);
                    UL = ghost_right ? Ui : Ug;
                    UR = ghost_right ? Ug : Ui;
                    if (muscl_ && !st4) {   // (the uniform fourth-order path keeps the boundary condition's states as they are)
                        roundtrip(UL);
                        roundtrip(UR);
                    }
                }
            } else if (!muscl_ || fb_face) {
                UL = U[face.left];
                UR = U[face.right];
            } else {
                const std::array<int, 4>& s = stencil_[f];
                // a stencil entry that replicates a leaf at a physical side is replaced by the ghost layer with boundary_order = 2
                State gtmp0, gtmp3;
                const State *p0 = &W_[s[0]], *p3 = &W_[s[3]];
                bool wall = false;
                if (bo2) {
                    const Face back = static_cast<Face>(2 * face.axis), fwd = static_cast<Face>(2 * face.axis + 1);
                    if (s[0] == s[1] && nbr_[static_cast<size_t>(ns_) * s[1] + 2 * face.axis] == -1 && side_ok(back)) {
                        gtmp0 = ghost_w(back, U[s[1]]);
                        slide(gtmp0, back, s[1], s[2], 0);
                        p0 = &gtmp0;
                        wall = true;
                    }
                    if (s[3] == s[2] && nbr_[static_cast<size_t>(ns_) * s[2] + 2 * face.axis + 1] == -1 && side_ok(fwd)) {
                        gtmp3 = ghost_w(fwd, U[s[2]]);
                        slide(gtmp3, fwd, s[2], s[1], 0);
                        p3 = &gtmp3;
                        wall = true;
                    }
                }
                if (st4 && weno5 && wide_[static_cast<size_t>(f)]) {
                    // flux_quadrature = fourth: the six cells in conserved variables; with boundary_order = 2 the replicated cells at a physical
                    // side are the conserved ghost layers (those of the primitive path below, as the uniform ghost slabs)
                    const std::array<int, 2>& fr = far_[static_cast<size_t>(f)];
                    if (!bo2 || (!wall && fr[0] != s[0] && fr[1] != s[3])) {
                        const int cells[6] = {fr[0], s[0], s[1], s[2], s[3], fr[1]};
                        for (int k = 0; k < 6; ++k) wst6[6 * nw6 + k] = cells[k];
                        wface6[nw6] = f;
                        if (++nw6 == kChunk) flush_weno(true);
                        continue;
                    }
                    State c[6] = {U[fr[0]], U[s[0]], U[s[1]], U[s[2]], U[s[3]], U[fr[1]]};
                    if (bo2) {
                        const int ax = face.axis;
                        const Face back = static_cast<Face>(2 * ax), fwd = static_cast<Face>(2 * ax + 1);
                        if (s[0] == s[1] && nbr_[static_cast<size_t>(ns_) * s[1] + 2 * ax] == -1 && side_ok(back)) {
                            c[1] = ghost_c(back, U[s[1]]);
                            c[0] = ghost_c(back, U[s[2]]);
                        } else if (fr[0] == s[0] && nbr_[static_cast<size_t>(ns_) * s[0] + 2 * ax] == -1 && side_ok(back)) {
                            c[0] = ghost_c(back, U[s[0]]);
                        }
                        if (s[3] == s[2] && nbr_[static_cast<size_t>(ns_) * s[2] + 2 * ax + 1] == -1 && side_ok(fwd)) {
                            c[4] = ghost_c(fwd, U[s[2]]);
                            c[5] = ghost_c(fwd, U[s[1]]);
                        } else if (fr[1] == s[3] && nbr_[static_cast<size_t>(ns_) * s[3] + 2 * ax + 1] == -1 && side_ok(fwd)) {
                            c[5] = ghost_c(fwd, U[s[3]]);
                        }
                    }
                    const State* c6[6] = {&c[0], &c[1], &c[2], &c[3], &c[4], &c[5]};
                    cons6(c6, UL, UR);
                    rec4_[static_cast<size_t>(f)] = 1;
                    S4L_[static_cast<size_t>(f)] = UL;
                    S4R_[static_cast<size_t>(f)] = UR;
                    continue;
                }
                if (st4 && !wall && face.kind == CellFaceKind::Interior) {
                    if (wide_candidate(m, f)) {
                        // Only the outermost cells are virtual. They already belong to this face's halo.
                        const State a = cell_state(far_code(f, face.axis, 0)), b = cell_state(far_code(f, face.axis, 1));
                        const State* c6[6] = {&a, &U[s[0]], &U[s[1]], &U[s[2]], &U[s[3]], &b};
                        cons6(c6, S4L_[f], S4R_[f]);
                        rec4_[f] = 1;
                        continue;
                    } else if (short_face(f, cell_state(s[0]), U[s[1]], U[s[2]], cell_state(s[3]))) {
                        continue;
                    }
                }
                const State &w0 = *p0, &w1 = W_[s[1]], &w2 = W_[s[2]], &w3 = *p3;
                State wl, wr;
                if (weno5 && wide_[static_cast<size_t>(f)]) {
                    // six cells (far[0], s0, s1, s2, s3, far[1]); a replicated outer cell at a physical side is the next ghost
                    // layer with boundary_order = 2: the mirror of the second leaf from the side when s0 (s3) is the first layer,
                    // of the first leaf when the stencil ends on it
                    const std::array<int, 2>& fr = far_[static_cast<size_t>(f)];
                    State gf0, gf1;
                    const State *pf0 = &W_[fr[0]], *pf1 = &W_[fr[1]];
                    if (bo2) {
                        const Face back = static_cast<Face>(2 * face.axis), fwd = static_cast<Face>(2 * face.axis + 1);
                        if (p0 == &gtmp0) {
                            gf0 = ghost_w(back, U[s[2]]);
                            slide(gf0, back, s[1], s[2], 1);
                            pf0 = &gf0;
                        } else if (fr[0] == s[0] && nbr_[static_cast<size_t>(ns_) * s[0] + 2 * face.axis] == -1 && side_ok(back)) {
                            gf0 = ghost_w(back, U[s[0]]);
                            slide(gf0, back, s[0], s[1], 0);
                            pf0 = &gf0;
                        }
                        if (p3 == &gtmp3) {
                            gf1 = ghost_w(fwd, U[s[1]]);
                            slide(gf1, fwd, s[2], s[1], 1);
                            pf1 = &gf1;
                        } else if (fr[1] == s[3] && nbr_[static_cast<size_t>(ns_) * s[3] + 2 * face.axis + 1] == -1 && side_ok(fwd)) {
                            gf1 = ghost_w(fwd, U[s[3]]);
                            slide(gf1, fwd, s[3], s[2], 0);
                            pf1 = &gf1;
                        }
                    }
                    if (!plain && pf0 == &W_[fr[0]] && pf1 == &W_[fr[1]] && p0 == &W_[s[0]] && p3 == &W_[s[3]]) {
                        const int cells[6] = {fr[0], s[0], s[1], s[2], s[3], fr[1]};
                        for (int k = 0; k < 6; ++k) wst6[6 * nw6 + k] = cells[k];
                        wax6[nw6] = face.axis;
                        wface6[nw6] = f;
                        if (++nw6 == kChunk) flush_weno(true);
                        continue;
                    }
                    recon6(*pf0, w0, w1, w2, w3, *pf1, wl, wr);
                } else if (face.kind == CellFaceKind::CoarseFine) {
                    // the fine side is reconstructed against the (virtual) cell across the face, the coarse side is its cell state
                    const bool fine_left = m.level[face.left] > m.level[face.right];
                    State gcb, gcf;   // the coarse leaf's ghost layers where it touches a physical side
                    bool cgb = false, cgf = false;
                    if (bo2 && coarse_side_second_order) {
                        const int C = fine_left ? s[3] : s[0], ax = face.axis;
                        const Face back = static_cast<Face>(2 * ax), fwd = static_cast<Face>(2 * ax + 1);
                        if (nbr_raw_[static_cast<size_t>(ns_) * C + 2 * ax] == -1 && side_ok(back)) {
                            gcb = ghost_w(back, U[C]);
                            cgb = true;
                        }
                        if (nbr_raw_[static_cast<size_t>(ns_) * C + 2 * ax + 1] == -1 && side_ok(fwd)) {
                            gcf = ghost_w(fwd, U[C]);
                            cgf = true;
                        }
                    }
                    for (int q = 0; q < kNVar; ++q) {
                        // coarse leaf C of the face: its state and its neighbours across the two sides along the normal
                        const int C = fine_left ? s[3] : s[0];
                        const int ax = face.axis;
                        const int code_b = nbr_raw_[static_cast<size_t>(ns_) * C + 2 * ax];
                        const int code_f = nbr_raw_[static_cast<size_t>(ns_) * C + 2 * ax + 1];
                        const double wc = coarse_side_second_order ? W_[C][q] : 0.0;
                        const double wb = !coarse_side_second_order ? 0.0 : (code_b < 0 ? (cgb ? gcb[q] : wc) : W_[code_b][q]);
                        const double wf = !coarse_side_second_order ? 0.0 : (code_f < 0 ? (cgf ? gcf[q] : wc) : W_[code_f][q]);
                        if (fine_left) {
                            const double c0 = w0[q], c1 = w1[q], c2 = w2[q];
                            wl[q] = weno ? muscl_->weno3_value(c0, c1, c2) : c1 + 0.5 * apply_limiter(lim, c1 - c0, c2 - c1);
                            wr[q] = !coarse_side_second_order ? w3[q]
                                    : weno ? muscl_->weno3_value(wf, wc, wb) : wc - 0.5 * apply_limiter(lim, wf - wc, wc - wb);
                        } else {
                            const double c1 = w1[q], c2 = w2[q], c3 = w3[q];
                            wl[q] = !coarse_side_second_order ? w0[q]
                                    : weno ? muscl_->weno3_value(wb, wc, wf) : wc + 0.5 * apply_limiter(lim, wc - wb, wf - wc);
                            wr[q] = weno ? muscl_->weno3_value(c3, c2, c1) : c2 - 0.5 * apply_limiter(lim, c3 - c2, c2 - c1);
                        }
                    }
                    if (coarse_side_second_order) {
                        // the coarse side at the centre of this fine face (a coarse face holds 2 fine faces, 4 in 3-D): the coarse leaf's limited
                        // tangential slopes, those of the interpolated virtual cells (eval_interp), times the fine face's offset along each
                        // transverse axis. At the coarse face's centre every fine face of it had an O(h) state error: an O(1) error of the
                        // residual of the fine leaves next to the jump (it cancels in the coarse leaf's sum only).
                        const int C = fine_left ? s[3] : s[0];
                        const int lc = m.level[static_cast<size_t>(C)];
                        const double sub = static_cast<double>(1 << (face.level - lc));
                        State& side = fine_left ? wr : wl;
                        // the quadratic level jump, where the coarse leaf has one: two virtual fine cells of the coarse leaf on the normal through
                        // this fine face (its quadratic averaged over them) and the fine leaf, in the fine side's formula (the slopes
                        // below where a value leaves the range of the cells the quadratic reads)
                        bool placed = false;
                        JumpQuad own;
                        if (const JumpQuad* const found = jump_of(m, C, own)) {
                            const JumpQuad& jq = *found;
                            double xa[3] = {0.0, 0.0, 0.0};
                            for (int u = 0; u < dim_ - 1; ++u) {
                                const int t = u == 0 ? transverse1(face.axis) : transverse2(face.axis);
                                const int ct = t == 0 ? m.ci[static_cast<size_t>(C)] : (t == 1 ? m.cj[static_cast<size_t>(C)] : m.ck[static_cast<size_t>(C)]);
                                xa[t] = ((u == 0 ? face.tpos : face.tpos2) + 0.5) / sub - (ct + 0.5);
                            }
                            double xb[3] = {xa[0], xa[1], xa[2]};
                            xa[face.axis] = fine_left ? -0.25 : 0.25;   // next to the face
                            xb[face.axis] = fine_left ? 0.25 : -0.25;
                            const State ua = quad_value(jq, xa, 0.5, dim_), ub = quad_value(jq, xb, 0.5, dim_);
                            if (quad_inside(jq, ua) && quad_inside(jq, ub)) {
                                placed = true;
                                if (st4 && !wall && (fine_left ? short_face(f, cell_state(s[0]), U[s[1]], ua, ub)
                                                               : short_face(f, ub, ua, U[s[2]], cell_state(s[3])))) continue;
                                const State Wa = eos.cons_to_prim(ua), Wb2 = eos.cons_to_prim(ub);
                                const State& wfine = fine_left ? w1 : w2;
                                for (int q = 0; q < kNVar; ++q)
                                    side[q] = fine_left ? (weno ? muscl_->weno3_value(Wb2[q], Wa[q], wfine[q]) : Wa[q] - 0.5 * apply_limiter(lim, Wb2[q] - Wa[q], Wa[q] - wfine[q]))
                                                        : (weno ? muscl_->weno3_value(Wb2[q], Wa[q], wfine[q]) : Wa[q] + 0.5 * apply_limiter(lim, Wa[q] - Wb2[q], wfine[q] - Wa[q]));
                            }
                        }
                        if (!placed) {
                            const State Wc = eos.cons_to_prim(U[static_cast<size_t>(C)]);
                            for (int u = 0; u < dim_ - 1; ++u) {
                                const int t = u == 0 ? transverse1(face.axis) : transverse2(face.axis);
                                const auto prim_at = [&](int code, int sd) {
                                    if (code >= 0) return eos.cons_to_prim(cell_state(code));
                                    const Face fs = static_cast<Face>(sd);
                                    if (bo2 && side_ok(fs)) return eos.cons_to_prim(bc_.ghost_state(fs, U[static_cast<size_t>(C)], u_target[sd]));
                                    return Wc;
                                };
                                const State Wb = prim_at(nbr_raw_[static_cast<size_t>(ns_) * C + 2 * t], 2 * t);
                                const State Wf = prim_at(nbr_raw_[static_cast<size_t>(ns_) * C + 2 * t + 1], 2 * t + 1);
                                const int ct = t == 0 ? m.ci[static_cast<size_t>(C)] : (t == 1 ? m.cj[static_cast<size_t>(C)] : m.ck[static_cast<size_t>(C)]);
                                const int tp = u == 0 ? face.tpos : face.tpos2;
                                const double off = (tp + 0.5) / sub - (ct + 0.5);
                                for (int q = 0; q < kNVar; ++q) side[q] += off * apply_limiter(lim, Wc[q] - Wb[q], Wf[q] - Wc[q]);
                            }
                        }
                    }
                } else if (weno && !wall && !plain) {   // WENO3-Z on four leaves: the vector kernel (also the states the wall's band collects)
                    for (int k = 0; k < 4; ++k) wst4[4 * nw4 + k] = s[k];
                    wax4[nw4] = face.axis;
                    wface4[nw4] = f;
                    if (++nw4 == kChunk) flush_weno(false);
                    continue;
                } else if (wall || collect || plain) {   // a face with a ghost layer, beside a non-reflecting side (or the collected states): the same four cells, scalar
                    recon4(w0, w1, w2, w3, wl, wr);
                } else {
                    for (int k = 0; k < 4; ++k) mst[4 * nm + k] = s[k];
                    max_[nm] = face.axis;
                    mface[nm] = f;
                    if (++nm == kChunk) flush_muscl();
                    continue;
                }
                UL = eos.prim_to_cons(wl);
                UR = eos.prim_to_cons(wr);
            }
            if (st4) {
                S4L_[static_cast<size_t>(f)] = UL;
                S4R_[static_cast<size_t>(f)] = UR;
                continue;
            }
            if (collect) {   // the states of the leaves of the level asked for, and the ghost side of a boundary face
                if (face.left < 0 || m.level[static_cast<size_t>(face.left)] == collect_level_) PL_[static_cast<size_t>(f)] = UL;
                if (face.right < 0 || m.level[static_cast<size_t>(face.right)] == collect_level_) PR_[static_cast<size_t>(f)] = UR;
                continue;
            }
            if (plain) {
                double speed = 0.0;
                F_[f] = riemann_.plain_flux(UL, UR, face.axis, speed);
                if (speed > local) local = speed;
                continue;
            }
            bUL[nb] = UL;
            bUR[nb] = UR;
            bax[nb] = face.axis;
            bface[nb] = f;
            if (++nb == kChunk) flush();
        }
        flush_weno(false);
        flush_weno(true);
        flush();
        flush_muscl();
        if (tiles) {
            local = std::max(local, tiles_of_thread(m, *tiles, u_target, R));
        }
#pragma omp critical(fv_cellflux_max)
        if (local > smax_all) smax_all = local;
    }
    return smax_all;
}

double CellFluxEngine::tiles_of_thread(const CellMesh& m, const LevelTiles& tiles, const double* u_target, Field* R) {
    int threads = 1, id = 0;
#ifdef _OPENMP
    threads = omp_get_num_threads();
    id = omp_get_thread_num();
#endif
    // a thread takes a run of tiles in the order of the leaves (much of their states is in its cache), the same cost for every thread
    const auto from = [&](int t) {
        const long long at = tiles.cost * t / threads;
        return static_cast<int>(std::partition_point(tiles.tiles.begin(), tiles.tiles.end(), [&](const LevelTiles::Tile& x) { return x.middle < at; }) - tiles.tiles.begin());
    };
    return tile_fluxes(m, tiles, from(id), from(id + 1), u_target, R);
}

double CellFluxEngine::fluxes_fourth(const CellMesh& m, const std::vector<int>& faces, const double* u_target) {
    const size_t NF = m.faces.size();
    if (tnb_.size() != NF) throw std::logic_error("CellFluxEngine: the transverse faces of flux_quadrature = fourth are not built for this mesh");
    if (F_.size() != NF) resize_work(F_, NF);
    if (S4L_.size() != NF) {
        for (Field* a : {&S4L_, &S4R_, &Fp4_}) a->resize(NF);
        sm4_.resize(NF);
        for (std::vector<char>* a : {&rec4_, &good4_, &pt4_, &in4_}) a->assign(NF, 0);
    }
    const int nt = dim_ - 1;
    // the faces whose states the corrected fluxes read (E: the list, the faces next to them along every transverse axis and the faces
    // next to those) and those that need point values (P: the list and the faces next to them); in4_ bit 1: in E, bit 2: in P
    std::vector<int>& Es = ring_states_;
    std::vector<int>& Ps = ring_points_;
    Es.clear();
    Ps.clear();
    const auto add = [&](std::vector<int>& v, int g, char bit) {
        if (g < 0 || (in4_[static_cast<size_t>(g)] & bit)) return;
        in4_[static_cast<size_t>(g)] |= bit;
        v.push_back(g);
    };
    for (const int f : faces)
        flux_stencil(f, [&](int g, bool point) {
            add(Es, g, 1);
            if (point) add(Ps, g, 2);
        });
    states_only_ = true;
    try {
        fluxes(m, Es, u_target);
    } catch (...) {
        states_only_ = false;
        throw;
    }
    states_only_ = false;
    for (const int g : Es) in4_[static_cast<size_t>(g)] = 0;
    const FourthEos eos4{eos_.gamma - 1.0, eos_.type == EOS::Type::IdealGas ? 0.0 : eos_.gamma * eos_.p_inf};
    const double sb = riemann_.shock_blend();
    const int plain_side = plain_sides(bc_, riemann_);
    const int nE = static_cast<int>(Es.size()), nP = static_cast<int>(Ps.size()), nlist = static_cast<int>(faces.size());
    // good: reconstructed in conserved variables, positive states, the shock sensor quiet
#pragma omp parallel for schedule(static) if (nE >= kOmpMinCellWork)
    for (int k = 0; k < nE; ++k) {
        const size_t g = static_cast<size_t>(Es[static_cast<size_t>(k)]);
        good4_[g] = rec4_[g] && eos4.quiet(S4L_[g], S4R_[g], sb) ? 1 : 0;
    }
    // point values where the faces next to it along every transverse axis are good too, and the Riemann problem of every face of P
    constexpr int chunk = 128;
#pragma omp parallel for schedule(static) if (nP >= kOmpMinCellWork)
    for (int first = 0; first < nP; first += chunk) {
        State left[chunk], right[chunk], flux[chunk];
        int axis[chunk];
        double speed[chunk];
        const int n = std::min(chunk, nP - first);
        for (int i = 0; i < n; ++i) {
            const size_t g = static_cast<size_t>(Ps[first + i]);
            axis[i] = m.faces[g].axis;
            left[i] = S4L_[g];
            right[i] = S4R_[g];
            pt4_[g] = 0;
            if (good4_[g]) {
                const State *nl[2][2] = {}, *nr[2][2] = {};
                bool ok = true;
                for (int u = 0; u < nt && ok; ++u)
                    for (int s = 0; s < 2 && ok; ++s) {
                        const int n = tnb_[g][static_cast<size_t>(2 * u + s)];
                        ok = n >= 0 && good4_[static_cast<size_t>(n)];
                        if (ok) {
                            nl[u][s] = &S4L_[static_cast<size_t>(n)];
                            nr[u][s] = &S4R_[static_cast<size_t>(n)];
                        }
                    }
                State pl, pr;
                if (ok && fourth_point_values(eos4, S4L_[g], S4R_[g], nt, nl, nr, pl, pr)) {
                    left[i] = pl;
                    right[i] = pr;
                    pt4_[g] = 1;
                }
            }
        }
        riemann_.face_flux_batch(left, right, axis, n, flux, speed);
        for (int i = 0; i < n; ++i) {
            const size_t g = static_cast<size_t>(Ps[first + i]);
            if (plain_side && plain_face(m, m.faces[g], plain_side)) flux[i] = riemann_.plain_flux(left[i], right[i], axis[i], speed[i]);
            Fp4_[g] = flux[i];
            sm4_[g] = speed[i];
        }
    }
    // the flux of the faces of the list: corrected where the faces next to it have point values too
    double smax_all = 0.0;
#pragma omp parallel if (nlist >= kOmpMinCellWork)
    {
        double local = 0.0;
#pragma omp for schedule(static) nowait
        for (int k = 0; k < nlist; ++k) {
            const size_t f = static_cast<size_t>(faces[static_cast<size_t>(k)]);
            if (sm4_[f] > local) local = sm4_[f];
            if (!pt4_[f]) {
                F_[f] = Fp4_[f];
                continue;
            }
            const State* nf[2][2] = {};
            bool ok = true;
            for (int u = 0; u < nt && ok; ++u)
                for (int s = 0; s < 2 && ok; ++s) {
                    const int n = tnb_[f][static_cast<size_t>(2 * u + s)];
                    ok = n >= 0 && pt4_[static_cast<size_t>(n)];
                    if (ok) nf[u][s] = &Fp4_[static_cast<size_t>(n)];
                }
            if (ok) {
                F_[f] = fourth_corrected_flux(Fp4_[f], nt, nf);
            } else {   // a point value without the full correction: back to the flux of the averaged states
                double sm = 0.0;
                F_[f] = plain_side && plain_face(m, m.faces[f], plain_side) ? riemann_.plain_flux(S4L_[f], S4R_[f], m.faces[f].axis, sm)
                                                                            : riemann_.face_flux(S4L_[f], S4R_[f], m.faces[f].axis, sm);
            }
        }
#pragma omp critical(fv_cellflux_fourth_max)
        if (local > smax_all) smax_all = local;
    }
    return smax_all;
}

void viscous_cell_quantities(const EOS& eos, const State& Ui, const State& n0, const State& n1, const State& n2, const State& n3,
                             double dx, double dy, const ViscousCellArrays& out, int c) {
    const State W = eos.cons_to_prim(Ui);
    double gx[3], gy[3];
    for (int q = 0; q < 3; ++q) {
        gx[q] = (n1[q] - n0[q]) / (2.0 * dx);
        gy[q] = (n3[q] - n2[q]) / (2.0 * dy);
    }
    const double rho = W[0], u = W[1], v = W[2];
    out.u[c] = u;
    out.v[c] = v;
    out.T[c] = W[3] / rho;
    out.dudx[c] = (gx[1] - u * gx[0]) / rho;
    out.dudy[c] = (gy[1] - u * gy[0]) / rho;
    out.dvdx[c] = (gx[2] - v * gx[0]) / rho;
    out.dvdy[c] = (gy[2] - v * gy[0]) / rho;
}

void viscous_cell_quantities_run(const EOS& eos, const State* U, const int* nbr, const int* level, const double* dx_of_level,
                                 const double* dy_of_level, int c0, int n, const ViscousCellArrays& out) {
    int done = 0;
#ifdef FV_SIMD
    if (detail::simd_available()) {
        done = n & ~3;
        if (done > 0) {
            double* const o[7] = {out.u, out.v, out.T, out.dudx, out.dudy, out.dvdx, out.dvdy};
            detail::viscous_cells_simd(eos, U, nbr, level, dx_of_level, dy_of_level, c0, done, o);
        }
    }
#endif
    for (int c = c0 + done; c < c0 + n; ++c) {
        const int* nb = nbr + static_cast<size_t>(4) * c;
        viscous_cell_quantities(eos, U[c], U[nb[0]], U[nb[1]], U[nb[2]], U[nb[3]], dx_of_level[level[c]], dy_of_level[level[c]], out,
                                c);
    }
}

double viscous_cell_speed(const EOS& eos, double mu, double k_cond, const State& U, double dx, double dy) {
    const double gamma = eos.gamma;
    const double L = step_length_2d(dx, dy), inv_h2 = inv_h2_2d(dx, dy);
    const State W = eos.cons_to_prim(U);
    const double rho = W[0];
    const double nu_eff = viscous_nu_eff(mu, k_cond, gamma, rho);
    return viscous_speed_bound(std::max(std::abs(W[1]), std::abs(W[2])), eos.sound_speed(W[3], rho), L, inv_h2, nu_eff);
}

double viscous_cell_speed_3d(const EOS& eos, double mu, double k_cond, const State& U, double dx, double dy, double dz) {
    const State w = eos.cons_to_prim(U);
    return viscous_speed_bound(std::max({std::abs(w[1]), std::abs(w[2]), std::abs(w[4])}), eos.sound_speed(w[3], w[0]), step_length_3d(dx, dy, dz), inv_h2_3d(dx, dy, dz),
                               viscous_nu_eff(mu, k_cond, eos.gamma, w[0]));
}

double viscous_speed_range(const EOS& eos, double mu, double k_cond, const State* U, const int* level, const double* dx_of_level,
                           const double* dy_of_level, int cb, int ce, const double* mu_t, double k_turb) {
    double s_max = 0.0;
    int done = 0;
#ifdef FV_SIMD
    if (detail::simd_available()) {
        done = (ce - cb) & ~3;
        if (done > 0) s_max = detail::viscous_speed_simd(eos, mu, k_cond, U, level, dx_of_level, dy_of_level, cb, done, mu_t, k_turb);
    }
#endif
    for (int c = cb + done; c < ce; ++c) {
        const double t = mu_t ? mu_t[c - cb] : 0.0;
        s_max = std::max(s_max, viscous_cell_speed(eos, mu_t ? mu + t : mu, mu_t ? k_cond + t * k_turb : k_cond, U[c], dx_of_level[level[c]], dy_of_level[level[c]]));
    }
    return s_max;
}

namespace {

// Cell sizes per level (CellMesh::dx / dy) for the viscous kernels
struct LevelSizes {
    std::vector<double> dx, dy;
    explicit LevelSizes(const CellMesh& m) : dx(static_cast<size_t>(m.max_level) + 1), dy(dx.size()) {
        for (int l = 0; l <= m.max_level; ++l) {
            dx[static_cast<size_t>(l)] = m.dx(l);
            dy[static_cast<size_t>(l)] = m.dy(l);
        }
    }
};

#ifdef FV_SIMD
constexpr int kViscBlock = 256;   // list entries per block of the viscous loops (the unit of the OpenMP schedule)
#endif

}   // namespace

#ifdef FV_SIMD
void CellFluxEngine::cell_quantities(const CellMesh& m, const std::vector<int>& cells) {
    if (dim_ == 3) {
        cell_quantities_3d(m, cells);
        return;
    }
    const EOS& eos = eos_;
    const Field& U = *us_;
    const int n = static_cast<int>(cells.size());
    const LevelSizes hs(m);
    const ViscousCellArrays out{su_.data(), sv_.data(), sT_.data(), dudx_.data(), dudy_.data(), dvdx_.data(), dvdy_.data()};
    const int nblock = (n + kViscBlock - 1) / kViscBlock;
    // Runs of consecutive leaves whose four neighbours are leaves go to the range kernel (four at a time with AVX2); a cell with a
    // virtual neighbour or a physical edge is done on its own.
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int b = 0; b < nblock; ++b) {
        const int kb = b * kViscBlock, ke = std::min(n, kb + kViscBlock);
        int run_c = 0, run_n = 0;
        for (int k = kb; k < ke; ++k) {
            const int c = cells[k];
            const int* code = &nbr_[static_cast<size_t>(4) * c];
            const auto leaf = [&](int s) { return static_cast<unsigned>(code[s]) < static_cast<unsigned>(nleaf_); };
            const bool leaves = leaf(0) && leaf(1) && leaf(2) && leaf(3);
            if (leaves && run_n > 0 && c == run_c + run_n) {
                ++run_n;
                continue;
            }
            if (run_n > 0) viscous_cell_quantities_run(eos, U.data(), nbr_.data(), m.level.data(), hs.dx.data(), hs.dy.data(), run_c,
                                                       run_n, out);
            run_n = 0;
            if (leaves) {
                run_c = c;
                run_n = 1;
                continue;
            }
            const int l = m.level[c];
            const State& Ui = U[c];
            State nb[4];   // left, right, bottom, top values (the diffusive ghost at a physical edge)
            for (int s = 0; s < 4; ++s) nb[s] = code[s] >= 0 ? cell_state(code[s]) : bc_.viscous_ghost(static_cast<Face>(s), Ui);
            viscous_cell_quantities(eos, Ui, nb[0], nb[1], nb[2], nb[3], m.dx(l), m.dy(l), out, c);
        }
        if (run_n > 0)
            viscous_cell_quantities_run(eos, U.data(), nbr_.data(), m.level.data(), hs.dx.data(), hs.dy.data(), run_c, run_n, out);
    }
}
#else
// Without the vector kernels (non-x86, FV_NO_SIMD): the original loop
void CellFluxEngine::cell_quantities(const CellMesh& m, const std::vector<int>& cells) {
    if (dim_ == 3) {
        cell_quantities_3d(m, cells);
        return;
    }
    const EOS& eos = eos_;
    const Field& U = *us_;
    const int n = static_cast<int>(cells.size());
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int k = 0; k < n; ++k) {
        const int c = cells[k];
        const int l = m.level[c];
        const State& Ui = U[c];
        const State W = eos.cons_to_prim(Ui);
        State nb[4];   // left, right, bottom, top values (the diffusive ghost at a physical edge)
        for (int s = 0; s < 4; ++s) {
            const int code = nbr_[static_cast<size_t>(4) * c + s];
            nb[s] = code >= 0 ? cell_state(code) : bc_.viscous_ghost(static_cast<Face>(s), Ui);
        }
        const double dx = m.dx(l), dy = m.dy(l);
        double gx[3], gy[3];
        for (int q = 0; q < 3; ++q) {
            gx[q] = (nb[1][q] - nb[0][q]) / (2.0 * dx);
            gy[q] = (nb[3][q] - nb[2][q]) / (2.0 * dy);
        }
        const double rho = W[0], u = W[1], v = W[2];
        su_[c] = u;
        sv_[c] = v;
        sT_[c] = W[3] / rho;
        dudx_[c] = (gx[1] - u * gx[0]) / rho;
        dudy_[c] = (gy[1] - u * gy[0]) / rho;
        dvdx_[c] = (gx[2] - v * gx[0]) / rho;
        dvdy_[c] = (gy[2] - v * gy[0]) / rho;
    }
}
#endif

double CellFluxEngine::viscous_fluxes(const CellMesh& m, const std::vector<int>& faces) {
    if (dim_ == 3) {
        return viscous_fluxes_3d(m, faces);
    }
    const int nlist = static_cast<int>(faces.size());
    const NavierStokes& ns = *phys_.ns;
    const double mu_mol = ns.mu();
    const double k_mol = eos_.transport_law().thermal_conductivity(mu_mol, ns.prandtl());
    const std::array<double, 4>* const sst = phys_.sst ? sst_eddy_.data() : nullptr;
    const double k_turb = eos_.transport_law().thermal_conductivity(1.0, SstModel::kPrandtl);
    const Field& U = *us_;
    const bool bo2 = bc_.params().boundary_order == 2;
    if (Fv_.size() != m.faces.size()) resize_work(Fv_, m.faces.size());
#pragma omp parallel for schedule(static) if (nlist >= kOmpMinCellWork)
    for (int fi = 0; fi < nlist; ++fi) {
        const int f = faces[static_cast<size_t>(fi)];
        const CellFace& face = m.faces[f];
        const int ax = face.axis, lv = face.level;
        double uL, vL, TL, uR, vR, TR, h;
        double ca, cb;   // cross derivatives of u and v along the other axis
        if (face.kind == CellFaceKind::Boundary) {
            const bool ghost_left = face.left < 0;
            const int c = ghost_left ? face.right : face.left;
            const State g = eos_.cons_to_prim(bc_.viscous_ghost(face.side, U[c]));
            const double gu = g[1], gv = g[2], gT = g[3] / g[0];
            if (ghost_left) {
                uL = gu;
                vL = gv;
                TL = gT;
                uR = su_[c];
                vR = sv_[c];
                TR = sT_[c];
            } else {
                uL = su_[c];
                vL = sv_[c];
                TL = sT_[c];
                uR = gu;
                vR = gv;
                TR = gT;
            }
            h = ax == 0 ? m.dx(lv) : m.dy(lv);
            if (bo2) {
                // second-order boundary face: the cross derivatives are the tangential difference of the face values (ghost and
                // cell average) of the two neighbours along the wall (BoundaryManager::fix_frame_corners for the uniform mesh). The
                // neighbour across a physical edge of the tangential side (a corner) is the ghost of the leaf on that side, and its
                // ghost is the corner entry of the padded frame.
                const int tl = ax == 0 ? 2 : 0;   // tangential sides: bottom / top for an x-face, left / right for a y-face
                const auto tface = [&](int side_index, double& fu, double& fv) {
                    const int code = nbr_[static_cast<size_t>(4) * c + side_index];
                    if (code == kOutside) throw std::logic_error("CellFluxEngine: a boundary face reads a leaf that is not in this rank's partial mesh");
                    State in, gh;
                    if (code >= 0) {
                        in = cell_state(code);
                        gh = bc_.viscous_ghost(face.side, in);
                    } else {
                        // the corner ghost is always the left / right rule applied to the bottom / top ghost (not symmetric for a
                        // moving wall): an x-face has face.side = left / right, a y-face has it the other way round
                        const Face ts = static_cast<Face>(side_index);
                        in = bc_.viscous_ghost(ts, U[c]);
                        gh = ax == 0 ? bc_.viscous_ghost(face.side, in) : bc_.viscous_ghost(ts, bc_.viscous_ghost(face.side, U[c]));
                    }
                    const State Wg = eos_.cons_to_prim(gh), Wi = eos_.cons_to_prim(in);
                    fu = 0.5 * (Wg[1] + Wi[1]);
                    fv = 0.5 * (Wg[2] + Wi[2]);
                };
                double ulo, vlo, uhi, vhi;
                tface(tl, ulo, vlo);
                tface(tl + 1, uhi, vhi);
                if (sst)   // beside a no-slip side the flow slides along it: the one-sided difference
                    for (int side = tl; side < tl + 2; ++side) {
                        if (nbr_[static_cast<size_t>(4) * c + side] != -1 || bc_.type(static_cast<Face>(side)) != BCType::NoSlip) continue;
                        double &un = side == tl ? ulo : uhi, &vn = side == tl ? vlo : vhi;
                        un = 0.5 * (uL + uR) - ((side == tl ? uhi : ulo) - 0.5 * (uL + uR));
                        vn = 0.5 * (vL + vR) - ((side == tl ? vhi : vlo) - 0.5 * (vL + vR));
                    }
                const double h2 = 2.0 * (ax == 0 ? m.dy(lv) : m.dx(lv));
                ca = (uhi - ulo) / h2;
                cb = (vhi - vlo) / h2;
            } else {
                const double a = ax == 0 ? dudy_[c] : dudx_[c], b = ax == 0 ? dvdy_[c] : dvdx_[c];
                ca = 0.5 * (a + a);
                cb = 0.5 * (b + b);
            }
        } else {
            const int L = face.left, R = face.right;
            uL = su_[L];
            vL = sv_[L];
            TL = sT_[L];
            uR = su_[R];
            vR = sv_[R];
            TR = sT_[R];
            h = ax == 0 ? 0.5 * (m.dx(m.level[L]) + m.dx(m.level[R])) : 0.5 * (m.dy(m.level[L]) + m.dy(m.level[R]));
            int iv_code;
            if (face.kind == CellFaceKind::CoarseFine && (iv_code = jump_virtual(m, face, 4)) >= 0) {
                // the coarse side is the fine leaf's interpolated virtual cell: on the normal through the fine centre, one fine width
                // away (the coarse leaf's centre is offset along the face, and its difference with the fine value is not a normal one)
                const State Wv = eos_.cons_to_prim(cell_state(iv_code));
                const bool fine_left = m.level[L] > m.level[R];
                (fine_left ? uR : uL) = Wv[1];
                (fine_left ? vR : vL) = Wv[2];
                (fine_left ? TR : TL) = Wv[3] / Wv[0];
                const int F = fine_left ? L : R;
                h = ax == 0 ? m.dx(m.level[F]) : m.dy(m.level[F]);
            }
            ca = ax == 0 ? 0.5 * (dudy_[L] + dudy_[R]) : 0.5 * (dudx_[L] + dudx_[R]);
            cb = ax == 0 ? 0.5 * (dvdy_[L] + dvdy_[R]) : 0.5 * (dvdx_[L] + dvdx_[R]);
        }
        const double u_f = 0.5 * (uL + uR), v_f = 0.5 * (vL + vR);
        const double du_n = (uR - uL) / h, dv_n = (vR - vL) / h, dT_n = (TR - TL) / h;
        const double len = face.length;
        double mu = mu_mol, k_cond = k_mol;
        if (sst) {   // the mean eddy viscosity of the two leaves (at a side of the domain that of the leaf)
            const double mu_t = 0.5 * (sst[face.left >= 0 ? face.left : face.right][0] + sst[face.right >= 0 ? face.right : face.left][0]);
            mu += mu_t;
            k_cond += mu_t * k_turb;
        }
        if (ax == 0) {
            const double tau_xx = mu * (kMuDiag * du_n - kMuOff * cb);
            const double tau_xy = mu * (ca + dv_n);
            const double q_x = -k_cond * dT_n;
            Fv_[f] = {0.0, tau_xx * len, tau_xy * len, (u_f * tau_xx + v_f * tau_xy - q_x) * len};
        } else {
            const double tau_yy = mu * (kMuDiag * dv_n - kMuOff * ca);
            const double tau_yx = mu * (du_n + cb);
            const double q_y = -k_cond * dT_n;
            Fv_[f] = {0.0, tau_yx * len, tau_yy * len, (u_f * tau_yx + v_f * tau_yy - q_y) * len};
        }
    }
    return 0.0;
}

#ifdef FV_SIMD
double CellFluxEngine::viscous_speed(const CellMesh& m, int cb, int ce, const char* in) const {
    if (dim_ == 3) return viscous_speed_3d(m, cb, ce, in);
    const NavierStokes& ns = *phys_.ns;
    const double mu = ns.mu();
    const double k_cond = eos_.transport_law().thermal_conductivity(mu, ns.prandtl());
    const Field& U = *us_;
    const LevelSizes hs(m);
    const int nblock = (ce - cb + kViscBlock - 1) / kViscBlock;
    const bool body = has_body();
    const auto left_out = [&](int c) { return (in && in[c - cb]) || (body && inside_body(c)); };   // in a tile, or inside the body
    double s_max = 0.0;
#pragma omp parallel if (ce - cb >= kOmpMinCellWork)
    {
        double local = 0.0;
        // blocks of consecutive leaves, four at a time with AVX2: a maximum does not depend on the grouping (every speed is > 0 or
        // NaN, which std::max(local, s) ignores)
#pragma omp for schedule(static) nowait
        for (int b = 0; b < nblock; ++b) {
            const int c0 = cb + b * kViscBlock, c1 = std::min(ce, c0 + kViscBlock);
            for (int c = c0; c < c1;) {   // the runs of the other leaves
                if (left_out(c)) {
                    ++c;
                    continue;
                }
                int e = c + 1;
                while (e < c1 && !left_out(e)) ++e;
                local = std::max(local, viscous_speed_range(eos_, mu, k_cond, U.data(), m.level.data(), hs.dx.data(), hs.dy.data(), c, e));
                c = e;
            }
        }
#pragma omp critical(fv_cellvisc_speed)
        s_max = std::max(s_max, local);
    }
    return s_max;
}
#else
double CellFluxEngine::viscous_speed(const CellMesh& m, int cb, int ce, const char* in) const {
    if (dim_ == 3) return viscous_speed_3d(m, cb, ce, in);
    const NavierStokes& ns = *phys_.ns;
    const double mu = ns.mu(), gamma = eos_.gamma;
    const double k_cond = eos_.transport_law().thermal_conductivity(mu, ns.prandtl());
    const Field& U = *us_;
    const bool body = has_body();
    double s_max = 0.0;
#pragma omp parallel if (ce - cb >= kOmpMinCellWork)
    {
        double local = 0.0;
#pragma omp for schedule(static) nowait
        for (int c = cb; c < ce; ++c) {
            if ((in && in[c - cb]) || (body && inside_body(c))) continue;   // (the tile sweep takes its bound; the inside of the body has none)
            const int l = m.level[c];
            const double dx = m.dx(l), dy = m.dy(l);
            const double L = step_length_2d(dx, dy), inv_h2 = inv_h2_2d(dx, dy);
            const State W = eos_.cons_to_prim(U[c]);
            const double rho = W[0];
            const double nu_eff = viscous_nu_eff(mu, k_cond, gamma, rho);
            const double s = viscous_speed_bound(std::max(std::abs(W[1]), std::abs(W[2])), eos_.sound_speed(W[3], rho), L, inv_h2, nu_eff);
            local = std::max(local, s);
        }
#pragma omp critical(fv_cellvisc_speed)
        s_max = std::max(s_max, local);
    }
    return s_max;
}
#endif

// --- 3-D viscous terms: the expressions of NavierStokes::viscous_residual_3d (a level-0 octree gives its bits) ---

void CellFluxEngine::cell_quantities_3d(const CellMesh& m, const std::vector<int>& cells) {
    const EOS& eos = eos_;
    const Field& U = *us_;
    const int n = static_cast<int>(cells.size());
    double* const G[3][3] = {{dudx_.data(), dudy_.data(), dudz_.data()},
                             {dvdx_.data(), dvdy_.data(), dvdz_.data()},
                             {dwdx_.data(), dwdy_.data(), dwdz_.data()}};
    double* const vel[3] = {su_.data(), sv_.data(), sw_.data()};
#pragma omp parallel for schedule(static) if (n >= kOmpMinCellWork)
    for (int k = 0; k < n; ++k) {
        const int c = cells[static_cast<size_t>(k)];
        const int l = m.level[c];
        const State& Ui = U[c];
        const State W = eos.cons_to_prim(Ui);
        State nb[6];   // the six neighbours (the diffusive ghost at a physical edge): as in the padded state of a uniform mesh
        for (int s = 0; s < 6; ++s) {
            const int code = nbr_[static_cast<size_t>(6) * c + s];
            nb[s] = code >= 0 ? cell_state(code) : bc_.viscous_ghost_3d(static_cast<Face>(s), Ui);
        }
        const double h[3] = {m.dx(l), m.dy(l), m.dz(l)};
        State grad[3];   // central differences of the conservative state (compute_gradients_3d)
        for (int b = 0; b < 3; ++b)
            for (int q = 0; q < kNVar; ++q) grad[b][q] = (nb[2 * b + 1][q] - nb[2 * b][q]) / (2.0 * h[b]);
        const double rho = W[0];
        sT_[c] = W[3] / rho;
        for (int a = 0; a < 3; ++a) {
            const double ua = W[kMom[a]];
            vel[a][c] = ua;
            for (int b = 0; b < 3; ++b) G[a][b][c] = (grad[b][kMom[a]] - ua * grad[b][0]) / rho;
        }
    }
}

void CellFluxEngine::update_dynamic_model(const CellMesh& m, const Field& U) {
    ProfileScope profile(Section::AmrDynamicModel);
    if (!dynamic_) dynamic_ = std::make_shared<detail::LeafDynamicLES>();
    const bool ranks = cut_ranks > 1 && !lown_b_.empty();
    dynamic_->update(m, U, eos_, ranks ? lown_b_[0] : 0, ranks ? lown_e_[0] : m.num_leaves(), cut_rank, ranks ? cut_ranks : 1, cut_exchange, cut_allgather);
}

double CellFluxEngine::viscous_fluxes_3d(const CellMesh& m, const std::vector<int>& faces) {
    const int nlist = static_cast<int>(faces.size());
    const NavierStokes& ns = *phys_.ns;
    const double mu_mol = ns.mu();
    const double k_mol = eos_.transport_law().thermal_conductivity(mu_mol, ns.prandtl());
    const std::array<double, 4>* const sst = phys_.sst ? sst_eddy_.data() : nullptr;
    const double k_turb = sst ? eos_.transport_law().thermal_conductivity(1.0, SstModel::kPrandtl) : 0.0;
    const Field& U = *us_;
    const bool bo2 = bc_.params().boundary_order == 2;
    if (Fv_.size() != m.faces.size()) resize_work(Fv_, m.faces.size());
    const double* const G[3][3] = {{dudx_.data(), dudy_.data(), dudz_.data()},
                                   {dvdx_.data(), dvdy_.data(), dvdz_.data()},
                                   {dwdx_.data(), dwdy_.data(), dwdz_.data()}};
    const double* const vel[3] = {su_.data(), sv_.data(), sw_.data()};
    // the cross terms (a, b) = du_a / dx_b of a face normal to axis d, in the order of viscous_residual_3d
    static const int kPairs[3][4][2] = {{{0, 1}, {1, 1}, {2, 2}, {0, 2}}, {{0, 0}, {1, 0}, {2, 2}, {1, 2}}, {{0, 0}, {1, 1}, {2, 0}, {2, 1}}};
    // the two tangential derivatives |S| needs besides (the closure's faces only): du_c / dx_b and du_b / dx_c of the face's tangents b < c
    static const int kShear[3][2][2] = {{{2, 1}, {1, 2}}, {{2, 0}, {0, 2}}, {{1, 0}, {0, 1}}};
    const auto hsz = [&](int axis, int l) { return axis == 0 ? m.dx(l) : (axis == 1 ? m.dy(l) : m.dz(l)); };
    // Eddy-viscosity closure (use_les): the filter width of a face is that of its level, at a coarse-fine face the fine one, as its gradients are
    const bool les = ns.closure();
    const double heat = les ? ns.turbulent_heat_factor() : 0.0;
    const bool dynamic = ns.dynamic_model();
    const double cp = dynamic ? eos_.transport_law().thermal_conductivity(1.0, 1.0) : 0.0;
    // the time-step bound of a leaf with the eddy viscosity of one of its faces (NavierStokes::viscous_residual_3d, with the leaf's own sizes)
    const auto leaf_speed = [&](int c, double viscosity, double conductivity) {
        const int l = m.level[c];
        return viscous_cell_speed_3d(eos_, viscosity, conductivity, U[c], m.dx(l), m.dy(l), m.dz(l));
    };
    double s_max = 0.0;
#pragma omp parallel if (nlist >= kOmpMinCellWork)
    {
    double local = 0.0;
#pragma omp for schedule(static) nowait
    for (int fi = 0; fi < nlist; ++fi) {
        const int f = faces[static_cast<size_t>(fi)];
        const CellFace& face = m.faces[f];
        const int d = face.axis, lv = face.level;
        double vL[3], vR[3], TL, TR, h;
        double rhoL = 0.0, rhoR = 0.0;
        double Gc[3][3] = {};
        if (face.kind == CellFaceKind::Boundary) {
            const bool ghost_left = face.left < 0;
            const int c = ghost_left ? face.right : face.left;
            const State g = eos_.cons_to_prim(bc_.viscous_ghost_3d(face.side, U[c]));
            const double gT = g[3] / g[0];
            rhoL = ghost_left ? g[0] : U[c][0];
            rhoR = ghost_left ? U[c][0] : g[0];
            for (int a = 0; a < 3; ++a) {
                (ghost_left ? vL : vR)[a] = g[kMom[a]];
                (ghost_left ? vR : vL)[a] = vel[a][c];
            }
            TL = ghost_left ? gT : sT_[c];
            TR = ghost_left ? sT_[c] : gT;
            h = hsz(d, lv);
            if (bo2) {
                // second-order boundary face: d u_a / d x_b is the tangential difference of the face values (ghost and cell average)
                // of the two neighbours along b. Across a physical edge along b the neighbour is the b-ghost of the leaf and its
                // d-ghost is the edge entry of the padded state (BoundaryManager::fix_frame_corners: the rule of the lower axis
                // applied to the face ghost of the other one).
                double fval[6][3] = {};
                for (int b = 0; b < 3; ++b) {
                    if (b == d) continue;
                    for (int hi = 0; hi < 2; ++hi) {
                        const int si = 2 * b + hi;
                        const int code = nbr_[static_cast<size_t>(6) * c + si];
                        if (code == kOutside) throw std::logic_error("CellFluxEngine: a boundary face reads a leaf that is not in this rank's partial mesh");
                        State in, gh;
                        if (code >= 0) {
                            in = cell_state(code);
                            gh = bc_.viscous_ghost_3d(face.side, in);
                        } else {
                            const Face ts = static_cast<Face>(si);
                            in = bc_.viscous_ghost_3d(ts, U[c]);
                            gh = d < b ? bc_.viscous_ghost_3d(face.side, in) : bc_.viscous_ghost_3d(ts, bc_.viscous_ghost_3d(face.side, U[c]));
                        }
                        const State Wg = eos_.cons_to_prim(gh), Wi = eos_.cons_to_prim(in);
                        for (int a = 0; a < 3; ++a) fval[si][a] = 0.5 * (Wg[kMom[a]] + Wi[kMom[a]]);
                    }
                }
                for (int si = 0; sst && si < 6; ++si) {   // beside a no-slip side the flow slides along it: the one-sided difference (as in 2-D)
                    if (si / 2 == d || nbr_[static_cast<size_t>(6) * c + si] != -1 || bc_.type(static_cast<Face>(si)) != BCType::NoSlip) continue;
                    for (int a = 0; a < 3; ++a) fval[si][a] = 0.5 * (vL[a] + vR[a]) - (fval[si ^ 1][a] - 0.5 * (vL[a] + vR[a]));
                }
                const auto cross = [&](const int (&pr)[2]) {
                    const int a = pr[0], b = pr[1];
                    Gc[a][b] = (fval[2 * b + 1][a] - fval[2 * b][a]) / (2.0 * hsz(b, lv));
                };
                for (const auto& pr : kPairs[d]) cross(pr);
                if (les)
                    for (const auto& pr : kShear[d]) cross(pr);
            } else {
                const auto cross = [&](const int (&pr)[2]) {
                    const double x = G[pr[0]][pr[1]][c];
                    Gc[pr[0]][pr[1]] = 0.5 * (x + x);
                };
                for (const auto& pr : kPairs[d]) cross(pr);
                if (les)
                    for (const auto& pr : kShear[d]) cross(pr);
            }
        } else {
            const int L = face.left, R = face.right;
            for (int a = 0; a < 3; ++a) {
                vL[a] = vel[a][L];
                vR[a] = vel[a][R];
            }
            TL = sT_[L];
            TR = sT_[R];
            rhoL = U[L][0];
            rhoR = U[R][0];
            h = 0.5 * (hsz(d, m.level[L]) + hsz(d, m.level[R]));
            int iv_code;
            if (face.kind == CellFaceKind::CoarseFine && (iv_code = jump_virtual(m, face, 6)) >= 0) {
                // the coarse side is the fine leaf's interpolated virtual cell (as in viscous_fluxes)
                const State Wv = eos_.cons_to_prim(cell_state(iv_code));
                const bool fine_left = m.level[L] > m.level[R];
                for (int a = 0; a < 3; ++a) (fine_left ? vR : vL)[a] = Wv[kMom[a]];
                (fine_left ? TR : TL) = Wv[3] / Wv[0];
                (fine_left ? rhoR : rhoL) = Wv[0];
                h = hsz(d, m.level[fine_left ? L : R]);
            }
            for (const auto& pr : kPairs[d]) Gc[pr[0]][pr[1]] = 0.5 * (G[pr[0]][pr[1]][L] + G[pr[0]][pr[1]][R]);
            if (les)
                for (const auto& pr : kShear[d]) Gc[pr[0]][pr[1]] = 0.5 * (G[pr[0]][pr[1]][L] + G[pr[0]][pr[1]][R]);
        }
        double Gn[3], vf[3];
        for (int a = 0; a < 3; ++a) {
            Gn[a] = (vR[a] - vL[a]) / h;
            vf[a] = 0.5 * (vL[a] + vR[a]);
        }
        const double dT = (TR - TL) / h;
        double mu = mu_mol, k_cond = k_mol;
        if (sst) {   // the mean eddy viscosity of the two leaves (at a side of the domain that of the leaf)
            const double mu_t = 0.5 * (sst[face.left >= 0 ? face.left : face.right][0] + sst[face.right >= 0 ? face.right : face.left][0]);
            mu += mu_t;
            k_cond += mu_t * k_turb;
        }
        double tau[3];
        for (int a = 0; a < 3; ++a) {
            if (a == d) {
                double others = 0.0;
                for (int o = 0; o < 3; ++o)
                    if (o != d) others += Gc[o][o];
                tau[a] = mu * (kMuDiag * Gn[d] - kMuOff * others);
            } else {
                tau[a] = mu * (Gn[a] + Gc[d][a]);   // du_a/dx_d + du_d/dx_a
            }
        }
        const double q_d = -k_cond * dT;
        const double area = face.length;
        Fv_[f] = {0.0, tau[0] * area, tau[1] * area, (vf[0] * tau[0] + vf[1] * tau[1] + vf[2] * tau[2] - q_d) * area, tau[2] * area};
        if (!les || (cut_ready_ && lv == m.max_level && cut_skip_.count(f))) continue;   // (a face the cut wall computes: no bound from the ghost values it reads)
        if (face.kind == CellFaceKind::Boundary && d == 1 && ns.channel_wall_model()) {
            const int c = face.left >= 0 ? face.left : face.right;
            const double mu_wall = ns.channel_wall_flux(Fv_[f], eos_.cons_to_prim(U[channel_sample_leaf(c, face.side)]), m.dy(lv), face.left < 0 ? area : -area);
            local = std::max(local, leaf_speed(c, mu_wall, k_cond));
            continue;
        }
        // the closure, in the expressions of viscous_residual_3d
        const int b = d == 0 ? 1 : 0, c = d == 2 ? 1 : 2;
        double dev[3];
        for (int a = 0; a < 3; ++a) dev[a] = a == d ? kMuDiag * Gn[d] - kMuOff * (Gc[b][b] + Gc[c][c]) : Gn[a] + Gc[d][a];
        const double shear = Gc[c][b] + Gc[b][c];
        for (int a = 0; a < 3; ++a) Gc[a][d] = Gn[a];
        const auto sq = [](double x) { return x * x; };
        const double s2 = 2.0 * (sq(Gn[d]) + sq(Gc[b][b]) + sq(Gc[c][c])) + sq(dev[b]) + sq(dev[c]) + sq(shear);
        const double width = std::cbrt(m.dx(lv) * m.dy(lv) * m.dz(lv));
        if (dynamic) {   // (an unrefined periodic box: leaves on both sides)
            const detail::DynamicLES& model = dynamic_->model;
            const double scale = 0.5 * (rhoL + rhoR) * width * width * std::sqrt(s2);
            model.add_flux(Fv_[f], d, area, cp, scale, dev, vf, dT, dynamic_->leaves[static_cast<size_t>(face.left)], dynamic_->leaves[static_cast<size_t>(face.right)]);
            for (const int side : {face.left, face.right}) local = std::max(local, leaf_speed(side, mu + model.viscosity * scale, k_cond + cp * model.diffusivity * scale));
            continue;
        }
        const double mu_t = ns.add_closure_flux(Fv_[f], d, area, 0.5 * (rhoL + rhoR), width * width, heat, s2, Gc, dev, vf, dT);
        for (const int side : {face.left, face.right})
            if (side >= 0) local = std::max(local, leaf_speed(side, mu + mu_t, k_cond + mu_t * heat));
    }
#pragma omp critical(fv_cellles_speed3)
    s_max = std::max(s_max, local);
    }
    return s_max;
}

double CellFluxEngine::viscous_speed_3d(const CellMesh& m, int cb, int ce, const char* in) const {
    const NavierStokes& ns = *phys_.ns;
    const double mu = ns.mu(), gamma = eos_.gamma;
    const double k_cond = eos_.transport_law().thermal_conductivity(mu, ns.prandtl());
    const Field& U = *us_;
    const bool body = has_body();
    double s_max = 0.0;
#pragma omp parallel if (ce - cb >= kOmpMinCellWork)
    {
        double local = 0.0;
#pragma omp for schedule(static) nowait
        for (int c = cb; c < ce; ++c) {
            if ((in && in[c - cb]) || (body && inside_body(c))) continue;   // (the tile sweep takes its bound; the inside of the body has none)
            const int l = m.level[c];
            const double dx = m.dx(l), dy = m.dy(l), dz = m.dz(l);
            // the time-step length of the leaf, 2 / sum 1/h (Simulation::dt_length), and sum 1/h^2 (viscous_residual_3d)
            const double inv_h2 = inv_h2_3d(dx, dy, dz);
            const double L = step_length_3d(dx, dy, dz);
            const State W = eos_.cons_to_prim(U[c]);
            const double rho = W[0];
            const double nu_eff = viscous_nu_eff(mu, k_cond, gamma, rho);
            const double s = viscous_speed_bound(std::max({std::abs(W[1]), std::abs(W[2]), std::abs(W[4])}), eos_.sound_speed(W[3], rho), L, inv_h2, nu_eff);
            local = std::max(local, s);
        }
#pragma omp critical(fv_cellvisc_speed3)
        s_max = std::max(s_max, local);
    }
    return s_max;
}

// The balance of the fluxes of leaf c. Side integrals: sum of (face flux * face measure), one face per side or two (3-D: four, summed in pairs, in slot
// order: a fixed order); the viscous face fluxes are stored times the measure already. A finer face on the side of the leaf: its coarse side uses the
// registered time average (`replace`).
void CellFluxEngine::leaf_balance(const CellMesh& m, int c, bool replace, State& r) const {
    const bool visc = phys_.ns != nullptr;
    if (dim_ == 3) {
        State G[6], H[6];
        for (int s = 0; s < 6; ++s) {
            const int b = m.side_ptr[6 * c + s], e = m.side_ptr[6 * c + s + 1];
            State part[4], vpart[4];
            for (int k = b; k < e; ++k) {
                const int fi = m.side_face[k];
                const CellFace& f = m.faces[fi];
                const bool reg = replace && f.level > m.level[c];
                const State& Fk = reg ? reg_[static_cast<size_t>(reg_slot_[static_cast<size_t>(fi)])] : F_[fi];
                for (int q = 0; q < kNVar; ++q) part[k - b][q] = Fk[q] * f.length;
                if (visc) vpart[k - b] = reg ? regv_[static_cast<size_t>(reg_slot_[static_cast<size_t>(fi)])] : Fv_[fi];
            }
            if (e - b == 1) {
                G[s] = part[0];
                if (visc) H[s] = vpart[0];
            } else {
                for (int q = 0; q < kNVar; ++q) G[s][q] = (part[0][q] + part[1][q]) + (part[2][q] + part[3][q]);
                if (visc)
                    for (int q = 0; q < kNVar; ++q) H[s][q] = (vpart[0][q] + vpart[1][q]) + (vpart[2][q] + vpart[3][q]);
            }
        }
        const double inv_vol = 1.0 / m.volume(c);   // (the sweeps' 1 / cell_volume())
        for (int q = 0; q < kNVar; ++q)
            r[q] = (((0.0 - (G[1][q] - G[0][q])) - (G[3][q] - G[2][q])) - (G[5][q] - G[4][q])) * inv_vol;
        if (visc)   // NavierStokes::viscous_residual_3d, accumulated
            for (int q = 0; q < kNVar; ++q)
                r[q] += (((0.0 + (H[1][q] - H[0][q])) + (H[3][q] - H[2][q])) + (H[5][q] - H[4][q])) * inv_vol;
        return;
    }
    State G[4], H[4];
    for (int s = 0; s < 4; ++s) {
        const int b = m.side_ptr[4 * c + s], e = m.side_ptr[4 * c + s + 1];
        for (int k = b; k < e; ++k) {
            const int fi = m.side_face[k];
            const CellFace& f = m.faces[fi];
            // a finer face on the side of this leaf: its coarse side uses the registered time average
            const bool reg = replace && f.level > m.level[c];
            const State& Fk = reg ? reg_[static_cast<size_t>(reg_slot_[static_cast<size_t>(fi)])] : F_[fi];
            if (k == b)
                for (int q = 0; q < kNVar; ++q) G[s][q] = Fk[q] * f.length;
            else
                for (int q = 0; q < kNVar; ++q) G[s][q] += Fk[q] * f.length;
            if (visc) {
                const State& Vk = reg ? regv_[static_cast<size_t>(reg_slot_[static_cast<size_t>(fi)])] : Fv_[fi];
                if (k == b)
                    H[s] = Vk;
                else
                    for (int q = 0; q < kNVar; ++q) H[s][q] += Vk[q];
            }
        }
    }
    const double inv_area = 1.0 / m.area(c);   // the same multiplication by 1 / area as the sweeps'
    for (int q = 0; q < kNVar; ++q) r[q] = ((0.0 - (G[1][q] - G[0][q])) - (G[3][q] - G[2][q])) * inv_area;
    if (visc)
        for (int q = 0; q < kNVar; ++q) r[q] += ((0.0 + (H[1][q] - H[0][q])) + (H[3][q] - H[2][q])) * inv_area;
}

void CellFluxEngine::gather(const CellMesh& m, int cb, int ce, bool replace, Field& R, const LevelTiles* T) {
    R.resize(static_cast<size_t>(residual_by_leaf ? nleaf_ : ce - cb));
    State* const Rb = R.data() + (residual_by_leaf ? cb : 0);   // the entry of leaf cb
    const bool visc = phys_.ns != nullptr;
    const Field& U = *us_;
    if (phys_.source && phys_.source_unsteady) update_source(m, cb, ce);
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    const bool body = has_body();
    // Nothing to add to the balance of the fluxes: the leaves outside the tiles only. Else all of them; those in tiles cost next to nothing,
    // so short runs in turn give every thread its part of the others. (A chunk size also without tiles: with MSVC the loop is three times
    // faster than under a plain schedule(static).)
    const char* const in = T ? T->in.data() : nullptr;
    const std::vector<int>* const rest = T && !phys_.body && !phys_.source ? &T->rest : nullptr;
    const int count = rest ? static_cast<int>(rest->size()) : ce - cb;
    const int chunk = in && !rest ? 128 : std::max(1, (count + threads - 1) / threads);
    const int least = rest ? kOmpMinHeavyWork : kOmpMinCellWork;
    // One face per side (no finer neighbour): four components at a time, 32 leaves in a batch.
    bool vec = false;
#ifdef FV_SIMD
    vec = detail::simd_available() && (phys_.rhs_sources || (!phys_.body && !phys_.source));
#endif
#pragma omp parallel if (count >= least)
    {
        constexpr int kBatch = 32;
        [[maybe_unused]] const State *F[6 * kBatch], *H[6 * kBatch];   // (unused without the vector kernels)
        [[maybe_unused]] State* out[kBatch];
        int nb = 0, batch_level = 0;
        const auto flush = [&] {
#ifdef FV_SIMD
            if (nb == 0) return;
            const double dx = m.dx(batch_level), dy = m.dy(batch_level), dz = dim_ == 3 ? m.dz(batch_level) : 1.0;
            const double length[3] = {dim_ == 3 ? dy * dz : dy, dim_ == 3 ? dx * dz : dx, dx * dy};
            detail::balance_simd(dim_, F, visc ? H : nullptr, length, 1.0 / (dim_ == 3 ? dx * dy * dz : dx * dy), nb, out);
            nb = 0;
#endif
        };
#pragma omp for schedule(static, chunk)
        for (int k0 = 0; k0 < count; ++k0) {
            const int c = rest ? (*rest)[static_cast<size_t>(k0)] : cb + k0;
            State& r = Rb[c - cb];
            if (body && inside_body(c)) {
                r = State{};
                continue;
            }
            if (cut_ready_ && leaf_cut_[static_cast<size_t>(c)] >= 0) r = cut_R_[static_cast<size_t>(leaf_cut_[static_cast<size_t>(c)])];   // a band cell: the wall's
            else if (!in || !in[c - cb]) {   // (else the tile sweep wrote the balance of the fluxes)
                const int* const side = &m.side_ptr[static_cast<size_t>(ns_) * c];
                if (vec && side[ns_] - side[0] == ns_) {
                    if (nb == kBatch || (nb > 0 && batch_level != m.level[c])) flush();
                    batch_level = m.level[c];
                    for (int s = 0; s < ns_; ++s) {
                        const size_t fi = static_cast<size_t>(m.side_face[side[s]]);
                        F[ns_ * nb + s] = &F_[fi];
                        if (visc) H[ns_ * nb + s] = &Fv_[fi];
                    }
                    out[nb++] = &r;
                } else leaf_balance(m, c, replace, r);
            }
            if (!phys_.rhs_sources && phys_.body) {
                const ConstantBodyForce& bf = *phys_.body;
                r[1] += U[c][0] * bf.gx;
                r[2] += U[c][0] * bf.gy;
                r[3] += U[c][1] * bf.gx + U[c][2] * bf.gy;
                if (bf.gz != 0.0) {
                    r[3] += U[c][4] * bf.gz;
                    r[4] += U[c][0] * bf.gz;
                }
            }
            if (!phys_.rhs_sources && phys_.source)
                for (int q = 0; q < kNVar; ++q) r[q] += src_[c][q];
        }
        flush();
    }
    if (phys_.rhs_sources)
        phys_.rhs_sources->apply(m, U, Rb, cb, ce, stage_time, phys_.source ? &src_ : nullptr);
}

double CellFluxEngine::residual(const CellMesh& m, const Field& U, Field& R) {
    const int N = m.num_leaves(), nf = static_cast<int>(m.faces.size());
    if (N != nleaf_ || static_cast<int>(stencil_.size()) != nf)
        throw std::logic_error("CellFluxEngine::residual: build() was not called for this mesh");
    if (m.block_rule.on()) {   // no faces inside the regular blocks: level by level, with the tiles
        double s_max = 0.0;
        force_state(m, U);   // (a level reads the forced leaves of the others)
        R.resize(static_cast<size_t>(N));
        std::vector<Field> Rl(static_cast<size_t>(m.max_level) + 1);
        const auto present = [&](int l) { return m.level_begin[l + 1] > m.level_begin[l]; };
        for (int l = 0; l <= m.max_level; ++l)   // (a coarse leaf reads the fluxes of the finer level: all levels before the balances)
            if (present(l)) s_max = std::max(s_max, compute_level_fluxes(m, U, l, &Rl[static_cast<size_t>(l)]));
        for (int l = 0; l <= m.max_level; ++l) {
            if (!present(l)) continue;
            Field& own = Rl[static_cast<size_t>(l)];
            gather_level(m, l, false, own);
            std::copy(own.begin(), own.end(), R.begin() + m.level_begin[l]);
        }
        return s_max;
    }
    prepare(m, U, -1);
    if (phys_.ns && phys_.ns->dynamic_model()) update_dynamic_model(m, U);
    double u_target[6];
    side_averages(m, u_target);
    if (cut_ready_ && fallback_on) cut_fallback_flags();
    std::vector<int> outer;   // the faces of the leaves outside the body
    if (has_body())
        collect_indices(0, static_cast<int>(all_faces_.size()), [&](int f) {
            const CellFace& face = m.faces[static_cast<size_t>(f)];
            return !((face.left < 0 || inside_body(face.left)) && (face.right < 0 || inside_body(face.right)));
        }, outer);
    const std::vector<int>& faces = has_body() ? outer : all_faces_;
    double s = fluxes(m, faces, u_target);
    if (phys_.ns) {
        std::vector<int> all(static_cast<size_t>(N));
        for (int c = 0; c < N; ++c) all[c] = c;
        cell_quantities(m, all);
        if (phys_.sst && cut_ready_) {
            cut_gather_inputs();
            cut_fit();
        }
        if (phys_.sst) sst_cells(m, all, cut_ready_);
        const double s_les = viscous_fluxes(m, faces);
        s = std::max(s, phys_.sst ? std::max(sst_wall_fluxes(m, faces), sst_speed(m, 0, N)) : phys_.ns->closure() ? s_les : viscous_speed(m, 0, N));
        if (phys_.sst) sst_fluxes(m, faces);
    }
    if (cut_ready_) cut_pass(m, u_target, s);
    gather(m, 0, N, false, R);
    if (phys_.sst) sst_gather(m, 0, N, false, R.data());
    if (phys_.sst && cut_ready_) sst_links();
    if (cut_ready_) cut_links(R, 0, N);
    return s;
}

double CellFluxEngine::wave_speed(const CellMesh& m, const Field& U) {
    double s = 0.0;
    for (int l = 0; l <= m.max_level; ++l) force_level(m, U, l);   // (with a body a pass reads the forced states of the other levels: after a remesh nobody has made them)
    for (int l = 0; l <= m.max_level; ++l)   // (several ranks with the cut-cell wall: its finest-level pass is collective, every rank runs it)
        if (m.level_begin[l + 1] > m.level_begin[l] || (l == m.max_level && cut_ready_ && cut_allgather)) s = std::max(s, level_fluxes(m, U, l, true, nullptr));
    return s;
}

double CellFluxEngine::compute_level_fluxes(const CellMesh& m, const Field& U, int l, Field* R) { return level_fluxes(m, U, l, R != nullptr, R); }

// `tiles`: the leaves in tiles are left to the tile sweep, their residual written into R (null: not kept, the speed alone is wanted)
double CellFluxEngine::level_fluxes(const CellMesh& m, const Field& U, int l, bool tiles, Field* R) {
    if (m.num_leaves() != nleaf_ || static_cast<int>(stencil_.size()) != static_cast<int>(m.faces.size()))
        throw std::logic_error("CellFluxEngine: build() was not called for this mesh");
    if (m.block_rule.on() && !(tiles && tiles_allowed())) throw std::logic_error("CellFluxEngine: a mesh without faces inside its regular blocks needs their sweeps");
    LevelTiles* T = tiles && tiles_allowed() ? &level_tiles(m, l) : nullptr;
    if (T && T->tiles.empty()) T = nullptr;
    const PassLists lists = pass_lists(m, l, T);
    ProfileScope ps_prep(Section::AmrPrepare);
    if (tiled_pass_.size() != static_cast<size_t>(m.max_level) + 1) {
        tiled_pass_.assign(static_cast<size_t>(m.max_level) + 1, 0);
        tiled_out_.assign(static_cast<size_t>(m.max_level) + 1, nullptr);
    }
    if (T && R) R->resize(residual_by_leaf ? static_cast<size_t>(nleaf_) : T->in.size());
    tiled_pass_[static_cast<size_t>(l)] = T ? 1 : 0;
    tiled_out_[static_cast<size_t>(l)] = T && R ? R->data() : nullptr;
    struct Unforce {   // (forced_in_place: the solid leaves get their states back at the end, whatever happens)
        std::vector<std::pair<int, State>>& saved;
        Field* U;
        ~Unforce() {
            if (U)
                for (const auto& e : saved) (*U)[static_cast<size_t>(e.first)] = e.second;
        }
    } unforce{unforced_, has_body() && forced_in_place ? const_cast<Field*>(&U) : nullptr};
    if (unforce.U) force_solid(m, *unforce.U);
    prepare(m, U, l, &lists.need);
    ps_prep.stop();
    if (phys_.ns && phys_.ns->dynamic_model()) update_dynamic_model(m, U);
    if (cut_ready_ && l == m.max_level) cut_gather_inputs();
    double u_target[6];
    side_averages(m, u_target);
    if (cut_ready_ && fallback_on && l == m.max_level) cut_fallback_flags();   // (before the faces: a flagged link group's faces are first order)
    static const bool check = switch_on("FENICE_CHECK_HALO");
    if ((T || !lists.all) && check) poison_fluxes(m, l);   // (a read of a face left out shows)
    double s_side = 0.0;
    if (T && !T->wall_faces.empty()) {   // the viscous fluxes of the tiles' faces on the sides of the domain
        ProfileScope profile(Section::AmrViscousFaces);
        cell_quantities(m, T->wall_cells);
        s_side = viscous_fluxes(m, *lists.wall_faces);
    }
    if (T && phys_.sst) {   // before the tiles: they read the eddy viscosity
        ProfileScope ps_cells(Section::AmrViscousCells);
        const bool wall = cut_ready_ && l == m.max_level;
        cell_quantities(m, lists.cells);
        if (wall) cut_fit();
        ProfileScope ps_sst(Section::AmrSstCells);
        sst_cells(m, T->model, wall);
        sst_tile_cells(m, *T);
        sst_R_.resize(static_cast<size_t>(nleaf_));
    }
    ProfileScope ps_conv(Section::AmrConvective);
    double s = std::max(s_side, fluxes(m, lists.faces, u_target, T, R));
    ps_conv.stop();
    if (phys_.ns) {
        ProfileScope ps_cells(Section::AmrViscousCells);
        const bool sst_wall_cells = phys_.sst && cut_ready_ && l == m.max_level;
        if (!(T && phys_.sst)) cell_quantities(m, lists.cells);
        if (!T && sst_wall_cells) cut_fit();   // (its gradients in the cells beside the wall)
        if (!T && phys_.sst) {
            ProfileScope ps_sst(Section::AmrSstCells);
            sst_cells(m, vcells_[static_cast<size_t>(l)], sst_wall_cells);
        }
        ps_cells.stop();
        ProfileScope ps_faces(Section::AmrViscousFaces);
        const double s_les = viscous_fluxes(m, lists.faces);
        if (phys_.sst) {
            ProfileScope ps_sst(Section::AmrSstFaces);
            s = std::max({s, sst_wall_fluxes(m, lists.faces), sst_speed(m, lown_b_[static_cast<size_t>(l)], lown_e_[static_cast<size_t>(l)], T ? T->in.data() : nullptr)});
            sst_fluxes(m, lists.faces);
        } else s = std::max(s, phys_.ns->closure() ? s_les : viscous_speed(m, lown_b_[static_cast<size_t>(l)], lown_e_[static_cast<size_t>(l)], T ? T->in.data() : nullptr));
    }
    if (cut_ready_ && l == m.max_level) cut_pass(m, u_target, s);   // the cut-cell wall: its band's faces and residuals
    return s;
}

void CellFluxEngine::gather_level(const CellMesh& m, int l, bool replace, Field& Rl) {
    const bool tiled = static_cast<size_t>(l) < tiled_pass_.size() && tiled_pass_[static_cast<size_t>(l)];
    const LevelTiles* T = tiled ? &tiles_.at(static_cast<size_t>(l)) : nullptr;
    if (T && (Rl.size() != (residual_by_leaf ? static_cast<size_t>(nleaf_) : T->in.size()) || Rl.data() != tiled_out_[static_cast<size_t>(l)])) throw std::logic_error("CellFluxEngine::gather_level: not the residual the last flux pass of the level was given");
    gather(m, lown_b_[static_cast<size_t>(l)], lown_e_[static_cast<size_t>(l)], replace, Rl, T);
    if (phys_.sst) sst_gather(m, lown_b_[static_cast<size_t>(l)], lown_e_[static_cast<size_t>(l)], replace, Rl.data() + (residual_by_leaf ? lown_b_[static_cast<size_t>(l)] : 0), T);
    if (phys_.sst && cut_ready_ && l == m.max_level) sst_links();
    if (cut_ready_ && l == m.max_level) cut_links(Rl, residual_by_leaf ? 0 : lown_b_[static_cast<size_t>(l)], residual_by_leaf ? nleaf_ : lown_e_[static_cast<size_t>(l)]);
}

void CellFluxEngine::clear_registers(const CellMesh& /*m*/, int l) {
    for (int s = reg_level_begin_[static_cast<size_t>(l)]; s < reg_level_begin_[static_cast<size_t>(l) + 1]; ++s) {
        reg_[static_cast<size_t>(s)] = State{};
        regv_[static_cast<size_t>(s)] = State{};
        if (phys_.sst) sst_reg_[static_cast<size_t>(s)] = {0.0, 0.0};
    }
}

void CellFluxEngine::accumulate_registers(const CellMesh& m, int l, double w) {
    // (the coarse-fine faces are all on the face list)
    const bool tiled = static_cast<size_t>(l) < tiled_pass_.size() && tiled_pass_[static_cast<size_t>(l)];
    const std::vector<int>& faces = pass_lists(m, l, tiled ? &tiles_[static_cast<size_t>(l)] : nullptr).faces;
    const int nlist = static_cast<int>(faces.size());
    const bool visc = phys_.ns != nullptr;
#pragma omp parallel for schedule(static) if (nlist >= kOmpMinWork)
    for (int fi = 0; fi < nlist; ++fi) {
        const int f = faces[static_cast<size_t>(fi)];
        if (m.faces[f].kind == CellFaceKind::CoarseFine) {
            const size_t s = static_cast<size_t>(reg_slot_[static_cast<size_t>(f)]);
            for (int q = 0; q < kNVar; ++q) {
                reg_[s][q] += w * F_[f][q];
                if (visc) regv_[s][q] += w * Fv_[f][q];
            }
            if (phys_.sst)
                for (size_t q = 0; q < 2; ++q) sst_reg_[s][q] += w * sst_flux_[static_cast<size_t>(f)][q];
        }
    }
}

void CellFluxEngine::save_registers(int l, Field& conv, Field& visc) const {
    const auto b = static_cast<size_t>(reg_level_begin_[static_cast<size_t>(l)]), e = static_cast<size_t>(reg_level_begin_[static_cast<size_t>(l) + 1]);
    conv.assign(reg_.begin() + b, reg_.begin() + e);
    visc.assign(regv_.begin() + b, regv_.begin() + e);
}

void CellFluxEngine::restore_registers(int l, const Field& conv, const Field& visc) {
    const auto b = static_cast<size_t>(reg_level_begin_[static_cast<size_t>(l)]);
    std::copy(conv.begin(), conv.end(), reg_.begin() + b);
    std::copy(visc.begin(), visc.end(), regv_.begin() + b);
}

void CellFluxEngine::solid_reset(const CellMesh& m, Field& U) const {
    if (!has_body()) return;
    const int N = m.num_leaves();
    // ghost leaves from the fluid, the deeper solid leaves at rest at the reference state (owned leaves); before the wall is ready
    // there are no ghost leaves and every solid leaf is reset
    if (ghost_ready_) fill_ghost_leaves(U, U, owned_mask_.empty() ? nullptr : &owned_mask_);
    const State deep = eos_.prim_to_cons({ibm_rho_ref_, 0.0, 0.0, ibm_p_ref_, 0.0});
    const char *const s0 = solid_.data(), *const end = s0 + N;
    for (const char* s = s0; s != end && (s = static_cast<const char*>(std::memchr(s, 1, static_cast<size_t>(end - s)))) != nullptr; ++s) {
        const int c = static_cast<int>(s - s0);
        if (!(ghost_ready_ && ghost_leaf_mask_[static_cast<size_t>(c)]) && (owned_mask_.empty() || owned_mask_[c])) {
            if (phys_.ibm_velocity) {   // a moving body: the deep leaves ride with it
                double bu = 0.0, bv = 0.0, bw = 0.0;
                phys_.ibm_velocity(m.xc(c), m.yc(c), m.dim == 3 ? m.zc(c) : 0.0, bu, bv, bw);
                U[c] = eos_.prim_to_cons({ibm_rho_ref_, bu, bv, ibm_p_ref_, bw});
            } else {
                U[c] = deep;
            }
        }
    }
}

}   // namespace fv
