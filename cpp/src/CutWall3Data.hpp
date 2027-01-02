// Internal: what the 3-D cut-cell wall holds (CutWall3::data): its tables, made once by its setup, and the fields of its last pass. Read by
// CutWall3.cpp, by the graphics card's copy of the wall (WallArrays.cpp) and by the tests.
#pragma once

#include <array>
#include <stdexcept>
#include <vector>

#include "WallTables.hpp"
#include "fv/CutWall.hpp"

namespace fv {

// The momentum (or velocity) of a mirror image along `axes` (kMirrorY, kMirrorZ).
inline void mirror_state(State& u, unsigned char axes) {
    if (axes & kMirrorY) u[2] = -u[2];
    if (axes & kMirrorZ) u[4] = -u[4];
}
inline bool mirror_odd(int q, unsigned char axes) { return (q == 2 && (axes & kMirrorY)) || (q == 4 && (axes & kMirrorZ)); }
// The same for a symmetric tensor xx, xy, xz, yy, yz, zz (second moments, curvature): the parts with one index along a mirrored axis.
inline void mirror_moments(double* m, unsigned char axes) {
    const bool y = (axes & kMirrorY) != 0, z = (axes & kMirrorZ) != 0;
    if (y) m[1] = -m[1];
    if (z) m[2] = -m[2];
    if (y != z) m[4] = -m[4];
}

// The quadratic velocity fit of a band cell (Band3::quad): the weights of the neighbours, of the cell itself, of the walls with wr.
struct Quad3 {
    double qn[26][9] = {}, qs[9] = {}, qr[9] = {};
};

// A cell of the band (a cut cell or a fluid neighbour of one across a face): its position, its fluid neighbours in the 3 x 3 x 3 block and
// the inverse of their least-squares matrix; the wall rows of the cut cells of the block; its six faces; with use_viscous its quadratic
// velocity fit (Quad3). Neighbours and cells are zone slots.
struct Band3 {
    int cell = 0, slot = 0, cutk = -1;
    // every point is kept as its offset from where the cell's average sits, made of the offsets inside cells and whole numbers of cells
    // (so every layer of an extruded body does the same arithmetic)
    int n = 0;
    int nb[26] = {};
    double d[26][3] = {}, w[26] = {};
    unsigned char nf[26] = {};   // the neighbour is a mirror image beyond a wall: the axes whose velocity is reversed (kMirrorY, kMirrorZ), kRoad beyond a road
    unsigned char nm[26] = {};   // the axes the neighbour is mirrored along (its moments reversed as mirror_moments does)
    unsigned char ns[26] = {};   // the steps from the cell to it and nm (packed_steps)
    bool pr[26] = {};   // neighbours e and e + 1 are the -dz / +dz pair of one offset (summed together first)
    double inv[6] = {};
    bool walled = false;
    int nw = 0;
    double wn[27][3] = {}, wd[27][3] = {}, wv[27] = {};
    int wc[27] = {};              // the cut cell of the wall (of the geometry's list): its curvature is Cut3::bend's
    unsigned char wm[27] = {};    // the axes the wall is mirrored along
    unsigned char ws[27] = {};    // the steps from the cell to that of the wall and wm (packed_steps)
    bool wpr[27] = {}, wr[27] = {};   // wr: the wall of an image beyond a road, which moves at twice the road's speed
    double invs[6] = {};
    double invv[81] = {};
    bool quad = false;
    double M[6] = {};
    // its faces (x-, x+, y-, y+, z-, z+): aperture, the point of the wetted part, the face (global index; -1 on a side of the domain), the
    // neighbour (global cell; -1 on a side) and its band index (-1: not a band cell)
    double fb[6] = {}, fd[6][3] = {};
    int fg[6] = {}, fn[6] = {}, fk[6] = {};
    int wall_sample = -1;
    unsigned char wall_sample_flip = 0;   // the axes the sample is mirrored along, in planes of symmetry
    double wall_sample_h = 0.0, wall_sample_offset[3] = {};
    double wdo[3] = {0.0, 0.0, 0.0};   // a cut cell: the offset of its own wall's midpoint
};

// A small cut cell's neighbourhood (weighted state redistribution, as in 2-D): its other members, weights and weighted centroid, and the
// cells (zone slots) whose neighbourhoods give its gradient.
struct Srd3 {
    int slot = 0;
    int nm = 0;
    int mem[26] = {};
    unsigned char mf[26] = {};   // the axes the member is mirrored along (0: the cell mem itself), in planes of symmetry: their momentum reversed
    double beta = 0.0, vhat = 0.0;
    double xr[3] = {0.0, 0.0, 0.0};   // the weighted centroid, from the centre of the small cell
    double d0[3] = {0.0, 0.0, 0.0}, dm[26][3] = {};   // the offsets of the cell and of its members from that centroid
    int nk = 0;
    int k[124] = {};
    double d[124][3] = {}, w[124] = {};
    unsigned char kf[124] = {};   // the axes whose momentum is reversed (beyond a road too: the redistribution exchanges no momentum with it)
    bool kpr[124] = {};
    double inv[6] = {};
    bool grad = false;
    double wp[3] = {0.0, 0.0, 0.0};   // the wall point of the small cell: its rigid velocity is the wall's momentum in the limiter's range
};

// What the neighbourhoods give their cells (CutWall2::SrdLinear): averages, limited slopes, the scalars' means per unit mass.
struct CutWall3::SrdLinear {
    std::vector<State> Q;
    std::vector<std::array<State, 3>> g;
    std::vector<std::array<double, 2>> mean;
    // neighbourhood s's linear state at offset od from its centroid
    double at(size_t s, const double* od, int q) const {
        double v = Q[s][static_cast<size_t>(q)];
        for (size_t a = 0; a < 3; ++a) v += g[s][a][static_cast<size_t>(q)] * od[a];
        return v;
    }
};

struct CutWall3::Cut3 {
    CutGeometry3 g;
    std::vector<int> zone;                        // global cells, ascending
    std::vector<int> slot;                        // per cell of the window: its zone slot (-1 outside the zone)
    Field Uz;                                     // the zone's states
    std::vector<double> alpha, lalpha;            // per slot: fluid fraction, and with the linked slivers' (their master's control volume)
    std::vector<int> cutk, band_of, link, srd_of, srd_count;
    std::vector<double> srd_alpha;
    std::vector<std::array<double, 3>> rel;       // per slot: where the average sits (fluid centroid, or the centre), from the cell's centre
    std::vector<std::vector<int>> groups;         // the link groups (global cells, master first)
    std::vector<Band3> band;
    std::vector<Quad3> quad;                      // per band cell where the gas sticks to the wall; else empty
    std::vector<std::array<double, 6>> bend;      // where the gas slides, per cut cell: the curvature of its wall
    std::vector<Srd3> srd;
    std::vector<int> touched;                     // slots the redistribution writes
    std::vector<int> touched_slot;                // per slot: its index in `touched` (-1)
    // per band cell and residual: the primitive state, the unlimited gradient (per axis), the limited one, the quadratic fit's H per
    // velocity component (xx, xy, xz, yy, yz, zz; zero for a linear fit)
    std::vector<State> W;
    std::vector<std::array<State, 3>> ug, lg;
    std::vector<State> lo, hi;   // the range of the cell and its neighbours, for the limiter
    // what the viscous fluxes read of a band cell at each of its faces: T with its gradient, the velocity its fit gives at the cell's position, the eddy viscosity
    struct ViscousPoint {
        double T, gT[3], u[3], mu_t;
    };
    std::vector<ViscousPoint> vp;
    std::vector<std::array<double, 18>> H;
    std::vector<State> Rpre, Rv;
    SrdLinear of_states, of_change, of_scalars;
    Field D, DT;   // the change of a stage (zone slots)
    std::vector<State> acc;
    bool grad = false;
    int fallback = 0, linear = 0;
    std::vector<State> remote;
    // the viscous sweep's left-out faces, for the mesh they were made for
    std::array<std::vector<std::vector<int>>, 3> skip;
    int skip_key[4] = {-1, -1, -1, -1};
    bool zper = false;                            // periodic z: a band cell's z face on a side has its twin across the seam
    Field Rsweep;                                 // use_viscous: the viscous sweep's residual without the left-out faces
    std::vector<State> Rvx;                       // per band cell: the fits' face fluxes and the wall shear (not divided by the volume)
    int s(int c) const {
        const int t = c >= 0 && static_cast<size_t>(c) < slot.size() ? slot[static_cast<size_t>(c)] : -1;
        if (t < 0) throw std::logic_error("cut-cell wall (3-D): a cell its operations read lies outside its zone");
        return t;
    }
};

}   // namespace fv
