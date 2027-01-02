// Internal: the cut-cell wall of a body at rest as the kernels of WallKernels.inl read it: the tables CutWall3 (CutWall3Data.hpp) or CutWall2 made, one array
// per variable; in 2-D what belongs to the z axis is zero. No standard header: the compiler of the graphics card reads this file too. WallArrays.hpp fills it.
#pragma once

namespace fv {

// The axes along which a cell is seen as its mirror image: bit a for axis a. The momentum (or velocity) along them is reversed.
constexpr unsigned char kMirrorY = 2, kMirrorZ = 4;
// Beyond a y side that moves along x (a road) the fits see the velocity reversed about the side's, as its ghost cells hold it: with this bit u is 2 x the speed of
// the side less u, and the axes above are those reversed in all.
constexpr unsigned char kRoad = 1;
// The steps di, dj, dk (-1, 0, 1) from a cell to one of the cells round it and the axes that one is mirrored along, in one number.
constexpr unsigned char packed_steps(int di, int dj, int dk, int mirrored) {
    return static_cast<unsigned char>((di + 1) | (dj + 1) << 2 | (dk + 1) << 4 | (mirrored & kMirrorY ? 64 : 0) | (mirrored & kMirrorZ ? 128 : 0));
}

// The table of the equilibrium wall law (CutWall3::wall_ratios): ln(u_tau / U) at kWallReNodes values of ln re between the two limits (the fastest) by kWallBetaNodes values of beta
// from 0 to kWallBetaMax, re = rho_w U h / mu and beta = 1 - T / T_w at the sample. Below kWallReMin the shear is the laminar mu U / h.
// (Still fluid beside a wall is at low re: it must not fall to the solve, 1000 times the cost.)
constexpr double kWallReMin = 1.e-5, kWallReMax = 1.e7, kWallBetaMax = 0.5;
constexpr int kWallReNodes = 440, kWallBetaNodes = 21;
// The card has the table alone. The shear beyond it, where the CPU solves the equation, and the speed that stops the run then.
constexpr double kNoWallLaw = 1e300, kNoWallSpeed = 1e30;

// Cells are places in the wall's zone (`zone` of them), band cells and small cells' neighbourhoods are counted from 0. Entry x of item k of n items
// stands at [x n + k]. Lists of an item end with their number, or with -1.
struct WallTable {
    int dim, zone, bands, faces, smalls, writes;   // faces: the viscous ones, first those between two band cells (`pairs`), then those on a plane of symmetry
    int pairs;
    int cuts;                        // the walls of the fits: one per cut cell of the geometry (3-D), one per band cell and wall (2-D)
    bool viscous;                    // the run has viscous terms
    bool no_slip;                    // the fits hold the gas at the wall, else it slides
    bool wall_law;                   // the shear of a cut cell is that of the wall law
    bool quadratic;                  // some band cell has a quadratic fit: without one the tables quad* and the field WallFields::H do not exist
    bool road[2];                    // the lower, the upper y side moves along x
    double h, volume, blend;         // the smallest side of a cell; its volume; the shock sensor of the wall pressure
    double area[3], side[3];         // of its faces across x, y, z; its sides

    // The fit of a band cell (Band3); a sliver takes that of its master (fit_of)
    const int *cell, *fit_of, *neighbours, *neighbour, *walls, *wall;   // wall: the places in wall_normal and wall_bend
    const unsigned char *mark, *wall_mark, *kind;   // 1: summed with the next one first, + 2 x the axes of a mirror image (kMirrorY, kMirrorZ, kRoad; a wall: kRoad, and the axes its normal and curvature are mirrored along); kind: 1 with walls, 2 quadratic velocity
    // The offset of a neighbour or of a wall from the cell's position: in 2-D as such (pull: times the weight; wall_offset). In 3-D made where it is
    // read (fit_offset) from the steps to the cell it lies in (packed_steps) and its place from that cell's centre (position: of a zone cell; wall_place: of a wall; x, y, z side by side, a cell reads those of many others).
    const double *pull;
    const unsigned char *step, *wall_step;
    const double *weight, *position, *wall_place;
    const double *inv, *inv_scalar, *inv_velocity, *wall_normal, *wall_offset, *wall_weight, *wall_bend;
    const double *quad, *quad_self, *quad_road, *moment;   // (quad*: with `quadratic`) quad_road: the weight of the walls beyond a road, which move at twice its speed
    // its six faces and, of a cut cell, its wall
    const int *across;               // the cell beyond a face, -1 on a side of the domain
    const double *wet, *face_offset, *wall_point;
    const int *is_cut;               // 1: a cut cell
    const double *wall_vector, *fluid, *fluid_cut;   // fluid: the fluid fraction; fluid_cut: of the geometry's list
    const double *bound, *bound_viscous;             // what the cell's speed is divided by for the time step (0: it does not count)
    const double* sample_height;     // with a wall law: of the cell a cut cell reads it in (WallArrays::sample) the distance from the wall and the axes it is mirrored along
    const unsigned char* sample_mark;

    // viscous faces, and of a band cell its faces (2 face + 1 where it is the upper cell). On a plane of symmetry the lower or the upper cell is -1: the image
    // In 2-D the six places of a band cell are the terms of its sum in their order: -1 none, -2 - s the flux of the flow through side s. And the
    // lengths and offsets that CutWall2 has as such: of its wall vector; of a face the middle between the two positions from each of them, the
    // face's point from that middle, the unit vector from one position to the other and their distance (nine numbers).
    const int *lower, *upper, *face_axis, *band_faces;
    const double *face_area, *wall_length, *between;
    // link groups: of a band cell the band cells whose balances are averaged (itself alone: none), and their volumes; the implicit terms
    const int *group;
    const double *group_volume, *implicit;
    int group_size;

    // the redistribution (Srd3): the averages, the gradients
    const int *small_cell, *members, *member, *around, *nearby;    // nearby: a cell, or -1 - a neighbourhood
    const unsigned char *nearby_mark, *sloped, *member_mark;       // nearby_mark: as `mark`; member_mark: the axes a member is mirrored along
    const double *share_self, *share, *total, *self_offset, *member_offset, *nearby_pull, *inv_small;   // nearby_pull: weight x offset
    // the cells written after a stage: the band, the cells the redistribution changes, the slivers. `source`: the cell itself or its master
    const int *write, *source, *own, *share_begin, *share_of;   // own: the source's own neighbourhood, -1
    const double *keep, *share_weight, *share_offset;
    const unsigned char *touched, *share_mark;      // share_mark: as member_mark
    int wide, wide_walls, wide_members, wide_nearby, shares;   // the longest lists

    // f(pointer, count) for every array.
    template <class F>
    void each(F&& f) {
        const long long b = bands, v = faces, s = smalls, w = writes;
        f(cell, b); f(fit_of, b); f(neighbours, b); f(neighbour, wide * b); f(walls, b);
        f(mark, wide * b); f(wall_mark, wide_walls * b); f(kind, b); f(pull, dim == 2 ? 3 * wide * b : 0);
        f(step, dim == 3 ? wide * b : 0); f(wall_step, dim == 3 ? wide_walls * b : 0); f(weight, dim == 3 ? wide * b : 0); f(position, dim == 3 ? 3ll * zone : 0); f(wall_place, dim == 3 ? 3ll * cuts : 0);
        f(inv, 6 * b); f(inv_scalar, 6 * b); f(inv_velocity, 81 * b); f(wall, wide_walls * b); f(wall_normal, 3ll * cuts); f(wall_offset, dim == 2 ? 3 * wide_walls * b : 0);
        f(wall_weight, wide_walls * b); f(wall_bend, no_slip ? 0 : 6ll * cuts); f(quad, quadratic ? 9 * wide * b : 0); f(quad_self, quadratic ? 9 * b : 0); f(quad_road, quadratic && (road[0] || road[1]) ? 9 * b : 0); f(moment, 6 * b);
        f(across, 6 * b); f(wet, 6 * b); f(face_offset, 18 * b); f(wall_point, 3 * b); f(is_cut, b); f(wall_vector, 3 * b); f(fluid, b); f(fluid_cut, b);
        f(bound, b); f(bound_viscous, b); f(sample_height, wall_law ? b : 0); f(sample_mark, wall_law ? b : 0);
        f(lower, v); f(upper, v); f(face_axis, v); f(band_faces, 6 * b); f(face_area, v); f(wall_length, dim == 2 ? b : 0); f(between, dim == 2 ? 9 * v : 0);
        f(group, group_size * b); f(group_volume, group_size * b); f(implicit, 3 * b);
        f(small_cell, s); f(members, s); f(member, wide_members * s); f(around, s); f(nearby, wide_nearby * s); f(nearby_mark, wide_nearby * s); f(sloped, s); f(member_mark, wide_members * s);
        f(share_self, s); f(share, wide_members * s); f(total, s); f(self_offset, 3 * s); f(member_offset, 3 * wide_members * s);
        f(nearby_pull, 3 * wide_nearby * s); f(inv_small, 6 * s);
        f(write, w); f(source, w); f(own, w); f(share_begin, w + 1); f(share_of, static_cast<long long>(shares)); f(keep, w);
        f(share_weight, static_cast<long long>(shares)); f(share_offset, 3ll * shares); f(touched, w); f(share_mark, static_cast<long long>(shares));
    }
};

// The faces of the band cells: between two leaves, or on a side of the domain where the wall gives the states (CutWall3::gives_side). A face belongs to the cell below it, as in FaceCells.
struct WallFaceTable {
    int count;
    const int *left, *right;         // the cells on its two sides
    const int *fit_left, *fit_right; // the band cell whose fit gives the state of a side, -1: the reconstruction of the flow
    const unsigned char* axis;
    const unsigned char* parted;     // 0: the viscous flux of the flow stays, 2: the same on a side of the domain; 1: the wall makes it, or there is none
    const int* of;                   // of band cell k, side s: its face at [s bands + k], or -1 - the cell that owns it
};

}   // namespace fv
