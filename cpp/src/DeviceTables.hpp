// Internal: the leaves of a mesh and the cells its stencils read besides them, as the kernels of the graphics card want them (CellTable of
// DeviceKernels.hpp). Made on the CPU from the codes of the engine after every change of the leaves.
#pragma once

#include <vector>

#include "fv/Boundaries.hpp"
#include "fv/CellFlux.hpp"

namespace fv {

// Every state has a place in one range of numbers: the leaves (the mesh's order), then
//  - the jump cells: for each face between a fine and a coarser leaf the cell the fine leaf sees across it, made of the coarse leaf. The 2 (3-D: 4)
//    of one side of a coarse leaf make a slot, in the order of its finer leaves; the slots go by the fine level, then the side of the fine leaves;
//  - the mean cells: blocks of finer leaves, by the level of the block, each the mean of its children (leaves or mean cells);
//  - the ghost cells beyond the sides that are not periodic, by the level of the leaf beside the side, then the side, then the layer.
struct DeviceTables {
    // What belongs to the leaves of one level.
    struct Level {
        int first = 0, count = 0;              // its leaves
        int first_slot = 0, slots = 0;         // the slots whose fine leaves are of the level
        int first_mean = 0, means = 0;         // the mean cells of its size, counted from the first mean cell
        int first_ghost = 0, ghosts = 0;       // the ghost cells of its leaves, counted from the first ghost cell
        int beside[6] = {}, side_ghost[6] = {};   // per side the leaves beside it and the first of their ghost cells (its number)
        int low_jump[3] = {}, low_jumps[3] = {};  // per axis the jump cells across the lower side of the level's leaves (the number of the first)
        int first_coarse = 0, coarse = 0;      // in coarse_list: the coarser leaves of its slots, each once
        int first_band = 0, band = 0;          // in band_list: its leaves that the finer levels read
    };
    int dim = 2, sides = 4, per_slot = 2;
    int leaves = 0, slots = 0, jumps = 0, means = 0, ghosts = 0;
    std::vector<Level> level;
    int top = 0;                               // the finest level with leaves
    bool layered[6] = {};                      // the reconstruction reads ghost layers beyond this side

    std::vector<int> neighbour;                // of leaf c in direction s (2 axis + upper) at [s leaves + c]
    std::vector<int> stands_for;               // of cell leaves + k at [k]: the coarse leaf of a jump cell, the cell a ghost cell mirrors
    std::vector<int> fine;                     // the fine leaf of each jump cell
    // Per slot k at [e slots + k]: the cells round its coarse leaf (kAround of them: across its sides, -1 beyond one of the domain, then the
    // diagonal ones of each pair of axes, the first of them -1 where the leaf has no quadratic), then the side of the fine leaves.
    std::vector<int> around;
    std::vector<int> child;                    // of mean cell v, child q at [q means + v]
    std::vector<int> slot_of;                  // [6 v + s]: the slot of the leaf that has mean cell v across its side s (-1: none)
    std::vector<unsigned char> finer;          // per leaf the sides with finer leaves (bit s)
    std::vector<unsigned char> ghost_kind;     // per ghost cell its side + 8 layer
    std::vector<char> plain;                   // leaves beside a side with plain fluxes (CellFluxEngine::plain_sides; empty: none)
    std::vector<int> coarse_list, band_list;
    struct Averaged {   // a side with an average: its leaves in average_list
        int side;
        size_t first, count;
    };
    std::vector<Averaged> averaged;
    std::vector<int> average_list;
    std::vector<double> average_weight;

    int first_jump() const { return leaves; }
    int first_mean() const { return leaves + jumps; }
    int first_ghost() const { return leaves + jumps + means; }
    int cells() const { return leaves + jumps + means + ghosts; }
    static constexpr int around_count(int dim) { return dim == 3 ? 18 : 8; }

    // For the mesh as it is; `layers`: a reconstruction with boundary_order = 2.
    void build(const CellMesh& m, const CellFluxEngine& engine, const BoundaryManager& bc, bool layers, int plain_sides);
};

}   // namespace fv
