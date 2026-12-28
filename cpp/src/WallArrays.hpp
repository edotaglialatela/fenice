// Internal: the cut-cell wall's own tables (CutWall3Data.hpp) as the arrays of WallTables.hpp, for the graphics card.
#pragma once

#include <vector>

#include "Device.hpp"
#include "WallTables.hpp"
#include "fv/CutWall.hpp"

namespace fv {

// The tables of the wall of a body at rest, in the CPU's memory, which `memory` owns: one block per array. They hold for the life of the wall.
struct WallArrays3 {
    WallTable3 table{};
    std::vector<std::vector<double>> memory;
    std::vector<int> cells;       // the zone: cells of the wall's window
    std::vector<int> outer;       // the places in the zone outside the band whose states the redistribution reads
    std::vector<int> band_of;     // of a place in the zone: its band cell, -1
    bool implicit = false;        // some small cell has implicit viscous terms
    std::vector<char> parted;     // of band cell k, side s at [s bands + k]: 1, its viscous flux is not the flow's (CutWall3::skipped_faces)
    // After CutWall3::implicit_setup, where the run has viscous terms.
    explicit WallArrays3(const CutWall3& wall);
    // The table on a device, in one piece of its memory: `block`, of `bytes`, made larger where it is too small.
    WallTable3 on(Device& d, void*& block, size_t& bytes) const;
};

}   // namespace fv
