// Internal: the cut-cell wall's own tables (CutWall2, CutWall3Data.hpp) as the arrays of WallTables.hpp, for the graphics card.
#pragma once

#include <array>
#include <utility>
#include <vector>

#include "Device.hpp"
#include "WallTables.hpp"
#include "fv/CutWall.hpp"

namespace fv {

// The tables of the wall of a body at rest, in the CPU's memory, which `memory` owns: one block per array. They hold for the life of the wall.
struct WallArrays {
    WallTable table{};
    std::vector<std::vector<double>> memory;
    std::vector<int> cells;       // the zone: cells of the wall's window
    std::vector<int> outer;       // the places in the zone outside the band whose states the redistribution reads
    std::vector<int> band_of;     // of a place in the zone: its band cell, -1
    std::vector<int> band_of_cut; // of a cut cell of the geometry's list (3-D): its band cell, -1
    std::vector<int> sample;      // with a wall law: the cell of the wall's window a band cell reads it in, -1 (it may lie outside the zone)
    bool implicit = false;        // some small cell has implicit viscous terms
    bool given[6] = {false, false, false, false, true, true};   // the wall gives the states of its faces on this side of the domain (CutWall3::gives_side)
    std::vector<char> parted;     // of band cell k, side s at [s bands + k]: 1, its viscous flux is not the flow's (CutWall3::skipped_faces)
    // After implicit_setup, where the run has viscous terms.
    explicit WallArrays(const CutWall3& wall);
    explicit WallArrays(const CutWall2& wall);
    // The table on a device, in one piece of its memory: `block`, of `bytes`, made larger where it is too small.
    size_t bytes() const;   // of that piece
    WallTable on(Device& d, void*& block, size_t& bytes) const;
    // Gives back the tables but those a DeviceFlow reads here when the mesh changes (cell, is_cut, wet); the others are null after it.
    void release_uploaded();

private:
    struct Small {   // a small cell's neighbourhood: the weight of its other members, their places in the zone, offsets and the axes they are mirrored along
        double beta = 0.0;
        std::vector<int> member;
        std::vector<std::array<double, 3>> offset;
        std::vector<unsigned char> mirror;
    };
    template <class P>
    auto make(P& p, size_t count);
    // The link groups and the implicit terms: per group its band cells and their volumes; per implicit cell its band cell and terms.
    void links(const std::vector<std::vector<std::pair<int, double>>>& groups, const std::vector<std::pair<int, std::array<double, 3>>>& terms);
    // The cells written after a stage, and `outer`, from arrays over the zone: the master of a linked cell (-1), a cell's own neighbourhood (-1), its weight
    // there, the neighbourhoods it is in, whether the redistribution changes it; `read` are the cells the averages and gradients read.
    void written(const std::vector<int>& link, const std::vector<int>& own, const std::vector<double>& keep, const std::vector<int>& count, const std::vector<char>& touched,
                 const std::vector<Small>& small, std::vector<char> read);
};

}   // namespace fv
