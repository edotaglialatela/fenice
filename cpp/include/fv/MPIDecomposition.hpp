// MPI 1-D strip decomposition with halo exchange.
// Y-direction (row strips) when every rank gets >= kHaloDepth rows, otherwise
// X-direction (column strips).
#pragma once

#ifdef FV_USE_MPI

#include <mpi.h>

#include "fv/Core.hpp"
#include "fv/Schemes.hpp"

namespace fv {

// Splits the global nx x ny mesh into contiguous strips, one per rank.
class MPIDecomposition {
public:
    // Decomposition over `comm`; throws if no direction gives every rank `halo` cells (the depth of the halos it exchanges: kHaloDepth, or 3
    // for WENO5-Z, which reads three cells across an interface).
    MPIDecomposition(int nx, int ny, MPI_Comm comm, int nz = 1, int halo = kHaloDepth);

    // Rank 0's global field -> each rank's local strip.
    Field scatter(const Field& U_global) const;
    // Local strips -> global field on rank 0 (empty elsewhere).
    Field gather(const Field& U_local) const;

    // Exchange halo_depth slices; has_lo/has_hi report whether a neighbour
    // (or periodic wrap) exists.  Layouts match Halos (Schemes.hpp).
    void exchange_halos(const Field& U_local, bool periodic, Field& halo_lo, Field& halo_hi, bool& has_lo,
                        bool& has_hi) const;

    // The same point-to-point exchange for buffers the caller has packed: `send_lo` goes to the lower neighbour (or, periodic, the last
    // rank), `send_hi` to the higher one; `halo_lo` / `halo_hi` receive what they sent (same size as `send_lo`).
    void exchange_rows(const Field& send_lo, const Field& send_hi, bool periodic, Field& halo_lo, Field& halo_hi, bool& has_lo,
                       bool& has_hi) const;

    // The same for the one-double-per-cell flags of a strip (positivity_fallback): `flags` has the strip's cells; the halos come back as States
    // whose slot 0 is the flag (the other slots 0), the layout exchange_halos gives, with a fifth of its message.
    void exchange_flags(const std::vector<char>& flags, bool periodic, Field& halo_lo, Field& halo_hi, bool& has_lo, bool& has_hi) const;

    // Global maximum of v over all ranks.
    double allreduce_max(double v) const;

    // Every rank's `mine` concatenated in rank order, on every rank.
    void allgather(const std::vector<double>& mine, std::vector<double>& all) const;

    // Rank owning global cell c ((k ny + j) nx + i), and its index in that rank's strip (-1 on other ranks).
    int owner(int c) const;
    int local_index(int c) const;
    // Plan for fetching single cells of other strips by global index (e.g. the interpolation cells of immersed-boundary ghost
    // cells, which may lie several strips away). Collective; `want` may contain own cells (ignored) and repeats.
    struct CellFetch {
        std::vector<int> want;                       // the remote cells, sorted
        std::vector<int> send_local;                 // local indices of the cells this rank sends, grouped by destination
        std::vector<int> scount, sdispl, rcount, rdispl;
    };
    // The plan for the cells `want` (collective).
    CellFetch plan_fetch(std::vector<int> want) const;
    // Collective: out[k] = state of plan.want[k] from its owner's U_local.
    void fetch(const CellFetch& plan, const Field& U_local, std::vector<State>& out) const;

    MPI_Comm comm;                               // communicator
    int rank = 0, n_ranks = 1;                   // this rank, number of ranks
    int nx, ny, nz = 1;                          // global mesh size (strips span all z layers)
    char dir = 'y';                              // 'y': row strips, 'x': column strips
    int halo_depth = kHaloDepth;                 // slices per halo exchange (and the fewest cells of a strip)
    int nx_local = 0, ny_local = 0;              // size of this rank's strip
    int i_start = 0, j_start = 0;                // global index of the strip's first column / row
    bool is_lo_rank = true, is_hi_rank = true;   // bottom/top (y) or left/right (x)
    std::vector<int> counts, offsets;            // rows (y) or columns (x) per rank

private:
    // The point-to-point exchange of `cnt` doubles each way (the part of exchange_rows that does not depend on the element type).
    void exchange_raw(const double* send_lo, const double* send_hi, int cnt, double* lo, double* hi, bool periodic, bool& has_lo,
                      bool& has_hi) const;
    // The block of rank r in the global field as a committed datatype, and the global index of its first cell.
    MPI_Datatype block_type(int r, long long& first) const;
    // Buffers kept between calls (the exchange runs every stage)
    mutable Field send_lo_, send_hi_;
    mutable std::vector<double> fsend_lo_, fsend_hi_, frecv_lo_, frecv_hi_;
};

}   // namespace fv

#endif   // FV_USE_MPI
