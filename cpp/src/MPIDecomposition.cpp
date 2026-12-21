#ifdef FV_USE_MPI

#include "fv/MPIDecomposition.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace fv {

namespace {
constexpr int kTagUp = 10;     // lower rank -> higher rank
constexpr int kTagDown = 20;   // higher rank -> lower rank
constexpr int kDoublesPerCell = kNVar;
}   // namespace

MPIDecomposition::MPIDecomposition(int nx_, int ny_, MPI_Comm c, int nz_, int halo) : comm(c), nx(nx_), ny(ny_), nz(nz_), halo_depth(halo) {
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_ranks);
    if (n_ranks > std::max(nx, ny))
        throw std::invalid_argument("n_ranks (" + std::to_string(n_ranks) + ") exceeds both nx (" + std::to_string(nx) +
                                    ") and ny (" + std::to_string(ny) + "). Reduce the number of MPI ranks.");
    // Prefer row strips; each strip needs >= halo_depth cells for the halo exchange.
    // (Choosing 'y' whenever ny >= n_ranks would allow 1-row strips, whose halo
    // exchange reads uninitialised memory.)
    if (ny >= halo_depth * n_ranks || (n_ranks == 1))
        dir = 'y';
    else if (nx >= halo_depth * n_ranks)
        dir = 'x';
    else
        dir = (ny >= nx) ? 'y' : 'x';   // rejected below
    const int n = (dir == 'y') ? ny : nx;
    const int base = n / n_ranks, rem = n % n_ranks;
    counts.resize(n_ranks);
    offsets.resize(n_ranks);
    for (int r = 0, off = 0; r < n_ranks; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
        offsets[r] = off;
        off += counts[r];
    }
    // The halo exchange sends halo_depth slices, so every strip needs at least that many.
    if (n_ranks > 1 && counts.back() < halo_depth)
        throw std::invalid_argument("Each MPI rank needs at least " + std::to_string(halo_depth) +
                                    " cells across its strip (" + std::to_string(n) + " cells over " +
                                    std::to_string(n_ranks) + " ranks). Reduce the number of MPI ranks.");
    if (dir == 'y') {
        ny_local = counts[rank];
        nx_local = nx;
        j_start = offsets[rank];
    } else {
        nx_local = counts[rank];
        ny_local = ny;
        i_start = offsets[rank];
    }
    is_lo_rank = (rank == 0);
    is_hi_rank = (rank == n_ranks - 1);
}

namespace {
constexpr int kTagBlock = 30;   // scatter / gather blocks
}   // namespace

// The block of rank r inside the global field, as a datatype (in units of the doubles of a State): row strips are nz runs of
// counts[r] * nx cells, column strips nz * ny runs of counts[r] cells; `first` is the global index of the block's first cell.
MPI_Datatype MPIDecomposition::block_type(int r, long long& first) const {
    MPI_Datatype t;
    if (dir == 'y') {
        MPI_Type_vector(nz, counts[r] * nx * kDoublesPerCell, ny * nx * kDoublesPerCell, MPI_DOUBLE, &t);
        first = static_cast<long long>(offsets[r]) * nx;
    } else {
        MPI_Type_vector(nz * ny, counts[r] * kDoublesPerCell, nx * kDoublesPerCell, MPI_DOUBLE, &t);
        first = offsets[r];
    }
    MPI_Type_commit(&t);
    return t;
}

Field MPIDecomposition::scatter(const Field& U_global) const {
    Field local(static_cast<size_t>(nx_local) * ny_local * nz);
    const int mine = static_cast<int>(local.size()) * kDoublesPerCell;
    if (dir == 'y' && nz == 1) {
        // the strips of a 2-D row decomposition are contiguous in the global field: no packed copy
        std::vector<int> sc(n_ranks), so(n_ranks);
        for (int r = 0; r < n_ranks; ++r) {
            sc[r] = counts[r] * nx * kDoublesPerCell;
            so[r] = offsets[r] * nx * kDoublesPerCell;
        }
        MPI_Scatterv(rank == 0 ? U_global.data()->data() : nullptr, sc.data(), so.data(), MPI_DOUBLE, local.data()->data(), mine,
                     MPI_DOUBLE, 0, comm);
        return local;
    }
    // every other layout: the root sends each block straight from the global field (no packed copy of it)
    if (rank == 0) {
        std::vector<MPI_Request> reqs;
        std::vector<MPI_Datatype> types;
        reqs.reserve(static_cast<size_t>(n_ranks));
        for (int r = 1; r < n_ranks; ++r) {
            long long first = 0;
            types.push_back(block_type(r, first));
            reqs.emplace_back();
            MPI_Isend(const_cast<State*>(U_global.data() + first)->data(), 1, types.back(), r, kTagBlock, comm, &reqs.back());
        }
        for (int k = 0; k < nz; ++k)   // its own block
            if (dir == 'y') {
                for (int j = 0; j < counts[0]; ++j)
                    for (int i = 0; i < nx; ++i) local[(static_cast<size_t>(k) * counts[0] + j) * nx + i] = U_global[(static_cast<size_t>(k) * ny + j) * nx + i];
            } else {
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < counts[0]; ++i) local[(static_cast<size_t>(k) * ny + j) * counts[0] + i] = U_global[(static_cast<size_t>(k) * ny + j) * nx + i];
            }
        MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
        for (MPI_Datatype& t : types) MPI_Type_free(&t);
    } else {
        MPI_Recv(local.data()->data(), mine, MPI_DOUBLE, 0, kTagBlock, comm, MPI_STATUS_IGNORE);
    }
    return local;
}

Field MPIDecomposition::gather(const Field& U_local) const {
    if (dir == 'y' && nz == 1) {
        // 2-D row strips are already in global order: the Gatherv lands in the global field
        std::vector<int> rc(n_ranks), ro(n_ranks);
        for (int r = 0; r < n_ranks; ++r) {
            rc[r] = counts[r] * nx * kDoublesPerCell;
            ro[r] = offsets[r] * nx * kDoublesPerCell;
        }
        Field U(rank == 0 ? static_cast<size_t>(nx) * ny * nz : 0);
        MPI_Gatherv(U_local.data()->data(), static_cast<int>(U_local.size()) * kDoublesPerCell, MPI_DOUBLE,
                    rank == 0 ? U.data()->data() : nullptr, rc.data(), ro.data(), MPI_DOUBLE, 0, comm);
        return U;
    }
    // every other layout: each block is received straight into its place in the global field (no packed copy of it)
    if (rank != 0) {
        MPI_Send(const_cast<State*>(U_local.data())->data(), static_cast<int>(U_local.size()) * kDoublesPerCell, MPI_DOUBLE, 0, kTagBlock, comm);
        return {};
    }
    Field U(static_cast<size_t>(nx) * ny * nz);
    std::vector<MPI_Request> reqs;
    std::vector<MPI_Datatype> types;
    reqs.reserve(static_cast<size_t>(n_ranks));
    for (int r = 1; r < n_ranks; ++r) {
        long long first = 0;
        types.push_back(block_type(r, first));
        reqs.emplace_back();
        MPI_Irecv(U.data()[first].data(), 1, types.back(), r, kTagBlock, comm, &reqs.back());
    }
    for (int k = 0; k < nz; ++k)   // its own block
        if (dir == 'y') {
            for (int j = 0; j < counts[0]; ++j)
                for (int i = 0; i < nx; ++i) U[(static_cast<size_t>(k) * ny + j) * nx + i] = U_local[(static_cast<size_t>(k) * counts[0] + j) * nx + i];
        } else {
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < counts[0]; ++i) U[(static_cast<size_t>(k) * ny + j) * nx + i] = U_local[(static_cast<size_t>(k) * ny + j) * counts[0] + i];
        }
    MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
    for (MPI_Datatype& t : types) MPI_Type_free(&t);
    return U;
}

void MPIDecomposition::exchange_halos(const Field& U, bool periodic, Field& lo, Field& hi, bool& has_lo,
                                      bool& has_hi) const {
    has_lo = has_hi = false;
    if (n_ranks == 1) return;
    const int D = halo_depth;

    // Contiguous send buffers: the D slices nearest each interface (kept between calls).
    // Layouts (see Halos): y-strips [(d*nz + k)*nx + i], x-strips [(k*ny + j)*D + d]
    Field& send_lo = send_lo_;
    Field& send_hi = send_hi_;
    if (dir == 'y') {
        const int nl = ny_local;
        send_lo.resize(static_cast<size_t>(D) * nz * nx);
        send_hi.resize(send_lo.size());
        for (int d = 0; d < D; ++d)
            for (int k = 0; k < nz; ++k)
                for (int i = 0; i < nx; ++i) {
                    send_lo[(d * nz + k) * nx + i] = U[(k * nl + d) * nx + i];
                    send_hi[(d * nz + k) * nx + i] = U[(k * nl + nl - D + d) * nx + i];
                }
    } else {
        const int nl = nx_local;
        send_lo.resize(static_cast<size_t>(ny) * nz * D);
        send_hi.resize(send_lo.size());
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int d = 0; d < D; ++d) {
                    send_lo[(k * ny + j) * D + d] = U[(k * ny + j) * nl + d];
                    send_hi[(k * ny + j) * D + d] = U[(k * ny + j) * nl + nl - D + d];
                }
    }
    exchange_rows(send_lo, send_hi, periodic, lo, hi, has_lo, has_hi);
}

void MPIDecomposition::exchange_flags(const std::vector<char>& flags, bool periodic, Field& lo, Field& hi, bool& has_lo,
                                      bool& has_hi) const {
    has_lo = has_hi = false;
    if (n_ranks == 1) return;
    const int D = halo_depth;
    // The same slices and layouts as exchange_halos, one double per cell (the flag); the halos come back as States whose slot 0 is the flag.
    std::vector<double>& s_lo = fsend_lo_;
    std::vector<double>& s_hi = fsend_hi_;
    size_t m;
    if (dir == 'y') {
        const int nl = ny_local;
        m = static_cast<size_t>(D) * nz * nx;
        s_lo.resize(m);
        s_hi.resize(m);
        for (int d = 0; d < D; ++d)
            for (int k = 0; k < nz; ++k)
                for (int i = 0; i < nx; ++i) {
                    s_lo[(d * nz + k) * nx + i] = flags[(k * nl + d) * nx + i] ? 1.0 : 0.0;
                    s_hi[(d * nz + k) * nx + i] = flags[(k * nl + nl - D + d) * nx + i] ? 1.0 : 0.0;
                }
    } else {
        const int nl = nx_local;
        m = static_cast<size_t>(ny) * nz * D;
        s_lo.resize(m);
        s_hi.resize(m);
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int d = 0; d < D; ++d) {
                    s_lo[(k * ny + j) * D + d] = flags[(k * ny + j) * nl + d] ? 1.0 : 0.0;
                    s_hi[(k * ny + j) * D + d] = flags[(k * ny + j) * nl + nl - D + d] ? 1.0 : 0.0;
                }
    }
    frecv_lo_.resize(m);
    frecv_hi_.resize(m);
    exchange_raw(s_lo.data(), s_hi.data(), static_cast<int>(m), frecv_lo_.data(), frecv_hi_.data(), periodic, has_lo, has_hi);
    lo.assign(m, State{});
    hi.assign(m, State{});
    for (size_t c = 0; c < m; ++c) {
        lo[c][0] = frecv_lo_[c];
        hi[c][0] = frecv_hi_[c];
    }
}

void MPIDecomposition::exchange_rows(const Field& send_lo, const Field& send_hi, bool periodic, Field& lo, Field& hi, bool& has_lo,
                                     bool& has_hi) const {
    has_lo = has_hi = false;
    if (n_ranks == 1) return;
    lo.resize(send_lo.size());
    hi.resize(send_lo.size());
    exchange_raw(send_lo.data()->data(), send_hi.data()->data(), static_cast<int>(send_lo.size()) * kDoublesPerCell, lo.data()->data(),
                 hi.data()->data(), periodic, has_lo, has_hi);
}

void MPIDecomposition::exchange_raw(const double* send_lo, const double* send_hi, int cnt, double* lo, double* hi, bool periodic,
                                    bool& has_lo, bool& has_hi) const {
    MPI_Request reqs[4];
    int nreq = 0;
    // Upward / rightward (tag 10)
    if (!is_hi_rank)
        MPI_Isend(const_cast<double*>(send_hi), cnt, MPI_DOUBLE, rank + 1, kTagUp, comm, &reqs[nreq++]);
    else if (periodic)
        MPI_Isend(const_cast<double*>(send_hi), cnt, MPI_DOUBLE, 0, kTagUp, comm, &reqs[nreq++]);
    if (!is_lo_rank)
        MPI_Irecv(lo, cnt, MPI_DOUBLE, rank - 1, kTagUp, comm, &reqs[nreq++]);
    else if (periodic)
        MPI_Irecv(lo, cnt, MPI_DOUBLE, n_ranks - 1, kTagUp, comm, &reqs[nreq++]);
    // Downward / leftward (tag 20)
    if (!is_lo_rank)
        MPI_Isend(const_cast<double*>(send_lo), cnt, MPI_DOUBLE, rank - 1, kTagDown, comm, &reqs[nreq++]);
    else if (periodic)
        MPI_Isend(const_cast<double*>(send_lo), cnt, MPI_DOUBLE, n_ranks - 1, kTagDown, comm, &reqs[nreq++]);
    if (!is_hi_rank)
        MPI_Irecv(hi, cnt, MPI_DOUBLE, rank + 1, kTagDown, comm, &reqs[nreq++]);
    else if (periodic)
        MPI_Irecv(hi, cnt, MPI_DOUBLE, 0, kTagDown, comm, &reqs[nreq++]);
    MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

    has_lo = !is_lo_rank || periodic;
    has_hi = !is_hi_rank || periodic;
}

int MPIDecomposition::owner(int c) const {
    const int i = c % nx, j = (c / nx) % ny;
    const int x = dir == 'y' ? j : i;
    int r = static_cast<int>(std::upper_bound(offsets.begin(), offsets.end(), x) - offsets.begin()) - 1;
    return r;
}

int MPIDecomposition::local_index(int c) const {
    const int i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
    if (dir == 'y') {
        if (j < j_start || j >= j_start + ny_local) return -1;
        return (k * ny_local + (j - j_start)) * nx + i;
    }
    if (i < i_start || i >= i_start + nx_local) return -1;
    return (k * ny + j) * nx_local + (i - i_start);
}

MPIDecomposition::CellFetch MPIDecomposition::plan_fetch(std::vector<int> want) const {
    CellFetch p;
    std::sort(want.begin(), want.end());
    want.erase(std::unique(want.begin(), want.end()), want.end());
    // the remote cells, grouped by owner (the receive displacements follow the ranks)
    std::vector<std::vector<int>> by_owner(static_cast<size_t>(n_ranks));
    for (const int c : want)
        if (owner(c) != rank) by_owner[static_cast<size_t>(owner(c))].push_back(c);
    for (const auto& v : by_owner) p.want.insert(p.want.end(), v.begin(), v.end());
    p.rcount.assign(static_cast<size_t>(n_ranks), 0);
    for (int r = 0; r < n_ranks; ++r) p.rcount[static_cast<size_t>(r)] = static_cast<int>(by_owner[static_cast<size_t>(r)].size());
    p.scount.assign(static_cast<size_t>(n_ranks), 0);
    MPI_Alltoall(p.rcount.data(), 1, MPI_INT, p.scount.data(), 1, MPI_INT, comm);
    p.rdispl.assign(static_cast<size_t>(n_ranks), 0);
    p.sdispl.assign(static_cast<size_t>(n_ranks), 0);
    for (int r = 1; r < n_ranks; ++r) {
        p.rdispl[static_cast<size_t>(r)] = p.rdispl[static_cast<size_t>(r) - 1] + p.rcount[static_cast<size_t>(r) - 1];
        p.sdispl[static_cast<size_t>(r)] = p.sdispl[static_cast<size_t>(r) - 1] + p.scount[static_cast<size_t>(r) - 1];
    }
    std::vector<int> requested(static_cast<size_t>(p.sdispl.back() + p.scount.back()));
    MPI_Alltoallv(p.want.data(), p.rcount.data(), p.rdispl.data(), MPI_INT, requested.data(), p.scount.data(), p.sdispl.data(),
                  MPI_INT, comm);
    p.send_local.resize(requested.size());
    for (size_t k = 0; k < requested.size(); ++k) p.send_local[k] = local_index(requested[k]);
    return p;
}

void MPIDecomposition::fetch(const CellFetch& p, const Field& U, std::vector<State>& out) const {
    std::vector<State> send(p.send_local.size());
    for (size_t k = 0; k < send.size(); ++k) send[k] = U[static_cast<size_t>(p.send_local[k])];
    out.resize(p.want.size());
    std::vector<int> sc(p.scount.size()), sd(sc.size()), rc(sc.size()), rd(sc.size());
    for (size_t r = 0; r < sc.size(); ++r) {   // counted in doubles
        sc[r] = p.scount[r] * kDoublesPerCell;
        sd[r] = p.sdispl[r] * kDoublesPerCell;
        rc[r] = p.rcount[r] * kDoublesPerCell;
        rd[r] = p.rdispl[r] * kDoublesPerCell;
    }
    MPI_Alltoallv(send.empty() ? nullptr : send.data()->data(), sc.data(), sd.data(), MPI_DOUBLE,
                  out.empty() ? nullptr : out.data()->data(), rc.data(), rd.data(), MPI_DOUBLE, comm);
}

double MPIDecomposition::allreduce_max(double v) const {
    double out = v;
    MPI_Allreduce(&v, &out, 1, MPI_DOUBLE, MPI_MAX, comm);
    return out;
}

void MPIDecomposition::allgather(const std::vector<double>& mine, std::vector<double>& all) const {
    int n = static_cast<int>(mine.size()), size = 1;
    MPI_Comm_size(comm, &size);
    std::vector<int> counts(static_cast<size_t>(size)), displs(static_cast<size_t>(size), 0);
    MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    for (int r = 1; r < size; ++r) displs[static_cast<size_t>(r)] = displs[static_cast<size_t>(r - 1)] + counts[static_cast<size_t>(r - 1)];
    all.resize(static_cast<size_t>(displs.back() + counts.back()));
    MPI_Allgatherv(mine.data(), n, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE, comm);
}

}   // namespace fv

#endif   // FV_USE_MPI
