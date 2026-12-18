// The rank emulator of the distributed unit tests.
#pragma once
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "fv/CellParallel.hpp"

namespace {

using fv::CellComm;

// In-process stand-in for MPI: `size` threads call the same collectives in the same order.
class FakeHub {
public:
    explicit FakeHub(int n) : n_(n), mail_(static_cast<size_t>(n), std::vector<std::vector<double>>(static_cast<size_t>(n))),
                              slot_(static_cast<size_t>(n)), dslot_(static_cast<size_t>(n), 0.0) {}

    CellComm comm(int rank) {
        CellComm c;
        c.rank = rank;
        c.size = n_;
        c.allgatherv = [this, rank](const double* send, int n, double* recv, const int* counts, const int* displs) {
            slot_[static_cast<size_t>(rank)].assign(send, send + n);
            barrier();
            for (int r = 0; r < n_; ++r) {
                if (static_cast<int>(slot_[static_cast<size_t>(r)].size()) != counts[r]) throw std::logic_error("allgatherv: counts differ");
                std::copy(slot_[static_cast<size_t>(r)].begin(), slot_[static_cast<size_t>(r)].end(), recv + displs[r]);
            }
            barrier();
        };
        c.allreduce_max = [this, rank](double v) {
            dslot_[static_cast<size_t>(rank)] = v;
            barrier();
            double g = dslot_[0];
            for (int r = 1; r < n_; ++r) g = std::max(g, dslot_[static_cast<size_t>(r)]);
            barrier();
            return g;
        };
        c.allreduce_sum = [this, rank](double v) {
            dslot_[static_cast<size_t>(rank)] = v;
            barrier();
            double g = dslot_[0];
            for (int r = 1; r < n_; ++r) g += dslot_[static_cast<size_t>(r)];
            barrier();
            return g;
        };
        c.exchange = [this, rank](const std::vector<std::vector<double>>& send, std::vector<std::vector<double>>& recv) {
            for (int r = 0; r < n_; ++r) mail_[static_cast<size_t>(rank)][static_cast<size_t>(r)] = send[static_cast<size_t>(r)];
            barrier();
            bool bad = false;
            for (int r = 0; r < n_; ++r) {
                const std::vector<double>& in = mail_[static_cast<size_t>(r)][static_cast<size_t>(rank)];
                if (in.size() != recv[static_cast<size_t>(r)].size()) bad = true;   // the lists of the two ranks disagree
                else recv[static_cast<size_t>(r)] = in;
            }
            barrier();
            if (bad) throw std::logic_error("exchange: a message does not match what the receiver expects");
        };
        return c;
    }

private:
    void barrier() {
        std::unique_lock<std::mutex> lock(m_);
        const int gen = gen_;
        if (++count_ == n_) {
            count_ = 0;
            ++gen_;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&] { return gen != gen_; });
        }
    }
    int n_;
    std::mutex m_;
    std::condition_variable cv_;
    int count_ = 0, gen_ = 0;
    std::vector<std::vector<std::vector<double>>> mail_;
    std::vector<std::vector<double>> slot_;
    std::vector<double> dslot_;
};

}
