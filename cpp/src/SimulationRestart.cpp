#include "fv/Profile.hpp"
#include "fv/Switches.hpp"
#include "fv/Simulation.hpp"
#include "fv/TestCases.hpp"
#include "fv/ViscousBound.hpp"

#include <algorithm>
#include <cstring>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <map>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "fv/Geometry.hpp"
#include "fv/SolutionMapping.hpp"

namespace fs = std::filesystem;

#include "SimulationInternal.hpp"
#include "SimulationPostprocess.hpp"

namespace fv {

using namespace sim_detail;

std::string Simulation::checkpoint_path() const {
    return (fs::path(exporter.output_dir()) / (file_prefix + "_restart.npz")).string();
}

namespace {
// Version of the checkpoint layout (1 = the keys written below). A file without the key is older than the key and is read as
// version 1 (missing keys have defaults); a file with a higher number is from a newer solver and is refused.
constexpr int kCheckpointFormat = 1;

void require_known_format(const std::string& path, bool present, double version) {
    if (present && version > kCheckpointFormat)
        throw std::runtime_error("The checkpoint " + path + " has format_version " + std::to_string(static_cast<int>(version)) +
                                 ", newer than this solver reads (" + std::to_string(kCheckpointFormat) + "): use a newer fenice");
}
}  // namespace

NpzArchive Simulation::checkpoint_header(int step) const {
    std::vector<double> times;
    std::vector<std::string> files;
    for (const auto& e : exporter.collection) {
        times.push_back(e.time);
        files.push_back(e.filename);
    }
    NpzArchive a;
    if (cells && !flat()) a["S"] = NpyArray::from_double(cell_speed_);   // the wave-speed bound the next time step is taken from
    a["format_version"] = NpyArray::from_int(kCheckpointFormat);
    if (gpu_pressure_) a["gpu_pressure"] = NpyArray::from_double(*gpu_pressure_);
    a["t"] = NpyArray::from_double(t);
    a["step"] = NpyArray::from_int(step);
    a["nx"] = NpyArray::from_int(mesh.nx);
    a["ny"] = NpyArray::from_int(mesh.ny);
    a["Lx"] = NpyArray::from_double(mesh.Lx);
    a["Ly"] = NpyArray::from_double(mesh.Ly);
    a["nz"] = NpyArray::from_int(mesh.nz);
    a["Lz"] = NpyArray::from_double(mesh.Lz);
    a["collection_time"] = NpyArray::from_doubles(times, {static_cast<int64_t>(times.size())});
    a["collection_file"] = NpyArray::from_strings(files);
    if (const std::vector<double> body = body_checkpoint(); !body.empty()) a["body_pose"] = NpyArray::from_doubles(body, {static_cast<int64_t>(body.size())});
    return a;
}

// body_pose = {x, y, angle of the geometry, x, y, u, v, ax, ay, dt of the body driven by the flow (zeros otherwise)}
std::vector<double> Simulation::body_checkpoint() const {
    if (!p.use_ibm || !p.ibm_moving()) return {};
    const ImmersedBoundary::BodyPose& g = amr_body_->geo;
    std::vector<double> v = {g.x, g.y, g.angle, body_.x, body_.y, body_.u, body_.v, body_.ax, body_.ay, body_.dt};
    if (p.nz > 1) v.insert(v.end(), {g.z, body_.z, body_.w, body_.az});   // a 3-D body: the z entries follow (a 2-D file keeps its ten)
    if (p.ibm_drives_rotation()) {   // a driven rotation: its angle, angular velocity and acceleration (a sphere: also the x and y components and their accelerations)
        v.insert(v.end(), {body_.th, body_.om, body_.aom});
        if (p.nz > 1) v.insert(v.end(), {body_.omx, body_.omy, body_.aomx, body_.aomy});
    }
    if (p.ibm_density > 0.0) {   // a surface free to turn: its turn, its angular momentum and the torque of the previous step
        v.insert(v.end(), body_.q.begin(), body_.q.end());
        v.insert(v.end(), body_.l.begin(), body_.l.end());
        v.insert(v.end(), body_.torque.begin(), body_.torque.end());
    }
    if (p.ibm_surface()) v.insert(v.end(), g.q.begin(), g.q.end());   // a triangulated surface: the turn of the geometry
    return v;
}

void Simulation::restore_body_from_checkpoint() {
    const std::string path = checkpoint_path();
    if (!fs::exists(path)) return;   // load_checkpoint says so and starts from zero
    const NpzFile file(path);
    if (!file.has("body_pose")) throw std::runtime_error("The checkpoint " + path + " has no pose of the moving body: it is from a static run");
    std::vector<double> b = file.read("body_pose").as_doubles();
    ImmersedBoundary::BodyPose g;
    if (p.ibm_surface() && b.size() > g.q.size()) {   // (the last entries)
        std::copy(b.end() - static_cast<std::ptrdiff_t>(g.q.size()), b.end(), g.q.begin());
        b.resize(b.size() - g.q.size());
    }
    if (p.ibm_density > 0.0 && b.size() == 14u + 7u + 10u) {
        const auto at = b.end() - 10;
        std::copy(at, at + 4, body_.q.begin());
        std::copy(at + 4, at + 7, body_.l.begin());
        std::copy(at + 7, at + 10, body_.torque.begin());
        b.resize(b.size() - 10);
    }
    if (b.size() != (p.nz > 1 ? 14u : 10u) + (p.ibm_drives_rotation() ? (p.nz > 1 ? 7u : 3u) : 0u)) throw std::runtime_error("The checkpoint " + path + " has a malformed body pose (a 2-D file with a 3-D run, or the reverse, or a run whose rotation is driven with a file that has no angular state)");
    g.x = b[0];
    g.y = b[1];
    g.angle = b[2];
    if (p.nz > 1) g.z = b[10];
    if (p.ibm_dynamic()) {
        body_.x = b[3];
        body_.y = b[4];
        body_.u = b[5];
        body_.v = b[6];
        body_.ax = b[7];
        body_.ay = b[8];
        body_.dt = b[9];
        g.u = body_.u;
        g.v = body_.v;
        if (p.ibm_drives_rotation()) {
            const size_t o = b.size() - (p.nz > 1 ? 7 : 3);
            body_.th = b[o];
            body_.om = b[o + 1];
            body_.aom = b[o + 2];
            g.omega = body_.om;
            if (p.nz > 1) {
                body_.omx = b[o + 3];
                body_.omy = b[o + 4];
                body_.aomx = b[o + 5];
                body_.aomy = b[o + 6];
                g.omega_x = body_.omx;
                g.omega_y = body_.omy;
            }
        }
        if (p.nz > 1) {
            body_.z = b[11];
            body_.w = b[12];
            body_.az = b[13];
            g.w = body_.w;
        }
    } else {
        g.u = p.ibm_vx;
        g.v = p.ibm_vy;
        g.w = p.ibm_vz;
        const ImmersedBoundary::BodyPose now = prescribed_pose(file.read("t").scalar());
        g.omega = now.omega;   // zero once a rotation with ibm_omega_until has stopped
        g.omega_x = now.omega_x;
        g.omega_y = now.omega_y;
    }
    amr_body_->geo = g;   // the factory builds the body at this pose
}

std::vector<double> Simulation::history_times() const {
    const int L = cells ? cells->max_level + 1 : 0;
    std::vector<double> v(static_cast<size_t>(L), std::numeric_limits<double>::quiet_NaN());
    for (int l = 0; l < L; ++l) {
        double tp = 0.0;
        const Field* P = nullptr;
        const bool ok = ckpt_adv_ && ckpt_adv_->time_history(l, tp, P);
        double all = ok ? 1.0 : 0.0;
        if (cell_par) all = -cell_par->reduce_max(-all);   // every rank (the ranks forget the history together)
        if (all > 0.0) v[static_cast<size_t>(l)] = tp;
    }
    return v;
}

void Simulation::restore_time_history(CellAdvance& adv) {
    const CellMesh& m = *cells;
    for (int l = 0; l < static_cast<int>(resume_tp_.size()) && l <= m.max_level; ++l) {
        const double tp = resume_tp_[static_cast<size_t>(l)];
        if (std::isnan(tp)) continue;
        const int b = cell_engine->owned_begin(l), e = cell_engine->owned_end(l);
        const auto& map = resume_prev_[static_cast<size_t>(l)];
        Field P(static_cast<size_t>(e - b));
        double found = 1.0;
        for (int c = b; c < e; ++c) {
            const auto it = map.find(m.key_of(m.ci[static_cast<size_t>(c)], m.cj[static_cast<size_t>(c)], m.dim == 3 ? m.ck[static_cast<size_t>(c)] : 0));
            if (it == map.end()) {
                found = 0.0;
                break;
            }
            P[static_cast<size_t>(c - b)] = it->second;
        }
        if (cell_par) found = -cell_par->reduce_max(-found);
        if (found > 0.0) adv.set_time_history(l, tp, std::move(P));
    }
    resume_tp_.clear();
    resume_prev_.clear();
}

namespace {

// The checkpoint of an adaptive run whose leaves arrive in pieces: the leaf columns and the states are reserved, the rest is written at once.
struct LeafFile {
    std::unique_ptr<NpzWriter> w;
    int state = -1, prev = -1, turbulence = -1, column[4] = {-1, -1, -1, -1};   // the entries U, U_prev, turbulence and leaf_level, leaf_i, leaf_j, leaf_k
    int ncomp;

    // `tps`: the times of the history at the level jumps (null: none, the keys are left out); `sst`: with rho k and rho omega
    LeafFile(const std::string& path, NpzArchive small, long long n, bool octree, const std::vector<double>* tps, bool sst) : ncomp(octree ? kNVar : 4) {
        // the entries in key order, as write_npz stores an archive
        std::map<std::string, int*> large = {{"U", &state}, {"leaf_level", &column[0]}, {"leaf_i", &column[1]}, {"leaf_j", &column[2]}};
        if (octree) large["leaf_k"] = &column[3];
        if (tps) {
            large["U_prev"] = &prev;
            small["t_prev"] = NpyArray::from_doubles(*tps, {static_cast<int64_t>(tps->size())});
        }
        if (sst) large["turbulence"] = &turbulence;
        w = std::make_unique<NpzWriter>(path);
        auto li = large.begin();
        auto si = small.begin();
        while (li != large.end() || si != small.end()) {
            if (si == small.end() || (li != large.end() && li->first < si->first)) {
                *li->second = li->second == &turbulence                     ? w->reserve(li->first, {static_cast<int64_t>(n), 2})
                              : li->second == &state || li->second == &prev ? w->reserve(li->first, {static_cast<int64_t>(n), ncomp})
                                                                          : w->reserve(li->first, {static_cast<int64_t>(n)});
                ++li;
            } else {
                w->add(si->first, si->second);
                ++si;
            }
        }
    }
};

}   // namespace

void Simulation::save_checkpoint(int step) {
    const std::string path = checkpoint_path();
    const std::string tmp = path.substr(0, path.size() - 4) + "_tmp.npz";
    if (!cells || flat()) {   // (flat: U holds the leaves in row-major order, put there by the run loop)
        NpzArchive a = checkpoint_header(step);
        a["U"] = field_to_npy(U, mesh.is3d() ? kNVar : 4);
        if (p.sst()) a["turbulence"] = field_to_npy(turbulence, 2);
        write_npz(tmp, a);
        rename_replace(tmp, path);
        return;
    }
    // an adaptive run: the leaves (level and integer coordinates) and their state, a block of leaves at a time
    // (an octree also stores k and the fifth state component rho w)
    const CellMesh& m = *cells;
    const bool octree = m.dim == 3;
    const std::vector<double> tps = history_times();
    const bool hist = std::any_of(tps.begin(), tps.end(), [](double v) { return !std::isnan(v); });
    {
        LeafFile f(tmp, checkpoint_header(step), m.num_leaves(), octree, hist ? &tps : nullptr, p.sst());
        constexpr int kBlock = 1 << 16;
        std::vector<double> buf;
        const std::vector<int>* const columns[4] = {&m.level, &m.ci, &m.cj, &m.ck};
        const int nc = f.ncomp;
        for (int l = 0; l <= m.max_level; ++l) {
            // the state at the start of the level's previous step (none: the present one)
            const Field* P = nullptr;
            double tp = 0.0;
            if (hist && !std::isnan(tps[static_cast<size_t>(l)]) && !ckpt_adv_->time_history(l, tp, P)) P = nullptr;
            const int own = cell_engine->owned_begin(l);
            for (int b = m.level_begin[l]; b < m.level_begin[l + 1]; b += kBlock) {
                const int n = std::min(kBlock, m.level_begin[l + 1] - b);
                buf.resize(static_cast<size_t>(n) * nc);
                const auto put = [&](int entry, const State* s) {
                    for (int c = 0; c < n; ++c) std::copy(s[c].begin(), s[c].begin() + nc, buf.begin() + static_cast<size_t>(c) * nc);
                    f.w->put(entry, static_cast<uint64_t>(b) * nc, buf.data(), static_cast<size_t>(n) * nc);
                };
                put(f.state, m.U.data() + b);
                if (p.sst()) {
                    std::vector<double> kw(static_cast<size_t>(n) * 2);
                    for (int c = 0; c < n; ++c) std::copy_n(m.T[static_cast<size_t>(b + c)].begin(), 2, kw.begin() + static_cast<size_t>(c) * 2);
                    f.w->put(f.turbulence, static_cast<uint64_t>(b) * 2, kw.data(), kw.size());
                }
                if (hist) put(f.prev, P ? P->data() + (b - own) : m.U.data() + b);
                for (int q = 0; q < (octree ? 4 : 3); ++q) {
                    std::copy(columns[q]->begin() + b, columns[q]->begin() + b + n, buf.begin());
                    f.w->put(f.column[q], static_cast<uint64_t>(b), buf.data(), static_cast<size_t>(n));
                }
            }
        }
        f.w->close();
    }
    rename_replace(tmp, path);
}

void Simulation::save_checkpoint_streamed(int step) {
    const bool octree = cells->dim == 3;
    const int ncomp = octree ? kNVar : 4, d3 = octree ? 1 : 0;
    // the time history at the level jumps: the state of each owned leaf at the start of its level's previous step
    const std::vector<double> tps = history_times();
    const bool hist = std::any_of(tps.begin(), tps.end(), [](double v) { return !std::isnan(v); });
    std::vector<const Field*> prevs(tps.size(), nullptr);
    for (int l = 0; hist && l < static_cast<int>(tps.size()); ++l) {
        double tp = 0.0;
        if (!std::isnan(tps[static_cast<size_t>(l)])) ckpt_adv_->time_history(l, tp, prevs[static_cast<size_t>(l)]);
    }
    std::vector<std::function<State(int)>> extra;
    if (hist)
        extra.push_back([&](int c) {
            const int l = cells->level[static_cast<size_t>(c)];
            const Field* P = prevs[static_cast<size_t>(l)];
            return P ? (*P)[static_cast<size_t>(c - cell_engine->owned_begin(l))] : cells->U[static_cast<size_t>(c)];
        });
    if (p.sst()) extra.push_back([&](int c) { return cells->T[static_cast<size_t>(c)]; });
    const size_t rec = static_cast<size_t>(3 + d3) + (1 + extra.size()) * kNVar;
    const std::string path = checkpoint_path();
    const std::string tmp = path.substr(0, path.size() - 4) + "_tmp.npz";
    std::unique_ptr<LeafFile> file;
    std::vector<std::vector<long long>> count, first;   // [rank][level]: leaves owned, and where the first one is in the whole list
    cell_par->stream_owned(
        [&](const std::vector<std::vector<long long>>& counts) {
            count = counts;
            first = counts;
            long long n = 0;   // the whole list is, level by level, the blocks of the ranks 0, 1, ...
            for (size_t l = 0; l < counts[0].size(); ++l)
                for (size_t r = 0; r < counts.size(); ++r) {
                    first[r][l] = n;
                    n += counts[r][l];
                }
            file = std::make_unique<LeafFile>(tmp, checkpoint_header(step), n, octree, hist ? &tps : nullptr, p.sst());   // the file save_checkpoint writes
        },
        [&](int r, const std::vector<double>& records) {
            std::vector<double> buf;
            size_t at = 0;   // leaves of this rank before the level
            for (size_t l = 0; l < count[static_cast<size_t>(r)].size(); ++l) {
                const size_t m = static_cast<size_t>(count[static_cast<size_t>(r)][l]);
                if (m == 0) continue;
                const uint64_t pos = static_cast<uint64_t>(first[static_cast<size_t>(r)][l]);
                const double* p = records.data() + at * rec;
                buf.resize(m * static_cast<size_t>(ncomp));
                for (size_t q = 0; q < m; ++q)
                    std::memcpy(&buf[q * static_cast<size_t>(ncomp)], p + q * rec + 3 + d3, static_cast<size_t>(ncomp) * sizeof(double));
                file->w->put(file->state, pos * static_cast<uint64_t>(ncomp), buf.data(), buf.size());
                if (hist) {
                    for (size_t q = 0; q < m; ++q)
                        std::memcpy(&buf[q * static_cast<size_t>(ncomp)], p + q * rec + 3 + d3 + kNVar, static_cast<size_t>(ncomp) * sizeof(double));
                    file->w->put(file->prev, pos * static_cast<uint64_t>(ncomp), buf.data(), buf.size());
                }
                if (this->p.sst()) {   // (the last of the extra states)
                    buf.resize(2 * m);
                    for (size_t q = 0; q < m; ++q) std::memcpy(&buf[2 * q], p + (q + 1) * rec - kNVar, 2 * sizeof(double));
                    file->w->put(file->turbulence, pos * 2, buf.data(), buf.size());
                }
                buf.resize(m);
                for (int col = 0; col < 3 + d3; ++col) {
                    for (size_t q = 0; q < m; ++q) buf[q] = p[q * rec + static_cast<size_t>(col)];
                    file->w->put(file->column[col], pos, buf.data(), m);
                }
                at += m;
            }
        },
        extra);
    if (cell_comm.rank != 0) return;
    file->w->close();
    file.reset();
    rename_replace(tmp, path);
}

// rho k and rho omega of a checkpoint (key "turbulence", one row per cell); empty without them.
static Field read_turbulence(const NpzArchive& a) {
    if (!a.count("turbulence")) return {};
    const NpyArray& f = a.at("turbulence");
    if (f.shape.size() != 2 || f.shape[1] != 2) throw std::runtime_error("Expected an (n, 2) array of rho k and rho omega");
    const std::vector<double> d = f.as_doubles();
    Field T(static_cast<size_t>(f.shape[0]), State{});
    for (size_t c = 0; c < T.size(); ++c)
        for (size_t q = 0; q < 2; ++q) T[c][q] = d[2 * c + q];
    return T;
}

int Simulation::load_checkpoint() {
    const std::string path = checkpoint_path();
    if (!fs::exists(path)) {
        std::printf("\n[WARNING] No checkpoint found in %s. Starting from zero.\n", path.c_str());
        return 0;
    }
    const NpzFile file(path);
    require_known_format(path, file.has("format_version"), file.has("format_version") ? file.read("format_version").scalar() : 0);
    const bool adaptive_file = file.has("leaf_level");
    // Several ranks keeping only their shares: the leaves (integers) give the topology every rank cuts its share from, and each rank
    // reads only the state rows of its own leaves and their halo; the whole state and the whole mesh are never held
    const bool share = adaptive_file && cells && cell_par && !replicated_storage();
    NpzArchive a;
    if (share) {
        for (const char* key : {"t", "step", "S", "collection_time", "collection_file", "collection", "t_prev"})
            if (file.has(key)) a[key] = file.read(key);
    } else {
        a = read_npz(path);
    }
    if (adaptive_file != (cells && !flat()))
        throw std::runtime_error(std::string("The checkpoint ") + path + " is from " +
                                 (adaptive_file ? "an adaptive (AMR)" : "a uniform-mesh") + " run: resume it with use_amr " +
                                 (adaptive_file ? "on" : "off") + " (a uniform checkpoint can seed an AMR run with a hot start)");
    if (adaptive_file) {
        // a 2-D checkpoint has no leaf_k; an octree checkpoint is resumed on the mesh it was written for
        const bool file_3d = file.has("leaf_k");
        if (file_3d != (cells->dim == 3))
            throw std::runtime_error(std::string("The checkpoint ") + path + " is from a " + (file_3d ? "3-D" : "2-D") +
                                     " adaptive run: resume it with nz " + (file_3d ? "> 1" : "= 1"));
        if (file_3d) {
            const auto num = [&](const char* key) { return file.read(key).scalar(); };
            if (static_cast<int>(num("nx")) != mesh.nx || static_cast<int>(num("ny")) != mesh.ny || static_cast<int>(num("nz")) != mesh.nz ||
                std::abs(num("Lx") - mesh.Lx) > 1e-10 || std::abs(num("Ly") - mesh.Ly) > 1e-10 || std::abs(num("Lz") - mesh.Lz) > 1e-10)
                throw std::runtime_error("The checkpoint " + path + " is from a base mesh of another size or domain: use_hot_start maps it onto this one");
        }
    }
    // the time history at the level jumps (CellAdvance::set_time_history, by restore_time_history)
    resume_tp_.clear();
    resume_prev_.clear();
    if (cells && a.count("t_prev") && file.has("U_prev")) {
        resume_tp_ = a.at("t_prev").as_doubles();
        resume_prev_.resize(resume_tp_.size());
    }
    const auto keep_prev = [&](int level, int i, int j, int k, const double* row, int ncol) {
        if (level >= static_cast<int>(resume_tp_.size()) || std::isnan(resume_tp_[static_cast<size_t>(level)])) return;
        State u{};
        for (int q = 0; q < ncol; ++q) u[static_cast<size_t>(q)] = row[q];
        resume_prev_[static_cast<size_t>(level)][cells->key_of(i, j, k)] = u;
    };
    if (share) {
        const auto ints = [&](const char* key) {
            const std::vector<double> d = file.read(key).as_doubles();
            std::vector<int> v(d.size());
            for (size_t q = 0; q < d.size(); ++q) v[q] = static_cast<int>(d[q]);
            return v;
        };
        {
            const bool octree = cells->dim == 3;
            std::vector<int> lv = ints("leaf_level"), li = ints("leaf_i"), lj = ints("leaf_j"), lk = octree ? ints("leaf_k") : std::vector<int>();
            CellMesh topo(*cells);
            topo.U = Field();
            topo.block_rule = BlockRule{};
            topo.set_faceless(true);
            if (octree) topo.assign_leaves(lv, li, lj, lk, nullptr);
            else topo.assign_leaves(lv, li, lj, nullptr);   // sorts by (level, Morton) and checks that the leaves tile the domain
            std::vector<int> file_row(static_cast<size_t>(topo.num_leaves()), -1);   // row of the checkpoint of each leaf of the topology
            for (size_t r = 0; r < lv.size(); ++r)
                file_row[static_cast<size_t>(topo.find(lv[r], li[r], lj[r], octree ? lk[r] : 0))] = static_cast<int>(r);
            lv = li = lj = lk = std::vector<int>();
            cell_par->resume_share(topo, [&](CellMesh& m) {
                const size_t n = static_cast<size_t>(m.num_leaves());
                std::vector<int64_t> rows(n);
                for (size_t c = 0; c < n; ++c)
                    rows[c] = file_row[static_cast<size_t>(topo.find(m.level[c], m.ci[c], m.cj[c], octree ? m.ck[c] : 0))];
                int ncol = 0;
                const std::vector<double> d = file.read_rows("U", rows, ncol);
                if (ncol != 4 && ncol != kNVar) throw std::runtime_error("Expected an (n, 4) or (n, 5) state array");
                if (octree && ncol != kNVar) throw std::runtime_error("The checkpoint of a 3-D adaptive run needs an (n, 5) state array");
                m.U.assign(n, State{});
                for (size_t c = 0; c < n; ++c)
                    for (int q = 0; q < ncol; ++q) m.U[c][static_cast<size_t>(q)] = d[c * static_cast<size_t>(ncol) + static_cast<size_t>(q)];
                if (p.sst() && file.has("turbulence")) {
                    int kcol = 0;
                    const std::vector<double> kw = file.read_rows("turbulence", rows, kcol);
                    if (kcol != 2) throw std::runtime_error("Expected an (n, 2) array of rho k and rho omega");
                    m.T.assign(n, State{});
                    for (size_t c = 0; c < n; ++c) m.T[c] = {kw[2 * c], kw[2 * c + 1], 0.0, 0.0, 0.0};
                    turbulence_read_ = true;
                }
                if (!resume_tp_.empty()) {
                    int pcol = 0;
                    const std::vector<double> dp = file.read_rows("U_prev", rows, pcol);
                    for (size_t c = 0; c < n; ++c)
                        keep_prev(m.level[c], m.ci[c], m.cj[c], octree ? m.ck[c] : 0, &dp[c * static_cast<size_t>(pcol)], pcol);
                }
            });
        }
        share_resumed_ = true;
        cell_speed_ = a.count("S") ? a.at("S").scalar() : 0.0;
    } else if (adaptive_file) {
        const auto ints = [&](const char* key) {
            const std::vector<double> d = a.at(key).as_doubles();
            std::vector<int> v(d.size());
            for (size_t q = 0; q < d.size(); ++q) v[q] = static_cast<int>(d[q]);
            return v;
        };
        Field Uc = npy_to_field(a.at("U"));
        if (!resume_tp_.empty()) {
            const std::vector<int> lv = ints("leaf_level"), li = ints("leaf_i"), lj = ints("leaf_j"),
                                   lk = cells->dim == 3 ? ints("leaf_k") : std::vector<int>(lv.size(), 0);
            const Field Pc = npy_to_field(a.at("U_prev"));
            for (size_t r = 0; r < lv.size(); ++r) keep_prev(lv[r], li[r], lj[r], lk[r], Pc[r].data(), kNVar);
        }
        if (cells->dim == 3) {
            if (a.at("U").shape.size() != 2 || a.at("U").shape[1] != kNVar)
                throw std::runtime_error("The checkpoint of a 3-D adaptive run needs an (n, 5) state array");
            cells->assign_leaves(ints("leaf_level"), ints("leaf_i"), ints("leaf_j"), ints("leaf_k"), &Uc);
        } else {
            cells->assign_leaves(ints("leaf_level"), ints("leaf_i"), ints("leaf_j"), &Uc);
        }
        cell_engine->build(*cells);
        cell_speed_ = a.count("S") ? a.at("S").scalar() : 0.0;
        if (const Field T = p.sst() ? read_turbulence(a) : Field{}; !T.empty()) {   // (the leaves were sorted)
            const std::vector<int> lv = ints("leaf_level"), li = ints("leaf_i"), lj = ints("leaf_j"), lk = cells->dim == 3 ? ints("leaf_k") : std::vector<int>(lv.size(), 0);
            if (T.size() != lv.size()) throw std::runtime_error("The checkpoint's k and omega are not those of its leaves");
            cells->T.assign(T.size(), State{});
            for (size_t r = 0; r < T.size(); ++r) cells->T[static_cast<size_t>(cells->find(lv[r], li[r], lj[r], lk[r]))] = T[r];
            turbulence_read_ = true;
        }
    } else {
        U = npy_to_field(a.at("U"));
        if (p.sst()) turbulence = read_turbulence(a);
    }
    if (a.count("gpu_pressure")) gpu_pressure_ = a.at("gpu_pressure").scalar();
    t = a.at("t").scalar();
    const int step = static_cast<int>(a.at("step").scalar());
    exporter.collection.clear();
    if (a.count("collection_time") && a.count("collection_file")) {
        const auto times = a.at("collection_time").as_doubles();
        const auto files = a.at("collection_file").as_strings();
        for (size_t k = 0; k < std::min(times.size(), files.size()); ++k)
            exporter.collection.push_back({times[k], files[k]});
    } else if (a.count("collection")) {
        std::printf("[RESTART] Legacy checkpoint (pickled index): .pvd index restarts from this point\n");
    }
    std::printf("\n[RESTART] Simulation resumed from t = %.5f s (Step %d)\n", t, step);
    return step;
}

Field Simulation::load_hot_start(const std::string& path) {
    // If the source is this run's own checkpoint, back it up before the first save overwrites it.
    const std::string ck = checkpoint_path();
    std::error_code ec;
    if (fs::exists(path) && fs::exists(ck) && fs::equivalent(path, ck, ec)) {
        std::string backup = ck;
        backup.replace(backup.size() - std::string("_restart.npz").size(), std::string::npos, "_hotstart_source.npz");
        fs::copy_file(path, backup, fs::copy_options::overwrite_existing);
        std::printf("[Hot Start] Source checkpoint backed up to: %s\n", backup.c_str());
    }
    const NpzArchive a = read_npz(path);
    require_known_format(path, a.count("format_version") > 0, a.count("format_version") ? a.at("format_version").scalar() : 0);
    int nx_c, ny_c;
    double Lx_c, Ly_c;
    if (a.count("nx")) {
        nx_c = static_cast<int>(a.at("nx").scalar());
        ny_c = static_cast<int>(a.at("ny").scalar());
        Lx_c = a.at("Lx").scalar();
        Ly_c = a.at("Ly").scalar();
    } else {
        nx_c = p.hot_start_src_nx;
        ny_c = p.hot_start_src_ny;
        if (nx_c <= 0 || ny_c <= 0)
            throw std::runtime_error("Hot-start file '" + path +
                                     "' has no grid metadata and no manual Nx / Ny were provided "
                                     "(set hot_start_src_nx / hot_start_src_ny).");
        Lx_c = mesh.Lx;
        Ly_c = mesh.Ly;
        std::printf("[Hot Start] No metadata in file - using manual dims: Nx=%d, Ny=%d, Lx=%g, Ly=%g\n", nx_c, ny_c,
                    Lx_c, Ly_c);
    }
    if (std::abs(Lx_c - mesh.Lx) > 1e-10 || std::abs(Ly_c - mesh.Ly) > 1e-10)
        std::printf("[WARNING] Hot-start domain (%g x %g) differs from target (%g x %g). "
                    "Proceeding with coordinate rescaling.\n",
                    Lx_c, Ly_c, mesh.Lx, mesh.Ly);
    int nz_c = a.count("nz") ? static_cast<int>(a.at("nz").scalar()) : 1;
    if (nz_c > 1 && !mesh.is3d()) throw std::runtime_error("Hot start from a 3-D checkpoint needs a 3-D run (nz > 1)");
    std::printf("[Hot Start] Mapping %d x %d x %d -> %d x %d x %d ...\n", nx_c, ny_c, nz_c, mesh.nx, mesh.ny, mesh.nz);
    Field Uc = npy_to_field(a.at("U"));
    hot_src_.clear();
    hot_turbulence_.clear();
    hot_interp_turbulence_.reset();
    hot_interp3_turbulence_.reset();
    if (p.sst()) turbulence = read_turbulence(a);
    if (turbulence.size() != Uc.size()) turbulence.clear();
    std::unique_ptr<LeafIndex2D> leaves;   // of a 2-D adaptive source
    hot_src_nx_ = hot_src_ny_ = 0;
    hot_src_nz_ = 1;
    if (a.count("leaf_level")) {
        // the checkpoint of an adaptive run: its leaves on the uniform mesh of their finest level (nx, ny, nz are the base mesh)
        const bool src_3d = a.count("leaf_k") > 0;
        if (src_3d != (nz_c > 1)) throw std::runtime_error("The adaptive checkpoint has inconsistent leaves (leaf_k and nz disagree)");
        if (mesh.is3d() != src_3d)
            throw std::runtime_error(std::string("Hot start from a ") + (src_3d ? "3-D" : "2-D") + " adaptive (AMR) checkpoint needs a " +
                                     (src_3d ? "3-D" : "2-D") + " run");
        const auto ints = [&](const char* key) {
            const std::vector<double> d = a.at(key).as_doubles();
            std::vector<int> v(d.size());
            for (size_t q = 0; q < d.size(); ++q) v[q] = static_cast<int>(d[q]);
            return v;
        };
        int nxf = 0, nyf = 0, nzf = 1;
        if (src_3d) {
            if (!turbulence.empty()) turbulence = leaves_to_uniform_3d(turbulence, ints("leaf_level"), ints("leaf_i"), ints("leaf_j"), ints("leaf_k"), nx_c, ny_c, nz_c, nxf, nyf, nzf);
            Uc = leaves_to_uniform_3d(Uc, ints("leaf_level"), ints("leaf_i"), ints("leaf_j"), ints("leaf_k"), nx_c, ny_c, nz_c, nxf, nyf, nzf);
            std::printf("[Hot Start] Adaptive checkpoint: %d x %d x %d base mesh, finest level as %d x %d x %d cells\n", nx_c, ny_c, nz_c,
                        nxf, nyf, nzf);
        } else {
            leaves = std::make_unique<LeafIndex2D>(ints("leaf_level"), ints("leaf_i"), ints("leaf_j"), nx_c, ny_c);
            nxf = leaves->nx();
            nyf = leaves->ny();
            std::printf("[Hot Start] Adaptive checkpoint: %d x %d base mesh, finest level as %d x %d cells\n", nx_c, ny_c, nxf, nyf);
        }
        nx_c = nxf;
        ny_c = nyf;
        nz_c = nzf;
    }
    if (cells && !flat() && a.count("leaf_level") && (nx_c != mesh.nx || ny_c != mesh.ny || nz_c != mesh.nz)) {
        // an adaptive target samples the finest-level field of an adaptive source at the leaf centres: keep it at its own
        // resolution, not on the base mesh (a uniform source is mapped onto the base mesh first)
        hot_src_ = Uc;
        hot_src_nx_ = nx_c;
        hot_src_ny_ = ny_c;
        hot_src_nz_ = nz_c;
    }
    const size_t expected = leaves ? a.at("leaf_level").as_doubles().size() : static_cast<size_t>(nx_c) * ny_c * nz_c;
    if (Uc.size() != expected) throw std::runtime_error("Hot-start state has " + std::to_string(Uc.size()) + " cells, expected " + std::to_string(expected));
    const auto to_mesh = [&](const Field& F) {   // onto the cells of this run's mesh
        if (nz_c > 1) return map_solution_3d(F, nx_c, ny_c, nz_c, mesh.nx, mesh.ny, mesh.nz, mesh.Lx, mesh.Ly, mesh.Lz);
        Field F2 = map_solution(F, nx_c, ny_c, mesh.nx, mesh.ny, mesh.Lx, mesh.Ly, leaves.get());
        if (!mesh.is3d()) return F2;
        Field F3(static_cast<size_t>(mesh.num_cells()));   // 2-D source on a 3-D mesh: extrude along z
        for (int k = 0; k < mesh.nz; ++k) std::copy(F2.begin(), F2.end(), F3.begin() + static_cast<std::ptrdiff_t>(k) * F2.size());
        return F3;
    };
    if (p.sst()) {
        const bool own = hot_src_nx_ > 0;   // (an adaptive target samples an adaptive source at its own resolution, as the flow)
        if (!turbulence.empty() && !own) turbulence = to_mesh(turbulence);
        if (!turbulence.empty() && !flat()) {   // sampled at the leaf centres
            const int nx = own ? nx_c : mesh.nx, ny = own ? ny_c : mesh.ny;
            const double hx = mesh.Lx / nx, hy = mesh.Ly / ny;
            hot_turbulence_ = std::move(turbulence);
            turbulence.clear();
            const std::vector<double> xs = linspace(hx / 2.0, mesh.Lx - hx / 2.0, nx), ys = linspace(hy / 2.0, mesh.Ly - hy / 2.0, ny);
            if (mesh.is3d()) {
                const int nz = own ? nz_c : mesh.nz;
                const double hz = mesh.Lz / nz;
                hot_interp3_turbulence_ = std::make_unique<GridInterp3D>(xs, ys, linspace(hz / 2.0, mesh.Lz - hz / 2.0, nz), hot_turbulence_);
            } else hot_interp_turbulence_ = std::make_unique<GridInterp2D>(xs, ys, hot_turbulence_, own ? leaves.get() : nullptr);
        }
    }
    Field on_mesh = to_mesh(Uc);
    hot_leaves_ = std::move(leaves);   // (what the interpolators above and those of the leaves point to)
    return on_mesh;
}

void Simulation::write_run_record(int ranks, int first_step) const {
    const fs::path dir = fs::path(exporter.output_dir()) / (first_step > 0 ? "run_record_from" + std::to_string(first_step) : std::string("run_record"));
    const fs::path tmp = fs::path(dir).concat(".tmp");
    try {
        fs::remove_all(tmp);
        Params run = p.source;
        // files the case names beside itself (or from the current folder): the record lies elsewhere, so it holds where they are
        const auto pin = [&run](const char* key, const fs::path& file) { run.set(key, fs::absolute(file).generic_string()); };
        if (!run.str("mesh_file").empty()) pin("mesh_file", fs::path(test_case->source).parent_path() / run.str("mesh_file"));
        std::error_code ec;
        if (p.use_ibm && !p.ibm_file.empty() && fs::exists(fs::path(test_case->source).parent_path() / p.ibm_file, ec))
            pin("ibm_file", fs::path(test_case->source).parent_path() / p.ibm_file);
        else if (p.use_ibm && !p.ibm_file.empty() && fs::exists(p.ibm_file, ec))
            pin("ibm_file", p.ibm_file);
        if (p.use_hot_start && !p.hot_start_file.empty()) pin("hot_start_file", p.hot_start_file);

        const std::string suffix = " record";   // its own name: running it again does not write over this folder
        std::string name = test_case->key;
        if (name.size() < suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) name += suffix;
        const std::string file = save_case(*test_case, run, tmp.generic_string(), name);

        std::ostringstream head;
        head << "# Run record: what made the files of the folder above. Run it again with: fenice --case <this folder>\n";
        head << "# solver: " << solver_version() << "\n";
        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        head << "# ranks x threads: " << ranks << " x " << threads << "\n";
        if (first_step > 0) head << "# resumed from the checkpoint of step " << first_step << "\n";
        if (p.max_steps > 0) head << "# limited to max_steps = " << p.max_steps << " (not part of a case: give it again)\n";
        for (const EnvSwitch& s : env_switches()) {
            const char* v = std::getenv(s.name);
            if (v && *v) head << "# switch: " << s.name << "=" << v << "\n";
        }
        std::stringstream body;
        {
            std::ifstream in(file, std::ios::binary);
            body << in.rdbuf();
        }
        {
            std::ofstream out(file, std::ios::binary | std::ios::trunc);
            out << head.str() << body.str();
            if (!out) throw std::runtime_error("cannot write " + file);
        }
        fs::remove_all(dir);
        fs::rename(tmp, dir);
    } catch (const std::exception& e) {
        std::error_code ec;
        fs::remove_all(tmp, ec);
        std::fprintf(stderr, "[WARNING] the run record was not written: %s\n", e.what());
    }
}

void Simulation::dump_final_state(int step, const LeafArrays* leaves) const {
    if (p.dump_state.empty()) return;
    NpzArchive a;
    a["t"] = NpyArray::from_double(t);
    a["step"] = NpyArray::from_int(step);
    if (cells && !flat()) {
        const bool octree = cells->dim == 3;
        const LeafArrays lf = leaves ? *leaves : LeafArrays{&cells->level, &cells->ci, &cells->cj, &cells->U, octree ? &cells->ck : nullptr};
        const size_t n = lf.level->size(), cols = octree ? 7 : 5;   // x0, x1, y0, y1[, z0, z1], level
        std::vector<double> meta;
        meta.reserve(n * cols);
        for (size_t k = 0; k < n; ++k) {
            const int l = (*lf.level)[k], i = (*lf.ci)[k], j = (*lf.cj)[k];
            meta.insert(meta.end(), {cells->x0 + i * cells->dx(l), cells->x0 + (i + 1) * cells->dx(l),
                                     cells->y0 + j * cells->dy(l), cells->y0 + (j + 1) * cells->dy(l)});
            if (octree) {
                const int z = (*lf.ck)[k];
                meta.insert(meta.end(), {cells->z0 + z * cells->dz(l), cells->z0 + (z + 1) * cells->dz(l)});
            }
            meta.push_back(static_cast<double>(l));
        }
        a["U"] = field_to_npy(*lf.U, octree ? kNVar : 4);   // (3-D: rho w too)
        a["leaf_meta"] = NpyArray::from_doubles(meta, {static_cast<int64_t>(n), static_cast<int64_t>(cols)});
        if (p.sst()) a["turbulence"] = field_to_npy(leaves && leaves->T ? *leaves->T : cells->T, 2);
    } else {
        a["U"] = field_to_npy(U, mesh.is3d() ? kNVar : 4);
        if (p.sst()) a["turbulence"] = field_to_npy(turbulence, 2);
    }
    write_npz(p.dump_state, a);
}

}   // namespace fv
