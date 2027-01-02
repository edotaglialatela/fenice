// The graphics card through its driver alone: the driver's library is loaded when a run asks for the card, so the program starts on a machine
// without one, and needs nothing of the toolkit. The code of the card is inside the program (apps/compile_kernels.cpp).
#include "Device.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <stdexcept>
#include <vector>

#ifdef FV_GPU
#include "device_code.hpp"   // kDeviceCode, generated
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace fv {

#ifndef FV_GPU

std::unique_ptr<Device> Device::card(std::string& why) {
    why = "this program was built without the code of the graphics card (FV_GPU=ON)";
    return nullptr;
}

#else

namespace {

// (the kernels in the order of DeviceKernel)
const char* const kDeviceKernels[] = {"primitives", "riemann", "muscl", "beside", "mean", "jump", "ghost", "flux", "refined_flux", "gradient", "side_flux", "largest", "register", "update", "refined_update", "keep", "extrapolate",
                                      "walled_flux", "walled_refined_flux", "walled_update", "beside_wall", "force", "ghost_leaf", "reset", "wall_face", "wall_balance",
                                      "turbulent_flux", "sst_limit", "sst_wall_law", "sst_near_wall", "sst_value", "sst_mean", "sst_jump", "sst_band_slope", "sst_band_eddy", "sst_cell",
                                      "sst_flux", "sst_band_flux", "sst_register", "sst_update", "sst_beside", "sst_band_rate", "sst_wall_step", "sst_wall_average", "sst_wall_incline", "sst_wall_write", "sst_extrapolate",
                                      "sst_side_omega", "sst_side_slope", "sst_side_flux",
                                      "wall_zone", "wall_fit", "wall_viscous", "wall_mirror", "wall_step", "wall_change", "wall_average", "wall_incline", "wall_give", "wall_guard", "wall_write"};
static_assert(sizeof(kDeviceKernels) / sizeof(kDeviceKernels[0]) == static_cast<size_t>(DeviceKernel::Count), "a name per kernel");

constexpr int kBlock = 64;               // threads of a block: a small block keeps a level of a few hundred cells short
constexpr int kErrorMemory = 2;          // not enough of it
constexpr int kErrorPtxVersion = 222;    // the driver does not know this version of the code
constexpr const char* kDriverNeeded = "576.57 (Windows) or 575.57 (Linux)";

using Address = uint64_t;
using Handle = void*;

#ifdef _WIN32
#define FV_CALL __stdcall
#else
#define FV_CALL
#endif

struct Driver {
    int(FV_CALL* init)(unsigned);
    int(FV_CALL* count)(int*);
    int(FV_CALL* get)(int*, int);
    int(FV_CALL* name)(char*, int, int);
    int(FV_CALL* capacity)(size_t*, int);
    int(FV_CALL* room)(size_t*, size_t*);
    int(FV_CALL* lend)(void**, size_t);
    int(FV_CALL* release_lent)(void*);
    int(FV_CALL* error)(int, const char**);
    int(FV_CALL* context)(Handle*, unsigned, int);
    int(FV_CALL* destroy)(Handle);
    int(FV_CALL* load)(Handle*, const void*);
    int(FV_CALL* function)(Handle*, Handle, const char*);
    int(FV_CALL* allocate)(Address*, size_t);
    int(FV_CALL* release)(Address);
    int(FV_CALL* upload)(Address, const void*, size_t);
    int(FV_CALL* download)(void*, Address, size_t);
    int(FV_CALL* launch)(Handle, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, Handle, void**, void**);
    int(FV_CALL* wait)();

    // False: no driver on this machine.
    bool open(std::string& why) {
#ifdef _WIN32
        const HMODULE lib = LoadLibraryExA("nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        const auto find = [&](const char* n) { return reinterpret_cast<void*>(GetProcAddress(lib, n)); };
#else
        void* const lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        const auto find = [&](const char* n) { return dlsym(lib, n); };
#endif
        if (!lib) {
            why = "no driver of an NVIDIA graphics card was found";
            return false;
        }
        bool all = true;
        const auto set = [&](auto& f, const char* n) {
            f = reinterpret_cast<std::decay_t<decltype(f)>>(find(n));
            all = all && f;
        };
        set(init, "cuInit");
        set(count, "cuDeviceGetCount");
        set(get, "cuDeviceGet");
        set(name, "cuDeviceGetName");
        set(capacity, "cuDeviceTotalMem_v2");
        set(room, "cuMemGetInfo_v2");
        set(lend, "cuMemAllocHost_v2");
        set(release_lent, "cuMemFreeHost");
        set(error, "cuGetErrorString");
        set(context, "cuCtxCreate_v2");
        set(destroy, "cuCtxDestroy_v2");
        set(load, "cuModuleLoadData");
        set(function, "cuModuleGetFunction");
        set(allocate, "cuMemAlloc_v2");
        set(release, "cuMemFree_v2");
        set(upload, "cuMemcpyHtoD_v2");
        set(download, "cuMemcpyDtoH_v2");
        set(launch, "cuLaunchKernel");
        set(wait, "cuCtxSynchronize");
        if (!all) why = std::string("the driver of the graphics card is too old: version ") + kDriverNeeded + " or newer is needed";
        return all;
    }
};

class CardDevice : public Device {
public:
    explicit CardDevice(const Driver& d, int id) : d_(d) {
        char text[256] = "";
        check(d_.name(text, sizeof text, id), "name");
        name_ = text;
        check(d_.capacity(&capacity_, id), "size of its memory");
        check(d_.context(&context_, 0, id), "context");
        size_t all = 0;
        check(d_.room(&free_, &all), "its free memory");
        Handle module = nullptr;
        const int e = d_.load(&module, kDeviceCode);
        if (e == kErrorPtxVersion)
            throw std::runtime_error("the driver of the graphics card (" + name_ + ") is too old for this program: version " + kDriverNeeded + " or newer is needed");
        check(e, "code");
        for (int k = 0; k < static_cast<int>(DeviceKernel::Count); ++k)
            for (int s = 0; s < (k < static_cast<int>(DeviceKernel::WallZone) ? 2 : 1); ++s) check(d_.function(&kernel_[k][s], module, (std::string(kDeviceKernels[k]) + (s ? "_single" : "_double")).c_str()), kDeviceKernels[k]);
    }
    ~CardDevice() override { d_.destroy(context_); }   // (frees the memory and the code)
    std::string name() const override { return name_; }
    size_t capacity() const override { return capacity_; }
    void* allocate(size_t bytes) override {
        Address a = 0;
        // (Windows may lend the card memory of the computer beyond its own, for whichever arrays it likes: refused here, `lend` is for the caller to choose)
        size_t held = bytes;
        for (const auto& x : sizes_) held += x.second;
        const int e = held > free_ ? kErrorMemory : d_.allocate(&a, bytes ? bytes : 1);
        if (e == kErrorMemory)
            throw DeviceMemoryError("the memory of the graphics card (" + name_ + ", " + std::to_string(capacity_ / 1000000) + " MB) does not hold the run: it asked for " +
                                    std::to_string(held / 1000000) + " MB, and " + std::to_string(free_ / 1000000) + " were free when it started");
        check(e, "memory");
        sizes_[a] = bytes;
        return reinterpret_cast<void*>(a);
    }
    void* lend(size_t bytes) override {
        void* p = nullptr;
        const int e = d_.lend(&p, bytes ? bytes : 1);
        if (e == kErrorMemory) throw DeviceMemoryError("neither the graphics card nor the computer has the memory of the run");
        check(e, "memory of the computer");
        lent_[reinterpret_cast<Address>(p)] = bytes;
        return p;   // (the card has it at the same address)
    }
    void release(void* p) override {
        if (!p) return;
        if (const auto x = lent_.find(reinterpret_cast<Address>(p)); x != lent_.end()) {
            check(d_.release_lent(p), "memory of the computer to give back");
            lent_.erase(x);
            return;
        }
        check(d_.release(reinterpret_cast<Address>(p)), "memory to give back");
        sizes_.erase(reinterpret_cast<Address>(p));
    }
    void upload(void* to, const void* from, size_t bytes) override {
        if (is_lent(to)) {
            wait();
            std::memcpy(to, from, bytes);
            return;
        }
        if (bytes) check(d_.upload(reinterpret_cast<Address>(to), from, bytes), "copy to the card");
    }
    void download(void* to, const void* from, size_t bytes) override {
        if (is_lent(from)) {
            wait();
            std::memcpy(to, from, bytes);
            return;
        }
        if (bytes) check(d_.download(to, reinterpret_cast<Address>(from), bytes), "copy from the card");
    }
    void wait() override { check(d_.wait(), "wait"); }

protected:
    void start(DeviceKernel kernel, bool single, const void* args, size_t, int count) override {
        void* p[] = {const_cast<void*>(args), &count};
        const int k = static_cast<int>(kernel);
        check(d_.launch(kernel_[k][single ? 1 : 0], static_cast<unsigned>((count - 1) / kBlock + 1), 1, 1, kBlock, 1, 1, 0, nullptr, p, nullptr), kDeviceKernels[k]);
    }

private:
    bool is_lent(const void* p) const {   // (or a place inside)
        const Address a = reinterpret_cast<Address>(p);
        const auto x = lent_.upper_bound(a);
        return x != lent_.begin() && a < std::prev(x)->first + std::max<size_t>(std::prev(x)->second, 1);
    }
    void check(int e, const char* what) const {
        if (!e) return;
        const char* text = nullptr;
        d_.error(e, &text);
        throw std::runtime_error("graphics card, " + std::string(what) + ": " + (text ? text : "unknown error") + " (" + std::to_string(e) + ")");
    }

    Driver d_;
    std::string name_;
    size_t capacity_ = 0, free_ = 0;    // of its memory: all, and what no program used at the start
    std::map<Address, size_t> sizes_;   // of what it holds
    std::map<Address, size_t> lent_;    // and of the computer's memory it reads
    Handle context_ = nullptr;
    Handle kernel_[static_cast<int>(DeviceKernel::Count)][2] = {};
};

}   // namespace

std::unique_ptr<Device> Device::card(std::string& why) {
    Driver d;
    if (!d.open(why)) return nullptr;
    int n = 0, id = 0;
    if (d.init(0) || d.count(&n) || n < 1 || d.get(&id, 0)) {
        why = "the driver found no NVIDIA graphics card";
        return nullptr;
    }
    return std::make_unique<CardDevice>(d, id);
}

#endif

}   // namespace fv
