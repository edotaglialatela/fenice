// Internal: where the kernels of DeviceKernels.hpp run. The card (DeviceCard.cpp) or the CPU, which runs the same functions in ordinary
// loops: the check of the card's code on a machine without one.
#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

#include "DeviceKernels.hpp"

namespace fv {

// The memory of the device does not hold what was asked for.
struct DeviceMemoryError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Device {
public:
    virtual ~Device() = default;
    // The CPU in the place of the card.
    static std::unique_ptr<Device> host();
    // The first graphics card. Null if there is none this program can use; `why` then says the reason in a sentence. A card that is there but
    // refuses the program's code (a driver too old) is an error.
    static std::unique_ptr<Device> card(std::string& why);

    virtual std::string name() const = 0;
    virtual size_t capacity() const { return 0; }   // bytes of its memory (0: not known)
    // Memory of the device (a DeviceMemoryError if it has not that much), uninitialised, freed with the Device or before it by release (null: nothing), after the kernels started before.
    virtual void* allocate(size_t bytes) = 0;
    // The same in the memory of the computer, which the kernels reach over the slow link between the two (on the CPU there is no difference).
    virtual void* lend(size_t bytes) { return allocate(bytes); }
    virtual void release(void* p) = 0;
    virtual void upload(void* to, const void* from, size_t bytes) = 0;
    // Waits for the kernels started before it.
    virtual void download(void* to, const void* from, size_t bytes) = 0;
    virtual void wait() = 0;

    // Starts a kernel on the items 0 .. count - 1. The pointers of the arguments are the device's. Kernels run in the order they are started.
    template <class Args>
    void run(const Args& args, int count) {
        if (count > 0) start(Args::kKernel, Args::kInSingle, &args, sizeof(Args), count);
    }
    template <class T>
    T* array(size_t n) { return static_cast<T*>(allocate(n * sizeof(T))); }

protected:
    virtual void start(DeviceKernel kernel, bool single, const void* args, size_t bytes, int count) = 0;
};

}   // namespace fv
