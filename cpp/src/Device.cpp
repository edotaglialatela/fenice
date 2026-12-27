#include "Device.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "fv/Core.hpp"

namespace fv {

namespace {

using Loop = void (*)(const void* args, int count);

template <class Args>
void loop(const void* p, int count) {
    const Args& a = *static_cast<const Args*>(p);
#pragma omp parallel for schedule(static) if (count >= kOmpMinWork)
    for (int i = 0; i < count; ++i) item(a, i);
}

class HostDevice : public Device {
public:
    std::string name() const override { return "the CPU in the place of the card"; }
    void* allocate(size_t bytes) override {
        blocks_.emplace_back(new double[(bytes + 7) / 8]);
        return blocks_.back().get();
    }
    void release(void* p) override {
        blocks_.erase(std::remove_if(blocks_.begin(), blocks_.end(), [&](const std::unique_ptr<double[]>& b) { return b.get() == p; }), blocks_.end());
    }
    void upload(void* to, const void* from, size_t bytes) override { std::memcpy(to, from, bytes); }
    void download(void* to, const void* from, size_t bytes) override { std::memcpy(to, from, bytes); }
    void wait() override {}

protected:
    void start(DeviceKernel kernel, bool single, const void* args, size_t, int count) override {
        namespace d = detail::one_double;
        namespace s = detail::one_single;
        static const Loop loops[][2] = {{loop<d::PrimitivesArgs>, loop<s::PrimitivesArgs>},
                                        {loop<d::RiemannArgs>, loop<s::RiemannArgs>},
                                        {loop<d::MusclArgs>, loop<s::MusclArgs>},
                                        {loop<d::BesideArgs>, loop<s::BesideArgs>},
                                        {loop<d::MeanArgs>, loop<s::MeanArgs>},
                                        {loop<d::JumpArgs>, loop<s::JumpArgs>},
                                        {loop<d::GhostArgs>, loop<s::GhostArgs>},
                                        {loop<d::FluxArgs>, loop<s::FluxArgs>},
                                        {loop<d::RefinedFluxArgs>, loop<s::RefinedFluxArgs>},
                                        {loop<d::GradientArgs>, loop<s::GradientArgs>},
                                        {loop<d::SideFluxArgs>, loop<s::SideFluxArgs>},
                                        {loop<d::LargestArgs>, loop<s::LargestArgs>},
                                        {loop<d::RegisterArgs>, loop<s::RegisterArgs>},
                                        {loop<d::UpdateArgs>, loop<s::UpdateArgs>},
                                        {loop<d::RefinedUpdateArgs>, loop<s::RefinedUpdateArgs>},
                                        {loop<d::KeepArgs>, loop<s::KeepArgs>},
                                        {loop<d::ExtrapolateArgs>, loop<s::ExtrapolateArgs>}};
        static_assert(sizeof(loops) / sizeof(loops[0]) == static_cast<size_t>(DeviceKernel::Count), "a loop per kernel");
        loops[static_cast<int>(kernel)][single ? 1 : 0](args, count);
    }

private:
    std::vector<std::unique_ptr<double[]>> blocks_;
};

}   // namespace

std::unique_ptr<Device> Device::host() { return std::make_unique<HostDevice>(); }

}   // namespace fv
