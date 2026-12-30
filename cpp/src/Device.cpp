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
                                        {loop<d::ExtrapolateArgs>, loop<s::ExtrapolateArgs>},
                                        {loop<d::WalledFluxArgs>, loop<s::WalledFluxArgs>},
                                        {loop<d::WalledRefinedFluxArgs>, loop<s::WalledRefinedFluxArgs>},
                                        {loop<d::WalledUpdateArgs>, loop<s::WalledUpdateArgs>},
                                        {loop<d::BesideWallArgs>, loop<s::BesideWallArgs>},
                                        {loop<d::ForceArgs>, loop<s::ForceArgs>},
                                        {loop<d::GhostLeafArgs>, loop<s::GhostLeafArgs>},
                                        {loop<d::ResetArgs>, loop<s::ResetArgs>},
                                        {loop<d::WallFaceArgs>, loop<s::WallFaceArgs>},
                                        {loop<d::WallBalanceArgs>, loop<s::WallBalanceArgs>},
                                        {loop<d::TurbulentFluxArgs>, loop<s::TurbulentFluxArgs>},
                                        {loop<d::SstLimitArgs>, loop<s::SstLimitArgs>},
                                        {loop<d::SstWallLawArgs>, loop<s::SstWallLawArgs>},
                                        {loop<d::SstNearWallArgs>, loop<s::SstNearWallArgs>},
                                        {loop<d::SstValueArgs>, loop<s::SstValueArgs>},
                                        {loop<d::SstMeanArgs>, loop<s::SstMeanArgs>},
                                        {loop<d::SstJumpArgs>, loop<s::SstJumpArgs>},
                                        {loop<d::SstBandSlopeArgs>, loop<s::SstBandSlopeArgs>},
                                        {loop<d::SstBandEddyArgs>, loop<s::SstBandEddyArgs>},
                                        {loop<d::SstCellArgs>, loop<s::SstCellArgs>},
                                        {loop<d::SstFluxArgs>, loop<s::SstFluxArgs>},
                                        {loop<d::SstBandFluxArgs>, loop<s::SstBandFluxArgs>},
                                        {loop<d::SstRegisterArgs>, loop<s::SstRegisterArgs>},
                                        {loop<d::SstUpdateArgs>, loop<s::SstUpdateArgs>},
                                        {loop<d::SstBesideArgs>, loop<s::SstBesideArgs>},
                                        {loop<d::SstBandRateArgs>, loop<s::SstBandRateArgs>},
                                        {loop<d::SstWallStepArgs>, loop<s::SstWallStepArgs>},
                                        {loop<d::SstWallAverageArgs>, loop<s::SstWallAverageArgs>},
                                        {loop<d::SstWallInclineArgs>, loop<s::SstWallInclineArgs>},
                                        {loop<d::SstWallWriteArgs>, loop<s::SstWallWriteArgs>},
                                        {loop<d::SstExtrapolateArgs>, loop<s::SstExtrapolateArgs>},
                                        {loop<d::SstSideOmegaArgs>, loop<s::SstSideOmegaArgs>},
                                        {loop<d::SstSideSlopeArgs>, loop<s::SstSideSlopeArgs>},
                                        {loop<d::SstSideFluxArgs>, loop<s::SstSideFluxArgs>},
                                        {loop<d::WallZoneArgs>, nullptr},
                                        {loop<d::WallFitArgs>, nullptr},
                                        {loop<d::WallViscousArgs>, nullptr},
                                        {loop<d::WallMirrorArgs>, nullptr},
                                        {loop<d::WallStepArgs>, nullptr},
                                        {loop<d::WallChangeArgs>, nullptr},
                                        {loop<d::WallAverageArgs>, nullptr},
                                        {loop<d::WallInclineArgs>, nullptr},
                                        {loop<d::WallGiveArgs>, nullptr},
                                        {loop<d::WallGuardArgs>, nullptr},
                                        {loop<d::WallWriteArgs>, nullptr}};
        static_assert(sizeof(loops) / sizeof(loops[0]) == static_cast<size_t>(DeviceKernel::Count), "a loop per kernel");
        loops[static_cast<int>(kernel)][single ? 1 : 0](args, count);
    }

private:
    std::vector<std::unique_ptr<double[]>> blocks_;
};

}   // namespace

std::unique_ptr<Device> Device::host() { return std::make_unique<HostDevice>(); }

}   // namespace fv
