#pragma once

#include "vulkan_context.hpp"

#include <memory>

struct FramePasses;

struct WobGuideSettings {
    unsigned grid = 0;
    unsigned iterations = 0;
    unsigned bins = 0;
    unsigned strength = 0;
};

void runWobBenchmark(const VulkanContext& context, const char* input, const char* output,
                     unsigned warmup, unsigned repeats, unsigned grid, bool guided,
                     unsigned pathBudget, bool totalOnly, bool liveTiming, WobGuideSettings guide,
                     unsigned cleanupSweeps);

class WobProjection {
public:
    static constexpr unsigned hybridPaths = 8192;
    WobProjection(const VulkanContext& context, uint32_t grid);
    ~WobProjection();
    WobProjection(const WobProjection&) = delete;
    WobProjection& operator=(const WobProjection&) = delete;

    void initializeDemo(unsigned cleanupSweeps = 0);
    void recordProjection(VkCommandBuffer commands, VkBuffer velocities, VkDeviceSize offset,
                          bool guided, FramePasses* trace) const;

private:
    struct Resources;
    std::unique_ptr<Resources> resources;
    friend void runWobBenchmark(const VulkanContext&, const char*, const char*, unsigned, unsigned, unsigned,
                                bool, unsigned, bool, bool, WobGuideSettings, unsigned);
};
