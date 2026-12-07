#pragma once

#include "vulkan_context.hpp"

#include <memory>

struct FramePasses;

class WobProjection {
public:
    WobProjection(const VulkanContext& context, uint32_t grid);
    ~WobProjection();
    WobProjection(const WobProjection&) = delete;
    WobProjection& operator=(const WobProjection&) = delete;

    void initializeDemo();
    void recordProjection(VkCommandBuffer commands, VkBuffer velocities, VkDeviceSize offset, FramePasses* trace) const;

private:
    struct Resources;
    std::unique_ptr<Resources> resources;
    friend void runWobBenchmark(const VulkanContext&, const char*, const char*, unsigned, unsigned, unsigned);
};
