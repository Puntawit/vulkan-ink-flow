#pragma once

#include "vulkan_context.hpp"

#include <array>
#include <string_view>

inline constexpr unsigned compareCleanupSweeps = 28;

enum class CompareJacobiPreset { Baseline, Manufactured, NearWall };

struct CompareJacobiSetting {
    unsigned iterations;
    std::string_view fixture;
};

class CompareDisplay {
public:
    explicit CompareDisplay(const VulkanContext& context) : context(context) {}
    ~CompareDisplay();
    CompareDisplay(const CompareDisplay&) = delete;
    CompareDisplay& operator=(const CompareDisplay&) = delete;

    void initialize(VkExtent2D extent, bool bgra, unsigned grid);
    void drawLabels(CompareJacobiSetting jacobi);
    const std::array<VkRect2D, 3>& panes() const { return regions; }
    VkBuffer backdrop() const { return canvas; }

private:
    const VulkanContext& context;
    std::array<VkRect2D, 3> regions{};
    VkExtent2D extent{};
    bool bgra = false;
    unsigned grid = 0;
    unsigned scale = 1;
    VkBuffer canvas = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};
