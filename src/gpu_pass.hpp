#pragma once

#include "vulkan_context.hpp"

#include <array>

struct FramePasses {
    static constexpr uint32_t capacity = 16;
    VkQueryPool pool = VK_NULL_HANDLE;
    std::array<const char*, capacity> labels{};
    uint32_t count = 0;
    uint32_t projectionBegin = 0;
    uint32_t projectionEnd = 0;

    void begin(VkCommandBuffer commands) {
        count = 1;
        vkCmdResetQueryPool(commands, pool, 0, capacity);
        vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, 0);
    }

    void stamp(VkCommandBuffer commands, const char* label) {
        labels[count] = label;
        vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, count++);
    }
};

class GpuPass {
public:
    GpuPass(const VulkanContext& context, VkCommandBuffer commands, const char* label, FramePasses* trace)
        : context(context), commands(commands), label(label), trace(trace) {
        if (context.beginDebugLabel && context.endDebugLabel) {
            VkDebugUtilsLabelEXT region{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
            region.pLabelName = label;
            context.beginDebugLabel(commands, &region);
        }
    }

    ~GpuPass() {
        if (context.beginDebugLabel && context.endDebugLabel) {
            context.endDebugLabel(commands);
        }
        if (trace) {
            trace->stamp(commands, label);
        }
    }

    GpuPass(const GpuPass&) = delete;
    GpuPass& operator=(const GpuPass&) = delete;

private:
    const VulkanContext& context;
    VkCommandBuffer commands;
    const char* label;
    FramePasses* trace;
};
