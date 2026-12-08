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
    uint32_t stepBegin = 0;
    uint32_t stepEnd = 0;
    uint32_t queryStart = 0;

    void begin(VkCommandBuffer commands, uint32_t start = 0) {
        count = 1;
        queryStart = start;
        vkCmdResetQueryPool(commands, pool, start, capacity);
        vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, start);
    }

    void stamp(VkCommandBuffer commands, const char* label) {
        labels[count] = label;
        vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, queryStart + count++);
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
