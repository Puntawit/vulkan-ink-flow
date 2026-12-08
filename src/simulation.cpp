#include "simulation.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

enum Pass {
    Initialize, Inject, AdvectVelocity, Divergence, Jacobi, Gradient, AdvectDye, Display, DisplayDivergence
};

// Each pass may consume the previous pass's writes. Copies also share these buffers.
void bufferBarrier(VkCommandBuffer commands) {
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    memory.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    vkCmdPipelineBarrier2(commands, &dependency);
}

} // namespace

InkSimulation::InkSimulation(const VulkanContext& context, unsigned iterations, unsigned grid)
    : context(context), iterations(iterations) {
    params.n = grid;
}

InkSimulation::~InkSimulation() {
    const VkDevice device = context.device;
    vkDeviceWaitIdle(device);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, shader, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptorLayout, nullptr);
    destroyBuffer(readback);
    destroyBuffer(display);
    destroyBuffer(state);
}

void InkSimulation::createBuffer(Buffer& target, VkDeviceSize size, VkBufferUsageFlags usage,
                                 VkMemoryPropertyFlags flags) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    check(vkCreateBuffer(context.device, &info, nullptr, &target.buffer), "Create simulation buffer");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(context.device, target.buffer, &requirements);
    VkMemoryAllocateInfo memory{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    memory.allocationSize = requirements.size;
    memory.memoryTypeIndex = findMemoryType(context.gpu, requirements.memoryTypeBits, flags);
    check(vkAllocateMemory(context.device, &memory, nullptr, &target.memory), "Allocate simulation buffer");
    check(vkBindBufferMemory(context.device, target.buffer, target.memory, 0), "Bind simulation buffer");
}

void InkSimulation::destroyBuffer(Buffer& target) const {
    vkDestroyBuffer(context.device, target.buffer, nullptr);
    vkFreeMemory(context.device, target.memory, nullptr);
    target = {};
}

void InkSimulation::bindBuffer(uint32_t binding, VkBuffer buffer) {
    const VkDescriptorBufferInfo info{buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptor;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}

void InkSimulation::initialize(bool enableWob, VkBuffer projectionSkip) {
    const VkDevice device = context.device;
    const VkDeviceSize faces = params.n * (params.n + 1);
    const VkDeviceSize cells = params.n * params.n;
    // Two velocity pairs, two pressure fields, divergence, and two RGB dye fields.
    createBuffer(state, (4 * faces + 9 * cells) * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    const VkDescriptorSetLayoutBinding bindings[]{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}
    };
    VkDescriptorSetLayoutCreateInfo descriptorInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    descriptorInfo.bindingCount = 2;
    descriptorInfo.pBindings = bindings;
    check(vkCreateDescriptorSetLayout(device, &descriptorInfo, nullptr, &descriptorLayout), "Create ink descriptor layout");
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 1;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &size;
    check(vkCreateDescriptorPool(device, &pool, nullptr, &descriptorPool), "Create ink descriptor pool");
    VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocation.descriptorPool = descriptorPool;
    allocation.descriptorSetCount = 1;
    allocation.pSetLayouts = &descriptorLayout;
    check(vkAllocateDescriptorSets(device, &allocation, &descriptor), "Allocate ink descriptor set");
    bindBuffer(0, state.buffer);
    bindBuffer(1, projectionSkip ? projectionSkip : state.buffer);

    const auto code = loadShader("jacobi.comp.spv");
    VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shaderInfo.codeSize = code.size() * sizeof(uint32_t);
    shaderInfo.pCode = code.data();
    check(vkCreateShaderModule(device, &shaderInfo, nullptr, &shader), "Create Jacobi shader");
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Parameters)};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &descriptorLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &push;
    check(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout), "Create ink pipeline layout");
    VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipelineInfo.layout = layout;
    pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineInfo.stage.module = shader;
    pipelineInfo.stage.pName = "main";
    const VkBool32 cleanup = VK_TRUE;
    const VkSpecializationMapEntry entry{0, 0, sizeof(cleanup)};
    const VkSpecializationInfo specialization{1, &entry, sizeof(cleanup), &cleanup};
    if (projectionSkip) {
        pipelineInfo.stage.pSpecializationInfo = &specialization;
    }
    check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline), "Create ink pipeline");
    if (enableWob) {
        initializeWob();
    }
}

void InkSimulation::initializeWob(unsigned cleanupSweeps) {
    wob = std::make_unique<WobProjection>(context, params.n);
    wob->initializeDemo(cleanupSweeps);
}

void InkSimulation::resizeDisplay(VkExtent2D extent, bool bgra) {
    if (params.width != static_cast<int32_t>(extent.width) || params.height != static_cast<int32_t>(extent.height)) {
        destroyBuffer(display);
        createBuffer(display, VkDeviceSize(extent.width) * extent.height * sizeof(uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bindBuffer(1, display.buffer);
    }
    params.width = extent.width;
    params.height = extent.height;
    params.bgra = bgra;
}

void InkSimulation::dispatch(VkCommandBuffer commands, int pass) {
    params.pass = pass;
    vkCmdPushConstants(commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
    const bool displayPass = pass == Display || pass == DisplayDivergence;
    const int width = displayPass ? params.width : params.n + 1;
    const int height = displayPass ? params.height : params.n + 1;
    vkCmdDispatch(commands, (width + 7) / 8, (height + 7) / 8, 1);
    bufferBarrier(commands);
}

void InkSimulation::project(VkCommandBuffer commands, FramePasses* trace) {
    params.pressure = 0;
    {
        GpuPass pass(context, commands, "Jacobi: Divergence", trace);
        dispatch(commands, Divergence);
    }
    {
        GpuPass pass(context, commands, "Jacobi: Pressure iterations", trace);
        for (unsigned i = 0; i < iterations; ++i) {
            dispatch(commands, Jacobi);
            params.pressure = 1 - params.pressure;
        }
    }
    GpuPass pass(context, commands, "Jacobi: Subtract gradient", trace);
    dispatch(commands, Gradient);
}

void InkSimulation::bindPipeline(VkCommandBuffer commands) const {
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descriptor, 0, nullptr);
}

VkBuffer InkSimulation::recordResidualProjection(VkCommandBuffer commands, VkBuffer velocities) {
    bufferBarrier(commands);
    const VkBufferCopy region{0, 0, 2 * VkDeviceSize(params.n) * (params.n + 1) * sizeof(float)};
    vkCmdCopyBuffer(commands, velocities, state.buffer, 1, &region);
    bufferBarrier(commands);
    bindPipeline(commands);
    project(commands);
    return state.buffer;
}

void InkSimulation::recordStep(VkCommandBuffer commands, const InkBrush& brush, bool reset, FramePasses* trace) {
    bufferBarrier(commands);
    bindPipeline(commands);
    if (!started || reset) {
        GpuPass pass(context, commands, "Initialize simulation", nullptr);
        params.velocity = 0;
        params.dye = 0;
        dispatch(commands, Initialize);
        started = true;
    }
    if (trace) {
        trace->stamp(commands, "Step setup");
        trace->stepBegin = trace->count - 1;
    }
    if (brush.color) {
        GpuPass pass(context, commands, "Inject ink and force", trace);
        params.brush = brush.color;
        params.mouseX = brush.x;
        params.mouseY = brush.y;
        params.forceX = brush.forceX;
        params.forceY = brush.forceY;
        dispatch(commands, Inject);
    }
    {
        GpuPass pass(context, commands, "Advect velocity", trace);
        dispatch(commands, AdvectVelocity);
    }
    params.velocity = 1 - params.velocity;
    if (trace) {
        trace->projectionBegin = trace->count - 1;
    }
    if (solver != Projection::Jacobi) {
        const VkDeviceSize offset = params.velocity * 2 * params.n * (params.n + 1) * sizeof(float);
        wob->recordProjection(commands, state.buffer, offset, solver == Projection::GuidedWalkOnBoundary, trace);
        bindPipeline(commands);
    } else {
        project(commands, trace);
    }
    if (trace) {
        trace->projectionEnd = trace->count - 1;
    }
    {
        GpuPass pass(context, commands, "Advect dye", trace);
        dispatch(commands, AdvectDye);
    }
    params.dye = 1 - params.dye;
    if (trace) {
        trace->stepEnd = trace->count - 1;
    }
}

void InkSimulation::recordFrame(VkCommandBuffer commands, const InkBrush& brush, bool reset, FramePasses* trace,
                                bool showDivergence) {
    recordStep(commands, brush, reset, trace);
    GpuPass pass(context, commands, showDivergence ? "Render divergence" : "Render dye", trace);
    dispatch(commands, showDivergence ? DisplayDivergence : Display);
}

void InkSimulation::captureProjection(const char* path, const char* inputPath, unsigned warmup, unsigned repeats) {
    if (repeats && !context.timestampValidBits) {
        throw std::runtime_error("The selected Vulkan queue does not support timestamps");
    }
    const VkDeviceSize velocityBytes = 2 * params.n * (params.n + 1) * sizeof(float);
    createBuffer(readback, 2 * velocityBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (inputPath) {
        std::vector<char> input(velocityBytes);
        std::ifstream file(inputPath, std::ios::binary);
        if (!file.read(input.data(), input.size()) || file.peek() != std::ifstream::traits_type::eof()) {
            throw std::runtime_error("Jacobi input must contain one sealed MAC velocity field at the selected grid");
        }
        void* mapped = nullptr;
        check(vkMapMemory(context.device, readback.memory, 0, velocityBytes, 0, &mapped), "Map Jacobi upload");
        std::memcpy(mapped, input.data(), input.size());
        vkUnmapMemory(context.device, readback.memory);
    }

    const VkCommandBuffer commands = context.allocateCommandBuffer();
    VkQueryPool queries = VK_NULL_HANDLE;
    if (repeats) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 2 * repeats;
        check(vkCreateQueryPool(context.device, &info, nullptr, &queries), "Create Jacobi timestamp pool");
    }
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const auto beginBatch = [&] {
        check(vkBeginCommandBuffer(commands, &begin), "Begin projection check");
        bindPipeline(commands);
    };
    const auto submitBatch = [&] {
        check(vkEndCommandBuffer(commands), "End projection check");
        VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        commandInfo.commandBuffer = commands;
        VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &commandInfo;
        check(vkQueueSubmit2(context.queue, 1, &submit, VK_NULL_HANDLE), "Submit projection check");
        check(vkQueueWaitIdle(context.queue), "Wait for projection check");
    };
    beginBatch();
    VkBufferCopy region{0, 0, velocityBytes};
    if (inputPath) {
        // Keep an immutable copy in the second velocity slot for timed runs.
        region.dstOffset = repeats ? velocityBytes : 0;
        vkCmdCopyBuffer(commands, readback.buffer, state.buffer, 1, &region);
    } else {
        params.checkCase = 1;
        dispatch(commands, Initialize);
        vkCmdCopyBuffer(commands, state.buffer, readback.buffer, 1, &region);
    }
    bufferBarrier(commands);
    if (repeats) {
        vkCmdResetQueryPool(commands, queries, 0, 2 * repeats);
        const VkBufferCopy restore{velocityBytes, 0, velocityBytes};
        // Bound the command buffer for long solves without splitting a timed projection.
        constexpr unsigned batchSweepBudget = 32768;
        const unsigned batchRuns = iterations > 2000 ? batchSweepBudget / iterations : warmup + repeats;
        for (unsigned run = 0; run < warmup + repeats; ++run) {
            if (run && run % batchRuns == 0) {
                submitBatch();
                check(vkResetCommandBuffer(commands, 0), "Reset projection check commands");
                beginBatch();
            }
            vkCmdCopyBuffer(commands, state.buffer, state.buffer, 1, &restore);
            bufferBarrier(commands);
            if (run >= warmup) {
                vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, 2 * (run - warmup));
            }
            project(commands);
            if (run >= warmup) {
                vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, 2 * (run - warmup) + 1);
            }
        }
    } else {
        project(commands);
    }
    region = {0, velocityBytes, velocityBytes};
    vkCmdCopyBuffer(commands, state.buffer, readback.buffer, 1, &region);
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    memory.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    memory.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    memory.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    vkCmdPipelineBarrier2(commands, &dependency);
    submitBatch();
    vkFreeCommandBuffers(context.device, context.commandPool, 1, &commands);

    std::vector<char> capture(2 * velocityBytes);
    void* mapped = nullptr;
    check(vkMapMemory(context.device, readback.memory, 0, capture.size(), 0, &mapped), "Map projection capture");
    std::memcpy(capture.data(), mapped, capture.size());
    vkUnmapMemory(context.device, readback.memory);
    std::ofstream file(path, std::ios::binary);
    file.write(capture.data(), capture.size());
    if (repeats) {
        std::vector<uint64_t> timestamps(2 * repeats);
        const VkResult result = vkGetQueryPoolResults(context.device, queries, 0, timestamps.size(),
            timestamps.size() * sizeof(uint64_t), timestamps.data(), sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        vkDestroyQueryPool(context.device, queries, nullptr);
        check(result, "Read Jacobi timestamps");
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context.gpu, &properties);
        const double msPerTick = double(properties.limits.timestampPeriod) * 1e-6;
        const uint64_t mask = context.timestampValidBits == 64 ? UINT64_MAX :
            (uint64_t{1} << context.timestampValidBits) - 1;
        for (unsigned run = 0; run < repeats; ++run) {
            const double ms = double((timestamps[2 * run + 1] - timestamps[2 * run]) & mask) * msPerTick;
            file.write(reinterpret_cast<const char*>(&ms), sizeof(ms));
        }
    }
    file.close();
    if (!file) {
        throw std::runtime_error("Could not write projection capture");
    }
    std::cout << "Captured " << params.n << "x" << params.n << " projection with "
              << iterations << " Jacobi iterations: " << path << '\n';
}
