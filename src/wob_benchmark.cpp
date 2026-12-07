#include "wob_projection.hpp"
#include "wob_draws.hpp"
#include "gpu_pass.hpp"
#include "../shaders/wob_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {

constexpr uint32_t workgroups(uint32_t words) { return (words + WOB_LANES - 1) / WOB_LANES; }
constexpr uint32_t passCount = 6;
constexpr uint32_t queriesPerRun = passCount + 1;
constexpr std::array passLabels{"WoB: Divergence check", "WoB: Prepare samples", "WoB: Wall volume",
    "WoB: Trace and scatter", "WoB: Reduce wall bins", "WoB: MAC face projection"};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;

    void create(const VulkanContext& context, VkDeviceSize size, VkBufferUsageFlags usage,
                VkMemoryPropertyFlags memoryFlags) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size;
        info.usage = usage;
        check(vkCreateBuffer(context.device, &info, nullptr, &buffer), "Create WOB buffer");
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(context.device, buffer, &requirements);
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = findMemoryType(context.gpu, requirements.memoryTypeBits, memoryFlags);
        check(vkAllocateMemory(context.device, &allocation, nullptr, &memory), "Allocate WOB buffer");
        check(vkBindBufferMemory(context.device, buffer, memory, 0), "Bind WOB buffer");
    }

    void destroy(VkDevice device) const {
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    }
};

void barrier(VkCommandBuffer commands, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
             VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);

} // namespace

struct WobProjection::Resources {
    const VulkanContext& context;
    uint32_t grid;
    uint32_t paths() const { return grid == 64 ? WOB_PATHS_64 : WOB_PATHS; }
    uint32_t drawCount() const { return 4 * WOB_PAIRS + paths() * (WOB_DEPTH + 1); }
    VkDeviceSize velocityWords() const { return 2 * grid * (grid + 1); }
    VkDeviceSize outputBytes() const { return velocityWords() * sizeof(float); }
    VkDeviceSize inputBytes() const { return outputBytes() + drawCount() * sizeof(float); }
    Buffer input, workspace, output, staging;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    VkQueryPool queries = VK_NULL_HANDLE;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    std::array<VkPipeline, passCount> pipelines{};

    ~Resources() {
        const VkDevice device = context.device;
        vkDeviceWaitIdle(device);
        if (commands) {
            vkFreeCommandBuffers(device, context.commandPool, 1, &commands);
        }
        vkDestroyQueryPool(device, queries, nullptr);
        for (VkPipeline pipeline : pipelines) {
            vkDestroyPipeline(device, pipeline, nullptr);
        }
        vkDestroyShaderModule(device, module, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptorLayout, nullptr);
        staging.destroy(device);
        output.destroy(device);
        workspace.destroy(device);
        input.destroy(device);
    }

    void initialize(uint32_t repeats) {
        const VkDevice device = context.device;
        constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        input.create(context, inputBytes(), storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, local);
        const VkDeviceSize words = 1 + 6 * WOB_PAIRS + 3 * WOB_NODES + 4 * paths() * (WOB_DEPTH + 1);
        workspace.create(context, words * sizeof(uint32_t), storage, local);
        output.create(context, outputBytes(), storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, local);
        staging.create(context, inputBytes() + outputBytes(),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
        }
        VkDescriptorSetLayoutCreateInfo descriptorInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        descriptorInfo.bindingCount = bindings.size();
        descriptorInfo.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device, &descriptorInfo, nullptr, &descriptorLayout), "Create WOB descriptor layout");
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = 1;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        check(vkCreateDescriptorPool(device, &pool, nullptr, &descriptorPool), "Create WOB descriptor pool");
        VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocation.descriptorPool = descriptorPool;
        allocation.descriptorSetCount = 1;
        allocation.pSetLayouts = &descriptorLayout;
        check(vkAllocateDescriptorSets(device, &allocation, &descriptor), "Allocate WOB descriptors");
        const VkDescriptorBufferInfo buffers[]{
            {input.buffer, 0, VK_WHOLE_SIZE}, {workspace.buffer, 0, VK_WHOLE_SIZE}, {output.buffer, 0, VK_WHOLE_SIZE}
        };
        std::array<VkWriteDescriptorSet, 3> writes{};
        for (uint32_t i = 0; i < writes.size(); ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = descriptor;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buffers[i];
        }
        vkUpdateDescriptorSets(device, writes.size(), writes.data(), 0, nullptr);

        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorLayout;
        check(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout), "Create WOB pipeline layout");
        const auto code = loadShader("wob.comp.spv");
        VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader.codeSize = code.size() * sizeof(uint32_t);
        shader.pCode = code.data();
        check(vkCreateShaderModule(device, &shader, nullptr, &module), "Create WOB shader");

        VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline.layout = layout;
        pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = module;
        pipeline.stage.pName = "main";
        const VkSpecializationMapEntry entries[]{
            {0, 0, sizeof(uint32_t)}, {1, sizeof(uint32_t), sizeof(uint32_t)}, {2, 2 * sizeof(uint32_t), sizeof(uint32_t)}
        };
        for (uint32_t pass = 0; pass < passCount; ++pass) {
            const uint32_t constants[]{pass, grid, paths()};
            const VkSpecializationInfo specialization{3, entries, sizeof(constants), constants};
            pipeline.stage.pSpecializationInfo = &specialization;
            check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &pipelines[pass]),
                "Create WOB compute pipeline");
        }
        if (repeats) {
            VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
            queryInfo.queryCount = repeats * queriesPerRun;
            check(vkCreateQueryPool(device, &queryInfo, nullptr, &queries), "Create WOB timestamp pool");
        }
        commands = context.allocateCommandBuffer();
    }

    void recordPasses(VkCommandBuffer target, bool measure = false, uint32_t start = 0, FramePasses* trace = nullptr) const;
    void execute(uint32_t warmup, uint32_t repeats) const;
    void submit() const;
};

namespace {

void barrier(VkCommandBuffer commands, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
             VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = srcStage;
    memory.srcAccessMask = srcAccess;
    memory.dstStageMask = dstStage;
    memory.dstAccessMask = dstAccess;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    vkCmdPipelineBarrier2(commands, &dependency);
}

constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr auto copy = VK_PIPELINE_STAGE_2_COPY_BIT;
constexpr auto write = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
constexpr auto readWrite = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | write;

} // namespace

void WobProjection::Resources::recordPasses(VkCommandBuffer target, bool measure, uint32_t start, FramePasses* trace) const {
    const std::array groups{1u, workgroups(2 * WOB_PAIRS), uint32_t(WOB_NODES),
        workgroups(paths()), workgroups(WOB_NODES), uint32_t(velocityWords())};
    vkCmdBindDescriptorSets(target, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descriptor, 0, nullptr);
    for (uint32_t pass = 0; pass < passCount; ++pass) {
        {
            GpuPass marker(context, target, passLabels[pass], trace);
            vkCmdBindPipeline(target, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[pass]);
            vkCmdDispatch(target, groups[pass], 1, 1);
            barrier(target, compute, write, compute, readWrite);
        }
        if (measure) {
            vkCmdWriteTimestamp2(target, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, start + pass + 1);
        }
    }
}

void WobProjection::Resources::execute(uint32_t warmup, uint32_t repeats) const {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(commands, &begin), "Begin WOB benchmark");
    vkCmdResetQueryPool(commands, queries, 0, repeats * queriesPerRun);
    const VkBufferCopy upload{0, 0, inputBytes()};
    vkCmdCopyBuffer(commands, staging.buffer, input.buffer, 1, &upload);
    barrier(commands, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    for (uint32_t run = 0; run < warmup + repeats; ++run) {
        const bool measure = run >= warmup;
        const uint32_t start = measure ? (run - warmup) * queriesPerRun : 0;
        if (measure) {
            vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, start);
        }
        recordPasses(commands, measure, start);
    }
    barrier(commands, compute, write, copy, VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkBufferCopy download{0, inputBytes(), outputBytes()};
    vkCmdCopyBuffer(commands, output.buffer, staging.buffer, 1, &download);
    barrier(commands, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    check(vkEndCommandBuffer(commands), "End WOB benchmark");
    submit();
}

void WobProjection::Resources::submit() const {
    VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    commandInfo.commandBuffer = commands;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commandInfo;
    check(vkQueueSubmit2(context.queue, 1, &submit, VK_NULL_HANDLE), "Submit WOB commands");
    check(vkQueueWaitIdle(context.queue), "Wait for WOB commands");
}

WobProjection::WobProjection(const VulkanContext& context, uint32_t grid)
    : resources(new Resources{context, grid}) {}

WobProjection::~WobProjection() = default;

void WobProjection::initializeDemo() {
    auto& state = *resources;
    state.initialize(0);
    const VkDevice device = state.context.device;
    void* mapped = nullptr;
    check(vkMapMemory(device, state.staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "Map demo Sobol draws");
    auto* values = static_cast<float*>(mapped);
    const auto generate = [&values](uint32_t count, uint32_t width, uint32_t start) {
        for (uint32_t row = 0; row < count; ++row) {
            const uint32_t gray = row ^ (row >> 1);
            for (uint32_t dim = start; dim < start + width; ++dim) {
                uint32_t value = wobDrawDirections[dim][0];
                for (uint32_t bits = gray, bit = 1; bits; bits >>= 1, ++bit) {
                    if (bits & 1) {
                        value ^= wobDrawDirections[dim][bit];
                    }
                }
                *values++ = std::min(float(double(value) / (1u << 30)), std::nextafter(1.0f, 0.0f));
            }
        }
    };
    static_assert(WOB_PAIRS <= 65536 && WOB_PATHS <= 65536 && WOB_PATHS_64 <= 65536 && WOB_DEPTH == 4);
    generate(WOB_PAIRS, 2, 0);
    generate(WOB_PAIRS, 2, 7);
    generate(state.paths(), WOB_DEPTH + 1, 2);
    vkUnmapMemory(device, state.staging.memory);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(state.commands, &begin), "Begin demo draw upload");
    const VkBufferCopy region{0, state.outputBytes(), state.drawCount() * sizeof(float)};
    vkCmdCopyBuffer(state.commands, state.staging.buffer, state.input.buffer, 1, &region);
    barrier(state.commands, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    check(vkEndCommandBuffer(state.commands), "End demo draw upload");
    state.submit();
}

void WobProjection::recordProjection(VkCommandBuffer commands, VkBuffer velocities, VkDeviceSize offset, FramePasses* trace) const {
    const auto& state = *resources;
    {
        GpuPass pass(state.context, commands, "WoB: Copy velocity in", trace);
        const VkBufferCopy upload{offset, 0, state.outputBytes()};
        vkCmdCopyBuffer(commands, velocities, state.input.buffer, 1, &upload);
        barrier(commands, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute, readWrite);
    }
    state.recordPasses(commands, false, 0, trace);
    GpuPass pass(state.context, commands, "WoB: Copy velocity out", trace);
    barrier(commands, compute, write, copy, VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkBufferCopy download{0, offset, state.outputBytes()};
    vkCmdCopyBuffer(commands, state.output.buffer, velocities, 1, &download);
    barrier(commands, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute, readWrite);
}

void runWobBenchmark(const VulkanContext& context, const char* inputPath, const char* outputPath,
                     unsigned warmup, unsigned repeats, unsigned grid) {
    if (context.timestampValidBits == 0) {
        throw std::runtime_error("The selected Vulkan queue does not support timestamps");
    }
    WobProjection projection(context, grid);
    auto& state = *projection.resources;
    const auto inputBytes = state.inputBytes();
    const auto outputBytes = state.outputBytes();
    std::vector<float> input(inputBytes / sizeof(float));
    std::ifstream source(inputPath, std::ios::binary);
    if (!source.read(reinterpret_cast<char*>(input.data()), inputBytes) || source.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("Unexpected WOB input size");
    }
    if (!std::all_of(input.begin(), input.end(), [](float x) { return std::isfinite(x); }) ||
        !std::all_of(input.begin() + state.velocityWords(), input.end(), [](float x) { return x >= 0 && x < 1; })) {
        throw std::runtime_error("WOB input requires finite velocities and unit-interval draws");
    }

    state.initialize(repeats);
    void* mapped = nullptr;
    check(vkMapMemory(context.device, state.staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "Map WOB upload");
    std::copy(input.begin(), input.end(), static_cast<float*>(mapped));
    vkUnmapMemory(context.device, state.staging.memory);
    state.execute(warmup, repeats);

    std::vector<uint64_t> timestamps(repeats * queriesPerRun);
    check(vkGetQueryPoolResults(context.device, state.queries, 0, timestamps.size(),
        timestamps.size() * sizeof(uint64_t), timestamps.data(), sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "Read WOB timestamps");
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context.gpu, &properties);
    const double msPerTick = double(properties.limits.timestampPeriod) * 1e-6;
    const uint64_t mask = context.timestampValidBits == 64 ? UINT64_MAX :
        (uint64_t{1} << context.timestampValidBits) - 1;

    std::ofstream output(outputPath, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Cannot open WOB capture output");
    }
    check(vkMapMemory(context.device, state.staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "Map WOB readback");
    output.write(static_cast<const char*>(mapped) + inputBytes, outputBytes);
    vkUnmapMemory(context.device, state.staging.memory);
    for (uint32_t run = 0; run < repeats; ++run) {
        const auto offset = run * queriesPerRun;
        std::array<double, queriesPerRun> ms{};
        for (uint32_t pass = 0; pass < passCount; ++pass) {
            ms[pass] = double((timestamps[offset + pass + 1] - timestamps[offset + pass]) & mask) * msPerTick;
        }
        ms.back() = double((timestamps[offset + passCount] - timestamps[offset]) & mask) * msPerTick;
        output.write(reinterpret_cast<const char*>(ms.data()), sizeof(ms));
    }
    output.close();
    if (!output) {
        throw std::runtime_error("Could not write WOB capture");
    }
}
