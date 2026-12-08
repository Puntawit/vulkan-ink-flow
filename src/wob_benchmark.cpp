#include "wob_projection.hpp"
#include "wob_draws.hpp"
#include "gpu_pass.hpp"
#include "simulation.hpp"
#include "../shaders/wob_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {

constexpr uint32_t workgroups(uint32_t words) { return (words + WOB_LANES - 1) / WOB_LANES; }
enum Pass : uint32_t { Divergence, Prepare, WallVolume, Trace, Reduce, Project, Guide, GuidedTrace };
constexpr std::array uniformPasses{Divergence, Prepare, WallVolume, Trace, Reduce, Project};
constexpr std::array guidedPasses{Divergence, Guide, Prepare, WallVolume, GuidedTrace, Reduce, Project};
constexpr std::array passLabels{"WoB: Divergence check", "WoB: Prepare samples", "WoB: Wall volume",
    "WoB: Trace and scatter", "WoB: Reduce wall bins", "WoB: MAC face projection",
    "WoB: Coarse Jacobi guide", "WoB: Guided trace and scatter"};
constexpr uint32_t passCount(bool guided) { return guided ? guidedPasses.size() : uniformPasses.size(); }
constexpr WobGuideSettings defaultGuide{WOB_GUIDE_N, WOB_GUIDE_ITERATIONS, WOB_GUIDE_BINS, WOB_GUIDE_STRENGTH};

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
    uint32_t pathBudget = 0;
    WobGuideSettings guide = defaultGuide;
    uint32_t paths() const { return pathBudget ? pathBudget : (grid >= 64 ? WOB_PATHS_64 : WOB_PATHS); }
    uint32_t pairs() const { return grid == 256 ? WOB_PAIRS_256 : WOB_PAIRS; }
    uint32_t drawCount() const { return 4 * pairs() + paths() * (WOB_DEPTH + 1); }
    VkDeviceSize velocityWords() const { return 2 * grid * (grid + 1); }
    VkDeviceSize outputBytes() const { return velocityWords() * sizeof(float); }
    VkDeviceSize inputBytes() const { return outputBytes() + drawCount() * sizeof(float); }
    Buffer input, workspace, output, staging, liveVelocity;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    VkQueryPool queries = VK_NULL_HANDLE;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    std::array<VkPipeline, passLabels.size()> pipelines{};
    std::unique_ptr<InkSimulation> simulationCleanup;

    ~Resources() {
        const VkDevice device = context.device;
        vkDeviceWaitIdle(device);
        simulationCleanup.reset();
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
        liveVelocity.destroy(device);
        staging.destroy(device);
        output.destroy(device);
        workspace.destroy(device);
        input.destroy(device);
    }

    void initialize(uint32_t queryCount) {
        const VkDevice device = context.device;
        constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        input.create(context, inputBytes(), storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, local);
        const VkDeviceSize words = 1 + 6 * pairs() + 3 * WOB_NODES + 4 * paths() * (WOB_DEPTH + 1)
            + 2 * guide.grid * (guide.grid + 1);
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
        std::array<VkSpecializationMapEntry, 8> entries{};
        for (uint32_t i = 0; i < entries.size(); ++i) {
            entries[i] = {i, i * uint32_t(sizeof(uint32_t)), sizeof(uint32_t)};
        }
        for (uint32_t pass = 0; pass < pipelines.size(); ++pass) {
            // Keep common pipelines independent of the guide's shared array size.
            const auto& settings = pass == Guide || pass == GuidedTrace ? guide : defaultGuide;
            const uint32_t constants[]{pass, grid, paths(), settings.grid, settings.iterations,
                                       settings.bins, settings.strength, pairs()};
            const VkSpecializationInfo specialization{uint32_t(entries.size()), entries.data(), sizeof(constants), constants};
            pipeline.stage.pSpecializationInfo = &specialization;
            check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &pipelines[pass]),
                "Create WOB compute pipeline");
        }
        if (queryCount) {
            VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
            queryInfo.queryCount = queryCount;
            check(vkCreateQueryPool(device, &queryInfo, nullptr, &queries), "Create WOB timestamp pool");
        }
        commands = context.allocateCommandBuffer();
    }

    void recordPasses(VkCommandBuffer target, bool guided, bool measure = false, uint32_t start = 0,
                      FramePasses* trace = nullptr) const;
    void execute(uint32_t warmup, uint32_t repeats, bool guided, bool totalOnly, const WobProjection* live) const;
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

void WobProjection::Resources::recordPasses(VkCommandBuffer target, bool guided, bool measure,
                                            uint32_t start, FramePasses* trace) const {
    const std::array groups{1u, workgroups(std::max(2 * pairs(), uint32_t(WOB_NODES))), uint32_t(WOB_NODES),
        workgroups(paths()), workgroups(WOB_NODES), uint32_t(velocityWords()), 1u, workgroups(paths())};
    const Pass* order = guided ? guidedPasses.data() : uniformPasses.data();
    vkCmdBindDescriptorSets(target, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descriptor, 0, nullptr);
    for (uint32_t step = 0; step < passCount(guided); ++step) {
        const Pass pass = order[step];
        {
            GpuPass marker(context, target, passLabels[pass], trace);
            vkCmdBindPipeline(target, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[pass]);
            if (pass == Project && velocityWords() > WOB_MIN_GROUP_LIMIT) {
                // One workgroup per MAC face, packed into rows within the per-axis limit.
                vkCmdDispatch(target, grid + 1, 2 * grid, 1);
            } else {
                vkCmdDispatch(target, groups[pass], 1, 1);
            }
            barrier(target, compute, write, compute, readWrite);
        }
        if (measure) {
            vkCmdWriteTimestamp2(target, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, start + step + 1);
        }
    }
}

void WobProjection::Resources::execute(uint32_t warmup, uint32_t repeats, bool guided, bool totalOnly,
                                       const WobProjection* live) const {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(commands, &begin), "Begin WOB benchmark");
    const uint32_t stages = passCount(guided) + bool(simulationCleanup);
    const uint32_t queriesPerRun = totalOnly ? 2 : stages + 1;
    vkCmdResetQueryPool(commands, queries, 0, repeats * queriesPerRun);
    const VkBufferCopy upload{0, 0, inputBytes()};
    vkCmdCopyBuffer(commands, staging.buffer, input.buffer, 1, &upload);
    barrier(commands, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    constexpr auto transferRead = VK_ACCESS_2_TRANSFER_READ_BIT;
    constexpr auto transferWrite = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    const VkBufferCopy immutableUpload{0, outputBytes(), outputBytes()};
    const VkBufferCopy restore{outputBytes(), 0, outputBytes()};
    if (live) {
        vkCmdCopyBuffer(commands, staging.buffer, liveVelocity.buffer, 1, &immutableUpload);
    }
    VkBuffer projected = output.buffer;
    for (uint32_t run = 0; run < warmup + repeats; ++run) {
        if (live) {
            // As with timed Jacobi, restore the fixed input outside the projection interval.
            barrier(commands, copy, transferRead | transferWrite, copy, transferRead | transferWrite);
            vkCmdCopyBuffer(commands, liveVelocity.buffer, liveVelocity.buffer, 1, &restore);
            barrier(commands, copy, transferWrite, copy, transferRead);
        }
        const bool measure = run >= warmup;
        const uint32_t start = measure ? (run - warmup) * queriesPerRun : 0;
        if (measure) {
            vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, start);
        }
        if (live) {
            live->recordProjection(commands, liveVelocity.buffer, 0, guided, nullptr);
            projected = liveVelocity.buffer;
        } else {
            recordPasses(commands, guided, measure && !totalOnly, start);
            if (simulationCleanup) {
                projected = simulationCleanup->recordResidualProjection(commands, output.buffer);
            }
        }
        if (measure && (totalOnly || simulationCleanup)) {
            vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries,
                                 start + (totalOnly ? 1 : stages));
        }
    }
    barrier(commands, live ? copy : compute, live ? transferWrite : write, copy, transferRead);
    const VkBufferCopy download{0, inputBytes(), outputBytes()};
    vkCmdCopyBuffer(commands, projected, staging.buffer, 1, &download);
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

void WobProjection::initializeDemo(unsigned cleanupSweeps) {
    auto& state = *resources;
    if (cleanupSweeps) {
        state.pathBudget = hybridPaths;
    }
    state.initialize(0);
    if (cleanupSweeps) {
        state.simulationCleanup = std::make_unique<InkSimulation>(state.context, cleanupSweeps, state.grid);
        state.simulationCleanup->initialize(false, state.workspace.buffer);
    }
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
    static_assert(WOB_PAIRS <= 65536 && WOB_PAIRS_256 <= 65536 && WOB_PATHS <= 65536 &&
                  WOB_PATHS_64 <= 65536 && WOB_DEPTH == 4);
    generate(state.pairs(), 2, 0);
    generate(state.pairs(), 2, 7);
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

void WobProjection::recordProjection(VkCommandBuffer commands, VkBuffer velocities, VkDeviceSize offset,
                                     bool guided, FramePasses* trace) const {
    const auto& state = *resources;
    {
        GpuPass pass(state.context, commands, "WoB: Copy velocity in", trace);
        const VkBufferCopy upload{offset, 0, state.outputBytes()};
        vkCmdCopyBuffer(commands, velocities, state.input.buffer, 1, &upload);
        barrier(commands, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute, readWrite);
    }
    state.recordPasses(commands, guided, false, 0, trace);
    VkBuffer projected = state.output.buffer;
    if (state.simulationCleanup) {
        GpuPass pass(state.context, commands, "WoB: Residual cleanup and copy", trace);
        projected = state.simulationCleanup->recordResidualProjection(commands, projected);
    }
    GpuPass pass(state.context, commands, "WoB: Copy velocity out", trace);
    barrier(commands, compute, write, copy, VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkBufferCopy download{0, offset, state.outputBytes()};
    vkCmdCopyBuffer(commands, projected, velocities, 1, &download);
    barrier(commands, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute, readWrite);
}

void runWobBenchmark(const VulkanContext& context, const char* inputPath, const char* outputPath,
                     unsigned warmup, unsigned repeats, unsigned grid, bool guided, unsigned pathBudget,
                     bool totalOnly, bool liveTiming, WobGuideSettings guide, unsigned cleanupSweeps) {
    if (context.timestampValidBits == 0) {
        throw std::runtime_error("The selected Vulkan queue does not support timestamps");
    }
    WobProjection projection(context, grid);
    auto& state = *projection.resources;
    state.pathBudget = pathBudget;
    if (guide.grid) {
        state.guide = guide;
    }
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

    const uint32_t stages = passCount(guided) + (cleanupSweeps != 0);
    const uint32_t queriesPerRun = totalOnly ? 2 : stages + 1;
    state.initialize(repeats * queriesPerRun);
    if (cleanupSweeps) {
        state.simulationCleanup = std::make_unique<InkSimulation>(context, cleanupSweeps, grid);
        state.simulationCleanup->initialize(false, state.workspace.buffer);
    }
    if (liveTiming) {
        state.liveVelocity.create(context, 2 * outputBytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    void* mapped = nullptr;
    check(vkMapMemory(context.device, state.staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "Map WOB upload");
    std::copy(input.begin(), input.end(), static_cast<float*>(mapped));
    vkUnmapMemory(context.device, state.staging.memory);
    state.execute(warmup, repeats, guided, totalOnly, liveTiming ? &projection : nullptr);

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
    std::array<double, guidedPasses.size() + 2> ms{};
    for (uint32_t run = 0; run < repeats; ++run) {
        const auto offset = run * queriesPerRun;
        if (totalOnly) {
            const double total = double((timestamps[offset + 1] - timestamps[offset]) & mask) * msPerTick;
            output.write(reinterpret_cast<const char*>(&total), sizeof(total));
            continue;
        }
        for (uint32_t pass = 0; pass < stages; ++pass) {
            ms[pass] = double((timestamps[offset + pass + 1] - timestamps[offset + pass]) & mask) * msPerTick;
        }
        ms[stages] = double((timestamps[offset + stages] - timestamps[offset]) & mask) * msPerTick;
        output.write(reinterpret_cast<const char*>(ms.data()), queriesPerRun * sizeof(double));
    }
    output.close();
    if (!output) {
        throw std::runtime_error("Could not write WOB capture");
    }
}
