#include "vulkan_context.hpp"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct ComputeResources {
    VkDevice device;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    ~ComputeResources() {
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyShaderModule(device, shader, nullptr);
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptorLayout, nullptr);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    }
};

} // namespace

void runComputeSmoke(const VulkanContext& context) {
    const VkDevice device = context.device;
    ComputeResources resources{device};
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = sizeof(uint32_t);
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    check(vkCreateBuffer(device, &bufferInfo, nullptr, &resources.buffer), "Create smoke buffer");

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, resources.buffer, &requirements);
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = findMemoryType(context.gpu, requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkAllocateMemory(device, &allocate, nullptr, &resources.memory), "Allocate smoke buffer memory");
    check(vkBindBufferMemory(device, resources.buffer, resources.memory, 0), "Bind smoke buffer memory");

    uint32_t value = 0;
    void* mapped = nullptr;
    check(vkMapMemory(device, resources.memory, 0, sizeof(value), 0, &mapped), "Map smoke buffer");
    std::memcpy(mapped, &value, sizeof(value));
    vkUnmapMemory(device, resources.memory);

    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo descriptorLayout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    descriptorLayout.bindingCount = 1;
    descriptorLayout.pBindings = &binding;
    check(vkCreateDescriptorSetLayout(device, &descriptorLayout, nullptr, &resources.descriptorLayout),
        "Create smoke descriptor layout");

    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 1;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &poolSize;
    check(vkCreateDescriptorPool(device, &pool, nullptr, &resources.descriptorPool), "Create smoke descriptor pool");
    VkDescriptorSetAllocateInfo descriptorAllocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    descriptorAllocate.descriptorPool = resources.descriptorPool;
    descriptorAllocate.descriptorSetCount = 1;
    descriptorAllocate.pSetLayouts = &resources.descriptorLayout;
    VkDescriptorSet descriptor = VK_NULL_HANDLE;
    check(vkAllocateDescriptorSets(device, &descriptorAllocate, &descriptor), "Allocate smoke descriptor");
    VkDescriptorBufferInfo descriptorBuffer{resources.buffer, 0, sizeof(uint32_t)};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptor;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &descriptorBuffer;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

    const auto code = loadShader("smoke.comp.spv");
    VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader.codeSize = code.size() * sizeof(uint32_t);
    shader.pCode = code.data();
    check(vkCreateShaderModule(device, &shader, nullptr, &resources.shader), "Create smoke shader");
    VkPipelineLayoutCreateInfo pipelineLayout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayout.setLayoutCount = 1;
    pipelineLayout.pSetLayouts = &resources.descriptorLayout;
    check(vkCreatePipelineLayout(device, &pipelineLayout, nullptr, &resources.pipelineLayout),
        "Create compute pipeline layout");
    VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline.layout = resources.pipelineLayout;
    pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline.stage.module = resources.shader;
    pipeline.stage.pName = "main";
    check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &resources.pipeline),
        "Create compute pipeline");

    const VkCommandBuffer commands = context.allocateCommandBuffer();
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(commands, &begin), "Begin compute commands");
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, resources.pipeline);
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, resources.pipelineLayout, 0, 1,
        &descriptor, 0, nullptr);
    vkCmdDispatch(commands, 1, 1, 1);

    // Make the shader write available before the CPU reads mapped memory.
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
    check(vkEndCommandBuffer(commands), "End compute commands");

    VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    commandInfo.commandBuffer = commands;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commandInfo;
    check(vkQueueSubmit2(context.queue, 1, &submit, VK_NULL_HANDLE), "Submit compute commands");
    check(vkQueueWaitIdle(context.queue), "Wait for compute result");
    vkFreeCommandBuffers(device, context.commandPool, 1, &commands);

    check(vkMapMemory(device, resources.memory, 0, sizeof(value), 0, &mapped), "Map compute result");
    std::memcpy(&value, mapped, sizeof(value));
    vkUnmapMemory(device, resources.memory);
    if (value != 42) {
        throw std::runtime_error("Compute smoke check expected 42 and read " + std::to_string(value));
    }
    std::cout << "Compute smoke passed: GPU wrote " << value << std::endl;
}
