#pragma once

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <atomic>
#include <vector>

void check(VkResult result, const char* operation);
std::vector<uint32_t> loadShader(const char* filename);
uint32_t findMemoryType(VkPhysicalDevice gpu, uint32_t typeBits, VkMemoryPropertyFlags required);

class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    void initialize(GLFWwindow* window, std::atomic_uint* validationErrors);
    VkCommandBuffer allocateCommandBuffer() const;

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t timestampValidBits = 0;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    PFN_vkCmdBeginDebugUtilsLabelEXT beginDebugLabel = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT endDebugLabel = nullptr;

private:
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
};
