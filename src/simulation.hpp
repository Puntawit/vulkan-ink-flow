#pragma once

#include "vulkan_context.hpp"
#include "gpu_pass.hpp"
#include "wob_projection.hpp"

struct InkBrush {
    float x = 0;
    float y = 0;
    float forceX = 0;
    float forceY = 0;
    int color = 0;
};

enum class Projection { Jacobi, WalkOnBoundary, GuidedWalkOnBoundary };

class InkSimulation {
public:
    InkSimulation(const VulkanContext& context, unsigned iterations, unsigned grid = 64);
    ~InkSimulation();
    InkSimulation(const InkSimulation&) = delete;
    InkSimulation& operator=(const InkSimulation&) = delete;

    void initialize(bool enableWob = false, VkBuffer projectionSkip = VK_NULL_HANDLE);
    void initializeWob(unsigned cleanupSweeps = 0);
    void resizeDisplay(VkExtent2D extent, bool bgra);
    void setProjection(Projection value) { solver = value; }
    Projection projection() const { return solver; }
    void setJacobiIterations(unsigned count) { iterations = count; }
    unsigned grid() const { return params.n; }
    void recordStep(VkCommandBuffer commands, const InkBrush& brush, bool reset, FramePasses* trace);
    void recordFrame(VkCommandBuffer commands, const InkBrush& brush, bool reset, FramePasses* trace,
                     bool showDivergence = false);
    VkBuffer displayBuffer() const { return display.buffer; }
    void captureProjection(const char* path, const char* inputPath, unsigned warmup, unsigned repeats);
    VkBuffer recordResidualProjection(VkCommandBuffer commands, VkBuffer velocities);

private:
    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };

    struct Parameters {
        int32_t pass = 0;
        int32_t n = 0;
        int32_t velocity = 0;
        int32_t pressure = 0;
        int32_t dye = 0;
        int32_t width = 0;
        int32_t height = 0;
        int32_t bgra = 0;
        float dt = 1.0f / 60.0f;
        float mouseX = 0;
        float mouseY = 0;
        float forceX = 0;
        float forceY = 0;
        int32_t brush = 0;
        int32_t checkCase = 0;
    };
    static_assert(sizeof(Parameters) == 60, "Push constants must match jacobi.comp");

    Buffer state;
    Buffer display;
    Buffer readback;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    const VulkanContext& context;
    unsigned iterations;
    Projection solver = Projection::Jacobi;
    std::unique_ptr<WobProjection> wob;
    Parameters params;
    bool started = false;

    void createBuffer(Buffer& target, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memory);
    void destroyBuffer(Buffer& target) const;
    void bindBuffer(uint32_t binding, VkBuffer buffer);
    void bindPipeline(VkCommandBuffer commands) const;
    void dispatch(VkCommandBuffer commands, int pass);
    void project(VkCommandBuffer commands, FramePasses* trace = nullptr);
};
