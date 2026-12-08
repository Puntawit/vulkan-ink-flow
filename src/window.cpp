#include "simulation.hpp"
#include "compare_display.hpp"
#include "renderdoc_capture.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using SimulationPanes = std::initializer_list<InkSimulation*>;

CompareJacobiSetting jacobiSetting(CompareJacobiPreset preset, unsigned grid, unsigned baseline) {
    switch (preset) {
    case CompareJacobiPreset::Manufactured:
        return {grid == 128 ? 2658u : 10199u, "MANUFACTURED"};
    case CompareJacobiPreset::NearWall:
        return {grid == 128 ? 4309u : 3383u, "NEAR-WALL"};
    case CompareJacobiPreset::Baseline:
        return {baseline, {}};
    }
    return {baseline, {}};
}

VkSemaphore createSemaphore(VkDevice device) {
    VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore semaphore = VK_NULL_HANDLE;
    check(vkCreateSemaphore(device, &info, nullptr, &semaphore), "Create semaphore");
    return semaphore;
}

struct Swapchain {
    VkDevice device;
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkExtent2D extent{};
    bool bgra = false;
    std::vector<VkImage> images;
    std::vector<VkSemaphore> readyToPresent;

    ~Swapchain() {
        if (handle) {
            vkDeviceWaitIdle(device);
        }
        for (VkSemaphore semaphore : readyToPresent) {
            vkDestroySemaphore(device, semaphore, nullptr);
        }
        vkDestroySwapchainKHR(device, handle, nullptr);
    }

    void create(const VulkanContext& context, int width, int height, bool profile) {
        VkSurfaceCapabilitiesKHR caps{};
        check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(context.gpu, context.surface, &caps),
            "Get surface capabilities");
        if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
            throw std::runtime_error("Window surface does not support copying into swapchain images");
        }

        uint32_t formatCount = 0;
        check(vkGetPhysicalDeviceSurfaceFormatsKHR(context.gpu, context.surface, &formatCount, nullptr),
            "Count surface formats");
        if (formatCount == 0) {
            throw std::runtime_error("Window surface has no supported formats");
        }
        std::vector<VkSurfaceFormatKHR> formats(formatCount);
        check(vkGetPhysicalDeviceSurfaceFormatsKHR(context.gpu, context.surface, &formatCount, formats.data()),
            "List surface formats");
        auto format = std::find_if(formats.begin(), formats.end(), [](VkSurfaceFormatKHR candidate) {
            return candidate.format == VK_FORMAT_B8G8R8A8_SRGB &&
                candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        });
        if (format == formats.end()) {
            format = std::find_if(formats.begin(), formats.end(), [](VkSurfaceFormatKHR candidate) {
                return candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR &&
                    (candidate.format == VK_FORMAT_B8G8R8A8_UNORM ||
                     candidate.format == VK_FORMAT_R8G8B8A8_UNORM ||
                     candidate.format == VK_FORMAT_R8G8B8A8_SRGB);
            });
        }
        if (format == formats.end()) {
            throw std::runtime_error("Window surface needs an 8-bit RGBA or BGRA format");
        }
        bgra = format->format == VK_FORMAT_B8G8R8A8_SRGB || format->format == VK_FORMAT_B8G8R8A8_UNORM;

        extent = caps.currentExtent;
        if (extent.width == UINT32_MAX) {
            extent.width = std::clamp(static_cast<uint32_t>(width),
                caps.minImageExtent.width, caps.maxImageExtent.width);
            extent.height = std::clamp(static_cast<uint32_t>(height),
                caps.minImageExtent.height, caps.maxImageExtent.height);
        }
        const uint32_t preferredCount = caps.minImageCount + 1;
        const uint32_t imageCount = caps.maxImageCount ? std::min(preferredCount, caps.maxImageCount) : preferredCount;
        constexpr VkCompositeAlphaFlagBitsKHR alphaModes[]{
            VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR
        };
        const auto alpha = std::find_if(std::begin(alphaModes), std::end(alphaModes), [&caps](auto mode) {
            return caps.supportedCompositeAlpha & mode;
        });
        if (alpha == std::end(alphaModes)) {
            throw std::runtime_error("Window surface has no supported compositing mode");
        }

        VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        info.surface = context.surface;
        info.minImageCount = imageCount;
        info.imageFormat = format->format;
        info.imageColorSpace = format->colorSpace;
        info.imageExtent = extent;
        info.imageArrayLayers = 1;
        info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.preTransform = caps.currentTransform;
        info.compositeAlpha = *alpha;
        info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        if (profile) {
            uint32_t count = 0;
            check(vkGetPhysicalDeviceSurfacePresentModesKHR(context.gpu, context.surface, &count, nullptr),
                "Count present modes");
            std::vector<VkPresentModeKHR> modes(count);
            check(vkGetPhysicalDeviceSurfacePresentModesKHR(context.gpu, context.surface, &count, modes.data()),
                "List present modes");
            if (std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_IMMEDIATE_KHR) != modes.end()) {
                info.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
            } else if (std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_MAILBOX_KHR) != modes.end()) {
                info.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
            }
            const char* mode = "FIFO";
            if (info.presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR) {
                mode = "IMMEDIATE";
            } else if (info.presentMode == VK_PRESENT_MODE_MAILBOX_KHR) {
                mode = "MAILBOX";
            }
            std::cout << "Profile framebuffer " << extent.width << 'x' << extent.height
                      << " | " << mode << " present mode" << std::endl;
        }
        info.clipped = VK_TRUE;
        check(vkCreateSwapchainKHR(device, &info, nullptr, &handle), "Create swapchain");

        uint32_t count = 0;
        check(vkGetSwapchainImagesKHR(device, handle, &count, nullptr), "Count swapchain images");
        images.resize(count);
        check(vkGetSwapchainImagesKHR(device, handle, &count, images.data()), "List swapchain images");
        // Reacquiring an image ensures its previous presentation has consumed its semaphore.
        readyToPresent.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            readyToPresent.push_back(createSemaphore(device));
        }
    }
};

struct Frame {
    const VulkanContext& context;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence finished = VK_NULL_HANDLE;
    FramePasses trace;
    bool pending = false;
    double millisecondsPerTick = 0;
    uint64_t timestampMask = 0;
    std::vector<double> projectionMs, stepMs, frameMs;
    std::array<std::vector<double>, FramePasses::capacity> passMs;

    ~Frame() {
        vkDestroyQueryPool(context.device, trace.pool, nullptr);
        vkDestroyFence(context.device, finished, nullptr);
        vkDestroySemaphore(context.device, imageAvailable, nullptr);
        if (commands) {
            vkFreeCommandBuffers(context.device, context.commandPool, 1, &commands);
        }
    }

    void initialize(bool profile) {
        commands = context.allocateCommandBuffer();
        imageAvailable = createSemaphore(context.device);
        VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        check(vkCreateFence(context.device, &info, nullptr, &finished), "Create frame fence");
        if (profile) {
            initializeTimings(FramePasses::capacity);
        }
    }

    void initializeTimings(uint32_t queryCount) {
        if (!context.timestampValidBits) {
            throw std::runtime_error("The selected queue does not support GPU timing");
        }
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context.gpu, &properties);
        millisecondsPerTick = properties.limits.timestampPeriod * 1e-6;
        timestampMask = context.timestampValidBits == 64 ? UINT64_MAX :
            (uint64_t{1} << context.timestampValidBits) - 1;
        VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        query.queryType = VK_QUERY_TYPE_TIMESTAMP;
        query.queryCount = queryCount;
        check(vkCreateQueryPool(context.device, &query, nullptr, &trace.pool), "Create profile timestamps");
    }

    double duration(uint64_t begin, uint64_t end) const {
        return ((end - begin) & timestampMask) * millisecondsPerTick;
    }

    void collect() {
        if (!pending) {
            return;
        }
        std::array<uint64_t, FramePasses::capacity> ticks{};
        check(vkGetQueryPoolResults(context.device, trace.pool, 0, trace.count, sizeof(ticks), ticks.data(),
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT), "Read frame timestamps");
        projectionMs.push_back(duration(ticks[trace.projectionBegin], ticks[trace.projectionEnd]));
        stepMs.push_back(duration(ticks[trace.stepBegin], ticks[trace.stepEnd]));
        frameMs.push_back(duration(ticks[0], ticks[trace.count - 1]));
        for (uint32_t i = 1; i < trace.count; ++i) {
            passMs[i].push_back(duration(ticks[i - 1], ticks[i]));
        }
        pending = false;
    }
};

void recordFrame(const VulkanContext& context, VkCommandBuffer commands, VkImage image, VkExtent2D extent,
                 SimulationPanes simulations, const InkBrush& brush, bool reset, FramePasses* trace,
                 const CompareDisplay* comparison, bool showDivergence) {
    check(vkResetCommandBuffer(commands, 0), "Reset frame commands");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(commands, &begin), "Begin frame commands");
    if (trace) {
        trace->begin(commands);
    }
    for (auto* simulation : simulations) {
        simulation->recordFrame(commands, brush, reset, trace, showDivergence);
    }

    {
        GpuPass pass(context, commands, "Copy to swapchain", trace);
        const VkImageSubresourceRange colorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageMemoryBarrier2 layout{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        layout.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        layout.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        layout.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        layout.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        layout.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        layout.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        layout.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        layout.image = image;
        layout.subresourceRange = colorRange;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &layout;
        vkCmdPipelineBarrier2(commands, &dependency);

        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {extent.width, extent.height, 1};
        if (comparison) {
            vkCmdCopyBufferToImage(commands, comparison->backdrop(), image, layout.newLayout, 1, &copy);
            // The pane writes overwrite rectangles of the backdrop.
            layout.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            layout.oldLayout = layout.newLayout;
            vkCmdPipelineBarrier2(commands, &dependency);
            for (size_t i = 0; i < simulations.size(); ++i) {
                const auto& pane = comparison->panes()[i];
                copy.imageOffset = {pane.offset.x, pane.offset.y, 0};
                copy.imageExtent = {pane.extent.width, pane.extent.height, 1};
                vkCmdCopyBufferToImage(commands, simulations.begin()[i]->displayBuffer(), image,
                    layout.newLayout, 1, &copy);
            }
        } else {
            vkCmdCopyBufferToImage(commands, (*simulations.begin())->displayBuffer(), image, layout.newLayout, 1, &copy);
        }

        layout.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        layout.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
        layout.dstAccessMask = VK_ACCESS_2_NONE;
        layout.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        layout.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        vkCmdPipelineBarrier2(commands, &dependency);
    }
    check(vkEndCommandBuffer(commands), "End frame commands");
}

VkResult presentFrame(Frame& frame, const Swapchain& swapchain,
                      SimulationPanes simulations, const InkBrush& brush, bool reset, bool measure,
                      const CompareDisplay* comparison, bool showDivergence) {
    const auto& context = frame.context;
    check(vkWaitForFences(context.device, 1, &frame.finished, VK_TRUE, UINT64_MAX), "Wait for frame");
    frame.collect();
    uint32_t imageIndex = 0;
    const VkResult acquire = vkAcquireNextImageKHR(
        context.device, swapchain.handle, 1000000000, frame.imageAvailable, VK_NULL_HANDLE, &imageIndex);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR || acquire == VK_TIMEOUT || acquire == VK_NOT_READY) {
        return acquire;
    }
    if (acquire != VK_SUBOPTIMAL_KHR) {
        check(acquire, "Acquire swapchain image");
    }

    recordFrame(context, frame.commands, swapchain.images[imageIndex], swapchain.extent, simulations, brush, reset,
        measure ? &frame.trace : nullptr, comparison, showDivergence);
    check(vkResetFences(context.device, 1, &frame.finished), "Reset frame fence");
    VkCommandBufferSubmitInfo commands{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    commands.commandBuffer = frame.commands;
    VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = frame.imageAvailable;
    wait.stageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = swapchain.readyToPresent[imageIndex];
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &wait;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &commands;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signal;
    check(vkQueueSubmit2(context.queue, 1, &submit, frame.finished), "Submit frame");

    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &signal.semaphore;
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain.handle;
    present.pImageIndices = &imageIndex;
    const VkResult result = vkQueuePresentKHR(context.queue, &present);
    frame.pending = measure && (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR);
    return result == VK_SUCCESS ? acquire : result;
}

struct PointerBrush {
    InkBrush brush;
    int pane = -1;
};

PointerBrush readBrush(GLFWwindow* window, VkExtent2D extent, const PointerBrush& previous,
                       const CompareDisplay* comparison) {
    PointerBrush input;
    auto& brush = input.brush;
    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
        brush.color = 1;
    } else if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
        brush.color = 2;
    } else {
        return {};
    }
    int width = 0, height = 0;
    glfwGetWindowSize(window, &width, &height);
    if (width <= 0 || height <= 0) {
        return {};
    }
    double x = 0, y = 0;
    glfwGetCursorPos(window, &x, &y);
    x *= double(extent.width) / width;
    y *= double(extent.height) / height;
    if (comparison) {
        const auto& panes = comparison->panes();
        for (size_t i = 0; i < panes.size(); ++i) {
            const auto& pane = panes[i];
            const double u = (x - pane.offset.x) / pane.extent.width;
            const double v = (y - pane.offset.y) / pane.extent.height;
            if (u >= 0 && u < 1 && v >= 0 && v < 1) {
                brush.x = u;
                brush.y = v;
                input.pane = static_cast<int>(i);
                break;
            }
        }
        if (input.pane == -1) {
            return {};
        }
    } else {
        const double side = std::min(extent.width, extent.height);
        brush.x = (x - (extent.width - side) * 0.5) / side;
        brush.y = (y - (extent.height - side) * 0.5) / side;
        input.pane = 0;
    }
    if (brush.x < 0 || brush.x >= 1 || brush.y < 0 || brush.y >= 1) {
        return {};
    }
    if (input.pane == previous.pane && brush.color == previous.brush.color) {
        brush.forceX = std::clamp(10 * (brush.x - previous.brush.x), -0.4f, 0.4f);
        brush.forceY = std::clamp(10 * (brush.y - previous.brush.y), -0.4f, 0.4f);
    }
    return input;
}

constexpr unsigned wallPresetSteps = 120;

InkBrush wallBrush(unsigned step) {
    const float section = float(step) / (wallPresetSteps - 1);
    return {0.045f + 0.035f * std::sin(3.14159265f * section), 0.15f + 0.7f * section,
        -0.24f, 0.16f, step < wallPresetSteps / 2 ? 1 : 2};
}

InkBrush profileBrush(unsigned frame) {
    const float angle = 0.035f * frame;
    return {0.5f + 0.24f * std::cos(angle), 0.5f + 0.24f * std::sin(angle),
            -0.16f * std::sin(angle), 0.16f * std::cos(angle), frame % 120 < 60 ? 1 : 2};
}

void showSolver(GLFWwindow* window, Projection solver) {
    switch (solver) {
    case Projection::Jacobi:
        glfwSetWindowTitle(window, "Vulkan Ink Flow | Jacobi active | [2] WoB [3] Guided WoB");
        break;
    case Projection::WalkOnBoundary:
        glfwSetWindowTitle(window, "Vulkan Ink Flow | Walk-on-boundary active | [1] Jacobi [3] Guided WoB");
        break;
    case Projection::GuidedWalkOnBoundary:
        glfwSetWindowTitle(window, "Vulkan Ink Flow | Guided walk-on-boundary active | [1] Jacobi [2] WoB");
        break;
    }
}

void printTimes(const char* label, std::vector<double>& samples, const char* scope = "GPU") {
    if (samples.empty()) {
        return;
    }
    std::sort(samples.begin(), samples.end());
    const size_t middle = samples.size() / 2;
    const double median = (samples[middle] + samples[(samples.size() - 1) / 2]) * 0.5;
    const size_t p95 = (95 * samples.size() + 99) / 100 - 1;
    std::cout << std::fixed << std::setprecision(5) << label << ' ' << scope << " median / p95 "
              << median << " / " << samples[p95] << " ms\n";
}

} // namespace

void runStepProfile(const VulkanContext& context, unsigned stepLimit, InkSimulation& simulation, const char* samplesPath) {
    constexpr uint32_t warmups = 30;
    const uint32_t measured = stepLimit - warmups;
    Frame batch{context};
    batch.commands = context.allocateCommandBuffer();
    batch.initializeTimings(measured * FramePasses::capacity);
    std::vector<FramePasses> traces(measured);

    const auto record = [&](uint32_t beginStep, uint32_t endStep, bool measure) {
        const VkCommandBuffer commands = batch.commands;
        check(vkResetCommandBuffer(commands, 0), "Reset step batch");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(commands, &begin), "Begin step batch");
        for (uint32_t step = beginStep; step < endStep; ++step) {
            FramePasses* trace = nullptr;
            if (measure) {
                const uint32_t index = step - warmups;
                trace = &traces[index];
                trace->pool = batch.trace.pool;
                trace->begin(commands, index * FramePasses::capacity);
            }
            simulation.recordStep(commands, profileBrush(step), false, trace);
        }
        check(vkEndCommandBuffer(commands), "End step batch");
    };
    const auto submit = [&] {
        VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        command.commandBuffer = batch.commands;
        VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &command;
        const auto start = std::chrono::steady_clock::now();
        check(vkQueueSubmit2(context.queue, 1, &submit, VK_NULL_HANDLE), "Submit step batch");
        check(vkQueueWaitIdle(context.queue), "Wait for step batch");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    record(0, warmups, false);
    submit();
    record(warmups, stepLimit, true);
    const double elapsed = submit();

    std::ofstream csv;
    if (samplesPath) {
        csv.open(samplesPath);
        csv << std::setprecision(12) << "step,projection_ms,simulation_step_ms\n";
    }
    for (uint32_t index = 0; index < measured; ++index) {
        const auto& trace = traces[index];
        std::array<uint64_t, FramePasses::capacity> ticks{};
        check(vkGetQueryPoolResults(context.device, trace.pool, trace.queryStart, trace.count, sizeof(ticks),
            ticks.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT), "Read step timestamps");
        const double projection = batch.duration(ticks[trace.projectionBegin], ticks[trace.projectionEnd]);
        const double step = batch.duration(ticks[trace.stepBegin], ticks[trace.stepEnd]);
        if (projection <= 0 || step < projection) {
            throw std::runtime_error("Invalid simulation step timestamps");
        }
        batch.projectionMs.push_back(projection);
        batch.stepMs.push_back(step);
        if (samplesPath) {
            csv << index + warmups << ',' << projection << ',' << step << '\n';
        }
    }
    if (samplesPath) {
        csv.close();
        if (!csv) {
            throw std::runtime_error("Could not write step timing CSV");
        }
    }
    std::cout << "Profiled " << measured << " simulation steps after " << warmups << " warmups\n";
    printTimes("Projection", batch.projectionMs);
    printTimes("Simulation step", batch.stepMs);
    std::cout << "Host submit-to-completion " << elapsed << " ms per batch / "
              << elapsed / measured << " ms per step\n";
}

void runWindow(const VulkanContext& context, GLFWwindow* window, unsigned frameLimit, SimulationPanes simulations,
               unsigned jacobiIterations, bool profile, bool captureD2, CompareJacobiPreset comparePreset) {
    Frame frame{context};
    frame.initialize(profile);
    RenderDocCapture capture;
    auto& simulation = **simulations.begin();
    const bool comparing = simulations.size() > 1;
    const auto captureSolver = simulation.projection();
    if (captureD2) {
        capture.attach();
        simulation.setProjection(Projection::Jacobi);
    }
    const bool scripted = profile || captureD2;
    bool showDivergence = false;
    bool divergenceDown = false;
    bool presetDown = false;
    bool comparisonReset = false;
    unsigned wallStep = wallPresetSteps;
    auto jacobi = jacobiSetting(comparePreset, simulation.grid(), jacobiIterations);
    std::string comparisonTitle;
    const auto showComparisonTitle = [&] {
        const std::string label = jacobi.fixture.empty() ? "baseline" : "B cap: " + std::string(jacobi.fixture);
        const std::string title = comparisonTitle + " | Jacobi " + std::to_string(jacobi.iterations) +
            " [" + label + "]" + (showDivergence ? " | Signed divergence" : " | Ink");
        glfwSetWindowTitle(window, title.c_str());
    };
    if (comparing) {
        const std::string dimension = std::to_string(simulation.grid());
        comparisonTitle = "Vulkan Ink Flow | Live comparison " + dimension + "x" + dimension;
        simulation.setJacobiIterations(jacobi.iterations);
        glfwSetInputMode(window, GLFW_STICKY_KEYS, GLFW_TRUE);
        showComparisonTitle();
    } else {
        showSolver(window, simulation.projection());
    }
    unsigned presented = 0;
    std::array<std::vector<double>, 3> compareIntervals;
    auto lastPresent = std::chrono::steady_clock::now();
    while (!glfwWindowShouldClose(window) && (!frameLimit || presented < frameLimit)) {
        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        if (width == 0 || height == 0) {
            glfwWaitEvents();
            continue;
        }

        CompareDisplay backdrop(context); // The swapchain waits before the backdrop is released.
        Swapchain swapchain{context.device};
        swapchain.create(context, width, height, scripted);
        const CompareDisplay* comparison = comparing ? &backdrop : nullptr;
        if (comparing) {
            backdrop.initialize(swapchain.extent, swapchain.bgra, simulation.grid());
            backdrop.drawLabels(jacobi);
            for (size_t i = 0; i < simulations.size(); ++i) {
                simulations.begin()[i]->resizeDisplay(backdrop.panes()[i].extent, swapchain.bgra);
            }
        } else {
            simulation.resizeDisplay(swapchain.extent, swapchain.bgra);
        }
        PointerBrush previous;
        bool resetDown = false;
        while (!glfwWindowShouldClose(window) && (!frameLimit || presented < frameLimit)) {
            glfwPollEvents();
            if (glfwWindowShouldClose(window) || glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
                glfwSetWindowShouldClose(window, GLFW_TRUE);
                break;
            }
            if (comparing) {
                bool changed = false;
                if (simulation.grid() > 64) {
                    const bool baselineKey = glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS;
                    const bool manufacturedKey = glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS;
                    const bool nearWallKey = glfwGetKey(window, GLFW_KEY_3) == GLFW_PRESS;
                    auto requested = comparePreset;
                    if (baselineKey) {
                        requested = CompareJacobiPreset::Baseline;
                    } else if (manufacturedKey) {
                        requested = CompareJacobiPreset::Manufactured;
                    } else if (nearWallKey) {
                        requested = CompareJacobiPreset::NearWall;
                    }
                    if (requested != comparePreset) {
                        comparePreset = requested;
                        jacobi = jacobiSetting(comparePreset, simulation.grid(), jacobiIterations);
                        simulation.setJacobiIterations(jacobi.iterations);
                        // The previous frame may still be copying the host-visible labels.
                        check(vkWaitForFences(context.device, 1, &frame.finished, VK_TRUE, UINT64_MAX),
                              "Wait before updating comparison labels");
                        backdrop.drawLabels(jacobi);
                        comparisonReset = true;
                        wallStep = wallPresetSteps;
                        changed = true;
                    }
                }
                const bool toggle = glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS;
                if (toggle && !divergenceDown) {
                    showDivergence = !showDivergence;
                    changed = true;
                }
                if (changed) {
                    showComparisonTitle();
                }
                divergenceDown = toggle;
            } else if (!scripted) {
                auto solver = simulation.projection();
                if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS) {
                    solver = Projection::Jacobi;
                } else if (glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS) {
                    solver = Projection::WalkOnBoundary;
                } else if (glfwGetKey(window, GLFW_KEY_3) == GLFW_PRESS) {
                    solver = Projection::GuidedWalkOnBoundary;
                }
                if (solver != simulation.projection()) {
                    simulation.setProjection(solver);
                    showSolver(window, solver);
                }
            }
            const bool captureNow = captureD2 && presented == 30;
            if (captureNow) {
                check(vkQueueWaitIdle(context.queue), "Wait for shared D2 warmup");
                simulation.setProjection(captureSolver);
                showSolver(window, captureSolver);
                capture.begin();
            }
            const auto pointer = scripted || comparisonReset ? PointerBrush{} :
                readBrush(window, swapchain.extent, previous, comparison);
            auto brush = scripted ? profileBrush(presented) : pointer.brush;
            const bool reset = !scripted && glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS;
            const bool preset = comparing && glfwGetKey(window, GLFW_KEY_P) == GLFW_PRESS;
            const bool startPreset = preset && !presetDown;
            const bool resetFrame = (reset && !resetDown) || startPreset || comparisonReset;
            unsigned nextWallStep = wallStep;
            if (startPreset) {
                nextWallStep = 0;
            } else if (reset || brush.color) {
                nextWallStep = wallPresetSteps;
            }
            const bool presetBrush = nextWallStep < wallPresetSteps;
            if (presetBrush) {
                brush = wallBrush(nextWallStep++);
            }
            const VkResult result = presentFrame(frame, swapchain, simulations, brush, resetFrame,
                profile && presented >= 30, comparison, showDivergence);
            if (captureNow) {
                if (result != VK_SUBOPTIMAL_KHR) {
                    check(result, "Present D2 capture frame");
                }
                capture.finish();
            }
            if (result == VK_ERROR_OUT_OF_DATE_KHR) {
                break;
            }
            if (result == VK_TIMEOUT || result == VK_NOT_READY) {
                continue;
            }
            resetDown = reset;
            presetDown = preset;
            comparisonReset = false;
            wallStep = nextWallStep;
            previous = comparing && resetFrame ? PointerBrush{} : pointer;
            if (result == VK_SUBOPTIMAL_KHR) {
                ++presented;
                break;
            }
            check(result, "Present frame");
            ++presented;
            if (comparing && frameLimit) {
                const auto now = std::chrono::steady_clock::now();
                if (presented > 30 && presetBrush && wallStep > 1) {
                    compareIntervals[static_cast<size_t>(comparePreset)].push_back(
                        std::chrono::duration<double, std::milli>(now - lastPresent).count());
                }
                lastPresent = now;
            }
        }
    }
    if (captureD2 && presented != frameLimit) {
        throw std::runtime_error("The D2 capture ended before frame 31");
    }
    if (profile) {
        frame.collect(); // The final swapchain destruction has waited for the GPU.
        if (presented != frameLimit || frame.frameMs.size() != frameLimit - 30) {
            throw std::runtime_error("The frame profile ended before all samples were collected");
        }
        std::cout << "Profiled " << frame.frameMs.size() << " frames after 30 warmups\n";
        printTimes("Projection", frame.projectionMs);
        printTimes("Simulation step", frame.stepMs);
        printTimes("Whole frame", frame.frameMs);
        for (uint32_t i = 1; i < frame.trace.count; ++i) {
            printTimes(frame.trace.labels[i], frame.passMs[i]);
        }
    }
    for (size_t i = 0; i < compareIntervals.size(); ++i) {
        auto& intervals = compareIntervals[i];
        if (!intervals.empty()) {
            const auto setting = jacobiSetting(static_cast<CompareJacobiPreset>(i), simulation.grid(), jacobiIterations);
            std::cout << "Measured " << intervals.size() << " near-wall preset frame intervals"
                      << " with Jacobi " << setting.iterations << '\n';
            printTimes("Three-pane frame interval", intervals, "wall-clock");
        }
    }
    std::cout << "Presented " << presented << " frames" << std::endl;
}
