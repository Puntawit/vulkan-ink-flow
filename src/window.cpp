#include "simulation.hpp"
#include "renderdoc_capture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {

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
    std::vector<double> projectionMs, frameMs;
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
            query.queryCount = FramePasses::capacity;
            check(vkCreateQueryPool(context.device, &query, nullptr, &trace.pool), "Create frame timestamps");
        }
    }

    void collect() {
        if (!pending) {
            return;
        }
        std::array<uint64_t, FramePasses::capacity> ticks{};
        check(vkGetQueryPoolResults(context.device, trace.pool, 0, trace.count, sizeof(ticks), ticks.data(),
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT), "Read frame timestamps");
        const auto duration = [&](uint32_t from, uint32_t to) {
            return ((ticks[to] - ticks[from]) & timestampMask) * millisecondsPerTick;
        };
        projectionMs.push_back(duration(trace.projectionBegin, trace.projectionEnd));
        frameMs.push_back(duration(0, trace.count - 1));
        for (uint32_t i = 1; i < trace.count; ++i) {
            passMs[i].push_back(duration(i - 1, i));
        }
        pending = false;
    }
};

void recordFrame(const VulkanContext& context, VkCommandBuffer commands, VkImage image, VkExtent2D extent,
                 InkSimulation& simulation, const InkBrush& brush, bool reset, FramePasses* trace) {
    check(vkResetCommandBuffer(commands, 0), "Reset frame commands");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(commands, &begin), "Begin frame commands");
    if (trace) {
        trace->begin(commands);
    }
    simulation.recordFrame(commands, brush, reset, trace);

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
        vkCmdCopyBufferToImage(commands, simulation.displayBuffer(), image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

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
                      InkSimulation& simulation, const InkBrush& brush, bool reset, bool measure) {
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

    recordFrame(context, frame.commands, swapchain.images[imageIndex], swapchain.extent, simulation, brush, reset,
        measure ? &frame.trace : nullptr);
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

InkBrush readBrush(GLFWwindow* window, VkExtent2D extent, const InkBrush& previous) {
    InkBrush brush;
    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
        brush.color = 1;
    } else if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
        brush.color = 2;
    } else {
        return brush;
    }
    int width = 0, height = 0;
    glfwGetWindowSize(window, &width, &height);
    if (width <= 0 || height <= 0) {
        return {};
    }
    double x = 0, y = 0;
    glfwGetCursorPos(window, &x, &y);
    const double side = std::min(extent.width, extent.height);
    brush.x = (x * extent.width / width - (extent.width - side) * 0.5) / side;
    brush.y = (y * extent.height / height - (extent.height - side) * 0.5) / side;
    if (brush.x < 0 || brush.x >= 1 || brush.y < 0 || brush.y >= 1) {
        return {};
    }
    if (brush.color == previous.color) {
        brush.forceX = std::clamp(10 * (brush.x - previous.x), -0.4f, 0.4f);
        brush.forceY = std::clamp(10 * (brush.y - previous.y), -0.4f, 0.4f);
    }
    return brush;
}

InkBrush profileBrush(unsigned frame) {
    const float angle = 0.035f * frame;
    return {0.5f + 0.24f * std::cos(angle), 0.5f + 0.24f * std::sin(angle),
            -0.16f * std::sin(angle), 0.16f * std::cos(angle), frame % 120 < 60 ? 1 : 2};
}

void showSolver(GLFWwindow* window, Projection solver) {
    glfwSetWindowTitle(window, solver == Projection::Jacobi
        ? "Vulkan Ink Flow | Jacobi active | [2] Walk-on-boundary"
        : "Vulkan Ink Flow | Walk-on-boundary active | [1] Jacobi");
}

void printTimes(const char* label, std::vector<double>& samples) {
    if (samples.empty()) {
        return;
    }
    std::sort(samples.begin(), samples.end());
    const size_t middle = samples.size() / 2;
    const double median = (samples[middle] + samples[(samples.size() - 1) / 2]) * 0.5;
    const size_t p95 = (95 * samples.size() + 99) / 100 - 1;
    std::cout << std::fixed << std::setprecision(5) << label << " GPU median / p95 "
              << median << " / " << samples[p95] << " ms\n";
}

} // namespace

void runWindow(const VulkanContext& context, GLFWwindow* window, unsigned frameLimit, InkSimulation& simulation,
               bool profile, bool captureD2) {
    Frame frame{context};
    frame.initialize(profile);
    RenderDocCapture capture;
    const auto captureSolver = simulation.projection();
    if (captureD2) {
        capture.attach();
        simulation.setProjection(Projection::Jacobi);
    }
    const bool scripted = profile || captureD2;
    showSolver(window, simulation.projection());
    unsigned presented = 0;
    while (!glfwWindowShouldClose(window) && (!frameLimit || presented < frameLimit)) {
        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        if (width == 0 || height == 0) {
            glfwWaitEvents();
            continue;
        }

        Swapchain swapchain{context.device};
        swapchain.create(context, width, height, scripted);
        simulation.resizeDisplay(swapchain.extent, swapchain.bgra);
        InkBrush previous;
        bool resetDown = false;
        while (!glfwWindowShouldClose(window) && (!frameLimit || presented < frameLimit)) {
            glfwPollEvents();
            if (glfwWindowShouldClose(window) || glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
                glfwSetWindowShouldClose(window, GLFW_TRUE);
                break;
            }
            if (!scripted) {
                auto solver = simulation.projection();
                if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS) {
                    solver = Projection::Jacobi;
                } else if (glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS) {
                    solver = Projection::WalkOnBoundary;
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
            const auto brush = scripted ? profileBrush(presented) : readBrush(window, swapchain.extent, previous);
            const bool reset = !scripted && glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS;
            const VkResult result = presentFrame(frame, swapchain, simulation, brush, reset && !resetDown,
                profile && presented >= 30);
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
            previous = brush;
            if (result == VK_SUBOPTIMAL_KHR) {
                ++presented;
                break;
            }
            check(result, "Present frame");
            ++presented;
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
        printTimes("Whole frame", frame.frameMs);
        for (uint32_t i = 1; i < frame.trace.count; ++i) {
            printTimes(frame.trace.labels[i], frame.passMs[i]);
        }
    }
    std::cout << "Presented " << presented << " frames" << std::endl;
}
