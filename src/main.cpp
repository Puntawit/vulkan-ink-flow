#include "simulation.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

void runComputeSmoke(const VulkanContext& context);
void runWindow(const VulkanContext& context, GLFWwindow* window, unsigned frameLimit, InkSimulation& simulation,
               bool profile, bool captureD2);
void runWobBenchmark(const VulkanContext& context, const char* input, const char* output,
                     unsigned warmup, unsigned repeats, unsigned grid);

namespace {

struct Window {
    GLFWwindow* handle = nullptr;
    bool initialized = false;

    void open(bool profile) {
        initialized = glfwInit() == GLFW_TRUE;
        if (!initialized) {
            throw std::runtime_error("Could not initialize GLFW");
        }
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        if (profile) {
            glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
            glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
        }
        handle = glfwCreateWindow(profile ? 1920 : 960, profile ? 1080 : 540, "Vulkan Ink Flow", nullptr, nullptr);
        if (!handle) {
            throw std::runtime_error("Could not open a GLFW window");
        }
    }

    ~Window() {
        if (handle) {
            glfwDestroyWindow(handle);
        }
        if (initialized) {
            glfwTerminate();
        }
    }
};

unsigned positiveInteger(const char* text) {
    const std::string_view value = text;
    const auto end = value.data() + value.size();
    unsigned result = 0;
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !result) {
        throw std::runtime_error("Expected a positive integer");
    }
    return result;
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool headless = false;
        bool validation = false;
        unsigned frameLimit = 0;
        unsigned iterations = 0;
        const char* capture = nullptr;
        const char* jacobiInput = nullptr;
        bool profile = false;
        bool captureD2 = false;
        Projection solver = Projection::Jacobi;
        const char* wobInput = nullptr;
        const char* wobOutput = nullptr;
        unsigned wobWarmup = 5;
        unsigned wobRepeats = 30;
        unsigned wobGrid = 32;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--headless") {
                headless = true;
            } else if (arg == "--validation") {
                validation = true;
            } else if (arg == "--frames" && i + 1 < argc) {
                frameLimit = positiveInteger(argv[++i]);
            } else if (arg == "--iterations" && i + 1 < argc) {
                iterations = positiveInteger(argv[++i]);
                if (iterations > 2000) {
                    throw std::runtime_error("--iterations must be between 1 and 2000");
                }
            } else if (arg == "--jacobi-check" && i + 1 < argc) {
                capture = argv[++i];
                headless = true;
            } else if (arg == "--jacobi-input" && i + 1 < argc) {
                jacobiInput = argv[++i];
            } else if (arg == "--profile") {
                profile = true;
            } else if (arg == "--capture-d2") {
                captureD2 = true;
            } else if (arg == "--solver" && i + 1 < argc) {
                const std::string_view value = argv[++i];
                if (value == "wob") {
                    solver = Projection::WalkOnBoundary;
                } else if (value == "jacobi") {
                    solver = Projection::Jacobi;
                } else {
                    throw std::runtime_error("--solver requires jacobi or wob");
                }
            } else if (arg == "--wob-check" && i + 2 < argc) {
                wobInput = argv[++i];
                wobOutput = argv[++i];
                headless = true;
            } else if (arg == "--wob-warmup" && i + 1 < argc) {
                wobWarmup = positiveInteger(argv[++i]);
            } else if (arg == "--wob-repeats" && i + 1 < argc) {
                wobRepeats = positiveInteger(argv[++i]);
            } else if (arg == "--wob-grid" && i + 1 < argc) {
                wobGrid = positiveInteger(argv[++i]);
            } else if (arg == "--help") {
                std::cout << "Usage: ink_flow [--headless | --frames N | --jacobi-check FILE]"
                             " [--iterations K] [--solver jacobi|wob] [--profile | --capture-d2] [--validation]\n"
                             "       ink_flow --wob-check INPUT OUTPUT"
                             " [--wob-grid 32|64] [--wob-warmup N] [--wob-repeats N] [--validation]\n";
                return 0;
            } else {
                throw std::runtime_error("Unknown or incomplete option. Use --help for usage.");
            }
        }
        if (headless && (frameLimit || profile || captureD2)) {
            throw std::runtime_error("--frames, --profile and --capture-d2 require a window");
        }
        if (captureD2) {
            if (profile || frameLimit) {
                throw std::runtime_error("--capture-d2 runs exactly 31 frames and uses its own mode");
            }
            frameLimit = 31;
        }
        if (jacobiInput && !capture) {
            throw std::runtime_error("--jacobi-input requires --jacobi-check");
        }
        if (profile) {
            frameLimit = frameLimit ? frameLimit : 330;
            if (frameLimit <= 30) {
                throw std::runtime_error("--profile requires more than 30 frames");
            }
        }
        if (wobInput && (capture || wobWarmup > 1000 || wobRepeats > 1000 || (wobGrid != 32 && wobGrid != 64))) {
            throw std::runtime_error("WOB check supports grid 32 or 64, one check and at most 1000 warmups or repeats");
        }

        Window window;
        if (!headless) {
            window.open(profile || captureD2);
        }
        std::atomic_uint validationErrors{0};
        {
            VulkanContext context;
            context.initialize(window.handle, validation ? &validationErrors : nullptr);
            if (wobInput) {
                runWobBenchmark(context, wobInput, wobOutput, wobWarmup, wobRepeats, wobGrid);
            } else {
                runComputeSmoke(context);
            }
            if (window.handle || capture) {
                const unsigned jacobiIterations = iterations ? iterations : (window.handle ? 640 : 80);
                InkSimulation simulation(context, jacobiIterations);
                simulation.initialize(window.handle != nullptr);
                simulation.setProjection(solver);
                if (capture) {
                    simulation.captureProjection(capture, jacobiInput);
                } else {
                    if (profile) {
                        if (solver == Projection::Jacobi) {
                            std::cout << "Profile solver: Jacobi (" << jacobiIterations << " iterations)\n";
                        } else {
                            std::cout << "Profile solver: Walk-on-boundary\n";
                        }
                    }
                    runWindow(context, window.handle, frameLimit, simulation, profile, captureD2);
                }
            }
        }
        if (validationErrors.load()) {
            throw std::runtime_error("Vulkan validation reported errors");
        }
        if (validation) {
            std::cout << "Vulkan validation: no errors\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
