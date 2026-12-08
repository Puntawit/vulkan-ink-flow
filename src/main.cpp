#include "simulation.hpp"
#include "compare_display.hpp"
#include "../shaders/wob_layout.h"

#include <charconv>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string_view>

void runComputeSmoke(const VulkanContext& context);
void runWindow(const VulkanContext& context, GLFWwindow* window, unsigned frameLimit,
               std::initializer_list<InkSimulation*> simulations, unsigned jacobiIterations,
               bool profile, bool captureD2, CompareJacobiPreset preset = CompareJacobiPreset::Baseline);
void runStepProfile(const VulkanContext& context, unsigned stepLimit, InkSimulation& simulation,
                    const char* samplesPath);

namespace {

struct Window {
    GLFWwindow* handle = nullptr;
    bool initialized = false;

    void open(bool profile, bool compare) {
        initialized = glfwInit() == GLFW_TRUE;
        if (!initialized) {
            throw std::runtime_error("Could not initialize GLFW");
        }
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        if (profile) {
            glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
            glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
        }
        handle = glfwCreateWindow(profile ? 1920 : (compare ? 1260 : 960),
                                  profile ? 1080 : (compare ? 630 : 540), "Vulkan Ink Flow", nullptr, nullptr);
        if (!handle) {
            throw std::runtime_error("Could not open a GLFW window");
        }
        if (compare) {
            glfwSetWindowSizeLimits(handle, 540, 280, GLFW_DONT_CARE, GLFW_DONT_CARE);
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

bool comparisonGrid(unsigned grid) {
    return grid == 64 || grid == 128 || grid == 256;
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool headless = false;
        bool validation = false;
        unsigned frameLimit = 0;
        unsigned iterations = 0;
        unsigned grid = 0;
        const char* capture = nullptr;
        const char* jacobiInput = nullptr;
        unsigned jacobiWarmup = 0;
        unsigned jacobiRepeats = 0;
        bool profile = false;
        bool compare = false;
        CompareJacobiPreset comparePreset = CompareJacobiPreset::Baseline;
        bool profileSteps = false;
        unsigned profileCleanup = 0;
        const char* stepSamples = nullptr;
        bool captureD2 = false;
        Projection solver = Projection::Jacobi;
        bool solverSelected = false;
        const char* wobInput = nullptr;
        const char* wobOutput = nullptr;
        unsigned wobWarmup = 5;
        unsigned wobRepeats = 30;
        unsigned wobGrid = 32;
        unsigned wobPaths = 0;
        bool wobTotalOnly = false;
        bool wobLiveTiming = false;
        unsigned wobCleanup = 0;
        WobGuideSettings wobGuide;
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
            } else if (arg == "--grid" && i + 1 < argc) {
                grid = positiveInteger(argv[++i]);
            } else if (arg == "--jacobi-check" && i + 1 < argc) {
                capture = argv[++i];
                headless = true;
            } else if (arg == "--jacobi-input" && i + 1 < argc) {
                jacobiInput = argv[++i];
            } else if (arg == "--jacobi-warmup" && i + 1 < argc) {
                jacobiWarmup = positiveInteger(argv[++i]);
            } else if (arg == "--jacobi-repeats" && i + 1 < argc) {
                jacobiRepeats = positiveInteger(argv[++i]);
            } else if (arg == "--profile") {
                profile = true;
            } else if (arg == "--compare") {
                compare = true;
            } else if (arg == "--compare-preset" && i + 1 < argc) {
                const std::string_view value = argv[++i];
                if (value == "manufactured") {
                    comparePreset = CompareJacobiPreset::Manufactured;
                } else if (value == "near-wall") {
                    comparePreset = CompareJacobiPreset::NearWall;
                } else {
                    throw std::runtime_error("--compare-preset requires manufactured or near-wall");
                }
            } else if (arg == "--profile-steps") {
                profileSteps = true;
                headless = true;
            } else if (arg == "--profile-cleanup-sweeps" && i + 1 < argc) {
                profileCleanup = positiveInteger(argv[++i]);
            } else if (arg == "--step-samples" && i + 1 < argc) {
                stepSamples = argv[++i];
            } else if (arg == "--capture-d2") {
                captureD2 = true;
            } else if (arg == "--solver" && i + 1 < argc) {
                solverSelected = true;
                const std::string_view value = argv[++i];
                if (value == "wob") {
                    solver = Projection::WalkOnBoundary;
                } else if (value == "wob-guided") {
                    solver = Projection::GuidedWalkOnBoundary;
                } else if (value == "jacobi") {
                    solver = Projection::Jacobi;
                } else {
                    throw std::runtime_error("--solver requires jacobi, wob or wob-guided");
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
            } else if (arg == "--wob-paths" && i + 1 < argc) {
                wobPaths = positiveInteger(argv[++i]);
            } else if (arg == "--wob-total-only") {
                wobTotalOnly = true;
            } else if (arg == "--wob-live-timing") {
                wobLiveTiming = wobTotalOnly = true;
            } else if (arg == "--wob-cleanup-sweeps" && i + 1 < argc) {
                wobCleanup = positiveInteger(argv[++i]);
            } else if (arg == "--wob-guide" && i + 4 < argc) {
                wobGuide = {positiveInteger(argv[++i]), positiveInteger(argv[++i]),
                            positiveInteger(argv[++i]), positiveInteger(argv[++i])};
            } else if (arg == "--help") {
                std::cout << "Usage: ink_flow [--headless | --frames N | --jacobi-check FILE]"
                             " [--iterations K] [--solver jacobi|wob|wob-guided] [--profile | --capture-d2] [--validation]\n"
                             "       ink_flow --compare [--grid 64|128|256] [--iterations K]"
                             " [--compare-preset manufactured|near-wall] [--frames N] [--validation]\n"
                             "       ink_flow --profile-steps [--frames N] [--solver jacobi|wob|wob-guided]"
                             " [--iterations K] [--profile-cleanup-sweeps N] [--step-samples CSV] [--validation]\n"
                             "       --profile also accepts --profile-cleanup-sweeps N with --solver wob\n"
                             "       ink_flow --jacobi-check OUTPUT --jacobi-input INPUT --iterations K"
                             " [--grid 64|128|256] [--jacobi-warmup N] [--jacobi-repeats N] [--validation]\n"
                             "       ink_flow --wob-check INPUT OUTPUT"
                             " [--solver wob|wob-guided] [--wob-grid 32|64|128|256] [--wob-warmup N]"
                             " [--wob-repeats N] [--wob-paths N] [--wob-total-only | --wob-live-timing]"
                             " [--wob-guide GRID SWEEPS BINS PERCENT] [--wob-cleanup-sweeps N] [--validation]\n";
                return 0;
            } else {
                throw std::runtime_error("Unknown or incomplete option. Use --help for usage.");
            }
        }
        if (headless && ((frameLimit && !profileSteps) || profile || captureD2)) {
            throw std::runtime_error("--frames, --profile and --capture-d2 require a window");
        }
        if (compare && (headless || profile || captureD2 || solverSelected)) {
            throw std::runtime_error("--compare opens a window with three fixed solver roles");
        }
        if (grid && ((!compare && !capture) || !comparisonGrid(grid))) {
            throw std::runtime_error("--grid requires --compare or --jacobi-check and supports 64, 128 or 256");
        }
        grid = grid ? grid : 64;
        if (comparePreset != CompareJacobiPreset::Baseline && (!compare || grid == 64)) {
            throw std::runtime_error("--compare-preset requires --compare with --grid 128 or 256");
        }
        const unsigned maxIterations = capture && grid > 64 ? 32768 : 2000;
        if (iterations > maxIterations) {
            throw std::runtime_error("--iterations supports up to 2000, or 32768 with larger --jacobi-check grids");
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
        if ((jacobiRepeats && !jacobiInput) || (jacobiWarmup && !jacobiRepeats) ||
            jacobiWarmup > 1000 || jacobiRepeats > 1000) {
            throw std::runtime_error("Jacobi timing requires a fixed --jacobi-input and at most 1000 warmups or repeats");
        }
        if (profile || profileSteps) {
            frameLimit = frameLimit ? frameLimit : 330;
            if (frameLimit <= 30) {
                throw std::runtime_error("Profiling requires more than 30 warmup frames or steps in total");
            }
        }
        if ((profileSteps && (capture || wobInput || frameLimit > UINT32_MAX / FramePasses::capacity)) ||
            (stepSamples && !profileSteps)) {
            throw std::runtime_error("--profile-steps uses its own capture mode and supports --step-samples");
        }
        if (profileCleanup && (!(profile || profileSteps) || solver != Projection::WalkOnBoundary ||
                               profileCleanup > 32)) {
            throw std::runtime_error("--profile-cleanup-sweeps requires a WOB profile and 1-32 sweeps");
        }
        if (wobInput && (capture || wobWarmup > 1000 || wobRepeats > 1000 ||
                         (wobGrid != 32 && !comparisonGrid(wobGrid)))) {
            throw std::runtime_error("WOB check supports grid 32, 64, 128 or 256 and at most 1000 warmups or repeats");
        }
        if (((wobPaths || wobTotalOnly) && !wobInput) || wobPaths > 65536) {
            throw std::runtime_error("WOB timing options require --wob-check and support path counts up to 65536");
        }
        if (wobGuide.grid && (!wobInput || solver != Projection::GuidedWalkOnBoundary ||
            (wobGuide.grid != 8 && wobGuide.grid != 16 && wobGuide.grid != 32) ||
            (wobGuide.bins != 4 && wobGuide.bins != 8 && wobGuide.bins != 16) ||
            wobGuide.iterations > 64 || wobGuide.strength >= 100)) {
            throw std::runtime_error("--wob-guide requires guided WOB check, grid 8/16/32, 1–64 sweeps,"
                                     " 4/8/16 bins, and 1–99 percent guide weight");
        }
        if (wobCleanup && (!wobInput || solver == Projection::GuidedWalkOnBoundary ||
                           !comparisonGrid(wobGrid) || wobCleanup > 32)) {
            throw std::runtime_error("--wob-cleanup-sweeps requires uniform WOB check at grid 64, 128 or 256 and 1-32 sweeps");
        }

        Window window;
        if (!headless) {
            window.open(profile || captureD2, compare);
        }
        std::atomic_uint validationErrors{0};
        {
            VulkanContext context;
            context.initialize(window.handle, validation ? &validationErrors : nullptr);
            if (wobInput) {
                runWobBenchmark(context, wobInput, wobOutput, wobWarmup, wobRepeats, wobGrid,
                                solver == Projection::GuidedWalkOnBoundary, wobPaths, wobTotalOnly, wobLiveTiming, wobGuide,
                                wobCleanup);
            } else {
                runComputeSmoke(context);
            }
            if (compare) {
                const unsigned jacobiIterations = iterations ? iterations : 640;
                InkSimulation jacobi(context, jacobiIterations, grid), wob(context, jacobiIterations, grid),
                    hybrid(context, jacobiIterations, grid);
                jacobi.initialize();
                wob.initialize(true);
                wob.setProjection(Projection::WalkOnBoundary);
                hybrid.initialize();
                hybrid.initializeWob(compareCleanupSweeps);
                hybrid.setProjection(Projection::WalkOnBoundary);
                runWindow(context, window.handle, frameLimit, {&jacobi, &wob, &hybrid},
                          jacobiIterations, false, false, comparePreset);
            } else if (window.handle || capture || profileSteps) {
                const unsigned jacobiIterations = iterations ? iterations : (window.handle || profileSteps ? 640 : 80);
                InkSimulation simulation(context, jacobiIterations, grid);
                const bool enableWob = window.handle || (profileSteps && solver != Projection::Jacobi);
                simulation.initialize(enableWob && !profileCleanup);
                if (profileCleanup) {
                    simulation.initializeWob(profileCleanup);
                }
                simulation.setProjection(solver);
                if (profile || profileSteps) {
                    if (solver == Projection::Jacobi) {
                        std::cout << "Profile solver: Jacobi (" << jacobiIterations << " iterations)\n";
                    } else if (profileCleanup) {
                        std::cout << "Profile solver: Walk-on-boundary (" << WobProjection::hybridPaths
                                  << " paths) + weighted Jacobi cleanup (" << profileCleanup << " sweeps)\n";
                    } else if (solver == Projection::GuidedWalkOnBoundary) {
                        std::cout << "Profile solver: Guided walk-on-boundary\n";
                    } else {
                        std::cout << "Profile solver: Walk-on-boundary (" << WOB_PATHS_64 << " paths)\n";
                    }
                }
                if (capture) {
                    simulation.captureProjection(capture, jacobiInput, jacobiWarmup, jacobiRepeats);
                } else if (profileSteps) {
                    runStepProfile(context, frameLimit, simulation, stepSamples);
                } else {
                    runWindow(context, window.handle, frameLimit, {&simulation}, jacobiIterations, profile, captureD2);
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
