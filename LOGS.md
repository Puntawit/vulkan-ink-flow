## Current Work Log

### 2026-12-08 · Vulkan project setup

- `CMakeLists.txt`, `CMakePresets.json`, and `.gitignore` set up the Release workflow, GLFW dependency, GLSL compilation, and local build exclusions.
- `src/main.cpp` provides the windowed and headless entry points. `src/vulkan_context.cpp` and `src/vulkan_context.hpp` initialize Vulkan 1.3, select a GPU and queue, and handle optional validation.
- `src/window.cpp` presents cleared swapchain images. `src/compute_smoke.cpp` and `shaders/smoke.comp` dispatch a real compute workload and check its CPU readback.
- `README.md` records setup and runtime checks. `AI_USE.md` records Codex assistance and verification. `ETHICS.md` records dependency attribution. `AGENTS.md` records project workflow and progress.
- Verified the Release build, SPIR-V, headless GPU readback, and 120 windowed frames on the AMD Radeon RX 6600M. Both runtime modes passed with synchronization validation enabled. The Vulkan loader warned that the installed OBS overlay targets Vulkan 1.2.
- Remaining simulation work includes the MAC grid, wall boundary rules, Python reference, advection and Jacobi, Monte Carlo, and benchmarking.

### 2026-12-08 · MAC grid, Python reference, and Jacobi demo

- `shaders/jacobi.comp` implements staggered MAC indexing, sealed wall-normal faces, velocity and dye advection, weighted Jacobi projection, mouse splats, and pixel output. `src/simulation.hpp` and `src/simulation.cpp` allocate GPU buffers, record passes, and capture before/after projection velocities.
- `src/main.cpp` exposes the Jacobi demo, iteration count, and headless capture. `src/window.cpp` handles mouse input, reset, and swapchain presentation. `CMakeLists.txt` builds the shader. `src/vulkan_context.hpp`, `src/vulkan_context.cpp`, and `src/compute_smoke.cpp` share shader-loading and Vulkan memory-selection code.
- `reference/mac.py` implements the float64 sparse Neumann solve with a fixed pressure gauge, analytic and near-wall checks, and GPU comparison. `reference/requirements.txt` lists the Python dependencies. `.gitignore` excludes local environments and Python caches.
- `README.md` explains the common grid and wall rules, controls, and verification commands. `AI_USE.md` records this work and its checks. `ETHICS.md` attributes NumPy and SciPy.
- Verified Release build, SPIR-V, Python self-checks through 128², GPU capture at 80 and 81 iterations, and 300 presented frames on the RX 6600M with synchronization validation. At 64² and 80 iterations, the manufactured GPU fixture had 0.1291% relative velocity error, 99.8966% RMS divergence reduction, and zero wall-normal velocity.
- Remaining work includes Monte Carlo, additional GPU projection fixtures, configurable grid size, non-finite checks during multi-step simulation, and formal GPU timing at the proposal settings.

### 2026-12-08 · CPU Monte Carlo projection at 32²

- `reference/mac.py` shares wall sealing and deterministic manufactured, vortex, and near-wall fixtures with both CPU estimators.
- `reference/monte_carlo.py` adds a reflected discrete Neumann estimator and a CLI for comparing sampled velocity, whole-grid divergence, wall-strip divergence, and wall-normal speed against the sparse reference.
- `reference/walk_on_boundary.py` implements the paper's closed-box volume and forward-boundary sampling with the corrected boundary terms. It uses scrambled Sobol samples and exposes the volume-pair count, path count, and path depth through the comparison CLI.
- `README.md` explains both CPU routes and their measured limits. `AI_USE.md` and `ETHICS.md` record the work and attribute the paper and errata. `AGENTS.md` points to this file, which preserves the previous work-log entries.
- Verified the reflected kernel against the sparse reference with exact source weights and checked 16,384 boundary ray intersections. Across seeds 0–4, the discrete 16,384-pair run gave 0.740% velocity error on the manufactured field and 0.029% near the wall. Walk-on-boundary at 4,096 volume pairs and paths gave 11.39% velocity error near the wall, 90.26% whole-grid divergence reduction, and wall-strip RMS 1.87841 → 0.21743. The unmodified vortex stayed exact in the discrete estimator and picked up divergence in the continuum estimator.
- Remaining work is to isolate walk-on-boundary variance and continuum-to-MAC error, then evaluate 64² and time the GPU implementation. The Vulkan demo remains on Jacobi.

### 2026-12-08 · Walk-on-boundary error diagnosis

- `reference/walk_on_boundary.py` clips paired volume rays to the square, evaluates the direct straight-wall integral analytically, and lets interior and wall-origin volumes use independent sample budgets.
- `reference/continuum.py` projects the bilinear reconstruction with deterministic cosine modes and compares face-center and face-average results against the sparse MAC reference.
- `reference/monte_carlo.py` adds independent wall-origin volume counts, worst-seed reporting, and a strict relative-error gate. `README.md` records the CPU ablation and command. `AI_USE.md` records assistance and verification.
- Near-wall ablations identified the boundary walks as the larger adjustable sampling effect. The deterministic face-center continuum result differed from the MAC reference by about 7.91%. The tuned 2,048-path run with depth 2 and 1,024 volume pairs per integral passed the strict 10% gate for all ten seeds (mean 8.17%, worst 8.49%, RMS divergence reduction 92.17%).
- The cheaper 1,024-path variant also passed across ten seeds (mean 8.38%, worst 8.62%). The 2,048-path settings gave 14.96% mean error on the manufactured case and introduced RMS divergence of 1.94 into the initially divergence-free vortex. Generalizing the CPU tuning to other fields and grids, followed by a GPU port and profiling, remains pending.

### 2026-12-08 · Shared walk-on-boundary settings at 32²

- `reference/walk_on_boundary.py` adds an optional interpolated cache for wall-origin volume samples and path hits. After sealing the walls, it preserves any MAC field whose divergence is at floating-point roundoff.
- `reference/monte_carlo.py` exposes the cache through `--wall-segments`. `reference/test_walk_on_boundary.py` covers the divergence-free identity on a separate stream-function field with raw wall-normal velocities. The test failed before the fix and passed afterward. `README.md` and `AI_USE.md` record the shared configuration and checks.
- Boundary sweeps found 12.70% mean manufactured error at depth 2 even with 65,536 paths. At depth 4 and the same path count it fell to 3.74% over the two probe seeds. A 256-segment per wall cache differed from unbinned evaluation by under 0.08% of the reference velocity norm in paired manufactured and near-wall checks.
- Verified seeds 0–9 with one configuration for all cases: 1,024 pairs for both volume evaluations, 8,192 paths at depth 4, and 256 segments per wall. Manufactured error was 7.01% mean / 7.82% worst, near-wall error was 8.40% / 8.65%, and the vortex stayed at zero RMS divergence and zero velocity error. The 16,384-path run also passed every seed.
- The shared CPU configuration is verified at 32². Higher grid sizes, the GPU implementation, and profiling remain pending.

### 2026-12-08 · Vulkan walk-on-boundary at 32²

- `shaders/wob.comp` runs the divergence check, sample preparation, wall integration, path tracing and hit accumulation, bin reduction, and face correction. `shaders/wob_layout.h` defines the shared buffer layout and tested configuration.
- `src/wob_benchmark.cpp` dispatches the compute stages, transfers fixtures and captures, and reads per-pass Vulkan timestamps. `src/main.cpp` adds the headless command. `src/vulkan_context.hpp` and `src/vulkan_context.cpp` expose the selected queue's timestamp width. `CMakeLists.txt` builds the shader and runner.
- `reference/gpu_wob.py` supplies paired Sobol draws, checks GPU velocity against the CPU and sparse reference, and prints per-stage median and p95. `README.md` records usage and the measured results. `AI_USE.md` records implementation and verification.
- On the RX 6600M all three cases passed the 10% limit for seeds 0–9. Worst GPU vs CPU errors were 0.00060% on the manufactured field and 0.00053% near the wall. Worst GPU vs sparse errors were 7.81598% and 8.65090%. The vortex matched its float32 input bit for bit and added no divergence. SPIR-V and Vulkan synchronization validation passed.
- With 30 warmups and 300 timed runs per case and seed, total GPU median/p95 was 0.29728/0.30168 ms for manufactured, 0.03340/0.03460 ms for vortex, and 0.29656/0.30072 ms near the wall. These are headless projection timings. Integration into the interactive simulation, higher grid sizes, and full-frame timing remain pending.

### 2026-12-08 · Switchable 64² demo solvers and GPU timing

- `shaders/wob.comp` specializes the grid size and path count; `shaders/wob_layout.h` keeps 8,192 paths at 32² and uses 16,384 at 64². `src/wob_benchmark.cpp` and `src/wob_projection.hpp` share the projector between headless tests and the demo. `src/wob_draws.hpp` provides the seed-0 Sobol direction table, checked against every float32 draw in the Python stream.
- `src/simulation.cpp` and `src/simulation.hpp` dispatch either projector on the shared velocity field and add projection timestamps. `src/main.cpp` and `src/window.cpp` add solver selection, live keys 1 and 2, and a scripted 1080p profile with whole-frame timestamps. Jacobi defaults to 640 iterations in the demo.
- `reference/gpu_wob.py` checks both solvers on the same sealed 64² fixtures and compares WOB to paired CPU and sparse results across ten seeds. `README.md` and `AI_USE.md` record commands and checks.
- Worst relative error against sparse was 6.63% manufactured and 3.63% near-wall for WOB, and 8.16% and 4.47% for Jacobi. Both passed the vortex fixture. WOB had at least 85.15% and 95.02% RMS divergence reduction on the two nontrivial fixtures. WOB preserved the float32 vortex bit for bit.
- On RX 6600M at 1080p, Jacobi projection and whole-frame median/p95 were 0.97352/1.24916 ms and 1.07754/1.35278 ms. WOB results were 1.04162/1.04904 ms and 1.14698/1.15944 ms. Each run used 30 warmups and 300 measured frames. Verified SPIR-V, live switching with synchronization validation, the final WOB timing path with validation, and the 32² headless regression. Larger grids and formal profiling beyond this shared scene remain pending.

### 2026-12-08 · D2 RenderDoc captures and pass timings

- `src/gpu_pass.hpp` adds shared Vulkan region labels and frame timestamps. `src/vulkan_context.cpp` and `src/vulkan_context.hpp` load the debug-label functions. `src/simulation.cpp`, `src/simulation.hpp`, `src/wob_benchmark.cpp`, `src/wob_projection.hpp`, and `src/window.cpp` mark common, Jacobi, and WOB passes and collect per-pass timing stats.
- `CMakeLists.txt` enables the optional RenderDoc app API. `src/renderdoc_capture.hpp`, `src/main.cpp`, and `src/window.cpp` add frame-31 capture after a shared 30-frame Jacobi warmup. `README.md` documents the commands and `AI_USE.md` records verification.
- `build/d2/Jacobi-64_capture.rdc` and `build/d2/WalkOnBoundary-64_capture.rdc` replayed locally in RenderDoc 1.47. Their initial simulation buffers and first two push-constant payloads matched bit for bit. Both contain the named pass scopes. The profiling paths passed Vulkan synchronization validation independently.
- `build/d2/D2-GPU-timings.md` records all per-pass medians and p95 over 300 clean Release frames per solver at 1080p. Projection and whole-frame medians were 0.97454/1.08024 ms for Jacobi and 1.04276/1.14934 ms for WOB. The captures and timing summary are ready for D2.
- The `d2/` directory contains byte-identical copies of both verified captures and the timing summary for sharing with the team.
