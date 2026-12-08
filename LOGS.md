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

### 2026-12-08 · Method C CPU prototype

- `reference/walk_on_boundary.py` builds a weighted Jacobi pressure gradient on a coarse sealed MAC grid, uses it to guide the first hop of each boundary walk, and applies the density ratio to every contribution before cached or uncached accumulation.
- `reference/monte_carlo.py` exposes Method C as `--guided-walk-on-boundary` with the existing fixtures, sample budgets, and metrics. `README.md` documents the implementation and paired comparison command. `AI_USE.md` records the implementation and verification status.
- Static review checked the pressure stencil, angular density ratio, and both accumulation paths. Runtime checks and experiments are pending. Compare across seeds at equal paths and depth, then compare velocity error and RMS divergence at equal total CPU time including guide construction and sampling.

### 2026-12-08 · Methods A, B, and C CPU comparison at 64²

- Ran the existing unit test, the 64² sparse MAC self-check, and small CLI runs for both WOB modes. Focused checks verified the proposal probabilities, continuous angle mapping, density weights, exact zero-guide fallback, depth-1 and depth-4 accumulation with and without caching, coarse restriction on a 19² input, and divergence-free bypass before guide construction.
- In one Python 3.12.10 process on the Ryzen 7 5800H with NumPy 1.26.4 and SciPy 1.17.0, compared float64 sealed inputs against the sparse reference. Methods B and C used 16,384 paths, depth 4, 1,024 volume pairs per integral, 256 segments per wall, and seeds 0–9. Method A used the shader's weighted Jacobi stencil in NumPy. Timings include initialization, wall sealing, random draws, and the full guide work for C. Fixture construction, the sparse reference, and measurement of output errors are outside the timed interval.
- Mean relative velocity error on manufactured / near-wall was 8.164% / 4.473% for A at 640 iterations, 5.748% / 3.356% for B, and 6.046% / 3.844% for C. A at 2,560 iterations reached 0.0204% / 1.414% in 77.33 / 87.60 ms median. B and C took 4.64–5.50 s on these cases. A had lower RMS divergence at both iteration counts. All methods preserved the vortex and sealed wall-normal faces.
- B had lower run-to-run velocity-field variation than C on both nontrivial fixtures at 16,384 and 4,096 paths. At 16,384 paths C reduced mean RMS divergence on manufactured from 8.537 to 8.227 and increased it near the wall from 0.05955 to 0.07083. Vulkan performance for C remains unevaluated.

### 2026-12-08 · Method C Vulkan port and GPU timing

- `shaders/wob.comp` and `shaders/wob_layout.h` add a 16² sealed MAC gradient from 16 weighted Jacobi sweeps, the eight-bin first-hop proposal, and density correction before the wall-bin scatter. The guide uses on-device sealed velocity and is bypassed on divergence-free input.
- `src/wob_benchmark.cpp` and `src/wob_projection.hpp` share the timed guide and guided walk passes between the headless benchmark and demo. `src/main.cpp`, `src/simulation.cpp`, `src/simulation.hpp` and `src/window.cpp` expose `--solver wob-guided` and key 3. `reference/gpu_wob.py` adds paired Method C verification and per-pass timing. `README.md` and `AI_USE.md` record usage, results, and checks.
- Release build, SPIR-V validation, the existing Python unit test, and Vulkan synchronization validation passed. C matched paired Python on 64² within 0.00411% manufactured and 0.00051% near-wall across ten seeds. B and C preserved the sealed vortex bit for bit. A synthetic input with nonzero fine divergence and zero coarse guide produced B/C velocity outputs within 0.00000280% relative difference. Also checked A at 640 iterations on the same 64² fixtures, B/C at 32² with validation, and the active C window profile with validation.
- On RX 6600M at 64², an interleaved B/C run used 30 warmups and 300 timed projections per method, case, and seed. Median/p95 GPU ms for B and C were 0.91764/1.63507 and 0.98580/1.78139 manufactured, 0.91640/1.66972 and 0.99928/1.78854 near-wall, and 0.07362/0.09364 and 0.06938/0.09548 vortex. The coarse guide alone took about 0.0267 ms median on the two nontrivial inputs. The local timing script and raw outputs are in the ignored `build/` directory.
- In the 1080p scripted scene, C's projection medians were 1.01068–1.01682 ms across three runs. Whole-frame medians were 1.17212–1.18216 ms. Each run used 30 warmups and 300 measured frames. Headless timings are for projection only. Whole-frame timing covers the evolving simulation through the GPU swapchain copy.

### 2026-12-08 · Matched-accuracy Vulkan timing for A and B

- `src/simulation.cpp` and `src/simulation.hpp` add optional headless Jacobi timestamps with an untimed device-side input restore. `src/wob_benchmark.cpp` and `src/wob_projection.hpp` add headless path overrides and a start/end-only timing mode. `src/main.cpp` exposes the benchmark options. `reference/gpu_wob.py` supports the alternate WOB capture format.
- `reference/gpu_matched_accuracy.py` checks both 64² fixtures against the same sparse reference, finds A iteration counts, sweeps six B budgets with seeds 0–9, and interleaves GPU timing batches. `README.md` and `AI_USE.md` record the setup and results. Full local stdout is in the ignored `build/gpu-matched-accuracy-64.txt`.
- On the RX 6600M at the 16,384-path B worst-seed velocity-error targets, A needed 680 manufactured and 830 near-wall iterations. A/B median projection time was 1.03208/0.96212 ms manufactured and 1.26476/0.91500 ms near-wall. The measured worst B RMS divergence was 9.51078 and 0.063985 versus A's 1.65500 and 0.005462.
- With a single configuration per solver across both fixtures, B had lower median time at 7%, A at 5%, and the 10% medians were within batch variation. No tested B budget met 4% on manufactured; its lowest worst-seed error was 4.05026%. No tested B budget passed both A's RMS divergence and the velocity limit at the evaluated caps.
- Release build, unit and SPIR-V checks, and separate Vulkan synchronization validation passed. The legacy capture formats and demo defaults are retained.

### 2026-12-08 · Matched-accuracy Vulkan timing for A, B, and C

- `reference/gpu_matched_accuracy.py` adds `--include-guided`, runs the existing Method C GPU projection alongside A and B, and reports paired batch deltas and the fastest tested C budget at standard B's locked targets. `README.md` and `AI_USE.md` record the scope, commands, and results. Full output is in the ignored `build/gpu-matched-accuracy-abc-64.txt`.
- On the RX 6600M at 64² with seeds 0–9, C passed B's 16,384-path error caps using 32,768 paths for both fixtures. B/C median GPU time was 0.89360/0.99354 ms manufactured and 0.89100/1.02166 ms near-wall. Worst RMS divergence fell from 9.51079 to 5.83823 and from 0.063985 to 0.059934. Jacobi retained the lowest worst RMS divergence in both groups.
- At equal 16,384-path budgets, C's worst velocity error exceeded B's by 0.304 and 0.522 percentage points, and C's median GPU time was 1.95% and 3.57% higher. With one configuration per solver for both fixtures, C qualified at 4% where B did not. At 5% C was the faster WOB variant and close to A, with the median winner depending on fixture. B had the lowest medians at 7%, and A at 10%.
- Separate synchronization validation passed on both fixtures for all three solvers, including B/C at the minimum, standard, and maximum path budgets. The timed comparisons used 30 warmups and 150 measurements per interleaved batch with validation disabled.

### 2026-12-08 · Method C guide tuning

- `shaders/wob.comp` and `shaders/wob_layout.h` parameterize the guide size, sweep count, bins, and mixture strength. `src/main.cpp`, `src/wob_projection.hpp`, and `src/wob_benchmark.cpp` add headless overrides and specialize only the guide and guided walk passes with them. `reference/gpu_wob.py` forwards the overrides. The original demo settings remain the defaults.
- `reference/gpu_tune_wob.py` screens candidates, times A/B/C at B's observed error cap, and runs the seed holdout. `README.md` and `AI_USE.md` document the settings and results. The local output files are `build/gpu-tune-wob-screen.txt`, `build/gpu-tune-wob-combinations.txt`, `build/gpu-tune-wob-neighborhood.txt`, `build/gpu-tune-wob-isolated-final.txt`, and `build/gpu-tune-wob-isolated-holdout.txt`.
- Screened 30 guide settings at 16,384 paths. A two-seed timing probe exposed a 0.88116 ms manufactured face pass with the 32² guide. Setting the guide specialization only on its two passes brought that pass back to 0.71734 ms. The final interleaved timing used 30 warmups and 150 projections per batch on the RX 6600M.
- The fastest C at seeds 0–9 used 32², four sweeps, eight bins, 10% guide mass, and 16,384 paths. Relative to original C at 32,768 paths, median GPU time fell from 0.99804 to 0.93420 ms manufactured and from 1.02332 to 0.92562 ms near-wall. Worst RMS divergence increased from 5.83824 to 8.87783 and from 0.059934 to 0.064346. B kept the lowest medians and A kept the lowest RMS divergence.
- The fastest C passed 10/10 manufactured and 9/10 near-wall holdout seeds. The 8², eight-sweep, four-bin, 10% guide with 32,768 paths passed 10/10 on both and ran at 0.98638/0.98304 ms median in the timed run. Its worst RMS divergence was 6.12128/0.052883 on seeds 0–9. Holdout checks used the same fixtures and different Sobol seeds.
- Release build, SPIR-V and Python unit checks, and separate Vulkan synchronization validation passed for the final benchmark settings. Implicit and explicit original guide settings agreed within float32 tolerance.

### 2026-12-08 · WOB residual cleanup and antithetic paths

- `shaders/jacobi.comp` and `src/simulation.cpp`/`.hpp` reuse the full-grid Jacobi projection as a headless cleanup with a divergence-free bypass. `src/wob_benchmark.cpp` and `src/wob_projection.hpp` include one GPU velocity copy and the cleanup in timed WOB. `src/main.cpp` adds `--wob-cleanup-sweeps` for the 64² headless uniform WOB benchmark.
- `reference/gpu_wob.py` adds optional antithetic first-hop draws and cleanup capture parsing. `reference/gpu_tune_wob.py` forwards the variants, and `reference/gpu_wob_alternatives.py` runs the screening, interleaved timing, holdout, and parity checks. `README.md` and `AI_USE.md` record the results. Local outputs are in `build/gpu-wob-alternatives-screen.txt`, `build/gpu-wob-alternatives-screen-extended.txt`, `build/gpu-wob-alternatives-final.txt`, and `build/gpu-wob-alternatives-holdout.txt`.
- On RX 6600M, 8,192 paths plus 24 sweeps met both locked caps. Median GPU time was 0.89180/0.88948 ms manufactured/near-wall versus B's 0.89434/0.89038 ms. Worst RMS divergence was lower by 84.10%/86.63%. With 32 sweeps, the median was 0.90462/0.90184 ms and the divergence reduction against B was 86.79%/89.01%. Both variants passed all 20 fixture-seed cases in the holdout. Each timed batch used 30 warmups and 150 measurements.
- At 16,384 paths and 32 sweeps, cleanup beat A's RMS divergence on both fixtures in both seed sets. Its manufactured median was 0.96% above A, with overlapping batch ranges. Antithetic sampling at 32,768 paths had similar GPU time to the uniform 32,768-path run and higher worst RMS divergence on both measured fixtures.
- Release build, SPIR-V validation, and Python unit checks passed. Separate Vulkan synchronization validation verified sealed walls and bit-identical vortex output. Cleanup agreed with standalone Jacobi applied to captured WOB velocities.

### 2026-12-08 · Fine sweep of residual cleanup counts

- Reused `reference/gpu_wob_alternatives.py` to interleave 20, 24, 28, and 32 sweeps at 8,192 paths with A/B/C controls. All four settings passed both locked caps across seeds 0–19. The earlier 4,096-path screen missed the manufactured cap at the current 32-sweep limit.
- At 28 sweeps versus 24, worst RMS divergence fell from 1.51203 to 1.37191 manufactured and from 0.008553 to 0.007701 near-wall, with median time increasing by 0.00870/0.00952 ms in this run. The 28-sweep median was 6.57%/7.17% above B and 4.87%/22.36% below A. `README.md` records the commands. The raw results are in `build/gpu-wob-cleanup-fine-final.txt` and `build/gpu-wob-cleanup-fine-holdout.txt`.

### 2026-12-08 · Whole simulation-step timing for the retained hybrids

- `src/simulation.cpp` and `src/simulation.hpp` share the scripted step between rendered and headless profiles. `src/wob_benchmark.cpp` and `src/wob_projection.hpp` run the retained 8,192-path weighted-Jacobi hybrids and time the device-side velocity copies and cleanup. `src/gpu_pass.hpp`, `src/main.cpp`, and `src/window.cpp` expose the projection and complete simulation-step timestamps and the headless host batch duration.
- `reference/gpu_step_profile.py` runs three interleaved batches per configuration, preserving raw per-step CSVs and the pooled summary in `build/step-profile/`. `README.md` and `AI_USE.md` record commands, scope, and measurements.
- At 64² on RX 6600M with 30 warmups and 900 total measured steps per configuration, GPU step median/p95 in ms was 0.99118/1.91719 for Jacobi 640, 1.28398/2.23304 for Jacobi 830, 0.93260/0.98868 for B, 1.00136/1.78369 for the 28-sweep hybrid, and 1.00890/1.86104 for the 32-sweep hybrid. The host medians of batch mean ms/step were 1.16008, 1.47327, 1.04704, 1.10379, and 1.13087 in the same order.
- Both hybrid runs separately passed Vulkan synchronization validation. The timed step updates force, velocity, and dye and includes the full projection. The benchmark has no rendering or present work and runs no separate viscosity solve. Each solver evolves its own state from the same scripted initial conditions.

### 2026-12-08 · Projection quality under a 1 ms GPU median budget

- `reference/gpu_projection_budget.py` reuses the sealed 64² fixture and Vulkan harness to sweep A, B, and weighted-Jacobi cleanup. It locks the unrounded median independently on both fixtures and reports the measured quality frontier without a velocity-error gate. `README.md` and `AI_USE.md` record the commands and scope. Initial and confirmation CSVs are in `build/projection-budget/` and `build/projection-budget-confirm/`.
- Both interleaved runs on RX 6600M selected A at 640 iterations, B at 16,384 paths, and the hybrid at 16,384 paths plus 32 sweeps within their respective method families. In confirmation the hybrid had GPU medians of 0.97892/0.98136 ms, worst relative velocity error of 3.39515%/2.22084% and worst RMS divergence of 0.87456/0.005032 on manufactured/near-wall.
- The hybrid's near-wall batch medians ranged from 0.97014 to 1.04014 ms in confirmation, with two of ten above 1.000 ms. The retained 8,192-path hybrid with 28 sweeps had every measured batch median below the ceiling across both runs. Python syntax and the existing unit test passed.

### 2026-12-08 · Intermediate WOB path counts under the 1 ms budget

- `src/main.cpp` accepts intermediate headless WOB path counts. `reference/gpu_wob.py` uploads exact prefixes of the scrambled Sobol sequence and `reference/gpu_projection_budget.py` exposes them to the fixed-budget sweep and prefix/runtime checks. The existing Vulkan specialization, scratch layout, normalization, and partial dispatch guard use the actual count. `README.md` and `AI_USE.md` record the scope and commands.
- Swept intermediate B budgets from 18,432 to 31,744 paths with A640, B16,384, and the 16,384-path plus 32-sweep hybrid as controls. B20,480 passed both budget caps in all three runs that included it. Its final medians were 0.98884/0.98580 ms and its worst velocity error was 6.01703%/3.54536% with worst RMS divergence 8.54969/0.059988. B22,528 passed the lower sweep and missed manufactured in the final repeat at 1.00268 ms. The hybrid had lower errors and exceeded the budget on both fixtures in the final repeat.
- Separate Vulkan synchronization validation checked finite, sealed output at power-of-two and intermediate budgets including the 18,433-path dispatch tail. Exact Sobol prefixes, Release build, Python syntax, and the existing unit test passed. Raw summaries and batch data are under `build/projection-budget-wob-paths/`, `build/projection-budget-wob-confirm/`, `build/projection-budget-wob-lower/`, and `build/projection-budget-wob-final/`.

### 2026-12-08 · Visual demo of fixed Vulkan projections

- `reference/gpu_projection_demo.py` captures A640, B20,480, and paired before/after cleanup outputs at 16,384+32 and 8,192+28. It checks that all methods receive identical sealed inputs and that each paired before/after case uses identical WOB draws. `reference/gpu_projection_demo.html` is the offline viewer template with fixture and comparison selectors, shared signed scales, and a two-cell wall overlay.
- Captured both 64² fixtures on RX 6600M using Vulkan synchronization validation. At seed 0, the 16,384-path pair with 32 weighted Jacobi cleanup sweeps reduced global RMS divergence from 8.47281 to 0.70195 on manufactured and from 0.05100 to 0.00404 on near-wall. Wall-band RMS fell from 24.34672 to 1.50918 and from 0.13009 to 0.00827, respectively.
- Verified both PNG previews and checked viewer controls, same-cell inspection, and mobile layout in headless Edge. `README.md` records the regeneration command. The viewer, PNGs, and captured velocity archive are in `build/projection-demo/`.

### 2026-12-08 · Browser presentation for the cleanup demo

- `reference/gpu_projection_demo.html` opens in a before-only presentation view and reveals the paired 16,384-path plus 32-sweep GPU snapshot on click. The original WOB image, signed color range, and wall outline stay fixed during the reveal. Fixture selection, replay, and the detailed comparison share the existing GPU capture data.
- Reused the RX 6600M snapshots and checked all embedded maps and RMS values against the archived velocities. The wall-band RMS dropped 93.8% on manufactured and 93.6% on near-wall at seed 0. No new solver runs were needed for the presentation.
- Opened the standalone file in Edge and verified both reveals, replay, keyboard actions, detailed controls, no external requests or console errors, and layouts at 1280×720 and 390 px. `README.md` documents the presentation sequence. The viewer and presentation previews are in `build/projection-demo/`.

### 2026-12-08 · Playable three-pane Vulkan comparison

- `src/main.cpp` adds `--compare` with independent A640, B16,384, and WOB 8,192 plus 28-sweep weighted-Jacobi states. `src/window.cpp` shares the normalized mouse sample and reset across all three, composites the GPU output into one window, and exposes the near-wall preset and diagnostic view.
- `src/compare_display.cpp` and `.hpp` define the pane rectangles and upload the static solver labels and controls. `CMakeLists.txt` builds the new source. `src/simulation.cpp`, `.hpp`, and `shaders/jacobi.comp` add the optional shared-scale rendering of divergence measured from current projected MAC faces.
- Built Release and validated SPIR-V. RX 6600M synchronization validation passed 100 comparison frames, 40 standard frames, and an interactive session of 145 frames. Actual left and right mouse strokes delivered teal/orange ink to all panes, `R` reset them, and `D` and `P` switched the view and ran the near-wall stroke. Resizing and dragging from the middle pane also passed. The existing Python WOB unit test passed.
- `README.md` documents the controls and scope. Window captures and the interactive validation log are under `build/live-compare/`. The offline viewer remains available.

### 2026-12-08 · Live 128² and 256² grids and projection comparison

- `src/main.cpp` selects actual 64², 128² or 256² state with `--compare --grid`. `src/simulation.cpp` and `.hpp` carry the grid into buffer sizing, dispatch and the nested Jacobi cleanup. `src/compare_display.cpp`, `.hpp` and `src/window.cpp` display the selected grid and report bounded preset frame intervals.
- `src/wob_benchmark.cpp`, `src/wob_projection.hpp`, `shaders/wob.comp` and `shaders/wob_layout.h` split the largest face dispatch across two axes and specialize the volume pair count. A seed-0 pilot at 256² with 1,024 pairs took roughly 46–53 ms per WOB or Hybrid projection under validation. The 256-pair setting retained both path counts while reducing the projection cost. The 64² and 128² settings use 1,024 pairs.
- `reference/gpu_live_grids.py` reuses the existing `gpu_wob.py` and `gpu_matched_accuracy.py` helpers and times the live WOB projection wrapper headlessly, including velocity copies and cleanup. For seeds 0–9, Hybrid lowered worst RMS divergence versus B on both fields at both new grids. It ran at 7.05742/7.06956 ms median on manufactured/near-wall at 128² and 12.39965/11.55261 ms at 256². The full medians, tails, mean and worst velocity errors and raw samples are in `build/live-grid-benchmark/`. The old 64² window was active during timing.
- RX 6600M validation covered all three window sizes. Mouse input, reset, preset, shared divergence display, and resize were exercised at both new sizes. The two new headless grids preserved a sealed vortex bit for bit in WOB and Hybrid. Near-wall Hybrid agreed with 28 standalone Jacobi sweeps on the same WOB output within 2.98e-08 in velocity. An independent NumPy weighted-Jacobi solve reproduced A's measured errors at 128² and 256². `README.md` records launch and timing commands, with real window screenshots and validation logs under `build/live-grid-interactive/`. Built the updated executable under `build/grid-release/` while the original Release binary was locked by the running demo.

### 2026-12-08 · Match larger-grid Jacobi to WOB velocity error

- `src/main.cpp` allows up to 32,768 iterations on large headless Jacobi captures. `src/simulation.cpp` bounds long timed command-buffer batches while preserving full projection timestamps. `reference/gpu_live_grids.py` adds per-fixture B and Hybrid caps and uses the bisection in `reference/gpu_matched_accuracy.py` to select and confirm adjacent Jacobi counts.
- The B thresholds required 2,658/4,309 Jacobi iterations at 128² and 10,199/3,383 at 256² for Manufactured/Near-wall. A kept the lowest RMS divergence and the fastest median on 128² Manufactured. B and Hybrid used less median GPU time on the other three cases. Hybrid passed all four B caps and reduced worst RMS divergence by 52–83% relative to B.
- All four configurations ran in rotated batches for Sobol seeds 0–9, three warmups and six timed projections per batch on the RX 6600M. The previously running demo shared the GPU. The selected and preceding counts also passed separate Vulkan synchronization validation, including split submissions at 256². Release build, Python syntax and unit checks, and a short 256² live smoke passed. `README.md` lists results and commands. Detailed CSVs, exact cap checks and validation output are in `build/live-grid-matched/`.

### 2026-12-08 · Use matched Jacobi presets in the live comparison

- `src/main.cpp` accepts an optional starting `--compare-preset manufactured|near-wall` at 128² or 256². `src/window.cpp` handles 1/2/3 selection, resets the three simulations together and times frame intervals separately for each selected count. `src/simulation.hpp` updates the live iteration count for pane A only. `src/compare_display.cpp` and `.hpp` update the on-screen count and calibration field after the previous frame fence.
- Verified 640 → 2,658 → 4,309 → 640 at 128² and 640 → 10,199 → 3,383 → 640 at 256² using real keys and mouse strokes. The tests checked synchronized resets, color injection in all panes, preset persistence across R/P/D and resize, and Vulkan synchronization on the RX 6600M. Standard and comparison Release paths were also checked.
- The live scripted wall stroke used median 21.44/24.29 ms at 128² and 74.23/41.38 ms at 256² for the Manufactured/Near-wall Jacobi settings, measured over 55 intervals each. `README.md` documents launch and playback. Screenshots, timing samples summarized by the app, and validation logs are in `build/live-matched-presets/`.
