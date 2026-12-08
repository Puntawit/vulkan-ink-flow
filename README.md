# Vulkan Ink Flow

A Computer Graphics term project for comparing Jacobi and Monte Carlo velocity projection in a 2D ink simulation. The Vulkan compute demo runs advection, one of three projection solvers, and dye rendering.

## Build and run on Windows

Install a C++17 compiler, CMake 3.25+, Ninja, Git, and the Vulkan SDK 1.3+ with `glslc`. The GPU and driver must support Vulkan 1.3. Open PowerShell in the repository root with the SDK and compiler available. The first configure downloads GLFW 3.4.

```powershell
cmake --workflow --preset release
.\build\release\ink_flow.exe
```

Drag inside the box with the left mouse button for teal ink or the right button for orange ink. Dragging also adds force in the direction of motion. Press **1** for Jacobi, **2** for walk-on-boundary, or **3** for guided walk-on-boundary. The current velocity and dye are preserved when switching, and the window title shows the active solver. Press **R** to reset the initial vortex and **Esc** to quit. The demo uses a `64×64` grid and one `1/60 s` step per frame. Jacobi starts with 640 iterations in the demo. Use `--iterations K` to change the count, `--solver wob` for Method B, or `--solver wob-guided` for Method C.

If PowerShell was opened before the Windows Vulkan SDK environment was loaded, reopen it or load the installed SDK location into the current session.

```powershell
$env:VULKAN_SDK = [Environment]::GetEnvironmentVariable('VULKAN_SDK', 'Machine')
```

If several MinGW installations are on PATH, put the `bin` directory of the intended toolchain first before the initial configure. Use a fresh build directory when switching compilers.

## Verify GPU compute and presentation

```powershell
$env:VK_VALIDATION_VALIDATE_SYNC = '1'
.\build\release\ink_flow.exe --headless --validation
.\build\release\ink_flow.exe --frames 120 --validation
```

The headless check should print the GPU name and `Compute smoke passed: GPU wrote 42`. The windowed check should also print `Presented 120 frames`. Both should print `Vulkan validation: no errors`. The `--validation` flag requires the SDK validation layer. See [LunarG's synchronization validation guide](https://vulkan.lunarg.com/doc/view/latest/windows/synchronization_usage.html) for the environment setting.

The initial development machine is Windows 11 25H2 with an AMD Radeon RX 6600M (8 GiB VRAM), AMD driver 24.5.1, and device API Vulkan 1.3.277. The build used Vulkan SDK 1.4.363.0 and GCC 13.3.0 (WinLibs). Device selection prefers a compatible discrete GPU at runtime. Record the GPU and driver again when switching machines for benchmarks.

## MAC grid and walls

The closed box is `[0, 1]²` with `N×N` cells and spacing `h = 1/N`. Arrays are row-major, indexed `[j, i]`, with x increasing right and y increasing down.

| Field | Shape | Sample position (x, y) |
| --- | --- | --- |
| Horizontal velocity `u` | `N × (N+1)` | `(i h, (j+½) h)` |
| Vertical velocity `v` | `(N+1) × N` | `((i+½) h, j h)` |
| Pressure impulse, divergence, dye | `N × N` | `((i+½) h, (j+½) h)` |

- Wall-normal velocity is zero at the two outer columns of `u` and the two outer rows of `v`. Tangential flow can slide along the wall. The GPU clamps backtraced positions to the box and uses edge samples for interpolation outside the stored lattice.
- With wall velocities set to zero, compute divergence from the differences across each cell's faces. Solve `L p = div(u*)` and subtract the pressure gradient from the interior faces. Homogeneous Neumann pressure boundaries omit neighbors outside the box from the stencil, so a corner has two neighbors and an edge cell has three.
- The Python reference fixes `p[0, 0] = 0` and checks the residual of the full sparse system. Vulkan starts the pressure field at zero each step and uses weighted Jacobi (`ω = 2/3`) with alternating pressure buffers. Only pressure differences affect the projection.

## Compare with the Python reference

Use a Python environment with NumPy and SciPy. The self-check covers a manufactured solution, a divergence-free vortex, and forcing near a wall.

```powershell
python -m pip install -r reference/requirements.txt
python reference/mac.py --grid 64
.\build\release\ink_flow.exe --jacobi-check build/jacobi.bin --iterations 80 --validation
python reference/mac.py --compare build/jacobi.bin
```

`--jacobi-check` runs the same GPU projection passes on a deterministic field for one step. The binary capture stores `u_before, v_before, u_after, v_after` as consecutive row-major little-endian float32 arrays. The comparison uses the captured input for the float64 sparse solve and reports velocity error, RMS divergence and peak wall-normal speed. The demo uses FIFO presentation and a fixed 64² grid.

## CPU Monte Carlo at 32×32

```powershell
python reference/monte_carlo.py --samples 512 4096 16384
python reference/monte_carlo.py --walk-on-boundary
python reference/monte_carlo.py --walk-on-boundary --paths 8192 --depth 4 --wall-segments 256 --seeds 0 1 2 3 4 5 6 7 8 9 --max-relative-error 0.10
python -m unittest discover -s reference -p 'test_*.py'
python reference/continuum.py
```

Both estimators use the manufactured field, divergence-free vortex, and near-wall force from the sparse reference. The default sweep uses seeds 0–4 and reports mean and sample SD, divergence in the two cells closest to any wall, and maximum wall-normal speed.

The default estimator samples positive and negative Poisson sources with equal weight in each pair. It sums their pressure-gradient contributions using a Green function on a doubled grid with reflected sources. The reflection gives the same discrete Neumann operator as the sparse reference. Using all sources with their exact weights agrees with the reference to float64 tolerance. The dense face-by-source cache is sized for the CPU check, with storage growing as the fourth power of grid resolution.

`--walk-on-boundary` implements the paper's closed-box continuum estimator with bilinear MAC velocity reconstruction, shared antithetic volume samples, and shared forward walks. Radial samples go up to the square's exit point on each ray. The direct wall term is integrated analytically over the four straight edges. The recursive boundary contributions use the corrected signs and the direct term uses the corrected normalization. Wall-normal faces are sealed directly. [Paper §2.3 and App. A](https://arxiv.org/html/2404.16274#S2.SS3), [published supplement](https://rsugimoto.net/VelMCFluidsProject/VelMCFluids_supp.pdf), [author errata](https://rsugimoto.net/VelMCFluidsProject/#errata), [author sign fix](https://github.com/rsugimoto/VelMCFluids/commit/80f2714a963a235a748ccdf1db941e694b02370d).

### Near-wall error diagnosis

The original disk sampler gave 20.44% mean velocity error at depth 8 with 1,024 paths and 1,024 volume pairs. Raising the volume budget alone to 4,096 at both interior faces and wall origins gave 20.37%. Raising only the path count to 4,096 gave 11.80%. With the updated sampler and 1,024 paths at depth 2, multiplying either volume budget individually by four changed the mean from 8.37% to 8.38% at interior faces or 8.35% at wall origins. These budget changes point to the boundary walks as the larger sampling effect for this case.

The deterministic cosine solve uses the same bilinear reconstruction and converges to about 7.91% relative error against the sparse MAC solve when evaluated at the face centers. Averaging the continuous field over the faces reduced RMS divergence from 0.0962 to 0.00487 at 1,024 modes per axis and raised velocity error to 16.66% against the same MAC target. This measures the combined effect of reconstruction, continuum projection, and how the projected field is mapped back onto the grid.

The earlier setting of 2,048 paths and depth 2 gave 8.17% mean error near the wall and 14.96% on the manufactured field. It also introduced RMS divergence of 1.94 into the initially divergence-free vortex.

### Shared CPU settings for all three cases

On the manufactured case, increasing the depth-2 path count from 2,048 to 65,536 reduced mean error from 14.55% to 12.70% in a two-seed probe. At 65,536 paths, increasing the depth to 4 brought it to 3.74%. This points to finite-depth bias as well as sampling variance in the shallow run.

`--wall-segments 256` caches the normal volume contribution at the nodes of each wall and accumulates each weighted path hit between its two neighboring nodes. Face queries then sum against the resulting node weights. In a paired check with the same 4,096 paths, the binned result differed from the unbinned result by 0.077% of reference velocity magnitude on the manufactured case and 0.039% near the wall. For already divergence-free MAC fields, the solver seals the walls and returns the velocities when cell divergence is at floating-point roundoff. This avoids perturbing such inputs with stochastic corrections.

The command above uses 1,024 volume pairs each for interior and wall-origin evaluations, 8,192 paths, and four hops per path. All ten seeds passed the strict 10% limit with the same settings across fixtures.

| CPU case at 32×32 | Mean relative velocity error | Worst seed | RMS divergence |
| --- | ---: | ---: | --- |
| Manufactured | 7.01% | 7.82% | Reduced by 91.33% |
| Divergence-free vortex | 0% | 0% | 0 before and after |
| Near-wall | 8.40% | 8.65% | Reduced by 91.93% |

With 16,384 paths the worst CPU errors for the manufactured and near-wall cases were 5.76% and 8.53% over the same seeds.

### Method C with a coarse Jacobi guide

```powershell
python reference/monte_carlo.py --guided-walk-on-boundary --volume-pairs 1024 --wall-volume-pairs 1024 --paths 8192 --depth 4 --wall-segments 256 --seeds 0 1 2 3 4 5 6 7 8 9
```

After sealing the walls, the Python Method C implementation averages the input divergence onto a MAC grid of at most `16×16` and runs 16 weighted Jacobi iterations with the same Neumann wall stencil described above. For a path's first hop, it traces one representative ray in each of eight equal angle bins and scores each bin by the magnitude of the pilot pressure gradient half a coarse cell inside the destination. Half of the proposal mass stays uniform across the bins. The other half follows the scores, with uniform sampling when all eight scores are zero.

The first-hop Sobol coordinate selects a bin by its cumulative probability and samples a continuous angle inside it. The wall origin and later hops keep their usual uniform mappings. Every contribution from the path receives the same ratio of uniform to actual angular density, including the origin contribution and hits accumulated into the wall cache. This preserves the finite-depth expectation of the original boundary estimator. The direct wall and interior volume terms use their existing quadrature, and the divergence-free early return also applies to Method C.

For a paired experiment, repeat the command with `--walk-on-boundary` using the same fixtures, seeds, budgets, and depth. In a separate float64 CPU comparison at 64² with 16,384 paths and seeds 0–9, the uniform proposal had lower velocity error and lower run-to-run velocity variation on both nontrivial fixtures. The guide reduced mean RMS divergence on the manufactured field and increased it on the near-wall field. Both presets preserved the divergence-free vortex. NumPy Jacobi at 2,560 iterations gave the lowest velocity error and RMS divergence on both nontrivial fixtures, with median solves under 90 ms versus 4.6–5.6 s for the measured CPU WOB implementations. See [the work log](LOGS.md) for the comparison settings and results.

## Vulkan walk-on-boundary at 32×32

```powershell
cmake --workflow --preset release
python reference/gpu_wob.py --warmup 30 --repeats 300
$env:VK_VALIDATION_VALIDATE_SYNC = '1'
python reference/gpu_wob.py --seeds 0 --warmup 1 --repeats 2 --validation
```

The headless runner supplies each MAC input and its raw scrambled Sobol draws to the Vulkan executable. Vulkan converts the draws to directions, checks for an already divergence-free field, integrates the wall and face terms, traces rays, and accumulates the weighted boundary hits using integer-linked bins. The CPU baseline uses the same seed and sampling counts in float64. The runner enforces the 10% per-seed velocity-error limit against both that baseline and the sparse MAC reference and checks the sealed vortex is preserved bit for bit after float32 input conversion.

Vulkan timestamps bracket the six compute stages. Reported headless milliseconds include those dispatches and their barriers, and exclude CPU draw generation, input upload, output readback, and rendering. The 32² timing run uses a Release build with validation disabled, 30 warmup projections and 300 measured projections per case and seed. [Vulkan timestamp documentation](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWriteTimestamp2.html).

On the Radeon RX 6600M, all three cases passed for seeds 0–9 with 1,024 volume pairs per integral, 8,192 paths, four hops, and 256 segments per wall.

| Case | Worst GPU vs CPU | Worst GPU vs sparse | GPU median / p95 |
| --- | ---: | ---: | ---: |
| Manufactured | 0.00060% | 7.81598% | 0.29728 / 0.30168 ms |
| Divergence-free vortex | <0.00001% | <0.00001% | 0.03340 / 0.03460 ms |
| Near-wall | 0.00053% | 8.65090% | 0.29656 / 0.30072 ms |

The wall volume and MAC face projection stages took about 0.080 ms and 0.146 ms median on the two nontrivial fields. Wall-normal velocities were zero in every capture. The sealed float32 vortex retained its input RMS divergence of about `2.08e-6` and matched its input velocities bit for bit. A separate Vulkan synchronization-validation run covered all three cases.

## Compare demo solvers at 64×64

```powershell
python reference/gpu_wob.py --grid 64 --jacobi-iterations 640 --warmup 1 --repeats 2
.\build\release\ink_flow.exe --profile --solver jacobi --iterations 640
.\build\release\ink_flow.exe --profile --solver wob
```

The accuracy check reuses the same three fixtures and ten walk-on-boundary seeds from the CPU comparison. Jacobi runs once per deterministic field on the same sealed MAC input. At 64², walk-on-boundary uses 16,384 paths, four hops, 1,024 volume pairs per integral, and 256 segments per wall. The demo uses the same compute passes as the headless check. It uploads the seed-0 Sobol stream once at startup and keeps simulation state on the GPU. The profile includes the two on-device velocity copies that connect the walk-on-boundary passes to the shared simulation.

| Fixture | Jacobi vs sparse | Walk-on-boundary vs sparse, worst seed | Walk-on-boundary vs paired CPU, worst seed |
| --- | ---: | ---: | ---: |
| Manufactured | 8.16439% | 6.62939% | 0.00063% |
| Divergence-free vortex | <0.00001% | <0.00001% | <0.00001% |
| Near-wall | 4.47304% | 3.63207% | 0.00050% |

Walk-on-boundary reduced RMS divergence by at least 85.15% on the manufactured fixture and 95.02% near the wall across all ten seeds. It preserved the sealed float32 vortex bit for bit. All wall-normal samples stayed zero. A live keypress test switched both ways inside one Vulkan session with synchronization validation enabled.

The window profile runs the same scripted injection and initial state on both solvers. It skips 30 warmup frames and records 300 frames. On the RX 6600M the actual framebuffer was 1920×1080 with IMMEDIATE presentation and validation disabled. Whole-frame GPU time includes injection, both advection passes, projection, dye rendering, swapchain copy, and layout transitions. It ends before display presentation and excludes CPU and startup work.

| Solver | Projection median / p95 | Whole-frame median / p95 |
| --- | ---: | ---: |
| Jacobi, 640 iterations | 0.97352 / 1.24916 ms | 1.07754 / 1.35278 ms |
| Walk-on-boundary | 1.04162 / 1.04904 ms | 1.14698 / 1.15944 ms |

## Visual comparison of Vulkan projections

### Play the live comparison

```powershell
cmake --build --preset release
.\build\release\ink_flow.exe --compare
.\build\release\ink_flow.exe --compare --grid 128
.\build\release\ink_flow.exe --compare --grid 256
```

Left to right, the live panes run **A** weighted Jacobi (640 iterations by default), **B** uniform WOB (16,384 paths), and **Hybrid** uniform WOB (8,192 paths) followed by 28 weighted Jacobi residual sweeps. All three simulate the selected grid with independent fields, the same starting vortex, and one fixed `1/60 s` step per presented frame. The default grid is 64×64. The WOB panes use seed-0 Sobol draws, four hops and 256 wall segments per wall. They use 1,024 volume pairs per integral at 64² and 128², and 256 pairs at 256² for responsiveness.

- Drag in any box to send the same normalized position, force, and dye to all three. Left drag adds teal and right drag adds orange.
- Press **R** to reset all panes, or **P** to reset and play the same 120-step stroke near the left wall. A mouse stroke takes over from the scripted stroke. Both keys retain the active Jacobi count.
- Press **D** to switch all panes between ink and signed divergence of the current projected velocity. The divergence view uses one fixed asinh scale across all three panes, with blue at −0.5, white at zero, and orange at +0.5. Values outside that range use the endpoint colors.
- Press **Esc** to close. The panes continue evolving independently after each synchronized input. Use the fixed snapshots below to compare outputs from identical intermediate velocity fields.

For a short GPU presentation check, set `VK_VALIDATION_VALIDATE_SYNC=1` in the environment and run `.\build\release\ink_flow.exe --compare --frames 100 --validation`.

#### Switch Jacobi to the benchmark-calibrated count

At 128² and 256², press **1**, **2** or **3** in the comparison window. A shows its active count and the fixed benchmark field used to calibrate it. Changing the setting resets all three panes to the same vortex and keeps the current ink or divergence view. Use **P** again to replay the live near-wall stroke with the new count.

| Key | Jacobi setting | 128² | 256² |
| --- | --- | ---: | ---: |
| **1** | Baseline | 640 | 640 |
| **2** | B velocity-error cap on Manufactured | 2,658 | 10,199 |
| **3** | B velocity-error cap on Near-wall | 4,309 | 3,383 |

`--iterations K` sets the baseline count used by **1**. The calibrated counts come from the fixed-fixture one-projection tests below. A, B and Hybrid evolve their own velocity fields in the live scene, so the current velocity errors can differ. The **P** stroke injects ink and force into the live vortex.

```powershell
.\build\release\ink_flow.exe --compare --grid 128 --compare-preset near-wall
.\build\release\ink_flow.exe --compare --grid 256 --compare-preset manufactured
```

On the RX 6600M, while replaying **P**, the end-to-end time for all three panes was:

| Grid | Jacobi preset | Live frame median / p95 |
| --- | --- | ---: |
| 128² | Manufactured | 21.44 / 22.23 ms |
| 128² | Near-wall | 24.29 / 24.70 ms |
| 256² | Manufactured | 74.23 / 74.95 ms |
| 256² | Near-wall | 41.38 / 41.76 ms |

Each configuration recorded 55 wall-clock frame intervals after its first 30 frames with validation off. To repeat, add `--frames 85` to a startup command and press **P** as soon as the window opens. The intervals include the host, GPU and presentation. The 256² Manufactured preset runs all 10,199 Jacobi iterations per frame, so the median corresponds to roughly 13.5 frames per second.

### Projection quality by grid size

```powershell
python reference/gpu_live_grids.py --executable build/release/ink_flow.exe
```

Each grid and fixture uses the same sealed float32 input for A, B and Hybrid, with a float64 sparse MAC reference on that input. The batches rotate solver order and use five warmups plus 12 GPU-timed projections per seed on RX 6600M. The quality columns report the worst value over Sobol seeds 0–9 for B and Hybrid, and the deterministic result for A. The GPU median and p95 pool all 120 measurements per cell of the table. A's interval covers divergence, pressure and gradient subtraction. B and Hybrid run the same projection wrapper as the live demo, including both velocity copies and any residual cleanup. Input restore, startup, advection, rendering and result readback sit outside these timestamps. A separate copy of the old live demo was active on the GPU during this run, so the timing tails reflect shared GPU load.

| Grid | Fixture | Solver | Worst relative velocity L2 error | Worst RMS divergence | Projection GPU median / p95 |
| --- | --- | --- | ---: | ---: | ---: |
| 64² | Manufactured | A | 8.1644% | 2.050222 | 0.94500 / 0.95392 ms |
| 64² | Manufactured | B | 6.6294% | 9.510785 | 0.90868 / 0.91856 ms |
| 64² | Manufactured | Hybrid | 4.7994% | 1.371911 | 0.90976 / 0.91916 ms |
| 64² | Near-wall | A | 4.4730% | 0.00778112 | 0.94586 / 0.95397 ms |
| 64² | Near-wall | B | 3.6321% | 0.06398524 | 0.90526 / 0.91573 ms |
| 64² | Near-wall | Hybrid | 2.7134% | 0.00770072 | 0.90630 / 0.91940 ms |
| 128² | Manufactured | A | 109.0830% | 27.494523 | 1.14352 / 1.15084 ms |
| 128² | Manufactured | B | 7.5396% | 18.272931 | 7.05606 / 16.60211 ms |
| 128² | Manufactured | Hybrid | 6.1033% | 3.147931 | 7.05742 / 15.45658 ms |
| 128² | Near-wall | A | 15.3939% | 0.05525663 | 1.14308 / 1.15019 ms |
| 128² | Near-wall | B | 3.0663% | 0.10215998 | 7.01700 / 16.40457 ms |
| 128² | Near-wall | Hybrid | 2.7515% | 0.01888450 | 7.06956 / 15.68663 ms |
| 256² | Manufactured | A | 206.5460% | 52.018691 | 3.00246 / 7.87164 ms |
| 256² | Manufactured | B | 8.9163% | 30.403323 | 11.09536 / 20.54536 ms |
| 256² | Manufactured | Hybrid | 8.2181% | 6.929118 | 12.39965 / 19.72070 ms |
| 256² | Near-wall | A | 45.4710% | 0.28042626 | 3.00106 / 6.90076 ms |
| 256² | Near-wall | B | 12.3006% | 0.23336185 | 11.07078 / 21.70551 ms |
| 256² | Near-wall | Hybrid | 11.2032% | 0.11129709 | 11.55261 / 21.35213 ms |

Jacobi uses a fixed 640 iterations at every resolution. On the manufactured field at 128² and 256² that leaves an error norm greater than the reference velocity norm, which gives a relative error above 100%. These timings compare the live settings at their observed quality. The runner writes per-seed quality, raw timestamps, mean errors and aggregate results under `build/live-grid-benchmark/`.

To check live responsiveness, run `.\build\release\ink_flow.exe --compare --grid 128 --frames 135` and press **P** when the window opens. The app prints wall-clock frame intervals during the near-wall preset after 30 frames. The default window recorded 90 intervals per grid with validation off and the old live window still active. Median / p95 was 5.60325 / 7.72970 ms at 64², 17.75595 / 21.52990 ms at 128², and 30.16775 / 35.53100 ms at 256². These intervals include the host and presentation cadence as well as all three GPU simulations and rendering.

### Match Jacobi velocity error to WOB on 128² and 256²

```powershell
cmake --build --preset release
$env:OPENBLAS_NUM_THREADS = '1'
python reference/gpu_live_grids.py --match-wob --grid 128 256 --warmup 3 --repeats 6 --executable build/release/ink_flow.exe
```

The runner locks the unrounded worst relative velocity L2 error of B separately for each grid and field. The matched Jacobi configuration A@B uses the crossing found by GPU bisection, with the selected count passing and one fewer iteration failing. It repeats that search at Hybrid's stricter cap for A@Hybrid. Hybrid passes all four B caps. All methods project the same sealed float32 field and use the float64 sparse MAC reference. The WOB settings are the same as in the fixed-count experiment, including their volume budgets.

The RX 6600M timing batches rotate all four configurations. Each uses three warmups and six GPU timestamps per seed batch, for 60 samples per row at seeds 0–9. A is deterministic. For B and Hybrid, each quality column is the worst over the ten seeds. The timestamp covers the full projection, including the velocity copies and cleanup the WOB methods use in the live demo. The pre-run input restore, startup, readback, rendering and advection are outside the interval. The old live comparison was active during timing. In each fixture, the batch-median ranges for A@B and B were disjoint, while B and Hybrid overlapped.

| Grid / fixture | B cap | Method | Measured relative velocity L2 error | RMS divergence | Projection GPU median / p95 |
| --- | ---: | --- | ---: | ---: | ---: |
| 128² Manufactured | 7.539646% | A@B 2,658 | 7.530905% | 1.895645 | 4.71912 / 5.47726 ms |
| | | B | 7.539646% | 18.272932 | 7.01298 / 11.18260 ms |
| | | Hybrid | 6.103332% | 3.147931 | 7.04904 / 7.46068 ms |
| 128² Near-wall | 3.066252% | A@B 4,309 | 3.066155% | 0.00403152 | 7.66830 / 9.19424 ms |
| | | B | 3.066252% | 0.10215998 | 6.99848 / 7.70171 ms |
| | | Hybrid | 2.751470% | 0.01888450 | 6.99810 / 7.45703 ms |
| 256² Manufactured | 8.916307% | A@B 10,199 | 8.913382% | 2.244270 | 52.21964 / 56.59389 ms |
| | | B | 8.916307% | 30.403323 | 11.07592 / 11.52410 ms |
| | | Hybrid | 8.218052% | 6.929118 | 11.22282 / 15.20477 ms |
| 256² Near-wall | 12.300558% | A@B 3,383 | 12.299004% | 0.03895012 | 16.26192 / 22.34769 ms |
| | | B | 12.300558% | 0.23336185 | 11.06570 / 16.91488 ms |
| | | Hybrid | 11.203170% | 0.11129709 | 11.18454 / 16.29590 ms |

| Grid / fixture | A@Hybrid iterations | A velocity error | A RMS divergence | A projection GPU median / p95 |
| --- | ---: | ---: | ---: | ---: |
| 128² Manufactured | 2,818 | 6.096386% | 1.533882 | 5.00610 / 6.47992 ms |
| 128² Near-wall | 4,958 | 2.751368% | 0.00337092 | 8.82860 / 9.29046 ms |
| 256² Manufactured | 10,447 | 8.215877% | 2.068581 | 53.55273 / 61.39124 ms |
| 256² Near-wall | 3,762 | 11.200578% | 0.03370182 | 18.00545 / 24.12354 ms |

At B's cap, A has the lowest RMS divergence on all four cases. A is fastest on 128² Manufactured. B and Hybrid take about 9% less median GPU time on 128² Near-wall, 79% less on 256² Manufactured and 31–32% less on 256² Near-wall. Hybrid cuts worst RMS divergence by 52–83% against B and their batch-median ranges overlap on each fixture. The raw timestamps, seed quality, exact caps and adjacent Jacobi checks are under `build/live-grid-matched/`.

For this experiment, headless Jacobi capture at 128² and 256² accepts up to 32,768 iterations. For large solves the capture bounds each timed command batch without splitting an individual projection. The live preset controls use the A@B counts above.

### Open the offline snapshot viewer

Open `build/projection-demo/index.html` in a browser to present the standalone demo. The first screen shows uniform Walk-on-Boundary (WOB). Click **Show after cleanup** to reveal the GPU result after 32 Jacobi sweeps. The before image and shared color scale stay fixed. **Reset reveal** lets you replay it. Choose **Near-wall force** from **Test field** to show the second case, or open **Detailed comparison** for A, B, and Hybrid and both cleanup configurations.

To recreate the captures and viewer, run from the repository root.

```powershell
cmake --build --preset release
python -m pip install matplotlib
$env:VK_VALIDATION_VALIDATE_SYNC = '1'
python reference/gpu_projection_demo.py --validation
Invoke-Item .\build\projection-demo\index.html
```

The viewer uses real Vulkan captures of one projection per configuration from the same sealed 64×64 MAC velocity field. It includes the manufactured and near-wall fixtures. The overview compares Jacobi at 640 iterations, uniform Walk-on-Boundary (WOB) at 20,480 paths, and uniform WOB at 16,384 paths followed by 32 weighted Jacobi residual sweeps. The paired views hold the path count and seed-0 Sobol draws fixed while toggling cleanup at 16,384 paths plus 32 sweeps or 8,192 paths plus 28 sweeps.

Each view shares one signed-divergence color range across its panels. The presentation uses an asinh scale to show differences near zero. In **Detailed comparison**, you can also switch to linear, toggle the dashed wall-band outline, and inspect the same cell across methods. Blue means net inflow and orange means net outflow. Wall RMS uses the outer two cells at each wall and counts corners once. The presentation reveals precomputed GPU snapshots at seed 0.

The runner also writes `comparison.png` (overview), `cleanup.png` (the 16,384-path pair), and `velocities.npz` (captured input and output MAC face velocities) under `build/projection-demo/`. The HTML embeds the rendered data and works offline.

## Complete simulation step timing at 64×64

```powershell
cmake --build --preset release
python reference/gpu_step_profile.py
```

`--profile-steps` runs the same initial vortex and scripted injection as `--profile`, with one fixed `1/60 s` simulation step per script index. Rendering and presentation are disabled. The GPU step interval starts before ink and force injection and ends after dye advection. It covers velocity advection, the full projection, velocity copies, residual cleanup when enabled, and the dye update. The project applies velocity damping during advection and has no separate viscosity diffusion pass. This covers the project's step workload, which differs from the paper's scene and implementation. [Velocity-Based Monte Carlo Fluids §2 and §3](https://arxiv.org/html/2404.16274#S2).

Each configuration restarted from the same initial state and ran 30 warmups followed by 300 measured steps. The solver advances its own velocity and dye through the warmups and recorded steps. Three runs per configuration were interleaved on the Radeon RX 6600M, using seed-0 Sobol draws for WOB. GPU medians and p95 pool 900 steps per configuration. The host statistic is the median of three means from submission of the recorded 300-step batch until queue completion, divided by 300. It excludes command recording, warmup, query readback, rendering, and presentation.

| Solver at 64×64 | Projection GPU median / p95 | Simulation step GPU median / p95 | Host batch mean, median across runs |
| --- | ---: | ---: | ---: |
| A · Jacobi, 640 iterations | 0.98434 / 1.91003 ms | 0.99118 / 1.91719 ms | 1.16008 ms/step |
| A · Jacobi, 830 iterations | 1.27722 / 2.22592 ms | 1.28398 / 2.23304 ms | 1.47327 ms/step |
| B · Uniform WOB, 16,384 paths | 0.92598 / 0.97824 ms | 0.93260 / 0.98868 ms | 1.04704 ms/step |
| Hybrid · WOB 8,192 paths + Jacobi 28 sweeps | 0.99164 / 1.74767 ms | 1.00136 / 1.78369 ms | 1.10379 ms/step |
| Hybrid · WOB 8,192 paths + Jacobi 32 sweeps | 0.99908 / 1.84317 ms | 1.00890 / 1.86104 ms | 1.13087 ms/step |

The hybrid step medians were 7.37% and 8.18% above B, 1.03% and 1.79% above A at 640 iterations, and 22.01% and 21.42% below A at 830 iterations. A at 830 is an additional fixed-count control. These are evolving-scene timings. The fixed-fixture tests below establish separate velocity-error comparisons.

The runner writes its pooled summary and per-step CSVs into `build/step-profile/`. To validate the hybrids separately with synchronization validation, shorten the run to 36 steps.

```powershell
$env:VK_VALIDATION_VALIDATE_SYNC = '1'
.\build\release\ink_flow.exe --profile-steps --solver wob --profile-cleanup-sweeps 28 --frames 36 --validation
.\build\release\ink_flow.exe --profile-steps --solver wob --profile-cleanup-sweeps 32 --frames 36 --validation
```

For a rendered profile, use `--profile` with the same solver settings. It prints the separate whole-frame GPU measurement, which includes dye rendering and the swapchain copy through the present transition.

## Projection quality within a 1 ms GPU budget

```powershell
python reference/gpu_projection_budget.py
python reference/gpu_projection_budget.py --jacobi 640 650 660 --wob 16384 32768 --hybrid 8192:28 8192:32 16384:24 16384:32 --output build/projection-budget-confirm
```

The fixed-fixture budget compares one configuration per method across manufactured and near-wall. Each fixture's unrounded GPU projection median must be at or below 1.000 ms. The table reports p95 separately. The GPU interval includes all projection passes and the hybrid's copy and cleanup. CPU draw construction, upload, readback, sparse reference, and metric calculations fall outside it.

The initial grid tests Jacobi 600–760 in increments of 20, uniform WOB at 8,192–65,536 paths in powers of two, and WOB cleanup at 8,192 paths with 24/28/32 sweeps or 16,384 paths with 16/24/32 sweeps. The confirmation adds 650 Jacobi iterations between 640 and 660. Each run interleaves the configurations with 30 warmups and 150 timed projections per batch on the RX 6600M. A has four batches per fixture and configuration, and WOB and the hybrid have one for each Sobol seed from 0–9. Relative L2 velocity error uses the float64 sparse MAC solve of the same sealed float32 inputs. Velocity error and RMS divergence are each maxima across the measured seeds, with no velocity gate in this comparison.

| Shared setting | Manufactured median / p95 | Max velocity error | Max RMS divergence | Near-wall median / p95 | Max velocity error | Max RMS divergence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 640 Jacobi iterations | 0.98722 / 1.76994 ms | 8.16439% | 2.05022 | 0.98736 / 1.76321 ms | 4.47304% | 0.007781 |
| B · 16,384 paths | 0.91892 / 1.65240 ms | 6.62939% | 9.51078 | 0.91616 / 1.68118 ms | 3.63207% | 0.063985 |
| Hybrid · 8,192 paths + 28 sweeps | 0.98650 / 1.75147 ms | 4.79937% | 1.37191 | 0.97618 / 1.75017 ms | 2.71343% | 0.007701 |
| Hybrid · 8,192 paths + 32 sweeps | 0.99500 / 1.75230 ms | 4.69268% | 1.25622 | 0.99112 / 1.77403 ms | 2.68093% | 0.007032 |
| Hybrid · 16,384 paths + 24 sweeps | 0.96644 / 1.71833 ms | 3.57382% | 1.05027 | 0.96264 / 1.70032 ms | 2.25709% | 0.006294 |
| Hybrid · 16,384 paths + 32 sweeps | 0.97892 / 1.70491 ms | 3.39515% | 0.87456 | 0.98136 / 1.72542 ms | 2.22084% | 0.005032 |

Both runs identify Jacobi 640, WOB 16,384, and WOB 16,384 with 32 cleanup sweeps as the best tested quality within each family. The table uses the confirmation run. Jacobi 650 reached 1.00220/1.00288 ms and WOB 32,768 reached 1.02262/1.02044 ms on manufactured/near-wall. The 16,384-path hybrid with 32 sweeps had near-wall batch medians from 0.97014 to 1.04014 ms, with two out of ten above the cap. The 8,192-path hybrid with 28 sweeps stayed below the budget for all batch medians in both runs. The pooled projection medians determine budget eligibility. Batch variation and p95 describe timing beyond that criterion.

### Intermediate WOB path counts

The headless WOB check accepts any positive path count up to 65,536. The input and workspace use exactly that count, the trace dispatch guards the final partial workgroup, and the wall estimate is normalized by the count actually traced. For each seed the Python driver samples the next power-of-two scrambled Sobol block and uploads only the requested prefix. Prefixes are identical across budgets. Non-power-of-two prefixes generally lose the balance guarantees of a complete Sobol block.

```powershell
cmake --build --preset release
python reference/gpu_projection_budget.py --jacobi 640 --wob 16384 18432 20480 24576 26624 28672 29696 30720 32768 --hybrid 16384:32 --output build/projection-budget-wob-paths
python reference/gpu_projection_budget.py --jacobi 640 --wob 16384 28672 29696 30720 31744 32768 --hybrid 16384:32 --output build/projection-budget-wob-confirm
python reference/gpu_projection_budget.py --jacobi 640 --wob 16384 18432 20480 22528 24576 26624 28672 --hybrid 16384:32 --output build/projection-budget-wob-lower
python reference/gpu_projection_budget.py --jacobi 640 --wob 16384 20480 22528 24576 --hybrid 16384:32 --output build/projection-budget-wob-final
```

Set `$env:VK_VALIDATION_VALIDATE_SYNC = '1'` and run `python reference/gpu_projection_budget.py --validate-wob --wob 16384 18433 24576 30720 32768` to check exact prefixes and sealed GPU output. The 18,433-path case exercises the final partial workgroup.

| Shared setting | Manufactured median / p95 | Max velocity error | Max RMS divergence | Near-wall median / p95 | Max velocity error | Max RMS divergence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 640 Jacobi iterations | 0.98368 / 1.20736 ms | 8.16439% | 2.05022 | 0.98332 / 0.99380 ms | 4.47304% | 0.007781 |
| B · 16,384 paths | 0.95756 / 0.97956 ms | 6.62939% | 9.51078 | 0.95158 / 0.97620 ms | 3.63207% | 0.063985 |
| B · 20,480 paths | 0.98884 / 1.00676 ms | 6.01703% | 8.54969 | 0.98580 / 1.00244 ms | 3.54536% | 0.059988 |
| B · 22,528 paths | 1.00268 / 1.01949 ms | 5.71922% | 7.80366 | 0.99932 / 1.01489 ms | 3.51238% | 0.058280 |
| B · 24,576 paths | 1.01446 / 1.03130 ms | 5.65983% | 7.36457 | 1.00960 / 1.02869 ms | 3.50170% | 0.057415 |
| Hybrid · 16,384 paths + 32 sweeps | 1.03944 / 1.06241 ms | 3.39515% | 0.87456 | 1.03506 / 1.06417 ms | 2.22084% | 0.005032 |

With the final run's timing, 20,480 paths was the best B setting passing both caps. It passed in all three runs that tested it and lowered velocity error by 9.24%/2.39% and RMS divergence by 10.11%/6.25% relative to 16,384 paths on manufactured/near-wall. Its final batch medians ranged from 0.98314 to 1.00064 ms and from 0.97688 to 0.99694 ms. B at 22,528 paths passed both caps in the lower-count run and missed manufactured in the final run. The 28,672–30,720-path candidates passed both caps during the first sweep and missed them in the confirmation run. The hybrid kept the lowest measured errors, passing the time budget in the first sweep and missing it in the three later runs. The table compares final-run times on the same device and workload.

## Matched-accuracy GPU projection at 64×64

```powershell
cmake --build --preset release
python reference/gpu_matched_accuracy.py --warmup 30 --repeats 150
$env:VK_VALIDATION_VALIDATE_SYNC = '1'
python reference/gpu_matched_accuracy.py --validation
```

Both solvers received the same sealed float32 velocities. Relative L2 velocity error was measured against the float64 sparse MAC projection of those inputs. A (weighted Jacobi) used the fewest iterations found by bisection to meet each cap, with the preceding iteration count checked. B (uniform-angle walk-on-boundary) used 2,048 through 65,536 paths in powers of two, depth 4, 1,024 pairs per volume integral, 256 segments per wall, and Sobol seeds 0–9. A B configuration passes a cap when all ten measured seeds pass.

The RX 6600M experiment used two Vulkan timestamps per projection for both solvers, including their compute dispatches and barriers. Upload, readback, initialization outside projection, rendering, and B's CPU draw generation were untimed. The benchmark restores A's input from a device-local copy before each projection. B reads its uploaded input without modifying it. Each interleaved batch used 30 warmups and 150 samples, with four batches for each deterministic A configuration and ten for B, one for each seed. Validation was run separately.

| Fixture and configuration | Relative L2 velocity error | RMS divergence | GPU median / p95 |
| --- | ---: | ---: | ---: |
| Manufactured, A · 680 iterations | 6.60122% | 1.65500 | 1.03208 / 1.56915 ms |
| Manufactured, B · 16,384 paths | 6.62939% | 9.51078 | 0.96212 / 1.58493 ms |
| Near-wall, A · 830 iterations | 3.63161% | 0.005462 | 1.26476 / 1.92972 ms |
| Near-wall, B · 16,384 paths | 3.63207% | 0.063985 | 0.91500 / 1.64271 ms |

B's errors and RMS divergence in this table are the worst observed across the ten seeds. At the error level of standard B, B reduced median projection time by 6.8% for manufactured and 27.7% near the wall. Its manufactured p95 was slightly higher.

| Velocity-error cap on both fixtures | A iterations | B paths | Manufactured median A / B | Near-wall median A / B |
| --- | ---: | ---: | ---: | ---: |
| 4% | 776 | None passed | 1.17802 / — ms | 1.17954 / — ms |
| 5% | 733 | 65,536 | 1.11294 / 1.28264 ms | 1.11422 / 1.23868 ms |
| 7% | 669 | 16,384 | 1.01660 / 0.96212 ms | 1.02028 / 0.91500 ms |
| 10% | 602 | 8,192 | 0.91384 / 0.91248 ms | 0.91518 / 0.90814 ms |

The second table uses one configuration per solver across both fixtures. The 10% medians fall within the observed batch-to-batch variation. If tuned per fixture under the 7% cap, near-wall Jacobi can stop at 377 iterations and finish in 0.57436 ms versus 0.86526 ms for B at 4,096 paths. Across the four caps and both fixtures, no tested B budget passed the velocity cap and also matched A's RMS divergence for that cap and fixture.

### Include guided walk-on-boundary in the matched-accuracy benchmark

```powershell
python reference/gpu_matched_accuracy.py --include-guided --warmup 30 --repeats 150
$env:VK_VALIDATION_VALIDATE_SYNC = '1'
python reference/gpu_matched_accuracy.py --include-guided --validation
```

The `--include-guided` option interleaves A/B/C. B and C share the sealed inputs, path budgets, and Sobol draws. C's total GPU interval includes the coarse Jacobi guide and guided sampling. The locked targets below use the unrounded worst-seed velocity errors measured for B at 16,384 paths in this A/B/C run. B and C RMS divergence is the worst over ten seeds. A is deterministic.

| Fixture and locked velocity-error cap | Configuration | RMS divergence | GPU median / p95 |
| --- | --- | ---: | ---: |
| Manufactured ≤6.62939% | A · 680 iterations | 1.65500 | 0.94160 / 1.89177 ms |
| | B · 16,384 paths | 9.51079 | 0.89360 / 1.95716 ms |
| | C · 32,768 paths | 5.83823 | 0.99354 / 2.24424 ms |
| Near-wall ≤3.63207% | A · 830 iterations | 0.005462 | 1.14772 / 2.31624 ms |
| | B · 16,384 paths | 0.063985 | 0.89100 / 2.15052 ms |
| | C · 32,768 paths | 0.059934 | 1.02166 / 2.36176 ms |

At 16,384 paths C missed both locked targets and took 1.95% and 3.57% longer than B by pooled median, with a higher batch median on all ten paired seeds on each fixture. At 32,768 paths C passed both locked targets and lowered worst RMS divergence relative to standard B by 38.61% and 6.33%, at a median GPU time cost of 11.18% and 14.66%.

With one configuration per solver across both fixtures, A was fastest at 4% and 10%, and B at 7%. At 4%, C passed at 65,536 paths and no tested B budget passed on manufactured. At 5%, C had the lowest manufactured median at 0.99354 ms versus A's 1.01562 ms. Near-wall medians were 1.02166 ms for C and 1.01240 ms for A, with overlapping batch ranges. No tested WOB configuration matched Jacobi's RMS divergence while also meeting the same velocity cap on the same fixture.

### Method C guide tuning

The headless guided WOB benchmark accepts `--wob-guide GRID SWEEPS BINS PERCENT`. For example, `--wob-guide 32 8 8 10` uses a 32×32 guide, eight weighted Jacobi sweeps, eight first-hop angle bins, and 10% guide probability mixed with 90% uniform. The shader still applies the uniform-to-proposal density ratio to all path contributions. The demo uses its original guide settings.

```powershell
cmake --build --preset release
python reference/gpu_tune_wob.py screen
python reference/gpu_tune_wob.py final --candidate '32,8,8,10' --candidate '32,4,8,10' --candidate '32,8,16,10' --candidate '32,8,8,15' --candidate '32,16,8,10' --candidate '32,8,4,5' --warmup 30 --repeats 150
```

The initial screen changed one setting at a time across 8/16/32 guide cells per side, 4/8/16/32 sweeps, 4/8/16 angle bins, and 10/25/50/75% guide strength. Follow-up screens combined smaller strengths and promising settings. Screening used seeds 0, 1, 2, 3, 6, and 8 at 16,384 paths. The final timing run interleaved A, B, original C, and the six candidates that passed both screening caps, using seeds 0–9 and 16,384 or 32,768 paths. Each batch used 30 warmups and 150 timed projections. The guide is inside the timestamp interval.

An initial timing sweep found that specializing shared pipelines with the guide settings increased the MAC face pass time for the 32² guide. Restricting guide settings to the guide and guided-trace pipelines restored the manufactured face pass from 0.88116 ms to 0.71734 ms in a paired two-seed probe. The comparison after this change locks the error caps to B in the same timing run.

```powershell
python reference/gpu_tune_wob.py final --candidate-at '16384:32,8,8,10' --candidate-at '16384:32,4,8,10' --candidate-at '16384:32,8,16,10' --candidate-at '16384:32,8,8,15' --candidate-at '16384:32,16,8,10' --candidate-at '16384:32,8,4,5' --candidate-at '32768:8,8,4,10' --candidate-at '32768:16,8,8,25' --candidate-at '32768:16,16,4,25' --warmup 30 --repeats 150
```

| Fixture and locked velocity-error cap | Configuration | Worst RMS divergence | GPU median / p95 |
| --- | --- | ---: | ---: |
| Manufactured ≤6.62939% | A · 680 iterations | 1.65500 | 0.94136 / 1.84303 ms |
| | B · 16,384 paths | 9.51079 | 0.90292 / 2.05712 ms |
| | Original C · 32,768 paths | 5.83824 | 0.99804 / 2.22645 ms |
| | Fastest C · 16,384 paths, 32² / 4 sweeps / 8 bins / 10% | 8.87783 | 0.93420 / 2.13345 ms |
| | C · 32,768 paths, 8² / 8 sweeps / 4 bins / 10% | 6.12128 | 0.98638 / 2.28458 ms |
| Near-wall ≤3.63207% | A · 830 iterations | 0.005462 | 1.14808 / 2.27133 ms |
| | B · 16,384 paths | 0.063985 | 0.89256 / 2.02448 ms |
| | Original C · 32,768 paths | 0.059934 | 1.02332 / 2.18629 ms |
| | Fastest C · 16,384 paths, 32² / 4 sweeps / 8 bins / 10% | 0.064346 | 0.92562 / 2.05086 ms |
| | C · 32,768 paths, 8² / 8 sweeps / 4 bins / 10% | 0.052883 | 0.98304 / 2.14845 ms |

The fastest qualifying C cut the path budget in half and the GPU median by 6.4% on manufactured and 9.5% near the wall compared with original C at matched velocity-error caps. Standard B retained lower median time on both fixtures, and A retained lower residual divergence. The 8² guide at 32,768 paths improved near-wall divergence compared with original C at a similar time. Original C retained the lowest manufactured divergence of the tested C settings in this timing run.

For seeds 10–19 on the same fixtures, the fastest C passed the locked cap on 10/10 manufactured and 9/10 near-wall seeds. The 32,768-path C with an 8² guide passed 10/10 on both, as did original C at 32,768 paths. The 8² guide had the lowest measured medians among the C settings that passed both this holdout and the 0–9 run. Standard B at 16,384 paths passed 10/10 manufactured and 8/10 near-wall holdout seeds.

```powershell
python reference/gpu_tune_wob.py holdout --candidate-at '16384:32,4,8,10' --candidate-at '16384:32,8,4,5' --candidate-at '16384:32,8,16,10' --candidate-at '16384:32,8,8,15' --candidate-at '16384:32,16,8,10' --candidate-at '32768:8,8,4,10'
```

### WOB alternatives without pressure-guided sampling

Residual cleanup runs uniform-angle WOB, copies its output velocities once on the GPU, and uses the existing sealed-wall Jacobi projection on the remaining divergence. All of these steps are inside the projection timestamps. The WOB divergence-free flag bypasses cleanup for a solenoidal input. For a direct headless capture, use `--wob-cleanup-sweeps N` with the 64² uniform WOB benchmark.

The antithetic experiment uses a Sobol sample and a companion with the first-hop angle reflected about the inward normal. Both members share the wall origin and later Sobol coordinates. Each path has the uniform proposal marginal and the same weight as in baseline WOB. The reported path count includes both members of each pair, and CPU draw preparation is outside the measurement interval for all solvers.

```powershell
cmake --build --preset release
python reference/gpu_wob_alternatives.py screen
python reference/gpu_wob_alternatives.py final --variant 8192:0 --variant 32768:0 --variant 8192:4 --variant 8192:8 --variant 8192:16 --variant 8192:24 --variant 8192:32 --variant 16384:1 --variant 16384:16 --variant 16384:32 --variant 32768:antithetic --warmup 30 --repeats 150
```

The run interleaves the alternatives and A, B, and C controls on the same 64² fields. The velocity caps are the unrounded worst errors from B at 16,384 paths across seeds 0–9. RMS divergence is the worst over those seeds. The holdout mode applies the same caps to seeds 10–19 on the two fixtures.

| Configuration | Manufactured ≤6.62939% RMS divergence | GPU median / p95 | Near-wall ≤3.63207% RMS divergence | GPU median / p95 |
| --- | ---: | ---: | ---: | ---: |
| A · 680 / 830 iterations | 1.65500 | 0.93972 / 1.93179 ms | 0.005462 | 1.14488 / 2.19470 ms |
| B · 16,384 paths | 9.51079 | 0.89434 / 1.97379 ms | 0.063985 | 0.89038 / 1.94063 ms |
| Original guided C · 32,768 paths | 5.83824 | 0.99276 / 2.10456 ms | 0.059934 | 1.02196 / 2.18195 ms |
| Cleanup · 8,192 paths, 4 sweeps | 3.70757 | 0.86098 / 1.94193 ms | 0.028002 | 0.85758 / 1.88714 ms |
| Cleanup · 8,192 paths, 24 sweeps | 1.51203 | 0.89180 / 1.86618 ms | 0.008553 | 0.88948 / 1.88435 ms |
| Cleanup · 8,192 paths, 32 sweeps | 1.25622 | 0.90462 / 1.81255 ms | 0.007032 | 0.90184 / 1.82123 ms |
| Antithetic · 32,768 paths | 6.57705 | 0.98308 / 2.07584 ms | 0.056213 | 0.97986 / 2.08695 ms |

At 8,192 paths, four sweeps beat the velocity caps and had lower median time and RMS divergence than B on both fixtures. With 24 sweeps, the median was within 0.3% of B and between-batch timing ranges overlapped. Worst RMS divergence was 84.1% lower than B on manufactured and 86.6% lower near the wall. With 32 sweeps, the measured median increased by 1.15% and 1.29% relative to B, while remaining 3.74% and 21.23% faster than A. At 16,384 paths, 32 cleanup sweeps also reduced worst RMS divergence below A on both fixtures, with a manufactured median of 0.94876 ms versus A's 0.93972 ms. Those manufactured batch ranges overlapped.

Antithetic sampling needed 32,768 paths to clear the screening caps. Its median at 32,768 was within 0.02% of uniform WOB at that budget, with higher RMS divergence on both fixtures. The residual correction gave a larger reduction at lower GPU time.

On seeds 10–19, the 8,192-path variants with 24 and 32 sweeps passed 10/10 on both fixtures. The four-sweep variant passed only 5/10 manufactured and 9/10 near-wall, and the eight- and sixteen-sweep variants passed 9/10 manufactured. The 16,384-path variant with 32 sweeps passed 10/10 on both and still had lower RMS divergence than A on both.

```powershell
python reference/gpu_wob_alternatives.py holdout --variant 8192:4 --variant 8192:8 --variant 8192:16 --variant 8192:24 --variant 8192:32 --variant 16384:32 --variant 32768:antithetic
$env:VK_VALIDATION_VALIDATE_SYNC = '1'
python reference/gpu_wob_alternatives.py validate --variant 8192:4 --variant 8192:24 --variant 8192:32 --variant 16384:32 --variant 32768:antithetic
```

To compare neighboring sweep counts, rerun A, B, and the cleanup variants together.

```powershell
python reference/gpu_wob_alternatives.py final --variant 8192:20 --variant 8192:24 --variant 8192:28 --variant 8192:32 --warmup 30 --repeats 150
python reference/gpu_wob_alternatives.py holdout --variant 8192:20 --variant 8192:24 --variant 8192:28 --variant 8192:32
```

All four settings passed both locked caps for seeds 0–19 on the two fixtures. At 28 sweeps, worst RMS divergence on seeds 0–9 was 1.37191 manufactured and 0.007701 near-wall, 9.3% and 10.0% lower than at 24 sweeps. Median/p95 GPU time was 0.98386/1.67504 ms and 0.98084/1.67078 ms. Those medians were 0.00870 and 0.00952 ms above 24 sweeps, 6.57% and 7.17% above B, and 4.87% and 22.36% below A in the same run. Timing varied across batches and from the earlier run. The earlier 4,096-path screen missed the manufactured cap even at 32 sweeps, the current cleanup limit.

## Vulkan Method C timing at 64×64

```powershell
cmake --build --preset release
python reference/gpu_wob.py --grid 64 --guided --warmup 30 --repeats 300
python reference/gpu_wob.py --grid 64 --warmup 30 --repeats 300
.\build\release\ink_flow.exe --profile --solver jacobi --iterations 640
.\build\release\ink_flow.exe --profile --solver wob
.\build\release\ink_flow.exe --profile --solver wob-guided
```

Method C shares Method B's volume and wall passes. One workgroup computes the average divergence on a `16×16` grid from sealed face fluxes, runs 16 weighted Jacobi rounds in shared memory, and stores the coarse pressure gradient. The guided walk pass uses the same eight-bin proposal and path weights as the Python reference. A divergence-free input bypasses the guide and boundary walks.

The headless timestamps cover divergence detection, guide construction, guided sampling and scatter, the remaining projection passes, and their barriers. They exclude Sobol draw generation, upload, readback, and rendering. The 1080p scripted profile also measures the on-device velocity copies in projection and reports whole-frame GPU time through the swapchain copy. Both modes exclude presentation and startup from the timestamps.

On the AMD Radeon RX 6600M (Vulkan 1.3.277), the headless timing run alternated B and C for each seed and omitted the CPU reference solve between batches. Both used the same 64² inputs, seeds 0–9, 16,384 paths, four hops, 1,024 volume pairs per integral, and 256 segments per wall. Each case and seed used 30 warmups and 300 timed projections with validation disabled.

| Fixture | B total GPU median / p95 | C total GPU median / p95 | C guide median / p95 |
| --- | ---: | ---: | ---: |
| Manufactured | 0.91764 / 1.63507 ms | 0.98580 / 1.78139 ms | 0.02668 / 0.04948 ms |
| Divergence-free vortex | 0.07362 / 0.09364 ms | 0.06938 / 0.09548 ms | 0.00172 / 0.00220 ms (bypass) |
| Near-wall | 0.91640 / 1.66972 ms | 0.99928 / 1.78854 ms | 0.02664 / 0.04948 ms |

In three scripted 1080p runs of C, projection medians ranged from 1.01068 to 1.01682 ms and p95 from 1.03328 to 1.04072 ms. Whole-frame medians ranged from 1.17212 to 1.18216 ms and p95 from 1.22528 to 1.27844 ms. Each run measured 300 frames after 30 warmups. The median coarse guide cost in the profile was 0.02236–0.02244 ms.

In separate 64² paired CPU checks across all ten seeds, C's worst GPU-to-Python velocity difference was 0.00411% for manufactured and 0.00051% near the wall. Worst C GPU error against the sparse MAC reference was 6.93337% and 4.15448%, compared with B's 6.62939% and 3.63207%. Both emitted zero wall-normal speed and preserved the sealed float32 vortex bit for bit. Synchronization validation passed in separate headless and scripted window runs.

## D2 RenderDoc captures and pass timings

The [D2 captures and pass-by-pass summary](d2/D2-GPU-timings.md) are included in the repository. Both captures contain frame 31 after 30 common Jacobi warmup frames. The solver switches for that frame, so the captured simulation state and the two input passes are identical before projection. The commands below write new local captures to `build/d2/`.

For a Windows capture build, point CMake to the directory containing the RenderDoc app API header. The portable RenderDoc directory also contains the Vulkan layer manifest. Run these commands from the repository root in a dedicated PowerShell session.

```powershell
$rd = 'C:\path\to\RenderDoc_1.47_64'
cmake --preset release "-DINK_FLOW_RENDERDOC_INCLUDE_DIR=$rd"
cmake --build --preset release
New-Item -ItemType Directory -Path build/d2 -Force | Out-Null
$env:VK_LAYER_PATH = $rd
$env:VK_INSTANCE_LAYERS = 'VK_LAYER_RENDERDOC_Capture'
$env:ENABLE_VULKAN_RENDERDOC_CAPTURE = '1'
$exe = (Resolve-Path build/release/ink_flow.exe).Path
& "$rd/renderdoccmd.exe" capture -w -c "$PWD/build/d2/Jacobi-64" $exe --capture-d2 --solver jacobi --iterations 640
& "$rd/renderdoccmd.exe" capture -w -c "$PWD/build/d2/WalkOnBoundary-64" $exe --capture-d2 --solver wob --iterations 640
```

In a separate shell, the two `--profile` invocations above print median and p95 GPU milliseconds for every named pass. The Jacobi pressure row covers all iterations and their barriers. RenderDoc is an optional build dependency for automated capture. [RenderDoc in-application API](https://github.com/baldurk/renderdoc/blob/v1.47/docs/in_application_api.rst).

## Source layout

| File | Purpose |
| --- | --- |
| `src/main.cpp` | Command-line options and demo, headless, and capture entry points |
| `src/vulkan_context.*` | Vulkan instance, device and queue selection, command pool, and validation |
| `src/window.cpp` | Mouse input, swapchain, and presentation |
| `src/simulation.*` | GPU state buffers, simulation passes, and projection capture |
| `shaders/jacobi.comp` | MAC indexing, advection, Jacobi projection, and dye display |
| `src/compute_smoke.cpp`, `shaders/smoke.comp` | Original Vulkan compute smoke check |
| `reference/mac.py` | Float64 sparse pressure solve, self-check, and GPU comparison |
| `reference/monte_carlo.py` | Reflected discrete estimator and the CPU comparison CLI |
| `reference/walk_on_boundary.py` | Paper-based continuum sampling and the optional coarse Jacobi guide |
| `reference/continuum.py` | Deterministic cosine-mode check for the continuum-to-MAC discrepancy |
| `reference/test_walk_on_boundary.py` | Regression test for preserving sealed, divergence-free MAC velocities |
| `shaders/wob.comp`, `shaders/wob_layout.h` | Vulkan walk-on-boundary stages and shared benchmark layout |
| `src/wob_benchmark.cpp`, `src/wob_projection.hpp` | Shared Vulkan projection dispatch, headless capture, and per-pass timestamps |
| `src/wob_draws.hpp` | Digital shift and direction numbers for the demo's seed-0 Sobol stream |
| `reference/gpu_wob.py` | Paired CPU/GPU accuracy checks and GPU timing summaries |
| `reference/gpu_matched_accuracy.py` | Interleaved GPU timing of Jacobi and both WOB variants at shared velocity-error caps |
| `reference/gpu_tune_wob.py` | Guided WOB screening, matched-accuracy timing, and holdout checks |
| `reference/gpu_wob_alternatives.py` | Matched-accuracy timing of WOB residual cleanup and antithetic first-hop sampling |
| `reference/gpu_step_profile.py` | Interleaved complete simulation-step and host batch timing |
| `reference/gpu_projection_budget.py` | Fixed-fixture projection quality under a 1 ms GPU median budget |
| `src/gpu_pass.hpp`, `src/renderdoc_capture.hpp` | Vulkan pass names and timestamps, plus the optional RenderDoc capture trigger |
