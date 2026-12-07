# Vulkan Ink Flow

A Computer Graphics term project for comparing Jacobi and Monte Carlo velocity projection in a 2D ink simulation. The demo runs advection, either projection solver, and dye rendering on Vulkan compute.

## Build and run on Windows

Install a C++17 compiler, CMake 3.25+, Ninja, Git, and the Vulkan SDK 1.3+ with `glslc`. The GPU and driver must support Vulkan 1.3. Open PowerShell in the repository root with the SDK and compiler available. The first configure downloads GLFW 3.4.

```powershell
cmake --workflow --preset release
.\build\release\ink_flow.exe
```

Drag inside the box with the left mouse button for teal ink or the right button for orange ink. Dragging also adds force in the direction of motion. Press **1** for Jacobi or **2** for walk-on-boundary. The current velocity and dye are preserved when switching, and the window title shows the active solver. Press **R** to reset the initial vortex and **Esc** to quit. The demo uses a `64×64` grid and one `1/60 s` step per frame. Jacobi starts with 640 iterations in the demo. Use `--iterations K` to change the count or `--solver wob` to start with walk-on-boundary.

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
| `reference/walk_on_boundary.py` | Paper-based continuum volume and boundary sampling |
| `reference/continuum.py` | Deterministic cosine-mode check for the continuum-to-MAC discrepancy |
| `reference/test_walk_on_boundary.py` | Regression test for preserving sealed, divergence-free MAC velocities |
| `shaders/wob.comp`, `shaders/wob_layout.h` | Vulkan walk-on-boundary stages and shared benchmark layout |
| `src/wob_benchmark.cpp`, `src/wob_projection.hpp` | Shared Vulkan projection dispatch, headless capture, and per-pass timestamps |
| `src/wob_draws.hpp` | Digital shift and direction numbers for the demo's seed-0 Sobol stream |
| `reference/gpu_wob.py` | Paired CPU/GPU accuracy checks and GPU timing summaries |
| `src/gpu_pass.hpp`, `src/renderdoc_capture.hpp` | Vulkan pass names and timestamps, plus the optional RenderDoc capture trigger |
