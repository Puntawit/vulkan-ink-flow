"""Compare Vulkan walk-on-boundary against paired CPU and sparse MAC projections."""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

import walk_on_boundary as wob
from mac import closed_wall_velocity, divergence, project, projection_cases, rms, wall_normal_max


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("Divergence check", "Sample preparation", "Wall volume", "Walk and scatter",
          "Reduce wall bins", "MAC face projection", "Total GPU")
GUIDED_STAGES = (STAGES[0], "Coarse Jacobi guide", *STAGES[1:3],
                 "Guided walk and scatter", *STAGES[4:])


def layout(grid):
    header = (ROOT / "shaders" / "wob_layout.h").read_text(encoding="utf-8")
    constants = dict(re.findall(r"^#define WOB_(\w+) (\d+)$", header, re.MULTILINE))
    path_key = "PATHS_64" if grid >= 64 else "PATHS"
    pair_key = "PAIRS_256" if grid == 256 else "PAIRS"
    return tuple(int(constants[name]) for name in (pair_key, path_key, "DEPTH", "SEGMENTS"))


def relative_error(u, v, ref_u, ref_v):
    magnitude = np.hypot(np.linalg.norm(ref_u), np.linalg.norm(ref_v))
    if magnitude <= 1e-8:
        raise ValueError("The comparison requires a nonzero reference velocity field")
    return np.hypot(np.linalg.norm(u - ref_u), np.linalg.norm(v - ref_v)) / magnitude


def boundary_draws(depth, paths, rng, *, antithetic=False):
    if paths < 1:
        raise ValueError("At least one boundary path is required")
    if not antithetic:
        # Keep the same scrambled sequence across budgets, without submitting
        # any of the extra draws from the last power-of-two block to the GPU.
        block = 1 << (paths - 1).bit_length()
        return wob.sobol(depth + 1, block, rng)[:paths]
    if paths < 2:
        raise ValueError("Antithetic sampling requires at least two paths")
    # A reflected first angle has the same uniform marginal. Sharing the
    # origin and later coordinates correlates each pair without reweighting it.
    walks = np.repeat(wob.sobol(depth + 1, paths // 2, rng), 2, axis=0)
    walks[1::2, 1] = 1 - walks[1::2, 1]
    return walks


def run_gpu(args, input_path, output_path, seed, u, v, n, pairs, paths, depth, *,
            total_only=False, guide=None, cleanup_sweeps=0, antithetic=False, live_timing=False):
    rng = np.random.default_rng(seed)
    # Match the consumption order of the CPU estimator. The GPU gets raw unit-square draws.
    interior = wob.sobol(2, pairs, rng)
    walks = boundary_draws(depth, paths, rng, antithetic=antithetic)
    wall = wob.sobol(2, pairs, rng)
    draws = np.concatenate((interior.ravel(), wall.ravel(), walks.ravel())).astype("<f4")
    np.minimum(draws, np.nextafter(np.float32(1), np.float32(0)), out=draws)
    with input_path.open("wb") as file:
        np.asarray(u, dtype="<f4").tofile(file)
        np.asarray(v, dtype="<f4").tofile(file)
        draws.tofile(file)

    command = [str(args.executable), "--wob-check", str(input_path), str(output_path),
               "--wob-grid", str(n), "--wob-warmup", str(args.warmup), "--wob-repeats", str(args.repeats),
               "--wob-paths", str(paths)]
    if live_timing:
        command.append("--wob-live-timing")
    elif total_only:
        command.append("--wob-total-only")
    if args.guided:
        command.extend(("--solver", "wob-guided"))
    if guide is not None:
        command.extend(("--wob-guide", *map(str, guide)))
    if cleanup_sweeps:
        command.extend(("--wob-cleanup-sweeps", str(cleanup_sweeps)))
    if args.validation:
        command.append("--validation")
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise RuntimeError(f"Vulkan check failed for seed {seed}\n{result.stdout}{result.stderr}")
    if args.validation and "Vulkan validation: no errors" not in result.stdout:
        raise RuntimeError(f"Vulkan validation did not complete\n{result.stdout}{result.stderr}")
    device = next((line for line in result.stdout.splitlines() if line.startswith("GPU:")), "")
    with output_path.open("rb") as file:
        out_u = np.fromfile(file, dtype="<f4", count=u.size).reshape(u.shape)
        out_v = np.fromfile(file, dtype="<f4", count=v.size).reshape(v.shape)
        columns = 1 if total_only or live_timing else len(GUIDED_STAGES if args.guided else STAGES) + bool(cleanup_sweeps)
        times = np.fromfile(file, dtype="<f8").reshape(args.repeats, columns)
    if not (np.isfinite(out_u).all() and np.isfinite(out_v).all() and np.isfinite(times).all()):
        raise RuntimeError(f"Non-finite GPU output at seed {seed}")
    if np.any(times < 0) or np.any(times[:, -1] <= 0):
        raise RuntimeError(f"Invalid GPU timestamps at seed {seed}")
    if not (total_only or live_timing):
        np.testing.assert_allclose(times[:, :-1].sum(axis=1), times[:, -1], rtol=1e-12, atol=1e-12)
    return device, out_u, out_v, times


def check_jacobi(args, input_path, output_path, input_u, input_v, ref_u, ref_v):
    with input_path.open("wb") as file:
        input_u.tofile(file)
        input_v.tofile(file)
    command = [str(args.executable), "--jacobi-check", str(output_path), "--jacobi-input", str(input_path),
               "--iterations", str(args.jacobi_iterations)]
    if args.validation:
        command.append("--validation")
    subprocess.run(command, check=True, capture_output=True, text=True)
    capture = np.fromfile(output_path, dtype="<f4")
    before_u, before_v, u, v = np.split(capture, 4)
    np.testing.assert_array_equal(before_u.reshape(input_u.shape), input_u)
    np.testing.assert_array_equal(before_v.reshape(input_v.shape), input_v)
    u = u.reshape(input_u.shape).astype(float)
    v = v.reshape(input_v.shape).astype(float)
    if not (np.isfinite(u).all() and np.isfinite(v).all()) or wall_normal_max(u, v) != 0:
        raise RuntimeError("Invalid Jacobi velocity capture")
    error = relative_error(u, v, ref_u, ref_v)
    print(f"  Jacobi ({args.jacobi_iterations} iterations) vs sparse: {error:.5%}"
          f" | GPU RMS divergence after: {rms(divergence(u, v)):.6g}")
    return error < args.max_error


def compare(args):
    pairs, paths, depth, segments = layout(args.grid)
    n = args.grid
    method = "Guided walk-on-boundary" if args.guided else "Walk-on-boundary"
    print(f"{method} | {n}x{n} | {pairs} volume pairs per integral | {paths} paths"
          f" | {depth} hops | {segments} wall segments")
    print(f"GPU timing: {args.warmup} warmups + {args.repeats} timed runs per case and seed")
    if args.validation:
        print("Vulkan validation enabled")
    device_name = None
    failed = False
    with tempfile.TemporaryDirectory(prefix="ink-flow-wob-") as directory:
        input_path = Path(directory) / "input.bin"
        output_path = Path(directory) / "output.bin"
        for case, raw_u, raw_v, _ in projection_cases(n):
            if args.case and case != args.case:
                continue
            sealed_u, sealed_v = closed_wall_velocity(raw_u, raw_v)
            ref_u, ref_v, _ = project(raw_u, raw_v)
            input_u = sealed_u.astype("<f4")
            input_v = sealed_v.astype("<f4")
            before = rms(divergence(input_u.astype(float), input_v.astype(float)))
            errors, timings = [], []
            for seed in args.seeds:
                device, u, v, ms = run_gpu(args, input_path, output_path, seed, raw_u, raw_v, n, pairs, paths, depth)
                if device_name is None:
                    device_name = device
                    print(device_name)
                elif device_name != device:
                    raise RuntimeError("Vulkan device changed during the comparison")
                cpu_u, cpu_v = wob.project(raw_u, raw_v, pairs, paths, depth, np.random.default_rng(seed),
                                           wall_segments=segments, guided=args.guided)
                cpu_error = relative_error(cpu_u, cpu_v, ref_u, ref_v)
                gpu_error = relative_error(u, v, ref_u, ref_v)
                paired_error = relative_error(u, v, cpu_u, cpu_v)
                after = rms(divergence(u.astype(float), v.astype(float)))
                errors.append((cpu_error, gpu_error, paired_error, after))
                timings.append(ms)
                if wall_normal_max(u, v) != 0:
                    raise RuntimeError(f"{case} seed {seed} has nonzero wall-normal velocity")
                if case == "vortex":
                    np.testing.assert_array_equal(u, input_u)
                    np.testing.assert_array_equal(v, input_v)
                if max(cpu_error, gpu_error, paired_error) >= args.max_error:
                    print(f"FAIL: {case} seed {seed} exceeds the strict {args.max_error:.2%} limit")
                    failed = True

            values = np.asarray(errors)
            print(f"\n{case}")
            for column, label in enumerate(("CPU vs sparse", "GPU vs sparse", "GPU vs CPU")):
                worst = np.argmax(values[:, column])
                print(f"  {label}: mean {values[:, column].mean():.5%}, "
                      f"worst {values[worst, column]:.5%} (seed {args.seeds[worst]})")
            print(f"  GPU RMS divergence: {before:.6g} -> {values[:, -1].mean():.6g} | max wall normal 0")
            if rms(divergence(sealed_u, sealed_v)) > 1e-8:
                reduction = 1 - values[:, -1] / before
                print(f"  GPU RMS reduction: mean {reduction.mean():.4%}, worst {reduction.min():.4%}")
            if args.jacobi_iterations and not check_jacobi(args, input_path, output_path, input_u, input_v, ref_u, ref_v):
                print(f"FAIL: {case} Jacobi exceeds the strict {args.max_error:.2%} limit")
                failed = True
            ms = np.concatenate(timings)
            print("  GPU milliseconds (median / p95)")
            stages = GUIDED_STAGES if args.guided else STAGES
            for label, median, p95 in zip(stages, np.median(ms, axis=0), np.percentile(ms, 95, axis=0)):
                print(f"    {label:<21} {median:9.5f} / {p95:.5f}")
    return not failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=ROOT / "build" / "release" / "ink_flow.exe")
    parser.add_argument("--case", choices=("manufactured", "vortex", "near-wall"))
    parser.add_argument("--grid", type=int, choices=(32, 64), default=32)
    parser.add_argument("--guided", action="store_true", help="Run Method C on both CPU and Vulkan")
    parser.add_argument("--jacobi-iterations", type=int, help="Also validate Jacobi on the same 64x64 inputs")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--max-error", type=float, default=0.10)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    args.executable = args.executable.resolve()
    if not args.executable.is_file():
        parser.error("Build the Vulkan executable first or pass --executable")
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct nonnegative integers")
    if not (1 <= args.warmup <= 1000 and 1 <= args.repeats <= 1000):
        parser.error("Warmups and repeats must be between 1 and 1000")
    if not 0 < args.max_error <= 1:
        parser.error("--max-error must be in (0, 1]")
    if args.jacobi_iterations is not None and (args.grid != 64 or not 1 <= args.jacobi_iterations <= 2000):
        parser.error("--jacobi-iterations requires grid 64 and a count from 1 to 2000")
    raise SystemExit(0 if compare(args) else 1)
