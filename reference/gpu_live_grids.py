"""Measure the live comparison solvers on fixed sealed inputs, without rendering."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gpu_matched_accuracy import fewest_rounds, jacobi, metrics
from gpu_wob import ROOT, layout, run_gpu
from mac import closed_wall_velocity, project, projection_cases


CASES = ("manufactured", "near-wall")
JACOBI_ITERATIONS = 640
MAX_CAPTURE_ITERATIONS = 32768
HYBRID_PATHS = 8192
HYBRID_SWEEPS = 28


@dataclass
class Trial:
    grid: int
    case: str
    method: str
    seed: int
    error: float
    rms: float
    gpu_ms: np.ndarray


def match_wob(run_trial, seeds, grid, case):
    caps = {method: max(run_trial(method, seed, 0, 1, 1).error for seed in seeds)
            for method in ("B", "Hybrid")}
    probes = {}

    def error(rounds):
        if rounds not in probes:
            trial = run_trial("A", -1, rounds, 0, 0)
            probes[rounds] = trial.error, trial.rms
        return probes[rounds][0]

    limit = MAX_CAPTURE_ITERATIONS if grid > 64 else 2000
    upper = 2000
    while upper < limit and error(upper) > min(caps.values()):
        upper = min(2 * upper, limit)

    matches = {}
    for baseline, cap in caps.items():
        rounds = fewest_rounds(error, cap, upper=upper)
        previous = error(rounds - 1) if rounds > 1 else None
        matches[baseline] = {"calibrated_cap": cap, "iterations": rounds,
                             "error": error(rounds), "previous_error": previous}
        previous_label = f"{previous:.9%}" if previous is not None else "n/a"
        print(f"{grid} {case} | {baseline} cap {cap:.9%} | A {rounds} sweeps"
              f" -> {error(rounds):.9%} | previous {previous_label}", flush=True)
    return matches, probes


def measure(args, work):
    input_path, output_path = work / "input.bin", work / "output.bin"
    device = None
    match_results = []
    for grid in args.grid:
        pairs, paths, depth, segments = layout(grid)
        jacobi_label = "matched Jacobi" if args.match_wob else f"A {JACOBI_ITERATIONS} iterations"
        print(f"{grid}x{grid} | {jacobi_label} | B {paths} paths"
              f" | Hybrid {HYBRID_PATHS} paths + {HYBRID_SWEEPS} sweeps"
              f" | {pairs} volume pairs, {depth} hops, {segments} wall segments", flush=True)
        for case, raw_u, raw_v, _ in projection_cases(grid):
            if case not in args.case:
                continue
            u, v = (face.astype("<f4") for face in closed_wall_velocity(raw_u, raw_v))
            reference = project(u, v)[:2]

            def run_trial(method, seed, rounds, warmup, repeats):
                nonlocal device
                if rounds:
                    result = jacobi(args.executable, input_path, output_path, u, v, rounds, warmup=warmup,
                                    repeats=repeats, validation=args.validation)
                else:
                    hybrid = method == "Hybrid"
                    options = argparse.Namespace(executable=args.executable, guided=False, warmup=warmup,
                                                 repeats=repeats, validation=args.validation)
                    result = run_gpu(options, input_path, output_path, seed, u, v, grid, pairs,
                                     HYBRID_PATHS if hybrid else paths, depth, live_timing=True,
                                     cleanup_sweeps=HYBRID_SWEEPS if hybrid else 0)
                actual_device, out_u, out_v, ticks = result
                if device is None:
                    device = actual_device
                    print(device, flush=True)
                if not device.startswith("GPU: ") or actual_device != device:
                    raise RuntimeError("The Vulkan device was missing or changed during the comparison")
                error, div = metrics(out_u, out_v, reference)
                return Trial(grid, case, method, seed, error, div, ticks.ravel())

            configs = {"A": JACOBI_ITERATIONS, "B": 0, "Hybrid": 0}
            if args.match_wob:
                matches, probes = match_wob(run_trial, args.seeds, grid, case)
                configs = {"A@B": matches["B"]["iterations"], "B": 0, "Hybrid": 0,
                           "A@Hybrid": matches["Hybrid"]["iterations"]}
            methods = tuple(configs)
            worst = defaultdict(float)
            for batch, seed in enumerate(args.seeds):
                start = (batch + CASES.index(case)) % len(methods)
                for method in methods[start:] + methods[:start]:
                    trial = run_trial(method, seed, configs[method], args.warmup, args.repeats)
                    worst[method] = max(worst[method], trial.error)
                    yield trial
            if args.match_wob:
                for baseline, match in matches.items():
                    cap = worst[baseline]
                    match["timed_cap"] = cap
                    if worst["A@" + baseline] > cap or (
                        match["previous_error"] is not None and match["previous_error"] <= cap
                    ):
                        raise RuntimeError(f"{grid} {case}: timed {baseline} cap shifted outside the verified A bracket")
                match_results.append({"grid": grid, "fixture": case, "matches": matches,
                                      "jacobi_probes_error_rms": probes})
                (args.output / "matches.json").write_text(json.dumps(match_results, indent=2) + "\n",
                                                         encoding="utf-8")


def write_results(args, trials):
    args.output.mkdir(parents=True, exist_ok=True)
    with ((args.output / "quality.csv").open("w", newline="") as quality,
          (args.output / "timings.csv").open("w", newline="") as timings,
          (args.output / "summary.csv").open("w", newline="") as summary):
        qualities, times, summaries = map(csv.writer, (quality, timings, summary))
        qualities.writerow(("grid", "fixture", "method", "seed", "relative_velocity_l2_error", "rms_divergence"))
        times.writerow(("grid", "fixture", "method", "seed", "sample", "projection_gpu_ms"))
        summaries.writerow(("grid", "fixture", "method", "mean_relative_velocity_l2_error",
                            "worst_relative_velocity_l2_error", "worst_rms_divergence",
                            "median_gpu_ms", "p95_gpu_ms", "batches", "measurements"))
        grouped = defaultdict(list)
        for trial in trials:
            key = trial.grid, trial.case, trial.method
            qualities.writerow((*key, trial.seed, trial.error, trial.rms))
            times.writerows((*key, trial.seed, i, ms) for i, ms in enumerate(trial.gpu_ms))
            grouped[key].append(trial)
            if len(grouped[key]) < len(args.seeds):
                continue
            batch = grouped.pop(key)
            errors = [row.error for row in batch]
            worst_rms = max(row.rms for row in batch)
            samples = np.concatenate([row.gpu_ms for row in batch])
            median, p95 = np.percentile(samples, [50, 95])
            summaries.writerow((*key, np.mean(errors), max(errors), worst_rms, median, p95, len(batch), len(samples)))
            print(f"{trial.grid:3} {trial.case:12} {trial.method:6} | error mean/worst {np.mean(errors):.6%}"
                  f" / {max(errors):.6%} | RMS max {worst_rms:.8g} | GPU {median:.5f} / {p95:.5f} ms", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=ROOT / "build/release/ink_flow.exe")
    parser.add_argument("--grid", nargs="+", type=int, choices=(64, 128, 256), default=[64, 128, 256])
    parser.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--match-wob", action="store_true", help="Match Jacobi separately to B and Hybrid worst errors")
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / "build" / ("live-grid-matched" if args.match_wob else "live-grid-benchmark")
    args.executable = args.executable.resolve()
    if not args.executable.is_file():
        parser.error("Build the Vulkan executable first or pass --executable")
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct nonnegative integers")
    if len(set(args.grid)) != len(args.grid):
        parser.error("--grid values must be distinct")
    if not (1 <= args.warmup <= 1000 and 1 <= args.repeats <= 1000):
        parser.error("Warmups and repeats must be between 1 and 1000")
    print(f"Seeds {args.seeds} | {args.warmup} warmups + {args.repeats} timed projections per seed"
          f" | validation {'on' if args.validation else 'off'}", flush=True)
    with TemporaryDirectory(prefix="ink-live-grids-") as directory:
        write_results(args, measure(args, Path(directory)))
