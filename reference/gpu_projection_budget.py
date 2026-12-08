"""Compare fixed-fixture Vulkan projection quality under a 1 ms GPU median budget."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from gpu_matched_accuracy import DEPTH, JACOBI_BATCH_SEEDS, SEEDS, jacobi, summarize
from gpu_tune_wob import Experiment
from gpu_wob import ROOT, boundary_draws
from gpu_wob_alternatives import Variant, parse_variant, sample


BUDGET_MS = 1.0
A_ITERATIONS = (600, 620, 640, 660, 680, 700, 720, 740, 760)
B_PATHS = (8192, 16384, 32768, 65536)
HYBRIDS = (Variant(8192, sweeps=24), Variant(8192, sweeps=28), Variant(8192, sweeps=32),
           Variant(16384, sweeps=16), Variant(16384, sweeps=24), Variant(16384, sweeps=32))


class Result(NamedTuple):
    error: float
    divergence: float
    median: float
    p95: float
    batch_min: float
    batch_max: float


def family(setting):
    if isinstance(setting, int):
        return "A"
    return "Hybrid" if setting.sweeps else "B"


def label(setting):
    if isinstance(setting, int):
        return f"A {setting} iterations"
    if setting.sweeps:
        return f"Hybrid {setting.paths:,} paths + {setting.sweeps} sweeps"
    return f"B {setting.paths:,} paths"


def run_jacobi(experiment, case, iterations):
    u, v, reference = experiment.fixtures[case]
    capture = jacobi(experiment.args.executable, experiment.input, experiment.output, u, v, iterations,
                     warmup=experiment.args.warmup, repeats=experiment.args.repeats)
    return experiment.result(*capture, reference)


def validate_wob(experiment, path_counts):
    for seed in (SEEDS.start, SEEDS.stop - 1):
        longest = boundary_draws(DEPTH, max(path_counts), np.random.default_rng(seed))
        for paths in path_counts:
            prefix = boundary_draws(DEPTH, paths, np.random.default_rng(seed))
            np.testing.assert_array_equal(prefix, longest[:paths])
    for case in experiment.fixtures:
        for paths in path_counts:
            sample(experiment, case, Variant(paths), SEEDS.start, validation=True)
            print(f"{case} {paths:,} paths: finite sealed output and Vulkan validation passed")


def measure(experiment, settings, output):
    rng = np.random.default_rng(9501)
    results = {}
    with (output / "batches.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("fixture", "configuration", "group", "velocity_l2_error", "rms_divergence", "median_ms"))
        for case in experiment.fixtures:
            batches = {setting: [] for setting in settings}
            for seed in SEEDS:
                group = [setting for setting in settings
                         if not isinstance(setting, int) or seed in JACOBI_BATCH_SEEDS]
                rng.shuffle(group)
                for setting in group:
                    trial = (run_jacobi(experiment, case, setting) if isinstance(setting, int) else
                             sample(experiment, case, setting, seed, timing=True))
                    batches[setting].append(trial)
                    error, divergence, times = trial
                    writer.writerow((case, label(setting), seed, error, divergence, np.median(times)))
                print(f"{case}: finished timing group {seed + 1}/{len(SEEDS)}")
            results[case] = {setting: Result(*summarize(trials)) for setting, trials in batches.items()}
            for setting, result in results[case].items():
                print(f"{case} {label(setting)}: {result.median:.6f}/{result.p95:.6f} ms, "
                      f"batch medians {result.batch_min:.6f} to {result.batch_max:.6f}, "
                      f"max error {result.error:.6%}, max RMS divergence {result.divergence:.8g}")
    return results


def report(results, settings, output):
    eligible = {setting for setting in settings
                if all(rows[setting].median <= BUDGET_MS for rows in results.values())}
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("fixture", "configuration", "velocity_l2_error", "rms_divergence",
                         "median_ms", "p95_ms", "batch_min_ms", "batch_max_ms", "within_budget_both"))
        for case, rows in results.items():
            for setting, result in rows.items():
                writer.writerow((case, label(setting), *result, setting in eligible))

    def quality(setting):
        return [value for rows in results.values() for value in rows[setting][:2]]

    print("Shared configurations at or below 1.000 ms on both fixtures")
    for method in ("A", "B", "Hybrid"):
        candidates = [setting for setting in settings if family(setting) == method and setting in eligible]
        frontier = []
        for setting in candidates:
            values = quality(setting)
            if not any(all(a <= b for a, b in zip(quality(other), values, strict=True)) and
                       any(a < b for a, b in zip(quality(other), values, strict=True)) for other in candidates):
                frontier.append(label(setting))
        print(f"{method}: {'; '.join(frontier) if frontier else 'none'} on the measured quality frontier")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jacobi", type=int, nargs="+", default=A_ITERATIONS)
    parser.add_argument("--wob", type=int, nargs="+", default=B_PATHS)
    parser.add_argument("--hybrid", nargs="+", type=parse_variant, default=HYBRIDS, metavar="PATHS:SWEEPS")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=150)
    parser.add_argument("--validate-wob", action="store_true",
                        help="Check Sobol prefixes and smoke-test --wob counts with Vulkan validation")
    parser.add_argument("--executable", type=Path, default=ROOT / "build" / "release" / "ink_flow.exe")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "projection-budget")
    args = parser.parse_args()
    args.executable = args.executable.resolve()
    if not args.executable.is_file() or not (1 <= args.warmup <= 1000 and 1 <= args.repeats <= 1000):
        parser.error("Build the executable first and use 1-1000 warmups and repeats")
    if any(not 1 <= iterations <= 2000 for iterations in args.jacobi):
        parser.error("--jacobi requires 1-2000 iterations")
    if any(not 1 <= paths <= 65536 for paths in args.wob):
        parser.error("--wob requires path counts from 1 to 65536")
    if any(variant.paired or not variant.sweeps for variant in args.hybrid):
        parser.error("--hybrid requires uniform WOB with at least one cleanup sweep")

    settings = list(dict.fromkeys((*args.jacobi, *(Variant(paths) for paths in args.wob), *args.hybrid)))
    with TemporaryDirectory(prefix="ink-flow-budget-") as directory:
        experiment = Experiment(args, Path(directory))
        if args.validate_wob:
            validate_wob(experiment, args.wob)
        else:
            print(f"{args.warmup} warmups and {args.repeats} timed projections per batch, "
                  f"Sobol seeds {SEEDS.start}-{SEEDS.stop - 1}, {len(JACOBI_BATCH_SEEDS)} batches per A setting")
            args.output.mkdir(parents=True, exist_ok=True)
            results = measure(experiment, settings, args.output)
            report(results, settings, args.output)
