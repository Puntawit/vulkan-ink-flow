"""Screen and time Method C guide settings on the 64x64 Vulkan fixtures."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from gpu_matched_accuracy import (GRID, PAIRS, STANDARD_PATHS, DEPTH, JACOBI_BATCH_SEEDS,
                                  SEEDS, describe, jacobi, metrics, summarize)
from gpu_wob import ROOT, run_gpu
from mac import closed_wall_velocity, project, projection_cases


class Guide(NamedTuple):
    grid: int
    sweeps: int
    bins: int
    strength: int

    def __str__(self):
        return ",".join(map(str, self))


DEFAULT = Guide(16, 16, 8, 50)
SCREEN_GUIDES = (
    DEFAULT, Guide(8, 16, 8, 50), Guide(32, 16, 8, 50),
    Guide(16, 4, 8, 50), Guide(16, 8, 8, 50), Guide(16, 32, 8, 50),
    Guide(16, 16, 4, 50), Guide(16, 16, 16, 50),
    Guide(16, 16, 8, 10), Guide(16, 16, 8, 25), Guide(16, 16, 8, 75),
)
SCREEN_SEEDS = (0, 1, 2, 3, 6, 8)
HOLDOUT_SEEDS = range(10, 20)
A_ROUNDS = {"manufactured": 680, "near-wall": 830}


class Budget(NamedTuple):
    paths: int
    guide: Guide | None

    def __str__(self):
        return f"B ({self.paths:,})" if self.guide is None else f"C ({self.paths:,}; {self.guide})"


def parse_guide(value):
    try:
        guide = Guide(*map(int, value.split(",")))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("Expected GRID,SWEEPS,BINS,STRENGTH") from exc
    if guide.grid not in (8, 16, 32) or guide.bins not in (4, 8, 16) or not (
            1 <= guide.sweeps <= 64 and 1 <= guide.strength <= 99):
        raise argparse.ArgumentTypeError("Expected grid 8/16/32, 1-64 sweeps, 4/8/16 bins, and strength 1-99")
    return guide


def parse_budget(value):
    try:
        paths, guide = value.split(":", 1)
        paths = int(paths)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected PATHS:GRID,SWEEPS,BINS,STRENGTH") from exc
    if paths < 1 or paths & (paths - 1) or paths > 65536:
        raise argparse.ArgumentTypeError("Path count must be a power of two up to 65536")
    return Budget(paths, parse_guide(guide))


class Experiment:
    def __init__(self, args, directory):
        self.args = args
        self.input = directory / "input.bin"
        self.output = directory / "output.bin"
        self.device = None
        self.fixtures = {}
        for case, raw_u, raw_v, _ in projection_cases(GRID):
            if case in A_ROUNDS:
                u, v = (field.astype("<f4") for field in closed_wall_velocity(raw_u, raw_v))
                self.fixtures[case] = u, v, project(u, v)[:2]

    def result(self, device, u, v, times, reference):
        if not device:
            raise RuntimeError("Benchmark did not report a Vulkan device")
        if self.device is None:
            self.device = device
            print(device)
        if self.device != device:
            raise RuntimeError("Vulkan device changed during the comparison")
        return *metrics(u, v, reference), times

    def wob(self, case, budget, seed, *, timing=False, validation=False, implicit_guide=False,
            cleanup_sweeps=0, antithetic=False):
        u, v, reference = self.fixtures[case]
        args = SimpleNamespace(executable=self.args.executable, guided=budget.guide is not None,
                               warmup=self.args.warmup if timing else 1,
                               repeats=self.args.repeats if timing else 2, validation=validation)
        capture = run_gpu(args, self.input, self.output, seed, u, v, GRID, PAIRS, budget.paths, DEPTH,
                          total_only=True, guide=None if implicit_guide else budget.guide,
                          cleanup_sweeps=cleanup_sweeps, antithetic=antithetic)
        return self.result(*capture, reference)

    def a(self, case):
        u, v, reference = self.fixtures[case]
        capture = jacobi(self.args.executable, self.input, self.output, u, v, A_ROUNDS[case],
                         warmup=self.args.warmup, repeats=self.args.repeats)
        return self.result(*capture, reference)

    def targets(self):
        targets = {case: max(self.wob(case, Budget(STANDARD_PATHS, None), seed)[0] for seed in SEEDS)
                   for case in self.fixtures}
        for case, target in targets.items():
            print(f"{case}: standard B cap {target:.9%}")
        return targets


def screen(experiment, guides, targets):
    print(f"Screen at {STANDARD_PATHS:,} paths on seeds {SCREEN_SEEDS}")
    for guide in guides:
        budget = Budget(STANDARD_PATHS, guide)
        for case, cap in targets.items():
            trials = [experiment.wob(case, budget, seed) for seed in SCREEN_SEEDS]
            passed = sum(error <= cap for error, _, _ in trials)
            error, divergence, *_ = summarize(trials)
            print(f"{case:12} {guide!s:12}  pass {passed}/{len(trials)}  "
                  f"worst error {error:.5%}  worst RMS div {divergence:.7g}")


def finalists(experiment, budgets):
    rng = np.random.default_rng(8419)
    rows = {}
    targets = {}
    for case in experiment.fixtures:
        a_trials = []
        wob_trials = {budget: [] for budget in budgets}
        for seed in SEEDS:
            batch = list(budgets)
            if seed in JACOBI_BATCH_SEEDS:
                batch.append(None)
            rng.shuffle(batch)
            for budget in batch:
                if budget is None:
                    a_trials.append(experiment.a(case))
                else:
                    wob_trials[budget].append(experiment.wob(case, budget, seed, timing=True))
            print(f"{case}: timed seed group {seed + 1}/{len(SEEDS)}")
        rows[case] = {budget: summarize(samples) for budget, samples in wob_trials.items()}
        # Lock to the standard B batch in this experiment. Linked-bin sums can
        # vary by roundoff across separate captures because atomic order can differ.
        standard_b = Budget(STANDARD_PATHS, None)
        cap = targets[case] = rows[case][standard_b][0]
        print(f"{case} target {cap:.9%}")
        a = summarize(a_trials)
        if a[0] > cap:
            raise RuntimeError(f"{A_ROUNDS[case]} Jacobi rounds exceeded the locked cap for {case}")
        describe(f"  A ({A_ROUNDS[case]} rounds)", a)
        b_times = wob_trials[standard_b]
        for budget, result in rows[case].items():
            describe(f"  {'PASS' if result[0] <= cap else 'FAIL'} {budget}", result)
            if budget.guide is not None and result[0] <= cap:
                deltas = [np.median(c[2]) / np.median(b[2]) - 1
                          for c, b in zip(wob_trials[budget], b_times, strict=True)]
                print(f"    paired median delta vs standard B {np.median(deltas):+.2%} "
                      f"(range {min(deltas):+.2%} to {max(deltas):+.2%})")

    eligible = [budget for budget in budgets if budget.guide is not None and
                all(rows[case][budget][0] <= cap for case, cap in targets.items())]
    ranked = sorted(eligible, key=lambda budget: np.mean([result[budget][2] for result in rows.values()]))
    print("C configurations passing both caps, sorted by mean of fixture medians")
    for budget in ranked:
        print(f"  {budget}")


def holdout(experiment, budgets, targets):
    print(f"Holdout seeds {HOLDOUT_SEEDS.start} to {HOLDOUT_SEEDS.stop - 1}")
    for case, cap in targets.items():
        for budget in budgets:
            trials = [experiment.wob(case, budget, seed) for seed in HOLDOUT_SEEDS]
            passed = sum(error <= cap for error, _, _ in trials)
            error, divergence, *_ = summarize(trials)
            print(f"{case} {budget}: {passed}/{len(trials)} pass training cap, "
                  f"worst error {error:.6%}, worst RMS div {divergence:.7g}")


def validate(experiment, guides):
    for case in experiment.fixtures:
        settings = Budget(STANDARD_PATHS, DEFAULT)
        implicit = experiment.wob(case, settings, 0, validation=True, implicit_guide=True)
        explicit = experiment.wob(case, settings, 0, validation=True)
        np.testing.assert_allclose(explicit[:2], implicit[:2], rtol=1e-5, atol=1e-7)
        for guide in guides:
            experiment.wob(case, Budget(STANDARD_PATHS, guide), 0, validation=True)
    print("Synchronization validation passed; implicit and explicit defaults agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "final", "holdout", "validate"))
    parser.add_argument("--candidate", type=parse_guide, action="append",
                        metavar="GRID,SWEEPS,BINS,STRENGTH")
    parser.add_argument("--candidate-at", type=parse_budget, action="append",
                        metavar="PATHS:GRID,SWEEPS,BINS,STRENGTH")
    parser.add_argument("--paths", type=int, nargs="+", default=(16384, 32768))
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=150)
    parser.add_argument("--executable", type=Path, default=ROOT / "build" / "release" / "ink_flow.exe")
    args = parser.parse_args()
    args.executable = args.executable.resolve()
    if not args.executable.is_file() or not (1 <= args.warmup <= 1000 and 1 <= args.repeats <= 1000):
        parser.error("Build the executable first and use 1-1000 warmups and repeats")
    if any(paths < 1 or paths & (paths - 1) or paths > 65536 for paths in args.paths):
        parser.error("--paths requires powers of two up to 65536")
    with TemporaryDirectory(prefix="ink-flow-guide-tuning-") as directory:
        experiment = Experiment(args, Path(directory))
        if args.stage == "validate":
            validate(experiment, args.candidate or (Guide(8, 4, 4, 25), Guide(32, 32, 16, 75)))
        else:
            if args.stage == "screen":
                screen(experiment, args.candidate or SCREEN_GUIDES, experiment.targets())
            else:
                paths = dict.fromkeys((STANDARD_PATHS, *args.paths))
                guides = dict.fromkeys((None, DEFAULT, *(args.candidate or ())))
                budgets = list(dict.fromkeys([Budget(path, guide) for path in paths for guide in guides]
                                             + (args.candidate_at or [])))
                if args.stage == "final":
                    finalists(experiment, budgets)
                else:
                    holdout(experiment, budgets, experiment.targets())
