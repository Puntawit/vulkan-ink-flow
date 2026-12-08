"""Compare WOB residual cleanup and paired first-hop sampling on Vulkan."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from gpu_matched_accuracy import (DEPTH, GRID, JACOBI_BATCH_SEEDS, PAIRS, SEEDS, STANDARD_PATHS,
                                  describe, jacobi, summarize)
from gpu_tune_wob import A_ROUNDS, DEFAULT, HOLDOUT_SEEDS, SCREEN_SEEDS, Experiment, Guide
from gpu_wob import ROOT, boundary_draws, run_gpu
from mac import closed_wall_velocity, projection_cases


class Variant(NamedTuple):
    paths: int
    guide: Guide | None = None
    sweeps: int = 0
    paired: bool = False

    def __str__(self):
        if self.guide is not None:
            return f"C guided ({self.paths:,}; {self.guide})"
        label = "Antithetic" if self.paired else "WOB"
        if self.sweeps:
            label += f" + {self.sweeps} cleanup sweeps"
        return f"{label} ({self.paths:,})"


STANDARD_B = Variant(STANDARD_PATHS)
CONTROL = (STANDARD_B, Variant(32768, DEFAULT), Variant(STANDARD_PATHS, Guide(32, 4, 8, 10)))
SCREEN = tuple(Variant(paths, sweeps=sweeps) for paths in (8192, STANDARD_PATHS)
               for sweeps in (1, 2, 4, 8, 16)) + tuple(
                   Variant(paths, paired=True) for paths in (8192, STANDARD_PATHS, 32768))


def parse_variant(value):
    try:
        paths, sampling = value.split(":", 1)
        paths = int(paths)
        if sampling == "antithetic":
            variant = Variant(paths, paired=True)
        else:
            variant = Variant(paths, sweeps=int(sampling))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected PATHS:SWEEPS or PATHS:antithetic") from exc
    if paths < 2 or paths > 65536 or paths & (paths - 1) or not 0 <= variant.sweeps <= 32:
        raise argparse.ArgumentTypeError("Use a power-of-two path count 2-65536 and 0-32 sweeps")
    return variant


def sample(experiment, case, variant, seed, *, timing=False, validation=False):
    return experiment.wob(case, variant, seed, timing=timing, validation=validation,
                          cleanup_sweeps=variant.sweeps, antithetic=variant.paired)


def accuracy(experiment, variants, seeds, targets):
    print(f"Accuracy seeds {tuple(seeds)}")
    for case, cap in targets.items():
        for variant in variants:
            trials = [sample(experiment, case, variant, seed) for seed in seeds]
            error, div, *_ = summarize(trials)
            passed = sum(trial[0] <= cap for trial in trials)
            print(f"{case:12} {variant}: {passed}/{len(seeds)} pass, worst error={error:.6%}, "
                  f"worst RMS div={div:.8g}")


def timing(experiment, variants):
    rng = np.random.default_rng(1703)
    passes_both = set(variants).difference(CONTROL)
    for case in experiment.fixtures:
        trials = {variant: [] for variant in variants}
        a_trials = []
        for seed in SEEDS:
            order = list(variants)
            if seed in JACOBI_BATCH_SEEDS:
                order.append(None)
            rng.shuffle(order)
            for variant in order:
                if variant is None:
                    a_trials.append(experiment.a(case))
                else:
                    trials[variant].append(sample(experiment, case, variant, seed, timing=True))
            print(f"{case}: timed group {seed + 1}/{len(SEEDS)}")
        a = summarize(a_trials)
        b = summarize(trials[STANDARD_B])
        print(f"{case} locked cap {b[0]:.9%}")
        if a[0] > b[0]:
            raise RuntimeError(f"A exceeded the cap on {case}")
        describe(f"  A ({A_ROUNDS[case]} rounds)", a)
        for variant, values in trials.items():
            result = summarize(values)
            qualifies = result[0] <= b[0]
            describe(f"  {'PASS' if qualifies else 'FAIL'} {variant}", result)
            if variant == STANDARD_B:
                continue
            paired = [np.median(other[2]) / np.median(base[2]) - 1
                      for other, base in zip(values, trials[STANDARD_B], strict=True)]
            print(f"    median time vs B {result[2] / b[2] - 1:+.2%}, vs A {result[2] / a[2] - 1:+.2%}, "
                  f"RMS div vs B {result[1] / b[1] - 1:+.2%}, "
                  f"paired B deltas {min(paired):+.2%} to {max(paired):+.2%}")
            if not (qualifies and result[2] < a[2] and result[1] < b[1]):
                passes_both.discard(variant)
    print("Variants passing both caps with median below A and worst RMS divergence below B:")
    for variant in variants:
        if variant in passes_both:
            print(f"  {variant}")
    if not passes_both:
        print("  None")


def validate(experiment, variants):
    paths = 64
    raw = boundary_draws(DEPTH, paths, np.random.default_rng(0), antithetic=True)
    np.testing.assert_array_equal(raw[::2, 0], raw[1::2, 0])
    np.testing.assert_array_equal(raw[::2, 1] + raw[1::2, 1], 1)
    np.testing.assert_array_equal(raw[::2, 2:], raw[1::2, 2:])

    args = SimpleNamespace(executable=experiment.args.executable, warmup=1, repeats=2,
                           validation=True, guided=False)
    for case, raw_u, raw_v, _ in projection_cases(GRID):
        u, v = (field.astype("<f4") for field in closed_wall_velocity(raw_u, raw_v))
        for variant in variants:
            device, out_u, out_v, _ = run_gpu(
                args, experiment.input, experiment.output, 0, u, v, GRID, PAIRS, variant.paths, DEPTH,
                cleanup_sweeps=variant.sweeps, antithetic=variant.paired)
            if case == "vortex":
                np.testing.assert_array_equal(out_u, u)
                np.testing.assert_array_equal(out_v, v)
                continue
            if variant.sweeps:
                _, base_u, base_v, _ = run_gpu(
                    args, experiment.input, experiment.output, 0, u, v, GRID, PAIRS, variant.paths, DEPTH,
                    antithetic=variant.paired)
                _, expected_u, expected_v, _ = jacobi(experiment.args.executable, experiment.input,
                    experiment.output, base_u, base_v, variant.sweeps, validation=True)
                np.testing.assert_allclose(out_u, expected_u, atol=3e-5, rtol=2e-6)
                np.testing.assert_allclose(out_v, expected_v, atol=3e-5, rtol=2e-6)
            experiment.result(device, out_u, out_v, [], experiment.fixtures[case][2])
    print("Synchronization validation, separate Jacobi agreement, sealed walls and vortex identity passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "final", "holdout", "validate"))
    parser.add_argument("--variant", type=parse_variant, action="append", metavar="PATHS:SWEEPS|antithetic")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=150)
    parser.add_argument("--executable", type=Path, default=ROOT / "build" / "release" / "ink_flow.exe")
    args = parser.parse_args()
    args.executable = args.executable.resolve()
    if not args.executable.is_file() or not (1 <= args.warmup <= 1000 and 1 <= args.repeats <= 1000):
        parser.error("Build the executable first and use 1-1000 warmups and repeats")
    if args.stage in ("final", "holdout") and not args.variant:
        parser.error("--variant is required for final and holdout stages")
    with TemporaryDirectory(prefix="ink-flow-wob-alternatives-") as directory:
        experiment = Experiment(args, Path(directory))
        if args.stage == "validate":
            validate(experiment, args.variant or (Variant(8192, sweeps=1), Variant(16384, sweeps=16),
                                                  Variant(16384, paired=True)))
        elif args.stage == "screen":
            accuracy(experiment, args.variant or SCREEN, SCREEN_SEEDS, experiment.targets())
        else:
            variants = list(dict.fromkeys((*CONTROL, *args.variant)))
            if args.stage == "final":
                timing(experiment, variants)
            else:
                accuracy(experiment, variants, HOLDOUT_SEEDS, experiment.targets())
