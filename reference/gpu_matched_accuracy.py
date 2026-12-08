"""Compare headless Vulkan projection solvers at shared velocity-error caps."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from gpu_wob import ROOT, layout, relative_error, run_gpu
from mac import closed_wall_velocity, divergence, project, projection_cases, rms, wall_normal_max


GRID = 64
PAIRS, STANDARD_PATHS, DEPTH, SEGMENTS = layout(GRID)
PATH_BUDGETS = (2048, 4096, 8192, 16384, 32768, 65536)
CAPS = (0.04, 0.05, 0.07, 0.10)
SEEDS = range(10)
JACOBI_BATCH_SEEDS = (0, 3, 6, 9)


def jacobi(executable, input_path, output_path, u, v, iterations, *, warmup=0, repeats=0, validation=False):
    with input_path.open("wb") as file:
        u.tofile(file)
        v.tofile(file)
    cmd = [str(executable), "--jacobi-check", str(output_path), "--jacobi-input", str(input_path),
           "--iterations", str(iterations)]
    if u.shape[0] != GRID:
        cmd.extend(("--grid", str(u.shape[0])))
    if repeats:
        cmd.extend(("--jacobi-repeats", str(repeats)))
    if warmup:
        cmd.extend(("--jacobi-warmup", str(warmup)))
    if validation:
        cmd.append("--validation")
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode or (validation and "Vulkan validation: no errors" not in result.stdout):
        raise RuntimeError(f"Jacobi capture failed at {iterations} rounds\n{result.stdout}{result.stderr}")
    device = next(line for line in result.stdout.splitlines() if line.startswith("GPU:"))
    with output_path.open("rb") as file:
        fields = np.fromfile(file, dtype="<f4", count=2 * (u.size + v.size))
        timings = np.fromfile(file, dtype="<f8")
    before_u, before_v, out_u, out_v = np.split(fields, np.cumsum((u.size, v.size, u.size)))
    np.testing.assert_array_equal(before_u.reshape(u.shape), u)
    np.testing.assert_array_equal(before_v.reshape(v.shape), v)
    if len(timings) != repeats or not np.isfinite(timings).all() or np.any(timings <= 0):
        raise RuntimeError("Invalid Jacobi timestamp capture")
    return device, out_u.reshape(u.shape), out_v.reshape(v.shape), timings


def metrics(u, v, reference):
    if not (np.isfinite(u).all() and np.isfinite(v).all()) or wall_normal_max(u, v) != 0:
        raise RuntimeError("Projection produced nonfinite output or nonzero wall-normal velocities")
    u, v = u.astype(float), v.astype(float)
    return relative_error(u, v, *reference), rms(divergence(u, v))


def fewest_rounds(error, cap, *, upper=2000):
    low, high = 0, upper
    if error(high) > cap:
        raise RuntimeError(f"Jacobi did not reach {cap:.8%} within {upper} rounds")
    while high - low > 1:
        middle = (low + high) // 2
        if error(middle) <= cap:
            high = middle
        else:
            low = middle
    if high > 1 and error(high - 1) <= cap:
        raise RuntimeError("Adjacent Jacobi round count unexpectedly passed")
    return high


def summarize(trials):
    errors, divergence_rms, timings = zip(*trials)
    samples = np.concatenate(timings, axis=None)
    medians = [np.median(batch) for batch in timings]
    return max(errors), max(divergence_rms), np.median(samples), np.percentile(samples, 95), min(medians), max(medians)


def describe(label, results):
    error, div, median, p95, low, high = results[:6]
    print(f"{label}: err={error:.6%}, RMS div={div:.7g}, median/p95={median:.5f}/{p95:.5f} ms, "
          f"batch medians {low:.5f} to {high:.5f} ms")


def compare(args, directory):
    input_path = directory / "input.bin"
    output_path = directory / "output.bin"
    device_name = None
    fixtures = {}
    budgets = {name: {} for name in ("manufactured", "near-wall")}
    standard_rounds = {}
    wob_methods = ("B", "C") if args.include_guided else ("B",)

    def check_device(device):
        nonlocal device_name
        if device_name is None:
            device_name = device
            print(device)
        if device_name != device:
            raise RuntimeError("Vulkan device changed during the comparison")

    for case, raw_u, raw_v, _ in projection_cases(GRID):
        if case == "vortex":
            continue
        u, v = (field.astype("<f4") for field in closed_wall_velocity(raw_u, raw_v))
        ref_u, ref_v, _ = project(u, v)
        fixtures[case] = u, v, (ref_u, ref_v)

    def run_a(case, rounds, *, timing=False, validation=False):
        u, v, reference = fixtures[case]
        warmup = args.warmup if timing else int(validation)
        repeats = args.repeats if timing else 2 if validation else 0
        device, out_u, out_v, times = jacobi(args.executable, input_path, output_path, u, v, rounds,
                                             warmup=warmup, repeats=repeats, validation=validation)
        check_device(device)
        return *metrics(out_u, out_v, reference), times

    def run_wob(case, method, paths, seed, *, timing=False, validation=False):
        u, v, reference = fixtures[case]
        gpu_args = SimpleNamespace(executable=args.executable, guided=method == "C", validation=validation,
                                   warmup=args.warmup if timing else 1, repeats=args.repeats if timing else 2)
        device, out_u, out_v, times = run_gpu(gpu_args, input_path, output_path, seed, u, v, GRID, PAIRS,
                                               paths, DEPTH, total_only=True)
        check_device(device)
        return *metrics(out_u, out_v, reference), times

    if args.validation:
        for case in fixtures:
            untimed = run_a(case, 641)
            timed = run_a(case, 641, validation=True)
            np.testing.assert_array_equal(untimed[:2], timed[:2])
            for method in wob_methods:
                for paths in (min(PATH_BUDGETS), STANDARD_PATHS, max(PATH_BUDGETS)):
                    run_wob(case, method, paths, 0, validation=True)
        print(f"Timed Jacobi matches the single-run output metrics; "
              f"{', '.join(('A', *wob_methods))} passed Vulkan validation.")
        return

    print(f"{GRID}x{GRID}, WOB depth {DEPTH}, {PAIRS} pairs per volume integral, {SEGMENTS} wall segments, "
          f"seeds {SEEDS.start} to {SEEDS.stop - 1}")
    print(f"{args.warmup} warmups + {args.repeats} repetitions per batch, "
          f"4 Jacobi batches per configuration and 1 batch per seed and configuration for "
          f"{', '.join(wob_methods)}")
    for case in fixtures:
        cached = {}

        def a_error(rounds):
            if rounds not in cached:
                cached[rounds] = run_a(case, rounds)[0]
            return cached[rounds]

        for method in wob_methods:
            target = max(run_wob(case, method, STANDARD_PATHS, seed)[0] for seed in SEEDS)
            rounds = fewest_rounds(a_error, target)
            standard_rounds[case, method] = rounds
            print(f"{case}: standard {method} cap {target:.6%} -> Jacobi {rounds}, "
                  f"err={a_error(rounds):.6%}, previous={a_error(rounds - 1):.6%}")

        for cap in CAPS:
            rounds = fewest_rounds(a_error, cap)
            budgets[case][cap] = rounds
            print(f"{case}: cap {cap:.6%} -> Jacobi {rounds}, err={a_error(rounds):.6%}, "
                  f"previous={a_error(rounds - 1):.6%}")

    shared_rounds = {cap: max(budgets[case][cap] for case in fixtures) for cap in CAPS}
    results = {}
    standard_timing_deltas = {}
    rng = np.random.default_rng(20261208)
    for case in fixtures:
        a_configs = sorted(set(budgets[case].values()) | set(shared_rounds.values())
                           | {standard_rounds[case, method] for method in wob_methods})
        wob_configs = [(method, paths) for method in wob_methods for paths in PATH_BUDGETS]
        a_keys = [("A", rounds) for rounds in a_configs]
        trials = {key: [] for key in a_keys + wob_configs}
        for seed in SEEDS:
            batch = wob_configs.copy()
            if seed in JACOBI_BATCH_SEEDS:
                batch.extend(("A", rounds) for rounds in a_configs)
            rng.shuffle(batch)
            for method, count in batch:
                if method == "A":
                    sample = run_a(case, count, timing=True)
                else:
                    sample = run_wob(case, method, count, seed, timing=True)
                trials[method, count].append(sample)
            print(f"{case}: finished timing group {seed + 1}/{len(SEEDS)}")
        results[case] = {key: summarize(samples) for key, samples in trials.items()}
        print(f"Timing and max observed error and RMS divergence for {case}")
        for key, summary in results[case].items():
            describe(f"  {key[0]} {key[1]}", summary)
        if args.include_guided:
            standard_b = trials["B", STANDARD_PATHS]
            standard_c = trials["C", STANDARD_PATHS]
            standard_timing_deltas[case] = [np.median(c[2]) / np.median(b[2]) - 1
                                            for b, c in zip(standard_b, standard_c, strict=True)]

    print("\nStandard WOB budgets versus the fewest A rounds matching their worst seed per fixture")
    for case in fixtures:
        for method in wob_methods:
            rounds = standard_rounds[case, method]
            a = results[case]["A", rounds]
            wob = results[case][method, STANDARD_PATHS]
            if a[0] > wob[0]:
                raise RuntimeError(f"Timed Jacobi did not match standard {method}'s worst-seed error")
            describe(f"{case} A {rounds}", a)
            describe(f"{case} {method} {STANDARD_PATHS}", wob)
        if args.include_guided:
            b = results[case]["B", STANDARD_PATHS]
            c = results[case]["C", STANDARD_PATHS]
            deltas = standard_timing_deltas[case]
            print(f"  C vs B: error {(c[0] - b[0]) * 100:+.5f} pp, RMS divergence {c[1] / b[1] - 1:+.2%}, "
                  f"pooled median {c[2] / b[2] - 1:+.2%}, p95 {c[3] / b[3] - 1:+.2%}")
            print(f"  C vs B paired batch medians: median delta {np.median(deltas):+.2%}, "
                  f"range {min(deltas):+.2%} to {max(deltas):+.2%}, "
                  f"C slower in {sum(delta > 0 for delta in deltas)}/{len(deltas)} seeds")

    if args.include_guided:
        print("\nLocked velocity-error targets from B at the standard budget")
        for case in fixtures:
            b = results[case]["B", STANDARD_PATHS]
            rounds = standard_rounds[case, "B"]
            describe(f"{case} <= {b[0]:.6%} A {rounds}", results[case]["A", rounds])
            describe(f"{case} <= {b[0]:.6%} B {STANDARD_PATHS}", b)
            eligible = [(paths, results[case]["C", paths]) for paths in PATH_BUDGETS
                        if results[case]["C", paths][0] <= b[0]]
            if eligible:
                paths, c = min(eligible, key=lambda entry: entry[1][2])
                describe(f"{case} <= {b[0]:.6%} C {paths}", c)
                print(f"  C vs B: RMS divergence {c[1] / b[1] - 1:+.2%}, "
                      f"pooled median {c[2] / b[2] - 1:+.2%}, p95 {c[3] / b[3] - 1:+.2%}")
            else:
                print(f"{case} <= {b[0]:.6%} C: no tested path count passed")

    print("\nCommon caps per fixture, fastest measured configuration for each WOB method and minimum A rounds")
    for case in fixtures:
        for cap in CAPS:
            rounds = budgets[case][cap]
            a = results[case]["A", rounds]
            describe(f"{case} {cap:.0%} A {rounds}", a)
            for method in wob_methods:
                eligible = [(paths, results[case][method, paths]) for paths in PATH_BUDGETS
                            if results[case][method, paths][0] <= cap]
                if eligible:
                    paths, wob = min(eligible, key=lambda entry: entry[1][2])
                    describe(f"{case} {cap:.0%} {method} {paths}", wob)
                else:
                    print(f"{case} {cap:.0%} {method}: no tested path count passed")
                both = [paths for paths, wob in eligible if wob[1] <= a[1]]
                print(f"  {method} budgets also meeting this A's RMS divergence: {both}")

    print("\nCommon caps on both fixtures with one configuration per method")
    for cap, rounds in shared_rounds.items():
        winners = {}
        for method in wob_methods:
            eligible = [paths for paths in PATH_BUDGETS if
                        all(results[case][method, paths][0] <= cap for case in fixtures)]
            if eligible:
                winners[method] = min(eligible, key=lambda paths: np.mean(
                    [results[case][method, paths][2] for case in fixtures]))
            else:
                print(f"{cap:.0%} {method}: no tested path count passed on both fixtures")
        for case in fixtures:
            describe(f"{case} {cap:.0%} A {rounds}", results[case]["A", rounds])
            for method, paths in winners.items():
                describe(f"{case} {cap:.0%} {method} {paths}", results[case][method, paths])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=ROOT / "build" / "release" / "ink_flow.exe")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=150)
    parser.add_argument("--include-guided", action="store_true", help="Include guided walk-on-boundary (Method C)")
    parser.add_argument("--validation", action="store_true", help="Run small synchronization checks instead of timing")
    args = parser.parse_args()
    args.executable = args.executable.resolve()
    if not args.executable.is_file() or not (1 <= args.warmup <= 1000 and 1 <= args.repeats <= 1000):
        parser.error("Build the executable first and use 1–1000 warmups and repeats")
    with TemporaryDirectory(prefix="ink-flow-matched-accuracy-") as directory:
        compare(args, Path(directory))
