"""Run interleaved profiles of the same headless scripted 64x64 simulation."""

import argparse
import csv
from math import ceil, isfinite
from pathlib import Path
import re
from statistics import median
import subprocess


ROOT = Path(__file__).resolve().parents[1]
WARMUPS = 30
MEASURED = 300
CONFIGURATIONS = {
    "jacobi-640": ("--solver", "jacobi", "--iterations", "640"),
    "jacobi-830": ("--solver", "jacobi", "--iterations", "830"),
    "wob": ("--solver", "wob"),
    "hybrid-28": ("--solver", "wob", "--profile-cleanup-sweeps", "28"),
    "hybrid-32": ("--solver", "wob", "--profile-cleanup-sweeps", "32"),
}
RUN_ORDERS = (
    ("jacobi-640", "wob", "hybrid-28", "hybrid-32", "jacobi-830"),
    ("hybrid-32", "jacobi-830", "wob", "jacobi-640", "hybrid-28"),
    ("hybrid-28", "jacobi-640", "jacobi-830", "hybrid-32", "wob"),
)


def p95(samples):
    return sorted(samples)[ceil(0.95 * len(samples)) - 1]


def run(args, name, batch):
    prefix = args.output / f"{name}-{batch}"
    sample_path = prefix.with_suffix(".csv")
    result = subprocess.run(
        [str(args.executable), "--profile-steps", "--frames", str(WARMUPS + MEASURED),
         "--step-samples", str(sample_path), *CONFIGURATIONS[name]],
        capture_output=True, text=True, errors="replace",
    )
    prefix.with_suffix(".txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{name} failed during batch {batch}\n{result.stdout}{result.stderr}")
    devices = [line for line in result.stdout.splitlines() if line.startswith("GPU:")]
    host_time = re.search(r"Host submit-to-completion ([\d.]+) ms per batch", result.stdout)
    with sample_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if len(devices) != 1 or host_time is None or [int(row["step"]) for row in rows] != list(
            range(WARMUPS, WARMUPS + MEASURED)):
        raise RuntimeError(f"Incomplete profile for {name} during batch {batch}")
    projection = [float(row["projection_ms"]) for row in rows]
    steps = [float(row["simulation_step_ms"]) for row in rows]
    host_mean = float(host_time[1]) / MEASURED
    if not all(isfinite(step) and 0 < proj <= step for proj, step in zip(projection, steps, strict=True)):
        raise RuntimeError(f"Invalid GPU timings for {name} during batch {batch}")
    print(f"{name}, batch {batch}: GPU step {median(steps):.5f} / {p95(steps):.5f} ms, "
          f"host batch mean {host_mean:.5f} ms/step")
    return devices[0], projection, steps, host_mean


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    measurements = {name: [] for name in CONFIGURATIONS}
    device_name = None
    for batch, order in enumerate(RUN_ORDERS, start=1):
        for name in order:
            device, projection, steps, host = run(args, name, batch)
            if device_name is None:
                device_name = device
                print(device_name)
            elif device_name != device:
                raise RuntimeError("GPU changed during the comparison")
            measurements[name].append((projection, steps, host))
    with (args.output / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("configuration", "projection_median_ms", "projection_p95_ms", "step_median_ms",
                         "step_p95_ms", "host_median_batch_mean_ms_per_step",
                         "min_batch_step_median_ms", "max_batch_step_median_ms"))
        for name, batches in measurements.items():
            projection = [value for proj, _, _ in batches for value in proj]
            steps = [value for _, step, _ in batches for value in step]
            batch_medians = [median(step) for _, step, _ in batches]
            row = (median(projection), p95(projection), median(steps), p95(steps),
                   median(host for _, _, host in batches), min(batch_medians), max(batch_medians))
            writer.writerow((name, *(f"{value:.8f}" for value in row)))
            print(f"{name}: projection {row[0]:.5f}/{row[1]:.5f} ms, "
                  f"step {row[2]:.5f}/{row[3]:.5f} ms, host median batch mean {row[4]:.5f} ms/step, "
                  f"step batch medians {row[5]:.5f} to {row[6]:.5f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=ROOT / "build" / "release" / "ink_flow.exe")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "step-profile")
    args = parser.parse_args()
    args.executable = args.executable.resolve()
    if not args.executable.is_file():
        parser.error("Build the executable first or use --executable")
    main(args)
