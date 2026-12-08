"""Capture real Vulkan projections and build an offline comparison view."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from gpu_matched_accuracy import jacobi
from gpu_wob import ROOT, layout, run_gpu
from mac import closed_wall_velocity, divergence, projection_cases, rms, wall_normal_max


GRID = 64
SEED = 0
PALETTE = ("#273f9e", "#faf9f6", "#b83820")
CONFIGS = (
    ("jacobi", "Jacobi", "640 iterations", None, 0),
    ("wob", "Uniform WOB", "20,480 paths", 20480, 0),
    ("wob16", "Uniform WOB", "16,384 paths", 16384, 0),
    ("hybrid32", "WOB + cleanup", "16,384 paths + 32 Jacobi sweeps", 16384, 32),
    ("wob8", "Uniform WOB", "8,192 paths", 8192, 0),
    ("hybrid28", "WOB + cleanup", "8,192 paths + 28 Jacobi sweeps", 8192, 28),
)
FIXTURES = {"manufactured": "Manufactured field", "near-wall": "Near-wall force"}
COMPARE = ("jacobi", "wob", "hybrid32")
WALL_BAND = np.ones((GRID, GRID), dtype=bool)
WALL_BAND[2:-2, 2:-2] = False


def field_data(name, settings, u, v):
    div = divergence(u.astype(float), v.astype(float))
    return {
        "name": name,
        "settings": settings,
        "rms": rms(div).item(),
        "wall_rms": rms(div[WALL_BAND]).item(),
        "cells": div.ravel().tolist(),
    }


def capture(args, work):
    pairs, _, depth, _ = layout(GRID)
    input_path, output_path = work / "input.bin", work / "output.bin"
    options = SimpleNamespace(executable=args.executable, guided=False, warmup=1, repeats=2,
                              validation=args.validation)
    result = {"grid": GRID, "seed": SEED, "device": None, "palette": PALETTE, "fixtures": {}}
    arrays = {}
    for case, raw_u, raw_v, _ in projection_cases(GRID):
        if case not in FIXTURES:
            continue
        u, v = (field.astype("<f4") for field in closed_wall_velocity(raw_u, raw_v))
        arrays[f"{case}_input_u"], arrays[f"{case}_input_v"] = u, v
        input_bytes = u.tobytes() + v.tobytes()
        fields = {}
        paired_payloads = {}
        for key, name, settings, paths, cleanup in CONFIGS:
            if paths is None:
                device, out_u, out_v, _ = jacobi(args.executable, input_path, output_path, u, v, 640,
                                                 validation=args.validation)
            else:
                device, out_u, out_v, _ = run_gpu(options, input_path, output_path, SEED, u, v, GRID,
                                                   pairs, paths, depth, cleanup_sweeps=cleanup)
            payload = input_path.read_bytes()
            if not payload.startswith(input_bytes):
                raise RuntimeError(f"Input changed for {case}/{key}")
            if paths != 20480 and paths is not None:
                if cleanup and payload != paired_payloads[paths]:
                    raise RuntimeError(f"Cleanup and plain WOB used different draws for {case}/{key}")
                paired_payloads[paths] = payload
            if not device.startswith("GPU: ") or (result["device"] and result["device"] != device[5:]):
                raise RuntimeError("Capture device missing or changed")
            result["device"] = device[5:]
            if not (np.isfinite(out_u).all() and np.isfinite(out_v).all()) or wall_normal_max(out_u, out_v) != 0:
                raise RuntimeError(f"Invalid sealed output for {case}/{key}")
            arrays[f"{case}_{key}_u"], arrays[f"{case}_{key}_v"] = out_u, out_v
            fields[key] = field_data(name, settings, out_u, out_v)
            print(f"{case:12} {key:8} RMS {fields[key]['rms']:.7g}, wall RMS {fields[key]['wall_rms']:.7g}")
        result["fixtures"][case] = {
            "name": FIXTURES[case],
            "input_rms": rms(divergence(u.astype(float), v.astype(float))).item(),
            "fields": fields,
        }
    return result, arrays


def plot_preview(data, path, keys, title, subtitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import AsinhNorm, LinearSegmentedColormap

    fig = plt.figure(figsize=(12.8, 8.3), facecolor="#f2f2ed")
    fig.text(0.055, 0.936, title, fontsize=29, fontweight="bold", color="#16253b")
    fig.text(0.057, 0.899, subtitle, fontsize=11, color="#47556b")
    grid = fig.add_gridspec(2, len(keys), left=.13, right=.89, top=.817, bottom=.095,
                            wspace=.18, hspace=.3)
    labels = ("A · Jacobi", "B · Uniform WOB", "Hybrid · WOB + cleanup") if keys == COMPARE else (
        "Before cleanup", "After cleanup")
    cmap = LinearSegmentedColormap.from_list("divergence", PALETTE)
    for row, fixture in enumerate(data["fixtures"].values()):
        fields = [fixture["fields"][key] for key in keys]
        peak = max(np.max(np.abs(field["cells"])) for field in fields)
        norm = AsinhNorm(linear_width=peak * .02, vmin=-peak, vmax=peak)
        image = None
        for col, field in enumerate(fields):
            axis = fig.add_subplot(grid[row, col])
            image = axis.imshow(np.reshape(field["cells"], (GRID, GRID)), cmap=cmap, norm=norm,
                                interpolation="nearest")
            axis.set_title(f"{labels[col]}\n{field['settings']}", fontsize=11, pad=8, color="#16253b")
            axis.set_xlabel(f"RMS {field['rms']:.4g}   ·   Wall band {field['wall_rms']:.4g}",
                            fontsize=10, labelpad=6, color="#29384b")
            axis.set_xticks([])
            axis.set_yticks([])
            for edge in axis.spines.values():
                edge.set_color("#a3adba")
            bounds = axis.get_position()
            if col == 0:
                fig.text(.057, bounds.y0 + bounds.height / 2, fixture["name"], rotation=90,
                         ha="center", va="center", fontsize=13, fontweight="bold", color="#16253b")
        cax = fig.add_axes([.901, bounds.y0, .014, bounds.height])
        bar = fig.colorbar(image, cax=cax, ticks=[-peak, -.1 * peak, 0, .1 * peak, peak])
        bar.ax.set_yticklabels([f"{value:.3g}" for value in (-peak, -.1 * peak, 0, .1 * peak, peak)])
        bar.ax.tick_params(labelsize=9, length=2)
    fig.text(.056, .041, "Signed divergence · shared asinh scale per row · wall band is the outer two cells",
             fontsize=10, color="#47556b")
    fig.text(.056, .022, f"Vulkan capture  |  {data['device']}  |  Sobol seed {SEED}",
             fontsize=8.5, color="#47556b")
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=ROOT / "build/release/ink_flow.exe")
    parser.add_argument("--output", type=Path, default=ROOT / "build/projection-demo")
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    args.executable = args.executable.resolve()
    if not args.executable.is_file():
        parser.error("Build the Release executable first")
    with TemporaryDirectory(prefix="ink-flow-visual-") as directory:
        data, arrays = capture(args, Path(directory))
    args.output.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    (args.output / "index.html").write_text(template.replace("__VULKAN_CAPTURE__", payload), encoding="utf-8")
    np.savez_compressed(args.output / "velocities.npz", **arrays)
    plot_preview(data, args.output / "comparison.png", COMPARE, "Where divergence remains",
                 "Three solvers · one projection · identical sealed 64 × 64 input for each row")
    plot_preview(data, args.output / "cleanup.png", ("wob16", "hybrid32"), "What the cleanup changes",
                 "Same 16,384 walks on both sides · Jacobi correction added on the right")
