"""Compare Monte Carlo projection with the sparse reference on a sealed 32x32 MAC grid."""

import argparse
from functools import partial

import numpy as np

import walk_on_boundary
from mac import closed_wall_velocity, divergence, project, projection_cases, rms, wall_normal_max

GRID_SIZE = 32


def periodic_green(n):
    """Inverse of the positive five-point Laplacian on a doubled grid, with zero DC."""
    m = 2 * n
    eigenvalues_1d = 4 * n**2 * np.sin(np.pi * np.fft.fftfreq(m)) ** 2
    eigenvalues = eigenvalues_1d[:, None] + eigenvalues_1d[None, :n + 1]
    inverse = np.zeros_like(eigenvalues)
    np.divide(1, eigenvalues, out=inverse, where=eigenvalues > 0)
    return np.fft.irfft2(inverse)


def mirrored_gradient(green, n, axis):
    """Return the normal pressure gradient at each MAC face from each source cell."""
    m = 2 * n
    derivative = n * (green - np.roll(green, 1, axis=axis))
    cell_y, cell_x = np.indices((n, n)).reshape(2, -1)
    shape = (n + 1, n) if axis == 0 else (n, n + 1)
    face_y, face_x = np.indices(shape).reshape(2, -1, 1)
    result = np.zeros((face_y.size, n * n))
    # Even extension about the four walls represents the discrete Neumann condition.
    for source_y in (cell_y, m - 1 - cell_y):
        for source_x in (cell_x, m - 1 - cell_x):
            result += derivative[(face_y - source_y) % m, (face_x - source_x) % m]
    return result


def sample_source(rhs, pairs, rng):
    """Estimate the source weights with an equal-mass positive/negative sample pair."""
    rhs = rhs.ravel() - rhs.mean()
    positive = np.maximum(rhs, 0)
    negative = np.maximum(-rhs, 0)
    mass = positive.sum()
    if mass == 0:
        return np.zeros_like(rhs)

    strata = np.arange(pairs)
    counts = []
    for weights in (positive, negative):
        # One independent uniform draw per equal-probability CDF interval.
        nonzero = np.flatnonzero(weights)
        cdf = np.cumsum(weights[nonzero])
        quantiles = np.minimum((strata + rng.random(pairs)) / pairs * cdf[-1],
                               np.nextafter(cdf[-1], 0))
        cells = nonzero[np.searchsorted(cdf, quantiles, side="right")]
        counts.append(np.bincount(cells, minlength=rhs.size))
    # The same sampled field drives both face components, so the correction stays a gradient.
    return (counts[0] - counts[1]) * (mass / pairs)


class ClosedBoxProjection:
    """Precompute the box response once, then estimate a projection by sampling sources."""

    def __init__(self, n):
        if n < 2:
            raise ValueError("The grid needs at least two cells per axis")
        self.n = n
        green = periodic_green(n)
        self.gradient_u = mirrored_gradient(green, n, axis=1)
        self.gradient_v = mirrored_gradient(green, n, axis=0)

    def project(self, u, v, pairs, rng):
        if pairs < 1:
            raise ValueError("The sample-pair budget must be positive")
        u, v = closed_wall_velocity(u, v)
        if u.shape[0] != self.n:
            raise ValueError("The velocity grid must match the precomputed box")
        source = sample_source(-divergence(u, v), pairs, rng)
        u -= np.einsum("ij,j->i", self.gradient_u, source).reshape(u.shape)
        v -= np.einsum("ij,j->i", self.gradient_v, source).reshape(v.shape)
        # Leave the measured wall residual intact to verify the reflected kernel.
        return u, v


def compare_cases(configurations, seeds, selected_case, max_relative_error):
    strip = np.ones((GRID_SIZE, GRID_SIZE), dtype=bool)
    strip[2:-2, 2:-2] = False
    failed = False

    for name, raw_u, raw_v, _ in projection_cases(GRID_SIZE):
        if selected_case and name != selected_case:
            continue
        u0, v0 = closed_wall_velocity(raw_u, raw_v)
        initial = divergence(u0, v0)
        initial_rms = rms(initial)
        ref_u, ref_v, _ = project(raw_u, raw_v)
        magnitude = np.sqrt(np.sum(ref_u**2) + np.sum(ref_v**2))
        print(f"\n{name} | initial RMS {initial_rms:.6g} | reference RMS {rms(divergence(ref_u, ref_v)):.6g}")
        print(f"  wall-normal speed before sealing: {wall_normal_max(raw_u, raw_v):.6g}")
        for label, estimate in configurations:
            trials = []
            for seed in seeds:
                u, v = estimate(raw_u, raw_v, rng=np.random.default_rng(seed))
                if not (np.isfinite(u).all() and np.isfinite(v).all()):
                    raise RuntimeError(f"Non-finite velocity for {name} at seed {seed}")
                error = np.sqrt(np.sum((u - ref_u)**2) + np.sum((v - ref_v)**2))
                after = divergence(u, v)
                trials.append((error, rms(after), rms(after[strip]), wall_normal_max(u, v)))
            errors, residuals, wall_strip, normal = np.asarray(trials).T
            if magnitude > 1e-8:
                errors /= magnitude
                worst = int(np.argmax(errors))
                error_description = (f"relative L2 {errors.mean():.4%} (SD {errors.std(ddof=1):.4%},"
                                     f" worst {errors[worst]:.4%} at seed {seeds[worst]})")
                if max_relative_error is not None and errors[worst] >= max_relative_error:
                    failed = True
                    print(f"    FAIL: {name} exceeds the strict {max_relative_error:.2%} limit")
            else:
                error_description = f"absolute L2 {errors.mean():.6g} (SD {errors.std(ddof=1):.6g})"
                if max_relative_error is not None:
                    failed = True
                    print(f"    FAIL: {name} has no meaningful relative error denominator")
            print(f"  {label} | {error_description}"
                  f" | RMS {residuals.mean():.6g} (SD {residuals.std(ddof=1):.6g})"
                  f" | wall strip RMS {rms(initial[strip]):.6g} -> {wall_strip.mean():.6g}"
                  f" | max wall normal {normal.max():.3g}")
            if initial_rms > 1e-8:
                print(f"    RMS divergence reduction {1 - residuals.mean() / initial_rms:.4%}")
    return not failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, nargs="+", default=[16384],
                        metavar="PAIRS", help="Positive/negative source pairs per run")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)),
                        metavar="SEED", help="Two or more distinct nonnegative seeds")
    parser.add_argument("--case", choices=("manufactured", "vortex", "near-wall"),
                        help="Run only this fixture")
    estimator_choice = parser.add_mutually_exclusive_group()
    estimator_choice.add_argument("--walk-on-boundary", action="store_true",
                                  help="Run the paper-based continuum estimator")
    estimator_choice.add_argument("--guided-walk-on-boundary", action="store_true",
                                  help="Run Method C with a coarse Jacobi guide for the first boundary hop")
    parser.add_argument("--volume-pairs", type=int, default=1024, help="Paired volume samples for walk-on-boundary")
    parser.add_argument("--wall-volume-pairs", type=int,
                        help="Paired volume samples at boundary path origins (defaults to --volume-pairs)")
    parser.add_argument("--paths", type=int, default=1024, help="Number of shared boundary paths")
    parser.add_argument("--depth", type=int, default=8, help="Number of boundary hops per path")
    parser.add_argument("--wall-segments", type=int,
                        help="Use an interpolated boundary cache with this many segments per wall")
    parser.add_argument("--max-relative-error", type=float, metavar="FRACTION",
                        help="Fail if any seed reaches this relative velocity error")
    args = parser.parse_args()
    if any(pairs < 1 for pairs in args.samples):
        parser.error("--samples requires positive pair counts")
    if min(args.seeds) < 0 or len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds requires two or more distinct nonnegative seeds")
    if args.max_relative_error is not None and not (0 < args.max_relative_error <= 1):
        parser.error("--max-relative-error must be in (0, 1]")
    if args.walk_on_boundary or args.guided_walk_on_boundary:
        wall_pairs = args.volume_pairs if args.wall_volume_pairs is None else args.wall_volume_pairs
        if any(count < 1 or count & (count - 1) for count in (args.volume_pairs, wall_pairs, args.paths)):
            parser.error("Walk-on-boundary sample counts must be powers of two")
        if args.depth < 1:
            parser.error("--depth must be positive")
        if args.wall_segments is not None and args.wall_segments < 1:
            parser.error("--wall-segments must be positive")
        method = "guided walk-on-boundary" if args.guided_walk_on_boundary else "walk-on-boundary"
        label = (f"{method}, {args.volume_pairs} interior volume pairs, {wall_pairs} wall volume pairs,"
                 f" {args.paths} paths, depth {args.depth}")
        if args.wall_segments is not None:
            label += f", {args.wall_segments} segments per wall"
        estimate = partial(walk_on_boundary.project, volume_pairs=args.volume_pairs,
                           paths=args.paths, depth=args.depth, wall_volume_pairs=wall_pairs,
                           wall_segments=args.wall_segments, guided=args.guided_walk_on_boundary)
        configurations = [(label, estimate)]
    else:
        estimator = ClosedBoxProjection(GRID_SIZE)
        configurations = [(f"{pairs:>6} pairs", partial(estimator.project, pairs=pairs)) for pairs in args.samples]
    raise SystemExit(0 if compare_cases(configurations, args.seeds, args.case, args.max_relative_error) else 1)
