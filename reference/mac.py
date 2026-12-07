"""Float64 pressure projection for the 2D closed-box MAC grid."""

import argparse
from math import isqrt
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def divergence(u, v):
    n = u.shape[0]
    return n * (np.diff(u, axis=1) + np.diff(v, axis=0))


def gradient(p):
    n = p.shape[0]
    u = np.zeros((n, n + 1))
    v = np.zeros((n + 1, n))
    u[:, 1:-1] = n * np.diff(p, axis=1)
    v[1:-1, :] = n * np.diff(p, axis=0)
    return u, v


def wall_normal_max(u, v):
    return max(np.max(np.abs(u[:, [0, -1]])), np.max(np.abs(v[[0, -1], :])))


def closed_wall_velocity(u, v):
    """Validate and copy a MAC field, sealing its wall-normal faces."""
    u = np.array(u, dtype=np.float64, copy=True)
    v = np.array(v, dtype=np.float64, copy=True)
    if u.ndim != 2 or v.ndim != 2:
        raise ValueError("Expected two-dimensional face arrays")
    n = u.shape[0]
    if n < 2 or u.shape != (n, n + 1) or v.shape != (n + 1, n):
        raise ValueError("Expected u[n, n+1] and v[n+1, n] for n >= 2")
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("Face velocities must be finite")

    u[:, [0, -1]] = 0
    v[[0, -1], :] = 0
    return u, v


def project(u, v):
    """Return corrected face velocities and pressure impulse with p[0, 0] = 0."""
    u, v = closed_wall_velocity(u, v)
    n = u.shape[0]
    rhs = -divergence(u, v).ravel()
    if abs(rhs.mean()) > 1e-12 * max(1.0, np.max(np.abs(rhs))):
        raise ValueError("Closed-box Poisson RHS must have zero mean")

    # Assemble the positive Laplacian from edges shared by neighboring cells.
    cells = np.arange(n * n).reshape(n, n)
    a = np.concatenate((cells[:, :-1].ravel(), cells[:-1, :].ravel()))
    b = np.concatenate((cells[:, 1:].ravel(), cells[1:, :].ravel()))
    weights = np.full(a.size, float(n * n))
    matrix = coo_matrix(
        (np.concatenate((weights, weights, -weights, -weights)),
         (np.concatenate((a, b, a, b)), np.concatenate((a, b, b, a)))),
        shape=(n * n, n * n),
    ).tocsc()

    # Drop the first row and column to fix the arbitrary constant of pressure.
    p = np.zeros(n * n)
    p[1:] = spsolve(matrix[1:, 1:], rhs[1:])
    residual = np.linalg.norm(matrix @ p - rhs)
    if not np.isfinite(residual) or residual > 1e-8 * max(np.linalg.norm(rhs), 1e-8):
        raise RuntimeError(f"Pressure solve failed the full-system residual check: {residual:g}")
    p = p.reshape(n, n)
    du, dv = gradient(p)
    return u - du, v - dv, p


def rms(field):
    return np.sqrt(np.mean(np.square(field)))


def projection_cases(n):
    """Yield deterministic comparison fields and any analytic projected velocities."""
    faces = np.linspace(0, 1, n + 1)
    psi = np.outer(np.sin(np.pi * faces), np.sin(np.pi * faces))
    psi[[0, -1], :] = 0
    psi[:, [0, -1]] = 0
    u, v = n * np.diff(psi, axis=0), -n * np.diff(psi, axis=1)
    centers = (np.arange(n) + 0.5) / n
    p_expected = np.outer(np.cos(3 * np.pi * centers), np.cos(2 * np.pi * centers))
    du, dv = gradient(p_expected)

    yield "manufactured", u + du, v + dv, (u, v, p_expected)
    yield "vortex", u, v, (u, v, np.zeros_like(p_expected))

    x, y = np.meshgrid(faces, centers)
    wall_u = np.exp(-((x - 0.06) ** 2 + (y - 0.43) ** 2) / 0.04**2)
    yield "near-wall", wall_u, np.zeros_like(v), None


def self_check(n):
    for name, u, v, expected in projection_cases(n):
        if expected is not None and name == "manufactured":
            # Outward wall samples must not reach the pressure solve.
            u[:, [0, -1]] = 1
            v[[0, -1], :] = -1
        result_u, result_v, p = project(u, v)
        remaining = rms(divergence(result_u, result_v))
        if expected is not None:
            expected_u, expected_v, expected_p = expected
            np.testing.assert_allclose(result_u, expected_u, atol=1e-10)
            np.testing.assert_allclose(result_v, expected_v, atol=1e-10)
            np.testing.assert_allclose(p, expected_p - expected_p[0, 0], atol=1e-10)
        else:
            assert remaining < 1e-10 * rms(divergence(*closed_wall_velocity(u, v)))
        assert wall_normal_max(result_u, result_v) == 0
        print(f"{name}: passed (RMS divergence {remaining:.3g})")


def compare_capture(path):
    if path.stat().st_size % np.dtype("<f4").itemsize != 0:
        raise ValueError("Expected a whole number of float32 values")
    data = np.fromfile(path, dtype="<f4").astype(np.float64)
    n = (isqrt(1 + data.size) - 1) // 2
    if n < 2 or data.size != 4 * n * (n + 1) or not np.isfinite(data).all():
        raise ValueError("Expected four finite float32 face arrays from --jacobi-check")
    u0, v0, u, v = np.split(data, 4)
    u0, u = u0.reshape(n, n + 1), u.reshape(n, n + 1)
    v0, v = v0.reshape(n + 1, n), v.reshape(n + 1, n)
    ref_u, ref_v, _ = project(u0, v0)
    error = np.linalg.norm(np.concatenate(((u - ref_u).ravel(), (v - ref_v).ravel())))
    norm = np.linalg.norm(np.concatenate((ref_u.ravel(), ref_v.ravel())))
    before, after = rms(divergence(u0, v0)), rms(divergence(u, v))
    if norm > 1e-8:
        print(f"Relative L2 velocity error: {error / norm:.4%}")
    else:
        print(f"Absolute L2 velocity error: {error:.6g}")
    print(f"RMS divergence: {before:.6g} -> {after:.6g}")
    if before > 1e-8:
        print(f"RMS divergence reduction: {1 - after / before:.4%}")
    print(f"Max wall-normal speed: {wall_normal_max(u0, v0):.6g} -> {wall_normal_max(u, v):.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=64, help="Grid size for reference self-checks")
    parser.add_argument("--compare", type=Path, help="Compare a Vulkan --jacobi-check capture")
    args = parser.parse_args()
    if args.grid < 2:
        parser.error("--grid must be at least 2")
    if args.compare:
        compare_capture(args.compare)
    else:
        self_check(args.grid)
