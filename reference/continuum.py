"""Deterministic square-box projection of the bilinear MAC reconstruction."""

import numpy as np
from numpy.polynomial.legendre import leggauss

from mac import closed_wall_velocity, divergence, project as sparse_project, projection_cases, rms


def project(u, v, modes, *, face_average=False):
    """Solve the continuum Neumann problem with cosine modes, independent of sampling."""
    u, v = closed_wall_velocity(u, v)
    n = u.shape[0]
    edges = np.arange(n + 1) / n
    centers = (np.arange(n) + 0.5) / n
    frequencies = np.pi * np.arange(modes)

    # Integrate over half-cells so every bilinear basis knot is a quadrature endpoint.
    order = max(8, (modes + 2 * n - 1) // (2 * n) + 5)
    nodes, weights = leggauss(order)
    points = ((np.arange(2 * n)[:, None] + (nodes + 1) / 2) / (2 * n)).ravel()
    weights = np.tile(weights / (4 * n), 2 * n)

    def moments(knots, trig):
        clipped = np.clip(points, knots[0], knots[-1])
        hat = np.maximum(0, 1 - n * np.abs(clipped[:, None] - knots))
        return (trig(frequencies[:, None] * points) * weights) @ hat

    center_cos = moments(centers, np.cos)
    edge_sin = moments(edges, np.sin)
    kx, ky = frequencies[None, :], frequencies[:, None]
    # Weak divergence: integrate by parts against cos(kx*x) cos(ky*y).
    source = kx * (center_cos @ u @ edge_sin.T) + ky * (edge_sin @ v @ center_cos.T)
    normalization = np.where(frequencies == 0, 1, 2)
    laplacian = kx**2 + ky**2
    amplitudes = np.divide(source * normalization[:, None] * normalization, laplacian,
                           out=np.zeros_like(source), where=laplacian > 0)

    cos_center = np.cos(centers[:, None] * frequencies)
    sin_edge = np.sin(edges[1:-1, None] * frequencies)
    if face_average:
        cos_center *= np.sinc(frequencies / (2 * np.pi * n))
        # Average the tangential linear interpolation across each face.
        u_rows = np.pad(u, ((1, 1), (0, 0)), mode="edge")
        v_columns = np.pad(v, ((0, 0), (1, 1)), mode="edge")
        u = 0.75 * u + 0.125 * (u_rows[:-2] + u_rows[2:])
        v = 0.75 * v + 0.125 * (v_columns[:, :-2] + v_columns[:, 2:])
    u[:, 1:-1] -= cos_center @ (kx * amplitudes) @ sin_edge.T
    v[1:-1, :] -= sin_edge @ (ky * amplitudes) @ cos_center.T
    return u, v


if __name__ == "__main__":
    _, u, v, _ = next(case for case in projection_cases(32) if case[0] == "near-wall")
    ref_u, ref_v, _ = sparse_project(u, v)
    norm = np.sqrt(np.sum(ref_u**2) + np.sum(ref_v**2))
    for modes in (256, 512, 1024):
        for average in (False, True):
            result_u, result_v = project(u, v, modes, face_average=average)
            error = np.sqrt(np.sum((result_u - ref_u)**2) + np.sum((result_v - ref_v)**2)) / norm
            mapping = "face average" if average else "face center"
            print(f"{modes} modes per axis | {mapping} | relative L2 {error:.4%}"
                  f" | RMS divergence {rms(divergence(result_u, result_v)):.6g}")
