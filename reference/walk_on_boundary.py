"""Closed-square specialization of Sugimoto et al. (2024), section 2.3."""

import numpy as np
from scipy.stats import qmc

from mac import closed_wall_velocity, divergence, gradient

GUIDE_GRID_SIZE = 16
GUIDE_ITERATIONS = 16
GUIDE_ANGLE_BINS = 8
GUIDE_UNIFORM_FRACTION = 0.5


def velocity(u, v, points):
    """Bilinearly reconstruct both staggered components at points (x, y)."""
    n = u.shape[0]
    values = []
    for field, offset in ((u, (0, 0.5)), (v, (0.5, 0))):
        upper = np.array(field.shape[::-1]) - 1
        lattice = np.clip(n * points - offset, 0, upper)
        ix, iy = np.moveaxis(lattice.astype(int), -1, 0)
        jx = np.minimum(ix + 1, upper[0])
        jy = np.minimum(iy + 1, upper[1])
        tx, ty = lattice[..., 0] - ix, lattice[..., 1] - iy
        top = field[iy, ix] * (1 - tx) + field[iy, jx] * tx
        bottom = field[jy, ix] * (1 - tx) + field[jy, jx] * tx
        values.append(top * (1 - ty) + bottom * ty)
    return np.stack(values, axis=-1)


def sobol(dimension, count, rng):
    return qmc.Sobol(dimension, scramble=True, seed=rng).random_base2(count.bit_length() - 1)


def volume_gradient(u, v, points, draws):
    # Integrate to each ray's exit instead of sampling the enclosing disk and rejecting.
    fraction = np.maximum(draws[:, 0], np.finfo(float).eps)
    angle = np.pi * draws[:, 1]
    directions = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    query = points[:, None, :]
    center = velocity(u, v, points)[:, None, :]
    result = np.zeros_like(points)
    for sign in (-1, 1):
        rays = sign * directions
        end = (rays > 0).astype(float)
        times = np.full((len(points), len(draws), 2), np.inf)
        np.divide(end - query, rays, out=times, where=rays != 0)
        distance = np.min(times, axis=-1) * fraction
        samples = np.clip(query + distance[..., None] * rays, 0, 1)
        delta = velocity(u, v, samples) - center
        along = np.einsum("qsd,sd->qs", delta, directions)
        symmetric = 2 * along[..., None] * directions - delta
        # The ray length cancels between the uniform radial PDF and the integrand.
        result -= np.mean(symmetric / fraction[:, None], axis=1) / 2
    return result


def wall_point(side, along):
    point = np.stack((along, along), axis=-1)
    normal = np.zeros_like(point)
    rows = np.arange(side.size)
    axis = side // 2
    high = side % 2
    point[rows, axis] = high
    normal[rows, axis] = 2 * high - 1
    return point, normal


def first_wall(perimeter):
    """Map uniform perimeter samples to a wall point and its outward normal."""
    side = perimeter.astype(int)
    return wall_point(side, np.clip(perimeter - side, 1e-12, 1 - 1e-12))


def next_wall(point, normal, uniform):
    # For a convex square, an inward half-circle ray hits one next boundary point.
    angle = np.pi * (uniform - 0.5)
    tangent = np.stack((-normal[:, 1], normal[:, 0]), axis=-1)
    direction = -np.cos(angle)[:, None] * normal + np.sin(angle)[:, None] * tangent
    end = (direction > 0).astype(float)
    time = np.full_like(direction, np.inf)
    np.divide(end - point, direction, out=time, where=direction != 0)
    axis = np.argmin(time, axis=1)
    rows = np.arange(axis.size)
    hit = np.clip(point + time[rows, axis, None] * direction, 1e-12, 1 - 1e-12)
    hit[rows, axis] = end[rows, axis]
    hit_normal = np.zeros_like(normal)
    hit_normal[rows, axis] = 2 * end[rows, axis] - 1
    return hit, hit_normal


def coarse_pressure_gradient(rhs):
    """Approximate the sealed MAC pressure gradient with a fixed Jacobi budget."""
    n = rhs.shape[0]
    size = min(n, GUIDE_GRID_SIZE)
    if size != n:
        # Average divergence over each coarse cell by area. Overlapping cell
        # edges also cover grids whose size is not a multiple of the pilot size.
        fine_edges = np.arange(n + 1) / n
        coarse_edges = np.arange(size + 1) / size
        overlap = np.minimum(coarse_edges[1:, None], fine_edges[None, 1:])
        overlap -= np.maximum(coarse_edges[:-1, None], fine_edges[None, :-1])
        average = size * np.maximum(overlap, 0)
        rhs = average @ rhs @ average.T
    rhs = (rhs - rhs.mean()) / size**2

    # L p = div(u). Only neighbors across interior faces contribute to L.
    degree = np.full_like(rhs, 4)
    degree[[0, -1], :] -= 1
    degree[:, [0, -1]] -= 1
    pressure = np.zeros_like(rhs)
    for _ in range(GUIDE_ITERATIONS):
        neighbors = np.zeros_like(pressure)
        neighbors[1:, :] += pressure[:-1, :]
        neighbors[:-1, :] += pressure[1:, :]
        neighbors[:, 1:] += pressure[:, :-1]
        neighbors[:, :-1] += pressure[:, 1:]
        pressure += (2 / 3) * ((neighbors - rhs) / degree - pressure)
    return gradient(pressure)


def guided_first_angle(point, normal, uniform, guide):
    """Map a Sobol coordinate to a guided angle and return its density ratio."""
    bins = GUIDE_ANGLE_BINS
    midpoints = (np.arange(bins) + 0.5) / bins
    hits, hit_normals = next_wall(np.repeat(point, bins, axis=0),
                                 np.repeat(normal, bins, axis=0),
                                 np.tile(midpoints, len(point)))
    du, dv = guide
    # Probe half a coarse cell inside the destination wall.
    samples = hits - hit_normals / (2 * du.shape[0])
    correction = velocity(du, dv, samples)
    scores = np.hypot(correction[:, 0], correction[:, 1]).reshape(-1, bins)
    mass = scores.sum(axis=1, keepdims=True)
    guided = np.divide(scores, mass, out=np.full_like(scores, 1 / bins), where=mass > 0)
    probabilities = GUIDE_UNIFORM_FRACTION / bins + (1 - GUIDE_UNIFORM_FRACTION) * guided

    cdf = np.cumsum(probabilities, axis=1)
    cdf[:, -1] = 1
    selected = np.sum(uniform[:, None] >= cdf, axis=1)
    rows = np.arange(len(point))
    lower = np.where(selected == 0, 0, cdf[rows, selected - 1])
    bin_mass = cdf[rows, selected] - lower
    within = (uniform - lower) / bin_mass
    # The angle bins have equal width, so the baseline bin mass is 1 / bins.
    return (selected + within) / bins, 1 / (bins * bin_mass)


def normal_volume(u, v, points, normals, draws):
    volume = np.concatenate([volume_gradient(u, v, points[i:i + 32], draws)
                             for i in range(0, len(points), 32)])
    return np.sum(normals * volume, axis=1)


def wall_bins(points, normals, segments):
    axis = np.argmax(np.abs(normals), axis=1)
    rows = np.arange(len(points))
    side = 2 * axis + (normals[rows, axis] > 0)
    along = points[rows, 1 - axis] * segments
    cell = np.minimum(along.astype(int), segments - 1)
    return side * (segments + 1) + cell, along - cell


def boundary_cache(u, v, draws, volume_draws, wall_segments=None, *, guide=None):
    x0, n0 = first_wall(4 * draws[:, 0])
    angle = draws[:, 1]
    if guide is not None:
        angle, path_ratio = guided_first_angle(x0, n0, angle, guide)
    node, normal = next_wall(x0, n0, angle)
    positions = [x0, node]
    normals = [n0, normal]
    for column in range(2, draws.shape[1]):
        node, normal = next_wall(node, normal, draws[:, column])
        positions.append(node)
        normals.append(normal)
    if wall_segments is None:
        volume = normal_volume(u, v, x0, n0, volume_draws)
    else:
        # Keep each wall's endpoints separate so corners have one normal per wall.
        wall_nodes, wall_normals = wall_point(
            np.repeat(np.arange(4), wall_segments + 1),
            np.tile(np.linspace(0, 1, wall_segments + 1), 4),
        )
        cache = normal_volume(u, v, wall_nodes, wall_normals, volume_draws)
        index, fraction = wall_bins(x0, n0, wall_segments)
        volume = cache[index] * (1 - fraction) + cache[index + 1] * fraction
    depth = draws.shape[1] - 1
    # Closed-box sources in the corrected supplement. u(x0) has zero outward normal speed.
    b1 = np.sum(n0 * velocity(u, v, positions[1]), axis=1)
    b2 = -2 * volume
    weights = np.zeros((depth + 1, len(x0)))
    weights[:depth] += b2
    weights[depth - 1] -= 0.5 * b2
    weights[1:] += b1
    weights[depth] -= 0.5 * b1
    if guide is not None:
        # The ratio belongs to the whole path, including the origin's b2 term.
        weights *= path_ratio
    if wall_segments is None:
        return np.concatenate(positions), weights.ravel()

    # Linearly interpolate each hit's kernel using two wall nodes, then sum
    # their coefficients before evaluating the gradient at every MAC face.
    total = np.zeros(len(wall_nodes))
    for point, normal, weight in zip(positions, normals, weights):
        index, fraction = wall_bins(point, normal, wall_segments)
        total += np.bincount(index, weight * (1 - fraction), minlength=len(total))
        total += np.bincount(index + 1, weight * fraction, minlength=len(total))
    return wall_nodes, total


def green_gradient(points, sources, axis):
    dx = sources[:, 0] - points[:, 0, None]
    dy = sources[:, 1] - points[:, 1, None]
    return (dx if axis == 0 else dy) / (2 * np.pi * (dx * dx + dy * dy))


def direct_wall_gradient(points, flow, axis):
    """Integrate g(x, y) (n_y · flow) analytically along the four straight edges."""
    result = np.zeros(len(points))
    for normal_axis in range(2):
        along = points[:, 1 - normal_axis]
        for end in (0, 1):
            distance = end - points[:, normal_axis]
            if axis == normal_axis:
                integral = np.arctan((1 - along) / distance) + np.arctan(along / distance)
            else:
                integral = 0.5 * np.log((distance**2 + (1 - along)**2) / (distance**2 + along**2))
            result += (2 * end - 1) * flow[:, normal_axis] * integral
    return result / (2 * np.pi)


def project(u, v, volume_pairs, paths, depth, rng, *,
            wall_volume_pairs=None, wall_segments=None, guided=False):
    """Estimate the continuum pressure gradient at internal MAC faces."""
    if wall_volume_pairs is None:
        wall_volume_pairs = volume_pairs
    if any(count < 1 or count & (count - 1) for count in (volume_pairs, paths, wall_volume_pairs)) or depth < 1:
        raise ValueError("Volume pairs and paths must be powers of two, and depth must be positive")
    if wall_segments is not None and wall_segments < 1:
        raise ValueError("The number of segments per wall must be positive")
    u, v = closed_wall_velocity(u, v)
    n = u.shape[0]
    # A MAC pressure solve has no source for an already solenoidal field.
    # The bilinear reconstruction and stochastic quadrature can otherwise add noise.
    scale = max(np.max(np.abs(u)), np.max(np.abs(v)))
    rhs = divergence(u, v)
    if np.max(np.abs(rhs)) <= (8 * n * np.finfo(float).eps) * scale:
        return u, v
    guide = coarse_pressure_gradient(rhs) if guided else None
    volume_draws = sobol(2, volume_pairs, rng)
    path_draws = sobol(depth + 1, paths, rng)
    wall_draws = sobol(2, wall_volume_pairs, rng)
    boundary, weights = boundary_cache(u, v, path_draws, wall_draws, wall_segments, guide=guide)
    corrections = []
    for axis in range(2):
        # Sample just inside the domain. MAC faces on the walls already have prescribed speed.
        y, x = np.indices((n, n - 1) if axis == 0 else (n - 1, n))
        origin = (1, 0.5) if axis == 0 else (0.5, 1)
        points = (np.column_stack((x.ravel(), y.ravel())) + origin) / n
        component = []
        for start in range(0, len(points), 32):
            query = points[start:start + 32]
            volume = volume_gradient(u, v, query, volume_draws)[:, axis]
            direct = direct_wall_gradient(query, velocity(u, v, query), axis)
            walks = np.einsum("ij,j->i", green_gradient(query, boundary, axis), weights)
            component.append(volume + direct + (4 / paths) * walks)
        corrections.append(np.concatenate(component).reshape(x.shape))
    u[:, 1:-1] -= corrections[0]
    v[1:-1, :] -= corrections[1]
    return u, v
