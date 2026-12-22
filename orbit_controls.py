"""Pointer-to-sphere projection and row-vector camera rotation."""
import numpy as np


def sphere_at_pointer(position, window_size, projection, distance, *, clamp=False):
    """Visible unit-sphere point relative to the planet center, in camera axes."""
    width, height = window_size
    x = (2 * float(position[0]) / width - 1) / float(projection[0])
    y = (1 - 2 * float(position[1]) / height) / float(projection[5])
    tangent_sq = 1.0 / (distance * distance - 1.0)
    offset_sq = x * x + y * y
    if offset_sq > tangent_sq:
        if not clamp:
            return None
        # Continue past the silhouette on a virtual trackball. Clamping
        # to a fixed tangent point would ignore radial drags outside the globe.
        radius = np.sqrt(offset_sq)
        angle = np.arccos(1.0 / distance) + 0.9 * np.arctan(radius / np.sqrt(tangent_sq) - 1.0)
        radial = np.sin(angle) / radius
        return np.array((x * radial, y * radial, np.cos(angle)), dtype=np.float64)
    a = 1.0 + offset_sq
    discriminant = max(0.0, 1.0 - offset_sq * (distance * distance - 1.0))
    travel = (distance - np.sqrt(discriminant)) / a
    point = np.array((x * travel, y * travel, distance - travel), dtype=np.float64)
    return point / np.linalg.norm(point)


def rotate_between(start, finish):
    """Shortest rotation that carries row-vector start onto finish."""
    dot = float(np.clip(np.dot(start, finish), -1.0, 1.0))
    if dot < -1.0 + 1e-10:
        perpendicular = np.eye(3)[np.argmin(np.abs(start))]
        axis = np.cross(start, perpendicular)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    x, y, z = np.cross(start, finish)
    skew = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    return (np.eye(3) + skew + (skew @ skew) / (1.0 + dot)).T


def orbit_view(basis, distance):
    view = np.eye(4, dtype='f4')
    view[:3, :3] = basis
    view[3, 2] = -distance
    return view.ravel()


def rotate_with_arrows(horizontal, vertical, seconds, distance=5.2):
    """Rotate toward a movement direction in the current camera plane."""
    length = float(np.hypot(horizontal, vertical))
    if length == 0.0:
        return np.eye(3)
    altitude_factor = float(np.clip(((max(1.0, distance) - 1.0) / 4.2)**0.8, 0.10, 1.0))
    angle = np.deg2rad(64.0) * altitude_factor * min(max(seconds, 0.0), 0.05)
    lateral = np.sin(angle) / length
    target = np.array((horizontal * lateral, vertical * lateral, np.cos(angle)))
    return rotate_between(np.array((0.0, 0.0, 1.0)), target)


def zoom_by_steps(distance, steps, minimum, maximum):
    """Scale altitude, so a scroll notch gets finer near the surface."""
    bounded_steps = float(np.clip(steps, -40.0, 40.0))
    altitude = (distance - 1.0) * np.exp(-0.14 * bounded_steps)
    return float(np.clip(1.0 + altitude, minimum, maximum))


def surface_tracking_weight(distance):
    """Blend from a free orbit to a surface-relative camera between 2.45 and 1.72."""
    mix = float(np.clip((2.45 - distance) / (2.45 - 1.72), 0.0, 1.0))
    return mix * mix * (3.0 - 2.0 * mix)
