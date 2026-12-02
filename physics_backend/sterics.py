"""Deterministic geometric steric descriptors for one molecular conformer.

Coordinates, radii, probe radii and ray distances are in angstrom; areas are in
square angstrom. These are geometric descriptors, not activation barriers,
transition states or reaction feasibility estimates. Only NumPy is required.
"""

from __future__ import annotations

import numpy as np


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_scalar(value: float, name: str, *, allow_zero: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(result) or (result < 0 if allow_zero else result <= 0):
        comparison = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {comparison}")
    return result


def _coordinates(coords: np.ndarray) -> np.ndarray:
    result = np.asarray(coords, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or result.shape[0] == 0:
        raise ValueError("coords must have shape (N, 3), with N >= 1")
    if not np.all(np.isfinite(result)):
        raise ValueError("coords must contain only finite values")
    return result


def _geometry(
    coords: np.ndarray, radii: np.ndarray, radius_scale: float, probe_radius: float
) -> tuple[np.ndarray, np.ndarray]:
    xyz = _coordinates(coords)
    radius = np.asarray(radii, dtype=np.float64)
    if radius.shape != (len(xyz),):
        raise ValueError("radii must have shape (N,)")
    if not np.all(np.isfinite(radius)) or np.any(radius <= 0):
        raise ValueError("radii must be finite and positive")
    scale = _finite_scalar(radius_scale, "radius_scale")
    probe = _finite_scalar(probe_radius, "probe_radius", allow_zero=True)
    effective = radius * scale + probe
    if not np.all(np.isfinite(effective)):
        raise ValueError("effective radii are not finite")
    return xyz, effective


def fibonacci_sphere(n_points: int = 128) -> np.ndarray:
    """Return deterministic approximately equal-area unit directions, (P, 3).

    Half-offset latitudes avoid duplicate poles. Local z is the polar axis;
    points are ordered from positive to negative z. Each sample represents the
    same solid angle, 4*pi/P. This is quadrature, not an exact sphere mesh.
    """
    count = _positive_integer(n_points, "n_points")
    index = np.arange(count, dtype=np.float64)
    z = 1.0 - 2.0 * (index + 0.5) / count
    azimuth = index * (np.pi * (3.0 - np.sqrt(5.0)))
    transverse = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((transverse * np.cos(azimuth), transverse * np.sin(azimuth), z))


def build_local_frames(coords: np.ndarray, *, tolerance: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Build one right-handed local frame per atom.

    ``frames[i, :, k]`` is local axis k expressed in global coordinates, so
    ``global_direction = frames[i] @ local_direction``. The z axis points to
    the nearest noncoincident atom; x points toward the nearest noncollinear
    atom after projection perpendicular to z; y = z cross x. Equal distances
    (rounded to 10 decimal places in angstrom squared) use atom order as a
    deterministic tie breaker. This is not invariant to atom renumbering.

    ``frame_quality`` is 2 for two geometry-defined axes, 1 for a collinear
    environment (azimuth supplied by a global-axis fallback), and 0 for an
    isolated/coincident environment (identity frame). Quality 2 frames are
    equivariant under proper rotations away from distance ties. In quality 1
    environments azimuth is intrinsically undefined; the complete collinear
    sphere geometry is azimuthally symmetric. Near-degenerate environments
    can change frames discontinuously and must not be treated as smooth axes.
    """
    xyz = _coordinates(coords)
    tol = _finite_scalar(tolerance, "tolerance")
    frames = np.repeat(np.eye(3)[None, :, :], len(xyz), axis=0)
    quality = np.zeros(len(xyz), dtype=np.int8)
    for atom, center in enumerate(xyz):
        offsets = xyz - center
        squared = np.einsum("ij,ij->i", offsets, offsets)
        order = np.argsort(np.round(squared, decimals=10), kind="stable")
        neighbors = order[squared[order] > tol * tol]
        if not len(neighbors):
            continue
        z_axis = offsets[neighbors[0]] / np.sqrt(squared[neighbors[0]])
        x_axis = None
        for neighbor in neighbors[1:]:
            unit = offsets[neighbor] / np.sqrt(squared[neighbor])
            perpendicular = unit - np.dot(unit, z_axis) * z_axis
            norm = np.linalg.norm(perpendicular)
            if norm > tol:
                x_axis = perpendicular / norm
                quality[atom] = 2
                break
        if x_axis is None:
            reference = np.eye(3)[np.argmin(np.abs(z_axis))]
            perpendicular = reference - np.dot(reference, z_axis) * z_axis
            x_axis = perpendicular / np.linalg.norm(perpendicular)
            quality[atom] = 1
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= np.linalg.norm(y_axis)
        # Reorthogonalize to suppress accumulated projection roundoff.
        x_axis = np.cross(y_axis, z_axis)
        frames[atom] = np.column_stack((x_axis, y_axis, z_axis))
    return frames, quality


def _surface(
    coords: np.ndarray,
    effective_radii: np.ndarray,
    frames: np.ndarray,
    frame_quality: np.ndarray,
    directions: np.ndarray,
    atom_block_size: int,
    neighbor_block_size: int,
    tolerance: float,
) -> dict[str, np.ndarray]:
    n_atoms, n_points = len(coords), len(directions)
    point_chunks, owner_chunks, weight_chunks = [], [], []
    fractions = np.zeros(n_atoms, dtype=np.float64)
    for start in range(0, n_atoms, atom_block_size):
        atom_ids = np.arange(start, min(start + atom_block_size, n_atoms))
        world = np.einsum("pc,akc->apk", directions, frames[atom_ids])
        points = coords[atom_ids, None, :] + effective_radii[atom_ids, None, None] * world
        points = points.reshape(-1, 3)
        owners = np.repeat(atom_ids, n_points)
        visible = np.ones(len(points), dtype=bool)
        for other_start in range(0, n_atoms, neighbor_block_size):
            other_ids = np.arange(other_start, min(other_start + neighbor_block_size, n_atoms))
            offsets = points[:, None, :] - coords[other_ids][None, :, :]
            distance_squared = np.einsum("pkc,pkc->pk", offsets, offsets)
            interior_radius = np.maximum(0.0, effective_radii[other_ids] - tolerance)
            covered = distance_squared < interior_radius[None, :] ** 2
            covered &= owners[:, None] != other_ids[None, :]
            # Coincident identical balls describe one union surface. Assign it
            # to the lowest atom index, rather than double-counting its area.
            center_offsets = coords[owners, None, :] - coords[other_ids][None, :, :]
            same_center = np.einsum("pkc,pkc->pk", center_offsets, center_offsets) <= tolerance**2
            same_radius = np.abs(effective_radii[owners, None] - effective_radii[other_ids]) <= tolerance
            duplicate = same_center & same_radius & (other_ids[None, :] < owners[:, None])
            visible &= ~np.any(covered | duplicate, axis=1)
        fractions[atom_ids] = visible.reshape(len(atom_ids), n_points).mean(axis=1)
        point_chunks.append(points[visible])
        owner_chunks.append(owners[visible])
        weight_chunks.append(4.0 * np.pi * effective_radii[owners[visible]] ** 2 / n_points)
    nominal_area = 4.0 * np.pi * effective_radii**2
    return {
        "surface_xyz": np.concatenate(point_chunks, axis=0),
        "surface_atom_index": np.concatenate(owner_chunks),
        "surface_area_weights": np.concatenate(weight_chunks),
        "exposed_fraction": fractions,
        "atom_surface_area": nominal_area * fractions,
        "effective_radii": effective_radii.copy(),
        "frames": frames,
        "frame_quality": frame_quality,
        "directions_local": directions,
    }


def sample_vdw_surface(
    coords: np.ndarray,
    radii: np.ndarray,
    *,
    n_points: int = 128,
    radius_scale: float = 1.0,
    probe_radius: float = 0.0,
    atom_block_size: int = 16,
    neighbor_block_size: int = 64,
    tolerance: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Sample exposed points on the union boundary of atomic spheres.

    A point is retained unless inside another sphere. Effective radii are
    ``radius_scale * radii + probe_radius``. With probe_radius=0 this is a vdW
    union-surface proxy. A positive probe_radius gives a Shrake--Rupley-style
    solvent-accessible surface (SASA) proxy, not solvent-excluded surface.
    Enclosed cavity surfaces are retained; accessibility from bulk solvent
    is not tested. Hydrogen inclusion is determined entirely by input atoms.

    Returns global ``surface_xyz`` (M,3), atom ``surface_atom_index`` (M,), equal-area quadrature
    ``surface_area_weights`` (M,), per-atom ``exposed_fraction`` and
    ``atom_surface_area`` (N,), effective radii, local frames and directions.
    Each retained point has weight 4*pi*effective_radius[owner]**2/n_points.
    Boundary tangencies do not occlude; tolerance is a radial tolerance in
    angstrom. Per-atom areas sum to the approximate union surface area.

    Pairwise work is O(N*N*P), but temporary arrays are bounded by the atom
    and neighbor block sizes, rather than allocating an (N,P,N) array.
    """
    xyz, effective = _geometry(coords, radii, radius_scale, probe_radius)
    atoms_per_block = _positive_integer(atom_block_size, "atom_block_size")
    neighbors_per_block = _positive_integer(neighbor_block_size, "neighbor_block_size")
    tol = _finite_scalar(tolerance, "tolerance")
    directions = fibonacci_sphere(n_points)
    frames, quality = build_local_frames(xyz)
    return _surface(xyz, effective, frames, quality, directions, atoms_per_block, neighbors_per_block, tol)


def compute_steric_features(
    coords: np.ndarray,
    radii: np.ndarray,
    *,
    n_directions: int = 128,
    surface_points: int = 128,
    radius_scale: float = 1.0,
    probe_radius: float = 0.0,
    ray_cutoff: float = 6.0,
    atom_block_size: int = 16,
    neighbor_block_size: int = 64,
    tolerance: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Return exposed surface samples and an atom-local directional map.

    ``ray_directions_local`` has shape (P,3). For atom i and direction d, a
    ray starts at ``coords[i] + effective_radius[i] * (frames[i] @ d)`` and
    continues outward. ``ray_entry_distance[i,p]`` is the distance from that
    start to the first intersection with ANY OTHER effective atomic sphere,
    clipped to ray_cutoff. It is zero if the start is inside another sphere.
    ``ray_hit[i,p]`` distinguishes a real hit (including one at the cutoff)
    from the finite no-hit sentinel ray_cutoff; no infinities are returned.
    Thus this map measures geometric clearance beyond the atom's own sphere,
    not distance from its nucleus. ``directional_occlusion_fraction`` is the
    mean ray_hit over directions; it depends explicitly on ray_cutoff.

    Surface outputs use the same names and conventions as sample_vdw_surface;
    its ``directions_local`` refers to surface sampling and may have a
    different length. Local frame degeneracy flags must accompany maps.
    All outputs are NumPy arrays suitable for an NPZ file.
    """
    xyz, effective = _geometry(coords, radii, radius_scale, probe_radius)
    cutoff = _finite_scalar(ray_cutoff, "ray_cutoff")
    atoms_per_block = _positive_integer(atom_block_size, "atom_block_size")
    neighbors_per_block = _positive_integer(neighbor_block_size, "neighbor_block_size")
    tol = _finite_scalar(tolerance, "tolerance")
    directions = fibonacci_sphere(n_directions)
    surface_directions = fibonacci_sphere(surface_points)
    frames, quality = build_local_frames(xyz)
    result = _surface(xyz, effective, frames, quality, surface_directions, atoms_per_block, neighbors_per_block, tol)
    entries = np.full((len(xyz), len(directions)), cutoff, dtype=np.float64)
    hits = np.zeros_like(entries, dtype=bool)
    for start in range(0, len(xyz), atoms_per_block):
        atom_ids = np.arange(start, min(start + atoms_per_block, len(xyz)))
        world = np.einsum("pc,akc->apk", directions, frames[atom_ids])
        best = entries[atom_ids].copy()
        any_hit = hits[atom_ids].copy()
        for other_start in range(0, len(xyz), neighbors_per_block):
            other_ids = np.arange(other_start, min(other_start + neighbors_per_block, len(xyz)))
            offsets = xyz[other_ids][None, :, :] - xyz[atom_ids, None, :]
            projection = np.einsum("apc,akc->apk", world, offsets)
            distance_squared = np.einsum("akc,akc->ak", offsets, offsets)
            perpendicular_squared = np.maximum(0.0, distance_squared[:, None, :] - projection**2)
            discriminant = effective[other_ids][None, None, :] ** 2 - perpendicular_squared
            half_chord = np.sqrt(np.maximum(0.0, discriminant))
            near = projection - half_chord - effective[atom_ids, None, None]
            far = projection + half_chord - effective[atom_ids, None, None]
            # Discriminant is in A^2, so convert the radial tolerance to A^2.
            discriminant_tolerance = 2.0 * effective[other_ids] * tol + tol**2
            intersects = (discriminant >= -discriminant_tolerance[None, None, :]) & (far >= -tol)
            intersects &= atom_ids[:, None, None] != other_ids[None, None, :]
            near = np.maximum(0.0, near)
            intersects &= near <= cutoff
            candidate = np.where(intersects, near, cutoff)
            best = np.minimum(best, candidate.min(axis=2))
            any_hit |= np.any(intersects, axis=2)
        entries[atom_ids] = best
        hits[atom_ids] = any_hit
    result.update({
        "ray_directions_local": directions,
        "ray_entry_distance": entries,
        "ray_hit": hits,
        "ray_cutoff": np.asarray(cutoff),
        "directional_occlusion_fraction": hits.mean(axis=1),
    })
    return result

