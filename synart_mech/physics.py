"""Descriptor validity and phase-invariant orbital inputs for Synart.

No bond-electron matrix, product information, or between-fragment distance is
used here. Local coordinates are meaningful only where geometry/frame masks
say so. The old compact MO schema is [s, px, py, pz, energy, occupation/2,
higher_angular_norm, p_basis_present]. These coefficients describe a local
orbital projection, not a localized NBO interaction or a transition state.
"""
from __future__ import annotations

import torch


MODALITIES = ("esp", "steric", "orbital")
# Fourteen outer-product/scalar channels plus a p-norm scalar that survives
# an undefined angular direction (e.g. a quality-1 collinear local frame).
ORBITAL_INVARIANT_WIDTH = 15
PAIR_GEOMETRY_WIDTH = 10


def orbital_phase_invariants(values):
    """Return ten upper-triangle products of (s, px, py, pz), plus four scalars.

    A whole-MO sign change leaves these features invariant. Relative s-p and
    p-p signs within an atom are retained by the off-diagonal products. This
    does not resolve rotations of near-degenerate orbitals. Atom-local outer
    products lose inter-atomic relative phase; reconstructing phase-invariant
    pair products requires aligned orbital IDs and compatible atomic frames,
    which old compact NPZ files do not guarantee. No such pair term is invented.
    """
    if values.shape[-1] != 8:
        raise ValueError("Compact orbital input must have eight columns")
    coefficients = values[..., :4]
    products = coefficients[..., :, None] * coefficients[..., None, :]
    rows, columns = torch.triu_indices(4, 4, device=values.device)
    return torch.cat((products[..., rows, columns], values[..., 4:]), dim=-1)


def descriptor_masks(source, atom_mask):
    """Retain valid measured scalars even when no reliable direction exists.

    Geometry/frame validity is separate from scalar/token availability. In
    particular an isolated ion can have useful ESP and orbital information
    without geometry-defined axes. Nonfinite tokens are excluded, not imputed.
    """
    result = {}
    # Historical modality_mask columns are steric, ESP, orbital.
    column = {"steric": 0, "esp": 1, "orbital": 2}
    for name in MODALITIES:
        values = source[name]
        mask = source[name + "_mask"].bool() & atom_mask[..., None]
        mask = mask & torch.isfinite(values).all(dim=-1)
        if source.get("modality_mask") is not None:
            mask = mask & source["modality_mask"][..., column[name], None].bool()
        result[name] = mask
    return result


def _directional_atoms(source, atom_mask):
    quality = source.get("frame_quality")
    geometry = source.get("geometry_mask")
    if quality is None or geometry is None:
        return torch.zeros_like(atom_mask, dtype=torch.bool)
    return atom_mask.bool() & geometry.bool() & torch.isfinite(quality) & (quality == 2)


def descriptor_direction_masks(source, atom_mask, token_masks=None):
    """Separate masks for auditing usable direction coverage versus scalars."""
    token_masks = descriptor_masks(source, atom_mask) if token_masks is None else token_masks
    directional = _directional_atoms(source, atom_mask)
    result = {name: token_masks[name] & directional[..., None] for name in MODALITIES}
    result["orbital"] = result["orbital"] & (source["orbital"][..., 7] > 0)
    if source.get("orbital_direction_mask") is not None:
        result["orbital"] = result["orbital"] & source["orbital_direction_mask"].bool()
    return result


def prepare_descriptor(source, name, mask):
    """Remove masked data before any trainable transformation or outer product."""
    values = torch.where(mask[..., None], source[name], 0.0)
    directional = _directional_atoms(source, mask.any(-1))
    if name != "orbital":
        return torch.cat((torch.where(directional[..., None, None], values[..., :3], 0.0),
                          values[..., 3:]), dim=-1)
    p_norm = torch.linalg.vector_norm(values[..., 1:4], dim=-1)
    p_norm = torch.where(values[..., 7] > 0, p_norm, 0.0)
    direction_valid = (values[..., 7] > 0) & directional[..., None]
    if source.get("orbital_direction_mask") is not None:
        direction_valid = direction_valid & source["orbital_direction_mask"].bool()
    # A missing angular direction must not look like a measured p orientation.
    values = torch.cat((values[..., :1],
                        torch.where(direction_valid[..., None], values[..., 1:4], 0.0),
                        values[..., 4:7], direction_valid[..., None].to(values.dtype)), dim=-1)
    return torch.cat((orbital_phase_invariants(values), p_norm[..., None]), dim=-1)


def pair_geometry(source, atom_mask):
    """Symmetric, source-only intrafragment pair context, without a BE input.

    Columns: distance/6 angstrom, same_component, geometry_valid,
    direction_valid, local_unit_direction_sum[3], local_unit_direction_absdiff[3].
    ``frames[..., :, k]`` is local axis k in global coordinates, as documented
    by the preprocessing build_local_frames API. Only quality-2 frames supply
    directions; quality-1 azimuths have a global-axis fallback. All columns are
    zero between different components, whose relative poses are unknown.
    """
    batch, atoms = atom_mask.shape
    reference = source["esp"]
    result = reference.new_zeros(batch, atoms, atoms, PAIR_GEOMETRY_WIDTH)
    component = source.get("component_id")
    if component is None:
        return result
    pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
    same = (component[:, :, None] == component[:, None, :]) & pair_mask
    same = same & (component[:, :, None] >= 0) & (component[:, None, :] >= 0)
    result[..., 1] = same.to(result.dtype)
    coordinates = source.get("coordinates")
    geometry_mask = source.get("geometry_mask")
    quality = source.get("frame_quality")
    if coordinates is None or geometry_mask is None or quality is None:
        return result
    valid_atom = atom_mask & geometry_mask.bool() & torch.isfinite(coordinates).all(-1)
    valid_atom = valid_atom & torch.isfinite(quality) & (quality > 0)
    coordinates = torch.where(valid_atom[..., None], coordinates, 0.0)
    offsets = coordinates[:, None, :, :] - coordinates[:, :, None, :]
    distance = torch.linalg.vector_norm(offsets, dim=-1)
    valid = same & valid_atom[:, :, None] & valid_atom[:, None, :]
    result[..., 0] = torch.where(valid, distance / 6.0, 0.0)
    result[..., 2] = valid.to(result.dtype)
    frames = source.get("frames")
    if frames is None:
        return result
    frame_valid = valid_atom & (quality == 2) & torch.isfinite(frames).all(dim=(-2, -1))
    frames = torch.where(frame_valid[..., None, None], frames, 0.0)
    direction_valid = valid & frame_valid[:, :, None] & frame_valid[:, None, :] & (distance > 1e-8)
    unit = offsets / distance.clamp_min(1e-8)[..., None]
    local_first = torch.einsum("bikc,bijk->bijc", frames, unit)
    local_second = torch.einsum("bjkc,bijk->bijc", frames, -unit)
    symmetric = torch.cat((local_first + local_second, (local_first - local_second).abs()), dim=-1)
    result[..., 3] = direction_valid.to(result.dtype)
    result[..., 4:] = torch.where(direction_valid[..., None], symmetric, 0.0)
    return result
