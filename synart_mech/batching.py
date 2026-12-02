"""CPU collation and deterministic distributed batches for source-only training.

No target descriptors or BE enter ``inputs``. BE is an external ledger tensor.
The distributed sampler assigns each real sample to exactly one rank per epoch;
zero-weight copies only equalize the number of collective training steps.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
import torch
from torch.utils.data.distributed import DistributedSampler


INPUT_KEYS = ("atomic_numbers", "atom_stereo", "atom_stereo_verified_mask", "component_id",
              "coordinates", "frames", "frame_quality", "geometry_mask", "modality_mask",
              "orbital_direction_mask", "esp", "esp_mask", "steric", "steric_mask",
              "orbital", "orbital_mask")
MODALITY_WIDTHS = {"esp": 5, "steric": 5, "orbital": 8}
_INTEGER_KEYS = {"atomic_numbers", "atom_stereo", "component_id", "frame_quality"}


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _capacity(requested, minimum, name):
    if requested is None:
        return minimum
    result = _integer(requested, name)
    if result < minimum:
        raise ValueError(f"{name}={result} is smaller than required size {minimum}; no truncation is allowed")
    return result


def collate_records(records, *, max_atoms=256, max_event_edits=32,
                    pad_atoms_to=None, pad_tokens_to=None):
    """Return padded CPU tensors without moving candidate generation into workers.

    ``pad_atoms_to`` is an exact optional capacity, not a rounding multiple.
    ``pad_tokens_to`` is an exact capacity shared by all modalities, or a mapping
    from esp/steric/orbital to capacities. Unknown conditions use false masks.
    Prefix step s contains only the first s edits; the full event is committed
    externally. An unchanged event does not imply a route STOP label.
    """
    records = list(records)
    if not records:
        raise ValueError("Cannot collate an empty batch")
    max_atoms = _integer(max_atoms, "max_atoms")
    max_event_edits = _integer(max_event_edits, "max_event_edits", 0)
    if isinstance(pad_tokens_to, Mapping):
        unknown = set(pad_tokens_to) - set(MODALITY_WIDTHS)
        if unknown:
            raise ValueError(f"Unknown pad_tokens_to modalities: {sorted(unknown)}")
        token_request = dict(pad_tokens_to)
    else:
        token_request = {name: pad_tokens_to for name in MODALITY_WIDTHS}
    counts, edits, weights, record_indices = [], [], [], []
    for position, record in enumerate(records):
        status = record.get("status")
        if status == "stereo_changed":
            raise ValueError("stereo_changed requires a supported stereo action head; it cannot be an unchanged-event label")
        if status not in {"changed", "unchanged"}:
            raise ValueError(f"Record {position} has unsupported/missing status: {status!r}")
        source = record["source"]
        missing = set(INPUT_KEYS) - source.keys()
        if missing:
            raise ValueError(f"Record {position} is missing source fields: {sorted(missing)}")
        n = len(source["atomic_numbers"])
        if n < 1 or n > max_atoms:
            raise ValueError(f"Record {position} has {n} atoms, exceeds supported max_atoms={max_atoms}; explicitly increase max_atoms after audit; never silently skip")
        event = record["event"]
        if event.status != status:
            raise ValueError(f"Record {position} status disagrees with its event")
        row = [(int(e.i), int(e.j), int(e.delta)) for e in event.edits]
        if len(row) > max_event_edits:
            raise ValueError(f"Record {position} has {len(row)} edits, exceeds max_event_edits={max_event_edits}; explicitly increase it after audit")
        if any(not (0 <= i <= j < n and d in (-2, -1, 1, 2)) for i, j, d in row):
            raise ValueError("Event contains an invalid edit or refers outside its real atom inventory")
        weight = record.get("_sample_weight", 1.0)
        if isinstance(weight, (bool, np.bool_)) or not isinstance(weight, (int, float, np.integer, np.floating)) or not np.isfinite(weight) or weight < 0:
            raise ValueError("_sample_weight must be finite and nonnegative")
        index = record.get("_record_index", position)
        record_indices.append(_integer(index, "_record_index", 0))
        counts.append(n)
        edits.append(row)
        weights.append(float(weight))
    batch = len(records)
    atoms = _capacity(pad_atoms_to, max(counts), "pad_atoms_to")
    if atoms > max_atoms:
        raise ValueError("pad_atoms_to exceeds max_atoms; explicitly increase max_atoms")
    token_lengths = {}
    for name, width in MODALITY_WIDTHS.items():
        actual = []
        for record, n in zip(records, counts):
            values = np.asarray(record["source"][name])
            if values.ndim != 3 or values.shape[0] != n or values.shape[-1] != width:
                raise ValueError(f"{name} must have shape (N,L,{width})")
            actual.append(values.shape[1])
        token_lengths[name] = _capacity(token_request.get(name), max(1, max(actual)), f"pad_tokens_to[{name}]")
    tails = {"atomic_numbers": (), "atom_stereo": (), "atom_stereo_verified_mask": (),
             "component_id": (), "coordinates": (3,), "frames": (3, 3),
             "frame_quality": (), "geometry_mask": (), "modality_mask": (3,)}
    for name, width in MODALITY_WIDTHS.items():
        tails[name] = (token_lengths[name], width)
        tails[name + "_mask"] = (token_lengths[name],)
    tails["orbital_direction_mask"] = (token_lengths["orbital"],)
    source = {}
    for name in INPUT_KEYS:
        dtype = np.bool_ if name.endswith("_mask") else np.int64 if name in _INTEGER_KEYS else np.float32
        output = np.zeros((batch, atoms, *tails[name]), dtype=dtype)
        for b, (record, n) in enumerate(zip(records, counts)):
            value = np.asarray(record["source"][name])
            if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite numeric data")
            modality = next((m for m in MODALITY_WIDTHS if name in (m, m + "_mask")), None)
            if name == "orbital_direction_mask":
                modality = "orbital"
            if modality is not None:
                length = np.asarray(record["source"][modality]).shape[1]
                expected = (n, length, MODALITY_WIDTHS[modality]) if name == modality else (n, length)
            else:
                expected = (n, *tails[name])
            if value.shape != expected:
                raise ValueError(f"{name} shape mismatch: expected {expected}, got {value.shape}")
            if name.endswith("_mask") and not np.isin(value, (0, 1)).all():
                raise ValueError(f"{name} must be boolean")
            if name in _INTEGER_KEYS and value.dtype.kind not in "iu":
                raise ValueError(f"{name} must be integer")
            if modality is not None:
                output[b, :n, :value.shape[1]] = value
            else:
                output[b, :n] = value
        source[name] = torch.from_numpy(output)
    atom_counts = torch.tensor(counts, dtype=torch.long)
    atom_mask = torch.arange(atoms)[None] < atom_counts[:, None]
    temperatures, temperature_masks = [], []
    for record in records:
        condition = record.get("condition", {})
        known = condition.get("temperature_mask", False)
        if not isinstance(known, (bool, np.bool_)):
            raise ValueError("temperature_mask must be boolean")
        value = condition.get("temperature_kelvin", 0.0)
        if known and (isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value) or value <= 0):
            raise ValueError("Known temperature must be finite positive Kelvin")
        temperatures.append(float(value) if known else 0.0)
        temperature_masks.append(bool(known))
    inputs = {"source": source, "atom_mask": atom_mask,
              "temperature_kelvin": torch.tensor(temperatures, dtype=torch.float32),
              "temperature_mask": torch.tensor(temperature_masks, dtype=torch.bool)}
    # Optional vector conditions are explicit and never inferred from labels.
    condition_rows = []
    for record in records:
        condition = record.get("condition", {})
        values = record.get("conditions", condition.get("conditions"))
        mask = record.get("condition_mask", condition.get("condition_mask"))
        condition_rows.append((values, mask))
    widths = {len(np.asarray(v)) for v, _ in condition_rows if v is not None and np.asarray(v).ndim == 1}
    if any(v is not None and np.asarray(v).ndim != 1 for v, _ in condition_rows) or len(widths) > 1:
        raise ValueError("Extra conditions must be vectors with a shared width")
    if widths:
        width = widths.pop()
        values = np.zeros((batch, width), dtype=np.float32)
        masks = np.zeros((batch, width), dtype=bool)
        for b, (value, mask) in enumerate(condition_rows):
            if value is None:
                if mask is not None:
                    raise ValueError("condition_mask without conditions")
                continue
            value, mask = np.asarray(value), np.asarray(mask)
            if mask.shape != value.shape or not np.isin(mask, (0, 1)).all():
                raise ValueError("Extra conditions require an explicit matching boolean condition_mask")
            if value.dtype.kind not in "iuf" or not np.isfinite(value[mask.astype(bool)]).all():
                raise ValueError("Known extra conditions must be finite numeric values")
            masks[b] = mask.astype(bool)
            values[b] = np.where(masks[b], value, 0)
        inputs["conditions"], inputs["condition_mask"] = torch.from_numpy(values), torch.from_numpy(masks)
    elif any(mask is not None for _, mask in condition_rows):
        raise ValueError("condition_mask without conditions")
    length = max(map(len, edits))
    events = torch.zeros(batch, length, 3, dtype=torch.long)
    event_mask = torch.zeros(batch, length, dtype=torch.bool)
    prefixes = torch.zeros(batch, length + 1, length, 3, dtype=torch.long)
    prefix_mask = torch.zeros(batch, length + 1, length, dtype=torch.bool)
    prefix_step_mask = torch.zeros(batch, length + 1, dtype=torch.bool)
    centers = torch.zeros(batch, atoms, dtype=torch.float32)
    be = torch.zeros(batch, atoms, atoms, dtype=torch.float32)
    generator_mask = torch.ones(batch, dtype=torch.bool)
    feasibility_labels = torch.zeros(batch, dtype=torch.float32)
    feasibility_mask = torch.zeros(batch, dtype=torch.bool)
    stop_labels = torch.zeros(batch, dtype=torch.float32)
    stop_mask = torch.zeros(batch, dtype=torch.bool)
    for b, (record, n, row, weight) in enumerate(zip(records, counts, edits, weights)):
        matrix = np.asarray(record["source"]["be"])
        if matrix.shape != (n, n) or matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all():
            raise ValueError("External BE ledger must be finite with shape (N,N)")
        be[b, :n, :n] = torch.as_tensor(matrix, dtype=torch.float32)
        if row:
            events[b, :len(row)] = torch.tensor(row, dtype=torch.long)
            event_mask[b, :len(row)] = True
            for i, j, _ in row:
                centers[b, i] = centers[b, j] = 1
        for step in range(len(row) + 1):
            prefixes[b, step, :step] = events[b, :step]
            prefix_mask[b, step, :step] = True
        supervised = record.get("feasibility_mask", False)
        if not isinstance(supervised, (bool, np.bool_)):
            raise ValueError("feasibility_mask must be boolean")
        label = record.get("feasibility_label")
        if label is not None and (isinstance(label, (bool, np.bool_)) or label not in (0, 1)):
            raise ValueError("feasibility_label must be 0, 1 or None")
        if supervised and label is None:
            raise ValueError("Supervised feasibility requires an explicit label")
        if label is not None:
            feasibility_labels[b] = float(label)
        feasibility_mask[b] = bool(supervised and weight > 0)
        stop = record.get("is_stop_label")
        if stop is not None and not isinstance(stop, (bool, np.bool_)):
            raise ValueError("is_stop_label must be an explicit boolean or None")
        if stop is not None:
            stop_labels[b] = float(stop)
            stop_mask[b] = weight > 0
        is_terminal = bool(stop) if stop is not None else False
        if is_terminal and row:
            raise ValueError("An explicit STOP cannot also contain a chemical event")
        generator_mask[b] = weight > 0 and not (supervised and label == 0) and not is_terminal
        prefix_step_mask[b, :len(row) + 1] = generator_mask[b]
    return {"inputs": inputs, "be": be, "events": events, "event_mask": event_mask,
            "prefix_inputs": prefixes, "prefix_mask": prefix_mask, "prefix_step_mask": prefix_step_mask,
            "atom_counts": atom_counts, "center_targets": centers, "generator_mask": generator_mask,
            "center_mask": atom_mask & generator_mask[:, None],
            "ranking_mask": generator_mask.clone(),
            "feasibility_labels": feasibility_labels, "feasibility_mask": feasibility_mask,
            "stop_labels": stop_labels, "stop_mask": stop_mask,
            "sample_weight": torch.tensor(weights, dtype=torch.float32),
            "record_indices": torch.tensor(record_indices, dtype=torch.long)}


class BucketBatchSampler(DistributedSampler):
    """Global atom buckets then equal-step rank allocation, with no real repeats.

    ``token_budget`` bounds padded atom tokens: batch_count * max_atoms_in_batch.
    A single item above budget is emitted intact as a singleton. Atom/model
    limits are enforced by collate_records, never by dropping a sample. This
    budget is not a GPU memory estimate; descriptor lengths and quadratic
    pair/candidate tensors also consume memory.

    Every global batch is real once. Missing ranks in the final group receive
    a duplicate carrier batch with weight zero. The caller MUST weight every
    objective/metric by sample_weight, and normalize across ranks appropriately.
    Pass this object as DataLoader(batch_sampler=...), not as sampler=.
    """
    def __init__(self, dataset, atom_counts, batch_size, token_budget=0,
                 boundaries=(64, 128, 256), num_replicas=1, rank=0,
                 seed=2026, shuffle=True):
        replicas = _integer(num_replicas, "num_replicas")
        rank = _integer(rank, "rank", 0)
        if rank >= replicas:
            raise ValueError("rank must be smaller than num_replicas")
        super().__init__(dataset, num_replicas=replicas, rank=rank,
                         shuffle=shuffle, seed=_integer(seed, "seed", 0), drop_last=False)
        self.batch_size = _integer(batch_size, "batch_size")
        self.token_budget = _integer(token_budget, "token_budget", 0)
        self.boundaries = tuple(_integer(value, "boundary") for value in boundaries)
        if tuple(sorted(set(self.boundaries))) != self.boundaries:
            raise ValueError("boundaries must be strictly increasing")
        counts = np.asarray(atom_counts)
        if counts.shape != (len(dataset),) or counts.dtype.kind not in "iu" or np.any(counts < 1):
            raise ValueError("atom_counts must contain one positive integer per dataset item")
        self.atom_counts = counts.astype(np.int64, copy=True)
        self._global_batches_cache = None

    def set_epoch(self, epoch):
        super().set_epoch(_integer(epoch, "epoch", 0))
        self._global_batches_cache = None

    def _global_batches(self):
        if self._global_batches_cache is not None:
            return self._global_batches_cache
        rng = np.random.default_rng(self.seed + self.epoch)
        bucket_ids = np.searchsorted(self.boundaries, self.atom_counts, side="left")
        batches = []
        for bucket in range(len(self.boundaries) + 1):
            indices = np.flatnonzero(bucket_ids == bucket)
            if self.shuffle:
                rng.shuffle(indices)
            current, largest = [], 0
            for raw_index in indices:
                index = int(raw_index)
                proposed_largest = max(largest, int(self.atom_counts[index]))
                over_budget = self.token_budget and (len(current) + 1) * proposed_largest > self.token_budget
                if current and (len(current) >= self.batch_size or over_budget):
                    batches.append(current)
                    current, largest = [], 0
                current.append(index)
                largest = max(largest, int(self.atom_counts[index]))
            if current:
                batches.append(current)
        if self.shuffle:
            order = rng.permutation(len(batches))
            batches = [batches[int(i)] for i in order]
        self._global_batches_cache = batches
        return batches

    def __len__(self):
        return math.ceil(len(self._global_batches()) / self.num_replicas)

    def __iter__(self):
        batches = self._global_batches()
        for group in range(len(self)):
            global_index = group * self.num_replicas + self.rank
            if global_index < len(batches):
                yield [(index, 1.0) for index in batches[global_index]]
            else:
                yield [(index, 0.0) for index in batches[-1]]




