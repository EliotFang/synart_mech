"""Source-only three-descriptor encoder and autoregressive edit-event model.

BE is never an encoder input or learned generation target. The caller supplies
candidate (atom_i, atom_j, electron_delta) edits and their external legality
mask. COMMIT finishes one event; an empty event is unchanged, not route STOP.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import resources
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .physics import (MODALITIES, ORBITAL_INVARIANT_WIDTH, PAIR_GEOMETRY_WIDTH,
                      descriptor_direction_masks, descriptor_masks, pair_geometry, prepare_descriptor)


@dataclass
class ModelConfig:
    d_model: int = 96
    heads: int = 4
    token_layers: int = 2
    atom_layers: int = 2
    fusion_layers: int = 2
    decoder_layers: int = 2
    scorer_layers: int = 2
    ff_multiplier: int = 4
    dropout: float = 0.1
    token_chunk_size: int = 128
    max_event_edits: int = 32
    max_atomic_number: int = 118
    condition_width: int = 0
    share_modal_token_layers: bool = False
    share_modal_atom_layers: bool = False
    share_fusion_destinations: bool = False
    share_event_feed_forward: bool = False
    activation_checkpointing: bool = False

    def __post_init__(self):
        for name in ("d_model", "heads", "token_layers", "atom_layers", "fusion_layers",
                     "decoder_layers", "scorer_layers", "ff_multiplier", "token_chunk_size",
                     "max_event_edits", "max_atomic_number"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("share_modal_token_layers", "share_modal_atom_layers",
                     "share_fusion_destinations", "share_event_feed_forward",
                     "activation_checkpointing"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if self.d_model % self.heads:
            raise ValueError("d_model must be divisible by heads")
        if (not 0 <= self.dropout < 1 or isinstance(self.condition_width, bool)
                or not isinstance(self.condition_width, int) or self.condition_width < 0):
            raise ValueError("Require dropout in [0, 1) and nonnegative condition_width")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value=None, preset=None):
        """Resolve an external preset followed by explicit field overrides.

        Old bare dictionaries override ``small``. Checkpoints should save the
        resolved ``to_dict()`` so later preset edits cannot alter architecture.
        """
        return cls(**resolve_model_config(value, preset=preset))


def load_model_presets(path=None):
    """Load editable JSON from the package, or an explicitly supplied file.

    Package resources work in installed wheels; no working directory or
    machine-specific absolute path is embedded in the model.
    """
    document = (Path(path).read_text(encoding="utf-8-sig") if path is not None
                else resources.files(__package__).joinpath("model_presets.json").read_text(encoding="utf-8"))
    data = json.loads(document)
    if data.get("schema_version") != 1 or not isinstance(data.get("presets"), dict):
        raise ValueError("Expected model preset schema_version=1 and a presets object")
    return data["presets"]


def resolve_model_config(value=None, preset=None, *, presets_path=None):
    """Return resolved model fields; explicit values always override the preset."""
    if value is not None and not isinstance(value, dict):
        raise TypeError("Model configuration must be a dictionary")
    overrides = dict(value or {})
    embedded = overrides.pop("preset", None)
    if preset is not None and embedded is not None and preset != embedded:
        raise ValueError("Conflicting model preset names")
    name = preset if preset is not None else (embedded if embedded is not None else "small")
    presets = load_model_presets(presets_path)
    if not isinstance(name, str) or name not in presets:
        raise ValueError(f"Unknown model preset: {name!r}; choose from {sorted(presets)}")
    fields = presets[name].get("model")
    if not isinstance(fields, dict):
        raise ValueError(f"Preset {name!r} requires a model object")
    return {**fields, **overrides}


def estimate_parameter_count(config):
    """Analytical unique-parameter count, not a runtime or memory benchmark.

    Counts this architecture's trainable tensors, deduplicating the explicitly
    shared blocks. Activation memory and optimizer state are separate costs.
    """
    d, f = config.d_model, config.ff_multiplier
    attention = 4 * d * d + 4 * d
    feed = 2 * f * d * d + (f + 1) * d
    self_block = attention + feed + 4 * d
    cross_block = self_block + 2 * d
    identity = (config.max_atomic_number + 1 + 4) * d
    temperature = d * d + 4 * d
    conditions = d * d + (2 * config.condition_width + 2) * d if config.condition_width else 0
    projections_and_pools = (5 + 5 + ORBITAL_INVARIANT_WIDTH + 9 + 3) * d + 3 * attention
    token_factor = 1 if config.share_modal_token_layers else 3
    atom_factor = 1 if config.share_modal_atom_layers else 3
    modal_layers = (token_factor * config.token_layers + atom_factor * config.atom_layers) * self_block
    fusion_factor = 1 if config.share_fusion_destinations else 3
    fusion = fusion_factor * config.fusion_layers * cross_block + 3 * d * d + 10 * d
    edit = 4 * d * d + (PAIR_GEOMETRY_WIDTH + 8) * d
    event_block = self_block + cross_block - (feed if config.share_event_feed_forward else 0)
    events = (config.decoder_layers + config.scorer_layers) * event_block
    heads = d * d + d + 4 * (d + 1) + d * d + 4 * d + 1
    return (identity + temperature + conditions + projections_and_pools + modal_layers + fusion
            + 2 * edit + 2 * d + (config.max_event_edits + 1) * d + events + heads)


class MultiheadAttention(nn.Module):
    """Explicit masks and float32 normalization, including all-missing context."""

    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.d_model // config.heads
        self.q_projection = nn.Linear(config.d_model, config.d_model)
        self.k_projection = nn.Linear(config.d_model, config.d_model)
        self.v_projection = nn.Linear(config.d_model, config.d_model)
        self.output_projection = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, query, memory, query_mask, memory_mask, causal=False):
        batch, queries, width = query.shape
        keys = memory.shape[1]
        query = query.masked_fill(~query_mask[..., None], 0)
        memory = memory.masked_fill(~memory_mask[..., None], 0)
        def heads(value):
            return value.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        q = heads(self.q_projection(query))
        k = heads(self.k_projection(memory))
        v = heads(self.v_projection(memory))
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        permitted = memory_mask[:, None, None, :].expand(batch, 1, queries, keys)
        if causal:
            permitted = permitted & torch.ones(queries, keys, dtype=torch.bool,
                                                device=query.device).tril()[None, None]
        weights = scores.masked_fill(~permitted, torch.finfo(scores.dtype).min).softmax(dim=-1)
        weights = weights * permitted
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mixed = torch.matmul(self.dropout(weights).to(v.dtype), v)
        mixed = mixed.transpose(1, 2).reshape(batch, queries, width)
        valid = query_mask & permitted.any(-1).squeeze(1)
        return self.output_projection(mixed).masked_fill(~valid[..., None], 0)


class AttentionLayer(nn.Module):
    def __init__(self, config, *, cross=False):
        super().__init__()
        self.cross = cross
        self.activation_checkpointing = config.activation_checkpointing
        self.query_norm = nn.LayerNorm(config.d_model)
        self.memory_norm = nn.LayerNorm(config.d_model) if cross else nn.Identity()
        self.attention = MultiheadAttention(config)
        self.feed_norm = nn.LayerNorm(config.d_model)
        self.feed_forward = nn.Sequential(nn.Linear(config.d_model, config.d_model * config.ff_multiplier),
                                          nn.GELU(), nn.Dropout(config.dropout),
                                          nn.Linear(config.d_model * config.ff_multiplier, config.d_model))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, values, mask, memory=None, memory_mask=None, causal=False):
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            # Pass tensors directly to a bound method: no loop-variable closure
            # and no reentrant-autograd restrictions with reused shared layers.
            return checkpoint(self._forward_impl, values, mask, memory, memory_mask, causal,
                              use_reentrant=False)
        return self._forward_impl(values, mask, memory, memory_mask, causal)

    def _forward_impl(self, values, mask, memory=None, memory_mask=None, causal=False):
        normalized = self.query_norm(values)
        context = self.memory_norm(memory) if self.cross else normalized
        context_mask = memory_mask if self.cross else mask
        values = values + self.dropout(self.attention(normalized, context, mask, context_mask, causal))
        values = values + self.dropout(self.feed_forward(self.feed_norm(values)))
        return values.masked_fill(~mask[..., None], 0)


class DescriptorEncoder(nn.Module):
    def __init__(self, input_width, config, *, shared_local_layers=None, shared_atom_layers=None):
        super().__init__()
        self.config = config
        self.input_projection = nn.Sequential(nn.Linear(input_width, config.d_model), nn.GELU(),
                                              nn.LayerNorm(config.d_model))
        self.local_layers = (shared_local_layers if shared_local_layers is not None else
                             nn.ModuleList(AttentionLayer(config) for _ in range(config.token_layers)))
        self.pool_token = nn.Parameter(torch.randn(1, 1, config.d_model) * 0.02)
        self.pool_attention = MultiheadAttention(config)
        self.atom_layers = (shared_atom_layers if shared_atom_layers is not None else
                            nn.ModuleList(AttentionLayer(config) for _ in range(config.atom_layers)))

    def forward(self, descriptors, token_mask, atom_identity):
        batch, atoms, tokens, width = descriptors.shape
        if tokens < 1:
            raise ValueError("Pad absent modalities with one masked token")
        flat_values = descriptors.reshape(batch * atoms, tokens, width)
        flat_masks = token_mask.reshape(batch * atoms, tokens)
        pooled = []
        for offset in range(0, batch * atoms, self.config.token_chunk_size):
            mask = flat_masks[offset:offset + self.config.token_chunk_size]
            values = self.input_projection(flat_values[offset:offset + self.config.token_chunk_size])
            values = values.masked_fill(~mask[..., None], 0)
            for layer in self.local_layers:
                values = layer(values, mask)
            pooled.append(self.pool_attention(self.pool_token.expand(values.shape[0], -1, -1),
                                               values, mask.any(-1, keepdim=True), mask)[:, 0])
        available = token_mask.any(-1)
        values = torch.cat(pooled, dim=0).reshape(batch, atoms, -1) + atom_identity
        values = values.masked_fill(~available[..., None], 0)
        for layer in self.atom_layers:
            values = layer(values, available)
        return values, available


class EditEmbedding(nn.Module):
    """Symmetric atom-pair input, delta identity, and a diagonal-edit marker."""
    def __init__(self, config):
        super().__init__()
        self.delta_embedding = nn.Embedding(4, config.d_model)
        self.projection = nn.Sequential(nn.Linear(4 * config.d_model + 1 + PAIR_GEOMETRY_WIDTH, config.d_model),
                                        nn.GELU(), nn.LayerNorm(config.d_model))

    def forward(self, encoding, edits, mask):
        atoms, atom_mask = encoding["atoms"], encoding["atom_mask"]
        if edits.ndim != 3 or edits.shape[-1] != 3 or tuple(mask.shape) != tuple(edits.shape[:2]):
            raise ValueError("Edits must have shape [batch, count, 3] and matching mask")
        original_indices = edits[..., :2]
        indices = original_indices.long()
        delta = edits[..., 2]
        valid_delta = (delta[..., None] == delta.new_tensor([-2, -1, 1, 2])).any(-1)
        valid_indices = torch.isfinite(original_indices).all(-1) & (original_indices == indices).all(-1)
        valid_indices = valid_indices & (indices >= 0).all(-1) & (indices < atoms.shape[1]).all(-1)
        valid_indices = valid_indices & (indices[..., 0] <= indices[..., 1])
        if torch.any(mask & ~(valid_indices & valid_delta)):
            raise ValueError("Active edits need 0 <= i <= j < N and delta in {-2,-1,1,2}")
        indices = indices.clamp(0, max(0, atoms.shape[1] - 1))
        i, j = indices.unbind(-1)
        first_valid = atom_mask.gather(1, i)
        second_valid = atom_mask.gather(1, j)
        if torch.any(mask & ~(first_valid & second_valid)):
            raise ValueError("Active edits cannot reference padded atoms")
        first = atoms.gather(1, i[..., None].expand(-1, -1, atoms.shape[-1]))
        second = atoms.gather(1, j[..., None].expand(-1, -1, atoms.shape[-1]))
        delta_index = torch.zeros_like(delta, dtype=torch.long)
        for index, value in enumerate((-2, -1, 1, 2)):
            delta_index = torch.where(delta == value, index, delta_index)
        geometry = encoding.get("geometry_pair")
        if geometry is None:
            local_context = atoms.new_zeros(*mask.shape, PAIR_GEOMETRY_WIDTH)
        else:
            batch_index = torch.arange(atoms.shape[0], device=atoms.device)[:, None]
            local_context = geometry[batch_index, i, j]
        combined = torch.cat((first + second, (first - second).abs(), first * second,
                              self.delta_embedding(delta_index), (i == j)[..., None].to(atoms.dtype),
                              local_context.to(atoms.dtype)), dim=-1)
        return self.projection(combined).masked_fill(~mask[..., None], 0)


class EventAttentionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.event_attention = AttentionLayer(config)
        self.source_attention = AttentionLayer(config, cross=True)
        if config.share_event_feed_forward:
            # Two attention operations retain independent Q/K/V, norms and
            # residuals; only their FFN weights are tied within this event layer.
            self.source_attention.feed_forward = self.event_attention.feed_forward

    def forward(self, events, mask, encoding, *, causal):
        events = self.event_attention(events, mask, causal=causal)
        return self.source_attention(events, mask, encoding["atoms"], encoding["atom_mask"])


class MechanismModel(nn.Module):
    """Three equal descriptor streams, event policy, and separate event scorer.

    ``encode(batch)`` accepts source arrays, atom_mask and optional temperature,
    temperature_mask, conditions, condition_mask. ``decode`` returns A edit
    logits plus one COMMIT logit. ``score_events`` evaluates complete candidate
    events. Its feasibility logit requires real labeled supervision and is not
    a calibrated experimental success probability by construction.
    """
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        config = self.config
        width = config.d_model
        self.atomic_embedding = nn.Embedding(config.max_atomic_number + 1, width, padding_idx=0)
        self.stereochemistry_embedding = nn.Embedding(4, width, padding_idx=0)
        self.temperature_embedding = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.condition_embedding = (nn.Sequential(nn.Linear(2 * config.condition_width, width), nn.SiLU(),
                                                   nn.Linear(width, width)) if config.condition_width else None)
        self.encoders = nn.ModuleDict()
        first_encoder = None
        for name in MODALITIES:
            encoder = DescriptorEncoder(ORBITAL_INVARIANT_WIDTH if name == "orbital" else 5, config,
                shared_local_layers=(first_encoder.local_layers if first_encoder is not None
                                     and config.share_modal_token_layers else None),
                shared_atom_layers=(first_encoder.atom_layers if first_encoder is not None
                                    and config.share_modal_atom_layers else None))
            self.encoders[name] = encoder
            if first_encoder is None:
                first_encoder = encoder
        self.modality_embedding = nn.Parameter(torch.randn(3, width) * 0.02)
        # Three destination computations read the other two streams: six
        # directed channels, synchronous updates. Optional weight sharing ties
        # destinations at one depth, never separate depths or modality states.
        self.cross_modal_layers = nn.ModuleList()
        for _ in range(config.fusion_layers):
            blocks = {}
            for name in MODALITIES:
                blocks[name] = (next(iter(blocks.values())) if blocks and config.share_fusion_destinations
                                else AttentionLayer(config, cross=True))
            self.cross_modal_layers.append(nn.ModuleDict(blocks))
        self.fusion_projection = nn.Linear(3 * width, width)
        self.availability_embedding = nn.Linear(3, width)
        self.atom_output_norm = nn.LayerNorm(width)
        self.center_proposal = nn.Linear(width, 1)
        self.policy_edit_embedding = EditEmbedding(config)
        self.policy_begin = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.event_position = nn.Embedding(config.max_event_edits + 1, width)
        self.decoder = nn.ModuleList(EventAttentionLayer(config) for _ in range(config.decoder_layers))
        self.policy_query = nn.Linear(width, width)
        self.commit_head = nn.Linear(width, 1)
        self.score_edit_embedding = EditEmbedding(config)
        self.score_begin = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.event_scorer = nn.ModuleList(EventAttentionLayer(config) for _ in range(config.scorer_layers))
        self.ranking_head = nn.Linear(width, 1)
        self.feasibility_head = nn.Linear(width, 1)
        self.terminal_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                          nn.SiLU(), nn.Linear(width, 1))

    def encode(self, batch, atom_mask=None, temperature=None, temperature_mask=None,
               conditions=None, condition_mask=None):
        source = batch.get("source", batch)
        atom_mask = batch.get("atom_mask", source.get("atom_mask")) if atom_mask is None else atom_mask
        if atom_mask is None:
            raise ValueError("atom_mask is required")
        atom_mask = atom_mask.bool()
        numbers = source["atomic_numbers"].masked_fill(~atom_mask, 0).long()
        # Legacy CIP labels may depend on atom-map numbering. Raw nonzero
        # labels are diagnostic metadata until independently verified.
        stereo_verified = source.get("atom_stereo_verified_mask", torch.zeros_like(atom_mask)).bool()
        stereo = source.get("atom_stereo", torch.zeros_like(numbers))
        stereo = stereo.masked_fill(~(atom_mask & stereo_verified), 0).long()
        identity = self.atomic_embedding(numbers) + self.stereochemistry_embedding(stereo)
        batch_size = identity.shape[0]
        if temperature is None:
            temperature = batch.get("temperature_kelvin", batch.get("temperature"))
        if temperature_mask is None:
            temperature_mask = batch.get("temperature_mask")
        if temperature is None:
            temperature = identity.new_zeros(batch_size)
        temperature = torch.as_tensor(temperature, device=identity.device, dtype=identity.dtype).reshape(batch_size)
        if temperature_mask is None:
            temperature_mask = torch.zeros(batch_size, dtype=torch.bool, device=identity.device)
        temperature_mask = torch.as_tensor(temperature_mask, device=identity.device).bool().reshape(batch_size)
        if torch.any(temperature_mask & (~torch.isfinite(temperature) | (temperature <= 0))):
            raise ValueError("Known temperature must be finite and positive in kelvin")
        value = torch.where(temperature_mask, (temperature - 298.15) / 100.0, 0.0)
        condition = self.temperature_embedding(torch.stack((value, temperature_mask.to(value.dtype)), dim=-1))
        conditions = batch.get("conditions") if conditions is None else conditions
        condition_mask = batch.get("condition_mask") if condition_mask is None else condition_mask
        if self.condition_embedding is not None:
            if conditions is None:
                conditions = identity.new_zeros(batch_size, self.config.condition_width)
                condition_mask = torch.zeros_like(conditions, dtype=torch.bool)
            if condition_mask is None:
                raise ValueError("Extra conditions require an explicit condition_mask")
            condition_mask = condition_mask.bool()
            safe = torch.where(condition_mask, conditions, 0.0)
            if not torch.isfinite(safe).all():
                raise ValueError("Known extra conditions must be finite")
            condition = condition + self.condition_embedding(torch.cat((safe, condition_mask.to(safe.dtype)), dim=-1))
        elif conditions is not None:
            raise ValueError("Set condition_width before supplying extra condition features")
        identity = (identity + condition[:, None]).masked_fill(~atom_mask[..., None], 0)
        token_masks = descriptor_masks(source, atom_mask)
        direction_masks = descriptor_direction_masks(source, atom_mask, token_masks)
        states, masks = {}, {}
        for index, name in enumerate(MODALITIES):
            descriptors = prepare_descriptor(source, name, token_masks[name])
            state, available = self.encoders[name](descriptors, token_masks[name], identity)
            states[name] = (state + self.modality_embedding[index]).masked_fill(~available[..., None], 0)
            masks[name] = available
        for layer in self.cross_modal_layers:
            updated = {}
            for name, block in layer.items():
                others = [other for other in MODALITIES if other != name]
                memory = torch.cat([states[other] for other in others], dim=1)
                memory_mask = torch.cat([masks[other] for other in others], dim=1)
                updated[name] = block(states[name], masks[name], memory, memory_mask)
            states = updated
        concatenated = torch.cat([states[name] for name in MODALITIES], dim=-1)
        availability = torch.stack([masks[name] for name in MODALITIES], dim=-1).to(identity.dtype)
        atoms = self.atom_output_norm(identity + self.fusion_projection(concatenated)
                                      + self.availability_embedding(availability))
        atoms = atoms.masked_fill(~atom_mask[..., None], 0)
        return {"atoms": atoms, "atom_mask": atom_mask, "modalities": states,
                "modality_masks": masks, "condition": condition,
                "direction_masks": {name: direction_masks[name].any(-1) for name in MODALITIES},
                "direction_token_counts": {name: direction_masks[name].sum(-1) for name in MODALITIES},
                "geometry_pair": pair_geometry(source, atom_mask)}

    def propose(self, encoding):
        return self.center_proposal(encoding["atoms"]).squeeze(-1).masked_fill(~encoding["atom_mask"], -1e4)

    def stop_logit(self, encoding):
        """Optional route termination logit, separate from event COMMIT.

        Train only on explicit is_stop_label supervision. The caller must keep
        this head disabled for inference unless a checkpoint records training
        with those labels. An unchanged/empty event is never a STOP label.
        """
        mask = encoding["atom_mask"]
        atoms = encoding["atoms"].masked_fill(~mask[..., None], 0.0)
        pooled = atoms.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1).to(atoms.dtype)
        return self.terminal_head(pooled).squeeze(-1)

    def decode(self, encoding, prefix_edits, prefix_mask, candidates, candidate_mask=None):
        batch_size, length = prefix_edits.shape[:2]
        if length > self.config.max_event_edits:
            raise ValueError("Event prefix exceeds max_event_edits")
        prefix_mask = prefix_mask.bool()
        if candidate_mask is None:
            candidate_mask = torch.ones(candidates.shape[:2], dtype=torch.bool, device=candidates.device)
        candidate_mask = candidate_mask.bool()
        previous = self.policy_edit_embedding(encoding, prefix_edits, prefix_mask)
        events = torch.cat((self.policy_begin.expand(batch_size, -1, -1), previous), dim=1)
        positions = torch.arange(length + 1, device=events.device)
        events = events + self.event_position(positions)[None]
        mask = torch.cat((torch.ones(batch_size, 1, dtype=torch.bool, device=events.device), prefix_mask), dim=1)
        for layer in self.decoder:
            events = layer(events, mask, encoding, causal=True)
        last_position = (positions[None] * mask).amax(dim=1)
        query = self.policy_query(events[torch.arange(batch_size, device=events.device), last_position])
        actions = self.policy_edit_embedding(encoding, candidates, candidate_mask)
        edit_logits = (actions * query[:, None]).sum(-1) / math.sqrt(self.config.d_model)
        center_logits = self.propose(encoding)
        indices = candidates[..., :2].long().clamp(0, encoding["atoms"].shape[1] - 1)
        edit_logits = edit_logits + 0.5 * (center_logits.gather(1, indices[..., 0])
                                           + center_logits.gather(1, indices[..., 1]))
        edit_logits = edit_logits.masked_fill(~candidate_mask, -1e4)
        commit_logit = self.commit_head(query).squeeze(-1)
        return {"edit_logits": edit_logits, "commit_logit": commit_logit,
                "action_logits": torch.cat((edit_logits, commit_logit[:, None]), dim=-1),
                "center_logits": center_logits}

    def score_events(self, encoding, edits, edit_mask):
        single = edits.ndim == 3
        if single:
            edits, edit_mask = edits[:, None], edit_mask[:, None]
        if edits.ndim != 4 or edit_mask.shape != edits.shape[:-1]:
            raise ValueError("Events need [B,K,L,3] edits and [B,K,L] mask, or a single [B,L,3] event")
        batch_size, count, length = edits.shape[:3]
        if length > self.config.max_event_edits or count < 1:
            raise ValueError("Require at least one event and length <= max_event_edits")
        expanded = {"atoms": encoding["atoms"][:, None].expand(-1, count, -1, -1).reshape(batch_size * count, encoding["atoms"].shape[1], -1),
                    "atom_mask": encoding["atom_mask"][:, None].expand(-1, count, -1).reshape(batch_size * count, -1)}
        if encoding.get("geometry_pair") is not None:
            geometry = encoding["geometry_pair"]
            expanded["geometry_pair"] = geometry[:, None].expand(-1, count, -1, -1, -1).reshape(
                batch_size * count, *geometry.shape[1:])
        edits = edits.reshape(batch_size * count, length, 3)
        edit_mask = edit_mask.reshape(batch_size * count, length).bool()
        values = self.score_edit_embedding(expanded, edits, edit_mask)
        values = torch.cat((self.score_begin.expand(batch_size * count, -1, -1), values), dim=1)
        mask = torch.cat((torch.ones(batch_size * count, 1, device=values.device, dtype=torch.bool), edit_mask), dim=1)
        # Edits comprising one committed event form a set; no positional
        # embedding makes scoring invariant to their serialization order.
        for layer in self.event_scorer:
            values = layer(values, mask, expanded, causal=False)
        summary = values[:, 0]
        outputs = {"ranking_score": self.ranking_head(summary).reshape(batch_size, count),
                   "feasibility_logit": self.feasibility_head(summary).reshape(batch_size, count)}
        return {name: value[:, 0] for name, value in outputs.items()} if single else outputs

    def forward(self, batch, prefix_edits=None, prefix_mask=None, candidates=None, candidate_mask=None,
                *, objective_options=None):
        """DDP entry point and backward-compatible single-event inference.

        Training must call the wrapped model with objective_options, not its
        .module methods. The learning implementation returns loss plus tensor
        metrics within this forward. Without options, old positional edit
        arguments still decode an event; batch alone returns its encoding.
        """
        if objective_options is not None:
            if any(value is not None for value in (prefix_edits, prefix_mask, candidates, candidate_mask)):
                raise ValueError("objective_options cannot be mixed with explicit edit arguments")
            if not isinstance(objective_options, dict):
                raise TypeError("objective_options must be a dictionary")
            from .learning import batch_objective_impl
            return batch_objective_impl(self, batch, **objective_options)
        encoder = getattr(self, "_compiled_encode", None) or self.encode
        if all(value is None for value in (prefix_edits, prefix_mask, candidates, candidate_mask)):
            return encoder(batch)
        if any(value is None for value in (prefix_edits, prefix_mask, candidates)):
            raise ValueError("Supply prefix_edits, prefix_mask and candidates together")
        return self.decode(encoder(batch), prefix_edits, prefix_mask, candidates, candidate_mask)
