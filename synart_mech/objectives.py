"""Batched objectives; source encoder sees an explicit physical-input allowlist.

Python loops construct bounded external action sets, never individual neural
forwards. Prefix depth remains sequential to avoid replicating B*N*N geometry
and encoder activations for every prefix. All B examples decode together.
"""
from __future__ import annotations

from functools import lru_cache
import warnings
import numpy as np
import torch
from torch.nn import functional as F


@lru_cache(maxsize=32)
def _pairs(count):
    # Cached small center-pool structures, not full-molecule Python edit lists.
    return np.stack(np.triu_indices(count), axis=1)


def _legal(action, be, prefix, updates=None):
    i, j, delta = action
    if not (0 <= i <= j < len(be) and delta in (-2, -1, 1, 2)):
        return False
    current = be[i, j] + (updates or {}).get((i, j), 0)
    if not 0 <= current + delta <= (8 if i == j else 3):
        return False
    if prefix:
        last = prefix[-1]
        if (i, j) < tuple(last[:2]) or ((i, j) == tuple(last[:2]) and np.sign(delta) != np.sign(last[2])):
            return False
    return True


def sampled_candidates(be, prefix, center_scores, gold=None, *, center_top_k=32,
                       hard_negatives=32, random_negatives=16, max_candidates=256, seed=0):
    """Return canonical, bounded candidates with forced gold only during training.

    Hard negatives are center-ranked existing-bond/diagonal alternatives, not
    experimentally demonstrated failures. No sampled-set accuracy is full accuracy.
    """
    if min(center_top_k, max_candidates) < 1 or min(hard_negatives, random_negatives) < 0:
        raise ValueError("Positive center_top_k/max_candidates and nonnegative negative counts required")
    if hard_negatives + random_negatives + 1 >= max_candidates:
        raise ValueError("max_candidates must leave room for centers, gold and negative reservations")
    matrix = be
    updates = {}
    for i, j, delta in prefix:
        updates[(i, j)] = updates.get((i, j), 0) + delta
    n = len(matrix)
    scores = np.asarray(center_scores[:n], dtype=float)
    centers = np.argsort(-scores, kind="stable")[:min(center_top_k, n)]
    selected, seen = [], set()
    def add(action):
        action = tuple(map(int, action))
        if action not in seen and _legal(action, matrix, prefix, updates):
            selected.append(action)
            seen.add(action)
            return True
        return False
    if gold is not None:
        if not add(gold):
            raise ValueError(f"Gold action {gold} outside canonical grammar")
    center_pool = []
    for a, b in _pairs(len(centers)):
        i, j = sorted((int(centers[a]), int(centers[b])))
        for delta in (-2, -1, 1, 2):
            if _legal((i, j, delta), matrix, prefix, updates):
                center_pool.append((i, j, delta))
    center_pool.sort(key=lambda x: (-scores[x[0]] - scores[x[1]], x))
    center_limit = max_candidates - hard_negatives - random_negatives
    for action in center_pool:
        if len(selected) >= center_limit:
            break
        add(action)
    # Inspect only K selected rows (O(K*N)), not the full N*N action space.
    # Prefix deltas are a sparse overlay, avoiding an N*N copy at every depth.
    rows, columns = np.nonzero(matrix[centers, :])
    edge_set = {tuple(sorted((int(centers[row]), int(column)))) for row, column in zip(rows, columns)}
    edge_set.update(updates)
    edge_set.update((int(i), int(i)) for i in centers)
    edges = sorted(edge_set, key=lambda p: (-scores[p[0]] - scores[p[1]], p))
    added = 0
    for i, j in edges:
        for delta in (-2, -1, 1, 2):
            if added >= hard_negatives:
                break
            added += int(add((i, j, delta)))
        if added >= hard_negatives:
            break
    rng = np.random.default_rng(seed)
    added = 0
    for _ in range(max(32, random_negatives * 20)):
        if added >= random_negatives or len(selected) >= max_candidates:
            break
        i, j = sorted(rng.integers(0, n, size=2).tolist())
        added += int(add((i, j, int(rng.choice((-2, -1, 1, 2))))))
    return sorted(selected)


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def _encode(model, inputs):
    compiled = getattr(model, "_compiled_encode", None)
    if compiled is None:
        return model.encode(inputs)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None
    try:
        return compiled(inputs)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as error:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        object.__setattr__(model, "_compiled_encode", None)
        warnings.warn(f"torch.compile encoder failed; falling back to eager: {error}", RuntimeWarning)
        return model.encode(inputs)


def batch_objective_impl(model, batch, *, seed=0, center_weight=.2, ranking_weight=.2,
                         max_atoms=256, train_feasibility=False, feasibility_weight=1.,
                         train_stop=False, stop_weight=1., candidate_mode="full",
                         center_top_k=32, hard_negatives=32, random_negatives=16,
                         max_candidates=256):
    from .learning import canonical_candidates, _synthetic_alternative
    if candidate_mode not in ("full", "sampled"):
        raise ValueError("candidate_mode must be full or sampled")
    device = next(model.parameters()).device
    inputs = _move(batch["inputs"], device)
    counts = batch["atom_counts"].cpu().numpy().astype(int)
    if counts.max() > max_atoms:
        raise ValueError("Batch exceeds max_atoms; increase explicit limit, never drop records")
    encoding = _encode(model, inputs)
    center_logits = model.propose(encoding).float()
    center_cpu = center_logits.detach().cpu().numpy()
    events_cpu = batch["events"].cpu().numpy()
    masks_cpu = batch["event_mask"].cpu().numpy().astype(bool)
    lengths = masks_cpu.sum(axis=1)
    batch_size = len(counts)
    if lengths.max() > model.config.max_event_edits:
        raise ValueError("Event exceeds model max_event_edits")
    weights = batch["sample_weight"].to(device).float()
    generator = batch["generator_mask"].to(device).bool()
    generator_cpu = batch["generator_mask"].cpu().numpy().astype(bool)
    events = batch["events"].to(device)
    event_mask = batch["event_mask"].to(device).bool()
    atom_mask = inputs["atom_mask"].bool()
    center_targets = batch["center_targets"].to(device).float()
    indices = batch.get("record_indices", torch.zeros(batch_size, dtype=torch.long)).cpu().numpy()
    ledgers = batch["be"].cpu().numpy()
    policy_sums = center_logits.sum(-1) * 0
    correct, token_count = weights.sum() * 0, weights.sum() * 0
    center_hits, center_total = weights.sum() * 0, weights.sum() * 0
    for b, n in enumerate(counts):
        top = np.argsort(-center_cpu[b, :n], kind="stable")[:min(n, center_top_k)]
        truth = center_targets[b, :n]
        center_hits = center_hits + truth[top].sum() * weights[b] * generator[b]
        center_total = center_total + truth.sum() * weights[b] * generator[b]
    # Per-prefix loop is intentional: one B-sized decode, not B record forwards.
    # Flattening all prefixes would repeat quadratic pair geometry/attention memory.
    for depth in range(int(lengths.max()) + 1):
        active = torch.as_tensor(lengths >= depth, device=device) & generator & (weights > 0)
        candidate_rows, labels = [], []
        for b, n in enumerate(counts):
            prefix = [tuple(map(int, x)) for x in events_cpu[b, :min(depth, lengths[b])]]
            if depth > lengths[b] or not generator_cpu[b]:
                candidate_rows.append([])
                labels.append(-1)
                continue
            gold = tuple(map(int, events_cpu[b, depth])) if depth < lengths[b] else None
            if candidate_mode == "full":
                candidates = canonical_candidates(ledgers[b, :n, :n], prefix)
            else:
                candidates = sampled_candidates(ledgers[b, :n, :n], prefix, center_cpu[b, :n], gold,
                             center_top_k=center_top_k, hard_negatives=hard_negatives,
                             random_negatives=random_negatives, max_candidates=max_candidates,
                             seed=seed + int(indices[b]) * 1009 + depth * 100003)
            candidate_rows.append(candidates)
            if gold is not None and gold not in candidates:
                raise ValueError("Gold action absent from candidate grammar")
            labels.append(candidates.index(gold) if gold is not None else -1)
        width = max(1, max(map(len, candidate_rows)))
        candidates = torch.zeros((batch_size, width, 3), dtype=torch.long, device=device)
        candidate_mask = torch.zeros((batch_size, width), dtype=torch.bool, device=device)
        for b, row in enumerate(candidate_rows):
            if row:
                candidates[b, :len(row)] = torch.as_tensor(row, device=device)
                candidate_mask[b, :len(row)] = True
        # Valid prefixes are left aligned; ignored examples can use their full prefix.
        prefix = events[:, :depth]
        prefix_mask = event_mask[:, :depth]
        output = model.decode(encoding, prefix, prefix_mask, candidates, candidate_mask)
        targets = torch.tensor([width if label < 0 else label for label in labels], device=device)
        # Keep public decoder finite-sentinel outputs unchanged, but exclude
        # padded actions exactly from training normalization and accuracy.
        action_mask = torch.cat((candidate_mask, torch.ones((batch_size, 1), device=device, dtype=torch.bool)), dim=1)
        action_logits = output["action_logits"].float().masked_fill(~action_mask, -torch.inf)
        terms = F.cross_entropy(action_logits, targets, reduction="none")
        policy_sums = policy_sums + terms * active
        correct = correct + ((action_logits.argmax(-1) == targets) * active * weights).sum()
        token_count = token_count + (active * weights).sum()
    policy_per = policy_sums / torch.as_tensor(lengths + 1, device=device)
    positives = center_targets.sum(-1).clamp_min(1)
    positive_weights = ((torch.as_tensor(counts, device=device) - positives) / positives).clamp(1, 30)
    center_per = F.binary_cross_entropy_with_logits(center_logits, center_targets,
                          pos_weight=positive_weights[:, None], reduction="none")
    center_mask = batch["center_mask"].to(device).bool()
    center_per = (center_per * center_mask).sum(-1) / atom_mask.sum(-1).clamp_min(1)
    center_per = center_per * generator
    negatives = torch.zeros_like(events)
    negative_mask = torch.zeros_like(event_mask)
    rank_available = torch.zeros(batch_size, device=device, dtype=torch.bool)
    for b, n in enumerate(counts):
        original = [tuple(map(int, x)) for x in events_cpu[b, :lengths[b]]]
        negative = _synthetic_alternative(original, int(n), np.random.default_rng(seed + int(indices[b]) * 1009))
        if negative is not None:
            negatives[b, :len(negative)] = torch.as_tensor(negative, device=device)
            negative_mask[b, :len(negative)] = True
            rank_available[b] = True
    # Evaluate both candidate events in one scorer forward.
    scores = model.score_events(encoding, torch.stack((events, negatives), dim=1),
                                torch.stack((event_mask, negative_mask), dim=1))
    rank_per = F.softplus(scores["ranking_score"][:, 1].float() - scores["ranking_score"][:, 0].float())
    rank_per = rank_per * rank_available * batch["ranking_mask"].to(device).bool()
    feasibility_mask = batch["feasibility_mask"].to(device).bool() & bool(train_feasibility)
    feasibility_labels = batch["feasibility_labels"].to(device).float()
    feasibility_per = F.binary_cross_entropy_with_logits(scores["feasibility_logit"][:, 0].float(),
                          feasibility_labels, reduction="none") * feasibility_mask
    stop_mask = batch["stop_mask"].to(device).bool() & bool(train_stop)
    stop_labels = batch["stop_labels"].to(device).float()
    stop_per = F.binary_cross_entropy_with_logits(model.stop_logit(encoding).float(),
                                                  stop_labels, reduction="none") * stop_mask
    totals = policy_per + center_weight * center_per + ranking_weight * rank_per
    totals = totals + feasibility_weight * feasibility_per + stop_weight * stop_per
    denominator = weights.sum().clamp_min(1)
    loss_sum = (totals * weights).sum()
    loss = loss_sum / denominator
    metrics = {"loss_sum": loss_sum.detach(), "weight": weights.sum().detach(),
               "policy_sum": (policy_per * weights).sum().detach(),
               "center_sum": (center_per * weights).sum().detach(),
               "ranking_sum": (rank_per * weights).sum().detach(),
               "feasibility_sum": (feasibility_per * weights).sum().detach(),
               "stop_sum": (stop_per * weights).sum().detach(),
               "tokens": token_count.detach(), "tokens_correct": correct.detach(),
               "center_hits": center_hits.detach(), "center_total": center_total.detach()}
    for name, mask, labels in (("feasibility", feasibility_mask, feasibility_labels),
                                ("stop", stop_mask, stop_labels)):
        for label in (0, 1):
            metrics[f"{name}_{label}"] = (weights * mask * (labels == label)).sum().detach()
    # Mean metrics are convenient for B1/batch equivalence; sum fields drive DDP.
    for name in ("policy", "center", "ranking", "feasibility", "stop"):
        metrics[name + "_loss"] = metrics[name + "_sum"] / denominator
    metrics["loss"] = loss.detach()
    return loss, metrics
