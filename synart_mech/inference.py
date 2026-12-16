"""Neural event generation connected to an external BE executor and search."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from .data import load_state
from .ledger import Edit, Event as LedgerEvent, apply_event, extract_edits, state_key
from .electronic_state import ElectronicConfig, validate_state
from .learning import canonical_candidates, edit_tensor, tensor_input
from .search import Event, FeatureUnavailableError, SearchConfig, step_search, beam_search
from .structures import structure_summary


def state_from_record(record):
    source = record["source"]
    return {name: np.array(source[name], copy=True) for name in
            ("be", "atomic_numbers", "atom_maps", "atom_stereo")} | {
            "condition": dict(record.get("condition", {})),
            "geometry_id": hashlib.sha256(np.asarray(source["coordinates"]).tobytes()).hexdigest()}


def chemical_key(state):
    chemistry = state_key(state["be"], state["atomic_numbers"], state["atom_maps"], state["atom_stereo"])
    extras = json.dumps({"condition": state.get("condition", {}),
                         "geometry_id": state.get("geometry_id", "generated_default_conformer")}, sort_keys=True)
    return hashlib.sha256((chemistry + extras).encode()).hexdigest()


def chemical_cycle_key(state):
    """Detect return to chemistry without confusing a new conformer with progress.

    Stereo remains part of identity. This is deliberately separate from the
    geometry-sensitive feature cache key in ``chemical_key``.
    """
    chemistry = state_key(state["be"], state["atomic_numbers"], state["atom_maps"], state["atom_stereo"])
    conditions = json.dumps(state.get("condition", {}), sort_keys=True, allow_nan=False)
    return hashlib.sha256((chemistry + conditions).encode()).hexdigest()


class _SourceEncodingCache:
    """One source encoding shared by policy/ranker in one read-only prediction.

    Never cache across model updates or cache target descriptors. Keeping one
    source avoids retaining an entire beam's GPU activations. The feature object
    is retained, so Python cannot recycle its id while this entry exists.
    """
    def __init__(self, model):
        self.model = model
        self.key = self.features = self.encoding = None

    def __call__(self, state, features):
        key = chemical_key(state)
        if key != self.key or features is not self.features:
            device = next(self.model.parameters()).device
            self.encoding = self.model.encode(tensor_input(
                {"source": features, "condition": state.get("condition", {})}, device))
            self.key, self.features = key, features
        return self.encoding


class LedgerExecutor:
    def __init__(self, check_valence=True, electronic_constraints=None):
        self.check_valence = check_valence
        self.electronic_config = ElectronicConfig.from_mapping(electronic_constraints)

    def apply(self, state, event):
        edits = tuple(Edit(*edit) for edit in event.edits)
        if event.terminal and edits:
            raise ValueError("Terminal event cannot silently contain chemical edits")
        result = dict(state)
        result["be"] = apply_event(state["be"], LedgerEvent(edits),
                                    atomic_numbers=state["atomic_numbers"], check_valence=self.check_valence)
        if not np.array_equal(result["be"], state["be"]):
            # A geometry is not silently carried over to a new electronic state.
            result.pop("geometry_id", None)
            # CIP can change through remote substituents. Until local tetrahedral
            # parity is explicitly maintained, do not claim any preserved R/S.
            result["atom_stereo"] = np.zeros_like(state["atom_stereo"])
            result["stereo_resolution"] = "all_centers_unknown_after_chemical_edit_v1"
        if self.electronic_config.mode != "off":
            report = validate_state(result)
            result["electronic_validation"] = report
            if not report["valid"] and self.electronic_config.mode in ("enforce", "repair"):
                raise ValueError("Electronic-state validation failed: " +
                                 json.dumps(report["issues"], ensure_ascii=False))
        return result


class NeuralPolicy:
    def __init__(self, model, *, max_edits=12, center_top_k=32, edit_beam=8, check_valence=True,
                 enable_stop=False, encoding_cache=None, electronic_constraints=None):
        self.model = model.eval()
        self.max_edits = min(int(max_edits), model.config.max_event_edits)
        self.center_top_k = int(center_top_k)
        self.edit_beam = int(edit_beam)
        self.enable_stop = enable_stop
        self.encoding_cache = encoding_cache
        if min(self.max_edits, self.center_top_k, self.edit_beam) < 1:
            raise ValueError("max_edits, center_top_k and edit_beam must be positive")
        self.executor = LedgerExecutor(check_valence)
        # Keep the original executor for the probability distribution. New
        # chemical constraints filter complete events AFTER log_softmax; they
        # neither renormalize scores nor prune compensating edit prefixes.
        self.raw_executor = LedgerExecutor(False)
        self.electronic_config = ElectronicConfig.from_mapping(electronic_constraints)
        self.diagnostics = {"mode": self.electronic_config.mode, "decoder_calls": 0,
                            "invalid_commits": 0, "repair_calls": 0,
                            "repairs_rescored": 0, "repairs_unscorable": 0,
                            "rejected": [], "rejected_snapshots_dropped": 0}

    def _decode_prefix(self, encoding, state, prefix, centers, device):
        candidates = canonical_candidates(state["be"], prefix, centers)
        prefix_t, prefix_mask = edit_tensor(prefix, device)
        candidate_t, candidate_mask = edit_tensor(candidates, device)
        logits = self.model.decode(encoding, prefix_t, prefix_mask,
                                   candidate_t, candidate_mask)["action_logits"][0].float().clone()
        self.diagnostics["decoder_calls"] += 1
        target_state = None
        try:
            target_state = self.executor.apply(state, Event(prefix, 0.0))
        except ValueError:
            logits[-1] = -torch.inf
        probabilities = logits.log_softmax(-1) if torch.isfinite(logits).any() else None
        return candidates, probabilities, target_state

    def _snapshot(self, state, prefix, report, reason):
        if len(self.diagnostics["rejected"]) >= 32:
            self.diagnostics["rejected_snapshots_dropped"] += 1
            return
        matrix = np.asarray(state["be"])
        # Sparse ledger retains atom identity and the failed electron state so
        # future offline repair can work even when SMILES rendering failed.
        sparse = {"atomic_numbers": np.asarray(state["atomic_numbers"]).tolist(),
                  "atom_maps": np.asarray(state["atom_maps"]).tolist(),
                  "atom_stereo": np.asarray(state["atom_stereo"]).tolist(),
                  "nonbonding": np.diag(matrix).tolist(),
                  "bonds": [[int(i), int(j), float(matrix[i, j])]
                            for i, j in zip(*np.where(np.triu(matrix, 1) != 0))]}
        self.diagnostics["rejected"].append({"edits": list(prefix), "reason": reason,
                                             "validation": report, "ledger": sparse})

    def _rescore_repair(self, encoding, state, repaired_state, centers, device, continuation_logp):
        """Score repaired chemistry under the unchanged original policy grammar.

        A repair is not allowed to inherit the parent candidate's probability.
        Edits outside the original centers, length or bounds are unscorable.
        """
        event = extract_edits(state["be"], repaired_state["be"])
        edits = tuple((edit.i, edit.j, edit.delta) for edit in event.edits)
        if len(edits) > self.max_edits:
            raise ValueError("Repaired event exceeds max_edits")
        prefix, score = (), continuation_logp
        for action in edits:
            candidates, probabilities, _ = self._decode_prefix(encoding, state, prefix, centers, device)
            if probabilities is None or action not in candidates:
                raise ValueError("Repaired event is outside the original center/grammar support")
            value = float(probabilities[candidates.index(action)])
            if not math.isfinite(value):
                raise ValueError("Repaired event has nonfinite original-policy probability")
            score += value
            prefix += (action,)
        _, probabilities, target_state = self._decode_prefix(encoding, state, prefix, centers, device)
        if target_state is None or probabilities is None or not math.isfinite(float(probabilities[-1])):
            raise ValueError("Repaired event has no legal original-policy COMMIT")
        if not validate_state(target_state)["valid"]:
            raise ValueError("Repaired event still fails electronic validation")
        return edits, score + float(probabilities[-1]), target_state

    def _repair_complete(self, encoding, source, candidate, prefix, centers, device,
                         continuation_logp, complete):
        from .electronic_repair import repair_state
        self.diagnostics["repair_calls"] += 1
        result = repair_state(candidate, source_state=source, config=self.electronic_config)
        repaired_candidates = result.get("candidates", [])
        self.diagnostics.setdefault("repair_status_counts", {})
        statuses = self.diagnostics["repair_status_counts"]
        status = result.get("status", "unknown")
        statuses[status] = statuses.get(status, 0) + 1
        # Budget is explicit. Multiple solutions remain separate predictions;
        # their original-model scores, not solver enumeration order, rank them.
        for repaired in repaired_candidates[:self.electronic_config.max_repairs_per_event]:
            try:
                edits, score, target = self._rescore_repair(
                    encoding, source, repaired["state"], centers, device, continuation_logp)
            except ValueError:
                self.diagnostics["repairs_unscorable"] += 1
                continue
            metadata = {"event_status": "changed" if edits else "unchanged",
                        "center_top_k": len(centers), "feasibility_calibrated": False,
                        "electronic_validation": validate_state(target),
                        "repair": {"parent_edits": list(prefix), "changes": repaired.get("changes", []),
                                   "solver_status": status, "solver_diagnostics": result.get("diagnostics", {}),
                                   "alternatives_found": len(repaired_candidates),
                                   "alternatives_considered": min(len(repaired_candidates), self.electronic_config.max_repairs_per_event),
                                   "score_mode": "original_policy_teacher_forced"}}
            event = Event(edits, score, metadata=metadata)
            key = (False, chemical_key(target))
            if key not in complete or event.log_probability > complete[key].log_probability:
                complete[key] = event
            self.diagnostics["repairs_rescored"] += 1

    @torch.inference_mode()
    def propose(self, state, features, beam_width):
        device = next(self.model.parameters()).device
        encoding = (self.encoding_cache(state, features) if self.encoding_cache is not None else
                    self.model.encode(tensor_input({"source": features, "condition": state.get("condition", {})}, device)))
        n = len(state["be"])
        centers = self.model.propose(encoding)[0].topk(min(n, self.center_top_k)).indices.tolist()
        continuation_logp = 0.0
        complete = {}
        repair_calls_before = self.diagnostics["repair_calls"]
        if self.enable_stop:
            logit = self.model.stop_logit(encoding).float()[0]
            log_stop = float(torch.nn.functional.logsigmoid(logit))
            continuation_logp = float(torch.nn.functional.logsigmoid(-logit))
            if self.electronic_config.mode in ("off", "audit") or validate_state(state)["valid"]:
                complete[(True, chemical_key(state))] = Event((), log_stop, terminal=True,
                       metadata={"termination_source": "explicit_stop_supervision", "calibrated": False})
        active = [((), continuation_logp)]
        for depth in range(self.max_edits + 1):
            branches = []
            for prefix, logp in active:
                candidates, log_probs, target_state = self._decode_prefix(encoding, state, prefix, centers, device)
                commit_ok = target_state is not None
                report = None
                raw_state = target_state
                if self.electronic_config.mode != "off":
                    if raw_state is None:
                        try:
                            raw_state = self.raw_executor.apply(state, Event(prefix, logp))
                        except ValueError:
                            pass  # Non-conserving edit prefixes are NOT molecules.
                    if raw_state is not None:
                        report = validate_state(raw_state)
                        if not report["valid"] or not commit_ok:
                            self.diagnostics["invalid_commits"] += 1
                            self._snapshot(raw_state, prefix, report, "electronic_or_rdkit_validation")
                            if (prefix and self.electronic_config.mode == "repair" and
                                self.diagnostics["repair_calls"] - repair_calls_before < self.electronic_config.max_repair_events):
                                self._repair_complete(encoding, state, raw_state, prefix, centers,
                                                      device, continuation_logp, complete)
                        if not report["valid"] and self.electronic_config.mode in ("enforce", "repair"):
                            commit_ok = False
                if log_probs is None:
                    continue
                if commit_ok:
                    metadata = {
                        "event_status": "unchanged" if not prefix else "changed",
                        "center_top_k": len(centers), "feasibility_calibrated": False}
                    if report is not None:
                        metadata["electronic_validation"] = report
                    event = Event(prefix, logp + float(log_probs[-1]), metadata=metadata)
                    key = (False, chemical_key(target_state))
                    if key not in complete or event.log_probability > complete[key].log_probability:
                        complete[key] = event
                if depth == self.max_edits or not candidates:
                    continue
                top = log_probs[:-1].topk(min(self.edit_beam, len(candidates)))
                for value, index in zip(top.values.tolist(), top.indices.tolist()):
                    if np.isfinite(value):
                        branches.append((prefix + (candidates[index],), logp + value))
            active = sorted(branches, key=lambda x: x[1], reverse=True)[:self.edit_beam]
            if not active:
                break
        return sorted(complete.values(), key=lambda x: x.log_probability, reverse=True)[:beam_width]


class NeuralScorer:
    def __init__(self, model, *, enable_feasibility=False, encoding_cache=None):
        self.model = model.eval()
        self.enable_feasibility = enable_feasibility
        self.encoding_cache = encoding_cache

    @torch.inference_mode()
    def score(self, state, features, event):
        if event.terminal:
            return 0.0  # STOP probability comes from its own explicitly supervised head.
        device = next(self.model.parameters()).device
        encoding = (self.encoding_cache(state, features) if self.encoding_cache is not None else
                    self.model.encode(tensor_input({"source": features, "condition": state.get("condition", {})}, device)))
        edits, mask = edit_tensor(event.edits, device)
        raw = self.model.score_events(encoding, edits, mask)["ranking_score"]
        empty, empty_mask = edit_tensor((), device)
        reference = self.model.score_events(encoding, empty, empty_mask)["ranking_score"]
        return float((raw - reference).item())

    @torch.inference_mode()
    def feasibility(self, state, features, event):
        if event.terminal or not self.enable_feasibility:
            return {"available": False, "calibrated": False,
                    "reason": "terminal_or_no_verified_two_class_training"}
        device = next(self.model.parameters()).device
        encoding = (self.encoding_cache(state, features) if self.encoding_cache is not None else
                    self.model.encode(tensor_input({"source": features, "condition": state.get("condition", {})}, device)))
        edits, mask = edit_tensor(event.edits, device)
        logit = self.model.score_events(encoding, edits, mask)["feasibility_logit"].float()
        return {"available": True, "calibrated": False, "logit": float(logit.item()),
                "uncalibrated_sigmoid_score": float(logit.sigmoid().item())}


class StateFeatureProvider:
    """Initial NPZ plus optional external computation for newly generated states.

    command is a JSON argv list with {input}/{output} placeholders, never a shell
    string. The backend must produce the documented, atom-mapped legacy NPZ.
    No product/answer features are selected to guide a novel-state proposal.
    """
    def __init__(self, initial_state, features, *, cache_dir, command=None, timeout=600, physics_settings=None):
        self.initial_key, self.initial_features = chemical_key(initial_state), features
        self.cache_dir = Path(cache_dir)
        self.command = command
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Physics feature timeout must be finite and positive")
        self.physics_settings = physics_settings
        if command is not None and (not isinstance(command, list) or not all(isinstance(x, str) for x in command)):
            raise ValueError("feature command must be an argv list")
        if command is not None and (not isinstance(physics_settings, dict) or not physics_settings.get("version")):
            raise ValueError("A physics backend needs explicit physics_settings.version plus method/conformer settings for cache identity")

    def get(self, state):
        key = chemical_key(state)
        if key == self.initial_key:
            return self.initial_features
        if self.command is None:
            raise FeatureUnavailableError("New state needs fresh ESP/steric/orbital; configure --feature-command-json with a physics backend")
        setting_key = hashlib.sha256(json.dumps({"argv": self.command, "settings": self.physics_settings}, sort_keys=True).encode()).hexdigest()[:16]
        directory = self.cache_dir / setting_key
        path = directory / (key + ".npz")
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="state-", dir=directory) as folder:
                input_path, output_path = Path(folder) / "state.json", Path(folder) / "features.npz"
                input_path.write_text(json.dumps(serialize_state(state), ensure_ascii=False), encoding="utf-8")
                argv = [x.replace("{input}", str(input_path)).replace("{output}", str(output_path)) for x in self.command]
                subprocess.run(argv, check=True, timeout=self.timeout, shell=False)
                loaded = self._load(state, output_path)
                self._check(state, loaded)
                sidecar = output_path.with_suffix(".json")
                if sidecar.is_file():
                    sidecar.replace(path.with_suffix(".json"))
                output_path.replace(path)
        features = self._load(state, path)
        self._check(state, features)
        return features


    def _load(self, state, path):
        if (isinstance(self.physics_settings, dict)
                and self.physics_settings.get("version") == "synart_mech_integrated_physics_v1"):
            from .legacy_physics_backend import load_bridge_features, PhysicsBridgeError
            try:
                return load_bridge_features(state, path,
                    backend_hashes=self.physics_settings.get("backend_source_sha256"))
            except PhysicsBridgeError as error:
                raise FeatureUnavailableError(str(error)) from error
        # User-supplied external backends retain their original NPZ contract.
        return load_state(path)

    @staticmethod
    def _check(state, features):
        for name in ("be", "atomic_numbers", "atom_maps", "atom_stereo"):
            if not np.array_equal(state[name], features[name]):
                raise FeatureUnavailableError(f"Physics backend returned mismatched {name}; reorder by atom_map before returning")


def serialize_state(state):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in state.items()}


def predict(model, record, *, beam_width=5, max_steps=1, center_top_k=32, max_edits=12,
            edit_beam=8, check_valence=True, cache_dir=".cache/physics", feature_command=None, physics_settings=None,
            enable_stop=False, enable_feasibility=False, ranking_weight=1.0, length_penalty=0.0,
            max_expansions=1000, proposals_per_state=None, feature_refresh="eager",
            include_smiles=True, feature_timeout=600, electronic_constraints=None):
    state = state_from_record(record)
    features = StateFeatureProvider(state, record["source"], cache_dir=cache_dir, command=feature_command,
                                    physics_settings=physics_settings, timeout=feature_timeout)
    encoding_cache = _SourceEncodingCache(model)
    policy = NeuralPolicy(model, max_edits=max_edits, center_top_k=center_top_k, edit_beam=edit_beam,
                          check_valence=check_valence, enable_stop=enable_stop, encoding_cache=encoding_cache,
                          electronic_constraints=electronic_constraints)
    scorer = NeuralScorer(model, enable_feasibility=enable_feasibility, encoding_cache=encoding_cache)
    executor = LedgerExecutor(check_valence, electronic_constraints)
    config = SearchConfig(beam_width=beam_width,
                          proposals_per_state=beam_width * 4 if proposals_per_state is None else proposals_per_state,
                          max_steps=max_steps, max_expansions=max_expansions, feature_refresh=feature_refresh,
                          ranking_weight=ranking_weight, length_penalty=length_penalty)
    structure_cache = {}
    def render_state(value):
        rendered = serialize_state(value)
        if include_smiles:
            key = chemical_key(value)
            if key not in structure_cache:
                structure_cache[key] = structure_summary(value)
            rendered["structure"] = structure_cache[key]
        return rendered
    settings = {"beam_width": config.beam_width, "proposals_per_state": config.proposal_width,
                "max_steps": config.max_steps, "max_expansions": config.max_expansions,
                "feature_refresh": config.feature_refresh, "feature_timeout": features.timeout, "center_top_k": center_top_k,
                "edit_beam": edit_beam, "max_edits": policy.max_edits,
                "ranking_weight": ranking_weight, "length_penalty": length_penalty,
                "stop_enabled": bool(enable_stop), "feasibility_enabled": bool(enable_feasibility),
                "electronic_constraints": policy.electronic_config.to_dict()}
    if max_steps == 1:
        result = step_search(state, policy, scorer, features, executor, chemical_key, config,
                             max_candidates=config.max_expansions, cycle_key=chemical_cycle_key)
        return {"scope": "single elementary event candidates, not calibrated feasibility", "attempts": result.attempts,
                "search_settings": settings, "source": render_state(state),
                "electronic_diagnostics": policy.diagnostics,
                "candidates": [{"state": render_state(x.state), "edits": list(x.event.edits), "terminal": x.event.terminal,
                                "event_metadata": dict(x.event.metadata),
                                "policy_log_probability": x.policy_log_probability,
                                "ranking_score": x.ranking_score, "weighted_score": x.weighted_score,
                                "feasibility": scorer.feasibility(state, record["source"], x.event)}
                               for x in result.candidates],
                "rejected": [{"reason": x.reason, "detail": x.detail} for x in result.rejected]}
    result = beam_search(state, policy, scorer, features, executor, chemical_key, config,
                         cycle_key=chemical_cycle_key)
    def render_route(route):
        value = route.to_dict(render_state)
        for index, step in enumerate(route.steps):
            parent = route.states[index]
            # Disabled feasibility needs no descriptors, particularly for a route
            # that terminates at a lazily generated (unexpanded) state.
            parent_features = features.get(parent) if enable_feasibility and not step.event.terminal else None
            value["steps"][index]["feasibility"] = scorer.feasibility(parent, parent_features, step.event)
            if include_smiles:
                source_structure = value["states"][index]["structure"]
                target_structure = value["states"][index + 1]["structure"]
                if source_structure["available"] and target_structure["available"]:
                    value["steps"][index]["mapped_reaction_smiles"] = (
                        source_structure["mapped_smiles"] + ">>" + target_structure["mapped_smiles"])
                    value["steps"][index]["smiles_scope"] = "connectivity_only; stereo remains unresolved"
        return value
    return {"scope": "bounded mechanism search; cumulative heuristic route score", "expansions": result.expansions,
            "termination_reason": result.termination_reason, "search_settings": settings,
            "electronic_diagnostics": policy.diagnostics,
            "feature_note": "Fresh source descriptors before every expansion; on_expand may omit final/pruned-state features.",
            "routes": [render_route(route) for route in result.routes],
            "completed_routes": [render_route(route) for route in result.completed_routes],
            "incomplete_routes": [render_route(route) for route in result.incomplete_routes],
            "rejected": [{"reason": x.reason, "detail": x.detail} for x in result.rejected]}
