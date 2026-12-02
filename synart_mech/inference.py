"""Neural event generation connected to an external BE executor and search."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from .data import load_state
from .ledger import Edit, Event as LedgerEvent, apply_event, state_key
from .learning import canonical_candidates, edit_tensor, tensor_input
from .search import Event, FeatureUnavailableError, SearchConfig, step_search, beam_search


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


class LedgerExecutor:
    def __init__(self, check_valence=True):
        self.check_valence = check_valence

    def apply(self, state, event):
        edits = tuple(Edit(*map(int, edit)) for edit in event.edits)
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
        return result


class NeuralPolicy:
    def __init__(self, model, *, max_edits=12, center_top_k=32, edit_beam=8, check_valence=True, enable_stop=False):
        self.model = model.eval()
        self.max_edits = min(int(max_edits), model.config.max_event_edits)
        self.center_top_k = int(center_top_k)
        self.edit_beam = int(edit_beam)
        self.enable_stop = enable_stop
        if min(self.max_edits, self.center_top_k, self.edit_beam) < 1:
            raise ValueError("max_edits, center_top_k and edit_beam must be positive")
        self.executor = LedgerExecutor(check_valence)

    @torch.inference_mode()
    def propose(self, state, features, beam_width):
        device = next(self.model.parameters()).device
        encoding = self.model.encode(tensor_input({"source": features, "condition": state.get("condition", {})}, device))
        n = len(state["be"])
        centers = self.model.propose(encoding)[0].topk(min(n, self.center_top_k)).indices.tolist()
        continuation_logp = 0.0
        complete = {}
        if self.enable_stop:
            logit = self.model.stop_logit(encoding).float()[0]
            log_stop = float(torch.nn.functional.logsigmoid(logit))
            continuation_logp = float(torch.nn.functional.logsigmoid(-logit))
            complete[(True, chemical_key(state))] = Event((), log_stop, terminal=True,
                   metadata={"termination_source": "explicit_stop_supervision", "calibrated": False})
        active = [((), continuation_logp)]
        for depth in range(self.max_edits + 1):
            branches = []
            for prefix, logp in active:
                candidates = canonical_candidates(state["be"], prefix, centers)
                prefix_t, prefix_mask = edit_tensor(prefix, device)
                candidate_t, candidate_mask = edit_tensor(candidates, device)
                logits = self.model.decode(encoding, prefix_t, prefix_mask, candidate_t, candidate_mask)["action_logits"][0].float()
                event = Event(prefix, logp)
                commit_ok = True
                try:
                    target_state = self.executor.apply(state, event)
                except ValueError:
                    commit_ok = False
                    logits[-1] = -torch.inf
                # Probabilities are normalized with only the externally legal
                # COMMIT mask; pruning at depth does not renormalize to certainty.
                if not torch.isfinite(logits).any():
                    continue
                log_probs = logits.log_softmax(-1)
                if commit_ok:
                    event = Event(prefix, logp + float(log_probs[-1]), metadata={
                        "event_status": "unchanged" if not prefix else "changed",
                        "center_top_k": len(centers), "feasibility_calibrated": False})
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
    def __init__(self, model, *, enable_feasibility=False):
        self.model = model.eval()
        self.enable_feasibility = enable_feasibility

    @torch.inference_mode()
    def score(self, state, features, event):
        if event.terminal:
            return 0.0  # STOP probability comes from its own explicitly supervised head.
        device = next(self.model.parameters()).device
        encoding = self.model.encode(tensor_input({"source": features, "condition": state.get("condition", {})}, device))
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
        encoding = self.model.encode(tensor_input({"source": features, "condition": state.get("condition", {})}, device))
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
                loaded = load_state(output_path)
                self._check(state, loaded)
                sidecar = output_path.with_suffix(".json")
                if sidecar.is_file():
                    sidecar.replace(path.with_suffix(".json"))
                output_path.replace(path)
        features = load_state(path)
        self._check(state, features)
        return features

    @staticmethod
    def _check(state, features):
        for name in ("be", "atomic_numbers", "atom_maps", "atom_stereo"):
            if not np.array_equal(state[name], features[name]):
                raise FeatureUnavailableError(f"Physics backend returned mismatched {name}; reorder by atom_map before returning")


def serialize_state(state):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in state.items()}


def predict(model, record, *, beam_width=5, max_steps=1, center_top_k=32, max_edits=12,
            edit_beam=8, check_valence=True, cache_dir=".cache/physics", feature_command=None, physics_settings=None,
            enable_stop=False, enable_feasibility=False, ranking_weight=1.0, length_penalty=0.0):
    state = state_from_record(record)
    features = StateFeatureProvider(state, record["source"], cache_dir=cache_dir, command=feature_command,
                                    physics_settings=physics_settings)
    policy = NeuralPolicy(model, max_edits=max_edits, center_top_k=center_top_k, edit_beam=edit_beam,
                          check_valence=check_valence, enable_stop=enable_stop)
    scorer, executor = NeuralScorer(model, enable_feasibility=enable_feasibility), LedgerExecutor(check_valence)
    config = SearchConfig(beam_width=beam_width, proposals_per_state=beam_width * 4, max_steps=max_steps,
                          ranking_weight=ranking_weight, length_penalty=length_penalty)
    if max_steps == 1:
        result = step_search(state, policy, scorer, features, executor, chemical_key, config)
        return {"scope": "single elementary event candidates, not calibrated feasibility", "attempts": result.attempts,
                "candidates": [{"state": serialize_state(x.state), "edits": list(x.event.edits), "terminal": x.event.terminal,
                                "policy_log_probability": x.policy_log_probability,
                                "ranking_score": x.ranking_score, "weighted_score": x.weighted_score,
                                "feasibility": scorer.feasibility(state, record["source"], x.event)}
                               for x in result.candidates],
                "rejected": [{"reason": x.reason, "detail": x.detail} for x in result.rejected]}
    result = beam_search(state, policy, scorer, features, executor, chemical_key, config)
    def render_route(route):
        value = route.to_dict(serialize_state)
        for index, step in enumerate(route.steps):
            parent = route.states[index]
            value["steps"][index]["feasibility"] = scorer.feasibility(parent, features.get(parent), step.event)
        return value
    return {"scope": "bounded mechanism search; cumulative heuristic route score", "expansions": result.expansions,
            "termination_reason": result.termination_reason,
            "routes": [render_route(route) for route in result.routes],
            "completed_routes": [render_route(route) for route in result.completed_routes],
            "incomplete_routes": [render_route(route) for route in result.incomplete_routes],
            "rejected": [{"reason": x.reason, "detail": x.detail} for x in result.rejected]}
