"""Dependency-free event search with explicit termination and fresh state features.

This module implements beam search, not a learned chemistry feasibility model.
The caller supplies the policy, scorer, atomic event executor and feature provider.
Route scores are weighted sums of step scores minus an additive length cost;
they are not calibrated reaction probabilities or a learned whole-route critic.

``canonical_key`` must include every state distinction relevant to the physics
and executor: atom identity/mapping, connectivity, charge/spin, stereochemistry,
conformer (when features depend on it), and conditions where appropriate.
Different histories ending at the same state are deliberately not merged.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import islice
import json
import math
from typing import Any, NoReturn, Protocol


class FeatureUnavailableError(RuntimeError):
    """The required state's features cannot be obtained; no fallback is allowed."""


@dataclass(frozen=True)
class Event:
    """One complete event, including all coupled edits, submitted atomically.

    An empty edit sequence is NOT a stop signal. Only explicit ``terminal=True``
    requests termination, and even that event must pass the executor.
    """

    edits: tuple[Any, ...]
    log_probability: float
    terminal: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_candidate(cls, candidate: Event | Mapping[str, Any]) -> Event:
        if isinstance(candidate, cls):
            edits, logp, terminal, metadata = (
                candidate.edits, candidate.log_probability,
                candidate.terminal, candidate.metadata,
            )
        elif isinstance(candidate, Mapping):
            edits = candidate.get("edits", ())
            logp = candidate["log_probability"]
            terminal = candidate.get("terminal", False)
            metadata = dict(candidate.get("metadata", {}))
            for key, value in candidate.items():
                if key not in {"edits", "log_probability", "terminal", "metadata"}:
                    metadata.setdefault(key, value)
        else:
            raise TypeError("policy candidates must be Event or mapping objects")
        if not isinstance(edits, Sequence) or isinstance(edits, (str, bytes)):
            raise TypeError("event edits must be a sequence of complete edit records")
        if not isinstance(terminal, bool):
            raise TypeError("event terminal must be an explicit boolean")
        if not isinstance(metadata, Mapping):
            raise TypeError("event metadata must be a mapping")
        logp = float(logp)
        if not math.isfinite(logp) or logp > 1e-8:
            raise ValueError("log_probability must be finite and nonpositive")
        return cls(tuple(deepcopy(edits)), logp, terminal, deepcopy(dict(metadata)))


class Policy(Protocol):
    def propose(self, state: Any, features: Any, beam_width: int) -> Iterable[Event | Mapping[str, Any]]:
        """Propose complete events; use source-state features only."""
        ...


class Scorer(Protocol):
    def score(self, state: Any, features: Any, event: Event) -> float:
        """Return a finite ranking score, higher is better, after event validation."""
        ...


class FeatureProvider(Protocol):
    def get(self, state: Any) -> Any:
        """Return this exact state's features or raise; never reuse other states."""
        ...


class Executor(Protocol):
    def apply(self, state: Any, event: Event) -> Any:
        """Validate/apply ALL edits together; reject an invalid event with ValueError.

        A new state must be returned. Runtime/infrastructure errors should not be
        reported as ValueError because only invalid proposals are recoverable.
        """
        ...


@dataclass(frozen=True)
class SearchConfig:
    beam_width: int = 5
    proposals_per_state: int | None = None
    max_steps: int = 12
    max_expansions: int = 1000
    policy_weight: float = 1.0
    ranking_weight: float = 1.0
    length_penalty: float = 0.0
    feature_refresh: str = "eager"

    def __post_init__(self) -> None:
        if self.feature_refresh not in {"eager", "on_expand"}:
            raise ValueError("feature_refresh must be eager or on_expand")
        for name in ("beam_width", "max_steps", "max_expansions"):
            value = getattr(self, name)
            minimum = 1 if name == "beam_width" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.proposals_per_state is not None:
            if (isinstance(self.proposals_per_state, bool)
                    or not isinstance(self.proposals_per_state, int)
                    or self.proposals_per_state < 1):
                raise ValueError("proposals_per_state must be a positive integer")
        for name in ("policy_weight", "ranking_weight", "length_penalty"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    @property
    def proposal_width(self) -> int:
        return self.proposals_per_state or self.beam_width


@dataclass(frozen=True)
class Rejection:
    source_key: Hashable
    reason: str
    detail: str
    event: Event | None = None


@dataclass(frozen=True)
class StepCandidate:
    state: Any
    state_key: Hashable
    event: Event
    policy_log_probability: float
    ranking_score: float
    weighted_score: float


@dataclass(frozen=True)
class StepSearchResult:
    candidates: tuple[StepCandidate, ...]
    rejected: tuple[Rejection, ...]
    attempts: int


@dataclass(frozen=True)
class RouteStep:
    source_key: Hashable
    target_key: Hashable
    event: Event
    policy_log_probability: float
    ranking_score: float
    weighted_score: float


@dataclass(frozen=True)
class Route:
    states: tuple[Any, ...]
    state_keys: tuple[Hashable, ...]
    steps: tuple[RouteStep, ...] = ()
    policy_log_probability: float = 0.0
    ranking_score: float = 0.0
    score: float = 0.0
    completed: bool = False
    stop_reason: str | None = None

    @property
    def state(self) -> Any:
        return self.states[-1]

    def to_dict(self, serialize_state: Callable[[Any], Any] | None = None) -> dict[str, Any]:
        encode = serialize_state or (lambda value: value)
        return {
            "states": [encode(state) for state in self.states],
            "state_keys": list(self.state_keys),
            "steps": [{
                "source_key": step.source_key,
                "target_key": step.target_key,
                "edits": list(step.event.edits),
                "terminal": step.event.terminal,
                "metadata": dict(step.event.metadata),
                "policy_log_probability": step.policy_log_probability,
                "ranking_score": step.ranking_score,
                "weighted_score": step.weighted_score,
            } for step in self.steps],
            "policy_log_probability": self.policy_log_probability,
            "ranking_score": self.ranking_score,
            "score": self.score,
            "completed": self.completed,
            "stop_reason": self.stop_reason,
        }


@dataclass(frozen=True)
class BeamSearchResult:
    routes: tuple[Route, ...]
    completed_routes: tuple[Route, ...]
    incomplete_routes: tuple[Route, ...]
    rejected: tuple[Rejection, ...]
    expansions: int
    termination_reason: str


def _key(state: Any, canonical_key: Callable[[Any], Hashable]) -> Hashable:
    value = canonical_key(state)
    hash(value)  # Fail explicitly for a noncanonical/unhashable state key.
    return value


def _features(provider: FeatureProvider, state: Any, state_key: Hashable) -> Any:
    try:
        features = provider.get(state)
    except FeatureUnavailableError:
        raise
    except Exception as exc:
        raise FeatureUnavailableError(f"features unavailable for state {state_key!r}: {exc}") from exc
    if features is None:
        raise FeatureUnavailableError(f"provider returned None for state {state_key!r}")
    return features


class CachedFeatureProvider:
    """LRU cache over COMPLETE state keys and explicit feature settings.

    ``loader(state, settings)`` computes/loads features for exactly that pair.
    The settings must be JSON serializable (include provider/model version,
    conformer policy, xTB level, units, etc.). State identity must include
    stereochemistry and every other distinction relevant to those features.
    No existing state's features are used when a cache miss cannot be filled.
    Changing ``feature_settings`` naturally selects a different cache key.
    """

    def __init__(self, loader: Callable[[Any, Mapping[str, Any]], Any],
                 canonical_key: Callable[[Any], Hashable],
                 feature_settings: Mapping[str, Any], max_entries: int = 1024):
        if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self.loader = loader
        self.canonical_key = canonical_key
        self.feature_settings = deepcopy(dict(feature_settings))
        self.max_entries = max_entries
        self._cache: OrderedDict[tuple[Hashable, str], Any] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, state: Any) -> Any:
        settings = deepcopy(self.feature_settings)
        settings_key = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
        cache_key = (_key(state, self.canonical_key), settings_key)
        if cache_key in self._cache:
            self.hits += 1
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]
        self.misses += 1
        try:
            value = self.loader(state, settings)
        except FeatureUnavailableError:
            raise
        except Exception as exc:
            raise FeatureUnavailableError(f"cannot generate features for {cache_key[0]!r}: {exc}") from exc
        if value is None:
            raise FeatureUnavailableError(f"no features for {cache_key[0]!r}; initial features will not be reused")
        self._cache[cache_key] = value
        if len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
        return value

    def clear(self) -> None:
        self._cache.clear()


def step_search(state: Any, policy: Policy, scorer: Scorer,
                feature_provider: FeatureProvider, executor: Executor,
                canonical_key: Callable[[Any], Hashable],
                config: SearchConfig | None = None, *,
                history_keys: Iterable[Hashable] = (),
                max_candidates: int | None = None,
                cycle_key: Callable[[Any], Hashable] | None = None) -> StepSearchResult:
    """Validate complete events, then rerank them without applying edits piecemeal.

    Attempts include invalid events and STOP proposals. Candidate generation is
    limited to ``proposal_width`` and the remaining global event budget. Invalid
    proposals are reported; missing physical features and scorer/runtime errors
    propagate rather than silently falling back to a different method.
    """
    config = config or SearchConfig()
    width = config.proposal_width
    if max_candidates is not None:
        if not isinstance(max_candidates, int) or isinstance(max_candidates, bool) or max_candidates < 0:
            raise ValueError("max_candidates must be a nonnegative integer")
        width = min(width, max_candidates)
    if width == 0:
        return StepSearchResult((), (), 0)
    source_key = _key(state, canonical_key)
    source_features = _features(feature_provider, state, source_key)
    # Loop identity may ignore conformer changes while feature identity must not.
    loop_key = cycle_key or canonical_key
    visited = set(history_keys)
    visited.add(_key(state, loop_key))
    accepted: list[StepCandidate] = []
    rejected: list[Rejection] = []
    attempts = 0
    proposals = policy.propose(state, source_features, width)
    if proposals is None:
        raise TypeError("Policy.propose returned None instead of an iterable")
    for raw in islice(proposals, width):
        attempts += 1
        try:
            event = Event.from_candidate(raw)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            rejected.append(Rejection(source_key, "invalid_proposal", str(exc)))
            continue
        try:
            # A rejecting executor must not partially corrupt sibling states.
            target = executor.apply(deepcopy(state), deepcopy(event))
            if target is None:
                raise ValueError("Executor.apply must return a state")
        except (ValueError, TypeError, ArithmeticError) as exc:
            rejected.append(Rejection(source_key, "invalid_event", str(exc), event))
            continue
        target_key = _key(target, canonical_key)
        if not event.terminal and _key(target, loop_key) in visited:
            rejected.append(Rejection(source_key, "cycle", "state already occurs in this route", event))
            continue
        ranking = float(scorer.score(state, source_features, event))
        if not math.isfinite(ranking):
            rejected.append(Rejection(source_key, "nonfinite_score", "scorer must return a finite value", event))
            continue
        weighted = config.policy_weight * event.log_probability + config.ranking_weight * ranking
        if not math.isfinite(weighted):
            rejected.append(Rejection(source_key, "nonfinite_score", "weighted score overflow", event))
            continue
        accepted.append(StepCandidate(target, target_key, event, event.log_probability, ranking, weighted))
    accepted.sort(key=lambda item: item.weighted_score, reverse=True)
    return StepSearchResult(tuple(accepted), tuple(rejected), attempts)


def _extend(route: Route, candidate: StepCandidate, config: SearchConfig) -> Route:
    record = RouteStep(route.state_keys[-1], candidate.state_key, candidate.event,
                       candidate.policy_log_probability, candidate.ranking_score, candidate.weighted_score)
    # An explicit STOP is recorded/scored, but does not add a chemical step cost.
    length_cost = 0.0 if candidate.event.terminal and not candidate.event.edits else config.length_penalty
    return Route(
        states=route.states + (candidate.state,),
        state_keys=route.state_keys + (candidate.state_key,),
        steps=route.steps + (record,),
        policy_log_probability=route.policy_log_probability + candidate.policy_log_probability,
        ranking_score=route.ranking_score + candidate.ranking_score,
        score=route.score + candidate.weighted_score - length_cost,
        completed=candidate.event.terminal,
        stop_reason="policy_stop" if candidate.event.terminal else None,
    )


def beam_search(initial_state: Any, policy: Policy, scorer: Scorer,
                feature_provider: FeatureProvider, executor: Executor,
                canonical_key: Callable[[Any], Hashable],
                config: SearchConfig | None = None, *,
                cycle_key: Callable[[Any], Hashable] | None = None) -> BeamSearchResult:
    """Search complete event sequences, retaining distinct histories per state.

    Default ``eager`` refresh preserves the original behavior: obtain every new
    state's features, including pruned and depth-limit states. ``on_expand`` only
    computes a state's features immediately before that state is expanded; no
    final/pruned-state calculation is required. BOTH modes obtain this exact
    source state's features before policy/scorer use; neither reuses old features.
    ``cycle_key`` optionally identifies chemistry separately from conformers.
    A cache can avoid recomputing identical states.
    ``max_expansions`` counts examined event proposals, not GPU batches or xTB
    seconds. Completed and incomplete routes are returned separately so a high
    partial score cannot be mistaken for successful chemical termination.
    """
    config = config or SearchConfig()
    first = deepcopy(initial_state)
    initial_key = _key(first, canonical_key)
    active = [Route((first,), (initial_key,))]
    completed: list[Route] = []
    incomplete: list[Route] = []
    rejected: list[Rejection] = []
    attempts = 0
    reason = "no_active_routes"
    if config.max_expansions == 0:
        incomplete = [replace(active[0], stop_reason="expansion_budget")]
        active = []
        reason = "expansion_budget"
    for _depth in range(config.max_steps):
        if not active:
            break
        next_routes: list[Route] = []
        for index, route in enumerate(active):
            remaining = config.max_expansions - attempts
            if remaining == 0:
                incomplete.extend(replace(item, stop_reason="expansion_budget") for item in active[index:])
                break
            result = step_search(route.state, policy, scorer, feature_provider, executor,
                                 canonical_key, config,
                                 history_keys=(_key(item, cycle_key or canonical_key)
                                               for item in route.states),
                                 max_candidates=remaining, cycle_key=cycle_key)
            attempts += result.attempts
            rejected.extend(result.rejected)
            if not result.candidates:
                blocked_by_cycle = bool(result.rejected) and all(item.reason == "cycle" for item in result.rejected)
                incomplete.append(replace(route, stop_reason="cycle_blocked" if blocked_by_cycle else "no_valid_candidates"))
            for candidate in result.candidates:
                if (config.feature_refresh == "eager"
                        and candidate.state_key != route.state_keys[-1]):
                    # Original behavior remains default; on_expand defers this.
                    try:
                        _features(feature_provider, candidate.state, candidate.state_key)
                    except FeatureUnavailableError:
                        # Keep the generated route up to this candidate.  The
                        # candidate cannot be expanded without features, but
                        # the operator-visible intermediate is still useful and
                        # must not be dropped merely because a later expansion
                        # would be impossible.
                        child = _extend(route, candidate, config)
                        incomplete.append(replace(child, stop_reason="feature_unavailable"))
                        continue
                child = _extend(route, candidate, config)
                if child.completed:
                    completed.append(child)
                else:
                    next_routes.append(child)
        completed = sorted(completed, key=lambda item: item.score, reverse=True)[:config.beam_width]
        if attempts >= config.max_expansions:
            incomplete.extend(replace(item, stop_reason="expansion_budget") for item in next_routes)
            active = []
            reason = "expansion_budget"
            break
        active = sorted(next_routes, key=lambda item: item.score, reverse=True)[:config.beam_width]
        if not active:
            reason = "completed" if completed and not incomplete else "no_active_routes"
            break
    else:
        if active:
            incomplete.extend(replace(item, stop_reason="max_steps") for item in active)
            active = []
            reason = "max_steps"
    done = tuple(sorted(completed, key=lambda item: item.score, reverse=True)[:config.beam_width])
    partial = tuple(sorted(incomplete, key=lambda item: item.score, reverse=True)[:config.beam_width])
    routes = tuple(sorted(done + partial, key=lambda item: item.score, reverse=True)[:config.beam_width])
    return BeamSearchResult(routes, done, partial, tuple(rejected), attempts, reason)


def mcts_search(*args: Any, value_function: Callable[..., float] | None = None, **kwargs: Any) -> NoReturn:
    """Reserved interface; selection, value backup and stopping are not implemented."""
    raise NotImplementedError(
        "MCTS is not implemented. Supply/design a validated state-value or rollout "
        "model, tree selection/backup and budget semantics before enabling it."
    )
