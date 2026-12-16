"""Pure-standard-library tests for event search; no trained model is implied."""

import math
import unittest

from synart_mech.search import (
    CachedFeatureProvider, Event, FeatureUnavailableError, SearchConfig,
    beam_search, mcts_search, step_search,
)


def canonical(state):
    return (state["name"], state.get("stereo"), state.get("charge", 0))


def event(target=None, *, logp=-0.1, rank=0.0, terminal=False, invalid=False):
    return Event(
        edits=() if target is None else ({"name": target},),
        log_probability=logp,
        terminal=terminal,
        metadata={"rank": rank, "invalid": invalid},
    )


class Features:
    def __init__(self, missing=()):
        self.calls = []
        self.missing = set(missing)

    def get(self, state):
        self.calls.append(state["name"])
        if state["name"] in self.missing:
            return None
        return {"name": state["name"], "esp": "ESP:" + state["name"]}


class GraphPolicy:
    def __init__(self, transitions):
        self.transitions = transitions
        self.observed_features = []

    def propose(self, state, features, beam_width):
        if features["name"] != state["name"]:
            raise AssertionError("policy received a different state's features")
        self.observed_features.append((state["name"], features["esp"]))
        return self.transitions.get(state["name"], [])


class GraphExecutor:
    def __init__(self):
        self.calls = []

    def apply(self, state, candidate):
        self.calls.append(candidate)
        # Deliberately mutate the supplied state, including before rejection.
        # Search must isolate this from sibling proposals and the user's input.
        state["touched"] = True
        if candidate.metadata.get("invalid"):
            state["name"] = "CORRUPTED"
            raise ValueError("invalid complete event")
        for edit in candidate.edits:
            state.update(edit)
        return state


class Ranker:
    def __init__(self):
        self.calls = []

    def score(self, state, features, candidate):
        self.calls.append(candidate)
        return candidate.metadata.get("rank", 0.0)


class SearchTests(unittest.TestCase):
    def search(self, transitions, config=None, features=None):
        return beam_search({"name": "A"}, GraphPolicy(transitions), Ranker(),
                           features or Features(), GraphExecutor(), canonical,
                           config or SearchConfig())

    def test_whole_event_validated_before_ranking_and_original_is_unchanged(self):
        source = {"name": "A"}
        ranker, executor = Ranker(), GraphExecutor()
        coupled = Event(({"charge": 1}, {"name": "B", "charge": 0}), -0.4)
        result = step_search(source, GraphPolicy({"A": [event("X", invalid=True), coupled]}),
                             ranker, Features(), executor, canonical)
        self.assertEqual(source, {"name": "A"})
        self.assertEqual(len(executor.calls), 2)
        self.assertEqual(len(executor.calls[1].edits), 2)
        self.assertEqual(ranker.calls, [coupled])
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.rejected[0].reason, "invalid_event")
        self.assertEqual(result.candidates[0].state["charge"], 0)
        self.assertEqual(result.candidates[0].state["name"], "B")

    def test_step_reranking_uses_both_scores(self):
        cfg = SearchConfig(policy_weight=2.0, ranking_weight=3.0)
        result = step_search({"name": "A"},
                             GraphPolicy({"A": [event("B", logp=-0.1, rank=-2),
                                                event("C", logp=-0.5, rank=1)]}),
                             Ranker(), Features(), GraphExecutor(), canonical, cfg)
        self.assertEqual([item.state["name"] for item in result.candidates], ["C", "B"])
        self.assertAlmostEqual(result.candidates[0].weighted_score, 2.0)

    def test_different_histories_to_same_state_are_retained(self):
        result = self.search({"A": [event("B"), event("C")],
                              "B": [event("D")], "C": [event("D")],
                              "D": [event(terminal=True)]},
                             SearchConfig(beam_width=2, max_steps=4))
        self.assertEqual(len(result.completed_routes), 2)
        histories = {tuple(state["name"] for state in route.states[:3])
                     for route in result.completed_routes}
        self.assertEqual(histories, {("A", "B", "D"), ("A", "C", "D")})
        self.assertTrue(all(route.stop_reason == "policy_stop" for route in result.completed_routes))

    def test_new_state_features_are_requested_and_used(self):
        provider = Features()
        policy = GraphPolicy({"A": [event("B")], "B": [event("C")],
                              "C": [event(terminal=True)]})
        result = beam_search({"name": "A"}, policy, Ranker(), provider,
                             GraphExecutor(), canonical)
        self.assertEqual(policy.observed_features, [("A", "ESP:A"), ("B", "ESP:B"), ("C", "ESP:C")])
        # Once at creation and again when that state becomes the source.
        self.assertGreaterEqual(provider.calls.count("B"), 2)
        self.assertGreaterEqual(provider.calls.count("C"), 2)
        self.assertEqual(result.termination_reason, "completed")

    def test_missing_new_features_keep_generated_state_as_incomplete(self):
        # Generated chemistry is still inspectable even if its next source
        # descriptors cannot be calculated. Never call this a completed route.
        result = self.search({"A": [event("B")]}, SearchConfig(max_steps=1), Features(missing={"B"}))
        self.assertFalse(result.completed_routes)
        self.assertEqual(len(result.incomplete_routes), 1)
        route = result.incomplete_routes[0]
        self.assertEqual(route.stop_reason, "feature_unavailable")
        self.assertFalse(route.completed)
        self.assertEqual([state["name"] for state in route.states], ["A", "B"])

    def test_missing_initial_features_raise(self):
        with self.assertRaises(FeatureUnavailableError):
            self.search({"A": [event("B")]}, features=Features(missing={"A"}))

    def test_cycles_are_checked_per_history(self):
        result = self.search({"A": [event("B")],
                              "B": [event("A"), event("C")],
                              "C": [event(terminal=True)]})
        self.assertTrue(any(item.reason == "cycle" for item in result.rejected))
        self.assertEqual(len(result.completed_routes), 1)
        self.assertEqual([state["name"] for state in result.completed_routes[0].states[:3]], ["A", "B", "C"])

    def test_empty_change_does_not_implicitly_stop(self):
        result = self.search({"A": [event()]})
        self.assertFalse(result.completed_routes)
        self.assertEqual(result.incomplete_routes[0].stop_reason, "cycle_blocked")

    def test_explicit_stop_is_still_validated(self):
        result = self.search({"A": [event(terminal=True, invalid=True)]})
        self.assertFalse(result.completed_routes)
        self.assertEqual(result.rejected[0].reason, "invalid_event")

    def test_explicit_stop_can_complete_unchanged_state(self):
        result = self.search({"A": [event(terminal=True)]})
        self.assertEqual(result.completed_routes[0].stop_reason, "policy_stop")
        self.assertTrue(result.completed_routes[0].completed)

    def test_event_budget_is_enforced_and_incomplete_is_marked(self):
        result = self.search({"A": [event("B"), event("C")], "B": [event("D")]},
                             SearchConfig(max_expansions=1))
        self.assertEqual(result.expansions, 1)
        self.assertEqual(result.termination_reason, "expansion_budget")
        self.assertFalse(result.completed_routes)
        self.assertEqual(result.incomplete_routes[0].stop_reason, "expansion_budget")

    def test_invalid_proposals_also_consume_budget(self):
        result = self.search({"A": [event("X", invalid=True), event("B")]},
                             SearchConfig(max_expansions=1))
        self.assertEqual(result.expansions, 1)
        self.assertFalse(result.completed_routes)
        self.assertEqual(len(result.rejected), 1)

    def test_zero_budget_does_not_start_features_or_policy(self):
        provider = Features()
        result = self.search({"A": [event("B")]}, SearchConfig(max_expansions=0), provider)
        self.assertEqual(provider.calls, [])
        self.assertEqual(result.expansions, 0)
        self.assertEqual(result.incomplete_routes[0].stop_reason, "expansion_budget")

    def test_max_steps_marks_unfinished_route(self):
        result = self.search({"A": [event("B")], "B": [event("C")]},
                             SearchConfig(max_steps=1))
        self.assertEqual(result.termination_reason, "max_steps")
        self.assertEqual(result.incomplete_routes[0].stop_reason, "max_steps")

    def test_scores_length_cost_and_serialized_step_details(self):
        cfg = SearchConfig(policy_weight=2, ranking_weight=3, length_penalty=0.5)
        result = self.search({"A": [event("B", logp=-0.2, rank=1)],
                              "B": [event(logp=-0.3, rank=2, terminal=True)]}, cfg)
        route = result.completed_routes[0]
        self.assertAlmostEqual(route.policy_log_probability, -0.5)
        self.assertAlmostEqual(route.ranking_score, 3)
        self.assertAlmostEqual(route.score, 7.5)
        output = route.to_dict()
        self.assertEqual(len(output["steps"]), 2)
        self.assertAlmostEqual(output["steps"][0]["weighted_score"], 2.6)
        self.assertEqual(output["stop_reason"], "policy_stop")

    def test_nonfinite_score_and_malformed_log_probability_are_rejected(self):
        result = step_search({"name": "A"},
                             GraphPolicy({"A": [event("B", rank=math.nan),
                                                {"edits": [], "log_probability": 2.0}]}),
                             Ranker(), Features(), GraphExecutor(), canonical)
        self.assertFalse(result.candidates)
        self.assertEqual({item.reason for item in result.rejected}, {"nonfinite_score", "invalid_proposal"})

    def test_cache_keys_include_stereochemistry_charge_and_settings(self):
        calls = []

        def load(state, settings):
            calls.append((canonical(state), settings["level"]))
            return {"key": calls[-1]}

        provider = CachedFeatureProvider(load, canonical, {"level": "GFN2", "units": "au"})
        first = provider.get({"name": "A", "stereo": "R"})
        self.assertIs(first, provider.get({"name": "A", "stereo": "R"}))
        provider.get({"name": "A", "stereo": "S"})
        provider.get({"name": "A", "stereo": "R", "charge": 1})
        provider.feature_settings["level"] = "GFN1"
        provider.get({"name": "A", "stereo": "R"})
        self.assertEqual(len(calls), 4)
        self.assertEqual(provider.hits, 1)

    def test_cache_failure_does_not_fall_back_or_cache_none(self):
        attempts = []

        def missing(state, settings):
            attempts.append(state["name"])
            return None

        provider = CachedFeatureProvider(missing, canonical, {})
        for _ in range(2):
            with self.assertRaises(FeatureUnavailableError):
                provider.get({"name": "A"})
        self.assertEqual(attempts, ["A", "A"])

    def test_mcts_is_explicitly_unimplemented(self):
        with self.assertRaisesRegex(NotImplementedError, "MCTS is not implemented"):
            mcts_search(value_function=lambda state: 0.0)


    def test_on_expand_omits_pruned_and_final_state_features(self):
        provider = Features(missing={"C", "D"})
        policy = GraphPolicy({"A": [event("B", logp=-.1), event("C", logp=-2.)],
                              "B": [event("D")]})
        result = beam_search({"name": "A"}, policy, Ranker(), provider,
                             GraphExecutor(), canonical,
                             SearchConfig(beam_width=1, proposals_per_state=2, max_steps=2,
                                          feature_refresh="on_expand"))
        self.assertEqual(provider.calls, ["A", "B"])
        self.assertEqual(policy.observed_features, [("A", "ESP:A"), ("B", "ESP:B")])
        self.assertEqual(result.incomplete_routes[0].state["name"], "D")
        self.assertEqual(result.incomplete_routes[0].stop_reason, "max_steps")

    def test_on_expand_still_requires_current_state_features(self):
        with self.assertRaises(FeatureUnavailableError):
            self.search({"A": [event("B")], "B": [event("C")]},
                        SearchConfig(max_steps=2, feature_refresh="on_expand"), Features(missing={"B"}))

    def test_deferred_and_eager_have_same_routes_and_scores(self):
        transitions = {"A": [event("B", logp=-.1), event("C", logp=-.2)],
                       "B": [event("D")], "C": [event("E")],
                       "D": [event(terminal=True)], "E": [event(terminal=True)]}
        eager = self.search(transitions, SearchConfig(beam_width=2))
        deferred = self.search(transitions, SearchConfig(beam_width=2, feature_refresh="on_expand"))
        self.assertEqual([route.to_dict() for route in eager.routes],
                         [route.to_dict() for route in deferred.routes])
        self.assertEqual(eager.expansions, deferred.expansions)

    def test_cycle_identity_can_ignore_new_conformers_without_merging_feature_keys(self):
        source = {"name": "A", "geometry": "input"}
        return_event = Event(({"name": "A", "geometry": "regenerated"},), -.1)
        result = beam_search(source, GraphPolicy({"A": [event("B")], "B": [return_event]}),
                             Ranker(), Features(), GraphExecutor(),
                             lambda s: (canonical(s), s.get("geometry")),
                             SearchConfig(feature_refresh="on_expand"), cycle_key=canonical)
        self.assertEqual(result.rejected[-1].reason, "cycle")
        self.assertEqual(result.incomplete_routes[0].stop_reason, "cycle_blocked")

    def test_on_expand_zero_budget_never_requests_features(self):
        provider = Features()
        result = self.search({"A": [event("B")]},
                             SearchConfig(max_expansions=0, feature_refresh="on_expand"), provider)
        self.assertEqual(provider.calls, [])
        self.assertEqual(result.expansions, 0)

    def test_invalid_refresh_mode_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "feature_refresh"):
            SearchConfig(feature_refresh="reuse_initial")


if __name__ == "__main__":
    unittest.main()
