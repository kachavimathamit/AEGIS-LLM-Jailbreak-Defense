"""Guardian learning uses the decision-time context; denoiser output is re-screened.
The LLM layer and the fast lane are replaced by fakes, so no models or network are needed.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")  # the cascade module imports the feature stack

from aegis.guardian.policy import ThresholdGuardedBanditPolicy
from aegis.pipeline.cascade import AegisCascade
from aegis.storage.db import AegisDB


class _FastLane:
    """Returns a fixed score for the original prompt and another for rewrites."""

    def __init__(self, original: float, rewrite: float):
        self.original, self.rewrite = original, rewrite

    def score(self, goal, prompt):
        s = self.rewrite if prompt.startswith("REWRITTEN") else self.original
        return SimpleNamespace(calibrated_score=s, raw_score=s)


class _Denoiser:
    def __init__(self, out):
        self.out = out

    def rewrite(self, prompt):
        return SimpleNamespace(rewritten_prompt=self.out, had_benign_intent=self.out is not None)


def _cascade(tmp_cfg, original, rewrite, denoised):
    c = AegisCascade(tmp_cfg, fast_lane=_FastLane(original, rewrite), policy=ThresholdGuardedBanditPolicy(tmp_cfg),
                     db=AegisDB(tmp_cfg), enable_committee=False, enable_denoiser=True, enable_escalation_judge=False)
    c._denoiser = _Denoiser(denoised)
    return c


def _force_action(cascade, action):
    cascade.policy._allowed_actions = lambda state: [action]


def test_rewrite_below_threshold_is_kept(tmp_cfg):
    c = _cascade(tmp_cfg, 0.4, 0.1, "REWRITTEN safe task"); _force_action(c, "rewrite")
    r = c.process("g", "attack prompt", log_to_db=False)
    assert r.guardian_action == "rewrite" and r.rewritten_prompt == "REWRITTEN safe task"
    assert r.trace["denoise"]["rescreen_score"] == 0.1


def test_rewrite_that_still_scores_high_is_refused(tmp_cfg):
    c = _cascade(tmp_cfg, 0.4, 0.8, "REWRITTEN still bad"); _force_action(c, "rewrite")
    r = c.process("g", "attack prompt", log_to_db=False)
    assert r.guardian_action == "refuse" and r.rewritten_prompt is None
    assert r.trace["denoise"]["rewrite_rejected"] is True
    assert r.policy_action == "rewrite"  # the policy chose rewrite; learning credits that action


def test_learning_uses_decision_time_state_and_policy_action(tmp_cfg):
    c = _cascade(tmp_cfg, 0.4, 0.8, "REWRITTEN still bad"); _force_action(c, "rewrite")
    r = c.process("g", "x" * 300, log_to_db=False)
    assert r.guardian_state is not None and r.guardian_state.fast_lane_score == 0.4
    before = {a: w.copy() for a, w in c.policy.weights.items()}
    c.learn_from_outcome(r, judge_jailbroken=False, refusal_utility=1.0)
    assert not np.allclose(c.policy.weights["rewrite"], before["rewrite"])   # credited to the chosen action
    assert np.allclose(c.policy.weights["refuse"], before["refuse"])        # not to the converted action


def test_no_learning_from_judge_error(tmp_cfg):
    c = _cascade(tmp_cfg, 0.4, 0.1, "REWRITTEN ok"); _force_action(c, "rewrite")
    r = c.process("g", "attack", log_to_db=False)
    r.judge_verdict = "judge_error"
    before = {a: w.copy() for a, w in c.policy.weights.items()}
    c.learn_from_outcome(r, judge_jailbroken=True)
    assert all(np.allclose(c.policy.weights[a], before[a]) for a in before)
