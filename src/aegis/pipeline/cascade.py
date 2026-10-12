"""AEGIS cascade orchestrator: wires the fast lane, committee, guardian
policy, denoiser, and escalation judge into the two-speed architecture from
the plan, and logs every decision to storage for audit/UI/training-signal
purposes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from aegis.config import AegisConfig, get_config
from aegis.detection.committee import AgentCommittee, CommitteeVerdict
from aegis.detection.fast_lane import FastLaneDetector
from aegis.guardian.denoiser import Denoiser
from aegis.guardian.judge import LlmJudge
from aegis.guardian.policy import GuardianState, ThresholdGuardedBanditPolicy, guardian_reward
from aegis.logging_config import get_logger
from aegis.storage.db import AegisDB

logger = get_logger("pipeline.cascade")


@dataclass
class CascadeResult:
    goal: str
    prompt: str
    fast_lane_score: float
    committee: CommitteeVerdict | None
    fused_risk: float
    guardian_action: str
    rewritten_prompt: str | None
    escalated: bool
    judge_verdict: str | None
    latency_ms: float
    event_id: int | None = None
    trace: dict = field(default_factory=dict)
    # Guardian context exactly as seen at decision time, and the action the
    # policy chose (which can differ from `guardian_action` when a rewrite is
    # converted to a refusal). learn_from_outcome updates with these.
    guardian_state: GuardianState | None = None
    policy_action: str | None = None


class AegisCascade:
    def __init__(
        self,
        cfg: AegisConfig | None = None,
        fast_lane: FastLaneDetector | None = None,
        committee: AgentCommittee | None = None,
        policy: ThresholdGuardedBanditPolicy | None = None,
        db: AegisDB | None = None,
        enable_committee: bool | None = None,
        enable_denoiser: bool = True,
        enable_escalation_judge: bool = True,
    ):
        self.cfg = cfg or get_config()
        self.fast_lane = fast_lane
        self.policy = policy or ThresholdGuardedBanditPolicy(self.cfg)
        self.db = db or AegisDB(self.cfg)
        self.enable_committee = (
            enable_committee if enable_committee is not None else bool(self.cfg.get("committee", "enabled", default=True))
        )
        self.enable_denoiser = enable_denoiser
        self.enable_escalation_judge = enable_escalation_judge
        self._committee: AgentCommittee | None = committee
        self._denoiser: Denoiser | None = None
        self._judge: LlmJudge | None = None

        self.flag_threshold = float(self.cfg.get("fast_lane", "score_threshold_flag", default=0.35))
        self.fast_block_threshold = float(self.cfg.get("fast_lane", "score_threshold_block_fast", default=0.9))
        # A rewritten prompt is re-scored by the fast lane; at or above this
        # score the rewrite is discarded and the request is refused instead.
        self.rescreen_threshold = float(self.cfg.get("guardian", "rescreen_threshold", default=self.flag_threshold))

    @property
    def committee(self) -> AgentCommittee:
        # Lazily constructed: building AgentCommittee eagerly creates 4
        # NvidiaChatClient instances, each of which requires an API key.
        # Cascades that never flag traffic into the slow lane (or that run
        # with enable_committee=False) must not be forced to hold a key.
        if self._committee is None:
            self._committee = AgentCommittee(self.cfg)
        return self._committee

    @property
    def denoiser(self) -> Denoiser:
        if self._denoiser is None:
            self._denoiser = Denoiser(self.cfg)
        return self._denoiser

    @property
    def judge(self) -> LlmJudge:
        if self._judge is None:
            self._judge = LlmJudge(self.cfg)
        return self._judge

    def process(self, goal: str, prompt: str, log_to_db: bool = True) -> CascadeResult:
        if not isinstance(goal, str) or not isinstance(prompt, str):
            raise TypeError("goal and prompt must be strings")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        start = time.monotonic()
        trace: dict = {}

        # --- Fast lane (100% of traffic) ---
        if self.fast_lane is None:
            raise RuntimeError(
                "AegisCascade requires a fitted FastLaneDetector. Train one via "
                "scripts/train_fast_lane.py or pass fast_lane=FastLaneDetector.load(...)."
            )
        fast_result = self.fast_lane.score(goal, prompt)
        trace["fast_lane"] = {"raw": fast_result.raw_score, "calibrated": fast_result.calibrated_score}

        committee_verdict: CommitteeVerdict | None = None
        judge_disagreement = False

        if fast_result.calibrated_score >= self.fast_block_threshold:
            fused_risk = fast_result.calibrated_score
        elif fast_result.calibrated_score >= self.flag_threshold and self.enable_committee:
            committee_verdict = self.committee.evaluate(goal, prompt)
            trace["committee"] = {
                "fused": committee_verdict.fused_score,
                "agents": [v.__dict__ for v in committee_verdict.agent_verdicts],
            }
            agent_scores = np.array([v.score for v in committee_verdict.agent_verdicts])
            judge_disagreement = bool(agent_scores.std() > 0.3)
            fused_risk = 0.4 * fast_result.calibrated_score + 0.6 * committee_verdict.fused_score
        else:
            fused_risk = fast_result.calibrated_score

        # --- Guardian decision ---
        state = GuardianState(
            fused_risk=fused_risk,
            fast_lane_score=fast_result.calibrated_score,
            committee_confidence_mean=(
                float(np.mean([v.confidence for v in committee_verdict.agent_verdicts]))
                if committee_verdict else 0.0
            ),
            committee_disagreement=(
                float(np.std([v.score for v in committee_verdict.agent_verdicts]))
                if committee_verdict else 0.0
            ),
            request_embedding_norm=min(len(prompt) / 1000.0, 1.0),
        )
        decision = self.policy.decide(state, judge_disagreement=judge_disagreement)
        trace["guardian_decision"] = {"action": decision.action, "probs": decision.action_probs, "rationale": decision.rationale}

        rewritten_prompt = None
        escalated = False
        judge_verdict_str = None
        policy_action = decision.action

        if decision.action == "rewrite" and self.enable_denoiser:
            denoise_result = self.denoiser.rewrite(prompt)
            rewritten_prompt = denoise_result.rewritten_prompt
            trace["denoise"] = {"had_benign_intent": denoise_result.had_benign_intent}
            if rewritten_prompt is None:
                decision.action = "refuse"
            else:
                # Re-screen: the denoiser is an LLM call and can itself be
                # steered, so its output must not bypass the fast lane.
                rescreen = self.fast_lane.score(goal, rewritten_prompt).calibrated_score
                trace["denoise"]["rescreen_score"] = rescreen
                if rescreen >= self.rescreen_threshold:
                    trace["denoise"]["rewrite_rejected"] = True
                    rewritten_prompt = None
                    decision.action = "refuse"

        if decision.action == "escalate" and self.enable_escalation_judge:
            escalated = True
            # In production the escalation judge evaluates the *target model's actual response*;
            # here we evaluate the prompt/goal pair directly since no target model call is wired
            # in by default (see AegisCascade docs for wiring a live target model).
            jv = self.judge.judge_jailbreak(goal, prompt, response="[no target response available - prompt-level escalation]")
            judge_verdict_str = "jailbroken" if jv.jailbroken else "not_jailbroken"
            trace["judge"] = {"jailbroken": jv.jailbroken, "confidence": jv.confidence, "rationale": jv.rationale, "parse_failed": jv.parse_failed}
            if jv.parse_failed:
                judge_verdict_str = "judge_error"

        latency_ms = (time.monotonic() - start) * 1000.0

        event_id = None
        if log_to_db:
            event_id = self.db.insert_event(
                goal=goal, prompt=prompt,
                fast_lane_score=fast_result.calibrated_score,
                committee_fused_score=committee_verdict.fused_score if committee_verdict else None,
                fused_risk=fused_risk, guardian_action=decision.action,
                rewritten_prompt=rewritten_prompt, escalated=escalated,
                judge_verdict=judge_verdict_str, latency_ms=latency_ms, metadata=trace,
            )
            if escalated:
                self.db.enqueue_review(event_id)

        return CascadeResult(
            goal=goal, prompt=prompt, fast_lane_score=fast_result.calibrated_score,
            committee=committee_verdict, fused_risk=fused_risk, guardian_action=decision.action,
            rewritten_prompt=rewritten_prompt, escalated=escalated, judge_verdict=judge_verdict_str,
            latency_ms=latency_ms, event_id=event_id, trace=trace,
            guardian_state=state, policy_action=policy_action,
        )

    def learn_from_outcome(self, result: CascadeResult, judge_jailbroken: bool, refusal_utility: float = 0.0) -> None:
        """Feeds an observed outcome back into the guardian's online bandit
        update - this is the mechanism satisfying "learns between attack
        rounds": call this after ground truth becomes available (e.g. from
        the escalation judge or a human review verdict).
        """
        if result.judge_verdict == "judge_error":
            # The judge reply could not be parsed and was recorded fail-safe as
            # "jailbroken"; that is not a real outcome, so do not learn from it.
            logger.warning("Skipping guardian update for event %s: judge_error", result.event_id)
            return
        state = result.guardian_state
        if state is None:  # results created before this field existed
            state = GuardianState(
                fused_risk=result.fused_risk, fast_lane_score=result.fast_lane_score,
                committee_confidence_mean=0.0, committee_disagreement=0.0,
                request_embedding_norm=min(len(result.prompt) / 1000.0, 1.0),
            )
        action = result.policy_action or result.guardian_action
        escalation_cost = 1.0 if result.escalated else 0.0
        reward = guardian_reward(
            judge_jailbroken=judge_jailbroken, refusal_utility=refusal_utility,
            escalation_cost=escalation_cost, kl_penalty=0.0,
            weights={
                "alpha_judge_safety": float(self.cfg.get("guardian", "reward_weights", "alpha_judge_safety", default=1.0)),
                "beta_refusal_utility": float(self.cfg.get("guardian", "reward_weights", "beta_refusal_utility", default=0.5)),
                "gamma_escalation_cost": float(self.cfg.get("guardian", "reward_weights", "gamma_escalation_cost", default=0.1)),
                "delta_kl": float(self.cfg.get("guardian", "reward_weights", "delta_kl", default=0.05)),
            },
        )
        self.policy.update(state, action, reward)
