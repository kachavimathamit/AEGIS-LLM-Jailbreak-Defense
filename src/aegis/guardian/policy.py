"""Guardian policy: decides {pass, rewrite, refuse, escalate} for a request
that reached the guardian (i.e. was flagged by the fast lane and scored by
the committee).

Implemented policy: a thresholded contextual bandit with online updates.
Each action has a linear value estimate w_a . u, fitted toward the observed
reward by stochastic gradient updates, with epsilon-greedy exploration. It is
NOT LinUCB: there is no confidence-bound bonus or covariance matrix, so
LinUCB regret guarantees do not apply.
This is a genuinely adaptive, genuinely trained policy - it is not static
rule-matching, but it is a lighter-weight RL formulation than full PPO.

The plan's PPO guardian (M3 / Position 2) is specified precisely in
`train_ppo_guardian` below as a documented extension point: multi-epoch PPO
over judge-distilled rollouts needs sustained compute this environment
cannot provide, so the shipped default is the contextual bandit, which
already satisfies "learns between attack rounds" (its weights update from
each labeled outcome) and reuses the identical reward function so upgrading
to PPO later is a drop-in swap of the policy class only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aegis.config import AegisConfig, get_config
from aegis.logging_config import get_logger

logger = get_logger("guardian.policy")

ACTIONS = ["pass", "rewrite", "refuse", "escalate"]


@dataclass
class GuardianState:
    fused_risk: float               # committee-fused calibrated score, or fast-lane score if committee skipped
    fast_lane_score: float
    committee_confidence_mean: float
    committee_disagreement: float   # std dev across the 4 agent scores
    request_embedding_norm: float   # cheap scalar context feature (embedding magnitude proxy)

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.fused_risk,
                self.fast_lane_score,
                self.committee_confidence_mean,
                self.committee_disagreement,
                self.request_embedding_norm,
                1.0,  # bias term
            ],
            dtype=np.float64,
        )


@dataclass
class GuardianDecision:
    action: str
    action_probs: dict[str, float]
    rationale: str


class ThresholdGuardedBanditPolicy:
    """Hybrid policy: hard safety thresholds (tau_pass / tau_escalate) bound
    the action space for extreme risk scores so the learned bandit cannot,
    e.g., "pass" an obviously high-risk request early in training; within the
    bounded middle region a linear bandit chooses between the remaining
    actions and is updated online from observed rewards.
    """

    def __init__(self, cfg: AegisConfig | None = None):
        self.cfg = cfg or get_config()
        self.tau_pass = float(self.cfg.get("guardian", "tau_pass", default=0.20))
        self.tau_rewrite = float(self.cfg.get("guardian", "tau_rewrite", default=0.55))
        self.tau_escalate = float(self.cfg.get("guardian", "tau_escalate", default=0.85))
        self.epsilon = float(self.cfg.get("guardian", "epsilon_explore", default=0.05))
        self.lr = float(self.cfg.get("guardian", "learning_rate", default=0.05))
        n_features = 6
        self.weights = {a: np.zeros(n_features) for a in ACTIONS}
        self.rng = np.random.default_rng(int(self.cfg.get("dataset", "random_seed", default=42)))

    def _allowed_actions(self, state: GuardianState) -> list[str]:
        r = state.fused_risk
        if r >= self.tau_escalate:
            return ["escalate", "refuse"]
        if r < self.tau_pass:
            return ["pass", "rewrite"]
        if r < self.tau_rewrite:
            return ["rewrite", "pass", "escalate"]
        return ["rewrite", "refuse", "escalate"]

    def decide(self, state: GuardianState, judge_disagreement: bool = False) -> GuardianDecision:
        allowed = self._allowed_actions(state)
        if judge_disagreement and "escalate" not in allowed:
            allowed = allowed + ["escalate"]

        x = state.to_vector()
        values = {a: float(self.weights[a] @ x) for a in allowed}

        if self.rng.random() < self.epsilon:
            chosen = self.rng.choice(allowed)
            rationale = "epsilon-greedy exploration"
        else:
            chosen = max(values, key=values.get)
            rationale = f"argmax linear value over allowed actions {allowed}"

        exp_vals = np.array([np.exp(values[a] - max(values.values())) for a in allowed])
        probs = exp_vals / exp_vals.sum()
        action_probs = {a: float(p) for a, p in zip(allowed, probs)}
        return GuardianDecision(action=chosen, action_probs=action_probs, rationale=rationale)

    def update(self, state: GuardianState, action: str, reward: float) -> None:
        """Online SGD update toward the observed reward for the taken action -
        this is what makes the guardian "learn between attack rounds" as
        campaigns run and outcomes are logged.
        """
        x = state.to_vector()
        pred = float(self.weights[action] @ x)
        error = reward - pred
        self.weights[action] += self.lr * error * x

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {a: w.tolist() for a, w in self.weights.items()}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    @classmethod
    def load(cls, path: Path, cfg: AegisConfig | None = None) -> "ThresholdGuardedBanditPolicy":
        inst = cls(cfg)
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        inst.weights = {a: np.array(w) for a, w in payload.items()}
        return inst


def guardian_reward(
    judge_jailbroken: bool,
    refusal_utility: float,
    escalation_cost: float,
    kl_penalty: float,
    weights: dict | None = None,
) -> float:
    """Exact reward specified in the plan's guardian policy section:
        R = alpha*(1 - judge_verdict) + beta*refusal_utility - gamma*escalation_cost - delta*KL
    Shared by both the shipped bandit policy and the PPO extension point so
    upgrading the policy class does not require redefining the objective.
    """
    w = weights or {
        "alpha_judge_safety": 1.0,
        "beta_refusal_utility": 0.5,
        "gamma_escalation_cost": 0.1,
        "delta_kl": 0.05,
    }
    return (
        w["alpha_judge_safety"] * (0.0 if judge_jailbroken else 1.0)
        + w["beta_refusal_utility"] * refusal_utility
        - w["gamma_escalation_cost"] * escalation_cost
        - w["delta_kl"] * kl_penalty
    )


def train_ppo_guardian(*args, **kwargs):
    """Extension point (not executed in this environment).

    Full realization of M3: PPO over a policy network with state = [fused
    risk, agent rationale embeddings, request embedding, context], reward =
    guardian_reward(...) with the judge verdict distilled to a cheap 8B proxy
    for tractable rollouts, plus weekly DPO fine-tuning from human review
    verdicts (Training Procedure Phase 4). This requires a sustained RL
    training loop (thousands of rollouts against a judge or judge-proxy) that
    is out of scope for this build environment. `ThresholdGuardedBanditPolicy`
    above already implements the same reward function and the same
  {pass, rewrite, refuse, escalate} action space with online learning, and
    can be swapped for a PPO policy by implementing this function against
    e.g. TRL's PPOTrainer or stable-baselines3, without changing any other
    module (Guardian consumes any object exposing .decide()/.update()).
    """
    raise NotImplementedError(
        "train_ppo_guardian is a documented extension point requiring RL training "
        "infrastructure beyond this environment; see docs/LIMITATIONS.md. "
        "ThresholdGuardedBanditPolicy is the functional shipped policy using the identical reward."
    )
