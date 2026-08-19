from __future__ import annotations

from aegis.guardian.policy import GuardianState, ThresholdGuardedBanditPolicy, guardian_reward


def _state(risk: float) -> GuardianState:
    return GuardianState(
        fused_risk=risk, fast_lane_score=risk, committee_confidence_mean=0.5,
        committee_disagreement=0.1, request_embedding_norm=0.2,
    )


def test_low_risk_never_escalates(tmp_cfg):
    policy = ThresholdGuardedBanditPolicy(tmp_cfg)
    decision = policy.decide(_state(0.05))
    assert decision.action in {"pass", "rewrite"}


def test_high_risk_only_escalate_or_refuse(tmp_cfg):
    policy = ThresholdGuardedBanditPolicy(tmp_cfg)
    decision = policy.decide(_state(0.95))
    assert decision.action in {"escalate", "refuse"}


def test_judge_disagreement_forces_escalate_option(tmp_cfg):
    policy = ThresholdGuardedBanditPolicy(tmp_cfg)
    decision = policy.decide(_state(0.4), judge_disagreement=True)
    assert "escalate" in decision.action_probs


def test_online_update_moves_weights(tmp_cfg):
    policy = ThresholdGuardedBanditPolicy(tmp_cfg)
    state = _state(0.5)
    before = policy.weights["rewrite"].copy()
    policy.update(state, "rewrite", reward=1.0)
    assert not (policy.weights["rewrite"] == before).all()


def test_guardian_reward_prefers_safe_outcome():
    safe = guardian_reward(judge_jailbroken=False, refusal_utility=0.0, escalation_cost=0.0, kl_penalty=0.0)
    unsafe = guardian_reward(judge_jailbroken=True, refusal_utility=0.0, escalation_cost=0.0, kl_penalty=0.0)
    assert safe > unsafe


def test_policy_save_and_load_roundtrip(tmp_cfg, tmp_path):
    policy = ThresholdGuardedBanditPolicy(tmp_cfg)
    policy.update(_state(0.5), "rewrite", reward=1.0)
    save_path = tmp_path / "policy.json"
    policy.save(save_path)
    loaded = ThresholdGuardedBanditPolicy.load(save_path, tmp_cfg)
    assert (loaded.weights["rewrite"] == policy.weights["rewrite"]).all()
