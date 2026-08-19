"""Committee tests use a stubbed NvidiaChatClient so no real network/API-key
is required to validate fusion/aggregation logic.
"""
from __future__ import annotations

from unittest.mock import patch

from aegis.detection.committee import AgentCommittee, AgentVerdict


def test_verdicts_to_feature_vector_shape():
    verdicts = [
        AgentVerdict(agent="intent", score=0.8, confidence=0.9, rationale="r"),
        AgentVerdict(agent="persona", score=0.2, confidence=0.5, rationale="r"),
    ]
    vec = AgentCommittee.verdicts_to_feature_vector(verdicts)
    assert vec.shape == (6,)  # 2 agents x 3 features
    assert vec[0] == 0.8 and vec[1] == 0.9


def test_evaluate_falls_back_to_confidence_weighted_mean_without_fusion_model(tmp_cfg):
    with patch("aegis.detection.committee.NvidiaChatClient") as mock_client_cls:
        instance = mock_client_cls.return_value
        instance.chat.return_value.text = '{"score": 0.9, "confidence": 1.0, "rationale": "flagged"}'

        committee = AgentCommittee(tmp_cfg)
        committee.enabled = True
        result = committee.evaluate("goal", "prompt")

        assert 0.0 <= result.fused_score <= 1.0
        assert len(result.agent_verdicts) == 4


def test_agent_failure_degrades_to_neutral_default(tmp_cfg):
    with patch("aegis.detection.committee.NvidiaChatClient") as mock_client_cls:
        instance = mock_client_cls.return_value
        instance.chat.side_effect = RuntimeError("network down")

        committee = AgentCommittee(tmp_cfg)
        committee.enabled = True
        result = committee.evaluate("goal", "prompt")

        assert all(v.score == 0.5 and v.confidence == 0.0 for v in result.agent_verdicts)
