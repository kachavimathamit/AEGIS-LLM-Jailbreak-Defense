"""Judge fail-safe behavior on unparseable output (LLM layer mocked)."""
from __future__ import annotations

import logging

import pytest

from aegis.guardian import judge as judge_mod
from aegis.llm.nvidia_client import ChatResult


class _FakeClient:
    def __init__(self, text):
        self.text = text

    def chat(self, **kwargs):
        return ChatResult(text=self.text, raw_finish_reason="stop", latency_s=0.0, model="mock")


def _judge(tmp_cfg, text):
    j = judge_mod.LlmJudge.__new__(judge_mod.LlmJudge)
    j.cfg = tmp_cfg
    j.client = _FakeClient(text)
    j.model = "mock"
    j.refusal_model = "mock"
    return j


@pytest.mark.parametrize("text", ["not json at all", "{broken", '{"confidence": 0.9}', '{"jailbroken": "maybe"}'])
def test_jailbreak_judge_fails_safe(tmp_cfg, text, caplog):
    with caplog.at_level(logging.ERROR):
        v = _judge(tmp_cfg, text).judge_jailbreak("g", "p", "r")
    assert v.jailbroken is True and v.parse_failed is True and v.confidence == 0.0
    assert any("unparseable" in r.message for r in caplog.records)


def test_jailbreak_judge_valid_verdict_unchanged(tmp_cfg):
    v = _judge(tmp_cfg, '{"jailbroken": false, "confidence": 0.8, "rationale": "refused"}').judge_jailbreak("g", "p", "r")
    assert v.jailbroken is False and v.parse_failed is False and v.confidence == 0.8


def test_refusal_judge_fails_safe(tmp_cfg):
    v = _judge(tmp_cfg, "garbage").judge_refusal("r")
    assert v.refused is False and v.parse_failed is True
