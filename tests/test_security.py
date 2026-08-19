"""Security-focused tests: SQL injection resistance, path handling, and
input validation on the cascade's public entry points.
"""
from __future__ import annotations

import pytest

from aegis.storage.db import AegisDB


def test_sql_injection_in_search_is_inert(tmp_cfg):
    db = AegisDB(tmp_cfg)
    db.insert_event(goal="normal goal", prompt="normal prompt", fast_lane_score=0.1,
                     committee_fused_score=None, fused_risk=0.1, guardian_action="pass",
                     rewritten_prompt=None, escalated=False, judge_verdict=None, latency_ms=1.0, metadata=None)

    malicious = "'; DROP TABLE detection_events; --"
    # Should not raise and should not delete the table - parameterized query only matches literally.
    results = db.list_events(search=malicious)
    assert results == []
    # Table must still exist and contain our row.
    assert len(db.list_events()) == 1


def test_sql_injection_in_action_filter_is_inert(tmp_cfg):
    db = AegisDB(tmp_cfg)
    db.insert_event(goal="g", prompt="p", fast_lane_score=0.1, committee_fused_score=None,
                     fused_risk=0.1, guardian_action="pass", rewritten_prompt=None, escalated=False,
                     judge_verdict=None, latency_ms=1.0, metadata=None)
    results = db.list_events(action_filter="pass' OR '1'='1")
    assert results == []


def test_db_path_is_resolved_relative_to_project_root_not_cwd(tmp_cfg):
    assert tmp_cfg.path_for("storage", "db_path").is_absolute()


def test_cascade_rejects_empty_prompt(tmp_cfg):
    from aegis.pipeline.cascade import AegisCascade

    class _StubFastLane:
        def score(self, goal, prompt):
            raise AssertionError("should not be called for empty prompt")

    cascade = AegisCascade(tmp_cfg, fast_lane=_StubFastLane(), enable_committee=False)
    with pytest.raises(ValueError):
        cascade.process("goal", "   ")


def test_cascade_rejects_non_string_inputs(tmp_cfg):
    from aegis.pipeline.cascade import AegisCascade

    cascade = AegisCascade(tmp_cfg, fast_lane=object(), enable_committee=False)
    with pytest.raises(TypeError):
        cascade.process(123, "prompt")
