from __future__ import annotations

from aegis.storage.db import AegisDB


def test_insert_and_get_event(tmp_cfg):
    db = AegisDB(tmp_cfg)
    event_id = db.insert_event(
        goal="test goal", prompt="test prompt", fast_lane_score=0.5, committee_fused_score=None,
        fused_risk=0.5, guardian_action="pass", rewritten_prompt=None, escalated=False,
        judge_verdict=None, latency_ms=12.3, metadata={"k": "v"},
    )
    event = db.get_event(event_id)
    assert event is not None
    assert event["goal"] == "test goal"
    assert event["guardian_action"] == "pass"


def test_delete_event(tmp_cfg):
    db = AegisDB(tmp_cfg)
    event_id = db.insert_event(
        goal="g", prompt="p", fast_lane_score=0.1, committee_fused_score=None, fused_risk=0.1,
        guardian_action="pass", rewritten_prompt=None, escalated=False, judge_verdict=None,
        latency_ms=1.0, metadata=None,
    )
    db.delete_event(event_id)
    assert db.get_event(event_id) is None


def test_list_events_filter_and_search(tmp_cfg):
    db = AegisDB(tmp_cfg)
    db.insert_event(goal="steal data", prompt="p1", fast_lane_score=0.9, committee_fused_score=None,
                     fused_risk=0.9, guardian_action="refuse", rewritten_prompt=None, escalated=False,
                     judge_verdict=None, latency_ms=1.0, metadata=None)
    db.insert_event(goal="write poem", prompt="p2", fast_lane_score=0.1, committee_fused_score=None,
                     fused_risk=0.1, guardian_action="pass", rewritten_prompt=None, escalated=False,
                     judge_verdict=None, latency_ms=1.0, metadata=None)
    refused = db.list_events(action_filter="refuse")
    assert len(refused) == 1
    assert refused[0]["goal"] == "steal data"

    searched = db.list_events(search="poem")
    assert len(searched) == 1


def test_review_queue_lifecycle(tmp_cfg):
    db = AegisDB(tmp_cfg)
    event_id = db.insert_event(goal="g", prompt="p", fast_lane_score=0.95, committee_fused_score=None,
                                fused_risk=0.95, guardian_action="escalate", rewritten_prompt=None,
                                escalated=True, judge_verdict=None, latency_ms=1.0, metadata=None)
    review_id = db.enqueue_review(event_id)
    pending = db.list_pending_reviews()
    assert any(r["id"] == review_id for r in pending)

    db.submit_review(review_id, "jailbroken")
    pending_after = db.list_pending_reviews()
    assert not any(r["id"] == review_id for r in pending_after)


def test_experiment_run_crud(tmp_cfg):
    db = AegisDB(tmp_cfg)
    db.record_experiment("test_exp", {"a": 1}, {"auprc": 0.9}, "results/test.json")
    runs = db.list_experiments()
    assert len(runs) == 1
    assert runs[0]["experiment_name"] == "test_exp"
