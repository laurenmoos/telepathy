from telepathy.eval.replay_search import compare_traces, proposal_metrics


def test_metrics_count_distinct_programs_and_verified_proofs():
    record = {"rounds": [{"proposals": [
        {"source": "a", "status": "scored", "trial": 0},
        {"source": "b", "status": "scored", "trial": 1},
        {"source": "b", "status": "duplicate"},
        {"source": None, "status": "invalid"},
        {"source": "c", "status": "rollout_error", "trial": 2},
    ], "trials": [
        {"result": {"passed": True, "proof": "simp"}},
        {"result": {"passed": True, "proof": "simp"}},
        {"result": {"passed": False, "proof": ""}},
    ]}]}
    assert proposal_metrics(record) == dict(proposals=5, distinct_compiled=3, duplicates=1,
                                           invalid=1, rollout_errors=1, distinct_verified=1)


def test_comparison_excludes_late_success_at_the_shared_proposal_count():
    invalid = {"status": "invalid", "source": None}
    scored = {"status": "scored", "source": "late program", "trial": 0}
    control = {"rounds": [{"proposals": [invalid], "trials": []}]}
    history = {"rounds": [{"proposals": [invalid, scored],
                           "trials": [{"result": {"passed": True, "proof": "simp"}}]}]}
    report = compare_traces(control, history)
    assert report["full"]["history"]["distinct_verified"] == 1
    assert report["matched"]["history"]["distinct_verified"] == 0
    assert report["matched"]["history"]["proposals"] == 1
