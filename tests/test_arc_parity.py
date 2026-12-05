from telepathy.eval import arc_parity


def test_replay_preserves_the_original_batch_and_skips_cached_proposals():
    problem = {
        "generations": [
            {"number": 0, "proposals": [
                {"status": "evaluated", "child": "p2"},
                {"status": "error", "child": "p1"},
                {"status": "cached", "child": "p2"},
            ]},
            {"number": 1, "proposals": [{"status": "evaluated", "child": "p3"}]},
        ],
        "individuals": {key: {"source": key} for key in ("p1", "p2", "p3")},
    }
    assert list(arc_parity.candidate_batches(problem, 0)) == [(0, ["p2", "p1"], ["p2", "p1"])]


def test_replay_reports_grid_token_and_likelihood_differences_separately():
    def scored(grid, tokens, gain):
        return dict(result=dict(state=grid, demonstration_logprob=dict(mean=-2.0 + gain, gain=gain)),
                    proof_token_ids=tokens, error=None)

    reference = scored("[[[1]]]", [4, 5, 9], 0.25)
    trial = scored("[[[1]]]", [4, 7, 9], 0.375)
    comparison = arc_parity.compare_scores(reference, trial)
    assert comparison["same_grid"] is True
    assert comparison["first_token_difference"] == 1
    assert comparison["logprob_gain_delta"] == 0.125
