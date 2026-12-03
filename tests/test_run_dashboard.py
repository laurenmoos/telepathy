import pytest

from telepathy.eval.run_dashboard import snapshot, summarize


def test_episode_mean_reward_includes_each_contribution():
    record = {"rounds": [{"trials": [
        {"result": {"passed": True}, "rewards": [0.04, 1, 0.5], "robust_reward": 2,
         "noop_penalty": 0, "net_reward": 3.54},
        {"result": {"passed": False}, "rewards": [0, 0, 0], "robust_reward": 0,
         "noop_penalty": 0.10, "net_reward": -0.10},
    ]}]}
    episode = summarize(record, 1)
    fields = ("mean_dense", "mean_solve", "mean_new_approach", "mean_robust_reward",
              "mean_noop_deduction", "mean_net")
    assert [episode[field] for field in fields] == pytest.approx([0.02, 0.5, 0.25, 1, -0.05, 1.72])


def test_metrics_show_complete_passes_and_live_batch_loss(tmp_path):
    import json

    (tmp_path / "state.json").write_text(json.dumps({"step": 8, "panel": list("abcd")}))
    for step in range(1, 10):
        reward = 1 if step <= 4 else 2
        trial = {"result": {"passed": True}, "rewards": [0, reward, 0],
                 "noop_penalty": 0, "net_reward": reward}
        record = {"rounds": [{"trials": [trial]}], "batch_losses": [0.25] if step <= 8 else [100]}
        if step == 6:
            record["batch_losses"] = [-0.75, 0.25]
        if step <= 8:
            record["policy_kl"] = 0.01
        (tmp_path / f"{step:04}-trace.json").write_text(json.dumps(record))
    data = snapshot(tmp_path)
    assert data["passes"] == [
        {"epoch": 1, "mean_reward": 1, "change": None, "mean_loss": 0.25},
        {"epoch": 2, "mean_reward": 2, "change": 1, "mean_loss": 0.05},
    ]
    assert data["episodes"][-1]["batch_losses"] == [100]
    assert data["episodes"][-1]["mean_loss"] == 100
    assert data["episodes"][5]["mean_loss"] == -0.25
    assert "policy_kl" not in data["episodes"][-2]

    (tmp_path / "state.json").write_text(json.dumps({"step": 6, "panel": list("abcd")}))
    data = snapshot(tmp_path)
    assert data["passes"] == [{"epoch": 1, "mean_reward": 1, "change": None, "mean_loss": 0.25}]
    assert data["current_pass"] == {"epoch": 2, "saved": 2, "mean_reward": 2, "mean_loss": -1 / 12}

    (tmp_path / "state.json").write_text(json.dumps({"step": 4, "panel": list("abcd")}))
    assert snapshot(tmp_path)["current_pass"] == {
        "epoch": 2, "saved": 0, "mean_reward": None, "mean_loss": None,
    }


def test_episode_axis_includes_the_planned_run_before_the_first_checkpoint(tmp_path):
    import json

    config = {"archive_cases": 4, "archive_epochs": 2, "archive_panel": list("abcd")}
    (tmp_path / "manifest.json").write_text(json.dumps({"behavior_training": {"archive": config}}))
    data = snapshot(tmp_path)
    assert data["planned_episodes"] == 8
    assert data["theorem_panel"] == list("abcd")

    (tmp_path / "state.json").write_text(json.dumps({"step": 1, "panel": ["a"]}))
    data = snapshot(tmp_path)
    assert data["episodes_per_pass"] == 4
    assert data["current_pass"]["saved"] == 1
    assert data["passes"] == []


def test_episode_without_backward_batches_has_no_mean_loss():
    episode = summarize({"rounds": [], "batch_losses": []}, 1)
    assert episode["mean_loss"] is None
