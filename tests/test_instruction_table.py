import numpy as np

from telepathy.instructions import table


def test_completed_table_round_trips_without_a_sidecar(tmp_path):
    path = tmp_path / "table.npz"
    table.save_table({"simp@3": (3, np.array([1., 0.]), 2.0, 1.0)}, path)
    assert set(tmp_path.iterdir()) == {path}
    layer, direction, mean, spread = table.load_table(path)["simp@3"]
    assert (layer, direction.tolist(), mean, spread) == (3, [1.0, 0.0], 2.0, 1.0)
