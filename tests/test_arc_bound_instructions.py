import mlx.core as mx
import numpy as np

from telepathy.instructions.table import load_table, save_table
from telepathy.programs.vector import VectorBatch
from telepathy.tasks.arc.bound_instructions import initial_cell_programs, next_output_cell


def test_output_cell_follows_the_actual_reply():
    assert next_output_cell("[[", bare=True) == (0, 0)
    assert next_output_cell("[[1, 2], [3,", bare=True) == (1, 1)
    assert next_output_cell('{"outputs": [[[1]], [[', bare=False) == (0, 0)
    assert next_output_cell('{"outputs": [[[1, 2], [', bare=False) == (1, 0)
    assert next_output_cell('{"outputs": [[[1]]], "rule": "2', bare=False) is None


def test_write_is_limited_to_saved_cell_even_if_program_writes_everywhere(tmp_path):
    bank = {"cell@0": (0, np.array([1.0], dtype=np.float32), 0.0, 1.0, (1, 0))}
    path = tmp_path / "directions.npz"
    save_table(bank, path)
    bank = load_table(path)
    vector = VectorBatch(["write('cell@0', 2.0)"], bank, 4.0)
    hook = vector.pass_([0], 0, 4, 0, 0, output_cells=[[None, (1, 0), (0, 0), (1, 0)]])
    assert hook(0, mx.zeros((1, 4, 1))).reshape(-1).tolist() == [0.0, 2.0, 0.0, 2.0]


def test_initial_programs_cover_each_instruction_and_combine_cells():
    bank = {"demo_1_cell_1_1@0": (0, None, 0.0, 1.0, (0, 0)),
            "demo_1_cell_1_2@0": (0, None, 0.0, 1.0, (0, 1)),
            "demo_2_cell_1_1@0": (0, None, 0.0, 1.0, (0, 0))}
    programs = list(initial_cell_programs(bank, 1, (0.5, 1.0, 2.0)))
    assert len(programs) == 9
    assert sum(source.count("write(") == 2 for source in programs) == 3
    assert all("demo_2" not in source for source in programs)


def test_cache_scope_records_the_cell_extraction_limit(tmp_path):
    from telepathy.finetune.evolution import cache_scope
    from telepathy.finetune.evolution_config import resolve_pipeline

    _, _, cfg = resolve_pipeline(None, {"task": "arc"})
    scope = cache_scope(tmp_path, None, cfg)
    assert scope["evaluation"]["max_cells_per_demo"] == cfg["max_cells_per_demo"]


def test_scalar_execution_cannot_write_an_instruction_outside_its_cell():
    from telepathy.programs.stream import Stream

    bank = {"cell@0": (0, np.array([1.0], dtype=np.float32), 0.0, 1.0, (1, 0))}
    stream = Stream("write('cell@0', 2.0)", bank, 1, 0, 1, 0, 0)
    result = stream(0, mx.zeros((1, 1, 1)))
    assert result.reshape(-1).tolist() == [0.0]
    assert stream.errors == ["ValueError: cell-bound instructions require the vectorized ARC decoder"]
