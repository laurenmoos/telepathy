import pytest

from telepathy.model.live import Live


def test_missing_adapter_is_an_error():
    with pytest.raises(FileNotFoundError, match="runs/does_not_exist"):
        Live("mlx-community/Qwen3-8B-4bit", adapter="runs/does_not_exist")
