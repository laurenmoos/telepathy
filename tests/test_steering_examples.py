from pathlib import Path

from telepathy.programs.stream import SAFE, Stream

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "steering"


def run_example(filename, signals):
    vm = Stream((EXAMPLES / filename).read_text(), {}, 36, 0, 3, 0, 1)
    assert not vm.errors
    writes = {}
    exec(vm.compiled, dict(__builtins__=SAFE, in_reply=[False, True, True],
                           read=signals.__getitem__, write=writes.__setitem__))
    return writes


def test_redirect_simplification_branches_on_the_rewrite_signal():
    writes = run_example("redirect_simplification.py", {
        "simp@6": [2.0, 2.0, 2.0], "rw@12": [1.0, 1.0, -1.0], "ring_nf@24": [1.0, -1.0, 1.0],
    })
    assert writes == {"simp@18": [0.0, -0.75, -0.75], "rw@18": [0.0, 1.5, 0.0],
                      "ring_nf@18": [0.0, 0.0, 1.5], "nlinarith@24": [0.0, 0.0, 1.0]}


def test_arithmetic_router_picks_different_writes_on_different_tokens():
    writes = run_example("route_arithmetic.py", {
        "linarith@6": [0.0, 2.0, 0.0], "nlinarith@12": [3.0, 0.0, 2.0], "ring_nf@24": [1.0, 0.0, 1.0],
    })
    assert writes == {"ring_nf@18": [0.0, 0.0, 1.5], "linarith@24": [0.0, 1.5, 0.0],
                      "nlinarith@24": [0.0, 0.0, 2.0]}
