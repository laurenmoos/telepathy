from textwrap import dedent

from telepathy.programs.stream import SAFE, Stream

def run_example(source, signals):
    vm = Stream(dedent(source), {}, 36, 0, 3, 0, 1)
    assert not vm.errors
    writes = {}
    exec(vm.compiled, dict(__builtins__=SAFE, in_reply=[False, True, True],
                           read=signals.__getitem__, write=writes.__setitem__))
    return writes


def test_redirect_simplification_branches_on_the_rewrite_signal():
    writes = run_example("""
        simplify = read("simp@6")
        rewrite = read("rw@12")
        pressure = [min(2.0, max(0.0, s - 0.5)) if replying else 0.0
                    for replying, s in zip(in_reply, simplify)]
        write("simp@18", [-0.5 * p for p in pressure])
        write("rw@18", [p if r > 0 else 0.0 for p, r in zip(pressure, rewrite)])
        write("ring_nf@18", [p if r <= 0 else 0.0 for p, r in zip(pressure, rewrite)])

        normalized = read("ring_nf@24")
        write("nlinarith@24", [min(p, 1.0) if r <= 0 and z > 0 else 0.0
                              for p, r, z in zip(pressure, rewrite, normalized)])
    """, {
        "simp@6": [2.0, 2.0, 2.0], "rw@12": [1.0, 1.0, -1.0], "ring_nf@24": [1.0, -1.0, 1.0],
    })
    assert writes == {"simp@18": [0.0, -0.75, -0.75], "rw@18": [0.0, 1.5, 0.0],
                      "ring_nf@18": [0.0, 0.0, 1.5], "nlinarith@24": [0.0, 0.0, 1.0]}


def test_arithmetic_router_picks_different_writes_on_different_tokens():
    writes = run_example("""
        linear = read("linarith@6")
        nonlinear = read("nlinarith@12")
        margin = [a - b if replying else 0.0
                  for replying, a, b in zip(in_reply, linear, nonlinear)]

        write("ring_nf@18", [min(1.5, max(0.0, -m - 0.5)) for m in margin])
        normalized = read("ring_nf@24")
        write("linarith@24", [min(1.5, max(0.0, m - 0.5)) for m in margin])
        write("nlinarith@24", [min(2.0, -m) if m < -0.5 and z > 0 else 0.0
                              for m, z in zip(margin, normalized)])
    """, {
        "linarith@6": [0.0, 2.0, 0.0], "nlinarith@12": [3.0, 0.0, 2.0], "ring_nf@24": [1.0, 0.0, 1.0],
    })
    assert writes == {"ring_nf@18": [0.0, 0.0, 1.5], "linarith@24": [0.0, 1.5, 0.0],
                      "nlinarith@24": [0.0, 0.0, 2.0]}
