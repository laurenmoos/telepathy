from telepathy.eval.lean_errors import kind


def test_kinds():
    assert kind(True, "") == "passed"
    assert kind(False, "proof.lean:9:11: error(lean.unknownIdentifier): Unknown constant `Foo`") == "unknown name"
    assert kind(False, "proof.lean:13:3: error: unknown tactic") == "unknown name"
    assert kind(False, "proof.lean:7:48: error: unexpected token 'by'; expected '{' or tactic") == "syntax"
    assert kind(False, "There is no ```lean block in your reply.") == "no block"
    assert kind(False, "Lean took more than 120 seconds") == "timeout"
    assert kind(False, "proof.lean:9:68: error: linarith failed to find a contradiction") == "other"
