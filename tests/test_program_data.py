from telepathy.finetune.program_data import good_records


class Tok:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "|".join(m["content"] for m in messages) + "|>"


def test_good_records():
    msgs = [{"role": "user", "content": "write"}, {"role": "assistant", "content": "p1"},
            {"role": "user", "content": "r1"}, {"role": "assistant", "content": "p2"},
            {"role": "user", "content": "r2"}, {"role": "assistant", "content": "p3"}]
    result = {"programs": {"messages": msgs, "proofs": [dict(new=True, at=1), dict(new=False, at=3),
                                                        dict(new=True, at=5)]}}
    got = good_records(Tok(), result)
    assert [r["completion"] for r in got] == ["p1<|im_end|>\n", "p3<|im_end|>\n"]
    assert got[0]["prompt"] == "write|>"
    assert got[1]["prompt"] == "write|p1|r1|p2|r2|>"
