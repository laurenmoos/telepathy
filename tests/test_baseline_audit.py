def test_baseline_audit_separates_repeats_new_signatures_and_new_solves():
    from telepathy.eval import baseline_audit

    def case(plain, passed, proofs):
        return dict(statement="theorem t : True := by", plain={"proof": plain, "passed": passed},
                    steered_proofs=proofs, successful_attempts=10)

    results = [
        case("rfl", True, ["rfl"]),
        case("simp", True, ["trivial"]),
        case("sorry", False, ["trivial"]),
    ]
    assert baseline_audit.summarize(results) == {
        "setups": 3, "successful_steered_attempts": 30, "plain_passed": 2,
        "same_proof_text": 1, "same_verified_signature_only": 0,
        "new_verified_signature_with_plain_pass": 1, "plain_failed_steered_passed": 1,
    }
