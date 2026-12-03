# When the early simplification signal dominates, steer toward rewriting
# or polynomial normalization, depending on the rewrite signal.
simplify = read("simp@6")
rewrite = read("rw@12")
pressure = [min(2.0, max(0.0, s - 0.5)) if replying else 0.0
            for replying, s in zip(in_reply, simplify)]
write("simp@18", [-0.5 * p for p in pressure])
write("rw@18", [p if r > 0 else 0.0 for p, r in zip(pressure, rewrite)])
write("ring_nf@18", [p if r <= 0 else 0.0 for p, r in zip(pressure, rewrite)])

# Read a downstream signal before deciding whether to push the solver.
normalized = read("ring_nf@24")
write("nlinarith@24", [min(p, 1.0) if r <= 0 and z > 0 else 0.0
                      for p, r, z in zip(pressure, rewrite, normalized)])
