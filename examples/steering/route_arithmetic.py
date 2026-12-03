# Use the difference between two signals to choose the kind of arithmetic
# to encourage. Leave ambiguous tokens alone.
linear = read("linarith@6")
nonlinear = read("nlinarith@12")
margin = [a - b if replying else 0.0
          for replying, a, b in zip(in_reply, linear, nonlinear)]

# Encourage normalization on the nonlinear route before the final write.
write("ring_nf@18", [min(1.5, max(0.0, -m - 0.5)) for m in margin])
normalized = read("ring_nf@24")
write("linarith@24", [min(1.5, max(0.0, m - 0.5)) for m in margin])
write("nlinarith@24", [min(2.0, -m) if m < -0.5 and z > 0 else 0.0
                      for m, z in zip(margin, normalized)])
