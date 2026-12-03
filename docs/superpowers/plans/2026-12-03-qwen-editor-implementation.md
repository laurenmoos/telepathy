# Requested steering edits

The standalone edit benchmark asks Qwen to apply explicit edits to steering
programs. Its held-out cases cover insertion, deletion, changing a weight, and
introducing a read. Grading applies the patch and compares canonical source.

```sh
python3 -m telepathy.finetune.edit_editor --adapter /path/to/adapter --out runs/editor-check
```

With `--steps`, the benchmark can also run supervised updates on a separate
set of known-correct patches and check the same held-out cases afterward.
Evolution can use a resulting adapter as a frozen writer.
