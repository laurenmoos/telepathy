"""Programs that act on the whole reply: the program runs once per forward pass, on that pass's
current tokens.

The current tokens of a pass are its positions from `first` (the problem's first token) on. When a
reply is scored, one pass covers the prompt and the whole reply, so the program sees every current
token at once. When a reply is generated, the prompt pass sees the problem's tokens and each later
pass sees one new token. The model reads causally, so a program whose values at a token depend only
on that token gives the same result both ways.

    read(name)            the value of instruction `name` at each current token, a list
                          (0 is typical, +2 or -2 unusual)
    write(name, amount)   change the state along `name` at each current token by amount, a number
                          or a list with one number per current token
    n                     the number of current tokens
    in_reply              a list: True where the current token is part of the reply

The program runs once per instruction layer (see Stream), so its lines may come in any order.
"""
import math, re

import numpy as np

from .runtime import SAFE


class Stream:
    """The program runs once at each instruction layer, in order. At layer L, read(name) gives the
    real values for instructions at layers up to L (taken before the writes at their layer), and
    zeros (typical) for higher layers; only the writes at layer L are applied. So reads and writes may come in
    any order in the code."""

    def __init__(self, code, table, n_layers, start, length, first, reply_from, lenient=False, cap=None):
        """start, length: the absolute positions of this pass; reply_from: the first reply position.
        lenient: a name that is not an instruction is not an error: its read gives zeros and its
        write does nothing (the names go to self.unknown). cap: the summed amount written to one
        name at one token is clipped to [-cap, cap]."""
        self.code, self.table, self.n_layers, self.lenient, self.cap = code, table, n_layers, lenient, cap
        self.unknown = set()
        lo = max(first - start, 0)
        self.idx = list(range(lo, length))                      # current tokens, in this pass
        self.in_reply = [start + i >= reply_from for i in self.idx]
        self.layers = sorted({v[0] for v in table.values()})
        self.values, self.errors, self.events = {}, [], []
        code = re.sub(r"^\s*(import\s+\S.*|from\s+\S+\s+import\s+.*)$", "", code, flags=re.M)   # imports: dropped
        try:
            self.compiled = compile(code, "<program>", "exec")
        except SyntaxError as e:
            self.compiled = None
            self.errors.append(f"line {e.lineno}: {e.msg}")

    def __call__(self, L, h):
        import mlx.core as mx
        if not self.idx or self.compiled is None or L not in self.layers or self.errors:
            return h
        writes = []
        here = [n for n, v in self.table.items() if v[0] == L]          # every instruction at L
        x = np.array(h[0, mx.array(self.idx)].astype(mx.float32))
        D = np.stack([self.table[n][1] for n in here], 1)
        mean = np.array([self.table[n][2] for n in here]); spread = np.array([self.table[n][3] for n in here])
        for n, col in zip(here, ((x @ D - mean) / spread).T):
            self.values[n] = [float(v) for v in col]

        def read(name):
            name = self._name(name)
            if name is None:
                return [0.0] * len(self.idx)
            self.events.append(("read", name))
            if self.table[name][0] > L:
                return [0.0] * len(self.idx)
            return list(self.values[name])

        def write(name, amount):
            name = self._name(name)
            n = len(self.idx)
            if name is None:
                return
            if isinstance(amount, (int, float)) and not isinstance(amount, bool):
                amounts = [float(amount)] * n
            elif isinstance(amount, (list, tuple)) and len(amount) == n:
                amounts = [float(a) for a in amount]
            else:
                got = f"a list of {len(amount)}" if isinstance(amount, (list, tuple)) else type(amount).__name__
                raise ValueError(f"amount must be a number or a list of n={n} numbers (one per current "
                                 f"token); it was {got}")
            if not all(math.isfinite(a) for a in amounts):
                raise ValueError("amount is not a finite number")
            self.events.append(("write", name))
            if self.table[name][0] == L:
                writes.append((name, amounts))

        env = dict(__builtins__=SAFE, read=read, write=write, n=len(self.idx),
                   in_reply=list(self.in_reply), instructions=sorted(self.table))
        try:
            exec(self.compiled, env)
        except Exception as e:
            self.errors.append(f"{type(e).__name__}: {e}")
            return h
        if writes:
            delta = np.zeros(h.shape[1:], dtype=np.float32)
            total = {}
            for name, amounts in writes:             # writes to one name add up
                total[name] = total.get(name, 0) + np.asarray(amounts, dtype=np.float32)
            for name, amounts in total.items():
                if self.cap is not None:
                    amounts = np.clip(amounts, -self.cap, self.cap)
                _, d, _, spread = self.table[name]
                delta[self.idx] += amounts[:, None] * spread * d[None]
            h = h + mx.array(delta)[None].astype(h.dtype)
        return h

    def _name(self, name):
        if name not in self.table and self.lenient:
            self.unknown.add(str(name))
            return None
        if name not in self.table:
            import difflib
            near = difflib.get_close_matches(str(name), list(self.table), 1)
            raise ValueError(f"{name!r} is not an instruction" + (f"; did you mean {near[0]!r}?" if near else ""))
        return name


def score(live, ids, target, code, table, first, per_token=False, positions=None, lenient=False, cap=None):
    """(the log-probability of target after ids, with the program over the whole sequence; the
    program's errors). per_token: the mean over target tokens, not the sum. positions: the mean over
    only these target token indices."""
    import mlx.core as mx
    from ..finetune.steer import forward
    seq = ids + target[:-1]
    hook = Stream(code, table, len(live.layers), 0, len(seq), first, len(ids), lenient, cap) if code else None
    logits = forward(live.model, seq, hook)[0, len(ids) - 1:].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    each = np.array(lp[mx.arange(len(target)), mx.array(target)])
    errors = hook.errors if hook else []
    if positions is not None:
        return (float(each[positions].mean()) if len(positions) else 0.0), errors
    total = float(each.sum())
    return (total / len(target) if per_token else total), errors


def generate(live, ids, code, table, first, max_tokens=300, stop="\n```", lenient=False, cap=None):
    """The greedy reply after ids, with the program on every pass. Returns (text, errors)."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(live.model)
    mk = lambda s, n: Stream(code, table, len(live.layers), s, n, first, len(ids), lenient, cap) if code else None
    hook = mk(0, len(ids))
    logits = live.prefill(ids, hook, cache)
    errors, out, pos = list(hook.errors) if hook else [], [], len(ids)
    for _ in range(max_tokens):
        y = int(mx.argmax(logits, axis=-1).item())
        if y in live.stop:
            break
        out.append(y)
        if stop in live.tok.decode(out[-8:]):
            break
        hook = mk(pos, 1)
        logits = live.prefill([y], hook, cache)
        if hook:
            errors += hook.errors
        pos += 1
    return live.tok.decode(out).split(stop)[0], errors
