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

Reads and writes must go in layer order, as in programs/runtime.py.
"""
import math, sys, threading

import numpy as np

from .runtime import SAFE


class Stream:
    def __init__(self, code, table, n_layers, start, length, first, reply_from, timeout=10.0):
        """start, length: the absolute positions of this pass; reply_from: the first reply position."""
        self.code, self.table, self.n_layers, self.timeout = code, table, n_layers, timeout
        lo = max(first - start, 0)
        self.idx = list(range(lo, length))                      # current tokens, in this pass
        self.in_reply = [start + i >= reply_from for i in self.idx]
        self.writes, self.events, self.errors = [], [], []
        self.waiting = self.reply = None
        self.go, self.yielded = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._main, daemon=True)
        self.started = False

    def __call__(self, L, h):
        import mlx.core as mx
        if not self.idx:
            return h
        if not self.started:
            self.started = True
            self.thread.start()
            self._wait()
        while True:
            changed = False
            due = [w for w in self.writes if w[0] <= L]
            self.writes = [w for w in self.writes if w[0] > L]
            if due:
                delta = np.zeros(h.shape[1:], dtype=np.float32)
                for wl, name, amounts in due:
                    if wl < L:
                        self.errors.append(f"write {name} at layer {wl} came after the pass reached layer {L}")
                        continue
                    _, d, _, spread = self.table[name]
                    delta[self.idx] += np.asarray(amounts, dtype=np.float32)[:, None] * spread * d[None]
                h = h + mx.array(delta)[None].astype(h.dtype)
                changed = True
            if self.waiting is not None and self.waiting[0] <= L:
                wl, name = self.waiting
                if wl < L:
                    self._answer(error=f"read {name} at layer {wl} came after the pass reached layer {L}; "
                                       f"reads and writes must go in layer order")
                else:
                    _, d, mean, spread = self.table[name]
                    x = np.array(h[0, mx.array(self.idx)].astype(mx.float32))
                    self._answer(value=[float(v) for v in (x @ d - mean) / spread])
                self._wait()
                changed = True
            if not changed:
                break
        if L == self.n_layers - 1 and self.waiting is not None:
            self._answer(error="the program asked for a layer after the last one")
            self._wait()
        return h

    def _wait(self):
        if not self.yielded.wait(self.timeout):
            self.errors.append(f"stopped: the program ran for more than {self.timeout:.0f} seconds")
            self.waiting = None
            return
        self.yielded.clear()

    def _answer(self, value=None, error=None):
        self.reply, self.waiting = (value, error), None
        self.go.set()

    # ------------------------------------------------------------ inside the program's thread

    def _name(self, name):
        if name not in self.table:
            raise ValueError(f"{name!r} is not an instruction")
        return name

    def read(self, name):
        name = self._name(name)
        self.waiting = (self.table[name][0], name)
        self.yielded.set()
        self.go.wait()
        self.go.clear()
        value, error = self.reply
        if error:
            raise ValueError(error)
        self.events.append(("read", name))
        return value

    def write(self, name, amount):
        name = self._name(name)
        n = len(self.idx)
        if isinstance(amount, (int, float)) and not isinstance(amount, bool):
            amounts = [float(amount)] * n
        elif isinstance(amount, (list, tuple)) and len(amount) == n:
            amounts = [float(a) for a in amount]
        else:
            raise ValueError(f"amount must be a number or a list of {n} numbers")
        if not all(math.isfinite(a) for a in amounts):
            raise ValueError("amount is not a finite number")
        self.writes.append((self.table[name][0], name, amounts))
        self.events.append(("write", name))

    def _main(self):
        env = dict(__builtins__=SAFE, read=self.read, write=self.write, n=len(self.idx),
                   in_reply=list(self.in_reply), instructions=sorted(self.table))
        try:
            exec(compile(self.code, "<program>", "exec"), env)
        except Exception as e:
            self.errors.append(f"{type(e).__name__}: {e}")
        self.waiting = None
        self.yielded.set()


def score(live, ids, target, code, table, first, per_token=False):
    """(change source: the log-probability of target after ids, with the program over the whole
    sequence; the program's errors). per_token: the mean over target tokens, not the sum."""
    import mlx.core as mx
    from ..finetune.steer import forward
    seq = ids + target[:-1]
    hook = Stream(code, table, len(live.layers), 0, len(seq), first, len(ids)) if code else None
    logits = forward(live.model, seq, hook)[0, len(ids) - 1:].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    total = float(sum(lp[i, t].item() for i, t in enumerate(target)))
    return (total / len(target) if per_token else total), (hook.errors if hook else [])


def generate(live, ids, code, table, first, max_tokens=300, stop="\n```"):
    """The greedy reply after ids, with the program on every pass. Returns (text, errors)."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(live.model)
    mk = lambda s, n: Stream(code, table, len(live.layers), s, n, first, len(ids)) if code else None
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
