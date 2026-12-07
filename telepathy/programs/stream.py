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
import ast
import math, re, sys
from functools import lru_cache

import numpy as np

SAFE = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list", "max", "min",
    "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip", "ValueError")}


@lru_cache(maxsize=256)
def compile_program(code):
    code = re.sub(r"^[ \t]*(import\s+\S.*|from\s+\S+\s+import\s+.*)$", "", code, flags=re.M)
    tree = ast.parse(code, filename="<program>")
    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            raise ValueError("while loops are unavailable; use a bounded for loop")
        if isinstance(node, (ast.Attribute, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.Import, ast.ImportFrom)):
            raise ValueError(f"unsupported Python construct: {type(node).__name__}")
    return compile(tree, "<program>", "exec")


class Stream:
    """The program runs once at each instruction layer, in order. At layer L, read(name) gives the
    real values for instructions at layers up to L (taken before the writes at their layer), and
    zeros (typical) for higher layers; only the writes at layer L are applied. So reads and writes may come in
    any order in the code."""

    def __init__(self, code, table, n_layers, start, length, first, reply_from, lenient=False, cap=None,
                 audit=None):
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
        self.applied = False
        self.audit = audit
        try:
            self.compiled = compile_program(code)
        except SyntaxError as e:
            self.compiled = None
            self.errors.append(f"line {e.lineno}: {e.msg}")
        except ValueError as e:
            self.compiled = None
            self.errors.append(str(e))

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
            if len(self.table[name]) > 4:
                raise ValueError("cell-bound instructions require the vectorized ARC decoder")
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
                if self.audit is not None and any(amounts):
                    self.audit.setdefault("writes", set()).add(sys._getframe(1).f_lineno)

        env = dict(__builtins__=SAFE, read=read, write=write, n=len(self.idx),
                   in_reply=list(self.in_reply), instructions=sorted(self.table))
        old_trace = sys.gettrace()
        remaining = 20_000

        def trace(frame, event, arg):
            nonlocal remaining
            if frame.f_code.co_filename != "<program>":
                return None
            if event == "line":
                remaining -= 1
                if remaining == 0:
                    raise RuntimeError("steering program exceeded its execution limit")
                if self.audit is not None:
                    self.audit.setdefault("lines", set()).add(frame.f_lineno)
            return trace

        sys.settrace(trace)
        try:
            exec(self.compiled, env)
        except Exception as e:
            self.errors.append(f"{type(e).__name__}: {e}")
            return h
        finally:
            sys.settrace(old_trace)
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
            self.applied |= bool(np.any(delta))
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
    seq = ids + target[:-1]
    hook = Stream(code, table, len(live.layers), 0, len(seq), first, len(ids), lenient, cap) if code else None
    from ..model.forward import forward_batch
    logits = forward_batch(live.model, [seq], hook, output_from=len(ids) - 1)[0].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    each = np.array(lp[mx.arange(len(target)), mx.array(target)])
    errors = hook.errors if hook else []
    if positions is not None:
        return (float(each[positions].mean()) if len(positions) else 0.0), errors
    total = float(each.sum())
    return (total / len(target) if per_token else total), errors


def generate_many(live, ids, codes, table, first, max_tokens=300, stop="\n```", lenient=False, cap=None,
                  temperature=0.0, audits=None, capture_tokens=False, vectorized=False, steering_scales=None,
                  measure_activations=False, output_context=None, fixed_batch=False, ban_overlapping_writes=False,
                  settled=None):
    """Generate proofs for the same prompt using independent steering programs on batched GPU passes.

    settled(text): optional; True when more tokens cannot change how the reply is graded. That lane
    stops early, so a batch is not held up by one reply that never ends."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    width = len(codes)
    if steering_scales is not None and not vectorized:
        raise ValueError("steering scales require vectorized programs")
    if measure_activations and not vectorized:
        raise ValueError("activation coverage requires vectorized programs")
    if ban_overlapping_writes and not vectorized:
        raise ValueError("Banning overlapping writes requires vectorized programs")
    if not width:
        return []
    audits = audits if audits is not None else [None] * width
    errors, out = ([[] for _ in codes] for _ in range(2))
    stats = [dict(tokens=0, applied=False) for _ in codes]
    active = [True] * width
    lanes = list(range(width))
    sample = make_sampler(temp=temperature, top_p=0.95, top_k=20) if temperature else None
    cache = make_prompt_cache(live.model)
    if vectorized:
        from .vector import VectorBatch
        vector = VectorBatch(codes, table, cap, steering_scales, measure_activations=measure_activations,
                             ban_overlapping_writes=ban_overlapping_writes)
    pending = None
    # Keep stochastic batches intact so dropping rows cannot change RNG draws.
    compact = not fixed_batch and sample is None and bool(cache) and all(type(layer) is KVCache for layer in cache)

    def feed(sequences, start, length):
        nonlocal pending
        if vectorized:
            cells = colors = None
            if (vector.sites or vector.needs_input_color) and output_context is not None:
                contexts = [output_context(live.tok.decode(out[lane])) for lane in lanes]
                cells = [[None] * (length - 1) + [site] for site, _ in contexts]
                if vector.needs_input_color:
                    colors = [[-1] * (length - 1) + [color] for _, color in contexts]
            pending = vector.pass_(lanes, start, length, first, len(ids), output_cells=cells, input_colors=colors)
            return live.prefill_batch(sequences, pending, cache)
        hooks = [Stream(codes[i], table, len(live.layers), start, length, first, len(ids), lenient, cap, audits[i])
                 if codes[i] and active[i] else None for i in lanes]

        def layer_hook(layer, h):
            if not any(vm and layer in vm.layers for vm in hooks):
                return h
            return mx.concatenate([vm(layer, h[i:i + 1]) if vm else h[i:i + 1]
                                   for i, vm in enumerate(hooks)], axis=0)
        logits = live.prefill_batch(sequences, layer_hook, cache)
        for i, vm in zip(lanes, hooks, strict=True):
            if vm:
                errors[i].extend(vm.errors)
                stats[i]["applied"] |= vm.applied
                active[i] &= not vm.errors
        return logits

    def finish_vector_pass(output):
        if pending is not None:
            results = pending.finish(output, [audits[i] for i in lanes], [active[i] for i in lanes])
            for i, (applied, error) in zip(lanes, results, strict=True):
                stats[i]["applied"] |= applied
                if error:
                    errors[i].append(error)
                    active[i] = False

    logits = feed([ids] * width, 0, len(ids))
    if max_tokens <= 0:
        finish_vector_pass(logits)
    for step in range(max_tokens):
        if not any(active):
            break
        tokens = (mx.argmax(logits, axis=-1) if sample is None else
                  sample(logits - mx.logsumexp(logits, axis=-1, keepdims=True)))
        finish_vector_pass(tokens)
        tokens = tokens.tolist()
        for i, token in zip(lanes, tokens, strict=True):
            if not active[i]:
                continue
            stats[i]["tokens"] = step + 1
            if token in live.stop:
                if capture_tokens:
                    stats[i]["stop_token"] = token
                active[i] = False
                continue
            out[i].append(token)
            if stop in live.tok.decode(out[i][-8:]):
                active[i] = False
            elif settled is not None and settled(live.tok.decode(out[i])):
                active[i] = False
        if any(active) and step + 1 < max_tokens:
            if compact:
                keep = [row for row, lane in enumerate(lanes) if active[lane]]
                if len(keep) != len(lanes):
                    indices = mx.array(keep)
                    for layer in cache:
                        keys, values, offset = layer.state
                        layer.state = keys[indices], values[indices], offset
                    lanes = [lanes[row] for row in keep]
                    tokens = [tokens[row] for row in keep]
            logits = feed([[token] for token in tokens], len(ids) + step, 1)

    if capture_tokens:
        for row, tokens in zip(stats, out):
            row["token_ids"] = tokens
    return [(live.tok.decode(out[i]).split(stop)[0], errors[i], stats[i]) for i in range(width)]


def generate(live, ids, code, table, first, max_tokens=300, stop="\n```", lenient=False, cap=None,
             temperature=0.0, stats=None, audit=None, capture_tokens=False):
    """Single-lane entry point for the same streaming GPU decoder."""
    (text, errors, measured), = generate_many(
        live, ids, [code], table, first, max_tokens, stop, lenient, cap, temperature, [audit], capture_tokens)
    if stats is not None:
        stats.update(measured)
    return text, errors
