"""Translate a restricted subset of Python steering into batched MLX operations."""

import ast
import operator
import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Expr:
    op: str
    args: tuple
    reads: frozenset = frozenset()
    boolean: bool = False


@dataclass(frozen=True)
class WriteOp:
    name: str
    amount: Expr
    line: int


ARITHMETIC = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}
COMPARE = {ast.Gt: "gt", ast.GtE: "ge", ast.Lt: "lt", ast.LtE: "le",
           ast.Eq: "eq", ast.NotEq: "ne"}


def call(node, name, arity=None):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == name and not node.keywords
            and (arity is None or len(node.args) == arity))


def name_of(node, table):
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str) or node.value not in table:
        raise ValueError("read and write require a named feature in the current table")
    return node.value


def expr(op, *args, boolean=False):
    return Expr(op, args, frozenset().union(*(arg.reads for arg in args)), boolean)


PER_TOKEN = {"read", "in_reply", "reply_position", "input_color", "everywhere", "each"}


def kind(value):
    """Name the type of a compiled value: what a function argument turned out to be."""
    if value.op in PER_TOKEN:
        return "condition" if value.boolean else "amounts"
    return "flag" if value.boolean else "number"


def compile_program(code, table, calls=None):
    """Accept pure expressions and length-preserving list comprehensions. Never execute source.

    Pass a list as `calls` to also collect (line, function name, compiled arguments) per call.
    """
    if len(code) > 4096:
        raise ValueError("steering program is too long")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise ValueError(str(e)) from e
    if sum(1 for _ in ast.walk(tree)) > 1024:
        raise ValueError("steering program has too many operations")
    interface = {"read", "write", "zip", "in_reply", "reply_position", "input_color", "everywhere"}
    functions = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        args = node.args
        params = [arg.arg for arg in args.args]
        if (not re.fullmatch(r"fn_[a-z0-9]+", node.name) or node.name in functions
                or node.decorator_list or node.returns or getattr(node, "type_params", [])
                or args.posonlyargs or args.vararg or args.kwonlyargs or args.kwarg or args.defaults
                or any(arg.annotation for arg in args.args) or len(params) != len(set(params))
                or set(params) & interface):
            raise ValueError("invalid steering function signature")
        functions[node.name] = (params, node.body)
    used = set()

    def scalar(node, slots):
        if isinstance(node, ast.Name) and node.id in slots:
            return slots[node.id]
        if isinstance(node, ast.Constant):
            if type(node.value) is bool:
                return Expr("constant", (node.value,), boolean=True)
            if type(node.value) in (int, float) and abs(node.value) <= 64:
                return Expr("constant", (float(node.value),))
        if isinstance(node, ast.UnaryOp):
            inner = scalar(node.operand, slots)
            if isinstance(node.op, ast.USub) and not inner.boolean:
                return expr("neg", inner)
            if isinstance(node.op, ast.Not) and inner.boolean:
                return expr("not", inner, boolean=True)
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            left, right = scalar(node.left, slots), scalar(node.right, slots)
            if not (left.boolean or right.boolean):
                return expr(ARITHMETIC[type(node.op)], left, right)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            left, right = scalar(node.left, slots), scalar(node.comparators[0], slots)
            if not (left.boolean or right.boolean):
                return expr(COMPARE[type(node.ops[0])], left, right, boolean=True)
        if isinstance(node, ast.BoolOp):
            terms = [scalar(value, slots) for value in node.values]
            if all(term.boolean for term in terms):
                op = "and" if isinstance(node.op, ast.And) else "or"
                result = terms[0]
                for term in terms[1:]:
                    result = expr(op, result, term, boolean=True)
                return result
        if isinstance(node, ast.IfExp):
            condition, yes, no = (scalar(part, slots) for part in (node.test, node.body, node.orelse))
            if condition.boolean and yes.boolean == no.boolean:
                return expr("where", condition, yes, no, boolean=yes.boolean)
        raise ValueError("unsupported Python expression in steering program")

    def vector(node, variables):
        if call(node, "read", 1):
            name = name_of(node.args[0], table)
            return Expr("read", (name,), frozenset({name}))
        if isinstance(node, ast.Name):
            if node.id == "in_reply":
                return Expr("in_reply", (), boolean=True)
            if node.id == "reply_position":
                return Expr("reply_position", ())
            if node.id == "input_color":
                return Expr("input_color", ())
            if node.id == "everywhere":
                return Expr("everywhere", (), boolean=True)
            if node.id in variables:
                return variables[node.id]
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            generator = node.generators[0]
            if not generator.ifs and not generator.is_async:
                if call(generator.iter, "zip") and isinstance(generator.target, ast.Tuple):
                    sources, targets = generator.iter.args, generator.target.elts
                else:
                    sources, targets = [generator.iter], [generator.target]
                if len(sources) == len(targets) and 0 < len(targets) <= 8 and all(
                        isinstance(target, ast.Name) for target in targets):
                    names = [target.id for target in targets]
                    if len(set(names)) == len(names):
                        inputs = [vector(source, variables) for source in sources]
                        body = scalar(node.elt, variables | dict(zip(names, inputs)))
                        return expr("each", body, *inputs, boolean=body.boolean)
        raise ValueError("use read, in_reply, everywhere, reply_position, or a length-preserving list comprehension")

    def value(node, variables):
        try:
            return vector(node, variables)
        except ValueError:
            return scalar(node, variables)

    writes = []

    active = []

    def compile_statements(statements, variables, *, top_level):
        for statement in statements:
            if top_level and isinstance(statement, ast.FunctionDef):
                continue
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(
                    statement.targets[0], ast.Name):
                name = statement.targets[0].id
                if name in interface or name in functions:
                    raise ValueError("cannot redefine the steering interface")
                variables[name] = vector(statement.value, variables)
                continue
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                invocation = statement.value
                if (isinstance(invocation.func, ast.Name)
                        and invocation.func.id in functions and not invocation.keywords):
                    name = invocation.func.id
                    params, body = functions[name]
                    if len(params) != len(invocation.args):
                        raise ValueError("wrong number of arguments to steering function")
                    arguments = [value(arg, variables) for arg in invocation.args]
                    if name in active:
                        raise ValueError("steering functions cannot call themselves")
                    if len(active) >= 4:
                        raise ValueError("steering functions nest too deeply")
                    if calls is not None and top_level:
                        calls.append((statement.lineno, name, arguments))
                    used.add(name)
                    active.append(name)
                    compile_statements(body, dict(zip(params, arguments, strict=True)), top_level=False)
                    active.pop()
                    continue
                if call(invocation, "write", 2):
                    name_node, amount_node = invocation.args
                    name = name_of(name_node, table)
                    try:
                        amount = vector(amount_node, variables)
                    except ValueError:
                        amount = scalar(amount_node, variables)
                        if amount.boolean:
                            raise ValueError("a scalar write amount must be numeric")
                    if any(table[read][0] > table[name][0] for read in amount.reads):
                        raise ValueError("a write cannot read a later layer")
                    writes.append(WriteOp(name, amount, statement.lineno))
                    if len(writes) > 256:
                        raise ValueError("steering program expands to too many writes")
                    continue
            raise ValueError("only feature assignments, write calls, and steering function calls are supported")

    compile_statements(tree.body, {}, top_level=True)
    if functions.keys() - used:
        raise ValueError("steering functions must be called")
    if code.strip() and not writes:
        raise ValueError("expected at least one write")
    return tuple(writes)


UNKNOWN = object()
STATIC_OPERATIONS = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "neg": operator.neg,
    "gt": operator.gt, "ge": operator.ge, "lt": operator.lt, "le": operator.le,
    "eq": operator.eq, "ne": operator.ne, "not": operator.not_,
}


def static_value(value, color, in_reply):
    """Work out an amount at one token from what is fixed before the forward pass.

    `color` is the input color at the token's output cell (-1 when there is none). Activation
    reads and reply positions depend on the pass, so anything built on them is UNKNOWN.
    """
    op, args = value.op, value.args
    if op == "constant":
        return args[0]
    if op == "everywhere":
        return True
    if op == "in_reply":
        return in_reply
    if op == "input_color":
        return float(color)
    if op in ("read", "reply_position"):
        return UNKNOWN
    if op == "each":
        return static_value(args[0], color, in_reply)
    known = [static_value(arg, color, in_reply) for arg in args]
    if op == "where":
        condition, yes, no = known
        if condition is UNKNOWN:
            same = yes is not UNKNOWN and no is not UNKNOWN and yes == no
            return yes if same else UNKNOWN
        return yes if condition else no
    decided = [item for item in known if item is not UNKNOWN]
    if op == "and" and not all(decided):
        return False
    if op == "or" and any(decided):
        return True
    if op == "mul" and any(item == 0 for item in decided):
        return 0.0
    if len(decided) != len(known):
        return UNKNOWN
    if op in ("and", "or"):
        return op == "and"
    return STATIC_OPERATIONS[op](*known)


def overlapping_writes(writes, table, colors=None, site_colors=None):
    """Find two writes that are certain to land on the same layer and token.

    An address is a layer plus a token. A cell-bound direction only reaches the token before
    its own output cell. The check uses input colors and constants only, so a pair it reports
    would also be rejected by ban_overlapping_writes during the forward pass. Pairs that depend
    on activation reads are left to that runtime check. With `site_colors` (output cell ->
    input color), a cell-bound write is only checked at its own cell's color. Returns the two
    source lines, or None.
    """
    colors = range(-1, 10) if colors is None else colors

    def site(name):
        entry = table[name]
        return entry[4] if len(entry) > 4 else None

    for index, first in enumerate(writes):
        for second in writes[index + 1:]:
            if table[first.name][0] != table[second.name][0]:
                continue
            sites = site(first.name), site(second.name)
            if None not in sites and sites[0] != sites[1]:
                continue
            bound = sites != (None, None)
            fixed = [s for s in sites if s is not None]
            checked = colors
            if fixed and site_colors is not None and tuple(fixed[0]) in site_colors:
                checked = [site_colors[tuple(fixed[0])]]
            for color in checked:
                if color < 0 and bound:
                    continue
                in_reply = True if bound or color >= 0 else UNKNOWN
                amounts = [static_value(write.amount, color, in_reply) for write in (first, second)]
                if all(amount is not UNKNOWN and amount != 0 for amount in amounts):
                    return first.line, second.line
    return None


class VectorBatch:
    """Compile one program per proof, then pack their writes into a matrix multiply."""

    def __init__(self, codes, table, cap, scales=None, *, measure_activations=False, ban_overlapping_writes=False):
        import mlx.core as mx

        self.programs = [compile_program(code or "", table) for code in codes]
        self.needs_input_color = any(code and "input_color" in code for code in codes)
        self.scales = [1.0] * len(codes) if scales is None else scales
        if len(self.scales) != len(codes):
            raise ValueError("expected one steering strength per program")
        self.cap = cap
        self.measure_activations = measure_activations
        self.ban_overlapping_writes = ban_overlapping_writes
        read_names = {name for program in self.programs for write in program for name in write.amount.reads}
        write_names = {write.name for program in self.programs for write in program}
        self.sites = {name: table[name][4] for name in write_names if len(table[name]) > 4}
        self.read_matrices = {}
        self.write_matrices = {}
        for layer in sorted({table[name][0] for name in read_names | write_names}):
            reads = [name for name in table if name in read_names and table[name][0] == layer]
            writes = [name for name in table if name in write_names and table[name][0] == layer]
            if reads:
                self.read_matrices[layer] = (
                    reads, mx.array(np.stack([table[name][1] for name in reads], axis=1)),
                    mx.array([float(table[name][2]) for name in reads]),
                    mx.array([float(table[name][3]) for name in reads]),
                )
            if writes:
                self.write_matrices[layer] = writes, mx.array(np.stack([table[name][3] * table[name][1] for name in writes]))

    def pass_(self, lanes, start, length, first, reply_from, *, output_cells=None, input_colors=None):
        return VectorPass(self, lanes, start, length, first, reply_from, output_cells, input_colors)


class VectorPass:
    def __init__(self, batch, lanes, start, length, first, reply_from, output_cells, input_colors):
        import mlx.core as mx

        self.batch = batch
        self.lanes = lanes
        positions = mx.arange(start, start + length)
        self.mask = positions >= first
        self.in_reply = positions >= reply_from
        self.reply_position = positions - (reply_from - 1)
        self.everywhere = mx.ones(length, dtype=mx.bool_)
        self.output_cells = output_cells
        self.input_colors = mx.array(input_colors) if input_colors is not None else None
        self.length = length
        self.reads = {}
        self.flags = []
        self.coverage = []
        self.eligible = max(0, start + length - max(start, first))
        self.operations = {
            "add": operator.add, "sub": operator.sub, "mul": operator.mul, "neg": operator.neg,
            "gt": operator.gt, "ge": operator.ge, "lt": operator.lt, "le": operator.le,
            "eq": operator.eq, "ne": operator.ne, "where": mx.where, "not": mx.logical_not,
            "and": mx.logical_and, "or": mx.logical_or,
        }

    def amount(self, value, row, cache):
        if value not in cache:
            if value.op == "constant":
                result = value.args[0]
            elif value.op == "read":
                result = self.reads[value.args[0]][row]
            elif value.op == "in_reply":
                result = self.in_reply
            elif value.op == "reply_position":
                result = self.reply_position
            elif value.op == "everywhere":
                result = self.everywhere
            elif value.op == "input_color":
                result = self.input_colors[row] if self.input_colors is not None else -1
            elif value.op == "each":
                result = self.amount(value.args[0], row, cache)
            else:
                result = self.operations[value.op](*(self.amount(arg, row, cache) for arg in value.args))
            cache[value] = result
        return cache[value]

    def __call__(self, layer, h):
        import mlx.core as mx

        if layer in self.batch.read_matrices:
            names, directions, means, spreads = self.batch.read_matrices[layer]
            projected = (h.astype(mx.float32) @ directions - means) / spreads
            self.reads.update((name, projected[..., col]) for col, name in enumerate(names))
        if layer not in self.batch.write_matrices:
            return h
        names, directions = self.batch.write_matrices[layer]
        rows = []
        targets = []
        for row, lane in enumerate(self.lanes):
            amounts, cached = {}, {}
            invalid = mx.array(False)
            occupied = mx.zeros(self.length, dtype=mx.bool_) if self.batch.ban_overlapping_writes else None
            overlap = mx.array(False)
            for op in self.batch.programs[lane]:
                if op.name not in names:
                    continue
                value = mx.array(self.amount(op.amount, row, cached), dtype=mx.float32)
                mask = self.mask
                site = self.batch.sites.get(op.name)
                if site is not None:
                    cells = self.output_cells[row] if self.output_cells else ()
                    mask = mask & mx.array([cell == site for cell in cells]) if cells else False
                raw = mx.where(mask, value * self.batch.scales[lane], 0)
                invalid = invalid | mx.any(~mx.isfinite(raw))
                active = raw != 0
                if occupied is not None:
                    overlap = overlap | mx.any(occupied & active)
                    occupied = occupied | active
                self.flags.append((row, op.line, mx.any(active)))
                amounts[op.name] = amounts.get(op.name, 0) + raw
            if amounts:
                targets.append(row)
            zero = mx.zeros(self.length)
            packed = mx.stack([amounts.get(name, zero) for name in names], axis=-1)
            if self.batch.cap is not None:
                packed = mx.clip(packed, -self.batch.cap, self.batch.cap)
            rows.append(mx.where(invalid | overlap, 0, packed))
            self.flags.append((row, -1, invalid))
            if occupied is not None:
                self.flags.append((row, -2, overlap))
        delta = mx.stack(rows) @ directions
        self.flags.extend((row, 0, mx.any(delta[row] != 0)) for row in range(len(rows)))
        updated = h + delta.astype(h.dtype)
        if self.batch.measure_activations and targets and self.eligible:
            changed = (updated != h) & self.mask[:, None]
            counts = mx.stack((mx.sum(mx.any(changed, axis=-1), axis=1),
                               mx.sum(changed, axis=(1, 2))), axis=1)
            self.coverage.append((layer, targets, h.shape[-1], counts))
        return updated

    def finish(self, logits, audits, active_rows=None):
        """Record executed write sites without tracing Python lines."""
        import mlx.core as mx

        statuses = [(False, None)] * len(self.lanes)
        if not self.flags:
            return statuses
        measured = mx.stack([flag for _, _, flag in self.flags])
        mx.eval(logits, measured, *(counts for _, _, _, counts in self.coverage))
        for (row, line, _), active in zip(self.flags, measured.tolist(), strict=True):
            if not active:
                continue
            applied, error = statuses[row]
            if line == -2:
                statuses[row] = applied, "Overlapping steering writes"
            elif line == -1:
                statuses[row] = applied, "steering write was not finite"
            elif line == 0:
                statuses[row] = True, error
            elif audits[row] is not None:
                audits[row].setdefault("writes", set()).add(line)
        for layer, targets, width, counts in self.coverage:
            values = counts.tolist()
            for row in targets:
                audit = audits[row]
                if audit is None or (active_rows is not None and not active_rows[row]):
                    continue
                changed_vectors, changed_values = values[row]
                totals = audit.setdefault("activation_counts", {}).setdefault(
                    layer, dict(eligible_vectors=0, changed_vectors=0, eligible_values=0, changed_values=0))
                totals["eligible_vectors"] += self.eligible
                totals["changed_vectors"] += changed_vectors
                totals["eligible_values"] += self.eligible * width
                totals["changed_values"] += changed_values
        return statuses
