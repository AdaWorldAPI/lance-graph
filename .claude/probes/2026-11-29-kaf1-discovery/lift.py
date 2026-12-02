"""KAF-1 lift: from Charon LLBC to `Xor(base, delta)` terms, with no hand-written term.

An abstract interpreter over the structured LLBC of a crate's local functions.
Each value is abstracted as an XOR-linear form

    Lin(base, others)   value = base XOR (an XOR of terms in `others`)

or TOP when the interpreter cannot keep that form (any non-XOR mixing of two
forms that carry data, an unmodelled construct). `base` and the members of
`others` are opaque terms. A call the interpreter does not summarise becomes a
term named by the callee and its argument terms, so two calls with the same
callee and the same arguments are the same term (the shared-base premise; it
holds for calls on `&self` with no interior mutability, which is assumed here
and reported as a premise).

Within a loop or a weak update (a write into an element or field), the new
value is joined with the old one: join keeps the form when both sides have the
same base, and unions `others` (a contributor may or may not be present). That
is a dependence summary, not an exact value.

Output: for every comparison `a == b` / `a != b` whose operands lift to
Lin(B, Da) and Lin(B, Db) with the same B and different contributors, a
candidate with the egglog program that asks for `Da = Db` from
`Xor(B, Da) = Xor(B, Db)`. The candidate is the input to `egglog/` (F5).

Usage: python3 -I lift.py X.llbc [function-suffix ...]
"""
import hashlib
import json
import re
import sys

TOP = ("TOP",)
# global kinds that are one fixed value for the whole run
CONST_GLOBALS = ("NamedConst", "AnonConst", "VTable")
# external paths whose result can depend on more than the arguments' values
IMPURE_PATHS = ("::cell::", "Cell", "atomic", "::sync::", "Mutex", "RwLock", "::io::", "::fs::",
                "::net::", "::time::", "::env::", "::thread::", "::process::", "rand", "random")
# calls that only return a `&mut` into their first argument and change nothing
# themselves: the result is a reference to that argument, so a write through
# it is a (weak) write to the argument
MUT_ACCESSORS = ("index_mut", "deref_mut", "as_mut", "as_mut_slice", "get_unchecked_mut")
LOOP_CAP = 32


def const_term(c):
    """A constant: zero is the XOR identity and contributes no term; any other
    constant is a term named by its value, so `addr + 1` and `addr + 2` differ."""
    v = c.get("Untagged", [c])[0] if isinstance(c, dict) else c
    if isinstance(v, dict) and "Integer" in v:
        sign, (width, digits) = next(iter(v["Integer"].items()))
        return lin(None) if digits == "0" else lin(f"#{width}:{digits}")
    return lin("#" + hashlib.sha1(json.dumps(v, sort_keys=True).encode()).hexdigest()[:8])


def lin(term=None, maybe=frozenset()):
    """An XOR of terms: every `must` term is present, each `maybe` term may be."""
    return ("LIN", frozenset([term]) if term else frozenset(), frozenset(maybe))


def is_lin(v):
    return isinstance(v, tuple) and v and v[0] == "LIN"


def show(v):
    if not is_lin(v):
        return "TOP"
    _, m, q = v
    parts = sorted(m) + [f"{t}?" for t in sorted(q)]
    return " ^ ".join(parts) if parts else "0"


def join(a, b):
    """Either a or b: a term in both musts stays must; any other term is maybe."""
    if a is None:
        return b
    if b is None or a == b:
        return a
    if not is_lin(a) or not is_lin(b):
        return TOP
    _, ma, qa = a
    _, mb, qb = b
    return ("LIN", ma & mb, qa | qb | (ma ^ mb))


def xor(a, b):
    if not is_lin(a) or not is_lin(b):
        return TOP
    _, ma, qa = a
    _, mb, qb = b
    maybe = qa | qb
    must = (ma ^ mb) - maybe
    # a term that is must on one side and maybe on the other may cancel
    maybe = maybe | ((ma | mb) & maybe)
    return ("LIN", must, maybe - must)


def as_term(v):
    """A value used as an argument or operand of an opaque term."""
    return "?" if not is_lin(v) else "(" + show(v) + ")"


def opaque(name, args):
    """One must term for a call the interpreter does not summarise; TOP when
    an argument is TOP, since two unknown arguments may be different values.

    Its identity is structural: the callee and the full argument terms, so
    `row_bytes(self, addr)` and `row_bytes(self, addr + 1)` are different
    terms. The printed name lists only the argument atoms that flow in, for
    reading; the `~hash` suffix carries the structure."""
    # An argument with a maybe term leaves the concrete value open: two such
    # arguments with the same printed form can still be different values.
    if any(not is_lin(a) or a[2] for a in args):
        return TOP
    structure = f"{name}[{','.join(as_term(a) for a in args)}]"
    roots = sorted(set(re.findall(r"@[\w.{}:]+", structure)))
    digest = hashlib.sha1(structure.encode()).hexdigest()[:8]
    return lin(f"{name}({','.join(roots)})~{digest}")


def name_of(v):
    out = []
    for e in v:
        if "Ident" in e:
            out.append(e["Ident"][0])
        elif "Impl" in e:
            out.append("{impl}")
        else:
            out.append(next(iter(e)))
    return "::".join(out)


class Lifter:
    def __init__(self, llbc):
        t = llbc["translated"]
        self.names = {it["key"]["Fun"]: name_of(it["value"]) for it in t["item_names"] if "Fun" in it["key"]}
        self.decls = {f["def_id"]: f for f in t["fun_decls"] if f}
        self.crate = t["crate_name"]
        self.summaries = {}
        self.stack = []
        self.rets = []
        self.breaks = []  # per enclosing loop: states at a `break` that exits it
        self.conts = []  # per enclosing loop: states at a `continue`
        self.candidates = []
        # the determinism premise: which globals are fixed values, which
        # locals were mutably borrowed, and a counter for terms that must
        # never equal another
        self.global_kinds = {g["def_id"]: g.get("global_kind") for g in t.get("global_decls", []) if g}
        self.global_names = {g["def_id"]: name_of(g) for g in t.get("global_decls", []) if g}
        self.fresh_n = 0
        self.impure_memo = {}
        # where each opaque call term was first made: per frame on the
        # stack, the span of the call statement in it (the code generator
        # rewrites the outermost call below the comparison)
        self.cur_span = None
        self.span_stack = []
        self.origins = {}

    # ---- places -------------------------------------------------------
    @staticmethod
    def root(place):
        k = place["kind"]
        while "Projection" in k:
            k = k["Projection"][0]["kind"]
        return k.get("Local"), ("Projection" in place["kind"])

    def deref(self, env, local):
        """Follow a reference local to the local it points at."""
        seen = 0
        while isinstance(env.get(local), tuple) and env[local][0] == "REF" and seen < 8:
            local = env[local][1]
            seen += 1
        return local

    def place_value(self, env, place):
        """Evaluate a place: Local, Global, or a projection chain over one."""
        k = place["kind"]
        if "Local" in k:
            v = env.get(k["Local"])
            return opaque(f"uninit{k['Local']}", []) if v is None else v
        if "Projection" not in k:
            if "Global" in k:
                gid = k["Global"].get("id")
                if self.global_kinds.get(gid) in CONST_GLOBALS:
                    # a constant is one value for the whole run
                    return lin(f"@const.{self.global_names.get(gid, gid)}")
            # a static may change, or be shared mutable state: every read is
            # its own value
            return self.fresh("static")
        inner, elem = k["Projection"]
        v = self.place_value(env, inner)
        if elem == "Deref":
            seen = 0
            while isinstance(v, tuple) and v and v[0] == "REF" and seen < 8:
                t = env.get(v[1])
                v = opaque(f"uninit{v[1]}", []) if t is None else t
                seen += 1
            return v
        if isinstance(elem, dict) and "Field" in elem:
            idx = elem["Field"][1]
            if isinstance(v, tuple) and v and v[0] == "AGG":
                return v[1][idx] if isinstance(idx, int) and idx < len(v[1]) else TOP
            return v  # a field of a value depends on the value
        return v  # Index: an element keeps the form (XOR is elementwise)

    def indices(self, env, place):
        """The index operands along a place's projection chain."""
        out = []
        k = place["kind"]
        while "Projection" in k:
            inner, elem = k["Projection"]
            if isinstance(elem, dict) and "Index" in elem:
                out.append(self.operand(env, elem["Index"]["offset"]))
            k = inner["kind"]
        return out

    def read(self, env, place):
        v = self.place_value(env, place)
        seen = 0
        while isinstance(v, tuple) and v and v[0] == "REF" and seen < 8:
            t = env.get(v[1])
            v = TOP if t is None else t
            seen += 1
        return v if is_lin(v) else TOP

    def write(self, env, place, val):
        local, projected = self.root(place)
        if local is None:
            return
        target = self.deref(env, local) if projected else local
        if projected:
            env[target] = join(env.get(target), val)
        else:
            env[target] = val

    # ---- operands and rvalues -----------------------------------------
    def operand(self, env, op):
        if "Copy" in op:
            return self.read(env, op["Copy"])
        if "Move" in op:
            return self.read(env, op["Move"])
        if "Const" in op:
            return const_term(op["Const"])
        return TOP

    def operand_raw(self, env, op):
        """Like operand, but keeps reference and aggregate values (for call args)."""
        for k in ("Copy", "Move"):
            if k in op:
                v = self.place_value(env, op[k])
                if isinstance(v, tuple) and v and v[0] in ("REF", "AGG"):
                    return v
                return self.read(env, op[k])
        return self.operand(env, op)

    def rvalue(self, env, rv):
        if "Use" in rv:
            return self.operand_raw(env, rv["Use"][0])
        if "Ref" in rv:
            local, projected = self.root(rv["Ref"]["place"])
            if local is None:
                return TOP
            if projected:
                v = self.read(env, rv["Ref"]["place"])
                idx = self.indices(env, rv["Ref"]["place"])
                if idx and is_lin(v) and len(v[1]) == 1 and not v[2]:
                    # the address of one element of an opaque value: which
                    # element is part of its identity
                    return opaque("at", [v] + idx)
                return v
            if rv["Ref"].get("kind") in ("Mut", "TwoPhaseMut"):
                # a mutable borrow: a call handed it may write through it
                return ("REF", local, "mut")
            return ("REF", local)
        if "BinaryOp" in rv:
            op, a, b = rv["BinaryOp"]
            opn = op if isinstance(op, str) else next(iter(op))
            va, vb = self.operand(env, a), self.operand(env, b)
            if opn == "BitXor":
                return xor(va, vb)
            if opn in ("Eq", "Ne"):
                self.compare(opn, va, vb)
            return opaque(opn, [va, vb])
        if "Aggregate" in rv:
            kind, ops = rv["Aggregate"][0], rv["Aggregate"][1]
            vals = [self.operand_raw(env, o) for o in ops]
            if isinstance(kind, dict) and "Adt" in kind and len(vals) == 1 and is_lin(vals[0]):
                # a one-field enum variant (`Ok(x)`, `Some(x)`) carries x's data
                return vals[0]
            return ("AGG", vals)
        if "Discriminant" in rv:
            return opaque("discr", [self.read(env, rv["Discriminant"])])
        if "UnaryOp" in rv:
            op, a = rv["UnaryOp"]
            opn = op if isinstance(op, str) else next(iter(op))
            v = self.operand(env, a)
            # a cast keeps the value's data dependence; Not/Neg do not keep XOR form
            return v if opn == "Cast" else opaque(opn, [v])
        return TOP

    # ---- comparisons ---------------------------------------------------
    def compare(self, opn, va, vb):
        """`x == y` where x = B ^ Ra and y = B ^ Rb share a must term B."""
        if not is_lin(va) or not is_lin(vb):
            return
        _, ma, qa = va
        _, mb, qb = vb
        common = ma & mb
        if not common:
            return
        ra = ("LIN", ma - common, qa)
        rb = ("LIN", mb - common, qb)
        if ra == rb or show(ra) == "0" or show(rb) == "0":
            return
        self.candidates.append((self.stack[-1], opn, " ^ ".join(sorted(common)), show(ra), show(rb)))

    # ---- statements ----------------------------------------------------
    def block(self, env, blk):
        """Run a block. None: it falls through. "RET": every path returned.
        "JUMP": no path falls through, and some left by `break`/`continue`
        (those states are recorded on the loop they target)."""
        for st in blk["statements"]:
            self.cur_span = st.get("span")
            status = self.stmt(env, st["kind"])
            if status:
                return status
        return None

    def jump(self, stack, k, env):
        depth = k if isinstance(k, int) else 0
        if len(stack) > depth:
            stack[-1 - depth].append(dict(env))
        return "JUMP"

    def stmt(self, env, k):
        if not isinstance(k, dict):
            if k == "Return":
                # a completed return: recorded for the summary, kept out of the
                # state that continues after this point
                self.rets[-1].append(env.get(0))
                return "RET"
            if k == "Continue":
                return self.jump(self.conts, 0, env)
            if k == "Break":
                return self.jump(self.breaks, 0, env)
            return None
        if "Break" in k:
            return self.jump(self.breaks, k["Break"], env)
        if "Continue" in k:
            return self.jump(self.conts, k["Continue"], env)
        if "Assign" in k:
            place, rv = k["Assign"]
            self.write(env, place, self.rvalue(env, rv))
        elif "Call" in k:
            self.call(env, k["Call"]["call"])
        elif "Switch" in k:
            return self.switch(env, k["Switch"])
        elif "Loop" in k:
            return self.loop(env, k["Loop"])
        return None

    def run_body(self, head, body, keep):
        """One pass over a loop body from the loop-head state `head`. Returns
        the states that go back to the head (the fall-through and each
        `continue`) and the states that leave by `break`. Unless `keep`, the
        returns and outer breaks recorded during the pass are dropped again:
        only the pass from the final head state may report them."""
        marks = [len(x) for x in self.rets + self.breaks + self.conts + [self.candidates]]
        self.breaks.append([])
        self.conts.append([])
        b = dict(head)
        status = self.block(b, body)
        brk, cont = self.breaks.pop(), self.conts.pop()
        if not keep:
            for x, m in zip(self.rets + self.breaks + self.conts + [self.candidates], marks):
                del x[m:]
        return cont + ([b] if status is None else []), brk

    def loop(self, env, body):
        Lifter.loop_runs = getattr(Lifter, "loop_runs", 0) + 1
        run_id = Lifter.loop_runs
        """A loop: the state after it is the join of the states at its
        `break`s, taken from a pass over the fixpoint of the loop-head state.

        The head state joins every state that goes back to it until nothing
        changes, so a must term holds for every number of iterations. A local
        that changes on a pass is a loop variable (a counter, a
        running value): its maybe terms grow without bound, so they are
        replaced by one must atom, an unconstrained value meaning "the rest of
        this variable in this iteration", and held there. An atom is made
        inside the loop, so the entry state cannot hold it, and a join keeps
        only must terms every incoming state shares: no head-state must set
        contains one, and a value from one iteration cannot reach the next
        under the same name. Its must terms stay: a join only removes them, so the ones
        left hold on every pass. The widened term is structural over the
        state the loop started from, so the same loop entered with other
        arguments gets a different term. A loop with no `break` does not
        continue, so it reports RET."""
        head = dict(env)
        entry = [head[key] for key in sorted(head) if is_lin(head[key])]
        # The atom is structural over the entry state when that state names
        # exact values. An entry with maybe terms or TOP does not: two runs
        # with the same summary may hold different values, so each loop run
        # gets its own atom instead.
        exact = all(is_lin(v) and not v[2] for v in head.values() if v is not None and not (isinstance(v, tuple) and v and v[0] in ("REF", "AGG")))
        # the loop site: its function and its body, so two different loops
        # entered with the same state still get different atoms
        site = f"{self.stack[-1] if self.stack else '?'}#" + hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()[:8]
        widened, converged = {}, False
        for _ in range(LOOP_CAP):
            before = dict(head)
            back, _ = self.run_body(head, body, keep=False)
            for b in back:
                for key in set(head) | set(b):
                    head[key] = join(head.get(key), b.get(key))
            changed = {key for key in set(head) | set(before) if head.get(key) != before.get(key)}
            for key in changed:
                if key not in widened and is_lin(head.get(key)):
                    if exact:
                        (added,) = opaque(f"iter{key}@{site}", entry)[1]
                    else:
                        added = f"iter{key}(@loop{run_id})"
                    widened[key] = added
            for key, atom in widened.items():
                if is_lin(head.get(key)):
                    # the must set can still shrink; everything else in the value
                    # is the one unknown atom for this loop variable
                    head[key] = ("LIN", head[key][1] | {atom}, frozenset())
            if head == before:
                converged = True
                break
        written = set()
        if not converged:
            # Marking only the locals that change on one more pass is not
            # enough: a value still travelling along a chain of copies reaches
            # the head of the chain later. Every local the body can write (an
            # assignment or a call destination, directly or through a
            # reference) becomes TOP.
            written = self.writes(head, body)
            for key in written:
                head[key] = TOP
        _, brk = self.run_body(head, body, keep=True)
        if not brk:
            return "RET"
        out = {}
        for b in brk:
            for key in written:
                b[key] = TOP
            for key in set(out) | set(b):
                out[key] = join(out.get(key), b.get(key))
        env.clear()
        env.update(out)
        return None

    def writes(self, env, blk):
        """Every local `blk` can write: assignment and call destinations, the
        locals they reach through a reference, and every local some reference
        in the state points at (a call can write through it). If the body
        takes a reference or writes through a dereference, the target can be a
        reference made inside the loop, which the joined state no longer
        records, so every local in the state counts as written."""
        out = set()
        unknown = [False]

        def place(p):
            local, _ = self.root(p)
            if local is not None:
                out.add(local)
                out.add(self.deref(env, local))
            if "Deref" in json.dumps(p):
                unknown[0] = True

        def walk(x):
            if isinstance(x, dict):
                if "Assign" in x and isinstance(x["Assign"], list):
                    place(x["Assign"][0])
                if "dest" in x and isinstance(x["dest"], dict) and "kind" in x["dest"]:
                    place(x["dest"])
                if "Ref" in x or "RawPtr" in x:
                    unknown[0] = True
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        walk(blk)
        if unknown[0]:
            return set(env)
        out |= {v[1] for v in env.values() if isinstance(v, tuple) and v and v[0] == "REF"}
        return out

    def switch(self, env, sw):
        # Charon: Switch { data: { scrutinee, branches: [[value, idx]], fallback },
        #                  branches: [block, ...] }; other forms keep blocks as
        # values with "statements".
        blocks = []

        def collect(x):
            if isinstance(x, dict):
                if "statements" in x:
                    blocks.append(x)
                else:
                    for v in x.values():
                        collect(v)
            elif isinstance(x, list):
                for v in x:
                    collect(v)

        collect({k: v for k, v in sw.items() if k != "data"})
        outs, statuses = [], []
        for b in blocks:
            e = dict(env)
            status = self.block(e, b)
            statuses.append(status)
            if status is None:  # a branch that returns or jumps does not continue
                outs.append(e)
        if not outs:
            if not blocks:
                return None
            return "RET" if all(x == "RET" for x in statuses) else "JUMP"
        for key in set().union(*[set(e) for e in outs]):
            v = None
            for e in outs:
                v = join(v, e.get(key))
            env[key] = v

    def fresh(self, tag):
        """The value of something that is not a function of its arguments:
        equal to no other term. Made inside a loop it changes on every pass,
        and widening turns the local holding it into the loop variable's atom,
        so the loop still settles."""
        self.fresh_n += 1
        return lin(f"{tag}#{self.fresh_n}(@impure)")

    def impure_reason(self, fid, name, seen=None):
        """Why a call might not be a function of its arguments' values, or
        None. A local function inherits the reason of anything it reads or
        calls; an external one is judged by its path."""
        if fid in self.impure_memo:
            return self.impure_memo[fid]
        seen = seen or set()
        if fid in seen:
            return None
        seen.add(fid)
        reason = None
        if fid in self.decls and name.startswith(self.crate + "::"):
            def walk(x):
                nonlocal reason
                if reason or not isinstance(x, (dict, list)):
                    return
                if isinstance(x, dict):
                    if "Global" in x and isinstance(x["Global"], dict) and "id" in x["Global"]:
                        if self.global_kinds.get(x["Global"]["id"]) not in CONST_GLOBALS:
                            reason = "reads a static"
                            return
                    fn = x.get("Regular", {}).get("kind", {}).get("Fun") if isinstance(x.get("Regular"), dict) else None
                    if fn is not None and fn != fid:
                        r = self.impure_reason(fn, self.names.get(fn, "?"), seen)
                        if r:
                            reason = f"calls {self.names.get(fn, '?')}: {r}"
                            return
                    for v in x.values():
                        walk(v)
                else:
                    for v in x:
                        walk(v)
            walk(self.decls[fid].get("body"))
        elif any(m in name for m in IMPURE_PATHS):
            reason = "outside state (" + next(m for m in IMPURE_PATHS if m in name) + ")"
        self.impure_memo[fid] = reason
        return reason

    def call(self, env, c):
        f = c["func"]
        args = [self.operand_raw(env, a) for a in c["args"]]
        dest = c["dest"]
        fid = f.get("Regular", {}).get("kind", {}).get("Fun") if "Regular" in f else None
        name = self.names.get(fid, "?")
        short = name.split("::")[-1]
        if self.call_value(env, c, args, dest, fid, name, short) == "accessor":
            return
        # a call may write through every mutable borrow it is handed
        for a in args:
            if isinstance(a, tuple) and len(a) > 2 and a[0] == "REF" and a[2] == "mut":
                tgt = self.deref(env, a[1])
                if tgt in env and not (isinstance(env[tgt], tuple) and env[tgt][0] in ("REF", "AGG")):
                    env[tgt] = self.fresh(f"after.{short}")

    def call_value(self, env, c, args, dest, fid, name, short):
        if short in MUT_ACCESSORS and args and isinstance(args[0], tuple) and args[0][0] == "REF":
            env[self.root(dest)[0]] = ("REF", self.deref(env, args[0][1]), "mut")
            return "accessor"
        reason = self.impure_reason(fid, name) if fid is not None else "indirect call"
        if reason:
            self.write(env, dest, self.fresh(short))
            return
        flat = [a if not (isinstance(a, tuple) and a[0] in ("REF", "AGG")) else self.flat(env, a) for a in args]
        if short in ("unwrap", "expect") and flat and is_lin(flat[0]):
            # unwrapping a transparent wrapper (see Aggregate) is the payload
            self.write(env, dest, flat[0])
            return
        if short in ("eq", "ne") and len(args) == 2:
            # `a == b` on non-scalars is a call to PartialEq::eq / ne
            self.compare(short.capitalize(), flat[0], flat[1])
        if name.endswith("::map_or") and len(args) == 3:
            # Option::map_or(opt, default, f): join(default, f(payload))
            closure = args[2]
            res = self.closure_call(env, closure, flat[0])
            self.write(env, dest, join(flat[1], res))
            return
        if fid in self.decls and name.startswith(self.crate + "::") and len(self.stack) < 12:
            r = self.summarise(fid, args, env)
            # a local function the interpreter cannot keep in XOR form is still a
            # deterministic function of its arguments: one opaque term
            self.write(env, dest, r if is_lin(r) else self.note_origin(opaque(short, flat)))
            return
        v = self.note_origin(opaque(short, flat))
        local, _ = self.root(dest)
        if is_lin(v) and "@" not in next(iter(v[1])) and local is not None:
            # no argument atom flows in (an iterator item, a fresh value): the
            # printed name gains the local that defines it, and keeps the
            # structural hash, so neither two locals nor two argument lists
            # share a term. A call with an unknown argument stays TOP.
            digest = next(iter(v[1])).rsplit("~", 1)[-1]
            v = lin(f"{short}(@{self.stack[-1].split('::')[-1]}.L{local})~{digest}")
        self.write(env, dest, v)

    def note_origin(self, v):
        """Record where a single-term call value is first made: each frame on
        the stack with the span of its call statement."""
        if is_lin(v) and len(v[1]) == 1 and not v[2]:
            # span_stack[0] is the entry's, which no caller made
            frames = list(zip(self.stack, self.span_stack[1:] + [self.cur_span]))
            self.origins.setdefault(next(iter(v[1])), frames)
        return v

    def flat(self, env, v):
        if v[0] == "REF":
            return env.get(self.deref(env, v[1]), TOP) if not isinstance(env.get(self.deref(env, v[1])), tuple) or env.get(self.deref(env, v[1]))[0] not in ("REF", "AGG") else TOP
        return TOP

    def closure_call(self, env, closure, payload):
        """The closure is an aggregate of captures; find its body by name."""
        caller = self.stack[-1]
        for fid, n in self.names.items():
            if n.startswith(caller + "::{impl}::call_once") and fid in self.decls:
                return self.summarise(fid, [closure, payload], env)
        return TOP

    def summarise(self, fid, args, caller_env):
        name = self.names[fid]
        body = self.decls[fid].get("body")
        if not isinstance(body, dict) or "Structured" not in body:
            # no body to read: the caller names it by its arguments
            return TOP
        s = body["Structured"]
        env = {}
        # arguments are locals 1..=n; copy reference targets into this frame
        for i, a in enumerate(args, start=1):
            if isinstance(a, tuple) and a[0] == "REF":
                tgt = caller_env.get(self.deref(caller_env, a[1]))
                env[1000 + i] = tgt if tgt is not None else lin(f"@arg{i}")
                env[i] = ("REF", 1000 + i)
            elif isinstance(a, tuple) and a[0] == "AGG":
                fields = []
                for j, fv in enumerate(a[1]):
                    if isinstance(fv, tuple) and fv[0] == "REF":
                        tgt = caller_env.get(self.deref(caller_env, fv[1]))
                        env[2000 + 16 * i + j] = tgt if tgt is not None else TOP
                        fields.append(("REF", 2000 + 16 * i + j))
                    else:
                        fields.append(fv)
                env[i] = ("AGG", fields)
            else:
                env[i] = a
        self.stack.append(name)
        self.span_stack.append(self.cur_span)
        self.rets.append([])
        try:
            fell_through = self.block(env, s["body"]) != "RET"
        finally:
            self.stack.pop()
            self.cur_span = self.span_stack.pop()
            rets = self.rets.pop()
        if fell_through:
            rets.append(env.get(0))
        # the summary is the join over every completed return
        r = None
        for v in rets:
            if v is None or (isinstance(v, tuple) and v[0] in ("REF", "AGG")):
                return TOP
            r = join(r, v)
        return r if r is not None else TOP

    def run(self, suffixes):
        for fid, n in sorted(self.names.items(), key=lambda x: x[1]):
            if fid in self.decls and n.startswith(self.crate + "::") and any(n.endswith(s) for s in suffixes):
                # entry: every argument is its own opaque term
                nargs = self.decls[fid]["body"]["Structured"]["locals"]["arg_count"]
                args = [lin(f"@{n.split('::')[-1]}.arg{i}") for i in range(1, nargs + 1)]
                self.summarise(fid, args, {})


def egglog_program(base, da, db):
    a = lambda s: f'(Atom "{s}")'
    return (
        f"(let l (Xor {a(base)} {a(da)}))\n(let r (Xor {a(base)} {a(db)}))\n(union l r)\n"
        f"(prove (= {a(da)} {a(db)}))"
    )


def self_test():
    """Candidates from hand-built values, no LLBC: the shared-base rule."""
    L = Lifter({"translated": {"item_names": [], "fun_decls": [], "crate_name": "t"}})
    L.stack.append("t::diff")
    me, addr, a, b = lin("@self"), lin("@addr"), lin("@a"), lin("@b")
    base = opaque("row_bytes", [me, addr])
    base_plus_one = opaque("row_bytes", [me, opaque("Add", [addr, lin(None)])])
    da, db = opaque("delta", [me, a, addr]), opaque("delta", [me, b, addr])
    # 1. same base, different deltas: one candidate
    L.compare("Ne", xor(base, da), xor(base, db))
    assert len(L.candidates) == 1, L.candidates
    # 2. addr vs addr + 1 (Codex review, #2239): no shared base, no candidate
    L.candidates.clear()
    L.compare("Ne", xor(base, da), xor(base_plus_one, db))
    assert not L.candidates, L.candidates
    # 3. same base, same delta: nothing to cancel, no candidate
    L.compare("Ne", xor(base, da), xor(base, da))
    assert not L.candidates, L.candidates
    # 4. a loop shifting values along a chain (CodeRabbit, #2239): after the
    # loop x0 may hold C, so B must not stay a must term of x0
    loc = lambda i: {"kind": {"Local": i}}
    copy = lambda d, src: {"kind": {"Assign": [loc(d), {"Use": [{"Copy": loc(src)}, "Yes"]}]}}
    # a `while` loop's exit: `if !cond { break }` at the top of the body
    exit_ = {"kind": {"Switch": {"data": {}, "branches": [{"statements": [{"kind": {"Break": 0}}]}, {"statements": []}]}}}
    env = {0: lin("@B"), 1: lin("@B"), 2: lin("@B"), 3: lin("@B"), 4: lin("@C")}
    L.rets.append([])
    L.stmt(env, {"Loop": {"statements": [exit_, copy(0, 1), copy(1, 2), copy(2, 3), copy(3, 4)]}})
    assert "@B" not in env[0][1], show(env[0])
    # 5. a return inside a branch (CodeRabbit, #2239): the summary joins the
    # returned value with the fall-through one, not the fall-through alone
    env = {0: lin(None), 5: lin("@A"), 6: lin("@Bv")}
    ret_a = {"statements": [{"kind": {"Assign": [loc(0), {"Use": [{"Copy": loc(5)}, "Yes"]}]}}, {"kind": "Return"}]}
    L.rets[-1].clear()
    L.stmt(env, {"Switch": {"data": {}, "branches": [ret_a, {"statements": []}]}})
    L.stmt(env, copy(0, 6)["kind"])
    L.rets[-1].append(env[0])
    out = None
    for v in L.rets.pop():
        out = join(out, v)
    assert "@A" in out[2] and "@Bv" in out[2] and not out[1], show(out)
    # ... and a write made only on the returning path does not reach the code
    # after the switch
    env = {0: lin(None), 5: lin("@A"), 7: lin("@Y")}
    ret_w = {"statements": [{"kind": copy(7, 5)["kind"]}, {"kind": "Return"}]}
    L.rets.append([])
    L.stmt(env, {"Switch": {"data": {}, "branches": [ret_w, {"statements": []}]}})
    L.rets.pop()
    assert env[7] == lin("@Y"), show(env[7])
    # 6. a counter and an accumulator (`acc ^= f(i); i += 1`): the counter grows
    # on every pass, so the loop converges only by widening; the accumulator
    # keeps its must term, and the same loop entered with another row gets
    # another widened term
    binop = lambda d, opn, a, b: {"kind": {"Assign": [loc(d), {"BinaryOp": [opn, a, b]}]}}
    cp, one = (lambda i: {"Copy": loc(i)}), {"Const": {}}
    body = {"statements": [exit_, binop(9, "Mul", cp(1), one), binop(2, "BitXor", cp(2), cp(9)), binop(1, "Add", cp(1), one)]}
    widened = []
    for row in ("@row", "@other"):
        env = {1: lin("@i"), 2: lin(row)}
        L.rets.append([])
        L.stmt(env, {"Loop": body})
        L.rets.pop()
        assert is_lin(env[2]) and row in env[2][1], show(env[2])
        widened.append(env[2][1] - {row})
    assert widened[0] != widened[1], widened
    # 7. a copy chain longer than LOOP_CAP (CodeRabbit, #2239): the value at
    # the tail has not reached the head when the cap is hit, so the head must
    # not keep B as a must term
    n = LOOP_CAP + 3
    env = {i: lin("@B") for i in range(n)}
    env[n] = lin("@C")
    L.rets.append([])
    L.stmt(env, {"Loop": {"statements": [exit_] + [copy(i, i + 1) for i in range(n)]}})
    L.rets.pop()
    assert not is_lin(env[0]) or "@B" not in env[0][1], show(env[0])
    # 8. constants are part of an opaque term's identity (CodeRabbit, #2239),
    # read through Lifter.operand from LLBC-shaped constants
    c = lambda v: {"Const": {"Untagged": [{"Integer": {"Unsigned": ["Usize", v]}}, {}]}}
    one, two, zero = L.operand({}, c("1")), L.operand({}, c("2")), L.operand({}, c("0"))
    assert opaque("Add", [addr, one]) != opaque("Add", [addr, two])
    assert zero == lin(None), show(zero)
    # 9. a loop whose body always returns, inside a switch branch (CodeRabbit,
    # #2239): the branch does not continue, so its write does not reach the
    # code after the switch
    env = {0: lin(None), 5: lin("@A"), 7: lin("@Y")}
    loop_ret = {"statements": [{"kind": copy(7, 5)["kind"]}, {"kind": {"Loop": {"statements": [{"kind": "Return"}]}}}]}
    L.rets.append([])
    L.stmt(env, {"Switch": {"data": {}, "branches": [loop_ret, {"statements": []}]}})
    L.rets.pop()
    assert env[7] == lin("@Y"), show(env[7])
    # 10. the same chain written through references made inside the loop
    # (CodeRabbit, #2239): r_i = &x_i; *r_i = x_(i+1). The joined state loses
    # where r_i points, so the head must still not keep B
    n = LOOP_CAP + 3
    R = 1000
    env = {i: lin("@B") for i in range(n)}
    env[n] = lin("@C")
    for i in range(n):
        env[R + i] = ("REF", 2000 + i)  # entry: r_i points elsewhere
    body = [exit_]
    for i in range(n):
        body.append({"kind": {"Assign": [loc(R + i), {"Ref": {"place": loc(i), "kind": "Mut"}}]}})
        deref = {"kind": {"Projection": [loc(R + i), "Deref"]}}
        body.append({"kind": {"Assign": [deref, {"Use": [{"Copy": loc(i + 1)}, "Yes"]}]}})
    L.rets.append([])
    L.stmt(env, {"Loop": {"statements": body}})
    L.rets.pop()
    assert not is_lin(env[0]) or "@B" not in env[0][1], show(env[0])
    # 11. an unknown argument (CodeRabbit, #2239): two calls on two unknown
    # addresses are not the same term, so they cannot be a shared base
    L.candidates.clear()
    L.compare("Ne", xor(opaque("row_bytes", [me, TOP]), da), xor(opaque("row_bytes", [me, TOP]), db))
    assert not L.candidates, L.candidates
    # 12. `break` leaves the loop (CodeRabbit, #2239): a branch whose loop
    # body is `if c { break }; return` continues after the loop, so its write
    # reaches the code after the enclosing switch
    env = {0: lin(None), 5: lin("@A"), 7: lin("@Y")}
    brk_then_ret = {"statements": [copy(7, 5), {"kind": {"Loop": {"statements": [exit_, {"kind": "Return"}]}}}]}
    L.rets.append([])
    L.stmt(env, {"Switch": {"data": {}, "branches": [brk_then_ret, {"statements": []}]}})
    L.rets.pop()
    assert is_lin(env[7]) and "@A" in env[7][2], show(env[7])
    # 13. the state after a loop is the state at its `break`:
    # `loop { x = F; if c { break }; x = G }` leaves x = F
    env = {1: lin("@Y"), 5: lin("@F"), 6: lin("@G")}
    L.rets.append([])
    L.stmt(env, {"Loop": {"statements": [copy(1, 5), exit_, copy(1, 6)]}})
    L.rets.pop()
    assert env[1] == lin("@F"), show(env[1])
    # 14. an argument with maybe terms (CodeRabbit, #2239): x and y both join
    # to `A? ^ B?` and may still differ, so F(x) and F(y) are not one base
    L.candidates.clear()
    amb = join(lin("@A"), lin("@B"))
    L.compare("Ne", xor(opaque("F", [amb]), da), xor(opaque("F", [amb]), db))
    assert not L.candidates, L.candidates
    # 15. a candidate seen only in a provisional loop pass (CodeRabbit, #2239):
    # loop { if stop { break }; compare(x, y); x = z } with x = B^A, y = B^D,
    # z = C^A. B leaves x's must set on a later pass, so no candidate survives
    L.candidates.clear()
    env = {1: xor(lin("@B"), lin("@A")), 2: xor(lin("@B"), lin("@D")), 3: xor(lin("@C"), lin("@A"))}
    cmp = {"kind": {"Assign": [loc(9), {"BinaryOp": ["Ne", cp(1), cp(2)]}]}}
    L.rets.append([])
    L.stmt(env, {"Loop": {"statements": [exit_, cmp, copy(1, 3)]}})
    L.rets.pop()
    assert not L.candidates, L.candidates
    # 16. swapped branch values (CodeRabbit, #2239): one branch sets
    # (x, y) = (A, B), the other (B, A). Both join to the same summary yet
    # differ at runtime, so row_bytes(x) and row_bytes(y) are not one base
    L.candidates.clear()
    env = {5: lin("@A"), 6: lin("@B")}
    swap_ab = {"statements": [copy(1, 5), copy(2, 6)]}
    swap_ba = {"statements": [copy(1, 6), copy(2, 5)]}
    L.stmt(env, {"Switch": {"data": {}, "branches": [swap_ab, swap_ba]}})
    assert env[1] == env[2], (show(env[1]), show(env[2]))
    L.compare("Ne", xor(opaque("row_bytes", [me, env[1]]), da), xor(opaque("row_bytes", [me, env[2]]), db))
    assert not L.candidates, L.candidates
    # 17. a loop entered after a branch join (CodeRabbit, #2239): the entry
    # state has maybe terms, so the widened atom cannot be named by it. It
    # must not crash, and two such runs must not share an atom
    env = {5: lin("@A"), 6: lin("@B")}
    L.stmt(env, {"Switch": {"data": {}, "branches": [{"statements": [copy(1, 5)]}, {"statements": [copy(1, 6)]}]}})
    env[2] = lin("@i")
    atoms = []
    for _ in range(2):
        e = dict(env)
        L.rets.append([])
        L.stmt(e, {"Loop": {"statements": [exit_, binop(2, "Add", cp(2), c("1"))]}})
        L.rets.pop()
        assert is_lin(e[2]), show(e[2])
        atoms.append(e[2][1])
    assert atoms[0] != atoms[1], atoms
    # 18. two different loops entered with the same exact state (CodeRabbit,
    # #2239): `i += 1` and `i += 2` from i = 0 end at different values, so
    # their atoms must differ
    results = []
    for step in ("1", "2"):
        e = {2: lin("@i")}
        L.rets.append([])
        L.stmt(e, {"Loop": {"statements": [exit_, binop(2, "Add", cp(2), c(step))]}})
        L.rets.pop()
        results.append(e[2])
    assert results[0] != results[1], (show(results[0]), show(results[1]))
    # --- the determinism premise -------------------------------------------
    # a call statement to function id `fid`, writing local `d`
    def call_stmt(fid, d, *ops):
        return {"Call": {"call": {"func": {"Regular": {"kind": {"Fun": fid}}}, "args": list(ops), "dest": loc(d)}}}
    def ref(d, src, mut=False):
        return {"kind": {"Assign": [loc(d), {"Ref": {"place": loc(src), "kind": "Mut" if mut else "Shared"}}]}}
    # 19. an external call that reads outside state is not a function of its
    # arguments: two calls with the same argument do not share a base
    L.names[900] = "std::time::Instant::now_at"
    env = {1: lin("@x")}
    L.stmt(env, call_stmt(900, 2, cp(1)))
    L.stmt(env, call_stmt(900, 3, cp(1)))
    L.candidates.clear()
    L.compare("Ne", xor(env[2], da), xor(env[3], db))
    assert not L.candidates and env[2] != env[3], (show(env[2]), show(env[3]))
    # ... while a pure external call with the same argument is one term
    L.names[901] = "core::num::div_ceil"
    L.stmt(env, call_stmt(901, 4, cp(1)))
    L.stmt(env, call_stmt(901, 5, cp(1)))
    assert env[4] == env[5], (show(env[4]), show(env[5]))
    # 20. a call handed a mutable borrow may change what it points at
    L.names[902] = "alloc::vec::Vec::push"
    env = {1: xor(lin("@B"), lin("@A")), 9: lin("@v")}
    L.stmt(env, ref(7, 1, mut=True)["kind"])
    L.stmt(env, call_stmt(902, 8, {"Move": loc(7)}, cp(9)))
    assert "@B" not in env[1][1], show(env[1])
    # ... and one handed a shared borrow does not
    env = {1: xor(lin("@B"), lin("@A")), 9: lin("@v")}
    L.stmt(env, ref(7, 1)["kind"])
    L.stmt(env, call_stmt(902, 8, {"Move": loc(7)}, cp(9)))
    assert "@B" in env[1][1], show(env[1])
    # 21. `index_mut` only hands out a reference into its argument: a write
    # through it is a write to the argument, not a lost update
    L.names[903] = "core::array::index_mut"
    env = {1: lin("@B"), 4: lin("@W")}
    L.stmt(env, ref(7, 1, mut=True)["kind"])
    L.stmt(env, call_stmt(903, 8, {"Move": loc(7)}, c("0")))
    L.stmt(env, {"Assign": [{"kind": {"Projection": [loc(8), "Deref"]}}, {"Use": [cp(4), "Yes"]}]})
    assert is_lin(env[1]) and "@W" in env[1][2], show(env[1])
    # 22. a read of a static is its own value at each read site; a constant
    # is one value everywhere
    L.global_kinds.update({70: "Static", 71: "NamedConst"})
    L.global_names.update({70: "COUNTER", 71: "LIMIT"})
    g = lambda gid: {"kind": {"Global": {"id": gid}}}
    s1, s2 = g(70), g(70)
    assert L.place_value({}, s1) != L.place_value({}, s2)
    assert L.place_value({}, g(71)) == L.place_value({}, g(71))
    # ... and a local function that reads a static, directly or through a
    # callee, is impure
    L.names.update({904: "t::reads_static", 905: "t::calls_it"})
    L.decls[904] = {"body": {"Structured": {"body": {"statements": [{"kind": {"Assign": [loc(0), {"Use": [{"Copy": g(70)}, "Yes"]}]}}]}}}}
    L.decls[905] = {"body": {"Structured": {"body": {"statements": [{"kind": call_stmt(904, 0)}]}}}}
    assert L.impure_reason(905, "t::calls_it"), "a static read two calls down must make the caller impure"
    # 23. a local function without a body is named by its arguments
    L.names[906] = "t::extern_fn"
    L.decls[906] = {"body": None}
    env = {1: lin("@p"), 2: lin("@q")}
    L.stmt(env, call_stmt(906, 3, cp(1)))
    L.stmt(env, call_stmt(906, 4, cp(2)))
    assert env[3] != env[4], (show(env[3]), show(env[4]))
    print("self-test: 24 passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        sys.exit(0)
    argv = sys.argv[1:]
    emit = None
    if "--emit" in argv:
        k = argv.index("--emit")
        emit = argv[k + 1]
        del argv[k : k + 2]
    llbc = json.load(open(argv[0]))
    sfx = argv[1:] or ["::diff"]
    L = Lifter(llbc)
    L.run(sfx)
    seen = set()
    for f, opn, b, da, db in L.candidates:
        key = (f, opn, b, da, db)
        if key in seen:
            continue
        seen.add(key)
        print(f"CANDIDATE in {f}: {opn}\n  base   = {b}\n  left   = {da}\n  right  = {db}")
        print("  egglog:\n    " + egglog_program(b, da, db).replace("\n", "\n    "))
    if not seen:
        print("no candidate")
    if emit:
        # one candidate per line: function, base, left remainder, right remainder
        with open(emit, "w") as o:
            for f, opn, b, da, db in sorted(seen):
                o.write("\t".join((f, b, da, db)) + "\n")
