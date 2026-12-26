#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# ///
"""KAF-1 writer census: are the stored deltas of `ThoughtTables` canonical?

`ThoughtTables::diff` compares stored sparse deltas, and is correct only if
every `RowDelta` held in a table's private map `Table.deltas` is canonical (no
all-zero slot word). This script decides, from the compiler's own facts (the
Charon LLBC of the library crate, no source text), whether every writer of
`Table.deltas` can only store a canonical delta.

What it does, in order:

1. Resolve the type ids of `<crate>::spaces::Table` and `...::RowDelta` by name,
   and the field index of `deltas`.
2. Walk every local function body (closures included; statements nest inside
   Switch arms and Loop bodies). A *writer* is any of
     - a mutable borrow (`Mut`, `TwoPhaseMut`, `UniqueImmutable`, a raw pointer)
       of a place whose projection chain has field `deltas` on a `Table`,
       followed through reborrows and moves into the call that receives it;
     - an assignment (or call destination) whose destination includes that
       projection;
     - a by-move read of that projection (the map leaves the table);
     - a construction of a `Table` (its `deltas` operand is the initial map).
3. Classify each writer. SAFE only with a reason that is a compiler fact:
     - `remove` / `clear` on the map: removal cannot make a stored delta
       non-canonical.
     - `insert`: the value argument derives, flow-insensitively over every
       definition of every local involved, only from `RowDelta::between` or
       `RowDelta::restrict` results (through moves, copies, reborrows, `Option`
       aggregates, downcasts, tuple fields, and `Option::and_then` / `map`
       whose closure returns such a result). `restrict` only keeps a canonical
       delta canonical (it copies words, it never drops a zero word), so its
       receiver is traced too: it must itself be such a result, or a delta read
       from the stored map (`get` on a shared borrow of `deltas`, or the value
       a `retain` closure is handed), which is canonical by induction because
       every writer of the map is checked here.
     - `retain`: every write through a `&mut RowDelta` in the closure assigns a
       value derived only from a `restrict` result, and nothing else can reach
       the `&mut RowDelta` (no field write, no mutable reborrow, no escape).
     - anything else (`get_mut`, `entry`, `iter_mut`, `values_mut`, `extend`,
       a local callee, a trait method, a closure capture): UNPROVEN.
   The map is either a `std` `HashMap` or, since #2268, the crate's own
   `spaces::paged::PagedDeltas`, whose `insert` / `remove` / `retain` / `get`
   are classified the same way. Its own code is then checked as a CONTAINER
   SUMMARY (pattern-checked, not proved): K1 the generic `Level<T>` never names
   `RowDelta` and is bounded only by `Fn*` / `Sized` / `Default`, so it can
   only move values it was given; K2 the non-generic paged code writes a whole
   `RowDelta` only in `insert`, unconditionally, from its value parameter, and
   writes no `RowDelta` field, borrows no `kids` mutably and hands no
   `&mut RowDelta` to a call; K3 every `RowDelta` it builds has `words` from
   `Vec::new` (no word, so no zero word).
4. Check the two producers BY PATTERN (not proved): `between` pushes only inside
   the then-branch of a switch on `x != 0` (single definition); `restrict`
   pushes only copies of `self.words[..]`.
5. Verdict: PROVED iff every writer is SAFE and both producer patterns pass,
   else UNKNOWN with every reason. DISPROVED is never printed.

Usage: python3 -I census.py <file.llbc> [--disable retain-closures|insert-provenance|producer-guard|restrict-receiver|container-summary]
"""
import gc
import json
from pathlib import Path
import sys
import time
from collections import defaultdict

MUT_KINDS = ("Mut", "TwoPhaseMut", "UniqueImmutable")
# empty-map constructors: a map built by one of these holds no delta at all
EMPTY_MAP_CTORS = ("new", "default", "with_capacity", "with_hasher", "with_capacity_and_hasher")
DISABLES = ("retain-closures", "insert-provenance", "producer-guard", "restrict-receiver", "container-summary")


# ---------------------------------------------------------------- LLBC access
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


def T(ty):
    """The type body behind the `Untagged` wrapper."""
    if isinstance(ty, dict) and "Untagged" in ty:
        return ty["Untagged"]
    return ty


def adt_id(ty):
    """The ADT id of a type, looking through references; None otherwise."""
    t = T(ty)
    while isinstance(t, dict) and "Ref" in t:
        t = T(t["Ref"][1])
    if isinstance(t, dict) and "Adt" in t:
        return t["Adt"].get("id")
    return None


def is_mut_ref_to(ty, adt):
    t = T(ty)
    return isinstance(t, dict) and "Ref" in t and t["Ref"][2] == "Mut" and adt_id(t["Ref"][1]) == adt


def mentions_adt(ty, adt):
    """Whether the type mentions the ADT anywhere (generics, references)."""
    if isinstance(ty, dict):
        if "Adt" in ty and isinstance(ty["Adt"], dict) and ty["Adt"].get("id") == adt:
            return True
        return any(mentions_adt(v, adt) for v in ty.values())
    if isinstance(ty, list):
        return any(mentions_adt(v, adt) for v in ty)
    return False


def span_str(files, span):
    try:
        d = span["Untagged"]["data"]
        return f"{files.get(d['file_id'], '?')}:{d['beg']['line']}"
    except (KeyError, TypeError):
        return "?:0"


def steps_of(place):
    """(root place kind, [(elem, inner_place), ...]) with the steps root first."""
    steps = []
    p = place
    while "Projection" in p["kind"]:
        inner, elem = p["kind"]["Projection"]
        steps.append((elem, inner))
        p = inner
    steps.reverse()
    return p["kind"], steps


def root_local(place):
    root, _ = steps_of(place)
    return root.get("Local")


def elem_key(e):
    """A hashable projection element: Deref, Field(variant, index) or other."""
    if e == "Deref":
        return ("D",)
    if isinstance(e, dict) and "Field" in e:
        v, i = e["Field"]
        return ("F", v, i)
    return ("X", json.dumps(e, sort_keys=True))


def const_int(c):
    v = c.get("Untagged", [c])[0] if isinstance(c, dict) else c
    if isinstance(v, dict) and "Integer" in v:
        _, (_, digits) = next(iter(v["Integer"].items()))
        return digits
    return None


def op_place(op):
    for k in ("Copy", "Move"):
        if k in op:
            return op[k]
    return None


def opname(op):
    return op if isinstance(op, str) else next(iter(op))


# ------------------------------------------------------------ function index
class Fn:
    """One local function body, flattened, with every definition of each local."""

    def __init__(self, cx, fid):
        self.cx, self.fid = cx, fid
        decl = cx.decls[fid]
        s = decl["body"]["Structured"]
        self.arg_count = s["locals"]["arg_count"]
        self.locals = {l["index"]: l for l in s["locals"]["locals"]}
        self.flat = []  # dicts: st, kind, parents = ((switch, branch_idx), ...)
        self.defs = defaultdict(list)  # local -> [(dest_elems, "assign"|"call", payload, st)]
        self.mut_borrowed = set()
        self._flatten(s["body"]["statements"], ())
        for e in self.flat:
            self._index(e)

    def _flatten(self, stmts, parents):
        for st in stmts:
            k = st["kind"]
            self.flat.append({"st": st, "kind": k, "parents": parents})
            if isinstance(k, dict) and "Switch" in k:
                for i, b in enumerate(k["Switch"]["branches"]):
                    self._flatten(b["statements"], parents + ((k["Switch"], i),))
            elif isinstance(k, dict) and "Loop" in k:
                self._flatten(k["Loop"]["statements"], parents)

    def _index(self, e):
        k, st = e["kind"], e["st"]
        if not isinstance(k, dict):
            return
        if "Assign" in k:
            dest, rv = k["Assign"]
            self._def(dest, "assign", rv, st)
            if "Ref" in rv and rv["Ref"].get("kind") in MUT_KINDS:
                self._mut(rv["Ref"]["place"])
            if "RawPtr" in rv:
                self._mut(rv["RawPtr"]["place"])
        elif "Call" in k:
            c = k["Call"]["call"]
            self._def(c["dest"], "call", c, st)

    def _def(self, dest, kind, payload, st):
        root, steps = steps_of(dest)
        if "Local" in root:
            self.defs[root["Local"]].append(([elem_key(e) for e, _ in steps], kind, payload, st))

    def _mut(self, place):
        r = root_local(place)
        if r is not None:
            self.mut_borrowed.add(r)

    def span(self, st):
        return span_str(self.cx.files, st.get("span"))


class Cx:
    """The crate: names, declarations, resolved ids, per-function indexes."""

    def __init__(self, llbc, disabled):
        t = llbc["translated"]
        self.crate = t["crate_name"]
        self.disabled = disabled
        self.files = {f["id"]: (f["name"].get("Local") if isinstance(f["name"], dict) else str(f["name"])) for f in t["files"]}
        self.names = {it["key"]["Fun"]: name_of(it["value"]) for it in t["item_names"] if "Fun" in it["key"]}
        self.raw_names = {it["key"]["Fun"]: it["value"] for it in t["item_names"] if "Fun" in it["key"]}
        self.type_names = {it["key"]["Type"]: name_of(it["value"]) for it in t["item_names"] if "Type" in it["key"]}
        self.trait_names = {it["key"]["TraitDecl"]: name_of(it["value"]) for it in t["item_names"]
                            if "TraitDecl" in it["key"]}
        self.types = {x["def_id"]: x for x in t["type_decls"] if x}
        self.trait_impls = {x["def_id"]: x for x in t["trait_impls"] if x}
        self.decls = {f["def_id"]: f for f in t["fun_decls"] if f}
        self.contents = {f["id"]: f["contents"].encode() for f in t["files"] if f.get("contents") is not None}
        self.writer_spans = {}  # grouped WRITER row -> {(file, start, end)} of its writer functions
        self.local = {fid for fid, n in self.names.items() if n.startswith(self.crate + "::") and fid in self.decls
                      and isinstance(self.decls[fid].get("body"), dict) and "Structured" in self.decls[fid]["body"]}
        self.table = self._type(self.crate + "::spaces::Table")
        self.rowdelta = self._type(self.crate + "::spaces::RowDelta")
        self.deltas_idx = self.words_idx = None
        self.paged = self._type(self.crate + "::spaces::paged::PagedDeltas")
        self.level = self._type(self.crate + "::spaces::paged::Level")
        self.deltas_ty = None
        if self.table is not None:
            self.deltas_idx = self._field(self.table, "deltas")
            if self.deltas_idx is not None:
                self.deltas_ty = adt_id(self.types[self.table]["kind"]["Struct"][self.deltas_idx]["ty"])
        if self.rowdelta is not None:
            self.words_idx = self._field(self.rowdelta, "words")
        self.fns = {}
        self.closure_of = {}  # closure type id -> closure body fun id
        for tid, td in self.types.items():
            cl = td.get("src", {}).get("Closure") if isinstance(td.get("src"), dict) else None
            if cl:
                self.closure_of[tid] = cl["info"]["closure_body"]["id"]
        self.closure_bodies = set(self.closure_of.values())
        self.memo = {}
        # closure body -> (caller Fn, the Option operand whose payload the closure receives),
        # set when an `and_then` / `map` call is traced into its closure
        self.bind = {}
        # retain closure body -> the field of its argument tuple that is the stored delta
        self.stored_arg = {}

    def _type(self, name):
        hits = [i for i, n in self.type_names.items() if n == name]
        return hits[0] if len(hits) == 1 else None

    def _field(self, tid, fname):
        st = self.types[tid]["kind"].get("Struct")
        if st is None:
            return None
        hits = [i for i, f in enumerate(st) if f.get("name") == fname]
        return hits[0] if len(hits) == 1 else None

    def fn_span(self, fid):
        """`(file, start, end)` of the function's item span in bytes, computed as Charon's
        `SpanData::to_byte_range` (line start in bytes, plus the column) and as `ruff_charon`
        writes it on the function's DEFINES row; None when Charon kept no file contents."""
        try:
            d = self.decls[fid]["item_meta"]["span"]["Untagged"]["data"]
        except (KeyError, TypeError):
            return None
        src = self.contents.get(d["file_id"])
        if src is None:
            return None

        def to_byte(loc):  # Charon's line_to_start_byte: split on b"\n" only, keeping it
            start = 0
            for i, line in enumerate(src.split(b"\n")):
                if loc["line"] == i + 1:
                    break
                start += len(line) + 1
            return start + loc["col"]

        return (self.files[d["file_id"]], to_byte(d["beg"]), to_byte(d["end"]))

    def fn(self, fid):
        if fid not in self.fns:
            self.fns[fid] = Fn(self, fid)
        return self.fns[fid]

    def disp(self, fid):
        """A readable function name: `{impl}` becomes the impl's type, closures say so."""
        out = []
        for e in self.raw_names.get(fid, []):
            if "Ident" in e:
                out.append(e["Ident"][0])
            elif "Impl" in e:
                ty = e["Impl"].get("Ty") if isinstance(e["Impl"], dict) else None
                tid = adt_id(ty["skip_binder"]) if ty else None
                out.append(self.type_names.get(tid, "{impl}").split("::")[-1] if tid is not None else "{impl}")
            elif next(iter(e)) != "Builtin":
                out.append(next(iter(e)))
        s = "::".join(out)
        if fid in self.closure_bodies:
            s = s.rsplit("::", 2)[0] + "::{closure}" if s.count("::") >= 2 else s
        return s

    def callee(self, call):
        """(fun id or None, full name, short name) of a call."""
        f = call["func"]
        reg = f.get("Regular") if isinstance(f, dict) else None
        kind = reg.get("kind", {}) if isinstance(reg, dict) else {}
        if "Fun" in kind:
            fid = kind["Fun"]
            n = self.names.get(fid, f"fun{fid}")
            return fid, n, n.split("::")[-1]
        if "Trait" in kind:
            return None, "<trait method>", "<trait method>"
        return None, "<indirect call>", "<indirect call>"

    def is_local_name(self, n):
        return n.startswith(self.crate + "::")

    def impl_adt(self, fid):
        """The ADT of the impl block a function (or a closure inside one) belongs to."""
        for e in self.raw_names.get(fid, []):
            if "Impl" in e and isinstance(e["Impl"], dict) and "Ty" in e["Impl"]:
                return adt_id(e["Impl"]["Ty"]["skip_binder"])
            if "Impl" in e and isinstance(e["Impl"], dict) and "Trait" in e["Impl"]:
                ti = self.trait_impls.get(e["Impl"]["Trait"])
                tys = ti["impl_trait"]["generics"]["types"] if ti else []
                return adt_id(tys[0]) if tys else None
        return None

    def is_container_method(self, fid, name):
        """A method of the map type `deltas` holds: std HashMap, or the local PagedDeltas."""
        if self.deltas_ty is not None and self.deltas_ty == self.paged:
            return fid in self.local and self.impl_adt(fid) == self.paged
        return (not self.is_local_name(name)) and ("hash::map" in name or "hashbrown" in name)

    def is_producer(self, fid):
        """A local `RowDelta::between` / `RowDelta::restrict`: an inherent method of
        RowDelta that returns an Option<RowDelta>."""
        if fid is None or fid not in self.local:
            return None
        impl_ty = None
        for e in self.raw_names.get(fid, []):
            if "Impl" in e and isinstance(e["Impl"], dict) and "Ty" in e["Impl"]:
                impl_ty = adt_id(e["Impl"]["Ty"]["skip_binder"])
        short = self.names[fid].split("::")[-1]
        if impl_ty != self.rowdelta or short not in ("between", "restrict"):
            return None
        out = self.decls[fid]["signature"]["output"]
        return short if mentions_adt(out, self.rowdelta) else None


# ---------------------------------------------------------------- provenance
def trace_local(cx, fx, local, elems, seen):
    """Problems (empty list = none) with the claim: the value at `local` + `elems`
    derives only from `between`/`restrict` results. Flow-insensitive: every
    definition of every local involved is followed; a cycle adds no new source.
    `seen` is the set of (function, local, projections) nodes already expanded in
    this trace."""
    key = (fx.fid, local, elems)
    if key in seen:
        return []  # already expanded: its problems were collected when it was
    seen.add(key)  # shared across one whole trace, so the union over reachable nodes is exact
    if local in fx.mut_borrowed:
        return [f"{cx.disp(fx.fid)}: _{local} is mutably borrowed (value not trackable)"]
    out = []
    if local == 2 and fx.arg_count == 2 and elems:
        # a closure's arguments arrive as one tuple in local 2
        if fx.fid in cx.stored_arg and elems[0] == ("F", None, cx.stored_arg[fx.fid]):
            return []  # the delta a `retain` closure is handed: stored, canonical by induction
        if fx.fid in cx.bind and elems[0] == ("F", None, 0):
            cfx, opt = cx.bind[fx.fid]
            return trace_operand(cx, cfx, opt, (("F", 1, 0),) + elems[1:], seen)  # Some's payload
    if 1 <= local <= fx.arg_count:
        out.append(f"{cx.disp(fx.fid)}: derives from function parameter _{local}")
    defs = fx.defs.get(local, [])
    if not defs and not (1 <= local <= fx.arg_count):
        return [f"{cx.disp(fx.fid)}: _{local} has no definition"]
    for dest, kind, payload, st in defs:
        if dest and elems and dest[0][0] == "F" and elems[0][0] == "F" and dest[0] != elems[0]:
            continue  # a write to a disjoint field
        if dest and tuple(dest) == elems[: len(dest)]:
            rest = elems[len(dest):]
        elif dest:
            rest = ()  # overlapping partial write: conservative, the whole source
        else:
            rest = elems
        if kind == "assign":
            out += trace_rvalue(cx, fx, payload, rest, seen)
        else:
            out += trace_call(cx, fx, payload, rest, seen)
    return out


def trace_place(cx, fx, place, elems, seen):
    root, steps = steps_of(place)
    if "Local" not in root:
        return [f"{cx.disp(fx.fid)}: derives from a global/static"]
    return trace_local(cx, fx, root["Local"], tuple(elem_key(e) for e, _ in steps) + elems, seen)


def trace_operand(cx, fx, op, elems, seen):
    p = op_place(op)
    if p is None:
        return [f"{cx.disp(fx.fid)}: derives from a constant"]
    return trace_place(cx, fx, p, elems, seen)


def trace_rvalue(cx, fx, rv, elems, seen):
    k = next(iter(rv))
    where = cx.disp(fx.fid)
    if k == "Use":
        return trace_operand(cx, fx, rv["Use"][0], elems, seen)
    if k == "Ref":
        if elems and elems[0] == ("D",):
            return trace_place(cx, fx, rv["Ref"]["place"], elems[1:], seen)
        return [f"{where}: a reference value is the source"]
    if k == "Aggregate":
        kind, ops = rv["Aggregate"][0], rv["Aggregate"][1]
        if not elems:
            return [p for o in ops for p in trace_operand(cx, fx, o, (), seen)]
        head = elems[0]
        variant = kind["Adt"][1] if isinstance(kind, dict) and "Adt" in kind else None
        if head[0] == "F":
            if variant is not None and head[1] is not None and variant != head[1]:
                return []  # the payload of another variant: this definition cannot supply it
            if head[2] < len(ops):
                return trace_operand(cx, fx, ops[head[2]], elems[1:], seen)
        return [f"{where}: aggregate shape not understood ({json.dumps(head)})"]
    return [f"{where}: computed by {k}"]


def trace_call(cx, fx, call, elems, seen):
    fid, name, short = cx.callee(call)
    prod = cx.is_producer(fid)
    if prod == "between":
        return []
    if prod == "restrict":
        if "restrict-receiver" in cx.disabled or not call["args"]:
            return []
        return [f"restrict receiver: {p}" for p in trace_operand(cx, fx, call["args"][0], (("D",),), seen)]
    if short == "get" and len(call["args"]) == 2 and cx.is_container_method(fid, name) \
            and borrows_stored_map(cx, fx, call["args"][0]):
        return []  # a delta read from the stored map: canonical by induction over the writers
    if name.startswith("core::option::") and short in ("and_then", "map") and len(call["args"]) == 2:
        body = closure_body(cx, fx, call["args"][1])
        if body is None:
            return [f"{cx.disp(fx.fid)}: {short} closure not found"]
        cx.bind[body] = (fx, call["args"][0])
        cfx = cx.fn(body)
        rest = elems if short == "and_then" else (elems[1:] if elems else ())
        return trace_local(cx, cfx, 0, rest, seen)
    return [f"{cx.disp(fx.fid)}: derives from call to {name}"]


def borrows_stored_map(cx, fx, op):
    """`op` is a plain local whose every definition is a shared borrow of `deltas`."""
    p = op_place(op)
    if p is None or "Projection" in p["kind"] or root_local(p) is None or root_local(p) in fx.mut_borrowed:
        return False
    defs = fx.defs.get(root_local(p), [])
    return bool(defs) and all(
        not d and kind == "assign" and "Ref" in rv and rv["Ref"].get("kind") == "Shared"
        and deltas_step(cx, rv["Ref"]["place"]) is not None for d, kind, rv, _ in defs)


def closure_body(cx, fx, op):
    """The body fun id of the closure that `op` is, from its unique definition."""
    p = op_place(op)
    if p is None or root_local(p) is None or "Projection" in p["kind"]:
        return None
    ids = set()
    for dest, kind, payload, _ in fx.defs.get(root_local(p), []):
        if dest or kind != "assign" or "Aggregate" not in payload:
            return None
        k = payload["Aggregate"][0]
        ids.add(k["Adt"][0]["id"] if isinstance(k, dict) and "Adt" in k else None)
    if len(ids) != 1 or next(iter(ids)) not in cx.closure_of:
        return None
    return cx.closure_of[next(iter(ids))]


# ------------------------------------------------------------ retain closures
def operands_of(k):
    """Every operand a statement reads, with its role."""
    if not isinstance(k, dict):
        return
    if "Assign" in k:
        dest, rv = k["Assign"]
        r = next(iter(rv))
        if r == "Use":
            yield "use", rv["Use"][0], dest
        elif r == "BinaryOp":
            yield "other", rv["BinaryOp"][1], dest
            yield "other", rv["BinaryOp"][2], dest
        elif r == "UnaryOp":
            yield "other", rv["UnaryOp"][1], dest
        elif r == "Aggregate":
            for o in rv["Aggregate"][1]:
                yield "aggregate", o, dest
        elif r == "Repeat":
            yield "aggregate", rv["Repeat"][0], dest
    elif "Call" in k:
        for o in k["Call"]["call"]["args"]:
            yield "arg", o, k["Call"]["call"]["dest"]
    elif "Switch" in k:
        sc = k["Switch"]["data"]["scrutinee"]
        if "Value" in sc:
            yield "other", sc["Value"], None


def analyse_retain_closure(cx, body_fid):
    """Problems (empty = SAFE) for a `retain` closure."""
    fx = cx.fn(body_fid)
    rd = cx.rowdelta
    sig = cx.decls[body_fid]["signature"]["inputs"]
    tup = T(fx.locals[2]["ty"]) if 2 in fx.locals else None
    parts = tup["Adt"]["generics"]["types"] if isinstance(tup, dict) and "Adt" in tup else []
    hits = [i for i, ty in enumerate(parts) if is_mut_ref_to(ty, rd)]
    if len(hits) == 1:
        cx.stored_arg[body_fid] = hits[0]
    if not any(mentions_adt(t, rd) and "Mut" in json.dumps(t) for t in sig):
        return [f"{cx.disp(body_fid)}: no &mut RowDelta in the closure signature (shape not understood)"]
    problems, writes = [], 0
    where = cx.disp(body_fid)

    def derefs_rd(place):
        """The index of the first step that dereferences a `&mut RowDelta`, else None."""
        _, steps = steps_of(place)
        for i, (e, inner) in enumerate(steps):
            if e == "Deref" and is_mut_ref_to(inner["ty"], rd):
                return i, len(steps)
        return None

    for e in fx.flat:
        k, st = e["kind"], e["st"]
        if not isinstance(k, dict):
            continue
        if "Assign" in k or "Call" in k:
            dest = k["Assign"][0] if "Assign" in k else k["Call"]["call"]["dest"]
            hit = derefs_rd(dest)
            if hit:
                i, n = hit
                if n == i + 1:  # `*d = value`: the whole delta is replaced
                    writes += 1
                    if "Assign" in k:
                        problems += trace_rvalue(cx, fx, k["Assign"][1], (), set())
                    else:
                        problems += trace_call(cx, fx, k["Call"]["call"], (), set())
                else:
                    problems.append(f"{where}:{fx.span(st)}: partial write through &mut RowDelta")
        if "Assign" in k:
            rv = k["Assign"][1]
            for rk in ("Ref", "RawPtr"):
                if rk in rv and (rk == "RawPtr" or rv[rk].get("kind") in MUT_KINDS) and derefs_rd(rv[rk]["place"]):
                    problems.append(f"{where}:{fx.span(st)}: mutable reborrow of the &mut RowDelta")
        for role, op, dest in operands_of(k):
            p = op_place(op)
            if p is not None and is_mut_ref_to(p["ty"], rd):
                if role == "use" and dest is not None and "Projection" not in dest["kind"]:
                    continue  # an alias local, itself typed &mut RowDelta and checked the same way
                problems.append(f"{where}:{fx.span(st)}: the &mut RowDelta escapes ({role})")
    return problems


# ------------------------------------------------------------------- writers
def deltas_step(cx, place):
    """The step index of field `deltas` on a `Table` in this place's chain, else None."""
    _, steps = steps_of(place)
    for i, (e, inner) in enumerate(steps):
        if isinstance(e, dict) and "Field" in e and e["Field"][0] is None and e["Field"][1] == cx.deltas_idx \
                and adt_id(inner["ty"]) == cx.table:
            return i
    return None


def find_writers(cx, fx):
    """Writer records for one function: dicts with callee, st, kind, and a verdict."""
    recs = []
    where = cx.disp(fx.fid)
    # 1. borrows, moves, assignments
    for e in fx.flat:
        k, st = e["kind"], e["st"]
        if not isinstance(k, dict):
            continue
        if "Assign" in k:
            dest, rv = k["Assign"]
            if deltas_step(cx, dest) is not None:
                recs.append(dict(fx=fx, st=st, callee="<assign deltas>", verdict="UNPROVEN",
                                 reason="assignment to the deltas map"))
            r = next(iter(rv))
            if r in ("Ref", "RawPtr"):
                pl = rv[r]["place"]
                if deltas_step(cx, pl) is not None and (r == "RawPtr" or rv[r].get("kind") in MUT_KINDS):
                    recs += follow_borrow(cx, fx, dest, st, raw=(r == "RawPtr"))
            if r == "Use" and "Move" in rv["Use"][0] and deltas_step(cx, rv["Use"][0]["Move"]) is not None:
                recs.append(dict(fx=fx, st=st, callee="<move out>", verdict="UNPROVEN",
                                 reason="the deltas map is moved out of its table"))
            if r == "Aggregate":
                kind = rv["Aggregate"][0]
                if isinstance(kind, dict) and "Adt" in kind and kind["Adt"][0]["id"] == cx.table:
                    recs.append(construct_record(cx, fx, rv["Aggregate"][1][cx.deltas_idx], st))
        elif "Call" in k:
            c = k["Call"]["call"]
            if deltas_step(cx, c["dest"]) is not None:
                fid, name, short = cx.callee(c)
                ok = short in EMPTY_MAP_CTORS and not cx.is_local_name(name)
                recs.append(dict(fx=fx, st=st, callee=short, verdict="SAFE" if ok else "UNPROVEN",
                                 reason=f"deltas assigned a fresh empty map by {name}" if ok
                                 else f"deltas assigned the result of {name}"))
            for a in c["args"]:
                p = op_place(a)
                if p is not None and "Move" in a and deltas_step(cx, p) is not None:
                    recs.append(dict(fx=fx, st=st, callee=cx.callee(c)[2], verdict="UNPROVEN",
                                     reason="the deltas map is moved out of its table into a call"))
    return recs


def construct_record(cx, fx, operand, st):
    """`Table { deltas: <operand> }`: the initial map must be a fresh empty one."""
    p = op_place(operand)
    probs = []
    if p is None or root_local(p) is None or "Projection" in p["kind"]:
        probs.append("the deltas operand is not a plain local")
    else:
        defs = fx.defs.get(root_local(p), [])
        if not defs:
            probs.append("the deltas operand has no definition")
        for dest, kind, payload, _ in defs:
            fid, name, short = cx.callee(payload) if kind == "call" else (None, "<assign>", "<assign>")
            own = kind == "call" and cx.is_local_name(name) and cx.is_container_method(fid, name)
            if dest or kind != "call" or short not in EMPTY_MAP_CTORS or (cx.is_local_name(name) and not own):
                probs.append(f"the deltas operand is not a fresh empty map ({name})")
    return dict(fx=fx, st=st, callee="<construct Table>", verdict="UNPROVEN" if probs else "SAFE",
                reason="; ".join(probs) if probs else "a new Table starts from a fresh empty map")


def follow_borrow(cx, fx, dest, st0, raw):
    """Follow a mutable borrow of `deltas` held in local `dest` to what receives it."""
    if raw:
        return [dict(fx=fx, st=st0, callee="<raw pointer>", verdict="UNPROVEN", reason="raw pointer to the deltas map")]
    if "Local" not in dest["kind"]:
        return [dict(fx=fx, st=st0, callee="<borrow>", verdict="UNPROVEN",
                     reason="the borrow is stored through a projection")]
    aliases = {dest["kind"]["Local"]}
    grew = True
    while grew:  # moves, copies and mutable reborrows of an alias are aliases
        grew = False
        for e in fx.flat:
            k = e["kind"]
            if not (isinstance(k, dict) and "Assign" in k):
                continue
            d, rv = k["Assign"]
            if "Local" not in d["kind"] or d["kind"]["Local"] in aliases:
                continue
            r = next(iter(rv))
            src = None
            if r == "Use":
                p = op_place(rv["Use"][0])
                if p is not None and "Projection" not in p["kind"]:
                    src = p["kind"].get("Local")
            elif r == "Ref" and rv["Ref"].get("kind") in MUT_KINDS:
                p = rv["Ref"]["place"]
                _, steps = steps_of(p)
                if len(steps) == 1 and steps[0][0] == "Deref":
                    src = root_local(p)
            if src in aliases:
                aliases.add(d["kind"]["Local"])
                grew = True
    recs = []
    for e in fx.flat:
        k, st = e["kind"], e["st"]
        if not isinstance(k, dict):
            continue
        if "Call" in k:
            c = k["Call"]["call"]
            for i, a in enumerate(c["args"]):
                p = op_place(a)
                if p is not None and root_local(p) in aliases:
                    recs.append(classify_call(cx, fx, c, i, st))
        elif "Assign" in k:
            d, rv = k["Assign"]
            r = next(iter(rv))
            if d["kind"].get("Local") in aliases and "Projection" not in d["kind"]:
                pass  # an alias definition, handled above
            elif root_local(d) in aliases:
                recs.append(dict(fx=fx, st=st, callee="<write through borrow>", verdict="UNPROVEN",
                                 reason="a write through the borrowed deltas map"))
            if r == "Aggregate":
                for o in rv["Aggregate"][1]:
                    p = op_place(o)
                    if p is not None and root_local(p) in aliases:
                        recs.append(dict(fx=fx, st=st, callee="<captured>", verdict="UNPROVEN",
                                         reason="the mutable borrow is captured in an aggregate or closure"))
            elif r == "Use" and d["kind"].get("Local") == 0:
                p = op_place(rv["Use"][0])
                if p is not None and root_local(p) in aliases:
                    recs.append(dict(fx=fx, st=st, callee="<returned>", verdict="UNPROVEN",
                                     reason="the mutable borrow escapes through the return value"))
            elif r == "Ref" and rv["Ref"].get("kind") in MUT_KINDS and root_local(rv["Ref"]["place"]) in aliases:
                _, steps = steps_of(rv["Ref"]["place"])
                if not (len(steps) == 1 and steps[0][0] == "Deref"):
                    recs.append(dict(fx=fx, st=st, callee="<borrow into>", verdict="UNPROVEN",
                                     reason="a mutable borrow into the borrowed deltas map"))
    if not recs:
        recs.append(dict(fx=fx, st=st0, callee="<unused>", verdict="SAFE", reason="the mutable borrow is never used"))
    return recs


def classify_call(cx, fx, c, argi, st):
    fid, name, short = cx.callee(c)
    rec = dict(fx=fx, st=st, callee=short)
    std_map = argi == 0 and cx.is_container_method(fid, name)
    if not std_map:
        rec.update(verdict="UNPROVEN", reason=f"unanalysed mutable access: {name} receives the deltas map")
    elif short in ("remove", "clear"):
        rec.update(verdict="SAFE", reason=f"{short} cannot make a stored delta non-canonical")
    elif short == "insert":
        if "insert-provenance" in cx.disabled:
            rec.update(verdict="SAFE", reason="DISABLED insert-provenance: not analysed")
        else:
            probs = trace_operand(cx, fx, c["args"][-1], (), set())
            rec.update(verdict="UNPROVEN" if probs else "SAFE",
                       reason="; ".join(sorted(set(probs))) if probs
                       else "the inserted value derives only from RowDelta::between / restrict results")
    elif short == "retain":
        if "retain-closures" in cx.disabled:
            rec.update(verdict="SAFE", reason="DISABLED retain-closures: not analysed")
        else:
            body = closure_body(cx, fx, c["args"][1]) if len(c["args"]) == 2 else None
            if body is None:
                rec.update(verdict="UNPROVEN", reason="the retain closure could not be found")
            else:
                probs = analyse_retain_closure(cx, body)
                rec.update(verdict="UNPROVEN" if probs else "SAFE",
                           reason="; ".join(sorted(set(probs))) if probs
                           else "every write through the closure's &mut RowDelta assigns a restrict result")
    else:
        rec.update(verdict="UNPROVEN", reason=f"unanalysed mutable access: {short}")
    return rec


def param_or_move_of(fx, local, param):
    """`local` is `param`, or a temporary whose only definition is a plain move of it."""
    if local == param:
        return True
    defs = fx.defs.get(local, [])
    if len(defs) != 1 or defs[0][0] or defs[0][1] != "assign":
        return False
    rv = defs[0][2]
    src = op_place(rv["Use"][0]) if "Use" in rv else None
    return src is not None and "Projection" not in src["kind"] and root_local(src) == param and "Move" in rv["Use"][0]


# --------------------------------------------------------- container summary
FN_TRAITS = ("core::ops::function::Fn", "core::ops::function::FnMut", "core::ops::function::FnOnce",
             "core::marker::Sized", "core::default::Default")


def check_container(cx):
    """PATTERN, not proved: the local map type can only hold what `insert` was given,
    placeholders without words, and what a `retain` closure leaves. K1..K3 in the
    module docstring. Returns (ok, why)."""
    rd, prefix = cx.rowdelta, cx.crate + "::spaces::paged::"
    fids = [f for f in sorted(cx.local) if cx.names[f].startswith(prefix)]
    level = [f for f in fids if cx.impl_adt(f) == cx.level]
    other = [f for f in fids if cx.impl_adt(f) != cx.level]
    kids_idx = cx._field(cx.level, "kids") if cx.level is not None else None
    bad = []
    if not level or kids_idx is None:
        return False, "Level<T> or its kids field not found (the summary cannot be matched)"
    # K1: parametric Level code
    for f in level:
        fx, d = cx.fn(f), cx.decls[f]
        if any(mentions_adt(l["ty"], rd) for l in fx.locals.values()):
            bad.append(f"K1 {cx.disp(f)}: names RowDelta")
        for cl in d.get("generics", {}).get("trait_clauses", []):
            tr = cl.get("trait_") or cl.get("trait") or {}
            tid = (tr.get("skip_binder") or tr).get("id") if isinstance(tr, dict) else None
            tn = cx.trait_names.get(tid, f"trait{tid}")
            if tn not in FN_TRAITS:
                bad.append(f"K1 {cx.disp(f)}: bounded by {tn}")
    insert = [f for f in other if cx.names[f].endswith("::insert") and cx.fn(f).arg_count == 3]
    stored_from_param = 0
    for f in other:
        fx, where = cx.fn(f), cx.disp(f)
        for e in fx.flat:
            k, st = e["kind"], e["st"]
            if not isinstance(k, dict):
                continue
            ln = f"{where}:{fx.span(st)}"
            dests = []
            if "Assign" in k:
                dests.append((k["Assign"][0], k["Assign"][1]))
                rv = k["Assign"][1]
                for rk in ("Ref", "RawPtr"):
                    if rk in rv and (rk == "RawPtr" or rv[rk].get("kind") in MUT_KINDS):
                        _, steps = steps_of(rv[rk]["place"])
                        for el, inner in steps:
                            if isinstance(el, dict) and "Field" in el and adt_id(inner["ty"]) in (rd, cx.level) \
                                    and (adt_id(inner["ty"]) == rd or el["Field"][1] == kids_idx):
                                bad.append(f"K2 {ln}: mutable borrow into a RowDelta or Level.kids")
                if "Aggregate" in rv:
                    kd = rv["Aggregate"][0]
                    if isinstance(kd, dict) and "Adt" in kd and kd["Adt"][0].get("id") == rd:
                        w = rv["Aggregate"][1][cx.words_idx]
                        wp = op_place(w)
                        defs = fx.defs.get(root_local(wp), []) if wp is not None and "Projection" not in wp["kind"] else []
                        # the empty vector must also never be borrowed mutably (a `push` through a
                        # borrow leaves the `Vec::new` definition in place)
                        ok = bool(defs) and root_local(wp) not in fx.mut_borrowed \
                            and all(kind == "call" and cx.callee(pl)[2] == "new" and "vec" in cx.callee(pl)[1]
                                    for _, kind, pl, _ in defs)
                        if not ok:
                            bad.append(f"K3 {ln}: a RowDelta is built with words not from Vec::new")
            elif "Call" in k:
                c = k["Call"]["call"]
                dests.append((c["dest"], None))
                for a in c["args"]:
                    ap = op_place(a)
                    if ap is not None and is_mut_ref_to(ap["ty"], rd):
                        bad.append(f"K2 {ln}: a &mut RowDelta is passed to {cx.callee(c)[1]}")
            for dest, rv in dests:
                _, steps = steps_of(dest)
                if any(isinstance(el, dict) and "Field" in el and adt_id(inner["ty"]) == rd for el, inner in steps):
                    bad.append(f"K2 {ln}: write to a RowDelta field")
                elif steps and steps[-1][0] == "Deref" and adt_id(dest["ty"]) == rd and T(dest["ty"]).get("Adt"):
                    src = op_place(rv["Use"][0]) if rv is not None and "Use" in rv else None
                    from_param = src is not None and "Projection" not in src["kind"] and param_or_move_of(fx, root_local(src), 3)
                    if f in insert and from_param and not e["parents"]:
                        stored_from_param += 1
                    else:
                        bad.append(f"K2 {ln}: a whole RowDelta is written (only insert may, from its parameter)")
    if len(insert) != 1 or stored_from_param < 1:
        bad.append(f"K2: expected one insert storing its parameter, found {len(insert)} insert(s), "
                   f"{stored_from_param} store(s)")
    if bad:
        return False, "; ".join(sorted(set(bad)))
    return True, (f"K1 {len(level)} Level<T> functions parametric; K2 {len(other)} other paged functions, "
                  f"one whole-RowDelta write (insert, from its parameter); K3 placeholders have no words")


# ----------------------------------------------------------------- producers
def check_between(cx, fid):
    """PATTERN: every Vec::push sits in the then-branch of a switch on a local with
    exactly one definition, a `Ne` of a local against the constant 0."""
    fx = cx.fn(fid)
    pushes = []
    for e in fx.flat:
        k = e["kind"]
        if isinstance(k, dict) and "Call" in k:
            _, name, short = cx.callee(k["Call"]["call"])
            if short == "push" and "vec" in name:
                pushes.append(e)
    if not pushes:
        return False, "no Vec::push call found (the pattern cannot be matched)"
    bad = []
    for e in pushes:
        ln = fx.span(e["st"])
        why = None
        for sw, bi in reversed(e["parents"]):
            why = guarded(cx, fx, sw, bi)
            if why is None:
                break
        else:
            why = why or "not inside any switch"
        if why is not None:
            bad.append(f"push at {ln}: {why}")
    if bad:
        return False, "; ".join(bad)
    return True, f"{len(pushes)} push call(s), each in the then-branch of a switch on a single-definition `x != 0`"


def guarded(cx, fx, sw, bi):
    """None if the branch `bi` of `sw` is the then-branch of a switch on `local != 0`."""
    sc = sw["data"]["scrutinee"]["Value"]
    p = op_place(sc)
    if p is None or "Projection" in p["kind"] or "Local" not in p["kind"]:
        return "switch scrutinee is not a plain local"
    n = p["kind"]["Local"]
    table = {}
    for val, idx in sw["data"]["branches"]:
        b = T(val)[0].get("Bool") if isinstance(T(val)[0], dict) else None
        if b is not None:
            table[b] = idx
    fb = sw["data"]["fallback"]
    then_idx = table.get(True, fb if False in table else None)
    if then_idx != bi:
        return "not the then-branch of the switch"
    defs = fx.defs.get(n, [])
    if n in fx.mut_borrowed:
        return f"discriminant _{n} is mutably borrowed"
    if len(defs) != 1:
        return f"discriminant _{n} has {len(defs)} definitions"
    dest, kind, rv, _ = defs[0]
    if dest or kind != "assign" or "BinaryOp" not in rv or opname(rv["BinaryOp"][0]) != "Ne":
        return f"discriminant _{n} is not a plain `Ne`"
    a, b = rv["BinaryOp"][1], rv["BinaryOp"][2]
    pa, pb = op_place(a), op_place(b)
    if pa is not None and "Const" in b and const_int(b["Const"]) == "0" and root_local(pa) is not None \
            and "Projection" not in pa["kind"]:
        return None
    if pb is not None and "Const" in a and const_int(a["Const"]) == "0" and root_local(pb) is not None \
            and "Projection" not in pb["kind"]:
        return None
    return f"discriminant _{n} is not a local compared against the constant 0"


def check_restrict(cx, fid):
    """PATTERN: every push argument is a copy/move of an element of `self.words`,
    `self` being the first parameter. Two shapes carry that in the LLBC: an `Index`
    projection on a place through the `words` field (arrays, slices), and, for a
    `Vec`, a copy of `*r` where `r` is the result of `Index::index(&self.words, k)`."""
    fx = cx.fn(fid)
    pushes = []
    for e in fx.flat:
        k = e["kind"]
        if isinstance(k, dict) and "Call" in k:
            _, name, short = cx.callee(k["Call"]["call"])
            if short == "push" and "vec" in name:
                pushes.append((e, k["Call"]["call"]))
    if not pushes:
        return False, "no Vec::push call found (the pattern cannot be matched)"

    def words_field(p):
        """The place is reached through field `words` of a RowDelta rooted at parameter 1."""
        root, steps = steps_of(p)
        if root.get("Local") != 1:
            return False
        return any(isinstance(e, dict) and "Field" in e and e["Field"][0] is None and e["Field"][1] == cx.words_idx
                   and adt_id(inner["ty"]) == cx.rowdelta for e, inner in steps)

    def index_projection_of_words(p):
        _, steps = steps_of(p)
        return bool(steps) and isinstance(steps[-1][0], dict) and "Index" in steps[-1][0] and words_field(p)

    def sole(local):
        d = fx.defs.get(local, [])
        return d[0] if len(d) == 1 and not d[0][0] and local not in fx.mut_borrowed else None

    def index_call_on_words(p):
        """`*r` with r = Index::index(&self.words, k)."""
        _, steps = steps_of(p)
        if len(steps) != 1 or steps[0][0] != "Deref" or root_local(p) is None:
            return False
        d = sole(root_local(p))
        if d is None or d[1] != "call":
            return False
        _, name, short = cx.callee(d[2])
        if short != "index" or not d[2]["args"]:
            return False
        g = op_place(d[2]["args"][0])
        if g is None or "Projection" in g["kind"] or root_local(g) is None:
            return False
        gdefs = fx.defs.get(root_local(g), [])
        return bool(gdefs) and root_local(g) not in fx.mut_borrowed and all(
            not dd and kind == "assign" and "Ref" in rv and rv["Ref"].get("kind") == "Shared"
            and words_field(rv["Ref"]["place"]) for dd, kind, rv, _ in gdefs)

    def element_of_words(p):
        return index_projection_of_words(p) or index_call_on_words(p)

    bad = []
    for e, c in pushes:
        p = op_place(c["args"][-1])
        ok = False
        if p is not None:
            if element_of_words(p):
                ok = True
            elif "Projection" not in p["kind"] and root_local(p) is not None:
                d = sole(root_local(p))
                ok = d is not None and d[1] == "assign" and "Use" in d[2] and op_place(d[2]["Use"][0]) is not None \
                    and element_of_words(op_place(d[2]["Use"][0]))
        if not ok:
            bad.append(f"push at {fx.span(e['st'])}: argument is not a copy of an element of self.words")
    if bad:
        return False, "; ".join(bad)
    return True, f"{len(pushes)} push call(s), each pushing a copy of an element of self.words"


# ---------------------------------------------------------------------- main
def run(llbc, disabled=()):
    t0 = time.perf_counter()
    cx = Cx(llbc, set(disabled))
    rows, reasons = [], []
    if None in (cx.table, cx.rowdelta, cx.deltas_idx, cx.words_idx):
        reasons.append(f"could not resolve Table/RowDelta/deltas/words in crate {cx.crate}")
        return cx, rows, [], reasons, time.perf_counter() - t0
    writers = []
    for fid in sorted(cx.local):
        writers += find_writers(cx, cx.fn(fid))
    # Charon duplicates the tail of a `match` into every arm that reaches it, so one source
    # site can appear as many LLBC statements. Each copy is analysed on its own; identical
    # verdicts for one site print as one row with the copy count.
    grouped = {}
    for w in writers:
        key = ("WRITER", cx.disp(w["fx"].fid), w["callee"], w["fx"].span(w["st"]), w["verdict"], w["reason"])
        grouped[key] = grouped.get(key, 0) + 1
        cx.writer_spans.setdefault(key[:5], set()).add(cx.fn_span(w["fx"].fid))
    for key, n in grouped.items():
        rows.append(key[:-1] + (key[-1] + (f" [{n} copies in the LLBC]" if n > 1 else ""),))
        if key[4] != "SAFE":
            reasons.append(f"writer {key[1]} {key[2]} {key[3]}: {key[5]}")
    if not writers:
        reasons.append("no writer of Table.deltas found (nothing to prove from)")
    prods = []
    for short, check in (("between", check_between), ("restrict", check_restrict)):
        fids = [f for f in cx.local if cx.is_producer(f) == short]
        if len(fids) != 1:
            prods.append(("PRODUCER", f"RowDelta::{short}", "FAIL", f"found {len(fids)} candidates (expected 1)"))
            reasons.append(f"producer RowDelta::{short}: found {len(fids)} candidates")
            continue
        if short == "between" and "producer-guard" in cx.disabled:
            ok, why = True, "DISABLED producer-guard: pattern not checked"
        else:
            ok, why = check(cx, fids[0])
        prods.append(("PRODUCER", cx.disp(fids[0]), "PASS" if ok else "FAIL", f"PATTERN-CHECKED, not proved: {why}"))
        if not ok:
            reasons.append(f"producer {cx.disp(fids[0])}: {why}")
    if cx.deltas_ty is not None and cx.deltas_ty == cx.paged:
        if "container-summary" in cx.disabled:
            ok, why = True, "DISABLED container-summary: not checked"
        else:
            ok, why = check_container(cx)
        prods.append(("CONTAINER", "spaces::paged::PagedDeltas", "PASS" if ok else "FAIL",
                      f"PATTERN-CHECKED, not proved: {why}"))
        if not ok:
            reasons.append(f"container PagedDeltas: {why}")
    return cx, rows, prods, reasons, time.perf_counter() - t0


def main(argv):
    disabled = []
    args = list(argv)
    while "--disable" in args:
        i = args.index("--disable")
        if i + 1 >= len(args) or args[i + 1] not in DISABLES:
            sys.exit(f"--disable takes one of {', '.join(DISABLES)}")
        disabled.append(args[i + 1])
        del args[i:i + 2]
    cert = None
    if "--certificate-out" in args:
        i = args.index("--certificate-out")
        if i + 3 >= len(args) or args[i + 2] != "--arm":
            sys.exit("--certificate-out takes <file.tsv> --arm <name>")
        cert = (args[i + 1], args[i + 3])
        del args[i:i + 4]
        if disabled:
            sys.exit("--certificate-out refuses a run with --disable: a disabled rule certifies nothing")
    if len(args) != 1:
        sys.exit("usage: python3 -I census.py <file.llbc> "
                 "[--disable retain-closures|insert-provenance|producer-guard|restrict-receiver|container-summary] "
                 "[--certificate-out <file.tsv> --arm <name>]")
    gc.disable()  # the LLBC is millions of long-lived objects: cyclic GC only costs time
    with open(args[0]) as fh:
        llbc = json.load(fh)
    cx, rows, prods, reasons, secs = run(llbc, disabled)
    for r in rows + prods:
        print("\t".join(r))
    print("GAP cfg(test) writers are not in the library LLBC")
    for r in reasons:
        print("REASON\t" + r)
    print("VERDICT\t" + ("UNKNOWN" if reasons else "PROVED"))
    print(f"TIME\t{secs:.3f}")
    if cert is not None:
        write_certificate_rows(cx, rows, not reasons, *cert)


def fnv64(data):
    """FNV-1a 64 over bytes: the digest `ruff_charon` writes per file in `<crate>.files.tsv`."""
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def revision(cx):
    """The crate revision the census read: FNV-1a 64 over `path\\tfnv64\\n` for every file whose
    contents Charon kept, sorted by path; the same lines `ruff_charon` writes to
    `<crate>.files.tsv`, so the store can compute it from that file."""
    lines = sorted(f"{cx.files[i]}\t{fnv64(c):016x}\n" for i, c in cx.contents.items())
    return f"{fnv64(''.join(lines).encode()):016x}"


# The invariant every row certifies: this census checks that every stored delta is canonical
# (no all-zero slot word), the premise of KAF-1's delta comparison.
INVARIANT = "kaf1.canonical_delta"
CERT_SCHEMA = "#schema arm\tinvariant\twriter\tcallee\tsite\tholds\troute\trevision\tfile\tstart\tend"


def route_of(cx, callee, safe):
    """How the writer's SAFE verdict reaches the invariant (CausalEdge64 topology).

    DIRECT: the census read the write itself and needs no other fact (a removal, or a fresh
    std map). LEMMA: the verdict rests on a pattern-checked fact (the producers `between` /
    `restrict`, or the paged container summary), so the step between write and invariant is
    unproved. UNKNOWN: the census could not trace the write."""
    if not safe:
        return "UNKNOWN"
    if cx.deltas_ty is not None and cx.deltas_ty == cx.paged:
        return "LEMMA"
    if callee in ("remove", "clear", "<construct Table>") or callee in EMPTY_MAP_CTORS:
        return "DIRECT"
    return "LEMMA"


def check_certificate_out(path):
    """Refuse to append to an existing file of another format: its rows would sit under a
    header that does not describe them."""
    out = Path(path)
    if out.exists() and out.stat().st_size > 0:
        head = out.read_text().splitlines()[:2]
        if head != ["#version 3", CERT_SCHEMA]:
            sys.exit(f"--certificate-out: {path} is not a format-3 certificate file; write a new one")


def write_certificate_rows(cx, rows, proved, path, arm):
    """Append one row per writer site for `lance_graph_codegraph::certificate`. `holds` is
    true only when the writer is SAFE and the whole run PROVED: a SAFE writer in an arm whose
    producer or container check failed rests on a lemma that does not hold."""
    check_certificate_out(path)
    out = Path(path)
    new = not out.exists() or out.stat().st_size == 0
    if not new:
        held = {line.split("\t", 1)[0] for line in out.read_text().splitlines()
                if line and not line.startswith("#")}
        if arm in held:
            sys.exit(f"--certificate-out: {path} already holds arm {arm}; write it to a new file")
    rev = revision(cx)
    with out.open("a") as fh:
        if new:
            fh.write("#version 3\n" + CERT_SCHEMA + "\n")
        for r in rows:
            if r[0] != "WRITER":
                continue
            _, writer, callee, site, verdict, _reason = r
            safe = verdict == "SAFE" and proved
            # One row per writer function: a closure's site can sit in more than one.
            for span in sorted(cx.writer_spans.get(r[:5], ()), key=str):
                if span is None:
                    sys.exit(f"--certificate-out: no byte span for writer {writer} at {site}")
                fh.write("\t".join((arm, INVARIANT, writer, callee, site, "true" if safe else "false",
                                     route_of(cx, callee, safe), rev, *map(str, span))) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
