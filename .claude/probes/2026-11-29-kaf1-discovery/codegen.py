"""KAF-1 code generation from the proof (F11).

The lift finds a comparison `B ^ Da  op  B ^ Db` whose sides share a base `B`,
and egglog proves `Xor(B, Da) = Xor(B, Db) <=> Da = Db`. This script turns
that proof into a source rewrite and prints it as Rust:

1. Take the candidate's base term and where the lift first made it: the
   frames on the call stack, each with the span of its call statement.
2. Frame 0 is the function holding the comparison (`diff`). Frame 1 is the
   function that both sides call (`read_ordinal`); the base enters it at one
   call statement (`self.base_row(ord)`).
3. Emit frame 1 again under the name `<fn>_delta`, with that call replaced by
   the XOR identity of its result type (`[0u8; 512]`), and frame 0 with its
   comparison calling `<fn>_delta` on both sides.

The proof licenses step 3 only under one premise it cannot state: the side
must be `B ^ D` with `D` independent of `B`. The lift's atoms are opaque, so
it cannot see that `RowDelta::apply(d, B)` is `B ^ apply(d, 0)`; the crate
test `generated_base_cancelled_diff_equals_row_diff` checks it by running
both forms. Usage:

    python3 codegen.py before.llbc            # print the generated Rust
    python3 codegen.py before.llbc --check FILE
        # exit 1 unless FILE contains the generated functions verbatim
"""

import json
import os
import sys

# run with `python3 -I`, which leaves the script's directory off sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lift  # noqa: E402


def span_data(sp):
    return sp["Untagged"]["data"] if sp else None


def text_at(files, sp):
    """The source text a span covers (lines 1-based, columns 0-based)."""
    d = span_data(sp)
    lines = files[d["file_id"]].splitlines(keepends=True)
    b, e = d["beg"], d["end"]
    if b["line"] == e["line"]:
        return lines[b["line"] - 1][b["col"] : e["col"]]
    out = [lines[b["line"] - 1][b["col"] :]]
    out += lines[b["line"] : e["line"] - 1]
    out.append(lines[e["line"] - 1][: e["col"]])
    return "".join(out)


def identity_of(ty):
    """The XOR identity of a result type, or None when there is none."""
    t = ty.get("Untagged", ty)
    if "Array" in t:
        elem, length = t["Array"][0], t["Array"][1]
        e = elem.get("Untagged", elem)
        n = length.get("Untagged", length)[0]["Integer"]["Unsigned"][1]
        if e.get("Scalar", {}).get("Integer", {}).get("Unsigned") == "U8":
            return f"[0u8; {n}]"
        return None
    if "Integer" in t.get("Scalar", {}):
        return "0"
    return None


def generate(llbc):
    t = llbc["translated"]
    files = {f["id"]: f["contents"] for f in t["files"] if f and "contents" in f}
    L = lift.Lifter(llbc)
    by_name = {n: L.decls[fid] for fid, n in L.names.items() if fid in L.decls}
    L.run(["::diff"])
    out = []
    seen = set()
    for fn, _op, base, _da, _db in L.candidates:
        if (fn, base) in seen:
            continue
        seen.add((fn, base))
        frames = L.origins.get(base)
        if not frames or len(frames) < 3:
            raise SystemExit(f"no origin for base {base}: {frames}")
        (cmp_fn, cmp_call), (side_fn, base_call), (base_fn, _) = frames[:3]
        side, cmp_decl = by_name[side_fn], by_name[cmp_fn]
        ident = identity_of(by_name[base_fn]["signature"]["output"])
        if ident is None:
            raise SystemExit(f"no XOR identity for the result of {base_fn}")
        short = side_fn.split("::")[-1]
        # frame 1, with the base call replaced by the identity
        src = text_at(files, side["item_meta"]["span"])
        call = text_at(files, base_call)
        assert src.count(call) == 1, (call, src)
        body = src.replace(call, f"{ident} /* B: {call} */", 1)
        assert body.count(f"fn {short}(") == 1, body
        body = body.replace(f"fn {short}(", f"fn {short}_delta(", 1)
        # frame 0, its comparison calling the delta form on both sides
        line = text_at(files, cmp_call)
        cmp_src = text_at(files, cmp_decl["item_meta"]["span"])
        stmt = next(ln for ln in cmp_src.splitlines() if line in ln)
        new_stmt = stmt.replace(f".{short}(", f".{short}_delta(")
        assert new_stmt.count(f".{short}_delta(") == 2, stmt
        cmp_short = cmp_fn.split("::")[-1]
        cmp_body = cmp_src.replace(stmt, new_stmt, 1).replace(
            f"fn {cmp_short}(", f"fn {cmp_short}_generated(", 1
        )
        out.append(
            f"// KAF-1 rewrite from the proof, candidate in {cmp_fn}\n"
            f"// base B = {base}\n"
            f"// premise (not proved here): {short}(h, o) = B ^ D(h, o), D independent of B\n"
            f"{body}\n\n{cmp_body}\n"
        )
    return "\n".join(out)


def normalise(s):
    return "\n".join(ln.strip() for ln in s.splitlines() if ln.strip())


if __name__ == "__main__":
    argv = sys.argv[1:]
    gen = generate(json.load(open(argv[0])))
    if "--check" in argv:
        target = open(argv[argv.index("--check") + 1]).read()
        # every generated function must appear in the target, ignoring
        # indentation; the comment header is not required
        code = "\n".join(ln for ln in gen.splitlines() if not ln.startswith("// "))
        if normalise(code) not in normalise(target):
            print("generated code not found in", argv[argv.index("--check") + 1])
            print(gen)
            sys.exit(1)
        print("generated code matches")
    else:
        print(gen)
