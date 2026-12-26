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
both forms.

A second rewrite is not licensed by the law at all. When every stored delta is
canonical (no all-zero slot word), `d -> apply(d, 0)` is injective, so the
comparison may compare the deltas themselves instead of the rows they build.
That rests on a fact about every writer of the store, which the KAF-1 writer
census establishes and the codegraph store holds as certificates. Those certificates
speak for one revision of the crate, so the generator computes the revision of the code in
the LLBC (as the census does) and the store refuses any other. With
`--licence`, the generator asks the store (the `licence` example of
the excluded `lance-graph-codegraph` crate) and emits `<fn>_canonical` and `<cmp>_licensed` only
when it answers LICENSED; a refusal emits nothing beyond the first rewrite.
Usage:

    python3 codegen.py before.llbc            # print the generated Rust
    python3 codegen.py before.llbc --licence STORE CENSUS_DIR NAME RUNG
        # also the canonical-delta rewrite, if the store licenses it at RUNG
    python3 codegen.py before.llbc [--licence ...] --check FILE
        # exit 1 unless FILE contains the generated functions verbatim
"""

import json
import os
import re
import subprocess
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


def fnv64(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def revision(llbc):
    """The revision of the code the LLBC holds, computed as the KAF-1 writer census
    computes it: FNV-1a 64 over the sorted `path\\tfnv64\\n` lines of every file whose
    contents Charon kept."""
    t = llbc["translated"]
    lines = sorted(
        f"{f['name'].get('Local') if isinstance(f['name'], dict) else f['name']}"
        f"\t{fnv64(f['contents'].encode()):016x}\n"
        for f in t["files"] if f.get("contents") is not None
    )
    return f"{fnv64(''.join(lines).encode()):016x}"


def licence(store, census, name, rung, rev):
    """Ask the codegraph store whether its certificates license rewriting the code of
    revision `rev`; they speak for the store's revision only."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    r = subprocess.run(
        ["cargo", "run", "-q", "--manifest-path", "crates/lance-graph-codegraph/Cargo.toml",
         "--example", "licence", "--",
         store, census, name, rung, rev],
        cwd=root, capture_output=True, text=True,
    )
    line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()
    if r.returncode == 0 and line.startswith("LICENSED "):
        return line, line
    if line.startswith("REFUSED "):
        return None, line
    sys.exit(f"licence: {line}")


def return_type(src):
    """The `-> T` of a function's source text, up to its body."""
    m = re.search(r"\)\s*->\s*(.+?)\s*\{", src, re.S)
    return m.group(1).strip() if m else None


def canonical(body, short, ident, by_name, side_fn, files):
    """The canonical-delta form of the base-cancelled function, or None when its
    result is not `E.map_or(base, |d| d.apply(&base))` over the identity."""
    m = re.search(
        r"let (\w+) = " + re.escape(ident) + r" /\*.*?\*/;\s*(.+?)\.map_or\(\1, \|(\w+)\| \3\.apply\(&\1\)\)\s*\}\s*$",
        body, re.S,
    )
    if not m:
        return None
    expr = m.group(2).strip()
    callee = re.match(r"self\.(\w+)\(", expr)
    if not callee:
        return None
    scope = side_fn.rsplit("::", 1)[0]
    decl = by_name.get(f"{scope}::{callee.group(1)}")
    ty = decl and return_type(text_at(files, decl["item_meta"]["span"]))
    old = return_type(body)
    if not ty or not old:
        return None
    head = body[: body.index("{") + 1].replace(f"fn {short}_delta(", f"fn {short}_canonical(", 1)
    head = head.replace(f"-> {old}", f"-> {ty}", 1)
    return f"{head}\n        {expr}\n    }}"


def generate(llbc, licensed=None):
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
        if licensed:
            canon = canonical(body, short, ident, by_name, side_fn, files)
            if canon is None:
                raise SystemExit(f"{short}_delta is not E.map_or(base, apply): no canonical form")
            lic_body = cmp_src.replace(stmt, stmt.replace(f".{short}(", f".{short}_canonical("), 1)
            lic_body = lic_body.replace(f"fn {cmp_short}(", f"fn {cmp_short}_licensed(", 1)
            out.append(
                f"// canonical-delta rewrite, licensed by the store: {licensed}\n"
                f"// d -> apply(d, 0) is injective on canonical deltas, so compare the deltas\n"
                f"{canon}\n\n{lic_body}\n"
            )
    return "\n".join(out)


def normalise(s):
    return "\n".join(ln.strip() for ln in s.splitlines() if ln.strip())


if __name__ == "__main__":
    argv = sys.argv[1:]
    llbc = json.load(open(argv[0]))
    lic = None
    if "--licence" in argv:
        k = argv.index("--licence")
        lic, said = licence(*argv[k + 1 : k + 5], revision(llbc))
        print(f"licence: {said}", file=sys.stderr)
    gen = generate(llbc, lic)
    if "--check" in argv:
        target = open(argv[argv.index("--check") + 1]).read()
        # every generated block must appear in the target, ignoring indentation;
        # blocks start at their `// ` header, which is not required
        blocks, cur = [], []
        for ln in gen.splitlines():
            if ln.startswith("// "):
                if cur:
                    blocks.append(cur)
                    cur = []
                continue
            cur.append(ln)
        blocks.append(cur)
        missing = [b for b in blocks if normalise("\n".join(b)) and normalise("\n".join(b)) not in normalise(target)]
        if missing:
            print("generated code not found in", argv[argv.index("--check") + 1])
            print(gen)
            sys.exit(1)
        print("generated code matches")
    else:
        print(gen)
