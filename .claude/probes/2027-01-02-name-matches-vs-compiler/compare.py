#!/usr/bin/env python3
"""Grade a source harvest's name-matched calls by a compiler harvest of the same files.

    compare.py <compiler store> <source store> <crate>... [--show KIND N]

Both stores are `<crate>.rows.tsv`. They are joined by place, never by symbol name:
a definition by file, `fn` name and overlapping span; a call by file and the bytes
of its line inside the caller. Each `CALLS_NAMED` row gets one grade:

  matched      the compiler resolves a call on that line to the same definition
  incorrect    it resolves a call of that name on that line, only to others
  ambiguous    a call of that name there is trait dispatch or not resolved
  unknown      it has no call of that name on that line (macro, const, not built)
  not-a-fn     the target is a type, not a function (`Point(1, 2)`)
  no-target    the target is outside the crate, or its definition was not compiled
  not-compiled the caller was not compiled (`#[cfg(test)]`, a feature that is off)

Precision is matched / (matched + incorrect). Recall is taken the other way: of the
compiler's calls from written functions to written functions of the crate, how many
have a matched row, once per call site and once per (caller, callee) pair.
"""
import re
import sys
from collections import Counter, defaultdict


def rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                p, s, o, g, file, a, b = line.rstrip("\n").split("\t")
                yield p, s, o, g, file, None if a == "-" else int(a), None if b == "-" else int(b)


def own(file, crate):
    """`file` from the crate's `src/` on. Charon records a workspace member's
    files from the workspace root, a standalone crate's from its own."""
    member = f"crates/{crate.replace('_', '-')}/"
    return file[len(member):] if file.startswith(member) else file


def last(symbol):
    return symbol.rsplit("::", 1)[-1]


def grade(compiler, source, crate, show):
    defs, by_name, calls, loose, synthetic = {}, defaultdict(list), defaultdict(list), defaultdict(list), set()
    for p, s, o, _, f, a, b in rows(f"{compiler}/{crate}.rows.tsv"):
        f = own(f, crate)
        if p == "DEFINES" and a is not None and "{closure}" not in s:
            defs[s] = (f, a, b)
            by_name[f, last(s)].append((a, b, s))
        elif p == "SYNTHETIC":
            synthetic.add(s)
        elif p == "CALLS_RESOLVED" and a is not None:
            calls[f].append((a, b, o))
        elif p in ("MAY_DISPATCH", "UNRESOLVED_CALL") and a is not None:
            loose[f].append((a, b, last(o.split(" via ")[0])))
    implements = defaultdict(set)
    for p, s, o, *_ in rows(f"{compiler}/{crate}.rows.tsv"):
        if p == "IMPLEMENTS":
            implements[s].add(o)

    label, place, named = {}, {}, []
    for p, s, o, g, f, a, b in rows(f"{source}/{crate}.rows.tsv"):
        f = f"src/{f}"
        if p == "LABEL":
            label[s] = o
        elif p == "DEFINES" and a is not None:
            place[s] = (f, a, b)
        elif p == "CALLS_NAMED" and a is not None:
            named.append((s, o, g, f, a, b))

    def compiled(s):
        """The one compiled definition at the source symbol's place."""
        m = re.fullmatch(r"\.?(\w+)\(\)", label.get(s, ""))
        if not m or s not in place:
            return None
        f, a, b = place[s]
        hit = [d for d in by_name[f, m[1]] if d[0] < b and a < d[1]]
        return min(hit, key=lambda d: d[1] - d[0])[2] if hit else None

    out, found = defaultdict(Counter), set()
    for s, o, g, f, a, b in named:
        caller, callee = compiled(s), compiled(o)
        tier = g.split("+", 1)[-1].split(":")[0]
        if caller is None:
            kind = "not-compiled"
        elif not label.get(o, "").endswith("()"):
            kind = "not-a-fn"
        elif callee is None:
            kind = "no-target"
        else:
            _, ca, cb = defs[caller]
            here = lambda c: c[0] < b and a < c[1] and ca <= c[0] < cb
            name = last(callee)
            at = [c for c in calls[f] if here(c)]
            if any(c[2] == callee for c in at):
                kind = "matched"
                found.update((c[0], c[1], callee, f) for c in at if c[2] == callee)
            elif any(last(c[2]) == name and c[2] in implements[callee] for c in at) or any(
                c[2] in (name, "dynamic") for c in loose[f] if here(c)
            ):
                kind = "ambiguous"
            elif any(last(c[2]) == name for c in at):
                kind = "incorrect"
            else:
                kind = "unknown"
        out[tier][kind] += 1
        if show and kind == show[0] and show[1] > 0:
            show[1] -= 1
            print(f"  {kind}: {s} -> {o} [{g}] {f}:{a}", *(f"\n      {c[2]}" for c in calls[f] if c[0] < b and a < c[1]))

    if not any(c[k] for c in out.values() for k in ("matched", "incorrect", "ambiguous", "unknown")):
        sys.exit(f"{crate}: no call could be placed in both stores; the paths do not meet")
    written = {d: defs[d] for d in defs if d not in synthetic}
    spans = defaultdict(list)
    for d, (f, a, b) in written.items():
        spans[f].append((a, b, d))

    def owner(f, at):
        """The innermost written function around a place (a closure's is its own)."""
        around = [x for x in spans[f] if x[0] <= at < x[1]]
        return min(around, key=lambda x: x[1] - x[0])[2] if around else None

    sites = {(a, b, o, f) for f, cs in calls.items() for a, b, o in cs if o in written and owner(f, a)}
    pairs = {(owner(f, a), o) for a, b, o, f in sites}
    seen = {(owner(f, a), o) for a, b, o, f in found & sites}
    return out, (len(found & sites), len(sites)), (len(seen), len(pairs))


def main(argv):
    show = None
    if "--show" in argv:
        i = argv.index("--show")
        show = [argv[i + 1], int(argv[i + 2])]
        del argv[i:i + 3]
    compiler, source, *crates = argv
    kinds = ["matched", "incorrect", "ambiguous", "unknown", "not-a-fn", "no-target", "not-compiled"]
    print("\t".join(["crate", "grade", "rows", *kinds, "precision"]))
    total, recall = defaultdict(Counter), {"sites": [0, 0], "pairs": [0, 0]}
    def line(name, tier, c):
        judged = c["matched"] + c["incorrect"]
        p = f"{c['matched'] / judged:.3f}" if judged else "-"
        print("\t".join([name, tier, str(sum(c.values())), *(str(c[k]) for k in kinds), p]))
    for crate in crates:
        out, sites, pairs = grade(compiler, source, crate, show)
        for tier, c in sorted(out.items()):
            line(crate, tier, c)
            total[tier].update(c)
        for what, (k, n) in (("sites", sites), ("pairs", pairs)):
            recall[what][0] += k
            recall[what][1] += n
            print(f"{crate}\trecall, {what}\t{k}/{n}\t{k / max(n, 1):.3f}")
    for tier, c in sorted(total.items()):
        line("ALL", tier, c)
    for what, (k, n) in recall.items():
        print(f"ALL\trecall, {what}\t{k}/{n}\t{k / max(n, 1):.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
