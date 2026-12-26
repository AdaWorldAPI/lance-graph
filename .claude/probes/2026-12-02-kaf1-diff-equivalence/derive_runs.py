# /// script
# requires-python = ">=3.10"
# ///
"""Derive the runs file of a census re-run from what `rerun.sh` measured.

    python3 -I derive_runs.py <results.tsv> <disabled-verdict>   # runs file on stdout, or exit 3
    python3 -I derive_runs.py --self-test

`results.tsv` holds one line per arm: `arm<TAB>census verdict<TAB>oracle log path`. Each rule is
its own function so each can be tested alone:

- `classify_oracle`: an oracle run *diverges* only when it failed and every panic is one of the
  oracle's two divergence assertions (`... diff says ...`, `diff must equal the row
  comparison`). Any other panic (an anti-vacuity assert, a setup `expect`) or a run without a
  test result is a broken oracle, never a divergence.
- `intervention`: a mutant intervened (UNKNOWN and diverging) AND the `container-summary`
  disable flipped B5 from UNKNOWN to PROVED while B5 still diverged.
- `departures`: every arm against its expected outcome. B0/B2/B4/B5 and the disable flip are
  preregistered (PREREGISTRATION.md); B6 was added after review and its expectation is
  recorded post hoc. A departure means the re-run found something new: no runs file is
  written, and the measured rows go to stderr for a person to read.

Because departures refuse the run, every written runs file has `oracle_agrees` true: the column
records that the gate held, not a fresh measurement of disagreement.
"""
import sys

ARMS = ("B0", "B2", "B4", "B5", "B6")
LANE = {"B0": 0, "B2": 1, "B4": 2, "B5": 3, "B6": 4}
PREREGISTERED = {"B0": True, "B2": True, "B4": True, "B5": True, "B6": False}
EXPECTED = {"B0": ("PROVED", "agrees"), "B2": ("UNKNOWN", "diverges"),
            "B4": ("UNKNOWN", "diverges"), "B5": ("UNKNOWN", "diverges"),
            "B6": ("UNKNOWN", "diverges")}
DIVERGENCE = ("diff says", "diff must equal the row comparison")


def classify_oracle(log):
    """'agrees', 'diverges' or 'broken' for one `cargo test --test kaf1_equiv` log."""
    lines = log.splitlines()
    panics = [lines[i + 1] if i + 1 < len(lines) else "" for i, ln in enumerate(lines)
              if " panicked at " in ln]
    if "test result: FAILED" in log:
        if panics and all(any(d in p for d in DIVERGENCE) for p in panics):
            return "diverges"
        return "broken"
    if "test result: ok" in log and not panics:
        return "agrees"
    return "broken"


def intervention(verdict, oracle, disabled):
    mutant_intervened = any(verdict[a] == "UNKNOWN" and oracle[a] == "diverges"
                            for a in ARMS if a != "B0")
    disable_flipped = (verdict["B5"] == "UNKNOWN" and disabled == "PROVED"
                       and oracle["B5"] == "diverges")
    return mutant_intervened and disable_flipped


def departures(verdict, oracle, disabled):
    out = []
    for a in ARMS:
        want = EXPECTED[a]
        if (verdict[a], oracle[a]) != want:
            kind = "preregistered" if PREREGISTERED[a] else "recorded post hoc"
            out.append(f"{a}: census {verdict[a]}, oracle {oracle[a]}; expected ({kind}) "
                       f"census {want[0]}, oracle {want[1]}")
    if disabled != "PROVED":
        out.append(f"B5 with container-summary disabled: census {disabled}; "
                   "expected (preregistered) PROVED")
    return out


def runs_rows(verdict, oracle, disabled):
    iv = intervention(verdict, oracle, disabled)
    rows = []
    for a in ARMS:
        agrees = (verdict[a], oracle[a]) in (("PROVED", "agrees"), ("UNKNOWN", "diverges"))
        rows.append("\t".join((a, "base" if a == "B0" else "mutant", str(LANE[a]),
                               str(PREREGISTERED[a]).lower(), str(agrees).lower(),
                               str(iv).lower())))
    return rows


HEAD = "#version 1\n#schema arm\tkind\tlane\tpreregistered\toracle_agrees\tintervention\n"


def main(argv):
    results, disabled = argv
    verdict, oracle = {}, {}
    for ln in open(results).read().splitlines():
        arm, v, log = ln.split("\t")
        verdict[arm] = v
        oracle[arm] = classify_oracle(open(log).read())
    if sorted(verdict) != sorted(ARMS):
        sys.exit(f"results name arms {sorted(verdict)}, expected {list(ARMS)}")
    broken = [a for a in ARMS if oracle[a] == "broken"]
    if broken:
        sys.exit(f"oracle broken (not a divergence) on {broken}: read the logs")
    dep = departures(verdict, oracle, disabled)
    if dep:
        print("DEPARTURE from the expected outcome; no runs file written:", file=sys.stderr)
        for d in dep:
            print("  " + d, file=sys.stderr)
        print("measured rows:", file=sys.stderr)
        for r in runs_rows(verdict, oracle, disabled):
            print("  " + r, file=sys.stderr)
        sys.exit(3)
    sys.stdout.write(HEAD + "".join(r + "\n" for r in runs_rows(verdict, oracle, disabled)))


def self_test():
    ok = 0

    def check(cond, what):
        nonlocal ok
        if not cond:
            sys.exit(f"self-test FAILED: {what}")
        ok += 1

    pan = "thread 't' (1) panicked at crates/x/tests/kaf1_equiv.rs:{}:5:\n{}\n"
    div = pan.format(112, "random writes: A vs B at address 2: row comparison says [], diff says [2]")
    div2 = pan.format(216, "assertion `left == right` failed: diff must equal the row comparison")
    vac = pan.format(167, "only 3 writes landed, 0 refused")
    check(classify_oracle("test result: ok. 1 passed") == "agrees", "a passing run agrees")
    check(classify_oracle(div + "test result: FAILED.") == "diverges", "divergence panic")
    check(classify_oracle(div2 + "test result: FAILED.") == "diverges", "diff-must-equal panic")
    check(classify_oracle(vac + "test result: FAILED.") == "broken", "anti-vacuity is not divergence")
    check(classify_oracle(div + vac + "test result: FAILED.") == "broken", "mixed panics are broken")
    check(classify_oracle("error[E0425]: cannot find value") == "broken", "no test result is broken")
    check(classify_oracle("test result: FAILED.") == "broken", "failure without a panic is broken")

    v = {"B0": "PROVED", "B2": "UNKNOWN", "B4": "UNKNOWN", "B5": "UNKNOWN", "B6": "UNKNOWN"}
    o = {"B0": "agrees", "B2": "diverges", "B4": "diverges", "B5": "diverges", "B6": "diverges"}
    check(intervention(v, o, "PROVED") is True, "the measured run set intervened")
    check(intervention(v, {**o, "B5": "agrees"}, "PROVED") is False,
          "B5 must itself diverge for the flip to count")
    check(intervention(v, o, "UNKNOWN") is False, "no flip, no intervention")
    no_mut = {a: ("diverges" if a == "B5" else "agrees") for a in ARMS}
    check(intervention({**v, "B2": "PROVED", "B4": "PROVED", "B6": "PROVED"},
                       {**no_mut, "B0": "agrees"}, "PROVED") is True,
          "B5 alone is a refused, diverging mutant")
    check(intervention({a: "PROVED" for a in ARMS}, o, "PROVED") is False,
          "no mutant refused, no intervention")

    check(departures(v, o, "PROVED") == [], "the expected outcome departs nowhere")
    d = departures({**v, "B2": "PROVED"}, {**o, "B2": "agrees"}, "PROVED")
    check(len(d) == 1 and d[0].startswith("B2:") and "(preregistered)" in d[0],
          "a mutant that passes is a preregistered departure")
    d = departures(v, {**o, "B6": "agrees"}, "PROVED")
    check(len(d) == 1 and "(recorded post hoc)" in d[0], "B6 is not called preregistered")
    check(len(departures(v, o, "UNKNOWN")) == 1, "a disable that does not flip departs")

    rows = runs_rows(v, o, "PROVED")
    check(rows[0] == "B0\tbase\t0\ttrue\ttrue\ttrue", "B0 row")
    check(rows[4] == "B6\tmutant\t4\tfalse\ttrue\ttrue", "B6 row: not preregistered")
    rows = runs_rows({**v, "B2": "PROVED"}, {**o, "B2": "diverges"}, "PROVED")
    check(rows[1] == "B2\tmutant\t1\ttrue\tfalse\ttrue", "disagreement is written as false")

    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    import census  # noqa: E402
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        old = f"{d}/old.tsv"
        open(old, "w").write("#version 2\n#schema arm\twriter\n")
        try:
            census.check_certificate_out(old)
            refused = False
        except SystemExit:
            refused = True
        check(refused, "a version-2 file is refused for appending")
        new = f"{d}/new.tsv"
        open(new, "w").write("#version 3\n" + census.CERT_SCHEMA + "\n")
        census.check_certificate_out(new)
        census.check_certificate_out(f"{d}/absent.tsv")
        ok += 1
    print(f"self-test: {ok} passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        main(sys.argv[1:])
