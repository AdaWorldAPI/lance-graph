"""Remove one safeguard at a time; each run must fail in exactly the named tests.
Usage: python3 -I red.py
"""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RED = {"disable-window": {"counts_equal_a_plain_loop", "a_late_event_revises_only_its_minute"},
       "disable-origin": {"gold_is_refused_as_input"},
       "disable-dedup": {"counts_equal_a_plain_loop"},
       "disable-unchanged": {"a_late_event_revises_only_its_minute", "rows_that_do_not_belong_are_refused"},
       "disable-shrunk": {"an_incomplete_read_is_refused"}}
bad = 0
for feature, tests in RED.items():
    r = subprocess.run(["cargo", "test", "--quiet", "--manifest-path", f"{HERE}/Cargo.toml", "--test", "window", "--features", feature,
                        # apart from the real build: this also builds the binary, without the safeguard
                        "--target-dir", f"{HERE}/target/red"],
                       capture_output=True, text=True)
    failed = set(re.findall(r"^test (\w+) \.\.\. FAILED|^    (\w+)$", r.stdout, re.M)); failed = {a or b for a, b in failed}
    ok = r.returncode != 0 and failed == tests
    bad += not ok
    print(("red as expected  " if ok else "NOT RED          ") + f"{feature}: {', '.join(sorted(failed)) or r.stderr[-300:]}")
sys.exit(bool(bad))
