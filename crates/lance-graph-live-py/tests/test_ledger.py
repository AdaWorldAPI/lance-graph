"""The capability ledger may not claim more than a test or script shows."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[3]
LEDGER = ROOT / ".claude/knowledge/api-capability-ledger.md"
SHORT = {
    "live/": "crates/lance-graph-live-py/tests/",
    "intake/": "crates/lance-graph-intake/",
    "duck/": "crates/duckdb-selvec-compat/",
    "pg/": "crates/pg-parity-harness/",
    "sql/": "crates/lance-graph-sql-quack/",
    "wire/": "crates/lance-graph-pg-wire/",
}


def test_every_row_shows_what_it_claims():
    text = LEDGER.read_text(encoding="utf-8")
    table = text.split("|---|---|---|---|---|\n", 1)[1].split("\n\n", 1)[0]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines()]
    assert len(rows) > 10
    named = re.findall(r"`((?:live|intake|duck|pg|sql|wire)/[^`]+\.\w+)(?:::(\w+))?`", text)
    for path, name in named:
        short = next(s for s in SHORT if path.startswith(s))
        source = (ROOT / SHORT[short] / path.removeprefix(short)).read_text(encoding="utf-8")
        assert not name or f"def {name}(" in source or f"fn {name}(" in source, f"{path}::{name}"
    known = {path for path, _ in named}
    for what, _, judge, state, evidence in rows:
        shown = [p for p in known if f"`{p}" in evidence]
        assert state in ("agreed", "refused", "open"), what
        assert bool(judge) == (state == "agreed"), what
        assert bool(shown) == (state != "open"), what
