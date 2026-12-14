# DRAFT upstream report (not submitted): Conversion identity collision

> **Status: FINAL TEXT, PUBLICATION PENDING** (was: draft for operator
> review; the operator approved filing on 2026-12-14). Destination: a new issue
> on `gyorilab/indra` (public tracker). Nothing has been posted from this
> workspace; publication is pending until an actual upstream issue URL exists.
> Reproducer executed as written: `True`, `True`, `1`, `2`.
> Companion report: `.claude/harvest/indra-upstream-report-r3-draft.md`. The text below
> is limited to upstream behaviour and contains no AdaWorldAPI detail.
> Verified at gyorilab/indra `7ae3337dcae88baed918d7ae6af2ddc21f9946fa`,
> which is also current `master` (fetched 2026-12-14).
>
> **Existing reports checked:** the public issue and PR search for
> `Conversion` + `matches_key` / `obj_from` / `hash` / `duplicate` found
> issue #659 ("Matches keys (and hashes thereof) of some Conversion statements
> are not reproducible", closed 2020 as fixed, no linked change). It reports a
> recompiled hash differing from a stored one for one statement and names no
> role-boundary cause, so it is a different problem. No report of this
> collision was found in that search.

---

**Title:** `Conversion.matches_key` does not separate `obj_from` from `obj_to`, so different conversions get the same key and are merged as duplicates

**Description**

`Conversion.matches_key()` (`indra/statements/statements.py`, around line
2275) builds its key as

```python
keys = [stmt_type(self, True)]
keys += [self.subj.matches_key() if self.subj else None]
keys += [agent.matches_key() for agent in sorted_agents(self.obj_to)]
keys += [agent.matches_key() for agent in sorted_agents(self.obj_from)]
return mk_str(keys)
```

The `obj_to` and `obj_from` keys are concatenated into one list without
recording where one ends and the other begins. Two conversions that move an
agent from one side to the other therefore produce the same key whenever the
combined sequence is the same.

This happens before hashing: the two `matches_key()` strings are identical,
so `get_hash()` is equal too. It is not a probabilistic hash collision.

**Minimal reproducer**

```python
from indra.statements import Agent, Conversion, Evidence
from indra.preassembler import Preassembler

subj = Agent('MAP2K1', db_refs={'HGNC': '6840'})
b = Agent('MAPK1', db_refs={'HGNC': '6871'})
x = Agent('X', db_refs={'CHEBI': 'CHEBI:1'})

# Conversion(subj, obj_from, obj_to)
c1 = Conversion(subj, [b], [x], evidence=[Evidence(source_api='test', text='one')])
c2 = Conversion(subj, [], [b, x], evidence=[Evidence(source_api='test', text='two')])

print(c1.matches_key() == c2.matches_key())   # True
print(c1.get_hash() == c2.get_hash())         # True

uniq = Preassembler(ontology=None).combine_duplicate_stmts([c1, c2])
print(len(uniq))                              # 1: the two conversions are merged
print(len(uniq[0].evidence))                  # 2: their evidence is pooled
```

`c1` converts `MAPK1` into `X`; `c2` produces both `MAPK1` and `X` from
nothing. They are different statements, but they share a matches key, so
duplicate combination merges them and pools their evidence under whichever
statement is kept.

**Expected**

The key should keep the two roles distinct, for example by keeping each role's
keys as its own sub-list (or adding a separator or a length per role), so that
`obj_from` and `obj_to` cannot exchange members without changing the key.

Note that changing the key changes the hashes of existing `Conversion`
statements, so stored hashes would need a migration or a version note.

---

Reproduced with a minimal environment: the repository on `sys.path` plus
`networkx`, `tqdm`, `frozendict`, `requests` and `lxml`; `ontology=None` is
enough for `combine_duplicate_stmts`.

**Separate, not part of this report:**

- `BoundCondition.matches_key` stringifies the uncalled method
  `self.agent.matches_key`. Statement identity does not use it
  (`Agent.state_matches_key` calls `bc.agent.matches_key()` directly), so it
  does not cause the Conversion collision.
- `Agent.state_matches_key` sorts bound conditions by partner `name` only, so
  two bound partners with the same name but different states give an
  order-dependent key. It has its own report,
  `.claude/harvest/indra-upstream-report-r3-draft.md`: final text,
  publication pending.
