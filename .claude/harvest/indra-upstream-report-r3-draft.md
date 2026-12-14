# DRAFT upstream report (not submitted): bound-condition order changes agent identity

> **Status: FINAL TEXT, PUBLICATION PENDING.** Destination: a new issue on
> `gyorilab/indra`. Nothing has been posted from this workspace; publication
> is pending until an actual upstream issue URL exists. The text below is
> limited to upstream behaviour and contains no AdaWorldAPI detail.
> Verified at `7ae3337dcae88baed918d7ae6af2ddc21f9946fa`, the commit of both
> `AdaWorldAPI/indra` (fork, `master`) and upstream `HEAD` (2026-12-14).
> The reproducer below was executed as written against that commit; its
> printed results were `False`, `False`, `2`, as annotated.
>
> Companion report: `.claude/harvest/indra-upstream-report-conversion-draft.md`
> (Conversion role-boundary collision). Crosswalk reference: R3 in
> `.claude/harvest/indra-polyfill-crosswalk.md` §8.4, case W16 in §8.2.

---

**Title:** Agent identity depends on the order of bound conditions when two partners share a name

**Description**

`Agent.state_matches_key()` (`indra/statements/agent.py`, around line 104) orders
bound conditions by the partner's `name` only:

```python
tuple((bc.agent.matches_key(), bc.is_bound)
      for bc in sorted(self.bound_conditions, key=lambda x: x.agent.name))
```

When an agent is bound to two partners with the same name but different
states (for example an unmodified and a phosphorylated MAP2K1), the sort key
ties, the stable sort keeps the input order, and the same agent gets two
different matches keys depending on how its bound conditions were listed.
Duplicate combination then keeps two copies of one statement.

**Minimal reproducer**

```python
from indra.statements import Agent, BoundCondition, ModCondition, Phosphorylation, Evidence
from indra.preassembler import Preassembler

mek = Agent('MAP2K1', db_refs={'HGNC': '6840'})
mek_p = Agent('MAP2K1', db_refs={'HGNC': '6840'},
              mods=[ModCondition('phosphorylation', 'S', '218')])

erk1 = Agent('MAPK1', db_refs={'HGNC': '6871'},
             bound_conditions=[BoundCondition(mek_p, True), BoundCondition(mek, True)])
erk2 = Agent('MAPK1', db_refs={'HGNC': '6871'},
             bound_conditions=[BoundCondition(mek, True), BoundCondition(mek_p, True)])

print(erk1.matches_key() == erk2.matches_key())   # False

s1 = Phosphorylation(None, erk1, evidence=[Evidence(source_api='test', text='one')])
s2 = Phosphorylation(None, erk2, evidence=[Evidence(source_api='test', text='two')])
print(s1.get_hash() == s2.get_hash())             # False
print(len(Preassembler(ontology=None).combine_duplicate_stmts([s1, s2])))  # 2
```

**Expected**

The same set of bound conditions gives one key regardless of list order, for
example by sorting on each condition's full key
(`(bc.agent.matches_key(), bc.is_bound)`) rather than on the partner name.
As with any key change, existing hashes of affected statements would change.

Verified at commit 7ae3337dcae88baed918d7ae6af2ddc21f9946fa (current master).
