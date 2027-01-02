# How often a name-matched call is right

**Question.** Graphify binds calls by name and local types. How many of its `CALLS_NAMED` rows does
the compiler confirm, and how many of the compiler's calls does it see?

**Setup.** Eight crates of this repository at `74bb3e03` (library target, default features), harvested
twice from the same files:

- compiler: Charon `c69e231` (nightly-2026-09-17), then `ruff_charon import` (ruff `b8050c0`), no
  residuals in any crate;
- source: `graphify export codegraph crates/<crate>/src` (graphify 0.9.140).

`compare.py` joins them by place in the file, never by symbol name; its head defines each grade.

**Answer.**

- Of the calls the compiler can judge, 94 % are right: 1,550 matched, 100 wrong.
- Of the calling pairs the compiler sees between functions of one crate, 62 % have a matched row. An
  absent row in a source store is therefore weak evidence that nobody calls something.
- The grade does not separate right from wrong: 98 of the 100 wrong rows are `EXTRACTED`.
- In all wrong rows read, a method call was bound by its name alone: `self.index.get(..)` to
  the crate's own `get`, where the compiler has `HashMap::get`.
- A call through a trait is bound to one implementation and graded `EXTRACTED` too: the 14 `ambiguous`
  rows, 8 through a generic bound, 5 through `dyn`, 1 on a line with both.

**Limits.** Half of the source rows (2,058 of 3,764) come from callers the compiler did not build here,
mostly tests, and are not judged. One language, one author's code, calls inside a crate only.
`unknown` holds 11 rows; those read are local closures with a method's name.

```text
crate	grade	rows	matched	incorrect	ambiguous	unknown	not-a-fn	no-target	not-compiled	precision
deepnsm_v2	EXTRACTED	758	172	8	0	0	0	0	578	0.956
deepnsm_v2	INFERRED	101	5	0	0	2	0	0	94	1.000
deepnsm_v2	recall, sites	184/359	0.513
deepnsm_v2	recall, pairs	173/294	0.588
lance_graph_arm_discovery	EXTRACTED	127	28	0	4	0	0	0	95	1.000
lance_graph_arm_discovery	INFERRED	13	4	0	0	0	0	0	9	1.000
lance_graph_arm_discovery	recall, sites	34/75	0.453
lance_graph_arm_discovery	recall, pairs	32/60	0.533
lance_graph_codegraph	EXTRACTED	430	274	23	6	0	0	0	127	0.923
lance_graph_codegraph	INFERRED	36	1	2	0	0	0	0	33	0.333
lance_graph_codegraph	recall, sites	281/634	0.443
lance_graph_codegraph	recall, pairs	275/501	0.549
lance_graph_dt64	EXTRACTED	229	180	26	0	1	0	17	5	0.874
lance_graph_dt64	INFERRED	21	20	0	0	0	0	0	1	1.000
lance_graph_dt64	recall, sites	207/450	0.460
lance_graph_dt64	recall, pairs	182/376	0.484
lance_graph_mask_risc	EXTRACTED	315	186	4	0	5	0	1	119	0.979
lance_graph_mask_risc	INFERRED	47	10	0	0	0	0	0	37	1.000
lance_graph_mask_risc	recall, sites	199/597	0.333
lance_graph_mask_risc	recall, pairs	174/249	0.699
lance_graph_quack	EXTRACTED	457	106	0	1	0	4	8	338	1.000
lance_graph_quack	INFERRED	63	0	0	0	0	0	0	63	-
lance_graph_quack	recall, sites	107/250	0.428
lance_graph_quack	recall, pairs	106/214	0.495
lance_graph_thought_git	EXTRACTED	449	104	6	0	0	0	1	338	0.945
lance_graph_thought_git	INFERRED	47	0	0	0	0	0	0	47	-
lance_graph_thought_git	recall, sites	111/194	0.572
lance_graph_thought_git	recall, pairs	104/171	0.608
lance_graph_xlog	EXTRACTED	640	443	31	3	0	0	0	163	0.935
lance_graph_xlog	INFERRED	31	17	0	0	3	0	0	11	1.000
lance_graph_xlog	recall, sites	463/669	0.692
lance_graph_xlog	recall, pairs	459/581	0.790
ALL	EXTRACTED	3405	1493	98	14	6	4	27	1763	0.938
ALL	INFERRED	359	57	2	0	5	0	0	295	0.966
ALL	recall, sites	1586/3228	0.491
ALL	recall, pairs	1505/2446	0.615
```

**Again.** With `charon`, `ruff_charon` and graphify on the path, per crate:

```sh
(cd crates/$c && charon cargo --no-dedup-serialized-ast --hide-marker-traits \
   --dest-file $T/$n.llbc -- --lib --ignore-rust-version)
ruff_charon import $T/compiler $T/$n.llbc $n
graphify export codegraph crates/$c/src --out $T/source --name $n
python3 .claude/probes/2027-01-02-name-matches-vs-compiler/compare.py $T/compiler $T/source $n --show incorrect 20
```
