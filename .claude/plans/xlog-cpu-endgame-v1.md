# XLOG from GPU to CPU, everything: master plan v1 (D-XCPU)

**Status:** PLAN / DOCS ONLY. Nothing here is built.
**Extends:** `xlog-register-shape-v1.md` waves W4 (refused classes), W5 (CI convergence) and W6 (reactor swap). It replaces none of them.
**Cards:** `xlog-cpu-endgame-cards-v1.md`, one per slice. **Stage after it:** `xlog-holy-grail-stage-v1.md`.
**Read at:** lance-graph `9e32d315e`, xlog `b2e7ecc9`, Nucleoid `9747a7f`. Line numbers below are from those commits; an agent re-finds the symbol, never trusts the number.

DECISION: every XLOG crate runs on CPU and the CUDA crates are deleted at the end.
SCOPE: logic, epistemic, probability, SAT/MaxSAT, induction, world model, neural surface, Python and CLI.
BASIS: the owner's request of 2026-12-26 ("finalize the migration from GPU to CPU for everything").
REVISIT WHEN: D-XCPU-11A shows a model workload that CPU cannot serve at a usable speed.

## 1. Done means

1. `xlog run`, `prob`, `solve`, `explain`, `watch`, `repl` and `import pyxlog` work on a machine without an NVIDIA driver, and no crate in the build depends on `cudarc`.
2. Every row of the parity ledger (D-XCPU-0C) is `cpu-agrees`, or `removed` with a named decision. No row is `refused` or `unknown`.
3. The agreement was judged by an oracle that does not share the code under test.
4. No tree and no hash map is left (L10, gate G-R2).
5. `xlog-cuda`, its kernels and `xlog-cuda-tests` are gone, and no fallback path to them exists.
6. The CI convergence arms (D-XCPU-14) agree.

"It compiles without CUDA" is not done. `XLOG_NO_CUDA_CHECK=1` already gives that today.

## 2. Where we are (VERIFIED-IN-CODE unless marked)

| Fact | Consequence |
|---|---|
| Census over 451 program/head rows: 171 agree, 72 refused, 208 observed only (MEASURED, xlog-coverage-probe) | P1 and P2 close the 72, P7 the 202 epistemic rows among the 208 |
| `CubeExecutor` has no production caller; `run_deterministic` (`xlog-cli/src/main.rs`) builds a CUDA provider before it reads the program | P3 is a new host path, not a flag |
| `crates/xlog-cube` is excluded from the xlog workspace and **no xlog workflow names it** | its tests can break unseen; D-XCPU-0A is first |
| One tile, 256 distinct ids: `PlanRefusal::Domain`, and `CubeRefusal::Tiled` in three body terminals | P4 |
| `McProgram::evaluate_cpu` evaluates on the host but takes its samples from the GPU sampler | not a CPU path yet; D-XCPU-8B |
| Exact inference has a CPU evaluator (`kc/ddnnf.rs::eval_log_wmc`) and a CPU CNF encoder (`cnf.rs`), but the circuit **compiler** exists only as `gpu_d4` | D-XCPU-8A writes a compiler |
| MaxSAT's core engine is generic over `trait AssumptionSatOracle`; a pure-CPU DPLL implementation of it exists, in tests only | D-XCPU-9A: production CPU solver behind the same trait, the test one stays its oracle |
| `induce_exact_nary` has a host reference scorer (`nary_reference.rs`); soft scoring already runs on CPU (`score_soft_candidate_rules`) | P10 is small |
| `semantic_transition`, `tensor` and `qwen4_moe` kernels carry the trained models; there is a test-only `reference_cpu.rs` | P11 is the largest unknown and starts with a census |
| 210 of the 299 example programs are epistemic | P7 decides most of the visible parity |

## 3. Laws (a change that breaks one is wrong, however fast)

- **L1 One population.** The cube owns the rows. No second owned copy, no tuple rows, no tree or hash carrier (#2160, #2332, L10). Rows leave only through a named `materialize_*` builder.
- **L2 Presence travels with the lane.** Read through `borrow_all_present` (`.claude/knowledge/presence-stride.md`).
- **L3 Folds in nanoseconds, a batch in microseconds.** A millisecond in-fold result is a failed gate. Program compile, circuit compile, SAT search and training are cold or iterative: report them in µs, labelled "reported, not a gate".
- **L4 XLOG's meaning wins.** `count` is the number of **distinct full body bindings over deduplicated inputs**. Bag counts (`mults`) are our own extra mode and never answer an XLOG query.
- **L5 Refuse, never fall back.** An unsupported shape returns a typed refusal that names it. No silent switch to another engine, in either direction.
- **L6 SIMD only through `ndarray::simd`.**
- **L7 One implementation per behaviour.** A CPU version replaces the GPU one at its caller in the same change that flips that caller. The two live side by side only as oracle and subject, until D-XCPU-13.
- **L8 No constant weakened to make a test pass.** No test skipped, deleted, loosened or re-pinned without a `DECISION:` issue.
- **L9 A shader, not a table lookup.** A rule is a program bound once to lanes and run over whole planes. It never asks "is this key in the map?"; it reads the bit at the key's address. Shape of a read: #2160 (`identity[index].key : identity[index].value`, one ordinal, join last). Binding: #2332 (field position and basis digest, no string). Precedent for tests: #2345 (the `BTreeSet` witnesses are gone too). See §3.1.
- **L10 `BTreeMap`, `BTreeSet`, `HashMap` and `HashSet` are deprecated everywhere, 100 %.** Execution, registry, planning, intake, egress and oracles. No new use from now on; existing ones leave through phase R. "It is cold", "it is only the planner" and "it is only a test" are not reasons.
  DECISION: retire all of them in favour of register-contract addressing. SCOPE: lance-graph and xlog. BASIS: owner, 2026-12-26, with #2160, #2332 and #2345 as the reference. REVISIT WHEN: a card of phase R finds a use that §3.2 cannot express; that is a stop, not an exception.

### 3.1 The shader

| Graphics | Here | Rule |
|---|---|---|
| shader program | a planned body, or a word at `0xFFFF :: 0xF###` | planned once, no decision per row |
| bound textures | lent lanes and pair planes with their presence | `borrow_all_present`; checked once per binding |
| uniforms | bound constants, restriction masks, laws (`lane_law`) | read, never written, during a run |
| render target | answer plane or count lane | caller-owned, size fixed before the run |
| depth buffer | `full` | depth test: `next = next AND NOT full` |
| depth write | the fixpoint so far | `full = full OR next` |
| double buffering | `delta` and `next` | swap; never a clone |
| blending | union of two rules | OR of planes |
| occlusion query | `count` | how many samples passed: popcount. Independent variables multiply their popcounts, dependent ones add them |
| clear | start of a run | overwrite, do not reallocate |
| readback | `materialize_*` | last, once, only what was asked |

After the first use of a size a run makes **0 heap allocations**. A value that does not fit the reserved buffer is a typed refusal. The contract exists: `Scratch::for_program` in mask-risc ("execute never allocates") and planned memory in `lance-graph-tflite` (D-TFLP-MEM-1, 0 allocations per run). Reuse it; do not add an arena type per crate.

**Why.** Compute was never the shortage; the L1 cache was. A selection vector is a second stream on the heap whose length depends on the result: it is written, read back, and evicts the lanes it points into. A presence bit has the shape of the data: one bit per position, at the same ordinal, lent with the lane and consumed in the same pass. Nothing is written between selecting and folding ("fire and forget"), and the size is known before the run.

| | Selection vector (`u32` per hit) | Presence plane |
|---|---|---|
| 256 positions, all selected | 1,024 bytes | 32 bytes |
| size depends on | how many match | how many positions exist |
| smaller only when | fewer than 1 in 32 match | otherwise |

That last row is the limit of the idea. For few hits in a wide domain, dense words cost more than a short list. The answer there is not a list but presence one level up: a bit per block, and empty blocks are skipped (`WideRows` does this already).

**Budget.** What a run *writes* (targets, `full`, `next`, scratch) is stated in bytes per card and stays within 32 KiB for one tile. One 256 × 256 plane is 8 KiB. Lent planes are read only and are counted separately. A list of row positions between two folds is a selection vector whatever its name (`perm`, `rows`, `hits`, `Vec<usize>`), and is refused in review.

"Shader" names the execution shape only. Nothing here adds floats, scores or probabilities to a logical answer.

### 3.2 What replaces a tree or a hash map

| It was used as | Replacement | Address |
|---|---|---|
| set of ids, visited set, frontier | presence plane; membership is a bit test, union OR, difference AND-NOT | position in the bound map |
| id → value | value lane beside the key lane at one ordinal, with its presence plane | ordinal |
| id → value that follows a rule | no lane at all: `lane_law` | computed from the key |
| (id, id) → count | bit-sliced count planes | `x · n + y` |
| id → list of ids | the row of a pair plane | row `x` |
| k-column key | Cartesian law address | mixed radix, `CartesianLaw` |
| "in sorted order" | position order; ids are placed in the order wanted, once | rank |
| one-byte label → thing | array of 256 with a presence word group | the label |
| classid → entry | DR route: position to lane slot | `u16` position |
| name → id | codebook, resolved once at intake; afterwards only the position moves | sorted lane, then rank |
| version history of a key | append-only lane with a version lane; "latest at `v`" is a masked fold | ordinal |
| memo by content | fixed table addressed by the state's own masks; compare the full key, overwrite the older entry (a z-buffer slot) | the masks |

**A sorted list searched by key is not a replacement.** It is the same lookup in another container. The three references say what is: #2160 (`identity[i].key : identity[i].value` at one ordinal; a value that follows from its key is a law and is not stored; the join is last), #2332 (a lane is bound by field position under a checked basis digest, never by a string) and #2345 (tests and oracles read lanes in place too).

A search happens at most once per id, while it is placed. If a use fits no row of this table, stop and post it (§4.3); do not invent a thirteenth.

## 4. Working without supervision

### 4.1 The loop

1. Take the first card in §6 whose dependencies are merged and that no open PR claims. Read `gh api repos/AdaWorldAPI/{lance-graph,xlog}/pulls?state=open` first.
2. Fetch and restart the branch from the current default branch. Record both SHAs in the PR body.
3. Read every file the card lists, in full. Re-verify the card's "today" line. If it no longer holds, correct the card in the same PR and go on; if the goal already ships, close the card with the SHA.
4. Write the test first and see it fail for the reason the card states.
5. Implement. Run the card's gate. Commit. Then run the card's disable runs and restore with `git checkout`.
6. Update the ledger, `STATUS_BOARD.md` and the generated indexes. Open a draft PR using §7.
7. Handle CI and review findings on that PR: reproduce, fix, push. Then return to step 1.

### 4.2 Decide alone (no question needed)

| Situation | Default |
|---|---|
| Two implementations both satisfy the card | the one with fewer new public items; if equal, the one that reuses an existing terminal |
| A name, a file location, a test layout | follow the neighbouring file |
| CPU and GPU rounding differ on floats | compare with the tolerance in §5; integers and sets must match exactly |
| GPU result order differs | compare as sets, except for `print` order in the CLI, which is normalised by sorting on both sides |
| A review comment is right | fix it. If it is wrong, answer with the source line that shows it |
| CI fails for a reason outside the diff | prove it on the base commit, note it in the PR, continue with an independent card |
| Another PR conflicts | merge the default branch in, regenerate the generated files, never hand-merge them |
| The card's estimate of size was wrong | split it, keep the id and add a suffix (`-1`, `-2`) |

### 4.3 Stop and ask (finish independent cards meanwhile)

1. XLOG's documented meaning and the GPU's result disagree. Never pick one silently.
2. A card would need a change to a law, to `ENGINEERING.md`, or to another session's area (§4.4).
3. A new external dependency.
4. Removing a user-visible feature, flag or Python name.
5. The same gate failed after three different fixes.
6. Merging, until the owner has answered §8 question 1.
7. Anything in P11 beyond its census.

A stop is one `BLOCKED: …` issue in `P-EXO-10` with: card, the exact conflict, evidence as `repo@SHA:path:line`, the options, and the default that will be taken if nobody objects. Silence is not approval for items 2, 4 and 6.

### 4.4 Not ours

| Area | Owner |
|---|---|
| body composition, causal folds, Pearl (`tests/virtual_*`, `tests/causal_*`, `planner/pearl`) | the `ccr-884ab054` session |
| flow, `BatchWriter`, `cast_on_behalf`, the single Lance write path | EXO-644, EXO-574 |
| INDRA probes (`tests/indra_*`) | EXO-616 |
| Codegraph and its lending | EXO-50 |

`cube/body.rs` is shared with the first row: before editing it, look for an open PR touching it, and keep every existing test in `lance-graph-xlog/tests` unchanged.

### 4.5 Never

- Edit `.cu` kernels, tune GPU code, or add a CUDA feature.
- Port sorted tries, hash-join caches, GPU publication or device allocators. They solve a GPU problem.
- Add a second relation store, scheduler, event bus, writer or registry.
- Use `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet` or `entry(..)` anywhere (L10), or a growing `Vec` between the first fold and the last (L9).
- Build an "interpreter" that decodes rows to answer a query, except inside an oracle crate or test.
- Report a green run without the number of tests or rows it judged.
- Call a row agreeing when both answers are empty. That is `empty-only` and does not count.
- Add footers or generated-by trailers to xlog commits (its `AGENTS.md`).

## 5. How agreement is judged

| Kind | Rule |
|---|---|
| sets, integers, symbols, booleans | exact |
| `F64` results | relative 1e-9 or absolute 1e-12, whichever is larger |
| `F32` results | relative 1e-5 or absolute 1e-7 |
| probability, exact | relative 1e-9 in log space |
| probability, Monte Carlo | same random stream: exact sample counts. Different stream: the exact value lies in the reported interval on at least 95 % of 200 fixed seeds |
| SAT/UNSAT | a model is checked against the clauses; UNSAT against a second solver or a checked proof |
| gradients | central differences in `f64`, relative 1e-4 |

A difference beyond the tolerance is a finding, never a reason to widen it.

**Oracles.** An oracle may not call the code under test, and it states what it shares. Available: `xlog-coverage-probe` naive and Datafrog arms; `xlog-logic/src/hypergraph/{reference,fixpoint,typed}.rs`; `xlog-logic/src/arithmetic_eval.rs`; `run_generate_propagate_test` for epistemic candidates; `ddnnf.rs`; the test DPLL; `nary_reference.rs`; `reference_cpu.rs`. There is no GPU here, so a recorded GPU answer may be used only if it is committed in the repository with its provenance.

**Every gate has four parts:** a non-empty agreement case; a refusal case; a disable run that turns the test red (committed first, and the patch asserted to have applied); a count of what was judged.

## 6. Order

Size: S = one sitting, M = one PR with several commits, L = must be split before starting.

| Phase | Cards | Repo | Needs | Size |
|---|---|---|---|---|
| **P0 ground** | 0A cube crate in CI · 0B standards text · 0C parity ledger · 0D census oracle for arithmetic | xlog, xlog, xlog, lance-graph | none | S S M M |
| **R retirement** | R0 census and ratchet · R1 cube · R2 `xlog-cube` · R3 dt64 registry and maps · R4 XLOG front end · R5 crates that move in P7–P12 · R6 the other lance-graph crates · R7 oracles and probes | both | R0 first; R1 = 1J, R2 = 2I + 4C; the rest beside their phase | M M L L L L L M |
| **P1 cube terminals** | **1G caller-owned buffers first** · 1A body plan `2^k` · 1H count planes · 1I edge changes in place · 1B grouped count · 1C grouped value folds · 1D bound guard with free restriction · 1E keep planes when no bit flips · 1F lent plane as operand · 1J wide change without trees | lance-graph | 1G before the rest | M S M M M M M S M M |
| **P2 admission** | 2A one-column and zero-column reads · 2B three-column atoms · 2C negation in bodies · 2D grouped count · 2E projected wide heads · 2F typed filters · 2G `is` expressions · 2H sum/min/max/logsumexp · 2I recursion without row sets | xlog | matching P1 card | S M M S S M M M L |
| **P3 product** | 3A typed host intake and result · 3B CPU `run` · 3C example parity | xlog | 2A–2D | M M M |
| **P4 scale** | 4A bodies across tiles · 4B recursion across tiles · 4C packed egress · 4D recursion over wide heads | both | 1A, 1B | L L M L |
| **P5 demand** | 5A bound non-recursive aggregate · 5B reach from both ends · 5C counting limit | both | 1B, 2D | M S M |
| **P6 change** | 6A which components are affected · 6B delete and rederive · 6C recount only touched groups · 6D preview | both | 1E, 2C | S L M M |
| **P7 epistemic** | 7A reduction probe · 7B ordinary route · 7C world views · 7D negation cycles and G91 | both, xlog | 7A none; rest P2 | S M L L |
| **P8 probability** | 8A exact circuits · 8B sampler · 8C gradients · 8D evidence adapter | xlog | 3A | L M M M |
| **P9 solving** | 9A CPU CDCL · 9B MaxSAT and validation callers · 9C proofs | xlog | 0C | L M S |
| **P10 induction** | 10A exact coverage · 10B n-ary · 10C soft scoring without provider | xlog | 1B | M S S |
| **P11 models** | 11A census and decision · 11B tensor operations · 11C decoder forward · 11D training · 11E Qwen4 · 11F semantic transition | xlog | 11A gates the rest | M L L L L L |
| **P12 surfaces** | 12A Python logic · 12B Python probability, solve, induce · 12C DLPack on CPU · 12D CLI `prob` and `solve` | xlog | P3, P8, P9, P10 | M M M S |
| **P13 removal** | 13A flip defaults · 13B delete CUDA · 13C test disposition | xlog | ledger clean | S L M |
| **P14 convergence** | 14A Ascent and Crepe arms · 14B certified rewrites with egglog · 14C DialEgg | lance-graph | P2 | M M M |

Independent lanes that can run at the same time without touching the same files: `P1→P2→P3`, `7A`, `9A`, `8A/8B`, `10B/10C`, `11A`, `14A`. Never two agents in `cube/body.rs`, `cube.rs`, or `xlog-cube/src/lib.rs`.

**Gates between phases**

- **G-A** (after P2): the 14 refused rows that have an oracle and a non-empty answer are agreed, the census shows at least 185 agreeing, and nothing that agreed before regressed.
- **G-B** (after P3): the 48 `examples/xlog` and 21 `examples/language-completeness` programs are each `cpu-agrees` or typed-refused with a card id.
- **G-C** (after P4–P6): a program with more than 256 ids, recursion and deletes agrees with the naive oracle.
- **G-D** (after P7–P10): no ledger row outside P11/P12 is refused.
- **G-R1** (before P13B): the R0 census is 0 for trees and hash maps in both repositories, not counting the files 13B deletes. 13B's own file list is the exclusion list; a file on it that survives 13B fails G-R2.
- **G-R2** (after P13B): the census is 0 with no exclusion.
- **G-E** (before P13B): the owner has seen the ledger and said so in writing.

## 7. Texts to copy

**Worker brief (Sonnet drafts, the orchestrator runs everything):**

```
Card: D-XCPU-<id>. Repo and base SHA: <…>. You own exactly these files: <…>.
Read in full first: <files from the card>.
Do: <steps from the card, verbatim>.
Do not run cargo or git. Do not touch other files. Do not add a public item the card does not name.
Never weaken, skip or re-pin a test. Never decode rows to answer a query.
If the source contradicts the card, stop and report the line; do not work around it.
Report: files changed, each test added and the input that would make it fail, anything unclear.
Do not say it compiles or passes; you did not run it.
```

Haiku cards need all four fields of their template: unit, **caller space (or `none`)**, output path, item kinds. A brief without the second is refused.

**PR body:** card id · base SHAs · what an agent or user can do now that they could not before · rows judged and result (before → after) · disable runs with the failing test's name · what is still refused · timing in ns/µs, or "none taken".

**Commands:** one crate at a time, `env -u RUSTFLAGS CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 cargo test --manifest-path crates/<crate>/Cargo.toml`. In xlog add `XLOG_NO_CUDA_CHECK=1` and `--locked` for workspace crates.

## 8. Open for the owner

1. **Merging.** Earlier instruction for this line of work: "PR merge when green repeat". The standing rule and the EXO-584..587 issues: no merge without approval. Default until answered: draft PRs, no merge.
2. **`ENGINEERING.md`.** Answered 2026-12-26: "everything CPU, nothing stays GPU (we have simd wgpu wasm webgl webgpu, no cuda whatsoever)". 0B writes it down (xlog #33).
3. **Models (P11).** Partly answered by the same ruling: no CUDA, so CPU with SIMD first and `wgpu` / WebGPU where a graphics device is worth it. Still open: whether the crates stay in XLOG. 11A brings the numbers.

## 9. Ledger of this plan

Progress lives in `STATUS_BOARD.md` under D-XCPU, in the ledger file (0C) and nowhere else. This file changes only when a law, the order or a stop rule changes.
