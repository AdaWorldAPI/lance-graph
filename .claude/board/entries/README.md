# Board entries — one file per finding


> **GENERATED — do not hand-edit the table's structure.**
> `python3 .claude/tools/entries_index.py --write`
>
> Each entry is `YYYY-MM-DD-<entry-id>.md`, carrying the entry **verbatim**.
> This table is the index; the files are the content. A row whose file does
> not resolve is a broken reference — that is the falsifier, and it is why
> the index and the content are separate objects.
>
> The `finding` cell is the ONE hand-curated column: it is carried forward
> verbatim on every regeneration, because the entry files do not share a
> heading shape and it cannot be derived. Edit it freely. `date`, `id`,
> `file`, the ordering and the counts are derived and will be overwritten.
>
> **Never `… > README.md`.** This file is an INPUT to its own generator, so
> a shell redirect truncates it before the script reads it and every curated
> `finding` is lost. Use `--write`, which reads first and refuses to drop
> curated cells.

**Falsifiers** — now executed by CI (`entries_index.py --check`), not just
described here: (1) every index row's file resolves, (2) every file has an
index row, (3) no duplicate entry id. Checks 1 and 2 are deliberately
opposite directions; the stranding this convention prevents shows up in
exactly one of them, never both.

857 entries, 2026-08-06 .. 2026-12-29.

| date | entry id | finding | file |
|---|---|---|---|
| 2026-12-29 | `E-SQL-TEXT-INTO-QUACK` | SQL text over a live table becomes a Quack draft; what it answers, PostgreSQL answers the same, also for damaged texts and every key word; the rest is refused by name | [2026-12-29-sql-text-into-quack.md](2026-12-29-sql-text-into-quack.md) |
| 2026-12-29 | `E-O2-CLOSED-WINDOW-1` | a closed hour goes from OpenObserve to lanes and back; the result cache hides late events | [2026-12-29-openobserve-closed-window-loop.md](2026-12-29-openobserve-closed-window-loop.md) |
| 2026-12-29 | `onnx-contributed-operators` |  | [2026-12-29-onnx-contributed-operators.md](2026-12-29-onnx-contributed-operators.md) |
| 2026-12-29 | `E-ONE-BOUND-PREDICATE` | One bound predicate on a live table answers rows, counts and counts per group; a count folds straight to its number. 1,868 of 1,904 generated cases equal PostgreSQL, none differ, and only nine named features are refused. | [2026-12-29-one-bound-predicate.md](2026-12-29-one-bound-predicate.md) |
| 2026-12-29 | `E-LIVE-LANES-FROM-PYTHON` | PostgreSQL, DuckDB, DataFusion, NumPy and PyTorch agree with a live table's bound predicate; all but PostgreSQL read its own lanes | [2026-12-29-live-lanes-from-python.md](2026-12-29-live-lanes-from-python.md) |
| 2026-12-29 | `indra-polyfill-p09-signed-paths` |  | [2026-12-29-indra-polyfill-p09-signed-paths.md](2026-12-29-indra-polyfill-p09-signed-paths.md) |
| 2026-12-29 | `holograph-origin-and-licence` |  | [2026-12-29-holograph-origin-and-licence.md](2026-12-29-holograph-origin-and-licence.md) |
| 2026-12-29 | `D-XHG-2` |  | [2026-12-29-evidence-call.md](2026-12-29-evidence-call.md) |
| 2026-12-29 | `E-EVENT-ROWS-PARITY` | generated queries over a live table agree with PostgreSQL, DuckDB, DataFusion and OpenObserve; what Quack refuses is listed | [2026-12-29-event-rows-parity-harness.md](2026-12-29-event-rows-parity-harness.md) |
| 2026-12-29 | `E-COUNT-BY-EVENT-ROWS` | a semijoin counted per user is one filter pass over the event rows; ten queries agree with PostgreSQL and OpenObserve | [2026-12-29-count-by-over-event-rows.md](2026-12-29-count-by-over-event-rows.md) |
| 2026-12-27 | `xlog-typed-filters` |  | [2026-12-27-xlog-typed-filters.md](2026-12-27-xlog-typed-filters.md) |
| 2026-12-27 | `xlog-computed-and-aggregated` |  | [2026-12-27-xlog-computed-and-aggregated.md](2026-12-27-xlog-computed-and-aggregated.md) |
| 2026-12-27 | `D-64K-RERUN-0` |  | [2026-12-27-64k-mailboxes-think-concurrently-rerun.md](2026-12-27-64k-mailboxes-think-concurrently-rerun.md) |
| 2026-12-26 | `xlog-wide-atoms` |  | [2026-12-26-xlog-wide-atoms.md](2026-12-26-xlog-wide-atoms.md) |
| 2026-12-26 | `xlog-one-and-zero-column-heads` |  | [2026-12-26-xlog-one-and-zero-column-heads.md](2026-12-26-xlog-one-and-zero-column-heads.md) |
| 2026-12-26 | `xlog-cube-late-bind-lost-on-commit` |  | [2026-12-26-xlog-cube-late-bind-lost-on-commit.md](2026-12-26-xlog-cube-late-bind-lost-on-commit.md) |
| 2026-12-26 | `D-CAUSE-3` |  | [2026-12-26-where-to-start-looking-for-a-mistake.md](2026-12-26-where-to-start-looking-for-a-mistake.md) |
| 2026-12-26 | `D-W0-RESIDENT-0` |  | [2026-12-26-w0-stays-resident.md](2026-12-26-w0-stays-resident.md) |
| 2026-12-26 | `D-AUTO-REPLAY-0` |  | [2026-12-26-the-board-replays-by-itself.md](2026-12-26-the-board-replays-by-itself.md) |
| 2026-12-26 | `D-PEARL-LIFECYCLE-1` |  | [2026-12-26-pearl-dehydrate.md](2026-12-26-pearl-dehydrate.md) |
| 2026-12-26 | `onnx-row-folds-and-exact-matmul` |  | [2026-12-26-onnx-row-folds-and-exact-matmul.md](2026-12-26-onnx-row-folds-and-exact-matmul.md) |
| 2026-12-26 | `onnx-gemm-keeps-every-product-bit` |  | [2026-12-26-onnx-gemm-keeps-every-product-bit.md](2026-12-26-onnx-gemm-keeps-every-product-bit.md) |
| 2026-12-26 | `onnx-elementwise-reduction-shape` |  | [2026-12-26-onnx-elementwise-reduction-shape.md](2026-12-26-onnx-elementwise-reduction-shape.md) |
| 2026-12-26 | `onnx-einsum` |  | [2026-12-26-onnx-einsum.md](2026-12-26-onnx-einsum.md) |
| 2026-12-26 | `D-CDF-2D` |  | [2026-12-26-later-patterns-joined-wrong.md](2026-12-26-later-patterns-joined-wrong.md) |
| 2026-12-26 | `kaf1-census-rerun-invariant-column` |  | [2026-12-26-kaf1-census-rerun-invariant-column.md](2026-12-26-kaf1-census-rerun-invariant-column.md) |
| 2026-12-26 | `D-PEARL-LIFECYCLE-2` |  | [2026-12-26-evidence-names-its-relation.md](2026-12-26-evidence-names-its-relation.md) |
| 2026-12-25 | `D-VCOMP-0` |  | [2026-12-25-virtual-composition-is-the-body-recipe.md](2026-12-25-virtual-composition-is-the-body-recipe.md) |
| 2026-12-25 | `D-VCOMP-1` |  | [2026-12-25-virtual-before-the-first-join.md](2026-12-25-virtual-before-the-first-join.md) |
| 2026-12-25 | `D-TIE-RULE-0` |  | [2026-12-25-tie-rule-as-code.md](2026-12-25-tie-rule-as-code.md) |
| 2026-12-25 | `D-CAUSE-0` |  | [2026-12-25-store-the-causes-rebuild-the-consequences.md](2026-12-25-store-the-causes-rebuild-the-consequences.md) |
| 2026-12-25 | `D-SQUASH-LANES-0` |  | [2026-12-25-squash-between-lanes.md](2026-12-25-squash-between-lanes.md) |
| 2026-12-25 | `D-CAUSE-2` |  | [2026-12-25-origins-of-a-fold-are-the-evidence-stamp.md](2026-12-25-origins-of-a-fold-are-the-evidence-stamp.md) |
| 2026-12-25 | `kaf1-store-licensed-rewrite` |  | [2026-12-25-kaf1-store-licensed-rewrite.md](2026-12-25-kaf1-store-licensed-rewrite.md) |
| 2026-12-25 | `dir-sim-lab-role-origins` |  | [2026-12-25-dir-sim-lab-role-origins.md](2026-12-25-dir-sim-lab-role-origins.md) |
| 2026-12-25 | `dir-sim-lab-drift-residual` |  | [2026-12-25-dir-sim-lab-drift-residual.md](2026-12-25-dir-sim-lab-drift-residual.md) |
| 2026-12-25 | `dir-sim-lab-derivable-groups` |  | [2026-12-25-dir-sim-lab-derivable-groups.md](2026-12-25-dir-sim-lab-derivable-groups.md) |
| 2026-12-25 | `D-DEEPNSM-BUF-0` |  | [2026-12-25-deepnsm-normalise-buffer.md](2026-12-25-deepnsm-normalise-buffer.md) |
| 2026-12-25 | `D-VCOMP-2` |  | [2026-12-25-composition-called-through-a-registered-method.md](2026-12-25-composition-called-through-a-registered-method.md) |
| 2026-12-25 | `D-CAUSE-1` |  | [2026-12-25-causes-as-causaledge64.md](2026-12-25-causes-as-causaledge64.md) |
| 2026-12-25 | `D-CAUSE-NAL-0` |  | [2026-12-25-causal-origins-as-evidence-stamps.md](2026-12-25-causal-origins-as-evidence-stamps.md) |
| 2026-12-24 | `weather-gold-and-voltage-term` |  | [2026-12-24-weather-gold-and-voltage-term.md](2026-12-24-weather-gold-and-voltage-term.md) |
| 2026-12-24 | `two-lane-compare` |  | [2026-12-24-two-lane-compare.md](2026-12-24-two-lane-compare.md) |
| 2026-12-24 | `D-TFLP-MEM-1` |  | [2026-12-24-tflite-planned-memory.md](2026-12-24-tflite-planned-memory.md) |
| 2026-12-24 | `D-PEARL-LIFECYCLE-0` |  | [2026-12-24-pearl-lifecycle-gaps.md](2026-12-24-pearl-lifecycle-gaps.md) |
| 2026-12-24 | `D-FLOW-OPEN-GAPS-1` |  | [2026-12-24-flow-open-gaps-reopen-and-replan.md](2026-12-24-flow-open-gaps-reopen-and-replan.md) |
| 2026-12-24 | `face-in-anatomy-mirror-is-not-a-lockstep` |  | [2026-12-24-face-in-anatomy-mirror-is-not-a-lockstep.md](2026-12-24-face-in-anatomy-mirror-is-not-a-lockstep.md) |
| 2026-12-24 | `dir-sim-lab-rbac` |  | [2026-12-24-dir-sim-lab-rbac.md](2026-12-24-dir-sim-lab-rbac.md) |
| 2026-12-24 | `D-CURIOSITY-REOPENS-1` |  | [2026-12-24-curiosity-reopens.md](2026-12-24-curiosity-reopens.md) |
| 2026-12-23 | `vrl-recipe-cross-moments` |  | [2026-12-23-vrl-recipe-cross-moments.md](2026-12-23-vrl-recipe-cross-moments.md) |
| 2026-12-23 | `tflite-direct-addressing` |  | [2026-12-23-tflite-direct-addressing.md](2026-12-23-tflite-direct-addressing.md) |
| 2026-12-23 | `codec9-register-scale-palette` |  | [2026-12-23-codec9-register-scale-palette.md](2026-12-23-codec9-register-scale-palette.md) |
| 2026-12-22 | `tflite-streamed-fixed-radius-input` |  | [2026-12-22-tflite-streamed-fixed-radius-input.md](2026-12-22-tflite-streamed-fixed-radius-input.md) |
| 2026-12-22 | `motion-vector-landmark-carry-probe` |  | [2026-12-22-motion-vector-landmark-carry-probe.md](2026-12-22-motion-vector-landmark-carry-probe.md) |
| 2026-12-22 | `kanban-loop-triggers-thought-git` |  | [2026-12-22-kanban-loop-triggers-thought-git.md](2026-12-22-kanban-loop-triggers-thought-git.md) |
| 2026-12-22 | `int8-blendshape-scale-recalibration` |  | [2026-12-22-int8-blendshape-scale-recalibration.md](2026-12-22-int8-blendshape-scale-recalibration.md) |
| 2026-12-22 | `fma-face-binding-and-address-depth` |  | [2026-12-22-fma-face-binding-and-address-depth.md](2026-12-22-fma-face-binding-and-address-depth.md) |
| 2026-12-18 | `tflite-int8-sum-signed` |  | [2026-12-18-tflite-int8-sum-signed.md](2026-12-18-tflite-int8-sum-signed.md) |
| 2026-12-18 | `tflite-int8-kernels-blendshape` |  | [2026-12-18-tflite-int8-kernels-blendshape.md](2026-12-18-tflite-int8-kernels-blendshape.md) |
| 2026-12-18 | `multiplicity-without-materialization-review` |  | [2026-12-18-multiplicity-without-materialization-review.md](2026-12-18-multiplicity-without-materialization-review.md) |
| 2026-12-18 | `int8-blendshape-accuracy-loss-sites` |  | [2026-12-18-int8-blendshape-accuracy-loss-sites.md](2026-12-18-int8-blendshape-accuracy-loss-sites.md) |
| 2026-12-18 | `int8-blendshape-9bit-lane-sim` |  | [2026-12-18-int8-blendshape-9bit-lane-sim.md](2026-12-18-int8-blendshape-9bit-lane-sim.md) |
| 2026-12-18 | `dir-sim-lab-team-groups` |  | [2026-12-18-dir-sim-lab-team-groups.md](2026-12-18-dir-sim-lab-team-groups.md) |
| 2026-12-18 | `dir-sim-lab-jml-exchange` |  | [2026-12-18-dir-sim-lab-jml-exchange.md](2026-12-18-dir-sim-lab-jml-exchange.md) |
| 2026-12-18 | `codec9-one-sided-centered-reading` |  | [2026-12-18-codec9-one-sided-centered-reading.md](2026-12-18-codec9-one-sided-centered-reading.md) |
| 2026-12-17 | `dir-sim-ordinals-append-only` |  | [2026-12-17-dir-sim-ordinals-append-only.md](2026-12-17-dir-sim-ordinals-append-only.md) |
| 2026-12-17 | `dir-sim-lab-hydration` |  | [2026-12-17-dir-sim-lab-hydration.md](2026-12-17-dir-sim-lab-hydration.md) |
| 2026-12-15 | `tflite-to-dr-borrow-all-mapping` |  | [2026-12-15-tflite-to-dr-borrow-all-mapping.md](2026-12-15-tflite-to-dr-borrow-all-mapping.md) |
| 2026-12-15 | `tflite-prepared-infer-allocation` |  | [2026-12-15-tflite-prepared-infer-allocation.md](2026-12-15-tflite-prepared-infer-allocation.md) |
| 2026-12-15 | `native-only-ou-origin` |  | [2026-12-15-native-only-ou-origin.md](2026-12-15-native-only-ou-origin.md) |
| 2026-12-15 | `indra-polyfill-p08-closure` |  | [2026-12-15-indra-polyfill-p08-closure.md](2026-12-15-indra-polyfill-p08-closure.md) |
| 2026-12-15 | `indra-polyfill-p07-subnetwork` |  | [2026-12-15-indra-polyfill-p07-subnetwork.md](2026-12-15-indra-polyfill-p07-subnetwork.md) |
| 2026-12-15 | `indra-polyfill-p06-edges` |  | [2026-12-15-indra-polyfill-p06-edges.md](2026-12-15-indra-polyfill-p06-edges.md) |
| 2026-12-15 | `indra-polyfill-p05-ora` |  | [2026-12-15-indra-polyfill-p05-ora.md](2026-12-15-indra-polyfill-p05-ora.md) |
| 2026-12-15 | `indra-polyfill-p04-rcr` |  | [2026-12-15-indra-polyfill-p04-rcr.md](2026-12-15-indra-polyfill-p04-rcr.md) |
| 2026-12-15 | `indra-polyfill-native-fold-rewrite` |  | [2026-12-15-indra-polyfill-native-fold-rewrite.md](2026-12-15-indra-polyfill-native-fold-rewrite.md) |
| 2026-12-15 | `face-models-coded-substrate-census` |  | [2026-12-15-face-models-coded-substrate-census.md](2026-12-15-face-models-coded-substrate-census.md) |
| 2026-12-15 | `exo510-arigraph-mistaber-synergy-reconciliation` |  | [2026-12-15-exo510-arigraph-mistaber-synergy-reconciliation.md](2026-12-15-exo510-arigraph-mistaber-synergy-reconciliation.md) |
| 2026-12-14 | `D-TFLP-IMPROVED-1` |  | [2026-12-14-tflite-improved-math.md](2026-12-14-tflite-improved-math.md) |
| 2026-12-14 | `D-TFLP-F3-1` |  | [2026-12-14-tflite-f3-lens.md](2026-12-14-tflite-f3-lens.md) |
| 2026-12-14 | `D-TFLP-BSV2-1` |  | [2026-12-14-tflite-blendshape-v2-float-intake.md](2026-12-14-tflite-blendshape-v2-float-intake.md) |
| 2026-12-14 | `D-NAM-SHARED-1` |  | [2026-12-14-onnx-shared-kernels.md](2026-12-14-onnx-shared-kernels.md) |
| 2026-12-14 | `indra-polyfill-p02-grounding` |  | [2026-12-14-indra-polyfill-p02-grounding.md](2026-12-14-indra-polyfill-p02-grounding.md) |
| 2026-12-14 | `indra-polyfill-p01-grouped-admission` |  | [2026-12-14-indra-polyfill-p01-grouped-admission.md](2026-12-14-indra-polyfill-p01-grouped-admission.md) |
| 2026-12-14 | `halfka-algebra-returns` |  | [2026-12-14-halfka-algebra-returns.md](2026-12-14-halfka-algebra-returns.md) |
| 2026-12-14 | `from-graph-dn-is-not-sync` |  | [2026-12-14-from-graph-dn-is-not-sync.md](2026-12-14-from-graph-dn-is-not-sync.md) |
| 2026-12-14 | `coresearch-face-bundle-u8-substrate` |  | [2026-12-14-coresearch-face-bundle-u8-substrate.md](2026-12-14-coresearch-face-bundle-u8-substrate.md) |
| 2026-12-13 | `xlog-register-shape-w3` |  | [2026-12-13-xlog-register-shape-w3.md](2026-12-13-xlog-register-shape-w3.md) |
| 2026-12-13 | `xlog-register-shape-w1` |  | [2026-12-13-xlog-register-shape-w1.md](2026-12-13-xlog-register-shape-w1.md) |
| 2026-12-13 | `xlog-presence-continuation` |  | [2026-12-13-xlog-presence-continuation.md](2026-12-13-xlog-presence-continuation.md) |
| 2026-12-13 | `D-XLOG-NARY-1` |  | [2026-12-13-xlog-nary-wide-heads.md](2026-12-13-xlog-nary-wide-heads.md) |
| 2026-12-13 | `xlog-fold-scratch-orientation` |  | [2026-12-13-xlog-fold-scratch-orientation.md](2026-12-13-xlog-fold-scratch-orientation.md) |
| 2026-12-13 | `xlog-cov-census-b64dfb4` |  | [2026-12-13-xlog-cov-census-b64dfb4.md](2026-12-13-xlog-cov-census-b64dfb4.md) |
| 2026-12-13 | `indra-polyfill-p03` |  | [2026-12-13-indra-polyfill-p03.md](2026-12-13-indra-polyfill-p03.md) |
| 2026-12-13 | `halfka-part-c-verification-economics` |  | [2026-12-13-halfka-part-c-verification-economics.md](2026-12-13-halfka-part-c-verification-economics.md) |
| 2026-12-13 | `halfka-part-c-see-influence-arms` |  | [2026-12-13-halfka-part-c-see-influence-arms.md](2026-12-13-halfka-part-c-see-influence-arms.md) |
| 2026-12-13 | `halfka-part-b-recall-against-teachers` |  | [2026-12-13-halfka-part-b-recall-against-teachers.md](2026-12-13-halfka-part-b-recall-against-teachers.md) |
| 2026-12-13 | `halfka-feature-index-behaviour-oracle` |  | [2026-12-13-halfka-feature-index-behaviour-oracle.md](2026-12-13-halfka-feature-index-behaviour-oracle.md) |
| 2026-12-13 | `chess-moves-to-stockfish-rs` |  | [2026-12-13-chess-moves-to-stockfish-rs.md](2026-12-13-chess-moves-to-stockfish-rs.md) |
| 2026-12-13 | `ce64-46-52-legacy-reader-inventory` |  | [2026-12-13-ce64-46-52-legacy-reader-inventory.md](2026-12-13-ce64-46-52-legacy-reader-inventory.md) |
| 2026-12-12 | `lgcog-p3-method-over-borrowed-bag` |  | [2026-12-12-lgcog-p3-method-over-borrowed-bag.md](2026-12-12-lgcog-p3-method-over-borrowed-bag.md) |
| 2026-12-12 | `lgcog-p2-rubicon-lifecycle-0xf6` |  | [2026-12-12-lgcog-p2-rubicon-lifecycle-0xf6.md](2026-12-12-lgcog-p2-rubicon-lifecycle-0xf6.md) |
| 2026-12-08 | `exo555-write-path-convergence` |  | [2026-12-08-exo555-write-path-convergence.md](2026-12-08-exo555-write-path-convergence.md) |
| 2026-12-08 | `exo555-commuting-witness` |  | [2026-12-08-exo555-commuting-witness.md](2026-12-08-exo555-commuting-witness.md) |
| 2026-12-08 | `exo469-positional-lanes` |  | [2026-12-08-exo469-positional-lanes.md](2026-12-08-exo469-positional-lanes.md) |
| 2026-12-08 | `D-COGFLOW-0-P1-WITNESS` |  | [2026-12-08-d-cogflow0-p1-prepared-view-fold.md](2026-12-08-d-cogflow0-p1-prepared-view-fold.md) |
| 2026-12-08 | `D-COGFLOW-0` |  | [2026-12-08-d-cogflow0-p1-leafwise-composition.md](2026-12-08-d-cogflow0-p1-leafwise-composition.md) |
| 2026-12-05 | `tflite-resident-codec9` |  | [2026-12-05-tflite-resident-codec9.md](2026-12-05-tflite-resident-codec9.md) |
| 2026-12-05 | `tflite-int8-dot-on-codec9` |  | [2026-12-05-tflite-int8-dot-on-codec9.md](2026-12-05-tflite-int8-dot-on-codec9.md) |
| 2026-12-05 | `ndarray-453-ab-baseline` |  | [2026-12-05-ndarray-453-ab-baseline.md](2026-12-05-ndarray-453-ab-baseline.md) |
| 2026-12-04 | `w-is-the-thought-git-lane` |  | [2026-12-04-w-is-the-thought-git-lane.md](2026-12-04-w-is-the-thought-git-lane.md) |
| 2026-12-04 | `three-lane-ocr-cer` |  | [2026-12-04-three-lane-ocr-cer.md](2026-12-04-three-lane-ocr-cer.md) |
| 2026-12-04 | `tflite-easyocr-ce64-certified-lanes` |  | [2026-12-04-tflite-easyocr-ce64-certified-lanes.md](2026-12-04-tflite-easyocr-ce64-certified-lanes.md) |
| 2026-12-04 | `ontology-classview-binds-in-dt64` |  | [2026-12-04-ontology-classview-binds-in-dt64.md](2026-12-04-ontology-classview-binds-in-dt64.md) |
| 2026-12-04 | `onnx-ocr-recognizer-lane` |  | [2026-12-04-onnx-ocr-recognizer-lane.md](2026-12-04-onnx-ocr-recognizer-lane.md) |
| 2026-12-04 | `easyocr-reference-pipeline` |  | [2026-12-04-easyocr-reference-pipeline.md](2026-12-04-easyocr-reference-pipeline.md) |
| 2026-12-04 | `easyocr-overlap-windows` |  | [2026-12-04-easyocr-overlap-windows.md](2026-12-04-easyocr-overlap-windows.md) |
| 2026-12-04 | `cube-restrict-bag-semijoin-exo327` |  | [2026-12-04-cube-restrict-bag-semijoin-exo327.md](2026-12-04-cube-restrict-bag-semijoin-exo327.md) |
| 2026-12-04 | `coresearch-thinking-strategies-on-lanes` |  | [2026-12-04-coresearch-thinking-strategies-on-lanes.md](2026-12-04-coresearch-thinking-strategies-on-lanes.md) |
| 2026-12-04 | `coresearch-recipes-multichain` |  | [2026-12-04-coresearch-recipes-multichain.md](2026-12-04-coresearch-recipes-multichain.md) |
| 2026-12-04 | `coresearch-predictive-branching` |  | [2026-12-04-coresearch-predictive-branching.md](2026-12-04-coresearch-predictive-branching.md) |
| 2026-12-03 | `stable-row-id-follows-position-law` |  | [2026-12-03-stable-row-id-follows-position-law.md](2026-12-03-stable-row-id-follows-position-law.md) |
| 2026-12-03 | `lance-s3-needs-aws-sdk` |  | [2026-12-03-lance-s3-needs-aws-sdk.md](2026-12-03-lance-s3-needs-aws-sdk.md) |
| 2026-12-03 | `kaf1-paged-deltas` |  | [2026-12-03-kaf1-paged-deltas.md](2026-12-03-kaf1-paged-deltas.md) |
| 2026-12-03 | `certificates-on-the-codegraph-store` |  | [2026-12-03-certificates-on-the-codegraph-store.md](2026-12-03-certificates-on-the-codegraph-store.md) |
| 2026-12-03 | `ce64-verdict-certificates` |  | [2026-12-03-ce64-verdict-certificates.md](2026-12-03-ce64-verdict-certificates.md) |
| 2026-12-02 | `w0-index-branch-probe` |  | [2026-12-02-w0-index-branch-probe.md](2026-12-02-w0-index-branch-probe.md) |
| 2026-12-02 | `thought-git-paged-deltas-and-stable-row-ids` |  | [2026-12-02-thought-git-paged-deltas-and-stable-row-ids.md](2026-12-02-thought-git-paged-deltas-and-stable-row-ids.md) |
| 2026-12-02 | `r0-temporal-tick-probes` |  | [2026-12-02-r0-temporal-tick-probes.md](2026-12-02-r0-temporal-tick-probes.md) |
| 2026-12-02 | `kaf1-diff-equivalence` |  | [2026-12-02-kaf1-diff-equivalence.md](2026-12-02-kaf1-diff-equivalence.md) |
| 2026-12-02 | `exo512-page-binding-compaction-probe` |  | [2026-12-02-exo512-page-binding-compaction-probe.md](2026-12-02-exo512-page-binding-compaction-probe.md) |
| 2026-12-02 | `dt64-verus-model-proofs` |  | [2026-12-02-dt64-verus-model-proofs.md](2026-12-02-dt64-verus-model-proofs.md) |
| 2026-12-02 | `D-LNC-5f` |  | [2026-12-02-d-lnc-5f-index-and-g2l-probes.md](2026-12-02-d-lnc-5f-index-and-g2l-probes.md) |
| 2026-12-02 | `d-lnc-5d-exo511-probes` |  | [2026-12-02-d-lnc-5d-exo511-probes.md](2026-12-02-d-lnc-5d-exo511-probes.md) |
| 2026-12-02 | `D-LNC-5c` |  | [2026-12-02-cycle-id-receipt-survives-partial-compaction.md](2026-12-02-cycle-id-receipt-survives-partial-compaction.md) |
| 2026-12-02 | `coresearch-exo511-compaction-middle-ground` |  | [2026-12-02-coresearch-exo511-compaction-middle-ground.md](2026-12-02-coresearch-exo511-compaction-middle-ground.md) |
| 2026-11-30 | `D-ONEIDENTITY-PARITY` |  | [2026-11-30-oneidentity-parity-census.md](2026-11-30-oneidentity-parity-census.md) |
| 2026-11-30 | `cognitive-polyfill-reconciliation` |  | [2026-11-30-cognitive-polyfill-reconciliation.md](2026-11-30-cognitive-polyfill-reconciliation.md) |
| 2026-11-29 | `rust-1-100-1-validation` |  | [2026-11-29-rust-1-100-1-validation.md](2026-11-29-rust-1-100-1-validation.md) |
| 2026-11-29 | `kaf1-discovery-probe` |  | [2026-11-29-kaf1-discovery-probe.md](2026-11-29-kaf1-discovery-probe.md) |
| 2026-11-29 | `d-tgb-deliberate-rebase` |  | [2026-11-29-d-tgb-deliberate-rebase.md](2026-11-29-d-tgb-deliberate-rebase.md) |
| 2026-11-29 | `d-dt64-lane-values-land-with-the-advance` |  | [2026-11-29-d-dt64-lane-values-land-with-the-advance.md](2026-11-29-d-dt64-lane-values-land-with-the-advance.md) |
| 2026-11-28 | `d-tgb-7-s4a-receipt-reference` |  | [2026-11-28-d-tgb-7-s4a-receipt-reference.md](2026-11-28-d-tgb-7-s4a-receipt-reference.md) |
| 2026-11-28 | `d-tgb-7-s3a-squash-reference` |  | [2026-11-28-d-tgb-7-s3a-squash-reference.md](2026-11-28-d-tgb-7-s3a-squash-reference.md) |
| 2026-11-28 | `d-tgb-7-s2c-slot-keyed-spaces` |  | [2026-11-28-d-tgb-7-s2c-slot-keyed-spaces.md](2026-11-28-d-tgb-7-s2c-slot-keyed-spaces.md) |
| 2026-11-28 | `d-tgb-7-s2-resident-spaces` |  | [2026-11-28-d-tgb-7-s2-resident-spaces.md](2026-11-28-d-tgb-7-s2-resident-spaces.md) |
| 2026-11-28 | `d-tgb-7-s1-thought-git-crate` |  | [2026-11-28-d-tgb-7-s1-thought-git-crate.md](2026-11-28-d-tgb-7-s1-thought-git-crate.md) |
| 2026-11-28 | `d-tgb-7-resident-rebase` |  | [2026-11-28-d-tgb-7-resident-rebase.md](2026-11-28-d-tgb-7-resident-rebase.md) |
| 2026-11-28 | `d-tgb-7-probe-retired` |  | [2026-11-28-d-tgb-7-probe-retired.md](2026-11-28-d-tgb-7-probe-retired.md) |
| 2026-11-28 | `d-tgb-7-land-through-the-canonical-writer` |  | [2026-11-28-d-tgb-7-land-through-the-canonical-writer.md](2026-11-28-d-tgb-7-land-through-the-canonical-writer.md) |
| 2026-11-28 | `D-TGB-5` |  | [2026-11-28-d-tgb-5-resident-reads.md](2026-11-28-d-tgb-5-resident-reads.md) |
| 2026-11-28 | `d-tgb-4-receipt-retired` |  | [2026-11-28-d-tgb-4-receipt-retired.md](2026-11-28-d-tgb-4-receipt-retired.md) |
| 2026-11-27 | `codegraph-unread-bodies` |  | [2026-11-27-codegraph-unread-bodies.md](2026-11-27-codegraph-unread-bodies.md) |
| 2026-11-26 | `mailbox-lanes-retire-and-positional-lanes` |  | [2026-11-26-mailbox-lanes-retire-and-positional-lanes.md](2026-11-26-mailbox-lanes-retire-and-positional-lanes.md) |
| 2026-11-26 | `D-DIRSIM-DT64-PATHS-2` |  | [2026-11-26-d-dirsim-dt64-paths-2.md](2026-11-26-d-dirsim-dt64-paths-2.md) |
| 2026-11-25 | `vrl-s3-polyfill-parser` |  | [2026-11-25-vrl-s3-polyfill-parser.md](2026-11-25-vrl-s3-polyfill-parser.md) |
| 2026-11-25 | `vrl-s2-admission-gate` |  | [2026-11-25-vrl-s2-admission-gate.md](2026-11-25-vrl-s2-admission-gate.md) |
| 2026-11-25 | `vrl-s1-upstream-differential` |  | [2026-11-25-vrl-s1-upstream-differential.md](2026-11-25-vrl-s1-upstream-differential.md) |
| 2026-11-25 | `vrl-presence-differential` |  | [2026-11-25-vrl-presence-differential.md](2026-11-25-vrl-presence-differential.md) |
| 2026-11-25 | `vector-in-process-handoff` |  | [2026-11-25-vector-in-process-handoff.md](2026-11-25-vector-in-process-handoff.md) |
| 2026-11-25 | `vector-glue-route` |  | [2026-11-25-vector-glue-route.md](2026-11-25-vector-glue-route.md) |
| 2026-11-25 | `vector-frontend-decisions` |  | [2026-11-25-vector-frontend-decisions.md](2026-11-25-vector-frontend-decisions.md) |
| 2026-11-25 | `D-VEC-ENRICH-1` |  | [2026-11-25-vector-enrichment-quack.md](2026-11-25-vector-enrichment-quack.md) |
| 2026-11-25 | `D-RSP-3` |  | [2026-11-25-rsp-3-measure-law.md](2026-11-25-rsp-3-measure-law.md) |
| 2026-11-25 | `D-RSP-2` |  | [2026-11-25-rsp-2-source-profiles.md](2026-11-25-rsp-2-source-profiles.md) |
| 2026-11-25 | `pm-tile-fold` |  | [2026-11-25-pm-tile-fold.md](2026-11-25-pm-tile-fold.md) |
| 2026-11-25 | `D-DIRSIM-DT64-PATHS` |  | [2026-11-25-d-dirsim-dt64-paths.md](2026-11-25-d-dirsim-dt64-paths.md) |
| 2026-11-25 | `append-without-tile-scan` |  | [2026-11-25-append-without-tile-scan.md](2026-11-25-append-without-tile-scan.md) |
| 2026-11-25 | `D-AED-8` |  | [2026-11-25-aed-8-vrl-decimal-literals.md](2026-11-25-aed-8-vrl-decimal-literals.md) |
| 2026-11-25 | `D-AED-7` |  | [2026-11-25-aed-7-decimal-detection.md](2026-11-25-aed-7-decimal-detection.md) |
| 2026-11-25 | `D-AED-5` |  | [2026-11-25-aed-5-per-slice-dispatch.md](2026-11-25-aed-5-per-slice-dispatch.md) |
| 2026-11-25 | `D-AED-4` |  | [2026-11-25-aed-4-reseal-vs-append.md](2026-11-25-aed-4-reseal-vs-append.md) |
| 2026-11-25 | `D-AED-3` |  | [2026-11-25-aed-3-witnessed-bookmarks.md](2026-11-25-aed-3-witnessed-bookmarks.md) |
| 2026-11-25 | `D-AED-2` |  | [2026-11-25-aed-2-physical-width.md](2026-11-25-aed-2-physical-width.md) |
| 2026-11-25 | `D-AED-1` |  | [2026-11-25-aed-1-slice-boundaries.md](2026-11-25-aed-1-slice-boundaries.md) |
| 2026-11-24 | `xlog-p2-contract` |  | [2026-11-24-xlog-p2-contract.md](2026-11-24-xlog-p2-contract.md) |
| 2026-11-24 | `xlog-negation-sets` |  | [2026-11-24-xlog-negation-sets.md](2026-11-24-xlog-negation-sets.md) |
| 2026-11-24 | `xlog-body-pair` |  | [2026-11-24-xlog-body-pair.md](2026-11-24-xlog-body-pair.md) |
| 2026-11-24 | `lg-cog-001-reuse-census` |  | [2026-11-24-lg-cog-001-reuse-census.md](2026-11-24-lg-cog-001-reuse-census.md) |
| 2026-11-24 | `D-XLOG-COV-3` |  | [2026-11-24-d-xlog-cov-3-census-097c351.md](2026-11-24-d-xlog-cov-3-census-097c351.md) |
| 2026-11-24 | `codec9-presence-operand` |  | [2026-11-24-codec9-presence-operand.md](2026-11-24-codec9-presence-operand.md) |
| 2026-11-23 | `stride-positions-carry-no-names` |  | [2026-11-23-stride-positions-carry-no-names.md](2026-11-23-stride-positions-carry-no-names.md) |
| 2026-11-22 | `synergy-fruits-revision-1806-2157` |  | [2026-11-22-synergy-fruits-revision-1806-2157.md](2026-11-22-synergy-fruits-revision-1806-2157.md) |
| 2026-11-22 | `rbac-boundary-findings-postponed` |  | [2026-11-22-rbac-boundary-findings-postponed.md](2026-11-22-rbac-boundary-findings-postponed.md) |
| 2026-11-22 | `consumer-synergy-zammad-rs-report-rs` |  | [2026-11-22-consumer-synergy-zammad-rs-report-rs.md](2026-11-22-consumer-synergy-zammad-rs-report-rs.md) |
| 2026-11-21 | `D-REGC-0` |  | [2026-11-21-d-regc-register-contract-reconciliation.md](2026-11-21-d-regc-register-contract-reconciliation.md) |
| 2026-11-21 | `D-REGC-1` |  | [2026-11-21-d-regc-bound-read-tiled-cube.md](2026-11-21-d-regc-bound-read-tiled-cube.md) |
| 2026-11-21 | `D-REGC-14` |  | [2026-11-21-d-regc-14-intake.md](2026-11-21-d-regc-14-intake.md) |
| 2026-11-21 | `D-REGC-12` |  | [2026-11-21-d-regc-12-pg-row-polyfill.md](2026-11-21-d-regc-12-pg-row-polyfill.md) |
| 2026-11-21 | `D-INTAKE-2` |  | [2026-11-21-d-intake-2-compiler.md](2026-11-21-d-intake-2-compiler.md) |
| 2026-11-19 | `D-XLOG-W7-2-STEP-4B-CORRECTED` |  | [2026-11-19-d-xlog-w7-2-method-is-a-called-do.md](2026-11-19-d-xlog-w7-2-method-is-a-called-do.md) |
| 2026-11-19 | `D-GPW-LIKE-AT-BIND` |  | [2026-11-19-d-gpw-quack-like-at-bind.md](2026-11-19-d-gpw-quack-like-at-bind.md) |
| 2026-11-19 | `D-GPW-SPACY` |  | [2026-11-19-d-gpw-lance-graph-spacy-front-end.md](2026-11-19-d-gpw-lance-graph-spacy-front-end.md) |
| 2026-11-19 | `D-GPW-0` |  | [2026-11-19-d-gpw-global-pattern-words.md](2026-11-19-d-gpw-global-pattern-words.md) |
| 2026-11-19 | `d-codegraph-n1-ruff-source-rows-open` |  | [2026-11-19-d-codegraph-n1-ruff-source-rows-open.md](2026-11-19-d-codegraph-n1-ruff-source-rows-open.md) |
| 2026-11-19 | `corrections-cube-tiles-and-trigger-wording` |  | [2026-11-19-corrections-cube-tiles-and-trigger-wording.md](2026-11-19-corrections-cube-tiles-and-trigger-wording.md) |
| 2026-11-18 | `exo-328-advance-codes` |  | [2026-11-18-exo-328-advance-codes.md](2026-11-18-exo-328-advance-codes.md) |
| 2026-11-18 | `exo-326-kleene-gate` |  | [2026-11-18-exo-326-kleene-gate.md](2026-11-18-exo-326-kleene-gate.md) |
| 2026-11-18 | `exo-292-draft-ranges-count-by` |  | [2026-11-18-exo-292-draft-ranges-count-by.md](2026-11-18-exo-292-draft-ranges-count-by.md) |
| 2026-11-18 | `D-XLOG-W7-2-STEP-4B` |  | [2026-11-18-d-xlog-w7-2-method-over-cube-lanes.md](2026-11-18-d-xlog-w7-2-method-over-cube-lanes.md) |
| 2026-11-18 | `D-XLOG-W7-2-STEP-3` |  | [2026-11-18-d-xlog-w7-2-cube-planes.md](2026-11-18-d-xlog-w7-2-cube-planes.md) |
| 2026-11-18 | `D-XLOG-W7-2-STEP-4A` |  | [2026-11-18-d-xlog-w7-2-cube-lanes.md](2026-11-18-d-xlog-w7-2-cube-lanes.md) |
| 2026-11-18 | `D-OMR-AMEND-1` |  | [2026-11-18-d-omr-bindstore-is-the-registry.md](2026-11-18-d-omr-bindstore-is-the-registry.md) |
| 2026-11-18 | `D-DT64-REACH-1` |  | [2026-11-18-d-dt64-reach-1.md](2026-11-18-d-dt64-reach-1.md) |
| 2026-11-18 | `D-DR-SELECT-K-1-INPLACE` |  | [2026-11-18-d-dr-select-k-1-inplace.md](2026-11-18-d-dr-select-k-1-inplace.md) |
| 2026-11-18 | `classid-on-do-call-shape` |  | [2026-11-18-classid-on-do-call-shape.md](2026-11-18-classid-on-do-call-shape.md) |
| 2026-11-17 | `exo-298-open-node-reach` |  | [2026-11-17-exo-298-open-node-reach.md](2026-11-17-exo-298-open-node-reach.md) |
| 2026-11-17 | `exo-296-presence-operand` |  | [2026-11-17-exo-296-presence-operand.md](2026-11-17-exo-296-presence-operand.md) |
| 2026-11-17 | `exo-290-par-tiles-crossover` |  | [2026-11-17-exo-290-par-tiles-crossover.md](2026-11-17-exo-290-par-tiles-crossover.md) |
| 2026-11-17 | `D-XLOG-W7-P0` |  | [2026-11-17-d-xlog-w7-p0-census.md](2026-11-17-d-xlog-w7-p0-census.md) |
| 2026-11-17 | `D-XLOG-W7` |  | [2026-11-17-d-xlog-w7-bodies.md](2026-11-17-d-xlog-w7-bodies.md) |
| 2026-11-17 | `D-XLOG-W7-2-STEP-2` |  | [2026-11-17-d-xlog-w7-2-relation-socket.md](2026-11-17-d-xlog-w7-2-relation-socket.md) |
| 2026-11-17 | `D-XLOG-W7-2-STEP-1` |  | [2026-11-17-d-xlog-w7-2-pair-plane.md](2026-11-17-d-xlog-w7-2-pair-plane.md) |
| 2026-11-17 | `D-XLOG-W7-2-ADMISSION` |  | [2026-11-17-d-xlog-w7-2-admission.md](2026-11-17-d-xlog-w7-2-admission.md) |
| 2026-11-17 | `D-XLOG-KNOWLEDGE-G1b` |  | [2026-11-17-d-xlog-knowledge-g1b-reference.md](2026-11-17-d-xlog-knowledge-g1b-reference.md) |
| 2026-11-17 | `D-VRL-RECIPE-0` |  | [2026-11-17-d-vrl-recipe-0.md](2026-11-17-d-vrl-recipe-0.md) |
| 2026-11-16 | `g2-dr-virtual-projection-reconcile` |  | [2026-11-16-g2-dr-virtual-projection-reconcile.md](2026-11-16-g2-dr-virtual-projection-reconcile.md) |
| 2026-11-16 | `D-XLOG-W5-D` |  | [2026-11-16-d-xlog-w5d-tiled-reach-w7-park.md](2026-11-16-d-xlog-w5d-tiled-reach-w7-park.md) |
| 2026-11-16 | `D-XLOG-W5-B` |  | [2026-11-16-d-xlog-w5b-cube-reach.md](2026-11-16-d-xlog-w5b-cube-reach.md) |
| 2026-11-16 | `D-XLOG-W5-A` |  | [2026-11-16-d-xlog-w5a-replay-reachable-admission.md](2026-11-16-d-xlog-w5a-replay-reachable-admission.md) |
| 2026-11-16 | `D-XLOG-KNOWLEDGE-G1c` |  | [2026-11-16-d-xlog-knowledge-g1c-witnesses.md](2026-11-16-d-xlog-knowledge-g1c-witnesses.md) |
| 2026-11-16 | `D-XLOG-COV-2` |  | [2026-11-16-d-xlog-cov-2-census-007bb19.md](2026-11-16-d-xlog-cov-2-census-007bb19.md) |
| 2026-11-16 | `D-MAPPING-POLYFILL-1` |  | [2026-11-16-d-mapping-polyfill-1.md](2026-11-16-d-mapping-polyfill-1.md) |
| 2026-11-16 | `D-DIRSIM-REOBSERVE` |  | [2026-11-16-d-dirsim-reobserve.md](2026-11-16-d-dirsim-reobserve.md) |
| 2026-11-16 | `D-DIRSIM-DELTA-READ-1` |  | [2026-11-16-d-dirsim-delta-read-1.md](2026-11-16-d-dirsim-delta-read-1.md) |
| 2026-11-15 | `D-XLOG-CUBE-SAFE-0` |  | [2026-11-15-xlog-cube-safety-p0.md](2026-11-15-xlog-cube-safety-p0.md) |
| 2026-11-15 | `pm-ledger-abakus-and-2086-review-exception` |  | [2026-11-15-pm-ledger-abakus-and-2086-review-exception.md](2026-11-15-pm-ledger-abakus-and-2086-review-exception.md) |
| 2026-11-15 | `onebrc-lane-k-codebook-mmap` |  | [2026-11-15-onebrc-lane-k-codebook-mmap.md](2026-11-15-onebrc-lane-k-codebook-mmap.md) |
| 2026-11-15 | `D-XLOG-PM-1` |  | [2026-11-15-d-xlog-pm-1-add-pm-degree-ledger.md](2026-11-15-d-xlog-pm-1-add-pm-degree-ledger.md) |
| 2026-11-15 | `D-XLOG-KNOWLEDGE-G1` |  | [2026-11-15-d-xlog-knowledge-g1-datafrog.md](2026-11-15-d-xlog-knowledge-g1-datafrog.md) |
| 2026-11-15 | `D-XLOG-COV-1` |  | [2026-11-15-d-xlog-cov-1-coverage-parity.md](2026-11-15-d-xlog-cov-1-coverage-parity.md) |
| 2026-11-15 | `D-XLOG-COV-0` |  | [2026-11-15-d-xlog-cov-0-coverage-reconciliation.md](2026-11-15-d-xlog-cov-0-coverage-reconciliation.md) |
| 2026-11-15 | `D-XLOG-C9-0` |  | [2026-11-15-d-xlog-c9-0-codec9-degree-deltas.md](2026-11-15-d-xlog-c9-0-codec9-degree-deltas.md) |
| 2026-11-14 | `D-JC-EXTREMA-1` |  | [2026-11-14-jc-extreme-deviation.md](2026-11-14-jc-extreme-deviation.md) |
| 2026-11-14 | `D-CUBE-COUNTS-1` |  | [2026-11-14-cube-column-counts.md](2026-11-14-cube-column-counts.md) |
| 2026-11-14 | `D-ARGMINMAX-1` |  | [2026-11-14-argminmax-cube-coordinate.md](2026-11-14-argminmax-cube-coordinate.md) |
| 2026-11-13 | `D-WX-CALIBRATED-PLANE-ADMISSION-1` |  | [2026-11-13-wx-calibrated-plane-admission.md](2026-11-13-wx-calibrated-plane-admission.md) |
| 2026-11-13 | `D-WX-DR256-TERNLOG` |  | [2026-11-13-weather-dr256-ternlog.md](2026-11-13-weather-dr256-ternlog.md) |
| 2026-11-13 | `D-WX-BIT-PLANES` |  | [2026-11-13-weather-bit-planes.md](2026-11-13-weather-bit-planes.md) |
| 2026-11-13 | `D-QUACK-DERIVED-PLANE-PROBE-P2-P4` |  | [2026-11-13-quack-derived-plane-p2-p4.md](2026-11-13-quack-derived-plane-p2-p4.md) |
| 2026-11-13 | `D-QUACK-DERIVED-PLANE-PROBE` |  | [2026-11-13-quack-derived-plane-p1.md](2026-11-13-quack-derived-plane-p1.md) |
| 2026-11-13 | `coresearch-bag-object` |  | [2026-11-13-coresearch-bag-object.md](2026-11-13-coresearch-bag-object.md) |
| 2026-11-12 | `D-SELVEC-COMPAT-0` |  | [2026-11-12-selvec-compat-r1-falsifier.md](2026-11-12-selvec-compat-r1-falsifier.md) |
| 2026-11-12 | `D-SCHEMA-WARDROBE-P0` |  | [2026-11-12-schema-wardrobe-p0.md](2026-11-12-schema-wardrobe-p0.md) |
| 2026-11-12 | `D-QUACK-BOUNDARY-LAB` |  | [2026-11-12-quack-boundary-lab.md](2026-11-12-quack-boundary-lab.md) |
| 2026-11-12 | `lgj-abi-compat-gate` |  | [2026-11-12-lgj-abi-compat-gate.md](2026-11-12-lgj-abi-compat-gate.md) |
| 2026-11-12 | `D-DR-SELECT-K-SV-3` |  | [2026-11-12-dr-select-k-sv-3.md](2026-11-12-dr-select-k-sv-3.md) |
| 2026-11-12 | `D-DR-SELECT-K-SV-2` |  | [2026-11-12-dr-select-k-sv-2.md](2026-11-12-dr-select-k-sv-2.md) |
| 2026-11-12 | `D-DR-SELECT-K-SV-1` |  | [2026-11-12-dr-select-k-sv-1.md](2026-11-12-dr-select-k-sv-1.md) |
| 2026-11-12 | `D-DR-SELECT-K` |  | [2026-11-12-dr-select-k-plan.md](2026-11-12-dr-select-k-plan.md) |
| 2026-11-12 | `D-DR-SELECT-K-1` |  | [2026-11-12-dr-select-k-1-lab.md](2026-11-12-dr-select-k-1-lab.md) |
| 2026-11-12 | `D-DR-SELECT-K-1-CORRECTION` |  | [2026-11-12-dr-select-k-1-correction.md](2026-11-12-dr-select-k-1-correction.md) |
| 2026-11-12 | `D-DR-SELECT-K-0` |  | [2026-11-12-dr-select-k-0.md](2026-11-12-dr-select-k-0.md) |
| 2026-11-12 | `D-DR-SELECT-K-GEOMETRY` |  | [2026-11-12-dr-geometry-roles.md](2026-11-12-dr-geometry-roles.md) |
| 2026-11-11 | `cypher-df-vs-quack-bench` |  | [2026-11-11-cypher-df-vs-quack-bench.md](2026-11-11-cypher-df-vs-quack-bench.md) |
| 2026-11-11 | `D-DRDT-SPLIT-1` |  | [2026-11-11-coresearch-drdt-split.md](2026-11-11-coresearch-drdt-split.md) |
| 2026-11-11 | `codegraph-recon-2` |  | [2026-11-11-codegraph-recon-2.md](2026-11-11-codegraph-recon-2.md) |
| 2026-11-11 | `codegraph-recon-1` |  | [2026-11-11-codegraph-recon-1.md](2026-11-11-codegraph-recon-1.md) |
| 2026-11-11 | `cg5-defuse-probe` |  | [2026-11-11-cg5-defuse-probe.md](2026-11-11-cg5-defuse-probe.md) |
| 2026-11-11 | `cg-beh-2` |  | [2026-11-11-cg-beh-2.md](2026-11-11-cg-beh-2.md) |
| 2026-11-11 | `cg-beh-1` |  | [2026-11-11-cg-beh-1.md](2026-11-11-cg-beh-1.md) |
| 2026-11-10 | `lab-resolve-borrow-all` |  | [2026-11-10-lab-resolve-borrow-all.md](2026-11-10-lab-resolve-borrow-all.md) |
| 2026-11-10 | `int8-direct-packed-b` |  | [2026-11-10-int8-direct-packed-b.md](2026-11-10-int8-direct-packed-b.md) |
| 2026-11-10 | `D-FOUNDRY-PARITY-1` |  | [2026-11-10-foundry-parity-1-lab.md](2026-11-10-foundry-parity-1-lab.md) |
| 2026-11-10 | `D-FOUNDRY-PARITY-1-P1A` |  | [2026-11-10-foundry-parity-1-arm-c.md](2026-11-10-foundry-parity-1-arm-c.md) |
| 2026-11-10 | `dt64-map-table-lance` |  | [2026-11-10-dt64-map-table-lance.md](2026-11-10-dt64-map-table-lance.md) |
| 2026-11-10 | `dt64-lane-borrow-all` |  | [2026-11-10-dt64-lane-borrow-all.md](2026-11-10-dt64-lane-borrow-all.md) |
| 2026-11-10 | `dt64-int8-facet-stride` |  | [2026-11-10-dt64-int8-facet-stride.md](2026-11-10-dt64-int8-facet-stride.md) |
| 2026-11-10 | `D-DT64-GEMM-SHAPE-1` |  | [2026-11-10-dt64-gemm-shape.md](2026-11-10-dt64-gemm-shape.md) |
| 2026-11-10 | `D-DT64-G2L-1` |  | [2026-11-10-dt64-g2l-lab.md](2026-11-10-dt64-g2l-lab.md) |
| 2026-11-08 | `dr-isa-stream-lab` |  | [2026-11-08-dr-isa-stream-lab.md](2026-11-08-dr-isa-stream-lab.md) |
| 2026-11-07 | `D-DT64-7-L5b` |  | [2026-11-07-dt64-l5b-historical-basis.md](2026-11-07-dt64-l5b-historical-basis.md) |
| 2026-11-07 | `D-DT64-7-L5a` |  | [2026-11-07-dt64-l5a-exact-basis-witness.md](2026-11-07-dt64-l5a-exact-basis-witness.md) |
| 2026-11-07 | `D-DT64-7-L5` |  | [2026-11-07-dt64-decision-j-exact-basis.md](2026-11-07-dt64-decision-j-exact-basis.md) |
| 2026-11-06 | `ruler-plane-batch-selection-lab` |  | [2026-11-06-ruler-plane-batch-selection-lab.md](2026-11-06-ruler-plane-batch-selection-lab.md) |
| 2026-11-06 | `D-LANESOCK-4` |  | [2026-11-06-reader-scope-seam-inventory.md](2026-11-06-reader-scope-seam-inventory.md) |
| 2026-11-06 | `D-LANESOCK-3` |  | [2026-11-06-lanesock-one-field-basis.md](2026-11-06-lanesock-one-field-basis.md) |
| 2026-11-06 | `D-LANESOCK-2` |  | [2026-11-06-abibatch-lane-socket.md](2026-11-06-abibatch-lane-socket.md) |
| 2026-11-05 | `hybrid-ordinal-chain-lab-v2` |  | [2026-11-05-hybrid-ordinal-chain-lab-v2.md](2026-11-05-hybrid-ordinal-chain-lab-v2.md) |
| 2026-11-05 | `coresearch-workbook-hypercube-soa-projection` |  | [2026-11-05-coresearch-workbook-hypercube-soa-projection.md](2026-11-05-coresearch-workbook-hypercube-soa-projection.md) |
| 2026-11-04 | `D-DRIVER-ZC-0` |  | [2026-11-04-d-driver-zc-0-virtual-bus-contract.md](2026-11-04-d-driver-zc-0-virtual-bus-contract.md) |
| 2026-11-04 | `D-DRISA-3` |  | [2026-11-04-d-drisa-3-alu-semantics.md](2026-11-04-d-drisa-3-alu-semantics.md) |
| 2026-11-04 | `D-DRISA-1` |  | [2026-11-04-d-drisa-1-register-proof.md](2026-11-04-d-drisa-1-register-proof.md) |
| 2026-11-04 | `D-DRISA-0` |  | [2026-11-04-d-drisa-0-remote-register-contract.md](2026-11-04-d-drisa-0-remote-register-contract.md) |
| 2026-11-04 | `D-CGMM-0` |  | [2026-11-04-d-cgmm-0-metta-class-method-builder.md](2026-11-04-d-cgmm-0-metta-class-method-builder.md) |
| 2026-11-03 | `D-XLOG-META-WIRE-P0` |  | [2026-11-03-d-xlog-meta-wire-p0.md](2026-11-03-d-xlog-meta-wire-p0.md) |
| 2026-11-03 | `D-GRAMMAR-WHEN-1` |  | [2026-11-03-d-grammar-when-1.md](2026-11-03-d-grammar-when-1.md) |
| 2026-11-03 | `D-GRAMMAR-CONSTRAINTS-0` |  | [2026-11-03-d-grammar-constraints-0.md](2026-11-03-d-grammar-constraints-0.md) |
| 2026-11-03 | `D-GLOBAL-WHERE-P2` |  | [2026-11-03-d-global-where-p2.md](2026-11-03-d-global-where-p2.md) |
| 2026-11-03 | `D-GLOBAL-WHERE` |  | [2026-11-03-d-global-where-p0.md](2026-11-03-d-global-where-p0.md) |
| 2026-11-03 | `D-DRAM-P3` |  | [2026-11-03-d-dram-p3-consolidated.md](2026-11-03-d-dram-p3-consolidated.md) |
| 2026-11-03 | `D-DRAM-P3-5` |  | [2026-11-03-d-dram-p3-5-kofn.md](2026-11-03-d-dram-p3-5-kofn.md) |
| 2026-11-03 | `D-DRAM-0` |  | [2026-11-03-d-dram-abacus-address-memoization.md](2026-11-03-d-dram-abacus-address-memoization.md) |
| 2026-11-03 | `D-DRAM-1` |  | [2026-11-03-d-dram-1-census.md](2026-11-03-d-dram-1-census.md) |
| 2026-11-03 | `D-DR-FOLD-MAP` |  | [2026-11-03-d-dr-fold-map.md](2026-11-03-d-dr-fold-map.md) |
| 2026-11-03 | `D-COGNITIVE-POLYFILL` |  | [2026-11-03-d-cognitive-polyfill-p0.md](2026-11-03-d-cognitive-polyfill-p0.md) |
| 2026-11-03 | `D-BAG-FOLD` |  | [2026-11-03-d-bag-fold-witnessed-existential.md](2026-11-03-d-bag-fold-witnessed-existential.md) |
| 2026-11-03 | `D-BAG-FOLD-V4` |  | [2026-11-03-d-bag-fold-v4-attested-lens-gated-exec.md](2026-11-03-d-bag-fold-v4-attested-lens-gated-exec.md) |
| 2026-11-03 | `D-BAG-FOLD-V3` |  | [2026-11-03-d-bag-fold-v3-production-witnesses.md](2026-11-03-d-bag-fold-v3-production-witnesses.md) |
| 2026-11-03 | `a10-writers-retract-xlog-pr` |  | [2026-11-03-a10-writers-retract-xlog-pr.md](2026-11-03-a10-writers-retract-xlog-pr.md) |
| 2026-11-02 | `sgr-recovery-gates` |  | [2026-11-02-sgr-recovery-gates.md](2026-11-02-sgr-recovery-gates.md) |
| 2026-11-02 | `p4-thought-git-codegraph-dt64-review` |  | [2026-11-02-p4-thought-git-codegraph-dt64-review.md](2026-11-02-p4-thought-git-codegraph-dt64-review.md) |
| 2026-11-02 | `p4-operator-decisions-lifecycle-lab` |  | [2026-11-02-p4-operator-decisions-lifecycle-lab.md](2026-11-02-p4-operator-decisions-lifecycle-lab.md) |
| 2026-11-02 | `D-TGL` |  | [2026-11-02-d-tgl-release-fence-and-g10-g11-boundaries.md](2026-11-02-d-tgl-release-fence-and-g10-g11-boundaries.md) |
| 2026-11-02 | `D-DT64-AUTH` |  | [2026-11-02-d-dt64-auth-census-shipped.md](2026-11-02-d-dt64-auth-census-shipped.md) |
| 2026-11-02 | `D-CODEGRAPH-0` |  | [2026-11-02-d-codegraph-0-gap-map.md](2026-11-02-d-codegraph-0-gap-map.md) |
| 2026-11-02 | `coresearch-xlog-souffle-crepe-dr3-archaeology` |  | [2026-11-02-coresearch-xlog-souffle-crepe-dr3-archaeology.md](2026-11-02-coresearch-xlog-souffle-crepe-dr3-archaeology.md) |
| 2026-11-02 | `coresearch-semantic-grammar-recovery` |  | [2026-11-02-coresearch-semantic-grammar-recovery.md](2026-11-02-coresearch-semantic-grammar-recovery.md) |
| 2026-11-02 | `codegraph-review-operator-decisions` |  | [2026-11-02-codegraph-review-operator-decisions.md](2026-11-02-codegraph-review-operator-decisions.md) |
| 2026-11-02 | `codegraph-dr3-dt64-ruff-architecture-review` |  | [2026-11-02-codegraph-dr3-dt64-ruff-architecture-review.md](2026-11-02-codegraph-dr3-dt64-ruff-architecture-review.md) |
| 2026-11-02 | `D-CODEGRAPH-0-BIN` |  | [2026-11-02-codegraph-bin-reader-timing-gate.md](2026-11-02-codegraph-bin-reader-timing-gate.md) |
| 2026-11-02 | `a10-probes-s6-magic-nnue-baselines` |  | [2026-11-02-a10-probes-s6-magic-nnue-baselines.md](2026-11-02-a10-probes-s6-magic-nnue-baselines.md) |
| 2026-11-02 | `a10-epistemic-admission-and-nnue-compiler` |  | [2026-11-02-a10-epistemic-admission-and-nnue-compiler.md](2026-11-02-a10-epistemic-admission-and-nnue-compiler.md) |
| 2026-11-01 | `D-XLOG-NATIVE-7` |  | [2026-11-01-xlog-resident-hypercube-context.md](2026-11-01-xlog-resident-hypercube-context.md) |
| 2026-11-01 | `D-XLOG-NATIVE-8` |  | [2026-11-01-xlog-behaviour-lens-f100.md](2026-11-01-xlog-behaviour-lens-f100.md) |
| 2026-11-01 | `D-DT64-7-5` |  | [2026-11-01-maptable-versioned-local-map.md](2026-11-01-maptable-versioned-local-map.md) |
| 2026-11-01 | `D-XLOG-NATIVE-4` |  | [2026-11-01-lance-graph-xlog-crate.md](2026-11-01-lance-graph-xlog-crate.md) |
| 2026-11-01 | `D-DYNBAG-1` |  | [2026-11-01-dynbag-1-n-compose.md](2026-11-01-dynbag-1-n-compose.md) |
| 2026-11-01 | `D-DYNBAG-0` |  | [2026-11-01-dynbag-0-xlog-through-quack-mask-risc.md](2026-11-01-dynbag-0-xlog-through-quack-mask-risc.md) |
| 2026-10-31 | `x2-dt64-admission-policy` |  | [2026-10-31-x2-dt64-admission-policy.md](2026-10-31-x2-dt64-admission-policy.md) |
| 2026-10-31 | `r1-r2il-binding-reading` |  | [2026-10-31-r1-r2il-binding-reading.md](2026-10-31-r1-r2il-binding-reading.md) |
| 2026-10-31 | `r1-native-prepared-successor` |  | [2026-10-31-r1-native-prepared-successor.md](2026-10-31-r1-native-prepared-successor.md) |
| 2026-10-31 | `polyfill-positional-lens` |  | [2026-10-31-polyfill-positional-lens.md](2026-10-31-polyfill-positional-lens.md) |
| 2026-10-31 | `D-DT64-7` |  | [2026-10-31-polyfill-alias-views-l4.md](2026-10-31-polyfill-alias-views-l4.md) |
| 2026-10-31 | `ogar-behavior-probe-p2-p3-p9` |  | [2026-10-31-ogar-behavior-probe-p2-p3-p9.md](2026-10-31-ogar-behavior-probe-p2-p3-p9.md) |
| 2026-10-31 | `D-SAG-6` |  | [2026-10-31-kythe-bridge-ra-facts.md](2026-10-31-kythe-bridge-ra-facts.md) |
| 2026-10-31 | `D-XLOG-NATIVE-6` |  | [2026-10-31-d-xlog-native-6-ndarray-simd-execution.md](2026-10-31-d-xlog-native-6-ndarray-simd-execution.md) |
| 2026-10-31 | `D-XLOG-NATIVE-5` |  | [2026-10-31-d-xlog-native-5-bindstore-epi5.md](2026-10-31-d-xlog-native-5-bindstore-epi5.md) |
| 2026-10-31 | `D-TUPLE-POLYFILL-0` |  | [2026-10-31-d-tuple-polyfill-0-architecture.md](2026-10-31-d-tuple-polyfill-0-architecture.md) |
| 2026-10-31 | `D-SAG-6-2-JOIN-IDENT` |  | [2026-10-31-d-sag-6-2-span-join-identity.md](2026-10-31-d-sag-6-2-span-join-identity.md) |
| 2026-10-31 | `D-SAG-6-2-LAB` |  | [2026-10-31-d-sag-6-2-lab-projection.md](2026-10-31-d-sag-6-2-lab-projection.md) |
| 2026-10-31 | `D-SAG-6-1-CHECKLIST` |  | [2026-10-31-d-sag-6-1-checklist.md](2026-10-31-d-sag-6-1-checklist.md) |
| 2026-10-31 | `D-REASONING-CODEGRAPH-0` |  | [2026-10-31-d-reasoning-codegraph-0-xlog-egglog-shared-relation.md](2026-10-31-d-reasoning-codegraph-0-xlog-egglog-shared-relation.md) |
| 2026-10-31 | `D-MIST-NATIVE-1b` |  | [2026-10-31-d-mist-native-1b-makor-hydrate.md](2026-10-31-d-mist-native-1b-makor-hydrate.md) |
| 2026-10-31 | `D-DT64-6-DR` |  | [2026-10-31-d-dt64-6-dr-addressing-module.md](2026-10-31-d-dt64-6-dr-addressing-module.md) |
| 2026-10-31 | `D-DYNBAG-X` |  | [2026-10-31-cross-frontend-projection-crosswalk.md](2026-10-31-cross-frontend-projection-crosswalk.md) |
| 2026-10-31 | `coresearch-mandatory-codegraph` |  | [2026-10-31-coresearch-mandatory-codegraph.md](2026-10-31-coresearch-mandatory-codegraph.md) |
| 2026-10-31 | `D-STAUNEN` |  | [2026-10-31-coresearch-d-staunen-arc.md](2026-10-31-coresearch-d-staunen-arc.md) |
| 2026-10-31 | `D-DT64-7-L1` |  | [2026-10-31-behaviour-lens-full-classid-l1.md](2026-10-31-behaviour-lens-full-classid-l1.md) |
| 2026-10-30 | `D-XLOG-NATIVE-0` |  | [2026-10-30-d-xlog-native-crosswalk.md](2026-10-30-d-xlog-native-crosswalk.md) |
| 2026-10-30 | `D-XLOG-DR64-0` | XLOG's CPU frontend lowers onto DR64 relcomp (answer {2}, 2 oracles); its optimizer emits ChainJoin and swapped orders; arrow 60 vs 58 blocks in-tree use; masks lose to scalar on selective data | [2026-10-30-d-xlog-dr64-0-xlog-rir-over-dr64-relcomp.md](2026-10-30-d-xlog-dr64-0-xlog-rir-over-dr64-relcomp.md) |
| 2026-10-30 | `D-TRACT-SHAPE-1` |  | [2026-10-30-d-tract-shape-1-cold-shape-folding.md](2026-10-30-d-tract-shape-1-cold-shape-folding.md) |
| 2026-10-30 | `D-TRACT-HARVEST` |  | [2026-10-30-d-tract-onnx-coverage-map.md](2026-10-30-d-tract-onnx-coverage-map.md) |
| 2026-10-30 | `D-TRACT-HARVEST-0` |  | [2026-10-30-d-tract-harvest-0-native-algebra-bridge.md](2026-10-30-d-tract-harvest-0-native-algebra-bridge.md) |
| 2026-10-30 | `D-TRACT-CODEGRAPH-ADDRESS` |  | [2026-10-30-d-tract-codegraph-address-map.md](2026-10-30-d-tract-codegraph-address-map.md) |
| 2026-10-30 | `D-SAG-6-1-AUDIT` |  | [2026-10-30-d-sag-6-1-capability-audit.md](2026-10-30-d-sag-6-1-capability-audit.md) |
| 2026-10-30 | `D-MIST-NATIVE-1a` |  | [2026-10-30-d-mist-native-1a-hhtl16-rows.md](2026-10-30-d-mist-native-1a-hhtl16-rows.md) |
| 2026-10-30 | `D-MIST-NATIVE-0` |  | [2026-10-30-d-mist-native-0-kripke-fixpoint-over-dr64.md](2026-10-30-d-mist-native-0-kripke-fixpoint-over-dr64.md) |
| 2026-10-30 | `D-LITHO` |  | [2026-10-30-d-litho-photolithography-contract.md](2026-10-30-d-litho-photolithography-contract.md) |
| 2026-10-30 | `D-LITHO-1` |  | [2026-10-30-d-litho-1-xlog-register-steps-and-bag-fixture.md](2026-10-30-d-litho-1-xlog-register-steps-and-bag-fixture.md) |
| 2026-10-30 | `D-DT64-6-BS` |  | [2026-10-30-d-dt64-6-bs-bind-store-crate.md](2026-10-30-d-dt64-6-bs-bind-store-crate.md) |
| 2026-10-30 | `D-DRCA-3` |  | [2026-10-30-d-drca-3-dr4-method-routing.md](2026-10-30-d-drca-3-dr4-method-routing.md) |
| 2026-10-30 | `coresearch-mistaber-hydration` |  | [2026-10-30-coresearch-mistaber-hydration.md](2026-10-30-coresearch-mistaber-hydration.md) |
| 2026-10-29 | `palette512-turbovec9-nsl-worksteal` |  | [2026-10-29-palette512-turbovec9-nsl-worksteal.md](2026-10-29-palette512-turbovec9-nsl-worksteal.md) |
| 2026-10-28 | `thought-layers-nan-skip` |  | [2026-10-28-thought-layers-nan-skip.md](2026-10-28-thought-layers-nan-skip.md) |
| 2026-10-28 | `lane-layout-from-classview` |  | [2026-10-28-lane-layout-from-classview.md](2026-10-28-lane-layout-from-classview.md) |
| 2026-10-28 | `D-SAG-6-1` |  | [2026-10-28-d-sag-6-1-audit-reference-ledger.md](2026-10-28-d-sag-6-1-audit-reference-ledger.md) |
| 2026-10-28 | `D-NSL-W0W1` |  | [2026-10-28-d-nsl-w0-w1.md](2026-10-28-d-nsl-w0-w1.md) |
| 2026-10-28 | `D-EPI-COT-C3C` |  | [2026-10-28-d-epi-cot-c3c-learn.md](2026-10-28-d-epi-cot-c3c-learn.md) |
| 2026-10-28 | `D-EPI-COT-C3B` |  | [2026-10-28-d-epi-cot-c3b-scent.md](2026-10-28-d-epi-cot-c3b-scent.md) |
| 2026-10-28 | `D-EPI-COT-C3` |  | [2026-10-28-d-epi-cot-c3-warrant.md](2026-10-28-d-epi-cot-c3-warrant.md) |
| 2026-10-28 | `D-EPI-COT` |  | [2026-10-28-d-epi-cot-c0-c2.md](2026-10-28-d-epi-cot-c0-c2.md) |
| 2026-10-28 | `D-DT64-6` |  | [2026-10-28-d-dt64-6-routing-bindstore-behavior.md](2026-10-28-d-dt64-6-routing-bindstore-behavior.md) |
| 2026-10-28 | `D-DT64-6-1a` |  | [2026-10-28-d-dt64-6-ogit-predicates-impl.md](2026-10-28-d-dt64-6-ogit-predicates-impl.md) |
| 2026-10-28 | `D-DRDT` |  | [2026-10-28-d-drdt-dr-dt-ownership-amendment.md](2026-10-28-d-drdt-dr-dt-ownership-amendment.md) |
| 2026-10-28 | `D-DRCA-2` |  | [2026-10-28-d-drca-2-dr256-where-dr3.md](2026-10-28-d-drca-2-dr256-where-dr3.md) |
| 2026-10-28 | `D-DRCA-1` |  | [2026-10-28-d-drca-1-hhtl16-dr-projection.md](2026-10-28-d-drca-1-hhtl16-dr-projection.md) |
| 2026-10-27 | `harvest-integration-composite-key-and-simd-scope` |  | [2026-10-27-harvest-integration-composite-key-and-simd-scope.md](2026-10-27-harvest-integration-composite-key-and-simd-scope.md) |
| 2026-10-26 | `D-ONNX-INTAKE-0` |  | [2026-10-26-onnx-frontend-intake-bakeoff.md](2026-10-26-onnx-frontend-intake-bakeoff.md) |
| 2026-10-26 | `ledger-revision-1727-1784` |  | [2026-10-26-ledger-revision-1727-1784.md](2026-10-26-ledger-revision-1727-1784.md) |
| 2026-10-26 | `D-DT64-0` |  | [2026-10-26-dt64-holographic-interface.md](2026-10-26-dt64-holographic-interface.md) |
| 2026-10-26 | `D-DR64C-A` |  | [2026-10-26-dr64-cubed-amendment.md](2026-10-26-dr64-cubed-amendment.md) |
| 2026-10-26 | `D-DR256-WHERE` |  | [2026-10-26-dr256-where-capstone.md](2026-10-26-dr256-where-capstone.md) |
| 2026-10-26 | `D-DR256-OD` |  | [2026-10-26-dr256-on-demand-l1.md](2026-10-26-dr256-on-demand-l1.md) |
| 2026-10-26 | `D-DR256` |  | [2026-10-26-dr256-global-union-lab.md](2026-10-26-dr256-global-union-lab.md) |
| 2026-10-26 | `D-DQM` | FAIL | [2026-10-26-dqm-p1-chunk-touched.md](2026-10-26-dqm-p1-chunk-touched.md) |
| 2026-10-26 | `D-DQM-M1` |  | [2026-10-26-dqm-m1-timed-arm.md](2026-10-26-dqm-m1-timed-arm.md) |
| 2026-10-26 | `D-TFLP-V2` |  | [2026-10-26-d-tflp-v2-synergy-revision.md](2026-10-26-d-tflp-v2-synergy-revision.md) |
| 2026-10-26 | `D-TFLP-EVIDENCE-1` |  | [2026-10-26-d-tflp-tanh-proof-learning-tract-harvest.md](2026-10-26-d-tflp-tanh-proof-learning-tract-harvest.md) |
| 2026-10-26 | `D-TFLP-AUDIT` |  | [2026-10-26-d-tflp-parity-audit.md](2026-10-26-d-tflp-parity-audit.md) |
| 2026-10-26 | `D-TFLP` |  | [2026-10-26-d-tflp-65-landing.md](2026-10-26-d-tflp-65-landing.md) |
| 2026-10-26 | `coresearch-lance13-masked-read-dr64` |  | [2026-10-26-coresearch-lance13-masked-read-dr64.md](2026-10-26-coresearch-lance13-masked-read-dr64.md) |
| 2026-10-25 | `D-DRF-W8` |  | [2026-10-25-drf-w8-budget.md](2026-10-25-drf-w8-budget.md) |
| 2026-10-25 | `D-DRF-W4` |  | [2026-10-25-drf-w4-handoff.md](2026-10-25-drf-w4-handoff.md) |
| 2026-10-25 | `D-DRF-W3` |  | [2026-10-25-drf-w3-ordered-apply.md](2026-10-25-drf-w3-ordered-apply.md) |
| 2026-10-25 | `D-DRF-W1` |  | [2026-10-25-drf-w1-writeback.md](2026-10-25-drf-w1-writeback.md) |
| 2026-10-25 | `D-DRF-TLB` |  | [2026-10-25-drf-tlb-probe.md](2026-10-25-drf-tlb-probe.md) |
| 2026-10-25 | `D-DRF-G-FACET` |  | [2026-10-25-drf-focuskey-facet.md](2026-10-25-drf-focuskey-facet.md) |
| 2026-10-25 | `D-DRF-CHURN` |  | [2026-10-25-drf-churn-policy.md](2026-10-25-drf-churn-policy.md) |
| 2026-10-25 | `D-DRAV-AV1` |  | [2026-10-25-drav-av1-membership.md](2026-10-25-drav-av1-membership.md) |
| 2026-10-25 | `D-TFLP-0` |  | [2026-10-25-d-tflp-0-tflite-palette-polyfill.md](2026-10-25-d-tflp-0-tflite-palette-polyfill.md) |
| 2026-10-25 | `D-DRAV-1` |  | [2026-10-25-d-drav-1-address-first-value-demand.md](2026-10-25-d-drav-1-address-first-value-demand.md) |
| 2026-10-24 | `tanh-precision-symmetric-i8` |  | [2026-10-24-tanh-precision-symmetric-i8.md](2026-10-24-tanh-precision-symmetric-i8.md) |
| 2026-10-24 | `D-DRF-P2` |  | [2026-10-24-drf-p2-breakeven.md](2026-10-24-drf-p2-breakeven.md) |
| 2026-10-24 | `D-DRF-P1` |  | [2026-10-24-drf-p1-focus-lease-probe.md](2026-10-24-drf-p1-focus-lease-probe.md) |
| 2026-10-24 | `D-DRF-1` |  | [2026-10-24-d-drf-1-focus-lease-foreign-cache.md](2026-10-24-d-drf-1-focus-lease-foreign-cache.md) |
| 2026-10-23 | `ps2-compose-chain-preregistration` |  | [2026-10-23-ps2-compose-chain-preregistration.md](2026-10-23-ps2-compose-chain-preregistration.md) |
| 2026-10-23 | `ledger-revision-1635-1726` |  | [2026-10-23-ledger-revision-1635-1726.md](2026-10-23-ledger-revision-1635-1726.md) |
| 2026-10-23 | `EXP-GF2-ELIM-PREREG` | Gaussian elimination over GF(2) with a replayable row-operation witness — pre-registration | [2026-10-23-gf2-elimination-preregistration.md](2026-10-23-gf2-elimination-preregistration.md) |
| 2026-10-23 | `exo129-learned-lut-preregistration` |  | [2026-10-23-exo129-learned-lut-preregistration.md](2026-10-23-exo129-learned-lut-preregistration.md) |
| 2026-10-23 | `EXP-DRMC-L1` | L1 result: a certified reassociation reused on a fresh frame (D-DRMC-5 + X8) | [2026-10-23-drmc-l1-x8-fresh-frame-result.md](2026-10-23-drmc-l1-x8-fresh-frame-result.md) |
| 2026-10-23 | `EXP-DRMC-L1-PREREG` | L1 (CC2 Law Frontier): a certified reassociation reused on a fresh frame (D-DRMC-5 + X8) — pre-registration | [2026-10-23-drmc-l1-x8-fresh-frame-preregistration.md](2026-10-23-drmc-l1-x8-fresh-frame-preregistration.md) |
| 2026-10-23 | `D-TGA-5D` |  | [2026-10-23-d-tga-5d-protected-readers-preregistration.md](2026-10-23-d-tga-5d-protected-readers-preregistration.md) |
| 2026-10-23 | `D-TGA-5` |  | [2026-10-23-d-tga-5-squash-gate-preregistration.md](2026-10-23-d-tga-5-squash-gate-preregistration.md) |
| 2026-10-23 | `D-ONNX-RELALG-CAP` | S0 result: ONNX as import membrane, DR64³ plan not found | [2026-10-23-d-onnx-relalg-cap-s0.md](2026-10-23-d-onnx-relalg-cap-s0.md) |
| 2026-10-23 | `E-D-ONNX-RELALG-CAP-S0-1` |  | [2026-10-23-d-onnx-relalg-cap-s0-capstone-1750.md](2026-10-23-d-onnx-relalg-cap-s0-capstone-1750.md) |
| 2026-10-23 | `D-ONNX-NATIVE-0` |  | [2026-10-23-d-onnx-native-0-facade.md](2026-10-23-d-onnx-native-0-facade.md) |
| 2026-10-23 | `D-NFR-6-v1` |  | [2026-10-23-d-nfr-6-validate-once.md](2026-10-23-d-nfr-6-validate-once.md) |
| 2026-10-23 | `D-NFR-6` |  | [2026-10-23-d-nfr-6-soa-borrow.md](2026-10-23-d-nfr-6-soa-borrow.md) |
| 2026-10-23 | `D-NFR-0` |  | [2026-10-23-d-nfr-0-native-repr-contract.md](2026-10-23-d-nfr-0-native-repr-contract.md) |
| 2026-10-23 | `D-MPF-4` |  | [2026-10-23-d-mpf-4-classid-route.md](2026-10-23-d-mpf-4-classid-route.md) |
| 2026-10-23 | `D-MPF-2` |  | [2026-10-23-d-mpf-2-fixed-cost.md](2026-10-23-d-mpf-2-fixed-cost.md) |
| 2026-10-23 | `E-D-MPF-1` |  | [2026-10-23-d-mpf-1-polyfill-probe.md](2026-10-23-d-mpf-1-polyfill-probe.md) |
| 2026-10-23 | `coresearch-thought-git-markov` |  | [2026-10-23-coresearch-thought-git-markov.md](2026-10-23-coresearch-thought-git-markov.md) |
| 2026-10-23 | `coresearch-thought-git-markov-cc2` |  | [2026-10-23-coresearch-thought-git-markov-cc2.md](2026-10-23-coresearch-thought-git-markov-cc2.md) |
| 2026-10-23 | `coresearch-julia-egraphs` |  | [2026-10-23-coresearch-julia-egraphs.md](2026-10-23-coresearch-julia-egraphs.md) |
| 2026-10-23 | `cc2-proof-compiling-gap-map` |  | [2026-10-23-cc2-proof-compiling-gap-map.md](2026-10-23-cc2-proof-compiling-gap-map.md) |
| 2026-10-22 | `probes-pd4-pe2-pd3` |  | [2026-10-22-probes-pd4-pe2-pd3.md](2026-10-22-probes-pd4-pe2-pd3.md) |
| 2026-10-22 | `pal256-salience-mp3-probe` |  | [2026-10-22-pal256-salience-mp3-probe.md](2026-10-22-pal256-salience-mp3-probe.md) |
| 2026-10-22 | `pal256-nars-bayes-evidence-contract` |  | [2026-10-22-pal256-nars-bayes-evidence-contract.md](2026-10-22-pal256-nars-bayes-evidence-contract.md) |
| 2026-10-22 | `pal256-immutable-needle-distribution-probe` |  | [2026-10-22-pal256-immutable-needle-distribution-probe.md](2026-10-22-pal256-immutable-needle-distribution-probe.md) |
| 2026-10-22 | `pal256-hebbian-overlay-plasticity` |  | [2026-10-22-pal256-hebbian-overlay-plasticity.md](2026-10-22-pal256-hebbian-overlay-plasticity.md) |
| 2026-10-22 | `pal256-egraph-evidence-law-admission` |  | [2026-10-22-pal256-egraph-evidence-law-admission.md](2026-10-22-pal256-egraph-evidence-law-admission.md) |
| 2026-10-22 | `pal256-bnn-disambiguation` |  | [2026-10-22-pal256-bnn-disambiguation.md](2026-10-22-pal256-bnn-disambiguation.md) |
| 2026-10-22 | `pal256-argextrema-margins` |  | [2026-10-22-pal256-argextrema-margins.md](2026-10-22-pal256-argextrema-margins.md) |
| 2026-10-22 | `pal256-64hop-error-containment` |  | [2026-10-22-pal256-64hop-error-containment.md](2026-10-22-pal256-64hop-error-containment.md) |
| 2026-10-22 | `pal256-3sigma-statistical-gate` |  | [2026-10-22-pal256-3sigma-statistical-gate.md](2026-10-22-pal256-3sigma-statistical-gate.md) |
| 2026-10-22 | `math-compiler-stage-b-e1` |  | [2026-10-22-math-compiler-stage-b-e1.md](2026-10-22-math-compiler-stage-b-e1.md) |
| 2026-10-22 | `math-compiler-gap-matrix` |  | [2026-10-22-math-compiler-gap-matrix.md](2026-10-22-math-compiler-gap-matrix.md) |
| 2026-10-22 | `D-DRMC-5` |  | [2026-10-22-drmc-5-assoc-probe.md](2026-10-22-drmc-5-assoc-probe.md) |
| 2026-10-22 | `D-MPS-9` |  | [2026-10-22-d-mps-9-mork-oracle.md](2026-10-22-d-mps-9-mork-oracle.md) |
| 2026-10-22 | `coresearch-pal256-evidence-probes` |  | [2026-10-22-coresearch-pal256-evidence-probes.md](2026-10-22-coresearch-pal256-evidence-probes.md) |
| 2026-10-22 | `D-DRMC` |  | [2026-10-22-coresearch-drmc-stack.md](2026-10-22-coresearch-drmc-stack.md) |
| 2026-10-21 | `zero-copy-join-index-map` |  | [2026-10-21-zero-copy-join-index-map.md](2026-10-21-zero-copy-join-index-map.md) |
| 2026-10-21 | `D-RU-4` |  | [2026-10-21-u4-coaddressed-join.md](2026-10-21-u4-coaddressed-join.md) |
| 2026-10-21 | `D-RU-3` |  | [2026-10-21-u3-cross-rule-cse.md](2026-10-21-u3-cross-rule-cse.md) |
| 2026-10-21 | `D-RU-2` |  | [2026-10-21-u2-let-planes.md](2026-10-21-u2-let-planes.md) |
| 2026-10-21 | `tuple-zero-copy-council` |  | [2026-10-21-tuple-zero-copy-council.md](2026-10-21-tuple-zero-copy-council.md) |
| 2026-10-21 | `pg-classview-polyfill-map` |  | [2026-10-21-pg-classview-polyfill-map.md](2026-10-21-pg-classview-polyfill-map.md) |
| 2026-10-21 | `eval-egglog-datafrog-ascent` |  | [2026-10-21-eval-egglog-datafrog-ascent.md](2026-10-21-eval-egglog-datafrog-ascent.md) |
| 2026-10-21 | `dr256-iam-nested-groups` |  | [2026-10-21-dr256-iam-nested-groups.md](2026-10-21-dr256-iam-nested-groups.md) |
| 2026-10-21 | `d-tgb-4-receipt-replay` |  | [2026-10-21-d-tgb-4-receipt-replay.md](2026-10-21-d-tgb-4-receipt-replay.md) |
| 2026-10-21 | `D-RU-6-LAB-1` |  | [2026-10-21-d-ru-6-tile-walk-probe.md](2026-10-21-d-ru-6-tile-walk-probe.md) |
| 2026-10-21 | `D-RU-6-LAB-2` |  | [2026-10-21-d-ru-6-sparse-compute.md](2026-10-21-d-ru-6-sparse-compute.md) |
| 2026-10-21 | `D-RU-6-LAB-3` |  | [2026-10-21-d-ru-6-dirty-frontier.md](2026-10-21-d-ru-6-dirty-frontier.md) |
| 2026-10-21 | `D-RFT-1` |  | [2026-10-21-d-rft-d-lfa-0-assessment.md](2026-10-21-d-rft-d-lfa-0-assessment.md) |
| 2026-10-21 | `D-RFT-1-COMPOSE` |  | [2026-10-21-d-rft-1-typed-composition.md](2026-10-21-d-rft-1-typed-composition.md) |
| 2026-10-21 | `D-RFT-1-COST` |  | [2026-10-21-d-rft-1-cost-breakdown.md](2026-10-21-d-rft-1-cost-breakdown.md) |
| 2026-10-21 | `D-RFT-0` |  | [2026-10-21-d-rft-0-kleene-normalization.md](2026-10-21-d-rft-0-kleene-normalization.md) |
| 2026-10-21 | `D-RA-2` |  | [2026-10-21-d-ra-2-relalg-symbolic-repoint.md](2026-10-21-d-ra-2-relalg-symbolic-repoint.md) |
| 2026-10-21 | `D-QSP` |  | [2026-10-21-d-qsp-d-rft-d-lfa-classview-quack-plan.md](2026-10-21-d-qsp-d-rft-d-lfa-classview-quack-plan.md) |
| 2026-10-21 | `D-QSP-0` |  | [2026-10-21-d-qsp-0-scalar-aggregates-null.md](2026-10-21-d-qsp-0-scalar-aggregates-null.md) |
| 2026-10-21 | `D-GKAT-0` |  | [2026-10-21-d-gkat-0-probe.md](2026-10-21-d-gkat-0-probe.md) |
| 2026-10-21 | `D-CMR-6` |  | [2026-10-21-d-cmr-6-rule-catalogue.md](2026-10-21-d-cmr-6-rule-catalogue.md) |
| 2026-10-21 | `D-CMR-5` |  | [2026-10-21-d-cmr-5-rescope.md](2026-10-21-d-cmr-5-rescope.md) |
| 2026-10-21 | `D-CMR-2b` |  | [2026-10-21-d-cmr-2b-scratch-probe.md](2026-10-21-d-cmr-2b-scratch-probe.md) |
| 2026-10-21 | `D-CMR-2` |  | [2026-10-21-d-cmr-2-lowering.md](2026-10-21-d-cmr-2-lowering.md) |
| 2026-10-21 | `coresearch-plans-mapping-foresight` |  | [2026-10-21-coresearch-plans-mapping-foresight.md](2026-10-21-coresearch-plans-mapping-foresight.md) |
| 2026-10-21 | `D-RU-6` |  | [2026-10-21-coresearch-ms-vs-ns-folding.md](2026-10-21-coresearch-ms-vs-ns-folding.md) |
| 2026-10-21 | `coresearch-classview-algebra-polyfill` |  | [2026-10-21-coresearch-classview-algebra-polyfill.md](2026-10-21-coresearch-classview-algebra-polyfill.md) |
| 2026-10-21 | `classview-dr-iam` |  | [2026-10-21-classview-dr-iam.md](2026-10-21-classview-dr-iam.md) |
| 2026-10-20 | `D-RU-1` |  | [2026-10-20-u1-jc-batch.md](2026-10-20-u1-jc-batch.md) |
| 2026-10-20 | `thought-git-replay-api-write-rubicon` |  | [2026-10-20-thought-git-replay-api-write-rubicon.md](2026-10-20-thought-git-replay-api-write-rubicon.md) |
| 2026-10-20 | `ADR-2026-10-20-SIX` |  | [2026-10-20-six-decisions.md](2026-10-20-six-decisions.md) |
| 2026-10-20 | `relstore-quack-petgraph-plan` |  | [2026-10-20-relstore-quack-petgraph-plan.md](2026-10-20-relstore-quack-petgraph-plan.md) |
| 2026-10-20 | `D-RST` |  | [2026-10-20-relstore-geometry-not-graph-api.md](2026-10-20-relstore-geometry-not-graph-api.md) |
| 2026-10-20 | `recursive-perspective-rebinding` |  | [2026-10-20-recursive-perspective-rebinding.md](2026-10-20-recursive-perspective-rebinding.md) |
| 2026-10-20 | `prs-1601-1617-plan-links` |  | [2026-10-20-prs-1601-1617-plan-links.md](2026-10-20-prs-1601-1617-plan-links.md) |
| 2026-10-20 | `ledger-revision-1592-1634` |  | [2026-10-20-ledger-revision-1592-1634.md](2026-10-20-ledger-revision-1592-1634.md) |
| 2026-10-20 | `D-TGB` | thought git basics planned from the ideal state | [2026-10-20-d-tgb-thought-git-basics.md](2026-10-20-d-tgb-thought-git-basics.md) |
| 2026-10-20 | `D-TGB-0` |  | [2026-10-20-d-tgb-0-preregistration.md](2026-10-20-d-tgb-0-preregistration.md) |
| 2026-10-20 | `D-TGA-SLOT-AXIS` | thoughts are 64 slots, and the slot number is CE64's witness pointer | [2026-10-20-d-tga-slot-axis-witness-pointer.md](2026-10-20-d-tga-slot-axis-witness-pointer.md) |
| 2026-10-20 | `D-RPR` |  | [2026-10-20-d-rpr-consolidation-1624.md](2026-10-20-d-rpr-consolidation-1624.md) |
| 2026-10-20 | `D-RPR-1` |  | [2026-10-20-d-rpr-1-handoff-lab-demo.md](2026-10-20-d-rpr-1-handoff-lab-demo.md) |
| 2026-10-20 | `D-RMAP-DIR-1-R2` |  | [2026-10-20-d-rmap-dir-1-round-2-focus-geometry.md](2026-10-20-d-rmap-dir-1-round-2-focus-geometry.md) |
| 2026-10-20 | `D-RMAP-DIR-1` |  | [2026-10-20-d-rmap-dir-1-membership-closure-focus.md](2026-10-20-d-rmap-dir-1-membership-closure-focus.md) |
| 2026-10-20 | `D-RMAP-2` |  | [2026-10-20-d-rmap-2-tile-gemm-cell.md](2026-10-20-d-rmap-2-tile-gemm-cell.md) |
| 2026-10-20 | `D-RMAP-2-AMX` |  | [2026-10-20-d-rmap-2-amx-tier.md](2026-10-20-d-rmap-2-amx-tier.md) |
| 2026-10-20 | `D-RMAP-2-AMX-RERUN` | §5a-AMX re-measured on a second AMX host | [2026-10-20-d-rmap-2-amx-remeasured.md](2026-10-20-d-rmap-2-amx-remeasured.md) |
| 2026-10-20 | `D-RELALG-UNIFIED` |  | [2026-10-20-d-relalg-unified.md](2026-10-20-d-relalg-unified.md) |
| 2026-10-20 | `D-CMR-1` |  | [2026-10-20-d-cmr-1-set-algebra.md](2026-10-20-d-cmr-1-set-algebra.md) |
| 2026-10-20 | `D-SRAM-2` |  | [2026-10-20-crepe-rule-optimizer-spike.md](2026-10-20-crepe-rule-optimizer-spike.md) |
| 2026-10-20 | `ce64-isa-not-storage` |  | [2026-10-20-ce64-isa-not-storage.md](2026-10-20-ce64-isa-not-storage.md) |
| 2026-10-20 | `arm-b-prepare` |  | [2026-10-20-arm-b-prepare.md](2026-10-20-arm-b-prepare.md) |
| 2026-10-19 | `post-merge-recovery-1601-1617` |  | [2026-10-19-post-merge-recovery-1601-1617.md](2026-10-19-post-merge-recovery-1601-1617.md) |
| 2026-10-19 | `native-join-relationship-table` |  | [2026-10-19-native-join-relationship-table.md](2026-10-19-native-join-relationship-table.md) |
| 2026-10-19 | `mork-pathmap-schnellverschluss` |  | [2026-10-19-mork-pathmap-schnellverschluss.md](2026-10-19-mork-pathmap-schnellverschluss.md) |
| 2026-10-19 | `D-RMAP-1A` |  | [2026-10-19-d-rmap-thought-git-versioning.md](2026-10-19-d-rmap-thought-git-versioning.md) |
| 2026-10-19 | `D-RMAP-1` |  | [2026-10-19-d-rmap-implicit-relationship-register.md](2026-10-19-d-rmap-implicit-relationship-register.md) |
| 2026-10-19 | `D-RMAP` |  | [2026-10-19-d-rmap-focus-probe.md](2026-10-19-d-rmap-focus-probe.md) |
| 2026-10-17 | `thinking-tables-wiring` |  | [2026-10-17-thinking-tables-wiring.md](2026-10-17-thinking-tables-wiring.md) |
| 2026-10-17 | `D-ASM-11` |  | [2026-10-17-pgring-idea-catalogue.md](2026-10-17-pgring-idea-catalogue.md) |
| 2026-10-17 | `epistemic-frontier-clicks` |  | [2026-10-17-epistemic-frontier-clicks.md](2026-10-17-epistemic-frontier-clicks.md) |
| 2026-10-17 | `coresearch-simpson-epistemic` |  | [2026-10-17-coresearch-simpson-epistemic.md](2026-10-17-coresearch-simpson-epistemic.md) |
| 2026-10-17 | `ce64-one-layout-moore-synapse-membrane` |  | [2026-10-17-ce64-one-layout-moore-synapse-membrane.md](2026-10-17-ce64-one-layout-moore-synapse-membrane.md) |
| 2026-10-16 | `wcoj-probes-1-3` |  | [2026-10-16-wcoj-probes-1-3.md](2026-10-16-wcoj-probes-1-3.md) |
| 2026-10-16 | `wcoj-closing-atoms-council` |  | [2026-10-16-wcoj-closing-atoms-council.md](2026-10-16-wcoj-closing-atoms-council.md) |
| 2026-10-16 | `synergy-map-since-1579` |  | [2026-10-16-synergy-map-since-1579.md](2026-10-16-synergy-map-since-1579.md) |
| 2026-10-16 | `synergy-map-since-1011` |  | [2026-10-16-synergy-map-since-1011.md](2026-10-16-synergy-map-since-1011.md) |
| 2026-10-16 | `opencog-oracle-scope` |  | [2026-10-16-opencog-oracle-scope.md](2026-10-16-opencog-oracle-scope.md) |
| 2026-10-16 | `D-ASM-1` |  | [2026-10-16-metta-datalog-assimilation-council-v3.md](2026-10-16-metta-datalog-assimilation-council-v3.md) |
| 2026-10-16 | `ledger-update-dedup-1579` |  | [2026-10-16-ledger-update-dedup-1579.md](2026-10-16-ledger-update-dedup-1579.md) |
| 2026-10-16 | `ledger-revision-after-1576` |  | [2026-10-16-ledger-revision-after-1576.md](2026-10-16-ledger-revision-after-1576.md) |
| 2026-10-16 | `ledger-revision-1582-1591` |  | [2026-10-16-ledger-revision-1582-1591.md](2026-10-16-ledger-revision-1582-1591.md) |
| 2026-10-16 | `grammar-coordinates-annotation-wiring` |  | [2026-10-16-grammar-coordinates-annotation-wiring.md](2026-10-16-grammar-coordinates-annotation-wiring.md) |
| 2026-10-16 | `D-HOLO-H14d` |  | [2026-10-16-d-holo-h14d-logic-mask-read.md](2026-10-16-d-holo-h14d-logic-mask-read.md) |
| 2026-10-16 | `D-CGW-1` |  | [2026-10-16-d-cgw-1-orientation-contract.md](2026-10-16-d-cgw-1-orientation-contract.md) |
| 2026-10-16 | `coresearch-wcoj-leapfrog` |  | [2026-10-16-coresearch-wcoj-leapfrog.md](2026-10-16-coresearch-wcoj-leapfrog.md) |
| 2026-10-16 | `board-catchup-open-items` |  | [2026-10-16-board-catchup-open-items.md](2026-10-16-board-catchup-open-items.md) |
| 2026-10-16 | `D-ASM` |  | [2026-10-16-asm-accepted-proposals.md](2026-10-16-asm-accepted-proposals.md) |
| 2026-10-15 | `nars-metta-ce64-mapping-inventory` |  | [2026-10-15-nars-metta-ce64-mapping-inventory.md](2026-10-15-nars-metta-ce64-mapping-inventory.md) |
| 2026-10-15 | `D-ASM-0` |  | [2026-10-15-metta-datalog-assimilation-plan.md](2026-10-15-metta-datalog-assimilation-plan.md) |
| 2026-10-15 | `ledger-correction-wire-contract` |  | [2026-10-15-ledger-correction-wire-contract.md](2026-10-15-ledger-correction-wire-contract.md) |
| 2026-10-15 | `givens-layer` |  | [2026-10-15-givens-layer.md](2026-10-15-givens-layer.md) |
| 2026-10-15 | `epi-trust-is-topology-vocabulary` |  | [2026-10-15-epi-trust-is-topology-vocabulary.md](2026-10-15-epi-trust-is-topology-vocabulary.md) |
| 2026-10-15 | `D-WAL` | `LanceCycleWriter` vs the lancedb 0.40 MemWAL write path (measured) | [2026-10-15-d-wal-shootout.md](2026-10-15-d-wal-shootout.md) |
| 2026-10-15 | `D-HOLO-H14c` | Thought-first reads: tables consulted == requested lanes for any touched count; C vs B mixed; uniform 1 % positional tables ≈ 93× payload resident; Lance scattered masks cut rows, not bytes; stale maps omit silently | [2026-10-15-d-holo-h14c-thought-first.md](2026-10-15-d-holo-h14c-thought-first.md) |
| 2026-10-15 | `D-HOLO-H14b` |  | [2026-10-15-d-holo-h14b-lane-mask.md](2026-10-15-d-holo-h14b-lane-mask.md) |
| 2026-10-15 | `D-HOLO-H14` |  | [2026-10-15-d-holo-h14-lane-storage.md](2026-10-15-d-holo-h14-lane-storage.md) |
| 2026-10-14 | `revision-layer-invariants` |  | [2026-10-14-revision-layer-invariants.md](2026-10-14-revision-layer-invariants.md) |
| 2026-10-14 | `D-MTP-0` | where Hyperon/MeTTa attaches to the masking-algebra polyfill | [2026-10-14-metta-polyfill-map.md](2026-10-14-metta-polyfill-map.md) |
| 2026-10-14 | `ledger-revision-after-1553` |  | [2026-10-14-ledger-revision-after-1553.md](2026-10-14-ledger-revision-after-1553.md) |
| 2026-10-14 | `lane-trie-economics` |  | [2026-10-14-lane-trie-economics.md](2026-10-14-lane-trie-economics.md) |
| 2026-10-14 | `D-NALP-4` |  | [2026-10-14-isa-truth-exact-codes.md](2026-10-14-isa-truth-exact-codes.md) |
| 2026-10-14 | `identity-sessions-morton` |  | [2026-10-14-identity-sessions-morton.md](2026-10-14-identity-sessions-morton.md) |
| 2026-10-14 | `delta-granularity-economics` |  | [2026-10-14-delta-granularity-economics.md](2026-10-14-delta-granularity-economics.md) |
| 2026-10-14 | `D-MTP-1b` | the hop as a range (measured) | [2026-10-14-d-mtp-1b-range-hop.md](2026-10-14-d-mtp-1b-range-hop.md) |
| 2026-10-14 | `D-MTP-1` | the MeTTa two-hop join through Quack Semijoin (measured) | [2026-10-14-d-mtp-1-join.md](2026-10-14-d-mtp-1-join.md) |
| 2026-10-14 | `D-HOLO-H6c` | group-count crossover, group switch, declared construction (measured) | [2026-10-14-d-holo-h6c.md](2026-10-14-d-holo-h6c.md) |
| 2026-10-14 | `D-HOLO-H6b` | normal forms on the Context × Operation tile (measured) | [2026-10-14-d-holo-h6b.md](2026-10-14-d-holo-h6b.md) |
| 2026-10-14 | `D-HOLO` |  | [2026-10-14-d-holo-falsifiers.md](2026-10-14-d-holo-falsifiers.md) |
| 2026-10-14 | `coverage-orientation` |  | [2026-10-14-coverage-orientation.md](2026-10-14-coverage-orientation.md) |
| 2026-10-13 | `D-PROD-V4` |  | [2026-10-13-production-targets-v4.md](2026-10-13-production-targets-v4.md) |
| 2026-10-12 | `D-SAG-1` |  | [2026-10-12-software-awareness-graph.md](2026-10-12-software-awareness-graph.md) |
| 2026-10-12 | `D-CMR-RESET` | method layer was a second algebra beside the folds and slower than a row loop (430–480 µs vs 283 µs); moved to backup, rebuild as bindings over existing folds | [2026-10-12-session-reset-inventory.md](2026-10-12-session-reset-inventory.md) |
| 2026-10-12 | `D-SAG-5-0` | Post-#1509 SAG self-querying, provenance and limited attention with NARS/Hyperon/PLN comparisons; research prompt and high-signal falsifiers | [2026-10-12-sag-reflexive-cognition-research.md](2026-10-12-sag-reflexive-cognition-research.md) |
| 2026-10-12 | `D-SAG-CAP-1` | `ProposedMethod` canonical over six SAG PRs; one four-state status; stale multi-hop claims corrected | [2026-10-12-sag-capstone-alignment.md](2026-10-12-sag-capstone-alignment.md) |
| 2026-10-12 | `D-CMH-G1-6` |  | [2026-10-12-ordered-conditions-and-extrema.md](2026-10-12-ordered-conditions-and-extrema.md) |
| 2026-10-12 | `opencog-pln-entropy-research-map` | Source inventory and falsifiable PLN/ECAN/Shannon/Moore attention comparison: entropy target, evidence overlap, graph projection, resource fairness | [2026-10-12-opencog-pln-entropy-research-map.md](2026-10-12-opencog-pln-entropy-research-map.md) |
| 2026-10-12 | `nars-self-evidence-literature` | NARS internal trace versus evidence, Jøsang dependent/independent fusion and fission, and the snapshot-stable fold assumption; source-grounded red tests for merged #1496 | [2026-10-12-nars-self-evidence-literature.md](2026-10-12-nars-self-evidence-literature.md) |
| 2026-10-12 | `D-NALP-1` |  | [2026-10-12-nal-coordinate-queries.md](2026-10-12-nal-coordinate-queries.md) |
| 2026-10-12 | `D-SAG-CF-1` | counterfactual dependency = factual W0 vs detached W_X; RFC + Boolean smoke oracle (F0/F7/F8 unverified) | [2026-10-12-inverted-temporal-ablation.md](2026-10-12-inverted-temporal-ablation.md) |
| 2026-10-12 | `D-IAM-SAG-0` | IAM categories as read-only projections over dir_sim/OGAR/SAG; observed != inferred != authorized | [2026-10-12-iam-substrate-sag-dir-sim.md](2026-10-12-iam-substrate-sag-dir-sim.md) |
| 2026-10-12 | `hyperon-metta-lg-translation` | Hyperon/MeTTa to LG sibling map: atom/hypergraph roundtrip, binding and rewrite parity, typed folds, scoped effects and 15 open questions | [2026-10-12-hyperon-metta-lg-translation.md](2026-10-12-hyperon-metta-lg-translation.md) |
| 2026-10-12 | `D-CMH-G1-4a` |  | [2026-10-12-functional-relation-carrier.md](2026-10-12-functional-relation-carrier.md) |
| 2026-10-12 | `D-CMH-G1-4b` |  | [2026-10-12-edge-table-anchor-distinct.md](2026-10-12-edge-table-anchor-distinct.md) |
| 2026-10-12 | `D-CMH-0` | Class × Schema × Methods activation connects HotPlug, WideFieldMask, Quack and R2IL without a second registry | [2026-10-12-d-cmh-0-class-method-hotplug-activation.md](2026-10-12-d-cmh-0-class-method-hotplug-activation.md) |
| 2026-10-12 | `D-CMH-1` |  | [2026-10-12-class-method-polyfill-ledger.md](2026-10-12-class-method-polyfill-ledger.md) |
| 2026-10-12 | `D-HL-0` | CE64 hypothesis layers: plateau of the design (opaque LE bytes, 64 sparse-delta layers merged on read, Narsese-parallel validation), 8 design-vs-code conflicts, 9 unification hypotheses | [2026-10-12-ce64-hypothesis-layers-plateau.md](2026-10-12-ce64-hypothesis-layers-plateau.md) |
| 2026-10-11 | `D-TELEPORT-0` |  | [2026-10-11-teleport-probe-source-restriction.md](2026-10-11-teleport-probe-source-restriction.md) |
| 2026-10-11 | `synergy-ledger-classid-hotplug` |  | [2026-10-11-synergy-ledger-classid-hotplug.md](2026-10-11-synergy-ledger-classid-hotplug.md) |
| 2026-10-11 | `D-RESIDUE-FP-0` |  | [2026-10-11-residue-fixed-point.md](2026-10-11-residue-fixed-point.md) |
| 2026-10-11 | `research-recovery-reports` |  | [2026-10-11-research-recovery-reports.md](2026-10-11-research-recovery-reports.md) |
| 2026-10-11 | `D-PHOTO-0` |  | [2026-10-11-photo-probe-64-populations.md](2026-10-11-photo-probe-64-populations.md) |
| 2026-10-11 | `D-NAL-AUDIT-0` |  | [2026-10-11-nal-recipe-audit.md](2026-10-11-nal-recipe-audit.md) |
| 2026-10-11 | `D-MATURATION3-0` |  | [2026-10-11-maturation3-ladder-probe.md](2026-10-11-maturation3-ladder-probe.md) |
| 2026-10-11 | `D-TELEPORT-2` |  | [2026-10-11-lance-source-probe.md](2026-10-11-lance-source-probe.md) |
| 2026-10-11 | `coresearch-labels-address-lifetime` |  | [2026-10-11-coresearch-labels-address-lifetime.md](2026-10-11-coresearch-labels-address-lifetime.md) |
| 2026-10-11 | `coresearch-instance-authz` |  | [2026-10-11-coresearch-instance-authz.md](2026-10-11-coresearch-instance-authz.md) |
| 2026-10-10 | `D-XGP-8` |  | [2026-10-10-woa-anchors-timesheet.md](2026-10-10-woa-anchors-timesheet.md) |
| 2026-10-10 | `D-HPR-0` |  | [2026-10-10-v3-mandatory-hotplug-reading.md](2026-10-10-v3-mandatory-hotplug-reading.md) |
| 2026-10-10 | `split-tunnel-sparse-append-resident-fold` | Sparse append on write, resident fold on read: history 0.72 ms vs 336 ms scanning Lance; Lance read once, at replay; never compacted | [2026-10-10-split-tunnel-sparse-append-resident-fold.md](2026-10-10-split-tunnel-sparse-append-resident-fold.md) |
| 2026-10-10 | `render-classid-reversal-audit` |  | [2026-10-10-render-classid-reversal-audit.md](2026-10-10-render-classid-reversal-audit.md) |
| 2026-10-10 | `E-W2-SPACE-AXIS-CUSTOM-SPACE-LEAVES-THE-CLASSID-1` | W2's space axis is decided: fixed spaces 0–3 stay in the classid, custom spaces move to the payload or edge | [2026-10-10-e-w2-space-axis-custom-space-leaves-the-classid-1.md](2026-10-10-e-w2-space-axis-custom-space-leaves-the-classid-1.md) |
| 2026-10-10 | `D-XGP-3-BILLABLE` |  | [2026-10-10-d-xgp-3-billable-converted.md](2026-10-10-d-xgp-3-billable-converted.md) |
| 2026-10-10 | `D-XGP-2` |  | [2026-10-10-d-xgp-2-hotplug-billable-work-entry.md](2026-10-10-d-xgp-2-hotplug-billable-work-entry.md) |
| 2026-10-10 | `D-XGP-2-SHIPPED` |  | [2026-10-10-d-xgp-2-basis-shipped.md](2026-10-10-d-xgp-2-basis-shipped.md) |
| 2026-10-10 | `D-XGP-1` |  | [2026-10-10-d-xgp-1-cats-binder-canonical-front.md](2026-10-10-d-xgp-1-cats-binder-canonical-front.md) |
| 2026-10-10 | `D-XGP-0` | SAP and Odoo share a type, not a meaning | [2026-10-10-d-xgp-0-cross-glove-inventory.md](2026-10-10-d-xgp-0-cross-glove-inventory.md) |
| 2026-10-10 | `D-SELF-CALIBRATING-LAB-1` |  | [2026-10-10-d-self-calibrating-lab-1.md](2026-10-10-d-self-calibrating-lab-1.md) |
| 2026-10-10 | `D-SELF-CALIBRATING-LAB-0` |  | [2026-10-10-d-self-calibrating-lab-0.md](2026-10-10-d-self-calibrating-lab-0.md) |
| 2026-10-10 | `D-RPF-P5` |  | [2026-10-10-d-rpf-p5-nars-beta-correspondence.md](2026-10-10-d-rpf-p5-nars-beta-correspondence.md) |
| 2026-10-10 | `D-RPF-G2` |  | [2026-10-10-d-rpf-g2-law-a-boundary.md](2026-10-10-d-rpf-g2-law-a-boundary.md) |
| 2026-10-10 | `D-LAB-P1` |  | [2026-10-10-d-lab-p1-certified-argmax-gomoku.md](2026-10-10-d-lab-p1-certified-argmax-gomoku.md) |
| 2026-10-10 | `classid-layout-ruling` |  | [2026-10-10-classid-layout-ruling.md](2026-10-10-classid-layout-ruling.md) |
| 2026-10-09 | `D-SCF-CARE-PAIR-0` |  | [2026-10-09-d-scf-care-pair-0-crossing-counterfactuals.md](2026-10-09-d-scf-care-pair-0-crossing-counterfactuals.md) |
| 2026-10-09 | `D-RPF-TABLE-1` |  | [2026-10-09-d-rpf-table-1-fast-path-cost.md](2026-10-09-d-rpf-table-1-fast-path-cost.md) |
| 2026-10-09 | `D-RPF-CONF-0` |  | [2026-10-09-d-rpf-conf-0-confidence-surface.md](2026-10-09-d-rpf-conf-0-confidence-surface.md) |
| 2026-10-09 | `D-MOORE-OBSERVABLE-FIRST-0` |  | [2026-10-09-d-moore-observable-first-0.md](2026-10-09-d-moore-observable-first-0.md) |
| 2026-10-08 | `register128-signed-readings` |  | [2026-10-08-register128-signed-readings.md](2026-10-08-register128-signed-readings.md) |
| 2026-10-08 | `D-ART-2` |  | [2026-10-08-recipe-probe-phaselut-foldcost.md](2026-10-08-recipe-probe-phaselut-foldcost.md) |
| 2026-10-08 | `rbac-nested-scope-path` |  | [2026-10-08-rbac-nested-scope-path.md](2026-10-08-rbac-nested-scope-path.md) |
| 2026-10-08 | `rbac-membership-scope` |  | [2026-10-08-rbac-membership-scope.md](2026-10-08-rbac-membership-scope.md) |
| 2026-10-08 | `rbac-hotplug-socket` |  | [2026-10-08-rbac-hotplug-socket.md](2026-10-08-rbac-hotplug-socket.md) |
| 2026-10-08 | `D-PHT-1` |  | [2026-10-08-phasor-trig-probe.md](2026-10-08-phasor-trig-probe.md) |
| 2026-10-08 | `moore-nars16-isa-visible-representation` |  | [2026-10-08-moore-nars16-isa-visible-representation.md](2026-10-08-moore-nars16-isa-visible-representation.md) |
| 2026-10-08 | `D-MOORE-NARS-0` |  | [2026-10-08-moore-nars-0-recipe-learning-gomoku.md](2026-10-08-moore-nars-0-recipe-learning-gomoku.md) |
| 2026-10-08 | `D-MHB-2` |  | [2026-10-08-mexhat-df-choice.md](2026-10-08-mexhat-df-choice.md) |
| 2026-10-08 | `D-MHB-1` |  | [2026-10-08-mexhat-bucket-cascade-probe.md](2026-10-08-mexhat-bucket-cascade-probe.md) |
| 2026-10-08 | `hhtl-nars-moore-value-tenants` |  | [2026-10-08-hhtl-nars-moore-value-tenants.md](2026-10-08-hhtl-nars-moore-value-tenants.md) |
| 2026-10-08 | `D-RPF-9` |  | [2026-10-08-fold-join-deforestation-probe.md](2026-10-08-fold-join-deforestation-probe.md) |
| 2026-10-08 | `D-RPF-0` |  | [2026-10-08-d-rpf-0-resident-ce64-predicate.md](2026-10-08-d-rpf-0-resident-ce64-predicate.md) |
| 2026-10-08 | `coresearch-ce64-moore-masking-wiring` |  | [2026-10-08-coresearch-ce64-moore-masking-wiring.md](2026-10-08-coresearch-ce64-moore-masking-wiring.md) |
| 2026-10-08 | `coresearch-ce64-bf16-for-thinking` |  | [2026-10-08-coresearch-ce64-bf16-for-thinking.md](2026-10-08-coresearch-ce64-bf16-for-thinking.md) |
| 2026-10-08 | `ce64-isa-register-contract` |  | [2026-10-08-ce64-isa-register-contract.md](2026-10-08-ce64-isa-register-contract.md) |
| 2026-10-08 | `D-ART-1` |  | [2026-10-08-algebraic-recipe-probe.md](2026-10-08-algebraic-recipe-probe.md) |
| 2026-10-07 | `tinker-janus-fold-harvest` | TinkerPop bulk = K (GroupReduce), ONE_BULK = S, GValue pinning = bundle invalidation; JanusGraph slice = OrderedLaneWitness→Range (30–38×); no new V4 op | [2026-10-07-tinker-janus-fold-harvest.md](2026-10-07-tinker-janus-fold-harvest.md) |
| 2026-10-07 | `selector-seq-aware-coverage` |  | [2026-10-07-selector-seq-aware-coverage.md](2026-10-07-selector-seq-aware-coverage.md) |
| 2026-10-07 | `D-PUZZLE-ATTN-0` |  | [2026-10-07-puzzle-attn-0-entropy-attention-crosswords.md](2026-10-07-puzzle-attn-0-entropy-attention-crosswords.md) |
| 2026-10-07 | `D-PUZZLE-0` |  | [2026-10-07-puzzle-0-sudoku-population-fold.md](2026-10-07-puzzle-0-sudoku-population-fold.md) |
| 2026-10-07 | `D-PUZZLE-0-XWORD` |  | [2026-10-07-puzzle-0-crossword-same-algebra.md](2026-10-07-puzzle-0-crossword-same-algebra.md) |
| 2026-10-07 | `D-PUZZLE-0-XWORD-REAL` |  | [2026-10-07-puzzle-0-crossword-real-words.md](2026-10-07-puzzle-0-crossword-real-words.md) |
| 2026-10-07 | `D-PUZZLE-0-XWORD-MASK` |  | [2026-10-07-puzzle-0-crossword-mask-propagation.md](2026-10-07-puzzle-0-crossword-mask-propagation.md) |
| 2026-10-07 | `D-PEARL-PROD-0` |  | [2026-10-07-pearl-prod-0-production-wiring.md](2026-10-07-pearl-prod-0-production-wiring.md) |
| 2026-10-07 | `D-PEARL-IO-0` |  | [2026-10-07-pearl-io-0-ladder-in-and-out-of-ce64.md](2026-10-07-pearl-io-0-ladder-in-and-out-of-ce64.md) |
| 2026-10-07 | `gated-gather-bit-schedule` | Production gather is 3.8× slow from a per-row branch; bit-gated visitation wins or ties at every density; ordinal vectors never win (R1 holds) | [2026-10-07-gated-gather-bit-schedule.md](2026-10-07-gated-gather-bit-schedule.md) |
| 2026-10-07 | `D-EPI-MIG-INVENTORY` |  | [2026-10-07-epi-mig-inventory.md](2026-10-07-epi-mig-inventory.md) |
| 2026-10-07 | `D-EPI-CANON-0` |  | [2026-10-07-epi-mig-0.md](2026-10-07-epi-mig-0.md) |
| 2026-10-07 | `D-EPI-POP-0` |  | [2026-10-07-epi-legacy-deprojection.md](2026-10-07-epi-legacy-deprojection.md) |
| 2026-10-07 | `dir-sim-v4-active` |  | [2026-10-07-dir-sim-v4-active.md](2026-10-07-dir-sim-v4-active.md) |
| 2026-10-07 | `dir-sim-proxy-relation` |  | [2026-10-07-dir-sim-proxy-relation.md](2026-10-07-dir-sim-proxy-relation.md) |
| 2026-10-07 | `dir-sim-node-properties` |  | [2026-10-07-dir-sim-node-properties.md](2026-10-07-dir-sim-node-properties.md) |
| 2026-10-07 | `dir-sim-mail-recipient-owner` |  | [2026-10-07-dir-sim-mail-recipient-owner.md](2026-10-07-dir-sim-mail-recipient-owner.md) |
| 2026-10-07 | `dir-sim-exchange-recipients` |  | [2026-10-07-dir-sim-exchange-recipients.md](2026-10-07-dir-sim-exchange-recipients.md) |
| 2026-10-07 | `dir-sim-address-space` |  | [2026-10-07-dir-sim-address-space.md](2026-10-07-dir-sim-address-space.md) |
| 2026-10-07 | `D-CTX-7` |  | [2026-10-07-ctx7-revision-writer-for-epistemic-state.md](2026-10-07-ctx7-revision-writer-for-epistemic-state.md) |
| 2026-10-07 | `D-CE64-STAUNEN-0` |  | [2026-10-07-ce64-staunen-0-surprisal-scheduler.md](2026-10-07-ce64-staunen-0-surprisal-scheduler.md) |
| 2026-10-07 | `D-CE64-LOOP-0` |  | [2026-10-07-ce64-loop-0-self-orchestration.md](2026-10-07-ce64-loop-0-self-orchestration.md) |
| 2026-10-07 | `D-CE64-CYCLE-0` |  | [2026-10-07-ce64-cycle-0-cross-cycle-executor.md](2026-10-07-ce64-cycle-0-cross-cycle-executor.md) |
| 2026-10-07 | `bind-bundle-gated-gather` | One bound query, five routes, identical answers; the semijoin is never gated and dominates; a gated mask gather beats a selection vector (R1 survives) | [2026-10-07-bind-bundle-gated-gather.md](2026-10-07-bind-bundle-gated-gather.md) |
| 2026-10-07 | `aperture16-u64-word-schedule` | The u16 view of the 64K mask is free but 1.3–2.3× slower per layout as a schedule than u64 words; extent × mask compose; the exact next-frontier mask beats a u16 target histogram; no new carrier or opcode | [2026-10-07-aperture16-u64-word-schedule.md](2026-10-07-aperture16-u64-word-schedule.md) |
| 2026-10-06 | `v3-v4-dual-reading-round3` |  | [2026-10-06-v3-v4-dual-reading-round3.md](2026-10-06-v3-v4-dual-reading-round3.md) |
| 2026-10-06 | `D-ANCESTRY-K1-0` |  | [2026-10-06-streamdto-circuit-ancestry.md](2026-10-06-streamdto-circuit-ancestry.md) |
| 2026-10-06 | `D-SPOG-W-0` |  | [2026-10-06-spog-witness-sub-context.md](2026-10-06-spog-witness-sub-context.md) |
| 2026-10-06 | `spofc-do-learn-as-compile-round6` |  | [2026-10-06-spofc-do-learn-as-compile-round6.md](2026-10-06-spofc-do-learn-as-compile-round6.md) |
| 2026-10-06 | `D-MBX-CUTOVER-0` |  | [2026-10-06-shaderdriver-bindspace-cutover.md](2026-10-06-shaderdriver-bindspace-cutover.md) |
| 2026-10-06 | `D-GSO-6` |  | [2026-10-06-selector-revision-wired.md](2026-10-06-selector-revision-wired.md) |
| 2026-10-06 | `selector-observations-wired` |  | [2026-10-06-selector-observations-wired.md](2026-10-06-selector-observations-wired.md) |
| 2026-10-06 | `selector-local-disagreement-wired` |  | [2026-10-06-selector-local-disagreement-wired.md](2026-10-06-selector-local-disagreement-wired.md) |
| 2026-10-06 | `D-GSO-7a` |  | [2026-10-06-reasoning-band-as-relational-certification.md](2026-10-06-reasoning-band-as-relational-certification.md) |
| 2026-10-06 | `quack-r2il-one-evaluator-round4` |  | [2026-10-06-quack-r2il-one-evaluator-round4.md](2026-10-06-quack-r2il-one-evaluator-round4.md) |
| 2026-10-06 | `D-MORTON-0` |  | [2026-10-06-morton8x8-checked-address.md](2026-10-06-morton8x8-checked-address.md) |
| 2026-10-06 | `diff-plateau-as-expression-round5` |  | [2026-10-06-diff-plateau-as-expression-round5.md](2026-10-06-diff-plateau-as-expression-round5.md) |
| 2026-10-06 | `dav-resident-reading-round2` |  | [2026-10-06-dav-resident-reading-round2.md](2026-10-06-dav-resident-reading-round2.md) |
| 2026-10-06 | `dav-carrier-invariance-quack` |  | [2026-10-06-dav-carrier-invariance-quack.md](2026-10-06-dav-carrier-invariance-quack.md) |
| 2026-10-06 | `D-CE64-NEXTSTATE-0` |  | [2026-10-06-ce64-nextstate-register.md](2026-10-06-ce64-nextstate-register.md) |
| 2026-10-06 | `D-CE64-TIME-0` |  | [2026-10-06-ce64-cycle-survival.md](2026-10-06-ce64-cycle-survival.md) |
| 2026-10-06 | `D-ALPHA-G-0` |  | [2026-10-06-alpha-world-provenance-and-witness-angle.md](2026-10-06-alpha-world-provenance-and-witness-angle.md) |
| 2026-10-06 | `D-GSO-AFF-0` |  | [2026-10-06-affordance-measurement.md](2026-10-06-affordance-measurement.md) |
| 2026-10-05 | `text-to-numeric-boundary-inventory` |  | [2026-10-05-text-to-numeric-boundary-inventory.md](2026-10-05-text-to-numeric-boundary-inventory.md) |
| 2026-10-05 | `report-pair-key-and-stack-recon` |  | [2026-10-05-report-pair-key-and-stack-recon.md](2026-10-05-report-pair-key-and-stack-recon.md) |
| 2026-10-05 | `quack-two-world-frontend` |  | [2026-10-05-quack-two-world-frontend.md](2026-10-05-quack-two-world-frontend.md) |
| 2026-10-05 | `quack-storage-portability` |  | [2026-10-05-quack-storage-portability.md](2026-10-05-quack-storage-portability.md) |
| 2026-10-05 | `quack-sql-null-3vl` |  | [2026-10-05-quack-sql-null-3vl.md](2026-10-05-quack-sql-null-3vl.md) |
| 2026-10-05 | `fold-contract-and-keyed-sink-merge` |  | [2026-10-05-fold-contract-and-keyed-sink-merge.md](2026-10-05-fold-contract-and-keyed-sink-merge.md) |
| 2026-10-04 | `D-LXC-22` |  | [2026-10-04-wordnet-clam-chaoda-scope-and-grammar-read-params.md](2026-10-04-wordnet-clam-chaoda-scope-and-grammar-read-params.md) |
| 2026-10-04 | `D-HPS-1` |  | [2026-10-04-spog-slab-hotplug-resolution.md](2026-10-04-spog-slab-hotplug-resolution.md) |
| 2026-10-04 | `D-HPS-2` |  | [2026-10-04-resolve-once-population-execution.md](2026-10-04-resolve-once-population-execution.md) |
| 2026-10-04 | `D-LXC-29-R` |  | [2026-10-04-register128-bounded-power-sums.md](2026-10-04-register128-bounded-power-sums.md) |
| 2026-10-04 | `D-LXC-25` |  | [2026-10-04-deepnsm-v2-wechsel-lane-quorum.md](2026-10-04-deepnsm-v2-wechsel-lane-quorum.md) |
| 2026-10-04 | `D-LXC-27` |  | [2026-10-04-deepnsm-v2-unseen-noun-gender.md](2026-10-04-deepnsm-v2-unseen-noun-gender.md) |
| 2026-10-04 | `D-LXC-29` |  | [2026-10-04-deepnsm-v2-tenant-rails-6-vs-8.md](2026-10-04-deepnsm-v2-tenant-rails-6-vs-8.md) |
| 2026-10-04 | `D-LXC-20` |  | [2026-10-04-deepnsm-v2-satzklammer-frageprobe.md](2026-10-04-deepnsm-v2-satzklammer-frageprobe.md) |
| 2026-10-04 | `D-LXC-19` |  | [2026-10-04-deepnsm-v2-rule-quorum.md](2026-10-04-deepnsm-v2-rule-quorum.md) |
| 2026-10-04 | `D-LXC-18` |  | [2026-10-04-deepnsm-v2-question-test-2cube-and-blast-radius.md](2026-10-04-deepnsm-v2-question-test-2cube-and-blast-radius.md) |
| 2026-10-04 | `D-LXC-24` |  | [2026-10-04-deepnsm-v2-prepositional-object-detector.md](2026-10-04-deepnsm-v2-prepositional-object-detector.md) |
| 2026-10-04 | `D-LXC-13` |  | [2026-10-04-deepnsm-v2-predicate-by-position.md](2026-10-04-deepnsm-v2-predicate-by-position.md) |
| 2026-10-04 | `D-LXC-14` |  | [2026-10-04-deepnsm-v2-position-rules-on-ud-gold.md](2026-10-04-deepnsm-v2-position-rules-on-ud-gold.md) |
| 2026-10-04 | `D-LXC-16` |  | [2026-10-04-deepnsm-v2-learned-position-table.md](2026-10-04-deepnsm-v2-learned-position-table.md) |
| 2026-10-04 | `D-LXC-15` |  | [2026-10-04-deepnsm-v2-kjv-silver-labels-from-luther.md](2026-10-04-deepnsm-v2-kjv-silver-labels-from-luther.md) |
| 2026-10-04 | `D-LXC-17` |  | [2026-10-04-deepnsm-v2-german-tekamolo-verb-position.md](2026-10-04-deepnsm-v2-german-tekamolo-verb-position.md) |
| 2026-10-04 | `D-LXC-26` |  | [2026-10-04-deepnsm-v2-gender-number-case.md](2026-10-04-deepnsm-v2-gender-number-case.md) |
| 2026-10-04 | `D-LXC-23` |  | [2026-10-04-deepnsm-v2-first-probes-from-the-grammar-map.md](2026-10-04-deepnsm-v2-first-probes-from-the-grammar-map.md) |
| 2026-10-04 | `D-LXC-28` |  | [2026-10-04-deepnsm-v2-dereko-and-tekamolo-order-across-genres.md](2026-10-04-deepnsm-v2-dereko-and-tekamolo-order-across-genres.md) |
| 2026-10-04 | `D-LXC-21` |  | [2026-10-04-deepnsm-deleted-grammar-restored.md](2026-10-04-deepnsm-deleted-grammar-restored.md) |
| 2026-10-04 | `coresearch-orkg-architecture` |  | [2026-10-04-coresearch-orkg-architecture.md](2026-10-04-coresearch-orkg-architecture.md) |
| 2026-10-04 | `coresearch-german-grammar-evidence` |  | [2026-10-04-coresearch-german-grammar-evidence.md](2026-10-04-coresearch-german-grammar-evidence.md) |
| 2026-10-04 | `coresearch-evidence-stance-dependence` |  | [2026-10-04-coresearch-evidence-stance-dependence.md](2026-10-04-coresearch-evidence-stance-dependence.md) |
| 2026-10-03 | `population-law-crosscheck` |  | [2026-10-03-population-law-crosscheck.md](2026-10-03-population-law-crosscheck.md) |
| 2026-10-03 | `orkg-reference-harvest` |  | [2026-10-03-orkg-reference-harvest.md](2026-10-03-orkg-reference-harvest.md) |
| 2026-10-03 | `known-is-not-alpha-premise-gate` |  | [2026-10-03-known-is-not-alpha-premise-gate.md](2026-10-03-known-is-not-alpha-premise-gate.md) |
| 2026-10-03 | `indra-evidence-socket` |  | [2026-10-03-indra-evidence-socket.md](2026-10-03-indra-evidence-socket.md) |
| 2026-10-03 | `frontend-parity-witness` |  | [2026-10-03-frontend-parity-witness.md](2026-10-03-frontend-parity-witness.md) |
| 2026-10-03 | `dir-sim-soa-quack` | Directory simulation on SoA + Quack: one-edge mutation 853 B at 1k and 100k users | [2026-10-03-dir-sim-soa-quack.md](2026-10-03-dir-sim-soa-quack.md) |
| 2026-10-03 | `D-LXC-2` |  | [2026-10-03-deepnsm-v2-multi-reading-fsm.md](2026-10-03-deepnsm-v2-multi-reading-fsm.md) |
| 2026-10-03 | `coresearch-chained-hop` |  | [2026-10-03-coresearch-chained-hop.md](2026-10-03-coresearch-chained-hop.md) |
| 2026-09-30 | `three-reference-sets-are-not-ordinal-aligned` |  | [2026-09-30-three-reference-sets-are-not-ordinal-aligned.md](2026-09-30-three-reference-sets-are-not-ordinal-aligned.md) |
| 2026-09-30 | `deepnsm-v2-coverage-bands` |  | [2026-09-30-deepnsm-v2-coverage-bands.md](2026-09-30-deepnsm-v2-coverage-bands.md) |
| 2026-09-30 | `cypher-mask-v2-is-a-replacement-not-a-phase` |  | [2026-09-30-cypher-mask-v2-is-a-replacement-not-a-phase.md](2026-09-30-cypher-mask-v2-is-a-replacement-not-a-phase.md) |
| 2026-09-29 | `perturbation-sim-angle-covariance-via-cov-high-d` |  | [2026-09-29-perturbation-sim-angle-covariance-via-cov-high-d.md](2026-09-29-perturbation-sim-angle-covariance-via-cov-high-d.md) |
| 2026-09-29 | `grouped-moments-fold-anova-over-masks` |  | [2026-09-29-grouped-moments-fold-anova-over-masks.md](2026-09-29-grouped-moments-fold-anova-over-masks.md) |
| 2026-09-29 | `grouped-cross-moments-fold` |  | [2026-09-29-grouped-cross-moments-fold.md](2026-09-29-grouped-cross-moments-fold.md) |
| 2026-09-29 | `deepnsm-v2-counted-pick-tag-deltas` |  | [2026-09-29-deepnsm-v2-counted-pick-tag-deltas.md](2026-09-29-deepnsm-v2-counted-pick-tag-deltas.md) |
| 2026-09-26 | `deepnsm-v2-lexical-evidence-survives-routing` |  | [2026-09-26-deepnsm-v2-lexical-evidence-survives-routing.md](2026-09-26-deepnsm-v2-lexical-evidence-survives-routing.md) |
| 2026-09-25 | `window-scheduling-and-two-level-ternlog` |  | [2026-09-25-window-scheduling-and-two-level-ternlog.md](2026-09-25-window-scheduling-and-two-level-ternlog.md) |
| 2026-09-25 | `tile-knee-and-compiled-lowering` |  | [2026-09-25-tile-knee-and-compiled-lowering.md](2026-09-25-tile-knee-and-compiled-lowering.md) |
| 2026-09-25 | `tern3-six-view-window` |  | [2026-09-25-tern3-six-view-window.md](2026-09-25-tern3-six-view-window.md) |
| 2026-09-25 | `tern2-two-level-lowering` |  | [2026-09-25-tern2-two-level-lowering.md](2026-09-25-tern2-two-level-lowering.md) |
| 2026-09-25 | `strided-field-views-close-the-mask-risc-ir-gap` |  | [2026-09-25-strided-field-views-close-the-mask-risc-ir-gap.md](2026-09-25-strided-field-views-close-the-mask-risc-ir-gap.md) |
| 2026-09-25 | `report-mask-set-coordinate` |  | [2026-09-25-report-mask-set-coordinate.md](2026-09-25-report-mask-set-coordinate.md) |
| 2026-09-25 | `llvm-whole-stack-fold-ceiling` |  | [2026-09-25-llvm-whole-stack-fold-ceiling.md](2026-09-25-llvm-whole-stack-fold-ceiling.md) |
| 2026-09-25 | `lance12-lancedb039-sweep` |  | [2026-09-25-lance12-lancedb039-sweep.md](2026-09-25-lance12-lancedb039-sweep.md) |
| 2026-09-25 | `keep-fold` |  | [2026-09-25-keep-fold.md](2026-09-25-keep-fold.md) |
| 2026-09-25 | `hhtl-ordered-access` |  | [2026-09-25-hhtl-ordered-access.md](2026-09-25-hhtl-ordered-access.md) |
| 2026-09-25 | `argon2-in-register-compress-per-tier` |  | [2026-09-25-argon2-in-register-compress-per-tier.md](2026-09-25-argon2-in-register-compress-per-tier.md) |
| 2026-09-25 | `aperture-prefix-lowers-to-range` |  | [2026-09-25-aperture-prefix-lowers-to-range.md](2026-09-25-aperture-prefix-lowers-to-range.md) |
| 2026-09-25 | `aperture-masks-and-kernel-gap` |  | [2026-09-25-aperture-masks-and-kernel-gap.md](2026-09-25-aperture-masks-and-kernel-gap.md) |
| 2026-09-24 | `three-clocks-never-meet-implicitly` |  | [2026-09-24-three-clocks-never-meet-implicitly.md](2026-09-24-three-clocks-never-meet-implicitly.md) |
| 2026-09-24 | `cost-scales-with-dirty-rows-replay-budget-before-materialization` | 64k reserved always; seal cost ∝ dirty rows (1 dirty ≈ 2 ms / 6 KB, 0 dirty = free, floor ~1.7 ms/commit); one materialization ≈ 1M folds (1.7 ms commit / 1.7 ns fold, #1245) — D-WFL-ECON's materialize term | [2026-09-24-cost-scales-with-dirty-rows-replay-budget-before-materialization.md](2026-09-24-cost-scales-with-dirty-rows-replay-budget-before-materialization.md) |
| 2026-09-24 | `background-cycle-writer-takes-the-seal-off-the-loop` | D-HWV-1a: one writer task runs `seal_cycle` for queued cycles; loop pays 1.9 µs `try_submit` vs 72.2 ms inline seal at 64k × 512 B; failure poisons and hands every cast back | [2026-09-24-background-cycle-writer-takes-the-seal-off-the-loop.md](2026-09-24-background-cycle-writer-takes-the-seal-off-the-loop.md) |
| 2026-09-23 | `ternlog-count-any-fold` |  | [2026-09-23-ternlog-count-any-fold.md](2026-09-23-ternlog-count-any-fold.md) |
| 2026-09-23 | `terminal-elects-materialization-range-plane` |  | [2026-09-23-terminal-elects-materialization-range-plane.md](2026-09-23-terminal-elects-materialization-range-plane.md) |
| 2026-09-23 | `stable-row-ids-hold-tombstones-exact-seal-still-owns-cohort` | stable row ids ON: no id moved (compaction, both updates, 4 concurrent writers, BTree); tombstones exact; direct commits mint 1 version each and race the contended row — cohort + fold stay with the seal | [2026-09-23-stable-row-ids-hold-tombstones-exact-seal-still-owns-cohort.md](2026-09-23-stable-row-ids-hold-tombstones-exact-seal-still-owns-cohort.md) |
| 2026-09-23 | `report-plan-zero-copy-pivot-docir-convergence` | ReportPlan lowers into Quack; pivot = view over shared Arc<CellSpace>; reports become OGAR ObjectSlot sources via grid_of (OGAR #307) | [2026-09-23-report-plan-zero-copy-pivot-docir-convergence.md](2026-09-23-report-plan-zero-copy-pivot-docir-convergence.md) |
| 2026-09-23 | `quack-w-d-multi-key-group-by` |  | [2026-09-23-quack-w-d-multi-key-group-by.md](2026-09-23-quack-w-d-multi-key-group-by.md) |
| 2026-09-23 | `quack-having-sym-sum-presence-mask` |  | [2026-09-23-quack-having-sym-sum-presence-mask.md](2026-09-23-quack-having-sym-sum-presence-mask.md) |
| 2026-09-23 | `program-collapse-boolean-chains` |  | [2026-09-23-program-collapse-boolean-chains.md](2026-09-23-program-collapse-boolean-chains.md) |
| 2026-09-23 | `freeze-at-64k-is-hash-and-copy-not-order` | freeze@64k×512B: hash 44–61 ms (~55–65 %), clone-fold 13–26 ms, sort 0.4–6 ms; contended rows 0 by construction (row_of(owner)) — hash and copy can leave the thought loop | [2026-09-23-freeze-at-64k-is-hash-and-copy-not-order.md](2026-09-23-freeze-at-64k-is-hash-and-copy-not-order.md) |
| 2026-09-23 | `cubecl-llvm-boundary-and-audit-regrade` |  | [2026-09-23-cubecl-llvm-boundary-and-audit-regrade.md](2026-09-23-cubecl-llvm-boundary-and-audit-regrade.md) |
| 2026-09-23 | `collapse-probe-v4-and-dispatch-split` |  | [2026-09-23-collapse-probe-v4-and-dispatch-split.md](2026-09-23-collapse-probe-v4-and-dispatch-split.md) |
| 2026-09-23 | `absolute-execution-extent` |  | [2026-09-23-absolute-execution-extent.md](2026-09-23-absolute-execution-extent.md) |
| 2026-09-22 | `quack-duckdb-parity-t0-keyed-reduction` |  | [2026-09-22-quack-duckdb-parity-t0-keyed-reduction.md](2026-09-22-quack-duckdb-parity-t0-keyed-reduction.md) |
| 2026-09-22 | `E-W0C-THE-ROW-BRIDGE-IS-A-DIALECT-NOT-AN-INTERPRETER-1` | a merged relational op carried as loco program data reaches the fused executor with no population crossing; the enum explosion is upstream of mask-risc | [2026-09-22-e-w0c-the-row-bridge-is-a-dialect-not-an-interpreter-1.md](2026-09-22-e-w0c-the-row-bridge-is-a-dialect-not-an-interpreter-1.md) |
| 2026-09-22 | `E-CATS-FOLD-DOES-NOT-RETAIN-A-POPULATION-BITMAP-1` | CATS aggregate lowers to one tiled grouped terminal; bitmap realization is a requested boundary sink | [2026-09-22-e-cats-fold-does-not-retain-a-population-bitmap-1.md](2026-09-22-e-cats-fold-does-not-retain-a-population-bitmap-1.md) |
| 2026-08-31 | `E-Q8-THE-SIX-DOES-NO-WORK-A-DEGREE-ABLATION-COLLAPSES-THE-HEX-OVERLAYS-ENTIRE-ADVANTAGE-1` | B passes every pre-registered gate and the pass is unattributable: at degree 1 it scores identically with 5.5× less memory | [2026-08-31-e-q8-the-six-does-no-work-a-degree-ablation-collapses-the-hex-overlays-entire-advantage-1.md](2026-08-31-e-q8-the-six-does-no-work-a-degree-ablation-collapses-the-hex-overlays-entire-advantage-1.md) |
| 2026-08-27 | `E-THE-FUSED-PAYLOAD-IS-INERT-AT-EVERY-EXECUTION-GATE-THAT-CONSUMES-IT-1` |  | [2026-08-27-e-the-fused-payload-is-inert-at-every-execution-gate-that-consumes-it-1.md](2026-08-27-e-the-fused-payload-is-inert-at-every-execution-gate-that-consumes-it-1.md) |
| 2026-08-26 | `E-THE-PERTURBATION-FIELD-NEVER-REACHED-THE-MASK-ALU-1` | the three DTOs are an adapter seam, not an ALU chain: PerturbationDto.energy is dropped, top_k collapses to a min/max window, and the p64 mask ALU is DTO-blind; 4096==4096 is not an address identity (S/4×O/4 vs codebook) — probe gate filed | [2026-08-26-e-the-perturbation-field-never-reached-the-mask-alu-1.md](2026-08-26-e-the-perturbation-field-never-reached-the-mask-alu-1.md) |
| 2026-08-26 | `E-THE-HELIX-POLE-PENALTY-IS-THE-POLAR-BYTE-NOT-THE-CODEC-AND-THE-SPRITE-DECODE-NEVER-TOUCHES-THE-GEOMETRY-1` | measured: BOTH carriers degrade toward the pole, but helix24's term is BOUNDED (∝ y) while helix48's polar byt… | [2026-08-26-e-the-helix-pole-penalty-is-the-polar-byte-not-the-codec-and-the-sprite-decode-never-touches-the-geometry-1.md](2026-08-26-e-the-helix-pole-penalty-is-the-polar-byte-not-the-codec-and-the-sprite-decode-never-touches-the-geometry-1.md) |
| 2026-08-26 | `E-THE-FOUR-READINGS-OF-ONE-HELIX-CARRIER-AND-WHY-2Z-IS-CANONICAL-FOR-LUT-OVER-FIELD-1` | measured: for a LUT over a field, `r` distorts a splat kernel 204×, `y` 11.6×, and 1Z/2Z are both EXACTLY unif… | [2026-08-26-e-the-four-readings-of-one-helix-carrier-and-why-2z-is-canonical-for-lut-over-field-1.md](2026-08-26-e-the-four-readings-of-one-helix-carrier-and-why-2z-is-canonical-for-lut-over-field-1.md) |
| 2026-08-26 | `E-THE-ARCHIVE-ROUTE-WAS-3-OF-3-WRONG-1` | the index's ARCHIVE? batch was 3/3 false positives — an unanchored shipped-word match with no notion of what shipped; all three plans were live | [2026-08-26-e-the-archive-route-was-3-of-3-wrong-1.md](2026-08-26-e-the-archive-route-was-3-of-3-wrong-1.md) |
| 2026-08-26 | `E-STYLES-ANCHOR-AT-RUNG-4-IS-A-SCALAR-ERA-ARTIFACT-EVERY-INSTANTIATED-STRATUM-CARRIES-A-STYLE-1` | styles-at-rung-4 was the scalar-rung era's address, not the type: under the tower every stratum selects its style from problem-texture resonance; its ΔF is the outcome channel that reinforces, revises, or reopens the selection | [2026-08-26-e-styles-anchor-at-rung-4-is-a-scalar-era-artifact-every-instantiated-stratum-carries-a-style-1.md](2026-08-26-e-styles-anchor-at-rung-4-is-a-scalar-era-artifact-every-instantiated-stratum-carries-a-style-1.md) |
| 2026-08-26 | `E-Q7-FREQUENCY-SIZING-RESCUES-THE-LEARNING-GATE-BUT-NOT-THE-INTERFERENCE-CLAIM-AND-THE-2-BYTE-RAILS-ARE-COMPLEMENTARY-NOT-COMPETING-1` | Q6's hex verdict survives its own repair; PAL is language-portable, I8 is compiler-idiom, and BPE could not be… | [2026-08-26-e-q7-frequency-sizing-rescues-the-learning-gate-but-not-the-interference-claim-and-the-2-byte-rails-are-complementary-not-competing-1.md](2026-08-26-e-q7-frequency-sizing-rescues-the-learning-gate-but-not-the-interference-claim-and-the-2-byte-rails-are-complementary-not-competing-1.md) |
| 2026-08-26 | `E-Q6-HEX-FAILS-CONTENT-ADDRESSING-IS-CAPACITY-DESTROYING-UNDER-A-SKEWED-DISTRIBUTION-1` | the hex A/B experiment fails every hypothesis gate (G1–G3) at every cap while both validity gates pass; a rand… | [2026-08-26-e-q6-hex-fails-content-addressing-is-capacity-destroying-under-a-skewed-distribution-1.md](2026-08-26-e-q6-hex-fails-content-addressing-is-capacity-destroying-under-a-skewed-distribution-1.md) |
| 2026-08-26 | `E-Q1-THE-ADDITIVE-STORE-CANNOT-INTERFERE-YET-AND-THE-VOCABULARY-IS-ORDER-ROBUST-1` | first plasticity falsifier run: INT is a CONTROL result, ORD passes at 0.872, SAT survives both naive policies… | [2026-08-26-e-q1-the-additive-store-cannot-interfere-yet-and-the-vocabulary-is-order-robust-1.md](2026-08-26-e-q1-the-additive-store-cannot-interfere-yet-and-the-vocabulary-is-order-robust-1.md) |
| 2026-08-26 | `E-PALETTE256-IS-A-NEEDLE-THE-COLON-IS-THE-DISTRIBUTION-1` | one index finds a point; only a PAIR carries a distribution, which is why the Fisher-z diagonal returns a cons… | [2026-08-26-e-palette256-is-a-needle-the-colon-is-the-distribution-1.md](2026-08-26-e-palette256-is-a-needle-the-colon-is-the-distribution-1.md) |
| 2026-08-26 | `E-MUL-CALIBRATES-FLOW-MODULATES-1045-FUSED-TWO-ORTHOGONAL-AXES-INTO-ONE-VERDICT-1` | measured storno of the same day's OUTCOME-vs-GROUND thesis: TrustTexture (calibration) and FlowState (Csikszentmihalyi, whose real consumer is FlowState→StyleFamily style adaptation) are orthogonal coordinates MulAssessment already carries apart; the planner's Proceed/Sandbox/Compass IS the diagram's MUL, and contract::mul::GateDecision is the execution gate wearing MUL's name — GateLevel withdrawn | [2026-08-26-e-mul-calibrates-flow-modulates-1045-fused-two-orthogonal-axes-into-one-verdict-1.md](2026-08-26-e-mul-calibrates-flow-modulates-1045-fused-two-orthogonal-axes-into-one-verdict-1.md) |
| 2026-08-26 | `E-ENTROPY-MEASURES-CLOSURE-BITS-59-60-TELL-WHETHER-THE-CLOSURE-HAS-CAUSAL-FOOTING-1` | the humility law measured onto shipped types: the H x ground cross-product already exists as SettlementCell (Glass = unearned closure), 59-60 under the CausalTopology lens already distinguish known/projected/hole, 61-63 gate fills as a permission band, and the Sudoku walker turns entropy into search pressure toward constraint-bounded epistemic holes | [2026-08-26-e-entropy-measures-closure-bits-59-60-tell-whether-the-closure-has-causal-footing-1.md](2026-08-26-e-entropy-measures-closure-bits-59-60-tell-whether-the-closure-has-causal-footing-1.md) |
| 2026-08-26 | `E-A-RECORDED-ALPHA-IS-INSTRUMENTATION-UNTIL-AN-INTERVENTION-ON-IT-MOVES-THE-NEXT-TRANSITION-1` | humility about introspection (vs #1057's humility about the world): a claimed alpha must move the next DispatchMode election when perturbed and stay silent when an unclaimed state is perturbed — the can-fire/can-stay-silent twin aimed inward, with a target that pre-declares its own null (dispatch_mode reads logical markers, never qualia); five-metric faithfulness stack computable from a receipt without an LLM judge | [2026-08-26-e-a-recorded-alpha-is-instrumentation-until-an-intervention-on-it-moves-the-next-transition-1.md](2026-08-26-e-a-recorded-alpha-is-instrumentation-until-an-intervention-on-it-moves-the-next-transition-1.md) |
| 2026-08-26 | `E-A-HOT-PATH-FIX-NARROWED-A-PUBLIC-CONTRACT-WORKSPACE-GREEN-IS-NOT-CONTRACT-GREEN-1` | #1045's hot-path de-stringing was right at its own layer and still narrowed a public contract: MUL-specific ground (TrustTexture/FlowState) became mandatory in the universal gate outcome, so no other producer can say Block without claiming MUL provenance; the break is live in ada-rs against an unbound git dep, and every workspace gate stayed green | [2026-08-26-e-a-hot-path-fix-narrowed-a-public-contract-workspace-green-is-not-contract-green-1.md](2026-08-26-e-a-hot-path-fix-narrowed-a-public-contract-workspace-green-is-not-contract-green-1.md) |
| 2026-08-25 | `E-W0-THE-SPACE-ORDINAL-IS-A-RANK-RELATIVE-TO-A-TABLE-THE-CLASSID-NEVER-NAMES-1` | W0 run: zero custom spaces in 94,536 rows, so the defect is LATENT; but the mechanism is worse than the conjec… | [2026-08-25-e-w0-the-space-ordinal-is-a-rank-relative-to-a-table-the-classid-never-names-1.md](2026-08-25-e-w0-the-space-ordinal-is-a-rank-relative-to-a-table-the-classid-never-names-1.md) |
| 2026-08-25 | `E-W0-IS-LIVE-ON-THE-6502-AND-ITS-MAIN-MEMORY-IS-NOT-SpaceId-Ram-1` | the arch census: 6502 mints TWO custom spaces, one of them its own RAM, because the alias map is case-sensitiv… | [2026-08-25-e-w0-is-live-on-the-6502-and-its-main-memory-is-not-spaceid-ram-1.md](2026-08-25-e-w0-is-live-on-the-6502-and-its-main-memory-is-not-spaceid-ram-1.md) |
| 2026-08-25 | `E-THE-QA-MACHINERY-IS-THE-LEARNING-RULE-1` | operator reframing: the transfer probe + the reversible-crystal gates are not quality control OVER a learner; … | [2026-08-25-e-the-qa-machinery-is-the-learning-rule-1.md](2026-08-25-e-the-qa-machinery-is-the-learning-rule-1.md) |
| 2026-08-25 | `E-R2IL-MACRO-VOCABULARY-TRANSFERS-ACROSS-COMPILER-AND-LANGUAGE-1` | a macro vocabulary learned from two gcc binaries fires in unseen gcc code at −0.6% density and in unseen rustc… | [2026-08-25-e-r2il-macro-vocabulary-transfers-across-compiler-and-language-1.md](2026-08-25-e-r2il-macro-vocabulary-transfers-across-compiler-and-language-1.md) |
| 2026-08-24 | `E-R2IL-BPE-RECOMBINATION-FALSIFIERS-CONFIRMED-1` | the typed genetic recombination proposal's three §7 falsifiers all run green: splice points exist selectively … | [2026-08-24-e-r2il-bpe-recombination-falsifiers-confirmed-1.md](2026-08-24-e-r2il-bpe-recombination-falsifiers-confirmed-1.md) |
| 2026-08-24 | `E-PHI-WEYL-STAMP-CASCADE-PRECISION-RULING-1` | φ-Weyl 2-level Morton stamp cascade: coprime strides give identical discrimination, gcd>1 strides concentrate,… | [2026-08-24-e-phi-weyl-stamp-cascade-precision-ruling-1.md](2026-08-24-e-phi-weyl-stamp-cascade-precision-ruling-1.md) |
| 2026-08-24 | `e-git-sourced-crate-cannot-path-dep-outside-its-repo-1` | `cognitive-stack`'s OGAR deps fixed the same way; its `ndarray` dep left path-only, and why: a same-version git+path duplicate is a real type-identity hazard, not just style | [2026-08-24-e-git-sourced-crate-cannot-path-dep-outside-its-repo-1.md](2026-08-24-e-git-sourced-crate-cannot-path-dep-outside-its-repo-1.md) |
| 2026-08-24 | `E-BPE-OVER-DEFUSE-CHAINS-BEATS-LINEAR-AND-FITS-LOCO-1` | R2IL x BPE POC, corrected twice (codex review + architecture review): real per-occurrence immediates, per-merg… | [2026-08-24-e-bpe-over-defuse-chains-beats-linear-and-fits-loco-1.md](2026-08-24-e-bpe-over-defuse-chains-beats-linear-and-fits-loco-1.md) |
| 2026-08-23 | `E-TYPE-COMPLEXITY-EXPOSED-A-MEMORY-ABI-ESCAPE-1` | the clippy warning was the surface symptom; `BeliefArena` is an independent AoS cognitive population owner out… | [2026-08-23-e-type-complexity-exposed-a-memory-abi-escape-1.md](2026-08-23-e-type-complexity-exposed-a-memory-abi-escape-1.md) |
| 2026-08-23 | `E-TWO-KEY-ELEVATION-WINDOW-IS-NARROW-AND-THE-CORPUS-STRADDLES-IT-1` | one `RungElevator` actuator path is driven end-to-end; the two shipped rules that must agree for elevation ove… | [2026-08-23-e-two-key-elevation-window-is-narrow-and-the-corpus-straddles-it-1.md](2026-08-23-e-two-key-elevation-window-is-narrow-and-the-corpus-straddles-it-1.md) |
| 2026-08-23 | `E-TOKEN-BPE-CAN-FIT-NOT-YET-BUY-1` | BPE fits the fixed 6×(8:8) geometry reconstructibly; the merge tree is measurably NOT HHTL ancestry; nothing y… | [2026-08-23-e-token-bpe-can-fit-not-yet-buy-1.md](2026-08-23-e-token-bpe-can-fit-not-yet-buy-1.md) |
| 2026-08-23 | `E-THE-VIEW-MOVES-THE-POPULATION-DOES-NOT-1` | three incompatible selector families compose over one stationary cognitive state, provenance intact, zero popu… | [2026-08-23-e-the-view-moves-the-population-does-not-1.md](2026-08-23-e-the-view-moves-the-population-does-not-1.md) |
| 2026-08-23 | `E-THE-SEVEN-OPCODE-PROJECTION-IS-NOT-X86-AND-THE-CHAIN-CARRIER-WINS-1` | four wave probes: the chain carrier confirmed, the vocabulary survives optimization, and the boundary that qua… | [2026-08-23-e-the-seven-opcode-projection-is-not-x86-and-the-chain-carrier-wins-1.md](2026-08-23-e-the-seven-opcode-projection-is-not-x86-and-the-chain-carrier-wins-1.md) |
| 2026-08-23 | `E-THE-FRONTIER-LEARNER-IS-ALREADY-SHIPPED-1` | thinking styles are microcode; Autopoiesis-frontier reinforcement is NARS revise + CHOICE, and needs no new su… | [2026-08-23-e-the-frontier-learner-is-already-shipped-1.md](2026-08-23-e-the-frontier-learner-is-already-shipped-1.md) |
| 2026-08-23 | `E-THE-FIRST-PARTICLE-1` | the substrate changed how it looked at the problem and can say exactly what changed | [2026-08-23-e-the-first-particle-1.md](2026-08-23-e-the-first-particle-1.md) |
| 2026-08-23 | `E-SUDOKU-COGNITIVE-CORPUS-1` | the first real corpus through the dispatch bridge: a real puzzle, warranted end-to-end, and TCP/TCF/CUR still … | [2026-08-23-e-sudoku-cognitive-corpus-1.md](2026-08-23-e-sudoku-cognitive-corpus-1.md) |
| 2026-08-23 | `E-STREAM-ORDER-VS-PREFIX-TREE-NEITHER-ACCUMULATES-1` | the two closest shipped candidates for the belief tree-overlay delegation are different topologies, and NEITHE… | [2026-08-23-e-stream-order-vs-prefix-tree-neither-accumulates-1.md](2026-08-23-e-stream-order-vs-prefix-tree-neither-accumulates-1.md) |
| 2026-08-23 | `E-RECIPE-EXECUTION-SEPARABILITY-1` | the 34 recipes already have real, tested execution semantics (`kernel(id)`/`Tactic::apply`); 23/34 are separab… | [2026-08-23-e-recipe-execution-separability-1.md](2026-08-23-e-recipe-execution-separability-1.md) |
| 2026-08-23 | `E-RECIPE-DISPATCH-BRIDGE-1` | the `FnIndex -> kernel(id)` seam is built and identity-preserving for all 34 ids; one receipt now spans both i… | [2026-08-23-e-recipe-dispatch-bridge-1.md](2026-08-23-e-recipe-dispatch-bridge-1.md) |
| 2026-08-23 | `E-REAL-CODE-INTERLEAVES-THE-OPCODE-MACRO-IS-NOT-A-DATAFLOW-PIPE-1` | the real FunctionBehavior episode measurement: 99.7% over-admission by opcode matching, and three structural f… | [2026-08-23-e-real-code-interleaves-the-opcode-macro-is-not-a-dataflow-pipe-1.md](2026-08-23-e-real-code-interleaves-the-opcode-macro-is-not-a-dataflow-pipe-1.md) |
| 2026-08-23 | `E-ONE-RECEIPT-MANY-BORROWED-CONSUMERS-1` | the integration half of #1012: one versioned tokenization drives Tantivy, DeepNSM-v2 and a forward surface wit… | [2026-08-23-e-one-receipt-many-borrowed-consumers-1.md](2026-08-23-e-one-receipt-many-borrowed-consumers-1.md) |
| 2026-08-23 | `E-OGAR-LOCO-INTERPRETER-RUN-1` | the missing interpreter was built, ran, and a real ABI property surfaced | [2026-08-23-e-ogar-loco-interpreter-run-1.md](2026-08-23-e-ogar-loco-interpreter-run-1.md) |
| 2026-08-23 | `E-METACOGNITIVE-TRIANGLE-ARROW-1` | the triangle was write-only: nothing ever READ `StyleLane::Frozen` to choose reasoning, and `promote_family` h… | [2026-08-23-e-metacognitive-triangle-arrow-1.md](2026-08-23-e-metacognitive-triangle-arrow-1.md) |
| 2026-08-23 | `E-MEMBERSHIP-IS-PARTICIPATION-NOT-ANCESTRY-1` | multi-group membership proven on the simple primitive; behavioral compression stays UNDECIDED | [2026-08-23-e-membership-is-participation-not-ancestry-1.md](2026-08-23-e-membership-is-participation-not-ancestry-1.md) |
| 2026-08-23 | `E-HIERARCHY-IS-THE-ADDRESS-SPACE-NOT-THE-ONTOLOGY-1` | HHTL is the universal address grammar, beneath the V3/V4 distinction; and globality is geometry ONLY WITH prov… | [2026-08-23-e-hierarchy-is-the-address-space-not-the-ontology-1.md](2026-08-23-e-hierarchy-is-the-address-space-not-the-ontology-1.md) |
| 2026-08-23 | `E-HHTL-COMPILES-HIERARCHY-INTO-MASK-GEOMETRY-1` | the algebra is indifferent to WHY the hierarchy exists; and no copula is rail-expressible | [2026-08-23-e-hhtl-compiles-hierarchy-into-mask-geometry-1.md](2026-08-23-e-hhtl-compiles-hierarchy-into-mask-geometry-1.md) |
| 2026-08-23 | `E-HAPPY-PATH-RL-WOULD-HAVE-LEARNED-THE-CLOBBER-1` | R2IL machine-state receipts are the falsification substrate the toy Phase-1 world could not provide | [2026-08-23-e-happy-path-rl-would-have-learned-the-clobber-1.md](2026-08-23-e-happy-path-rl-would-have-learned-the-clobber-1.md) |
| 2026-08-23 | `E-CONTENT-NEVER-TRAVELS-IN-CLASSID-1` | "not rail-expressible" never meant "therefore classid"; and the copula already had a shipped home | [2026-08-23-e-content-never-travels-in-classid-1.md](2026-08-23-e-content-never-travels-in-classid-1.md) |
| 2026-08-23 | `E-AN-IMPORT-EDGE-IS-NOT-AN-ARCHITECTURAL-RELATION-1` | auditing "does A import B" and concluding "no architectural connection" erased a lineage documented in this re… | [2026-08-23-e-an-import-edge-is-not-an-architectural-relation-1.md](2026-08-23-e-an-import-edge-is-not-an-architectural-relation-1.md) |
| 2026-08-23 | `E-A-WARRANT-MUST-BE-ABLE-TO-SAY-NO-1` | the trajectory is reconstructible AND grounded; the warrant channel that could not refuse was the defect | [2026-08-23-e-a-warrant-must-be-able-to-say-no-1.md](2026-08-23-e-a-warrant-must-be-able-to-say-no-1.md) |
| 2026-08-22 | `E-THE-GATE-IS-A-HAND-MAINTAINED-ALLOWLIST-NOT-THE-WORKSPACE-1` | nine workspace members are in no CI job at all, and adding one to `members` adds it to nothing | [2026-08-22-e-the-gate-is-a-hand-maintained-allowlist-not-the-workspace-1.md](2026-08-22-e-the-gate-is-a-hand-maintained-allowlist-not-the-workspace-1.md) |
| 2026-08-22 | `E-HHTL-NAMES-TWO-STRUCTURES-1` | "HHTL" is a homonym: the cascade key's `(X;Y)` tile and `NiblePath`'s subClassOf router are different objects,… | [2026-08-22-e-hhtl-names-two-structures-1.md](2026-08-22-e-hhtl-names-two-structures-1.md) |
| 2026-08-22 | `E-BPE-IS-RHYME-VQ-IS-THE-MECHANISM-FOR-6X2X8BIT-1` | the 256:256 tile codebooks are VQ-lineage; BPE shares numerology, not mechanism | [2026-08-22-e-bpe-is-rhyme-vq-is-the-mechanism-for-6x2x8bit-1.md](2026-08-22-e-bpe-is-rhyme-vq-is-the-mechanism-for-6x2x8bit-1.md) |
| 2026-08-22 | `E-A-DOC-PRECEDENCE-CLAIM-CAN-PASS-EIGHT-GREEN-TESTS-1` | a two-gate ORDER is unfalsifiable until a fixture trips both | [2026-08-22-e-a-doc-precedence-claim-can-pass-eight-green-tests-1.md](2026-08-22-e-a-doc-precedence-claim-can-pass-eight-green-tests-1.md) |
| 2026-08-22 | `E-A-DOC-COMMENT-CAN-GIVE-THE-WRONG-REASON-FOR-A-CORRECT-GUARD-1` | the guard was right, the justification was false, and the test read the justification | [2026-08-22-e-a-doc-comment-can-give-the-wrong-reason-for-a-correct-guard-1.md](2026-08-22-e-a-doc-comment-can-give-the-wrong-reason-for-a-correct-guard-1.md) |
| 2026-08-22 | `E-A-CRATE-WITH-ZERO-CONSUMERS-IS-BUILT-BY-NOTHING-AND-CAN-BE-MERGED-BROKEN-1` | the hydration crate did not compile at `main`, and its own doc says why nobody found out | [2026-08-22-e-a-crate-with-zero-consumers-is-built-by-nothing-and-can-be-merged-broken-1.md](2026-08-22-e-a-crate-with-zero-consumers-is-built-by-nothing-and-can-be-merged-broken-1.md) |
| 2026-08-22 | `E-A-CONSTANT-OFFSET-CANNOT-ALIGN-TWO-VERSIFICATIONS-1` | the versification map's KJV side is exact, and 51 of its offsets address a verse that does not exist; the shap… | [2026-08-22-e-a-constant-offset-cannot-align-two-versifications-1.md](2026-08-22-e-a-constant-offset-cannot-align-two-versifications-1.md) |
| 2026-08-21 | `E-V4-IS-THE-100-PERCENT-TIER-V3-UNCHANGED-1` | operator ruling: V4 is a SIBLING for lossless/special-need coverage, not a successor | [2026-08-21-e-v4-is-the-100-percent-tier-v3-unchanged-1.md](2026-08-21-e-v4-is-the-100-percent-tier-v3-unchanged-1.md) |
| 2026-08-21 | `E-THE-ORACLE-POPULATION-IS-64-PERCENT-AND-A-GATE-HARDCODES-THE-OTHER-36-1` | a third of the "known intermediates" name no intermediate, and the gate that would have caught it asserts the … | [2026-08-21-e-the-oracle-population-is-64-percent-and-a-gate-hardcodes-the-other-36-1.md](2026-08-21-e-the-oracle-population-is-64-percent-and-a-gate-hardcodes-the-other-36-1.md) |
| 2026-08-21 | `E-THE-ATTENTION-ATOM-WAS-ALREADY-SHIPPED-WHAT-WAS-MISSING-WAS-A-COMPOSITION-THAT-IS-NOT-OR-1` | D-ACR-1's basis is a reuse, and the only real gap was that every set operation in the crate is a bitset union | [2026-08-21-e-the-attention-atom-was-already-shipped-what-was-missing-was-a-composition-that-is-not-or-1.md](2026-08-21-e-the-attention-atom-was-already-shipped-what-was-missing-was-a-composition-that-is-not-or-1.md) |
| 2026-08-21 | `e-r2il-varnodefacet-is-a-g3-carving-and-0xc4-would-birth-a-class-into-it-1` |  | [2026-08-21-e-r2il-varnodefacet-is-a-g3-carving-and-0xc4-would-birth-a-class-into-it-1.md](2026-08-21-e-r2il-varnodefacet-is-a-g3-carving-and-0xc4-would-birth-a-class-into-it-1.md) |
| 2026-08-21 | `E-HHTL-IS-MINTED-IN-THE-ARTIFACT-NOBODY-CITES-1` | "zero on every baked row in both production bakes" is precise about the two it names and silent about the thir… | [2026-08-21-e-hhtl-is-minted-in-the-artifact-nobody-cites-1.md](2026-08-21-e-hhtl-is-minted-in-the-artifact-nobody-cites-1.md) |
| 2026-08-21 | `E-FROM-V1-DROPS-PROVENANCE-AND-THE-COUNCIL-CAUGHT-THE-CONTRACT-ABOUT-TO-TRUST-IT-1` | three BLOCK(P0)s in one 5+3 run, and the sharpest one falsified the spec's own asymmetry claim against the cod… | [2026-08-21-e-from-v1-drops-provenance-and-the-council-caught-the-contract-about-to-trust-it-1.md](2026-08-21-e-from-v1-drops-provenance-and-the-council-caught-the-contract-about-to-trust-it-1.md) |
| 2026-08-21 | `E-DISMECH-KNOWN-INTERMEDIATES-ARE-PROSE-NOT-IDENTITIES-1` | the 3,978-edge "ORACLE population" is 2,489 edges, and its mediators are 5-word prose, not node references | [2026-08-21-e-dismech-known-intermediates-are-prose-not-identities-1.md](2026-08-21-e-dismech-known-intermediates-are-prose-not-identities-1.md) |
| 2026-08-21 | `E-ATTENTION-MASK-IS-A-RENAME-REGISTER-FILE-NOT-A-RESIDUE-CARRIER-1` | the fourth homonym collision of this arc, and the only one where the shipped type is COMPLETE for a different … | [2026-08-21-e-attention-mask-is-a-rename-register-file-not-a-residue-carrier-1.md](2026-08-21-e-attention-mask-is-a-rename-register-file-not-a-residue-carrier-1.md) |
| 2026-08-21 | `E-ADDRESS-FROM-THE-THING-NOT-THE-ACCIDENT-1` | the two blocked gates are one failure on two axes | [2026-08-21-e-address-from-the-thing-not-the-accident-1.md](2026-08-21-e-address-from-the-thing-not-the-accident-1.md) |
| 2026-08-21 | `E-ACADEMIC-CARVE-UNDERFILLS-ROWS-ARE-NOT-WORDS-1` | 20,845 COCA rows are 18,559 distinct words, so the 80×256 academic carve fills 90.6% and basins 73..79 are emp… | [2026-08-21-e-academic-carve-underfills-rows-are-not-words-1.md](2026-08-21-e-academic-carve-underfills-rows-are-not-words-1.md) |
| 2026-08-21 | `E-ABBREVIATION-GREP-MANUFACTURED-AN-ABSENCE-1` | I reported a shipped 15-module subsystem as non-existent because `fn .*ppr` matches `approx`, and a `head` lim… | [2026-08-21-e-abbreviation-grep-manufactured-an-absence-1.md](2026-08-21-e-abbreviation-grep-manufactured-an-absence-1.md) |
| 2026-08-20 | `I-STRINGS-ARE-CAM-INDEX-ONLY-1` | strings in the hot path resolve through a codebook; the ONLY string home is the CAM index codebook; NEVER in a… | [2026-08-20-i-strings-are-cam-index-only-1.md](2026-08-20-i-strings-are-cam-index-only-1.md) |
| 2026-08-20 | `E-WORDNET-IS-A-LOCALITY-PRIOR-NOT-AN-IDENTITY-ENCODING-1` | #875 measured a taxonomy-informed HHTL *search prior*; it did NOT prove an injective WordNet address, and a se… | [2026-08-20-e-wordnet-is-a-locality-prior-not-an-identity-encoding-1.md](2026-08-20-e-wordnet-is-a-locality-prior-not-an-identity-encoding-1.md) |
| 2026-08-20 | `e-v3-is-representation-invariant-on-the-planner-ce64-leg-1` |  | [2026-08-20-e-v3-is-representation-invariant-on-the-planner-ce64-leg-1.md](2026-08-20-e-v3-is-representation-invariant-on-the-planner-ce64-leg-1.md) |
| 2026-08-20 | `e-the-recipe-surface-is-causally-blind-1` |  | [2026-08-20-e-the-recipe-surface-is-causally-blind-1.md](2026-08-20-e-the-recipe-surface-is-causally-blind-1.md) |
| 2026-08-20 | `e-the-filter-was-filtering-on-the-wrong-predicate-1` |  | [2026-08-20-e-the-filter-was-filtering-on-the-wrong-predicate-1.md](2026-08-20-e-the-filter-was-filtering-on-the-wrong-predicate-1.md) |
| 2026-08-20 | `e-the-coverage-fix-is-real-and-asymmetric-1` |  | [2026-08-20-e-the-coverage-fix-is-real-and-asymmetric-1.md](2026-08-20-e-the-coverage-fix-is-real-and-asymmetric-1.md) |
| 2026-08-20 | `e-the-compat-enum-was-eating-half-the-register-1` |  | [2026-08-20-e-the-compat-enum-was-eating-half-the-register-1.md](2026-08-20-e-the-compat-enum-was-eating-half-the-register-1.md) |
| 2026-08-20 | `e-the-audit-gate-was-pinning-the-bug-1` |  | [2026-08-20-e-the-audit-gate-was-pinning-the-bug-1.md](2026-08-20-e-the-audit-gate-was-pinning-the-bug-1.md) |
| 2026-08-20 | `E-S3-0-NEEDED-NO-NEW-ADDRESS-1` | the Stage-3 "S3.0 address" slot is closed as NOT-NEEDED; `IdentityQuad` already carries an exact four-componen… | [2026-08-20-e-s3-0-needed-no-new-address-1.md](2026-08-20-e-s3-0-needed-no-new-address-1.md) |
| 2026-08-20 | `E-NIBLEPATH-DEPTH-IS-NOT-HHTL-DIMENSIONALITY-1` | retracts #973's `E-THE-LITERAL-CANNOT-LIVE-IN-THE-PATH-IT-ROOTS-1` | [2026-08-20-e-niblepath-depth-is-not-hhtl-dimensionality-1.md](2026-08-20-e-niblepath-depth-is-not-hhtl-dimensionality-1.md) |
| 2026-08-20 | `E-DISMECH-CORPUS-CENSUS-1` | the DisMech corpus measured: 87.2 MB of strings, of which the entire causal semantics is bits + codebook ordin… | [2026-08-20-e-dismech-corpus-census-1.md](2026-08-20-e-dismech-corpus-census-1.md) |
| 2026-08-20 | `e-capability-is-not-reachability-1` |  | [2026-08-20-e-capability-is-not-reachability-1.md](2026-08-20-e-capability-is-not-reachability-1.md) |
| 2026-08-20 | `e-a-watcher-that-cannot-dissent-is-not-a-watcher-1` |  | [2026-08-20-e-a-watcher-that-cannot-dissent-is-not-a-watcher-1.md](2026-08-20-e-a-watcher-that-cannot-dissent-is-not-a-watcher-1.md) |
| 2026-08-20 | `E-A-LOCAL-DERIVATION-CANNOT-OVERRULE-A-MEASURED-COUNTEREXAMPLE-1` | and its twin: a counterexample cited past its own Boundaries section is the same failure with the sign flipped | [2026-08-20-e-a-local-derivation-cannot-overrule-a-measured-counterexample-1.md](2026-08-20-e-a-local-derivation-cannot-overrule-a-measured-counterexample-1.md) |
| 2026-08-19 | `e-xc21-harness-confirms-c2-and-finds-dead-code-1` |  | [2026-08-19-e-xc21-harness-confirms-c2-and-finds-dead-code-1.md](2026-08-19-e-xc21-harness-confirms-c2-and-finds-dead-code-1.md) |
| 2026-08-19 | `e-two-witness-shapes-contest-one-landing-zone-1` |  | [2026-08-19-e-two-witness-shapes-contest-one-landing-zone-1.md](2026-08-19-e-two-witness-shapes-contest-one-landing-zone-1.md) |
| 2026-08-19 | `e-tier0-canonical-replay-landed-dv-is-epistemic-1` |  | [2026-08-19-e-tier0-canonical-replay-landed-dv-is-epistemic-1.md](2026-08-19-e-tier0-canonical-replay-landed-dv-is-epistemic-1.md) |
| 2026-08-19 | `e-the-strong-hierarchy-exists-as-five-disconnected-islands-1` |  | [2026-08-19-e-the-strong-hierarchy-exists-as-five-disconnected-islands-1.md](2026-08-19-e-the-strong-hierarchy-exists-as-five-disconnected-islands-1.md) |
| 2026-08-19 | `e-the-ou-column-exists-and-nothing-writes-it-1` |  | [2026-08-19-e-the-ou-column-exists-and-nothing-writes-it-1.md](2026-08-19-e-the-ou-column-exists-and-nothing-writes-it-1.md) |
| 2026-08-19 | `e-the-canonical-row-was-read-off-a-fixture-1` |  | [2026-08-19-e-the-canonical-row-was-read-off-a-fixture-1.md](2026-08-19-e-the-canonical-row-was-read-off-a-fixture-1.md) |
| 2026-08-19 | `e-seal-is-accumulated-on-the-hot-path-not-a-pass-1` |  | [2026-08-19-e-seal-is-accumulated-on-the-hot-path-not-a-pass-1.md](2026-08-19-e-seal-is-accumulated-on-the-hot-path-not-a-pass-1.md) |
| 2026-08-19 | `e-rp-seal-pass1-the-maxim-worked-1` |  | [2026-08-19-e-rp-seal-pass1-the-maxim-worked-1.md](2026-08-19-e-rp-seal-pass1-the-maxim-worked-1.md) |
| 2026-08-19 | `e-replay-is-canonical-compaction-is-economics-1` |  | [2026-08-19-e-replay-is-canonical-compaction-is-economics-1.md](2026-08-19-e-replay-is-canonical-compaction-is-economics-1.md) |
| 2026-08-19 | `e-lotus-is-a-register-grid-not-a-byte-grid-1` |  | [2026-08-19-e-lotus-is-a-register-grid-not-a-byte-grid-1.md](2026-08-19-e-lotus-is-a-register-grid-not-a-byte-grid-1.md) |
| 2026-08-19 | `e-hierarchy-node-is-algebra-never-a-crosswalk-1` |  | [2026-08-19-e-hierarchy-node-is-algebra-never-a-crosswalk-1.md](2026-08-19-e-hierarchy-node-is-algebra-never-a-crosswalk-1.md) |
| 2026-08-19 | `e-e2-reverified-scatter-contested-pmu-absent-1` |  | [2026-08-19-e-e2-reverified-scatter-contested-pmu-absent-1.md](2026-08-19-e-e2-reverified-scatter-contested-pmu-absent-1.md) |
| 2026-08-19 | `e-cross-version-identity-migrates-blind-so-it-fails-closed-1` |  | [2026-08-19-e-cross-version-identity-migrates-blind-so-it-fails-closed-1.md](2026-08-19-e-cross-version-identity-migrates-blind-so-it-fails-closed-1.md) |
| 2026-08-19 | `e-contract-inferencetype-inverts-the-counterfactual-1` |  | [2026-08-19-e-contract-inferencetype-inverts-the-counterfactual-1.md](2026-08-19-e-contract-inferencetype-inverts-the-counterfactual-1.md) |
| 2026-08-19 | `e-architecture-reset-dumb-storage-hhtl-epistemic-1` |  | [2026-08-19-e-architecture-reset-dumb-storage-hhtl-epistemic-1.md](2026-08-19-e-architecture-reset-dumb-storage-hhtl-epistemic-1.md) |
| 2026-08-19 | `e-a7a-storno-the-exclamation-was-not-a-name-1` |  | [2026-08-19-e-a7a-storno-the-exclamation-was-not-a-name-1.md](2026-08-19-e-a7a-storno-the-exclamation-was-not-a-name-1.md) |
| 2026-08-19 | `e-a7a-is-the-name-not-literally-dumb-1` |  | [2026-08-19-e-a7a-is-the-name-not-literally-dumb-1.md](2026-08-19-e-a7a-is-the-name-not-literally-dumb-1.md) |
| 2026-08-18 | `e-pin-lance9-lancedb033-df541-arrow58-no-df53-1` |  | [2026-08-18-e-pin-lance9-lancedb033-df541-arrow58-no-df53-1.md](2026-08-18-e-pin-lance9-lancedb033-df541-arrow58-no-df53-1.md) |
| 2026-08-18 | `e-ogar-codebook-mirror-domain-drift-synced-1` |  | [2026-08-18-e-ogar-codebook-mirror-domain-drift-synced-1.md](2026-08-18-e-ogar-codebook-mirror-domain-drift-synced-1.md) |
| 2026-08-18 | `e-ford-real-publication-identity-is-arrival-dependent-1` |  | [2026-08-18-e-ford-real-publication-identity-is-arrival-dependent-1.md](2026-08-18-e-ford-real-publication-identity-is-arrival-dependent-1.md) |
| 2026-08-17 | `e-identity-quad-4x24-ratified-permanent-1` |  | [2026-08-17-e-identity-quad-4x24-ratified-permanent-1.md](2026-08-17-e-identity-quad-4x24-ratified-permanent-1.md) |
| 2026-08-13 | `e-the-real-gate-ran-and-qualified-not-retracted-the-claim-1` |  | [2026-08-13-e-the-real-gate-ran-and-qualified-not-retracted-the-claim-1.md](2026-08-13-e-the-real-gate-ran-and-qualified-not-retracted-the-claim-1.md) |
| 2026-08-13 | `e-a-total-function-that-cannot-refuse-is-a-corruption-path-1` |  | [2026-08-13-e-a-total-function-that-cannot-refuse-is-a-corruption-path-1.md](2026-08-13-e-a-total-function-that-cannot-refuse-is-a-corruption-path-1.md) |
| 2026-08-13 | `e-a-figure-you-tallied-yourself-is-a-derived-figure-1` |  | [2026-08-13-e-a-figure-you-tallied-yourself-is-a-derived-figure-1.md](2026-08-13-e-a-figure-you-tallied-yourself-is-a-derived-figure-1.md) |
| 2026-08-13 | `e-a-disable-probe-can-itself-be-vacuous-1` |  | [2026-08-13-e-a-disable-probe-can-itself-be-vacuous-1.md](2026-08-13-e-a-disable-probe-can-itself-be-vacuous-1.md) |
| 2026-08-12 | `e-the-regime-ladder-measured-range-not-turbulence-1` |  | [2026-08-12-e-the-regime-ladder-measured-range-not-turbulence-1.md](2026-08-12-e-the-regime-ladder-measured-range-not-turbulence-1.md) |
| 2026-08-12 | `e-the-metric-that-separates-one-comparison-is-blind-to-another-1` |  | [2026-08-12-e-the-metric-that-separates-one-comparison-is-blind-to-another-1.md](2026-08-12-e-the-metric-that-separates-one-comparison-is-blind-to-another-1.md) |
| 2026-08-12 | `e-the-hypothesis-refuted-cleanly-and-reversed-1` |  | [2026-08-12-e-the-hypothesis-refuted-cleanly-and-reversed-1.md](2026-08-12-e-the-hypothesis-refuted-cleanly-and-reversed-1.md) |
| 2026-08-12 | `e-the-golden-step-is-the-wrong-step-at-small-q-1` |  | [2026-08-12-e-the-golden-step-is-the-wrong-step-at-small-q-1.md](2026-08-12-e-the-golden-step-is-the-wrong-step-at-small-q-1.md) |
| 2026-08-12 | `e-the-displacement-filter-ate-the-stranded-stratum-1` |  | [2026-08-12-e-the-displacement-filter-ate-the-stranded-stratum-1.md](2026-08-12-e-the-displacement-filter-ate-the-stranded-stratum-1.md) |
| 2026-08-12 | `e-the-control-scored-the-headline-1` |  | [2026-08-12-e-the-control-scored-the-headline-1.md](2026-08-12-e-the-control-scored-the-headline-1.md) |
| 2026-08-12 | `e-on-a-golden-lattice-locality-is-fibonacci-membership-1` |  | [2026-08-12-e-on-a-golden-lattice-locality-is-fibonacci-membership-1.md](2026-08-12-e-on-a-golden-lattice-locality-is-fibonacci-membership-1.md) |
| 2026-08-12 | `e-a-horse-race-is-not-a-cross-swap-1` |  | [2026-08-12-e-a-horse-race-is-not-a-cross-swap-1.md](2026-08-12-e-a-horse-race-is-not-a-cross-swap-1.md) |
| 2026-08-12 | `e-a-figure-cited-twice-is-not-confirmed-once-1` |  | [2026-08-12-e-a-figure-cited-twice-is-not-confirmed-once-1.md](2026-08-12-e-a-figure-cited-twice-is-not-confirmed-once-1.md) |
| 2026-08-12 | `e-a-control-that-cannot-lose-is-no-control-1` |  | [2026-08-12-e-a-control-that-cannot-lose-is-no-control-1.md](2026-08-12-e-a-control-that-cannot-lose-is-no-control-1.md) |
| 2026-08-11 | `e-zero-for-eleven-the-author-cannot-audit-his-own-falsifiers-1` |  | [2026-08-11-e-zero-for-eleven-the-author-cannot-audit-his-own-falsifiers-1.md](2026-08-11-e-zero-for-eleven-the-author-cannot-audit-his-own-falsifiers-1.md) |
| 2026-08-11 | `e-topology-picks-the-table-not-the-domain-1` |  | [2026-08-11-e-topology-picks-the-table-not-the-domain-1.md](2026-08-11-e-topology-picks-the-table-not-the-domain-1.md) |
| 2026-08-11 | `e-the-transform-must-match-the-distribution-shape-1` |  | [2026-08-11-e-the-transform-must-match-the-distribution-shape-1.md](2026-08-11-e-the-transform-must-match-the-distribution-shape-1.md) |
| 2026-08-11 | `e-the-reuse-is-the-process-and-it-exposed-a-fit-problem-1` |  | [2026-08-11-e-the-reuse-is-the-process-and-it-exposed-a-fit-problem-1.md](2026-08-11-e-the-reuse-is-the-process-and-it-exposed-a-fit-problem-1.md) |
| 2026-08-11 | `e-the-rescue-that-weakened-itself-under-scrutiny-1` |  | [2026-08-11-e-the-rescue-that-weakened-itself-under-scrutiny-1.md](2026-08-11-e-the-rescue-that-weakened-itself-under-scrutiny-1.md) |
| 2026-08-11 | `e-the-offset-was-the-apparatus-the-ladder-was-the-physics-1` |  | [2026-08-11-e-the-offset-was-the-apparatus-the-ladder-was-the-physics-1.md](2026-08-11-e-the-offset-was-the-apparatus-the-ladder-was-the-physics-1.md) |
| 2026-08-11 | `e-the-headline-number-measured-a-model-nobody-claimed-1` |  | [2026-08-11-e-the-headline-number-measured-a-model-nobody-claimed-1.md](2026-08-11-e-the-headline-number-measured-a-model-nobody-claimed-1.md) |
| 2026-08-11 | `e-the-frame-was-already-shipped-four-times-1` |  | [2026-08-11-e-the-frame-was-already-shipped-four-times-1.md](2026-08-11-e-the-frame-was-already-shipped-four-times-1.md) |
| 2026-08-11 | `e-the-doctrine-doc-existed-and-i-never-read-it-1` |  | [2026-08-11-e-the-doctrine-doc-existed-and-i-never-read-it-1.md](2026-08-11-e-the-doctrine-doc-existed-and-i-never-read-it-1.md) |
| 2026-08-11 | `e-the-byte-was-only-the-selector-the-pair-is-the-carrier-1` |  | [2026-08-11-e-the-byte-was-only-the-selector-the-pair-is-the-carrier-1.md](2026-08-11-e-the-byte-was-only-the-selector-the-pair-is-the-carrier-1.md) |
| 2026-08-11 | `e-spine-found-moderators-missing-1` |  | [2026-08-11-e-spine-found-moderators-missing-1.md](2026-08-11-e-spine-found-moderators-missing-1.md) |
| 2026-08-11 | `e-n-equals-two-looked-like-physics-and-was-half-coin-flip-1` |  | [2026-08-11-e-n-equals-two-looked-like-physics-and-was-half-coin-flip-1.md](2026-08-11-e-n-equals-two-looked-like-physics-and-was-half-coin-flip-1.md) |
| 2026-08-11 | `e-my-own-pre-registration-had-a-gap-and-i-named-it-1` |  | [2026-08-11-e-my-own-pre-registration-had-a-gap-and-i-named-it-1.md](2026-08-11-e-my-own-pre-registration-had-a-gap-and-i-named-it-1.md) |
| 2026-08-11 | `e-judge-the-field-not-the-element-1` |  | [2026-08-11-e-judge-the-field-not-the-element-1.md](2026-08-11-e-judge-the-field-not-the-element-1.md) |
| 2026-08-11 | `e-helix360-is-the-normalized-substrate-not-a-bit-budget-1` |  | [2026-08-11-e-helix360-is-the-normalized-substrate-not-a-bit-budget-1.md](2026-08-11-e-helix360-is-the-normalized-substrate-not-a-bit-budget-1.md) |
| 2026-08-11 | `e-cyclone-asymmetry-is-one-dipole-1` |  | [2026-08-11-e-cyclone-asymmetry-is-one-dipole-1.md](2026-08-11-e-cyclone-asymmetry-is-one-dipole-1.md) |
| 2026-08-11 | `e-a-jitter-amplitude-you-chose-is-not-an-uncertainty-you-measured-1` |  | [2026-08-11-e-a-jitter-amplitude-you-chose-is-not-an-uncertainty-you-measured-1.md](2026-08-11-e-a-jitter-amplitude-you-chose-is-not-an-uncertainty-you-measured-1.md) |
| 2026-08-11 | `e-a-correction-is-a-claim-and-carries-a-claim-s-burden-1` |  | [2026-08-11-e-a-correction-is-a-claim-and-carries-a-claim-s-burden-1.md](2026-08-11-e-a-correction-is-a-claim-and-carries-a-claim-s-burden-1.md) |
| 2026-08-10 | `e-the-documented-proxy-bypass-is-for-push-denials-not-clone-auth-1` |  | [2026-08-10-e-the-documented-proxy-bypass-is-for-push-denials-not-clone-auth-1.md](2026-08-10-e-the-documented-proxy-bypass-is-for-push-denials-not-clone-auth-1.md) |
| 2026-08-10 | `e-jc-and-ndarray-both-ship-a-reliability-battery-with-different-degenerate-contracts-1` |  | [2026-08-10-e-jc-and-ndarray-both-ship-a-reliability-battery-with-different-degenerate-contracts-1.md](2026-08-10-e-jc-and-ndarray-both-ship-a-reliability-battery-with-different-degenerate-contracts-1.md) |
| 2026-08-10 | `e-claude-md-key-dependencies-went-stale-and-propagated-a-wrong-pin-into-a-plan-1` |  | [2026-08-10-e-claude-md-key-dependencies-went-stale-and-propagated-a-wrong-pin-into-a-plan-1.md](2026-08-10-e-claude-md-key-dependencies-went-stale-and-propagated-a-wrong-pin-into-a-plan-1.md) |
| 2026-08-10 | `e-a-comment-that-restates-a-pinned-value-goes-stale-every-bump-1` |  | [2026-08-10-e-a-comment-that-restates-a-pinned-value-goes-stale-every-bump-1.md](2026-08-10-e-a-comment-that-restates-a-pinned-value-goes-stale-every-bump-1.md) |
| 2026-08-09 | `E-A-RECONCILED-HEAD-IS-NOT-A-PUBLICATION-1` |  | [2026-08-09-e-a-reconciled-head-is-not-a-publication-1.md](2026-08-09-e-a-reconciled-head-is-not-a-publication-1.md) |
| 2026-08-09 | `E-A-DOC-COMMENT-IS-NOT-AN-ENFORCEMENT-1` |  | [2026-08-09-e-a-doc-comment-is-not-an-enforcement-1.md](2026-08-09-e-a-doc-comment-is-not-an-enforcement-1.md) |
| 2026-08-09 | `E-A-A-PERMANENT-FAULT-REPORTED-AS-RETRYABLE-IS-AN-INFINITE-LOOP-1` |  | [2026-08-09-e-a-a-permanent-fault-reported-as-retryable-is-an-infinite-loop-1.md](2026-08-09-e-a-a-permanent-fault-reported-as-retryable-is-an-infinite-loop-1.md) |
| 2026-08-08 | `E-THREE-NAMED-PROBES-ARE-ONE-MEASUREMENT` | F-1, helix's unrun fidelity gate, and the weather-encoder question are the SAME probe | [2026-08-08-e-three-named-probes-are-one-measurement.md](2026-08-08-e-three-named-probes-are-one-measurement.md) |
| 2026-08-06 | `E-OBJECT-STORE-HYDRATES-IT-DOES-NOT-STORE-1` | the object store is the hydration path; the local filesystem is the store; the volume only decides whether hyd… | [2026-08-06-e-object-store-hydrates-it-does-not-store-1.md](2026-08-06-e-object-store-hydrates-it-does-not-store-1.md) |
| 2026-08-06 | `E-IDLE-FLUSH-IS-COST-SMOOTHING-NOT-CAPACITY-AND-THE-3-DAY-FLOOR-PRICES-OUT-A-LEASE-PROTOCOL-1` | plan v1 for a feature-gated idle-flush: operator-set policy defaults, and the guards that must each fire AND s… | [2026-08-06-e-idle-flush-is-cost-smoothing-not-capacity-and-the-3-day-floor-prices-out-a-lease-protocol-1.md](2026-08-06-e-idle-flush-is-cost-smoothing-not-capacity-and-the-3-day-floor-prices-out-a-lease-protocol-1.md) |
| 2026-08-06 | `E-D-IGN-B-CORPUS-PRODUCED-NOTHING-TO-READ-1` | arming a CI gate that ran zero tests exposed an empty-vs-empty digest collision; the corpus was the defect, th… | [2026-08-06-e-d-ign-b-corpus-produced-nothing-to-read-1.md](2026-08-06-e-d-ign-b-corpus-produced-nothing-to-read-1.md) |
| 2026-08-06 | `E-AN-IDENTITY-SLOT-IS-NOT-A-RAIL-REF-WHICH-IS-WHY-A-WIDE-CARVING-CAN-BE-CORRECT-1` | the byte-axis rule is a rule about REFERENCES, and an exact identity is not one | [2026-08-06-e-an-identity-slot-is-not-a-rail-ref-which-is-why-a-wide-carving-can-be-correct-1.md](2026-08-06-e-an-identity-slot-is-not-a-rail-ref-which-is-why-a-wide-carving-can-be-correct-1.md) |
| 2026-08-06 | `E-A-SORTED-CODEBOOK-ORDINAL-IS-A-PROPERTY-OF-THE-KEY-SET-NOT-THE-KEY-1` | a within-book bijectivity witness cannot see a between-book shift, and that is the gap review found | [2026-08-06-e-a-sorted-codebook-ordinal-is-a-property-of-the-key-set-not-the-key-1.md](2026-08-06-e-a-sorted-codebook-ordinal-is-a-property-of-the-key-set-not-the-key-1.md) |
| 2026-08-06 | `E-A-REPEATABLE-TRANSFER-IS-NOT-IDEMPOTENCE-OVER-A-MULTI-FILE-DIRECTORY-1` | the PR #901 review round: four corrections, one of them load-bearing on a safety claim | [2026-08-06-e-a-repeatable-transfer-is-not-idempotence-over-a-multi-file-directory-1.md](2026-08-06-e-a-repeatable-transfer-is-not-idempotence-over-a-multi-file-directory-1.md) |
