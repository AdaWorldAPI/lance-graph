//! D-LNC-5c — Proposal C: a `cycle_id` column + receipt instead of stable row ids,
//! with lazy compaction of OLD fragments only (Linear EXO-148, "Proposal C").
//!
//! ## The question, pre-registered (2026-12-02)
//!
//! `persist_sink` seals one cycle into one Lance version, and its doc says the
//! physical version is "deliberately NOT re-derivable per row". Lance's own
//! per-row version columns are filled only with stable row ids (D-LNC-5a,
//! `delta_version_columns_probe.rs`). Proposal C avoids stable row ids: every row
//! carries `cycle_id: u64` (ordinary data), a receipt maps `cycle_id → sealed
//! version`, and compaction of OLD fragments is allowed because ordinary data
//! survives a rewrite. This file measures whether that holds on lance 14, and
//! what `temporal.rs` does with the rows that come back.
//!
//! ## Gates (PASS / FAIL named before the run)
//!
//! - **G1 the cycle id survives a partial compaction.** 24 cycles, one append
//!   each; compact only the fragments of cycles `< HORIZON` (lance 14
//!   `CompactionOptions::excluded_fragment_ids` — exclusions terminate a bin,
//!   `optimize.rs:315-322`, `:953-963`). PASS = (a) fragment count dropped,
//!   (b) every row's `cycle_id` maps through the receipt to the version that
//!   wrote it (checked against `checkout_version` of that version, not against
//!   the receipt itself), (c) row count unchanged, (d) the young fragments were
//!   NOT rewritten. Any miss = FAIL.
//! - **G2 time travel intact.** Full contents at four old versions recorded
//!   before compaction. PASS = `checkout_version(v_old)` after compaction returns
//!   the same rows in the same order, AND the `QueryReference::at(v_old, 0)`
//!   projection over the compacted latest scan (versions from the receipt)
//!   selects exactly that row set.
//! - **G3 `temporal.rs` edge cases**, exact outputs:
//!   1. a reference equal to each version the compaction commits (versions no
//!      cycle owns; lance 14 commits two, `ReserveFragments` then `Rewrite`):
//!      earlier cycles Contemporary, later ones Anachronistic (Spoiler under
//!      rung 9);
//!   2. a row whose cycle has no receipt entry (crash between commit and
//!      receipt): see the finding in `g3_2_*` — `temporal.rs` has no input for
//!      "version unknown", so the rule lives in the receipt join;
//!   3. ties within one cycle: deinterlace output, by row identity, is identical
//!      before and after compaction; a simulated reorder must make the
//!      scan-order key FAIL and the `(version, stream_position)` key hold;
//!   4. `local_trajectories_indices` across compaction, with a tied `cast_seq`
//!      (the cycle id) and a unique one (`stream_position`).
//!   (G3.5 degenerate inputs are pure unit tests in `temporal.rs`.)
//! - **G4 cost.** Fragment counts; in-memory deinterlace in ns/row; Lance I/O
//!   only in µs, a millisecond result is printed as a STOP with its cause.
//!
//! ## Disable runs
//!
//! `PROBE_DISABLE=<guard>` sabotages exactly one input per guard; the test must
//! then go red at that guard. The sabotage prints `DISABLE <guard> APPLIED` so a
//! green disable run cannot be a patch that did not apply. Guards:
//! `frag_count`, `receipt`, `row_count`, `young_untouched`, `time_travel`,
//! `projection`, `gap_classify`, `orphan`, `tie_order`, `trajectory`.
//!
//! Stable row ids stay OFF in C's arm. `stable_row_id_control_arm` turns them on
//! once to compare Lance's own `_row_created_at_version` with the receipt.
//!
//! Run: `cargo test -p lance-graph --test cycle_id_compaction_probe -- --nocapture`

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{Array, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance::dataset::optimize::{compact_files, CompactionOptions};
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance_graph_planner::temporal::{
    deinterlace_indices, local_trajectories_indices, DeinterlaceRow, LanceVersion, LocalCausalRow,
    NoDeps, QueryReference,
};

type MailboxId = u32;

const CYCLES: u64 = 24;
/// Cycles `< HORIZON` are "old" and may be compacted.
const HORIZON: u64 = 16;
const ROWS_PER_CYCLE: u64 = 8;
const OWNERS: [MailboxId; 3] = [40, 41, 42];
/// Written after compaction, with receipts.
const LATE_CYCLES: [u64; 2] = [24, 25];
/// Written to Lance, but the receipt write "crashed".
const ORPHAN_CYCLE: u64 = 26;

fn disabled(guard: &str) -> bool {
    let on = std::env::var("PROBE_DISABLE").as_deref() == Ok(guard);
    if on {
        eprintln!("DISABLE {guard} APPLIED");
    }
    on
}

/// One stored row: the sealed writer's columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Row {
    cycle_id: u64,
    owner: MailboxId,
    stream_position: u64,
    row: u64,
    payload: u64,
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("cycle_id", DataType::UInt64, false),
        Field::new("owner", DataType::UInt32, false),
        Field::new("stream_position", DataType::UInt64, false),
        Field::new("row", DataType::UInt64, false),
        Field::new("payload", DataType::UInt64, false),
    ]))
}

/// The rows of one cycle, in `stream_position` order (what `freeze` produces).
/// `stream_position` is global and therefore monotonic per owner across cycles,
/// the `SweepSlot::stream_position` contract.
fn cycle_rows(cycle: u64) -> Vec<Row> {
    (0..ROWS_PER_CYCLE)
        .map(|k| {
            let sp = cycle * ROWS_PER_CYCLE + k;
            Row {
                cycle_id: cycle,
                owner: OWNERS[(sp % 3) as usize],
                stream_position: sp,
                row: sp % 13,
                payload: sp.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            }
        })
        .collect()
}

fn to_batch(rows: &[Row]) -> RecordBatch {
    let col = |f: fn(&Row) -> u64| Arc::new(UInt64Array::from_iter_values(rows.iter().map(f)));
    RecordBatch::try_new(
        schema(),
        vec![
            col(|r| r.cycle_id),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.owner))),
            col(|r| r.stream_position),
            col(|r| r.row),
            col(|r| r.payload),
        ],
    )
    .expect("batch")
}

/// One sealed cycle = one append = one version. Returns the committed version.
async fn seal(path: &str, cycle: u64, create: bool, stable: bool) -> u64 {
    let params = WriteParams {
        mode: if create {
            WriteMode::Create
        } else {
            WriteMode::Append
        },
        enable_stable_row_ids: stable,
        ..Default::default()
    };
    let b = to_batch(&cycle_rows(cycle));
    let reader = arrow_array::RecordBatchIterator::new(vec![Ok(b)].into_iter(), schema());
    Dataset::write(reader, path, Some(params))
        .await
        .expect("write")
        .version()
        .version
}

fn u64_col<'a>(b: &'a RecordBatch, name: &str) -> &'a UInt64Array {
    b.column_by_name(name)
        .unwrap_or_else(|| panic!("column {name}"))
        .as_any()
        .downcast_ref::<UInt64Array>()
        .expect("u64")
}

/// Full scan in scan order.
async fn scan(ds: &Dataset) -> Vec<Row> {
    let bs: Vec<RecordBatch> = ds
        .scan()
        .try_into_stream()
        .await
        .expect("scan")
        .try_collect()
        .await
        .expect("collect");
    let mut out = Vec::new();
    for b in &bs {
        let owner = b
            .column_by_name("owner")
            .expect("owner")
            .as_any()
            .downcast_ref::<UInt32Array>()
            .expect("u32");
        let (c, sp, r, p) = (
            u64_col(b, "cycle_id"),
            u64_col(b, "stream_position"),
            u64_col(b, "row"),
            u64_col(b, "payload"),
        );
        for i in 0..b.num_rows() {
            out.push(Row {
                cycle_id: c.value(i),
                owner: owner.value(i),
                stream_position: sp.value(i),
                row: r.value(i),
                payload: p.value(i),
            });
        }
    }
    out
}

/// Fragment ids of the current version, sorted.
fn fragment_ids(ds: &Dataset) -> Vec<u64> {
    ds.get_fragments()
        .iter()
        .map(|f| f.id() as u64)
        .collect::<Vec<_>>()
}

// ── the receipt join: the only place a row learns its version ─────────────────

/// A stored row joined to its sealed version through the receipt.
#[derive(Debug, Clone, Copy)]
struct Joined<'a> {
    row: &'a Row,
    version: LanceVersion,
}

impl DeinterlaceRow for Joined<'_> {
    fn subject(&self) -> &str {
        "probe"
    }
    fn lance_version(&self) -> LanceVersion {
        self.version
    }
    fn knowable_from(&self) -> LanceVersion {
        0
    }
}

/// The receipt join. A row whose cycle has no receipt entry is NOT joined: it
/// has no version, and `temporal.rs` offers no input meaning "version
/// unknown" (see `g3_2_*`). Returns the joined rows and the orphans.
fn join<'a>(rows: &'a [Row], receipt: &BTreeMap<u64, u64>) -> (Vec<Joined<'a>>, Vec<&'a Row>) {
    let mut joined = Vec::with_capacity(rows.len());
    let mut orphans = Vec::new();
    for r in rows {
        match receipt.get(&r.cycle_id) {
            Some(&v) => joined.push(Joined { row: r, version: v }),
            None => orphans.push(r),
        }
    }
    (joined, orphans)
}

/// Row identity in deinterlace output order.
fn identities(joined: &[Joined<'_>], ix: &[u32]) -> Vec<(u64, u64)> {
    ix.iter()
        .map(|&i| {
            let r = joined[i as usize].row;
            (r.cycle_id, r.stream_position)
        })
        .collect()
}

/// The proposed tie-break, probe-local (no production change in this PR): the
/// same admission as `deinterlace_indices`, sorted by
/// `(hlc|version, version, stream_position)`.
fn deinterlace_with_stream_position(joined: &[Joined<'_>], v_ref: &QueryReference) -> Vec<u32> {
    let mut ix = deinterlace_indices(joined, v_ref, &NoDeps);
    ix.sort_by_key(|&i| {
        let j = &joined[i as usize];
        (j.version, j.version, j.row.stream_position)
    });
    ix
}

/// `LocalCausalRow` keyed on the cycle id — a TIED key within a cycle.
struct ByCycle<'a>(&'a Row);
impl LocalCausalRow for ByCycle<'_> {
    fn owner(&self) -> MailboxId {
        self.0.owner
    }
    fn cast_seq(&self) -> u64 {
        self.0.cycle_id
    }
}
/// `LocalCausalRow` keyed on `stream_position` — unique per owner.
struct ByStream<'a>(&'a Row);
impl LocalCausalRow for ByStream<'_> {
    fn owner(&self) -> MailboxId {
        self.0.owner
    }
    fn cast_seq(&self) -> u64 {
        self.0.stream_position
    }
}

/// Per owner, the `(cycle_id, stream_position)` sequence of its trajectory.
fn trajectory_ids(rows: &[Row], tied: bool) -> BTreeMap<MailboxId, Vec<(u64, u64)>> {
    let ix = if tied {
        local_trajectories_indices(&rows.iter().map(ByCycle).collect::<Vec<_>>())
    } else {
        local_trajectories_indices(&rows.iter().map(ByStream).collect::<Vec<_>>())
    };
    ix.into_iter()
        .map(|(o, ix)| {
            (
                o,
                ix.iter()
                    .map(|&i| (rows[i as usize].cycle_id, rows[i as usize].stream_position))
                    .collect(),
            )
        })
        .collect()
}

/// Reverse the order of rows WITHIN each cycle, keeping cycles in place — a
/// physical reorder that a compaction is allowed to make but lance 14 is not
/// observed to make. Used as the can-fire case of G3.3/G3.4.
fn reorder_within_cycles(rows: &[Row]) -> Vec<Row> {
    let mut out = Vec::with_capacity(rows.len());
    let mut i = 0;
    while i < rows.len() {
        let c = rows[i].cycle_id;
        let j = rows[i..]
            .iter()
            .position(|r| r.cycle_id != c)
            .map_or(rows.len(), |k| i + k);
        out.extend(rows[i..j].iter().rev().copied());
        i = j;
    }
    out
}

fn report_io(label: &str, t: std::time::Duration) {
    let us = t.as_micros();
    if us >= 1_000 {
        eprintln!(
            "G4 STOP {label}: Lance I/O left the µs range (local tempdir: manifest + data-file \
             write and fsync per commit, or a full fragment read); no number reported"
        );
    } else {
        eprintln!("G4 {label}: {us} µs");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn proposal_c_cycle_id_survives_partial_compaction() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("ds").to_string_lossy().to_string();

    // ── write: one append per cycle, receipt kept beside it ─────────────────
    let mut receipt: BTreeMap<u64, u64> = BTreeMap::new();
    for c in 0..CYCLES {
        let v = seal(&path, c, c == 0, false).await;
        receipt.insert(c, v);
    }
    let mut ds = Dataset::open(&path).await.expect("open");
    assert!(
        !ds.manifest().uses_stable_row_ids(),
        "C's arm must run WITHOUT stable row ids"
    );
    let versions: Vec<u64> = receipt.values().copied().collect();
    assert!(
        versions.windows(2).all(|w| w[1] == w[0] + 1),
        "precondition: one version per cycle, contiguous: {versions:?}"
    );

    let pre_scan = scan(&ds).await;
    let pre_frags = fragment_ids(&ds);
    assert_eq!(
        pre_frags.len() as u64,
        CYCLES,
        "precondition: one fragment per cycle"
    );
    assert_eq!(pre_scan.len() as u64, CYCLES * ROWS_PER_CYCLE);

    // G2 setup: full contents at four old versions, before compaction.
    let probe_versions: Vec<u64> = [0u64, 5, 11, 15].iter().map(|c| receipt[c]).collect();
    let mut before: BTreeMap<u64, Vec<Row>> = BTreeMap::new();
    for &v in &probe_versions {
        before.insert(
            v,
            scan(&ds.checkout_version(v).await.expect("checkout")).await,
        );
    }

    // The young fragments: written by cycles >= HORIZON. Since the probe writes
    // one fragment per cycle in order, they are the last CYCLES-HORIZON ids;
    // the claim is checked, not assumed: their rows must be exactly those cycles.
    let young: Vec<u64> = pre_frags[HORIZON as usize..].to_vec();
    let mut young_cycles = BTreeSet::new();
    for f in ds.get_fragments() {
        if young.contains(&(f.id() as u64)) {
            let bs: Vec<RecordBatch> = f
                .scan()
                .try_into_stream()
                .await
                .expect("frag scan")
                .try_collect()
                .await
                .expect("collect");
            for b in &bs {
                young_cycles.extend(u64_col(b, "cycle_id").values().iter().copied());
            }
        }
    }
    assert_eq!(
        young_cycles,
        (HORIZON..CYCLES).collect::<BTreeSet<_>>(),
        "precondition: the excluded fragments hold exactly the young cycles"
    );

    // ── G1: compact the OLD fragments only ──────────────────────────────────
    let mut excluded: Vec<u32> = young.iter().map(|&f| f as u32).collect();
    if disabled("frag_count") {
        excluded = pre_frags.iter().map(|&f| f as u32).collect();
    }
    if disabled("row_count") {
        ds.delete("stream_position = 3").await.expect("delete");
    }
    if disabled("young_untouched") {
        excluded.clear();
    }
    let opts = CompactionOptions {
        excluded_fragment_ids: excluded,
        ..Default::default()
    };
    let t = Instant::now();
    let m = compact_files(&mut ds, opts, None).await.expect("compact");
    let t_compact = t.elapsed();
    let v_compact = ds.version().version;
    // Every version from the last cycle to the compaction commit, with the
    // operation that made it — the "versions without a cycle" G3.1 is about.
    for v in receipt[&(CYCLES - 1)] + 1..=v_compact {
        let at = ds.checkout_version(v).await.expect("checkout");
        let op = at
            .read_transaction()
            .await
            .ok()
            .flatten()
            .map(|t| {
                let s = format!("{:?}", t.operation);
                s.split(|c: char| !c.is_alphanumeric())
                    .next()
                    .unwrap_or("")
                    .to_string()
            })
            .unwrap_or_else(|| "<no transaction file>".into());
        eprintln!(
            "G3.1 version v{v} (no cycle): {} fragments, op = {op}",
            at.get_fragments().len()
        );
    }
    let post_frags = fragment_ids(&ds);
    let post_scan = scan(&ds).await;
    eprintln!(
        "G1 fragments {} -> {} (removed {}, added {}); compaction committed v{v_compact}; \
         last cycle version v{}",
        pre_frags.len(),
        post_frags.len(),
        m.fragments_removed,
        m.fragments_added,
        receipt[&(CYCLES - 1)]
    );

    // G1a fragment count dropped.
    assert!(
        post_frags.len() < pre_frags.len(),
        "G1a FAIL: fragment count did not drop ({} -> {})",
        pre_frags.len(),
        post_frags.len()
    );
    // G1d the young fragments were not rewritten (same ids survive).
    assert!(
        young.iter().all(|f| post_frags.contains(f)),
        "G1d FAIL: a young fragment was rewritten: young {young:?}, after {post_frags:?}"
    );
    // G1c row count unchanged.
    assert_eq!(
        post_scan.len(),
        pre_scan.len(),
        "G1c FAIL: row count changed across compaction"
    );
    // G1b every row's cycle_id maps through the receipt to the version that
    // originally wrote it. Independent check: the row must be ABSENT at
    // receipt[c] - 1 and PRESENT at receipt[c] — checkout, not the receipt.
    let mut rcpt = receipt.clone();
    if disabled("receipt") {
        for v in rcpt.values_mut() {
            *v += 1;
        }
    }
    let post_set: BTreeSet<Row> = post_scan.iter().copied().collect();
    for c in 0..CYCLES {
        let v = rcpt[&c];
        let at_v: BTreeSet<Row> = scan(&ds.checkout_version(v).await.expect("checkout"))
            .await
            .into_iter()
            .collect();
        let at_prev: BTreeSet<Row> = if v > 1 {
            scan(&ds.checkout_version(v - 1).await.expect("checkout"))
                .await
                .into_iter()
                .collect()
        } else {
            BTreeSet::new()
        };
        let written: BTreeSet<Row> = at_v.difference(&at_prev).copied().collect();
        let tagged: BTreeSet<Row> = post_set
            .iter()
            .filter(|r| r.cycle_id == c)
            .copied()
            .collect();
        assert_eq!(
            written, tagged,
            "G1b FAIL: rows tagged cycle {c} are not the rows version v{v} wrote"
        );
    }
    eprintln!(
        "G1 PASS: {} rows, every cycle_id maps through the receipt to its writing version",
        post_scan.len()
    );

    // ── G2: time travel intact ──────────────────────────────────────────────
    let (joined_post, orphans_post) = join(&post_scan, &receipt);
    assert!(orphans_post.is_empty());
    for &v in &probe_versions {
        let read_at = if disabled("time_travel") { v + 1 } else { v };
        let t = Instant::now();
        let after = scan(&ds.checkout_version(read_at).await.expect("checkout")).await;
        report_io(&format!("checkout+scan v{v}"), t.elapsed());
        assert_eq!(
            after, before[&v],
            "G2 FAIL: checkout(v{v}) after compaction differs from before (rows or order)"
        );
        // The projection: at(v, 0) over the compacted latest selects the same set.
        let horizon = if disabled("projection") { v + 1 } else { v };
        let ix = deinterlace_indices(&joined_post, &QueryReference::at(horizon, 0), &NoDeps);
        let projected: BTreeSet<Row> = ix.iter().map(|&i| *joined_post[i as usize].row).collect();
        let truth: BTreeSet<Row> = before[&v].iter().copied().collect();
        assert_eq!(
            projected, truth,
            "G2 FAIL: QueryReference::at(v{v}) over the compacted latest is not checkout(v{v})"
        );
    }
    eprintln!("G2 PASS: checkout at {probe_versions:?} identical in rows and order; at(v) projection == checkout(v)");

    // ── G3.3: ties within a cycle, deinterlace order across compaction ──────
    let (joined_pre, _) = join(&pre_scan, &receipt);
    let at_latest = QueryReference::at(v_compact, 0);
    let ids_pre = identities(
        &joined_pre,
        &deinterlace_indices(&joined_pre, &at_latest, &NoDeps),
    );
    let mut post_for_order = post_scan.clone();
    if disabled("tie_order") {
        post_for_order = reorder_within_cycles(&post_for_order);
    }
    let (joined_post_o, _) = join(&post_for_order, &receipt);
    let ids_post = identities(
        &joined_post_o,
        &deinterlace_indices(&joined_post_o, &at_latest, &NoDeps),
    );
    assert_eq!(
        ids_pre.len() as u64,
        CYCLES * ROWS_PER_CYCLE,
        "anti-vacuity: every row admitted"
    );
    assert_eq!(
        ids_post, ids_pre,
        "G3.3 FAIL: deinterlace order (scan-order tie-break) changed across compaction"
    );
    eprintln!("G3.3 PASS: deinterlace output order identical before/after compaction ({} rows, ties broken by scan order)", ids_pre.len());

    // G3.3 can-fire (always runs): a reorder inside cycles DOES change the
    // scan-order result, and the stream_position tie-break does not.
    let reordered = reorder_within_cycles(&post_scan);
    let (joined_re, _) = join(&reordered, &receipt);
    let ids_re = identities(
        &joined_re,
        &deinterlace_indices(&joined_re, &at_latest, &NoDeps),
    );
    assert_ne!(
        ids_re, ids_pre,
        "can-fire: a within-cycle reorder must change the scan-order deinterlace output"
    );
    let ids_sp_pre = identities(
        &joined_pre,
        &deinterlace_with_stream_position(&joined_pre, &at_latest),
    );
    let ids_sp_re = identities(
        &joined_re,
        &deinterlace_with_stream_position(&joined_re, &at_latest),
    );
    assert_eq!(
        ids_sp_re, ids_sp_pre,
        "the (version, stream_position) key must be invariant under a within-cycle reorder"
    );
    assert_eq!(
        ids_sp_pre, ids_pre,
        "on the as-written order, the proposed key agrees with today's output"
    );

    // ── G3.4: local trajectories across compaction ──────────────────────────
    let mut post_for_traj = post_scan.clone();
    if disabled("trajectory") {
        post_for_traj = reorder_within_cycles(&post_for_traj);
    }
    assert_eq!(
        trajectory_ids(&post_for_traj, true),
        trajectory_ids(&pre_scan, true),
        "G3.4 FAIL: tied cast_seq (cycle id) trajectory changed across compaction"
    );
    assert_eq!(
        trajectory_ids(&post_scan, false),
        trajectory_ids(&pre_scan, false),
        "G3.4 FAIL: unique cast_seq (stream_position) trajectory changed across compaction"
    );
    assert_ne!(
        trajectory_ids(&reordered, true),
        trajectory_ids(&pre_scan, true),
        "can-fire: a within-cycle reorder must change the tied-cast_seq trajectory"
    );
    assert_eq!(
        trajectory_ids(&reordered, false),
        trajectory_ids(&pre_scan, false),
        "stream_position cast_seq must be invariant under a within-cycle reorder"
    );
    eprintln!("G3.4 PASS: both cast_seq keys identical across compaction; only stream_position survives a reorder");

    // ── G3.1: versions without a cycle — ref == the compaction version ──────
    for &c in &LATE_CYCLES {
        let v = seal(&path, c, false, false).await;
        receipt.insert(c, v);
    }
    // G3.2 setup: the orphan cycle commits, its receipt write "crashes".
    let v_orphan = seal(&path, ORPHAN_CYCLE, false, false).await;
    let ds = Dataset::open(&path).await.expect("reopen");
    let latest = scan(&ds).await;
    let owned: BTreeSet<u64> = receipt.values().copied().collect();
    assert!(
        !owned.contains(&v_compact),
        "precondition: the compaction version v{v_compact} belongs to no cycle"
    );
    let (joined, orphans) = join(&latest, &receipt);
    let gap_versions: Vec<u64> = (receipt[&(CYCLES - 1)] + 1..=v_compact).collect();
    assert_eq!(
        gap_versions.len(),
        2,
        "lance 14 compaction commits ReserveFragments + Rewrite: two cycle-less versions"
    );
    for &gap in &gap_versions {
        let gap_ref = if disabled("gap_classify") {
            v_compact + 1
        } else {
            gap
        };
        for (rung, late_status) in [
            (
                0u8,
                lance_graph_planner::temporal::TemporalStatus::Anachronistic,
            ),
            (9u8, lance_graph_planner::temporal::TemporalStatus::Spoiler),
        ] {
            let q = QueryReference::at(gap_ref, rung);
            for j in &joined {
                let want = if j.row.cycle_id < CYCLES {
                    lance_graph_planner::temporal::TemporalStatus::Contemporary
                } else {
                    late_status
                };
                assert_eq!(
                    lance_graph_planner::temporal::classify(j.version, 0, &q),
                    want,
                    "G3.1 FAIL: cycle {} (v{}) at ref v{gap_ref} rung {rung}",
                    j.row.cycle_id,
                    j.version
                );
            }
        }
    }
    let strict_gap = deinterlace_indices(&joined, &QueryReference::at(v_compact, 0), &NoDeps);
    assert_eq!(
        strict_gap.len() as u64,
        CYCLES * ROWS_PER_CYCLE,
        "G3.1: a Strict reader at the compaction version sees exactly the pre-compaction cycles"
    );
    eprintln!(
        "G3.1 PASS: ref = each compaction version {gap_versions:?}: cycles 0..{CYCLES} Contemporary, {LATE_CYCLES:?} \
         Anachronistic (rung 0) / Spoiler (rung 9)"
    );

    // ── G3.2: the orphan ────────────────────────────────────────────────────
    assert_eq!(
        orphans.len() as u64,
        ROWS_PER_CYCLE,
        "the orphan cycle's rows are in Lance and lack a receipt entry"
    );
    assert!(orphans.iter().all(|r| r.cycle_id == ORPHAN_CYCLE));
    // The rule tested: the join excludes orphans, so no reader at any horizon
    // (Strict at an old version, or at_latest) dispatches on them.
    let mut joined_g32 = joined.clone();
    if disabled("orphan") {
        // The forbidden default: version 0, visible everywhere.
        joined_g32.extend(orphans.iter().map(|r| Joined { row: r, version: 0 }));
    }
    for q in [
        QueryReference::at(receipt[&0], 0),
        QueryReference::at(v_orphan, 0),
        QueryReference::default(),
        QueryReference::at(u64::MAX, 9),
    ] {
        let ix = deinterlace_indices(&joined_g32, &q, &NoDeps);
        assert!(
            ix.iter()
                .all(|&i| joined_g32[i as usize].row.cycle_id != ORPHAN_CYCLE),
            "G3.2 FAIL: an orphan row (no receipt) was dispatched at ref {}",
            q.ref_version
        );
    }
    eprintln!(
        "G3.2: {} orphan rows (cycle {ORPHAN_CYCLE}, committed at v{v_orphan}) excluded by the join at every horizon",
        orphans.len()
    );

    // ── G4: cost ────────────────────────────────────────────────────────────
    report_io("partial compaction (plan+rewrite+commit)", t_compact);
    let q = QueryReference::at(v_compact, 0);
    let iters = 2_000u32;
    let t = Instant::now();
    let mut sink = 0usize;
    for _ in 0..iters {
        sink += std::hint::black_box(deinterlace_indices(
            std::hint::black_box(&joined),
            &q,
            &NoDeps,
        ))
        .len();
    }
    let ns = t.elapsed().as_nanos() as f64 / f64::from(iters) / joined.len() as f64;
    eprintln!(
        "G4 deinterlace_indices: {:.1} ns/row over {} rows ({} admitted/iter, {} profile)",
        ns,
        joined.len(),
        sink / iters as usize,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
}

/// G3.2 FINDING: `temporal.rs` has no correct input for "this row's version is
/// unknown". `DeinterlaceRow::lance_version` returns a plain `LanceVersion`, so
/// an implementor must pick a number, and every candidate leaks at some
/// horizon. Each arm is asserted as the leak it is; if one ever stops leaking,
/// `temporal.rs` grew a semantics this finding must be rewritten against.
/// The rule the probe adopts instead lives in the receipt join: no receipt
/// entry ⇒ the row is not joined ⇒ never handed to `temporal.rs`.
#[test]
fn g3_2_temporal_has_no_input_for_unknown_version() {
    use lance_graph_planner::temporal::{classify, TemporalStatus};
    let old = QueryReference::at(5, 0);
    let latest = QueryReference::default();
    // version 0: Contemporary for a Strict reader at ANY horizon, even v5.
    assert_eq!(classify(0, 0, &old), TemporalStatus::Contemporary);
    // version u64::MAX: Contemporary for the at_latest default.
    assert_eq!(classify(u64::MAX, 0, &latest), TemporalStatus::Contemporary);
    // knowable_from = u64::MAX: Unknowable at finite refs, but NOT at the
    // default — `knowable_from > ref_version` is false when both are MAX.
    assert_eq!(classify(0, u64::MAX, &old), TemporalStatus::Unknowable);
    assert_eq!(classify(0, u64::MAX, &latest), TemporalStatus::Contemporary);
    // Can-stay-silent: a receipted row at v3 behaves normally at both refs.
    assert_eq!(classify(3, 0, &old), TemporalStatus::Contemporary);
    assert_eq!(classify(6, 0, &old), TemporalStatus::Anachronistic);
}

/// Optional control arm: stable row ids ON. Compares Lance's own
/// `_row_created_at_version` with the receipt, before and after compaction.
#[tokio::test(flavor = "multi_thread")]
async fn stable_row_id_control_arm() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("ds").to_string_lossy().to_string();
    let mut receipt = BTreeMap::new();
    for c in 0..CYCLES {
        receipt.insert(c, seal(&path, c, c == 0, true).await);
    }
    let mut ds = Dataset::open(&path).await.expect("open");
    let read = |ds: Dataset| async move {
        let mut sc = ds.scan();
        sc.project(&["cycle_id", "_row_created_at_version"])
            .expect("project");
        let bs: Vec<RecordBatch> = sc
            .try_into_stream()
            .await
            .expect("scan")
            .try_collect()
            .await
            .expect("collect");
        let mut out = Vec::new();
        for b in &bs {
            let c = u64_col(b, "cycle_id");
            let v = u64_col(b, "_row_created_at_version");
            out.extend((0..b.num_rows()).map(|i| (c.value(i), v.value(i))));
        }
        out
    };
    let before = read(ds.clone()).await;
    let pre = fragment_ids(&ds);
    let young: Vec<u32> = pre[HORIZON as usize..].iter().map(|&f| f as u32).collect();
    compact_files(
        &mut ds,
        CompactionOptions {
            excluded_fragment_ids: young,
            ..Default::default()
        },
        None,
    )
    .await
    .expect("compact");
    let after = read(ds.clone()).await;
    assert!(
        fragment_ids(&ds).len() < pre.len(),
        "CONTROL: compaction rewrote nothing"
    );
    let mismatch = |rows: &[(u64, u64)]| rows.iter().filter(|(c, v)| receipt[c] != *v).count();
    eprintln!(
        "CONTROL (stable row ids ON): _row_created_at_version != receipt[cycle_id] for {} rows \
         before compaction, {} after, of {}",
        mismatch(&before),
        mismatch(&after),
        after.len()
    );
    assert_eq!(
        mismatch(&before),
        0,
        "Lance's created-at version agrees with the receipt"
    );
    assert_eq!(
        mismatch(&after),
        0,
        "Lance's created-at version survives compaction and still agrees with the receipt"
    );
}
