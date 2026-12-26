#!/usr/bin/env bash
# Re-run the KAF-1 writer census on one commit and write the certificates and the codegraph
# store they are placed on, from measurements only.
#
#   rerun.sh <commit> <name>
#
# For each arm (B0 the unmodified crate, B2/B4/B5/B6 the mutants of arms.py) it applies the
# arm to a worktree of <commit>, extracts the crate's LLBC with Charon, runs the census with
# --certificate-out, and runs the execution oracle (kaf1_equiv.rs). Then it runs the census on
# B5 with --disable container-summary. It writes, into lance-graph-codegraph's test data:
#
#   certificate/<name>.census.tsv     the census rows of every arm
#   certificate/<name>.runs.tsv       one row per arm, derived by derive_runs.py from what was
#                                     measured (its docstring states each rule)
#   certificate_store/<name>/         `ruff_charon import` of B0's LLBC: the store
#
# If any arm departs from its expected outcome, or an oracle run fails for any reason but its
# divergence assertions, nothing is written: the script exits non-zero and keeps every log,
# printing where they are. A departure is a finding for a person, not a fixture.
#
# The worktree must sit beside the sibling ndarray checkout (the workspace patches ../ndarray).
#
# Environment: CHARON (a Charon fork checkout, c69e231), RUFF_CHARON (the ruff_charon binary),
# WT (worktree path, default ../lg-census beside the repo), KEEP=1 keeps the worktree and the
# logs even on success.
set -euo pipefail

commit=${1:?usage: rerun.sh <commit> <name>}
name=${2:?usage: rerun.sh <commit> <name>}
P=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$P" rev-parse --show-toplevel)
CHARON=${CHARON:-$REPO/../adaworldapi/charon}
RUFF_CHARON=${RUFF_CHARON:-$REPO/../ruff/crates/ruff_charon/target/release/ruff_charon}
WT=${WT:-$REPO/../lg-census}
DATA=$REPO/crates/lance-graph-codegraph/tests/data
TMP=$(mktemp -d)
CRATE=$WT/crates/lance-graph-thought-git
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$TMP/target} CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0

census_out=$DATA/certificate/$name.census.tsv
runs_out=$DATA/certificate/$name.runs.tsv
store_out=$DATA/certificate_store/$name
for f in "$census_out" "$runs_out" "$store_out"; do
  [ -e "$f" ] && { echo "refusing to overwrite $f" >&2; exit 2; }
done

git -C "$REPO" worktree add -q --detach "$WT" "$commit"
cleanup() {
  status=$?
  [ "${KEEP:-0}" = 1 ] || git -C "$REPO" worktree remove --force "$WT"
  if [ "$status" -ne 0 ] || [ "${KEEP:-0}" = 1 ]; then
    echo "logs kept in $TMP" >&2
  else
    rm -rf "$TMP"
  fi
}
trap cleanup EXIT

declare -A features=([B2]=kaf1_m2 [B4]=kaf1_m4)
: >"$TMP/results.tsv"
for arm in B0 B2 B4 B5 B6; do
  git -C "$WT" checkout -q -- crates/lance-graph-thought-git
  git -C "$WT" clean -qfd -- crates/lance-graph-thought-git
  python3 -I "$P/arms.py" "$CRATE" "$arm" >/dev/null
  # A relative --dest-file: Charon records the path in the LLBC, and the store keeps it.
  (cd "$CRATE" && "$CHARON/charon/target/release/charon" cargo --no-dedup-serialized-ast \
     --hide-marker-traits --dest-file "$arm.llbc" -- --lib >"$TMP/$arm.charon.log" 2>&1)
  # Charon resolves the relative path against the workspace root, not the crate.
  if [ -f "$WT/$arm.llbc" ]; then mv "$WT/$arm.llbc" "$TMP/$arm.llbc"
  elif [ -f "$CRATE/$arm.llbc" ]; then mv "$CRATE/$arm.llbc" "$TMP/$arm.llbc"
  else echo "Charon wrote no $arm.llbc in $WT or $CRATE" >&2; exit 1; fi
  python3 -I "$P/census.py" "$TMP/$arm.llbc" --certificate-out "$TMP/census.tsv" --arm "$arm" \
    >"$TMP/$arm.census.out"
  verdict=$(awk -F'\t' '$1=="VERDICT"{print $2}' "$TMP/$arm.census.out")
  cp "$P/kaf1_equiv.rs" "$CRATE/tests/"
  feat=()
  [ -n "${features[$arm]:-}" ] && feat=(--features "${features[$arm]}")
  # A test binary that does not build is a broken arm, never a divergence.
  (cd "$CRATE" && cargo test -q --test kaf1_equiv "${feat[@]}" --no-run >"$TMP/$arm.build.log" 2>&1)
  # The run's exit status is not used: derive_runs.py classifies the log itself.
  (cd "$CRATE" && cargo test -q --test kaf1_equiv "${feat[@]}" >"$TMP/$arm.oracle.log" 2>&1) || true
  printf '%s\t%s\t%s\n' "$arm" "$verdict" "$TMP/$arm.oracle.log" >>"$TMP/results.tsv"
  echo "$arm census=$verdict"
done

disabled=$(python3 -I "$P/census.py" "$TMP/B5.llbc" --disable container-summary \
  | awk -F'\t' '$1=="VERDICT"{print $2}')
echo "B5 --disable container-summary: census=$disabled"

python3 -I "$P/derive_runs.py" "$TMP/results.tsv" "$disabled" >"$TMP/runs.tsv"
cp "$TMP/runs.tsv" "$runs_out"
cp "$TMP/census.tsv" "$census_out"
mkdir -p "$store_out"
(cd "$TMP" && "$RUFF_CHARON" import "$store_out" B0.llbc lance_graph_thought_git)
# rows.tsv is the fallback the store reads only without rows.bin: a redundant copy in test data.
rm -f "$store_out"/*.rows.tsv
echo "wrote $census_out $runs_out $store_out (commit $(git -C "$WT" rev-parse --short HEAD))"
