#!/usr/bin/env bash
# Does a consumer written against the interface of 08b8fe103b41 (the commit
# before #2574) still compile and get the same answers?
#
#   consumer_compat.sh fixtures    tests/consumer_compat.rs of each crate, the
#                                  same bytes in the old tree and in this one.
#                                  Green here and red there means the fixture is
#                                  wrong, not the consumer.
#   consumer_compat.sh old-tests   the tests and examples these crates had then,
#                                  unchanged, against the code of now. They read
#                                  the interface the way a consumer does.
#   consumer_compat.sh api         cargo-semver-checks: signatures, fields,
#                                  variants, trait implementations.
#   consumer_compat.sh             all three.
#
# A crate name after the word runs that crate alone. A new file counts for
# `old-tests` once git knows it (`git add`); until then the run is refused.
#
# The third alone is not enough: it reads names and types, so it does not see a
# call that now panics or answers differently. And it skips a `publish = false`
# crate without a word unless the crate is named, which is why every crate is
# named here and why a run that checked nothing is an error.
#
# COMPAT_BASE overrides the baseline. Needs the ndarray checkout beside this
# repository, as every build of these crates does.
set -euo pipefail

BASE=${COMPAT_BASE:-08b8fe103b41c8fe02463f31e845fbcc11765156}
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
WHAT=${1:-all}
ONLY=${2:-}

FIXTURES=(planner codegraph xlog)
# crate, features
API=(
  "contract"
  "dt64"
  "xlog"
  "codegraph"
  "planner"
  "supervisor cycle-driver"
  "thought-git land"
  "flow cycle"
)
# What of the old tests runs: crate, then the arguments of `cargo test`.
OLD=(
  "lance-graph-dt64 --tests"
  "lance-graph-xlog --tests"
  "lance-graph-codegraph --tests"
  "lance-graph-planner --tests --examples"
  "lance-graph-supervisor --tests --features cycle-driver"
  "lance-graph-flow --tests --features cycle"
  "lance-graph-dt64-lance --tests"
  "drf-focus-probe --tests"
)

# Old tests that no longer hold, by full name, with the crate they belong to.
# Each fixes how many mask-risc programs a count runs. Since Jan's decision of
# 2027-01-02 (EXO-489) a count of pairs held once is a popcount and runs none.
# What they say about answers is checked by the tests of the same names in this
# tree. A test is added here only by such a decision.
NO_LONGER=(
  "lance-graph-xlog composing_views_runs_nothing"
  "lance-graph-xlog join_size_equals_materialized_rows_without_building_any"
  "lance-graph-xlog join_size_grows_quadratically_while_work_grows_with_ids"
  "lance-graph-xlog a_foreign_frame_store_with_its_own_seal_is_refused_before_any_program_runs"
)

case $WHAT in fixtures | old-tests | api | all) ;; *)
  sed -n '2,/^set/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit 2
  ;;
esac

# Beside this repository, so that `../ndarray` is found from there as well.
TREE=$(mktemp -d "$(dirname "$ROOT")/.compat-XXXXXX")
trap 'git -C "$ROOT" worktree remove --force "$TREE"' EXIT
git -C "$ROOT" worktree add --quiet --detach --force "$TREE" "$BASE"

wants() { [[ $WHAT == all || $WHAT == "$1" ]]; }
ran=0
skips() {
  [[ -n $ONLY && $ONLY != "$1" ]] && return 0
  ran=$((ran + 1))
  return 1
}

if wants fixtures; then
  for c in "${FIXTURES[@]}"; do
    skips "lance-graph-$c" && continue
    f=crates/lance-graph-$c/tests/consumer_compat.rs
    cp "$ROOT/$f" "$TREE/$f"
    for at in "$TREE" "$ROOT"; do
      echo "== $c in $([[ $at == "$TREE" ]] && echo "the old tree" || echo "this tree")"
      (cd "$at/crates/lance-graph-$c" && cargo test --quiet --test consumer_compat)
    done
    rm "$TREE/$f"
  done
fi

if wants api; then
  for line in "${API[@]}"; do
    read -r c feature <<<"$line"
    name=lance-graph-$c
    skips "$name" && continue
    echo "== $name"
    log=$(mktemp)
    (cd "$ROOT/crates/$name" && cargo semver-checks -p "$name" \
      --baseline-root "$TREE/crates/$name" --release-type minor \
      --only-explicit-features ${feature:+--features "$feature"}) 2>&1 | tee "$log"
    grep -q "Checked.*checks" "$log" || {
      echo "$name was not checked"
      exit 1
    }
    rm "$log"
  done
fi

if wants old-tests; then
  new=$(git -C "$ROOT" ls-files --others --exclude-standard -- crates)
  if [[ -n $new ]]; then
    printf 'not known to git, so the old tests would run without them:\n%s\n' "$new"
    exit 1
  fi
  # The code of now with the tests of then. A test that came later goes, so
  # that only the old ones speak.
  # `stash create` names the working tree without touching it; it is silent
  # when nothing is changed.
  now=$(git -C "$ROOT" stash create)
  git -C "$TREE" checkout --quiet --force --detach "${now:-$(git -C "$ROOT" rev-parse HEAD)}"
  for line in "${OLD[@]}"; do
    read -r -a args <<<"$line"
    dir=crates/${args[0]}
    skips "${args[0]}" && continue
    for part in tests examples; do
      git -C "$TREE" rm -r --quiet --force --ignore-unmatch "$dir/$part"
      git -C "$TREE" cat-file -e "$BASE:$dir/$part" 2>/dev/null &&
        git -C "$TREE" checkout --quiet "$BASE" -- "$dir/$part"
    done
    but=()
    for line in "${NO_LONGER[@]}"; do
      read -r crate name <<<"$line"
      [[ $crate == "${args[0]}" ]] && but+=(--skip "$name")
    done
    echo "== the old tests of ${args[0]}${but:+, $((${#but[@]} / 2)) no longer held}"
    (cd "$TREE/$dir" && cargo test --quiet "${args[@]:1}" ${but:+-- --exact "${but[@]}"})
  done
fi
if [[ $ran == 0 ]]; then
  echo "nothing checked: $WHAT knows no crate $ONLY"
  exit 1
fi
echo "a consumer of ${BASE:0:12} is served"
