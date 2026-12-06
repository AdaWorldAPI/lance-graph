#!/usr/bin/env bash
# Controlled before/after comparison of two ndarray revisions under this
# crate, unchanged. Each arm gets its own ndarray worktree (wired in by a
# command-line [patch], no manifest edit) and its own target directory; both
# use the repo's .cargo/config.toml flags and rust-toolchain.toml. Timed runs
# alternate in ABBA order. Nothing here changes arithmetic.
#
#   tools/ab_ndarray/run.sh <ndarray-checkout> <rev-A> <rev-B> <workdir>
#
# Needs fixtures/easyocr (tools/oracle.py), gcc, gdb, objdump, python3.
set -euo pipefail
ND=$(realpath "$1"); RA=$2; RB=$3; W=$(realpath -m "$4")
CRATE=$(cd "$(dirname "$0")/../.." && pwd)
TOOLS=$CRATE/tools/ab_ndarray
REPO=$(git -C "$CRATE" rev-parse --show-toplevel)
mkdir -p "$W/runs"
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0

for arm in A B; do
  rev=$RA; [ $arm = B ] && rev=$RB
  want=$(git -C "$ND" rev-parse --verify "$rev^{commit}")
  if [ -d "$W/nd-$arm" ]; then
    # A reused worktree must be the requested revision, unmodified; otherwise
    # both arms would silently measure whatever an earlier run checked out.
    have=$(git -C "$W/nd-$arm" rev-parse HEAD)
    [ "$have" = "$want" ] || { echo "nd-$arm is at $have, not $rev ($want): remove it or use another workdir" >&2; exit 2; }
    [ -z "$(git -C "$W/nd-$arm" status --porcelain)" ] || { echo "nd-$arm has local changes: remove it or use another workdir" >&2; exit 2; }
  else
    git -C "$ND" worktree add -f --detach "$W/nd-$arm" "$want"
  fi
  echo "arm $arm: ndarray $(git -C "$W/nd-$arm" rev-parse HEAD)"
  P="patch.\"https://github.com/AdaWorldAPI/ndarray\".ndarray.path=\"$W/nd-$arm\""
  mkdir -p "$W/bin-$arm"
  ( cd "$CRATE"
    CARGO_TARGET_DIR=$W/t$arm cargo --config "$P" test --release --no-run --message-format=json 2>"$W/build-$arm.log" \
      | python3 -c 'import sys,json
for l in sys.stdin:
    m=json.loads(l)
    if m.get("reason")=="compiler-artifact" and m.get("executable"):
        print(m["target"]["name"]+"\t"+m["executable"])' > "$W/tests-$arm.tsv"
    CARGO_TARGET_DIR=$W/t$arm cargo --config "$P" build --release --examples 2>>"$W/build-$arm.log"
    cp Cargo.lock "$W/Cargo-$arm.lock" )
  while IFS=$'\t' read -r n p; do cp "$p" "$W/bin-$arm/test-$n"; done < "$W/tests-$arm.tsv"
  cp "$W/t$arm/release/examples/"{certify,bench_resident} "$W/bin-$arm/"
  # The ndarray-only microbenchmark for lut9 / lut_u8.
  h=$W/lutbench-$arm; mkdir -p "$h/src" "$h/.cargo"
  cp "$TOOLS/lutbench/src/main.rs" "$h/src/"; cp "$REPO/.cargo/config.toml" "$h/.cargo/"; cp "$REPO/rust-toolchain.toml" "$h/"
  printf '[package]\nname = "lutbench"\nversion = "0.0.0"\nedition = "2021"\npublish = false\n[workspace]\n[dependencies]\nndarray = { path = "%s", default-features = false, features = ["std"] }\n' "$W/nd-$arm" > "$h/Cargo.toml"
  ( cd "$h" && CARGO_TARGET_DIR=$W/lt-$arm cargo build -q --release )
done
gcc -O2 -shared -fPIC -o "$W/alloccount.so" "$TOOLS/alloccount.c" -ldl

cd "$CRATE"
echo "== 1. correctness: unit, operator falsifiers, 38 sites x 9 strata, certify registers"
for arm in A B; do
  "$W/bin-$arm/test-lance_graph_tflite" 2>&1 | grep "test result"
  "$W/bin-$arm/test-resident" 2>&1 | grep "test result"
  "$W/bin-$arm/test-easyocr" --ignored 2>&1 | grep "test result"
  "$W/bin-$arm/certify" > "$W/certify-$arm.out" 2>&1
done
cmp "$W/certify-A.out" "$W/certify-B.out" && echo "certify output byte-identical"
grep -c "Codec9 encodes 1, decodes 2" "$W/certify-A.out" "$W/certify-B.out"

echo "== 2. generated instructions (addresses normalized)"
python3 -I "$TOOLS/fndiff.py" "$W/bin-A/bench_resident" "$W/bin-B/bench_resident" | grep -v ": {}$" | grep -E "^functions|^instructions|mnemonic delta|only in"
python3 -I "$TOOLS/hotdiff.py" "$W/bin-A/bench_resident" "$W/bin-B/bench_resident" "$TOOLS" | head -8

echo "== 3. runtime capability reads (cpu_guard executions under gdb)"
for arm in A B; do
  printf "$arm cpuid sites %s  " "$(objdump -d --no-show-raw-insn "$W/bin-$arm/bench_resident" | grep -c $'\tcpuid')"
  BENCH_REPEATS=1 gdb -q -batch -ex "set pagination off" -ex "source $TOOLS/capcount.py" "$W/bin-$arm/bench_resident" 2>&1 | grep CAPREADS
done

echo "== 4. heap traffic and peak RSS"
for arm in A B; do printf "$arm "; BENCH_REPEATS=1 LD_PRELOAD=$W/alloccount.so "$W/bin-$arm/bench_resident" 2>&1 >/dev/null | grep ALLOC; done

echo "== 5. timing, ABBA x3"
i=0
for pair in AB BA AB BA AB BA; do for arm in $(echo $pair | fold -w1); do
  i=$((i+1)); "$W/bin-$arm/bench_resident" > "$W/runs/$(printf %02d $i)-$arm.out" 2>&1
done; done
python3 -I "$TOOLS/summarize.py" "$W/runs"
for pair in AB BA AB BA AB BA; do for arm in $(echo $pair | fold -w1); do printf "$arm "; "$W/lt-$arm/release/lutbench"; done; done
sha256sum "$W"/bin-?/{bench_resident,certify,test-easyocr} "$W"/lt-?/release/lutbench
