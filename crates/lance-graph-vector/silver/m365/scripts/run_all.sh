#!/usr/bin/env bash
# Usage: scripts/run_all.sh <vector-binary> <vrl-harness> <new-out-dir>   (the out dir must not exist yet)
# Checks: oracle freshness, Vector (silver + rejects), vrl 0.31 and 0.40, two identical Vector runs.
set -euo pipefail
M="$(cd "$(dirname "$0")/.." && pwd)"; VEC="$1"; H="$2"; C="$M/scripts/compare.py"
[ -e "$3" ] && { echo "out dir exists: $3"; exit 2; }
mkdir -p "$3"/{oracle,vector/vector-data,vector2/vector-data,h031,h040}; OUT="$(cd "$3" && pwd)"
python3 -I "$M/scripts/feed.py" "$M" > "$OUT/envelopes.jsonl"
python3 -I "$M/scripts/oracle.py" "$OUT/oracle" < "$OUT/envelopes.jsonl"
cmp "$OUT/oracle/silver.jsonl" "$M/expected/silver.jsonl" && cmp "$OUT/oracle/rejects.jsonl" "$M/expected/rejects.jsonl" && echo "oracle: expected/ is fresh"
for d in vector vector2; do
  sed -e "s#\${M365_DIR}#$M#g" -e "s#\${M365_OUT}#$OUT/$d#g" "$M/vector/silver_pipeline.yaml" > "$OUT/$d/pipeline.yaml"
  "$VEC" --quiet --config "$OUT/$d/pipeline.yaml" < "$OUT/envelopes.jsonl"
done
for v in 031 040; do
  "$H" "$v" "$M/vrl/m365_silver_v1.vrl" < "$OUT/envelopes.jsonl" > "$OUT/h$v/results.jsonl"
  python3 -I "$M/scripts/split_harness.py" "$OUT/envelopes.jsonl" "$OUT/h$v"
done
for d in vector h031 h040; do
  python3 -I "$C" "$M/expected/silver.jsonl" "$OUT/$d/silver.jsonl"
  python3 -I "$C" "$M/expected/rejects.jsonl" "$OUT/$d/rejects.jsonl"
done
python3 -I - "$OUT" <<'PY'
import json, sys
o = sys.argv[1]
for f in ("silver.jsonl", "rejects.jsonl"):
    a = sorted(json.dumps(json.loads(l), sort_keys=True) for l in open(f"{o}/vector/{f}"))
    b = sorted(json.dumps(json.loads(l), sort_keys=True) for l in open(f"{o}/vector2/{f}"))
    assert a == b, f
print("determinism: two Vector runs are identical")
PY
