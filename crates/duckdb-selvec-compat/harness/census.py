"""Every function of DuckDB's C API with one verdict each (EXO-671).

    python3 census.py <duckdb.h> [--list]

Exits 1 when a function falls under no rule, so a newer header cannot add one
unseen. Verdicts:

  same    our own function under DuckDB's name, compared by `run.sh`
  lend    DuckDB reads our lanes: the Arrow exchange
  text    needs SQL text, which has no way into Quack yet
  shape   holds an answer in DuckDB's memory layout; ours stays in lanes
  engine  drives or extends DuckDB itself: refused, a second executor
"""

import re
import sys
from collections import Counter

# First match wins.
RULES = [
    ("same", r"(create|destroy)_selection_vector|selection_vector_get_data_ptr"),
    ("lend", r"arrow_scan|arrow_array_scan|schema_from_arrow|data_chunk_from_arrow"),
    ("lend", r"to_arrow_schema|data_chunk_to_arrow|.*arrow_(converted_schema|options|stream)"),
    (
        "text",
        r"query.*|arrow_(column_count|row_count|rows_changed)|prepare.*|nparams|parameter_.*|param_.*|clear_bindings|extract_statements.*"
        r"|bind_(?!get|set|add).*|execute_(?!tasks|n_tasks).*|pending_.*|destroy_(prepare|extracted|pending)"
        r"|prepared_.*",
    ),
    (
        "shape",
        r"(column(?!_has_default)|row|rows|result|value|nullmask|fetch|data_chunk|vector|validity|list|struct"
        r"|array|map|union|enum|decimal|string)_.*|stream_fetch_chunk|slice_vector|unsafe_.*"
        r"|(create|destroy)_(result|data_chunk|vector|value|logical_type)|get_type_id"
        r"|(create|get)_(?!config).*(type|value|bool|u?int\d+|hugeint|varchar|varchar_length|float|double|date|time.*"
        r"|interval|blob|bit|uuid|bignum|decimal|size|child|key|null.*)"
        r"|(from|to)_(date|time|time_tz|timestamp)|is_(finite|valid|null).*|(u?hugeint|double)_to_.*"
        r"|geometry_.*|logical_type_.*|destroy_arrow",
    ),
    (
        "engine",
        r"open.*|close|connect|disconnect|interrupt|library_version|malloc|free|get_table_names"
        r"|.*(config|client_context|instance_cache|cache|(scalar|aggregate|table|cast|copy)_function"
        r"|function_|bind_|init_|replacement_scan|profiling|append|catalog|log_storage|file"
        r"|expression|table_description|task|execution|error_data|register|column_has_default"
        r"|valid_utf8).*",
    ),
]


def main():
    header = open(sys.argv[1], encoding="utf-8").read()
    names = re.findall(r"^DUCKDB_C_API[^;]*?\bduckdb_(\w+)\s*\(", header, re.MULTILINE)
    if len(names) != header.count("\nDUCKDB_C_API ") or len(set(names)) != len(names):
        sys.exit("a declaration was not read")
    verdict = {n: next((v for v, r in RULES if re.fullmatch(r, n)), "none") for n in names}
    lost = [n for n in names if verdict[n] == "none"]
    if "--list" in sys.argv:
        for n in names:
            print(f"{verdict[n]:7}duckdb_{n}")
    print(f"{len(names)} functions:", dict(Counter(verdict.values()).most_common()))
    if lost:
        sys.exit(f"no verdict: {lost}")


if __name__ == "__main__":
    main()
