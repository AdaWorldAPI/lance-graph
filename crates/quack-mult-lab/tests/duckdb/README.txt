DuckDB is the semantic oracle for this suite. Expected values in
cases_expected.tsv are NEVER hand-edited — regenerate by running:

    python3 tests/duckdb/oracle.py > tests/duckdb/cases_expected.tsv

with a duckdb-equipped Python 3. Same convention as
lance-graph-quack/tests/duckdb/. Encoding: one line per case,
`case_id <TAB> sql <TAB> expected`; scalar rows as `:`-joined columns,
bag results as sorted comma lists with one entry per multiplicity,
grouped results as `key:count;...` sorted by key.
