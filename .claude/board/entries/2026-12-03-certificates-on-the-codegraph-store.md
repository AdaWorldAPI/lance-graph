# Verdict certificates placed on the codegraph store (2026-12-03)

**Status:** MEASURED, lab only. `lance_graph_codegraph::certificate_store`, `tests/certificate_store.rs`.

`Codegraph::attach_certificates(dir, certificates)` places each certificate on the position of its
writer function. Both inputs come from the same LLBC, so no name matching is needed:

- the census (format 2) writes the byte span of the writer function's definition, which is the span
  `ruff_charon` writes on that function's `DEFINES` row;
- it also writes the crate revision, FNV-1a 64 over the crate's sorted `path\tfnv64` lines. The store
  computes the same value from `<crate>.files.tsv`.

The store reads each crate's revision together with its rows, when it opens and at every committed
refresh. Certificates are checked against that recorded revision, not against the directory as it is
later (Codex P1). A certificate is placed only when the store holds the same crate revision. Certificates of another
revision, and certificates whose file no `files.tsv` lists, are handed back. A certificate of the
store's own revision whose span no definition has refuses the whole call. Read it per position with
`certificates_at`, or as a mask per W lane and required certification with `certified`, which reads
every edge through `Epi5Declarations`. A committed refresh removes every placed certificate.

- Real stores of `lance-graph-thought-git` were imported by `ruff_charon` from the B0 and A0 LLBC.
  - On `main`: the 6 B0 certificates land on 4 positions (`open_table`, `write`, `discard`, and the
    `write_parallel` closure body); all 26 mutant certificates come back as another revision.
  - On the HashMap base: 6 placed, 28 back. Its three Direct certificates are `<construct Table>`
    and two `remove`s.
- B5 and B6 change only `paged.rs`. Their writer file `spaces.rs` is byte-identical to the base, so
  a per-file digest would have placed them; the crate revision does not.
- The regenerated census files keep their first six columns byte-identical to the format 1 files.
- 9 tests; 6 disable runs (revision check, refresh clear, refresh revision update, lane filter, rung,
  unplaced refusal) each go red.

OPEN:
- the edges still carry no S/P/O, and the class is a test constant;
- the runs files are still hand-written;
- a refresh drops every certificate, not only those of the refreshed crate;
- Verus rows (`proofs`) are not placed: they carry a span but no crate revision.
