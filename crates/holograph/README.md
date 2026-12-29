# holograph

Bit-packed vector search with 3D superposition, in Rust.

## Origin and licence

RedisGraph was the inspiration. The crate was a transition before lance-graph got its own algebra, and is no longer used (maintainer, 2026-12-29).

This crate is an independent implementation, written from the algorithms (GraphBLAS-style sparse operations, Cypher, Hamming search, vector symbolic binding). It is not a port: no code generator or transpiler was involved, and it contains no RedisGraph source. That is the maintainer's statement of 2026-12-29.

It was first kept in the folder `holograph/` of a copy of the RedisGraph repository (imported here in `cf0b298f`). RedisGraph offers AGPLv3 as one of its licences, and this crate carried an `AGPL-3.0` label until 2026-12-29. It is licensed under Apache-2.0, like this repository (`LICENSE`).

A text comparison with RedisGraph's last `master` found nothing in common; see `.claude/board/entries/2026-12-29-holograph-origin-and-licence.md`.
