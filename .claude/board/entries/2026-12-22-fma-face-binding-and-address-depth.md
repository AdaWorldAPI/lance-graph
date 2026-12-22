# Built: facial parts bound to FMA classes; the whole of FMA fits a 16-byte `is_a` rail once five levels are folded

**Date:** 2026-12-22 · **Status:** TEST-PINNED (`crates/lance-graph-ontology/src/fma_face.rs`, `src/hydrators/fma.rs`, `tests/fma_face_binding.rs`); depth MEASURED on `fma.owl` 5.1.0 · **Coordination:** EXO-631 · **Used by:** the motion-vector probe in PR #2457.

## What exists

- **`FACE_PARTS`:** ten visible parts, each with its FMAID, its MediaPipe landmarks and the bones it rides on (skull, mandible or both).
- **`MUSCLES`:** nine muscles with bony origin and insertion as FMAIDs.
- **`SKULL_LANDMARKS`:** 20 points close to bone. Head pose is fitted on these only.
- **`hydrate_fma_from(path)`:** hydrates a local copy of the official file into the existing FMA slot. The ignored test checks every bound id and label against that file.

FMA states no origin or insertion for most facial muscles. Those edges come from Uberon (CC BY 3.0) through its FMA cross-references. Neither source gives the eyebrow muscles a bony origin.

## Address depth: six levels or sixteen

Measured over all 104,721 FMA classes. Levels count the root.

| rail | levels | `is_a` paths that fit | shortest `part_of` paths that fit |
|---|---|---|---|
| pair rail in the 12-byte facet (`InterleavedPairs`, 6 × `part_of:is_a`) | 6 | 1.5 % | 81.8 % |
| slab (`AxisSlab`) | 12 | 47.6 % | 100 % |
| HHTL16 (`is_a` and `part_of` rails, 16 bytes each) | 16 | 88.2 % | 100 % |
| slab with continuation | 24 | 100 % (deepest: 24) | 100 % |

- One byte per level is enough: the largest fan-out is 226 for `is_a` and 100 for `part_of`; a slot byte holds 255.
- `is_a` is a tree (one parent per class). `part_of` is not: 7,044 of 40,283 classes have more than one parent, so a rail needs a rule for the primary one.
- The bound parts sit at 10 to 12 `is_a` levels: too deep for six, fine for sixteen.
- The image side fits the same address: a 1280×720 frame is 160×90 cells of 8 px, inside one 256×256 `Morton8x8` tile. A 3840×2160 frame needs 16 px cells.

## The two HHTL16 rails, tried on all of FMA

**`is_a` rail: works, lossless.** Pinned by the ignored test `the_whole_is_a_tree_fits_sixteen_bytes_once_five_levels_are_folded`.

- Byte 0 names the ancestor at level 5; the other bytes are one child index per level. FMA has 233 classes at level 5, so one byte is enough. At level 6 it has 639: five is the most one byte can fold.
- The folded levels are, for 79 % of all classes: Anatomical entity > Physical anatomical entity > Material anatomical entity > Anatomical structure > Postnatal anatomical structure. FMA describes only humans, so there is no nature, mammal or human level in it.
- Folding alone fits 99.2 % of the classes at level 5 and below. The rest is one subtree, "Segment of hollow tree organ" (vessel segments); its root gets a byte-0 entry of its own.
- The 675 classes above level 5 share one reserved byte-0 value and keep their plain path.
- Result: 104,721 classes, 104,721 different 16-byte rails, 235 of 255 byte-0 values used.
- The ten face parts shrink from 10–12 levels to 6–8 bytes. Upper and lower lip differ in the last byte only.
- Cost: across a fold, ancestry is no longer a byte prefix. It needs the byte-0 table (235 entries), also between the deep subtree and its parents.

**`part_of` rail: the depth fits, the data has gaps.** Measured in a scratch script, not pinned.

- 12 levels at most, fan-out up to 99 below the top.
- FMA has 3,473 wholes with no further whole above them, too many for one byte. The first level needs two bytes, which still fits (13 of 16).
- Only 38.5 % of the classes state their own `part_of`. Another 19.9 % could take it from an `is_a` ancestor; 41.6 % have none. The corners of the mouth and most facial muscles are in the last two groups.
- 7,044 classes have several parents. The script took the shortest way to a whole, then regional before constitutional, then the lowest FMAID. That rule is a placeholder.

## OPEN

- **No address is stored or minted.** Child order here is IRI order in release 5.1.0, so a new release moves bytes. A mint needs a frozen order, and the `part_of` rule needs a decision. The 16-level rail is an opt-in format, not ABI.
- **FMA's licence is not settled:** the file states none, OBO Foundry says CUSTOM, Bioregistry says CC-BY-4.0, and `.claude/specs/pr-d-1-fma-owl-hydrator.md` says Apache-2.0 without a source that confirms it. No extract is committed.
- `modules/fma/manifest.yaml` still has no entity types.
- From visible motion to the muscle that causes it is an inference the table does not make.
