# Built: facial parts bound to FMA classes; the whole of FMA fits a 16-byte `is_a` rail once five levels are folded

**Date:** 2026-12-22 · **Status:** TEST-PINNED (`crates/lance-graph-ontology/src/fma_face.rs`, `src/fma_relations.rs`, `src/hydrators/fma.rs`, `tests/fma_face_binding.rs`); depth MEASURED on `fma.owl` 5.1.0 · **Coordination:** EXO-631 · **Used by:** the motion-vector probe in PR #2457.

## What exists

- **`FACE_PARTS`:** 16 entries for ten visible parts (both lips and the chin have a right side, a left side and the midline), each with its FMAID, its MediaPipe landmarks and the bones it rides on (skull, mandible or both).
- **`MUSCLES`:** nine muscles, each right and left (18 entries), with bony origin and insertion as FMAIDs of the same side, and the bound part whose points show the muscle.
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
- `is_a` is a tree (one parent per class). `part_of` is not: 7,044 of 40,283 classes have more than one parent, counting regional and constitutional together (split below).
- The bound parts sit at 10 to 12 `is_a` levels: too deep for six, fine for sixteen.
- The image side fits the same address: a 1280×720 frame is 160×90 cells of 8 px, inside one 256×256 `Morton8x8` tile. A 3840×2160 frame needs 16 px cells.

## The two HHTL16 rails, tried on all of FMA

**`is_a` rail: works, lossless.** Pinned by the ignored test `the_whole_is_a_tree_fits_sixteen_bytes_once_five_levels_are_folded`.

- Byte 0 names the ancestor at level 5; the other bytes are one child index per level. FMA has 233 classes at level 5, so one byte is enough. At level 6 it has 639: five is the most one byte can fold.
- The folded levels are, for 79 % of all classes: Anatomical entity > Physical anatomical entity > Material anatomical entity > Anatomical structure > Postnatal anatomical structure. FMA describes only humans, so there is no nature, mammal or human level in it.
- Folding alone fits 99.2 % of the classes at level 5 and below. The rest is one subtree, "Segment of hollow tree organ" (vessel segments); its root gets a byte-0 entry of its own.
- The 675 classes above level 5 share one reserved byte-0 value and keep their plain path.
- Result: 104,721 classes, 104,721 different 16-byte rails, 235 of 255 byte-0 values used.
- The face parts, sides included, shrink from 10–12 levels to 6–8 bytes. Upper and lower lip differ in the last byte only.
- Cost: across a fold, ancestry is no longer a byte prefix. It needs the byte-0 table (235 entries), also between the deep subtree and its parents.

**`part_of` rail: superseded by the split below.** An earlier version of this entry measured one mixed rail (regional and constitutional together), counted 7,044 classes with several parents, and suggested filling gaps from an `is_a` ancestor. About half of them (at least 3,430) have one parent per relation and only looked double because two kinds of belonging shared one axis. And the gaps in the face have no ancestor to fill them from.

## Belonging: one home per axis, groups as many-to-many nodes

`src/fma_relations.rs`, pinned on the full file by `belonging_is_one_home_per_axis_and_groups_are_membership_nodes`. Same rule as `probe_multi_group_membership`: an object has one home, membership is a relation of its own, a group is an object.

| axis | FMA relation | classes with a home | further targets, kept as nodes | tops | longest rail |
|---|---|---|---|---|---|
| Region (body part) | `regional_part_of` | 24,852 | 2,817 | 3,598 | 12 bytes |
| Constitution (tissue in its whole) | `constitutional_part_of` | 19,455 | 2,063 | 4,414 | 11 |
| Branch (artery, nerve) | `branch_of` | 6,689 | 348 | 413 | 11 |
| Tributary (vein into vein) | `tributary_of` | 1,064 | 74 | 42 | 11 |

- **Groups:** 4,542 `member_of` nodes for 3,290 members in 912 groups; 891 members are in more than one group. With the further targets that is 9,844 nodes, held as three lanes (member, group, via).
- **Nothing is lost or invented:** on every axis, homes plus nodes equal the stated relations. Three statements are skipped (target is the class itself or not a declared class).
- **Each axis fits HHTL16:** two bytes name the top, then one child index per level.
- **Home rule:** the most specific stated target, then the lowest class position. The rule only decides what is the address; the other target stays as a node.
- **Groups close the gap in the face.** Left mentalis states no home, but is in four groups, and "Musculature of face" has a home: the face. FMA states most of these groups on the left and right muscle, so `MUSCLES` binds those: all 18 are in at least two groups. On the unsided classes, four of the nine muscles had none.
- **No inheritance from `is_a`.** Before the muscles were bound per side, nine bound parts and muscles had no home; none of them has an `is_a` ancestor that states one. An empty home stays empty.

## OPEN

- **No address is stored or minted.** Child order here is IRI order in release 5.1.0, so a new release moves bytes. A mint needs a frozen order. The 16-level rail is an opt-in format, not ABI.
- **FMA's licence is not settled:** the file states none, OBO Foundry says CUSTOM, Bioregistry says CC-BY-4.0, and `.claude/specs/pr-d-1-fma-owl-hydrator.md` says Apache-2.0 without a source that confirms it. No extract is committed.
- 56,170 classes state no home and no group. The corners of the mouth are among them.
- **A side is an address, not yet a measurement.** The vectors show one-sided lip motion only weakly and one-sided chin motion hardly at all (PR #2457, part D). `side_of` for the lower lip is this table's own link: FMA states no home for its two sides.
- Which part shows a muscle (`Muscle::moves`) is a reading, not a source. FMA places the modiolus in the cheek; the table uses the corner of the mouth beside it.
- Supply, attachment and joint relations (`nerve_supply_of`, `attaches_to`, `articulates_with`) are many-to-many too and are not read yet.
- `modules/fma/manifest.yaml` still has no entity types.
- From visible motion to the muscle that causes it is an inference the table does not make.
