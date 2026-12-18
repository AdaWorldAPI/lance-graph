# dir-sim: a seeded tiered-IAM LAB hydrates the simulation as AD and as Graph (2026-12-17)

**Status:** POC, offline. The population is generated in powershell-rs
(`scripts/lab_hydrate.py`, seed 1977; powershell-rs owns the actuator) and read here from
copies in `crates/lance-graph-dir-sim/tests/fixtures/lab-hydration/`. It has 220 users,
41 groups, 24 OUs and 269 memberships. Names come from akabab/starwars-api (MIT).
D-ENTRA-SYNC-HARVEST-0 / EXO-623. The LAB gates G0–G8 stay NOT RUN.

The IAM model has four parts:
- Tiered administration: a separate admin account per tier, with no mailbox and no sync.
- AGDLP: accounts go in Global role groups, those go in Domain Local resource groups, and
  no account is in a DL directly.
- Leavers are disabled in `People/Leavers` and hold no group.
- Droids are service accounts.

The same population is exported twice: as an `ldifde -f` LDIF and as Graph v1.0 after an
Entra Connect sync. The sync scope is People, Groups/Roles and Groups/Distribution.

Added:
- `observe::ad_memberships(&[AdEntry]) -> AdMemberships`. It is the caller step `from_ad`
  leaves open: `member` DNs are resolved to the exported entries' `objectGUID`s, and the
  comparison is case-folded per RDN. A value that names no entry is reported as
  `(group, dn)` in `unresolved`, never dropped.
- `ad::project` now places a cloud group. Graph gives a group no on-premises DN, so a
  cloud projection with groups refused with `Unlocated`. Such a group is now shown under
  `SYNTHETIC_OU` as `Origin::Synthetic`, the rule cloud-only users already followed. The
  version stays unlocated, and an AD projection still refuses an unlocated node.

Tests (`tests/lab_hydration.rs`, 7):
- The AD export is observed whole.
- Access follows AGDLP and the tiers stay apart (through `security_identifiers` and
  `groups_transitive`).
- The projection round-trips the export (same OUs and the same `member` pairs after
  `to_ldif` and a parse).
- The synced scope mirrors the AD population: same `Dn128`, `sync_edges` for every synced
  user, and the same group closure restricted to synced groups.
- The cloud read projects with its groups marked synthetic. This fails on the previous
  `project`.
- A simulated leaver plans the leaver process: 2 `RemoveGroupMember`, `SetEnabled false`
  and `MoveObject`.
- An unresolved member is reported, not dropped.

Negative controls, run by hand: an unresolved `member` path, a leaver added to a group in
the LDIF, and a synced user without the sync flag in the Graph export each fail their
tests.

Suites: 316 tests (default) and 332 (`rbac`); clippy is clean.

OPEN:
- Spear `MailDirectory`/`iam` and Stalwart's `dirsim` backend do not read this population
  yet. Stalwart's backend is not reachable from its registry config.
- `rbac` `ViewActors` over the population needs a `GroupRolePolicy` for the DL groups.
