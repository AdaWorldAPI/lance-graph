# dir-sim: the LAB gains mail-enabled team security groups (2026-12-18)

**Status:** POC, offline. It follows `2026-12-18-dir-sim-lab-jml-exchange`. The fixtures are
regenerated from powershell-rs (`scripts/lab_hydrate.py`, seed 1977): 25 OUs, 48 groups and
632 memberships. D-ENTRA-SYNC-HARVEST-0 / EXO-623. The LAB gates G0–G8 stay NOT RUN.

**Why:**
- Stalwart's dir-sim backend names an account's groups by address: the security groups
  whose SID it holds and that have a primary SMTP address.
- The LAB's security groups (AGDLP roles, resources, tiers) have no address, so every
  account's groups were empty.
- `SG_Team_<Dept>` (`team-<dept>@galaxy.test`) is a mail-enabled universal security group
  per department, holding its people directly.
- So its SID grants access, its address reaches the team, and Stalwart can name it.

**Tests (`tests/lab_hydration.rs`):** the JML simulations now carry the team.
- **Leaver plan:** 4 `RemoveGroupMember` (7 operations in all).
- **Conversion to shared:** 3 removals (6 operations).
- **Mover:** 3 removes and 3 adds (7 operations). The mover holds the new team's SID and not
  the old one's.
- All 11 LAB tests pass; clippy is clean.
