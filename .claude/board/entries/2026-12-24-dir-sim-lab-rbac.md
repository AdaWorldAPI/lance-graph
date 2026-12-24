# dir-sim: role-based access over the LAB, AGDLP through SID chains (2026-12-24)

**Status:** POC, offline. D-ENTRA-SYNC-HARVEST-0 / EXO-623. G0–G8 stay NOT RUN.

**What this adds.** `tests/lab_rbac.rs` (feature `rbac`) reads the LAB hydration export and
uses one version of OGAR's `GroupRolePolicy`.
- **Policy.** It grants roles to the Domain Local groups only, AGDLP's rule:
  - `DL_Res_<Resource>_RO` and `_RW` grant a reader and a writer role;
  - each `DL_T<N>_<resource>_Admin` grants its tier's admin role.
- **Other groups.** Every other security group (Global role groups, teams, service groups) is
  read as granting nothing, so a principal reaches a role only along the AGDLP SID chain.

**Tests (4):**
- **Department roles.** People hold exactly their department's resource roles; leads write
  where members read.
- **Tier admins.** Each tier's admin accounts hold exactly that tier's role, and no person
  holds an admin role.
- **Leavers.** They hold nothing.
- **Service accounts.** Each holds only its one service resource role.
- **Simulated mover.** `RoleImpact` shows the move from the Empire to the Republic:
  - it loses `fleet_ops_reader`;
  - it gains `senate_records_reader`, witnessed by the DL and the new Global group;
  - it keeps the shared `comms_relay_reader`.
- **Simulated leaver.** It loses every role it held.

**Negative controls**, run by hand:
- An admin role granted to a Global group fails 2 tests.
- Global groups left unread fail all 4.

clippy (`rbac`) is clean.
