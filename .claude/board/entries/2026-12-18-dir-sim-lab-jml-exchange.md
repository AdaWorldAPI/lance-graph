# dir-sim: the LAB receives mail, and joiner/mover/leaver is simulated (2026-12-18)

**Status:** POC, offline. It follows `2026-12-17-dir-sim-lab-hydration`. The fixtures are
regenerated from powershell-rs (`scripts/lab_hydrate.py`, seed 1977) and include
`jml.json`. D-ENTRA-SYNC-HARVEST-0 / EXO-623. The LAB gates G0–G8 stay NOT RUN.

**Finding: the merged LAB could not receive mail.** Its export carried no Exchange
recipient attributes, and a schema-v7 AD record read that way is "not mail-enabled"
(OGAR `exchange`). So the first wiring of Spear's `MailDirectory` would have delivered to
nobody.

The generator now writes:
- **Remote user mailboxes**, as `Enable-RemoteMailbox` does (type 1). Routing is
  `{alias}@galaxylab.mail.onmicrosoft.com`. With the first stand-in domain, validation
  failed with `RoutingMismatch` for every user. That only surfaced when a plan was
  promoted; `the_observed_lab_validates` now checks it directly.
- **Universal mail lists** that hold mailbox users directly.
- **JML events:**
  - joiners;
  - movers;
  - leavers whose groups are backed up to `info` and stripped, who are disabled and moved,
    and whose mailbox is then either converted to a shared mailbox (type 97, hidden from
    the address lists, Full Access for a lead) or removed (type 8).

Tests in `tests/lab_hydration.rs` (11 now):
- `the_observed_lab_validates`
- `a_converted_leaver_is_a_disabled_shared_mailbox_holding_nothing`
- `a_simulated_conversion_to_shared_plans_set_type`: `RemoteMailbox SetType(Shared)`, and
  the mailbox still receives.
- `a_simulated_mover_plans_the_move`: 2 removes, 2 adds, the move, and the access follows.
- The leaver test now also plans `RemoteMailbox Disable`, with 3 group removals.

Spear (`tests/mail_lab.rs`, 4 tests) delivers over the same LDIF through
`MailDirectory`:
- Every person receives at its primary and routing address, one copy for both.
- Admin and service accounts are `NotARecipient`.
- A shared leaver still receives; a removed leaver's address is `Unknown`.
- `DG_All_*` reach exactly their department, `DG_All_Staff` reaches every person once, and
  security groups are no lists.

Suites: 320 tests (default) and 336 (`rbac`); clippy is clean.

OPEN:
- dir-sim does not model `msExchHideFromAddressLists`, the `info` backup or mailbox
  permissions. Delivery does not depend on them.
- Stalwart's `dirsim` backend and Spear `iam` over the LAB are not done.
