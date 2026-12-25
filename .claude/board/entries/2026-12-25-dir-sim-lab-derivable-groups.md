# dir-sim: which LAB groups follow from a property, and which must be stored (2026-12-25)

**Status:** TEST-PINNED, offline (`crates/lance-graph-dir-sim/tests/lab_derivable.rs`, 6 tests). D-ENTRA-SYNC-HARVEST-0 / EXO-623; applies D-VCOMP-1's full-or-empty check to the LAB hydration export. G0–G8 stay NOT RUN.

**The check.** A group's users are derivable from a property when every block of users sharing a value is wholly in or wholly out. Exceptions are, per block, the smaller of members and non-members; the law plus those rows rebuilds the group. A block of one person is a list, not a law, so it is refused. Groups are read through their nesting.

**Result: in the cloud, 27 of 48 groups are laws and 21 must be stored; in AD, 33 are laws.**

| groups | AD (parent OU) | cloud (`department` + enabled) |
|---|---|---|
| per department: `DG_All_*`, `GG_Role_*_Member`, `SG_Team_*` (21) | law, 0 exceptions | law, 0 exceptions |
| `DG_All_Staff`, the five `DL_Res_*_RO` (through nesting) | law | law: the departments that read the resource |
| tier admins, `GG_T*` and the `DL_T*_Admin` they nest into (6) | law (their OU) | stored: every member is an exception |
| leads, `GG_Svc_*`, `DL_Res_*_RW` (the other 15) | stored | stored |

- **`department` alone is wrong by the leavers:** the 16 JML leavers keep their department and are disabled, so each department group is wrong by that department's leavers. With `enabled` the law is exact again.
- **The OU is not available in the cloud here:** the bulkUpload plan sends no `onPremises*` attribute (D2). So the cloud law has to use `department` and `enabled`, which the plan does send.
- **Overfitting control:** office "derives" three lead groups with 0 exceptions, one person per office; the one-person rule refuses it.
- **Only the exception is information:** one manual member or one missing member is one exception and leaves the law unchanged.

**Falsifiers.** Three deliberate breaks, each red: one-person rule dropped, nesting not followed, `enabled` ignored in the cloud key.

**Not shown.** That Entra's property-based membership rules express these laws; group sync is outside Arm A (D2: users only). Several interacting exceptions are not tested.
