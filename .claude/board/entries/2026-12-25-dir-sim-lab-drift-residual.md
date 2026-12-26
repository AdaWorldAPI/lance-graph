# dir-sim: the LAB's drift residual, cloud rebuilt from AD against the Graph export (2026-12-25)

**Status:** TEST-PINNED, offline (`crates/lance-graph-dir-sim/tests/lab_drift.rs`, 4 tests). D-ENTRA-SYNC-HARVEST-0 / EXO-623; applies D-CAUSE-0 §7 ("keep what the causes fail to predict") to the LAB. This is the offline shape of G6 (drift); G0–G8 stay NOT RUN.

**The setup.**
- **Causes:** the AD export.
- **Rule:**
  - a sync scope, given as OUs;
  - an attribute mapping, with the rule's constants (`companyName`, `userType`);
  - direct memberships, restricted to synchronized objects.
- **Correspondence:**
  - a user by `onPremisesImmutableId` (its objectGUID);
  - a group by domain and `onPremisesSamAccountName`;
  - never by UPN or display name. A cloud object without an anchor is reported as unanchored, never matched.
- **Observation:** the Graph export, which models an Entra Connect sync.

**Residual = observation − rebuild,** as rows: an object missing, unexpected or unanchored; a property that differs; a membership missing or unexpected.

**Result.**
- **Under the scope `manifest.json` states, the residual is exactly three rows.** The three `GG_Svc_*` groups are in `OU=Roles,OU=Groups`, which the statement puts in scope, and the export does not hold them. The generator keeps them out by name (`synced=False`), and the manifest does not say so. This is a real gap between the stated scope and the export, in powershell-rs.
- **With that exception the residual is zero:** 201 users and 29 groups, every property and every direct membership predicted. Storing the cloud adds nothing the causes do not give.
- **Each planted drift is one row of its kind:**
  - a department edited in the cloud;
  - a property set only in the cloud;
  - a member removed;
  - a member added;
  - a user missing;
  - an unanchored user whose UPN is a LAB user's, which is not matched by that UPN.
- **The residual is order-free and reverts:** reversing every list changes nothing, and undoing a drift empties it.

**Falsifiers.** Four breaks, each red: memberships not compared, `accountEnabled` from the wrong bit, cloud-only properties ignored, unanchored users dropped. The cloud-only break stayed green until the `jobTitle` case was added.

**Not shown.** A residual says the causes are incomplete, not which one is missing. Drift that the rule itself produces (a wrong mapping) cannot be told from drift in the cloud without an intervention. The Arm A form (cloud-provisioned users with no `onPremises*` attributes, D2) is not compared here; this export models Connect sync.
