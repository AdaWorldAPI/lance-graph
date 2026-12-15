# observe::from_graph: a DN is location evidence, not proof of synchronization (2026-12-14)

**Status:** FIXED in `lance-graph-dir-sim`, tests below. Found by the D-ENTRA-SYNC-HARVEST-0 census (EXO-623; request EXO-625).

`from_graph` treated any user that carries `onPremisesDistinguishedName` as **synchronized** and
mirrored it into the on-premises OU path. Graph also returns that attribute on users that are
not synchronized:

- `onPremisesSyncEnabled` false: sync has ended and the account kept its on-premises attributes;
- `onPremisesSyncEnabled` null: never synchronized, for example a cloud-only user whose
  on-premises attributes were set through Graph (Microsoft Learn "Clear on-premises attributes",
  MicrosoftDocs/entra-docs@d5fd453).

Such users were reported exactly like synchronized ones, and an AD projection labelled them
`dirSimOrigin: mirrored`.

Now only `onPremisesSyncEnabled == true` mirrors (null is unknown, never true):

- a non-synchronized user with a DN is still placed at that DN's OU path (the location is real
  evidence) and is listed in the new `GraphObservation::native` (sorted);
- `ad::Source::Cloud` carries `native`, and the projection marks those users with the new
  `ad::Origin::Native` (`dirSimOrigin: native`);
- `SyntheticClash` and `UnplacedMirror` apply to native placements too: a native DN that cannot
  be encoded is refused, never demoted to the synthetic container.

Fixtures that meant synchronized users now say `"onPremisesSyncEnabled":true`.

Same PR, operator ruling: the crate's `[patch."https://github.com/AdaWorldAPI/OGAR"]` onto the
`../../../OGAR` sibling checkout is removed. OGAR resolves from its git URL (`main`) as one source,
the pattern lance-graph-ogar already uses; the build no longer depends on a sibling directory
named `OGAR` (a lowercase `ogar` clone failed it). A pre-merge OGAR change is tested with a local
`--config 'patch."<url>".<crate>.path=…'` override. `dir-sim-lance` and `dir-rmap-probe` keep their
own sibling patches; CI's OGAR checkout is now unused by the `identity` job.

Tests:
- `graph_observe::a_native_dn_without_the_sync_flag_is_placed_but_not_mirrored`: fires on a
  false-flag and a null-flag user, stays silent on the synchronized user and on the DN-less
  cloud user; all three DN users share the OU path;
- `graph_observe::an_unencoded_native_dn_is_refused_not_made_synthetic`;
- `ad_projection::a_native_dn_without_sync_is_projected_native_not_mirrored`: `native` beside a
  `mirrored` neighbour.

OPEN:
- an OU entry created only by native users is still projected with the cloud base origin
  (`mirrored`); only user entries carry `native`;
- report-rs places null-flag users under "Cloud Only" and false-flag users under
  "Sync beendet" and does not read `GraphObservation::native` yet (EXO-626).
