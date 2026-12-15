# dir-sim projection: an OU with only native objects is `native` (2026-12-15)

**Status:** FIXED in `lance-graph-dir-sim`. Closes the first OPEN item of
[2026-12-14-from-graph-dn-is-not-sync](2026-12-14-from-graph-dn-is-not-sync.md).

`ad::project` gave every non-synthetic OU of a cloud projection the base origin `mirrored`, also
an OU that exists only because native placements (`GraphObservation::native`: a DN without
`onPremisesSyncEnabled` true) sit in or below it. Such an OU claimed a synchronized AD container
no synchronized object vouched for.

Now an OU is `Origin::Native` (`dirSimOrigin: native`) when every node at or below it is a
native placement; one synchronized, simulated or group node at or below it keeps it `mirrored`.
The synthetic container is unchanged.

Test: `ad_projection::an_ou_with_only_native_objects_is_native` fires on a native-only subtree
(`OU=Lab`, `OU=Team,OU=Lab`) and stays silent on an OU shared with a synchronized user
(`OU=Exchange`) and on its parent (`OU=Infrastructure`); it fails with the native-OU branch
removed.
