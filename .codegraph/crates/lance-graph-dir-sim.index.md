# lance-graph-dir-sim

crate: lance-graph-dir-sim
path: crates/lance-graph-dir-sim
workspace: excluded
digest: 6a98e87e0f65d891
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph dev — crates/lance-graph-dir-sim/Cargo.toml:64 CONFIRMED
- dep lance-graph-contract dev — crates/lance-graph-dir-sim/Cargo.toml:67 CONFIRMED
- dep lance-graph-contract normal optional — crates/lance-graph-dir-sim/Cargo.toml:41 CONFIRMED
- dep lance-graph-dt64 dev — crates/lance-graph-dir-sim/Cargo.toml:66 CONFIRMED
- dep lance-graph-dt64 normal optional — crates/lance-graph-dir-sim/Cargo.toml:44 CONFIRMED
- dep lance-graph-mask-risc normal — crates/lance-graph-dir-sim/Cargo.toml:34 CONFIRMED
- dep lance-graph-planner normal optional — crates/lance-graph-dir-sim/Cargo.toml:54 CONFIRMED
- dep lance-graph-quack normal — crates/lance-graph-dir-sim/Cargo.toml:33 CONFIRMED
- dep lance-graph-thought-git normal optional — crates/lance-graph-dir-sim/Cargo.toml:53 CONFIRMED
- dep lance dev — crates/lance-graph-dir-sim/Cargo.toml:65 CONFIRMED
- dep ogar-ad normal — crates/lance-graph-dir-sim/Cargo.toml:37 CONFIRMED
- dep ogar-az normal — crates/lance-graph-dir-sim/Cargo.toml:38 CONFIRMED
- dep ogar-dir-core normal — crates/lance-graph-dir-sim/Cargo.toml:35 CONFIRMED
- dep ogar-dir-sim normal — crates/lance-graph-dir-sim/Cargo.toml:36 CONFIRMED
- dep ogar-rbac normal optional — crates/lance-graph-dir-sim/Cargo.toml:48 CONFIRMED
- dep tempfile dev — crates/lance-graph-dir-sim/Cargo.toml:62 CONFIRMED
- dep tokio dev — crates/lance-graph-dir-sim/Cargo.toml:61 CONFIRMED
- dep unicase normal — crates/lance-graph-dir-sim/Cargo.toml:58 CONFIRMED
- dep unicode-normalization normal — crates/lance-graph-dir-sim/Cargo.toml:56 CONFIRMED

## Depended on by


## Public items

- struct GroupRoles [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:40 CONFIRMED
- fn GroupRoles::new [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:47 CONFIRMED
- fn GroupRoles::read [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:53 CONFIRMED
- fn GroupRoles::from_policy [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:64 CONFIRMED
- fn GroupRoles::of [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:72 CONFIRMED
- enum RoleEvidence [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:79 CONFIRMED
- fn RoleEvidence::is_held [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:108 CONFIRMED
- fn GroupRoles::role_evidence [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:125 CONFIRMED
- struct RoleImpact [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:165 CONFIRMED
- fn RoleImpact::between [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:176 CONFIRMED
- fn RoleImpact::is_lost [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:193 CONFIRMED
- fn RoleImpact::is_gained [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:199 CONFIRMED
- struct ViewActors [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:206 CONFIRMED
- fn ViewActors::for_principal [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:220 CONFIRMED
- fn ViewActors::subject [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:251 CONFIRMED
- fn ViewActors::principal [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:257 CONFIRMED
- fn ViewActors::roles [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:263 CONFIRMED
- fn ViewActors::unread_groups [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:271 CONFIRMED
- enum Origin [pub] — crates/lance-graph-dir-sim/src/ad.rs:44 CONFIRMED
- fn Origin::as_str [pub] — crates/lance-graph-dir-sim/src/ad.rs:58 CONFIRMED
- enum Source [pub] — crates/lance-graph-dir-sim/src/ad.rs:70 CONFIRMED
- enum Value [pub] — crates/lance-graph-dir-sim/src/ad.rs:83 CONFIRMED
- struct Entry [pub] — crates/lance-graph-dir-sim/src/ad.rs:92 CONFIRMED
- fn Entry::text [pub] — crates/lance-graph-dir-sim/src/ad.rs:105 CONFIRMED
- enum ProjectError [pub] — crates/lance-graph-dir-sim/src/ad.rs:119 CONFIRMED
- const ATTRIBUTES [pub] — crates/lance-graph-dir-sim/src/ad.rs:137 CONFIRMED
- struct Projection [pub] — crates/lance-graph-dir-sim/src/ad.rs:153 CONFIRMED
- fn escape_rdn_value [pub] — crates/lance-graph-dir-sim/src/ad.rs:165 CONFIRMED
- fn ou_names [pub] — crates/lance-graph-dir-sim/src/ad.rs:205 CONFIRMED
- fn project [pub] — crates/lance-graph-dir-sim/src/ad.rs:214 CONFIRMED
- fn to_ldif [pub] — crates/lance-graph-dir-sim/src/ad.rs:473 CONFIRMED
- fn base64 [pub] — crates/lance-graph-dir-sim/src/ad.rs:527 CONFIRMED
- struct UserBinder [pub] — crates/lance-graph-dir-sim/src/bind.rs:34 CONFIRMED
- fn UserBinder<'a>::new [pub] — crates/lance-graph-dir-sim/src/bind.rs:43 CONFIRMED
- fn UserBinder<'a>::issued [pub] — crates/lance-graph-dir-sim/src/bind.rs:53 CONFIRMED
- enum WhereEqError [pub] — crates/lance-graph-dir-sim/src/bind.rs:90 CONFIRMED
- fn where_eq [pub] — crates/lance-graph-dir-sim/src/bind.rs:105 CONFIRMED
- struct CloudMailboxes [pub] — crates/lance-graph-dir-sim/src/cloud.rs:52 CONFIRMED
- enum MailboxGuid [pub] — crates/lance-graph-dir-sim/src/cloud.rs:61 CONFIRMED
- fn MailboxGuid::migratable [pub] — crates/lance-graph-dir-sim/src/cloud.rs:90 CONFIRMED
- fn CloudMailboxes::from_fold [pub] — crates/lance-graph-dir-sim/src/cloud.rs:98 CONFIRMED
- fn CloudMailboxes::with_exchange_guids [pub] — crates/lance-graph-dir-sim/src/cloud.rs:125 CONFIRMED
- fn CloudMailboxes::contains [pub] — crates/lance-graph-dir-sim/src/cloud.rs:141 CONFIRMED
- fn CloudMailboxes::owners [pub] — crates/lance-graph-dir-sim/src/cloud.rs:146 CONFIRMED
- fn CloudMailboxes::mailbox_guid [pub] — crates/lance-graph-dir-sim/src/cloud.rs:152 CONFIRMED
- fn CloudMailboxes::delivers_to [pub] — crates/lance-graph-dir-sim/src/cloud.rs:182 CONFIRMED
- fn receives_mail [pub] — crates/lance-graph-dir-sim/src/cloud.rs:200 CONFIRMED
- const F_UPN [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:60 CONFIRMED
- const F_SMTP [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:62 CONFIRMED
- const UPN_IRI [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:66 CONFIRMED
- const SMTP_IRI [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:68 CONFIRMED
- const F_PATH1 [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:72 CONFIRMED
- const PATH_IRI_PREFIX [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:76 CONFIRMED
- const LANE_REV [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:80 CONFIRMED
- fn path_level [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:89 CONFIRMED
- struct UserLane [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:114 CONFIRMED
- fn UserLane<'_,'_>::get [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:122 CONFIRMED
- enum SelectRefusal [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:136 CONFIRMED
- struct Selected [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:172 CONFIRMED
- struct DirLanes [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:180 CONFIRMED
- fn DirLanes<'a,'s>::new [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:192 CONFIRMED
- fn DirLanes<'a,'s>::space [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:209 CONFIRMED
- fn DirLanes<'a,'s>::identity_axis [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:217 CONFIRMED
- fn DirLanes<'a,'s>::select [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:227 CONFIRMED
- fn DirLanes<'a,'s>::version [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:232 CONFIRMED
- fn DirLanes<'a,'s>::users_len [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:237 CONFIRMED
- struct UserBasis [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:324 CONFIRMED
- fn UserBasis::new [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:332 CONFIRMED
- fn UserBasis::len [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:348 CONFIRMED
- fn UserBasis::is_empty [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:353 CONFIRMED
- const LICENSE_REV [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:377 CONFIRMED
- struct LicenseBasis [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:385 CONFIRMED
- fn LicenseBasis::of [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:393 CONFIRMED
- fn LicenseBasis::len [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:405 CONFIRMED
- fn LicenseBasis::is_empty [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:410 CONFIRMED
- struct StatePlane [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:435 CONFIRMED
- fn StatePlane<'a>::contains [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:443 CONFIRMED
- fn StatePlane<'a>::words [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:449 CONFIRMED
- fn StatePlane<'a>::n_rows [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:454 CONFIRMED
- enum LicenseSourceRefusal [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:461 CONFIRMED
- struct LicenseLanes [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:483 CONFIRMED
- fn LicenseLanes<'p>::over [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:500 CONFIRMED
- fn LicenseLanes<'p>::space [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:538 CONFIRMED
- fn LicenseLanes<'p>::select_state [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:547 CONFIRMED
- fn LicenseLanes<'p>::select [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:560 CONFIRMED
- fn program [pub(crate)] — crates/lance-graph-dir-sim/src/exec.rs:18 CONFIRMED
- struct Kept [pub] — crates/lance-graph-dir-sim/src/exec.rs:50 CONFIRMED
- fn Kept::rows [pub] — crates/lance-graph-dir-sim/src/exec.rs:57 CONFIRMED
- fn Kept::len [pub] — crates/lance-graph-dir-sim/src/exec.rs:62 CONFIRMED
- fn Kept::is_empty [pub] — crates/lance-graph-dir-sim/src/exec.rs:67 CONFIRMED
- fn Kept::universe [pub] — crates/lance-graph-dir-sim/src/exec.rs:72 CONFIRMED
- fn Kept::and [pub] — crates/lance-graph-dir-sim/src/exec.rs:83 CONFIRMED
- fn Kept::set [pub(crate)] — crates/lance-graph-dir-sim/src/exec.rs:99 CONFIRMED
- fn Kept::concat [pub(crate)] — crates/lance-graph-dir-sim/src/exec.rs:106 CONFIRMED
- fn count [pub(crate)] — crates/lance-graph-dir-sim/src/exec.rs:118 CONFIRMED
- fn keep [pub(crate)] — crates/lance-graph-dir-sim/src/exec.rs:129 CONFIRMED
- fn group_count_into [pub(crate)] — crates/lance-graph-dir-sim/src/exec.rs:143 CONFIRMED
- enum GroupProperty [pub] — crates/lance-graph-dir-sim/src/groups.rs:45 CONFIRMED
- enum GroupWhere [pub] — crates/lance-graph-dir-sim/src/groups.rs:58 CONFIRMED
- fn GroupWhere::both [pub] — crates/lance-graph-dir-sim/src/groups.rs:78 CONFIRMED
- fn groups_where [pub] — crates/lance-graph-dir-sim/src/groups.rs:116 CONFIRMED
- struct StoreImage [pub] — crates/lance-graph-dir-sim/src/image.rs:33 CONFIRMED
- enum RestoreError [pub] — crates/lance-graph-dir-sim/src/image.rs:49 CONFIRMED
- struct StoredRule [pub] — crates/lance-graph-dir-sim/src/image.rs:81 CONFIRMED
- enum StoredOrigin [pub] — crates/lance-graph-dir-sim/src/image.rs:99 CONFIRMED
- struct StoredVersion [pub] — crates/lance-graph-dir-sim/src/image.rs:118 CONFIRMED
- struct StoredImage [pub] — crates/lance-graph-dir-sim/src/image.rs:155 CONFIRMED
- struct RuleRegistry [pub] — crates/lance-graph-dir-sim/src/image.rs:188 CONFIRMED
- fn RuleRegistry::new [pub] — crates/lance-graph-dir-sim/src/image.rs:200 CONFIRMED
- fn RuleRegistry::with [pub] — crates/lance-graph-dir-sim/src/image.rs:208 CONFIRMED
- fn RuleRegistry::resolve [pub] — crates/lance-graph-dir-sim/src/image.rs:214 CONFIRMED
- struct UnknownRule [pub] — crates/lance-graph-dir-sim/src/image.rs:224 CONFIRMED
- fn StoredImage::resolve [pub] — crates/lance-graph-dir-sim/src/image.rs:238 CONFIRMED
- struct History [pub] — crates/lance-graph-dir-sim/src/image.rs:314 CONFIRMED
- fn History::restore [pub] — crates/lance-graph-dir-sim/src/image.rs:326 CONFIRMED
- fn History::unresolved [pub] — crates/lance-graph-dir-sim/src/image.rs:344 CONFIRMED
- fn History::rule [pub] — crates/lance-graph-dir-sim/src/image.rs:350 CONFIRMED
- fn History::version [pub] — crates/lance-graph-dir-sim/src/image.rs:356 CONFIRMED
- fn History::view [pub] — crates/lance-graph-dir-sim/src/image.rs:365 CONFIRMED
- fn History::diff [pub] — crates/lance-graph-dir-sim/src/image.rs:374 CONFIRMED
- fn History::tag [pub] — crates/lance-graph-dir-sim/src/image.rs:379 CONFIRMED
- fn History::verdict [pub] — crates/lance-graph-dir-sim/src/image.rs:384 CONFIRMED
- fn History::value [pub] — crates/lance-graph-dir-sim/src/image.rs:389 CONFIRMED
- fn History::lookup [pub] — crates/lance-graph-dir-sim/src/image.rs:394 CONFIRMED
- mod off [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:54 CONFIRMED
- const KIND [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:56 CONFIRMED
- const ACTIVE [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:57 CONFIRMED
- const PRESENT [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:58 CONFIRMED
- const UPN [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:59 CONFIRMED
- const SMTP [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:60 CONFIRMED
- const DN_DEPTH [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:61 CONFIRMED
- const DN [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:62 CONFIRMED
- const PRESENT_UPN [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:66 CONFIRMED
- const PRESENT_SMTP [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:68 CONFIRMED
- const PRESENT_DN [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:70 CONFIRMED
- enum LandRefusal [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:80 CONFIRMED
- fn key_of [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:123 CONFIRMED
- fn value_of [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:137 CONFIRMED
- struct ObservedRows [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:201 CONFIRMED
- fn ObservedRows::of [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:211 CONFIRMED
- fn ObservedRows::rows [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:234 CONFIRMED
- fn land_version [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:280 CONFIRMED
- enum LdapError [pub] — crates/lance-graph-dir-sim/src/ldap.rs:36 CONFIRMED
- const MAX_PDU [pub] — crates/lance-graph-dir-sim/src/ldap.rs:44 CONFIRMED
- fn frame [pub] — crates/lance-graph-dir-sim/src/ldap.rs:152 CONFIRMED
- enum ResultCode [pub] — crates/lance-graph-dir-sim/src/ldap.rs:221 CONFIRMED
- trait Authority [pub] — crates/lance-graph-dir-sim/src/ldap.rs:248 CONFIRMED
- struct Session [pub] — crates/lance-graph-dir-sim/src/ldap.rs:263 CONFIRMED
- fn Session<A>::actor [pub] — crates/lance-graph-dir-sim/src/ldap.rs:279 CONFIRMED
- fn Session<A>::closed [pub] — crates/lance-graph-dir-sim/src/ldap.rs:283 CONFIRMED
- struct Directory [pub] — crates/lance-graph-dir-sim/src/ldap.rs:307 CONFIRMED
- fn Directory::new [pub] — crates/lance-graph-dir-sim/src/ldap.rs:319 CONFIRMED
- struct Server [pub] — crates/lance-graph-dir-sim/src/ldap.rs:601 CONFIRMED
- const MAX_ATTRIBUTE_SELECTORS [pub] — crates/lance-graph-dir-sim/src/ldap.rs:609 CONFIRMED
- const DEFAULT_MAX_ENTRIES [pub] — crates/lance-graph-dir-sim/src/ldap.rs:613 CONFIRMED
- const DEFAULT_MAX_BYTES [pub] — crates/lance-graph-dir-sim/src/ldap.rs:615 CONFIRMED
- const MAX_FILTER_DEPTH [pub] — crates/lance-graph-dir-sim/src/ldap.rs:682 CONFIRMED
- const MAX_FILTER_NODES [pub] — crates/lance-graph-dir-sim/src/ldap.rs:687 CONFIRMED
- fn Server<'a,P>::new [pub] — crates/lance-graph-dir-sim/src/ldap.rs:1141 CONFIRMED
- fn Server<'a,P>::with_limits [pub] — crates/lance-graph-dir-sim/src/ldap.rs:1153 CONFIRMED
- fn Server<'a,P>::handle [pub] — crates/lance-graph-dir-sim/src/ldap.rs:1162 CONFIRMED
- mod actors [pub] cfg=feature="rbac" — crates/lance-graph-dir-sim/src/lib.rs:38 CONFIRMED
- mod ad [pub] — crates/lance-graph-dir-sim/src/lib.rs:39 CONFIRMED
- mod bind [pub] — crates/lance-graph-dir-sim/src/lib.rs:40 CONFIRMED
- mod cloud [pub] — crates/lance-graph-dir-sim/src/lib.rs:41 CONFIRMED
- mod dt64 [pub] cfg=feature="dt64" — crates/lance-graph-dir-sim/src/lib.rs:43 CONFIRMED
- mod groups [pub] — crates/lance-graph-dir-sim/src/lib.rs:45 CONFIRMED
- mod image [pub] — crates/lance-graph-dir-sim/src/lib.rs:46 CONFIRMED
- mod land [pub] cfg=feature="land" — crates/lance-graph-dir-sim/src/lib.rs:48 CONFIRMED
- mod ldap [pub] — crates/lance-graph-dir-sim/src/lib.rs:49 CONFIRMED
- mod license [pub] — crates/lance-graph-dir-sim/src/lib.rs:50 CONFIRMED
- mod log [pub] — crates/lance-graph-dir-sim/src/lib.rs:51 CONFIRMED
- mod observe [pub] — crates/lance-graph-dir-sim/src/lib.rs:52 CONFIRMED
- mod proxy [pub] — crates/lance-graph-dir-sim/src/lib.rs:53 CONFIRMED
- mod rule [pub] — crates/lance-graph-dir-sim/src/lib.rs:54 CONFIRMED
- mod snapshot [pub] — crates/lance-graph-dir-sim/src/lib.rs:55 CONFIRMED
- mod store [pub] — crates/lance-graph-dir-sim/src/lib.rs:56 CONFIRMED
- mod validate [pub] — crates/lance-graph-dir-sim/src/lib.rs:57 CONFIRMED
- mod view [pub] — crates/lance-graph-dir-sim/src/lib.rs:58 CONFIRMED
- fn effectively_active [pub] — crates/lance-graph-dir-sim/src/lib.rs:91 CONFIRMED
- fn effectively_inactive [pub] — crates/lance-graph-dir-sim/src/lib.rs:107 CONFIRMED
- fn key_eq_program [pub] — crates/lance-graph-dir-sim/src/lib.rs:123 CONFIRMED
- fn users_with_key [pub] — crates/lance-graph-dir-sim/src/lib.rs:142 CONFIRMED
- fn users_matching [pub(crate)] — crates/lance-graph-dir-sim/src/lib.rs:149 CONFIRMED
- struct ScopeMismatch [pub] — crates/lance-graph-dir-sim/src/lib.rs:187 CONFIRMED
- fn subtree [pub] — crates/lance-graph-dir-sim/src/lib.rs:204 CONFIRMED
- const MAX_LICENSE_STATES [pub] — crates/lance-graph-dir-sim/src/license.rs:56 CONFIRMED
- enum Via [pub] — crates/lance-graph-dir-sim/src/license.rs:60 CONFIRMED
- fn Via::of [pub] — crates/lance-graph-dir-sim/src/license.rs:72 CONFIRMED
- struct LicenseState [pub] — crates/lance-graph-dir-sim/src/license.rs:86 CONFIRMED
- enum Coverage [pub] — crates/lance-graph-dir-sim/src/license.rs:140 CONFIRMED
- enum Evidence [pub] — crates/lance-graph-dir-sim/src/license.rs:222 CONFIRMED
- enum ExplainRefusal [pub] — crates/lance-graph-dir-sim/src/license.rs:233 CONFIRMED
- enum LicenseError [pub] — crates/lance-graph-dir-sim/src/license.rs:244 CONFIRMED
- struct LicensePlanes [pub] — crates/lance-graph-dir-sim/src/license.rs:262 CONFIRMED
- fn LicensePlanes::build [pub] — crates/lance-graph-dir-sim/src/license.rs:292 CONFIRMED
- fn LicensePlanes::states [pub] — crates/lance-graph-dir-sim/src/license.rs:393 CONFIRMED
- fn LicensePlanes::version [pub] — crates/lance-graph-dir-sim/src/license.rs:398 CONFIRMED
- fn LicensePlanes::users_len [pub] — crates/lance-graph-dir-sim/src/license.rs:403 CONFIRMED
- fn LicensePlanes::predicate_iri [pub] — crates/lance-graph-dir-sim/src/license.rs:408 CONFIRMED
- truncated (422 total), see symbols.tsv

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::rbac::ActorId cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:29 CONFIRMED
- use lance_graph_contract::rbac::RoleId cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:29 CONFIRMED
- use lance_graph_contract::rbac_plug::ActorSource cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:30 CONFIRMED
- use lance_graph_contract::rbac_plug::RbacBinding cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:30 CONFIRMED
- use lance_graph_contract::rbac_plug::SubjectRoles cfg=feature="rbac" — crates/lance-graph-dir-sim/src/actors.rs:30 CONFIRMED
- use lance_graph_contract::ontology::FieldRef cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:47 CONFIRMED
- use lance_graph_contract::class_view::ClassId cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:53 CONFIRMED
- use lance_graph_contract::class_view::ClassView cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:53 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:54 CONFIRMED
- use lance_graph_contract::alpha::AlphaAllocation cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:41 CONFIRMED
- use lance_graph_contract::canonical_node::EdgeBlock cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:42 CONFIRMED
- use lance_graph_contract::canonical_node::NodeGuid cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:42 CONFIRMED
- use lance_graph_contract::canonical_node::NodeRow cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:42 CONFIRMED
- use lance_graph_contract::canonical_node::TailVariant cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:42 CONFIRMED
- use lance_graph_contract::collapse_gate::MailboxId cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:43 CONFIRMED
- use lance_graph_contract::ogar_codebook::canonical_concept_id cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:44 CONFIRMED
- use lance_graph_contract::ogar_codebook::compose_classid cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:44 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::Axis cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:48 CONFIRMED
- use lance_graph_dt64::dr::Frame cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:48 CONFIRMED
- use lance_graph_dt64::dr::FrameRevisions cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:48 CONFIRMED
- use lance_graph_dt64::dr::FrameStore cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:48 CONFIRMED
- use lance_graph_dt64::dr::Scope cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:48 CONFIRMED
- use lance_graph_dt64::CoordSpace cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:49 CONFIRMED
- use lance_graph_dt64::LaneAddr cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:49 CONFIRMED
- use lance_graph_dt64::LaneSource cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:49 CONFIRMED
- use lance_graph_dt64::SchemaRev cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:49 CONFIRMED
- use lance_graph_dt64::SelAddr cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:49 CONFIRMED
- use lance_graph_dt64::SelectionSource cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:49 CONFIRMED
### lance-graph-mask-risc
- use lance_graph_mask_risc::Foreign — crates/lance-graph-dir-sim/src/exec.rs:11 CONFIRMED
- use lance_graph_mask_risc::Out — crates/lance-graph-dir-sim/src/exec.rs:11 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-dir-sim/src/exec.rs:11 CONFIRMED
- use lance_graph_mask_risc::Program — crates/lance-graph-dir-sim/src/exec.rs:11 CONFIRMED
- use lance_graph_mask_risc::Scratch — crates/lance-graph-dir-sim/src/exec.rs:11 CONFIRMED
- use lance_graph_mask_risc::Terminal — crates/lance-graph-dir-sim/src/exec.rs:11 CONFIRMED
- use lance_graph_mask_risc::execute_into — crates/lance-graph-dir-sim/src/exec.rs:11 CONFIRMED
- use lance_graph_mask_risc::materialize_rows — crates/lance-graph-dir-sim/src/exec.rs:11 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/lance-graph-dir-sim/src/exec.rs:11 CONFIRMED
- use lance_graph_mask_risc::Value — crates/lance-graph-dir-sim/src/exec.rs:12 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-dir-sim/src/groups.rs:36 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-dir-sim/src/groups.rs:36 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-dir-sim/src/groups.rs:36 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-dir-sim/src/lib.rs:74 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-dir-sim/src/lib.rs:74 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-dir-sim/src/lib.rs:74 CONFIRMED
- use lance_graph_mask_risc::Program — crates/lance-graph-dir-sim/src/lib.rs:74 CONFIRMED
- use lance_graph_mask_risc::StridedRef — crates/lance-graph-dir-sim/src/lib.rs:74 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/lance-graph-dir-sim/src/lib.rs:74 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-dir-sim/src/license.rs:44 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-dir-sim/src/license.rs:44 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/lance-graph-dir-sim/src/license.rs:44 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/lance-graph-dir-sim/src/proxy.rs:25 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-dir-sim/src/rule.rs:12 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-dir-sim/src/rule.rs:12 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-dir-sim/src/rule.rs:12 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/lance-graph-dir-sim/src/snapshot.rs:53 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-dir-sim/src/validate.rs:28 CONFIRMED
- use lance_graph_mask_risc::ForeignPlane as FPlane — crates/lance-graph-dir-sim/src/validate.rs:28 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-dir-sim/src/validate.rs:28 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-dir-sim/src/validate.rs:28 CONFIRMED
- use lance_graph_mask_risc::Program — crates/lance-graph-dir-sim/src/validate.rs:28 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-dir-sim/src/view.rs:32 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-dir-sim/src/view.rs:32 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-dir-sim/src/view.rs:32 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/lance-graph-dir-sim/src/view.rs:32 CONFIRMED
### lance-graph-planner
- use lance_graph_planner::persist_sink::CycleId cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:45 CONFIRMED
- use lance_graph_planner::persist_sink::SweepSlot cfg=feature="land" — crates/lance-graph-dir-sim/src/land.rs:45 CONFIRMED
### lance-graph-quack
- use lance_graph_quack::bind::BindError — crates/lance-graph-dir-sim/src/bind.rs:21 CONFIRMED
- use lance_graph_quack::bind::Binder — crates/lance-graph-dir-sim/src/bind.rs:21 CONFIRMED
- use lance_graph_quack::bind::BoundField — crates/lance-graph-dir-sim/src/bind.rs:21 CONFIRMED
- use lance_graph_quack::bind::FieldKind — crates/lance-graph-dir-sim/src/bind.rs:21 CONFIRMED
- use lance_graph_quack::bind::TableId — crates/lance-graph-dir-sim/src/bind.rs:21 CONFIRMED
- use lance_graph_quack::bind::table — crates/lance-graph-dir-sim/src/bind.rs:21 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-dir-sim/src/bind.rs:22 CONFIRMED
- use lance_graph_quack::LowerError — crates/lance-graph-dir-sim/src/bind.rs:22 CONFIRMED
- use lance_graph_quack::Mask — crates/lance-graph-dir-sim/src/bind.rs:22 CONFIRMED
- use lance_graph_quack::lower — crates/lance-graph-dir-sim/src/bind.rs:22 CONFIRMED
- use lance_graph_quack::Agg — crates/lance-graph-dir-sim/src/exec.rs:14 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-dir-sim/src/exec.rs:14 CONFIRMED
- use lance_graph_quack::Filter — crates/lance-graph-dir-sim/src/exec.rs:14 CONFIRMED
- use lance_graph_quack::GroupAddr — crates/lance-graph-dir-sim/src/exec.rs:14 CONFIRMED
- use lance_graph_quack::GroupAgg — crates/lance-graph-dir-sim/src/exec.rs:14 CONFIRMED
- use lance_graph_quack::Query — crates/lance-graph-dir-sim/src/exec.rs:14 CONFIRMED
- use lance_graph_quack::lower — crates/lance-graph-dir-sim/src/exec.rs:14 CONFIRMED
- use lance_graph_quack::Agg — crates/lance-graph-dir-sim/src/groups.rs:37 CONFIRMED
- use lance_graph_quack::Cmp — crates/lance-graph-dir-sim/src/groups.rs:37 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-dir-sim/src/groups.rs:37 CONFIRMED
- use lance_graph_quack::Filter — crates/lance-graph-dir-sim/src/groups.rs:37 CONFIRMED
- use lance_graph_quack::Mask — crates/lance-graph-dir-sim/src/groups.rs:37 CONFIRMED
- use lance_graph_quack::Cmp — crates/lance-graph-dir-sim/src/lib.rs:75 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-dir-sim/src/lib.rs:75 CONFIRMED
- use lance_graph_quack::Filter — crates/lance-graph-dir-sim/src/lib.rs:75 CONFIRMED
- use lance_graph_quack::Mask — crates/lance-graph-dir-sim/src/lib.rs:75 CONFIRMED
- use lance_graph_quack::Agg — crates/lance-graph-dir-sim/src/license.rs:45 CONFIRMED
- use lance_graph_quack::Filter — crates/lance-graph-dir-sim/src/license.rs:45 CONFIRMED
- use lance_graph_quack::Mask — crates/lance-graph-dir-sim/src/license.rs:45 CONFIRMED
- use lance_graph_quack::Cmp — crates/lance-graph-dir-sim/src/rule.rs:13 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-dir-sim/src/rule.rs:13 CONFIRMED
- use lance_graph_quack::Filter — crates/lance-graph-dir-sim/src/rule.rs:13 CONFIRMED
- use lance_graph_quack::Mask — crates/lance-graph-dir-sim/src/rule.rs:13 CONFIRMED
- use lance_graph_quack::Agg — crates/lance-graph-dir-sim/src/validate.rs:29 CONFIRMED
### lance-graph-thought-git
- truncated at 100, see imports.tsv

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n45["lance-graph-contract"]
  n47["lance-graph-dir-sim"]
  n48["lance-graph-dt64"]
  n56["lance-graph-mask-risc"]
  n65["lance-graph-planner"]
  n67["lance-graph-quack"]
  n76["lance-graph-thought-git"]
  n47 --> n45
  n47 --> n48
  n47 --> n56
  n47 --> n65
  n47 --> n67
  n47 --> n76
```
