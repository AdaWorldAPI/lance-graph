# One Identity parity census (D-ONEIDENTITY-PARITY), first pass

**Date:** 2026-11-30 · **Status:** OPEN (census pass 1 of n) · **Pins:** lance-graph `3c185a5d4`, lance-context `177968b`, OGAR `f0ffef2`, report-rs `9dbbb0a`

One Identity's public repositories are used as a semantic compatibility spec, not as code to port. Each capability gets a verdict and a source link on both sides:

| verdict | meaning |
|---|---|
| NATIVE | merged in lance-graph / OGAR, with the line cited |
| ADAPTER-GAP | the meaning exists here and the execution or transport is missing |
| SEMANTIC-GAP | the meaning has no owner here |
| UNSUPPORTED | out of scope by design |
| UNVERIFIED | not checked far enough to say |

Ownership follows the mandate:

- OGAR owns the vocabulary.
- lance-context owns durable records.
- lance-graph owns correlation, policy and counterfactuals.
- Adapters do execution.
- report-rs and a2ui-rs do presentation.

## Sources (shallow clones, anonymous `git ls-remote`)

| repo | commit | files |
|---|---|---|
| IdentityManager.Imx | `02a761e124` | 3098 |
| IdentityManager.PoSh | `7011d4177d` | 53 |
| IdentityManager.PowerBI | `40a9299df0` | 45 |
| PySafeguard | `eb9a29ed4a` | 90 |
| SafeguardDevOpsService | `62eb246301` | 343 |
| SafeguardDotNet | `07b490f603` | 238 |
| SafeguardJava | `61434fcdca` | 157 |
| safeguard-api-tutorial | `993923d8a9` | 65 |
| safeguard-bash | `5c569852cb` | 163 |
| safeguard-ps | `7fa5d557c5` | 192 |
| safeguard-sessions-plugin-sdk | `344b5c0c94` | 1835 |

Coverage limits (not searched):

- The org repo listing is refused in this session, so only guessed names could be probed.
- These names were probed and are absent: IdentityManager.Samples, ActiveRoles*, PasswordManager, oneidentity-mcp, syslog-ng, imx-modules, starling-connect, pam-plugin-sdk, IdentityManager.Connectors.
- Active Roles, Password Manager, connectors, SIEM feeds and MCP discovery are therefore UNVERIFIED, not absent.
- docs.oneidentity.com was not read.

## Matrix

Imx paths are under `IdentityManager.Imx/imxweb/projects/`.

| # | capability | One Identity source | here | verdict |
|---|---|---|---|---|
| 1 | Directory population: users, groups, membership | Imx `tsb/src/lib/groups/groups.service.ts:69-82` (direct and nested members) | `lance-graph-dir-sim/src/snapshot.rs:62-64` (65,536 users × 65,536 groups, sparse membership); `observe.rs:108` `from_ad`, `:231` `from_graph` | NATIVE (at most 65,536 users per population) |
| 2 | Source-native AD and Entra schema | IM `UNSRootB`/`UNSGroupB` (PoSh `Contrib/FillDbWithFakeData.ps1:784-845`) | OGAR `ogar-ad`, `ogar-az`, `ogar-dir-core` (Cargo descriptions: read-only, no IAM) | NATIVE (read side); provisioning writes are ADAPTER-GAP |
| 3 | Role → member inheritance through nesting | Imx `qer/src/lib/role-management/role-memberships/membership-handlers.ts:83` | `dir-sim/src/actors.rs:1-8` (roles through security-group SID nesting) | NATIVE for group nesting; IM org-role inheritance (Department/Locality/ProfitCenter/AERole) is SEMANTIC-GAP |
| 4 | Dynamic roles (rule-driven membership) | Imx `qer/.../role-memberships/dynamic-role.component.ts:52` | `dir-sim/src/rule.rs:19` `trait Rule`, `:68` `GrantGroup`, `:112` `ImplyGroup` | NATIVE (pure rules over a View; no SQL-wizard condition language) |
| 5 | Desired state, diff, side-effect-free plan | IM provisioning (not in these repos) | OGAR `ogar-dir-sim` (Change, Violation, ExecutionPlan); `dir-sim/src/store.rs:1-8` (version history = audit trail) | NATIVE; executing the plan is ADAPTER-GAP |
| 6 | Invariant checks (dangling edges, unique UPN/SMTP) | Imx `cpl/src/lib/rules/rules.service.ts:92` `portal_rules_recalculate_post` | `dir-sim/src/validate.rs:36-531` (Quack programs) | NATIVE for structural invariants |
| 7 | Compliance rules and SoD violations, mitigating controls | Imx `cpl/src/lib/rules-violations/resolve/resolve.component.ts:117-156` (actions, analyzeloss) | no match for `separation.of.duties\|segregation.of.duties\|\bSoD\b\|toxic.combination` in `lance-graph/crates/**/*.rs` | SEMANTIC-GAP |
| 8 | Company policies and violations | Imx `pol/src/lib/policy-violations/policy-violations.service.ts:242` `portal_policies_violations_approve_post` | none found | SEMANTIC-GAP |
| 9 | Attestation / recertification campaigns | Imx `att/src/lib/decision/attestation-cases.service.ts:203` `portal_attestation_decide_post`; `att/src/lib/runs/runs.service.ts:90,130` (extend, reminder) | "attest" in lance-graph means proof attestation (crepe-plan-probe); none in `lance-graph-rbac`, `lance-graph-dir-sim`, `lance-graph-report` | SEMANTIC-GAP |
| 10 | Access request: IT Shop, cart, approve, deny, escalate | Imx `qer/src/lib/itshopapprove/approvals.service.ts:177-193` (`denydecision`, `escalate`, `directdecision`, `decide`) | `lance-graph-contract/src/bridge_gate.rs` (approval candidate, not read) | SEMANTIC-GAP for the request lifecycle; UNVERIFIED for the gate |
| 11 | Delegation | Imx `qer/src/lib/delegation/delegation.service.ts:39-130` | report-rs `src/portal_roles.rs:13-21`: assign at most your own reach, a local stub because ogar-rbac has no delegation-ceiling primitive | SEMANTIC-GAP upstream (local stub in report-rs) |
| 12 | Authorization decision | Safeguard access policies (`safeguard-ps/src/requests.psm1:89` `Me/RequestEntitlements`) | kernel `lance-graph-rbac/src/authorize.rs` (its doc: CONJECTURE until PROBE-OGAR-RBAC-AUTHORIZE is green); authority OGAR `ogar-rbac/src/lib.rs:155` `authorize_user`, `:327` `authorize_identity`, needing an `ogar_auth` `AuthenticatedUser`; `lance-graph-ogar/src/rbac_impl.rs` is the older copy, marked REHOMED to ogar-rbac; used by report-rs `src/iam.rs` (feature `iam`) | NATIVE, kernel parity UNVERIFIED |
| 13 | Risk index | Imx `qer/src/lib/risk/riskanalysis.component.ts:79` `portal_risk_analyze_get` | none found | SEMANTIC-GAP |
| 14 | Licences per user | Imx `aad/src/lib/azure-ad/azure-ad.service.ts:128-137` (subsku, denied service plans) | `dir-sim/src/license.rs:1-8` (DR64 planes; at most 64 codes per tenant) | NATIVE (at most 64 licence-state codes) |
| 15 | Reporting | IM.PowerBI `src/IdentityManager.pq` (OpenAPI `/api/doc` over the app server; no DAX in the repo); safeguard-ps `reports.psm1:654` `Reports/Entitlements/UserEntitlements` | `lance-graph-report` (fold algebra); report-rs | NATIVE algebra; the specific report set is UNVERIFIED |
| 16 | Read-only LDAP endpoint over a version | — | `dir-sim/src/ldap.rs:1-8` | NATIVE (no One Identity counterpart found) |
| 17 | PAM credential checkout/checkin, sessions | safeguard-bash `src/new-access-request.sh:107`, `close-access-request.sh:86-92`, `start-access-request-ssh-session.sh:78` | none | SEMANTIC-GAP (request lifecycle) + ADAPTER-GAP (session proxy) |
| 18 | A2A secret retrieval and push to DevOps vaults | SafeguardDotNet `A2A/SafeguardA2AContext.cs:143`; SafeguardDevOpsService `Logic/MonitoringLogic.cs:425-540` (push), `:612` (reverse flow) | OGAR `ogar-secrets` (tenant credential broker contract; "a Vault adapter is a separate crate") | ADAPTER-GAP |
| 19 | Credential-change events (SignalR) | `MonitoringLogic.cs:353` `GetPersistentA2AEventListener` | lance-context WAL is the durable intake; no event-listener adapter | ADAPTER-GAP |
| 20 | Authentication: federated login, MFA (SPS AA hooks authenticate / authorize / session_ended; MFA push/OTP) | safeguard-sessions-plugin-sdk `docs/1.1.2/aa_plugin_aa_plugin.html:437-471`; Safeguard RSTS login in the SDKs | OGAR `ogar-auth` (`federation.rs:257` `establish`: (iss, sub) → canonical user; TOTP, Argon2id), OGAR `ogar-oidc` (ID-token verifier: ES256/EdDSA, RS256 opt-in, no network I/O); report-rs `src/login.rs` (code + PKCE, server-side session, feature `oidc`) | NATIVE for login and second factor; session-gateway hooks UNVERIFIED (corrected in pass 2: no scope decision excludes them) |
| 21 | Scripting / transactional object API | PoSh `PSIdentityManagerUtils` (`New-UnitOfWork`, `Save-UnitOfWork`, `Invoke-ImEvent`) | ON/WHEN/DO is a hypothesis (EXO-489) | SEMANTIC-GAP (event-triggered process semantics) |
| 22 | Durable decisions and receipts | IM history (`qer/.../rollback/rollback.service.ts:74-85`) | `dir-sim/src/store.rs` (history), `lance-graph-dir-sim-lance` (one verified Lance append per batch); lance-context `wal_watermarks.rs:1` ("never used to authorize a commit or WAL replay") | NATIVE for dir-sim history; lance-context as the observation store is UNVERIFIED (see below) |
| 23 | Group → role grants as versioned policy | IM AERole assignment (PoSh fixture `PersonInAERole`) | OGAR `ogar-rbac/src/group_policy.rs` (append-only log, `as_of`, provenance; "never" vs "none" kept apart); read by dir-sim `actors.rs:64` `GroupRoles::from_policy` | NATIVE |
| 24 | Access loss preview | Imx `att/.../loss-preview-table`, `cpl/.../resolve.component.ts:139` `analyzeloss` | dir-sim `actors.rs:165,176` `RoleImpact::between` (roles lost between two versions) | NATIVE for roles; the entitlement-level loss view is UNVERIFIED |
| 25 | Role templates (birthright / role-based assignment) | Imx dynamic roles; IM role templates | report-rs `src/iam_policy.rs`: pure evaluator (policy version, declared assignment, observed memberships) → proposed changes. Its own doc calls it a local stub of an ogar-rbac primitive | SEMANTIC-GAP upstream (local stub in report-rs) |
| 26 | Compliance rules with findings | Imx `cpl` rules and violations | report-rs `src/gov/rules_lic.rs` (LIC-001, 011–014, versioned finding store) and `src/gov/receipt.rs` (input and execution identity) | NATIVE for licence rules only; general compliance stays row 7 |

## Boundaries carried forward (verified at the pins)

- **Population cap.** A dir-sim population holds at most 65,536 users and 65,536 groups (`snapshot.rs:62-64`). The 11,000-identity slice fits; a large tenant needs partitioning.
- **Licence codes.** At most 64 licence-state codes per tenant (`license.rs:364,574`).
- **lance-context.**
  - Rollout reads without DataFusion are behind the `lanes` feature.
  - The default features are `metrics,datafusion-sql`. DataFusion has 75 occurrences in 23 files of the core crate.
  - The governance hot path must enable `lanes` and must not call `query_sql`.
- **Lance version ≠ observation boundary.** `lance-graph-dir-sim-lance` uses the Lance dataset version only as a physical commit counter (`lib.rs` doc, "Two clocks, never mixed"). An observation boundary must be the logical version carried in the records.

## Upstream fixture for the vertical slice

PoSh `Contrib/FillDbWithFakeData.ps1` is One Identity's own synthetic population:

- Seeded (`Seed=973523`, Bogus) with 100 identities, 5–15 subordinates, 20 departments, and a manager tree whose root has at most 7 direct reports.
- It writes Person, Department, AERole, PersonInAERole, UNSRootB, TSBAccountDef, UNSGroupB and UNSGroupB1.

It is the reference shape for the 11,000-identity slice: same tables, scaled, and deterministic.

There is no `ogar-iam` crate on OGAR `main` `f0ffef2`. report-rs `docs/plans/report-egress-convergence-v1.md:29` lists it under S2 Access as "VERIFIED: report-rs `Cargo.toml:65-70`", but those lines name only `lance-graph-contract` and `lance-graph-dt64`, and `Cargo.toml` names no `ogar-iam`.

OPEN:
- Org repo listing (Active Roles, Password Manager, connectors, MCP).
- Rows 10 and 12 need a read of `bridge_gate.rs` and a run of the rbac parity probe.
- Whether lance-context or dir-sim-lance owns the durable observation for identity data (row 22).
- The slice itself is not started.

## Pass 2 (2026-12-01)

**Pins:** lance-graph `8f951de45`, OGAR `2de15e0e7`. One Identity repos as in the table below.

The org listing works now (`gh api search/repositories q=org:OneIdentity`): 73 repos.
Pass 1 read 11, pass 2 reads 17 more.
The remaining 45 are not read. Most are Safeguard Sessions plugins (MFA, vaults, ServiceNow, about 25), build and container repos (`bldr`, `Polypkg`, `IdentityManager.Dockerfiles`, `IdentityManager.ContainerImages`, `IdentityManager.NuGet.Cache`), Safeguard SDKs not taken in pass 1 (`safeguard.js`, `safeguard-go`, `safeguard-ansible`, `safeguard-csi-provider`), and two archived repos.

| repo | commit | read |
|---|---|---|
| safeguard-mcp | `85413806ac` | partial: source in full, tests counted only |
| IdentityManager.PoSh-Connector-Generator | `b970f40dcc` | partial: `.resx` and vendored web libs not read |
| IdentityManager.PoSh-Connector-Guide | `b38581dbb5` | full |
| IdentityManager.CyberArk | `e95bdab2d4` | partial: sync project schema types only |
| IdentityManager.CIEMForAzure | `fe36ada43a` | README only; the rest is zip transports |
| IdentityManager.SIEMEventFeed | `578670f49e` | full (text); the message builder is inside a zip |
| IdentityManager.LogInsights | `29db2c751d` | partial: detectors read, UI and datastore not |
| IdentityManager.ApiSdk | `ec54efc0cd` | full |
| ActiveRoles-Safeguard-JIT-Access | `43acd6862e` | full |
| active-roles-assessment-script | `ba4cd2afee` | full |
| active-roles-assessment-dashboard | `df3b564e13` | partial: 8 of 715 files |
| OneIdentity-Password-Manager-OneLogin-Integration | `2299006e60` | full except the MAML help duplicate |
| Password-Manager-PwnedPasswords-Checker-with-HIBP | `a62eb51666` | full |
| SafeguardPowerBI | `d685181caf` | full (text) |
| IdentityManager.IGARiskDashboard | `5bbed4a74a` | README only; the report is a `.pbit` |
| safeguard-discovery | `3e5ce0e9e8` | full |
| BehaviorDrivenGovernance | `30c517069c` | full (text) |

None of the 17 has a test project except safeguard-mcp (617 test attributes in 69 files, counted, not read) and the generator's regression script (28 assertions).

### Rows 10 and 12, closed from pass 1

- **Row 10.** `lance-graph-contract/src/bridge_gate.rs` is not an access-request candidate. It gates cross-tenant cognitive operations (`CognitiveOpKind`: `L6Delegation`, `L8Integration`, `QualiaWrite`, `MetaWordCommit`, `:41-50`) with `Allow`/`Deny`/`Escalate` (`:73-77`). It has no request, cart, approver or state. Row 10 stays SEMANTIC-GAP and the gate is withdrawn as a candidate.
  - One Identity evidence added: safeguard-mcp opens a request only after checking it against `Me/RequestEntitlements` and fails closed (`SafeguardOpenAccessRequestTool.cs:101-103`). It waits up to 5 s for auto-approval (`:170`). Closing dispatches Cancel / CheckIn / Close / Acknowledge from the request's state and refuses a caller who is neither the requester nor a policy admin (`CloseAccessRequestPlanner.cs:110-114`).
  - The SIEM feed shows the request states Identity Manager has: `OrderProduct`, `Granted`, `Assigned`, `Dismissed`, and approval against the recommendation (`CEF_TableScripts.vb:44-62`).
- **Row 12.** `PROBE-OGAR-RBAC-AUTHORIZE` exists and passes: `cargo test -p lance-graph-rbac probe_ogar_rbac_authorize`, 1 passed (`lance-graph-rbac/src/authorize.rs:850`). It shows the classid-keyed `authorize` gives the same decision, deny reason included, as the string-keyed `Policy::evaluate` over a fixed SMB corpus. It does not compare against `ogar-rbac`'s authority or against any One Identity behaviour. Verdict: NATIVE; kernel re-keying parity VERIFIED; parity with the OGAR authority UNVERIFIED.

### New evidence on existing rows

| # | One Identity evidence (pass 2) | lance-graph side | verdict |
|---|---|---|---|
| 2 | PowerShell connector definition: schema classes with `IsUniqueKey`, `IsMandatory`, `IsMultivalue`, `IsRevision`, a listing command per class, and Insert/Update/Delete command sequences with conditions (`PoSh-Connector-Guide/README.md:1152-1896`, sample Graph connector; generator model `PowershellConnectorDefinition.cs:21`). CyberArk SCIM schema types `Container`, `ContainerPermission`, `Group`, `PrivilegedData`, `User` and the `UNS*B` mirror classes (`CyberArk SCIM Synchronization 2.projshell:460-1172`). CIEM for Azure syncs management groups, subscriptions, resource groups, resources, roles and role assignments (`CIEMForAzure/README.md:5-12`). Privileged account discovery in SQL Server, MySQL, PostgreSQL, Oracle, iDRAC, iLO; asset discovery in AWS, Azure, ESX, Hyper-V, ServiceNow (`safeguard-discovery/src/*.psm1`; its README says Safeguard now includes this). | per target system | ADAPTER-GAP per target; the declarative connector shape is a reference for an adapter contract |
| 4 | Active Roles assessment reads dynamic groups and flags expensive ones (`accountNameHistory` count ≥ 1000, `Get-ARAssessmentReport.ps1:1145`) and rules whose GUIDs no longer resolve (`:291`, `:310`). | dir-sim dynamic roles (pass 1) | evidence only; no verdict change |
| 6, 26 | The assessment dashboard declares its checks as data: JSON KPI definitions over AD and Active Roles attributes, e.g. krbtgt password age, `minPwdLength < 12`, lockout off or above 10, `PasswordNotRequired`, reversible encryption, delegation to Everyone / Authenticated Users / Domain Users (`ActiveDirectory.definitions.json:657-1600`, `ActiveRoles.definitions.json:1191-1303`). 8 of 715 files read. | `lance-graph-report` folds | NATIVE algebra; the AD hygiene KPI set is UNVERIFIED |
| 9 | Usage-driven attestation: last login per user and app from OneLogin events of type 8 is written to `CCC_LastUsedDate`; an attestation policy recommends revoking apps unused for 90 days (`BehaviorDrivenGovernance/CCC Update LastUsed Date Script.txt:121-135`, README `:140-152`). | none read | UNVERIFIED |
| 13 | IGA risk dashboard scope: high-risk users, overdue attestations, inactive accounts with activity, long-unused accounts, data quality (`IGARiskDashboard/README.md:8-14`). The report itself is a `.pbit`, not read. | pass 1 | UNVERIFIED |
| 15 | Safeguard Power BI connector: entitlement reports per account, asset and user, ownership reports, failed task reports, audit logs (`SafeguardPasswords/Src/Modules/Constants.pqm:44-75`). Its "Discovered Services" table looks up `Endpoints[DiscoveredServices]` (`SafeguardPasswords.pq:107`), but `Endpoints` defines only `DiscoveredService` (`Constants.pqm:22`). | `lance-graph-report`; report-rs | NATIVE algebra; report set UNVERIFIED |
| 17 | Credential release split by audience: block 1 (assistant) metadata only, block 2 (user) the plaintext (`SafeguardRetrieveCredentialTool.cs:164-176`). The generic API tool refuses credential endpoints before any I/O (`SafeguardApiTool.cs:860-868`). | none found | SEMANTIC-GAP |
| 18, 19 | JIT privilege: a Windows service subscribes to Safeguard access-request events over SignalR (`ServiceInit.cs:95-106`). `AccessRequestAvailable` sets an Active Roles virtual attribute to true; every other event sets it to false (`Service.cs:113-121`). No duration is read; revocation follows the events. | grep for `expires_at`, `valid_until`, `not_after`, `time-bound`, `just-in-time`, `JIT` in `lance-graph-rbac/src`, `lance-graph-dir-sim/src`, OGAR `ogar-rbac/src`, `ogar-auth/src`: no matches | SEMANTIC-GAP as searched |
| 20 | Password Manager MFA through OneLogin (device select, push or OTP, `PWM_OneLogin_MFA_Authentication_2_Authenticate_Device.ps1:112-137`). Breach check against Have I Been Pwned sends only the first 5 hex characters of the SHA-1 hash (`compromised_password_checker.ps1:91-98`). | `ogar-oidc`, `ogar-auth` (pass 1) | UNVERIFIED (MFA and the breach check were not compared) |
| 21 | Identity Manager API server plugins declare routes with `Method.Define("…")`, opt out of authentication with `AllowUnauthenticated()`, and gate on a program function with `CheckFeaturePlugin("ApiServer_Admin")` (`ApiSdk/doc/03-definition-api.md:406-470`). | pass 1 | evidence only |

### New rows

| # | capability | One Identity evidence | lance-graph side | verdict |
|---|---|---|---|---|
| 27 | SIEM event feed | Identity Manager table scripts emit CEF over syslog for access requests (10-14), attestation (20-22), compliance violations and exceptions (30-32), logins and high-risk flags (40-41) (`SIEMEventFeed/CEF_TableScripts.vb:9-113`). | `lance-graph-callcenter/src/unified_audit.rs`: merkle-chained `UnifiedAuditEvent` per authorization decision, JSONL or Lance sinks. No CEF or syslog output found (grep `CEF`, `syslog`, `siem` in `crates/**/*.rs`). | ADAPTER-GAP (CEF/syslog) and SEMANTIC-GAP (lifecycle events are not emitted, only decisions) |
| 28 | MCP server for agents | safeguard-mcp: 9 tools (`Safeguard_Connect`, `_Disconnect`, `_Discover`, `_Execute`, `_Schema`, `_Reference`, `_OpenAccessRequest`, `_CloseAccessRequest`, `_RetrieveCredential`), stdio with device-code or PKCE login, HTTP with a bearer relay and an OAuth 2.1 bridge, secrets scrubbed from logs (`Tools/*.cs`, `OAuth/*`, `Logging/SecretRedactor.cs`). | No MCP server found (grep `tools/list`, `"jsonrpc"`, `McpServer`, `rmcp` in `crates/**/*.rs` and `Cargo.toml`). | ADAPTER-GAP as searched |
| 29 | Operator log analysis | LogInsights parses Identity Manager NLog and Jobservice logs and detects sync runs, connector activity, sync journals, job steps and SQL statements over 2 s or transactions over 90 s (`Detectors/SQLStatementDetector.cs:15-16`). | not compared | UNVERIFIED (not compared) |

### OPEN after pass 2

- 45 repos unread (listed above). The Sessions plugins matter only for row 20.
- Not read inside harvested repos: the assessment dashboard's C# evaluator and 707 other files, the CyberArk sync project beyond its schema types, everything packaged as zip, `.pbit`, `.docx` or video.
- Row 22 ownership (lance-context or dir-sim-lance) is still undecided.
- The 11,000-identity slice is not started.
- `docs.oneidentity.com` is still not read.
