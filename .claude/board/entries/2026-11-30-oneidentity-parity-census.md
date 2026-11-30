# One Identity parity census (D-ONEIDENTITY-PARITY), first pass

**Date:** 2026-11-30 · **Status:** OPEN (census pass 1 of n) · **Pins:** lance-graph `3c185a5d4`, lance-context `177968b`, OGAR `f0ffef2`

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
| 11 | Delegation | Imx `qer/src/lib/delegation/delegation.service.ts:39-130` | none found | SEMANTIC-GAP |
| 12 | Authorization decision | Safeguard access policies (`safeguard-ps/src/requests.psm1:89` `Me/RequestEntitlements`) | `lance-graph-rbac/src/authorize.rs` (classid-keyed kernel; its doc says CONJECTURE until PROBE-OGAR-RBAC-AUTHORIZE is green); OGAR `ogar-rbac` | NATIVE kernel, parity UNVERIFIED |
| 13 | Risk index | Imx `qer/src/lib/risk/riskanalysis.component.ts:79` `portal_risk_analyze_get` | none found | SEMANTIC-GAP |
| 14 | Licences per user | Imx `aad/src/lib/azure-ad/azure-ad.service.ts:128-137` (subsku, denied service plans) | `dir-sim/src/license.rs:1-8` (DR64 planes; at most 64 codes per tenant) | NATIVE (at most 64 licence-state codes) |
| 15 | Reporting | IM.PowerBI `src/IdentityManager.pq` (OpenAPI `/api/doc` over the app server; no DAX in the repo); safeguard-ps `reports.psm1:654` `Reports/Entitlements/UserEntitlements` | `lance-graph-report` (fold algebra); report-rs | NATIVE algebra; the specific report set is UNVERIFIED |
| 16 | Read-only LDAP endpoint over a version | — | `dir-sim/src/ldap.rs:1-8` | NATIVE (no One Identity counterpart found) |
| 17 | PAM credential checkout/checkin, sessions | safeguard-bash `src/new-access-request.sh:107`, `close-access-request.sh:86-92`, `start-access-request-ssh-session.sh:78` | none | SEMANTIC-GAP (request lifecycle) + ADAPTER-GAP (session proxy) |
| 18 | A2A secret retrieval and push to DevOps vaults | SafeguardDotNet `A2A/SafeguardA2AContext.cs:143`; SafeguardDevOpsService `Logic/MonitoringLogic.cs:425-540` (push), `:612` (reverse flow) | OGAR `ogar-secrets` (tenant credential broker contract; "a Vault adapter is a separate crate") | ADAPTER-GAP |
| 19 | Credential-change events (SignalR) | `MonitoringLogic.cs:353` `GetPersistentA2AEventListener` | lance-context WAL is the durable intake; no event-listener adapter | ADAPTER-GAP |
| 20 | Session authentication plugins (AA: authenticate / authorize / session_ended; MFA push/OTP; ticket question) | safeguard-sessions-plugin-sdk `docs/1.1.2/aa_plugin_aa_plugin.html:437-471`; `_sources/aa_plugin_common_configuration.rst.txt:159-170` | OGAR `ogar-auth` (TOTP, Argon2id; OIDC as an endpoint seam) | partly NATIVE (primitives), session-gateway hooks UNSUPPORTED |
| 21 | Scripting / transactional object API | PoSh `PSIdentityManagerUtils` (`New-UnitOfWork`, `Save-UnitOfWork`, `Invoke-ImEvent`) | ON/WHEN/DO is a hypothesis (EXO-489) | SEMANTIC-GAP (event-triggered process semantics) |
| 22 | Durable decisions and receipts | IM history (`qer/.../rollback/rollback.service.ts:74-85`) | `dir-sim/src/store.rs` (history), `lance-graph-dir-sim-lance` (one verified Lance append per batch); lance-context `wal_watermarks.rs:1` ("never used to authorize a commit or WAL replay") | NATIVE for dir-sim history; lance-context as the observation store is UNVERIFIED (see below) |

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

OPEN:
- Org repo listing (Active Roles, Password Manager, connectors, MCP).
- Rows 10 and 12 need a read of `bridge_gate.rs` and a run of the rbac parity probe.
- Whether lance-context or dir-sim-lance owns the durable observation for identity data (row 22).
- The slice itself is not started.
