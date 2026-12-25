# m365.silver.v1: Microsoft 365 Bronze to Silver

One VRL program, `vrl/m365_silver_v1.vrl`, turns a provider record into a Silver observation. It runs unchanged as Vector's `remap` and on the VRL version OpenObserve embeds (0.31).

All data under `bronze/` is synthetic. The shapes follow Microsoft's public schemas; no tenant was read and no credential is used.

## Profiles

| Profile | Provider record | Silver `obs_kind` |
|---|---|---|
| `entra_signin` | Graph `signIn`, or the diagnostic-settings wrapper (`SignInLogs` and its three siblings) | `signin` |
| `entra_audit` | Graph `directoryAudit`, or the wrapper (`AuditLogs`) | `directory_audit` |
| `o365_audit` | Office 365 Management Activity API, common schema (Exchange, SharePoint, Teams, Entra) | `audit` |
| `defender_alert` | Graph security `alert` (v2) | `alert` |

## Input

One envelope per provider record:

```json
{"file": "tenants/<tenant>/m365/<profile>/<name>[_k<µs>].jsonl", "line_no": 1, "message": "<raw provider JSON>", "expect_org": "<tenant GUID>"}
```

`expect_org` is optional, and without it a foreign organization is not detected: bind every source. The collector's configuration sets it per source; `bindings.json` plays that part here.

## Rules

- **Tenant and profile come from the delivery path**, never from the record. The record's own tenant id is kept as `source_tenant_id`; when the source is bound to an organization, a record naming another one is refused.
- **A refusal is an `abort` with a stable code** (`E_*`). With `reroute_dropped`, Vector routes it to the rejects output.
- **Missing is null.** A provider's empty string is read as missing. Each profile always emits all of its fields.
- **Only scalars leave** (string, integer, boolean, null) plus `.lg`. A float is refused where an integer is expected.
- **Time is exact.** `event_time_raw` keeps the provider string. `event_time_us` is unix microseconds taken from the digits; `event_time_s` and `event_time_frac_us` are the same instant in two 32-bit-sized parts; `event_time_100ns` is the seventh fractional digit.
- **Identity.** `obs_id = sha256(tenant|profile|native id)`, `content_hash = sha256(raw line)`, `lg.event_id = sha256(obs_id|content_hash)`. A re-delivery repeats the event id. A provider update (an alert that changes status) keeps the `obs_id` and gets a new event id.
- **Actor of a sign-in.** A service principal or managed identity is `actor_kind: app` with its `servicePrincipalId` as `actor_id`. A sign-in that names neither a user nor an application has no actor kind.
- `actor_upn` is lower-cased. `outcome` is `success` or `failure` for a sign-in (from `status.errorCode`), and the provider's value in lower case elsewhere.

## Check

```bash
scripts/run_all.sh /path/to/vector /path/to/vrl-harness /path/to/new-out-dir
```

It checks that `expected/` equals the oracle (`scripts/oracle.py`, plain Python), that Vector's Silver and rejects equal `expected/`, that upstream VRL 0.31 and 0.40 give the same, and that two Vector runs are identical. `vrl-harness` is a small binary that runs a program on both VRL versions; it is not part of this directory yet.

`scripts/make_red.py` writes six variants of the program, each with one safeguard removed. Each must make the comparison fail.

`tests/m365_silver.rs` lands `expected/silver.jsonl` through `VectorRoute`.

## Not here

- No collector. How records reach Vector (Event Hubs through the `kafka` source, an HTTP poll, or a pull from OpenObserve) is not decided or built.
- No write to OpenObserve and no replay from it.
- No directory lookup. `crates/lance-graph-actor` resolves `actor_id` / `actor_upn` against a dir-sim version.
- Vector unit tests in Vector's own `tests:` format.
