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

## Routes

One Vector process per tenant. The tenant and its organization are that process's configuration; a sender cannot set them.

| Route | Files | What it does |
|---|---|---|
| Live in | `vector/receive.yaml` + `vector/silver.yaml` + a sink file | OTLP (a Datadog client with OpenTelemetry, or any SDK) or the Datadog Agent's log format. Every record goes to the tenant's `m365_bronze` stream in OpenObserve, also one Silver refuses, and to the Silver program. The sender is answered after OpenObserve stored the record. |
| Live pull | `vector/pull.yaml` + `vector/silver.yaml` + a sink file | Vector polls `m365_bronze` in OpenObserve, local or cloud, over overlapping windows. Repeats carry the same `lg.event_id`. |
| Retroactive | `scripts/pull_openobserve.py` + `vector/silver_pipeline.yaml` | Reads a closed window and prints it only when complete. |

- **Sink file:** `vector/silver_files.yaml` writes Silver and rejects as JSON lines. `vector/silver_store.yaml` stores them in the tenant's OpenObserve, as `m365_silver` and `m365_rejects`.
- **Silver in OpenObserve is stored by event time.** Rows older than `ZO_INGEST_ALLOWED_UPTO` (5 hours by default) are dropped with status 200, and Vector does not notice. Raise the setting, and compare the streams. Delivered live, `m365_bronze` has as many records as `m365_silver` and `m365_rejects` together. The live pull stores repeats, so there compare distinct `message` in Bronze with distinct `lg_event_id` in Silver plus distinct `raw` in rejects.
- **OTLP:** the log body is the raw provider line; attributes `m365.profile`, `log.file.name`, `log.file.record_number`.
- **Datadog Agent:** the message is the raw provider line; tags `m365_profile:<profile>` and `filename:<name>`. There is no record number, so `src_line` is null.
- **Windows are receive time**, not event time. A full page is refused whole (`E_PULL_PAGE_FULL`). A record stored under another tenant's path is refused (`E_TENANT_FOREIGN`).
- **Settings:** `scripts/render.py` checks and fills them. Credentials are two files in Vector's secret directory and are never written into a configuration.

## Check

```bash
scripts/run_all.sh /path/to/vector /path/to/vrl-harness /path/to/new-out-dir
```

It checks that `expected/` equals the oracle (`scripts/oracle.py`, plain Python), that Vector's Silver and rejects equal `expected/`, that upstream VRL 0.31 and 0.40 give the same, and that two Vector runs are identical. `vrl-harness` is a small binary that runs a program on both VRL versions; it is not part of this directory yet.

```bash
python3 -I scripts/check_routes.py /path/to/vector /path/to/openobserve /path/to/new-out-dir
```

It starts an unmodified OpenObserve and Vector on 127.0.0.1, sends the fixtures through all three routes for four tenants, and compares Silver and rejects with the oracle. It takes about half a minute.

`crates/signin-window-lab` continues from the stored Silver: sign-ins per minute, back into OpenObserve as Gold.

`scripts/make_red.py` writes six variants of the program, each with one safeguard removed. Each must make the comparison fail.

`tests/m365_silver.rs` lands `expected/silver.jsonl` through `VectorRoute`.

## Not here

- No collector. Nothing here fetches from Microsoft Graph, the Management Activity API or Event Hubs.
- No run of a real Datadog Agent or OpenTelemetry SDK. `check_routes.py` writes their wire formats.
- No delivery from Vector into a running `VectorRoute`; the test reads Silver from the checked-in file.
- No directory lookup. `crates/lance-graph-actor` resolves `actor_id` / `actor_upn` against a dir-sim version.
- Vector unit tests in Vector's own `tests:` format.
