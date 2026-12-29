## 2026-12-29 — E-O2-CLOSED-WINDOW-1 — a closed hour goes from OpenObserve to lanes and back; the result cache hides late events

**Status:** FINDING (measured on 127.0.0.1 with synthetic sign-ins, OpenObserve v0.92.2 unmodified and the AdaWorldAPI fork, Vector 0.63.0; `crates/signin-window-lab/check_loop.py`)

Sign-ins per minute, counted over `VectorRoute` lanes with the minute as the group key, equal OpenObserve's own SQL and the sent events in all 60 minutes: after the first run, after a repeated delivery, after one late event and after a late burst. A late event adds one Gold row, for its own minute. A second run adds none. A Gold row in the Silver stream refuses the hour. An alert over Gold fires for the burst minute only.

Two properties of OpenObserve that a reader of closed windows has to handle:

1. **`_search` answers past ranges from a result cache unless the request says `use_cache=false`.** The first version of this check did not say it. After a late event, SQL over Silver still answered 300 sign-ins instead of 301. A paged read of Gold returned as many rows as the count said, but not the new revision, and the next run wrote that revision again. So a matching row count does not prove a complete read. Alerts search without the cache; dashboards use it by default and stay behind in the revised minutes.
2. **Rows older than `ZO_INGEST_ALLOWED_UPTO` are dropped with status 200.** Vector's `http` sink takes that as delivered. Only comparing `m365_bronze` with `m365_silver` plus `m365_rejects` shows the gap.

Not shown: a live feed, a schedule for looking at an hour again, two writers at once, real data.
