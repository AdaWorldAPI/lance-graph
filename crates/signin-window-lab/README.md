# Sign-ins per minute: one closed hour, there and back

Lab. Silver sign-ins in OpenObserve, counted per minute over lance-graph lanes, written back to OpenObserve as Gold. All data is synthetic, and everything runs on 127.0.0.1.

```
sign-ins -> Vector -> m365_bronze, m365_silver, m365_rejects
                                   m365_silver -> one closed hour -> signin-window -> signin_gold -> dashboard, alert
```

`signin-window` opens no connection. It reads the hour's rows on stdin and prints the Gold rows still to be written. `check_loop.py` does the HTTP.

## Rules

- **The window is the event's minute.** The minute is a `u32` lane and the key of a grouped fold (`Recipe::prepare_moments`). One fold counts the sign-ins, one the failures.
- **An hour is always counted again from all of its Silver**, never patched. Which revision comes next is read from Gold itself, so a restart loses nothing.
- **Gold is append-only.** A minute whose counts changed gets a row with the next `revision`; an unchanged minute gets none.
- **Counts only grow**, because Silver is append-only. A smaller count means an incomplete read, and the hour is refused. So `max()` per minute is the latest revision, and the dashboard and the alert need nothing else.
- **All sixty minutes are written**, zeros included. "No sign-in" and "never counted" stay apart.
- **Gold is never input.** Its rows carry `lg.origin = lance-graph`. One such row in the Silver stream refuses the hour until it is gone.

## Reading OpenObserve

- **`use_cache=false` on every search.** Otherwise OpenObserve may answer a past range as it was before a late event arrived. The row count can still add up while the newest row is missing.
- **Its dashboards use that cache.** They can keep showing the old number of a revised minute until they are refreshed without the cache, or `ZO_RESULT_CACHE_ENABLED=false` is set. Its alerts do not use it.
- **Late rows need `ZO_INGEST_ALLOWED_UPTO`** (hours) at least as long as the delay. OpenObserve drops older rows with status 200.

## Check

```bash
cargo test --manifest-path crates/signin-window-lab/Cargo.toml
```

```bash
python3 -I crates/signin-window-lab/red.py
```

```bash
cargo build --manifest-path crates/signin-window-lab/Cargo.toml
```

```bash
python3 -I crates/signin-window-lab/check_loop.py /path/to/vector /path/to/openobserve crates/signin-window-lab/target/debug/signin-window /path/to/new-out-dir
```

The first needs no OpenObserve. `red.py` removes one safeguard at a time, and each run must fail. `check_loop.py` compares every minute with OpenObserve's own SQL and with what was sent, after each step. It takes one to two minutes and is not part of CI.

## Not here

- Nothing decides when to look at an hour again. A late event is counted at the next run over its hour, whenever that is.
- One writer per tenant. Two runs at once could write the same revision; if their counts differ, the next run refuses the hour.
- No live feed, no metrics or traces, no connection to NAL.
- The dashboard is stored, read back and its query compared. It was not looked at in a browser.
