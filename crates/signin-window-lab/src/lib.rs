//! One closed hour of Silver sign-ins to Gold: attempts and failures per
//! minute.
//!
//! OpenObserve holds both streams. This crate opens no connection: it takes
//! the rows read from OpenObserve ([`Hour`]), lands the sign-ins through
//! [`VectorRoute`], counts them in two grouped folds with the minute as the
//! group-key lane, and answers the Gold rows still to be written.
//!
//! The rules for late data:
//!
//! - A window is the minute of the EVENT time. The hour is always counted
//!   again from all of its Silver, never patched.
//! - Gold is append-only. A minute whose counts changed gets a new revision;
//!   an unchanged minute gets no row. So a late event adds one row, and a
//!   repeated run adds none.
//! - Silver is append-only, so a count can only grow. A smaller one means the
//!   hour was not read completely and is refused. It follows that the largest
//!   count of a minute is its latest one, which a dashboard can read with
//!   `max()`.
//! - Every minute of the hour gets a row, zeros included: "no sign-in" and
//!   "never counted" stay apart.

use lance_graph_contract::pg_row::{AbsentAs, LaneEncoding, PgType};
use lance_graph_intake::{ColumnConfig, ShapeConfig, SourceProfile, Table};
use lance_graph_mask_risc::{CrossPowerSums, Out};
use lance_graph_vector::{output_profile, Ack, Cell, Event as SilverEvent, VectorRoute};
use lance_graph_vrl::{Recipe, Witness};
use serde_json::{json, Value as Json};

#[cfg(all(
    not(debug_assertions),
    any(
        feature = "disable-window",
        feature = "disable-origin",
        feature = "disable-dedup",
        feature = "disable-unchanged",
        feature = "disable-shrunk"
    )
))]
compile_error!("the disable-* features remove a safeguard and are for tests only");

pub const SILVER_REV: &str = "m365.silver.v1";
pub const GOLD_REV: &str = "signin.per_minute.v1";
/// The origin Gold rows carry, and that no input row may carry.
pub const ORIGIN: &str = "lance-graph";
pub const MINUTES: usize = 60;
const MINUTE_US: i64 = 60_000_000;
pub const HOUR_US: i64 = MINUTE_US * MINUTES as i64;

/// The landed columns, each read from one source field.
const LAND: &str = ".minute = .properties.minute.value\n.code = .properties.error_code.value";
/// Every sign-in, by minute.
const ATTEMPTS: &str = ".minute = .properties.minute.value\n.code = .properties.code.value";
/// Failed sign-ins: Entra's error code 0 is success.
const FAILURES: &str = ".minute = .properties.minute.value\n.code = .properties.code.value
if .properties.code.value == 0 { abort }";

#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// The hour does not start on a full hour.
    Unaligned(i64),
    /// A row lacks `field`, or holds another type there.
    Field { row: usize, field: &'static str },
    /// A Silver row not written by the Silver program, Gold above all.
    Origin { row: usize, origin: String },
    /// A row of another tenant.
    Tenant { row: usize },
    /// A row outside the hour, or a Gold row not at the start of a minute.
    Time { row: usize },
    /// A Gold row that this crate did not write.
    NotGold { row: usize },
    /// One revision of a minute with two different counts.
    Conflict { minute: usize, revision: i64 },
    /// Fewer sign-ins than Gold already holds: Silver was not read completely.
    Shrunk {
        minute: usize,
        held: Count,
        now: Count,
    },
    /// The route or the fold refused.
    Lanes(String),
}

/// The counts of one minute.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Count {
    pub signins: i64,
    pub failures: i64,
}

/// One tenant's hour as read from OpenObserve, where `lg.origin` is the
/// column `lg_origin`. `silver` is every Silver row of the hour, whatever its
/// profile; `gold` every Gold row of the hour, in all revisions.
pub struct Hour<'a> {
    pub tenant: &'a str,
    pub start_us: i64,
    pub silver: &'a [Json],
    pub gold: &'a [Json],
}

fn text<'a>(v: &'a Json, row: usize, field: &'static str) -> Result<&'a str, Refusal> {
    v[field].as_str().ok_or(Refusal::Field { row, field })
}

fn int(v: &Json, row: usize, field: &'static str) -> Result<i64, Refusal> {
    v[field].as_i64().ok_or(Refusal::Field { row, field })
}

fn lanes(e: impl std::fmt::Debug) -> Refusal {
    Refusal::Lanes(format!("{e:?}"))
}

impl Hour<'_> {
    /// The minute an instant falls in.
    fn minute(&self, at_us: i64, row: usize) -> Result<usize, Refusal> {
        let d = at_us - self.start_us;
        if !(0..HOUR_US).contains(&d) {
            return Err(Refusal::Time { row });
        }
        Ok((d / MINUTE_US) as usize)
    }

    /// Land the hour's sign-ins, once per event id.
    pub fn land(&self) -> Result<VectorRoute, Refusal> {
        if self.start_us.rem_euclid(HOUR_US) != 0 {
            return Err(Refusal::Unaligned(self.start_us));
        }
        let mut signins = Vec::new();
        for (row, v) in self.silver.iter().enumerate() {
            let origin = text(v, row, "lg_origin")?;
            if origin != "vector" && !cfg!(feature = "disable-origin") {
                return Err(Refusal::Origin {
                    row,
                    origin: origin.to_owned(),
                });
            }
            if text(v, row, "tenant")? != self.tenant {
                return Err(Refusal::Tenant { row });
            }
            let mut minute = self.minute(int(v, row, "_timestamp")?, row)?;
            if cfg!(feature = "disable-window") {
                minute = 0;
            }
            if text(v, row, "source_profile")? != "entra_signin" {
                continue;
            }
            let mut id = text(v, row, "lg_event_id")?.to_owned();
            if cfg!(feature = "disable-dedup") {
                id += &row.to_string();
            }
            let rev = text(v, row, "lg_schema_rev")?;
            signins.push((id, rev, minute as i64, int(v, row, "error_code")?));
        }
        let mut route = route(self.tenant)?;
        let events: Vec<SilverEvent<'_>> = signins
            .iter()
            .map(|(id, rev, minute, code)| SilverEvent {
                event_id: id,
                schema_rev: Some(rev),
                fields: vec![("minute", Cell::Int(*minute)), ("code", Cell::Int(*code))],
            })
            .collect();
        match route.receive_events(&events) {
            Ack::Committed { .. } => Ok(route),
            Ack::Refused(r) => Err(lanes(r)),
        }
    }

    /// The hour's counts, from Silver alone.
    pub fn counts(&self) -> Result<[Count; MINUTES], Refusal> {
        let route = self.land()?;
        let (all, failed) = (
            per_minute(route.table(), ATTEMPTS)?,
            per_minute(route.table(), FAILURES)?,
        );
        Ok(std::array::from_fn(|m| Count {
            signins: all[m],
            failures: failed[m],
        }))
    }

    /// The latest revision Gold holds of each minute; revision 0 is none. Two
    /// counts for one revision are refused, in whatever order the rows come.
    pub fn held(&self) -> Result<[(i64, Count); MINUTES], Refusal> {
        let mut rows = Vec::with_capacity(self.gold.len());
        for (row, v) in self.gold.iter().enumerate() {
            if text(v, row, "lg_origin")? != ORIGIN || text(v, row, "lg_schema_rev")? != GOLD_REV {
                return Err(Refusal::NotGold { row });
            }
            if text(v, row, "tenant")? != self.tenant {
                return Err(Refusal::Tenant { row });
            }
            let at = int(v, row, "_timestamp")?;
            let minute = self.minute(at, row)?;
            let revision = int(v, row, "revision")?;
            if at.rem_euclid(MINUTE_US) != 0 || revision < 1 {
                return Err(Refusal::NotGold { row });
            }
            let count = Count {
                signins: int(v, row, "signins")?,
                failures: int(v, row, "failures")?,
            };
            rows.push((minute, revision, count));
        }
        rows.sort_unstable_by_key(|&(minute, revision, _)| (minute, revision));
        let mut held = [(0, Count::default()); MINUTES];
        for (minute, revision, count) in rows {
            let (latest, known) = held[minute];
            if revision == latest && count != known {
                return Err(Refusal::Conflict { minute, revision });
            }
            held[minute] = (revision, count);
        }
        Ok(held)
    }

    /// The Gold rows still to be written: one per minute that Gold does not
    /// hold yet or holds with other counts.
    pub fn gold(&self) -> Result<Vec<Json>, Refusal> {
        let (counts, held) = (self.counts()?, self.held()?);
        let mut rows = Vec::new();
        for (minute, (now, (revision, before))) in counts.into_iter().zip(held).enumerate() {
            let shrunk = now.signins < before.signins || now.failures < before.failures;
            if shrunk && !cfg!(feature = "disable-shrunk") {
                return Err(Refusal::Shrunk {
                    minute,
                    held: before,
                    now,
                });
            }
            if revision > 0 && now == before && !cfg!(feature = "disable-unchanged") {
                continue;
            }
            let (at, revision) = (self.start_us + minute as i64 * MINUTE_US, revision + 1);
            rows.push(json!({
                "_timestamp": at,
                "tenant": self.tenant,
                "signins": now.signins,
                "failures": now.failures,
                "revision": revision,
                "lg": {
                    "event_id": format!("{}|{GOLD_REV}|{at}|{revision}", self.tenant),
                    "schema_rev": GOLD_REV,
                    "source": "entra_signin",
                    "origin": ORIGIN,
                    "derived_from": SILVER_REV,
                },
            }));
        }
        Ok(rows)
    }
}

fn column(ty: PgType, encoding: LaneEncoding) -> ColumnConfig {
    ColumnConfig {
        ty: Some(ty),
        encoding: Some(encoding),
        absent: Some(AbsentAs::Null),
    }
}

/// An empty route for `(minute, code)`: the minute is a `u32` lane, which a
/// grouped fold can address directly.
fn route(tenant: &str) -> Result<VectorRoute, Refusal> {
    let mut config = ShapeConfig {
        key: Some("seq".to_owned()),
        ..ShapeConfig::default()
    };
    for (name, c) in [
        ("seq", column(PgType::Int4, LaneEncoding::Signed)),
        ("minute", column(PgType::Int8, LaneEncoding::Unsigned)),
        ("error_code", column(PgType::Int4, LaneEncoding::Signed)),
    ] {
        config.columns.insert(name.to_owned(), c);
    }
    let fields = [
        ("seq", "m365:signin/seq"),
        ("minute", "m365:signin/minute_of_hour"),
        ("error_code", "m365:signin/error_code"),
    ];
    let source = SourceProfile::new(0x2B0A_0121, &fields, config).map_err(lanes)?;
    let names = fields.map(|(n, _)| n);
    let empty = Table::from_rows_in("silver", &source, &names, &[]).map_err(lanes)?;
    let out = output_profile(&compile(LAND, &empty)?, &source, 0x2B0A_0122).map_err(lanes)?;
    VectorRoute::new(tenant, &out, SILVER_REV).map_err(lanes)
}

fn compile(program: &str, t: &Table) -> Result<Recipe, Refusal> {
    let w = t.witness();
    let class = lance_graph_dt64::view_class(w.binding.class());
    Recipe::compile(program, w.view, class).map_err(lanes)
}

/// How many rows the recipe keeps in each minute, in one fold.
fn per_minute(t: &Table, program: &str) -> Result<[i64; MINUTES], Refusal> {
    let recipe = compile(program, t)?;
    let w = t.witness();
    let w = Witness {
        binding: w.binding,
        store: w.store,
        view: w.view,
        frames: w.frames,
        source: w.source,
    };
    let n = recipe.n_rows(&w).map_err(lanes)?;
    let fold = recipe
        .prepare_moments(n, "minute", "code", "code")
        .map_err(lanes)?;
    let mut by = [CrossPowerSums::default(); MINUTES];
    let mut scratch = fold.scratch().map_err(lanes)?;
    recipe
        .run_into(&fold, &w, &mut scratch, Out::CrossPowerSums(&mut by))
        .map_err(lanes)?;
    Ok(by.map(|m| m.n as i64))
}
