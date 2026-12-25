//! The actor of a log event, resolved against one directory version.
//!
//! An event names its actor as text: an Entra object id, a
//! userPrincipalName, or both. [`resolve_actors`] answers, per event, the
//! user ordinal of the one identity that key names in a dir-sim [`View`], or
//! [`NO_ROW`]. It answers positions only; identity fields are read
//! afterwards, from the view, by whoever asked ([`View::user_guid`],
//! [`View::attr`]).
//!
//! - **The object id decides when it is present.** A present id the
//!   directory does not hold is no row. It never falls back to the
//!   userPrincipalName, which another identity may hold.
//! - **A userPrincipalName is used only without an id** (Office 365 audit
//!   records carry no id). It is compared by the directory's own comparison
//!   key ([`Dicts::key_lookup`](lance_graph_dir_sim::Dicts::key_lookup)),
//!   which mints nothing. Two holders are a refusal, never a pick.
//! - **An actor that is not a user** (`kind` present and not `user`) is no
//!   row, and its id is not parsed.
//! - **One directory per tenant.** The caller names the directory it means;
//!   a view of another one is refused before any lookup.
//!
//! Each distinct key is resolved once per call.

#![forbid(unsafe_code)]

#[cfg(all(
    not(debug_assertions),
    any(
        feature = "disable-actor-scope",
        feature = "disable-actor-kind",
        feature = "disable-actor-id-first",
        feature = "disable-actor-ambiguity",
        feature = "disable-actor-nil"
    )
))]
compile_error!("disable-actor-* features are for disable runs in debug builds only");

use std::collections::BTreeMap;

use lance_graph_dir_sim::{users_with_key, ScopeMismatch, View};
use ogar_dir_core::{DirectoryScope, Guid128, GuidParseError};
use ogar_dir_sim::Attribute;

/// The position of an actor the directory does not hold. The same value as
/// `lance_graph_vrl::NO_ROW`, so the answer is a position table a positional
/// reader takes as it is.
pub const NO_ROW: u32 = u32::MAX;

/// One event's actor, as the event names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ActorKey<'a> {
    /// The actor's kind (`user`, `app`), if the event states one.
    pub kind: Option<&'a str>,
    /// The Entra object id, in its text form.
    pub id: Option<&'a str>,
    /// The userPrincipalName.
    pub upn: Option<&'a str>,
}

/// Why a batch of actors was not resolved. Nothing is answered for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActorRefusal {
    /// The view describes another directory than the caller named.
    ForeignDirectory(ScopeMismatch),
    /// A user's object id is not a GUID.
    MalformedId { text: String, error: GuidParseError },
    /// More than one user of this version holds the userPrincipalName.
    AmbiguousUpn { upn: String, holders: usize },
}

/// The user ordinal of each key's identity in `view`, or [`NO_ROW`], in
/// `keys` order.
///
/// # Errors
///
/// [`ActorRefusal`]; the whole batch is refused.
pub fn resolve_actors(
    keys: &[ActorKey<'_>],
    view: &View<'_>,
    scope: DirectoryScope,
) -> Result<Vec<u32>, ActorRefusal> {
    let version = view.snapshot().scope();
    if !cfg!(feature = "disable-actor-scope") && scope != version {
        return Err(ActorRefusal::ForeignDirectory(ScopeMismatch {
            version,
            query: scope,
        }));
    }
    let mut seen: BTreeMap<ActorKey<'_>, u32> = BTreeMap::new();
    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        let at = match seen.get(k) {
            Some(at) => *at,
            None => {
                let at = one(k, view)?;
                seen.insert(*k, at);
                at
            }
        };
        out.push(at);
    }
    Ok(out)
}

fn one(k: &ActorKey<'_>, view: &View<'_>) -> Result<u32, ActorRefusal> {
    if !cfg!(feature = "disable-actor-kind") && k.kind.is_some_and(|kind| kind != "user") {
        return Ok(NO_ROW);
    }
    if let Some(id) = k.id {
        let g = Guid128::parse(id).map_err(|error| ActorRefusal::MalformedId {
            text: id.to_owned(),
            error,
        })?;
        if !cfg!(feature = "disable-actor-nil") && g.is_nil() {
            return Ok(NO_ROW);
        }
        let by_id = view.user_ordinal(&g).map(|o| u32::from(o.0));
        if !cfg!(feature = "disable-actor-id-first") || by_id.is_some() {
            return Ok(by_id.unwrap_or(NO_ROW));
        }
    }
    let Some(upn) = k.upn else {
        return Ok(NO_ROW);
    };
    let Some(key) = view.dicts().key_lookup(upn) else {
        return Ok(NO_ROW);
    };
    let holders = users_with_key(view, Attribute::Upn, key);
    match holders.len() {
        0 => Ok(NO_ROW),
        n if n > 1 && !cfg!(feature = "disable-actor-ambiguity") => {
            Err(ActorRefusal::AmbiguousUpn {
                upn: upn.to_owned(),
                holders: n,
            })
        }
        _ => Ok(holders.rows()[0] as u32),
    }
}
