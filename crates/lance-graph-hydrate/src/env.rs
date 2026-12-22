//! A reading of the S3/object-store environment for every hydration caller,
//! deliberately parallel to (NOT the same code as) `crates/lance-graph/src/
//! dev_s3_env.rs` — this crate intentionally does not depend on `lance-graph`
//! (that would drag the whole datafusion/arrow spine into a 1050-LOC
//! primitive), so the reader is duplicated rather than shared.
//!
//! **This re-creates the exact drift risk `dev_s3_env.rs` was minted to close**
//! (a CodeRabbit finding on PR #907: "one shared helper removes the drift
//! risk between the write path and the verification path") — one crate
//! boundary out. Named here rather than silently accepted: a change to
//! quote-stripping or the option-map shape in EITHER file must be mirrored in
//! the other by hand until a follow-up moves `dev_s3_env` to re-export FROM
//! this leaf crate instead (the correct long-term direction — lance-graph
//! depending on its own primitive crate — not done in this PR).
//!
//! KEY NAMES here are universal (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`,
//! `AWS_ENDPOINT_URL`, `AWS_DEFAULT_REGION`, `AWS_S3_BUCKET_NAME`) — the same
//! names a Railway deployment already sets. VALUES never appear here.

use std::collections::HashMap;

/// An environment value, with the wrapping quotes some exporters add
/// stripped. A quoted `"…"` credential authenticates as garbage, and the
/// error it produces points at the credential rather than at the quoting.
pub fn env(k: &str) -> Option<String> {
    std::env::var(k)
        .ok()
        .map(|v| v.trim().trim_matches('"').trim_matches('\'').to_string())
        .filter(|v| !v.is_empty())
}

/// The resolved object-store endpoint a hydration call targets. Built once
/// from the environment (`from_env`) so every caller of THIS crate reads the
/// same variables the same way (the drift risk across crates is named in the
/// module doc above, not eliminated by this type).
#[derive(Debug, Clone)]
pub struct HydrationSource {
    pub bucket: String,
    options: HashMap<String, String>,
}

impl HydrationSource {
    /// Reads the standard `AWS_*` variables. Returns `None` if any REQUIRED
    /// variable is missing — callers on a path that has already committed to
    /// remote hydration should treat `None` as a hard error, never a silent
    /// fallback to default credential discovery.
    pub fn from_env() -> Option<Self> {
        let mut options = HashMap::new();
        options.insert("aws_access_key_id".into(), env("AWS_ACCESS_KEY_ID")?);
        options.insert(
            "aws_secret_access_key".into(),
            env("AWS_SECRET_ACCESS_KEY")?,
        );
        options.insert("aws_endpoint".into(), env("AWS_ENDPOINT_URL")?);
        options.insert(
            "aws_region".into(),
            env("AWS_DEFAULT_REGION").unwrap_or_else(|| "auto".into()),
        );
        options.insert("aws_virtual_hosted_style_request".into(), "false".into());
        let bucket = env("AWS_S3_BUCKET_NAME")?;
        Some(Self { bucket, options })
    }

    /// The `object_store` option map for this source.
    pub fn options(&self) -> &HashMap<String, String> {
        &self.options
    }

    /// `s3://<bucket>/<prefix>` for a given prefix (no leading/trailing slash
    /// normalization beyond a single join — callers own their own prefix
    /// shape, same as `VersionedGraph::s3`).
    pub fn uri(&self, prefix: &str) -> String {
        format!("s3://{}/{}", self.bucket, prefix.trim_matches('/'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_strips_wrapping_double_quotes() {
        // SAFETY: only this test uses the key, and std's env functions lock against
        // each other; no test here calls C-level getenv.
        unsafe { std::env::set_var("LGH_ENV_TEST_QUOTED", "\"abc123\"") };
        assert_eq!(env("LGH_ENV_TEST_QUOTED").as_deref(), Some("abc123"));
        // SAFETY: same argument as for the `set_var` above.
        unsafe { std::env::remove_var("LGH_ENV_TEST_QUOTED") };
    }

    #[test]
    fn env_treats_empty_as_absent() {
        // SAFETY: only this test uses the key, and std's env functions lock against
        // each other; no test here calls C-level getenv.
        unsafe { std::env::set_var("LGH_ENV_TEST_EMPTY", "") };
        assert_eq!(env("LGH_ENV_TEST_EMPTY"), None);
        // SAFETY: same argument as for the `set_var` above.
        unsafe { std::env::remove_var("LGH_ENV_TEST_EMPTY") };
    }

    #[test]
    fn env_missing_key_is_none() {
        assert_eq!(env("LGH_ENV_TEST_DOES_NOT_EXIST_XYZ"), None);
    }

    /// A genuine falsifier: actually calls `from_env`, over a real required
    /// key temporarily removed. The prior version of this test never called
    /// `from_env` at all (it asserted `env()` on a key nothing sets) and so
    /// could not fail on any input — caught by this repo's own falsifiability
    /// rule during a 5+3 hardening council on this crate (2026-08-17).
    /// Restores the original value (or its absence) afterward so a real
    /// deployment's credentials are never left removed for this test process.
    #[test]
    fn from_env_is_none_when_a_required_var_is_missing() {
        const KEY: &str = "AWS_ACCESS_KEY_ID";
        let original = std::env::var(KEY).ok();

        // SAFETY: nextest's one-process-per-test isolation makes mutating a
        // real `AWS_*` var sound for the duration of this test; the value is
        // restored (or left removed, matching the original state) before the
        // process is reused for anything else.
        unsafe { std::env::remove_var(KEY) };
        let result = HydrationSource::from_env();

        match original {
            // SAFETY: restores the key under the same nextest process isolation as above.
            Some(v) => unsafe { std::env::set_var(KEY, v) },
            // SAFETY: same nextest process isolation as above.
            None => unsafe { std::env::remove_var(KEY) },
        }

        assert!(
            result.is_none(),
            "from_env() must be None when a required var is missing, got {result:?}"
        );
    }

    #[test]
    fn uri_joins_bucket_and_prefix_without_double_slashes() {
        let src = HydrationSource {
            bucket: "my-bucket".into(),
            options: HashMap::new(),
        };
        assert_eq!(src.uri("/OSM/berlin/"), "s3://my-bucket/OSM/berlin");
        assert_eq!(src.uri("OSM/berlin"), "s3://my-bucket/OSM/berlin");
    }
}
