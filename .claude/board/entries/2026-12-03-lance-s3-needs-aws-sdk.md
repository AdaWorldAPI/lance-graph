# Lance `s3://` URIs need `aws-sdk`; it compiles again and stays off by default (2026-12-03)

**Status:** MEASURED, debug build. Test `crates/lance-graph/tests/soa_verbatim.rs`.

- lance-io registers its `s3` provider only under its `aws` feature (14.0.2 and 15.0.0, `providers.rs`). The workspace comment saying S3 was unaffected was wrong for Lance dataset URIs; it was true only for code that drives `object_store` directly (hydrate). Both `Cargo.toml` comments are corrected.
- `--features lance-graph/aws-sdk` compiles on lance 15 (`aws-smithy-json 0.65.1` / `aws-smithy-types 1.9.5`); the 0.63.0 breakage no longer reproduces. The feature stays off by default.
- With the feature, `a_slab_is_written_verbatim_to_s3_too` writes to Tigris and passes. Without it, `without_aws_sdk_lance_refuses_s3_uris` asserts the provider-lookup refusal.

OPEN: in this container the `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` pair is rejected by Tigris (`403 SignatureDoesNotMatch`, also with plain `curl --aws-sigv4`); the `*2` pair succeeds. Which pair is current is a deployment question.
