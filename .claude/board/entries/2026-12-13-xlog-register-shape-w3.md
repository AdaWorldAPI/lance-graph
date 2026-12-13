# XLOG register shape, W3: xlog-runtime node kinds from compiler facts

**Status:** MEASURED (this PR).

rust-analyzer facts over xlog `0e36e3d` (99.2% of 16,659 bodies lowered, no CUDA needed) map each of
`xlog-runtime`'s RIR node kinds to its own physics: 84–97% of what each kind reaches is CUDA. Joined
with the census refusals, W4 starts with n-ary relations and computed columns. Probe:
`.claude/probes/2026-12-13-xlog-runtime-node-map/`.
