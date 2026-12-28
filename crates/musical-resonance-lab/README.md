# musical-resonance-lab

Standalone, zero-dependency Rust lab for an inspectable bowed-string physical
surrogate, a causal cochlear-style filter-bank observation baseline, and a
replayable motor-prediction loop. Standalone `[workspace]`; does not alter the
root workspace `Cargo.toml`.

## Provenance and mechanism labels

- Crosswalk fixture (`fixtures/crosswalk.tsv`, `fixtures/crosswalk_meta.json`): **DERIVED**
  from **EXTERNALLY SUPPLIED** public qualia fixtures (219-state MERGED records and
  OTHER_DIMS calibration anchors). Join uses explicit `neighbors` against only the
  12 records with non-empty `calibration_songs`: 57 unique directed links, 51
  distinct source states, all 12 anchors, 168 unlinked MERGED states. The 12 anchor
  IDs do not overlap the 219 MERGED IDs. Calibration songs are metadata only; no
  commercial audio is stored. Qualia coordinate schemas (PCS 17 named axes vs the
  DTO 17 dims) are kept separate and never joined by array position.
- String mechanics: **DERIVED** 24-mode modal surrogate (semi-implicit Euler) with
  bridge force and bow-point velocity observables; fundamental tuning verified on
  free decay within 0.5 Hz of the inharmonicity-adjusted 220.02 Hz target.
- Rosin contact thermal/shear state: **HYPOTHESIZED** memory mechanism, held in its
  own state separate from string, body, room and observer states.
- Learning results: **MEASURED** on synthetic public development strokes only.
  Not blind validation and not physical-instrument validation.
- Quality proxy: **DERIVED** acoustic descriptors (low/mid/high energy shares and
  log RMS), never an inference of human feeling. Sensory prediction error and
  quality-proxy distance are reported separately.
- External CoNNear / IHC-ANF models: **REFUSED** for now. Adapters remain isolated
  until units, sample rates, lookahead and provenance are independently verified.

## Subsystem state ownership

`RosinContact`, `BowedString`, `ResonantBody`, `RoomPath` and `AuditoryObserver`
each implement `snapshot`, `restore` and `reset` independently. The digital
playback tap and microphone-room observation paths carry distinct
`PathProvenance` labels. The observer exposes center frequencies, raw band
energies, pre-rectification complex response (`complex_re`/`complex_im`),
envelope, onset, slow adaptation state, valid-channel mask (ring-down settling),
fixed `level_reference = 1.0` and explicit sample timestamps. Raw features are
never gain-normalized by adaptation state.

## Running

Toolchain pin: Rust 1.100.1.

```sh
# Unit + integration tests and lints
cargo +1.100.1 test --manifest-path Cargo.toml --locked
cargo +1.100.1 test --release --manifest-path Cargo.toml --locked
cargo +1.100.1 clippy --manifest-path Cargo.toml --all-targets --locked -- -D warnings
cargo +1.100.1 fmt --manifest-path Cargo.toml -- --check

# Evidence summary, WAV audio and trace CSVs (audio goes outside git source history)
cargo +1.100.1 run --release --manifest-path Cargo.toml --bin musica_evidence -- /tmp/musica_out

# Offline noncausal MP3 glide probe (Python numpy/scipy + ffmpeg libmp3lame)
python3 scripts/run_mp3_probe.py
```

## Headline measured results (`results/musica_summary.json`)

- 2x2 memory cross with controlled initial string/body state:
  - Prior friction history (warm vs cold rosin, observer reset): non-zero target
    band-energy difference (L1 = 0.001556), warm rosin excess temperature 3.217.
  - Observer carried vs reset on warm context: early 0-50 ms band-energy L1
    difference 0.000118 and slow adaptation-state L1 difference 0.2263 at target
    end, while tail band-energy L1 difference after linear filter ring-down
    converges to ~2e-8 (explicit ring-down control). For the silent cold
    precursor, carried and reset observers are identical by construction.
  - Identical-input/identical-state repeat PCM hash matches; byte-identical
    target PCM is produced after two different precursors when mechanical state
    is reset, and target observer traces differ under carried vs reset observer.
- Replayable next-block prediction (240-sample / 5 ms horizon; comparison over
  matching `[t, t+240)` interval; rollback checkpoint restores bit-identical
  continuation):
  - Tail relative RMSE: TrueFeedback 0.105 < OpenLoop 0.177 and Frozen 0.181;
    ShuffledFeedback degrades to 1.011; ResetMemory 0.537.
  - Mean quality-proxy distance stays ~1.13-1.15 across modes (including the
    worst sensory predictor), and output RMS ratios stay within 0.982-1.004.
- Allocation-free hot block (`process_dsp_block`): 0 heap allocations measured.
  128-sample block warm p50 ~28 us (deadline 2.67 ms); 256-sample block warm p50
  ~57 us (deadline 5.33 ms). Full state snapshot is 34,632 bytes (room delay line
  dominates at 32,784 bytes).
- Unavoidable ambiguity (**REFUSED** attribution): envelopes alone cannot separate
  normal-force/bow-speed changes from prior rosin thermal-shear history.
- MP3 probe (`results/mp3_probe_summary.json`): offline noncausal cross-spectral
  analysis of the synthetic two-glide fixture against its quantized PCM16
  reference, using one shared headroom gain (peak 2.493 -> 0.5) so no samples clip.
  Dry MP3 transfer H=Y/X stays within 0.65% of unity (negative control). Both dry
  and resonant MP3 spectra peak near 1365 Hz from vibrato dwell, with resonant
  peak-over-median contrast 2.481-2.486 vs 1.309-1.312 for dry. Phase-slope extrema seen during
  an earlier clipped-input run disappeared after headroom correction; we do not
  claim exact reference amplitude reproduction or codec-invariant phase slopes.
