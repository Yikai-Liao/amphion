# Amphion

Amphion is a physically modeled musical instrument engine and a set of tools for rendering, analysis, and plugin use. Its name comes from Amphion of Greek mythology, whose music was said to move stones into place. The name reflects an instrument engine built from interacting physical components.

## Physical synthesis

The unified Port-Hamiltonian and Discrete-Gradient engine models four instrument archetypes: ConcertPiano, BowedCello, BronzeGong, and SnareMembrane. It evolves instrument state from physical energy, contact, and coupling relationships. The instruments are synthesized from their model parameters without recorded samples or instrument lookup tables.

Sample-rate adaptation supports arbitrary positive host rates. The solver uses adaptive integer oversampling to reach at least 96 kHz internally, exact midpoint tangent pre-warping for modal frequencies, and mode culling near the output Nyquist limit. These measures support stable operation at common and non-standard sample rates.

## Compute architecture

The CPU synthesis spine uses fearless_simd. The optional accelerator is built around direct wgpu-hal access for Vulkan, Metal, and DX12, with WGSL kernels validated through naga. Upload storage uses split Write-Combined buffers, while readback uses HOST_CACHED buffers. The audio-thread path is isolated from resource creation and avoids allocation during block processing. A continuously running CPU path supplies fallback audio when accelerator output misses its deadline.

## Plugin and observability

The Steinberg VST3 3.7+ plugin is packaged through a C ABI boundary. Its 12 normalized MacroParams form a compact control manifold. Parameter identities use deterministic FNV-1a ParamIDs, and plugin state is stored as UTF-8 JSON through IBStream.

BlockTelemetryFrame and PhysicsProbe provide Day-0 observability for active modes, energy, nonlinear solver behavior, output peaks, and accelerator timing and deadline status. The core API exposes these diagnostics to the CLI and plugin integration.

## Command-line tools

The `amphion` executable provides four commands.

- `amphion schema` prints the patch JSON Schema and parameter metadata.
- `amphion render --midi input.mid --out output.wav` renders a Standard MIDI File. Choose an instrument with `--archetype concert_piano|bowed_cello|bronze_gong|snare_membrane|ensemble`. Choose `--backend auto|simd|gpu|gpu-async|naive-waveguide`. Optional settings include `--sample-rate`, `--max-seconds`, `--tail-seconds`, `--target-lufs`, `--patch`, and `--telemetry`.
- `amphion analyze --wav output.wav` reports signal, artifact, tuning, transient, and decay metrics. Add `--midi input.mid` for scored onset recall, velocity tracking, frame-aligned chroma, and per-note harmonic evolution. Add `--reference reference.wav` for time-aligned chroma, multi-resolution STFT, and ERB distances. Both options can be combined. Use `--out report.json` to save JSON.
- `amphion evaluate` produces deterministic metrics for velocity continuity, energy-gated repeated-note diversity, scored piano and cello notes and chords, piano decay curvature, gong spectral bloom, and sample-rate adaptation. It also measures the waveguide baseline against the repeated-note score. Use `--out report.json` to save the results.

The naive-waveguide backend is a 32-voice, first-generation Karplus–Strong reference renderer with damping, sustain pedal handling, and stereo panning. Its excitation uses deterministic xorshift64 noise, a pick-position comb, circular velocity-dependent lowpass smoothing, DC removal, and RMS normalization. Same-key re-plucks replace the previous excitation and advance its random state. A fractional allpass compensates the two-point loop filter's half-sample phase delay. Regression tests verify tuning within two cents for C2, C3, C4, A4, and C6 at 44.1, 48, and 96 kHz.

## Time-aligned objective evaluation

```sh
amphion render --midi input.mid --backend naive-waveguide --out baseline.wav
amphion analyze --wav baseline.wav --midi input.mid --reference reference.wav --out metrics.json
amphion evaluate --out evaluation.json
```

Candidate audio, MIDI, and reference audio share time zero. Reference WAVs at a different sample rate are converted to the candidate rate using a windowed-sinc lowpass with anti-alias filtering. A deterministic regression test verifies at least 40 dB rejection of a 19 kHz tone when downsampling 48 kHz audio to 24 kHz. Align recordings externally when needed. The engine performs no time warping, onset shifting, loudness fitting, or per-frame mean subtraction. Missing audio is zero-padded and still contributes to comparisons. WAV input must contain finite PCM and have a positive sample rate.

The JSON separates complementary measurements.

| JSON field | Measurement and interpretation |
| --- | --- |
| `onsets` | Every positive-velocity NoteOn is checked against a preceding window and post-onset windows within 100 ms, bounded by the next distinct onset. Simultaneous chord notes are checked separately. Both harmonic-band energy growth above 15% of the preceding energy and positive broadband spectral flux above 10% of preceding broadband energy are required, with a fixed mean-square floor of 1e-9, or -90 dBFS. Windows shorten for fast passages. Reports recall, misses, and per-note evidence. |
| `onsets.velocity_to_onset_rank_correlation` | Spearman correlation of MIDI velocity with the positive local harmonic-energy jump, using average ranks for ties. Undefined correlations, including a constant-velocity score, are JSON `null`. |
| `pitch_fidelity` | Chroma from interpolated spectral peaks on a 50 ms hop, compared on the same timeline against reference chroma and active MIDI notes. MIDI note lifetimes include sustain and same-key re-strikes. Silent candidate frames score zero against active reference/score frames. Simultaneous silence is excluded. When both comparisons exist, the headline similarity uses the reference and retains the separate score result. |
| `pitch_fidelity.pitch_cent_error_p90` | The 90th percentile absolute cents error against scored fundamentals within an 80-cent search range. Without MIDI, observed peaks are compared with the nearest 12-TET pitch at A4 = 440 Hz. The tuning gate requires at most 15 cents. The chroma gate requires mean cosine similarity of at least 0.85. Missing tuning observations yield `null`, so also inspect recall and chroma. |
| `mr_stft` | Aligned Hann-windowed spectra at 512, 1024, and 4096 samples, each with a quarter-window hop. Reports mean absolute log-magnitude error in dB and spectral convergence, computed as the magnitude-difference Frobenius norm divided by the reference magnitude norm. A fixed -120 dBFS power floor keeps silence and level differences observable. Lower is better. |
| `erb_mae_db` | Mean absolute error across 24 ERB-spaced bands from 50 Hz to 16 kHz, computed on each aligned 4096-sample frame and averaged. Level differences remain visible. The legacy `erb_envelope_db` field remains a mean-centered whole-record tonal summary and is excluded from this distance. |
| `artifacts` | DC plus sub-20 Hz power relative to audible 20 Hz–18 kHz power, and power at or above 18 kHz, including the exact Nyquist bin, relative to musical 50 Hz–16 kHz power. Both gates require ratios below -30 dB. The ultrasonic measurement is `null` at sample rates of 36 kHz or less. Audibility is reported separately. |
| `harmonic_richness_and_centroid_evolution` | Per-note early-to-late centroid ratio, steady harmonic-energy retention, harmonic-to-residual-noise ratio, and count of significant harmonics among the first eight. Notes shorter than 100 ms are marked unmeasurable. A struck tone should lose high-frequency energy over time. A held bowed tone should retain harmonic energy. |
| `repeated_notes` in evaluate | All twelve 10 Hz strikes must pass onset recall before diversity is computed. Maximum absolute normalized correlation is measured over the first 1024 samples at 48 kHz across every pair of strikes. Passing diversity requires 0.10 through 0.94. Failed onset admission produces `null` diversity values. Copied waveforms and dead re-strikes fail independent gates. |

`evaluate.valid` requires repeated-note admission and diversity, audible piano/cello note and chord signals, DC/ultrasonic and tuning gates, and finite legacy measurements. A failed physical synthesizer remains a failed evaluation even when the metrics run successfully. The baseline is reported independently.

These measurements are diagnostics with explicit falsification coverage. They cannot certify perceptual realism or prevent every adversarial construction. Peak chroma contains harmonic pitch classes, which can lower score similarity for overtone-rich sounds. The pitch window is a power of two spanning at least 170 ms, so rapid re-plucks and close low-register partials can blur frequency estimates. Centroid and harmonic measurements of polyphonic audio include neighboring notes. Percussion, pitch bends, and intentionally inharmonic instruments require musical interpretation. Loudness remains an approximate K-weighted readout, and the legacy peak estimate uses sample and midpoint peaks.

The deterministic tests include complete versus eleven-note-omitted arpeggios with identical global pitch sets, truncated recordings, Nyquist contamination, DC and slow sag, 35-cent chord detuning, 20-cent flat tuning, wrong pitch classes, reversed dynamics, copied samples, dead re-strikes, audible varied strikes, harmonic sustain/decay, fast passages, and repaired-waveguide recall and tuning.

## Build and test

The workspace uses Rust 2024. From the repository root, build and test with:

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

The command-line package can be checked independently:

```sh
cargo test -p amphion-cli -- --nocapture
cargo clippy -p amphion-cli --all-targets -- -D warnings
```
