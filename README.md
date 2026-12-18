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
- `amphion analyze --wav output.wav` reports signal, Welch ERB-spectrum, transient, and decay metrics. Use `--reference reference.wav` for an ERB-envelope comparison and `--out report.json` to save JSON.
- `amphion evaluate` produces deterministic metrics for velocity continuity, repeated-note diversity, piano decay curvature, gong spectral bloom, and sample-rate adaptation.

The naive-waveguide backend is a 32-voice, first-generation Karplus–Strong reference renderer with fractional delay, damping, sustain pedal handling, and stereo panning.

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
