---
description: Amphion 5-crate unified multiphysics architecture, anti-cheating acoustics, and release invariants.
---

# Amphion Workspace Rules

## Architecture & Single Fastest Path
- Keep the workspace strictly to 5 stratified crates: `amphion-gpu` (Layer 1 GPU), `amphion-core` (Layer 1 SIMD + Layer 2 closed 4-primitive `phs/` narrow waist + Layer 3 declarative instruments), `amphion-eval`, `amphion-cli`, and `amphion-vst3`. Never re-introduce standalone per-instrument crates (such as legacy `amphion-piano`).
- Do not maintain duplicate runtime SIMD fallback mirrors for GPU-accelerated resonators; choose one maximally accelerated backend per workload (CubeCL GPU for high-mode parallel bodies/shells, SIMD for serial 1D waveguides/junctions/exciters).
- Keep all `crates/` 100% clean-room Rust 2024 (`#![forbid(unsafe_code)]`, zero hand-written `.wgsl`/`.cu`, zero embedded audio samples, zero static post-EQ, zero `Archetype` branches inside `phs/`).
- `EnergyLedger` must integrate genuine physical state energy, dissipation, and port work — never algebraically back-solve `external_work_j = ΔE + dissipated_j` to pass passivity gates.

## Acoustic Quality & Anti-Sandbagging
- Target `master.wav` concert realism directly; never declare victory merely by beating weak or misconfigured baselines.
- Upstream SOTA baselines under `benchmarks/` must execute unmodified upstream author code at fair, non-sandbagged settings (valid tuning tables, realistic sample rates `>= 16–48 kHz`, smooth articulation drivers).
- Default VST3 direct output must be clean, close-mic studio presence with an explicit controllable `room_mix` macro — never mask timbre flaws under heavy reverb.
- Every exported `amphion_*_sota.wav` must match `master.wav` integrated loudness within `±0.5 LUFS` (`true_peak <= -0.5 dBTP`).

## Verification, WIP Isolation & Git Hygiene
- All instrument renders, scores, baselines, and refactors require independent `verifier` sign-off (using the `acoustic-blind-audit` skill) before merging to `main` or removing `[UNVERIFIED WIP]` status.
- Run heavy builds with `CARGO_TARGET_DIR=/home/lyk/code/amphion/target CARGO_BUILD_JOBS=3 RAYON_NUM_THREADS=3 OMP_NUM_THREADS=2 nice -n 15`, and wrap every GPU compute command in `flock /tmp/amphion_gpu.lock`.
- Keep large regeneratable audio (`*.wav`, `*.mp3`) and audit PNGs (`benchmarks/**/audit/*.png`) gitignored; push verified merges to `origin/main` promptly.
