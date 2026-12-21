# Amphion Campaign State (poteto-contract-v2)

- Repository: `https://github.com/Yikai-Liao/amphion` (`main`, rolled back cleanly to `233b249` pre-noise-mask tree)
- Contract: `poteto-contract-v2` (`3d9174a69c23234e311d6b7a51b4aab6ab155168c9cb8815d07778f94c93592c`)
- Concert Piano Baseline (`crates/amphion-piano`, exact `233b249` engine & calibrated spec):
  - Post-`233b249` tribology / noise-mask commits (`0a2510f..58a3ad9`, `tribology.rs`, `noise.html`) rolled back per explicit user instruction.
  - Full 88-key 4,096-mode CubeCL `0.11.4` (`wgpu<wgsl>`) + 156-dim `c=0` Stage-2 BPTT concert grand piano (`#![forbid(unsafe_code)]`, zero hand-written `.cu`/`.wgsl`, `post_eq_bypass = true`, `exported_nuisance_c = [0.0; 12]`).
  - Verified 4-piece 65s SMD 10-band MAE: `4.20 dB` (vs Unsampled Piano `5.64 dB`); unseen 5-note held-out loss `12.4737` (`decay MAE = 4.41 dB`).
  - Multi-vendor GPU parity & latency (`< 2.667 ms` 128-frame budget): Intel RPL-S & NVIDIA RTX 2080 Ti verified within `< 0.05 dB` of `f64` CPU reference.
- Grounded Open-Source SOTA Models (Workspace Core):
  - `BowedCello`, `BronzeGong`, `SnareMembrane`, `Body` (`DiffGFDN` + 256-mode Stage-1 GPU kernel), `target/release/amphion`, `target/release/libamphion_vst3.so`.
- Live ABX Listening App (`us-agent:/opt/amphion-ab-web` -> `https://paperclip.lyk-ai.com/`):
  - Restored exact `233b249` 4-way ABX UI (`index.html`) & original `233b249` `-18.0 LUFS` MP3s (`?r=233b249` cache-bust); removed `noise.html` and noise stems.
