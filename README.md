# Amphion

Clean-room Rust 2024 physical-modeling synthesis workspace (`#![forbid(unsafe_code)]`, `wasm32` / WebGPU ready).

## Crates
- `crates/amphion-core` — SIMD math, `phs/` narrow waist, shared family chassis, and declarative instruments.
- `crates/amphion-gpu` — CubeCL/WebGPU coprocessor and shared scheduler.
- `crates/amphion-eval` — calibration, oracle checks, and audio metrics.
- `crates/amphion-vst3` — VST3 plugin host integration.
- `crates/amphion-cli` — CLI: `amphion schema | render | render-midi`.

## Checks
```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --target wasm32-unknown-unknown -p amphion-core
cargo check --target wasm32-unknown-unknown -p amphion-gpu --no-default-features --features webgpu
```
