# Amphion

Clean-room Rust 2024 physical-modeling synthesis workspace (`#![forbid(unsafe_code)]`, `wasm32` / WebGPU ready).

## Crates
- `crates/amphion-core` — SIMD math, `phs/` narrow waist, shared family chassis, and declarative instruments.
- `crates/amphion-gpu` — CubeCL/WebGPU coprocessor and shared scheduler.
- `crates/amphion-eval` — calibration, oracle checks, and audio metrics.
- `crates/amphion-vst3` — VST3 plugin host integration.
- `crates/amphion-cli` — CLI: `amphion schema | render | render-midi`.

## Reproduce the erhu performance

The [Creek session / 溪桥暮归复现说明](scripts/erhu_creek/README.md) includes the original score, 1 kHz bow and finger controls, physical parameters, offline renderers and WAV checks. Run from a full clone with Python 3.12 and Cargo.

```sh
python -m pip install -r scripts/erhu_creek/requirements.txt
python scripts/erhu_creek/render.py
```

Open `target/erhu-creek/reference-long-soft/index.html` for the V6.2 long-bow solo. Add `--take v61 v62 legato long-soft midi` to compare the expressive takes with the historical MIDI baseline.

## Checks
```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --target wasm32-unknown-unknown -p amphion-core
cargo check --target wasm32-unknown-unknown -p amphion-gpu --no-default-features --features webgpu
```
