# Amphion

Pre-1.0 clean-room physical-modeling synthesis workspace (zero legacy shims, zero toy curve hacks, SI-grounded parameters, close-mic studio default with explicit `body.room_mix`).
- Build on `phs/` narrow waist and shared family chassis; keep `<= 256`-mode 2-way coupled instruments `CpuSimdNative` (`RTF < 0.50x`, zero GPU shadow).
- Target `master.wav` concert realism directly using peer-reviewed physical modeling; `±0.5 LUFS`, `<= -0.5 dBTP`.
- Verify with `cargo clippy --workspace --all-targets -- -D warnings`, `wasm32-unknown-unknown` builds, and `workspace_invariants` / `architecture_contracts` tests.
- Host caps: `CARGO_TARGET_DIR=/home/lyk/code/amphion/target CARGO_BUILD_JOBS=3 RAYON_NUM_THREADS=3 OMP_NUM_THREADS=2 nice -n 15`; wrap GPU commands in `flock /tmp/amphion_gpu.lock`.
