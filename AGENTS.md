# Amphion

Pre-1.0 clean-room physical-modeling synthesis workspace (zero legacy shims, zero toy curve hacks, SI-grounded parameters, close-mic studio default with explicit `body.room_mix`).
- Build on `phs/` narrow waist and shared family chassis; keep `<= 256`-mode 2-way coupled instruments `CpuSimdNative` (`RTF < 0.50x`, zero GPU shadow).
- Target `master.wav` concert realism directly using **JASA / DAFx publication-grade peer-reviewed physical modeling** (`±0.5 LUFS`, `<= -0.5 dBTP`): ZERO self-invented heuristic envelopes (`g(u)`), ZERO kinematic proxies masquerading as contact/friction mechanics, ZERO undocumented hardcoded physical constants (expose SI material/geometry parameters), and ONE maximally accelerated backend per GPU workload (zero duplicate CPU fallback mirrors).
- Enforce cross-instrument SOTA parity (zero generation gaps: shared 3D retarded multi-mic `phs::radiation`, true 2D curved-surface DEQ-SAV contact exciters, mass-normalized continuum-verified SAV, strictly feed-forward room reverb, native 48 kHz calibration — see `docs/architecture/physical_modeling_invariants.md`).
- Gate anti-sawtooth, anti-buzz, decay-monotonicity, and stereo hygiene via `cargo test -p amphion-eval --test signal_hygiene` and `scripts/audit_instrument.py` v4 hard gates.
- Verify with `cargo clippy --workspace --all-targets -- -D warnings`, `wasm32-unknown-unknown` builds, and `workspace_invariants` / `architecture_contracts` tests.
- Host caps: `CARGO_TARGET_DIR=/home/lyk/code/amphion/target CARGO_BUILD_JOBS=3 RAYON_NUM_THREADS=3 OMP_NUM_THREADS=2 nice -n 15`; wrap GPU commands in `flock /tmp/amphion_gpu.lock`.
