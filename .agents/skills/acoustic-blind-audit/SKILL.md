---
name: acoustic-blind-audit
description: >-
  Run a rigorous, blind, anti-overfitting acoustic and code audit on Amphion instruments,
  MIDI scores, or upstream SOTA baselines. Use whenever verifying instrument synthesis quality,
  checking Gate-0 score alignment, auditing baseline drivers for sandbagging, or reviewing
  renders before merging to main.
---

# Acoustic Blind Audit Runbook

Follow this exact order without skipping steps. Do not read subjective praise from authors or coordinators before completing Steps 1–3.

## Step 1 — Code, Physics & Baseline Integrity (Full Reads Only)
1. Read every modified/added Rust instrument file and baseline driver **in full** (never `head -n 30`).
2. **Audit for toy approximations & outdated textbook shortcuts (hard reject if quality-degrading)**: Reject any crude simplification, dimensionless hack exponent, fake noise jitter, flattened proxy body, or outdated textbook fallback that degrades acoustic realism vs modern physical-modeling SOTA and `master.wav`. Verify SI physical grounding and clean sharing via `phs/` and family chassis.
3. Check for **Gate-G3 energy-conservation cheating, `phs/` bypasses, and raw preset bounds**:
   - Verify `external_work_j` and `dissipated_j` are accumulated from actual physical port/dissipation equations, never back-solved from `ΔE`, and no subsystem energy (e.g. damper SAV) is omitted from `EnergyLedger`.
   - Verify raw `data/presets/*.json` values on disk strictly satisfy `PARAM_SPECS` bounds BEFORE any sanitization (reject OOB values, unknown keys, or NaNs).
   - Flag any Layer 2.5 bypass of `phs/` (hand-rolled r-SAV duplicating `phs/`, external `.steps_executed` mutation, or heap allocations in `apply_physical_params`).
4. Check for **baseline sandbagging**: verify unmodified upstream source, monotonic tuning/lip tables, realistic simulation sample rate, smooth attack/legato drivers, and zero `vn**2.6`-style silent-range distortion.
5. Confirm `audit/gate0_alignment.json` has `"verdict": "PASS"` (`0` overlapping same-pitch note-ons, accurate timing/chroma/F0).
6. Run `CARGO_TARGET_DIR=/home/lyk/code/amphion/target CARGO_BUILD_JOBS=3 RAYON_NUM_THREADS=3 nice -n 15 cargo clippy --workspace --all-targets -- -D warnings` and relevant verification tests; measure single-core CPU RTF (`RAYON_NUM_THREADS=1`, must be `< 1.0x`, target `< 0.35–0.50x` for CPU-rendered paths); run GPU parity/latency tests isolated under `flock /tmp/amphion_gpu.lock` (`gpu_p999_ms < 2.667 ms`, multi-instance batching `< 1.5 ms`, non-duplicate per-instrument parity probes).

## Step 2 — Anti-Overfitting Automated Hard-Fail Gate (`audit_instrument.py` v2 — Wet AND Pure Dry)
Run BOTH default studio wet AND pure dry (`--dry` / `room_mix == 0.0`, verifying `wave_j == 0.0`, zero reverb leak, and strictly monotonic rest-tail decay with zero phantom r-SAV rebounds):
```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 15 \
  benchmarks/.venv/bin/python scripts/audit_instrument.py <inst_dir> --only-candidate <wav>
```
If Stage-2 BPTT is enabled, also verify `--verify-fd` (`max_rel_err < 1e-5`) and ablation against `--no-bptt`.
Inspect `<inst_dir>/audit/<stem>_full_metrics.json`:
- Verify `"hard_pass": true` and `"hard_failures": []` on BOTH wet and pure dry.
- Hard-blocking checks enforced automatically:
  1. `LOUDNESS_MISMATCH`: `|cand_lufs - ref_lufs| <= 0.5 LUFS` and `true_peak_dbtp <= -0.5 dBTP`.
  2. `NARROWBAND_COMB_SPIKE`: log-grid `100–2500 Hz` narrowband spike `<= +8.0 dB`, peak-to-valley `<= 14.0 dB`, plus percussion `30–180 ms` tail peak-to-median `<= +3.5 dB` (catches stainless-steel basin ringing).
  3. `LOCAL_GLITCH_WINDOW`: 1.0 s sliding window Top-3 `[W1..W3]` free of buzzers, spurious rest hums, or HNR collapses.
  4. `HIGH_REGISTER_COLLAPSE`: upper-third register stability matches lower register.
  5. `DYNAMICS_FLAT` (`phrase_dr_diff >= -3.0 dB`, `note_loudness_corr >= 0.60`), `ENVELOPE_MISMATCH` (`env_r >= 0.72`), and `ATTACK_RISE_TIME` (`0.4x–2.5x`).
- **Gate-0 ceiling verification**: If an author claims a hard failure reflects an unreachable `score.mid`/metric ceiling, independently verify via oracle or strictly pitch-matched note subsets AND blind-listen to matched passages — never hack `score.mid`, and never waive fixable physical/timbre defects.
- **If `"hard_pass"` is `false` without an independently verified Gate-0 ceiling, REJECT IMMEDIATELY** with the exact failing metrics and root cause.

## Step 3 — Anti-Eviction Single-Pair Blind Listening & Visual Diff
1. Open `<inst_dir>/audit/visual_diff_<stem>.png` via `read_file` (`ImageOptions`, `medium` or `high`): inspect Panel 4 (`[W1..W3]` yellow glitch boxes & horizontal ringing stripes), Panel 5a (LTAS smoothness vs narrow spikes), and Panel 6b (dynamic phrase envelope & F0 tracking).
2. Listen via `read_file` (`AudioOptions`) using **strictly at most 2 WAVs per turn** (`master.wav` + `candidate.wav` ONLY — never 4+ WAVs in one turn, to avoid silent context eviction):
   - Turn A: `0–12000 ms` (`master.wav` vs `candidate.wav`)
   - Turn B: `12000 ms–end` (`master.wav` vs `candidate.wav`)
   - Turn C (if any `[W1..W3]` flagged or audible suspect): `[t_start - 2s, t_end + 2s]` zoomed pair.

## Step 4 — Supreme Ear-Parity Gate, Adversarial Report & Verdict
- **`hard_pass: true` is NECESSARY, never SUFFICIENT**: If blind listening vs `master.wav` reveals an unmistakable timbre, punch, weight, sustain, or articulation mismatch — e.g., core body/crack band holes `> ±5 dB`, spectral centroid error `> ±30%`, detached/papery buzz, choked `note_off` sustain, disabled dual-layer contact core (`core_stiffness_k == 0.0`), sterile no-rosin electronic tone, or CPU single-core `RTF > 1.0x` on a CPU-rendered path — **ISSUE `REJECTED`**, never downgrade it to a non-blocking gap.
- Before stating `APPROVED` or `REJECTED`, explicitly list **at least 2 concrete audible or visual gaps vs `master.wav`** (even when approving).
- Never use hyperbolic endorsements (`"GOLD STANDARD"`, `"genuinely extraordinary"`).
- Never silently drop a discovered defect when another agent posts; always post every verified finding to the board.
