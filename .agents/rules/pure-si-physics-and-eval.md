---
description: Ironclad pure-SI physical modeling, automated optimizer provenance, strict Gate-0 alignment, and ISMIR26 multi-modal evaluation rules.
---

# Pure-SI Physics, Automated Calibration & Evaluation Rules

These rules are **mechanically enforced** by `architecture_contracts` tests and `verifier` audits. No agent may bypass them for convenience.

## 1. Zero Non-SI Fudge Knobs (Mechanically Enforced Ratchet)
- Every physical calibration parameter in `*_PARAM_SPECS` / `*_PARAM_BOUNDS` MUST be a **genuine physical quantity with an explicit SI unit suffix** (`_m`, `_mm`, `_um`, `_m2`, `_m3`, `_kg`, `_kg_m`, `_kg_m2`, `_kg_m3`, `_n`, `_n_m`, `_n_s_m`, `_pa`, `_gpa`, `_hz`, `_rad_s`, `_s`, `_ms`, `_us`, `_s_inv`, `_m_s`, `_m_s2`, `_rad`, `_k`, `_j`) OR a **canonical dimensionless physical material constant** (`_eta` loss factor, `_mu` friction coefficient, `_nu` Poisson ratio, `_zeta` damping ratio, `_q` quality factor, `_p` Hertzian contact exponent strictly in `[1.3, 3.5]`).
- **STRICTLY BANNED in any new or refactored instrument** (enforced by `architecture_contracts` test failure):
  - `*_efficiency`, `*_gain`, `*_scale`, `*_mult`, `*_boost`, `*_weight`, `*_mix` (the sole permitted room mix control is the VST3 macro `body.room_mix`), `*_exp`, `*_slope`, `*_floor`, `*_bias`, `*_taper`, `*_gamma`, `*_curve`, `*_power`.
  - Hardcoded post-hoc magic gain/mix fudge constants (`HALL_WET_SCALE_MULT`, per-band EQ multipliers like `golden_z`, `air_taper`, `f2_rad_efficiency`, `f3_rad_efficiency`, `bridge_hill_gain`, `shell.wall_rad_gain`) substituting for unmodeled physical substructures.
- **Model the missing physical substructure instead of faking a multiplier**:
  - Violin/Cello Bridge Hill -> coupled **2-DOF elastic maple bridge mass-spring substructure** (`m_b, I_b, k_rock, k_vert`) + afterlength/tailpiece + finite-width viscoelastic finger compliance (`K_finger, R_finger`) + `4×` high-string substepping (`{2, 2, 4, 4}`).
  - Marimba partial balance -> **3D arch-undercut bar geometry** (`L, w, h_center, h_end, undercut_len`) + analytical `ka` acoustic dipole radiation & resonator mouth aperture impedance.
  - Guzheng / Pipa -> physical **movable bridge (`雁柱`) 2-DOF compliance + left-hand behind-bridge string tension modulation (`ΔT`)**, **raised bamboo fret (`相/品`) unilateral barrier (`UnilateralBarrierBedSav`)**, and live viscoelastic plectrum/nail (`义甲`) contact.

## 2. Zero Hand-Edited Calibration Presets (Mandatory Optimizer Provenance)
- All calibrated `data/presets/*_calibrated.json` files MUST be produced by `crates/amphion-eval/examples/calibrate_sota.rs` (automated Stage-1 CMA-ES/gradient optimization + Stage-2 passive vibroacoustic BPTT) and MUST embed a `calibration_provenance` JSON block written by `calibrate_sota` (`optimizer`, `git_rev`, `dataset_sha256`, `loss_before`, `loss_after`, `evaluations`, `timestamp_utc`).
- **STRICTLY FORBIDDEN**: Writing ad-hoc `/tmp` grid scripts and hand-typing 2-digit round numbers directly into `data/presets/*_calibrated.json`. If `calibrate_sota` is missing a physical loss term (e.g., HPSS attack transient loss or `f/f0` overtone loss), **fix `calibrate_sota` itself** so every instrument benefits.

## 3. Strict Gate-0 MIDI/Audio Alignment Before ANY Physics Calibration
- **Never spend compute calibrating physics against a broken, pitch-wrong, or rhythm-warped MIDI!**
- Tier-1 data (preferred): natively paired WAV + MIDI datasets (`SMD`, `URMP`, `migu-review-20261217`, `GuitarSet`, `ENST-Drums`).
- Tier-2 data: exact published Urtext MIDI/MusicXML score aligned via note-level DTW to a clean unedited solo acoustic recording.
- Hard Gate-0 thresholds required BEFORE calibration begins:
  - Pitched onset recall `M2A >= 0.90` AND `A2M >= 0.90` (within 65 ms)
  - Monophonic median F0 error `<= 25 cents` and frame chroma cosine `>= 0.90`
  - Global cross-correlation lag `|lag| <= 8 ms`
  - Zero unintended `2:1` limping inter-onset rhythm distortion and zero missing phrase tails.

## 4. ISMIR 2026 Multi-Faceted Evaluation & Mandatory 3-Way Blind Audit
- Global averaged `MR-STFT` / `10-Band` alone suffers from the **L1 over-smoothing trap** (rewarding killed 15–40 ms overtone transients like Marimba's `4×/10×` rosewood chime).
- Every instrument evaluation (`audit_instrument.py` v3) MUST include:
  1. **HPSS Dual-Track Separation** (independent Percussive/Attack error vs Harmonic/Sustain error, hard gate `ATTACK_TRANSIENT_DEFICIT`).
  2. **`f/f0` Normalized Attack-Window (`-5..+80 ms`) Partial Ratio & Decay Waterfall** (hard gate `OVERTONE_CHIME_DEFICIT`).
  3. **2D Modulation Power Spectrum (MPS / JTFS)** distance (capturing vibrato, bow rosin grain, pipa lunzhi, inter-note rhythmic smoothness).
  4. **Perceptual Embedding Similarity** (CLAP/MERT when available) + **4 non-scalar visual diagnostic panels**.
- **Mandatory 3-Way Blind Listening**: Verifiers MUST listen not only to `Master vs Amphion`, but ALSO to **`Master vs Best External SOTA`** (e.g. `Bilbao BarModel`, `STK`, `Artifastring`, `Unsampled`, `GOOD Erhu`) plus zoomed `2–4s` isolated attack passages (`<= 2` audio files per turn). Any clear quality aspect where Amphion loses to an external baseline MUST be reported as a blocking gap or explicit rejection.
