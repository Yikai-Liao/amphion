# Physical-Modeling Invariants & Cross-Instrument Parity

This document is the binding engineering contract for Amphion's physical-modeling
engines, calibration pipeline, VST3/CLAP multi-out topology, and CI/CD signal-hygiene
gates. It supplements [primitive_proofs_and_error_bounds.md](./primitive_proofs_and_error_bounds.md)
and is mechanically enforced by `crates/amphion-core/tests/workspace_invariants.rs`,
`crates/amphion-eval/tests/signal_hygiene.rs`, and `scripts/audit_instrument.py` (v4).

## 1. Seven Ironclad JASA / DAFx Physical-Modeling Laws

0. **JASA / DAFx Publication-Grade Physical Honesty (Zero Self-Invented Heuristics)**
   - Every exciter, resonator, coupling, and radiation operator MUST derive directly from
     peer-reviewed continuum/discrete mechanics (JASA, DAFx, IEEE TASLP, Acta Acustica,
     POMA, JSV) with explicit SI material and geometry parameters.
   - Forbidden: prescribed unloading envelope curves (`g(u)`), kinematic slip-velocity
     proxies substituting for true tangential friction dynamics, undocumented hardcoded
     physical constants (`CANTILEVER_RES_HZ = 2400.0`, `MIN_BEVEL_SLOPE = 1.25`, etc.),
     dimensionless fudge multipliers, and duplicate CPU fallback mirrors for GPU backends.

1. **Smooth $C^2$ Contact & Finite-Aperture Exciters**
   - Every pluck, hammer, mallet, and bow contact force must obey continuous unloading
     and finite spatial contact width (no 1-sample Heaviside release cliffs, no Dirac
     edge spikes, no un-bandlimited super-Nyquist asperity modulation, and no open-loop
     momentum-decoupled shock impulses written directly to resonator state).
   - Contact exciters own an honest Hamiltonian potential (`hamiltonian_energy_j()`),
     implicit midpoint mobility coupling, and deterministic release termination.

2. **Mass-Normalized Continuum-Verified Nonlinearity & Continuity**
   - Modal nonlinear potentials use exact mass-normalized coordinates ($x_k = q_k / \omega_k$):
     for Kirchhoff–Carrier stretching, $\gamma_k = k_n^2 / \mu$ and
     $\alpha = EA / (2L)$, verified against continuum potential energy and physical
     forte pitch glide — never missing $1/\mu$ factors.
   - Coupled string polarizations share symmetric tension energy (never one-sided
     vertical-vs-horizontal SAV) and couple mode-by-mode ($k \leftrightarrow k$) via
     energy-preserving rotations rather than rank-1 cross-mode velocity scrambling.
   - All inter-subsystem junctions solve simultaneously via `DiracJunction::solve_schur_ports`
     (no post-step `q` kicks or repeated `sync_sav_from_state` accounting patches).
   - `ModalBank::set_pitch_ratio` preserves physical displacement ($x_k = q_k / \omega_k$)
     across pitch-bend steps to eliminate zipper discontinuities.

3. **Constant-Density Vibroacoustics & Retarded 3D Radiation**
   - Replace ad-hoc golden-angle pseudo-random modal continua (`2.399_963_229_7`) and
     unphysical high-frequency `rad_hf` shelf boosts with constant-density 2D orthotropic
     plate/shell eigenmodes (FEM / Rayleigh–Ritz) and measured wood/shell roll-off.
   - Replace 1st/2nd-order `RayleighNearfieldFilter` toy shelves with shared retarded 3D
     surface Rayleigh quadrature (`phs::radiation`, modeled on
     `keyboard/soundboard_fem/radiation.rs` and `chordophones/erhu/radiation.rs`).

4. **Strict Separation of Body Diffusion vs Feed-Forward Room Reverb**
   - Never disguise short (`5–25 ms`) 2-way coupled metallic comb-filter FDNs as room
     reverb inside instrument resonators.
   - Model instrument body acoustics cleanly up to Nyquist, then feed physical multi-mic
     3D radiation into a **strictly feed-forward**, decorrelated, multi-band $T_{60}(f)$
     room FDN (with true-dry `room_mix == 0.0` flushing `wave_j <= 1e-15`).

5. **Full-Band Mode Parity & Signature Substructures**
   - Never truncate horizontal string polarizations far below vertical (`n_horiz == n_vert`),
     and cover `min(0.44 * sr, 16 kHz)` with physical bridge-width `sinc` and
     bridge-inertia low-pass filtering (avoiding hard BLIT/Gibbs truncation brickwalls).
   - Model each instrument's defining mechanical substructures rather than generic
     aliases (e.g., Guzheng movable `雁柱` rocking bridge + left-side non-speaking tail
     segments + 21-string sympathetic halo; Pipa pear-shell back + `相/品` fret geometry;
     Erhu bridge + afterlength).

6. **Native 48 kHz Multi-Piece Calibration & Anti-Goodhart Hygiene**
   - All production calibrations must run at native `calib_sr = 48000 Hz` across
     multi-piece datasets with held-out validation, never coarse `24 kHz` single clips.
   - Loss functions and audits must include stereo decorrelation, sustain periodicity,
     odd/even & `H4+` harmonic hygiene, partial decay ordering, and `0–20 ms` ultrasonic
     attack checks so optimizers cannot satisfy LTAS averages with a buzzy sawtooth wall.
   - Presets with bound-pinned stagnation require physics root-cause diagnosis before
     re-tuning.

## 2. Cross-Repo Capability Parity Matrix

| Capability | Current Reference Implementation | Peer-Reviewed SOTA Anchor | Gap / Parity Status |
| :--- | :--- | :--- | :--- |
| **Retarded 3D multi-mic Rayleigh radiation** | Shared `phs::radiation` (`RayleighMicArray` & `ModalRayleighArray`, `StereoORTF`/`StereoAB`/`StereoXY`/`DeccaTree`/`StudioMultiMic`); `keyboard/soundboard_fem/radiation.rs`; `chordophones/erhu/radiation.rs` | Retarded surface Rayleigh quadrature; multi-mic 3D spacing; Cramer (*JASA* 1993) air state | **Completed in PR B**: `RayleighNearfieldFilter` retired (`0` files); Guzheng, Pipa, ClassicalGuitar, ConcertViolin, BowedCello, Timpani, BronzeGong all run 3D retarded `phs::radiation` |
| **Continuous contact exciters** | `phs/exciter/piano_hammer.rs` (7-pt Itoh–Abe felt); `phs/exciter/friction.rs` (elasto-plastic bow); `phs/exciter/impact.rs` (`MalletContactSav` + 2D curved-nose `PluckExciter` in PR A) | van Walstijn et al. (*DAFx* 2024 / *JSV* 2024); Matusiak, Chatziioannou & van Walstijn (*Frontiers* 2025; *Acta Acustica* 2026); Cuzzucoli & Lombardo (*CMJ* 1999); Woodhouse (*Acta Acustica* 2004) | **Closing in PR A**: `PluckExciter` upgraded to unified 2D curved-nose 2-DOF cantilever Hertzian DEQ-SAV + Stribeck/Coulomb friction; **Gap**: aerophone jet/reed vortex noise (`~U^3`) |
| **Mass-normalized continuum-verified SAV** | `phs/modal_sav.rs` (`QuarticStretching`, `CoupledQuarticSav`, `FactoredAiryShell`, `apply_rsav_relaxation`); `erhu/` coupled system | Risse, Hélie & Bilbao (*DAFx* 2025) skew-symmetric drift regulation; Russo, Ducceschi & Bilbao (*POMA* 2025) r-SAV; Ducceschi & Bilbao (*JSV* 2019) | **Completed in PR A/B**: shared 2-pol `CoupledQuarticSav` + Sherman-Morrison fret barrier (`plucked/string.rs`), `1/mu` Kirchhoff-Carrier; **Remaining**: Gong Airy Galerkin triple integrals vs hash CSR |
| **Bridge / afterlength / multi-string coupling** | `chordophones/erhu/{afterlength,bridge,felt,finger}.rs`; `chordophones/plucked/schur.rs` (21-string reciprocal Schur); `phs/junction.rs` | Weinreich (1977) coupled-string beating; DAFx26-era `yehu.h` compliant bow-hair Schur coupling | **Closing in PR B**: Guzheng 21-string reciprocal sympathetic Schur coupling live (`G3 < 1e-13`); **Remaining**: Guzheng rocking `雁柱` + left-side tail segment; Pipa curved pear-shell back |
| **Room / FDN reverb & stereo field** | `room::FeedForwardRoom` (Allen & Berkley 1979 early reflections + 16-ch coprime `Fwht16` + Prawda–Schlecht–Välimäki *JASA* 2022 proportional 2-band `T60(w)`) | Schlecht & Habets (*IEEE TASLP* 2017/2020); Prawda, Schlecht & Välimäki (*JASA* 2022); Das et al. (*IEEE TASLP* 2026) | **Completed in PR B**: Guzheng, Pipa, ClassicalGuitar, ConcertViolin, BowedCello, Timpani, BronzeGong migrated to strictly feed-forward `room::FeedForwardRoom` (bit-exact dry at `room_mix=0`) |
| **Signal hygiene & calibration** | `crates/amphion-eval/src/metrics/hygiene.rs`, `tests/signal_hygiene.rs`, `benchmarks/eval_acoustics.py`, `scripts/audit_instrument.py` (v4) | Multi-window HPSS, `f/f0` 0–600 ms waterfall, 2D MPS, IACC/S-M stereo, 48 kHz multi-piece calibration | **Enforced in PR A/B**: `>= 48 kHz` calibration floor + native 48 kHz recalibration of all presets |

## 3. VST3/CLAP Multi-Mic Multi-Out Architecture Standard

All plugins exposing physical microphone perspectives MUST use explicit stereo bus pairs:

- **Main Bus (Stereo)**: `Main Stereo` — balanced concert-ready blend of close/body/room
  microphones (matches `master.wav` default target; respects `body.room_mix`).
- **Aux Bus 1 (Stereo)**: `Aux Close` — near-field pluck/bow/hammer/bridge perspective.
- **Aux Bus 2 (Stereo)**: `Aux Body` — soundboard/cavity/aperture stereo radiation pair.
- **Aux Bus 3 (Stereo)**: `Aux Room` — strictly feed-forward hall/studio FDN stereo tail.

**Hard rule**: Never cram independent microphone perspectives into surround layouts
(`5.1`, `7.1`, or quad stems). Each physical mic pair is an independent stereo output bus.

## 4. Shrinking Legacy Debt Register

Enforced as shrink-only allowlists in `crates/amphion-core/tests/workspace_invariants.rs`
(no new file or preset may be added; entries must trend to zero):

| Debt Item | Current Allowlisted Files / Presets | Target Milestone |
| :--- | :--- | :--- |
| `RayleighNearfieldFilter` toy 1st/2nd-order shelf | Retired (`0` allowlisted files; deleted from `phs/`) | **Completed in PR B** (shared 3D retarded `phs::radiation` live across workspace) |
| Golden-angle pseudo-random modal continuum (`2.399_963_229_7`) | Retired (`0` allowlisted files) | **Completed in PR B** (2D orthotropic plate/shell eigenmodes) |
| Excessive continuum HF tilt (`rad_hf_max > 3.0`) | Retired (`0` allowlisted files; `rad_hf_max` capped at `<= 3.0`) | **Completed in PR A** (allowlist emptied and enforced at `0`) |
| Pre-v4 coarse calibration (`calib_sr < 48000`) | Retired (`0` allowlisted presets; all presets `>= 48000 Hz`) | **Completed in PR B** (`>= 48 kHz` enforced in `calibrate.rs` & presets) |
| Short (`5–25 ms`) 2-way comb FDNs & non-SI params | Tracked by `GRANDFATHERED_NON_SI` in `workspace_invariants.rs` | **PR B**: Migrated 7 instruments to `room::FeedForwardRoom`; non-SI params shrink-only |
