---
description: Semantic naming conventions for Amphion parameters, functions, types, units, and cross-crate concepts.
---

# Amphion Semantic Naming Conventions

Use **one canonical word per concept** across all 5 crates (`amphion-core`, `amphion-gpu`, `amphion-eval`, `amphion-cli`, `amphion-vst3`). Names must communicate **physical meaning, SI unit, execution cost, and error/mutation contract** at the call site without reading the implementation.

## 1. Canonical Cross-Crate Vocabulary (One Concept = One Word)

| Concept | Canonical Name | Do NOT Use |
|---|---|---|
| Instrument identity | `InstrumentId`, `slug` | `Archetype`, `kind`, `tag`, `name_alias` |
| Sample rate | `sample_rate_hz` (fields/public APIs), `sr` (short local/ctor arg) | `fs`, `srate`, `rate` |
| Room FDN wet/dry macro | `room_mix` (`body.room_mix`, `[0.0, 1.0]`) | `mic_distance`, `wet_mix`, `reverb_send`, `fdn_mix` |
| Performer expression | `expression` (`[0.0, 1.0]`) | `expr_gain`, `vel_scale`, `dynamics` |
| Execution backend class | `WorkloadClass` (`CpuSimdNative`, `GpuSplitUpper`, `GpuAutonomousShell`) | `BackendMode`, `UseGpu`, `ShadowMode` |
| GPU modal table export | `ModalBodyTableExport` (`export_gpu_modal_tables`) | `GpuVibroTables`, `ChordophoneGpuBodyTables`, `KeyboardGpuBodyTables` |
| Calibration preset | `PhysicalCalibrationPreset`, `PassiveBodyBpttPreset` | `Patch`, `Config`, `LegacyPreset` |

## 2. Parameter Keys: Physical Parameters vs DAW Macros

### A. Physical Calibration Parameters (`<subsystem>.<physical_quantity>_<si_unit>`)
Every physical parameter key and struct field MUST name the **physical subsystem, physical quantity, and explicit SI unit suffix**:

- **Unit suffixes**:
  - Energy / work / dissipation: `_j` (Joules)
  - Frequency / angular frequency: `_hz`, `_rad_s`
  - Damping / decay rate / time constant: `_s_inv` ($\mathrm{s}^{-1}$), `_s`, `_ms`, `_us`
  - Length / radius / position: `_m`, `_mm`, `_um`
  - Force / tension / pressure: `_n`, `_pa`
  - Stiffness / compliance / mass / linear density: `_n_m`, `_kg`, `_kg_m`, `_kg_m2`
  - Velocity / acceleration: `_m_s`, `_m_s2`
  - Temperature / angle: `_k`, `_rad`
  - Dimensionless **named physical constants ONLY**: `_eta` (material loss factor), `_mu` (friction coeff), `_zeta` (damping ratio), `_nu` (Poisson ratio), `_q` (acoustic quality factor), `_p` (Hertzian contact exponent in `[1.3, 3.5]`), `_ratio` (ONLY explicit geometric ratio of two named same-unit lengths/positions, e.g., `strike_pos_ratio`, never gain/mix).
- **Good examples**: `bow.force_schelleng_n`, `corpus.a0_freq_hz`, `mallet.core_stiffness_n_m`, `hall.fdn_rt60_s`, `snare.wire_stagger_um`, `bar.kelvin_voigt_tau_us`, `bridge.rock_mass_kg`, `bridge.rock_stiffness_n_m`.
- **STRICTLY BANNED empirical / non-SI fudge names** (mechanically blocked by `architecture_contracts` tests for all new/refactored instruments): `*_efficiency`, `*_gain`, `*_scale`, `*_mult`, `*_boost`, `*_weight`, `*_mix` (except VST3 macro `body.room_mix`), `*_exp`, `*_slope`, `*_floor`, `*_bias`, `*_taper`, `*_gamma`, `*_power`, `*_curve`, `*_eq`, `*_magic`, `*_hack`, `*_factor` (unless `loss_factor_eta`).

### B. Real-Time DAW / VST3 Macros (`<group>.<musician_noun>`)
- Normalized `[0.0, 1.0]` host-facing macros use **musician-facing nouns without SI unit suffixes**, grouped cleanly for host-generated generic VST3 UIs (`exciter.*`, `resonator.*`, `body.*`).
- Never overload a geometric term (`body.mic_distance`) to control a mixing ratio (`body.room_mix`).

## 3. Function & Method Verbs (Lifecycle, Cost, & Failure Contract)

Choose the verb strictly by what the caller must know about **allocation, real-time safety, mutation, and error semantics**:

| Verb Prefix | Exact Contract | Real-Time Audio Thread? |
|---|---|---|
| `new(sr)` / `from_params(p, sr)` | Pure construction matching `PARAM_SPECS` defaults; zero hidden filesystem or embedded preset I/O. | Cold only |
| `prepare(sr)` | Cold sample-rate reconfiguration (may allocate / rebuild operators). | Cold only |
| `reset()` | Zero dynamic state (`q, p, buf, lp_state, r_sav -> r_floor`), keep geometry/params. | Zero-alloc |
| `step_*` | Single-sample or single-substep physical advance (`step_frame_f64`, `step_modal_banks`, `step_wave_ports`). | **Strict RT** (zero-alloc, lock-free) |
| `process_block` / `exchange_block_pipelined` | Multi-frame block advance or wait-free GPU ring exchange. | **Strict RT** (zero-alloc, lock-free, wait-free) |
| `predict_schur` | Read-only Schur free-velocity & admittance prediction returning an opaque `#[must_use]` token; **never mutates state**. | **Strict RT** |
| `commit_schur_with_dissipation` | Consumes a `predict_schur` token by value, advances state once, returns exact physical `dissipated_j: f64`. | **Strict RT** |
| `relax_rsav` | Passive POMA-2025 r-SAV relaxation debiting/crediting `&mut RsavBudget` (strict no-op in lossless mode). | **Strict RT** |
| `set_*` | Real-time control/macro setter (`set_macros`, `set_expression`, `set_room_mix`); **infallible, zero-alloc, click-free**. | **Strict RT** |
| `apply_*` | Trust-boundary parameter/preset application (`apply_preset`, `apply_physical_params`, `apply_body_bptt_preset`); returns `Result<(), E>`, **strictly rejects** wrong instrument, unknown keys, NaN/Inf, and OOB values (never silently clamps). | Cold or in-place RT (must document) |
| `export_*` | Cold-path snapshot into ONE canonical cross-crate transfer struct (`export_gpu_modal_tables`). | Cold only |
| `from_*` | Authoritative constructor normalizing inputs into one canonical internal convention (e.g., `PostMixer`), eliminating runtime convention flags. | Cold only |
| `eval_*` / `compute_*` | Pure read-only calculation (`eval_sav_gradient`, `hamiltonian_energy_j`) with zero state mutation. | Any |

## 4. Banned API & Module Smell Words

- **Never name backdoors or obsolete versions**: ban `sanitize_*`, `*_lenient`, `*_legacy`, `*_compat`, `*_fallback`, `*_shadow`, `*_v2`, `new_smooth`, `from_slug_or_alias`. Replace old APIs cleanly (pre-1.0, zero legacy baggage).
- **Never hide convention or policy forks behind enum flags**: ban `PresetPolicy`, `FdnRadiationOrder`, `CoProcessorMode`-style enums whose only purpose is preserving two competing conventions. Pick one canonical convention and normalize at construction.
- **Never use vague dumping-ground names**: ban `utils.rs`, `helpers.rs`, `misc.rs`, `manager.rs`, `common.rs` — name modules after the exact physical or architectural abstraction they own (`membrane_basis.rs`, `free_bar.rs`, `gpu_export.rs`, `scheduler.rs`, `registry.rs`).
