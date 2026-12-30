//! Pedal mechanics, macro mapping, and 166-dim physical calibration vector controls for [`ConcertPiano`].

use super::super::piano_spec::{
    CALIB_DIM, CanonicalDiscreteSpec, FDN_CHANNELS, HIGH_DIM, NUISANCE_DIM, NUM_KEYS,
    PianoPhysicalSpec, SB_MODES, SR_HOST, STAGE1_DIM, apply_stage1_to_spec, build_vibro_operators,
};
use super::super::soundboard_fem::SoundboardModel;
use super::super::string_scale::build_keyboard_scale;
use super::super::upper_body::{UpperBodyStage, build_full_4096_tables};
use super::super::voice::{KeyVoice, PianoMacroMods};
use super::ConcertPiano;
use crate::MacroParams;
use crate::instruments::Instrument;
use crate::phs::{PassiveSubsystem, PrimitiveUsageCounters};

impl ConcertPiano {
    /// Returns a fast fresh clone with zeroed dynamic state without re-solving the 560-mode FEM.
    pub fn clone_fresh(&self) -> Self {
        let mut copy = self.clone();
        copy.reset();
        copy.dirac_counters = PrimitiveUsageCounters::default();
        copy
    }

    /// Applies the piano's `pa_to_fullscale` gain and 1st-order DC blocker to stereo acoustic pressure.
    pub fn apply_dc_and_scale(&mut self, pl: f64, pr: f64) -> [f64; 2] {
        self.dc_blocker.process(
            pl,
            pr,
            self.spec.radiation.pa_to_fullscale * self.expression,
            self.spec.radiation.dc_blocker_hz,
            self.dt,
        )
    }

    pub(super) fn step_sympathetic_harp(&mut self) {
        let (scales, voices) = (&self.scales, &self.voices);
        let board_all_active = self.core_board.omega_prewarped[SB_MODES - 1] > 0.0;
        self.symp_harp.step_coupled(
            &mut self.core_board,
            board_all_active,
            false,
            |ki| &scales[ki].sb_coupling,
            |ki| ((voices[ki].damper_gap_m + 0.0001) / 0.0014).clamp(0.0, 1.0),
            self.symp_lift,
            self.macro_mods.symp_scale,
            self.dt,
            &mut self.dirac_counters,
        );
    }

    /// Sets explicit close-mic room mix (`0.0` = true dry decoupling with zero FDN echo leak).
    pub fn set_room_mix(&mut self, room_mix: f64) {
        self.set_room_mix_inner(room_mix, true);
    }

    fn set_room_mix_inner(&mut self, room_mix: f64, update_cpu_upper: bool) {
        if !room_mix.is_finite() {
            return;
        }
        let clamped = room_mix.clamp(0.0, 2.0);
        if (clamped - self.room_mix).abs() > 1e-12 {
            self.room_mix = clamped;
            if clamped <= 1e-12 {
                for c in 0..self.core_fdn.channels {
                    let start = self.core_fdn.offsets[c];
                    let len = self.core_fdn.lens[c];
                    self.core_fdn.buf[start..start + len].fill(0.0);
                    self.core_fdn.ptrs[c] = 0;
                    self.core_fdn.lp_state[c] = 0.0;
                }
            }
            self.apply_core_fdn_port_angles();
        }
        if update_cpu_upper {
            self.upper_body.set_room_mix(clamped);
        }
    }

    pub(super) fn apply_core_fdn_port_angles(&mut self) {
        let dry = self.room_mix <= 1e-12;
        let sr_scale = (SR_HOST / self.sample_rate_hz).sqrt();
        let scale = self.room_mix.clamp(0.0, 1.5) * sr_scale;
        for c in 0..FDN_CHANNELS {
            let phi = if dry {
                0.0
            } else {
                (self.core_fdn_base_angles[c] * scale).clamp(0.0, std::f64::consts::FRAC_PI_4)
            };
            self.core_fdn.set_port_angle(c, phi);
        }
    }

    /// Sets soft (una corda) pedal position in `[0.0, 1.0]`.
    pub fn set_una_corda(&mut self, val: f64) {
        if val.is_finite() {
            self.una_corda = val.clamp(0.0, 1.0);
        }
    }

    /// Sets middle sostenuto pedal position in `[0.0, 1.0]`.
    pub fn set_sostenuto(&mut self, val: f64) {
        if !val.is_finite() {
            return;
        }
        let next = val.clamp(0.0, 1.0);
        if self.sostenuto < 0.5 && next >= 0.5 {
            for (i, v) in self.voices.iter_mut().enumerate() {
                if self.scales[i].has_damper {
                    v.sostenuto_held = v.key_down || v.damper_gap_m > 0.00025;
                }
            }
        } else if next < 0.5 {
            for v in self.voices.iter_mut() {
                v.sostenuto_held = false;
            }
        }
        self.sostenuto = next;
    }

    pub(super) fn apply_sustain_pedal(&mut self, pedal: f64) {
        if !pedal.is_finite() {
            return;
        }
        let p = pedal.clamp(0.0, 1.0);
        self.pedal_raw = p;
        let preload = self.spec.dampers.damper_preload_bass_m;
        self.pedal_gap_target_m = if p <= 0.36 {
            -preload
        } else if p <= 0.49 {
            -preload * (1.0 - (p - 0.36) / 0.13)
        } else if p <= 0.74 {
            let s = (p - 0.49) / 0.25;
            0.00065 * s * s * (0.35 + 0.65 * s)
        } else {
            0.00065 + (self.spec.dampers.open_gap_m - 0.00065) * ((p - 0.74) / 0.26)
        };
        self.symp_lift = ((p - 0.45) / 0.45).clamp(0.0, 1.0);
    }

    pub(super) fn apply_pitch_bend_control(&mut self, semitones: f64) {
        if !semitones.is_finite() {
            return;
        }
        let clamped = semitones.clamp(-12.0, 12.0);
        if (clamped - self.pitch_bend_semi).abs() <= 1e-12 {
            return;
        }
        self.pitch_bend_semi = clamped;
        let ratio = (clamped / 12.0).exp2();
        for v in self.voices.iter_mut() {
            v.set_pitch_ratio(ratio);
        }
    }

    /// Applies validated normalized [`MacroParams`] for GPU-split execution (updates core board,
    /// strings, core FDN, and `gpu_room_mix()` without touching unused CPU upper-body tables or FDN).
    pub fn set_macros_gpu_split(&mut self, params: &MacroParams) {
        self.apply_macro_controls_inner(params, false);
    }

    pub(super) fn apply_macro_controls(&mut self, params: &MacroParams) {
        self.apply_macro_controls_inner(params, true);
    }

    fn apply_macro_controls_inner(&mut self, params: &MacroParams, update_cpu_upper: bool) {
        if !params.is_valid() {
            return;
        }
        let p = *params;
        self.macros = p;
        let d = |v: f64| v - 0.5;
        // Single authoritative room_mix scaling shared identically between CPU and `gpu_room_mix()`
        // (`0.0` true dry, `0.5` default -> `1.0` calibrated studio presence, `1.0` -> `2^0.8 <= 2.0`).
        let room_mix = if p.room_mix <= 1e-6 {
            0.0
        } else if p.room_mix < 0.5 {
            2.0 * p.room_mix
        } else {
            (1.6 * d(p.room_mix)).exp2()
        };
        self.set_room_mix_inner(room_mix, update_cpu_upper);
        self.macro_mods = PianoMacroMods {
            felt_stiff_scale: (2.0 * d(p.exciter_hardness)).exp2(),
            felt_c2_scale: (-1.5 * d(p.exciter_hardness)).exp2(),
            hyst_scale: (1.2 * d(p.exciter_friction)).exp2(),
            action_wood_scale: (1.2 * d(p.exciter_position)).exp2(),
            sav_scale: (1.5 * d(p.body_nonlinearity) + 0.6 * d(p.resonator_inharmonicity)).exp2(),
            bridge_upper_scale: (1.2 * d(p.body_coupling)).exp2(),
            upper_rad_scale: (1.6 * d(p.resonator_brightness)).exp2(),
            stereo_width: 1.0 + 1.4 * d(p.resonator_detune_stereo),
            direct_dry_scale: (-0.6 * d(p.room_mix)).exp2(),
            symp_scale: (1.2 * d(p.body_coupling)).exp2(),
        };
        let body_ratio = (-0.4 * d(p.body_size)).exp2();
        self.core_board.set_pitch_ratio(body_ratio);
        if update_cpu_upper {
            self.upper_body.upper_bank.set_pitch_ratio(body_ratio);
        }
        if (p.resonator_decay_time - self.last_decay_macro).abs() > 1e-12 {
            self.last_decay_macro = p.resonator_decay_time;
            let decay_scale = (-1.6 * d(p.resonator_decay_time)).exp2();
            for (k, &s0) in self.base_core_sigma.iter().enumerate() {
                self.core_board.sigma_s_inv[k] = s0 * decay_scale;
            }
            let _ = self.core_board.prepare(self.sample_rate_hz);
            if update_cpu_upper {
                self.upper_body
                    .apply_decay_scale(decay_scale, self.sample_rate_hz);
            }
            for (v, sc) in self.voices.iter_mut().zip(self.scales.iter()) {
                v.apply_decay_scale(sc, decay_scale, self.sample_rate_hz);
            }
        }
        if (p.perf_damping_pedal - self.last_pedal_macro).abs() > 1e-12 {
            self.last_pedal_macro = p.perf_damping_pedal;
            self.apply_sustain_pedal(p.perf_damping_pedal);
        }
    }

    pub(super) fn copy_physical_params(&self, out: &mut [f64]) {
        if out.len() < CALIB_DIM {
            return;
        }
        for (i, dst) in out.iter_mut().enumerate().take(STAGE1_DIM) {
            *dst = self
                .canonical
                .stage1_macro_params
                .get(i)
                .copied()
                .unwrap_or(0.0);
        }
        for (i, dst) in out[STAGE1_DIM..CALIB_DIM].iter_mut().enumerate() {
            *dst = self
                .canonical
                .theta_calibrated
                .get(i)
                .copied()
                .unwrap_or(0.0);
        }
    }

    pub(super) fn apply_calibration_vector(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        if theta.len() != CALIB_DIM {
            return Err("ConcertPiano expects 166 calibration parameters (10 stage1 + 156 stage2)");
        }
        for (val, bound) in theta.iter().zip(self.param_specs.iter()) {
            if !bound.is_valid(*val) {
                return Err("calibration parameter outside passive bounds");
            }
        }
        let s1 = &theta[..STAGE1_DIM];
        let s2 = &theta[STAGE1_DIM..];
        let s1_changed = self.canonical.stage1_macro_params.as_slice() != s1;
        self.canonical.stage1_macro_params = s1.to_vec();
        self.canonical.theta_calibrated = s2.to_vec();
        if s1_changed {
            self.rebuild_stage1_core(s1)?;
        }
        let ops = build_vibro_operators(
            self.soundboard.freqs_hz.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
            self.soundboard.base_rad_lv.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
            self.soundboard.base_rad_ld.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
            self.soundboard.base_rad_rv.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
            self.soundboard.base_rad_rd.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
            s2,
        );
        self.upper_body = UpperBodyStage::from_operators(&ops, self.sample_rate_hz)?;
        self.canonical.ops_f64 = ops;
        self.canonical.gpu_f32 = self.upper_body.gpu_tables.clone();
        self.canonical.post_eq_bypass = true;
        self.canonical.exported_nuisance_c = vec![0.0; NUISANCE_DIM];
        Ok(())
    }

    fn rebuild_stage1_core(&mut self, s1: &[f64]) -> Result<(), &'static str> {
        self.spec = apply_stage1_to_spec(&self.base_si_spec, s1);
        self.canonical.physical_spec_json = self.spec.to_json_pretty()?;
        self.soundboard = SoundboardModel::solve(&self.spec, self.sample_rate_hz)?;
        self.core_board = self.soundboard.build_core_modal_bank(self.sample_rate_hz)?;
        self.base_core_sigma = self.core_board.sigma_s_inv[..SB_MODES]
            .to_vec()
            .into_boxed_slice();
        let (fdn, modes, angles) = self
            .soundboard
            .build_core_fdn_with_angles(&self.spec.radiation, self.sample_rate_hz)?;
        (self.core_fdn, self.core_fdn_modes, self.core_fdn_base_angles) = (fdn, modes, angles);
        let (scales_vec, harp) =
            build_keyboard_scale(&self.spec, &self.soundboard, self.sample_rate_hz)?;
        self.scales = scales_vec.into_boxed_slice();
        self.symp_harp = harp;
        let mut voices_vec = Vec::with_capacity(NUM_KEYS);
        for (ki, sc) in self.scales.iter().enumerate() {
            voices_vec.push(KeyVoice::new(ki, sc, &self.spec, self.sample_rate_hz)?);
        }
        self.voices = voices_vec.into_boxed_slice();
        Ok(())
    }
}

pub(super) fn build_uncalibrated_canonical(
    spec: &PianoPhysicalSpec,
    sb: &SoundboardModel,
) -> Result<CanonicalDiscreteSpec, &'static str> {
    let zero_theta = [0.0_f64; HIGH_DIM];
    let ops = build_vibro_operators(
        sb.freqs_hz.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
        sb.base_rad_lv.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
        sb.base_rad_ld.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
        sb.base_rad_rv.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
        sb.base_rad_rd.as_ref().try_into().map_err(|_| "expected 560 core modes")?,
        &zero_theta,
    );
    let (_, gpu_f32) = build_full_4096_tables(&ops);
    let raw = serde_json::json!({
        "schema_version": "amphion-canonical-discrete-v2-full88-cubecl",
        "contract_version": "poteto-contract-v2",
        "contract_sha256": "3d9174a69c23234e311d6b7a51b4aab6ab155168c9cb8815d07778f94c93592c",
        "post_eq_bypass": true,
        "exported_nuisance_c": vec![0.0_f64; NUISANCE_DIM],
        "stage1_macro_params": vec![0.0_f64; STAGE1_DIM],
        "theta_calibrated": vec![0.0_f64; HIGH_DIM],
        "physical_spec_json": spec.to_json_pretty()?,
        "ops_f64": ops,
        "gpu_f32": gpu_f32,
    })
    .to_string();
    CanonicalDiscreteSpec::from_json_str(&raw)
}
