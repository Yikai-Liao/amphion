//! Pedal mechanics, macro mapping, and 166-dim physical calibration vector controls for [`ConcertPiano`].

use super::super::piano_spec::{
    CALIB_DIM, CanonicalDiscreteSpec, HIGH_DIM, NUISANCE_DIM, NUM_KEYS, PianoPhysicalSpec,
    SB_MODES, STAGE1_DIM, SYMP_OSC, apply_stage1_to_spec, build_vibro_operators,
};
use super::super::soundboard_fem::SoundboardModel;
use super::super::string_scale::build_keyboard_scale;
use super::super::upper_body::{UpperBodyStage, build_full_4096_tables};
use super::super::voice::{KeyVoice, PianoMacroMods};
use super::ConcertPiano;
use crate::MacroParams;
use crate::instruments::Instrument;
use crate::phs::{DiracJunction, PassiveSubsystem, PrimitiveUsageCounters};
use std::f64::consts::PI;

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
        let r_hp = (-2.0 * PI * self.spec.radiation.dc_blocker_hz * self.dt).exp();
        let pa_scale = self.spec.radiation.pa_to_fullscale * self.expression;
        let raw = [pl * pa_scale, pr * pa_scale];
        let mut out = [0.0; 2];
        for ch in 0..2 {
            let y = raw[ch] - self.hp_in[ch] + r_hp * self.hp_out[ch];
            self.hp_in[ch] = raw[ch];
            self.hp_out[ch] = y;
            out[ch] = y;
        }
        out
    }

    pub(super) fn step_sympathetic_harp(&mut self) {
        let dt = self.dt;
        let symp_scale = self.macro_mods.symp_scale;
        self.symp_harp.bank.step_exact_simd(None);
        for oi in 0..SYMP_OSC {
            let ki = self.symp_harp.key[oi];
            let sc = &self.scales[ki];
            let v_symp0 = self.symp_harp.bank.p[oi];
            let lift = ((self.voices[ki].damper_gap_m + 0.0001) / 0.0014).clamp(0.0, 1.0);
            let base = if oi % 4 == 3 {
                self.symp_harp.open_gain[oi]
            } else {
                self.symp_harp.damped_gain[oi]
            };
            let kappa = (base + (self.symp_harp.pedal_gain[oi] - base) * lift.max(self.symp_lift))
                * symp_scale;
            let b_symp = self.symp_harp.sb_inv_mass[oi];
            if kappa <= 0.0 || b_symp <= 1.0e-16 {
                continue;
            }
            let (m0, m1) = (self.symp_harp.m0[oi], self.symp_harp.m1[oi]);
            let vb: f64 = sc.sb_coupling[m0..m1]
                .iter()
                .zip(&self.core_board.p[m0..m1])
                .map(|(a, b)| a * b)
                .sum();
            let (react_n, vb_mid) = DiracJunction::cayley_2way_counted(
                &mut self.dirac_counters,
                kappa * kappa,
                b_symp,
                kappa * v_symp0,
                vb,
                dt,
            );
            self.symp_harp.bank.p[oi] = v_symp0 - dt * kappa * vb_mid;
            for (p_b, &c) in self.core_board.p[m0..m1]
                .iter_mut()
                .zip(&sc.sb_coupling[m0..m1])
            {
                *p_b += dt * c * react_n;
            }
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

    pub(super) fn apply_macro_controls(&mut self, params: &MacroParams) {
        let p = params.sanitized();
        self.macros = p;
        let d = |v: f64| v - 0.5;
        self.macro_mods = PianoMacroMods {
            felt_stiff_scale: (2.0 * d(p.exciter_hardness)).exp2(),
            felt_c2_scale: (-1.5 * d(p.exciter_hardness)).exp2(),
            hyst_scale: (1.2 * d(p.exciter_friction)).exp2(),
            action_wood_scale: (1.2 * d(p.exciter_position)).exp2(),
            sav_scale: (1.5 * d(p.body_nonlinearity) + 0.6 * d(p.resonator_inharmonicity)).exp2(),
            bridge_upper_scale: (1.2 * d(p.body_coupling)).exp2(),
            upper_rad_scale: (1.6 * d(p.resonator_brightness)).exp2(),
            stereo_width: 1.0 + 1.4 * d(p.resonator_detune_stereo),
            fdn_wet_scale: (1.6 * d(p.body_mic_distance)).exp2(),
            direct_dry_scale: (-0.6 * d(p.body_mic_distance)).exp2(),
            symp_scale: (1.2 * d(p.body_coupling)).exp2(),
        };
        let body_ratio = (-0.4 * d(p.body_size)).exp2();
        self.core_board.set_pitch_ratio(body_ratio);
        self.upper_body.upper_bank.set_pitch_ratio(body_ratio);
        if (p.resonator_decay_time - self.last_decay_macro).abs() > 1e-12 {
            self.last_decay_macro = p.resonator_decay_time;
            let decay_scale = (-1.6 * d(p.resonator_decay_time)).exp2();
            for (k, &s0) in self.base_core_sigma.iter().enumerate() {
                self.core_board.sigma_s_inv[k] = s0 * decay_scale;
            }
            let _ = self.core_board.prepare(self.sample_rate_hz);
            self.upper_body
                .apply_decay_scale(decay_scale, self.sample_rate_hz);
            for (v, sc) in self.voices.iter_mut().zip(self.scales.iter()) {
                v.apply_decay_scale(sc, decay_scale, self.sample_rate_hz);
            }
        }
        if (p.perf_damping_pedal - self.pedal_raw).abs() > 1e-12 {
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
            &self.soundboard.freqs_hz,
            &self.soundboard.base_rad_lv,
            &self.soundboard.base_rad_ld,
            &self.soundboard.base_rad_rv,
            &self.soundboard.base_rad_rd,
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
        let (fdn, modes) = self
            .soundboard
            .build_core_fdn(&self.spec, self.sample_rate_hz)?;
        (self.core_fdn, self.core_fdn_modes) = (fdn, modes);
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
        &sb.freqs_hz,
        &sb.base_rad_lv,
        &sb.base_rad_ld,
        &sb.base_rad_rv,
        &sb.base_rad_rd,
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
