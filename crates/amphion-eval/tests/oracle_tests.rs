//! Deterministic tests for the Universal 9-Gate Physics & Narrow-Waist Acceptance Oracle (`G1..G9`).

use amphion_core::MacroParams;
use amphion_core::instruments::{BodyGpuSpec, Instrument, PhysicalParamBound};
use amphion_core::phs::{
    DiracJunction, EnergyLedger, FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization,
    PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use amphion_eval::{
    CleanRoomMetadata, EvaluationMode, InstrumentRegime, MidiEvent, MidiEventKind, OracleConfig,
    ReferenceBenchmark, RequiredPrimitives, audit_instrument, audit_modal_body_gpu_parity,
    audit_modal_body_tables_passivity, midi_to_hz, render_instrument_events, scan_crate_clean_room,
};
use amphion_gpu::{FdnMixerKind as GpuMixerKind, ModalBodyConfig, ModalBodyTables};
use std::f64::consts::TAU;
use std::path::Path;

const PASSIVE_PARAM_SPECS: [PhysicalParamBound; 3] = [
    PhysicalParamBound {
        name: "resonator.decay_sigma",
        unit: "1/s",
        min: 0.5,
        max: 25.0,
        default_value: 3.5,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "coupling.dirac_alpha",
        unit: "rad/s",
        min: 1.0,
        max: 40.0,
        default_value: 5.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "cavity.fdn_angle",
        unit: "rad",
        min: 0.005,
        max: 0.12,
        default_value: 0.025,
        log_scale: false,
    },
];

/// Passive reference instrument built strictly on `ModalBank` + `UnitaryFdnBank` + `DiracJunction`.
struct PassivePhsDummy {
    sr: f64,
    bank: ModalBank,
    fdn: UnitaryFdnBank,
    coupled_modes: [usize; 16],
    aux_v: f64,
    decay_sigma: f64,
    dirac_alpha: f64,
    fdn_angle: f64,
    lossless: bool,
    dirac_counters: PrimitiveUsageCounters,
    last_dissipated_j: f64,
    // Fault-injection switches for oracle falsification tests:
    inject_unpassive_gain: f64,
    bypass_primitives: bool,
    bypass_phase: f64,
    corrupt_param_out_of_bounds: bool,
    force_zero_dissip: bool,
}

impl PassivePhsDummy {
    fn new(sr: f64) -> Self {
        let mut inst = Self {
            sr,
            bank: build_modal_bank(261.625_565, 3.5, sr),
            fdn: build_fdn(0.025, sr),
            coupled_modes: core::array::from_fn(|i| i),
            aux_v: 0.0,
            decay_sigma: 3.5,
            dirac_alpha: 5.0,
            fdn_angle: 0.025,
            lossless: false,
            dirac_counters: PrimitiveUsageCounters::default(),
            last_dissipated_j: 0.0,
            inject_unpassive_gain: 1.0,
            bypass_primitives: false,
            bypass_phase: 0.0,
            corrupt_param_out_of_bounds: false,
            force_zero_dissip: false,
        };
        inst.prepare(sr, 256).unwrap();
        inst
    }

    fn rebuild_modes(&mut self, f0: f64) {
        for k in 0..16 {
            self.bank.freq_hz[k] = f0 * (k as f64 + 1.0);
            self.bank.sigma_s_inv[k] = self.decay_sigma * (1.0 + 0.12 * k as f64);
        }
        let _ = self.bank.prepare(self.sr);
    }
}

fn build_modal_bank(f0: f64, decay_sigma: f64, sr: f64) -> ModalBank {
    let freqs: Vec<f64> = (1..=16).map(|k| f0 * k as f64).collect();
    let sigmas: Vec<f64> = (0..16)
        .map(|k| decay_sigma * (1.0 + 0.12 * k as f64))
        .collect();
    let inv_mass = vec![1.0_f64; 16];
    ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass,
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .expect("valid modal bank")
}

fn build_fdn(angle: f64, sr: f64) -> UnitaryFdnBank {
    let primes = [
        307.0, 353.0, 401.0, 449.0, 499.0, 547.0, 599.0, 647.0, 701.0, 751.0, 809.0, 859.0, 907.0,
        967.0, 1019.0, 1069.0,
    ];
    let delays: Vec<f64> = primes.iter().map(|&p| p / 48_000.0).collect();
    let rt60s = vec![0.45_f64; 16];
    let mut fdn = UnitaryFdnBank::new(FdnMixerKind::Fwht16, &delays, &rt60s, 0.0, sr, 96_000.0)
        .expect("valid fdn");
    let scaled_angle = angle * (48_000.0 / sr).sqrt();
    for ch in 0..16 {
        fdn.set_port_angle(ch, scaled_angle);
    }
    fdn
}

impl Instrument for PassivePhsDummy {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        self.sr = sample_rate_hz;
        self.bank.prepare(sample_rate_hz)?;
        self.fdn.prepare(sample_rate_hz)?;
        let scaled_angle = self.fdn_angle * (48_000.0 / sample_rate_hz).sqrt();
        for ch in 0..16 {
            self.fdn.set_port_angle(ch, scaled_angle);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.bank.reset();
        self.fdn.reset();
        self.aux_v = 0.0;
        self.last_dissipated_j = 0.0;
        self.bypass_phase = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        let f0 = midi_to_hz(note);
        self.rebuild_modes(f0);
        let amp = velocity.clamp(0.05, 1.0) * 0.28;
        for k in 0..8 {
            self.bank.p[k] += amp / (k as f64 + 1.0);
        }
    }

    fn note_off(&mut self, _note: u8) {}
    fn set_pedal(&mut self, _pedal: f64) {}
    fn set_pitch_bend(&mut self, semitones: f64) {
        self.bank.set_pitch_ratio(2.0_f64.powf(semitones / 12.0));
    }
    fn set_expression(&mut self, _value: f64) {}
    fn set_macros(&mut self, _params: &MacroParams) {}

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let n = out_left.len().min(out_right.len());
        if self.bypass_primitives {
            for i in 0..n {
                let s = (0.2 * self.bypass_phase.sin()) as f32;
                self.bypass_phase += TAU * 261.63 / self.sr;
                out_left[i] = s;
                out_right[i] = s;
            }
            return;
        }
        let dt = 1.0 / self.sr;
        let mut dissip_j = 0.0_f64;
        for i in 0..n {
            // 1. Passive Cayley modal step with exact analytical damping dissipation
            dissip_j += self.bank.step_exact_simd_with_dissipation(None);
            if !self.lossless && self.inject_unpassive_gain != 1.0 {
                for k in 0..16 {
                    self.bank.q[k] *= self.inject_unpassive_gain;
                    self.bank.p[k] *= self.inject_unpassive_gain;
                }
            }
            // 2. Exact energy-conserving 2-way Cayley Dirac junction with auxiliary port
            let f0 = self.bank.p[0];
            let v0 = self.aux_v;
            let (f_mid, v_mid) = DiracJunction::cayley_2way_counted(
                &mut self.dirac_counters,
                self.dirac_alpha,
                self.dirac_alpha,
                f0,
                v0,
                dt,
            );
            self.bank.p[0] = 2.0 * f_mid - f0;
            self.aux_v = 2.0 * v_mid - v0;
            // 3. Exact unitary 2-way Givens FDN exchange with analytical LP + gain dissipation
            let ((fl, fr), fdn_diss) = self
                .fdn
                .step_coupled_modal_with_dissipation(&mut self.bank.p, &self.coupled_modes);
            dissip_j += fdn_diss;

            let mut modal_out = 0.0_f64;
            for k in 0..8 {
                modal_out += self.bank.p[k] * (0.35 / (k as f64 + 1.0));
            }
            out_left[i] = (modal_out + 0.15 * fl) as f32;
            out_right[i] = (modal_out + 0.15 * fr) as f32;
        }
        self.last_dissipated_j = if self.force_zero_dissip {
            0.0
        } else {
            dissip_j
        };
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless = enabled;
        self.bank.set_lossless_audit(enabled);
        self.fdn.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        EnergyLedger {
            linear_j: self.bank.hamiltonian_energy_j() + 0.5 * self.aux_v * self.aux_v,
            nonlinear_j: 0.0,
            wave_j: self.fdn.hamiltonian_energy_j(),
            dissipated_j: self.last_dissipated_j,
            external_work_j: 0.0,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut c = self.bank.usage_counters();
        c.merge(self.fdn.usage_counters());
        c.merge(self.dirac_counters);
        c
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        None
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &PASSIVE_PARAM_SPECS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        if out.len() >= 3 {
            out[0] = if self.corrupt_param_out_of_bounds {
                -5.0
            } else {
                self.decay_sigma
            };
            out[1] = self.dirac_alpha;
            out[2] = self.fdn_angle;
        }
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        if theta.len() != PASSIVE_PARAM_SPECS.len() {
            return Err("calibration parameter vector length mismatch");
        }
        if !PASSIVE_PARAM_SPECS[0].is_valid(theta[0])
            || !PASSIVE_PARAM_SPECS[1].is_valid(theta[1])
            || !PASSIVE_PARAM_SPECS[2].is_valid(theta[2])
        {
            return Err("calibration parameter out of passive bounds");
        }
        self.decay_sigma = theta[0];
        self.dirac_alpha = theta[1];
        self.fdn_angle = theta[2];
        let scaled_angle = self.fdn_angle * (48_000.0 / self.sr).sqrt();
        for ch in 0..16 {
            self.fdn.set_port_angle(ch, scaled_angle);
        }
        Ok(())
    }
}

#[test]
fn passive_phs_instrument_passes_all_9_gates() {
    let mut inst = PassivePhsDummy::new(48_000.0);

    // Build self-reference benchmark for Gate G8.
    let events = vec![
        MidiEvent {
            seconds: 0.05,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: 60,
                velocity: 100,
            },
        },
        MidiEvent {
            seconds: 0.55,
            channel: 0,
            kind: MidiEventKind::NoteOff { note: 60 },
        },
    ];
    let target_audio =
        render_instrument_events(&mut inst, &events, 48_000, 36_000, 128).expect("render target");

    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let clean_room = scan_crate_clean_room(crate_root).expect("scan clean room");

    assert!(
        OracleConfig::default().enforce_power_balance_residual,
        "OracleConfig must enforce Gate G3 power-balance residual by default"
    );
    let cfg = OracleConfig {
        candidate_label: "passive_phs_dummy".into(),
        clean_room,
        required_primitives: RequiredPrimitives::modal_fdn_junction(),
        reference_benchmark: Some(ReferenceBenchmark {
            target_audio,
            events,
            mode: EvaluationMode::Pitched,
            max_erb_active_mae_db: 0.5,
            max_octave_10_mae_db: 0.5,
            min_chroma_cosine: Some(0.95),
            max_pitch_cent_p90: Some(15.0),
            min_onset_recall: Some(1.0),
        }),
        ..OracleConfig::default()
    };

    let report = audit_instrument(&mut inst, &cfg);
    assert!(
        report.accepted,
        "passive PHS instrument must pass all 9 gates; failures: {:?}",
        report.rejection_reasons
    );
    assert!(report.g1_passivity.passed);
    assert!(report.g2_lossless.passed);
    assert!(report.g3_dissipative.passed);
    assert!(report.g4_clean_room.passed);
    assert!(report.g5_gpu_parity.passed);
    assert!(report.g6_invariance.passed);
    assert!(report.g7_envelope.passed);
    assert!(report.g8_reference.passed);
    assert!(report.g9_primitives.passed);
    assert!(report.primitive_detail.delta_modal_bank_steps >= 512);
    assert!(report.primitive_detail.delta_fdn_steps >= 512);
    assert!(report.primitive_detail.delta_dirac_junction_solves >= 512);
}

#[test]
fn oracle_rejects_unpassive_bypassed_non_clean_and_oob_instruments() {
    // 1. Un-passive instrument with gain > 1.0 must fail Gate G3!
    let mut unpassive = PassivePhsDummy::new(48_000.0);
    unpassive.inject_unpassive_gain = 1.0008;
    let cfg = OracleConfig {
        candidate_label: "unpassive_gain_gt_1".into(),
        lossless_steps: 2_048,
        dissipative_steps: 2_048,
        required_primitives: RequiredPrimitives::modal_fdn_junction(),
        ..OracleConfig::default()
    };
    let r_unp = audit_instrument(&mut unpassive, &cfg);
    assert!(!r_unp.accepted);
    assert!(
        !r_unp.g3_dissipative.passed,
        "G3 must reject unpassive growth"
    );

    // 2. Bypassed instrument (zero primitive counters) must fail Gate G9!
    let mut bypassed = PassivePhsDummy::new(48_000.0);
    bypassed.bypass_primitives = true;
    let r_byp = audit_instrument(&mut bypassed, &cfg);
    assert!(!r_byp.accepted);
    assert!(
        !r_byp.g9_primitives.passed,
        "G9 must reject narrow-waist bypass"
    );

    // 3. Unstripped nuisance / post-EQ must fail Gate G4!
    let mut clean = PassivePhsDummy::new(48_000.0);
    let mut bad_g4_cfg = cfg.clone();
    bad_g4_cfg.clean_room = CleanRoomMetadata {
        post_eq_bypass: false,
        exported_nuisance_c: vec![0.25, -0.1],
        ..CleanRoomMetadata::default()
    };
    let r_g4 = audit_instrument(&mut clean, &bad_g4_cfg);
    assert!(!r_g4.accepted);
    assert!(
        !r_g4.g4_clean_room.passed,
        "G4 must reject non-zero post-EQ/nuisance"
    );

    // 4. Out-of-bounds parameter must fail Gate G1!
    let mut oob = PassivePhsDummy::new(48_000.0);
    oob.corrupt_param_out_of_bounds = true;
    let r_g1 = audit_instrument(&mut oob, &cfg);
    assert!(!r_g1.accepted);
    assert!(
        !r_g1.g1_passivity.passed,
        "G1 must reject out-of-bounds param"
    );

    // 5. Zeroed dissipation on a clearly decaying passive run must fail Gate G3
    //    both under the strict default config and even when residual checking is disabled!
    let mut zero_diss = PassivePhsDummy::new(48_000.0);
    zero_diss.force_zero_dissip = true;
    let r_zd_default = audit_instrument(&mut zero_diss, &cfg);
    assert!(!r_zd_default.accepted);
    assert!(
        !r_zd_default.g3_dissipative.passed,
        "G3 (default strict) must reject zeroed dissipation on decaying passive run"
    );
    let mut no_res_cfg = cfg.clone();
    no_res_cfg.enforce_power_balance_residual = false;
    let r_zd_override = audit_instrument(&mut zero_diss, &no_res_cfg);
    assert!(
        !r_zd_override.g3_dissipative.passed,
        "G3 must reject zeroed dissipation on decaying passive run even if enforce_power_balance_residual=false"
    );
}

#[test]
fn self_sustained_power_balance_gate_accepts_exact_and_rejects_inconsistent() {
    struct SelfSustainedDummy {
        bank: ModalBank,
        sr: f64,
        expr: f64,
        dissip_j: f64,
        work_j: f64,
        lie_about_work: bool,
    }
    impl Instrument for SelfSustainedDummy {
        fn prepare(&mut self, sr: f64, _blk: usize) -> Result<(), &'static str> {
            self.sr = sr;
            self.bank.prepare(sr)
        }
        fn reset(&mut self) {
            self.bank.reset();
            self.dissip_j = 0.0;
            self.work_j = 0.0;
        }
        fn note_on(&mut self, note: u8, velocity: f64) {
            let f0 = midi_to_hz(note);
            for k in 0..8 {
                self.bank.freq_hz[k] = f0 * (k as f64 + 1.0);
            }
            let _ = self.bank.prepare(self.sr);
            self.bank.p[0] += 0.1 * velocity;
        }
        fn note_off(&mut self, _note: u8) {
            self.expr = 0.0;
        }
        fn set_pedal(&mut self, _pedal: f64) {}
        fn set_pitch_bend(&mut self, _semitones: f64) {}
        fn set_expression(&mut self, value: f64) {
            self.expr = value.clamp(0.0, 1.0);
        }
        fn set_macros(&mut self, _params: &MacroParams) {}
        fn process_block(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
            let n = out_l.len().min(out_r.len());
            let mut d_acc = 0.0_f64;
            let mut w_acc = 0.0_f64;
            for i in 0..n {
                d_acc += self.bank.step_exact_simd_with_dissipation(None);
                if !self.bank.lossless_audit && self.expr > 0.0 {
                    let p_before = self.bank.p[0];
                    let dp = 0.002 * self.expr * (if p_before >= 0.0 { 1.0 } else { -1.0 });
                    self.bank.p[0] = p_before + dp;
                    // Exact analytical mechanical impulse work on unit-mass mode: dp * v_mid.
                    w_acc += dp * (p_before + 0.5 * dp);
                }
                let s = (0.4 * self.bank.p[0]) as f32;
                out_l[i] = s;
                out_r[i] = s;
            }
            self.dissip_j = d_acc;
            self.work_j = if self.lie_about_work { 0.0 } else { w_acc };
        }
        fn set_lossless_audit(&mut self, enabled: bool) {
            self.bank.set_lossless_audit(enabled);
        }
        fn energy_ledger(&self) -> EnergyLedger {
            EnergyLedger {
                linear_j: self.bank.hamiltonian_energy_j(),
                nonlinear_j: 0.0,
                wave_j: 0.0,
                dissipated_j: self.dissip_j,
                external_work_j: self.work_j,
            }
        }
        fn primitive_usage(&self) -> PrimitiveUsageCounters {
            self.bank.usage_counters()
        }
        fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
            None
        }
    }

    let make = |lie: bool| SelfSustainedDummy {
        bank: ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: (1..=8).map(|k| 261.63 * k as f64).collect(),
                sigma_s_inv: vec![4.0; 8],
                inv_mass: vec![1.0; 8],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            48_000.0,
        )
        .unwrap(),
        sr: 48_000.0,
        expr: 0.7,
        dissip_j: 0.0,
        work_j: 0.0,
        lie_about_work: lie,
    };

    let cfg = OracleConfig {
        regime: InstrumentRegime::SelfSustained,
        lossless_steps: 2_048,
        dissipative_steps: 2_048,
        required_primitives: RequiredPrimitives::modal_only(),
        ..OracleConfig::default()
    };

    let mut honest = make(false);
    let r_ok = audit_instrument(&mut honest, &cfg);
    assert!(
        r_ok.g3_dissipative.passed,
        "exact power balance failed: {:?}",
        r_ok.g3_dissipative
    );

    let mut liar = make(true);
    let r_bad = audit_instrument(&mut liar, &cfg);
    assert!(
        !r_bad.g3_dissipative.passed,
        "G3 must reject unbudgeted external work"
    );
}

#[test]
fn g5_modal_body_table_passivity_and_cubecl_parity_work() {
    let sr = 48_000.0_f64;
    let dt = 1.0 / sr;
    let um = 256_usize;
    let fc = 16_usize;
    let config = ModalBodyConfig::general_body(um as u32, GpuMixerKind::Fwht16, 128, false);

    let mut upper = vec![0.0_f64; um * 7];
    for m in 0..um {
        let f_hz = 120.0 * (10_000.0 / 120.0_f64).powf(m as f64 / (um - 1) as f64);
        let a = (0.5 * TAU * f_hz * dt).tan();
        let (dm1, sn) = ModalBodyTables::cayley_dm1_sin(a);
        let dc = (-(2.5 + 0.0015 * f_hz) * dt).exp();
        upper[m] = dm1;
        upper[um + m] = sn;
        upper[2 * um + m] = dc;
        upper[3 * um + m] = 0.05 / (1.0 + 0.02 * m as f64);
        upper[4 * um + m] = 0.02 / (1.0 + 0.02 * m as f64);
        upper[5 * um + m] = if m % 2 == 0 { 0.04 } else { -0.02 };
        upper[6 * um + m] = if m % 2 == 0 { -0.02 } else { 0.04 };
    }
    let fdn_lens: Vec<u32> = [
        43, 53, 59, 67, 73, 83, 89, 97, 103, 109, 113, 127, 131, 139, 149, 157,
    ]
    .to_vec();
    let mut fdn_params = vec![0.0_f64; fc * 5 + 2];
    for c in 0..fc {
        let phi = 0.06_f64;
        fdn_params[c] = phi.cos();
        fdn_params[fc + c] = phi.sin();
        fdn_params[2 * fc + c] = 0.992;
        fdn_params[3 * fc + c] = 0.02;
        fdn_params[4 * fc + c] = -0.02;
    }
    fdn_params[5 * fc] = 1.0;
    fdn_params[5 * fc + 1] = 0.0;

    let tables = ModalBodyTables {
        upper_params_soa: upper,
        core_rad_soa: Vec::new(),
        fdn_lens,
        fdn_params_soa: fdn_params,
    };

    let tbl_gate = audit_modal_body_tables_passivity(&config, &tables);
    assert!(
        tbl_gate.passed,
        "table passivity failed: {:?}",
        tbl_gate.reasons
    );

    let parity = audit_modal_body_gpu_parity(config, &tables, sr, 24, 0.05, false);
    assert!(
        parity.passed,
        "G5 CPU vs CubeCL parity failed: {:?}",
        parity
    );
    if parity.gpu_available {
        assert!(parity.gpu_dispatches >= 24);
        assert!(parity.early_16band_mae_db < 0.05);
        assert!(parity.sustain_16band_mae_db < 0.05);
    }
}
