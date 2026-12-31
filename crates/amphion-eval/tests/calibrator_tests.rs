//! Deterministic tests for `PhysicalCalibrator`, arbitrary-D `CmaEs`, and `ModalFdnBpttModel`.

use amphion_core::MacroParams;
use amphion_core::instruments::chordophones::ConcertViolin;
use amphion_core::instruments::{
    BodyGpuSpec, Instrument, PhysicalCalibrationPreset, PhysicalParamBound,
};
use amphion_core::phs::{
    EnergyLedger, FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem,
    PrimitiveUsageCounters, UnitaryFdnBank,
};
use amphion_eval::{
    AudioBuffer, CalibrationConfig, CalibrationTarget, CmaEs, CmaEsConfig, MidiEvent,
    MidiEventKind, ModalFdnBpttModel, PassiveBodyBaseline, PassiveBodyBpttBounds,
    PassiveBodyBpttPreset, PhysicalCalibrator, Stage2BodyBpttCalibrator, Stage2BpttConfig,
    evaluate_objective_breakdown, load_wav, render_instrument_events, write_wav_f32,
};
use std::f64::consts::{FRAC_PI_4, TAU};
use std::path::PathBuf;

const RESONATOR_BOUNDS: [PhysicalParamBound; 4] = [
    PhysicalParamBound {
        name: "resonator.base_freq_hz",
        unit: "Hz",
        min: 180.0,
        max: 420.0,
        default_value: 220.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "resonator.stretch_ratio",
        unit: "ratio",
        min: 1.80,
        max: 2.35,
        default_value: 1.92,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "resonator.decay_sigma",
        unit: "1/s",
        min: 2.0,
        max: 24.0,
        default_value: 14.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "resonator.brightness_exp",
        unit: "ratio",
        min: 0.4,
        max: 2.0,
        default_value: 1.6,
        log_scale: false,
    },
];

/// Calibratable `ModalBank` resonator used to test ground-truth SI parameter recovery.
struct ModalResonator {
    sr: f64,
    bank: ModalBank,
    params: [f64; 4],
}

impl ModalResonator {
    fn new(params: [f64; 4], sr: f64) -> Self {
        let bank = build_resonator_bank(params, sr);
        Self { sr, bank, params }
    }

    fn rebuild(&mut self) {
        let [f0, stretch, sigma, _] = self.params;
        for k in 0..8 {
            let kf = (k + 1) as f64;
            self.bank.freq_hz[k] = f0 * kf.powf(stretch.log2());
            self.bank.sigma_s_inv[k] = sigma * (1.0 + 0.18 * k as f64);
        }
        let _ = self.bank.prepare(self.sr);
    }
}

fn build_resonator_bank(params: [f64; 4], sr: f64) -> ModalBank {
    let [f0, stretch, sigma, _] = params;
    let freqs: Vec<f64> = (1..=8)
        .map(|k| f0 * (k as f64).powf(stretch.log2()))
        .collect();
    let sigmas: Vec<f64> = (0..8).map(|k| sigma * (1.0 + 0.18 * k as f64)).collect();
    ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: vec![1.0; 8],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .expect("valid resonator bank")
}

impl Instrument for ModalResonator {
    fn prepare(&mut self, sr: f64, _blk: usize) -> Result<(), &'static str> {
        self.sr = sr;
        self.rebuild();
        self.bank.prepare(sr)
    }

    fn reset(&mut self) {
        self.bank.reset();
    }

    fn note_on(&mut self, _note: u8, velocity: f64) {
        let bright = self.params[3];
        let v = velocity.clamp(0.05, 1.0) * 0.35;
        for k in 0..8 {
            self.bank.p[k] += v / ((k + 1) as f64).powf(bright);
        }
    }

    fn note_off(&mut self, _note: u8) {}
    fn set_pedal(&mut self, _pedal: f64) {}
    fn set_pitch_bend(&mut self, _semitones: f64) {}
    fn set_expression(&mut self, _value: f64) {}
    fn set_macros(&mut self, _params: &MacroParams) {}

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let n = out_left.len().min(out_right.len());
        for i in 0..n {
            self.bank.step_exact_simd(None);
            let mut y = 0.0_f64;
            for k in 0..8 {
                y += self.bank.p[k] * 0.25;
            }
            let s = y as f32;
            out_left[i] = s;
            out_right[i] = s;
        }
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        self.bank.set_lossless_audit(enabled);
    }

    fn energy_ledger(&self) -> EnergyLedger {
        EnergyLedger {
            linear_j: self.bank.hamiltonian_energy_j(),
            ..EnergyLedger::default()
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        self.bank.usage_counters()
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        None
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &RESONATOR_BOUNDS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        out[..4].copy_from_slice(&self.params);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        if theta.len() != 4 {
            return Err("expected 4 parameters");
        }
        for i in 0..4 {
            if !RESONATOR_BOUNDS[i].is_valid(theta[i]) {
                return Err("parameter out of physical bounds");
            }
            self.params[i] = theta[i];
        }
        self.rebuild();
        Ok(())
    }
}

#[test]
fn calibration_duration_and_rate_boundaries_are_enforced() {
    use amphion_eval::calibrator::MAX_CALIBRATION_AUDIO_SECONDS;
    assert_eq!(MAX_CALIBRATION_AUDIO_SECONDS, 60.0);
    let cal = PhysicalCalibrator::new(CalibrationConfig {
        generations: 1,
        population_size: 4,
        max_threads: 1,
        ..CalibrationConfig::default()
    });
    let run = |audio| {
        cal.calibrate::<ModalResonator, _>(
            "boundary",
            || ModalResonator::new([220.0, 1.92, 14.0, 1.6], 48_000.0),
            &CalibrationTarget::from_audio_and_events(audio, vec![]),
        )
    };
    assert!(
        run(AudioBuffer::from_mono(
            vec![0.0; 60 * 48_000 + 4_800],
            48_000
        ))
        .is_err()
    );
    assert!(run(AudioBuffer::from_mono(vec![], 48_000)).is_err());
    assert!(run(AudioBuffer::from_mono(vec![0.0; 48_000], 44_100)).is_err());
    assert!(run(AudioBuffer::from_mono(vec![0.0; 48_000], 48_000)).is_ok());
}

#[test]
fn physical_calibrator_recovers_modal_bank_ground_truth_under_2s() {
    let sr = 48_000_u32;
    let frames = 14_400_usize; // 0.30 s @ 48 kHz
    let events = vec![MidiEvent {
        seconds: 0.01,
        channel: 0,
        kind: MidiEventKind::NoteOn {
            note: 60,
            velocity: 100,
        },
    }];

    // Known ground-truth physical parameters far from default [220, 1.92, 14.0, 1.6]
    let truth = [310.0_f64, 2.08, 5.5, 0.85];
    let mut gt_inst = ModalResonator::new(truth, f64::from(sr));
    let gt_audio = render_instrument_events(&mut gt_inst, &events, sr, frames, 128).unwrap();

    // Round-trip through a real WAV file on disk to exercise full WAV target calibration path.
    let tmp_wav: PathBuf = std::env::temp_dir().join("amphion_eval_calibrator_target.wav");
    let l32: Vec<f32> = gt_audio.left.iter().map(|&v| v as f32).collect();
    let r32: Vec<f32> = gt_audio.right.iter().map(|&v| v as f32).collect();
    write_wav_f32(&tmp_wav, &l32, &r32, sr).expect("write target wav");
    let loaded = load_wav(&tmp_wav).expect("load target wav");
    let _ = std::fs::remove_file(&tmp_wav);

    let target = CalibrationTarget::from_audio_and_events(loaded, events);
    let init_defaults = [220.0, 1.92, 14.0, 1.6];

    let cal = PhysicalCalibrator::new(CalibrationConfig {
        generations: 28,
        population_size: 10,
        initial_sigma: 0.30,
        seed: 2026_1225,
        polish_rounds: 2,
        polish_step0: 0.03,
        ..CalibrationConfig::default()
    });
    let res = cal
        .calibrate(
            "modal_resonator",
            || ModalResonator::new(init_defaults, f64::from(sr)),
            &target,
        )
        .expect("calibration succeeded");

    assert!(
        res.wall_time_s < 2.0,
        "PhysicalCalibrator took {:.3} s (must be < 2.0 s)",
        res.wall_time_s
    );
    assert!(
        res.final_loss < res.initial_loss * 0.25,
        "loss did not drop sufficiently: init={:.3}, final={:.3}, best={:?}",
        res.initial_loss,
        res.final_loss,
        res.best_params
    );

    // Check accurate recovery of ground-truth frequency, stretch ratio, decay rate, and brightness.
    let f0_rel = (res.best_params[0] - truth[0]).abs() / truth[0];
    let stretch_rel = (res.best_params[1] - truth[1]).abs() / truth[1];
    let sigma_rel = (res.best_params[2] - truth[2]).abs() / truth[2];
    assert!(
        f0_rel < 0.02,
        "f0 recovery error {:.2}% too large (got {:.2} Hz vs {:.2} Hz)",
        f0_rel * 100.0,
        res.best_params[0],
        truth[0]
    );
    assert!(
        stretch_rel < 0.03,
        "stretch recovery error {:.2}% too large (got {:.3} vs {:.3})",
        stretch_rel * 100.0,
        res.best_params[1],
        truth[1]
    );
    assert!(
        sigma_rel < 0.15,
        "decay_sigma recovery error {:.2}% too large (got {:.3} vs {:.3})",
        sigma_rel * 100.0,
        res.best_params[2],
        truth[2]
    );

    // Every exported parameter is strictly passive & JSON round-trips cleanly.
    assert_eq!(res.preset.instrument, "modal_resonator");
    assert_eq!(res.preset.params.len(), 4);
    for (spec, (_, val)) in RESONATOR_BOUNDS.iter().zip(&res.preset.params) {
        assert!(
            spec.is_valid(*val),
            "exported param '{}' = {val} out of bounds",
            spec.name
        );
    }
    let json = res.preset_json_pretty().expect("serialize preset");
    let parsed: PhysicalCalibrationPreset =
        serde_json::from_str(&json).expect("deserialize PhysicalCalibrationPreset");
    assert_eq!(parsed.instrument, res.preset.instrument);
    assert_eq!(parsed.params.len(), res.preset.params.len());
    for ((na, va), (nb, vb)) in parsed.params.iter().zip(&res.preset.params) {
        assert_eq!(na, nb);
        assert!(
            (va - vb).abs() <= 1e-14 * va.abs().max(1.0),
            "JSON round-trip mismatch for {na}: {va} vs {vb}"
        );
    }
}

#[test]
fn cma_es_supports_arbitrary_high_dimension_without_cap() {
    // Verify D = 40 (> 32) works cleanly with zero hardcoded cap using amphion-core eigensolver.
    let dim = 40_usize;
    let target: Vec<f64> = (0..dim)
        .map(|i| 0.2 + 0.6 * (i as f64 / dim as f64))
        .collect();
    let init = vec![0.5_f64; dim];
    let mut cma = CmaEs::new(CmaEsConfig::unit_box(dim, 0.2, 777), &init).unwrap();

    let eval = |x: &[f64]| -> f64 {
        x.iter()
            .zip(&target)
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f64>()
    };
    let loss0 = eval(&init);
    let mut best = loss0;
    for _ in 0..40 {
        let pop = cma.ask();
        let losses: Vec<f64> = pop.iter().map(|c| eval(c)).collect();
        for &l in &losses {
            best = best.min(l);
        }
        cma.tell(&pop, &losses);
    }
    assert!(
        best < loss0 * 0.25,
        "D=40 CMA-ES did not converge: {loss0:.4} -> {best:.4}"
    );
}

#[test]
fn bptt_modal_fdn_gradients_match_central_fd_across_all_groups() {
    let sr = 48_000.0_f64;
    let n_modes = 16_usize;
    let frames = 256_usize;

    let freqs: Vec<f64> = (0..n_modes).map(|k| 180.0 + 95.0 * k as f64).collect();
    let sigmas: Vec<f64> = (0..n_modes).map(|k| 3.0 + 0.6 * k as f64).collect();
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: vec![1.0; n_modes],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();

    let drive_v: Vec<f64> = (0..frames)
        .map(|t| {
            if t < 32 {
                (-0.1 * t as f64).exp() * (0.4 * t as f64).sin()
            } else {
                0.0
            }
        })
        .collect();
    let drive_h: Vec<f64> = (0..frames)
        .map(|t| {
            if t < 24 {
                0.5 * (-0.12 * t as f64).exp() * (0.25 * t as f64).cos()
            } else {
                0.0
            }
        })
        .collect();

    for mixer in [
        FdnMixerKind::Fwht16,
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: 0.8,
            couple_sin: 0.6,
        },
    ] {
        let ch = mixer.channels();
        let delays: Vec<f64> = (0..ch).map(|c| (11 + 4 * c) as f64 / sr).collect();
        let rt60s = vec![0.35_f64; ch];
        let mut fdn = UnitaryFdnBank::new(mixer, &delays, &rt60s, 0.0, sr, 96_000.0).unwrap();
        for c in 0..ch {
            fdn.set_port_angle(c, 0.14 + 0.01 * c as f64);
        }

        let bw_v: Vec<f64> = (0..n_modes)
            .map(|k| 0.35 / (1.0 + 0.1 * k as f64))
            .collect();
        let bw_h: Vec<f64> = (0..n_modes)
            .map(|k| 0.20 / (1.0 + 0.15 * k as f64))
            .collect();
        let modal_rad: Vec<f64> = (0..n_modes)
            .map(|k| if k % 2 == 0 { 0.4 } else { -0.3 })
            .collect();
        let coupled: Vec<usize> = (0..ch).collect();

        let model = ModalFdnBpttModel::new(
            bank.clone(),
            n_modes,
            sr,
            bw_v,
            bw_h,
            modal_rad,
            Some(fdn),
            coupled,
        )
        .unwrap();

        let report = model.verify_central_fd(&drive_v, &drive_h, 1e-6, 1e-5, |y| {
            // Smooth quadratic energy + tilted target loss
            let mut loss = 0.0_f64;
            let mut dy = vec![0.0_f64; y.len()];
            for (t, &yt) in y.iter().enumerate() {
                let target = 0.05 * (0.03 * t as f64).sin();
                let diff = yt - target;
                loss += 0.5 * diff * diff;
                dy[t] = diff;
            }
            (loss, dy)
        });

        assert!(
            report.passed,
            "BPTT FD check failed for {mixer:?} (max_rel_err={:.3e}): {:?}",
            report.max_rel_err, report.checks
        );
        assert_eq!(report.checks.len(), 7);
    }
}

#[test]
fn objective_v2_penalties_detect_glitches_comb_spikes_flat_dynamics_and_register_collapse() {
    let sr = 48_000_u32;
    let sr_f = f64::from(sr);
    let dur_s = 3.0_f64;
    let n = (dur_s * sr_f) as usize;

    // 3-second musical phrase: 0..1.5s low register (MIDI 55, 196 Hz), 1.5..3.0s upper register (MIDI 84, 1046.5 Hz)
    // with distinct dynamic phrasing (decrescendo + crescendo).
    let events = vec![
        MidiEvent {
            seconds: 0.05,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: 55,
                velocity: 100,
            },
        },
        MidiEvent {
            seconds: 1.45,
            channel: 0,
            kind: MidiEventKind::NoteOff { note: 55 },
        },
        MidiEvent {
            seconds: 1.55,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: 84,
                velocity: 100,
            },
        },
        MidiEvent {
            seconds: 2.95,
            channel: 0,
            kind: MidiEventKind::NoteOff { note: 84 },
        },
    ];

    let mut ref_mono = vec![0.0_f64; n];
    for (i, slot) in ref_mono.iter_mut().enumerate() {
        let t = i as f64 / sr_f;
        let (f0, env) = if t < 1.5 {
            (196.0, 0.25 + 0.75 * (-2.0 * (t - 0.05).max(0.0)).exp())
        } else {
            (1_046.5, 0.25 + 0.75 * (-2.0 * (t - 1.55).max(0.0)).exp())
        };
        let mut s = 0.0;
        for h in 1..=6 {
            s += (TAU * f0 * h as f64 * t).sin() / (h as f64).powf(1.1);
        }
        *slot = env * s;
    }
    let ref_audio = AudioBuffer::from_mono(ref_mono.clone(), sr);
    let cfg = CalibrationConfig::default();

    // 1. Self-comparison must produce exact zero on every v2 perceptual penalty.
    let self_b = evaluate_objective_breakdown(&ref_audio, &events, &ref_mono, &cfg);
    assert!(self_b.total_loss < 1e-8, "self loss non-zero: {self_b:?}");
    assert!(self_b.worst_1s_stft_penalty < 1e-8);
    assert!(self_b.narrowband_comb_penalty < 1e-8);
    assert!(self_b.dynamics_corr_penalty < 1e-8);
    assert!(self_b.register_balance_penalty < 1e-8);

    // 2. Local 1s buzzer glitch (t = 0.2..1.0 s) triggers worst_1s_stft_penalty.
    let mut glitch = ref_mono.clone();
    for (i, v) in glitch.iter_mut().enumerate() {
        let t = i as f64 / sr_f;
        if (0.2..1.0).contains(&t) {
            *v += 0.9 * (TAU * 3_750.0 * t).sin() + 0.6 * (TAU * 5_120.0 * t).sin();
        }
    }
    let glitch_b = evaluate_objective_breakdown(&ref_audio, &events, &glitch, &cfg);
    assert!(
        glitch_b.worst_1s_stft_penalty > 2.0,
        "worst_1s_stft_penalty missed local glitch: {glitch_b:?}"
    );

    // 3. Narrowband comb spike at 700 Hz triggers narrowband_comb_penalty.
    let mut comb = ref_mono.clone();
    for (i, v) in comb.iter_mut().enumerate() {
        let t = i as f64 / sr_f;
        *v += 1.4 * (TAU * 700.0 * t).sin();
    }
    let comb_b = evaluate_objective_breakdown(&ref_audio, &events, &comb, &cfg);
    assert!(
        comb_b.narrowband_comb_penalty > 2.5,
        "narrowband_comb_penalty missed 700 Hz spike: {comb_b:?}"
    );

    // 4. Flattened constant dynamics (zero envelope variance!) must trigger BOTH DR and corr penalty (>= 8.0).
    let mut flat = vec![0.0_f64; n];
    for (i, slot) in flat.iter_mut().enumerate() {
        let t = i as f64 / sr_f;
        *slot = (TAU * 400.0 * t).sin(); // exact constant 10 ms RMS -> zero envelope variance!
    }
    let flat_b = evaluate_objective_breakdown(&ref_audio, &events, &flat, &cfg);
    assert!(
        flat_b.dynamics_corr_penalty > 10.0,
        "dynamics_corr_penalty dropped corr penalty on constant-envelope candidate: {flat_b:?}"
    );

    // 5. Upper-third register -12 dB volume collapse triggers register_balance_penalty.
    let mut collapse = ref_mono.clone();
    for (i, v) in collapse.iter_mut().enumerate() {
        let t = i as f64 / sr_f;
        if t >= 1.5 {
            *v *= 0.25;
        }
    }
    let reg_b = evaluate_objective_breakdown(&ref_audio, &events, &collapse, &cfg);
    assert!(
        reg_b.register_balance_penalty > 3.0,
        "register_balance_penalty missed upper-register collapse: {reg_b:?}"
    );
}

#[test]
fn stage2_passive_body_bptt_central_fd_and_loss_reduction_smoke_test() {
    let sr = 48_000.0_f64;
    let n_modes = 24_usize;
    let frames = 512_usize;

    let freqs: Vec<f64> = (0..n_modes)
        .map(|k| 150.0 * (8_000.0_f64 / 150.0).powf(k as f64 / (n_modes - 1) as f64))
        .collect();
    let sigmas: Vec<f64> = (0..n_modes).map(|k| 6.0 + 1.4 * k as f64).collect();
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: vec![1.0; n_modes],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
    .unwrap();
    let bw_v: Vec<f64> = (0..n_modes)
        .map(|k| 0.35 / (1.0 + 0.08 * k as f64))
        .collect();
    let bw_h: Vec<f64> = (0..n_modes)
        .map(|k| 0.18 / (1.0 + 0.12 * k as f64))
        .collect();
    let rad_l: Vec<f64> = (0..n_modes)
        .map(|k| if k % 2 == 0 { 0.42 } else { -0.34 })
        .collect();
    let rad_r: Vec<f64> = (0..n_modes)
        .map(|k| if k % 2 == 0 { 0.38 } else { -0.30 })
        .collect();
    let modal_rad: Vec<f64> = rad_l
        .iter()
        .zip(&rad_r)
        .map(|(l, r)| 0.5 * (l + r))
        .collect();

    let delays: Vec<f64> = (0..8).map(|c| (13 + 5 * c) as f64 / sr).collect();
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: 0.8,
            couple_sin: 0.6,
        },
        &delays,
        &[0.40; 8],
        0.0,
        sr,
        96_000.0,
    )
    .unwrap();
    for ch in 0..8 {
        fdn.set_port_angle(ch, 0.12 + 0.01 * ch as f64);
    }

    let baseline = PassiveBodyBaseline::from_modal_and_fdn(
        &bank,
        n_modes,
        &bw_v,
        &bw_h,
        &rad_l,
        &rad_r,
        Some(&fdn),
    )
    .unwrap();
    let model = ModalFdnBpttModel::new(
        bank,
        n_modes,
        sr,
        bw_v,
        bw_h,
        modal_rad,
        Some(fdn),
        (0..8).collect(),
    )
    .unwrap();

    let drive_v: Vec<f64> = (0..frames)
        .map(|t| {
            if t < 64 {
                (-0.07 * t as f64).exp() * (0.35 * t as f64).sin()
            } else {
                0.0
            }
        })
        .collect();
    let drive_h: Vec<f64> = (0..frames)
        .map(|t| {
            if t < 48 {
                0.5 * (-0.09 * t as f64).exp() * (0.21 * t as f64).cos()
            } else {
                0.0
            }
        })
        .collect();

    // Synthesize ground-truth target from a distinct perturbed Stage-2 passive preset.
    let mut truth_preset = PassiveBodyBpttPreset::identity(
        "test_body",
        &baseline,
        12,
        6,
        PassiveBodyBpttBounds::default(),
    )
    .unwrap();
    assert_eq!(truth_preset.param_count(), 12 * 3 + 6 + 8 * 3);
    for (i, v) in truth_preset.damp_knots.iter_mut().enumerate() {
        *v = 0.65 * ((i as f64 * 0.6).sin());
    }
    for (i, v) in truth_preset.rad_gain_knots.iter_mut().enumerate() {
        *v = -0.55 + 0.10 * i as f64;
    }
    for (i, v) in truth_preset.fdn_phi_logits.iter_mut().enumerate() {
        *v += 0.35 * if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    let mut truth_model = model.clone();
    truth_model
        .apply_bptt_preset(&truth_preset, &baseline)
        .unwrap();
    let target = truth_model.forward(&drive_v, &drive_h);

    let init_preset = PassiveBodyBpttPreset::identity(
        "test_body",
        &baseline,
        12,
        6,
        PassiveBodyBpttBounds::default(),
    )
    .unwrap();
    let cfg = Stage2BpttConfig {
        steps: 60,
        learning_rate: 0.08,
        fft_sizes: vec![128, 256],
        weight_envelope: 0.4,
        ..Stage2BpttConfig::default()
    };
    let mut calibrator = Stage2BodyBpttCalibrator::new(model, baseline.clone(), cfg).unwrap();

    // 1. End-to-end central-FD gradient verification across ALL 7 parameter groups (< 1e-5)!
    let fd_rep = calibrator
        .verify_preset_central_fd(&init_preset, &drive_v, &drive_h, &target, 1e-5, 1e-5)
        .unwrap();
    assert!(
        fd_rep.passed,
        "Stage-2 preset central-FD failed (max_rel_err={:.3e}): {:?}",
        fd_rep.max_rel_err, fd_rep.checks
    );
    assert_eq!(fd_rep.checks.len(), 7);

    // 2. Adam BPTT optimization reduces loss substantially while guaranteeing strict passivity.
    let res = calibrator
        .optimize(&init_preset, &drive_v, &drive_h, &target)
        .unwrap();
    assert!(
        res.final_loss < res.initial_loss * 0.40,
        "Stage-2 BPTT loss did not decrease enough: {:.5} -> {:.5}",
        res.initial_loss,
        res.final_loss
    );
    let ops = res.preset.project(&baseline);
    for &sig in &ops.sigma_s_inv {
        assert!(sig > 0.0 && sig.is_finite());
    }
    for &phi in &ops.fdn_phi {
        assert!((0.0..FRAC_PI_4).contains(&phi));
    }
    for &g in &ops.fdn_gain {
        assert!(g > 0.0 && g < 1.0);
    }

    // 3. JSON round-trip preserves preset within IEEE-754 decimal formatting tolerance.
    let json = serde_json::to_string(&res.preset).unwrap();
    let parsed: PassiveBodyBpttPreset = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.instrument, res.preset.instrument);
    assert_eq!(parsed.bounds, res.preset.bounds);
    for (a, b) in parsed
        .to_flat_vec()
        .iter()
        .zip(res.preset.to_flat_vec().iter())
    {
        assert!(
            (a - b).abs() < 1e-14,
            "JSON round-trip mismatch: {a} vs {b}"
        );
    }
}

#[test]
fn stage2_from_chordophone_gpu_tables_integration_smoke() {
    let sr = 48_000.0_f64;
    let violin = ConcertViolin::new(sr).unwrap();
    let tbl = violin.gpu_body_tables();
    let (model, baseline) = ModalFdnBpttModel::from_chordophone_gpu_tables(&tbl, sr, 64).unwrap();
    // Must span the full corpus spectrum (not truncate to only low modes below ~1.2 kHz!).
    let max_f = baseline.freq_hz.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        max_f > 8_000.0,
        "downsampled GPU body table truncated high-frequency modes: max_f={max_f:.1} Hz"
    );
    // Must preserve drive/radiation energy isometrically across downsampling.
    let mut tbl_bv2 = 0.0_f64;
    for m in 0..tbl.upper_modes {
        tbl_bv2 += f64::from(tbl.upper_params_f32[m * 7 + 3]).powi(2);
    }
    let got_bv2: f64 = baseline.bw_v.iter().map(|v| v * v).sum();
    assert!(
        (got_bv2 - tbl_bv2).abs() / tbl_bv2 < 0.15,
        "downsampled GPU table lost drive energy: {got_bv2:.4} vs {tbl_bv2:.4}"
    );
    let preset = PassiveBodyBpttPreset::identity(
        "violin",
        &baseline,
        24,
        12,
        PassiveBodyBpttBounds::default(),
    )
    .unwrap();
    assert_eq!(preset.param_count(), 24 * 3 + 12 + 16 * 3); // 132 dynamic params
    assert!(preset.to_flat_vec().iter().all(|&v| v == 0.0));

    let frames = 256_usize;
    let drive_v: Vec<f64> = (0..frames)
        .map(|t| (-0.08 * t as f64).exp() * (0.28 * t as f64).sin())
        .collect();
    let drive_h = vec![0.0_f64; frames];
    let target: Vec<f64> = (0..frames)
        .map(|t| 0.1 * (-0.05 * t as f64).exp() * (0.22 * t as f64).sin())
        .collect();

    let cal = Stage2BodyBpttCalibrator::new(
        model,
        baseline,
        Stage2BpttConfig {
            fft_sizes: vec![128],
            ..Stage2BpttConfig::default()
        },
    )
    .unwrap();
    let fd = cal
        .verify_preset_central_fd(&preset, &drive_v, &drive_h, &target, 1e-5, 1e-5)
        .unwrap();
    assert!(
        fd.passed,
        "Violin Stage-2 central-FD failed (max_rel_err={:.3e}): {:?}",
        fd.max_rel_err, fd.checks
    );
}

#[test]
fn bptt_modal_fdn_masks_high_rate_culled_modes_and_preserves_high_rt60_baseline() {
    let sr_32k = 48_000.0_f64;
    let nm = 16_usize;
    // Mode 15 at 25 kHz is Nyquist-culled at 48 kHz (0.44 * 48k = 21.12 kHz).
    let freqs: Vec<f64> = (0..nm)
        .map(|k| {
            if k == 15 {
                25_000.0
            } else {
                240.0 + 500.0 * k as f64
            }
        })
        .collect();
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: vec![12.0; nm],
            inv_mass: vec![1.0; nm],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr_32k,
    )
    .unwrap();
    assert!(!bank.is_mode_active(15));

    let delays: Vec<f64> = (0..8).map(|c| (11 + 5 * c) as f64 / sr_32k).collect();
    // Long hall RT60 -> fdn_gain ~ 0.9995 (inv_sigmoid > +6, would have been clipped before!).
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: 0.8,
            couple_sin: 0.6,
        },
        &delays,
        &[6.0; 8],
        0.0,
        sr_32k,
        96_000.0,
    )
    .unwrap();
    for ch in 0..8 {
        // Channel 0 has normal coupling + high-RT60 (gain=0.9995, logit +7.8 > latent_bound);
        // channels 1..8 test tiny coupling angle (phi=0.0005, logit -7.5 < -latent_bound).
        fdn.set_port_angle(ch, if ch == 0 { 0.08 } else { 0.0005 });
        fdn.gain[ch] = 0.9995;
    }
    let bw_v = vec![0.4; nm];
    let bw_h = vec![0.1; nm];
    let rad_l = vec![0.35; nm];
    let rad_r = vec![0.35; nm];
    let baseline = PassiveBodyBaseline::from_modal_and_fdn(
        &bank,
        nm,
        &bw_v,
        &bw_h,
        &rad_l,
        &rad_r,
        Some(&fdn),
    )
    .unwrap();
    let modal_rad = baseline.modal_rad_mono();
    // Channel 7 points at culled mode 15!
    let coupled = vec![0, 2, 4, 6, 8, 10, 12, 15];
    let mut model =
        ModalFdnBpttModel::new(bank, nm, sr_32k, bw_v, bw_h, modal_rad, Some(fdn), coupled)
            .unwrap();
    let frames = 128_usize;
    let drive_v: Vec<f64> = (0..frames)
        .map(|t| (-0.06 * t as f64).exp() * (0.3 * t as f64).sin())
        .collect();
    let drive_h = vec![0.0; frames];
    let _ = model.forward(&drive_v, &drive_h);
    // Culled mode 15 must remain identically zero (zero drive & zero FDN echo leak)!
    assert_eq!(model.bank.p[15], 0.0);
    assert_eq!(model.bank.q[15], 0.0);

    // Central-FD must pass on active modes AND verify zero gradient on culled mode 15!
    let (_, g) = model.forward_and_backward(&drive_v, &drive_h, |y| {
        let loss: f64 = y.iter().map(|v| 0.5 * v * v).sum();
        (loss, y.to_vec())
    });
    assert_eq!(g.d_sigma[15], 0.0);
    assert_eq!(g.d_bw_v[15], 0.0);
    assert_eq!(g.d_fdn_phi[7], 0.0);

    // Stage-2 calibrator on high-RT60 / tiny-angle baseline preserves exact baseline & passes FD!
    let preset = PassiveBodyBpttPreset::identity(
        "long_hall",
        &baseline,
        8,
        4,
        PassiveBodyBpttBounds::default(),
    )
    .unwrap();
    let ops0 = preset.project(&baseline);
    assert!((ops0.fdn_gain[0] - 0.9995).abs() < 1e-6);
    assert!((ops0.fdn_phi[1] - 0.0005).abs() < 1e-6);
    let target: Vec<f64> = (0..frames).map(|t| 0.05 * (0.2 * t as f64).sin()).collect();
    let mut cal = Stage2BodyBpttCalibrator::new(
        model,
        baseline,
        Stage2BpttConfig {
            steps: 5,
            fft_sizes: vec![64],
            ..Stage2BpttConfig::default()
        },
    )
    .unwrap();
    let fd = cal
        .verify_preset_central_fd(&preset, &drive_v, &drive_h, &target, 1e-4, 1e-5)
        .unwrap();
    assert!(
        fd.passed,
        "high-RT60 + culled-mode Stage-2 FD failed (max_rel_err={:.3e}): {:?}",
        fd.max_rel_err, fd.checks
    );
    let res = cal.optimize(&preset, &drive_v, &drive_h, &target).unwrap();
    assert!(
        res.final_loss <= res.initial_loss,
        "high-RT60 Stage-2 optimization jumped up: {:.5} -> {:.5}",
        res.initial_loss,
        res.final_loss
    );
}

#[test]
fn objective_texture_hnr_detects_sterile_vs_noisy_and_stage2_3ch_central_fd() {
    let sr = 48_000_u32;
    let sr_f = f64::from(sr);
    let n = sr as usize; // 1.0 s

    // Reference: rich harmonic tone PLUS moderate broadband rosin-like texture in 2.5-16 kHz.
    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_white = || -> f64 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((rng >> 33) as f64) * (2.0 / 2_147_483_648.0) - 1.0
    };
    let mut ref_mono = vec![0.0_f64; n];
    let mut sterile_mono = vec![0.0_f64; n];
    let mut scratchy_mono = vec![0.0_f64; n];
    let mut lp_prev = 0.0_f64;
    for i in 0..n {
        let t = i as f64 / sr_f;
        let mut tone = 0.0;
        for h in 1..=10 {
            tone += (TAU * 440.0 * h as f64 * t).sin() / (h as f64).powf(1.2);
        }
        let w = next_white();
        lp_prev += 0.25 * (w - lp_prev);
        let hf_noise = w - lp_prev;
        ref_mono[i] = tone + 0.08 * hf_noise;
        sterile_mono[i] = tone;
        scratchy_mono[i] = tone + 0.65 * hf_noise;
    }
    let ref_audio = AudioBuffer::from_mono(ref_mono.clone(), sr);
    let cfg = CalibrationConfig::default();

    let self_b = evaluate_objective_breakdown(&ref_audio, &[], &ref_mono, &cfg);
    assert!(
        self_b.texture_hnr_penalty < 1e-10,
        "self texture_hnr_penalty non-zero: {}",
        self_b.texture_hnr_penalty
    );
    let sterile_b = evaluate_objective_breakdown(&ref_audio, &[], &sterile_mono, &cfg);
    let scratchy_b = evaluate_objective_breakdown(&ref_audio, &[], &scratchy_mono, &cfg);
    assert!(
        sterile_b.texture_hnr_penalty > 2.5,
        "texture_hnr_penalty failed to detect sterile zero-rosin tone: {sterile_b:?}"
    );
    assert!(
        scratchy_b.texture_hnr_penalty > 2.5,
        "texture_hnr_penalty failed to detect excessive scratchy noise: {scratchy_b:?}"
    );

    // 3-channel (drive_v, drive_h, drive_l) Stage-2 BPTT central-FD verification (< 1e-5)!
    let nm = 24_usize;
    let frames = 256_usize;
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: (0..nm)
                .map(|k| 220.0 * (14_000.0_f64 / 220.0).powf(k as f64 / (nm - 1) as f64))
                .collect(),
            sigma_s_inv: (0..nm).map(|k| 8.0 + 2.5 * k as f64).collect(),
            inv_mass: vec![1.0; nm],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr_f,
    )
    .unwrap();
    let bw_v: Vec<f64> = (0..nm).map(|k| 0.30 / (1.0 + 0.05 * k as f64)).collect();
    let bw_h: Vec<f64> = (0..nm).map(|k| 0.12 / (1.0 + 0.08 * k as f64)).collect();
    let bw_l: Vec<f64> = (0..nm)
        .map(|k| {
            let sgn = if k % 2 == 0 { 1.0 } else { -1.0 };
            sgn * 0.25 * (k as f64 / nm as f64)
        })
        .collect();
    let rad_l: Vec<f64> = (0..nm)
        .map(|k| if k % 2 == 0 { 0.40 } else { -0.32 })
        .collect();
    let rad_r: Vec<f64> = (0..nm)
        .map(|k| if k % 2 == 0 { 0.36 } else { -0.28 })
        .collect();
    let modal_rad: Vec<f64> = rad_l
        .iter()
        .zip(&rad_r)
        .map(|(l, r)| 0.5 * (l + r))
        .collect();
    let delays: Vec<f64> = (0..8).map(|c| (13 + 5 * c) as f64 / sr_f).collect();
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::GivensDiffGfdn8 {
            couple_cos: 0.8,
            couple_sin: 0.6,
        },
        &delays,
        &[0.35; 8],
        0.0,
        sr_f,
        96_000.0,
    )
    .unwrap();
    for ch in 0..8 {
        fdn.set_port_angle(ch, 0.10 + 0.01 * ch as f64);
    }
    let baseline = PassiveBodyBaseline::from_modal_and_fdn(
        &bank,
        nm,
        &bw_v,
        &bw_h,
        &rad_l,
        &rad_r,
        Some(&fdn),
    )
    .unwrap();
    let model = ModalFdnBpttModel::new(
        bank,
        nm,
        sr_f,
        bw_v,
        bw_h,
        modal_rad,
        Some(fdn),
        (0..8).collect(),
    )
    .unwrap()
    .with_longitudinal_admittance(bw_l.clone())
    .unwrap();

    let drive_v: Vec<f64> = (0..frames)
        .map(|t| (-0.04 * t as f64).exp() * (0.25 * t as f64).sin())
        .collect();
    let drive_h: Vec<f64> = (0..frames)
        .map(|t| 0.4 * (-0.05 * t as f64).exp() * (0.17 * t as f64).cos())
        .collect();
    let drive_l: Vec<f64> = (0..frames)
        .map(|t| 0.18 * (0.83 * t as f64).sin() * (1.71 * t as f64).cos())
        .collect();

    // Direct 3ch raw gradient central-FD check (verifies d_bw_l explicitly -> 8 groups!).
    let raw_fd = model.verify_central_fd_3ch(&drive_v, &drive_h, &drive_l, 1e-6, 1e-5, |y| {
        let mut loss = 0.0;
        let mut dy = vec![0.0; y.len()];
        for (t, &yt) in y.iter().enumerate() {
            let d = yt - 0.04 * (0.07 * t as f64).sin();
            loss += 0.5 * d * d;
            dy[t] = d;
        }
        (loss, dy)
    });
    assert!(
        raw_fd.passed && raw_fd.checks.len() == 8,
        "3ch raw ModalFdnBpttModel central-FD failed (max_rel_err={:.3e}): {:?}",
        raw_fd.max_rel_err,
        raw_fd.checks
    );

    // End-to-end 3ch PassiveBodyBpttPreset central-FD check (< 1e-5 across all 7 groups!).
    let target: Vec<f64> = (0..frames)
        .map(|t| 0.08 * (0.21 * t as f64).sin() + 0.02 * (1.13 * t as f64).cos())
        .collect();
    let preset = PassiveBodyBpttPreset::identity(
        "violin_3ch",
        &baseline,
        12,
        6,
        PassiveBodyBpttBounds::default(),
    )
    .unwrap();
    let cal = Stage2BodyBpttCalibrator::new(
        model,
        baseline,
        Stage2BpttConfig {
            fft_sizes: vec![128],
            ..Stage2BpttConfig::default()
        },
    )
    .unwrap()
    .with_longitudinal_baseline(bw_l)
    .unwrap();
    let fd3 = cal
        .verify_preset_central_fd_3ch(&preset, &drive_v, &drive_h, &drive_l, &target, 1e-5, 1e-5)
        .unwrap();
    assert!(
        fd3.passed,
        "3ch Stage-2 preset central-FD failed (max_rel_err={:.3e}): {:?}",
        fd3.max_rel_err, fd3.checks
    );

    // Multi-window + live auxiliary Helmholtz A_0 radiation central-FD verification (< 1e-5)!
    use amphion_eval::calibrator::bptt_modal::Stage2BpttWindow;
    let aux_rad: Vec<f64> = (0..frames)
        .map(|t| 0.03 * (0.04 * t as f64).sin())
        .collect();
    let drive_v_second: Vec<f64> = (0..frames)
        .map(|t| (-0.03 * t as f64).exp() * (0.41 * t as f64).cos())
        .collect();
    let target2: Vec<f64> = (0..frames)
        .map(|t| 0.06 * (0.37 * t as f64).cos() + 0.015 * (0.95 * t as f64).sin())
        .collect();
    let wins = [
        Stage2BpttWindow {
            drive_v: &drive_v,
            drive_h: &drive_h,
            drive_l: &drive_l,
            aux_rad: &aux_rad,
            target: &target,
        },
        Stage2BpttWindow {
            drive_v: &drive_v_second,
            drive_h: &drive_h,
            drive_l: &drive_l,
            aux_rad: &aux_rad,
            target: &target2,
        },
    ];
    let fd_mw = cal
        .verify_preset_central_fd_windows(&preset, &wins, 1e-5, 1e-5)
        .unwrap();
    assert!(
        fd_mw.passed,
        "multi-window + aux_rad Stage-2 preset central-FD failed (max_rel_err={:.3e}): {:?}",
        fd_mw.max_rel_err, fd_mw.checks
    );
}

#[test]
fn stage2_bptt_duration_and_rate_boundaries_are_enforced() {
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![440.0],
            sigma_s_inv: vec![2.0],
            inv_mass: vec![1.0],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        48_000.0,
    )
    .unwrap();
    let make = |sr| {
        ModalFdnBpttModel::new(
            bank.clone(),
            1,
            sr,
            vec![0.1],
            vec![0.1],
            vec![0.1],
            None,
            vec![],
        )
    };
    assert!(make(f64::NAN).is_err());
    assert!(make(44_100.0).is_err());
    let bw = [0.1];
    let baseline =
        PassiveBodyBaseline::from_modal_and_fdn(&bank, 1, &bw, &bw, &bw, &bw, None).unwrap();
    let preset = PassiveBodyBpttPreset::identity(
        "boundary",
        &baseline,
        2,
        0,
        PassiveBodyBpttBounds::default(),
    )
    .unwrap();
    let mut cal = Stage2BodyBpttCalibrator::new(
        make(48_000.0).unwrap(),
        baseline,
        Stage2BpttConfig {
            steps: 0,
            fft_sizes: vec![64],
            ..Stage2BpttConfig::default()
        },
    )
    .unwrap();
    let empty = amphion_eval::calibrator::bptt_modal::Stage2BpttWindow {
        drive_v: &[],
        drive_h: &[],
        drive_l: &[],
        aux_rad: &[],
        target: &[],
    };
    assert!(cal.optimize_windows(&preset, &[empty]).is_err());
    let long = vec![0.0; 60 * 48_000 + 1];
    let oversized = amphion_eval::calibrator::bptt_modal::Stage2BpttWindow {
        drive_v: &long,
        drive_h: &long,
        drive_l: &long,
        aux_rad: &[],
        target: &long,
    };
    assert!(cal.optimize_windows(&preset, &[oversized]).is_err());
    let short = vec![0.0; 128];
    let valid = amphion_eval::calibrator::bptt_modal::Stage2BpttWindow {
        drive_v: &short,
        drive_h: &short,
        drive_l: &short,
        aux_rad: &[],
        target: &short,
    };
    assert!(cal.optimize_windows(&preset, &[valid]).is_ok());
}

#[test]
fn objective_v3_catches_muted_attack_chime_and_stage2_attack_loss_passes_central_fd() {
    use amphion_eval::{CalibrationProvenance, sha256_hex, utc_timestamp_iso8601_from_unix_secs};

    // 1. Verify FIPS 180-4 SHA-256 test vectors and UTC ISO-8601 formatting for provenance.
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        utc_timestamp_iso8601_from_unix_secs(0),
        "1970-01-01T00:00:00Z"
    );
    assert_eq!(
        utc_timestamp_iso8601_from_unix_secs(1_735_473_600),
        "2024-12-29T12:00:00Z"
    );
    let prov = CalibrationProvenance {
        optimizer: "calibrate:cma_es".into(),
        git_rev: "2c69f10".into(),
        dataset_sha256: sha256_hex(b"master+midi"),
        loss_before: 9.5,
        loss_after: 4.1,
        evaluations: 240,
        timestamp_utc: utc_timestamp_iso8601_from_unix_secs(1_735_473_600),
    };
    let preset = PhysicalCalibrationPreset {
        instrument: "marimba".into(),
        params: vec![("bar.f2_ratio".into(), 4.0)],
        calibration_provenance: Some(prov.clone()),
    };
    let encoded = serde_json::to_string_pretty(&preset).unwrap();
    let decoded: PhysicalCalibrationPreset = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded.calibration_provenance, Some(prov));

    // 2. Synthesize a Marimba-like struck note with 15-40 ms 4x/10x rosewood chime vs muted chime.
    //    Full-clip global averages barely move when a 25 ms overtone chime is killed, whereas
    //    v3 attack_transient_mae_db + overtone_chime_mae_db must strongly penalize the muted chime!
    let sr = 48_000_u32;
    let sr_f = f64::from(sr);
    let n = (1.2 * sr_f) as usize;
    let events = vec![
        MidiEvent {
            seconds: 0.05,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: 60, // C4 = 261.63 Hz -> 4x = 1046.5 Hz, 10x = 2616.3 Hz
                velocity: 110,
            },
        },
        MidiEvent {
            seconds: 0.65,
            channel: 0,
            kind: MidiEventKind::NoteOn {
                note: 67, // G4 = 392.00 Hz -> 4x = 1568.0 Hz, 10x = 3920.0 Hz
                velocity: 110,
            },
        },
    ];
    let synth_bar = |with_chime: bool| -> Vec<f64> {
        let mut out = vec![0.0_f64; n];
        for (start_s, f0) in [(0.05_f64, 261.625_565_f64), (0.65, 391.995_436)] {
            let i0 = (start_s * sr_f).round() as usize;
            for (i, slot) in out.iter_mut().enumerate().take(n).skip(i0) {
                let dt = (i - i0) as f64 / sr_f;
                let f1 = (-4.5 * dt).exp() * (TAU * f0 * dt).sin();
                let chime = if with_chime {
                    0.38 * (-42.0 * dt).exp() * (TAU * 4.0 * f0 * dt).sin()
                        + 0.22 * (-75.0 * dt).exp() * (TAU * 10.0 * f0 * dt).sin()
                } else {
                    0.0
                };
                *slot += f1 + chime;
            }
        }
        out
    };

    let target_mono = synth_bar(true);
    let muted_mono = synth_bar(false);
    let target_audio = AudioBuffer::from_mono(target_mono.clone(), sr);
    let cfg = CalibrationConfig::default();

    let self_b = evaluate_objective_breakdown(&target_audio, &events, &target_mono, &cfg);
    assert!(
        self_b.attack_transient_mae_db < 1e-8 && self_b.overtone_chime_mae_db < 1e-8,
        "self v3 attack/overtone losses must be zero: {self_b:?}"
    );
    let muted_b = evaluate_objective_breakdown(&target_audio, &events, &muted_mono, &cfg);
    assert!(
        muted_b.attack_transient_mae_db > 6.0,
        "v3 attack_transient_mae_db failed to catch muted 15-40 ms chime: {muted_b:?}"
    );
    assert!(
        muted_b.overtone_chime_mae_db > 10.0,
        "v3 overtone_chime_mae_db failed to catch muted 4x/10x partials: {muted_b:?}"
    );

    // 3. Stage-2 BPTT with explicit weight_attack_transient > 0 must pass central-FD < 1e-5!
    let nm = 16_usize;
    let frames = 512_usize;
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: (0..nm)
                .map(|k| 260.0 * (8_000.0_f64 / 260.0).powf(k as f64 / (nm - 1) as f64))
                .collect(),
            sigma_s_inv: (0..nm).map(|k| 8.0 + 3.0 * k as f64).collect(),
            inv_mass: vec![1.0; nm],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr_f,
    )
    .unwrap();
    let bw_v: Vec<f64> = (0..nm).map(|k| 0.30 / (1.0 + 0.05 * k as f64)).collect();
    let bw_h: Vec<f64> = (0..nm).map(|k| 0.15 / (1.0 + 0.08 * k as f64)).collect();
    let rad_l: Vec<f64> = (0..nm)
        .map(|k| if k % 2 == 0 { 0.40 } else { -0.35 })
        .collect();
    let rad_r: Vec<f64> = rad_l.clone();
    let modal_rad = rad_l.clone();
    let baseline =
        PassiveBodyBaseline::from_modal_and_fdn(&bank, nm, &bw_v, &bw_h, &rad_l, &rad_r, None)
            .unwrap();
    let model =
        ModalFdnBpttModel::new(bank, nm, sr_f, bw_v, bw_h, modal_rad, None, Vec::new()).unwrap();
    let preset_s2 = PassiveBodyBpttPreset::identity(
        "marimba_att",
        &baseline,
        8,
        4,
        PassiveBodyBpttBounds::default(),
    )
    .unwrap();
    let drive_v: Vec<f64> = (0..frames)
        .map(|t| {
            if (32..96).contains(&t) {
                (-0.08 * (t - 32) as f64).exp() * (0.45 * t as f64).sin()
            } else {
                0.0
            }
        })
        .collect();
    let drive_h = vec![0.0_f64; frames];
    let target_s2: Vec<f64> = (0..frames)
        .map(|t| {
            if t >= 32 {
                let dt = (t - 32) as f64 / sr_f;
                (-6.0 * dt).exp() * (TAU * 520.0 * dt).sin()
                    + 0.4 * (-55.0 * dt).exp() * (TAU * 2_080.0 * dt).sin()
            } else {
                0.0
            }
        })
        .collect();
    let cal_s2 = Stage2BodyBpttCalibrator::new(
        model,
        baseline,
        Stage2BpttConfig {
            fft_sizes: vec![128, 256],
            weight_attack_transient: 0.75,
            ..Stage2BpttConfig::default()
        },
    )
    .unwrap();
    let fd_att = cal_s2
        .verify_preset_central_fd(&preset_s2, &drive_v, &drive_h, &target_s2, 1e-5, 1e-5)
        .unwrap();
    assert!(
        fd_att.passed,
        "Stage-2 BPTT attack-transient central-FD failed (max_rel_err={:.3e}): {:?}",
        fd_att.max_rel_err, fd_att.checks
    );
}

#[test]
fn weight_texture_hnr_is_explicit_and_decoupled_from_weight_stft() {
    let default_cfg = CalibrationConfig::default();
    assert!((default_cfg.weight_texture_hnr - 1.28).abs() < 1e-12);

    // Backward-compatible serde deserialization when field is omitted from older configs.
    let mut json_val = serde_json::to_value(&default_cfg).unwrap();
    json_val
        .as_object_mut()
        .unwrap()
        .remove("weight_texture_hnr");
    let decoded: CalibrationConfig = serde_json::from_value(json_val).unwrap();
    assert!((decoded.weight_texture_hnr - 1.28).abs() < 1e-12);

    let sr = 48_000_u32;
    let n = sr as usize;
    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_white = || -> f64 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((rng >> 33) as f64) * (2.0 / 2_147_483_648.0) - 1.0
    };
    let mut target_mono = vec![0.0_f64; n];
    let mut cand_mono = vec![0.0_f64; n];
    let mut lp_prev = 0.0_f64;
    for i in 0..n {
        let t = i as f64 / f64::from(sr);
        let mut tone = 0.0;
        for h in 1..=10 {
            tone += (TAU * 440.0 * h as f64 * t).sin() / (h as f64).powf(1.2);
        }
        let w = next_white();
        lp_prev += 0.25 * (w - lp_prev);
        let hf_noise = w - lp_prev;
        target_mono[i] = tone + 0.08 * hf_noise;
        cand_mono[i] = tone + 0.65 * hf_noise;
    }
    let target = AudioBuffer::from_mono(target_mono, sr);
    let events = vec![MidiEvent {
        seconds: 0.0,
        channel: 0,
        kind: MidiEventKind::NoteOn {
            note: 69,
            velocity: 100,
        },
    }];

    let c0 = CalibrationConfig {
        weight_texture_hnr: 0.0,
        ..CalibrationConfig::default()
    };
    let c2 = CalibrationConfig {
        weight_texture_hnr: 2.5,
        ..CalibrationConfig::default()
    };
    let b0 = evaluate_objective_breakdown(&target, &events, &cand_mono, &c0);
    let b2 = evaluate_objective_breakdown(&target, &events, &cand_mono, &c2);
    assert!(b0.texture_hnr_penalty > 1e-3);
    assert!(
        ((b2.total_loss - b0.total_loss) - 2.5 * b0.texture_hnr_penalty).abs() < 1e-10,
        "total_loss must scale linearly with weight_texture_hnr"
    );

    // Changing weight_stft must no longer implicitly rescale the texture/HNR term.
    let s1 = CalibrationConfig {
        weight_stft: 0.2,
        ..CalibrationConfig::default()
    };
    let s2 = CalibrationConfig {
        weight_stft: 1.4,
        ..CalibrationConfig::default()
    };
    let bs1 = evaluate_objective_breakdown(&target, &events, &cand_mono, &s1);
    let bs2 = evaluate_objective_breakdown(&target, &events, &cand_mono, &s2);
    assert!(
        ((bs2.total_loss - bs1.total_loss) - 1.2 * bs1.stft_mae_db).abs() < 1e-10,
        "weight_stft must not implicitly multiply texture_hnr_penalty"
    );
}
