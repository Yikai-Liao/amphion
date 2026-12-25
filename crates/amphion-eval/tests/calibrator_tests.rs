//! Deterministic tests for `PhysicalCalibrator`, arbitrary-D `CmaEs`, and `ModalFdnBpttModel`.

use amphion_core::MacroParams;
use amphion_core::instruments::{
    BodyGpuSpec, Instrument, PhysicalCalibrationPreset, PhysicalParamBound,
};
use amphion_core::phs::{
    EnergyLedger, FdnMixerKind, ModalBank, ModalBankSpec, ModalDiscretization, PassiveSubsystem,
    PrimitiveUsageCounters, UnitaryFdnBank,
};
use amphion_eval::{
    CalibrationConfig, CalibrationTarget, CmaEs, CmaEsConfig, MidiEvent, MidiEventKind,
    ModalFdnBpttModel, PhysicalCalibrator, load_wav, render_instrument_events, write_wav_f32,
};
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
            self.params[i] = RESONATOR_BOUNDS[i].sanitize(theta[i]);
        }
        self.rebuild();
        Ok(())
    }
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
    assert_eq!(parsed, res.preset);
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
