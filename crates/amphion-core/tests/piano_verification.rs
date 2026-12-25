//! Comprehensive verification suite for [`ConcertPiano`] (`amphion-core::instruments::keyboard`).
//!
//! Validates:
//! - Clean-room YAML/JSON specs (`post_eq_bypass = true`, zero nuisance) and `BodyGpuSpec`
//! - 560-mode curved-bight Reissner-Mindlin FEM eigenresidual & M-orthonormality
//! - Golden `233b249` `velgrid` spectral parity (`< 0.05 dB` 10-band Welch MAE)
//! - Lossless Hamiltonian conservation (`< 1e-11`) across contact, free, SAV, and upper+FDN
//! - Every-step dissipative monotonicity (`<= 1e-11`) over 12,800 steps
//! - Gate G9 primitive usage counters and exact `EnergyLedger` summation
//! - Real-time `assert_no_alloc` across all audio-thread entry points
//! - Identity macro mapping at default `0.5` and arbitrary sample rates (`44.1 / 47.952 / 48 / 96 kHz`)

use amphion_core::MacroParams;
use amphion_core::instruments::keyboard::{
    CALIB_DIM, ConcertPiano, FDN_CHANNELS, SB_MODES, SR_HOST, UPPER_GPU_MODES,
    load_yamaha_c5_canonical_spec, load_yamaha_c5_si_spec,
};
use amphion_core::instruments::{BodyGpuSpec, Instrument};
use amphion_core::phs::FdnMixerKind;
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use serde_json::Value;
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::thread;

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

static TEMPLATE_PIANO: OnceLock<ConcertPiano> = OnceLock::new();

fn template_piano() -> &'static ConcertPiano {
    TEMPLATE_PIANO
        .get_or_init(|| ConcertPiano::new(SR_HOST).expect("build calibrated ConcertPiano"))
}

fn find_golden_manifest_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let local = manifest_dir.join("../../benchmarks/keyboard/golden_233b249/golden_manifest.json");
    if local.exists() {
        return local;
    }
    PathBuf::from("/home/lyk/code/amphion/benchmarks/keyboard/golden_233b249/golden_manifest.json")
}

fn find_golden_wav_dir() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    [
        manifest_dir.join("../../benchmarks/keyboard/golden_233b249"),
        PathBuf::from("/home/lyk/code/amphion/benchmarks/keyboard/golden_233b249"),
    ]
    .into_iter()
    .find(|cand| cand.join("00_concert_grand_showcase_233b249.wav").exists())
}

fn read_stereo_pcm16_wav(path: &std::path::Path) -> Vec<[f64; 2]> {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read WAV {}: {}", path.display(), e));
    assert!(bytes.len() > 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if id == b"data" {
            let end = (pos + sz).min(bytes.len());
            let mut out = Vec::with_capacity((end - pos) / 4);
            let mut i = pos;
            while i + 4 <= end {
                let l = i16::from_le_bytes([bytes[i], bytes[i + 1]]);
                let r = i16::from_le_bytes([bytes[i + 2], bytes[i + 3]]);
                out.push([f64::from(l) / 32768.0, f64::from(r) / 32768.0]);
                i += 4;
            }
            return out;
        }
        pos += sz + (sz & 1);
    }
    panic!("no data chunk found in WAV {}", path.display());
}

fn rel_waveform_rms_db(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    let n = a.len().min(b.len());
    let (mut err_sq, mut ref_sq) = (0.0_f64, 0.0_f64);
    for i in 0..n {
        let dl = a[i][0] - b[i][0];
        let dr = a[i][1] - b[i][1];
        err_sq += dl * dl + dr * dr;
        ref_sq += b[i][0] * b[i][0] + b[i][1] * b[i][1];
    }
    10.0 * (err_sq.max(1e-24) / ref_sq.max(1e-24)).log10()
}

fn quantize_pcm16_like_golden(samples: &[[f64; 2]], peak_norm: bool) -> Vec<[f64; 2]> {
    let mut max_pk = 1.0e-12_f64;
    for s in samples {
        max_pk = max_pk.max(s[0].abs()).max(s[1].abs());
    }
    let scale = if peak_norm {
        0.92 / max_pk
    } else if max_pk > 0.96 {
        0.96 / max_pk
    } else {
        1.0
    };
    samples
        .iter()
        .map(|s| {
            let l = (s[0] * scale * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            let r = (s[1] * scale * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            [f64::from(l) / 32768.0, f64::from(r) / 32768.0]
        })
        .collect()
}

fn write_stereo_pcm16_wav(path: &str, sr: u32, samples: &[[f64; 2]], peak_norm: bool) {
    let mut max_pk = 1.0e-12_f64;
    for s in samples {
        max_pk = max_pk.max(s[0].abs()).max(s[1].abs());
    }
    let scale = if peak_norm {
        0.92 / max_pk
    } else if max_pk > 0.96 {
        0.96 / max_pk
    } else {
        1.0
    };
    let byte_len = (samples.len() as u32) * 4;
    let mut f = BufWriter::new(File::create(path).expect("create wav"));
    f.write_all(b"RIFF").unwrap();
    f.write_all(&(36 + byte_len).to_le_bytes()).unwrap();
    f.write_all(b"WAVEfmt ").unwrap();
    f.write_all(&16u32.to_le_bytes()).unwrap();
    f.write_all(&1u16.to_le_bytes()).unwrap();
    f.write_all(&2u16.to_le_bytes()).unwrap();
    f.write_all(&sr.to_le_bytes()).unwrap();
    f.write_all(&(sr * 4).to_le_bytes()).unwrap();
    f.write_all(&4u16.to_le_bytes()).unwrap();
    f.write_all(&16u16.to_le_bytes()).unwrap();
    f.write_all(b"data").unwrap();
    f.write_all(&byte_len.to_le_bytes()).unwrap();
    for s in samples {
        let l = (s[0] * scale * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        let r = (s[1] * scale * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        f.write_all(&l.to_le_bytes()).unwrap();
        f.write_all(&r.to_le_bytes()).unwrap();
    }
    f.flush().unwrap();
}

/// In-place radix-2 Cooley-Tukey FFT (`n` power of two).
fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f64);
        let (w_re, w_im) = (ang.cos(), ang.sin());
        for base in (0..n).step_by(len) {
            let (mut ur, mut ui) = (1.0_f64, 0.0_f64);
            for k in 0..half {
                let i0 = base + k;
                let i1 = i0 + half;
                let tr = ur * re[i1] - ui * im[i1];
                let ti = ur * im[i1] + ui * re[i1];
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
                let nr = ur * w_re - ui * w_im;
                ui = ur * w_im + ui * w_re;
                ur = nr;
            }
        }
        len <<= 1;
    }
}

/// Exact match to `benchmarks/eval_acoustics.py::welch_10band_db`.
fn welch_10band_db(mono: &[f64], sr: f64) -> [f64; 10] {
    const WIN: usize = 8192;
    const HOP: usize = 4096;
    const BANDS: [(f64, f64); 10] = [
        (60.0, 120.0),
        (120.0, 250.0),
        (250.0, 500.0),
        (500.0, 1000.0),
        (1000.0, 1600.0),
        (1600.0, 2500.0),
        (2500.0, 4000.0),
        (4000.0, 6000.0),
        (6000.0, 9000.0),
        (9000.0, 13000.0),
    ];
    let mut hann = [0.0_f64; WIN];
    for (i, w) in hann.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / ((WIN - 1) as f64)).cos());
    }
    let n_bins = WIN / 2 + 1;
    let mut psd_acc = vec![0.0_f64; n_bins];
    let mut first_psd = vec![0.0_f64; n_bins];
    let mut active_count = 0usize;
    let mut start = 0usize;
    let mut frame_idx = 0usize;
    let mut re = vec![0.0_f64; WIN];
    let mut im = vec![0.0_f64; WIN];
    while start + WIN <= mono.len() {
        let slice = &mono[start..start + WIN];
        let rms = (slice.iter().map(|v| v * v).sum::<f64>() / (WIN as f64)).sqrt();
        if rms > 1.0e-4 || frame_idx == 0 {
            for i in 0..WIN {
                re[i] = slice[i] * hann[i];
                im[i] = 0.0;
            }
            fft_radix2(&mut re, &mut im);
            if rms > 1.0e-4 {
                for b in 0..n_bins {
                    psd_acc[b] += re[b] * re[b] + im[b] * im[b];
                }
                active_count += 1;
            } else {
                for b in 0..n_bins {
                    first_psd[b] = re[b] * re[b] + im[b] * im[b];
                }
            }
        }
        frame_idx += 1;
        start += HOP;
    }
    let psd: Vec<f64> = if active_count > 0 {
        psd_acc.iter().map(|v| v / (active_count as f64)).collect()
    } else {
        first_psd
    };
    let mut out = [0.0_f64; 10];
    for (bi, &(lo, hi)) in BANDS.iter().enumerate() {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for (k, &p) in psd.iter().enumerate() {
            let f = (k as f64) * sr / (WIN as f64);
            if f >= lo && f < hi {
                sum += p;
                cnt += 1;
            }
        }
        out[bi] = 10.0 * ((sum / cnt.max(1) as f64) + 1.0e-25).log10();
    }
    out
}

fn stereo_rms_and_peak_dbfs(stereo: &[[f64; 2]]) -> (f64, f64) {
    let mut sq = 0.0_f64;
    let mut pk = 0.0_f64;
    for s in stereo {
        sq += s[0] * s[0] + s[1] * s[1];
        pk = pk.max(s[0].abs()).max(s[1].abs());
    }
    let rms = (sq / (2.0 * stereo.len().max(1) as f64)).sqrt();
    (20.0 * rms.max(1e-12).log10(), 20.0 * pk.max(1e-12).log10())
}

fn render_velgrid_probe_frames(
    base: &ConcertPiano,
    midi: u8,
    midi_vel: u8,
    total_frames: usize,
) -> Vec<[f64; 2]> {
    let mut piano = base.clone_fresh();
    let off_frame = (1.35 * SR_HOST) as usize;
    let mut out = vec![[0.0_f64; 2]; total_frames];
    piano.note_on_midi(midi, midi_vel);
    for (f, slot) in out.iter_mut().enumerate() {
        if f == off_frame {
            piano.note_off(midi);
        }
        *slot = piano.step_frame_f64();
    }
    out
}

fn render_velgrid_probe(base: &ConcertPiano, midi: u8, midi_vel: u8) -> Vec<[f64; 2]> {
    render_velgrid_probe_frames(base, midi, midi_vel, ((1.35 + 1.60) * SR_HOST) as usize)
}

#[derive(Clone, Copy)]
enum ShowcaseEv {
    NoteOn(u8, u8),
    NoteOff(u8),
    Pedal(u8),
}

fn build_concert_showcase_events() -> (Vec<(f64, ShowcaseEv)>, usize) {
    let mut evs: Vec<(f64, ShowcaseEv)> = Vec::new();
    evs.push((0.00, ShowcaseEv::Pedal(127)));
    for &(t, n, v) in &[
        (0.05, 36, 102),
        (0.07, 48, 96),
        (0.09, 55, 92),
        (0.11, 64, 94),
        (0.13, 71, 90),
        (0.15, 74, 96),
    ] {
        evs.push((t, ShowcaseEv::NoteOn(n, v)));
        evs.push((2.85, ShowcaseEv::NoteOff(n)));
    }
    for &(t, n, v) in &[(1.10, 79, 98), (1.65, 84, 102), (2.20, 83, 94)] {
        evs.push((t, ShowcaseEv::NoteOn(n, v)));
        evs.push((2.85, ShowcaseEv::NoteOff(n)));
    }
    evs.push((2.92, ShowcaseEv::Pedal(0)));
    evs.push((3.02, ShowcaseEv::Pedal(127)));
    for &(t, n, v) in &[
        (3.05, 29, 104),
        (3.07, 41, 96),
        (3.09, 53, 90),
        (3.11, 60, 92),
        (3.13, 64, 94),
        (3.15, 69, 96),
        (3.18, 76, 100),
        (3.85, 83, 96),
        (4.45, 81, 94),
    ] {
        evs.push((t, ShowcaseEv::NoteOn(n, v)));
        evs.push((5.75, ShowcaseEv::NoteOff(n)));
    }
    evs.push((5.82, ShowcaseEv::Pedal(0)));
    evs.push((5.92, ShowcaseEv::Pedal(127)));
    for &(t, n, v) in &[
        (5.95, 31, 108),
        (5.97, 43, 100),
        (5.99, 53, 92),
        (6.01, 60, 94),
        (6.03, 65, 96),
        (6.05, 72, 100),
        (6.07, 76, 104),
    ] {
        evs.push((t, ShowcaseEv::NoteOn(n, v)));
        evs.push((7.15, ShowcaseEv::NoteOff(n)));
    }
    for &(n, v) in &[(59, 96), (71, 98), (79, 106)] {
        evs.push((7.20, ShowcaseEv::NoteOn(n, v)));
        evs.push((8.40, ShowcaseEv::NoteOff(n)));
    }
    evs.push((8.48, ShowcaseEv::Pedal(0)));
    evs.push((8.58, ShowcaseEv::Pedal(127)));
    let arp_notes: &[u8] = &[
        24, 36, 43, 48, 52, 55, 57, 62, 64, 67, 72, 74, 76, 79, 84, 86, 88, 91, 96,
    ];
    for (k, &n) in arp_notes.iter().enumerate() {
        let t_on = 8.62 + (k as f64) * 0.115;
        let vel = (92 + (k % 5) * 6).min(122) as u8;
        evs.push((t_on, ShowcaseEv::NoteOn(n, vel)));
        evs.push((12.60, ShowcaseEv::NoteOff(n)));
    }
    evs.push((12.75, ShowcaseEv::Pedal(0)));
    evs.sort_by(|a, b| a.0.total_cmp(&b.0));
    (evs, (14.0 * SR_HOST) as usize)
}

#[test]
fn spec_clean_room_and_gpu_contract() {
    let canon = load_yamaha_c5_canonical_spec().expect("load canonical preset");
    assert!(canon.post_eq_bypass, "post_eq_bypass must remain true");
    let nuis_l2: f64 = canon
        .exported_nuisance_c
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    assert_eq!(nuis_l2, 0.0, "exported_nuisance_c must be strictly zero");

    let mut si = load_yamaha_c5_si_spec().expect("load SI preset");
    si.preset_name = "yamaha_c5_\"钢琴\"_\n\t\\test".to_string();
    let rt_json = si.to_json_pretty().expect("serialize SI spec");
    let si_rt =
        amphion_core::instruments::keyboard::PianoPhysicalSpec::from_json_str(&rt_json, None)
            .expect("round-trip SI spec");
    assert_eq!(si_rt.preset_name, si.preset_name);
    assert!((si_rt.panel.young_l_pa - si.panel.young_l_pa).abs() < 1e-6);

    let piano = template_piano();
    assert_eq!(
        piano.body_gpu_spec(),
        Some(BodyGpuSpec {
            core_modes: SB_MODES as u32,
            upper_modes: UPPER_GPU_MODES as u32,
            mixer_kind: FdnMixerKind::Fwht64,
            uses_airy_fvk_kernel: false,
            airy_modes: 0,
        })
    );
    let gpu = piano.gpu_vibro_tables();
    assert_eq!(gpu.upper_params.len(), UPPER_GPU_MODES * 7);
    assert_eq!(gpu.core_rad.len(), SB_MODES * 4);
    assert_eq!(gpu.fdn_lens.len(), FDN_CHANNELS);
    assert_eq!(gpu.fdn_params.len(), FDN_CHANNELS * 5);
    assert!(gpu.upper_params.iter().all(|v| v.is_finite()));

    assert_eq!(piano.physical_param_specs().len(), CALIB_DIM);
    let mut theta = vec![0.0_f64; CALIB_DIM];
    piano.get_physical_params(&mut theta);
    let mut piano_copy = piano.clone_fresh();
    piano_copy
        .apply_physical_params(&theta)
        .expect("apply_physical_params round-trip");
    let mut theta2 = vec![0.0_f64; CALIB_DIM];
    piano_copy.get_physical_params(&mut theta2);
    assert_eq!(theta, theta2);
}

#[test]
fn soundboard_fem_eigen_quality() {
    let diag = template_piano()
        .soundboard_diagnostics()
        .expect("soundboard diagnostics");
    println!(
        "SOUNDBOARD_FEM_DIAG: rr_modes={}, max_rel_res={:.3e}, max_ortho_err={:.3e}, mob_c4={:.5}, solve_ms={:.1}",
        diag.rr_modes,
        diag.max_relative_eigen_residual,
        diag.max_mass_orthonormality_err,
        diag.mean_mobility_c4_m_ns,
        diag.startup_solve_ms
    );
    assert_eq!(diag.rr_modes, SB_MODES);
    assert!(
        diag.max_relative_eigen_residual < 1.0e-10,
        "eigen residual {} >= 1e-10",
        diag.max_relative_eigen_residual
    );
    assert!(
        diag.max_mass_orthonormality_err < 1.0e-13,
        "M-orthonormality error {} >= 1e-13",
        diag.max_mass_orthonormality_err
    );
    assert!(
        diag.mean_mobility_c4_m_ns > 1.0e-4 && diag.mean_mobility_c4_m_ns < 5.0e-2,
        "unexpected C4 mobility {}",
        diag.mean_mobility_c4_m_ns
    );
}

#[test]
fn lossless_hamiltonian_conservation_contact_free_and_upper() {
    // 1. Contact phase (strings + 2-DOF hammer + felt + core board + symp + core FDN + upper + upper FDN)
    let mut p_contact = template_piano().clone_fresh();
    p_contact.set_lossless_audit(true);
    p_contact.set_pedal(1.0);
    p_contact.note_on_midi(45, 112);
    p_contact.note_on_midi(60, 102);
    p_contact.note_on_midi(72, 96);
    p_contact.seed_upper_body_energy_probe();
    let e0_c = p_contact.energy_ledger().total_j();
    assert!(e0_c > 0.0);
    let mut max_drift_c = 0.0_f64;
    for _ in 0..450 {
        let _ = p_contact.step_frame_f64();
        let e = p_contact.energy_ledger().total_j();
        max_drift_c = max_drift_c.max((e - e0_c).abs() / e0_c);
    }
    assert!(
        max_drift_c < 1.0e-11,
        "contact lossless drift {:.3e} >= 1e-11",
        max_drift_c
    );

    // 2. Free phase with SAV + longitudinal + pin + symp + core FDN + upper 3536 + upper FDN
    let mut p_free = template_piano().clone_fresh();
    p_free.set_pedal(1.0);
    p_free.note_on_midi(36, 120);
    p_free.note_on_midi(60, 112);
    p_free.note_on_midi(76, 104);
    for _ in 0..1150 {
        let _ = p_free.step_frame_f64();
    }
    p_free.set_lossless_audit(true);
    p_free.sync_string_sav_from_state();
    p_free.seed_upper_body_energy_probe();
    let l0 = p_free.energy_ledger();
    assert!(l0.linear_j > 0.0 && l0.nonlinear_j > 0.0 && l0.wave_j > 0.0);
    let e0_f = l0.total_j();
    let mut max_drift_f = 0.0_f64;
    for _ in 0..2000 {
        let _ = p_free.step_frame_f64();
        let e = p_free.energy_ledger().total_j();
        max_drift_f = max_drift_f.max((e - e0_f).abs() / e0_f);
    }
    assert!(
        max_drift_f < 1.0e-11,
        "free lossless drift {:.3e} >= 1e-11",
        max_drift_f
    );

    // 3. Dedicated 12,800-step upper 3,536-mode + 64-ch FWHT FDN lossless conservation
    let mut p_up = template_piano().clone_fresh();
    p_up.set_lossless_audit(true);
    p_up.seed_upper_body_energy_probe();
    let e0_u = p_up.energy_ledger().total_j();
    let mut max_drift_u = 0.0_f64;
    for _ in 0..12_800 {
        let _ = p_up.step_frame_f64();
        let e = p_up.energy_ledger().total_j();
        max_drift_u = max_drift_u.max((e - e0_u).abs() / e0_u);
    }
    println!(
        "LOSSLESS_DRIFT: contact={:.3e}, free={:.3e}, upper_12800={:.3e}",
        max_drift_c, max_drift_f, max_drift_u
    );
    assert!(
        max_drift_u < 1.0e-11,
        "12800-step upper+FDN lossless drift {:.3e} >= 1e-11",
        max_drift_u
    );
}

#[test]
fn every_step_dissipative_monotonicity_12800_steps() {
    // 1. Unforced upper 3,536-mode + 64-ch FWHT FDN decay across all 12,800 steps
    let mut p_up = template_piano().clone_fresh();
    p_up.seed_upper_body_energy_probe();
    let e0_u = p_up.energy_ledger().total_j();
    let mut e_prev = e0_u;
    let mut max_pos_u = 0.0_f64;
    for _ in 0..12_800 {
        let _ = p_up.step_frame_f64();
        let e_cur = p_up.energy_ledger().total_j();
        max_pos_u = max_pos_u.max((e_cur - e_prev) / e0_u);
        e_prev = e_cur;
    }
    assert!(
        max_pos_u <= 1.0e-11 && e_prev < e0_u * 0.25,
        "upper dissipative monotonicity violated: max_pos={:.3e}, end/start={:.3e}",
        max_pos_u,
        e_prev / e0_u
    );

    // 2. Unforced core+string+board+symp+FDN free decay after hammer rebound & action pulse
    let mut p_core = template_piano().clone_fresh();
    p_core.set_pedal(1.0);
    p_core.note_on_midi(48, 108);
    p_core.note_on_midi(64, 96);
    for _ in 0..1800 {
        let _ = p_core.step_core_frame_for_gpu();
    }
    p_core.sync_string_sav_from_state();
    let e0_c = p_core.energy_ledger().total_j();
    let mut e_prev_c = e0_c;
    let mut max_pos_c = 0.0_f64;
    for _ in 0..2400 {
        let _ = p_core.step_core_frame_for_gpu();
        let e_cur = p_core.energy_ledger().total_j();
        max_pos_c = max_pos_c.max((e_cur - e_prev_c) / e0_c);
        e_prev_c = e_cur;
    }
    println!(
        "DISSIPATIVE_MONOTONICITY: upper_12800_max_pos={:.3e} (end/start={:.4}), core_free_max_pos={:.3e}",
        max_pos_u,
        e_prev / e0_u,
        max_pos_c
    );
    assert!(
        max_pos_c <= 1.0e-11 && e_prev_c < e0_c,
        "core free dissipative monotonicity violated: max_pos={:.3e}",
        max_pos_c
    );
}

#[test]
fn gate_g9_primitives_and_energy_ledger_exact_sum() {
    let mut piano = template_piano().clone_fresh();
    piano.set_pedal(1.0);
    for &(n, v) in &[(48, 95), (60, 95), (64, 90), (67, 92)] {
        piano.note_on_midi(n, v);
    }
    let mut out_l = [0.0_f32; 128];
    let mut out_r = [0.0_f32; 128];
    for _ in 0..5 {
        piano.process_block(&mut out_l, &mut out_r);
    }
    let usage = piano.primitive_usage();
    println!(
        "GATE_G9_COUNTERS: modal_bank_steps={}, fdn_steps={}, dirac_junction_solves={}, exciter_steps={}, total={}",
        usage.modal_bank_steps,
        usage.fdn_steps,
        usage.dirac_junction_solves,
        usage.exciter_steps,
        usage.total_steps()
    );
    assert!(usage.modal_bank_steps > 0, "ModalBank steps must be > 0");
    assert!(usage.fdn_steps > 0, "UnitaryFdnBank steps must be > 0");
    assert!(
        usage.dirac_junction_solves > 0,
        "DiracJunction solves must be > 0"
    );
    assert!(usage.exciter_steps > 0, "PortExciter steps must be > 0");
    assert!(usage.total_steps() > 0);

    let ledger = piano.energy_ledger();
    assert!(ledger.total_j() > 0.0);
    assert!(
        (ledger.total_j() - (ledger.linear_j + ledger.nonlinear_j + ledger.wave_j)).abs() < 1e-15
    );
}

#[test]
fn realtime_zero_allocation_contract() {
    let mut piano = template_piano().clone_fresh();
    let mut out_l = [0.0_f32; 128];
    let mut out_r = [0.0_f32; 128];
    let default_macros = MacroParams::default();
    let bright_macros = MacroParams {
        exciter_hardness: 0.78,
        resonator_brightness: 0.72,
        resonator_decay_time: 0.62,
        body_mic_distance: 0.65,
        perf_damping_pedal: 0.85,
        ..MacroParams::default()
    };
    assert_no_alloc(|| {
        piano.set_macros(&default_macros);
        piano.set_pedal(0.8);
        piano.set_una_corda(0.3);
        piano.set_sostenuto(0.0);
        piano.set_pitch_bend(0.25);
        piano.set_expression(0.95);
        piano.note_on(60, 0.8);
        piano.note_on(64, 0.7);
        piano.process_block(&mut out_l, &mut out_r);
        piano.set_macros(&bright_macros);
        piano.note_off(60);
        piano.process_block(&mut out_l, &mut out_r);
        piano.reset();
    });
    assert!(out_l.iter().all(|v| v.is_finite()));
    assert!(out_r.iter().all(|v| v.is_finite()));
}

#[test]
fn identity_macros_and_multi_sample_rate_invariance() {
    // 1. Default 0.5 macros must be bit-identical to untouched piano
    let mut p_base = template_piano().clone_fresh();
    let mut p_id = template_piano().clone_fresh();
    p_id.set_macros(&MacroParams::default());
    p_base.note_on_midi(48, 95);
    p_id.note_on_midi(48, 95);
    let mut max_diff = 0.0_f64;
    for _ in 0..512 {
        let a = p_base.step_frame_f64();
        let b = p_id.step_frame_f64();
        max_diff = max_diff.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs());
    }
    assert_eq!(max_diff, 0.0, "default 0.5 macros must be identity");

    // 2. Non-default macros measurably alter response cleanly
    let mut p_mod = template_piano().clone_fresh();
    p_mod.set_macros(&MacroParams {
        exciter_hardness: 0.90,
        resonator_brightness: 0.85,
        body_mic_distance: 0.80,
        ..MacroParams::default()
    });
    p_mod.note_on_midi(48, 95);
    let mut diff_mod = 0.0_f64;
    let mut p_ref2 = template_piano().clone_fresh();
    p_ref2.note_on_midi(48, 95);
    for _ in 0..512 {
        let a = p_ref2.step_frame_f64();
        let b = p_mod.step_frame_f64();
        assert!(b[0].is_finite() && b[1].is_finite());
        diff_mod = diff_mod.max((a[0] - b[0]).abs());
    }
    assert!(
        diff_mod > 1.0e-3,
        "non-default macros had no audible effect"
    );

    // 3. Multi-sample-rate invariance (44.1 / 47.952 / 48 / 96 kHz): pitch stability on C4 (261.63 Hz)
    for &sr in &[44_100.0_f64, 47_952.0, 48_000.0, 96_000.0] {
        let mut p = template_piano().clone_fresh();
        p.prepare(sr, 128).expect("prepare arbitrary sr");
        p.note_on_midi(60, 95);
        let n_frames = (0.35 * sr) as usize;
        let mut mono = Vec::with_capacity(n_frames);
        for _ in 0..n_frames {
            let y = p.step_frame_f64();
            assert!(y[0].is_finite() && y[1].is_finite());
            mono.push(0.5 * (y[0] + y[1]));
        }
        let rms = (mono.iter().map(|v| v * v).sum::<f64>() / n_frames as f64).sqrt();
        assert!(rms > 1.0e-3, "silent output at {} Hz", sr);
        // Fine DFT search around C4 fundamental (255..268 Hz) on sustain segment
        let start = (0.04 * sr) as usize;
        let seg = &mono[start..];
        let mut best_f = 261.63;
        let mut best_mag = -1.0_f64;
        for step in 0..=130 {
            let f = 255.0 + 0.1 * step as f64;
            let w = 2.0 * PI * f / sr;
            let (mut cr, mut ci) = (0.0_f64, 0.0_f64);
            for (n, &x) in seg.iter().enumerate() {
                let (s, c) = (w * n as f64).sin_cos();
                cr += x * c;
                ci += x * s;
            }
            let mag = cr * cr + ci * ci;
            if mag > best_mag {
                best_mag = mag;
                best_f = f;
            }
        }
        assert!(
            (best_f - 261.63).abs() < 3.0,
            "C4 pitch drift at {} Hz: measured {:.2} Hz",
            sr,
            best_f
        );
    }
}

#[test]
fn clone_fresh_matches_pedal_zero_state_consistency() {
    // Regression guard against the 233b249 clone_fresh() typo (`pedal_gap_target_m: 0.0`)
    // that differed from from_spec() and set_pedal(0.0) (`-damper_preload_bass_m`).
    let mut p_fresh = template_piano().clone_fresh();
    let mut p_cycled = template_piano().clone_fresh();
    p_cycled.set_pedal(1.0);
    p_cycled.set_pedal(0.0);
    p_fresh.note_on_midi(48, 95);
    p_cycled.note_on_midi(48, 95);
    let mut max_diff = 0.0_f64;
    for f in 0..2400 {
        if f == 400 {
            p_fresh.note_off(48);
            p_cycled.note_off(48);
        }
        let a = p_fresh.step_frame_f64();
        let b = p_cycled.step_frame_f64();
        max_diff = max_diff.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs());
    }
    assert_eq!(
        max_diff, 0.0,
        "clone_fresh() must match set_pedal(0.0) bit-identically across damper release"
    );
}

#[test]
fn golden_233b249_velgrid_spectral_parity() {
    let manifest_path = find_golden_manifest_path();
    let wav_dir = find_golden_wav_dir();
    let txt = std::fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", manifest_path.display(), e));
    let manifest: Value = serde_json::from_str(&txt).expect("parse golden_manifest.json");
    let velgrid = manifest["velgrid"]
        .as_object()
        .expect("velgrid object in golden_manifest.json");

    // Release verifies ALL 28 probes (7 registers x 4 velocities) over full 2.95s; debug verifies
    // 4 spanning registers/velocities over 0.40s (3 Welch windows) so default `cargo test` stays fast.
    let (probes, render_frames, hold_frames): (Vec<(u8, u8, u8)>, usize, usize) =
        if cfg!(debug_assertions) && wav_dir.is_some() {
            (
                vec![(21, 12, 95), (48, 12, 95), (60, 16, 127), (96, 3, 24)],
                19_200,
                19_200,
            )
        } else {
            let mut all = Vec::with_capacity(28);
            for &m in &[21u8, 36, 48, 60, 72, 84, 96] {
                for &(vl, mv) in &[(3u8, 24u8), (8, 63), (12, 95), (16, 127)] {
                    all.push((m, vl, mv));
                }
            }
            (
                all,
                ((1.35 + 1.60) * SR_HOST) as usize,
                (1.35 * SR_HOST) as usize,
            )
        };

    struct VelgridProbeResult {
        key: String,
        midi: u8,
        hold_metrics: Option<(f64, f64)>,
        full_mae: f64,
        d_pk: f64,
    }

    let base = template_piano();
    let results: Vec<VelgridProbeResult> = thread::scope(|s| {
        let handles: Vec<_> = probes
            .iter()
            .map(|&(midi, vl, mv)| {
                let key = format!("grid_m{}_v{}.wav", midi, vl);
                let g_entry = &velgrid[&key];
                let g_bands: [f64; 10] = std::array::from_fn(|i| {
                    g_entry["welch_10band_db"][i].as_f64().expect("golden band")
                });
                let g_pk = g_entry["sample_peak_dbfs"].as_f64().expect("golden peak");
                let wav_path = wav_dir.as_ref().map(|d| d.join("velgrid").join(&key));
                s.spawn(move || {
                    let raw = render_velgrid_probe_frames(base, midi, mv, render_frames);
                    let q16 = quantize_pcm16_like_golden(&raw, false);
                    let mono_full: Vec<f64> = q16.iter().map(|s| 0.5 * (s[0] + s[1])).collect();
                    let bands_full = welch_10band_db(&mono_full, SR_HOST);
                    let full_mae = bands_full
                        .iter()
                        .zip(&g_bands)
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>()
                        / 10.0;
                    let (_, pk) = stereo_rms_and_peak_dbfs(&q16);
                    let hold_metrics = wav_path.filter(|p| p.exists()).map(|p| {
                        let gold_wav = read_stereo_pcm16_wav(&p);
                        let hold_rel_db =
                            rel_waveform_rms_db(&q16[..hold_frames], &gold_wav[..hold_frames]);
                        let mono_hold: Vec<f64> = q16[..hold_frames]
                            .iter()
                            .map(|s| 0.5 * (s[0] + s[1]))
                            .collect();
                        let gold_hold: Vec<f64> = gold_wav[..hold_frames]
                            .iter()
                            .map(|s| 0.5 * (s[0] + s[1]))
                            .collect();
                        let hold_mae = welch_10band_db(&mono_hold, SR_HOST)
                            .iter()
                            .zip(welch_10band_db(&gold_hold, SR_HOST).iter())
                            .map(|(a, b)| (a - b).abs())
                            .sum::<f64>()
                            / 10.0;
                        (hold_mae, hold_rel_db)
                    });
                    VelgridProbeResult {
                        key,
                        midi,
                        hold_metrics,
                        full_mae,
                        d_pk: (pk - g_pk).abs(),
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let (mut sum_hold, mut max_hold, mut worst_hold_rel, mut n_hold) =
        (0.0_f64, 0.0_f64, f64::NEG_INFINITY, 0usize);
    let (mut sum_full, mut max_full, mut max_pk_diff) = (0.0_f64, 0.0_f64, 0.0_f64);
    for r in &results {
        sum_full += r.full_mae;
        max_full = max_full.max(r.full_mae);
        max_pk_diff = max_pk_diff.max(r.d_pk);
        if let Some((hold_mae, hold_rel_db)) = r.hold_metrics {
            sum_hold += hold_mae;
            max_hold = max_hold.max(hold_mae);
            worst_hold_rel = worst_hold_rel.max(hold_rel_db);
            n_hold += 1;
            let hold_mae_limit = if cfg!(debug_assertions) { 0.025 } else { 0.01 };
            assert!(
                hold_mae < hold_mae_limit,
                "hold-phase 10-band Welch drift on {}: {:.5} dB (>= {:.3} dB), rel_wf={:.2} dB",
                r.key,
                hold_mae,
                hold_mae_limit,
                hold_rel_db
            );
            assert!(
                hold_rel_db < -65.0,
                "hold-phase waveform drift on {}: {:.2} dB (>= -65 dB)",
                r.key,
                hold_rel_db
            );
        }
        assert!(
            r.d_pk < 0.01,
            "attack peak drift on {}: {:.5} dB (>= 0.01 dB)",
            r.key,
            r.d_pk
        );
        if r.midi > 89 && render_frames == ((1.35 + 1.60) * SR_HOST) as usize {
            assert!(
                r.full_mae < 0.01,
                "undamped full-2.95s drift on {}: {:.5} dB (>= 0.01 dB)",
                r.key,
                r.full_mae
            );
        }
    }
    let n = results.len() as f64;
    let mean_full = sum_full / n;
    println!(
        "GOLDEN_233B249_VELGRID_PARITY ({} probes, {} wav-checked): hold_MAE mean={:.5} dB max={:.5} dB (worst_wf={:.2} dB); full_2.95s_MAE mean={:.5} dB max={:.5} dB (expected release delta from fixed clone_fresh damper preload); max_dPeak={:.5} dB",
        results.len(),
        n_hold,
        sum_hold / n_hold.max(1) as f64,
        max_hold,
        worst_hold_rel,
        mean_full,
        max_full,
        max_pk_diff
    );
}

#[test]
fn golden_233b249_showcase_spectral_parity() {
    let manifest_path = find_golden_manifest_path();
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(&manifest_path).expect("read golden_manifest.json"),
    )
    .expect("parse golden_manifest.json");
    let wav_dir = find_golden_wav_dir();
    let (evs, full_frames) = build_concert_showcase_events();
    let render_frames = if cfg!(debug_assertions) && wav_dir.is_some() {
        19_200
    } else {
        full_frames
    };
    let mut piano = template_piano().clone_fresh();
    let mut out = vec![[0.0_f64; 2]; render_frames];
    let mut ev_idx = 0usize;
    for (f, slot) in out.iter_mut().enumerate() {
        let t_sec = (f as f64) / SR_HOST;
        while ev_idx < evs.len() && evs[ev_idx].0 <= t_sec {
            match evs[ev_idx].1 {
                ShowcaseEv::NoteOn(n, v) => piano.note_on_midi(n, v),
                ShowcaseEv::NoteOff(n) => piano.note_off(n),
                ShowcaseEv::Pedal(v) => piano.set_pedal(f64::from(v) / 127.0),
            }
            ev_idx += 1;
        }
        *slot = piano.step_frame_f64();
    }
    if let Some(dir) = wav_dir {
        let gold_wav = read_stereo_pcm16_wav(&dir.join("00_concert_grand_showcase_233b249.wav"));
        let q16 = if render_frames == full_frames {
            quantize_pcm16_like_golden(&out, true)
        } else {
            let mut g_pk = 1e-12_f64;
            for s in &gold_wav[..render_frames] {
                g_pk = g_pk.max(s[0].abs()).max(s[1].abs());
            }
            let mut o_pk = 1e-12_f64;
            for s in &out {
                o_pk = o_pk.max(s[0].abs()).max(s[1].abs());
            }
            let sc = g_pk / o_pk;
            out.iter().map(|s| [s[0] * sc, s[1] * sc]).collect()
        };
        let wf_db = rel_waveform_rms_db(&q16, &gold_wav[..render_frames]);
        let mono_m: Vec<f64> = q16.iter().map(|s| 0.5 * (s[0] + s[1])).collect();
        let mono_g: Vec<f64> = gold_wav[..render_frames]
            .iter()
            .map(|s| 0.5 * (s[0] + s[1]))
            .collect();
        let mae = welch_10band_db(&mono_m, SR_HOST)
            .iter()
            .zip(welch_10band_db(&mono_g, SR_HOST).iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / 10.0;
        println!(
            "GOLDEN_233B249_SHOWCASE_PARITY ({:.2}s): 10-band Welch MAE = {:.5} dB, waveform_rel_rms = {:.2} dB",
            render_frames as f64 / SR_HOST,
            mae,
            wf_db
        );
        assert!(
            mae < 0.01 && wf_db < -70.0,
            "showcase parity failed: MAE={:.5} dB, wf={:.2} dB",
            mae,
            wf_db
        );
    } else {
        let g_bands: [f64; 10] =
            std::array::from_fn(|i| manifest["showcase"]["welch_10band_db"][i].as_f64().unwrap());
        let q16 = quantize_pcm16_like_golden(&out, true);
        let mono: Vec<f64> = q16.iter().map(|s| 0.5 * (s[0] + s[1])).collect();
        let mae = welch_10band_db(&mono, SR_HOST)
            .iter()
            .zip(&g_bands)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / 10.0;
        println!(
            "GOLDEN_233B249_SHOWCASE_MANIFEST_PARITY: 10-band Welch MAE = {:.5} dB",
            mae
        );
        assert!(
            mae < 0.01,
            "showcase manifest parity failed: MAE={:.5} dB",
            mae
        );
    }
}

#[test]
#[ignore = "renders /tmp/unified_piano_{c3_test,showcase}.wav for direct Gate G10 listening"]
fn render_gate_g10_listening_probes() {
    let base = template_piano();
    let c3 = render_velgrid_probe(base, 48, 95);
    write_stereo_pcm16_wav("/tmp/unified_piano_c3_test.wav", 48_000, &c3, false);

    let (evs, total_frames) = build_concert_showcase_events();
    let mut piano = base.clone_fresh();
    let mut out = vec![[0.0_f64; 2]; total_frames];
    let mut ev_idx = 0usize;
    for (f, slot) in out.iter_mut().enumerate() {
        let t_sec = (f as f64) / SR_HOST;
        while ev_idx < evs.len() && evs[ev_idx].0 <= t_sec {
            match evs[ev_idx].1 {
                ShowcaseEv::NoteOn(n, v) => piano.note_on_midi(n, v),
                ShowcaseEv::NoteOff(n) => piano.note_off(n),
                ShowcaseEv::Pedal(v) => piano.set_pedal(f64::from(v) / 127.0),
            }
            ev_idx += 1;
        }
        *slot = piano.step_frame_f64();
    }
    write_stereo_pcm16_wav("/tmp/unified_piano_showcase.wav", 48_000, &out, true);
}
