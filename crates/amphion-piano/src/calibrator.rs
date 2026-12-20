//! Staged Offline f64 Physical Calibrator:
//!   - Stage 1 (Low-D, D = 10): True Covariance-Adapting (mu/mu_w, lambda)-CMA-ES on full 88-key
//!     AmphionMitPiano macro nonlinear C2 wool-crown hammer-string-bridge SI parameters.
//!   - Stage 2 (High-D, D = 156): 3-seed matched-budget True CMA-ES vs Central-FD-Verified Exact
//!     Reverse-Mode BPTT (Adam) over 560 passive spatial Rayleigh core modes + 192->3,536 upper
//!     orthotropic ribbed-spruce modes (560..15,600 Hz) + 64-channel unitary FWHT wave-port FDN,
//!     jointly fitted on 9 real SalamanderGrandPiano corpus notes (with 12-band smooth cosine recording
//!     nuisance G(c,f)) anchored by a 3.0 s polyphonic excerpt of the training SMD concert piece
//!     02_chopin_op10_no3_tristesse with c == 0, and exported strictly with c == [0.0; 12].

use crate::oracle::{audit_candidate_spec, measure_envelope_5ms_metrics, OracleAuditReport};
use crate::sota_piano::{parse_midi, AmphionMitPiano, MidiEv, PianoPhysicalSpec};
use crate::spec::BRIDGE_EXT_STRIDE;
use crate::spec::{
    apply_stage1_to_spec, build_canonical_spec_from_params, build_full_4096_tables,
    build_vibro_operators_with_grad, nuisance_basis, CanonicalDiscreteSpec, CorpusNote,
    NoteAcousticSummary, VibroOpWithGrad, VibroOperatorsF64, BPTT_UPPER_PROTOS, CORE_MODES, FDN_CH,
    FDN_STRIDE, HIGH_DIM, NUISANCE_DIM, NUM_EVAL_BANDS, SMD_NUM_BANDS, SR_HOST, STAGE1_DIM,
    UPPER_GPU_MODES,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs;
use std::thread;
use std::time::Instant;

pub const BPTT_NOTE_FRAMES: usize = 36_000; // 0.75 s @ 48 kHz (covers 640..740 ms late sustain decay!)
pub const PARITY_FRAMES_48K: usize = 9_600; // 0.20 s @ 48 kHz (75 real-time 128-frame VST3 blocks)
pub const SMD_ANCHOR_START_FRAME: usize = 120_000; // 2.50 s into Chopin Op.10 No.3
pub const SMD_ANCHOR_FRAMES: usize = 144_000; // 3.00 s polyphonic Chopin excerpt @ 48 kHz

const PROBES_PER_BAND: usize = 4;
const NUM_PROBES: usize = NUM_EVAL_BANDS * PROBES_PER_BAND; // 64 DFT probes across 55..11,500 Hz
const SMD_PROBES_PER_BAND: usize = 6;
const SMD_TOTAL_PROBES: usize = SMD_NUM_BANDS * SMD_PROBES_PER_BAND; // 60 DFT probes across 60..13,000 Hz

const SMD_BAND_EDGES: [(f64, f64); SMD_NUM_BANDS] = [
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

#[inline]
fn fwht64_ortho_arr(v: &mut [f64; FDN_CH]) {
    let mut h = 1usize;
    while h < FDN_CH {
        let mut i = 0usize;
        while i < FDN_CH {
            for j in i..(i + h) {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
    for x in v.iter_mut() {
        *x *= 0.125;
    }
}

#[inline]
fn pseudo_huber(r: f64, delta: f64) -> (f64, f64) {
    let u = r / delta;
    let rad = (1.0 + u * u).sqrt();
    let val = delta * delta * (rad - 1.0);
    let grad = r / rad;
    (val, grad)
}

fn onset_trim_target(samples: &[f64], target_len: usize) -> Vec<f64> {
    let pk = samples.iter().fold(1.0e-12_f64, |acc, &v| acc.max(v.abs()));
    let i0 = samples
        .iter()
        .position(|&v| v.abs() > 0.035 * pk)
        .unwrap_or(0)
        .saturating_sub(24);
    let mut out = vec![0.0_f64; target_len];
    let avail = samples.len().saturating_sub(i0).min(target_len);
    out[..avail].copy_from_slice(&samples[i0..(i0 + avail)]);
    out
}

fn eval_band_freq_edges() -> [f64; NUM_EVAL_BANDS + 1] {
    let mut edges = [0.0; NUM_EVAL_BANDS + 1];
    let f_min = 55.0_f64;
    let f_max = 11_500.0_f64;
    for (i, e) in edges.iter_mut().enumerate() {
        let u = (i as f64) / (NUM_EVAL_BANDS as f64);
        *e = f_min * (f_max / f_min).powf(u);
    }
    edges
}

fn make_hann_dft_basis(freqs: &[f64], len: usize) -> (Vec<f64>, Vec<f64>) {
    let mut w_sq = 0.0;
    let mut win = vec![0.0; len];
    for (i, w_slot) in win.iter_mut().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / ((len - 1).max(1) as f64)).cos());
        *w_slot = w;
        w_sq += w * w;
    }
    let norm = 1.0 / (w_sq * (len as f64)).sqrt().max(1.0e-15);
    let mut cs = vec![0.0; freqs.len() * len];
    let mut sn = vec![0.0; freqs.len() * len];
    for (fi, &f) in freqs.iter().enumerate() {
        let w = 2.0 * PI * f / SR_HOST;
        for i in 0..len {
            let a = w * (i as f64);
            cs[fi * len + i] = win[i] * norm * a.cos();
            sn[fi * len + i] = win[i] * norm * a.sin();
        }
    }
    (cs, sn)
}

pub struct NoteSpectralProjector {
    pub target: NoteAcousticSummary,
    pub target_trimmed_pcm: Vec<f64>,
    early_start: usize, // 720 (15 ms)
    early_len: usize,   // 3840 (15..95 ms)
    sust_start: usize,  // 4800 (100 ms)
    sust_len: usize,    // 4800 (100..200 ms)
    late_start: usize,  // 30720 (640..740 ms, also length 4800!)
    early_cos: Vec<f64>,
    early_sin: Vec<f64>,
    sust_cos: Vec<f64>,
    sust_sin: Vec<f64>,
    harm_cos: Vec<f64>,
    harm_sin: Vec<f64>,
    harm_cnt: usize,
    floor_cos: Vec<f64>,
    floor_sin: Vec<f64>,
    floor_cnt: usize,
}

pub fn build_projector(note: &CorpusNote) -> NoteSpectralProjector {
    let early_start = 720usize;
    let early_len = 3840usize;
    let sust_start = 4800usize;
    let sust_len = 4800usize;
    let late_start = 30_720usize; // 640..740 ms (length 4800)

    let band_edges = eval_band_freq_edges();
    let mut probe_freqs = [0.0_f64; NUM_PROBES];
    for b in 0..NUM_EVAL_BANDS {
        let (f0, f1) = (band_edges[b], band_edges[b + 1]);
        for p in 0..PROBES_PER_BAND {
            let frac = ((p as f64) + 0.5) / (PROBES_PER_BAND as f64);
            probe_freqs[b * PROBES_PER_BAND + p] = f0 * (f1 / f0).powf(frac);
        }
    }

    let (early_cos, early_sin) = make_hann_dft_basis(&probe_freqs, early_len);
    let (sust_cos, sust_sin) = make_hann_dft_basis(&probe_freqs, sust_len);

    let key_norm = ((note.midi as f64) - 21.0) / 87.0;
    let b_inh = 0.00009 + 0.00038 * key_norm * key_norm;
    let mut harm_freqs = Vec::new();
    let mut floor_freqs = Vec::new();
    for k in 1..42 {
        let kf = k as f64;
        let fk = note.f0_hz * kf * (1.0 + b_inh * kf * kf).sqrt();
        let k_mid = kf + 0.5;
        let f_mid = note.f0_hz * k_mid * (1.0 + b_inh * k_mid * k_mid).sqrt();
        if (980.0..=3520.0).contains(&fk) {
            harm_freqs.push(fk);
        }
        if (980.0..=3520.0).contains(&f_mid) {
            floor_freqs.push(f_mid);
        }
    }
    if harm_freqs.is_empty() {
        harm_freqs.push(note.f0_hz.clamp(1000.0, 3400.0));
    }
    if floor_freqs.is_empty() {
        floor_freqs.push((note.f0_hz * 1.5).clamp(1100.0, 3450.0));
    }
    let (harm_cos, harm_sin) = make_hann_dft_basis(&harm_freqs, sust_len);
    let (floor_cos, floor_sin) = make_hann_dft_basis(&floor_freqs, sust_len);

    let trimmed = onset_trim_target(&note.samples_48k, BPTT_NOTE_FRAMES);
    let mut proj = NoteSpectralProjector {
        target: NoteAcousticSummary {
            name: note.name.clone(),
            midi: note.midi,
            split: if note.is_train {
                "train".to_string()
            } else {
                "held_out".to_string()
            },
            early_bands_db: vec![0.0; NUM_EVAL_BANDS],
            sust_bands_db: vec![0.0; NUM_EVAL_BANDS],
            decay_drops_db: vec![0.0; NUM_EVAL_BANDS],
            att_25_4k_db: 0.0,
            att_4_7k_db: 0.0,
            att_tilt_db: 0.0,
            sust_needle_to_floor_db: 0.0,
            attack_peak_ms: 0.0,
            sustain_700ms_drop_db: 0.0,
        },
        target_trimmed_pcm: trimmed.clone(),
        early_start,
        early_len,
        sust_start,
        sust_len,
        late_start,
        early_cos,
        early_sin,
        sust_cos,
        sust_sin,
        harm_cos,
        harm_sin,
        harm_cnt: harm_freqs.len(),
        floor_cos,
        floor_sin,
        floor_cnt: floor_freqs.len(),
    };
    proj.target =
        extract_summary_with_projector(&proj, &trimmed, &note.name, note.midi, note.is_train);
    proj
}

pub fn extract_summary_with_projector(
    proj: &NoteSpectralProjector,
    y_raw: &[f64],
    name: &str,
    midi: u8,
    is_train: bool,
) -> NoteAcousticSummary {
    let n = y_raw.len();
    let rms = (y_raw.iter().map(|&v| v * v).sum::<f64>() / (n as f64) + 1.0e-12).sqrt();
    let y: Vec<f64> = y_raw.iter().map(|&v| v / rms).collect();
    let ln10 = 10.0_f64.ln();
    let eps_p = 1.0e-12_f64;
    let has_late = n >= proj.late_start + proj.sust_len;
    let decay_win_start = if has_late {
        proj.late_start
    } else {
        proj.sust_start
    };

    let mut early_bands_db = vec![0.0; NUM_EVAL_BANDS];
    let mut sust_bands_db = vec![0.0; NUM_EVAL_BANDS];
    let mut decay_drops_db = vec![0.0; NUM_EVAL_BANDS];

    for b in 0..NUM_EVAL_BANDS {
        let mut pe = 0.0;
        let mut ps = 0.0;
        let mut pl = 0.0;
        for p in 0..PROBES_PER_BAND {
            let pidx = b * PROBES_PER_BAND + p;
            let e_off = pidx * proj.early_len;
            let (mut re, mut im) = (0.0, 0.0);
            for i in 0..proj.early_len {
                let s = y[proj.early_start + i];
                re += proj.early_cos[e_off + i] * s;
                im += proj.early_sin[e_off + i] * s;
            }
            pe += re * re + im * im;

            let s_off = pidx * proj.sust_len;
            let (mut rs, mut is) = (0.0, 0.0);
            for i in 0..proj.sust_len {
                let s = y[proj.sust_start + i];
                rs += proj.sust_cos[s_off + i] * s;
                is += proj.sust_sin[s_off + i] * s;
            }
            ps += rs * rs + is * is;

            if has_late {
                let (mut rl, mut il) = (0.0, 0.0);
                for i in 0..proj.sust_len {
                    let s = y[decay_win_start + i];
                    rl += proj.sust_cos[s_off + i] * s;
                    il += proj.sust_sin[s_off + i] * s;
                }
                pl += rl * rl + il * il;
            } else {
                pl = ps;
            }
        }
        early_bands_db[b] = 10.0 * (pe / (PROBES_PER_BAND as f64) + eps_p).ln() / ln10;
        sust_bands_db[b] = 10.0 * (ps / (PROBES_PER_BAND as f64) + eps_p).ln() / ln10;
        let late_db = 10.0 * (pl / (PROBES_PER_BAND as f64) + eps_p).ln() / ln10;
        decay_drops_db[b] = early_bands_db[b] - late_db;
    }

    let mut ph_sum = 0.0;
    for h in 0..proj.harm_cnt {
        let off = h * proj.sust_len;
        let (mut r, mut im) = (0.0, 0.0);
        for i in 0..proj.sust_len {
            let s = y[proj.sust_start + i];
            r += proj.harm_cos[off + i] * s;
            im += proj.harm_sin[off + i] * s;
        }
        ph_sum += r * r + im * im;
    }
    let mut pf_sum = 0.0;
    for fl in 0..proj.floor_cnt {
        let off = fl * proj.sust_len;
        let (mut r, mut im) = (0.0, 0.0);
        for i in 0..proj.sust_len {
            let s = y[proj.sust_start + i];
            r += proj.floor_cos[off + i] * s;
            im += proj.floor_sin[off + i] * s;
        }
        pf_sum += r * r + im * im;
    }
    let harm_db = 10.0 * (ph_sum / (proj.harm_cnt as f64) + eps_p).ln() / ln10;
    let floor_db = 10.0 * (pf_sum / (proj.floor_cnt as f64) + eps_p).ln() / ln10;
    let needle_db = harm_db - floor_db;

    // Band indices across 55..11,500 Hz (16 log bands):
    // b=11..12 cover ~2,450..4,800 Hz; b=13..14 cover ~4,800..9,500 Hz
    let att_25_4k = 0.5 * (early_bands_db[11] + early_bands_db[12]);
    let att_4_7k = 0.5 * (early_bands_db[13] + early_bands_db[14]);
    let (att_ms, drop_700_db) = measure_envelope_5ms_metrics(y_raw);

    NoteAcousticSummary {
        name: name.to_string(),
        midi,
        split: if is_train {
            "train".to_string()
        } else {
            "held_out".to_string()
        },
        early_bands_db,
        sust_bands_db,
        decay_drops_db,
        att_25_4k_db: att_25_4k,
        att_4_7k_db: att_4_7k,
        att_tilt_db: att_4_7k - att_25_4k,
        sust_needle_to_floor_db: needle_db,
        attack_peak_ms: att_ms,
        sustain_700ms_drop_db: drop_700_db,
    }
}

fn note_loss_and_dy(
    proj: &NoteSpectralProjector,
    y_raw: &[f64],
    nuisance_c: &[f64; NUISANCE_DIM],
    nbasis: &[[f64; NUISANCE_DIM]; NUM_EVAL_BANDS],
    compute_grad: bool,
) -> (f64, Vec<f64>, [f64; NUISANCE_DIM], f64, f64) {
    let n = y_raw.len();
    let eps_rms = 1.0e-12_f64;
    let mean_sq = y_raw.iter().map(|&v| v * v).sum::<f64>() / (n as f64);
    let rms = (mean_sq + eps_rms).sqrt();
    let yn: Vec<f64> = y_raw.iter().map(|&v| v / rms).collect();

    let ln10 = 10.0_f64.ln();
    let k_db = 10.0 / ln10;
    let eps_p = 1.0e-12_f64;
    let inv_pb = 1.0 / (PROBES_PER_BAND as f64);

    let mut dl_dyn = if compute_grad {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    };
    let mut grad_c = [0.0_f64; NUISANCE_DIM];
    let mut total_loss = 0.0_f64;
    let mut early_mae = 0.0_f64;
    let mut decay_mae = 0.0_f64;

    let w_early = 1.0 / (NUM_EVAL_BANDS as f64);
    let w_sust = 0.85 / (NUM_EVAL_BANDS as f64);
    let w_decay = 0.75 / (NUM_EVAL_BANDS as f64);

    for b in 0..NUM_EVAL_BANDS {
        let mut nuis_db = 0.0_f64;
        for m in 0..NUISANCE_DIM {
            nuis_db += nbasis[b][m] * nuisance_c[m];
        }

        let mut pe = 0.0_f64;
        let mut ps = 0.0_f64;
        let mut pl = 0.0_f64;
        let mut re_arr = [0.0_f64; PROBES_PER_BAND];
        let mut im_arr = [0.0_f64; PROBES_PER_BAND];
        let mut rs_arr = [0.0_f64; PROBES_PER_BAND];
        let mut is_arr = [0.0_f64; PROBES_PER_BAND];
        let mut rl_arr = [0.0_f64; PROBES_PER_BAND];
        let mut il_arr = [0.0_f64; PROBES_PER_BAND];

        for p in 0..PROBES_PER_BAND {
            let pidx = b * PROBES_PER_BAND + p;
            let e_off = pidx * proj.early_len;
            let (mut re, mut im) = (0.0, 0.0);
            for i in 0..proj.early_len {
                let s = yn[proj.early_start + i];
                re += proj.early_cos[e_off + i] * s;
                im += proj.early_sin[e_off + i] * s;
            }
            re_arr[p] = re;
            im_arr[p] = im;
            pe += re * re + im * im;

            let s_off = pidx * proj.sust_len;
            let (mut rs, mut is) = (0.0, 0.0);
            let (mut rl, mut il) = (0.0, 0.0);
            for i in 0..proj.sust_len {
                let ss = yn[proj.sust_start + i];
                let cs_v = proj.sust_cos[s_off + i];
                let sn_v = proj.sust_sin[s_off + i];
                rs += cs_v * ss;
                is += sn_v * ss;
                let sl = yn[proj.late_start + i];
                rl += cs_v * sl;
                il += sn_v * sl;
            }
            rs_arr[p] = rs;
            is_arr[p] = is;
            rl_arr[p] = rl;
            il_arr[p] = il;
            ps += rs * rs + is * is;
            pl += rl * rl + il * il;
        }

        let pe_m = pe * inv_pb + eps_p;
        let ps_m = ps * inv_pb + eps_p;
        let pl_m = pl * inv_pb + eps_p;
        let e_db = k_db * pe_m.ln();
        let s_db = k_db * ps_m.ln();
        let l_db = k_db * pl_m.ln();
        let d_db = e_db - l_db;

        let r_e = (e_db + nuis_db) - proj.target.early_bands_db[b];
        let r_s = (s_db + nuis_db) - proj.target.sust_bands_db[b];
        let r_d = d_db - proj.target.decay_drops_db[b];

        early_mae += r_e.abs() / (NUM_EVAL_BANDS as f64);
        decay_mae += r_d.abs() / (NUM_EVAL_BANDS as f64);

        let (le, ge) = pseudo_huber(r_e, 3.0);
        let (ls, gs) = pseudo_huber(r_s, 3.0);
        let (ld, gd) = pseudo_huber(r_d, 3.0);
        total_loss += w_early * le + w_sust * ls + w_decay * ld;

        if compute_grad {
            let dl_dedb = w_early * ge + w_decay * gd;
            let dl_dsdb = w_sust * gs;
            let dl_dldb = -w_decay * gd;
            let dl_dnuis = w_early * ge + w_sust * gs;
            for m in 0..NUISANCE_DIM {
                grad_c[m] += dl_dnuis * nbasis[b][m];
            }

            let ce_scale = dl_dedb * (k_db / pe_m) * inv_pb * 2.0;
            let cs_scale = dl_dsdb * (k_db / ps_m) * inv_pb * 2.0;
            let cl_scale = dl_dldb * (k_db / pl_m) * inv_pb * 2.0;

            for p in 0..PROBES_PER_BAND {
                let pidx = b * PROBES_PER_BAND + p;
                let e_off = pidx * proj.early_len;
                let cre = ce_scale * re_arr[p];
                let cim = ce_scale * im_arr[p];
                for i in 0..proj.early_len {
                    dl_dyn[proj.early_start + i] +=
                        cre * proj.early_cos[e_off + i] + cim * proj.early_sin[e_off + i];
                }

                let s_off = pidx * proj.sust_len;
                let crs = cs_scale * rs_arr[p];
                let cis = cs_scale * is_arr[p];
                let crl = cl_scale * rl_arr[p];
                let cil = cl_scale * il_arr[p];
                for i in 0..proj.sust_len {
                    let cs_v = proj.sust_cos[s_off + i];
                    let sn_v = proj.sust_sin[s_off + i];
                    dl_dyn[proj.sust_start + i] += crs * cs_v + cis * sn_v;
                    dl_dyn[proj.late_start + i] += crl * cs_v + cil * sn_v;
                }
            }
        }
    }

    // 1.0..3.5 kHz Wood-Chest Needle-to-Floor De-Glassing Penalty
    let mut ph_sum = 0.0_f64;
    let mut rh_vec = vec![0.0_f64; proj.harm_cnt];
    let mut ih_vec = vec![0.0_f64; proj.harm_cnt];
    for h in 0..proj.harm_cnt {
        let off = h * proj.sust_len;
        let (mut r, mut im) = (0.0, 0.0);
        for i in 0..proj.sust_len {
            let s = yn[proj.sust_start + i];
            r += proj.harm_cos[off + i] * s;
            im += proj.harm_sin[off + i] * s;
        }
        rh_vec[h] = r;
        ih_vec[h] = im;
        ph_sum += r * r + im * im;
    }
    let mut pf_sum = 0.0_f64;
    let mut rf_vec = vec![0.0_f64; proj.floor_cnt];
    let mut if_vec = vec![0.0_f64; proj.floor_cnt];
    for fl in 0..proj.floor_cnt {
        let off = fl * proj.sust_len;
        let (mut r, mut im) = (0.0, 0.0);
        for i in 0..proj.sust_len {
            let s = yn[proj.sust_start + i];
            r += proj.floor_cos[off + i] * s;
            im += proj.floor_sin[off + i] * s;
        }
        rf_vec[fl] = r;
        if_vec[fl] = im;
        pf_sum += r * r + im * im;
    }
    let inv_hc = 1.0 / (proj.harm_cnt as f64);
    let inv_fc = 1.0 / (proj.floor_cnt as f64);
    let ph_m = ph_sum * inv_hc + eps_p;
    let pf_m = pf_sum * inv_fc + eps_p;
    let ntf_db = k_db * ph_m.ln() - k_db * pf_m.ln();
    let r_ntf = ntf_db - proj.target.sust_needle_to_floor_db;
    let w_ntf = 0.14_f64;
    let (l_ntf, g_ntf) = pseudo_huber(r_ntf, 4.0);
    total_loss += w_ntf * l_ntf;

    if compute_grad {
        let ch_s = (w_ntf * g_ntf) * (k_db / ph_m) * inv_hc * 2.0;
        let cf_s = -(w_ntf * g_ntf) * (k_db / pf_m) * inv_fc * 2.0;
        for h in 0..proj.harm_cnt {
            let off = h * proj.sust_len;
            let cr = ch_s * rh_vec[h];
            let ci = ch_s * ih_vec[h];
            for i in 0..proj.sust_len {
                dl_dyn[proj.sust_start + i] +=
                    cr * proj.harm_cos[off + i] + ci * proj.harm_sin[off + i];
            }
        }
        for fl in 0..proj.floor_cnt {
            let off = fl * proj.sust_len;
            let cr = cf_s * rf_vec[fl];
            let ci = cf_s * if_vec[fl];
            for i in 0..proj.sust_len {
                dl_dyn[proj.sust_start + i] +=
                    cr * proj.floor_cos[off + i] + ci * proj.floor_sin[off + i];
            }
        }
    }

    let dl_dy = if compute_grad {
        let dot_yn = dl_dyn
            .iter()
            .zip(yn.iter())
            .map(|(&g, &y)| g * y)
            .sum::<f64>()
            / (n as f64);
        dl_dyn
            .iter()
            .zip(yn.iter())
            .map(|(&g, &y)| (g - y * dot_yn) / rms)
            .collect()
    } else {
        Vec::new()
    };

    (total_loss, dl_dy, grad_c, early_mae, decay_mae)
}

pub struct SmdConcertAnchorProjector {
    win_len: usize,
    win_starts: Vec<usize>,
    probe_cos: Vec<f64>,
    probe_sin: Vec<f64>,
    pub target_bands_db: [f64; SMD_NUM_BANDS],
}

fn load_wav_mono_slice(path: &str, start_frame: usize, frames: usize) -> Vec<f64> {
    let mut reader = hound::WavReader::open(path).expect("open smd real wav");
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let scale = 1.0 / ((1i64 << (spec.bits_per_sample.saturating_sub(1))) as f64).max(1.0);
    let mut samples_iter = reader.samples::<i32>();
    for _ in 0..(start_frame * ch) {
        let _ = samples_iter.next();
    }
    let mut out = Vec::with_capacity(frames);
    for _ in 0..frames {
        let mut acc = 0.0_f64;
        let mut got = 0usize;
        for _ in 0..ch {
            if let Some(Ok(v)) = samples_iter.next() {
                acc += (v as f64) * scale;
                got += 1;
            }
        }
        if got == 0 {
            break;
        }
        out.push(acc / (got as f64));
    }
    while out.len() < frames {
        out.push(0.0);
    }
    out
}

fn build_smd_anchor_projector(real_wav_path: &str) -> SmdConcertAnchorProjector {
    let win_len = 8192usize;
    let hop = 8192usize;
    let real_mono = load_wav_mono_slice(real_wav_path, SMD_ANCHOR_START_FRAME, SMD_ANCHOR_FRAMES);
    let mut win_starts = Vec::new();
    let mut pos = 0usize;
    while pos + win_len <= SMD_ANCHOR_FRAMES {
        win_starts.push(pos);
        pos += hop;
    }

    let mut freqs = [0.0_f64; SMD_TOTAL_PROBES];
    for b in 0..SMD_NUM_BANDS {
        let (f0, f1) = SMD_BAND_EDGES[b];
        for p in 0..SMD_PROBES_PER_BAND {
            let frac = ((p as f64) + 0.5) / (SMD_PROBES_PER_BAND as f64);
            freqs[b * SMD_PROBES_PER_BAND + p] = f0 * (f1 / f0).powf(frac);
        }
    }
    let (probe_cos, probe_sin) = make_hann_dft_basis(&freqs, win_len);
    let mut proj = SmdConcertAnchorProjector {
        win_len,
        win_starts,
        probe_cos,
        probe_sin,
        target_bands_db: [0.0; SMD_NUM_BANDS],
    };
    let (_, _, tb) = smd_anchor_loss_and_dy(&proj, &real_mono, false);
    proj.target_bands_db = tb;
    proj
}

fn smd_anchor_loss_and_dy(
    proj: &SmdConcertAnchorProjector,
    y_raw: &[f64],
    compute_grad: bool,
) -> (f64, Vec<f64>, [f64; SMD_NUM_BANDS]) {
    let n = y_raw.len();
    let eps_rms = 1.0e-12_f64;
    let rms = (y_raw.iter().map(|&v| v * v).sum::<f64>() / (n as f64) + eps_rms).sqrt();
    let yn: Vec<f64> = y_raw.iter().map(|&v| v / rms).collect();

    let ln10 = 10.0_f64.ln();
    let k_db = 10.0 / ln10;
    let eps_p = 1.0e-12_f64;
    let nw = proj.win_starts.len();
    let norm_p = 1.0 / ((nw * SMD_PROBES_PER_BAND) as f64);

    let mut bands_db = [0.0_f64; SMD_NUM_BANDS];
    let mut dl_dyn = if compute_grad {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    };
    let mut loss = 0.0_f64;
    let w_band = 1.35 / (SMD_NUM_BANDS as f64);

    for b in 0..SMD_NUM_BANDS {
        let mut p_acc = 0.0_f64;
        let mut re_mat = vec![0.0_f64; nw * SMD_PROBES_PER_BAND];
        let mut im_mat = vec![0.0_f64; nw * SMD_PROBES_PER_BAND];
        for (wi, &ws) in proj.win_starts.iter().enumerate() {
            for p in 0..SMD_PROBES_PER_BAND {
                let pidx = b * SMD_PROBES_PER_BAND + p;
                let off = pidx * proj.win_len;
                let (mut r, mut im) = (0.0, 0.0);
                for i in 0..proj.win_len {
                    let s = yn[ws + i];
                    r += proj.probe_cos[off + i] * s;
                    im += proj.probe_sin[off + i] * s;
                }
                re_mat[wi * SMD_PROBES_PER_BAND + p] = r;
                im_mat[wi * SMD_PROBES_PER_BAND + p] = im;
                p_acc += r * r + im * im;
            }
        }
        let pm = p_acc * norm_p + eps_p;
        let b_db = k_db * pm.ln();
        bands_db[b] = b_db;
        let r_b = b_db - proj.target_bands_db[b];
        let (lb, gb) = pseudo_huber(r_b, 2.5);
        loss += w_band * lb;

        if compute_grad {
            let c_scale = (w_band * gb) * (k_db / pm) * norm_p * 2.0;
            for (wi, &ws) in proj.win_starts.iter().enumerate() {
                for p in 0..SMD_PROBES_PER_BAND {
                    let pidx = b * SMD_PROBES_PER_BAND + p;
                    let off = pidx * proj.win_len;
                    let cr = c_scale * re_mat[wi * SMD_PROBES_PER_BAND + p];
                    let ci = c_scale * im_mat[wi * SMD_PROBES_PER_BAND + p];
                    for i in 0..proj.win_len {
                        dl_dyn[ws + i] +=
                            cr * proj.probe_cos[off + i] + ci * proj.probe_sin[off + i];
                    }
                }
            }
        }
    }

    let dl_dy = if compute_grad {
        let dot_yn = dl_dyn
            .iter()
            .zip(yn.iter())
            .map(|(&g, &y)| g * y)
            .sum::<f64>()
            / (n as f64);
        dl_dyn
            .iter()
            .zip(yn.iter())
            .map(|(&g, &y)| (g - y * dot_yn) / rms)
            .collect()
    } else {
        Vec::new()
    };

    (loss, dl_dy, bands_db)
}

/// Pre-simulated coupled 88-key core trajectory for exact Stage-2 f64 forward & reverse-mode BPTT.
pub struct CoreTrajectory {
    pub frames: usize,
    pub r_hp: f64,
    pub pa_scale: f64,
    pub core_fdn_mono: Vec<f64>, // [frames]
    pub bridge_fv: Vec<f64>,     // [frames]
    pub bridge_f_chassis: Vec<f64>,
    pub bridge_f_duplex: Vec<f64>,
    pub bridge_fh: Vec<f64>,      // [frames]
    pub core_mode_mono: Vec<f64>, // [CORE_MODES * frames]
}

fn record_note_core_trajectory_from_template(
    template: &AmphionMitPiano,
    midi: u8,
    vel: u8,
    frames: usize,
) -> CoreTrajectory {
    let mut piano = template.clone_fresh();
    piano.set_pedal(0.0);
    piano.note_on(midi, vel);

    let r_hp = (-2.0 * PI * piano.spec.radiation.dc_blocker_hz / SR_HOST).exp();
    let pa_scale = piano.spec.radiation.pa_to_fullscale;
    let mut base_vel_m = [0.0_f64; CORE_MODES];
    let mut base_disp_m = [0.0_f64; CORE_MODES];
    for i in 0..CORE_MODES {
        base_vel_m[i] = 0.5 * (piano.board.core_rad_l_vel[i] + piano.board.core_rad_r_vel[i]);
        base_disp_m[i] = 0.5 * (piano.board.core_rad_l_disp[i] + piano.board.core_rad_r_disp[i]);
    }

    let mut core_fdn_mono = vec![0.0_f64; frames];
    let mut bridge_fv = vec![0.0_f64; frames];
    let mut bridge_fh = vec![0.0_f64; frames];
    let mut bridge_f_chassis = vec![0.0; frames];
    let mut bridge_f_duplex = vec![0.0; frames];
    let mut core_mode_mono = vec![0.0_f64; CORE_MODES * frames];

    for t in 0..frames {
        let fdn_lr = piano.step_coupled_core_frame();
        core_fdn_mono[t] = 0.5 * (fdn_lr[0] + fdn_lr[1]);
        bridge_fv[t] = piano.last_net_fv;
        bridge_fh[t] = piano.last_net_fh;
        bridge_f_chassis[t] = piano.last_net_f_chassis;
        bridge_f_duplex[t] = piano.last_net_f_duplex;
        for i in 0..CORE_MODES {
            core_mode_mono[i * frames + t] =
                piano.board.v_b[i] * base_vel_m[i] + piano.board.q_b[i] * base_disp_m[i];
        }
    }

    CoreTrajectory {
        frames,
        r_hp,
        pa_scale,
        core_fdn_mono,
        bridge_fv,
        bridge_fh,
        bridge_f_chassis,
        bridge_f_duplex,
        core_mode_mono,
    }
}

fn record_smd_excerpt_core_trajectory_from_template(
    template: &AmphionMitPiano,
    midi_path: &str,
    start_frame: usize,
    frames: usize,
) -> CoreTrajectory {
    let bytes = fs::read(midi_path).expect("read smd train midi");
    let evs = parse_midi(&bytes);
    let mut piano = template.clone_fresh();

    let r_hp = (-2.0 * PI * piano.spec.radiation.dc_blocker_hz / SR_HOST).exp();
    let pa_scale = piano.spec.radiation.pa_to_fullscale;
    let mut base_vel_m = [0.0_f64; CORE_MODES];
    let mut base_disp_m = [0.0_f64; CORE_MODES];
    for i in 0..CORE_MODES {
        base_vel_m[i] = 0.5 * (piano.board.core_rad_l_vel[i] + piano.board.core_rad_r_vel[i]);
        base_disp_m[i] = 0.5 * (piano.board.core_rad_l_disp[i] + piano.board.core_rad_r_disp[i]);
    }

    let total_end = start_frame + frames;
    let mut ev_idx = 0usize;
    let mut core_fdn_mono = vec![0.0_f64; frames];
    let mut bridge_fv = vec![0.0_f64; frames];
    let mut bridge_fh = vec![0.0_f64; frames];
    let mut bridge_f_chassis = vec![0.0; frames];
    let mut bridge_f_duplex = vec![0.0; frames];
    let mut core_mode_mono = vec![0.0_f64; CORE_MODES * frames];

    for g_frame in 0..total_end {
        let t_sec = (g_frame as f64) / SR_HOST;
        while ev_idx < evs.len() && evs[ev_idx].0 <= t_sec {
            match evs[ev_idx].1 {
                MidiEv::NoteOn(n, v) => piano.note_on(n, v),
                MidiEv::NoteOff(n) => piano.note_off(n),
                MidiEv::Pedal(v) => piano.set_pedal((v as f64) / 127.0),
                MidiEv::Sostenuto(v) => piano.set_sostenuto((v as f64) / 127.0),
                MidiEv::UnaCorda(v) => piano.set_una_corda((v as f64) / 127.0),
            }
            ev_idx += 1;
        }
        let fdn_lr = piano.step_coupled_core_frame();
        if g_frame >= start_frame {
            let t = g_frame - start_frame;
            core_fdn_mono[t] = 0.5 * (fdn_lr[0] + fdn_lr[1]);
            bridge_fv[t] = piano.last_net_fv;
            bridge_fh[t] = piano.last_net_fh;
            bridge_f_chassis[t] = piano.last_net_f_chassis;
            bridge_f_duplex[t] = piano.last_net_f_duplex;
            for i in 0..CORE_MODES {
                core_mode_mono[i * frames + t] =
                    piano.board.v_b[i] * base_vel_m[i] + piano.board.q_b[i] * base_disp_m[i];
            }
        }
    }

    CoreTrajectory {
        frames,
        r_hp,
        pa_scale,
        core_fdn_mono,
        bridge_fv,
        bridge_fh,
        bridge_f_chassis,
        bridge_f_duplex,
        core_mode_mono,
    }
}

/// Forward pass only (for CMA-ES, FD gradient check, and held-out evaluation) on 192-prototype BPTT model.
fn forward_proto_mono(traj: &CoreTrajectory, ops: &VibroOperatorsF64) -> Vec<f64> {
    let n = traj.frames;
    let mut p_tot = traj.core_fdn_mono.clone();
    for i in 0..CORE_MODES {
        let g = ops.core_rad_scale[i];
        let row = &traj.core_mode_mono[(i * n)..((i + 1) * n)];
        for t in 0..n {
            p_tot[t] += g * row[t];
        }
    }

    let mut proto_rad_m = [0.0_f64; BPTT_UPPER_PROTOS];
    for p in 0..BPTT_UPPER_PROTOS {
        proto_rad_m[p] = 0.5 * (ops.proto_rad_l[p] + ops.proto_rad_r[p]);
    }
    let mut fdn_rad_m = [0.0_f64; FDN_CH];
    for c in 0..FDN_CH {
        fdn_rad_m[c] = 0.5 * (ops.fdn_rad_l[c] + ops.fdn_rad_r[c]);
    }

    let mut q = [0.0_f64; BPTT_UPPER_PROTOS];
    let mut p_m = [0.0_f64; BPTT_UPPER_PROTOS];
    let mut fdn_buf = vec![0.0_f64; FDN_CH * FDN_STRIDE];

    for t in 0..n {
        let fv = traj.bridge_fv[t];
        let fh = traj.bridge_fh[t];
        let fc = traj.bridge_f_chassis[t];
        let fd = traj.bridge_f_duplex[t];
        for p in 0..BPTT_UPPER_PROTOS {
            let q0 = q[p];
            let p0 = p_m[p];
            let dc = ops.proto_decay[p];
            q[p] = dc * (ops.proto_cos[p] * q0 + ops.proto_sin[p] * p0);
            p_m[p] = dc * (ops.proto_cos[p] * p0 - ops.proto_sin[p] * q0)
                + (fv * ops.proto_bw_v[p]
                    + fh * ops.proto_bw_h[p]
                    + fc * ops.proto_bw_chassis[p]
                    + fd * ops.proto_bw_duplex[p]);
        }

        let mut wm = [0.0_f64; FDN_CH];
        for c in 0..FDN_CH {
            let len = ops.fdn_lens[c] as usize;
            let ptr = t % len;
            wm[c] = fdn_buf[c * FDN_STRIDE + ptr];
        }
        fwht64_ortho_arr(&mut wm);

        let mut fdn_p = 0.0_f64;
        for c in 0..FDN_CH {
            let len = ops.fdn_lens[c] as usize;
            let ptr = t % len;
            let vb = p_m[c];
            let cs = ops.fdn_cos[c];
            let sn = ops.fdn_sin[c];
            p_m[c] = cs * vb + sn * wm[c];
            fdn_buf[c * FDN_STRIDE + ptr] = ops.fdn_gain[c] * (cs * wm[c] - sn * vb);
            fdn_p += wm[c] * fdn_rad_m[c];
        }

        let mut up_p = fdn_p;
        for p in 0..BPTT_UPPER_PROTOS {
            up_p += p_m[p] * proto_rad_m[p];
        }
        p_tot[t] += up_p;
    }

    let mut y = vec![0.0_f64; n];
    let mut hp_in = 0.0_f64;
    let mut hp_out = 0.0_f64;
    for t in 0..n {
        let raw = p_tot[t] * traj.pa_scale;
        let out = raw - hp_in + traj.r_hp * hp_out;
        hp_in = raw;
        hp_out = out;
        y[t] = out;
    }
    y
}

/// Exact Forward + Reverse-Mode BPTT Adjoint through DC blocker, 64-ch FWHT wave-port FDN,
/// 192 upper orthotropic modes, and 560 spatial-Rayleigh Reissner-Mindlin core modes.
fn forward_and_bptt_grad<F>(
    traj: &CoreTrajectory,
    op_g: &VibroOpWithGrad,
    loss_fn: F,
) -> (f64, [f64; HIGH_DIM])
where
    F: FnOnce(&[f64]) -> (f64, Vec<f64>),
{
    let n = traj.frames;
    let ops = &op_g.ops;
    let mut p_tot = traj.core_fdn_mono.clone();
    for i in 0..CORE_MODES {
        let g = ops.core_rad_scale[i];
        let row = &traj.core_mode_mono[(i * n)..((i + 1) * n)];
        for t in 0..n {
            p_tot[t] += g * row[t];
        }
    }

    let mut proto_rad_m = [0.0_f64; BPTT_UPPER_PROTOS];
    for p in 0..BPTT_UPPER_PROTOS {
        proto_rad_m[p] = 0.5 * (ops.proto_rad_l[p] + ops.proto_rad_r[p]);
    }
    let mut fdn_rad_m = [0.0_f64; FDN_CH];
    for c in 0..FDN_CH {
        fdn_rad_m[c] = 0.5 * (ops.fdn_rad_l[c] + ops.fdn_rad_r[c]);
    }

    let mut q_pre_hist = vec![0.0_f64; n * BPTT_UPPER_PROTOS];
    let mut p_pre_hist = vec![0.0_f64; n * BPTT_UPPER_PROTOS];
    let mut vb_pre_hist = vec![0.0_f64; n * FDN_CH];
    let mut wm_hist = vec![0.0_f64; n * FDN_CH];

    let mut q = [0.0_f64; BPTT_UPPER_PROTOS];
    let mut p_m = [0.0_f64; BPTT_UPPER_PROTOS];
    let mut fdn_buf = vec![0.0_f64; FDN_CH * FDN_STRIDE];

    for t in 0..n {
        let base_u = t * BPTT_UPPER_PROTOS;
        q_pre_hist[base_u..(base_u + BPTT_UPPER_PROTOS)].copy_from_slice(&q);
        p_pre_hist[base_u..(base_u + BPTT_UPPER_PROTOS)].copy_from_slice(&p_m);

        let fv = traj.bridge_fv[t];
        let fh = traj.bridge_fh[t];
        let fc = traj.bridge_f_chassis[t];
        let fd = traj.bridge_f_duplex[t];
        for p in 0..BPTT_UPPER_PROTOS {
            let q0 = q[p];
            let p0 = p_m[p];
            let dc = ops.proto_decay[p];
            q[p] = dc * (ops.proto_cos[p] * q0 + ops.proto_sin[p] * p0);
            p_m[p] = dc * (ops.proto_cos[p] * p0 - ops.proto_sin[p] * q0)
                + (fv * ops.proto_bw_v[p]
                    + fh * ops.proto_bw_h[p]
                    + fc * ops.proto_bw_chassis[p]
                    + fd * ops.proto_bw_duplex[p]);
        }

        let mut wm = [0.0_f64; FDN_CH];
        for c in 0..FDN_CH {
            let len = ops.fdn_lens[c] as usize;
            let ptr = t % len;
            wm[c] = fdn_buf[c * FDN_STRIDE + ptr];
        }
        fwht64_ortho_arr(&mut wm);

        let base_f = t * FDN_CH;
        vb_pre_hist[base_f..(base_f + FDN_CH)].copy_from_slice(&p_m[..FDN_CH]);
        wm_hist[base_f..(base_f + FDN_CH)].copy_from_slice(&wm);

        let mut fdn_p = 0.0_f64;
        for c in 0..FDN_CH {
            let len = ops.fdn_lens[c] as usize;
            let ptr = t % len;
            let vb = p_m[c];
            let cs = ops.fdn_cos[c];
            let sn = ops.fdn_sin[c];
            p_m[c] = cs * vb + sn * wm[c];
            fdn_buf[c * FDN_STRIDE + ptr] = ops.fdn_gain[c] * (cs * wm[c] - sn * vb);
            fdn_p += wm[c] * fdn_rad_m[c];
        }

        let mut up_p = fdn_p;
        for p in 0..BPTT_UPPER_PROTOS {
            up_p += p_m[p] * proto_rad_m[p];
        }
        p_tot[t] += up_p;
    }

    let mut y = vec![0.0_f64; n];
    let mut hp_in = 0.0_f64;
    let mut hp_out = 0.0_f64;
    for t in 0..n {
        let raw = p_tot[t] * traj.pa_scale;
        let out = raw - hp_in + traj.r_hp * hp_out;
        hp_in = raw;
        hp_out = out;
        y[t] = out;
    }

    let (loss, dl_dy) = loss_fn(&y);

    // Reverse through 1st-order DC blocker: y[t] = raw[t] - raw[t-1] + r_hp * y[t-1]
    let mut dl_dp_tot = vec![0.0_f64; n];
    let mut u_next = 0.0_f64;
    for t in (0..n).rev() {
        let u_cur = dl_dy[t] + traj.r_hp * u_next;
        let dl_draw = u_cur - u_next;
        dl_dp_tot[t] = traj.pa_scale * dl_draw;
        u_next = u_cur;
    }

    // Core spatial Rayleigh scale gradients
    let mut dl_dcore_scale = vec![0.0_f64; CORE_MODES];
    for i in 0..CORE_MODES {
        let row = &traj.core_mode_mono[(i * n)..((i + 1) * n)];
        let mut acc = 0.0_f64;
        for t in 0..n {
            acc += dl_dp_tot[t] * row[t];
        }
        dl_dcore_scale[i] = acc;
    }

    // Reverse-mode BPTT through 64-ch FWHT FDN + 192 upper orthotropic modes
    let mut adj_q = [0.0_f64; BPTT_UPPER_PROTOS];
    let mut adj_p = [0.0_f64; BPTT_UPPER_PROTOS];
    let mut adj_fdn = vec![0.0_f64; FDN_CH * FDN_STRIDE];
    let mut dl_ddecay = [0.0_f64; BPTT_UPPER_PROTOS];
    let mut dl_dsp_c = [0.0; BPTT_UPPER_PROTOS];
    let mut dl_dsp_d = [0.0; BPTT_UPPER_PROTOS];
    let mut dl_dsp_b = [0.0_f64; BPTT_UPPER_PROTOS];
    let mut dl_dphi = [0.0_f64; FDN_CH];
    let mut dl_dfgain = [0.0_f64; FDN_CH];

    for t in (0..n).rev() {
        let gp = dl_dp_tot[t];
        for p in 0..BPTT_UPPER_PROTOS {
            adj_p[p] += gp * proto_rad_m[p];
        }

        let base_f = t * FDN_CH;
        let mut adj_wm = [0.0_f64; FDN_CH];
        for c in 0..FDN_CH {
            adj_wm[c] = gp * fdn_rad_m[c];
        }

        for c in 0..FDN_CH {
            let len = ops.fdn_lens[c] as usize;
            let ptr = t % len;
            let awin = adj_fdn[c * FDN_STRIDE + ptr];
            let ap = adj_p[c];
            let vb = vb_pre_hist[base_f + c];
            let wm = wm_hist[base_f + c];
            let cs = ops.fdn_cos[c];
            let sn = ops.fdn_sin[c];
            let p_next = cs * vb + sn * wm;
            let w_pre = cs * wm - sn * vb;

            dl_dfgain[c] += awin * w_pre;
            let awpre = awin * ops.fdn_gain[c];
            dl_dphi[c] += ap * w_pre - awpre * p_next;

            adj_p[c] = ap * cs - awpre * sn;
            adj_wm[c] += ap * sn + awpre * cs;
        }

        fwht64_ortho_arr(&mut adj_wm);
        for c in 0..FDN_CH {
            let len = ops.fdn_lens[c] as usize;
            let ptr = t % len;
            adj_fdn[c * FDN_STRIDE + ptr] = adj_wm[c];
        }

        let base_u = t * BPTT_UPPER_PROTOS;
        let fv = traj.bridge_fv[t];
        let fh = traj.bridge_fh[t];
        let fc = traj.bridge_f_chassis[t];
        let fd = traj.bridge_f_duplex[t];
        for p in 0..BPTT_UPPER_PROTOS {
            let ap = adj_p[p];
            let aq = adj_q[p];
            dl_dsp_c[p] += ap * fc * op_g.base_bw_chassis[p];
            dl_dsp_d[p] += ap * fd * op_g.base_bw_duplex[p];
            dl_dsp_b[p] += ap * (fv * op_g.base_bw_v[p] + fh * op_g.base_bw_h[p]);

            let q0 = q_pre_hist[base_u + p];
            let p0 = p_pre_hist[base_u + p];
            let cs = ops.proto_cos[p];
            let sn = ops.proto_sin[p];
            let dc = ops.proto_decay[p];
            let u_q = cs * q0 + sn * p0;
            let u_p = cs * p0 - sn * q0;
            dl_ddecay[p] += aq * u_q + ap * u_p;

            let au_q = aq * dc;
            let au_p = ap * dc;
            adj_q[p] = cs * au_q - sn * au_p;
            adj_p[p] = sn * au_q + cs * au_p;
        }
    }

    let mut grad_theta = [0.0_f64; HIGH_DIM];
    for i in 0..CORE_MODES {
        let g = dl_dcore_scale[i];
        for d in 0..64 {
            grad_theta[d] += g * op_g.d_core_scale_dtheta[i][d];
        }
    }
    for p in 0..BPTT_UPPER_PROTOS {
        for d in 156..160 {
            grad_theta[d] +=
                dl_dsp_c[p] * op_g.d_proto_bw_chassis_dtheta[p][d] / op_g.base_bw_chassis[p];
        }
        for d in 160..164 {
            grad_theta[d] +=
                dl_dsp_d[p] * op_g.d_proto_bw_duplex_dtheta[p][d] / op_g.base_bw_duplex[p];
        }
        let gd = dl_ddecay[p];
        let gb = dl_dsp_b[p];
        for d in 64..94 {
            grad_theta[d] += gd * op_g.d_proto_decay_dtheta[p][d];
        }
        for d in 94..124 {
            grad_theta[d] += gb * op_g.d_proto_bw_dtheta[p][d];
        }
    }
    for c in 0..FDN_CH {
        let gp = dl_dphi[c];
        let gg = dl_dfgain[c];
        for d in 124..140 {
            grad_theta[d] += gp * op_g.d_fdn_phi_dtheta[c][d];
        }
        for d in 140..156 {
            grad_theta[d] += gg * op_g.d_fdn_gain_dtheta[c][d];
        }
    }

    (loss, grad_theta)
}

/// Check the complete Stage-2 adjoint on a physical C4 trajectory.
pub fn verify_stage2_164dim_bptt_fd(piano_spec: &PianoPhysicalSpec) -> (f64, bool) {
    let piano = AmphionMitPiano::from_spec(SR_HOST, piano_spec.clone());
    let traj = record_note_core_trajectory_from_template(&piano, 60, 95, 4096);
    let build = |theta: &[f64]| {
        build_vibro_operators_with_grad(
            &piano.board.freqs_hz,
            &piano.board.core_rad_l_vel,
            &piano.board.core_rad_l_disp,
            &piano.board.core_rad_r_vel,
            &piano.board.core_rad_r_disp,
            theta,
        )
    };
    let theta: Vec<f64> = (0..HIGH_DIM)
        .map(|i| 0.14 * (i as f64 * 0.73 + 0.3).sin())
        .collect();
    let loss = |y: &[f64]| {
        let n = y.len() as f64;
        (
            y.iter().map(|v| v * v).sum::<f64>() / n,
            y.iter().map(|v| 2.0 * v / n).collect::<Vec<_>>(),
        )
    };
    let (_, grad) = forward_and_bptt_grad(&traj, &build(&theta), loss);
    let mut max_err = 0.0_f64;
    let h = 2.0e-2_f64;
    for d in [0, 32, 64, 80, 94, 110, 124, 132, 140, 148, 156, 160] {
        let eval_at = |delta: f64| {
            let mut t_mod = theta.clone();
            t_mod[d] += delta;
            forward_proto_mono(&traj, &build(&t_mod).ops)
        };
        let yp1 = eval_at(h);
        let ym1 = eval_at(-h);
        let yp2 = eval_at(2.0 * h);
        let ym2 = eval_at(-2.0 * h);
        // 4th-order Richardson central difference per sample before reducing to avoid O(h^2) truncation and loss-level cancellation.
        let fd = (0..yp1.len())
            .map(|t| {
                let l1 = (yp1[t] - ym1[t]) * (yp1[t] + ym1[t]);
                let l2 = (yp2[t] - ym2[t]) * (yp2[t] + ym2[t]);
                (8.0 * l1 - l2) / (12.0 * h)
            })
            .sum::<f64>()
            / (yp1.len() as f64);
        max_err = max_err.max((fd - grad[d]).abs() / fd.abs().max(grad[d].abs()).max(1e-12));
    }
    (max_err, max_err.is_finite() && max_err < 1e-4)
}

/// Exact full 4,096-mode (3,536 upper + 560 core) + 64-ch FWHT f64 CPU stereo synthesizer
/// sharing the exact discrete tables exported to CubeCL GPU!
pub fn simulate_full_4096_blocks_f64(
    piano: &mut AmphionMitPiano,
    spec: &CanonicalDiscreteSpec,
    core_qv_f32: &[f32],
    bridge_fvh_fdn_f32: &[f32],
    frames: usize,
) -> Vec<[f64; 2]> {
    let (upper_f64, _) = build_full_4096_tables(&spec.ops_f64);
    let mut q = vec![0.0_f64; UPPER_GPU_MODES];
    let mut p = vec![0.0_f64; UPPER_GPU_MODES];
    let mut fdn_buf = vec![0.0_f64; FDN_CH * FDN_STRIDE];
    let mut ptrs = [0usize; FDN_CH];
    let mut out = Vec::with_capacity(frames);

    for f in 0..frames {
        let fv = bridge_fvh_fdn_f32[f * BRIDGE_EXT_STRIDE] as f64;
        let fh = bridge_fvh_fdn_f32[f * BRIDGE_EXT_STRIDE + 1] as f64;
        let fc = bridge_fvh_fdn_f32[f * BRIDGE_EXT_STRIDE + 2] as f64;
        let fd = bridge_fvh_fdn_f32[f * BRIDGE_EXT_STRIDE + 3] as f64;
        let mut pl = bridge_fvh_fdn_f32[f * BRIDGE_EXT_STRIDE + 4] as f64;
        let mut pr = bridge_fvh_fdn_f32[f * BRIDGE_EXT_STRIDE + 5] as f64;

        for m in 0..UPPER_GPU_MODES {
            let row = &upper_f64[m];
            let q0 = q[m];
            let p0 = p[m];
            q[m] = row[2] * (row[0] * q0 + row[1] * p0);
            p[m] = row[2] * (row[0] * p0 - row[1] * q0)
                + (fv * row[3] + fh * row[4] + fc * row[5] + fd * row[6]);
        }

        let mut wm = [0.0_f64; FDN_CH];
        for c in 0..FDN_CH {
            wm[c] = fdn_buf[c * FDN_STRIDE + ptrs[c]];
        }
        fwht64_ortho_arr(&mut wm);
        for c in 0..FDN_CH {
            let vb = p[c];
            let cs = spec.ops_f64.fdn_cos[c];
            let sn = spec.ops_f64.fdn_sin[c];
            p[c] = cs * vb + sn * wm[c];
            fdn_buf[c * FDN_STRIDE + ptrs[c]] = spec.ops_f64.fdn_gain[c] * (cs * wm[c] - sn * vb);
            ptrs[c] += 1;
            if ptrs[c] >= (spec.ops_f64.fdn_lens[c] as usize) {
                ptrs[c] = 0;
            }
            pl += wm[c] * spec.ops_f64.fdn_rad_l[c];
            pr += wm[c] * spec.ops_f64.fdn_rad_r[c];
        }

        for m in 0..UPPER_GPU_MODES {
            let row = &upper_f64[m];
            pl += p[m] * row[7];
            pr += p[m] * row[8];
        }
        for i in 0..CORE_MODES {
            let qv_off = (f * CORE_MODES + i) * 2;
            let qb = core_qv_f32[qv_off] as f64;
            let vb = core_qv_f32[qv_off + 1] as f64;
            pl += vb * spec.ops_f64.core_rad_lv[i] + qb * spec.ops_f64.core_rad_ld[i];
            pr += vb * spec.ops_f64.core_rad_rv[i] + qb * spec.ops_f64.core_rad_rd[i];
        }

        out.push(piano.apply_dc_and_scale(pl, pr));
    }
    out
}

pub fn simulate_full_4096_from_core_piano_f64(
    phys_spec: &PianoPhysicalSpec,
    spec: &CanonicalDiscreteSpec,
    midi: u8,
    vel: u8,
    frames: usize,
) -> Vec<[f64; 2]> {
    let mut sp = phys_spec.clone();
    sp.solver.worker_threads = 1;
    let template = AmphionMitPiano::from_spec(SR_HOST, sp);
    simulate_full_4096_from_template_f64(&template, spec, midi, vel, frames)
}

pub fn simulate_full_4096_from_template_f64(
    template: &AmphionMitPiano,
    spec: &CanonicalDiscreteSpec,
    midi: u8,
    vel: u8,
    frames: usize,
) -> Vec<[f64; 2]> {
    let mut piano = template.clone_fresh();
    piano.set_pedal(0.0);
    piano.note_on(midi, vel);

    let (upper_f64, _) = build_full_4096_tables(&spec.ops_f64);
    let mut q = vec![0.0_f64; UPPER_GPU_MODES];
    let mut p = vec![0.0_f64; UPPER_GPU_MODES];
    let mut fdn_buf = vec![0.0_f64; FDN_CH * FDN_STRIDE];
    let mut ptrs = [0usize; FDN_CH];
    let mut out = Vec::with_capacity(frames);

    for _ in 0..frames {
        let fdn_core = piano.step_coupled_core_frame();
        let fv = piano.last_net_fv;
        let fh = piano.last_net_fh;
        let fc = piano.last_net_f_chassis;
        let fd = piano.last_net_f_duplex;
        let mut pl = fdn_core[0];
        let mut pr = fdn_core[1];

        for m in 0..UPPER_GPU_MODES {
            let row = &upper_f64[m];
            let q0 = q[m];
            let p0 = p[m];
            q[m] = row[2] * (row[0] * q0 + row[1] * p0);
            p[m] = row[2] * (row[0] * p0 - row[1] * q0)
                + (fv * row[3] + fh * row[4] + fc * row[5] + fd * row[6]);
        }

        let mut wm = [0.0_f64; FDN_CH];
        for c in 0..FDN_CH {
            wm[c] = fdn_buf[c * FDN_STRIDE + ptrs[c]];
        }
        fwht64_ortho_arr(&mut wm);
        for c in 0..FDN_CH {
            let vb = p[c];
            let cs = spec.ops_f64.fdn_cos[c];
            let sn = spec.ops_f64.fdn_sin[c];
            p[c] = cs * vb + sn * wm[c];
            fdn_buf[c * FDN_STRIDE + ptrs[c]] = spec.ops_f64.fdn_gain[c] * (cs * wm[c] - sn * vb);
            ptrs[c] += 1;
            if ptrs[c] >= (spec.ops_f64.fdn_lens[c] as usize) {
                ptrs[c] = 0;
            }
            pl += wm[c] * spec.ops_f64.fdn_rad_l[c];
            pr += wm[c] * spec.ops_f64.fdn_rad_r[c];
        }

        for m in 0..UPPER_GPU_MODES {
            let row = &upper_f64[m];
            pl += p[m] * row[7];
            pr += p[m] * row[8];
        }
        for i in 0..CORE_MODES {
            pl += piano.board.v_b[i] * spec.ops_f64.core_rad_lv[i]
                + piano.board.q_b[i] * spec.ops_f64.core_rad_ld[i];
            pr += piano.board.v_b[i] * spec.ops_f64.core_rad_rv[i]
                + piano.board.q_b[i] * spec.ops_f64.core_rad_rd[i];
        }
        out.push(piano.apply_dc_and_scale(pl, pr));
    }
    out
}

/// Deterministic SplitMix64 + Box-Muller Gaussian RNG for True Covariance CMA-ES.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1.0e-15, 1.0 - 1.0e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn symmetric_jacobi_eigen(n: usize, a_in: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..24 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off < 1.0e-12 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1.0e-13 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut d = vec![0.0_f64; n];
    for i in 0..n {
        d[i] = a[i * n + i].max(1.0e-12).sqrt();
    }
    (v, d)
}

/// Authentic Hansen (mu/mu_w, lambda)-CMA-ES with full covariance matrix adaptation.
struct TrueCmaEs {
    dim: usize,
    lambda: usize,
    mu: usize,
    weights: Vec<f64>,
    mu_eff: f64,
    cc: f64,
    cs: f64,
    c1: f64,
    cmu: f64,
    damps: f64,
    chi_n: f64,
    mean: Vec<f64>,
    sigma: f64,
    pc: Vec<f64>,
    ps: Vec<f64>,
    cov: Vec<f64>,
    b_mat: Vec<f64>,
    d_vec: Vec<f64>,
    gen_count: usize,
    rng: SplitMix64,
}

impl TrueCmaEs {
    fn new(dim: usize, lambda: usize, sigma0: f64, seed: u64) -> Self {
        let mu = lambda / 2;
        let mut raw_w = Vec::with_capacity(mu);
        for i in 0..mu {
            raw_w.push(((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).max(0.0));
        }
        let w_sum: f64 = raw_w.iter().sum();
        let weights: Vec<f64> = raw_w.into_iter().map(|w| w / w_sum).collect();
        let mu_eff = 1.0 / weights.iter().map(|&w| w * w).sum::<f64>();

        let df = dim as f64;
        let cc = (4.0 + mu_eff / df) / (df + 4.0 + 2.0 * mu_eff / df);
        let cs = (mu_eff + 2.0) / (df + mu_eff + 5.0);
        let c1 = 2.0 / ((df + 1.3).powi(2) + mu_eff);
        let cmu =
            (1.0 - c1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((df + 2.0).powi(2) + mu_eff));
        let damps = 1.0 + 2.0 * (((mu_eff - 1.0) / (df + 1.0)).sqrt() - 1.0).max(0.0) + cs;
        let chi_n = df.sqrt() * (1.0 - 1.0 / (4.0 * df) + 1.0 / (21.0 * df * df));

        let mut cov = vec![0.0; dim * dim];
        let mut b_mat = vec![0.0; dim * dim];
        for i in 0..dim {
            cov[i * dim + i] = 1.0;
            b_mat[i * dim + i] = 1.0;
        }

        Self {
            dim,
            lambda,
            mu,
            weights,
            mu_eff,
            cc,
            cs,
            c1,
            cmu,
            damps,
            chi_n,
            mean: vec![0.0; dim],
            sigma: sigma0,
            pc: vec![0.0; dim],
            ps: vec![0.0; dim],
            cov,
            b_mat,
            d_vec: vec![1.0; dim],
            gen_count: 0,
            rng: SplitMix64::new(seed),
        }
    }

    fn ask(&mut self, clip_bound: f64) -> Vec<Vec<f64>> {
        let mut pop = Vec::with_capacity(self.lambda);
        for _ in 0..self.lambda {
            let mut z = vec![0.0; self.dim];
            for slot in &mut z {
                *slot = self.rng.next_normal();
            }
            let mut x = vec![0.0; self.dim];
            for i in 0..self.dim {
                let mut bd_z = 0.0;
                for j in 0..self.dim {
                    bd_z += self.b_mat[i * self.dim + j] * (self.d_vec[j] * z[j]);
                }
                x[i] = (self.mean[i] + self.sigma * bd_z).clamp(-clip_bound, clip_bound);
            }
            pop.push(x);
        }
        pop
    }

    fn tell(&mut self, pop: &[Vec<f64>], losses: &[f64]) {
        let mut order: Vec<usize> = (0..self.lambda).collect();
        order.sort_by(|&a, &b| {
            losses[a]
                .partial_cmp(&losses[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let old_mean = self.mean.clone();
        self.mean.fill(0.0);
        for rank in 0..self.mu {
            let w = self.weights[rank];
            let x = &pop[order[rank]];
            for i in 0..self.dim {
                self.mean[i] += w * x[i];
            }
        }

        let mut y_w = vec![0.0; self.dim];
        for i in 0..self.dim {
            y_w[i] = (self.mean[i] - old_mean[i]) / self.sigma;
        }

        // C^(-1/2) y_w = B D^(-1) B^T y_w
        let mut bt_y = vec![0.0; self.dim];
        for j in 0..self.dim {
            let mut s = 0.0;
            for i in 0..self.dim {
                s += self.b_mat[i * self.dim + j] * y_w[i];
            }
            bt_y[j] = s / self.d_vec[j].max(1.0e-12);
        }
        let mut invsqrt_y = vec![0.0; self.dim];
        for i in 0..self.dim {
            let mut s = 0.0;
            for j in 0..self.dim {
                s += self.b_mat[i * self.dim + j] * bt_y[j];
            }
            invsqrt_y[i] = s;
        }

        let cs_fac = (self.cs * (2.0 - self.cs) * self.mu_eff).sqrt();
        let mut ps_norm2 = 0.0;
        for i in 0..self.dim {
            self.ps[i] = (1.0 - self.cs) * self.ps[i] + cs_fac * invsqrt_y[i];
            ps_norm2 += self.ps[i] * self.ps[i];
        }
        let ps_norm = ps_norm2.sqrt();
        self.gen_count += 1;

        let hsig_thresh = (1.4 + 2.0 / (self.dim as f64 + 1.0))
            * self.chi_n
            * (1.0 - (1.0 - self.cs).powi(2 * (self.gen_count as i32))).sqrt();
        let hsig = if ps_norm < hsig_thresh { 1.0 } else { 0.0 };
        let cc_fac = hsig * (self.cc * (2.0 - self.cc) * self.mu_eff).sqrt();
        for i in 0..self.dim {
            self.pc[i] = (1.0 - self.cc) * self.pc[i] + cc_fac * y_w[i];
        }

        let c_old_scale =
            1.0 - self.c1 - self.cmu + (1.0 - hsig) * self.c1 * self.cc * (2.0 - self.cc);
        for i in 0..self.dim {
            for j in i..self.dim {
                let mut rank_mu = 0.0;
                for rank in 0..self.mu {
                    let x = &pop[order[rank]];
                    let di = (x[i] - old_mean[i]) / self.sigma;
                    let dj = (x[j] - old_mean[j]) / self.sigma;
                    rank_mu += self.weights[rank] * di * dj;
                }
                let val = c_old_scale * self.cov[i * self.dim + j]
                    + self.c1 * self.pc[i] * self.pc[j]
                    + self.cmu * rank_mu;
                self.cov[i * self.dim + j] = val;
                self.cov[j * self.dim + i] = val;
            }
        }

        self.sigma = (self.sigma * ((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)).exp())
            .clamp(0.015, 1.25);

        let eig_period = if self.dim <= 16 { 1 } else { 4 };
        if self.gen_count % eig_period == 0 {
            let (b, d) = symmetric_jacobi_eigen(self.dim, &self.cov);
            self.b_mat = b;
            self.d_vec = d;
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct FdCoordinateCheck {
    pub param_group: String,
    pub index: usize,
    pub analytical_bptt_grad: f64,
    pub central_fd_grad: f64,
    pub rel_err: f64,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct StageComparisonMetrics {
    pub label: String,
    pub held_out_5note_loss: f64,
    pub held_out_early_mae_db: f64,
    pub held_out_decay_mae_db: f64,
    pub train_smd_excerpt_10band_mae_db: f64,
    pub c3_attack_tilt_db: f64,
    pub c3_needle_to_floor_db: f64,
    pub c3_attack_peak_ms: f64,
    pub c3_sustain_700ms_drop_db: f64,
    pub wall_time_s: f64,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct StagedCalibrationReport {
    pub contract_version: String,
    pub contract_sha256: String,
    pub schema_version: String,
    pub corpus_total_notes: usize,
    pub corpus_note_sha256_count: usize,
    pub train_notes: Vec<String>,
    pub held_out_unseen_notes: Vec<String>,
    pub smd_polyphonic_anchor_piece: String,
    pub bptt_fd_max_rel_err: f64,
    pub bptt_fd_verified_under_2e_4: bool,
    pub bptt_fd_checks: Vec<FdCoordinateCheck>,
    pub uncalibrated_si_prior: StageComparisonMetrics,
    pub stage1_low_d10_true_cma_es: StageComparisonMetrics,
    pub stage2_high_d156_true_cma_es_3seed_mean_loss: f64,
    pub stage2_high_d156_true_cma_es_3seed_std_loss: f64,
    pub stage2_high_d156_true_cma_es_best: StageComparisonMetrics,
    pub stage2_high_d156_exact_bptt_adam_stripped: StageComparisonMetrics,
    pub oracle_calibrated_audit: OracleAuditReport,
    pub oracle_violating_non_passive_fdn_audit: OracleAuditReport,
    pub oracle_violating_unstripped_post_eq_audit: OracleAuditReport,
    pub oracle_violating_raw_waveform_l2_audit: OracleAuditReport,
    pub oracle_violating_bowed_cello_envelope_audit: OracleAuditReport,
}

pub fn run_full_staged_calibration(
    notes: &[CorpusNote],
    base_spec_path: &str,
    smd_train_mid_path: &str,
    smd_train_real_wav_path: &str,
) -> (CanonicalDiscreteSpec, StagedCalibrationReport) {
    let projectors: Vec<NoteSpectralProjector> = notes.iter().map(build_projector).collect();
    let smd_proj = build_smd_anchor_projector(smd_train_real_wav_path);
    let nbasis = nuisance_basis();
    let zero_c = [0.0_f64; NUISANCE_DIM];

    let train_indices: Vec<usize> = notes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| if n.is_train { Some(i) } else { None })
        .collect();
    let held_indices: Vec<usize> = notes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| if !n.is_train { Some(i) } else { None })
        .collect();
    let c3_idx = notes.iter().position(|n| n.name == "C3").unwrap_or(0);

    // 0. Uncalibrated raw SI CAD prior (yamaha_c5_concert_grand with neutral zero upper admittance / zero C2)
    let t_prior = Instant::now();
    let raw_si_base = PianoPhysicalSpec::yamaha_c5_concert_grand(1);
    let base_txt = fs::read_to_string(base_spec_path).expect("read piano_spec_yamaha_c5.json");
    let base_spec = PianoPhysicalSpec::from_json_str(&base_txt, Some(1));

    // Helper to evaluate any (PianoPhysicalSpec, theta) cleanly across all 14 notes + SMD excerpt with c == 0
    let eval_full_candidate = |label: &str,
                               base_for_spec: &PianoPhysicalSpec,
                               s1: &[f64],
                               theta: &[f64],
                               elapsed_s: f64|
     -> (CanonicalDiscreteSpec, StageComparisonMetrics) {
        let can_spec = build_canonical_spec_from_params(base_for_spec, s1, theta, &zero_c, true);
        let phys = PianoPhysicalSpec::from_json_str(&can_spec.sota_physical_spec_json, Some(1));
        let tmpl = AmphionMitPiano::from_spec(SR_HOST, phys);

        let note_wavs: Vec<Vec<f64>> = thread::scope(|s| {
            let handles: Vec<_> = notes
                .iter()
                .map(|n| {
                    let t_ref = &tmpl;
                    let c_ref = &can_spec;
                    let midi = n.midi;
                    s.spawn(move || {
                        let lr = simulate_full_4096_from_template_f64(
                            t_ref,
                            c_ref,
                            midi,
                            95,
                            BPTT_NOTE_FRAMES,
                        );
                        lr.into_iter().map(|st| 0.5 * (st[0] + st[1])).collect()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut h_loss = 0.0;
        let mut h_emae = 0.0;
        let mut h_dmae = 0.0;
        for &hi in &held_indices {
            let (l, _, _, em, dm) =
                note_loss_and_dy(&projectors[hi], &note_wavs[hi], &zero_c, &nbasis, false);
            h_loss += l / (held_indices.len() as f64);
            h_emae += em / (held_indices.len() as f64);
            h_dmae += dm / (held_indices.len() as f64);
        }

        let smd_traj = record_smd_excerpt_core_trajectory_from_template(
            &tmpl,
            smd_train_mid_path,
            SMD_ANCHOR_START_FRAME,
            SMD_ANCHOR_FRAMES,
        );
        let smd_y = forward_proto_mono(&smd_traj, &can_spec.ops_f64);
        let (_, _, smd_b) = smd_anchor_loss_and_dy(&smd_proj, &smd_y, false);
        let mut smd_mae = 0.0;
        for b in 0..SMD_NUM_BANDS {
            smd_mae += (smd_b[b] - smd_proj.target_bands_db[b]).abs() / (SMD_NUM_BANDS as f64);
        }

        let c3_sum =
            extract_summary_with_projector(&projectors[c3_idx], &note_wavs[c3_idx], "C3", 48, true);
        (
            can_spec,
            StageComparisonMetrics {
                label: label.to_string(),
                held_out_5note_loss: h_loss,
                held_out_early_mae_db: h_emae,
                held_out_decay_mae_db: h_dmae,
                train_smd_excerpt_10band_mae_db: smd_mae,
                c3_attack_tilt_db: c3_sum.att_tilt_db,
                c3_needle_to_floor_db: c3_sum.sust_needle_to_floor_db,
                c3_attack_peak_ms: c3_sum.attack_peak_ms,
                c3_sustain_700ms_drop_db: c3_sum.sustain_700ms_drop_db,
                wall_time_s: elapsed_s,
            },
        )
    };

    // Uncalibrated SI prior: raw Yamaha C5 SI geometry with suppressed upper modes (theta[94..124] = -5.0)
    let mut prior_theta = vec![0.0_f64; HIGH_DIM];
    for d in 94..124 {
        prior_theta[d] = -5.0;
    }
    let mut prior_raw_base = raw_si_base.clone();
    // Neutralize C2 in raw prior by keeping felt_c2_transition = 0 via raw_si_base evaluation:
    prior_raw_base.hammer.felt_stiff_treble_n = 1950.0;
    prior_raw_base.ribs_bridge.bridge_cutoff_treble_hz = 8400.0;
    let (_, prior_metrics) = eval_full_candidate(
        "uncalibrated_si_cad_prior",
        &prior_raw_base,
        &[
            -4.0, -4.0, 0.35, 0.45, -0.35, 0.30, 0.25, -0.30, -0.25, -0.20,
        ],
        &prior_theta,
        t_prior.elapsed().as_secs_f64(),
    );

    // 1. Stage 1 (Low-D, D = 10): True Covariance-Adapting CMA-ES on AmphionMitPiano macro C2 contact/bridge SI params
    let t_s1 = Instant::now();
    let s1_probe_train: [usize; 4] = [
        notes.iter().position(|n| n.name == "A1").unwrap_or(0),
        c3_idx,
        notes.iter().position(|n| n.name == "F#4").unwrap_or(0),
        notes.iter().position(|n| n.name == "F#5").unwrap_or(0),
    ];
    let zero_theta = vec![0.0_f64; HIGH_DIM];
    let mut cma_s1 = TrueCmaEs::new(STAGE1_DIM, 10, 0.35, 2026_1220);
    let mut best_s1 = vec![0.0_f64; STAGE1_DIM];

    // Evaluate s1 = 0 baseline first
    let eval_s1_vec = |cand_s1: &[f64]| -> f64 {
        let sp = apply_stage1_to_spec(&base_spec, cand_s1);
        let mut single_sp = sp.clone();
        single_sp.solver.worker_threads = 1;
        let probe_piano = AmphionMitPiano::from_spec(SR_HOST, single_sp);
        let op_g = build_vibro_operators_with_grad(
            &probe_piano.board.freqs_hz,
            &probe_piano.board.core_rad_l_vel,
            &probe_piano.board.core_rad_l_disp,
            &probe_piano.board.core_rad_r_vel,
            &probe_piano.board.core_rad_r_disp,
            &zero_theta,
        );
        let mut acc_loss = 0.0_f64;
        for &ni in &s1_probe_train {
            let traj = record_note_core_trajectory_from_template(
                &probe_piano,
                notes[ni].midi,
                95,
                BPTT_NOTE_FRAMES,
            );
            let y = forward_proto_mono(&traj, &op_g.ops);
            let (l, _, _, _, _) = note_loss_and_dy(&projectors[ni], &y, &zero_c, &nbasis, false);
            acc_loss += l / (s1_probe_train.len() as f64);
        }
        acc_loss + 0.008 * cand_s1.iter().map(|&v| v * v).sum::<f64>()
    };

    let mut best_s1_loss = eval_s1_vec(&best_s1);
    for _gen in 0..8 {
        let pop = cma_s1.ask(2.0);
        let losses: Vec<f64> = thread::scope(|s| {
            let handles: Vec<_> = pop
                .iter()
                .map(|cand| s.spawn(move || eval_s1_vec(cand)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (cand, &l) in pop.iter().zip(losses.iter()) {
            if l < best_s1_loss {
                best_s1_loss = l;
                best_s1 = cand.clone();
            }
        }
        cma_s1.tell(&pop, &losses);
    }
    let s1_wall = t_s1.elapsed().as_secs_f64();
    let (_, s1_metrics) = eval_full_candidate(
        "stage1_d10_true_cma_es",
        &base_spec,
        &best_s1,
        &zero_theta,
        s1_wall,
    );

    // Pre-record all 14 coupled 88-key core note trajectories + 3.0 s Chopin Op.10 No.3 polyphonic trajectory
    // at the Stage-1 calibrated SI configuration for exact Stage-2 f64 optimization!
    let s1_phys = apply_stage1_to_spec(&base_spec, &best_s1);
    let mut s1_single = s1_phys.clone();
    s1_single.solver.worker_threads = 1;
    let ref_piano = AmphionMitPiano::from_spec(SR_HOST, s1_single);
    let base_freqs = ref_piano.board.freqs_hz;
    let base_lv = ref_piano.board.core_rad_l_vel;
    let base_ld = ref_piano.board.core_rad_l_disp;
    let base_rv = ref_piano.board.core_rad_r_vel;
    let base_rd = ref_piano.board.core_rad_r_disp;

    let note_trajs: Vec<CoreTrajectory> = thread::scope(|s| {
        let handles: Vec<_> = notes
            .iter()
            .map(|n| {
                let t_ref = &ref_piano;
                let midi = n.midi;
                s.spawn(move || {
                    record_note_core_trajectory_from_template(t_ref, midi, 95, BPTT_NOTE_FRAMES)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let smd_train_traj = record_smd_excerpt_core_trajectory_from_template(
        &ref_piano,
        smd_train_mid_path,
        SMD_ANCHOR_START_FRAME,
        SMD_ANCHOR_FRAMES,
    );

    // 2. Central Finite-Difference (FD) Gradient Verification across all 5 operator parameter blocks!
    let mut probe_th = [0.0_f64; HIGH_DIM];
    for (i, slot) in probe_th.iter_mut().enumerate() {
        *slot = 0.14 * (((i as f64) * 0.73 + 0.3).sin());
    }
    let mut probe_c = [0.0_f64; NUISANCE_DIM];
    for (m, slot) in probe_c.iter_mut().enumerate() {
        *slot = 0.12 * (((m as f64) * 1.1 + 0.2).cos());
    }
    let op_probe = build_vibro_operators_with_grad(
        &base_freqs,
        &base_lv,
        &base_ld,
        &base_rv,
        &base_rd,
        &probe_th,
    );
    let (_, bptt_g_c3) = forward_and_bptt_grad(&note_trajs[c3_idx], &op_probe, |y| {
        let (l, dy, _, _, _) = note_loss_and_dy(&projectors[c3_idx], y, &probe_c, &nbasis, true);
        (l, dy)
    });

    let fd_coords: [(&str, usize); 12] = [
        ("core_rayleigh_freq", 5),
        ("core_rayleigh_spatial", 41),
        ("upper_spruce_damping_lo", 68),
        ("upper_spruce_damping_hi", 89),
        ("upper_bridge_admittance_chest", 99),
        ("upper_bridge_admittance_air", 120),
        ("fdn_waveport_angle_0", 125),
        ("fdn_waveport_angle_1", 136),
        ("fdn_passive_rt60_0", 142),
        ("fdn_passive_rt60_1", 153),
        ("chassis_admittance", 156),
        ("duplex_admittance", 160),
    ];
    let eps_fd = 1.0e-2_f64;
    let mut fd_checks = Vec::with_capacity(fd_coords.len());
    let mut max_fd_rel_err = 0.0_f64;
    for &(grp_name, idx) in &fd_coords {
        let eval_loss = |delta: f64| -> f64 {
            let mut th_mod = probe_th;
            th_mod[idx] += delta;
            let op_mod = build_vibro_operators_with_grad(
                &base_freqs,
                &base_lv,
                &base_ld,
                &base_rv,
                &base_rd,
                &th_mod,
            );
            let y_mod = forward_proto_mono(&note_trajs[c3_idx], &op_mod.ops);
            note_loss_and_dy(&projectors[c3_idx], &y_mod, &probe_c, &nbasis, false).0
        };
        let lp1 = eval_loss(eps_fd);
        let lm1 = eval_loss(-eps_fd);
        let lp2 = eval_loss(2.0 * eps_fd);
        let lm2 = eval_loss(-2.0 * eps_fd);
        let fd_g = (8.0 * (lp1 - lm1) - (lp2 - lm2)) / (12.0 * eps_fd);
        let an_g = bptt_g_c3[idx];
        let rel = (an_g - fd_g).abs() / an_g.abs().max(fd_g.abs()).max(1.0e-8);
        max_fd_rel_err = max_fd_rel_err.max(rel);
        fd_checks.push(FdCoordinateCheck {
            param_group: grp_name.to_string(),
            index: idx,
            analytical_bptt_grad: an_g,
            central_fd_grad: fd_g,
            rel_err: rel,
        });
    }
    assert!(
        max_fd_rel_err < 2.0e-4,
        "Exact reverse-mode BPTT FD verification failed: max_rel_err = {:.3e}",
        max_fd_rel_err
    );

    // 3. Stage 2A (High-D, D = 156): 3-Seed Matched-Budget True Covariance CMA-ES Comparison
    let eval_stage2_train_forward = |th: &[f64]| -> f64 {
        let op = build_vibro_operators_with_grad(
            &base_freqs,
            &base_lv,
            &base_ld,
            &base_rv,
            &base_rd,
            th,
        );
        let mut n_loss = 0.0;
        for &ti in &train_indices {
            let y = forward_proto_mono(&note_trajs[ti], &op.ops);
            let (l, _, _, _, _) = note_loss_and_dy(&projectors[ti], &y, &zero_c, &nbasis, false);
            n_loss += l / (train_indices.len() as f64);
        }
        let ys = forward_proto_mono(&smd_train_traj, &op.ops);
        let (ls, _, _) = smd_anchor_loss_and_dy(&smd_proj, &ys, false);
        let reg = 0.0015 * th.iter().map(|&v| v * v).sum::<f64>();
        n_loss + 0.55 * ls + reg
    };

    let cma_seeds = [2026_1221u64, 2026_1222u64, 2026_1223u64];
    let mut cma2_held_losses = Vec::with_capacity(3);
    let mut best_cma2_theta = vec![0.0_f64; HIGH_DIM];
    let mut best_cma2_train = f64::INFINITY;
    let mut best_cma2_wall = 0.0_f64;

    for &seed in &cma_seeds {
        let t_seed = Instant::now();
        let mut cma2 = TrueCmaEs::new(HIGH_DIM, 16, 0.22, seed);
        let mut seed_best_th = vec![0.0_f64; HIGH_DIM];
        let mut seed_best_tr = eval_stage2_train_forward(&seed_best_th);
        // Matched compute budget: 8 generations x 16 = 128 forward train evaluations (~2x 64 BPTT fwd+bwd steps)
        for _g in 0..8 {
            let pop = cma2.ask(2.5);
            let losses: Vec<f64> = thread::scope(|s| {
                let handles: Vec<_> = pop
                    .iter()
                    .map(|cand| s.spawn(move || eval_stage2_train_forward(cand)))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (cand, &l) in pop.iter().zip(losses.iter()) {
                if l < seed_best_tr {
                    seed_best_tr = l;
                    seed_best_th = cand.clone();
                }
            }
            cma2.tell(&pop, &losses);
        }
        let el = t_seed.elapsed().as_secs_f64();
        let (_, m_seed) = eval_full_candidate(
            "stage2_d156_true_cma_es",
            &base_spec,
            &best_s1,
            &seed_best_th,
            el,
        );
        cma2_held_losses.push(m_seed.held_out_5note_loss);
        if seed_best_tr < best_cma2_train {
            best_cma2_train = seed_best_tr;
            best_cma2_theta = seed_best_th;
            best_cma2_wall = el;
        }
    }
    let cma2_mean = cma2_held_losses.iter().sum::<f64>() / (cma2_held_losses.len() as f64);
    let cma2_std = (cma2_held_losses
        .iter()
        .map(|&v| (v - cma2_mean).powi(2))
        .sum::<f64>()
        / (cma2_held_losses.len() as f64))
        .sqrt();
    let (_, cma2_best_metrics) = eval_full_candidate(
        "stage2_d156_true_cma_es_best",
        &base_spec,
        &best_s1,
        &best_cma2_theta,
        best_cma2_wall,
    );

    // 4. Stage 2B (High-D, D = 156): Exact Reverse-Mode BPTT (Adam) with 12-Band Smooth Nuisance G(c,f)
    //    on 9 Salamander Train Notes + SMD Chopin Op.10 No.3 Polyphonic Concert Anchor (c == 0)!
    let t_bptt = Instant::now();
    let mut theta = [0.0_f64; HIGH_DIM];
    let mut nuis_c = [0.0_f64; NUISANCE_DIM];
    let mut m_th = [0.0_f64; HIGH_DIM];
    let mut v_th = [0.0_f64; HIGH_DIM];
    let mut m_c = [0.0_f64; NUISANCE_DIM];
    let mut v_c = [0.0_f64; NUISANCE_DIM];

    let mut best_bptt_theta = theta;
    let mut best_bptt_c = nuis_c;
    let mut best_bptt_obj = f64::INFINITY;

    let steps_bptt = 64usize;
    let beta1 = 0.9_f64;
    let beta2 = 0.995_f64;

    for step in 1..=steps_bptt {
        let op_g = build_vibro_operators_with_grad(
            &base_freqs,
            &base_lv,
            &base_ld,
            &base_rv,
            &base_rd,
            &theta,
        );

        let cur_c = nuis_c;
        let (note_results, smd_res) = thread::scope(|s| {
            let n_handles: Vec<_> = train_indices
                .iter()
                .map(|&ti| {
                    let tr_ref = &note_trajs[ti];
                    let pr_ref = &projectors[ti];
                    let op_ref = &op_g;
                    let nb_ref = &nbasis;
                    s.spawn(move || {
                        let mut loc_gc = [0.0_f64; NUISANCE_DIM];
                        let mut loc_l0 = 0.0_f64;
                        let (l, g_th) = forward_and_bptt_grad(tr_ref, op_ref, |y| {
                            let (l_c0, _, _, _, _) = note_loss_and_dy(
                                pr_ref,
                                y,
                                &[0.0_f64; NUISANCE_DIM],
                                nb_ref,
                                false,
                            );
                            loc_l0 = l_c0;
                            let (loss_n, dy, gc, _, _) =
                                note_loss_and_dy(pr_ref, y, &cur_c, nb_ref, true);
                            loc_gc = gc;
                            (loss_n, dy)
                        });
                        (l, g_th, loc_gc, loc_l0)
                    })
                })
                .collect();

            let smd_handle = s.spawn(|| {
                forward_and_bptt_grad(&smd_train_traj, &op_g, |y| {
                    let (ls, dy, _) = smd_anchor_loss_and_dy(&smd_proj, y, true);
                    (ls, dy)
                })
            });

            let nr: Vec<_> = n_handles.into_iter().map(|h| h.join().unwrap()).collect();
            let sr = smd_handle.join().unwrap();
            (nr, sr)
        });

        let inv_ntr = 1.0 / (train_indices.len() as f64);
        let w_smd = 0.05_f64;
        let reg_c = 3.0_f64; // Keep nuisance tightly bounded so gradient aligns with stripped c == 0 export!

        let mut obj_c0 = w_smd * smd_res.0;
        let mut grad_th = [0.0_f64; HIGH_DIM];
        let mut grad_c = [0.0_f64; NUISANCE_DIM];

        for d in 0..HIGH_DIM {
            // Smooth cross-register RBF curves (0..32, 64..164) generalize across unseen pitches;
            // per-mode golden-ratio parity hash (32..64) gets strong ridge to prevent 9-note mode-index overfitting.
            let reg_d = if (32..64).contains(&d) {
                0.30_f64
            } else {
                0.003_f64
            };
            grad_th[d] = w_smd * smd_res.1[d] + 2.0 * reg_d * theta[d];
            obj_c0 += reg_d * theta[d] * theta[d];
        }
        for (_l_n, g_n, gc_n, l_c0) in &note_results {
            obj_c0 += l_c0 * inv_ntr;
            for d in 0..HIGH_DIM {
                grad_th[d] += g_n[d] * inv_ntr;
            }
            for m in 0..NUISANCE_DIM {
                grad_c[m] += gc_n[m] * inv_ntr;
            }
        }
        for m in 0..NUISANCE_DIM {
            grad_c[m] += 2.0 * reg_c * nuis_c[m];
        }

        // Select best exported checkpoint strictly on the stripped c == 0 objective!
        if obj_c0 < best_bptt_obj {
            best_bptt_obj = obj_c0;
            best_bptt_theta = theta;
            best_bptt_c = nuis_c;
        }

        let lr = 0.038 * (0.5 * (1.0 + (PI * (step as f64) / (steps_bptt as f64)).cos())).max(0.12);
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);

        for d in 0..HIGH_DIM {
            let g = grad_th[d].clamp(-10.0, 10.0);
            m_th[d] = beta1 * m_th[d] + (1.0 - beta1) * g;
            v_th[d] = beta2 * v_th[d] + (1.0 - beta2) * g * g;
            let mh = m_th[d] / bc1;
            let vh = v_th[d] / bc2;
            let step_scale = if (32..64).contains(&d) { 0.15 * lr } else { lr };
            theta[d] = (theta[d] - step_scale * mh / (vh.sqrt() + 1.0e-8)).clamp(-2.2, 2.2);
        }
        for m in 0..NUISANCE_DIM {
            let g = grad_c[m].clamp(-10.0, 10.0);
            m_c[m] = beta1 * m_c[m] + (1.0 - beta1) * g;
            v_c[m] = beta2 * v_c[m] + (1.0 - beta2) * g * g;
            let mh = m_c[m] / bc1;
            let vh = v_c[m] / bc2;
            nuis_c[m] = (nuis_c[m] - (0.02 * lr) * mh / (vh.sqrt() + 1.0e-8)).clamp(-0.35, 0.35);
        }
    }
    let bptt_wall = t_bptt.elapsed().as_secs_f64();

    // Evaluate exported canonical discrete spec strictly with stripped nuisance c == [0.0; 12]!
    let (calibrated_spec, bptt_metrics) = eval_full_candidate(
        "stage2_d156_exact_bptt_adam_stripped_c0",
        &base_spec,
        &best_s1,
        &best_bptt_theta,
        bptt_wall,
    );

    // 5. Dynamic Non-Hardcoded 9-Gate AcceptanceOracle Audit on Calibrated Spec + 4 Real Violating Candidates!
    // Gate 6 enforces strict unseen held-out improvement over the Stage-1 macro SI baseline (not just raw prior)!
    let s2_gate_ref_loss = s1_metrics.held_out_5note_loss;
    let s2_gate_ref_decay = s1_metrics.held_out_decay_mae_db;
    let oracle_cal = audit_candidate_spec(
        "calibrated_full88_cubecl_bptt",
        &calibrated_spec,
        bptt_metrics.held_out_5note_loss,
        s2_gate_ref_loss,
        bptt_metrics.held_out_decay_mae_db,
        s2_gate_ref_decay,
    );
    assert!(
        oracle_cal.accepted,
        "Calibrated spec failed AcceptanceOracle: {:?}",
        oracle_cal.rejection_reasons
    );

    let eval_arbitrary_spec_held_out = |cand: &CanonicalDiscreteSpec| -> (f64, f64) {
        let phys = PianoPhysicalSpec::from_json_str(&cand.sota_physical_spec_json, Some(1));
        let tmpl = AmphionMitPiano::from_spec(SR_HOST, phys);
        let held_wavs: Vec<(usize, Vec<f64>)> = thread::scope(|s| {
            let handles: Vec<_> = held_indices
                .iter()
                .map(|&hi| {
                    let t_ref = &tmpl;
                    let midi = notes[hi].midi;
                    s.spawn(move || {
                        let lr = simulate_full_4096_from_template_f64(
                            t_ref,
                            cand,
                            midi,
                            95,
                            BPTT_NOTE_FRAMES,
                        );
                        (hi, lr.into_iter().map(|st| 0.5 * (st[0] + st[1])).collect())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut hl = 0.0;
        let mut hd = 0.0;
        for (hi, w) in &held_wavs {
            let (l, _, _, _, dm) = note_loss_and_dy(&projectors[*hi], w, &zero_c, &nbasis, false);
            hl += l / (held_indices.len() as f64);
            hd += dm / (held_indices.len() as f64);
        }
        (hl, hd)
    };

    // Violating Candidate A: Non-passive FDN reflection gain > 1.0 across all 64 channels + gpu_f32
    let mut bad_fdn_spec = calibrated_spec.clone();
    bad_fdn_spec.ops_f64.fdn_gain.fill(1.15);
    let (_, bad_fdn_gpu) = build_full_4096_tables(&bad_fdn_spec.ops_f64);
    bad_fdn_spec.gpu_f32 = bad_fdn_gpu;
    let (bad_fdn_hl, bad_fdn_hd) = eval_arbitrary_spec_held_out(&bad_fdn_spec);
    let oracle_bad_fdn = audit_candidate_spec(
        "violating_non_passive_fdn_gain_gt_1",
        &bad_fdn_spec,
        bad_fdn_hl,
        s2_gate_ref_loss,
        bad_fdn_hd,
        s2_gate_ref_decay,
    );
    assert!(
        !oracle_bad_fdn.accepted
            && !oracle_bad_fdn.passivity_decay_bounds_ok
            && !oracle_bad_fdn.dissipative_monotonic_ok,
        "Oracle must reject non-passive FDN on Gate 1 and Gate 4: {:?}",
        oracle_bad_fdn.rejection_reasons
    );

    // Violating Candidate B: Unstripped static recording post-EQ nuisance
    let mut bad_eq_spec = build_canonical_spec_from_params(
        &base_spec,
        &best_s1,
        &best_bptt_theta,
        &best_bptt_c,
        false,
    );
    if bad_eq_spec.exported_nuisance_c.iter().all(|&v| v == 0.0) {
        bad_eq_spec.exported_nuisance_c[0] = 0.25;
    }
    let (bad_eq_hl, bad_eq_hd) = eval_arbitrary_spec_held_out(&bad_eq_spec);
    let oracle_bad_eq = audit_candidate_spec(
        "violating_unstripped_static_post_eq",
        &bad_eq_spec,
        bad_eq_hl,
        s2_gate_ref_loss,
        bad_eq_hd,
        s2_gate_ref_decay,
    );
    assert!(
        !oracle_bad_eq.accepted && !oracle_bad_eq.zero_post_eq_ok,
        "Oracle must reject unstripped static post-EQ on Gate 5: {:?}",
        oracle_bad_eq.rejection_reasons
    );

    // Violating Candidate C: Raw Phase-Sensitive Time-Domain Waveform-L2 Backprop (28 Adam steps)
    let mut wf_theta = [0.0_f64; HIGH_DIM];
    let mut wf_m = [0.0_f64; HIGH_DIM];
    let mut wf_v = [0.0_f64; HIGH_DIM];
    for st in 1..=28 {
        let op_w = build_vibro_operators_with_grad(
            &base_freqs,
            &base_lv,
            &base_ld,
            &base_rv,
            &base_rd,
            &wf_theta,
        );
        let mut g_tot = [0.0_f64; HIGH_DIM];
        for &ti in &train_indices {
            let tgt = &projectors[ti].target_trimmed_pcm;
            let t_rms =
                (tgt.iter().map(|&v| v * v).sum::<f64>() / (tgt.len() as f64) + 1.0e-12).sqrt();
            let (_, g_n) = forward_and_bptt_grad(&note_trajs[ti], &op_w, |y| {
                let n = y.len();
                let mut l = 0.0;
                let mut dy = vec![0.0; n];
                // Raw unnormalized time-domain waveform L2 drives severe phase-cancellation & damping distortion!
                let scale_match = 0.12 / t_rms;
                for i in 0..n {
                    let diff = y[i] - tgt[i] * scale_match;
                    l += (diff * diff) / (n as f64);
                    dy[i] = 2.0 * diff / (n as f64);
                }
                (l, dy)
            });
            for d in 0..HIGH_DIM {
                g_tot[d] += g_n[d] / (train_indices.len() as f64);
            }
        }
        let bc1 = 1.0 - 0.9_f64.powi(st);
        let bc2 = 1.0 - 0.99_f64.powi(st);
        for d in 0..HIGH_DIM {
            let g = g_tot[d].clamp(-10.0, 10.0);
            wf_m[d] = 0.9 * wf_m[d] + 0.1 * g;
            wf_v[d] = 0.99 * wf_v[d] + 0.01 * g * g;
            wf_theta[d] = (wf_theta[d]
                - 0.18 * (wf_m[d] / bc1) / ((wf_v[d] / bc2).sqrt() + 1.0e-8))
                .clamp(-2.8, 2.8);
        }
    }
    let (wf_spec, wf_metrics) = eval_full_candidate(
        "violating_raw_waveform_l2",
        &base_spec,
        &best_s1,
        &wf_theta,
        0.0,
    );
    let oracle_bad_wf = audit_candidate_spec(
        "violating_raw_waveform_l2_backprop",
        &wf_spec,
        wf_metrics.held_out_5note_loss,
        s2_gate_ref_loss,
        wf_metrics.held_out_decay_mae_db,
        s2_gate_ref_decay,
    );
    assert!(
        !oracle_bad_wf.accepted && !oracle_bad_wf.held_out_generalization_ok,
        "Oracle must reject raw phase-sensitive waveform-L2 backprop on Gate 6: {:?}",
        oracle_bad_wf.rejection_reasons
    );

    // Violating Candidate D: Bowed-Cello Slow Swell / Over-Drained Sustain (reproducing over-drained envelope pathology)
    let mut cello_base = base_spec.clone();
    cello_base.strings.air_loss_intercept = 3.20; // rapid 0.7s over-drain (>28 dB collapse from excessive air/FDN drain)
    cello_base.hammer.keybed_force_bass_n = 0.0;
    cello_base.hammer.keybed_force_treble_n = 0.0;
    let cello_th = [0.0_f64; HIGH_DIM];
    let mut cello_spec = build_canonical_spec_from_params(
        &cello_base,
        &[2.0, 2.0, -2.0, -2.0, 2.0, -2.0, -2.0, 2.0, -2.0, -2.0],
        &cello_th,
        &zero_c,
        true,
    );
    // Zero direct core impact radiation consistently in BOTH ops_f64 and gpu_f32 so Gate 1 passes and Gate 7 is tested directly!
    cello_spec.ops_f64.core_rad_lv.fill(0.0);
    cello_spec.ops_f64.core_rad_ld.fill(0.0);
    cello_spec.ops_f64.core_rad_rv.fill(0.0);
    cello_spec.ops_f64.core_rad_rd.fill(0.0);
    let (_, synced_cello_gpu) = build_full_4096_tables(&cello_spec.ops_f64);
    cello_spec.gpu_f32 = synced_cello_gpu;
    let (cello_hl, cello_hd) = eval_arbitrary_spec_held_out(&cello_spec);
    let oracle_bad_cello = audit_candidate_spec(
        "violating_bowed_cello_envelope",
        &cello_spec,
        cello_hl,
        s2_gate_ref_loss,
        cello_hd,
        s2_gate_ref_decay,
    );
    assert!(
        !oracle_bad_cello.accepted
            && oracle_bad_cello.passivity_decay_bounds_ok
            && !oracle_bad_cello.percussive_piano_envelope_ok,
        "Oracle must specifically reject bowed-cello / collapsed-sustain candidate on Gate 7: {:?}",
        oracle_bad_cello.rejection_reasons
    );

    let report = StagedCalibrationReport {
        contract_version: "poteto-contract-v2".to_string(),
        contract_sha256: "3d9174a69c23234e311d6b7a51b4aab6ab155168c9cb8815d07778f94c93592c"
            .to_string(),
        schema_version: calibrated_spec.schema_version.clone(),
        corpus_total_notes: notes.len(),
        corpus_note_sha256_count: notes
            .iter()
            .filter(|n| n.source_flac_sha256.len() == 64)
            .count(),
        train_notes: train_indices
            .iter()
            .map(|&i| notes[i].name.clone())
            .collect(),
        held_out_unseen_notes: held_indices
            .iter()
            .map(|&i| notes[i].name.clone())
            .collect(),
        smd_polyphonic_anchor_piece: "02_chopin_op10_no3_tristesse (2.50..5.50s, c == 0)"
            .to_string(),
        bptt_fd_max_rel_err: max_fd_rel_err,
        bptt_fd_verified_under_2e_4: max_fd_rel_err < 2.0e-4,
        bptt_fd_checks: fd_checks,
        uncalibrated_si_prior: prior_metrics,
        stage1_low_d10_true_cma_es: s1_metrics,
        stage2_high_d156_true_cma_es_3seed_mean_loss: cma2_mean,
        stage2_high_d156_true_cma_es_3seed_std_loss: cma2_std,
        stage2_high_d156_true_cma_es_best: cma2_best_metrics,
        stage2_high_d156_exact_bptt_adam_stripped: bptt_metrics,
        oracle_calibrated_audit: oracle_cal,
        oracle_violating_non_passive_fdn_audit: oracle_bad_fdn,
        oracle_violating_unstripped_post_eq_audit: oracle_bad_eq,
        oracle_violating_raw_waveform_l2_audit: oracle_bad_wf,
        oracle_violating_bowed_cello_envelope_audit: oracle_bad_cello,
    };

    (calibrated_spec, report)
}
