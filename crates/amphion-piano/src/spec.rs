//! Canonical Discrete Vibroacoustic Specification uniting the full 88-key
//! AmphionMitPiano (560-mode Reissner-Mindlin core + C2 wool-crown 2-DOF hammer-shank action
//! + trichord unisons + SAV nonlinear tension + longitudinal precursors + sympathetic harp)
//! with the 4,096-mode (560 core + 3,536 upper orthotropic spruce/rib) + 64-channel unitary FWHT
//! CubeCL GPU synthesis engine and staged CMA-ES -> Exact Reverse-Mode BPTT calibrator.

use crate::sota_piano::{
    AmphionMitPiano, PianoPhysicalSpec, FDN_CHANNELS, FDN_DELAY_SAMPLES, SB_MODES,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs;

pub const SR_HOST: f64 = 48_000.0;
pub const DT_HOST: f64 = 1.0 / SR_HOST;

pub const GPU_WORKGROUPS: usize = 16;
pub const WORKGROUP_UNITS: usize = 256;
pub const GPU_TOTAL_MODES: usize = GPU_WORKGROUPS * WORKGROUP_UNITS; // 4,096 modes
pub const CORE_MODES: usize = SB_MODES; // 560 M-orthonormal Reissner-Mindlin core modes
pub const UPPER_GPU_MODES: usize = GPU_TOTAL_MODES - CORE_MODES; // 3,536 persistent upper plate modes
pub const BPTT_UPPER_PROTOS: usize = 192; // 192 upper orthotropic prototypes -> expanded to 3,536 GPU modes
pub const FDN_CH: usize = FDN_CHANNELS; // 64
pub const FDN_STRIDE: usize = 4096; // >= max FDN_DELAY_SAMPLES (2,861)
pub const VST3_BLOCK_FRAMES: usize = 128; // 2.6667 ms @ 48 kHz real-time VST3 block

pub const STAGE1_DIM: usize = 10;
pub const HIGH_DIM: usize = 164;
pub const UPPER_PARAM_STRIDE: usize = 9;
pub const BRIDGE_EXT_STRIDE: usize = 6;
pub const NUISANCE_DIM: usize = 12;
pub const NUM_EVAL_BANDS: usize = 16;
pub const SMD_NUM_BANDS: usize = 10;

#[derive(Clone)]
pub struct CorpusNote {
    pub name: String,
    pub midi: u8,
    pub f0_hz: f64,
    pub is_train: bool,
    pub source_flac_sha256: String,
    pub samples_48k: Vec<f64>,
}

#[derive(Deserialize)]
struct RawCorpusJson {
    notes: Vec<RawCorpusNote>,
}

#[derive(Deserialize)]
struct RawCorpusNote {
    name: String,
    midi: u8,
    f0_hz: f64,
    split: String,
    source_flac_sha256: String,
    pcm_f32le_b64: String,
}

fn decode_base64_clean(b64: &str) -> Vec<u8> {
    let mut lut = [255u8; 256];
    for (i, &c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        .iter()
        .enumerate()
    {
        lut[c as usize] = i as u8;
    }
    let mut out = Vec::with_capacity((b64.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in b64.as_bytes() {
        let v = lut[b as usize];
        if v == 255 {
            continue;
        }
        buf = (buf << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    out
}

pub fn load_salamander_corpus(path: &str) -> Vec<CorpusNote> {
    let txt = fs::read_to_string(path).expect("read salamander corpus json");
    let parsed: RawCorpusJson = serde_json::from_str(&txt).expect("parse salamander corpus json");
    parsed
        .notes
        .into_iter()
        .map(|n| {
            let bytes = decode_base64_clean(&n.pcm_f32le_b64);
            let mut samples = Vec::with_capacity(bytes.len() / 4);
            for ch in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64;
                samples.push(v);
            }
            CorpusNote {
                name: n.name,
                midi: n.midi,
                f0_hz: n.f0_hz,
                is_train: n.split == "train",
                source_flac_sha256: n.source_flac_sha256,
                samples_48k: samples,
            }
        })
        .collect()
}

#[derive(Clone, Serialize, Deserialize)]
pub struct NoteAcousticSummary {
    pub name: String,
    pub midi: u8,
    pub split: String,
    pub early_bands_db: Vec<f64>,
    pub sust_bands_db: Vec<f64>,
    pub decay_drops_db: Vec<f64>,
    pub att_25_4k_db: f64,
    pub att_4_7k_db: f64,
    pub att_tilt_db: f64,
    pub sust_needle_to_floor_db: f64,
    pub attack_peak_ms: f64,
    pub sustain_700ms_drop_db: f64,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct VibroOperatorsF64 {
    pub core_rad_scale: Vec<f64>, // [560] passive spatial Rayleigh scale in [0.35, 2.35]
    pub core_rad_lv: Vec<f64>,    // [560]
    pub core_rad_ld: Vec<f64>,    // [560]
    pub core_rad_rv: Vec<f64>,    // [560]
    pub core_rad_rd: Vec<f64>,    // [560]
    pub proto_freqs_hz: Vec<f64>, // [192]
    pub proto_cos: Vec<f64>,      // [192]
    pub proto_sin: Vec<f64>,      // [192]
    pub proto_decay: Vec<f64>,    // [192]
    pub proto_bw_v: Vec<f64>,     // [192]
    pub proto_bw_h: Vec<f64>,     // [192]
    #[serde(default)]
    pub proto_bw_chassis: Vec<f64>,
    #[serde(default)]
    pub proto_bw_duplex: Vec<f64>,
    pub proto_rad_l: Vec<f64>, // [192]
    pub proto_rad_r: Vec<f64>, // [192]
    pub fdn_lens: Vec<u32>,    // [64]
    pub fdn_cos: Vec<f64>,     // [64]
    pub fdn_sin: Vec<f64>,     // [64]
    pub fdn_gain: Vec<f64>,    // [64]
    pub fdn_rad_l: Vec<f64>,   // [64]
    pub fdn_rad_r: Vec<f64>,   // [64]
}

#[derive(Clone, Serialize, Deserialize)]
pub struct GpuVibroTablesF32 {
    pub upper_params: Vec<f32>, // [3,536 * 7] packed [cos, sin, decay, bw_v, bw_h, rad_l, rad_r]
    pub core_rad: Vec<f32>,     // [560 * 4] packed [rad_lv, rad_ld, rad_rv, rad_rd]
    pub fdn_lens: Vec<u32>,     // [64]
    pub fdn_params: Vec<f32>,   // [64 * 5] packed [fcos, fsin, fgain, frad_l, frad_r]
}

#[derive(Clone, Serialize, Deserialize)]
pub struct CanonicalDiscreteSpec {
    pub schema_version: String,
    pub contract_version: String,
    pub contract_sha256: String,
    pub post_eq_bypass: bool,
    pub exported_nuisance_c: Vec<f64>,
    pub stage1_macro_params: Vec<f64>,
    pub theta_calibrated: Vec<f64>,
    pub sota_physical_spec_json: String,
    pub ops_f64: VibroOperatorsF64,
    pub gpu_f32: GpuVibroTablesF32,
}

#[inline]
pub fn softplus(x: f64) -> (f64, f64) {
    if x > 30.0 {
        (x, 1.0)
    } else if x < -30.0 {
        (x.exp(), x.exp())
    } else {
        let e = x.exp();
        ((1.0 + e).ln(), e / (1.0 + e))
    }
}

#[inline]
pub fn sigmoid(x: f64) -> (f64, f64) {
    let xc = x.clamp(-30.0, 30.0);
    let s = 1.0 / (1.0 + (-xc).exp());
    (s, s * (1.0 - s))
}

pub fn apply_stage1_to_spec(base: &PianoPhysicalSpec, s1: &[f64]) -> PianoPhysicalSpec {
    let mut sp = base.clone();
    sp.preset_name = "yamaha_c5_cleanroom_sota_cubecl_bptt".to_string();
    // s1[0..10] in [-2.0, 2.0] mapped smoothly into physical SI ranges:
    let (sig0, _) = sigmoid(s1.first().copied().unwrap_or(0.0));
    let (sig1, _) = sigmoid(s1.get(1).copied().unwrap_or(0.0));
    // C2 wool-crown outer fiber transition depth: eliminates 4-7 kHz grazing slope kink!
    sp.hammer.felt_c2_transition_bass_m = 1.0e-5 + 6.5e-5 * sig0;
    sp.hammer.felt_c2_transition_treble_m = 2.0e-5 + 1.15e-4 * sig1;

    let scale_of = |idx: usize, span: f64| -> f64 {
        let v = s1.get(idx).copied().unwrap_or(0.0).clamp(-2.2, 2.2);
        (span * v).exp()
    };
    sp.hammer.felt_stiff_mid_n =
        (base.hammer.felt_stiff_mid_n * scale_of(2, 0.16)).clamp(28.0, 220.0);
    sp.hammer.felt_stiff_treble_n =
        (base.hammer.felt_stiff_treble_n * scale_of(3, 0.18)).clamp(380.0, 3200.0);
    sp.hammer.felt_hyst_fast = (base.hammer.felt_hyst_fast * scale_of(4, 0.18)).clamp(0.08, 0.55);
    sp.ribs_bridge.bridge_cutoff_treble_hz =
        (base.ribs_bridge.bridge_cutoff_treble_hz * scale_of(5, 0.15)).clamp(3500.0, 11000.0);
    sp.panel.mindlin_ref_freq_hz =
        (base.panel.mindlin_ref_freq_hz * scale_of(6, 0.15)).clamp(1800.0, 8500.0);
    sp.radiation.room_fdn_wet_mix =
        (base.radiation.room_fdn_wet_mix * scale_of(7, 0.16)).clamp(0.10, 0.85);
    sp.hammer.keybed_force_treble_n =
        (base.hammer.keybed_force_treble_n * scale_of(8, 0.16)).clamp(4.0, 38.0);
    sp.dampers.symp_duplex_open_gain =
        (base.dampers.symp_duplex_open_gain * scale_of(9, 0.16)).clamp(0.02, 0.25);
    sp
}

pub fn log_rbf_weights<const N: usize>(f_hz: f64, f_min: f64, f_max: f64, width: f64) -> [f64; N] {
    let lf = f_hz.clamp(f_min, f_max).ln();
    let l0 = f_min.ln();
    let l1 = f_max.ln();
    let mut w = [0.0; N];
    let mut s = 0.0;
    for i in 0..N {
        let c = l0 + (l1 - l0) * (i as f64) / ((N - 1).max(1) as f64);
        let d = (lf - c) / width;
        let v = (-0.5 * d * d).exp();
        w[i] = v;
        s += v;
    }
    let inv = 1.0 / s.max(1.0e-12);
    for v in &mut w {
        *v *= inv;
    }
    w
}

pub fn nuisance_basis() -> [[f64; NUISANCE_DIM]; NUM_EVAL_BANDS] {
    let mut b = [[0.0; NUISANCE_DIM]; NUM_EVAL_BANDS];
    for band in 0..NUM_EVAL_BANDS {
        let u = (band as f64) / ((NUM_EVAL_BANDS - 1) as f64);
        for m in 0..NUISANCE_DIM {
            let scale = if m == 0 {
                0.45
            } else {
                0.55 / ((m as f64).sqrt())
            };
            b[band][m] = scale * ((m as f64) * PI * u).cos();
        }
    }
    b
}

pub struct VibroOpWithGrad {
    pub ops: VibroOperatorsF64,
    pub d_core_scale_dtheta: Vec<[f64; HIGH_DIM]>, // [560][156]
    pub d_proto_decay_dtheta: Vec<[f64; HIGH_DIM]>, // [192][156]
    pub d_proto_bw_dtheta: Vec<[f64; HIGH_DIM]>,   // [192][156] (scales bw_v & bw_h together)
    pub base_bw_chassis: Vec<f64>,
    pub base_bw_duplex: Vec<f64>,
    pub d_proto_bw_chassis_dtheta: Vec<[f64; HIGH_DIM]>,
    pub d_proto_bw_duplex_dtheta: Vec<[f64; HIGH_DIM]>,
    pub base_bw_v: Vec<f64>,                     // [192]
    pub base_bw_h: Vec<f64>,                     // [192]
    pub d_fdn_phi_dtheta: Vec<[f64; HIGH_DIM]>,  // [64][156]
    pub d_fdn_gain_dtheta: Vec<[f64; HIGH_DIM]>, // [64][156]
}

pub fn build_vibro_operators_with_grad(
    base_board_freqs: &[f64; SB_MODES],
    base_rad_lv: &[f64; SB_MODES],
    base_rad_ld: &[f64; SB_MODES],
    base_rad_rv: &[f64; SB_MODES],
    base_rad_rd: &[f64; SB_MODES],
    theta_in: &[f64],
) -> VibroOpWithGrad {
    let mut theta = [0.0_f64; HIGH_DIM];
    for (i, &v) in theta_in.iter().take(HIGH_DIM).enumerate() {
        theta[i] = v;
    }

    // 1. 560 Core Reissner-Mindlin passive spatial Rayleigh radiation scales:
    // theta[0..32]: 32 log-frequency spruce/baffle basis functions across 45..7800 Hz
    // theta[32..64]: 32 orthogonal spatial parity / cross-grain dipole-lid heterogeneity basis
    // Centered so theta == 0 gives exact g_i == 1.0 (zero deviation from base Reissner-Mindlin PDE!).
    let c0_logit = (0.60_f64 / 1.40_f64).ln(); // sigmoid(c0_logit) = 0.30 -> 0.40 + 2.00 * 0.30 = 1.00!
    let mut core_rad_scale = vec![1.0; CORE_MODES];
    let mut core_rad_lv = vec![0.0; CORE_MODES];
    let mut core_rad_ld = vec![0.0; CORE_MODES];
    let mut core_rad_rv = vec![0.0; CORE_MODES];
    let mut core_rad_rd = vec![0.0; CORE_MODES];
    let mut d_core_scale_dtheta = vec![[0.0; HIGH_DIM]; CORE_MODES];

    let mut mean_rad_rms = 0.0_f64;
    for i in 0..CORE_MODES {
        mean_rad_rms += 0.5 * (base_rad_lv[i] * base_rad_lv[i] + base_rad_rv[i] * base_rad_rv[i]);
    }
    mean_rad_rms = (mean_rad_rms / (CORE_MODES as f64)).sqrt().max(1.0e-4);

    for i in 0..CORE_MODES {
        let f = base_board_freqs[i].max(40.0);
        let w32 = log_rbf_weights::<32>(f, 45.0, 8200.0, 0.22);
        let parity = ((i as f64) * 1.61803398875).sin();
        let mut z = c0_logit;
        for b in 0..32 {
            z += 0.75 * w32[b] * theta[b] + 0.30 * parity * w32[b] * theta[32 + b];
        }
        let (sig, dsig) = sigmoid(z);
        let g = 0.40 + 2.00 * sig;
        core_rad_scale[i] = g;
        core_rad_lv[i] = g * base_rad_lv[i];
        core_rad_ld[i] = g * base_rad_ld[i];
        core_rad_rv[i] = g * base_rad_rv[i];
        core_rad_rd[i] = g * base_rad_rd[i];
        for b in 0..32 {
            d_core_scale_dtheta[i][b] = 2.00 * dsig * 0.75 * w32[b];
            d_core_scale_dtheta[i][32 + b] = 2.00 * dsig * 0.30 * parity * w32[b];
        }
    }

    // 2. 192 Upper Orthotropic Ribbed-Spruce Soundboard Prototypes (550 Hz .. 15,600 Hz):
    // Fills in the 1.0..3.5 kHz wooden chest inter-partial modal forest AND extends the soundboard
    // above the 560-mode 7.8 kHz Rayleigh-Ritz cutoff up to 15.6 kHz!
    // theta[64..94]: 30 subband orthotropic plate damping parameters (strictly positive softplus)
    // theta[94..124]: 30 subband passive bridge-to-upper-plate admittance parameters (softplus)
    let mut proto_freqs_hz = vec![0.0; BPTT_UPPER_PROTOS];
    let mut proto_cos = vec![0.0; BPTT_UPPER_PROTOS];
    let mut proto_sin = vec![0.0; BPTT_UPPER_PROTOS];
    let mut proto_decay = vec![0.0; BPTT_UPPER_PROTOS];
    let mut proto_bw_chassis = vec![0.0; BPTT_UPPER_PROTOS];
    let mut proto_bw_duplex = vec![0.0; BPTT_UPPER_PROTOS];
    let mut base_bw_chassis = vec![0.0; BPTT_UPPER_PROTOS];
    let mut base_bw_duplex = vec![0.0; BPTT_UPPER_PROTOS];
    let mut d_proto_bw_chassis_dtheta = vec![[0.0; HIGH_DIM]; BPTT_UPPER_PROTOS];
    let mut d_proto_bw_duplex_dtheta = vec![[0.0; HIGH_DIM]; BPTT_UPPER_PROTOS];
    let mut proto_bw_v = vec![0.0; BPTT_UPPER_PROTOS];
    let mut proto_bw_h = vec![0.0; BPTT_UPPER_PROTOS];
    let mut proto_rad_l = vec![0.0; BPTT_UPPER_PROTOS];
    let mut proto_rad_r = vec![0.0; BPTT_UPPER_PROTOS];
    let mut base_bw_v = vec![0.0; BPTT_UPPER_PROTOS];
    let mut base_bw_h = vec![0.0; BPTT_UPPER_PROTOS];
    let mut d_proto_decay_dtheta = vec![[0.0; HIGH_DIM]; BPTT_UPPER_PROTOS];
    let mut d_proto_bw_dtheta = vec![[0.0; HIGH_DIM]; BPTT_UPPER_PROTOS];

    for p in 0..BPTT_UPPER_PROTOS {
        let frac = (p as f64) / ((BPTT_UPPER_PROTOS - 1) as f64);
        let f = 560.0 * (15_600.0_f64 / 560.0).powf(frac);
        proto_freqs_hz[p] = f;
        let a = 0.5 * (2.0 * PI * f) * DT_HOST;
        let den = 1.0 + a * a;
        proto_cos[p] = (1.0 - a * a) / den;
        proto_sin[p] = (2.0 * a) / den;

        let w30 = log_rbf_weights::<30>(f, 560.0, 15_600.0, 0.18);
        let mut raw_d = 0.20 + 0.35 * (f / 4500.0);
        let mut raw_b = -0.35;
        for b in 0..30 {
            raw_d += 0.65 * w30[b] * theta[64 + b];
            raw_b += 0.70 * w30[b] * theta[94 + b];
        }
        let (sp_d, dsp_d) = softplus(raw_d);
        // Orthotropic spruce + RT shear modal decay rate gamma_p [s^-1]:
        let scale_g = 9.5 + 28.0 * (f / 3200.0);
        let gamma = 4.5 + scale_g * sp_d;
        let dc = (-gamma * DT_HOST).exp();
        proto_decay[p] = dc;
        let ddc_draw = -DT_HOST * dc * scale_g * dsp_d;
        for b in 0..30 {
            d_proto_decay_dtheta[p][64 + b] = ddc_draw * 0.65 * w30[b];
        }

        // Physical bridge-to-upper-plate admittance: stronger in 950..2,200 Hz wood chest
        // and 7,800..14,500 Hz spruce air extension above the 560-mode RR cutoff!
        let chest_bell = (-0.5 * ((f.ln() - 1320.0_f64.ln()) / 0.38).powi(2)).exp();
        let air_shelf = 1.0 / (1.0 + ((7200.0 / f).powi(4)));
        let env_shape =
            (0.32 + 0.95 * chest_bell + 0.85 * air_shelf) / (1.0 + (f / 12500.0).powi(2));
        let pat_v =
            (((p + 1) as f64) * 1.37 + 0.4).sin() * 0.75 + 0.25 * (((p + 3) as f64) * 2.71).cos();
        let pat_h = (((p + 2) as f64) * 1.91 + 0.9).cos() * 0.35;
        let bw_norm = DT_HOST * 0.28 * env_shape / ((BPTT_UPPER_PROTOS as f64).sqrt());
        let bv0 = bw_norm * pat_v;
        let bh0 = bw_norm * pat_h;
        base_bw_v[p] = bv0;
        base_bw_h[p] = bh0;

        let (sp_b, dsp_b) = softplus(raw_b);
        proto_bw_v[p] = bv0 * sp_b;
        proto_bw_h[p] = bh0 * sp_b;
        for b in 0..30 {
            d_proto_bw_dtheta[p][94 + b] = dsp_b * 0.70 * w30[b];
        }

        let wc = log_rbf_weights::<4>(f, 580.0, 3600.0, 0.38);
        let wd = log_rbf_weights::<4>(f, 4100.0, 14500.0, 0.38);
        let rc = -0.55 + (0..4).map(|b| 0.70 * wc[b] * theta[156 + b]).sum::<f64>();
        let rd = -0.45 + (0..4).map(|b| 0.70 * wd[b] * theta[160 + b]).sum::<f64>();
        let (sc, dc) = softplus(rc);
        let (sd, dd) = softplus(rd);
        base_bw_chassis[p] = DT_HOST
            * 0.012
            * (-0.5 * ((f.ln() - 920.0_f64.ln()) / 0.55).powi(2)).exp()
            * (((p + 1) as f64) * 1.73).sin()
            / (BPTT_UPPER_PROTOS as f64).sqrt();
        base_bw_duplex[p] = DT_HOST * 0.0024
            / ((1.0 + (3800.0 / f).powi(3)) * (1.0 + (f / 11500.0).powi(2)))
            * (((p + 2) as f64) * 2.17).cos()
            / (BPTT_UPPER_PROTOS as f64).sqrt();
        proto_bw_chassis[p] = base_bw_chassis[p] * sc;
        proto_bw_duplex[p] = base_bw_duplex[p] * sd;
        for b in 0..4 {
            d_proto_bw_chassis_dtheta[p][156 + b] = base_bw_chassis[p] * dc * 0.70 * wc[b];
            d_proto_bw_duplex_dtheta[p][160 + b] = base_bw_duplex[p] * dd * 0.70 * wd[b];
        }
        let ang = (p as f64 + 0.5) * 2.399963229728653;
        proto_rad_l[p] = mean_rad_rms * (0.62 + 0.38 * ang.cos());
        proto_rad_r[p] = mean_rad_rms * (0.62 + 0.38 * ang.sin());
    }

    // 3. 64-Channel Unitary FWHT Wave-Port Upper-Cavity & Studio Room FDN (coupled 2-way with proto 0..64):
    // IMPORTANT: Keep per-step wave-port angle phi_c small (0.004..0.038 rad @ 48 kHz) so modal Q is preserved!
    // theta[124..140]: 16 wave-port angle parameters
    // theta[140..156]: 16 passive T60 parameters (fdn_gain < 1.0 strictly)
    let mut fdn_lens = vec![0u32; FDN_CH];
    let mut fdn_cos = vec![1.0; FDN_CH];
    let mut fdn_sin = vec![0.0; FDN_CH];
    let mut fdn_gain = vec![0.99; FDN_CH];
    let mut fdn_rad_l = vec![0.0; FDN_CH];
    let mut fdn_rad_r = vec![0.0; FDN_CH];
    let mut d_fdn_phi_dtheta = vec![[0.0; HIGH_DIM]; FDN_CH];
    let mut d_fdn_gain_dtheta = vec![[0.0; HIGH_DIM]; FDN_CH];

    for c in 0..FDN_CH {
        fdn_lens[c] = FDN_DELAY_SAMPLES[c] as u32;
        let grp = c / 4;
        let (sig_p, dsig_p) = sigmoid(-0.65 + 0.65 * theta[124 + grp] - 0.012 * (c as f64));
        let phi = 0.003 + 0.032 * sig_p;
        fdn_cos[c] = phi.cos();
        fdn_sin[c] = phi.sin();
        d_fdn_phi_dtheta[c][124 + grp] = 0.032 * dsig_p * 0.65;

        let fc = proto_freqs_hz[c];
        let (sp_t, dsp_t) = softplus(0.35 + 0.60 * theta[140 + grp]);
        let hf_damp = 1.0 + (fc / 4200.0).powf(1.20);
        let rt60 = (0.32 + 1.05 * sp_t) / hf_damp;
        let delay_s = (FDN_DELAY_SAMPLES[c] as f64) * DT_HOST;
        let g = (-6.907755278982137 * delay_s / rt60).exp().min(0.99995);
        fdn_gain[c] = g;
        let drt_dth = (1.05 * dsp_t * 0.60) / hf_damp;
        let dg_drt = g * (6.907755278982137 * delay_s / (rt60 * rt60));
        d_fdn_gain_dtheta[c][140 + grp] = dg_drt * drt_dth;

        let ang = (c as f64 + 0.5) * 2.399963229728653;
        let wet = 0.24 * mean_rad_rms / ((FDN_CH as f64).sqrt());
        fdn_rad_l[c] = wet * ang.cos();
        fdn_rad_r[c] = wet * ang.sin();
    }

    VibroOpWithGrad {
        ops: VibroOperatorsF64 {
            core_rad_scale,
            core_rad_lv,
            core_rad_ld,
            core_rad_rv,
            core_rad_rd,
            proto_freqs_hz,
            proto_cos,
            proto_sin,
            proto_decay,
            proto_bw_v,
            proto_bw_h,
            proto_bw_chassis,
            proto_bw_duplex,
            proto_rad_l,
            proto_rad_r,
            fdn_lens,
            fdn_cos,
            fdn_sin,
            fdn_gain,
            fdn_rad_l,
            fdn_rad_r,
        },
        d_core_scale_dtheta,
        d_proto_decay_dtheta,
        d_proto_bw_dtheta,
        base_bw_v,
        base_bw_h,
        base_bw_chassis,
        base_bw_duplex,
        d_proto_bw_chassis_dtheta,
        d_proto_bw_duplex_dtheta,
        d_fdn_phi_dtheta,
        d_fdn_gain_dtheta,
    }
}

/// Expands the 192 calibrated upper orthotropic prototypes Energy-Isometrically into the full
/// 3,536-mode GPU upper soundboard bank (keeping modes 0..64 1-to-1 with the 64-ch FWHT wave-port,
/// and expanding prototypes 64..192 x 27-28 wood-grain micro-dispersed modes across 64..3,536)
/// so both f64 CPU reference and f32 CubeCL GPU share the EXACT discrete 4,096-mode tables!
pub fn build_full_4096_tables(ops: &VibroOperatorsF64) -> (Vec<[f64; 9]>, GpuVibroTablesF32) {
    let mut upper_f64 = Vec::with_capacity(UPPER_GPU_MODES);
    // First 64 slots map 1-to-1 to prototypes 0..64 (coupled 2-way with 64-ch FWHT in workgroup 0!)
    for p in 0..64 {
        upper_f64.push([
            ops.proto_cos[p],
            ops.proto_sin[p],
            ops.proto_decay[p],
            ops.proto_bw_v[p],
            ops.proto_bw_h[p],
            ops.proto_bw_chassis.get(p).copied().unwrap_or(0.0),
            ops.proto_bw_duplex.get(p).copied().unwrap_or(0.0),
            ops.proto_rad_l[p],
            ops.proto_rad_r[p],
        ]);
    }
    // Remaining 3,472 slots distribute across prototypes 64..192 (128 prototypes):
    // 16 prototypes get 28 micro-modes, 112 prototypes get 27 micro-modes -> 16*28 + 112*27 = 448 + 3024 = 3,472!
    for idx in 0..128 {
        let p = 64 + idx;
        let mult = if idx < 16 { 28usize } else { 27usize };
        // Energy-isometric split: sum_{j=1..mult} (bw / sqrt(mult)) * (rad / sqrt(mult)) == bw * rad!
        // Wait: in linear state-space y = sum_j rad_j * p_j where p_j = A_j p_j + bw_j * f,
        // if A_j has tiny natural wood-grain dispersion (+/- 0.18%), splitting bw_j = bw / sqrt(mult)
        // and rad_j = rad / sqrt(mult) preserves EXACT DC/impulse transfer sum_j bw_j * rad_j == bw * rad!
        let inv_sqrt_m = 1.0 / (mult as f64).sqrt();
        let f_base = ops.proto_freqs_hz[p];
        for j in 0..mult {
            let cent_jit = ((j as f64) / ((mult - 1).max(1) as f64) - 0.5) * 0.0028;
            let fj = (f_base * (1.0 + cent_jit)).min(20_500.0);
            let a = 0.5 * (2.0 * PI * fj) * DT_HOST;
            let den = 1.0 + a * a;
            let cs = (1.0 - a * a) / den;
            let sn = (2.0 * a) / den;
            upper_f64.push([
                cs,
                sn,
                ops.proto_decay[p],
                ops.proto_bw_v[p] * inv_sqrt_m,
                ops.proto_bw_h[p] * inv_sqrt_m,
                ops.proto_bw_chassis.get(p).copied().unwrap_or(0.0) * inv_sqrt_m,
                ops.proto_bw_duplex.get(p).copied().unwrap_or(0.0) * inv_sqrt_m,
                ops.proto_rad_l[p] * inv_sqrt_m,
                ops.proto_rad_r[p] * inv_sqrt_m,
            ]);
        }
    }
    assert_eq!(upper_f64.len(), UPPER_GPU_MODES);

    let mut upper_params = Vec::with_capacity(UPPER_GPU_MODES * UPPER_PARAM_STRIDE);
    for row in &upper_f64 {
        for &v in row {
            upper_params.push(v as f32);
        }
    }
    let mut core_rad = Vec::with_capacity(CORE_MODES * 4);
    for i in 0..CORE_MODES {
        core_rad.push(ops.core_rad_lv[i] as f32);
        core_rad.push(ops.core_rad_ld[i] as f32);
        core_rad.push(ops.core_rad_rv[i] as f32);
        core_rad.push(ops.core_rad_rd[i] as f32);
    }
    let mut fdn_params = Vec::with_capacity(FDN_CH * 5);
    for c in 0..FDN_CH {
        fdn_params.push(ops.fdn_cos[c] as f32);
        fdn_params.push(ops.fdn_sin[c] as f32);
        fdn_params.push(ops.fdn_gain[c] as f32);
        fdn_params.push(ops.fdn_rad_l[c] as f32);
        fdn_params.push(ops.fdn_rad_r[c] as f32);
    }

    (
        upper_f64,
        GpuVibroTablesF32 {
            upper_params,
            core_rad,
            fdn_lens: ops.fdn_lens.clone(),
            fdn_params,
        },
    )
}

pub fn build_canonical_spec_from_params(
    base_spec: &PianoPhysicalSpec,
    stage1_params: &[f64],
    theta: &[f64],
    exported_nuisance_c: &[f64; NUISANCE_DIM],
    post_eq_bypass: bool,
) -> CanonicalDiscreteSpec {
    let s1_spec = apply_stage1_to_spec(base_spec, stage1_params);
    let mut single_thread_spec = s1_spec.clone();
    single_thread_spec.solver.worker_threads = 1;
    let probe_piano = AmphionMitPiano::from_spec(SR_HOST, single_thread_spec);
    let op_g = build_vibro_operators_with_grad(
        &probe_piano.board.freqs_hz,
        &probe_piano.board.core_rad_l_vel,
        &probe_piano.board.core_rad_l_disp,
        &probe_piano.board.core_rad_r_vel,
        &probe_piano.board.core_rad_r_disp,
        theta,
    );
    let (_, gpu_f32) = build_full_4096_tables(&op_g.ops);
    CanonicalDiscreteSpec {
        schema_version: "amphion-canonical-discrete-full88-cubecl".to_string(),
        contract_version: "poteto-contract-v2".to_string(),
        contract_sha256: "3d9174a69c23234e311d6b7a51b4aab6ab155168c9cb8815d07778f94c93592c"
            .to_string(),
        post_eq_bypass,
        exported_nuisance_c: exported_nuisance_c.to_vec(),
        stage1_macro_params: stage1_params.to_vec(),
        theta_calibrated: theta.to_vec(),
        sota_physical_spec_json: s1_spec.to_json_pretty(),
        ops_f64: op_g.ops,
        gpu_f32,
    }
}
