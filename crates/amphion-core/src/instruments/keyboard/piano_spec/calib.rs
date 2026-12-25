//! Stage-1 macro SI calibration, Stage-2 passive vibroacoustic operators, and parameter bounds.

use super::{
    BPTT_UPPER_PROTOS, CALIB_DIM, DT_HOST, FDN_CHANNELS, FDN_DELAY_SAMPLES, HIGH_DIM,
    PianoPhysicalSpec, SB_MODES, STAGE1_DIM, VibroOperatorsF64,
};
use crate::instruments::PhysicalParamBound;
use std::f64::consts::PI;

/// Applies the 10-dim Stage-1 macro calibration vector smoothly onto a base SI spec.
pub fn apply_stage1_to_spec(base: &PianoPhysicalSpec, s1: &[f64]) -> PianoPhysicalSpec {
    let mut sp = base.clone();
    sp.preset_name = "yamaha_c5_concert_calibrated".to_string();
    let sig0 = sigmoid(s1.first().copied().unwrap_or(0.0));
    let sig1 = sigmoid(s1.get(1).copied().unwrap_or(0.0));
    sp.hammer.felt_c2_transition_bass_m = 1.0e-5 + 6.5e-5 * sig0;
    sp.hammer.felt_c2_transition_treble_m = 2.0e-5 + 1.15e-4 * sig1;
    let sc =
        |idx: usize, span: f64| (span * s1.get(idx).copied().unwrap_or(0.0).clamp(-2.2, 2.2)).exp();
    sp.hammer.felt_stiff_mid_n = (base.hammer.felt_stiff_mid_n * sc(2, 0.16)).clamp(28.0, 220.0);
    sp.hammer.felt_stiff_treble_n =
        (base.hammer.felt_stiff_treble_n * sc(3, 0.18)).clamp(380.0, 3200.0);
    sp.hammer.felt_hyst_fast = (base.hammer.felt_hyst_fast * sc(4, 0.18)).clamp(0.08, 0.55);
    sp.ribs_bridge.bridge_cutoff_treble_hz =
        (base.ribs_bridge.bridge_cutoff_treble_hz * sc(5, 0.15)).clamp(3500.0, 11000.0);
    sp.panel.mindlin_ref_freq_hz =
        (base.panel.mindlin_ref_freq_hz * sc(6, 0.15)).clamp(1800.0, 8500.0);
    sp.radiation.room_fdn_wet_mix =
        (base.radiation.room_fdn_wet_mix * sc(7, 0.16)).clamp(0.10, 0.85);
    sp.hammer.keybed_force_treble_n =
        (base.hammer.keybed_force_treble_n * sc(8, 0.16)).clamp(4.0, 38.0);
    sp.dampers.symp_duplex_open_gain =
        (base.dampers.symp_duplex_open_gain * sc(9, 0.16)).clamp(0.02, 0.25);
    sp
}

/// Builds passive `560`-core + `192`-proto + `64`-FDN vibroacoustic operators from `theta` (`156`-dim).
pub fn build_vibro_operators(
    base_board_freqs: &[f64; SB_MODES],
    base_rad_lv: &[f64; SB_MODES],
    base_rad_ld: &[f64; SB_MODES],
    base_rad_rv: &[f64; SB_MODES],
    base_rad_rd: &[f64; SB_MODES],
    theta_in: &[f64],
) -> VibroOperatorsF64 {
    let mut theta = [0.0_f64; HIGH_DIM];
    for (dst, &src) in theta.iter_mut().zip(theta_in.iter()) {
        *dst = src;
    }
    let mean_rad_rms = (base_rad_lv
        .iter()
        .zip(base_rad_rv.iter())
        .map(|(l, r)| 0.5 * (l * l + r * r))
        .sum::<f64>()
        / SB_MODES as f64)
        .sqrt()
        .max(1.0e-4);
    let (core_rad_scale, core_rad_lv, core_rad_ld, core_rad_rv, core_rad_rd) = build_core_rad_ops(
        base_board_freqs,
        base_rad_lv,
        base_rad_ld,
        base_rad_rv,
        base_rad_rd,
        &theta,
    );
    let (
        proto_freqs_hz,
        proto_cos,
        proto_sin,
        proto_decay,
        proto_bw_v,
        proto_bw_h,
        proto_rad_l,
        proto_rad_r,
    ) = build_upper_proto_ops(mean_rad_rms, &theta);
    let (fdn_lens, fdn_cos, fdn_sin, fdn_gain, fdn_rad_l, fdn_rad_r) =
        build_upper_fdn_ops(&proto_freqs_hz, mean_rad_rms, &theta);
    VibroOperatorsF64 {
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
        proto_rad_l,
        proto_rad_r,
        fdn_lens,
        fdn_cos,
        fdn_sin,
        fdn_gain,
        fdn_rad_l,
        fdn_rad_r,
    }
}

/// Returns the bounded 166-parameter (`10` Stage-1 + `156` Stage-2) calibration metadata slice.
pub fn calibration_param_bounds() -> Box<[PhysicalParamBound]> {
    let mut out = Vec::with_capacity(CALIB_DIM);
    for &name in &STAGE1_NAMES {
        out.push(PhysicalParamBound {
            name,
            unit: "logit",
            min: -2.2,
            max: 2.2,
            default_value: 0.0,
            log_scale: false,
        });
    }
    for &name in &STAGE2_NAMES {
        out.push(PhysicalParamBound {
            name,
            unit: "logit",
            min: -4.0,
            max: 4.0,
            default_value: 0.0,
            log_scale: false,
        });
    }
    out.into_boxed_slice()
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn log_rbf_weights<const N: usize>(f_hz: f64, f_min: f64, f_max: f64, width: f64) -> [f64; N] {
    let (lf, l0, l1) = (f_hz.clamp(f_min, f_max).ln(), f_min.ln(), f_max.ln());
    let mut w = [0.0; N];
    let mut s = 0.0;
    for (i, slot) in w.iter_mut().enumerate() {
        let c = l0 + (l1 - l0) * (i as f64) / ((N - 1).max(1) as f64);
        let d = (lf - c) / width;
        let v = (-0.5 * d * d).exp();
        *slot = v;
        s += v;
    }
    let inv = 1.0 / s.max(1.0e-12);
    for v in &mut w {
        *v *= inv;
    }
    w
}

type CoreRadTuple = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn build_core_rad_ops(
    freqs: &[f64; SB_MODES],
    lv: &[f64; SB_MODES],
    ld: &[f64; SB_MODES],
    rv: &[f64; SB_MODES],
    rd: &[f64; SB_MODES],
    theta: &[f64; HIGH_DIM],
) -> CoreRadTuple {
    let c0_logit = (0.60_f64 / 1.40_f64).ln();
    let (mut sc, mut olv, mut old, mut orv, mut ord) = (
        vec![1.0; SB_MODES],
        vec![0.0; SB_MODES],
        vec![0.0; SB_MODES],
        vec![0.0; SB_MODES],
        vec![0.0; SB_MODES],
    );
    for i in 0..SB_MODES {
        let w32 = log_rbf_weights::<32>(freqs[i].max(40.0), 45.0, 8200.0, 0.22);
        let parity = (i as f64 * 1.618_033_988_75).sin();
        let mut z = c0_logit;
        for b in 0..32 {
            z += 0.75 * w32[b] * theta[b] + 0.30 * parity * w32[b] * theta[32 + b];
        }
        let g = 0.40 + 2.00 * sigmoid(z);
        (sc[i], olv[i], old[i], orv[i], ord[i]) = (g, g * lv[i], g * ld[i], g * rv[i], g * rd[i]);
    }
    (sc, olv, old, orv, ord)
}

type ProtoOpsTuple = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
);

fn build_upper_proto_ops(mean_rad_rms: f64, theta: &[f64; HIGH_DIM]) -> ProtoOpsTuple {
    let (mut freqs, mut cs, mut sn, mut dc, mut bwv, mut bwh, mut rl, mut rr) = (
        vec![0.0; BPTT_UPPER_PROTOS],
        vec![0.0; BPTT_UPPER_PROTOS],
        vec![0.0; BPTT_UPPER_PROTOS],
        vec![0.0; BPTT_UPPER_PROTOS],
        vec![0.0; BPTT_UPPER_PROTOS],
        vec![0.0; BPTT_UPPER_PROTOS],
        vec![0.0; BPTT_UPPER_PROTOS],
        vec![0.0; BPTT_UPPER_PROTOS],
    );
    for p in 0..BPTT_UPPER_PROTOS {
        let f = 560.0 * (15_600.0_f64 / 560.0).powf(p as f64 / (BPTT_UPPER_PROTOS - 1) as f64);
        freqs[p] = f;
        let a = 0.5 * (2.0 * PI * f) * DT_HOST;
        let den = 1.0 + a * a;
        (cs[p], sn[p]) = ((1.0 - a * a) / den, (2.0 * a) / den);
        let w30 = log_rbf_weights::<30>(f, 560.0, 15_600.0, 0.18);
        let (mut raw_d, mut raw_b) = (0.20 + 0.35 * (f / 4500.0), -0.35);
        for b in 0..30 {
            raw_d += 0.65 * w30[b] * theta[64 + b];
            raw_b += 0.70 * w30[b] * theta[94 + b];
        }
        let gamma = 4.5 + (9.5 + 28.0 * (f / 3200.0)) * softplus(raw_d);
        dc[p] = (-gamma * DT_HOST).exp();
        let chest = (-0.5 * ((f.ln() - 1320.0_f64.ln()) / 0.38).powi(2)).exp();
        let air = 1.0 / (1.0 + (7200.0 / f).powi(4));
        let env = (0.32 + 0.95 * chest + 0.85 * air) / (1.0 + (f / 12500.0).powi(2));
        let pat_v =
            ((p + 1) as f64 * 1.37 + 0.4).sin() * 0.75 + 0.25 * ((p + 3) as f64 * 2.71).cos();
        let pat_h = ((p + 2) as f64 * 1.91 + 0.9).cos() * 0.35;
        let scale = DT_HOST * 0.28 * env / (BPTT_UPPER_PROTOS as f64).sqrt() * softplus(raw_b);
        (bwv[p], bwh[p]) = (scale * pat_v, scale * pat_h);
        let ang = (p as f64 + 0.5) * 2.399_963_229_728_653;
        (rl[p], rr[p]) = (
            mean_rad_rms * (0.62 + 0.38 * ang.cos()),
            mean_rad_rms * (0.62 + 0.38 * ang.sin()),
        );
    }
    (freqs, cs, sn, dc, bwv, bwh, rl, rr)
}

type FdnOpsTuple = (Vec<u32>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn build_upper_fdn_ops(
    proto_freqs_hz: &[f64],
    mean_rad_rms: f64,
    theta: &[f64; HIGH_DIM],
) -> FdnOpsTuple {
    let (mut lens, mut cs, mut sn, mut gain, mut rl, mut rr) = (
        vec![0u32; FDN_CHANNELS],
        vec![1.0; FDN_CHANNELS],
        vec![0.0; FDN_CHANNELS],
        vec![0.99; FDN_CHANNELS],
        vec![0.0; FDN_CHANNELS],
        vec![0.0; FDN_CHANNELS],
    );
    for c in 0..FDN_CHANNELS {
        lens[c] = FDN_DELAY_SAMPLES[c] as u32;
        let grp = c / 4;
        let phi = 0.003 + 0.032 * sigmoid(-0.65 + 0.65 * theta[124 + grp] - 0.012 * c as f64);
        (sn[c], cs[c]) = phi.sin_cos();
        let hf = 1.0 + (proto_freqs_hz[c] / 4200.0).powf(1.20);
        let rt60 = (0.32 + 1.05 * softplus(0.35 + 0.60 * theta[140 + grp])) / hf;
        let delay_s = FDN_DELAY_SAMPLES[c] as f64 * DT_HOST;
        gain[c] = (-6.907_755_278_982_137 * delay_s / rt60).exp().min(0.99995);
        let ang = (c as f64 + 0.5) * 2.399_963_229_728_653;
        let wet = 0.24 * mean_rad_rms / (FDN_CHANNELS as f64).sqrt();
        (rl[c], rr[c]) = (wet * ang.cos(), wet * ang.sin());
    }
    (lens, cs, sn, gain, rl, rr)
}

const STAGE1_NAMES: [&str; STAGE1_DIM] = [
    "stage1.felt_c2_bass",
    "stage1.felt_c2_treble",
    "stage1.felt_stiff_mid",
    "stage1.felt_stiff_treble",
    "stage1.felt_hyst_fast",
    "stage1.bridge_cutoff_treble",
    "stage1.mindlin_ref_freq",
    "stage1.room_fdn_wet_mix",
    "stage1.keybed_force_treble",
    "stage1.symp_duplex_open",
];

const STAGE2_NAMES: [&str; HIGH_DIM] = [
    "core.rad_f00",
    "core.rad_f01",
    "core.rad_f02",
    "core.rad_f03",
    "core.rad_f04",
    "core.rad_f05",
    "core.rad_f06",
    "core.rad_f07",
    "core.rad_f08",
    "core.rad_f09",
    "core.rad_f10",
    "core.rad_f11",
    "core.rad_f12",
    "core.rad_f13",
    "core.rad_f14",
    "core.rad_f15",
    "core.rad_f16",
    "core.rad_f17",
    "core.rad_f18",
    "core.rad_f19",
    "core.rad_f20",
    "core.rad_f21",
    "core.rad_f22",
    "core.rad_f23",
    "core.rad_f24",
    "core.rad_f25",
    "core.rad_f26",
    "core.rad_f27",
    "core.rad_f28",
    "core.rad_f29",
    "core.rad_f30",
    "core.rad_f31",
    "core.rad_p00",
    "core.rad_p01",
    "core.rad_p02",
    "core.rad_p03",
    "core.rad_p04",
    "core.rad_p05",
    "core.rad_p06",
    "core.rad_p07",
    "core.rad_p08",
    "core.rad_p09",
    "core.rad_p10",
    "core.rad_p11",
    "core.rad_p12",
    "core.rad_p13",
    "core.rad_p14",
    "core.rad_p15",
    "core.rad_p16",
    "core.rad_p17",
    "core.rad_p18",
    "core.rad_p19",
    "core.rad_p20",
    "core.rad_p21",
    "core.rad_p22",
    "core.rad_p23",
    "core.rad_p24",
    "core.rad_p25",
    "core.rad_p26",
    "core.rad_p27",
    "core.rad_p28",
    "core.rad_p29",
    "core.rad_p30",
    "core.rad_p31",
    "upper.damp_00",
    "upper.damp_01",
    "upper.damp_02",
    "upper.damp_03",
    "upper.damp_04",
    "upper.damp_05",
    "upper.damp_06",
    "upper.damp_07",
    "upper.damp_08",
    "upper.damp_09",
    "upper.damp_10",
    "upper.damp_11",
    "upper.damp_12",
    "upper.damp_13",
    "upper.damp_14",
    "upper.damp_15",
    "upper.damp_16",
    "upper.damp_17",
    "upper.damp_18",
    "upper.damp_19",
    "upper.damp_20",
    "upper.damp_21",
    "upper.damp_22",
    "upper.damp_23",
    "upper.damp_24",
    "upper.damp_25",
    "upper.damp_26",
    "upper.damp_27",
    "upper.damp_28",
    "upper.damp_29",
    "upper.adm_00",
    "upper.adm_01",
    "upper.adm_02",
    "upper.adm_03",
    "upper.adm_04",
    "upper.adm_05",
    "upper.adm_06",
    "upper.adm_07",
    "upper.adm_08",
    "upper.adm_09",
    "upper.adm_10",
    "upper.adm_11",
    "upper.adm_12",
    "upper.adm_13",
    "upper.adm_14",
    "upper.adm_15",
    "upper.adm_16",
    "upper.adm_17",
    "upper.adm_18",
    "upper.adm_19",
    "upper.adm_20",
    "upper.adm_21",
    "upper.adm_22",
    "upper.adm_23",
    "upper.adm_24",
    "upper.adm_25",
    "upper.adm_26",
    "upper.adm_27",
    "upper.adm_28",
    "upper.adm_29",
    "fdn.phi_00",
    "fdn.phi_01",
    "fdn.phi_02",
    "fdn.phi_03",
    "fdn.phi_04",
    "fdn.phi_05",
    "fdn.phi_06",
    "fdn.phi_07",
    "fdn.phi_08",
    "fdn.phi_09",
    "fdn.phi_10",
    "fdn.phi_11",
    "fdn.phi_12",
    "fdn.phi_13",
    "fdn.phi_14",
    "fdn.phi_15",
    "fdn.t60_00",
    "fdn.t60_01",
    "fdn.t60_02",
    "fdn.t60_03",
    "fdn.t60_04",
    "fdn.t60_05",
    "fdn.t60_06",
    "fdn.t60_07",
    "fdn.t60_08",
    "fdn.t60_09",
    "fdn.t60_10",
    "fdn.t60_11",
    "fdn.t60_12",
    "fdn.t60_13",
    "fdn.t60_14",
    "fdn.t60_15",
];
