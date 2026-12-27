//! Subsystem builders for [`super::SnareDrum`] (batter/resonant/cavity/wire banks, bed, FDN).

use super::assembly::{
    CAVITY_MODES, HALL_FDN_CHANNELS, MAX_SR_HZ, NOMINAL_BERGER_ALPHA, SNARE_DEPTH_M,
    SNARE_RADIUS_M, SNARE_WIRE_POINTS, STRIKE_SLOTS, WIRE_COIL_MODES, BATTER_RHO_S,
};
use super::spec::SnarePhysicalParams;
use crate::instruments::membranophones::membrane_basis::{
    CircularMembraneMode, build_berger_gamma, build_point_access,
};
use crate::math::pad_to_simd;
use crate::phs::{
    FdnMixerKind, HelmholtzCavityPort, ModalAccess, ModalBank, ModalBankSpec, ModalDiscretization,
    ModalNonlinearity, PassiveSubsystem, UnilateralBarrierBedSav, UnitaryFdnBank,
};
use std::f64::consts::{PI, TAU};

pub(crate) fn build_batter_bank(
    modes: &[CircularMembraneMode],
    params: &SnarePhysicalParams,
    sr: f64,
) -> Result<ModalBank, &'static str> {
    let n = modes.len();
    let padded = pad_to_simd(n);
    let alpha0 = modes[0].alpha;
    let mut freqs = Vec::with_capacity(n);
    let mut sigmas = Vec::with_capacity(n);
    let mut inv_m = Vec::with_capacity(n);
    for m in modes {
        let nu = m.alpha / alpha0;
        let f = params.batter_f01_hz
            * nu
            * m.split_mult
            * (1.0 + params.batter_flex_stiffness * nu * nu).sqrt();
        freqs.push(f.min(12_800.0));
        let mono_mult = if m.m == 0 && m.n == 1 {
            1.45
        } else if m.m == 0 {
            1.18
        } else {
            1.0
        };
        sigmas.push(
            params.batter_sigma0_s_inv * mono_mult * nu.powf(params.batter_sigma_freq_exp),
        );
        inv_m.push(1.0 / m.modal_mass_kg);
    }
    let gamma = build_berger_gamma(modes, padded, SNARE_RADIUS_M, BATTER_RHO_S);
    let nl = ModalNonlinearity::QuarticStretching {
        alpha: NOMINAL_BERGER_ALPHA * params.batter_berger_scale,
        shift_c0: 1.0e-6,
        drift_lambda: 18.0,
        gamma,
        g_scratch: vec![0.0_f64; padded].into_boxed_slice(),
        r_sav: 0.0,
    };
    ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: inv_m,
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: Some(nl),
        },
        sr,
    )
}

pub(crate) fn build_resonant_bank(
    modes: &[CircularMembraneMode],
    params: &SnarePhysicalParams,
    sr: f64,
) -> Result<ModalBank, &'static str> {
    let alpha0 = modes[0].alpha;
    let f01 = params.batter_f01_hz * params.resonant_freq_ratio;
    let mut freqs = Vec::with_capacity(modes.len());
    let mut sigmas = Vec::with_capacity(modes.len());
    let mut inv_m = Vec::with_capacity(modes.len());
    for m in modes {
        let nu = m.alpha / alpha0;
        let f =
            f01 * nu * m.split_mult * (1.0 + 0.45 * params.batter_flex_stiffness * nu * nu).sqrt();
        freqs.push(f.min(13_200.0));
        let mono_mult = if m.m == 0 && m.n == 1 {
            1.45
        } else if m.m == 0 {
            1.18
        } else {
            1.0
        };
        sigmas.push(
            params.resonant_sigma0_s_inv
                * mono_mult
                * nu.powf(params.batter_sigma_freq_exp + 0.12),
        );
        inv_m.push(1.0 / m.modal_mass_kg);
    }
    ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: inv_m,
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
}

pub(crate) fn build_cavity_bank(sr: f64) -> Result<ModalBank, &'static str> {
    const NEUMANN_ROOTS: [(f64, usize); CAVITY_MODES] = [
        (1.8412, 0),
        (1.8412, 0),
        (3.0542, 0),
        (3.0542, 0),
        (3.8317, 0),
        (0.0000, 1),
        (4.2012, 0),
        (4.2012, 0),
        (1.8412, 1),
        (1.8412, 1),
        (5.3176, 0),
        (5.3176, 0),
        (3.0542, 1),
        (3.0542, 1),
        (6.4156, 0),
        (3.8317, 1),
    ];
    let c = 343.2_f64;
    let mut freqs = Vec::with_capacity(CAVITY_MODES);
    let mut sigmas = Vec::with_capacity(CAVITY_MODES);
    for (idx, &(ap, l)) in NEUMANN_ROOTS.iter().enumerate() {
        let kr = ap / SNARE_RADIUS_M;
        let kz = l as f64 * PI / SNARE_DEPTH_M;
        let split = if idx % 2 == 1 { 1.006 } else { 0.997 };
        let f = (c / TAU) * kr.hypot(kz) * split;
        freqs.push(f.max(250.0));
        // Heavy interior shell air damping eliminates hollow stainless-steel pipe spikes.
        sigmas.push(115.0 + 0.08 * f);
    }
    ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: vec![1.0; CAVITY_MODES],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
}

pub(crate) fn build_wire_coil_bank(
    params: &SnarePhysicalParams,
    sr: f64,
) -> Result<ModalBank, &'static str> {
    // 512 dense overlapping inharmonic helical steel wire modes spanning 540..14,500 Hz
    // (strictly below 18 kHz ultrasonic gate). With realistic wire damping (sigma ~ 45..140 s^-1),
    // neighboring wire resonances overlap smoothly into dry broadband snare chatter with zero
    // discrete metallic basin spikes.
    let mut freqs = Vec::with_capacity(WIRE_COIL_MODES);
    let mut sigmas = Vec::with_capacity(WIRE_COIL_MODES);
    let f_min = 340.0_f64;
    let f_max = 11_400.0_f64;
    for k in 0..WIRE_COIL_MODES {
        let u = k as f64 / (WIRE_COIL_MODES - 1) as f64;
        let jitter = (((k as f64 * 1.618_033_988_75).fract()) - 0.5) * 0.014;
        let f = f_min * (f_max / f_min).powf((u + jitter).clamp(0.0, 1.0));
        freqs.push(f);
        sigmas.push(params.snare_coil_sigma0_s_inv * (0.68 + 1.45 * u.powf(0.92)));
    }
    ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: vec![1.0; WIRE_COIL_MODES],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )
}

pub(crate) fn build_cavity_port(params: &SnarePhysicalParams) -> HelmholtzCavityPort {
    let vol = PI * SNARE_RADIUS_M * SNARE_RADIUS_M * SNARE_DEPTH_M;
    let vent_area = PI * 0.006_f64 * 0.006_f64;
    let mut port =
        HelmholtzCavityPort::from_geometry(vol, vent_area, 0.014, params.cavity_vent_resistance);
    port.k_air *= params.cavity_coupling_scale;
    port
}

pub(crate) fn build_wire_bed(params: &SnarePhysicalParams) -> UnilateralBarrierBedSav {
    let mut bed =
        UnilateralBarrierBedSav::new(SNARE_WIRE_POINTS, params.snare_wire_stiffness_k, 1.35, 0.035);
    let base_clr = params.snare_wire_clearance_um * 1.0e-6;
    for i in 0..SNARE_WIRE_POINTS {
        let u = i as f64 / (SNARE_WIRE_POINTS - 1) as f64;
        let spread = (u - 0.5) * 1.0e-5;
        bed.clearance_m[i] = base_clr + spread;
        // Light lively coiled steel strand contact node (~0.028..0.058 g) that repeatedly
        // bounces/chatters against the bottom Mylar head, continuously driving broadband wire buzz.
        let mass = 2.8e-5 + 3.0e-5 * (u * PI).sin();
        let freq = 1_100.0 + 4_900.0 * ((i as f64 * 0.618_033_988).fract());
        bed.set_compliant_wire(i, mass, freq, 10.0 + 10.0 * u);
    }
    bed
}

pub(crate) fn build_hall_fdn(
    params: &SnarePhysicalParams,
    sr: f64,
) -> Result<UnitaryFdnBank, &'static str> {
    const PRIMES_MS: [f64; HALL_FDN_CHANNELS] = [
        4.3, 5.7, 7.1, 8.9, 10.7, 12.9, 15.1, 17.7, 20.3, 23.1, 26.3, 29.7, 33.1, 37.3, 41.9, 46.7,
    ];
    let delays: Vec<f64> = PRIMES_MS.iter().map(|&ms| ms * 1.0e-3).collect();
    let rt60s = vec![params.hall_fdn_rt60_s; HALL_FDN_CHANNELS];
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        params.hall_fdn_lp_hz,
        sr,
        MAX_SR_HZ,
    )?;
    let sr_scale = (48_000.0 / sr).sqrt();
    let head_angle = 0.0042 * sr_scale;
    let wire_angle = 0.0240 * sr_scale;
    for ch in 0..HALL_FDN_CHANNELS {
        fdn.set_port_angle(ch, if ch < 8 { head_angle } else { wire_angle });
    }
    Ok(fdn)
}

pub(crate) fn build_strike_accesses(
    modes: &[CircularMembraneMode],
    bank: &ModalBank,
    params: &SnarePhysicalParams,
) -> Box<[ModalAccess]> {
    let offsets_r = [-0.055, 0.045, -0.025, 0.060, -0.040, 0.020];
    let thetas = [0.22, 2.88, 0.74, 2.38, 1.32, 1.85];
    (0..STRIKE_SLOTS)
        .map(|s| {
            let r = (params.stick_strike_radius_frac + offsets_r[s]).clamp(0.08, 0.68);
            build_point_access(modes, &bank.inv_mass, bank.padded_len, r, thetas[s], 1.0)
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

pub(crate) fn build_wire_accesses(
    modes: &[CircularMembraneMode],
    bank: &ModalBank,
) -> Box<[ModalAccess]> {
    (0..SNARE_WIRE_POINTS)
        .map(|i| {
            let u = (i as f64 / (SNARE_WIRE_POINTS - 1) as f64) * 2.0 - 1.0;
            let x = 0.72 * u;
            let y = if i % 2 == 0 { 0.14 } else { -0.14 } * (1.0 - 0.5 * u * u);
            let r = x.hypot(y).clamp(0.05, 0.78);
            let theta = y.atan2(x);
            build_point_access(modes, &bank.inv_mass, bank.padded_len, r, theta, 1.0)
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

pub(crate) fn fill_wire_rad_weights(out: &mut [f64], bank: &ModalBank, rad_tilt: f64) {
    // Physical coiled steel snare strand effective modal inverse mass normalization
    // (`1 / sqrt(2.0 g) ~ 22.4`) matching `batter_rad_w`'s `1 / sqrt(m_head)` SI velocity scaling,
    // with smooth radiation curve across 1.2..13.5 kHz and steep rolloff below 18 kHz Nyquist gate.
    const INV_SQRT_WIRE_MASS: f64 = 22.36;
    for k in 0..WIRE_COIL_MODES {
        let f = bank.freq_hz[k].max(320.0);
        // Smooth snare-wire radiation across 360 Hz..9.0 kHz with natural acoustic air rolloff
        let hp_wire = (f / 360.0).powi(2) / (1.0 + (f / 360.0).powi(2));
        let band_shape =
            hp_wire * ((f / 2_200.0).powf(rad_tilt)) / (1.0 + (f / 9_000.0).powi(4));
        // Uncorrelated helical coil loop orientation breaks accidental even/odd parity
        // lock across the 12 snare wires (m_idx = i + k_ord * 12) and eliminates coherent spikes.
        let hash = (k as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(17)
            ^ ((k as u64) >> 3);
        let sign = if (hash & 1) == 0 { 1.0 } else { -1.0 };
        out[k] = sign * INV_SQRT_WIRE_MASS * band_shape;
    }
    for v in &mut out[WIRE_COIL_MODES..] {
        *v = 0.0;
    }
}

pub(crate) fn match_cavity_pairs(
    batter: &[CircularMembraneMode],
    resonant: &[CircularMembraneMode],
) -> ([usize; CAVITY_MODES], [usize; CAVITY_MODES]) {
    let mut pb = [0_usize; CAVITY_MODES];
    let mut pr = [0_usize; CAVITY_MODES];
    let mut idx = 0_usize;
    for (bk, bm) in batter.iter().enumerate() {
        if bm.m == 0 || idx >= CAVITY_MODES {
            continue;
        }
        if let Some(rk) = resonant
            .iter()
            .position(|rm| rm.m == bm.m && rm.n == bm.n && rm.is_sine == bm.is_sine)
        {
            pb[idx] = bk;
            pr[idx] = rk;
            idx += 1;
        }
    }
    (pb, pr)
}

pub(crate) fn update_head_bank(
    bank: &mut ModalBank,
    modes: &[CircularMembraneMode],
    f01_hz: f64,
    sigma0: f64,
    sigma_exp: f64,
    flex_stiff: f64,
    sr: f64,
) -> Result<(), &'static str> {
    let alpha0 = modes[0].alpha;
    for (k, m) in modes.iter().enumerate() {
        let nu = m.alpha / alpha0;
        let f = f01_hz * nu * m.split_mult * (1.0 + flex_stiff * nu * nu).sqrt();
        bank.freq_hz[k] = f.min(13_200.0);
        let mono_mult = if m.m == 0 && m.n == 1 {
            1.45
        } else if m.m == 0 {
            1.18
        } else {
            1.0
        };
        bank.sigma_s_inv[k] = (sigma0 * mono_mult * nu.powf(sigma_exp)).max(1.0);
    }
    bank.prepare(sr)
}

pub(crate) fn update_hall_fdn_in_place(
    fdn: &mut UnitaryFdnBank,
    params: &SnarePhysicalParams,
    sr: f64,
) -> Result<(), &'static str> {
    fdn.prepare(sr)?;
    for ch in 0..fdn.channels {
        let tau = fdn.lens[ch] as f64 / sr;
        fdn.gain[ch] = (-6.907_755_278_982_137 * tau / params.hall_fdn_rt60_s)
            .exp()
            .clamp(1e-6, 0.999_999_999);
    }
    fdn.lp_alpha = if params.hall_fdn_lp_hz >= 0.48 * sr {
        1.0
    } else {
        (1.0 - (-TAU * params.hall_fdn_lp_hz / sr).exp()).clamp(1e-4, 1.0)
    };
    let sr_scale = (48_000.0 / sr).sqrt();
    let head_angle = 0.0042 * sr_scale;
    let wire_angle = 0.0240 * sr_scale;
    for ch in 0..fdn.channels {
        fdn.set_port_angle(ch, if ch < 8 { head_angle } else { wire_angle });
    }
    Ok(())
}
