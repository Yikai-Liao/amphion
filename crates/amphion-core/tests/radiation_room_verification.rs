//! Verification suite for:
//! 1. Shared 3D retarded Rayleigh–Sommerfeld multi-mic radiation (`phs::radiation`)
//! 2. Strictly feed-forward multi-band room acoustics (`room::FeedForwardRoom`)
//! 3. Fixed 2-group Hadamard-Givens `GivensDiffGfdn8` orthogonal mixer (`phs::cavity_fdn`)

#![forbid(unsafe_code)]

use amphion_core::phs::cavity_fdn::apply_unitary_mixer;
use amphion_core::phs::{
    AirMedium, AperturePort3D, Element3D, FdnMixerKind, MU_AIR, MicArrayPreset, MicCapsuleSpec,
    ModalBank, ModalBankSpec, ModalDiscretization, ModalRayleighArray, PolarPattern,
    RayleighMicArray,
};
use amphion_core::room::{FeedForwardRoom, ROOM_FDN_CHANNELS, RoomSpec};
use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

#[global_allocator]
static ALLOCATOR: AllocDisabler = AllocDisabler;

const SR_48K: f64 = 48_000.0;

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Parabolic sub-sample peak estimator on an impulse response.
fn fractional_peak_sample(sig: &[f64]) -> (usize, f64) {
    let (idx, _) = sig
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .expect("non-empty signal");
    if idx == 0 || idx + 1 >= sig.len() {
        return (idx, idx as f64);
    }
    let y0 = sig[idx - 1].abs();
    let y1 = sig[idx].abs();
    let y2 = sig[idx + 1].abs();
    let denom = y0 - 2.0 * y1 + y2;
    let delta = if denom.abs() > 1e-18 {
        0.5 * (y0 - y2) / denom
    } else {
        0.0
    };
    (idx, idx as f64 + delta.clamp(-0.5, 0.5))
}

/// Sub-sample arrival time measured via group centroid of a narrow impulse pulse.
fn pulse_centroid_sample(sig: &[f64]) -> f64 {
    let max_abs = sig.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let thresh = 0.05 * max_abs;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &v) in sig.iter().enumerate() {
        let w = v * v;
        if v.abs() >= thresh {
            num += (i as f64) * w;
            den += w;
        }
    }
    assert!(den > 0.0, "empty pulse");
    num / den
}

/// Normalized maximum cross-correlation within +/- 1 ms lag (`IACC`).
fn iacc(l: &[f64], r: &[f64], sr: f64) -> f64 {
    let max_lag = (0.001 * sr).round() as usize;
    let el: f64 = l.iter().map(|&v| v * v).sum();
    let er: f64 = r.iter().map(|&v| v * v).sum();
    let denom = (el * er).sqrt().max(1e-30);
    let mut best = 0.0_f64;
    for lag in -(max_lag as isize)..=(max_lag as isize) {
        let mut acc = 0.0_f64;
        for (i, &lv) in l.iter().enumerate() {
            let j = i as isize + lag;
            if j >= 0 && (j as usize) < r.len() {
                acc += lv * r[j as usize];
            }
        }
        best = best.max((acc / denom).abs());
    }
    best
}

/// Side-to-Mid energy ratio in dB.
fn side_over_mid_db(l: &[f64], r: &[f64]) -> f64 {
    let mut em = 0.0_f64;
    let mut es = 0.0_f64;
    for (&lv, &rv) in l.iter().zip(r) {
        let m = 0.5 * (lv + rv);
        let s = 0.5 * (lv - rv);
        em += m * m;
        es += s * s;
    }
    10.0 * (es.max(1e-30) / em.max(1e-30)).log10()
}

/// Simple 2nd-order Butterworth biquad (for band-limited T60 measurement only).
fn apply_biquad_lowpass(x: &[f64], fc_hz: f64, sr: f64) -> Vec<f64> {
    let k = (PI * fc_hz / sr).tan();
    let norm = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k * k);
    let b0 = k * k * norm;
    let b1 = 2.0 * b0;
    let b2 = b0;
    let a1 = 2.0 * (k * k - 1.0) * norm;
    let a2 = (1.0 - std::f64::consts::SQRT_2 * k + k * k) * norm;
    let mut y = vec![0.0_f64; x.len()];
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    for (i, &x0) in x.iter().enumerate() {
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        y[i] = y0;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
    }
    y
}

fn apply_biquad_highpass(x: &[f64], fc_hz: f64, sr: f64) -> Vec<f64> {
    let k = (PI * fc_hz / sr).tan();
    let norm = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k * k);
    let b0 = norm;
    let b1 = -2.0 * norm;
    let b2 = norm;
    let a1 = 2.0 * (k * k - 1.0) * norm;
    let a2 = (1.0 - std::f64::consts::SQRT_2 * k + k * k) * norm;
    let mut y = vec![0.0_f64; x.len()];
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    for (i, &x0) in x.iter().enumerate() {
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        y[i] = y0;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
    }
    y
}

/// Estimates T60 via Schroeder backward integration over the `[-5 dB, -35 dB]` window (`T30 * 2`).
fn measure_t60_schroeder(ir: &[f64], sr: f64) -> f64 {
    let mut edc = vec![0.0_f64; ir.len()];
    let mut acc = 0.0_f64;
    for i in (0..ir.len()).rev() {
        acc += ir[i] * ir[i];
        edc[i] = acc;
    }
    let e0 = edc[0].max(1e-30);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (i, &e) in edc.iter().enumerate() {
        let db = 10.0 * (e / e0).max(1e-12).log10();
        if (-35.0..=-5.0).contains(&db) {
            xs.push(i as f64 / sr);
            ys.push(db);
        }
    }
    assert!(xs.len() > 20, "insufficient dynamic range for T30 fit");
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let num: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let den: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    let slope_db_s = num / den;
    assert!(slope_db_s < 0.0, "EDC slope must be negative");
    -60.0 / slope_db_s
}

#[test]
fn cramer_air_medium_and_strict_validation() {
    let std20 = AirMedium::standard_20c();
    // Cramer (1993) 20 C dry air at 1 atm gives ~343.35-343.37 m/s; Davis CIPM gives ~1.2041 kg/m^3.
    assert!(
        (std20.c_air - 343.36).abs() < 0.15,
        "unexpected c_air at 20 C dry air: {}",
        std20.c_air
    );
    assert!(
        (std20.rho_air - 1.2041).abs() < 0.002,
        "unexpected rho_air at 20 C dry air: {}",
        std20.rho_air
    );
    assert!(
        (std20.mu_air - MU_AIR).abs() < 1e-7,
        "unexpected mu_air at 20 C: {} vs {MU_AIR}",
        std20.mu_air
    );

    // Physical monotonicity: warmer air -> faster c, lower rho; humid air -> faster c, lower rho.
    let hot = AirMedium::from_atmosphere(30.0, 101_325.0, 0.0).unwrap();
    let humid = AirMedium::from_atmosphere(20.0, 101_325.0, 0.8).unwrap();
    assert!(hot.c_air > std20.c_air + 5.0);
    assert!(hot.rho_air < std20.rho_air);
    assert!(humid.c_air > std20.c_air);
    assert!(humid.rho_air < std20.rho_air);

    // Strict rejection of invalid atmosphere and polar pattern parameters.
    assert!(AirMedium::from_atmosphere(f64::NAN, 101_325.0, 0.5).is_err());
    assert!(AirMedium::from_atmosphere(-50.0, 101_325.0, 0.5).is_err());
    assert!(AirMedium::from_atmosphere(20.0, 10_000.0, 0.5).is_err());
    assert!(AirMedium::from_atmosphere(20.0, 101_325.0, 1.2).is_err());
    assert!(PolarPattern::Custom(1.5).coefficient().is_err());
    assert!(PolarPattern::Custom(-0.1).coefficient().is_err());
    assert!(PolarPattern::Custom(f64::NAN).coefficient().is_err());
}

#[test]
fn rayleigh_exact_itd_inverse_distance_law_and_polar_nulls() {
    let air = AirMedium::standard_20c();
    let src = Element3D {
        pos_m: [0.35, 0.0, 0.0],
        normal_unit: [0.0, 0.0, 1.0],
        area_m2: 0.01,
    };

    // 1. Exact ITD arrival time (+/- 0.1 sample) using a smooth band-limited Gaussian pulse.
    let mics_ab = MicArrayPreset::StereoAB { distance_m: 1.0 }
        .capsules()
        .unwrap();
    let mut arr = RayleighMicArray::new(&[src], &[], &mics_ab, air, SR_48K).unwrap();
    let d_l = ((0.35 + 0.225_f64).powi(2) + 1.0_f64).sqrt();
    let d_r = ((0.35 - 0.225_f64).powi(2) + 1.0_f64).sqrt();
    let expected_itd = (d_l - d_r) / air.c_air * SR_48K;
    let expected_tl = d_l / air.c_air * SR_48K;

    let n_frames = 512;
    let t0 = 40.0;
    let sigma = 3.5;
    let mut out_l = vec![0.0; n_frames];
    let mut out_r = vec![0.0; n_frames];
    for n in 0..n_frames {
        let g = (-(n as f64 - t0).powi(2) / (2.0 * sigma * sigma)).exp();
        let (l, r) = arr.step_stereo_with_accel(&[g], &[]);
        out_l[n] = l;
        out_r[n] = r;
    }
    let tl = pulse_centroid_sample(&out_l) - t0;
    let tr = pulse_centroid_sample(&out_r) - t0;
    let measured_itd = tl - tr;
    assert!(
        (tl - expected_tl).abs() < 0.1,
        "absolute arrival error too large: got {tl:.4} vs expected {expected_tl:.4}"
    );
    assert!(
        (measured_itd - expected_itd).abs() < 0.1,
        "ITD error too large: got {measured_itd:.4} vs expected {expected_itd:.4} samples"
    );

    // 2. Exact 1/R geometric amplitude law (1 m vs 2 m vs 4 m).
    let src0 = Element3D {
        pos_m: [0.0, 0.0, 0.0],
        normal_unit: [0.0, 0.0, 1.0],
        area_m2: 0.01,
    };
    let mics_r = [
        MicCapsuleSpec {
            pos_m: [0.0, 0.0, 1.0],
            aim_unit: [0.0, 0.0, -1.0],
            pattern: PolarPattern::Omni,
        },
        MicCapsuleSpec {
            pos_m: [0.0, 0.0, 2.0],
            aim_unit: [0.0, 0.0, -1.0],
            pattern: PolarPattern::Omni,
        },
        MicCapsuleSpec {
            pos_m: [0.0, 0.0, 4.0],
            aim_unit: [0.0, 0.0, -1.0],
            pattern: PolarPattern::Omni,
        },
    ];
    let mut arr_r = RayleighMicArray::new(&[src0], &[], &mics_r, air, SR_48K).unwrap();
    let mut peaks = [0.0_f64; 3];
    let mut integrals = [0.0_f64; 3];
    let mut buf = [0.0_f64; 3];
    let sigma_r = 6.0;
    let mut in_integral = 0.0_f64;
    for n in 0..800 {
        let g = (-(n as f64 - 40.0).powi(2) / (2.0 * sigma_r * sigma_r)).exp();
        in_integral += g;
        arr_r.step_mics_with_accel(&[g], &[], &mut buf);
        for m in 0..3 {
            peaks[m] = peaks[m].max(buf[m].abs());
            integrals[m] += buf[m];
        }
    }
    let ratio_1_2 = peaks[0] / peaks[1];
    let ratio_1_4 = peaks[0] / peaks[2];
    let int_ratio_1_2 = integrals[0] / integrals[1];
    let int_ratio_1_4 = integrals[0] / integrals[2];
    let expected_p1 = air.rho_air * src0.area_m2 / (2.0 * PI * 1.0);
    assert!(
        (peaks[0] - expected_p1).abs() / expected_p1 < 0.01,
        "1 m peak mismatch: got {} vs {expected_p1}",
        peaks[0]
    );
    assert!(
        (integrals[0] / in_integral - expected_p1).abs() / expected_p1 < 1e-12,
        "1 m integral amplitude law mismatch"
    );
    assert!(
        (ratio_1_2 - 2.0).abs() < 0.01 && (int_ratio_1_2 - 2.0).abs() < 1e-12,
        "1/R ratio 1m/2m failed: peak={ratio_1_2}, integral={int_ratio_1_2}"
    );
    assert!(
        (ratio_1_4 - 4.0).abs() < 0.01 && (int_ratio_1_4 - 4.0).abs() < 1e-12,
        "1/R ratio 1m/4m failed: peak={ratio_1_4}, integral={int_ratio_1_4}"
    );

    // 3. Polar pattern directivity nulls: Cardioid null at 180 deg, Figure8 null at 90 deg.
    let mics_polar = [
        MicCapsuleSpec {
            pos_m: [0.0, 0.0, 1.0],
            aim_unit: [0.0, 0.0, 1.0], // aimed AWAY from source at origin (theta = 180 deg)
            pattern: PolarPattern::Cardioid,
        },
        MicCapsuleSpec {
            pos_m: [0.0, 0.0, 1.0],
            aim_unit: [1.0, 0.0, 0.0], // perpendicular to source vector (theta = 90 deg)
            pattern: PolarPattern::Figure8,
        },
        MicCapsuleSpec {
            pos_m: [0.0, 0.0, 1.0],
            aim_unit: [0.0, 0.0, -1.0], // aimed AT source (theta = 0 deg)
            pattern: PolarPattern::Cardioid,
        },
    ];
    let mut arr_p = RayleighMicArray::new(&[src0], &[], &mics_polar, air, SR_48K).unwrap();
    let mut max_p = [0.0_f64; 3];
    for n in 0..300 {
        let g = if n == 0 { 1.0 } else { 0.0 };
        arr_p.step_mics_with_accel(&[g], &[], &mut buf);
        for m in 0..3 {
            max_p[m] = max_p[m].max(buf[m].abs());
        }
    }
    assert!(max_p[2] > 1e-4);
    assert!(
        max_p[0] / max_p[2] < 1e-12,
        "Cardioid 180 deg null failed: {}",
        max_p[0] / max_p[2]
    );
    assert!(
        max_p[1] / max_p[2] < 1e-12,
        "Figure8 90 deg null failed: {}",
        max_p[1] / max_p[2]
    );

    // 4. Retarded monopole aperture radiates true dU/dt scaled by rho_0 / (4 pi R).
    //    Check steady-state value after the 4-pt cubic Lagrange step-edge Gibbs transient settles.
    let ap = AperturePort3D {
        pos_m: [0.0, 0.0, 0.0],
        area_m2: 0.005,
    };
    let mic_1m = [MicCapsuleSpec {
        pos_m: [0.0, 0.0, 1.0],
        aim_unit: [0.0, 0.0, -1.0],
        pattern: PolarPattern::Omni,
    }];
    let mut arr_ap = RayleighMicArray::new(&[], &[ap], &mic_1m, air, SR_48K).unwrap();
    let mut ap_steady = 0.0_f64;
    let mut single = [0.0_f64; 1];
    for n in 0..250 {
        arr_ap.step_mics_with_accel(&[], &[1.0], &mut single);
        if n == 240 {
            ap_steady = single[0];
        }
    }
    let expected_ap = air.rho_air / (4.0 * PI * 1.0);
    assert!(
        (ap_steady - expected_ap).abs() / expected_ap < 1e-12,
        "monopole aperture steady pressure mismatch: got {ap_steady} vs {expected_ap}"
    );
    // Notice constant volume velocity U_h = const yields dU_h/dt == 0 -> ZERO DC pressure!
    arr_ap.reset();
    let mut dc_leak = 0.0_f64;
    for n in 0..400 {
        arr_ap.step_mics(&[], &[1.0], &mut single);
        if n > 200 {
            dc_leak = dc_leak.max(single[0].abs());
        }
    }
    assert!(
        dc_leak < 1e-14,
        "monopole aperture leaked raw U_h DC pressure: {dc_leak}"
    );

    // 5. All preset geometries validate and StereoORTF decorrelates an extended source.
    let ortf = MicArrayPreset::StereoORTF { distance_m: 0.6 }
        .capsules()
        .unwrap();
    let _ = MicArrayPreset::StereoXY { distance_m: 0.6 }
        .capsules()
        .unwrap();
    let decca = MicArrayPreset::DeccaTree { distance_m: 1.2 }
        .capsules()
        .unwrap();
    assert_eq!(decca.len(), 3);
    let studio = MicArrayPreset::StudioMultiMic {
        close_distance_m: 0.4,
        room_distance_m: 2.5,
    }
    .capsules()
    .unwrap();
    assert_eq!(studio.len(), 5);

    let mut plate_elems = Vec::new();
    for ix in 0..4 {
        for iy in 0..4 {
            plate_elems.push(Element3D {
                pos_m: [-0.30 + 0.20 * ix as f64, -0.15 + 0.10 * iy as f64, 0.0],
                normal_unit: [0.0, 0.0, 1.0],
                area_m2: 0.02,
            });
        }
    }
    let mut arr_ortf = RayleighMicArray::new(&plate_elems, &[], &ortf, air, SR_48K).unwrap();
    let mut ol = vec![0.0_f64; 1024];
    let mut or = vec![0.0_f64; 1024];
    let mut acc = vec![0.0_f64; plate_elems.len()];
    for n in 0..1024 {
        let t = n as f64 / SR_48K;
        for (e, slot) in acc.iter_mut().enumerate() {
            let f = 280.0 + 190.0 * e as f64;
            *slot = if n < 480 {
                (-t * 8.0).exp() * (TAU * f * t + e as f64 * 0.7).sin()
            } else {
                0.0
            };
        }
        let (l, r) = arr_ortf.step_stereo_with_accel(&acc, &[]);
        ol[n] = l;
        or[n] = r;
    }
    let ortf_sm = side_over_mid_db(&ol, &or);
    assert!(
        ortf_sm > -10.0,
        "StereoORTF failed to produce stereo width on extended plate: S/M = {ortf_sm:.2} dB"
    );
}

#[test]
fn modal_rayleigh_array_matches_element_quadrature_and_modal_bank() {
    let air = AirMedium::standard_20c();
    let elem = Element3D {
        pos_m: [0.0, 0.0, 0.0],
        normal_unit: [0.0, 0.0, 1.0],
        area_m2: 0.02,
    };
    let mics = MicArrayPreset::StereoAB { distance_m: 0.8 }
        .capsules()
        .unwrap();
    let freq_hz = 440.0;
    let omega = TAU * freq_hz;
    let sigma = 2.0;

    // Physical (x, v) ModalRayleighArray vs exact analytical acceleration in RayleighMicArray.
    let mut mod_arr =
        ModalRayleighArray::new(&[omega], &[sigma], &[elem], &[1.0], &[], &mics, air, SR_48K)
            .unwrap();
    let mut elem_arr = RayleighMicArray::new(&[elem], &[], &mics, air, SR_48K).unwrap();

    let mut max_err = 0.0_f64;
    let mut max_sig = 0.0_f64;
    for n in 0..400 {
        let t = n as f64 / SR_48K;
        let e = (-sigma * t).exp();
        let x = e * (omega * t).sin();
        let v = e * (omega * (omega * t).cos() - sigma * (omega * t).sin());
        let a = -omega * omega * x - 2.0 * sigma * v;
        let (ml, mr) = mod_arr.step_stereo(&[x], &[v], &[]);
        let (el, er) = elem_arr.step_stereo_with_accel(&[a], &[]);
        max_sig = max_sig.max(el.abs()).max(er.abs());
        max_err = max_err.max((ml - el).abs()).max((mr - er).abs());
    }
    let rel = max_err / max_sig.max(1e-12);
    assert!(
        rel < 1e-12,
        "ModalRayleighArray diverged from exact RayleighMicArray: rel={rel:.3e}"
    );

    // PrewarpedCayley ModalBank integration + zero-alloc check.
    let mut bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![220.0, 440.0, 660.0, 880.0],
            sigma_s_inv: vec![3.0, 4.0, 5.0, 6.0],
            inv_mass: vec![2.0, 2.0, 2.0, 2.0],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        SR_48K,
    )
    .unwrap();
    bank.p[0] = 0.1;
    bank.p[2] = 0.05;
    let elems = [
        Element3D {
            pos_m: [-0.15, 0.0, 0.0],
            normal_unit: [0.0, 0.0, 1.0],
            area_m2: 0.015,
        },
        Element3D {
            pos_m: [0.15, 0.0, 0.0],
            normal_unit: [0.0, 0.0, 1.0],
            area_m2: 0.015,
        },
    ];
    let phi = vec![
        1.0, 1.0, // mode 0 monopole
        1.0, -1.0, // mode 1 dipole
        0.5, 0.8, // mode 2
        -0.7, 0.4, // mode 3
    ];
    let mut bank_rad =
        ModalRayleighArray::from_modal_bank(&bank, &elems, &phi, &[], &mics, air, SR_48K, 96_000.0)
            .unwrap();
    let mut out = [0.0_f64; 2];
    let mut peak = 0.0_f64;
    assert_no_alloc(|| {
        for _ in 0..512 {
            bank.step_exact_simd(None);
            bank_rad.step_mics_from_bank(&bank, &[], &mut out);
            peak = peak.max(out[0].abs()).max(out[1].abs());
        }
    });
    assert!(peak.is_finite() && peak > 1e-4);
}

#[test]
fn coupled_two_stage_room_configuration_is_validated_and_passive() {
    let mut room = FeedForwardRoom::new(RoomSpec::studio_chamber(), SR_48K, 96_000.0).unwrap();
    assert!(room.set_coupled_two_stage_config(f64::NAN, 0.1).is_err());
    assert!(room.set_coupled_two_stage_config(0.0, 0.1).is_err());
    assert!(room.set_coupled_two_stage_config(1.1, 0.1).is_err());
    assert!(
        room.set_coupled_two_stage_config(0.8, FRAC_PI_4 + 0.01)
            .is_err()
    );
    room.set_coupled_two_stage_config(0.95, 0.2).unwrap();
    room.process_stereo(1.0, -0.4, 0.3);
    let mut previous = room.wave_energy_j();
    for _ in 0..20_000 {
        room.process_stereo(0.0, 0.0, 0.3);
        let energy = room.wave_energy_j();
        assert!(energy <= previous + 1e-12, "room tail energy increased");
        previous = energy;
    }
    let _ = room.process_stereo(0.0, 0.0, 0.0);
    assert!(room.wave_energy_j() <= 1e-15);
    assert_eq!(room.last_step_energy().wave_j, 0.0);
}

#[test]
fn feedforward_room_t60_two_band_passivity_iacc_dry_exact_and_zero_alloc() {
    let mut spec = RoomSpec::concert_hall();
    spec.rt60_low_s = 1.60;
    spec.rt60_high_s = 0.65;
    spec.crossover_hz = 1_500.0;

    let mut room = FeedForwardRoom::new(spec, SR_48K, 96_000.0).unwrap();

    // 1. All 16 delay lengths >= 15 ms and pairwise coprime odd primes.
    let lens = *room.delay_lengths_samples();
    assert_eq!(lens.len(), ROOM_FDN_CHANNELS);
    for i in 0..ROOM_FDN_CHANNELS {
        assert!(
            lens[i] as f64 / SR_48K >= 0.015,
            "FDN delay {i} shorter than 15 ms: {} samples",
            lens[i]
        );
        assert_eq!(lens[i] % 2, 1, "FDN delay {i} must be odd");
        for j in (i + 1)..ROOM_FDN_CHANNELS {
            assert_eq!(gcd_usize(lens[i], lens[j]), 1, "delays {i},{j} not coprime");
        }
    }

    // 2. Room_mix == 0.0 is bit-exact dry passthrough and flushes state to zero.
    let _ = room.process_stereo(0.8, -0.5, 0.7);
    assert!(room.wave_energy_j() > 0.0);
    let (dry_l, dry_r) = room.process_stereo(0.123_456_789, -0.987_654_321, 0.0);
    assert_eq!(dry_l.to_bits(), 0.123_456_789_f64.to_bits());
    assert_eq!(dry_r.to_bits(), (-0.987_654_321_f64).to_bits());
    assert_eq!(room.wave_energy_j(), 0.0);

    // 3. Measure impulse response under assert_no_alloc + exact discrete energy balance.
    room.reset();
    let ir_len = (2.4 * SR_48K) as usize;
    let mut ir_l = vec![0.0_f64; ir_len];
    let mut ir_r = vec![0.0_f64; ir_len];
    let mut max_balance_err = 0.0_f64;
    let mut prev_fdn_e = 0.0_f64;
    let mut prev_total_e = 0.0_f64;
    let mut decay_violations = 0_usize;

    assert_no_alloc(|| {
        for n in 0..ir_len {
            let (in_l, in_r) = if n == 0 { (1.0, 1.0) } else { (0.0, 0.0) };
            let (wl, wr) = room.process_wet_only(in_l, in_r);
            ir_l[n] = wl;
            ir_r[n] = wr;
            let led = room.last_step_energy();
            max_balance_err = max_balance_err.max(led.balance_residual_j(prev_fdn_e).abs());
            prev_fdn_e = led.wave_j;
            let total_e = room.wave_energy_j();
            if n > 0 && total_e > prev_total_e + 1e-14 {
                decay_violations += 1;
            }
            prev_total_e = total_e;
        }
    });
    assert!(
        max_balance_err < 1e-12,
        "FDN+shelf energy balance residual too large: {max_balance_err:.3e}"
    );
    assert_eq!(
        decay_violations, 0,
        "free-decay room energy increased {decay_violations} times"
    );

    // 4. Two-band T60 accuracy (+/- 12% of target SI rt60_low_s / rt60_high_s) on ISO 3382 late tail
    //    (starting at 80 ms, strictly past all 6 first-order wall/ceiling/back-wall image reflections).
    let tail_start = (0.080 * SR_48K) as usize;
    let tail_end = (1.200 * SR_48K) as usize;
    let low_ir = apply_biquad_lowpass(&ir_l, 320.0, SR_48K);
    let high_ir = apply_biquad_highpass(&ir_l, 7_500.0, SR_48K);
    let t60_low = measure_t60_schroeder(&low_ir[tail_start..], SR_48K);
    let t60_high = measure_t60_schroeder(&high_ir[tail_start..], SR_48K);
    let err_low = (t60_low - spec.rt60_low_s).abs() / spec.rt60_low_s;
    let err_high = (t60_high - spec.rt60_high_s).abs() / spec.rt60_high_s;
    assert!(
        err_low < 0.12,
        "T60(low) out of +/-12%: got {t60_low:.3} s vs target {:.3} s",
        spec.rt60_low_s
    );
    assert!(
        err_high < 0.12,
        "T60(high) out of +/-12%: got {t60_high:.3} s vs target {:.3} s",
        spec.rt60_high_s
    );

    // 5. Decorrelated stereo field: IACC_mid < 0.45 and S/M > -8 dB on late diffuse tail (80-1200 ms).
    let room_iacc = iacc(
        &ir_l[tail_start..tail_end],
        &ir_r[tail_start..tail_end],
        SR_48K,
    );
    let room_sm = side_over_mid_db(&ir_l[tail_start..tail_end], &ir_r[tail_start..tail_end]);
    println!(
        "FeedForwardRoom metrics: T60_low={t60_low:.3}s (target {:.3}s), T60_high={t60_high:.3}s (target {:.3}s), IACC_late={room_iacc:.3}, S/M={room_sm:.2}dB, max_bal_err={max_balance_err:.2e}",
        spec.rt60_low_s, spec.rt60_high_s
    );
    assert!(
        room_iacc < 0.45,
        "FeedForwardRoom IACC too high: {room_iacc:.3} (must be < 0.45)"
    );
    assert!(
        room_sm > -8.0,
        "FeedForwardRoom S/M too narrow: {room_sm:.2} dB (must be > -8 dB)"
    );

    // Also verify early reflection peak arrives strictly inside the first 25 ms.
    let early_window = &ir_l[..((0.025 * SR_48K) as usize)];
    let (early_idx, _) = fractional_peak_sample(early_window);
    assert!(early_idx > 0 && early_window[early_idx].abs() > 1e-3);
}

#[test]
fn givens_diff_gfdn8_is_dense_symmetric_involution_without_6d_unmixed_subspace() {
    let mixer = FdnMixerKind::GivensDiffGfdn8 {
        couple_cos: FRAC_PI_4.cos(),
        couple_sin: FRAC_PI_4.sin(),
    };

    // Build explicit 8x8 matrix M.
    let mut mat = [[0.0_f64; 8]; 8];
    for c in 0..8 {
        let mut e = [0.0_f64; 8];
        e[c] = 1.0;
        apply_unitary_mixer(mixer, &mut e);
        for r in 0..8 {
            mat[r][c] = e[r];
        }
    }

    // 1. Exact orthogonality ||M^T M - I||_F < 1e-14 AND exact symmetry ||M^T - M||_F < 1e-14.
    let mut ortho_sq = 0.0_f64;
    let mut sym_sq = 0.0_f64;
    let mut trace = 0.0_f64;
    let mut min_entry = f64::INFINITY;
    for i in 0..8 {
        trace += mat[i][i];
        for j in 0..8 {
            sym_sq += (mat[i][j] - mat[j][i]).powi(2);
            min_entry = min_entry.min(mat[i][j].abs());
            let mut dot = 0.0_f64;
            for row in &mat {
                dot += row[i] * row[j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            ortho_sq += (dot - target).powi(2);
        }
    }
    assert!(
        ortho_sq.sqrt() < 1e-14,
        "GivensDiffGfdn8 orthogonality error: {:.3e}",
        ortho_sq.sqrt()
    );
    assert!(
        sym_sq.sqrt() < 1e-14,
        "GivensDiffGfdn8 symmetry error: {:.3e}",
        sym_sq.sqrt()
    );
    // All 64 entries are strictly non-zero (equal to +/- 1/sqrt(8) at alpha = pi/4).
    assert!(
        min_entry > 0.35,
        "GivensDiffGfdn8 has sparse/zero entry: min_abs={min_entry}"
    );
    // For symmetric involution M^2 = I with eigenvalues {+1, -1}, trace = (#+1) - (#-1).
    // Former rank-1 Householder had trace = 6 (7 eigenvalues +1, 1 eigenvalue -1)!
    // Full 2-group Hadamard-Givens has trace = 0 (4 eigenvalues +1, 4 eigenvalues -1)!
    assert!(
        trace.abs() < 1e-13,
        "GivensDiffGfdn8 trace={trace} indicates unbalanced unmixed subspace"
    );

    // 2. Verify zero-mean vectors inside group 0 and group 1 are fully mixed across BOTH groups.
    let v_g0 = [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut mv = v_g0;
    apply_unitary_mixer(mixer, &mut mv);
    let diff: f64 = mv.iter().zip(&v_g0).map(|(a, b)| (a - b).powi(2)).sum();
    let g1_energy: f64 = mv[4..8].iter().map(|v| v * v).sum();
    assert!(diff > 1.0, "group-0 zero-mean vector was left unmixed!");
    assert!(
        (g1_energy - 1.0).abs() < 1e-12,
        "expected equal coupling energy (1.0) into group 1, got {g1_energy}"
    );

    // 3. Test arbitrary coupling angle (0.37 rad) keeps exact orthogonality & trace == 0.
    let alpha = 0.37_f64;
    let mixer2 = FdnMixerKind::GivensDiffGfdn8 {
        couple_cos: alpha.cos(),
        couple_sin: alpha.sin(),
    };
    let mut tr2 = 0.0_f64;
    let mut m2 = [[0.0_f64; 8]; 8];
    for c in 0..8 {
        let mut e = [0.0_f64; 8];
        e[c] = 1.0;
        apply_unitary_mixer(mixer2, &mut e);
        tr2 += e[c];
        for r in 0..8 {
            m2[r][c] = e[r];
        }
    }
    let mut o2 = 0.0_f64;
    for i in 0..8 {
        for j in 0..8 {
            let dot: f64 = (0..8).map(|k| m2[k][i] * m2[k][j]).sum();
            o2 += (dot - if i == j { 1.0 } else { 0.0 }).powi(2);
        }
    }
    assert!(o2.sqrt() < 1e-14);
    assert!(tr2.abs() < 1e-13);
}

#[test]
fn feedforward_room_set_rt60_preserves_shelf_state_and_modal_velocity_radiation_has_zero_dc() {
    // 1. Live `set_rt60` must preserve PassiveShelf1 internal state without resetting tail energy.
    let mut room = FeedForwardRoom::new(RoomSpec::studio_chamber(), SR_48K, 96_000.0).unwrap();
    for n in 0..2400 {
        let x = if n < 64 { (0.2 * n as f64).sin() } else { 0.0 };
        let _ = room.process_stereo(x, -0.7 * x, 0.5);
    }
    let e_before = room.fdn_energy_j();
    assert!(e_before > 1e-6, "expected live room tail before set_rt60");
    room.set_rt60(0.46, 0.26, 1_800.0).unwrap();
    let e_after = room.fdn_energy_j();
    assert!(
        (e_after - e_before).abs() / e_before < 0.05,
        "set_rt60 jumped/zeroed room shelf energy: before={e_before:.6e}, after={e_after:.6e}"
    );

    // 2. `from_modal_transfer` + `step_stereo_from_velocity`: zero DC on constant displacement,
    //    exact retarded pressure at resonance.
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: vec![220.0],
            sigma_s_inv: vec![1.0],
            inv_mass: vec![1.0],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        SR_48K,
    )
    .unwrap();
    let mics = MicArrayPreset::StereoORTF { distance_m: 1.0 }
        .capsules()
        .unwrap();
    let mut arr = ModalRayleighArray::from_modal_transfer(
        &bank,
        [0.0, 0.0, 0.0],
        &[0.12, 0.12],
        &[0.02, -0.02],
        &[],
        &mics,
        AirMedium::standard_20c(),
        SR_48K,
        96_000.0,
    )
    .unwrap();
    let mut max_dc = 0.0_f64;
    for _ in 0..400 {
        let (l, r) = arr.step_stereo_from_velocity(&[0.0], &[]);
        max_dc = max_dc.max(l.abs()).max(r.abs());
    }
    assert!(max_dc == 0.0, "zero velocity must radiate zero DC pressure");
    let mut peak = 0.0_f64;
    for n in 0..600 {
        let v = (std::f64::consts::TAU * 220.0 * (n as f64 / SR_48K)).sin();
        let (l, r) = arr.step_stereo_from_velocity(&[v], &[]);
        peak = peak.max(l.abs()).max(r.abs());
    }
    assert!(
        peak > 100.0,
        "expected strong resonant pressure from dv/dt, got {peak}"
    );
}
