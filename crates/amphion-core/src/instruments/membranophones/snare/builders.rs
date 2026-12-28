//! Snare-specific physical builders (head tunings, unilateral wire bed, helical wire-coil bank,
//! impedance-matched 4-bank `SubspaceFdnCoupler` layout, and Stage-2 BPTT bundle export).

use super::assembly::{
    BATTER_MODES, HALL_FDN_CHANNELS, RESONANT_MODES, SHELL_WALL_MODES, SNARE_RADIUS_M,
    SNARE_WIRE_POINTS, STRIKE_SLOTS, SnareAssembly, WIRE_COIL_MODES,
};
use super::spec::SnarePhysicalParams;
use crate::instruments::membranophones::chassis::{
    AirLoadingLaw, HeadDampingProfile, HeadRadiationProjection, HeadTuning, HeadTuningAnchor,
    MEMBRANOPHONE_FDN_CHANNELS, MembranophoneBpttBundle, MembranophoneHallCoupler, MembraneHead,
};
use crate::instruments::membranophones::membrane_basis::{RayleighPickupSpec, build_point_access};
use crate::phs::{
    FdnMixerKind, ModalAccess, ModalBank, ModalBankSpec, ModalDiscretization,
    UnilateralBarrierBedSav,
};

/// BPTT bucket counts matching `build_snare_bptt_bundle` and `apply_params_in_place` 1-to-1.
pub(crate) const BPTT_BATTER_BUCKETS: usize = 64;
pub(crate) const BPTT_SHELL_BUCKETS: usize = SHELL_WALL_MODES;
pub(crate) const BPTT_RESONANT_BUCKETS: usize = 32;
pub(crate) const BPTT_WIRE_BUCKETS: usize = 96;

/// Inelastic steel-on-Mylar Hunt-Crossley collision loss coefficient (`s / m`):
/// sustains natural 15–90 ms ballistic snare wire sizzle bloom while still dissipating tail energy.
const WIRE_BED_CONTACT_ETA: f64 = 0.065;
/// Wet FDN radiation scale multiplier calibrated so `hall.fdn_mix ~ 0.20–0.32` yields natural
/// concert recital room presence alongside direct close-mic head + shell + wire radiation.
pub(crate) const HALL_WET_SCALE_MULT: f64 = 12.0;

/// Organic L/R alternating sticking offsets across an 80-degree arc on the player's hemisphere
/// (opposite the front/overhead concert microphone at `4.35 rad`).
pub(crate) const SNARE_STRIKE_OFFSETS: [(f64, f64); STRIKE_SLOTS] = [
    (-0.018, 0.92),
    (0.016, 2.24),
    (-0.010, 1.18),
    (0.020, 1.98),
    (-0.014, 1.38),
    (0.012, 1.58),
];

/// Builds live batter head SI tuning + single-pass finite-distance 3D Rayleigh pickup spec.
pub(crate) fn batter_tuning(
    params: &SnarePhysicalParams,
    decay_mult: f64,
    bright_shift: f64,
) -> HeadTuning {
    HeadTuning {
        f01_hz: params.batter_f01_hz,
        anchor: HeadTuningAnchor::Mode01,
        air_loading: AirLoadingLaw::Monopole { air_mass_01: 1.08 },
        sigma0_s_inv: params.batter_sigma0_s_inv * decay_mult,
        sigma_freq_exp: params.batter_sigma_freq_exp,
        mono_damp_mult: params.batter_mono_damp_mult,
        damping: HeadDampingProfile::cylindrical_shell(),
        flex_stiffness: params.batter_flex_stiffness,
        berger_scale: params.batter_berger_scale,
        strike_r_frac: params.stick_strike_radius_frac,
        pickup: RayleighPickupSpec {
            radius_m: SNARE_RADIUS_M,
            // Concert/studio overhead-close snare condenser: 13.5 cm off-axis, 12.0 cm above batter head.
            mic_r_m: 0.135,
            mic_z_m: 0.120,
            mic_theta: 4.35,
            rad_tilt: params.snare_body_rad_tilt + bright_shift,
            ref_freq_hz: params.batter_f01_hz,
            shell_shadow_hz: None,
        },
        rad_projection: HeadRadiationProjection::identity(),
    }
}

/// Builds live resonant bottom head SI tuning + finite-distance 3D Rayleigh pickup with shell shadow.
pub(crate) fn resonant_tuning(
    params: &SnarePhysicalParams,
    decay_mult: f64,
    bright_shift: f64,
) -> HeadTuning {
    let f01_res = params.batter_f01_hz * params.resonant_freq_ratio;
    HeadTuning {
        f01_hz: f01_res,
        anchor: HeadTuningAnchor::Mode01,
        air_loading: AirLoadingLaw::Monopole { air_mass_01: 1.06 },
        sigma0_s_inv: params.resonant_sigma0_s_inv * decay_mult,
        sigma_freq_exp: params.batter_sigma_freq_exp + 0.06,
        mono_damp_mult: (0.85 * params.batter_mono_damp_mult).max(0.75),
        damping: HeadDampingProfile::cylindrical_shell(),
        flex_stiffness: params.batter_flex_stiffness * 0.45,
        berger_scale: 0.0,
        strike_r_frac: 0.0,
        pickup: RayleighPickupSpec {
            radius_m: SNARE_RADIUS_M,
            // Bottom resonant head observed around the 14 cm shell depth with diffraction shadow.
            mic_r_m: 0.140,
            mic_z_m: 0.175,
            mic_theta: 3.95,
            rad_tilt: params.snare_body_rad_tilt + bright_shift,
            ref_freq_hz: f01_res,
            shell_shadow_hz: Some(343.2 / (4.0 * SNARE_RADIUS_M)),
        },
        rad_projection: HeadRadiationProjection::identity(),
    }
}

/// Lower frequency of dense helical steel wire-coil modes (`560 Hz – 16.5 kHz`).
pub(crate) const WIRE_COIL_F_MIN_HZ: f64 = 560.0;
/// Upper frequency of dense helical steel wire-coil modes (strictly below 18 kHz ultrasonic gate).
pub(crate) const WIRE_COIL_F_MAX_HZ: f64 = 16_500.0;

/// Frequency-dependent helical wire-coil damping maintaining smooth broadband snare sizzle
/// across `560 Hz – 16.5 kHz` strictly below the 18 kHz ultrasonic gate.
///
/// Low-end wire modes (`< 1.3 kHz`) experience physical contact-friction damping against the
/// resonant Mylar head to keep the `630–1600 Hz` valley smooth without boxy resonance, while upper
/// helical steel modes (`1.6–16.5 kHz`) sustain crisp natural snare shimmer.
#[inline]
pub(crate) fn wire_coil_sigma(k: usize, coil_sigma0: f64, decay_mult: f64) -> f64 {
    let u = k as f64 / (WIRE_COIL_MODES - 1) as f64;
    let f = WIRE_COIL_F_MIN_HZ * (WIRE_COIL_F_MAX_HZ / WIRE_COIL_F_MIN_HZ).powf(u);
    let low_contact_damp = 1.0 + 0.75 / (1.0 + (f / 1_250.0).powi(2));
    (coil_sigma0 * decay_mult * low_contact_damp * (1.0 + 0.22 * u)).max(12.0)
}

/// Builds 1024 dense overlapping inharmonic helical steel wire modes spanning `560 Hz – 16.5 kHz`.
pub(crate) fn build_wire_coil_bank(
    params: &SnarePhysicalParams,
    sr: f64,
) -> Result<ModalBank, &'static str> {
    let mut freqs = Vec::with_capacity(WIRE_COIL_MODES);
    let mut sigmas = Vec::with_capacity(WIRE_COIL_MODES);
    let f_min = WIRE_COIL_F_MIN_HZ;
    let f_max = WIRE_COIL_F_MAX_HZ;
    for k in 0..WIRE_COIL_MODES {
        let u = k as f64 / (WIRE_COIL_MODES - 1) as f64;
        let jitter = (((k as f64 * 1.618_033_988_75).fract()) - 0.5) * 0.008;
        let f = f_min * (f_max / f_min).powf((u + jitter).clamp(0.0, 1.0));
        freqs.push(f);
        sigmas.push(wire_coil_sigma(k, params.snare_coil_sigma0_s_inv, 1.0));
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

/// Builds the 12-point unilateral snare-wire collision bed.
pub(crate) fn build_wire_bed(params: &SnarePhysicalParams) -> UnilateralBarrierBedSav {
    let mut bed = UnilateralBarrierBedSav::new(
        SNARE_WIRE_POINTS,
        params.snare_wire_stiffness_k,
        1.35,
        WIRE_BED_CONTACT_ETA,
    );
    update_wire_bed_in_place(&mut bed, params, 1.0);
    bed
}

/// Updates wire clearance stagger, stiffness, compliant transverse strand frequencies, and
/// damping in place without allocating.
pub(crate) fn update_wire_bed_in_place(
    bed: &mut UnilateralBarrierBedSav,
    params: &SnarePhysicalParams,
    decay_mult: f64,
) {
    let base_clr = params.snare_wire_clearance_um.max(0.0) * 1.0e-6;
    let stagger = params.snare_wire_stagger_um.max(0.0) * 1.0e-6;
    for i in 0..SNARE_WIRE_POINTS {
        // Uncorrelated offset Weyl sequences across the 12 snare strands prevent strand 0 from
        // stacking (min_clearance, min_mass, min_freq, min_sigma) into a solo chatter limit cycle.
        let x = i as f64 + 0.5;
        let clr_frac = (x * 0.381_966_011).fract();
        let mass_frac = (x * 0.754_877_666 + 0.23).fract();
        let freq_frac = (x * 0.618_033_988 + 0.41).fract();
        let stiff_frac = (x * 0.543_689_013 + 0.17).fract();
        let damp_frac = (x * 0.414_213_562 + 0.31).fract();
        bed.clearance_m[i] = base_clr + clr_frac * stagger;
        bed.stiffness_k[i] = params.snare_wire_stiffness_k * (0.72 + 0.56 * stiff_frac);
        bed.damping_eta[i] = WIRE_BED_CONTACT_ETA * (0.85 + 0.30 * damp_frac);
        let mass = 1.1e-4 + 2.1e-4 * mass_frac;
        let freq = 78.0 + 272.0 * freq_frac;
        let wire_sigma = ((16.0 + 20.0 * damp_frac) * decay_mult).clamp(12.0, 95.0);
        bed.set_compliant_wire(i, mass, freq, wire_sigma);
    }
}

/// Builds 12 spatial snare-wire accesses distributed obliquely across the 20-strand ribbon width.
pub(crate) fn build_wire_accesses(resonant: &MembraneHead) -> Box<[ModalAccess]> {
    const RIBBON_ANGLE: f64 = 0.42;
    let (s_a, c_a) = RIBBON_ANGLE.sin_cos();
    (0..SNARE_WIRE_POINTS)
        .map(|i| {
            let u = (i as f64 / (SNARE_WIRE_POINTS - 1) as f64) * 2.0 - 1.0;
            let lat_frac = ((i as f64 * 0.618_033_988).fract() - 0.5) * 2.0;
            let x0 = 0.72 * u;
            let y0 = 0.17 * lat_frac * (1.0 - 0.35 * u * u);
            let x = c_a * x0 - s_a * y0;
            let y = s_a * x0 + c_a * y0;
            let r = x.hypot(y).clamp(0.06, 0.78);
            let theta = y.atan2(x);
            build_point_access(
                &resonant.modes,
                &resonant.bank.inv_mass,
                resonant.bank.padded_len,
                r,
                theta,
                1.0,
            )
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

/// Fills physical coiled-steel snare strand acoustic dipole radiation weights across `560 Hz – 16.5 kHz`.
pub(crate) fn fill_wire_rad_weights(out: &mut [f64], bank: &ModalBank, rad_tilt: f64) {
    const INV_SQRT_WIRE_MASS: f64 = 22.36;
    for k in 0..WIRE_COIL_MODES {
        let f = bank.freq_hz[k].max(420.0);
        // Physical open coiled-steel snare ribbon acoustic dipole turnover (~1.65 kHz):
        // smoothly attenuates acoustically short-circuited `630–1600 Hz` wire roar with zero
        // band-edge cliff while radiating contiguous crisp `1.6–16.5 kHz` helical steel sizzle.
        let dipole_eff = (f / 1_650.0).powi(2) / (1.0 + (f / 1_650.0).powi(2));
        let band_shape = dipole_eff * (f / 3_600.0).powf(rad_tilt);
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

/// Impedance-matched per-channel FDN wave-port angles (`rad` at 48 kHz, `room_mix = 1.0`):
/// - `ch 0..3`: batter low (`0.015 rad`) + mid/upper subspaces (`0.028 rad`) — warm concert hall body!
/// - `ch 3..5`: resonant head mid/upper subspaces (`0.024 rad`)
/// - `ch 5..8`: cylindrical wooden shell wall `340–820 Hz` subspaces (`0.032 rad`) — woody hall bloom!
/// - `ch 8..16`: broadband 1024-mode steel wire subspaces (`params.hall_wire_port_angle`) —
///   balanced cohesive snare shimmer in the hall alongside warm low-mid body!
pub(crate) fn hall_port_angles(params: &SnarePhysicalParams) -> [f64; HALL_FDN_CHANNELS] {
    let w = params.hall_wire_port_angle.clamp(0.02, 0.35);
    [
        0.0150, 0.0280, 0.0280, // Bank 0: batter head (warm low + 2 mid/upper subspaces)
        0.0240, 0.0240, // Bank 1: resonant head (2 mid/upper subspaces)
        0.0320, 0.0320, 0.0320, // Bank 2: cylindrical wooden shell wall (340–820 Hz)
        w, w, w, w, w, w, w, w, // Bank 3: broadband helical steel wire coils (560 Hz – 16.5 kHz)
    ]
}

/// Builds the 4-bank orthogonal `Fwht16` [`MembranophoneHallCoupler`] using geometry-invariant
/// nominal basis vectors (`from_params(p) == new() + apply_physical_params(p)` identically).
pub(crate) fn build_hall_coupler(
    batter: &MembraneHead,
    resonant: &MembraneHead,
    shell_wall_bank: &ModalBank,
    wire_coil_bank: &ModalBank,
    params: &SnarePhysicalParams,
    sr: f64,
) -> Result<MembranophoneHallCoupler, &'static str> {
    // Bank indices: 0 = batter, 1 = resonant, 2 = shell_wall, 3 = wire_coil.
    const CHANNEL_BANKS: [usize; MEMBRANOPHONE_FDN_CHANNELS] = [
        0, 0, 0, // batter
        1, 1, // resonant
        2, 2, 2, // shell wall
        3, 3, 3, 3, 3, 3, 3, 3, // wire coils
    ];
    let mut raw_basis: Vec<Vec<f64>> = Vec::with_capacity(HALL_FDN_CHANNELS);

    // Ch 0: Batter lowest fundamental/overtone triad `(0,1), (1,1), (2,1)`.
    let mut b0 = vec![0.0_f64; batter.bank.padded_len];
    for &(idx, w) in &[(0_usize, 1.0_f64), (1, -0.55), (2, 0.55), (3, -0.35), (4, 0.35)] {
        if idx < BATTER_MODES {
            b0[idx] = w;
        }
    }
    raw_basis.push(b0);

    // Ch 1..2: Batter strided mid/upper zero-mean subspaces (`modes 3..128`).
    for c in 0..2 {
        let mut v = vec![0.0_f64; batter.bank.padded_len];
        for (cnt, k) in (3 + c..BATTER_MODES.min(128)).step_by(2).enumerate() {
            v[k] = if cnt % 2 == 0 { 1.0 } else { -1.0 };
        }
        raw_basis.push(v);
    }

    // Ch 3..4: Resonant strided mid/upper zero-mean subspaces (`modes 1..104`).
    for c in 0..2 {
        let mut v = vec![0.0_f64; resonant.bank.padded_len];
        for (cnt, k) in (1 + c..RESONANT_MODES.min(104)).step_by(2).enumerate() {
            v[k] = if cnt % 2 == 0 { 1.0 } else { -1.0 };
        }
        raw_basis.push(v);
    }

    // Ch 5..7: Wooden cylindrical shell wall strided zero-mean subspaces (`0..40`, `340–820 Hz`).
    for c in 0..3 {
        let mut v = vec![0.0_f64; shell_wall_bank.padded_len];
        for (cnt, k) in (c..SHELL_WALL_MODES).step_by(3).enumerate() {
            v[k] = if cnt % 2 == 0 { 1.0 } else { -1.0 };
        }
        raw_basis.push(v);
    }

    // Ch 8..15: Broadband 1024-mode helical steel wire subspaces (geometry-invariant dipole shape).
    let mut nom_wire_w = vec![0.0_f64; wire_coil_bank.padded_len];
    fill_wire_rad_weights(&mut nom_wire_w, wire_coil_bank, 0.0);
    for c in 0..8 {
        let mut v = vec![0.0_f64; wire_coil_bank.padded_len];
        let mut k = c;
        while k < WIRE_COIL_MODES {
            v[k] = nom_wire_w[k];
            k += 8;
        }
        raw_basis.push(v);
    }

    let angles = hall_port_angles(params);
    let wet_scale = HALL_WET_SCALE_MULT * params.hall_fdn_mix;
    MembranophoneHallCoupler::new(
        &CHANNEL_BANKS,
        &raw_basis,
        angles,
        None,
        params.hall_fdn_rt60_s,
        params.hall_fdn_lp_hz,
        wet_scale,
        sr,
    )
}

/// Exports a real physical snare radiating body snapshot (`232` bucketed physical modes across
/// batter + resonant + wooden shell + steel wire coils plus the real 16-channel `Fwht16` FDN)
/// for Stage-2 `Stage2BodyBpttCalibrator` without any generic modal surrogate.
pub(crate) fn build_snare_bptt_bundle(
    asm: &SnareAssembly,
    params: &SnarePhysicalParams,
    sr: f64,
) -> MembranophoneBpttBundle {
    let cap = BPTT_BATTER_BUCKETS + BPTT_SHELL_BUCKETS + BPTT_RESONANT_BUCKETS + BPTT_WIRE_BUCKETS;
    let mut freq_hz = Vec::with_capacity(cap);
    let mut sigma_s_inv = Vec::with_capacity(cap);
    let mut bw_v = Vec::with_capacity(cap);
    let mut bw_h = Vec::with_capacity(cap);
    let mut rad_l = Vec::with_capacity(cap);
    let mut rad_r = Vec::with_capacity(cap);

    let dry_scale = 0.0155_f64;
    let body_b = dry_scale * 0.42;
    let body_r = -dry_scale * 0.32;
    let body_s = dry_scale * 0.52 * asm.shell_wall.rad_gain;
    let wire_s = dry_scale * 0.44 * params.snare_coil_rad_gain;

    // 1. Batter head (64 energy-isometric full-spectrum representative modes).
    let b_keep = BPTT_BATTER_BUCKETS;
    let strike_phi = &asm.batter.strike_accesses[0].phi;
    for j in 0..b_keep {
        let i0 = (j * BATTER_MODES) / b_keep;
        let i1 = (((j + 1) * BATTER_MODES) / b_keep).max(i0 + 1);
        let rep = (i0 + i1) / 2;
        let iso = ((i1 - i0) as f64).sqrt();
        freq_hz.push(asm.batter.bank.freq_hz[rep]);
        sigma_s_inv.push(asm.batter.bank.sigma_s_inv[rep]);
        bw_v.push(strike_phi[rep] * iso);
        bw_h.push(0.0);
        let f = asm.batter.bank.freq_hz[rep];
        let z_mag = asm.batter.radiation_impedance_mag(f);
        let r = asm.batter.rad_weights[rep] * z_mag * body_b * iso;
        rad_l.push(r);
        rad_r.push(r);
    }

    // 2. Wooden cylindrical shell wall (all 40 physical modes, 340–820 Hz).
    let shell_start = freq_hz.len();
    for k in 0..BPTT_SHELL_BUCKETS {
        freq_hz.push(asm.shell_wall.bank.freq_hz[k]);
        sigma_s_inv.push(asm.shell_wall.bank.sigma_s_inv[k]);
        let hk = asm.shell_wall.rim_head_modes[k];
        let rim_proxy = if hk < BATTER_MODES {
            strike_phi[hk] * params.shell_wall_rim_couple * 6.0
        } else {
            0.0
        };
        let cav_proxy = strike_phi[0] * asm.shell_wall.area_acc.phi[k].abs() * 4.0;
        bw_v.push(rim_proxy + cav_proxy);
        bw_h.push(0.0);
        let r = asm.shell_wall.rad_weights[k] * body_s;
        rad_l.push(r);
        rad_r.push(r);
    }

    // 3. Resonant bottom head (32 energy-isometric representative modes).
    let res_start = freq_hz.len();
    let r_keep = BPTT_RESONANT_BUCKETS;
    for j in 0..r_keep {
        let i0 = (j * RESONANT_MODES) / r_keep;
        let i1 = (((j + 1) * RESONANT_MODES) / r_keep).max(i0 + 1);
        let rep = (i0 + i1) / 2;
        let iso = ((i1 - i0) as f64).sqrt();
        freq_hz.push(asm.resonant.bank.freq_hz[rep]);
        sigma_s_inv.push(asm.resonant.bank.sigma_s_inv[rep]);
        let b_proxy = strike_phi[rep.min(BATTER_MODES - 1)];
        bw_v.push(b_proxy * 0.18 * iso);
        bw_h.push(asm.wire_accesses[rep % SNARE_WIRE_POINTS].phi[rep] * 0.08 * iso);
        let f = asm.resonant.bank.freq_hz[rep];
        let z_mag = asm.resonant.radiation_impedance_mag(f);
        let r = asm.resonant.rad_weights[rep] * z_mag * body_r * iso;
        rad_l.push(r);
        rad_r.push(r);
    }

    // 4. Broadband helical steel wire coils (96 energy-isometric modes spanning 560 Hz – 16.5 kHz).
    let wire_start = freq_hz.len();
    let w_keep = BPTT_WIRE_BUCKETS;
    let wire_inj = params.snare_coil_couple_angle / (SNARE_WIRE_POINTS as f64).sqrt();
    for j in 0..w_keep {
        let i0 = (j * WIRE_COIL_MODES) / w_keep;
        let i1 = (((j + 1) * WIRE_COIL_MODES) / w_keep).max(i0 + 1);
        let rep = (i0 + i1) / 2;
        let iso = ((i1 - i0) as f64).sqrt();
        freq_hz.push(asm.wire_coil_bank.freq_hz[rep]);
        sigma_s_inv.push(asm.wire_coil_bank.sigma_s_inv[rep]);
        bw_v.push(0.0);
        bw_h.push(wire_inj * iso);
        let r = asm.wire_rad_w[rep] * wire_s * iso;
        rad_l.push(r * 1.015);
        rad_r.push(r * 0.985);
    }

    // Real 16-channel Fwht16 FDN parameters mapped onto representative coupled slots.
    let fdn = asm.hall.coupler.fdn();
    let fc = fdn.channels;
    let dt = 1.0 / sr.max(1.0);
    let wet_scale = HALL_WET_SCALE_MULT * params.hall_fdn_mix * asm.hall.coupler.room_mix();
    let mut fdn_delays_s = Vec::with_capacity(fc);
    let mut fdn_phi_rad = Vec::with_capacity(fc);
    let mut fdn_gain = Vec::with_capacity(fc);
    let mut fdn_rad_l = Vec::with_capacity(fc);
    let mut fdn_rad_r = Vec::with_capacity(fc);
    for ch in 0..fc {
        fdn_delays_s.push(fdn.lens[ch] as f64 * dt);
        fdn_phi_rad.push(asm.hall.base_angles_rad[ch].max(1e-4));
        fdn_gain.push(fdn.gain[ch]);
        fdn_rad_l.push(fdn.rad_l[ch] * wet_scale);
        fdn_rad_r.push(fdn.rad_r[ch] * wet_scale);
    }
    let fdn_coupled_modes = vec![
        0, 6, 18, // batter
        res_start + 1, res_start + 8, // resonant
        shell_start + 4, shell_start + 14, shell_start + 24, // shell wall
        wire_start + 4, wire_start + 16, wire_start + 28, wire_start + 40,
        wire_start + 52, wire_start + 64, wire_start + 76, wire_start + 88, // wire coils
    ];

    MembranophoneBpttBundle {
        instrument: "snare".to_string(),
        freq_hz,
        sigma_s_inv,
        bw_v,
        bw_h,
        rad_l,
        rad_r,
        mixer_kind: FdnMixerKind::Fwht16,
        fdn_delays_s,
        fdn_phi_rad,
        fdn_gain,
        fdn_rad_l,
        fdn_rad_r,
        fdn_coupled_modes,
    }
}
