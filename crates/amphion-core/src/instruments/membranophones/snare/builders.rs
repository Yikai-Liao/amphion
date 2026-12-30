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
/// delivers explosive 0-25 ms snare snap while suppressing loose 40-120 ms bounce chatter.
const WIRE_BED_CONTACT_ETA: f64 = 0.14;
/// Wet FDN radiation scale multiplier calibrated so `hall.fdn_mix ~ 0.10–0.28` yields natural
/// concert recital room presence alongside direct close-mic head + shell + wire radiation.
pub(crate) const HALL_WET_SCALE_MULT: f64 = 12.0;
/// Shared close-mic radiation mix weights kept strictly identical between `step.rs` and BPTT export.
pub(crate) const DRY_RAD_SCALE: f64 = 0.0155;
pub(crate) const BODY_BATTER_WEIGHT: f64 = 0.40;
pub(crate) const BODY_RESONANT_WEIGHT: f64 = -0.32;
pub(crate) const BODY_SHELL_WEIGHT: f64 = 0.98;
pub(crate) const WIRE_RAD_WEIGHT: f64 = 0.44;

/// Organic L/R alternating sticking offsets across a 63° concert percussionist sticking arc
/// (`1.86..2.96 rad`, strictly `>= 37°` clear of the `1.21 rad` antipodal caustic and `>= 80°`
/// from the `4.35 rad` condenser mic, avoiding the `2.40–2.68 rad` destructive mic cancellation
/// zone) with tight `±0.005` (`±0.9 mm`) radial precision so every stroke delivers uniform impact
/// weight and crest factor while averaging modal standing-wave peaks.
pub(crate) const SNARE_STRIKE_OFFSETS: [(f64, f64); STRIKE_SLOTS] = [
    (-0.005, 1.86),
    (0.005, 2.84),
    (0.004, 2.12),
    (-0.004, 2.96),
    (-0.005, 2.24),
    (0.005, 1.98),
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
        damping: HeadDampingProfile::cylindrical_shell().with_kv_loss_tangent(0.058),
        flex_stiffness: params.batter_flex_stiffness,
        berger_scale: params.batter_berger_scale,
        strike_r_frac: params.stick_strike_radius_frac,
        pickup: RayleighPickupSpec {
            radius_m: SNARE_RADIUS_M,
            // Close concert/studio top snare condenser: 13.0 cm off-axis, 10.5 cm above batter head.
            mic_r_m: 0.130,
            mic_z_m: 0.105,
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
        damping: HeadDampingProfile::cylindrical_shell().with_kv_loss_tangent(0.058),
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
///
/// Continuous broadband helical wire modes from `560 Hz` up to `16.5 kHz` paired with physical
/// coiled-steel acoustic dipole radiation (`WIRE_DIPOLE_HZ = 1.35 kHz`) deliver cohesive,
/// non-comb concert snare body+crack with zero artificial spectral valley around `1.0–1.5 kHz`.
pub(crate) const WIRE_COIL_F_MIN_HZ: f64 = 560.0;
/// Upper frequency of dense helical steel wire-coil modes (strictly below 18 kHz ultrasonic gate).
pub(crate) const WIRE_COIL_F_MAX_HZ: f64 = 16_500.0;

/// Frequency-dependent helical wire-coil damping maintaining tight, glued concert snare snap
/// and full 10-60 ms wire-body bloom across `560 Hz – 16.5 kHz` strictly below the 18 kHz gate.
#[inline]
pub(crate) fn wire_coil_sigma(f_hz: f64, coil_sigma0: f64, decay_mult: f64) -> f64 {
    let f = f_hz.clamp(WIRE_COIL_F_MIN_HZ, WIRE_COIL_F_MAX_HZ);
    let u = ((f / WIRE_COIL_F_MIN_HZ).ln() / (WIRE_COIL_F_MAX_HZ / WIRE_COIL_F_MIN_HZ).ln())
        .clamp(0.0, 1.0);
    let low_contact_damp = 1.0 + 1.35 / (1.0 + (f / 1_320.0).powi(2));
    let hf_air_damp = 1.0 + 0.95 * u * u;
    (coil_sigma0 * decay_mult * low_contact_damp * hf_air_damp).max(12.0)
}

/// Builds 1024 dense overlapping inharmonic helical steel wire modes spanning `560 Hz – 16.5 kHz`,
/// partitioned into `SNARE_WIRE_POINTS` contiguous full-spectrum strand blocks for SIMD subspace
/// Givens coupling.
pub(crate) fn build_wire_coil_bank(
    params: &SnarePhysicalParams,
    sr: f64,
) -> Result<(ModalBank, [usize; SNARE_WIRE_POINTS + 1]), &'static str> {
    let mut freqs = Vec::with_capacity(WIRE_COIL_MODES);
    let mut sigmas = Vec::with_capacity(WIRE_COIL_MODES);
    let mut offsets = [0_usize; SNARE_WIRE_POINTS + 1];
    let f_min = WIRE_COIL_F_MIN_HZ;
    let f_max = WIRE_COIL_F_MAX_HZ;
    let base_per = WIRE_COIL_MODES / SNARE_WIRE_POINTS;
    let rem = WIRE_COIL_MODES % SNARE_WIRE_POINTS;
    let mut cursor = 0_usize;
    for (strand, slot_off) in offsets.iter_mut().enumerate().take(SNARE_WIRE_POINTS) {
        *slot_off = cursor;
        let count = base_per + usize::from(strand < rem);
        for j in 0..count {
            let k_global = j * SNARE_WIRE_POINTS + strand;
            let u = k_global as f64 / (WIRE_COIL_MODES - 1) as f64;
            let jitter = (((k_global as f64 * 1.618_033_988_75).fract()) - 0.5) * 0.008;
            let f = f_min * (f_max / f_min).powf((u + jitter).clamp(0.0, 1.0));
            freqs.push(f);
            sigmas.push(wire_coil_sigma(f, params.snare_coil_sigma0_s_inv, 1.0));
        }
        cursor += count;
    }
    offsets[SNARE_WIRE_POINTS] = cursor;
    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz: freqs,
            sigma_s_inv: sigmas,
            inv_mass: vec![1.0; WIRE_COIL_MODES],
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr,
    )?;
    Ok((bank, offsets))
}

/// Fills unit-norm (`||u_i||_2 == 1` over active non-culled modes) orthogonal subspace coupling
/// vectors for each strand's contiguous helical wire-coil slice allocation-free.
pub(crate) fn fill_wire_subspace_vectors(
    out_u: &mut [f64],
    strand_active: &mut [bool; SNARE_WIRE_POINTS],
    bank: &ModalBank,
    offsets: &[usize; SNARE_WIRE_POINTS + 1],
) {
    out_u.fill(0.0);
    for strand in 0..SNARE_WIRE_POINTS {
        let s0 = offsets[strand];
        let s1 = offsets[strand + 1].min(WIRE_COIL_MODES).min(out_u.len());
        let mut norm2 = 0.0_f64;
        for k in s0..s1 {
            if bank.omega_prewarped[k] <= 0.0 {
                continue;
            }
            let f = bank.freq_hz[k].max(WIRE_COIL_F_MIN_HZ);
            // Smooth broadband coiled-steel helical driving-point mobility across 560 Hz - 14.5 kHz:
            // gentle flexural-inertia compensation plus broad helical coupling around 2.05 kHz
            // balances 1.6-2.5 kHz snare crack with silky 6-14 kHz wire air without valley dips.
            let lp_coil = 1.0 / (1.0 + (f / 14_500.0).powi(4)).sqrt();
            let crack_mobility = 1.0 + 0.85 / (1.0 + ((f / 2_150.0).ln() / 0.38).powi(2));
            let adm = (f / 2_000.0).powf(0.36) * crack_mobility * lp_coil;
            let hash = ((k as u64).wrapping_mul(0x517c_c1b7_2722_0a95)).rotate_left(13)
                ^ ((strand as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let sgn = if (hash & 1) == 0 { 1.0 } else { -1.0 };
            let w = sgn * adm;
            out_u[k] = w;
            norm2 += w * w;
        }
        if norm2 > 1e-24 {
            let inv = 1.0 / norm2.sqrt();
            for v in &mut out_u[s0..s1] {
                *v *= inv;
            }
            strand_active[strand] = true;
        } else {
            strand_active[strand] = false;
        }
    }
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
        let freq = 95.0 + 285.0 * freq_frac;
        let wire_sigma = ((30.0 + 24.0 * damp_frac) * decay_mult).clamp(16.0, 140.0);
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

/// Coiled-steel snare ribbon acoustic dipole crossover frequency (Hz).
pub(crate) const WIRE_DIPOLE_HZ: f64 = 1_880.0;

/// Bilinear 1-pole acoustic radiation impedance `H_wire(s) = s / (s + 2*pi*WIRE_DIPOLE_HZ)`.
#[inline]
pub(crate) fn wire_radiation_bilinear(sample_rate_hz: f64) -> (f64, f64) {
    let omega_c = std::f64::consts::TAU * WIRE_DIPOLE_HZ;
    let k = (0.5 * omega_c / sample_rate_hz.max(1_000.0)).min(1.4).tan();
    (1.0 / (1.0 + k), (1.0 - k) / (1.0 + k))
}

/// Magnitude `|H_wire(j*2*pi*f)| = (f/f_d) / sqrt(1 + (f/f_d)^2)` matching time-domain radiation.
#[inline]
pub(crate) fn wire_radiation_impedance_mag(freq_hz: f64) -> f64 {
    let r = freq_hz.max(0.0) / WIRE_DIPOLE_HZ;
    r / (1.0 + r * r).sqrt()
}

/// Fills physical coiled-steel snare strand acoustic dipole radiation weights across `560 Hz – 16.5 kHz`.
///
/// Paired with the causal 1-pole time-domain radiation impedance `H_wire(s) = s / (s + 2*pi*f_d)`
/// (`|H_wire| = r / sqrt(1 + r^2)`), the combined transfer equals exact 2nd-order acoustic dipole
/// efficiency `r^2 / (1 + r^2)` with strictly zero DC offset.
pub(crate) fn fill_wire_rad_weights(out: &mut [f64], bank: &ModalBank, rad_tilt: f64) {
    const INV_SQRT_WIRE_MASS: f64 = 22.36;
    for k in 0..WIRE_COIL_MODES {
        let f = bank.freq_hz[k].max(WIRE_COIL_F_MIN_HZ);
        let r = f / WIRE_DIPOLE_HZ;
        let dipole_comp = r / (1.0 + r * r).sqrt();
        let hf_aperture = 1.0 / (1.0 + (f / 14_500.0).powi(4)).sqrt();
        let band_shape = dipole_comp * hf_aperture * (f / 2_600.0).powf(rad_tilt);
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
    let w = params.hall_wire_port_angle.clamp(0.010, 0.35);
    [
        0.0300, 0.0360, 0.0360, // Bank 0: batter head (warm low + 2 mid/upper subspaces)
        0.0280, 0.0280, // Bank 1: resonant head (2 mid/upper subspaces)
        0.0440, 0.0440, 0.0440, // Bank 2: cylindrical wooden shell wall (426–710 Hz)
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

    // Ch 8..15: Broadband 1024-mode helical steel wire contiguous blocks (128 modes/ch).
    // Because `wire_coil_bank` is organized into 12 full-spectrum strand blocks (85-86 modes each),
    // every contiguous 128-mode FDN block spans 560 Hz - 16.5 kHz uniformly AND executes via
    // contiguous AVX2 SIMD `dot_f64` + `axpy_f64` inside `SubspaceFdnCoupler`.
    let mut nom_wire_w = vec![0.0_f64; wire_coil_bank.padded_len];
    fill_wire_rad_weights(&mut nom_wire_w, wire_coil_bank, 0.0);
    let blk = WIRE_COIL_MODES / 8;
    for c in 0..8 {
        let mut v = vec![0.0_f64; wire_coil_bank.padded_len];
        let s0 = c * blk;
        let s1 = if c == 7 { WIRE_COIL_MODES } else { (c + 1) * blk };
        v[s0..s1].copy_from_slice(&nom_wire_w[s0..s1]);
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

    let body_b = DRY_RAD_SCALE * BODY_BATTER_WEIGHT;
    let body_r = DRY_RAD_SCALE * BODY_RESONANT_WEIGHT;
    let body_s = DRY_RAD_SCALE * BODY_SHELL_WEIGHT * asm.shell_wall.rad_gain;
    let wire_s = DRY_RAD_SCALE * WIRE_RAD_WEIGHT * params.snare_coil_rad_gain;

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
    let modes_per_wire = (WIRE_COIL_MODES / SNARE_WIRE_POINTS).max(1) as f64;
    let wire_inj = params.snare_coil_couple_angle.sin() / modes_per_wire.sqrt();
    for j in 0..w_keep {
        let i0 = (j * WIRE_COIL_MODES) / w_keep;
        let i1 = (((j + 1) * WIRE_COIL_MODES) / w_keep).max(i0 + 1);
        let rep = (i0 + i1) / 2;
        let iso = ((i1 - i0) as f64).sqrt();
        freq_hz.push(asm.wire_coil_bank.freq_hz[rep]);
        sigma_s_inv.push(asm.wire_coil_bank.sigma_s_inv[rep]);
        bw_v.push(0.0);
        bw_h.push(wire_inj * iso);
        let f = asm.wire_coil_bank.freq_hz[rep];
        let r = asm.wire_rad_w[rep] * wire_radiation_impedance_mag(f) * wire_s * iso;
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
        instrument: "snare_drum".to_string(),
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
