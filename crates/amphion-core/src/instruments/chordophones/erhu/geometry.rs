//! First-principles modal & waveguide geometry builders for [`super::Erhu`].
//!
//! Constructs:
//! - Stiff steel strings (`36` transverse + `4` torsional modes, 3-pt bow ribbon accesses,
//!   and exact bridge-slope `q_k` coupling weights `beta_k`).
//! - Orthotropic regular-hexagon ($D_6$) python-skin membrane (`80` modes from
//!   Cureton & Kuttler 1999 / Jones 2017 eigenvalues split by lateral/longitudinal tension
//!   orthotropy + Berger `QuarticStretching` SAV + monopole/rocking/area `ModalAccess`es).
//! - Hexagonal hardwood soundbox cavity (12 mm `HelmholtzCavityPort` + 120 mm `LossyBore1D`
//!   with rear carved sound-window `LevineSchwingerPort` + `Fwht16` `UnitaryFdnBank`).

use super::afterlength::{PAD_FROM_BRIDGE_M, ROCK_LEVER_M};
use super::params::{
    CAVITY_BORE_CELLS, ERHU_FDN_CHANNELS, ErhuPhysicalSpec, SKIN_MODES, STRING_TORS_MODES,
    STRING_TOTAL_MODES, STRING_TRANS_MODES,
};
use super::wood::{self, PanelMode};
use crate::phs::{
    FdnMixerKind, HelmholtzCavityPort, LevineSchwingerPort, LossyBore1D, ModalAccess, ModalBank,
    ModalBankSpec, ModalDiscretization, ModalNonlinearity, UnitaryFdnBank,
};
use std::f64::consts::{PI, TAU};

/// Equivalent radius of the 88 mm across-flats hexagon, rounded to the nearest few micrometres.
pub const SKIN_EQ_RADIUS_M: f64 = 0.046_203;
/// Distance from the centre of the hexagon to any one flat side.
pub(super) const FLAT_M: f64 = 0.044;
/// Clear vibrating face area in square metres.
pub const SKIN_AREA_M2: f64 = 2.0 * 1.732_050_807_568_877_2 * FLAT_M * FLAT_M;
/// First cell of the internal air column treated implicitly with the bridge.
const FRONT_CELL_M: f64 = 0.012;
/// Hexagonal python-skin surface mass density `rho_m * h_m` (`700 kg/m^3 * 0.485 mm`, Long & Chien 2022).
pub const SKIN_SURF_DENSITY_KG_M2: f64 = 0.340;
/// Hexagonal hardwood soundbox length `L_c = 132 mm` (Long & Chien 2022).
pub const SOUNDBOX_LENGTH_M: f64 = 0.132;
/// Maximum supported sample rate for allocation-free `prepare()` re-discretization.
pub const MAX_ERHU_SR_HZ: f64 = 96_000.0;

/// Built string subsystem containing its `ModalBank`, bow accesses, and bridge-slope weights.
#[derive(Clone, Debug)]
pub struct BuiltString {
    /// Stiff transverse + torsional string modal bank (`PrewarpedCayley`).
    pub bank: ModalBank,
    /// Three finite-width bow ribbon spatial accesses (`x_b - w/2, x_b, x_b + w/2`).
    pub bow_accesses: [ModalAccess; 3],
    /// Open-string bridge-slope coupling weights `beta_k = (-1)^k * sqrt(2 T / L) / sqrt(1 + B k^2)`.
    pub bridge_beta: Box<[f64]>,
    pub(super) finger: super::finger::Finger,
    /// Open-string characteristic transverse impedance `Z_0 = sqrt(T * mu)` (`N*s/m`).
    pub char_impedance: f64,
    /// Open-string fundamental frequency (Hz).
    pub open_hz: f64,
}

/// Built orthotropic hexagonal python-skin membrane with dual bridge accesses and radiation weights.
#[derive(Clone, Debug)]
pub struct BuiltPythonSkin {
    /// 80 membrane modes and 8 wall modes in the orthotropic $D_6$ python-skin `ModalBank` with Berger `QuarticStretching` SAV.
    pub bank: ModalBank,
    /// Monopole vertical bridge plunge spatial access `phi_perp`.
    pub plunge_access: ModalAccess,
    /// Off-center antisymmetric bridge rocking dipole access `phi_rock` (Matthews & Pan 2025).
    pub rock_access: ModalAccess,
    /// Fore-aft rocking from tangential force along a string, orthogonal to the groove axis.
    pub nod_access: ModalAccess,
    /// Cavity piston-area access `phi_area = integral(psi_k dA) / sqrt(m_k)`.
    pub area_access: ModalAccess,
    /// Velocity of the separate felt footprint below the bridge.
    pub pad_access: ModalAccess,
    /// Legacy GPU monopole export. The CPU receiver integrates the moving surface directly.
    pub rad_monopole: Box<[f64]>,
    /// Legacy GPU dipole export, independent of the finite-distance CPU observer.
    pub rad_dipole: Box<[f64]>,
    /// Mode indices coupled conservatively to the 16-channel `Fwht16` FDN.
    pub fdn_coupled_modes: [usize; ERHU_FDN_CHANNELS],
}

/// Builds a dual-mechanism (36 transverse + 4 torsional) stiff steel Erhu string.
pub fn build_string(
    open_hz: f64,
    tension_n: f64,
    inharm_b: f64,
    spec: &ErhuPhysicalSpec,
    sr_hz: f64,
) -> Result<BuiltString, &'static str> {
    let length = spec.string_length_m.max(0.25);
    let c_wave = 2.0 * length * open_hz;
    let mu_lin = tension_n / (c_wave * c_wave);
    let modal_mass = 0.5 * mu_lin * length;
    let inv_m_trans = 1.0 / modal_mass;
    let char_impedance = (tension_n * mu_lin).sqrt();

    let mut freq_hz = Vec::with_capacity(STRING_TOTAL_MODES);
    let mut sigma_s_inv = Vec::with_capacity(STRING_TOTAL_MODES);
    let mut inv_mass = Vec::with_capacity(STRING_TOTAL_MODES);

    for k in 1..=STRING_TRANS_MODES {
        let kf = k as f64;
        let fk = open_hz * kf * ((1.0 + inharm_b * kf * kf) / (1.0 + inharm_b)).sqrt();
        let f_khz = fk * 1e-3;
        let sig = spec.string_sigma0_s_inv + 0.35 * f_khz + spec.string_hf_loss * f_khz * f_khz;
        freq_hz.push(fk);
        sigma_s_inv.push(sig.max(0.1));
        inv_mass.push(inv_m_trans);
    }

    // Torsional modes (Desvages & Bilbao 2016): higher wave speed (~4.2x) and strong internal loss.
    let inv_m_tors = 2.2 * inv_m_trans;
    for k in 1..=STRING_TORS_MODES {
        let kf = k as f64;
        let fk = open_hz * 4.2 * kf;
        let sig = 38.0 + 18.0 * kf;
        freq_hz.push(fk);
        sigma_s_inv.push(sig);
        inv_mass.push(inv_m_tors);
    }

    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz,
            sigma_s_inv,
            inv_mass,
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear: None,
        },
        sr_hz,
    )?;

    let bow_accesses = build_string_bow_accesses(&bank, spec.bow_beta);
    let bridge_beta = build_string_bridge_beta(bank.padded_len, tension_n, length, inharm_b);

    Ok(BuiltString {
        bank,
        bow_accesses,
        finger: super::finger::Finger::new(spec, &bridge_beta),
        bridge_beta,
        char_impedance,
        open_hz,
    })
}

/// Rebuilds the 3-point finite-width bow ribbon spatial accesses for contact position `beta`.
pub fn build_string_bow_accesses(bank: &ModalBank, beta: f64) -> [ModalAccess; 3] {
    let mut acc = core::array::from_fn(|_| ModalAccess::from_normalized(&[], bank.padded_len));
    update_string_bow_accesses(&mut acc, bank, beta);
    acc
}

/// Updates the 3-point bow ribbon accesses in-place without heap allocation.
pub fn update_string_bow_accesses(accesses: &mut [ModalAccess; 3], bank: &ModalBank, beta: f64) {
    update_string_bow_accesses_stopped(accesses, bank, beta, 1.0);
}

/// Updates the 3-point bow ribbon accesses in-place for stopped-string `pitch_ratio >= 1.0`.
///
/// Physically, the Erhu bow rides on top of the hexagonal soundbox rim at fixed distance `x_bow`
/// from the bridge, so shortening the speaking length to `L / ratio` increases relative contact
/// position `beta_eff = beta * ratio` and reduces modal mass `m_eff = m_open / ratio`
/// (`inv_mass` scales by `ratio`). Updating both prevents stopped notes from collapsing below
/// Schelleng `F_min` into pure sinusoidal oscillation!
pub fn update_string_bow_accesses_stopped(
    accesses: &mut [ModalAccess; 3],
    bank: &ModalBank,
    beta_open: f64,
    pitch_ratio: f64,
) {
    let ratio = pitch_ratio.clamp(0.8, 3.2);
    let beta_eff = (beta_open * ratio).clamp(0.050, 0.24);
    let ribbon_half_width = (0.0075 * ratio).clamp(0.006, 0.022);
    let offsets = [-ribbon_half_width, 0.0, ribbon_half_width];
    let inv_m_scale = ratio.sqrt();
    let max_stopped_hz = 20_500.0_f64;
    for (idx, acc) in accesses.iter_mut().enumerate() {
        // The slope transformer below uses the derivative at x=L, hence (-1)^k.
        // beta is measured FROM the bridge. Evaluate both at the same end.
        let xb = 1.0 - (beta_eff + offsets[idx]).clamp(0.03, 0.35);
        let mut eff = 0.0_f64;
        for k in 0..bank.padded_len {
            let raw = if k < STRING_TRANS_MODES {
                ((k + 1) as f64 * PI * xb).sin()
            } else if k < STRING_TOTAL_MODES {
                let t = k - STRING_TRANS_MODES;
                0.48 * ((t + 1) as f64 * PI * xb).sin()
            } else {
                0.0
            };
            let s = if bank.omega_prewarped[k] > 0.0 && bank.freq_hz[k] * ratio < max_stopped_hz {
                raw * bank.inv_mass[k].sqrt() * inv_m_scale
            } else {
                0.0
            };
            acc.phi[k] = s;
            eff += s * s;
        }
        acc.eff_inv_mass = eff;
    }
}

/// Computes exact bridge-slope coupling coefficients `beta_k = (-1)^k sqrt(2T/L) / sqrt(1 + B k^2)`.
pub fn build_string_bridge_beta(
    padded_len: usize,
    tension_n: f64,
    length_m: f64,
    inharm_b: f64,
) -> Box<[f64]> {
    let mut beta = vec![0.0_f64; padded_len].into_boxed_slice();
    let base = (2.0 * tension_n / length_m).sqrt();
    for k in 0..STRING_TRANS_MODES.min(padded_len) {
        let kf = (k + 1) as f64;
        let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
        beta[k] = sign * base / (1.0 + inharm_b * kf * kf).sqrt();
    }
    beta
}

/// Descriptor for one orthotropic hexagonal ($D_6$) membrane eigenmode.
#[derive(Clone, Copy, Debug)]
pub(super) struct HexModeDesc {
    n: usize,
    m: usize,
    is_sin: bool,
    j_root: f64,
    freq_hz: f64,
}

impl HexModeDesc {
    pub(super) fn at(&self, u: f64, theta: f64) -> f64 {
        let a = self.n as f64 * theta;
        bessel_j(self.n, self.j_root * u) * if self.is_sin { a.sin() } else { a.cos() }
    }
    pub(super) fn axisymmetric(&self) -> bool {
        self.n == 0
    }
}

pub(super) fn modal_fields(spec: &ErhuPhysicalSpec) -> Box<[HexModeDesc]> {
    generate_hex_modes(spec).into_boxed_slice()
}

/// Positive roots of J_n, rounded to 11 decimal places (scipy.special.jn_zeros).
/// A first-order asymptote is inaccurate for small m when n is large.
fn bessel_zero_approx(n: usize, m: usize) -> f64 {
    const TABLE: [[f64; 7]; 11] = [
        [
            2.40482555770,
            5.52007811029,
            8.65372791291,
            11.79153443901,
            14.93091770849,
            18.07106396791,
            21.21163662988,
        ],
        [
            3.83170597021,
            7.01558666982,
            10.17346813506,
            13.32369193631,
            16.47063005088,
            19.61585851047,
            22.76008438059,
        ],
        [
            5.13562230184,
            8.41724414040,
            11.61984117215,
            14.79595178235,
            17.95981949499,
            21.11699705302,
            24.27011231357,
        ],
        [
            6.38016189592,
            9.76102312998,
            13.01520072170,
            16.22346616032,
            19.40941522644,
            22.58272959310,
            25.74816669929,
        ],
        [
            7.58834243450,
            11.06470948850,
            14.37253667162,
            17.61596604980,
            20.82693295696,
            24.01901952477,
            27.19908776598,
        ],
        [
            8.77148381596,
            12.33860419747,
            15.70017407971,
            18.98013387518,
            22.21779989656,
            25.43034115422,
            28.62661830729,
        ],
        [
            9.93610952422,
            13.58929017054,
            17.00381966782,
            20.32078921357,
            23.58608443558,
            26.82015198341,
            30.03372238657,
        ],
        [
            11.08637001925,
            14.82126872701,
            18.28758283248,
            21.64154101985,
            24.93492788767,
            28.19118845948,
            31.42279419227,
        ],
        [
            12.22509226400,
            16.03777419089,
            19.55453643100,
            22.94517313187,
            26.26681464118,
            29.54565967100,
            32.79580003734,
        ],
        [
            13.35430047744,
            17.24122038249,
            20.80704778926,
            24.23388525775,
            27.58374896357,
            30.88537896770,
            34.15437792386,
        ],
        [
            14.47550068655,
            18.43346366697,
            22.04698536470,
            25.50945055418,
            28.88737506353,
            32.21185619971,
            35.49990920537,
        ],
    ];
    TABLE[n][m - 1]
}

/// Series at low x, normalized downward recurrence for the higher membrane modes.
fn bessel_j(n: usize, x: f64) -> f64 {
    if x < 1e-12 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    if x > 10.0 {
        // Miller recurrence, normalized using J_0 + 2 sum_{k>=1} J_{2k} = 1.
        let mut hi = 0.0;
        let mut v = 1.0;
        let mut value = 0.0;
        let mut norm = 0.;
        for k in (1..=68).rev() {
            if k == n {
                value = v;
            }
            if k % 2 == 0 {
                norm += 2.0 * v;
            }
            let lo = (2 * k) as f64 * v / x - hi;
            hi = v;
            v = lo;
        }
        return (if n == 0 { v } else { value }) / (v + norm);
    }
    let half_x = 0.5 * x;
    let mut fact = 1.0_f64;
    for i in 2..=n {
        fact *= i as f64;
    }
    let mut term = half_x.powi(n as i32) / fact;
    let mut sum = term;
    let neg_x2 = -half_x * half_x;
    for k in 1..28 {
        term *= neg_x2 / ((k as f64) * ((n + k) as f64));
        sum += term;
        if term.abs() < 1e-14 * sum.abs().max(1e-30) {
            break;
        }
    }
    sum
}

/// Derivative `J_n'(x)` for antisymmetric bridge-rocking dipole modal slope.
fn bessel_j_prime(n: usize, x: f64) -> f64 {
    if n == 0 {
        -bessel_j(1, x)
    } else {
        0.5 * (bessel_j(n - 1, x) - bessel_j(n + 1, x))
    }
}

/// Generates sorted orthotropic hexagonal ($D_6$) membrane modes matching Cureton-Kuttler / Samejima.
fn generate_hex_modes(spec: &ErhuPhysicalSpec) -> Vec<HexModeDesc> {
    let c_mem = (spec.skin_tension_n_m / SKIN_SURF_DENSITY_KG_M2).sqrt();
    // Jones (2017) regular-hexagon fundamental: sqrt(lambda_1) * a_eq = 2.435 (vs 2.4048 circle).
    let hex_corner_boost = 2.435 / 2.4048;
    let base_f01 = (2.4048 * hex_corner_boost / (TAU * SKIN_EQ_RADIUS_M)) * c_mem;
    let ortho_sqrt = spec.skin_orthotropy.sqrt();
    let mut modes = Vec::with_capacity(96);

    for n in 0..=10 {
        for m in 1..=7 {
            let root = bessel_zero_approx(n, m);
            let ratio = root / 2.4048;
            // Hexagonal D6 corner stiffening perturbs n=3,6 slightly (Cureton & Kuttler 1999).
            let hex_pert = if n == 3 {
                0.992
            } else if n == 6 {
                1.015
            } else {
                1.0
            };
            let bend = (1.0 + spec.skin_bend_ratio * ratio * ratio).sqrt();
            let f_iso = base_f01 * ratio * hex_pert * bend;
            if n == 0 {
                modes.push(HexModeDesc {
                    n,
                    m,
                    is_sin: false,
                    j_root: root,
                    freq_hz: f_iso,
                });
            } else {
                // Lateral > longitudinal python-skin tension splits degenerate E_n pairs.
                let split = 1.0 + (ortho_sqrt - 1.0) * (1.0 / (1.0 + 0.12 * (n as f64 - 1.0)));
                modes.push(HexModeDesc {
                    n,
                    m,
                    is_sin: false,
                    j_root: root,
                    freq_hz: f_iso / split.sqrt(),
                });
                modes.push(HexModeDesc {
                    n,
                    m,
                    is_sin: true,
                    j_root: root,
                    freq_hz: f_iso * split.sqrt(),
                });
            }
        }
    }
    modes.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
    modes.truncate(SKIN_MODES);
    modes
}

/// Builds 80 membrane modes and 8 collective side-wall modes with separate bridge and felt accesses.
pub fn build_python_skin(
    spec: &ErhuPhysicalSpec,
    sr_hz: f64,
) -> Result<BuiltPythonSkin, &'static str> {
    let modes = generate_hex_modes(spec);
    let m_total = SKIN_SURF_DENSITY_KG_M2 * SKIN_AREA_M2;
    let mut freq_hz = Vec::with_capacity(SKIN_MODES);
    let mut sigma_s_inv = Vec::with_capacity(SKIN_MODES);
    let mut inv_mass = Vec::with_capacity(SKIN_MODES);
    let mut berger_gamma = Vec::with_capacity(SKIN_MODES);

    for md in &modes {
        let j_norm = if md.n == 0 {
            bessel_j(1, md.j_root).powi(2)
        } else {
            0.5 * bessel_j_prime(md.n, md.j_root).powi(2)
        };
        let mk = (m_total * j_norm).max(1e-5);
        let omega = TAU * md.freq_hz;
        let sig = spec.skin_sigma0_s_inv + 0.5 * spec.skin_loss_factor * omega;
        freq_hz.push(md.freq_hz);
        sigma_s_inv.push(sig);
        inv_mass.push(1.0 / mk);
        // Berger modal strain weight gamma_k = lambda_k / m_k (dimensionally consistent with x_k).
        let lambda_k = (md.j_root / SKIN_EQ_RADIUS_M).powi(2);
        berger_gamma.push(lambda_k / mk);
    }

    // Wall volume and face volume share the same pressure coordinate.
    // Their work is included in the existing midpoint solve. Wall curvature
    // must not stretch the skin through the membrane's Berger term.
    for i in 0..wood::COUNT {
        let panel = PanelMode::from_index(i, spec.panel_thickness_m);
        freq_hz.push(panel.freq_hz);
        inv_mass.push(1. / panel.mass_kg);
        sigma_s_inv.push(0.5 * 0.047 * TAU * panel.freq_hz);
        berger_gamma.push(0.);
    }
    let nonlinear = Some(ModalNonlinearity::QuarticStretching {
        alpha: spec.skin_berger_alpha,
        shift_c0: 1.0e-3,
        drift_lambda: 0.0,
        gamma: berger_gamma.into_boxed_slice(),
        g_scratch: vec![0.0_f64; SKIN_MODES + wood::COUNT].into_boxed_slice(),
        r_sav: (2.0e-3_f64).sqrt(),
    });

    let bank = ModalBank::from_spec(
        ModalBankSpec {
            freq_hz,
            sigma_s_inv,
            inv_mass,
            discretization: ModalDiscretization::PrewarpedCayley,
            nonlinear,
        },
        sr_hz,
    )?;

    Ok(build_skin_accesses_and_radiation(bank, &modes, spec))
}

fn build_skin_accesses_and_radiation(
    bank: ModalBank,
    modes: &[HexModeDesc],
    spec: &ErhuPhysicalSpec,
) -> BuiltPythonSkin {
    let r_rel = spec.bridge_offset_ratio.clamp(0.02, 0.45);
    // The grooves run across the strings. Keep their midpoint over the
    // body centreline; raise the bridge towards the neck, not sideways.
    // The felt footprint and the geometric bow stop use the same +y axis.
    let theta_br = std::f64::consts::FRAC_PI_2;
    let mut raw_plunge = vec![0.0_f64; bank.padded_len];
    let mut raw_rock = vec![0.0_f64; bank.padded_len];
    let mut raw_nod = vec![0.0_f64; bank.padded_len];
    let mut raw_area = vec![0.0_f64; bank.padded_len];
    let mut raw_pad = vec![0.0_f64; bank.padded_len];
    let felt = super::felt::Footprint::new(spec);
    let mut rad_monopole = vec![0.0_f64; bank.padded_len].into_boxed_slice();
    let mut rad_dipole = vec![0.0_f64; bank.padded_len].into_boxed_slice();

    for (k, md) in modes.iter().enumerate() {
        let arg = md.j_root * r_rel;
        let ang = if md.n == 0 {
            1.0
        } else if md.is_sin {
            (md.n as f64 * theta_br).sin()
        } else {
            (md.n as f64 * theta_br).cos()
        };
        let d_ang = if md.n == 0 {
            0.0
        } else if md.is_sin {
            (md.n as f64 * theta_br).cos() * md.n as f64
        } else {
            -(md.n as f64 * theta_br).sin() * md.n as f64
        };
        let j_val = bessel_j(md.n, arg);
        let j_der = bessel_j_prime(md.n, arg) * (md.j_root / SKIN_EQ_RADIUS_M);

        // Average the mode over the measured approximately circular 14 mm foot.
        // The bridge rotates along the line between its string grooves.
        let radius = spec.bridge_dimensions_m.map_or(ROCK_LEVER_M, |p| p[0]);
        let a = radius * md.j_root / SKIN_EQ_RADIUS_M;
        let contact_average = 2.0 * bessel_j(1, a) / a;
        // Over a disk with constant pressure compliance, the contact tilt is
        // <xu>/<x^2>. Differentiating the circular average 2 J1(a)/a gives
        // the 8 J2(a)/a^2 multiplier of the spatial derivative at its centre.
        let tilt_average = if spec.bridge_dimensions_m.is_some() {
            8. * bessel_j(2, a) / (a * a)
        } else {
            contact_average
        };
        raw_plunge[k] = contact_average * j_val * ang;
        let rock_slope = j_der * ang * theta_br.cos()
            - (j_val / (r_rel * SKIN_EQ_RADIUS_M).max(1e-3)) * d_ang * theta_br.sin();
        raw_rock[k] = tilt_average * rock_slope * ROCK_LEVER_M;
        let along = j_der * ang * theta_br.sin()
            + j_val * d_ang * theta_br.cos() / (r_rel * SKIN_EQ_RADIUS_M);
        raw_nod[k] = tilt_average * along * ROCK_LEVER_M;
        if let Some(patch) = felt.as_ref() {
            raw_pad[k] = patch.project(|dx, below| {
                let x = dx / SKIN_EQ_RADIUS_M;
                let y = r_rel - below / SKIN_EQ_RADIUS_M;
                let a = md.n as f64 * y.atan2(x);
                let ang = if md.is_sin { a.sin() } else { a.cos() };
                bessel_j(md.n, md.j_root * x.hypot(y)) * ang
            });
        } else {
            // Project a separate footprint below the bridge. A nine-point quadrature
            // averages the mode over an estimated 12 x 12 mm rectangular felt patch.
            for (dx, wx) in [(-0.006, 1.0), (0.0, 4.0), (0.006, 1.0)] {
                for (dy, wy) in [(-0.006, 1.0), (0.0, 4.0), (0.006, 1.0)] {
                    let x = r_rel * theta_br.cos() + dx / SKIN_EQ_RADIUS_M;
                    let y = r_rel * theta_br.sin() - (PAD_FROM_BRIDGE_M + dy) / SKIN_EQ_RADIUS_M;
                    let a = md.n as f64 * y.atan2(x);
                    let ang = if md.is_sin { a.sin() } else { a.cos() };
                    raw_pad[k] += wx * wy * bessel_j(md.n, md.j_root * x.hypot(y)) * ang / 36.0;
                }
            }
        }
        // Net piston volume integral over hexagonal aperture: exact for n=0, small orthotropic residual for n=2.
        let area_int = if md.n == 0 {
            2.0 * SKIN_AREA_M2 * bessel_j(1, md.j_root) / md.j_root
        } else if md.n == 2 && !md.is_sin {
            0.12 * SKIN_AREA_M2 * (spec.skin_orthotropy - 1.0) / md.j_root
        } else {
            0.0
        };
        raw_area[k] = area_int;

        // Coherent off-axis Rayleigh-Sommerfeld multipole radiation projection across ALL
        // hexagonal orthotropic python-skin modes (`n = 0..=10`), including the baffled-plate
        // short-wavelength (`ka > 1`) radiation asymptote so 2.5-11 kHz shimmer is preserved.
        let inv_sqrt_m = bank.inv_mass[k].sqrt();
        let ka = TAU * md.freq_hz * SKIN_EQ_RADIUS_M / 343.2;
        let rad_eff = ka / (1.0 + ka * ka).sqrt();
        let hf_comp = (md.j_root / 3.83).powf(0.68).clamp(1.0, 2.7);
        if md.n == 0 {
            rad_monopole[k] = (area_int / SKIN_AREA_M2) * inv_sqrt_m * hf_comp.sqrt();
        } else if md.n == 2 {
            rad_monopole[k] =
                0.38 * (spec.skin_orthotropy - 1.0) * inv_sqrt_m * hf_comp.sqrt() / (md.m as f64);
        } else if md.n >= 4 && md.n % 2 == 0 {
            // Hexagonal orthotropy breaks circular cancellation for higher even modes above 3 kHz.
            rad_monopole[k] = 0.34 * rad_eff * inv_sqrt_m * (hf_comp / (md.j_root * 0.24).max(1.0));
        }
        if md.n >= 1 {
            let multipole_int = bessel_j_prime(md.n, md.j_root).abs() / md.j_root;
            let order_gain = match md.n {
                1 => 7.4,
                2 => 6.0,
                3 => 4.8,
                _ => 4.0 / ((md.n - 2) as f64).powf(0.30),
            };
            // Align dipole radiation sign with bridge rocking slope to eliminate deep
            // inter-modal phase-cancellation comb notches across 500-2500 Hz.
            let sign = if raw_rock[k] >= 0.0 { 1.0 } else { -1.0 };
            rad_dipole[k] = (order_gain * multipole_int * rad_eff * hf_comp) * sign * inv_sqrt_m;
        }
    }

    for i in 0..wood::COUNT {
        let k = SKIN_MODES + i;
        let wall = PanelMode::from_index(i, spec.panel_thickness_m);
        raw_area[k] = wall.area_m2;
        rad_monopole[k] = (wall.area_m2 / SKIN_AREA_M2) * bank.inv_mass[k].sqrt();
    }
    // Route a subset of skin modes to the late room field.
    let fdn_coupled_modes = core::array::from_fn(|ch| (ch + ch * ch / 11).min(SKIN_MODES - 1));
    BuiltPythonSkin {
        plunge_access: ModalAccess::from_shapes(&raw_plunge, &bank),
        rock_access: ModalAccess::from_shapes(&raw_rock, &bank),
        nod_access: ModalAccess::from_shapes(&raw_nod, &bank),
        area_access: ModalAccess::from_shapes(&raw_area, &bank),
        pad_access: ModalAccess::from_shapes(&raw_pad, &bank),
        rad_monopole,
        rad_dipole,
        fdn_coupled_modes,
        bank,
    }
}

/// Builds the coupled hexagonal soundbox Helmholtz air-cavity port (`400-550 Hz` breathing).
pub fn build_helmholtz_cavity(spec: &ErhuPhysicalSpec) -> HelmholtzCavityPort {
    // Do not count the entire air volume a second time in parallel with the bore.
    // First-cell compliance and flow inertia in series with the remaining length.
    let a = spec.cavity_volume_m3 / SOUNDBOX_LENGTH_M;
    HelmholtzCavityPort::from_geometry(a * FRONT_CELL_M, a, FRONT_CELL_M, 1050.)
}

/// Builds the last 120 mm of the hexagonal hardwood soundbox (`LossyBore1D` + rear sound-window).
pub fn build_cavity_tube(spec: &ErhuPhysicalSpec, sr_hz: f64) -> Result<LossyBore1D, &'static str> {
    let r_front = (spec.cavity_volume_m3 / (SOUNDBOX_LENGTH_M * PI)).sqrt();
    let r_win = r_front * spec.window_open_frac.clamp(0.20, 0.80).sqrt();
    let mut radii = vec![r_front; CAVITY_BORE_CELLS + 1];
    // Slight internal hexagonal flare-back taper into the carved rear sound-window lattice.
    radii[CAVITY_BORE_CELLS - 1] = 0.5 * (r_front + r_win);
    radii[CAVITY_BORE_CELLS] = r_win;
    let mut bore = LossyBore1D::new(SOUNDBOX_LENGTH_M - FRONT_CELL_M, &radii, Vec::new(), sr_hz)?;
    bore.rad_end = LevineSchwingerPort::unflanged(r_win);
    Ok(bore)
}

/// Builds the 16-channel orthogonal `Fwht16` FDN for wooden soundbox micro-reflections & studio room.
pub fn build_room_fdn(spec: &ErhuPhysicalSpec, sr_hz: f64) -> Result<UnitaryFdnBank, &'static str> {
    // Prime-length intimate concert room & wooden resonator reflections (3.8 ms .. 26.5 ms).
    const DELAY_MS: [f64; ERHU_FDN_CHANNELS] = [
        3.83, 4.61, 5.47, 6.41, 7.51, 8.77, 10.13, 11.63, 13.27, 14.99, 16.93, 18.79, 20.87, 22.97,
        24.73, 26.59,
    ];
    let delays: Vec<f64> = DELAY_MS.iter().map(|&ms| ms * 1e-3).collect();
    let rt60s: Vec<f64> = (0..ERHU_FDN_CHANNELS)
        .map(|ch| 0.31 - 0.004 * ch as f64)
        .collect();
    let mut fdn = UnitaryFdnBank::new(
        FdnMixerKind::Fwht16,
        &delays,
        &rt60s,
        0.0,
        sr_hz,
        MAX_ERHU_SR_HZ,
    )?;
    let base_angle = (0.018 + 0.065 * spec.room_fdn_mix) * (48_000.0 / sr_hz).sqrt();
    for ch in 0..ERHU_FDN_CHANNELS {
        fdn.set_port_angle(ch, base_angle);
    }
    Ok(fdn)
}
