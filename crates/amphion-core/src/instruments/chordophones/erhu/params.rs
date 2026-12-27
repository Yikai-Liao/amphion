//! Verified SI physical parameters and passive calibration bounds for [`super::Erhu`].
//!
//! All baseline constants follow Samejima (2023, *Acoust. Sci. & Tech.* 44:281-291),
//! Long & Chien (2022, 276-pt SLDV), Waltham (2018, *POMA* 35:035002),
//! Cureton & Kuttler (1999), and Matthews & Pan (2025, ICSV31).

use crate::instruments::{PhysicalCalibrationPreset, PhysicalParamBound};

/// Number of calibratable passive SI parameters exposed by [`super::Erhu`].
pub const ERHU_CALIB_DIM: usize = 24;

/// Active transverse modes per steel string (plus `STRING_TORS_MODES` torsional modes).
pub const STRING_TRANS_MODES: usize = 36;
/// Torsional modes per steel string coupled to bow surface velocity.
pub const STRING_TORS_MODES: usize = 4;
/// Total modal oscillators per string (`40`, SIMD-aligned).
pub const STRING_TOTAL_MODES: usize = STRING_TRANS_MODES + STRING_TORS_MODES;
/// Orthotropic hexagonal ($D_6$) python-skin membrane modes (`80`, SIMD-aligned, ~450 Hz..11.5 kHz).
pub const SKIN_MODES: usize = 80;
/// Number of staggered cells in the `132 mm` hexagonal soundbox tube (`dx = 9.43 mm`).
///
/// Guarantees CFL `c * dt / dx < 1 / 1.08` identically across `44.1 / 47.952 / 48 / 96 kHz`.
pub const CAVITY_BORE_CELLS: usize = 14;
/// Orthogonal FDN channels (`Fwht16`) for wooden soundbox + close-mic studio room bloom.
pub const ERHU_FDN_CHANNELS: usize = 16;

/// Open fundamental frequency of the inner D4 Erhu string (Hz).
pub const D4_HZ: f64 = 293.664_767_917_407_6;
/// Open fundamental frequency of the outer A4 Erhu string (Hz).
pub const A4_HZ: f64 = 440.0;

/// Complete continuous SI physical specification for a concert hexagonal Erhu.
#[derive(Clone, Debug, PartialEq)]
pub struct ErhuPhysicalSpec {
    /// Open speaking length qianjin-to-bridge (m, `~0.42 m`).
    pub string_length_m: f64,
    /// Inner D4 steel string tension (N, Samejima 2023: `51.68 N`).
    pub tension_d4_n: f64,
    /// Outer A4 steel string tension (N, Samejima 2023: `51.50 N`).
    pub tension_a4_n: f64,
    /// Inner D4 bending inharmonicity `B_1 = pi^2 E I / (T L^2)`.
    pub inharm_b_d4: f64,
    /// Outer A4 bending inharmonicity `B_2`.
    pub inharm_b_a4: f64,
    /// Base string frequency-independent decay rate `sigma_0` (`s^-1`).
    pub string_sigma0_s_inv: f64,
    /// String high-frequency thermoelastic/internal loss factor `sigma_2` (`s^-1 / kHz^2`).
    pub string_hf_loss: f64,
    /// Relative bow contact position `beta = x_bow / L` (`0.08..0.16`).
    pub bow_beta: f64,
    /// Bow static friction coefficient `mu_s`.
    pub bow_mu_s: f64,
    /// Bow dynamic sliding friction coefficient `mu_d`.
    pub bow_mu_d: f64,
    /// Stribeck characteristic slip velocity `v_s` (m/s).
    pub bow_v_stribeck: f64,
    /// Rosin bristle elastic stiffness `sigma_0` (N/m, `4500..14000`).
    pub bow_sigma0_n_m: f64,
    /// Nominal mezzo-forte bow velocity scale (m/s).
    pub bow_vel_scale: f64,
    /// Dimensionless Schelleng bow-force ratio `eta = F_N / F_max` (`0.18..0.65`).
    pub bow_force_per_vel: f64,
    /// Python-skin effective hexagonal in-plane tension `T_H` (N/m, Samejima 2023: `1176 N/m`).
    pub skin_tension_n_m: f64,
    /// Lateral-to-longitudinal python-skin orthotropy ratio `T_y / T_x` (Long & Chien 2022).
    pub skin_orthotropy: f64,
    /// Python-skin plate bending rigidity ratio `D_m / (T_H a^2)`.
    pub skin_bend_ratio: f64,
    /// Python-skin base modal damping rate `sigma_{m,0}` (`s^-1`).
    pub skin_sigma0_s_inv: f64,
    /// Python-skin frequency-proportional viscoelastic loss `eta_m` (loss factor).
    pub skin_loss_factor: f64,
    /// Berger quartic membrane stretching stiffness `alpha_m` (`N / m^3`).
    pub skin_berger_alpha: f64,
    /// Hardwood bridge effective plunge mass `m_b` (kg, `0.4..2.0 g`).
    pub bridge_mass_kg: f64,
    /// Bridge-foot + felt-pad contact vertical stiffness `K_b` (N/m).
    pub bridge_stiff_n_m: f64,
    /// Bridge-foot + felt-pad relative contact damping `R_b` (`N*s/m`).
    pub bridge_damp_ns_m: f64,
    /// Viscoelastic felt filter pad (`滤音垫`) vertical shunt damping `R_pad` (`N*s/m`).
    pub felt_pad_damp_ns_m: f64,
    /// Off-center bridge asymmetry ratio `x_off / a_hex` (Matthews & Pan 2025).
    pub bridge_offset_ratio: f64,
    /// Bridge rocking coupling ratio `c_rock / c_perp` (height-lever dipole excitation).
    pub bridge_rock_ratio: f64,
    /// String-over-bridge break-angle mechanical transformer ratio `sin(theta_break)` (`0.07..0.22`).
    pub bridge_break_lever: f64,
    /// Hexagonal soundbox air cavity volume `V_0` (`m^3`, `0.85..1.40 L`).
    pub cavity_volume_m3: f64,
    /// Carved rear sound-window open area fraction `A_open / A_c` (`0.25..0.65`).
    pub window_open_frac: f64,
    /// Relative monopole-to-dipole front python-skin radiation balance.
    pub rad_dipole_weight: f64,
    /// Relative rear carved sound-window (`LossyBore1D` + `Helmholtz`) radiation weight.
    pub rad_window_weight: f64,
    /// Close-mic studio room FDN (`Fwht16`) wet mix (`0.02..0.35`).
    pub room_fdn_mix: f64,
}

impl Default for ErhuPhysicalSpec {
    fn default() -> Self {
        Self {
            string_length_m: 0.42,
            tension_d4_n: 51.68,
            tension_a4_n: 51.50,
            inharm_b_d4: 3.98e-4,
            inharm_b_a4: 4.88e-5,
            string_sigma0_s_inv: 1.1,
            string_hf_loss: 0.34,
            bow_beta: 0.074,
            bow_mu_s: 1.12,
            bow_mu_d: 0.36,
            bow_v_stribeck: 0.38,
            bow_sigma0_n_m: 9_000.0,
            bow_vel_scale: 0.35,
            bow_force_per_vel: 0.28,
            skin_tension_n_m: 1_550.0,
            skin_orthotropy: 1.38,
            skin_bend_ratio: 0.011,
            skin_sigma0_s_inv: 36.0,
            skin_loss_factor: 0.048,
            skin_berger_alpha: 3.0e3,
            bridge_mass_kg: 7.2e-4,
            bridge_stiff_n_m: 2.6e5,
            bridge_damp_ns_m: 0.9,
            felt_pad_damp_ns_m: 2.4,
            bridge_offset_ratio: 0.26,
            bridge_rock_ratio: 0.96,
            bridge_break_lever: 0.165,
            cavity_volume_m3: 1.25e-3,
            window_open_frac: 0.34,
            rad_dipole_weight: 2.75,
            rad_window_weight: 0.48,
            room_fdn_mix: 0.11,
        }
    }
}

/// Strictly passive physical bounds for CMA-ES calibration via `amphion-eval`.
pub const ERHU_PARAM_BOUNDS: [PhysicalParamBound; ERHU_CALIB_DIM] = [
    PhysicalParamBound {
        name: "skin.tension_n_m",
        unit: "N/m",
        min: 1_150.0,
        max: 4_500.0,
        default_value: 1_550.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "skin.orthotropy",
        unit: "ratio",
        min: 1.05,
        max: 1.55,
        default_value: 1.38,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "skin.bend_ratio",
        unit: "ratio",
        min: 0.002,
        max: 0.06,
        default_value: 0.011,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "skin.sigma0_s_inv",
        unit: "1/s",
        min: 15.0,
        max: 120.0,
        default_value: 36.0,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "skin.loss_factor",
        unit: "ratio",
        min: 0.016,
        max: 0.12,
        default_value: 0.048,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "skin.berger_alpha",
        unit: "N/m^3",
        min: 1.0e3,
        max: 2.0e5,
        default_value: 3.0e3,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bridge.mass_kg",
        unit: "kg",
        min: 3.2e-4,
        max: 2.2e-3,
        default_value: 7.2e-4,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bridge.stiff_n_m",
        unit: "N/m",
        min: 9.0e4,
        max: 1.0e6,
        default_value: 2.6e5,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bridge.damp_ns_m",
        unit: "N*s/m",
        min: 0.3,
        max: 10.0,
        default_value: 0.9,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "felt_pad.damp_ns_m",
        unit: "N*s/m",
        min: 0.3,
        max: 12.0,
        default_value: 2.4,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bridge.offset_ratio",
        unit: "ratio",
        min: 0.06,
        max: 0.34,
        default_value: 0.26,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "bridge.rock_ratio",
        unit: "ratio",
        min: 0.20,
        max: 1.90,
        default_value: 0.96,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "cavity.volume_m3",
        unit: "m^3",
        min: 6.5e-4,
        max: 2.2e-3,
        default_value: 1.25e-3,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "cavity.window_open_frac",
        unit: "ratio",
        min: 0.22,
        max: 0.72,
        default_value: 0.34,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "string.hf_loss",
        unit: "1/s",
        min: 0.12,
        max: 3.5,
        default_value: 0.34,
        log_scale: true,
    },
    PhysicalParamBound {
        name: "bow.beta",
        unit: "ratio",
        min: 0.052,
        max: 0.115,
        default_value: 0.074,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "bow.schelleng_ratio",
        unit: "ratio",
        min: 0.18,
        max: 0.32,
        default_value: 0.28,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "radiation.dipole_weight",
        unit: "ratio",
        min: 0.40,
        max: 3.80,
        default_value: 2.75,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "radiation.window_weight",
        unit: "ratio",
        min: 0.05,
        max: 1.50,
        default_value: 0.48,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "room.fdn_mix",
        unit: "ratio",
        min: 0.02,
        max: 0.16,
        default_value: 0.11,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "bow.vel_scale",
        unit: "m/s",
        min: 0.24,
        max: 0.50,
        default_value: 0.35,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "bow.v_stribeck",
        unit: "m/s",
        min: 0.33,
        max: 0.60,
        default_value: 0.38,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "bridge.break_lever",
        unit: "ratio",
        min: 0.08,
        max: 0.21,
        default_value: 0.165,
        log_scale: false,
    },
    PhysicalParamBound {
        name: "bow.sigma0_n_m",
        unit: "N/m",
        min: 5_000.0,
        max: 11_500.0,
        default_value: 9_000.0,
        log_scale: true,
    },
];

impl ErhuPhysicalSpec {
    /// Reads the calibratable SI vector into `out` (`out.len() >= ERHU_CALIB_DIM`).
    pub fn write_calib_vector(&self, out: &mut [f64]) {
        if out.len() < ERHU_CALIB_DIM {
            return;
        }
        out[0] = self.skin_tension_n_m;
        out[1] = self.skin_orthotropy;
        out[2] = self.skin_bend_ratio;
        out[3] = self.skin_sigma0_s_inv;
        out[4] = self.skin_loss_factor;
        out[5] = self.skin_berger_alpha;
        out[6] = self.bridge_mass_kg;
        out[7] = self.bridge_stiff_n_m;
        out[8] = self.bridge_damp_ns_m;
        out[9] = self.felt_pad_damp_ns_m;
        out[10] = self.bridge_offset_ratio;
        out[11] = self.bridge_rock_ratio;
        out[12] = self.cavity_volume_m3;
        out[13] = self.window_open_frac;
        out[14] = self.string_hf_loss;
        out[15] = self.bow_beta;
        out[16] = self.bow_force_per_vel;
        out[17] = self.rad_dipole_weight;
        out[18] = self.rad_window_weight;
        out[19] = self.room_fdn_mix;
        out[20] = self.bow_vel_scale;
        out[21] = self.bow_v_stribeck;
        out[22] = self.bridge_break_lever;
        out[23] = self.bow_sigma0_n_m;
    }

    /// Applies a sanitized calibratable SI vector `theta` (`theta.len() == ERHU_CALIB_DIM`).
    pub fn apply_calib_vector(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        if theta.len() != ERHU_CALIB_DIM {
            return Err("erhu calibration parameter vector length mismatch");
        }
        let s = |i: usize| ERHU_PARAM_BOUNDS[i].sanitize(theta[i]);
        self.skin_tension_n_m = s(0);
        self.skin_orthotropy = s(1);
        self.skin_bend_ratio = s(2);
        self.skin_sigma0_s_inv = s(3);
        self.skin_loss_factor = s(4);
        self.skin_berger_alpha = s(5);
        self.bridge_mass_kg = s(6);
        self.bridge_stiff_n_m = s(7);
        self.bridge_damp_ns_m = s(8);
        self.felt_pad_damp_ns_m = s(9);
        self.bridge_offset_ratio = s(10);
        self.bridge_rock_ratio = s(11);
        self.cavity_volume_m3 = s(12);
        self.window_open_frac = s(13);
        self.string_hf_loss = s(14);
        self.bow_beta = s(15);
        self.bow_force_per_vel = s(16);
        self.rad_dipole_weight = s(17);
        self.rad_window_weight = s(18);
        self.room_fdn_mix = s(19);
        self.bow_vel_scale = s(20);
        self.bow_v_stribeck = s(21);
        self.bridge_break_lever = s(22);
        self.bow_sigma0_n_m = s(23);
        Ok(())
    }

    /// Parses a [`PhysicalCalibrationPreset`] JSON string into a passive [`ErhuPhysicalSpec`].
    pub fn from_preset_json(json: &str) -> Result<Self, &'static str> {
        let preset: PhysicalCalibrationPreset =
            serde_json::from_str(json).map_err(|_| "invalid erhu calibration preset JSON")?;
        let mut spec = Self::default();
        let mut theta = [0.0_f64; ERHU_CALIB_DIM];
        spec.write_calib_vector(&mut theta);
        for (name, val) in &preset.params {
            if let Some(idx) = ERHU_PARAM_BOUNDS.iter().position(|b| b.name == name) {
                theta[idx] = ERHU_PARAM_BOUNDS[idx].sanitize(*val);
            }
        }
        spec.apply_calib_vector(&theta)?;
        Ok(spec)
    }
}
