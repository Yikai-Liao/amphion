//! Shared Membranophone Family Physics Chassis (`MembraneHead`, `CylindricalShellWall`,
//! `ShellCavity`, `DualLayerStick`, `MembranophoneHallCoupler`, and `MembranophoneBpttBundle`).
//!
//! # Information Hiding & Family Invariants
//! - **Hides**: `f_max`-targeted circular Bessel modal tables (solving `alpha_max` analytically
//!   so upper modes never pile up at a clamped ceiling), shared air-mass loading, single-pass
//!   analytical Rayleigh acoustic radiation (zero duplicate `rad_eff`, zero static post-EQ),
//!   Berger quartic SAV synchronization across retuning and pitch bend, coupled cylindrical
//!   shell-wall resonance (`~260–880 Hz`), geometry-invariant cylindrical cavity modal pairing,
//!   Phase-1 dual-layer SI `MalletContactSav` contact prediction & phantom-energy-free re-strike,
//!   Phase-1 `SubspaceFdnCoupler` impedance-matched multi-bank hall exchange with true dry
//!   `body_mic_distance == 0.0` decoupling, and native per-step Gate-G3 physical dissipation.
//! - **Contract**:
//!   - Designed for direct composition by `SnareDrum`, `Timpani`, and future drums (`Tom`,
//!     `BassDrum`, `Taiko`) without flag-bloated god-structs.
//!   - Guarantees `new(sr) == prepare(sr) == from_params(default, sr)`, `NaN`-safe stick triggers,
//!     `sync_sav_from_state()` on every pitch-ratio or tuning update, and strictly zero heap
//!     allocations in `apply_*_in_place`, `prepare`, `reset`, `set_pitch_ratio`, and stepping.
//! - **Failure**: Constructors return `Err(&'static str)` on invalid geometry or sample rates;
//!   audio-thread methods are allocation-free and preserve finite passive state.

use crate::instruments::PassiveBodyBpttPreset;
use crate::instruments::membranophones::membrane_basis::{
    CircularMembraneMode, RayleighPickupSpec, build_baffled_piston_area_access, build_berger_gamma,
    build_f_max_targeted_circular_modes, build_point_access, eval_mode_shape,
    fill_rayleigh_radiation_weights, head_air_mass_mult, match_cylindrical_cavity_pairs,
    rhaouti_air_added_mass_ratio, update_baffled_piston_area_access, update_point_access,
};
use crate::math::{pad_to_simd, simd};
use crate::phs::{
    DiracJunction, FdnMixerKind, HelmholtzCavityPort, MalletContactSav, ModalAccess, ModalBank,
    ModalBankSpec, ModalDiscretization, ModalNonlinearity, PassiveSubsystem,
    PrimitiveUsageCounters, SubspaceFdnCoupler, UnitaryFdnBank,
};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

/// Upper physical audio modal ceiling strictly below the 18 kHz ultrasonic audit gate.
pub const MEMBRANOPHONE_MAX_AUDIO_HZ: f64 = 16_500.0;
/// Maximum supported sample rate for allocation-free FDN re-discretization.
pub const MEMBRANOPHONE_MAX_SR_HZ: f64 = 96_000.0;
/// Standard 16-channel `Fwht16` membranophone recital/concert hall FDN width.
pub const MEMBRANOPHONE_FDN_CHANNELS: usize = 16;

/// Exterior air added-mass loading law for a circular drumhead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AirLoadingLaw {
    /// Open or cylindrical shell drumhead monopole air-mass loading (`SnareDrum`, `Tom`, `BassDrum`).
    Monopole {
        /// Added-mass multiplier on `(0,1)` (`>= 1.0`).
        air_mass_01: f64,
    },
    /// Baffled kettle Rhaouti air added-mass ratio `mu(alpha, m) = coeff / alpha^exp` (`Timpani`, `Taiko`).
    RhaoutiKettle {
        /// Dimensionless air loading numerator coefficient.
        coeff: f64,
        /// Dimensionless Bessel-root decay exponent.
        exp: f64,
    },
}

/// Modal reference anchor used to tune a [`MembraneHead`]'s continuous frequency table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadTuningAnchor {
    /// Anchor fundamental frequency to axisymmetric `(0,1)` (`SnareDrum`, `Tom`, `BassDrum`).
    Mode01,
    /// Anchor pitched fundamental frequency to dipole `(1,1)` (`Timpani`, pitched kettle drums).
    Mode11,
}

/// Immutable physical geometry for one circular drumhead (`MembraneHead`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadGeometry {
    /// Head radius `R` (m).
    pub radius_m: f64,
    /// Head areal density `rho_s` (`kg / m^2`).
    pub areal_density_kg_m2: f64,
    /// Count of exact lowest circular Bessel modes before log-spaced upper modes.
    pub dense_modes: usize,
    /// Total modal count for this head.
    pub total_modes: usize,
    /// Maximum azimuthal Bessel order for dense mode table.
    pub max_bessel_order: usize,
    /// Maximum radial Bessel zero count per order for dense table.
    pub radial_count: usize,
    /// Target upper audio frequency `f_max` (Hz) solved analytically into `alpha_max`.
    pub f_max_hz: f64,
    /// Nominal design `(0,1)` fundamental frequency (Hz) used to size `alpha_max`.
    pub nominal_f01_hz: f64,
    /// Nominal flexural stiffness `B_s` used to size `alpha_max`.
    pub nominal_flex_stiffness: f64,
    /// Nominal exterior air added-mass multiplier on `(0,1)` (`>= 1.0`) used to size `alpha_max`.
    pub air_mass_01: f64,
    /// Small physical lug-tension azimuthal doublet split fraction.
    pub lug_split: f64,
    /// Optional nominal Berger quartic stretching modulus `alpha_nom` (`N / m^3`).
    pub berger_nominal_alpha: Option<f64>,
    /// DAFx25 drift-regulation rate `lambda` for Berger SAV (when enabled).
    pub berger_drift_lambda: f64,
    /// Radial baffle taper root for lumped cavity piston access (`<= 0` = unbaffled).
    pub piston_baffle_alpha: f64,
    /// Sign of piston volume displacement (`-1.0` when `+w` compresses enclosed cavity).
    pub piston_sign: f64,
    /// Physical finite contact-patch radius of the striking bead/mallet tip in meters
    /// (`~0.005` for a 10 mm hickory snare bead, `~0.018` for a 36 mm timpani felt mallet,
    /// `0.0` for un-struck resonant heads), regularizing the 2D membrane point-force singularity.
    pub strike_tip_radius_m: f64,
}

/// Physical per-`(m, n)` modal damping envelope and safety bounds for a [`MembraneHead`].
///
/// Supports both open/cylindrical drum shells ([`Self::cylindrical_shell`]) and baffled
/// copper kettle timpani ([`Self::timpani_kettle`]) without `Archetype` branches or hardcoded
/// damping floors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadDampingProfile {
    /// Lower damping clamp `sigma_min` (`s^-1`, e.g. `0.25` open shell, `0.50` timpani kettle).
    pub sigma_min_s_inv: f64,
    /// Optional upper damping clamp `sigma_max` (`s^-1`, e.g. `Some(260.0)` for timpani calfskin).
    pub sigma_max_s_inv: Option<f64>,
    /// Multiplier on higher axisymmetric `(0, n >= 2)` modes (`None` uses open-shell default
    /// `1.0 + 0.25 * (mono_damp_mult - 1.0).max(0.0)`).
    pub axisym_upper_mult: Option<f64>,
    /// Multiplier on higher radial overtone `(m >= 1, n >= 2)` modes (`1.0` open; `1.85` kettle).
    pub radial_overtone_mult: f64,
    /// Base multiplier on high azimuthal rim modes `(m >= 3, n == 1)` (`1.0` open; `1.35` kettle).
    pub high_azimuthal_base_mult: f64,
    /// Linear slope per azimuthal order above `m = 3` (`0.0` open; `0.14` kettle).
    pub high_azimuthal_slope: f64,
    /// Kelvin-Voigt viscoelastic plate-bending loss tangent `tan(delta_kv) >= 0` (`0.0` disabled;
    /// `~0.10–0.18` coated Mylar film), adding physical flexural dissipation
    /// `sigma_kv(f) = pi * f * tan(delta_kv) * (flex * nu^2) / (1 + flex * nu^2)`.
    pub kv_loss_tangent: f64,
}

impl HeadDampingProfile {
    /// Default damping profile for open/cylindrical shells (`SnareDrum`, `Tom`, `BassDrum`).
    #[inline]
    pub const fn cylindrical_shell() -> Self {
        Self {
            sigma_min_s_inv: 0.25,
            sigma_max_s_inv: None,
            axisym_upper_mult: None,
            radial_overtone_mult: 1.0,
            high_azimuthal_base_mult: 1.0,
            high_azimuthal_slope: 0.0,
            kv_loss_tangent: 0.0,
        }
    }

    /// Returns a copy with Kelvin-Voigt viscoelastic flexural bending loss tangent `tan_delta`.
    #[inline]
    pub const fn with_kv_loss_tangent(mut self, tan_delta: f64) -> Self {
        self.kv_loss_tangent = tan_delta;
        self
    }

    /// Baffled parabolic copper kettle damping profile for orchestral `Timpani` (`0.50..260 s^-1`,
    /// strong axisymmetric/radial-overtone suppression so `(1,1)` and `(2,1)` ring cleanly).
    #[inline]
    pub const fn timpani_kettle() -> Self {
        Self {
            sigma_min_s_inv: 0.50,
            sigma_max_s_inv: Some(260.0),
            axisym_upper_mult: Some(2.8),
            radial_overtone_mult: 1.85,
            high_azimuthal_base_mult: 1.35,
            high_azimuthal_slope: 0.14,
            kv_loss_tangent: 0.0,
        }
    }
}

impl Default for HeadDampingProfile {
    #[inline]
    fn default() -> Self {
        Self::cylindrical_shell()
    }
}

/// Optional bowl/baffle acoustic projection multipliers on low preferred circular modes
/// (`(1.0, 1.0, 1.0)` identity for cylindrical shells; parabolic copper bowl projection for `Timpani`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadRadiationProjection {
    /// Radiation multiplier on axisymmetric `(0,1)` mode (`1.0` cylindrical shell; `0.0` baffled kettle).
    pub mode01_scale: f64,
    /// Radiation multiplier on preferred dipole `(1,1)` fundamental (`1.0` cylindrical; `1.65` kettle).
    pub mode11_scale: f64,
    /// Radiation multiplier on preferred quadrupole `(2,1)` fifth (`1.0` cylindrical; `1.05` kettle).
    pub mode21_scale: f64,
}

impl HeadRadiationProjection {
    /// Identity projection (pure analytical Rayleigh weights with zero modal rescaling).
    #[inline]
    pub const fn identity() -> Self {
        Self {
            mode01_scale: 1.0,
            mode11_scale: 1.0,
            mode21_scale: 1.0,
        }
    }

    /// Parabolic copper kettle projection suppressing `(0,1)` while projecting `(1,1)` and `(2,1)`.
    #[inline]
    pub const fn timpani_kettle() -> Self {
        Self {
            mode01_scale: 0.0,
            mode11_scale: 1.65,
            mode21_scale: 1.05,
        }
    }
}

impl Default for HeadRadiationProjection {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

/// Live tunable SI physical parameters for one circular drumhead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadTuning {
    /// Reference modal frequency in Hz (`(0,1)` for [`HeadTuningAnchor::Mode01`], `(1,1)` for [`HeadTuningAnchor::Mode11`]).
    pub f01_hz: f64,
    /// Tuning reference mode anchor.
    pub anchor: HeadTuningAnchor,
    /// Exterior air added-mass loading law.
    pub air_loading: AirLoadingLaw,
    /// Base amplitude decay rate `sigma_0` (`s^-1`) at the anchor frequency.
    pub sigma0_s_inv: f64,
    /// Frequency-dependent viscoelastic damping exponent over dimensionless `nu = alpha / alpha0`.
    pub sigma_freq_exp: f64,
    /// Physical acoustic radiation damping multiplier on the axisymmetric `(0,1)` cavity thump.
    pub mono_damp_mult: f64,
    /// Per-`(m, n)` modal damping envelope and lower/upper safety clamps.
    pub damping: HeadDampingProfile,
    /// Flexural bending stiffness dispersion coefficient `B_s`.
    pub flex_stiffness: f64,
    /// Multiplier on nominal Berger quartic stretching stiffness (`0.0` if linear head).
    pub berger_scale: f64,
    /// Normalized nominal radial strike position `r_0 / R` (used when strike slots > 0).
    pub strike_r_frac: f64,
    /// Single-pass finite-distance 3D Rayleigh acoustic radiation pickup specification.
    pub pickup: RayleighPickupSpec,
    /// Optional bowl/baffle acoustic projection multipliers on `(0,1)`, `(1,1)`, `(2,1)`.
    pub rad_projection: HeadRadiationProjection,
}

/// Complete circular drumhead subsystem (`ModalBank` + optional Berger SAV + accesses + Rayleigh pickup).
#[derive(Clone, Debug)]
pub struct MembraneHead {
    /// Immutable physical geometry.
    pub geom: HeadGeometry,
    /// Circular Bessel normal mode descriptors.
    pub modes: Box<[CircularMembraneMode]>,
    /// Pre-allocated SIMD-padded passive `ModalBank`.
    pub bank: ModalBank,
    /// Mass-normalized baffled piston volume-displacement access into the enclosed shell cavity.
    pub area_acc: ModalAccess,
    /// Pre-allocated alternating spatial strike accesses (empty for un-struck resonant heads).
    pub strike_accesses: Box<[ModalAccess]>,
    /// Fixed deterministic `(dr, theta)` offsets for alternating strike slots.
    strike_offsets: Box<[(f64, f64)]>,
    /// Single-pass analytical 3D Rayleigh acoustic pressure projection weights (`[padded_len]`).
    pub rad_weights: Box<[f64]>,
    /// Pre-allocated Berger SAV gradient scratch (`[padded_len]`).
    pub g_berger: Box<[f64]>,
    /// Bilinear feedforward coefficient for physical 1-pole Rayleigh radiation impedance `s / (s + c_air / R)`.
    rad_z_b0: f64,
    /// Bilinear feedback pole for physical 1-pole Rayleigh radiation impedance `s / (s + c_air / R)`.
    rad_z_a1: f64,
    /// Previous surface radiation velocity sample for time-domain Rayleigh pressure differentiation.
    rad_z_prev_v: f64,
    /// Previous radiated acoustic pressure sample for time-domain Rayleigh radiation impedance.
    rad_z_prev_p: f64,
}

impl MembraneHead {
    /// Constructs a circular drumhead and synchronizes all discrete tables through the exact
    /// same `apply_tuning_in_place` path used by `prepare(sr)`, guaranteeing `new == prepare == from_params`.
    pub fn new(
        geom: HeadGeometry,
        tuning: &HeadTuning,
        strike_offsets: &[(f64, f64)],
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if geom.total_modes == 0
            || !geom.radius_m.is_finite()
            || geom.radius_m <= 0.0
            || !geom.areal_density_kg_m2.is_finite()
            || geom.areal_density_kg_m2 <= 0.0
        {
            return Err("MembraneHead requires finite positive geometry and non-zero mode count");
        }
        let modes = build_f_max_targeted_circular_modes(
            geom.dense_modes,
            geom.total_modes,
            geom.max_bessel_order,
            geom.radial_count,
            geom.nominal_f01_hz,
            geom.nominal_flex_stiffness,
            geom.air_mass_01,
            geom.f_max_hz.min(MEMBRANOPHONE_MAX_AUDIO_HZ),
            geom.radius_m,
            geom.areal_density_kg_m2,
            geom.lug_split,
        );
        let n = modes.len();
        let padded = pad_to_simd(n);
        let mut inv_m = Vec::with_capacity(n);
        for m in &modes {
            let am = head_air_mass_mult(m, geom.air_mass_01);
            inv_m.push(1.0 / (m.modal_mass_kg * am));
        }
        let nonlinear = geom.berger_nominal_alpha.map(|alpha_nom| {
            let gamma = build_berger_gamma(&modes, padded, geom.radius_m, geom.areal_density_kg_m2);
            ModalNonlinearity::QuarticStretching {
                alpha: alpha_nom * tuning.berger_scale.max(0.0),
                shift_c0: 1.0e-6,
                drift_lambda: geom.berger_drift_lambda.max(0.0),
                gamma,
                g_scratch: vec![0.0_f64; padded].into_boxed_slice(),
                r_sav: 0.0,
            }
        });
        let sigma_floor = tuning.damping.sigma_min_s_inv.max(0.05);
        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: vec![tuning.f01_hz.max(20.0); n],
                sigma_s_inv: vec![tuning.sigma0_s_inv.max(sigma_floor); n],
                inv_mass: inv_m,
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear,
            },
            sample_rate_hz,
        )?;
        let area_acc = build_baffled_piston_area_access(
            &modes,
            &bank.inv_mass,
            bank.padded_len,
            geom.piston_sign,
            geom.piston_baffle_alpha,
        );
        let strike_accesses: Box<[ModalAccess]> = strike_offsets
            .iter()
            .map(|&(dr, theta)| {
                let r = (tuning.strike_r_frac + dr).clamp(0.05, 0.88);
                let mut acc =
                    build_point_access(&modes, &bank.inv_mass, bank.padded_len, r, theta, 1.0);
                apply_strike_tip_aperture(&mut acc, &modes, geom.radius_m, geom.strike_tip_radius_m);
                acc
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let rad_weights = vec![0.0_f64; bank.padded_len].into_boxed_slice();
        let g_berger = vec![0.0_f64; bank.padded_len].into_boxed_slice();

        let mut head = Self {
            geom,
            modes: modes.into_boxed_slice(),
            bank,
            area_acc,
            strike_accesses,
            strike_offsets: strike_offsets.to_vec().into_boxed_slice(),
            rad_weights,
            g_berger,
            rad_z_b0: 1.0,
            rad_z_a1: 0.0,
            rad_z_prev_v: 0.0,
            rad_z_prev_p: 0.0,
        };
        head.apply_tuning_in_place(tuning, sample_rate_hz)?;
        Ok(head)
    }

    /// Re-applies SI tuning, air-mass loading, damping, Berger stiffness, piston/strike accesses,
    /// and single-pass finite-distance 3D Rayleigh radiation weights in place with zero heap allocations.
    pub fn apply_tuning_in_place(
        &mut self,
        tuning: &HeadTuning,
        sample_rate_hz: f64,
    ) -> Result<(), &'static str> {
        let alpha0 = self.modes[0].alpha.max(1.0);
        let f_cap = self.geom.f_max_hz.min(MEMBRANOPHONE_MAX_AUDIO_HZ);
        let mono_mult = tuning.mono_damp_mult.max(0.25);
        let flex = tuning.flex_stiffness.max(0.0);

        let air_mult_for = |m: &CircularMembraneMode| -> f64 {
            match tuning.air_loading {
                AirLoadingLaw::Monopole { air_mass_01 } => head_air_mass_mult(m, air_mass_01),
                AirLoadingLaw::RhaoutiKettle { coeff, exp } => {
                    1.0 + rhaouti_air_added_mass_ratio(m.alpha, m.m, coeff, exp).max(0.0)
                }
            }
        };

        // Compute anchor mode dimensionless dispersion factor so anchor mode lands exactly on f01_hz.
        let anchor_mode = match tuning.anchor {
            HeadTuningAnchor::Mode01 => self.modes[0],
            HeadTuningAnchor::Mode11 => self
                .modes
                .iter()
                .copied()
                .find(|m| m.m == 1 && m.n == 1 && !m.is_sine)
                .unwrap_or(self.modes[0]),
        };
        let nu_anchor = anchor_mode.alpha / alpha0;
        let anchor_factor = (nu_anchor / air_mult_for(&anchor_mode).sqrt())
            * (1.0 + flex * nu_anchor * nu_anchor).sqrt();
        let f_tension_base = tuning.f01_hz.max(15.0) / anchor_factor.max(1e-6);

        let sigma_min = tuning.damping.sigma_min_s_inv.max(0.05);
        for (k, m) in self.modes.iter().enumerate() {
            let nu = m.alpha / alpha0;
            let air_mult = air_mult_for(m);
            self.bank.inv_mass[k] = 1.0 / (m.modal_mass_kg * air_mult);
            let f = (f_tension_base / air_mult.sqrt())
                * nu
                * m.split_mult
                * (1.0 + flex * nu * nu).sqrt();
            self.bank.freq_hz[k] = f.min(f_cap);

            let mode_rad_mult = if m.m == 0 && m.n == 1 {
                mono_mult
            } else if m.m == 0 {
                tuning
                    .damping
                    .axisym_upper_mult
                    .unwrap_or_else(|| 1.0 + 0.25 * (mono_mult - 1.0).max(0.0))
                    .max(0.1)
            } else if m.n > 1 {
                tuning.damping.radial_overtone_mult.max(0.1)
            } else if m.m >= 3 {
                (tuning.damping.high_azimuthal_base_mult
                    + tuning.damping.high_azimuthal_slope * (m.m - 3) as f64)
                    .max(0.1)
            } else {
                1.0
            };
            let nu_damp = (m.alpha / anchor_mode.alpha.max(1.0)).max(0.25);
            let bend_frac = (flex * nu * nu) / (1.0 + flex * nu * nu);
            let sigma_kv = PI
                * self.bank.freq_hz[k]
                * tuning.damping.kv_loss_tangent.max(0.0)
                * bend_frac;
            let mut sig = (tuning.sigma0_s_inv * mode_rad_mult * nu_damp.powf(tuning.sigma_freq_exp)
                + sigma_kv)
                .max(sigma_min);
            if let Some(s_max) = tuning.damping.sigma_max_s_inv {
                sig = sig.min(s_max.max(sigma_min));
            }
            self.bank.sigma_s_inv[k] = sig;
        }

        if let (Some(alpha_nom), Some(ModalNonlinearity::QuarticStretching { alpha, .. })) = (
            self.geom.berger_nominal_alpha,
            &mut self.bank.nonlinear,
        ) {
            *alpha = alpha_nom * tuning.berger_scale.max(0.0);
        }
        self.bank.prepare(sample_rate_hz)?;
        self.bank.sync_sav_from_state();

        update_baffled_piston_area_access(
            &mut self.area_acc,
            &self.modes,
            &self.bank.inv_mass,
            self.geom.piston_sign,
            self.geom.piston_baffle_alpha,
        );
        for (s, &(dr, theta)) in self.strike_offsets.iter().enumerate() {
            let r = (tuning.strike_r_frac + dr).clamp(0.05, 0.88);
            update_point_access(
                &mut self.strike_accesses[s],
                &self.modes,
                &self.bank.inv_mass,
                r,
                theta,
                1.0,
            );
            apply_strike_tip_aperture(
                &mut self.strike_accesses[s],
                &self.modes,
                self.geom.radius_m,
                self.geom.strike_tip_radius_m,
            );
        }

        fill_rayleigh_radiation_weights(
            &mut self.rad_weights,
            &self.modes,
            &self.bank.freq_hz,
            &self.bank.inv_mass,
            tuning.pickup,
        );
        let proj = tuning.rad_projection;
        if proj != HeadRadiationProjection::identity() {
            for (k, m) in self.modes.iter().enumerate() {
                if m.m == 0 && m.n == 1 {
                    self.rad_weights[k] *= proj.mode01_scale;
                } else if m.m == 1 && m.n == 1 {
                    self.rad_weights[k] *= proj.mode11_scale;
                } else if m.m == 2 && m.n == 1 {
                    self.rad_weights[k] *= proj.mode21_scale;
                }
            }
        }
        // Single-pass physical circular drumhead acoustic radiation impedance across radius R:
        // `H_rad(s) = s / (s + c_air / R)`, `|H_rad(j*2*pi*f)| = kR / sqrt(1 + (kR)^2)`.
        // Paired with `sqrt(1 + (kR)^2)` in `fill_rayleigh_radiation_weights`, the combined
        // modal pressure transfer equals exact physical Rayleigh `kR * |Z_{m,n}|` identically
        // at every frequency while dynamically differentiating sub-fundamental velocity steps.
        let omega_c = 343.2 / self.geom.radius_m.max(0.02);
        let k_bilin = (0.5 * omega_c / sample_rate_hz.max(1000.0)).min(1.4).tan();
        self.rad_z_b0 = 1.0 / (1.0 + k_bilin);
        self.rad_z_a1 = (1.0 - k_bilin) / (1.0 + k_bilin);
        Ok(())
    }

    /// Updates continuous pitch ratio and immediately resynchronizes Berger SAV energy so
    /// pitch-bend transitions preserve strict Gate-G2/G3 passivity without phantom SAV jumps.
    pub fn set_pitch_ratio(&mut self, ratio: f64) {
        self.bank.set_pitch_ratio(ratio);
        self.bank.sync_sav_from_state();
    }

    /// Copies the live Berger SAV gradient into `self.g_berger` and returns `r_sav` (`0.0` if linear).
    #[inline]
    pub fn eval_berger_gradient(&mut self) -> f64 {
        if let Some((_, g, r_sav)) = self.bank.eval_sav_gradient() {
            let n = self.g_berger.len().min(g.len());
            self.g_berger[..n].copy_from_slice(&g[..n]);
            r_sav
        } else {
            self.g_berger.fill(0.0);
            0.0
        }
    }

    /// Scatters solved Berger SAV midpoint reaction `-r_berger_mid` and reflects modal + `r_sav` state.
    #[inline]
    pub fn scatter_berger_and_reflect(&mut self, r_berger_n: f64, r_berger_mid: f64, dt: f64) {
        if self.bank.nonlinear.is_some() {
            let level = self.bank.simd_level();
            simd::scatter_midpoint_f64(
                level,
                dt,
                -r_berger_mid,
                &self.bank.omega_prewarped,
                &self.bank.inv_mid_denom,
                &self.g_berger,
                &mut self.bank.q_mid,
                &mut self.bank.p_mid,
            );
            if let Some(ModalNonlinearity::QuarticStretching { r_sav, .. }) =
                &mut self.bank.nonlinear
            {
                *r_sav = 2.0 * r_berger_mid - r_berger_n;
            }
            self.bank.sav_steps_executed += 1;
        }
        self.bank.reflect_state_simd();
    }

    /// Computes exact physical midpoint dissipation + optional POMA-2025 r-SAV relaxation delta (J).
    #[inline]
    pub fn post_midpoint_dissipation_j(&mut self, dt: f64, lossless: bool) -> f64 {
        if lossless {
            return 0.0;
        }
        let modal_diss = self.bank.midpoint_dissipation_j(dt);
        if self.bank.nonlinear.is_some() {
            let sav_before = self.bank.sav_energy_j();
            self.bank.apply_rsav_relaxation(0.5 * modal_diss);
            // Signed r-SAV energy transfer: modal_diss + (sav_before - sav_after) >= 0.5 * modal_diss >= 0.
            let rsav_diss = sav_before - self.bank.sav_energy_j();
            modal_diss + rsav_diss
        } else {
            modal_diss
        }
    }

    /// Evaluates raw finite-distance 3D Rayleigh surface velocity projection via adaptive SIMD.
    #[inline]
    pub fn radiate(&self) -> f64 {
        simd::dot_f64(self.bank.simd_level(), &self.rad_weights, &self.bank.p)
    }

    /// Evaluates single-pass Rayleigh acoustic pressure by applying the drumhead's physical
    /// finite-baffle acoustic radiation impedance `H_rad(s) = s / (s + c_air / R)` ONCE in
    /// the time domain (`|H_rad| = kR / sqrt(1 + (kR)^2)`), paired identically with
    /// `sqrt(1 + (kR)^2)` in `rad_weights` for exact Rayleigh `kR * |Z_{m,n}|` pressure scaling.
    #[inline]
    pub fn radiate_pressure(&mut self) -> f64 {
        let v = self.radiate();
        let p = self.rad_z_b0 * (v - self.rad_z_prev_v) + self.rad_z_a1 * self.rad_z_prev_p;
        self.rad_z_prev_v = v;
        self.rad_z_prev_p = p;
        p
    }

    /// Magnitude `|H_rad(j * 2*pi*f)| = kR / sqrt(1 + (kR)^2)` matching [`Self::radiate_pressure`].
    #[inline]
    pub fn radiation_impedance_mag(&self, freq_hz: f64) -> f64 {
        let fc = 343.2 / (TAU * self.geom.radius_m.max(0.02));
        let r = freq_hz.max(0.0) / fc;
        r / (1.0 + r * r).sqrt()
    }

    /// Returns exact `(linear_j, nonlinear_sav_j)` Hamiltonian energy stored in this head.
    #[inline]
    pub fn energy_parts_j(&self) -> (f64, f64) {
        let sav = self.bank.sav_energy_j();
        let lin = (self.bank.hamiltonian_energy_j() - sav).max(0.0);
        (lin, sav)
    }

    /// Resets modal, SAV, and acoustic radiation impedance state without allocating.
    pub fn reset(&mut self) {
        self.bank.reset();
        self.rad_z_prev_v = 0.0;
        self.rad_z_prev_p = 0.0;
    }

    /// Toggles lossless Hamiltonian audit mode.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.bank.set_lossless_audit(enabled);
    }
}

/// Applies the physical circular contact-patch spatial aperture envelope `1 / (1 + u^2)`
/// (`u = 0.5 * alpha * tip_radius_m / head_radius_m`) to a strike [`ModalAccess`], regularizing
/// the 2D membrane Dirac point-force singularity passively without heap allocation.
#[inline]
fn apply_strike_tip_aperture(
    access: &mut ModalAccess,
    modes: &[CircularMembraneMode],
    head_radius_m: f64,
    tip_radius_m: f64,
) {
    if !tip_radius_m.is_finite() || tip_radius_m <= 0.0 {
        return;
    }
    let ratio = 0.5 * tip_radius_m / head_radius_m.max(0.02);
    let n = modes.len().min(access.phi.len());
    let mut eff = 0.0_f64;
    for k in 0..n {
        let u = modes[k].alpha * ratio;
        let patch = 1.0 / (1.0 + u * u);
        access.phi[k] *= patch;
        eff += access.phi[k] * access.phi[k];
    }
    access.eff_inv_mass = eff;
}

/// Physical specification for an optional coupled cylindrical wood/metal drum shell wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShellWallSpec {
    /// Number of elastic shell-wall ovalizing/bending modes (e.g. `32`).
    pub n_modes: usize,
    /// Outer shell radius `R` (m).
    pub radius_m: f64,
    /// Shell axial depth `H` (m).
    pub depth_m: f64,
    /// Shell wall areal density `rho_wall` (`kg / m^2`, e.g. `4.2` for 6 mm maple, `8.5` for 1 mm brass).
    pub areal_density_kg_m2: f64,
    /// Lowest cylindrical shell-wall resonance frequency (Hz, e.g. `275.0`).
    pub f_min_hz: f64,
    /// Highest cylindrical shell-wall resonance frequency (Hz, e.g. `880.0`).
    pub f_max_hz: f64,
    /// Base amplitude decay rate `sigma_0` (`s^-1`) at `f_min_hz`.
    pub sigma0_s_inv: f64,
    /// Frequency-dependent wood/metal internal damping slope exponent.
    pub sigma_freq_exp: f64,
    /// Bearing-edge rim Givens coupling angle to top head modes at 48 kHz (`rad`).
    pub rim_couple_angle_48k: f64,
    /// Internal radial-pressure Givens coupling angle to frequency-matched cylindrical cavity modes at 48 kHz (`rad`).
    pub cavity_couple_angle_48k: f64,
    /// Effective radial breathing fraction coupling lumped internal cavity pressure `p_cav` to shell wall modes (`>= 0`).
    pub cavity_pressure_coupling: f64,
    /// Acoustic shell radiation gain scalar.
    pub rad_gain: f64,
    /// Microphone normalized radial projection used for phase-coherent rim polarity alignment.
    pub mic_r_frac: f64,
    /// Microphone azimuthal angle (rad) used for phase-coherent rim polarity alignment.
    pub mic_theta: f64,
}

/// Coupled cylindrical drum shell-wall modal resonator (`~275–880 Hz` wood/brass/copper body).
///
/// Exchanges energy conservatively via:
/// 1. Bidirectional internal shell cavity-pressure port [`Self::area_acc`] (directly driven by
///    lumped `p_cav` inside the drum's Schur solve with exact Gate-G2/G3 conservation), and
/// 2. Orthogonal 2-way Givens wave ports with geometry-matched top-head rim modes and
///    frequency-matched (`<= 35%` detuning) cylindrical air-cavity cross-modes.
#[derive(Clone, Debug)]
pub struct CylindricalShellWall {
    /// Passive shell-wall modal bank.
    pub bank: ModalBank,
    /// Mass-normalized radial breathing volume-displacement access for enclosed `p_cav` coupling.
    pub area_acc: ModalAccess,
    /// Geometry-invariant matched top-head rim mode index per shell mode (`usize::MAX` if unmatched).
    pub rim_head_modes: Box<[usize]>,
    /// Frequency-matched cylindrical cavity mode index per shell mode (`usize::MAX` if no mode within 35%).
    pub cavity_modes: Box<[usize]>,
    /// Analytical cylindrical Rayleigh radiation weights (`[padded_len]`).
    pub rad_weights: Box<[f64]>,
    /// Physical bearing-edge azimuthal radiation polarities matching the concert microphone.
    rad_signs: Box<[f64]>,
    /// Logical mode count.
    pub n_modes: usize,
    /// Shell radius `R` (m).
    pub radius_m: f64,
    /// Shell axial depth `H` (m).
    pub depth_m: f64,
    /// Shell wall areal density `rho_wall` (`kg / m^2`).
    pub areal_density_kg_m2: f64,
    /// Reference lower frequency for damping law.
    pub f_min_hz: f64,
    /// Bearing-edge rim Givens coupling angle at 48 kHz.
    pub rim_couple_angle_48k: f64,
    /// Precomputed per-mode inhomogeneous bearing-edge Givens cosines (`[n_modes]`).
    rim_cos: Box<[f64]>,
    /// Precomputed per-mode inhomogeneous bearing-edge Givens sines (`[n_modes]`).
    rim_sin: Box<[f64]>,
    /// Sample rate at which `rim_cos` / `rim_sin` were prepared.
    prepared_sr: f64,
    /// Cavity cross-mode Givens coupling angle at 48 kHz.
    pub cavity_couple_angle_48k: f64,
    /// Acoustic radiation gain scalar.
    pub rad_gain: f64,
}

impl CylindricalShellWall {
    /// Constructs a coupled cylindrical shell-wall modal bank matched to `top_modes` (and optional `cavity_freqs_hz`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spec: ShellWallSpec,
        top_modes: &[CircularMembraneMode],
        nom_top_f01_hz: f64,
        nom_top_flex: f64,
        nom_top_air_mass_01: f64,
        cavity_freqs_hz: Option<&[f64]>,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if !spec.radius_m.is_finite()
            || spec.radius_m <= 0.0
            || !spec.depth_m.is_finite()
            || spec.depth_m <= 0.0
            || !spec.areal_density_kg_m2.is_finite()
            || spec.areal_density_kg_m2 <= 0.0
            || top_modes.is_empty()
        {
            return Err("CylindricalShellWall requires finite positive geometry, density, and non-empty top_modes");
        }
        let nm = spec.n_modes.max(4);
        let f_lo = spec.f_min_hz.max(80.0);
        let f_hi = spec.f_max_hz.max(f_lo + 40.0).min(MEMBRANOPHONE_MAX_AUDIO_HZ);
        let mut freqs = Vec::with_capacity(nm);
        let mut sigmas = Vec::with_capacity(nm);
        for k in 0..nm {
            let u = k as f64 / (nm - 1) as f64;
            // Golden-ratio quasi-random detuning prevents periodic metallic comb lines while
            // preserving smooth wood/brass shell body density across ~275–880 Hz.
            let jitter = (((k as f64 * 1.618_033_988_75).fract()) - 0.5) * 0.018;
            let f = f_lo * (f_hi / f_lo).powf((u + jitter).clamp(0.0, 1.0));
            freqs.push(f);
            let s = spec.sigma0_s_inv * (f / f_lo).powf(spec.sigma_freq_exp);
            sigmas.push(s.max(5.0));
        }

        let bank = ModalBank::from_spec(
            ModalBankSpec {
                freq_hz: freqs.clone(),
                sigma_s_inv: sigmas,
                inv_mass: vec![1.0; nm],
                discretization: ModalDiscretization::PrewarpedCayley,
                nonlinear: None,
            },
            sample_rate_hz,
        )?;

        // Geometry-invariant 1-to-1 unique top-head rim mode matching using caller's air_mass_01.
        let alpha0 = top_modes[0].alpha.max(1.0);
        let air_s = nom_top_air_mass_01.max(1.0).sqrt();
        let top_nom_hz = |m: &CircularMembraneMode| -> f64 {
            let nu = m.alpha / alpha0;
            nom_top_f01_hz * air_s * nu * m.split_mult * (1.0 + nom_top_flex * nu * nu).sqrt()
        };
        let mut used_head = vec![false; top_modes.len()];
        let mut rim_head_modes = Vec::with_capacity(nm);
        for &fs in &freqs {
            let best = (0..top_modes.len())
                .filter(|&i| !used_head[i] && top_modes[i].m >= 1)
                .min_by(|&a, &b| {
                    (top_nom_hz(&top_modes[a]) - fs)
                        .abs()
                        .total_cmp(&(top_nom_hz(&top_modes[b]) - fs).abs())
                });
            if let Some(idx) = best {
                used_head[idx] = true;
                rim_head_modes.push(idx);
            } else {
                rim_head_modes.push(usize::MAX);
            }
        }

        // Frequency-matched cylindrical cavity mode pairing: only couple cavity modes within 35%
        // of the shell mode's frequency so low-mid shell modes never cross-couple to >1.5 kHz air modes.
        let cavity_modes = if let Some(cf) = cavity_freqs_hz {
            let mut used_cav = vec![false; cf.len()];
            let mut cm = Vec::with_capacity(nm);
            for &fs in &freqs {
                let best = (0..cf.len())
                    .filter(|&i| !used_cav[i] && ((cf[i] - fs).abs() / fs.max(1.0)) <= 0.35)
                    .min_by(|&a, &b| (cf[a] - fs).abs().total_cmp(&(cf[b] - fs).abs()));
                if let Some(idx) = best {
                    used_cav[idx] = true;
                    cm.push(idx);
                } else {
                    cm.push(usize::MAX);
                }
            }
            cm.into_boxed_slice()
        } else {
            Box::new([])
        };

        let mut rad_signs = Vec::with_capacity(nm);
        for (k, &hk) in rim_head_modes.iter().enumerate() {
            let s = if hk < top_modes.len() {
                let shape = eval_mode_shape(&top_modes[hk], spec.mic_r_frac, spec.mic_theta);
                if shape >= 0.0 { 1.0 } else { -1.0 }
            } else if k % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            rad_signs.push(s);
        }
        let rad_signs = rad_signs.into_boxed_slice();

        // Physical radial breathing cavity-pressure port `area_acc` derived from shell wall area
        // `A_wall = 2 * pi * R * H` and modal mass `m_wall = 0.5 * rho_wall * A_wall`.
        let wall_area = TAU * spec.radius_m * spec.depth_m;
        let modal_mass = (0.5 * spec.areal_density_kg_m2 * wall_area).max(1e-4);
        let mut area_phi = vec![0.0_f64; bank.padded_len];
        let base_area_gain =
            -spec.cavity_pressure_coupling.max(0.0) * (wall_area / (nm as f64).sqrt()) / modal_mass.sqrt();
        for (k, &f) in freqs.iter().enumerate() {
            // Smooth modal breathing taper: for a rigid 6 mm maple drum shell (`380-680 Hz`),
            // acoustic wavelengths (`0.5-0.9 m`) exceed shell depth (`0.14 m`), so uniform internal
            // cavity pressure excites the full ovalizing shell band cleanly.
            let taper = 1.0 / (1.0 + 0.12 * ((f / f_lo) - 1.0).max(0.0));
            area_phi[k] = base_area_gain * taper;
        }
        let area_acc = ModalAccess::from_normalized(&area_phi, bank.padded_len);

        let mut rad_weights = vec![0.0_f64; bank.padded_len].into_boxed_slice();
        Self::fill_shell_rad_weights(
            &mut rad_weights,
            &bank.freq_hz,
            &rad_signs,
            nm,
            spec.radius_m,
            spec.depth_m,
            spec.areal_density_kg_m2,
        );

        let rim_angle = spec.rim_couple_angle_48k.clamp(0.0, 0.35);
        let mut rim_cos = vec![1.0_f64; nm].into_boxed_slice();
        let mut rim_sin = vec![0.0_f64; nm].into_boxed_slice();
        Self::fill_rim_givens(&mut rim_cos, &mut rim_sin, rim_angle, sample_rate_hz);

        Ok(Self {
            bank,
            area_acc,
            rim_head_modes: rim_head_modes.into_boxed_slice(),
            cavity_modes,
            rad_weights,
            rad_signs,
            n_modes: nm,
            radius_m: spec.radius_m,
            depth_m: spec.depth_m,
            areal_density_kg_m2: spec.areal_density_kg_m2,
            f_min_hz: f_lo,
            rim_couple_angle_48k: rim_angle,
            rim_cos,
            rim_sin,
            prepared_sr: sample_rate_hz.max(1000.0),
            cavity_couple_angle_48k: spec.cavity_couple_angle_48k.clamp(0.0, 0.35),
            rad_gain: spec.rad_gain.max(0.0),
        })
    }

    fn fill_rim_givens(
        rim_cos: &mut [f64],
        rim_sin: &mut [f64],
        rim_couple_angle_48k: f64,
        sample_rate_hz: f64,
    ) {
        let sr_scale = (48_000.0 / sample_rate_hz.max(1000.0)).sqrt();
        for k in 0..rim_cos.len().min(rim_sin.len()) {
            // Physically non-uniform circumferential bearing-edge impedance across lug casings,
            // ply seam, and strainer hardware (`0.55..1.45x` around mean `rim_couple_angle_48k`):
            // prevents degenerate 40-mode coherent Rabi beating while preserving exact `||p||^2`.
            let frac = ((k as f64 + 0.5) * 0.618_033_988_75).fract();
            let ang_k = (rim_couple_angle_48k * (0.55 + 0.90 * frac) * sr_scale).clamp(0.0, FRAC_PI_4);
            let (s, c) = ang_k.sin_cos();
            rim_sin[k] = s;
            rim_cos[k] = c;
        }
    }

    fn fill_shell_rad_weights(
        out: &mut [f64],
        freqs_hz: &[f64],
        rad_signs: &[f64],
        nm: usize,
        radius_m: f64,
        depth_m: f64,
        areal_density_kg_m2: f64,
    ) {
        const C_AIR: f64 = 343.2;
        let wall_area = TAU * radius_m * depth_m;
        let modal_mass = (0.5 * areal_density_kg_m2 * wall_area).max(1e-4);
        // Physical cylindrical acoustic radiation velocity-to-pressure scaling `(A_wall / R) / sqrt(m_wall)`.
        let geom_scale = 2.0 * (wall_area / radius_m.max(0.02)) / modal_mass.sqrt();
        let n_m1 = nm.saturating_sub(1).max(1) as f64;
        for k in 0..nm.min(out.len()).min(freqs_hz.len()) {
            let f = freqs_hz[k].max(80.0);
            let kr = (TAU * f / C_AIR) * radius_m;
            let rad_eff = kr / (1.0 + kr * kr).sqrt();
            // Higher circumferential shell-bending modes exhibit mild local multipole
            // cancellation while keeping full 400-650 Hz maple shell warmth and projection.
            let u_band = k as f64 / n_m1;
            let multipole_taper = (1.0 - 0.22 * u_band * u_band).max(0.50);
            let sgn = rad_signs.get(k).copied().unwrap_or(1.0);
            out[k] = sgn * geom_scale * rad_eff * multipole_taper;
        }
        let tail_start = nm.min(out.len());
        for v in &mut out[tail_start..] {
            *v = 0.0;
        }
    }

    /// Updates damping, coupling angles, and radiation gain in place without allocating.
    pub fn update_in_place(
        &mut self,
        sigma0_s_inv: f64,
        sigma_freq_exp: f64,
        rim_couple_angle_48k: f64,
        cavity_couple_angle_48k: f64,
        rad_gain: f64,
        sample_rate_hz: f64,
    ) -> Result<(), &'static str> {
        for k in 0..self.n_modes {
            let f = self.bank.freq_hz[k].max(self.f_min_hz);
            let s = sigma0_s_inv * (f / self.f_min_hz).powf(sigma_freq_exp);
            self.bank.sigma_s_inv[k] = s.max(5.0);
        }
        self.rim_couple_angle_48k = rim_couple_angle_48k.clamp(0.0, 0.35);
        self.cavity_couple_angle_48k = cavity_couple_angle_48k.clamp(0.0, 0.35);
        self.rad_gain = rad_gain.max(0.0);
        self.bank.prepare(sample_rate_hz)?;
        Self::fill_rim_givens(
            &mut self.rim_cos,
            &mut self.rim_sin,
            self.rim_couple_angle_48k,
            sample_rate_hz,
        );
        self.prepared_sr = sample_rate_hz.max(1000.0);
        Self::fill_shell_rad_weights(
            &mut self.rad_weights,
            &self.bank.freq_hz,
            &self.rad_signs,
            self.n_modes,
            self.radius_m,
            self.depth_m,
            self.areal_density_kg_m2,
        );
        Ok(())
    }

    /// Performs orthogonal 2-way Givens exchange with `top_bank` (bearing-edge rim) and
    /// frequency-matched `cavity_bank` modes after `self.bank` has already been advanced
    /// (e.g., via simultaneous `p_cav` Schur midpoint stepping), returning `(shell_rad_out, dirac_solves)`.
    pub fn exchange_rim_and_cavity_givens(
        &mut self,
        top_bank: &mut ModalBank,
        mut cavity_bank: Option<&mut ModalBank>,
        sample_rate_hz: f64,
    ) -> (f64, u64) {
        let sr_clamped = sample_rate_hz.max(1000.0);
        let sr_scale = (48_000.0 / sr_clamped).sqrt();
        let has_rim = self.rim_couple_angle_48k > 0.0;
        if has_rim && (sr_clamped - self.prepared_sr).abs() > 1e-6 {
            Self::fill_rim_givens(
                &mut self.rim_cos,
                &mut self.rim_sin,
                self.rim_couple_angle_48k,
                sr_clamped,
            );
            self.prepared_sr = sr_clamped;
        }
        let ang_cav = (self.cavity_couple_angle_48k * sr_scale).clamp(0.0, FRAC_PI_4);
        let (sc_s, sc_c) = ang_cav.sin_cos();
        let mut solves = 0_u64;

        for k in 0..self.n_modes {
            if self.bank.omega_prewarped[k] <= 0.0 {
                continue;
            }
            let mut ps = self.bank.p[k];
            if has_rim {
                let hk = self.rim_head_modes[k];
                if hk < top_bank.padded_len && top_bank.omega_prewarped[hk] > 0.0 {
                    let (ph, ps1) =
                        DiracJunction::givens_2way(self.rim_cos[k], self.rim_sin[k], top_bank.p[hk], ps);
                    top_bank.p[hk] = ph;
                    ps = ps1;
                    solves += 1;
                }
            }
            if ang_cav > 0.0
                && let Some(ref mut cb) = cavity_bank
                && k < self.cavity_modes.len()
            {
                let ck = self.cavity_modes[k];
                if ck < cb.padded_len && cb.omega_prewarped[ck] > 0.0 {
                    let (pc, ps2) = DiracJunction::givens_2way(sc_c, sc_s, cb.p[ck], ps);
                    cb.p[ck] = pc;
                    ps = ps2;
                    solves += 1;
                }
            }
            self.bank.p[k] = ps;
        }
        let rad = self.radiate();
        (rad, solves)
    }

    /// Evaluates scaled cylindrical shell wall acoustic radiation via adaptive SIMD.
    #[inline]
    pub fn radiate(&self) -> f64 {
        self.rad_gain * simd::dot_f64(self.bank.simd_level(), &self.rad_weights, &self.bank.p)
    }

    /// Standalone shell step (for drums not coupling `area_acc` into the lumped `p_cav` Schur port).
    pub fn step_coupled_with_dissipation(
        &mut self,
        top_bank: &mut ModalBank,
        cavity_bank: Option<&mut ModalBank>,
        sample_rate_hz: f64,
    ) -> (f64, f64, u64) {
        let diss = self.bank.step_exact_simd_with_dissipation(None);
        let (rad, solves) = self.exchange_rim_and_cavity_givens(top_bank, cavity_bank, sample_rate_hz);
        (rad, diss, solves)
    }

    /// Exact stored Hamiltonian energy (J).
    #[inline]
    pub fn energy_j(&self) -> f64 {
        self.bank.hamiltonian_energy_j()
    }

    /// Resets shell wall modal state without allocating.
    pub fn reset(&mut self) {
        self.bank.reset();
    }

    /// Toggles lossless Hamiltonian audit mode.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.bank.set_lossless_audit(enabled);
    }
}

/// Physical specification for a drum's enclosed air cavity (`HelmholtzCavityPort` + optional 3D cylindrical modes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShellCavitySpec {
    /// Enclosed shell/kettle radius `R` (m).
    pub radius_m: f64,
    /// Enclosed cylindrical shell depth `H` (m, ignored if `volume_m3_override` is `Some`).
    pub depth_m: f64,
    /// Optional explicit air cavity volume `V_0` (`m^3`, e.g. parabolic copper kettle).
    pub volume_m3_override: Option<f64>,
    /// Air vent grommet radius `r_vent` (m).
    pub vent_radius_m: f64,
    /// Air vent effective acoustic neck length `L_eff` (m).
    pub vent_length_m: f64,
    /// Physical vent radiation inertia LP cutoff (Hz).
    pub vent_lp_cutoff_hz: f64,
    /// Number of cylindrical Neumann air-column modes (`0` disables 3D cross-modes, `48` for dual-head shells).
    pub cylindrical_mode_count: usize,
    /// Nominal top head `(0,1)` frequency for geometry-invariant dual-head cavity pairing.
    pub nom_top_f01_hz: f64,
    /// Nominal bottom/top tuning ratio for geometry-invariant cavity pairing.
    pub nom_bottom_ratio: f64,
    /// Nominal top flexural stiffness for geometry-invariant cavity pairing.
    pub nom_top_flex: f64,
    /// Nominal bottom flexural stiffness for geometry-invariant cavity pairing.
    pub nom_bottom_flex: f64,
    /// Nominal top head `(0,1)` exterior air-mass multiplier.
    pub nom_top_air_mass_01: f64,
    /// Nominal bottom head `(0,1)` exterior air-mass multiplier.
    pub nom_bottom_air_mass_01: f64,
}

/// Canonical 48 cylindrical Neumann roots `(a'_{m,n}, axial_order l)` for enclosed cylindrical drum shells.
const CYLINDRICAL_NEUMANN_ROOTS: [(f64, usize); 48] = [
    (1.8412, 0), (1.8412, 0), (3.0542, 0), (3.0542, 0),
    (3.8317, 0), (0.0000, 1), (4.2012, 0), (4.2012, 0),
    (1.8412, 1), (1.8412, 1), (5.3176, 0), (5.3176, 0),
    (3.0542, 1), (3.0542, 1), (6.4156, 0), (3.8317, 1),
    (4.2012, 1), (5.3314, 1), (6.7061, 0), (7.5013, 0),
    (5.3176, 1), (0.0000, 2), (1.8412, 2), (8.5778, 0),
    (6.4156, 1), (3.0542, 2), (9.6474, 0), (7.5013, 1),
    (4.2012, 2), (10.7114, 0), (8.5778, 1), (5.3176, 2),
    (11.7709, 0), (0.0000, 3), (1.8412, 3), (9.6474, 1),
    (6.4156, 2), (12.8265, 0), (3.0542, 3), (10.7114, 1),
    (7.5013, 2), (13.8788, 0), (4.2012, 3), (11.7709, 1),
    (8.5778, 2), (0.0000, 4), (14.8636, 0), (5.3176, 3),
];

/// Enclosed drum air cavity uniting lumped [`HelmholtzCavityPort`] with optional cylindrical
/// Neumann acoustic air modes and geometry-invariant dual-head modal pairing.
#[derive(Clone, Debug)]
pub struct ShellCavity {
    /// Bulk cavity air volume `V_0` (`m^3`).
    pub volume_m3: f64,
    /// Nominal unscaled bulk air stiffness `rho_0 * c^2 / V_0` matching `HelmholtzCavityPort::from_geometry`.
    k_air_nom: f64,
    /// Lumped 0D compressible air cavity + vent port.
    pub port: HelmholtzCavityPort,
    /// Optional 3D cylindrical Neumann acoustic mode bank.
    pub mode_bank: Option<ModalBank>,
    /// Matched top-head mode indices for cylindrical cross-mode exchange.
    pub pair_top: Box<[usize]>,
    /// Matched bottom-head mode indices for cylindrical cross-mode exchange.
    pub pair_bottom: Box<[usize]>,
    /// Non-axisymmetric cross-mode Givens coupling angle at 48 kHz (`rad`).
    pub cross_mode_angle_48k: f64,
    /// Precomputed per-mode cylindrical Neumann-Dirichlet modal overlap Givens cosines.
    cross_cos: Box<[f64]>,
    /// Precomputed per-mode cylindrical Neumann-Dirichlet modal overlap Givens sines.
    cross_sin: Box<[f64]>,
    /// Sample rate at which `cross_cos` / `cross_sin` were prepared.
    prepared_sr: f64,
    /// Previous vent volume velocity `u_h_mid` for physical radiation acceleration `dU/dt`.
    pub prev_u_h: f64,
    /// Smoothed vent acceleration state (physical acoustic vent inertia LP).
    pub vent_lp: f64,
    /// Vent acoustic inertia LP cutoff (Hz).
    pub vent_lp_cutoff_hz: f64,
}

impl ShellCavity {
    /// Builds a lumped + optional cylindrical shell air cavity.
    pub fn new(
        spec: ShellCavitySpec,
        coupling_scale: f64,
        vent_resistance: f64,
        cross_mode_angle_48k: f64,
        top_modes: &[CircularMembraneMode],
        bottom_modes: Option<&[CircularMembraneMode]>,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        if !spec.radius_m.is_finite()
            || spec.radius_m <= 0.0
            || !spec.vent_radius_m.is_finite()
            || spec.vent_radius_m <= 0.0
            || !spec.vent_length_m.is_finite()
            || spec.vent_length_m <= 0.0
            || (spec.volume_m3_override.is_none() && (!spec.depth_m.is_finite() || spec.depth_m <= 0.0))
            || spec.volume_m3_override.is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err("ShellCavity requires finite positive radius, volume/depth, and vent geometry");
        }
        let vol = spec
            .volume_m3_override
            .unwrap_or(PI * spec.radius_m * spec.radius_m * spec.depth_m)
            .max(1e-6);
        let vent_area = PI * spec.vent_radius_m * spec.vent_radius_m;
        let mut port =
            HelmholtzCavityPort::from_geometry(vol, vent_area, spec.vent_length_m, vent_resistance);
        let k_air_nom = port.k_air;
        port.k_air = k_air_nom * coupling_scale.max(0.01);
        port.prepare(sample_rate_hz)?;

        let n_cyl = spec.cylindrical_mode_count.min(CYLINDRICAL_NEUMANN_ROOTS.len());
        let (mode_bank, pair_top, pair_bottom) = if n_cyl > 0 {
            const C_AIR: f64 = 343.2;
            let mut freqs = Vec::with_capacity(n_cyl);
            let mut sigmas = Vec::with_capacity(n_cyl);
            for (idx, &(ap, l)) in CYLINDRICAL_NEUMANN_ROOTS[..n_cyl].iter().enumerate() {
                let kr = ap / spec.radius_m.max(0.02);
                let kz = l as f64 * PI / spec.depth_m.max(0.02);
                let split = if idx % 2 == 1 { 1.005 } else { 0.996 };
                let f = ((C_AIR / TAU) * kr.hypot(kz) * split).clamp(220.0, 6_400.0);
                freqs.push(f);
                sigmas.push(65.0 + 0.048 * f);
            }
            let bank = ModalBank::from_spec(
                ModalBankSpec {
                    freq_hz: freqs,
                    sigma_s_inv: sigmas,
                    inv_mass: vec![1.0; n_cyl],
                    discretization: ModalDiscretization::PrewarpedCayley,
                    nonlinear: None,
                },
                sample_rate_hz,
            )?;
            let (pt, pb) = if let Some(bot) = bottom_modes {
                match_cylindrical_cavity_pairs(
                    top_modes,
                    bot,
                    n_cyl,
                    spec.nom_top_f01_hz,
                    spec.nom_bottom_ratio,
                    spec.nom_top_flex,
                    spec.nom_bottom_flex,
                    spec.nom_top_air_mass_01,
                    spec.nom_bottom_air_mass_01,
                    2_200.0,
                    (1_600.0, 5_800.0),
                )
            } else {
                let pt = (0..n_cyl).map(|k| (k + 1).min(top_modes.len().saturating_sub(1))).collect();
                (pt, Vec::new())
            };
            (Some(bank), pt.into_boxed_slice(), pb.into_boxed_slice())
        } else {
            (None, Vec::new().into_boxed_slice(), Vec::new().into_boxed_slice())
        };

        let cross_ang = cross_mode_angle_48k.clamp(0.0, 0.45);
        let n_cross = pair_top.len();
        let mut cross_cos = vec![1.0_f64; n_cross].into_boxed_slice();
        let mut cross_sin = vec![0.0_f64; n_cross].into_boxed_slice();
        Self::fill_cross_givens(&mut cross_cos, &mut cross_sin, cross_ang, sample_rate_hz);

        Ok(Self {
            volume_m3: vol,
            k_air_nom,
            port,
            mode_bank,
            pair_top,
            pair_bottom,
            cross_mode_angle_48k: cross_ang,
            cross_cos,
            cross_sin,
            prepared_sr: sample_rate_hz.max(1000.0),
            prev_u_h: 0.0,
            vent_lp: 0.0,
            vent_lp_cutoff_hz: spec.vent_lp_cutoff_hz.max(40.0),
        })
    }

    fn fill_cross_givens(
        cross_cos: &mut [f64],
        cross_sin: &mut [f64],
        cross_mode_angle_48k: f64,
        sample_rate_hz: f64,
    ) {
        let sr_scale = (48_000.0 / sample_rate_hz.max(1000.0)).sqrt();
        for j in 0..cross_cos.len().min(cross_sin.len()) {
            // Physically varying Neumann-to-Dirichlet radial/axial overlap across cylindrical
            // air modes (`0.60..1.40x` around mean `cross_mode_angle_48k`): prevents degenerate
            // uniform Rabi splitting while preserving exact orthogonal `||p||^2` conservation.
            let frac = ((j as f64 + 0.5) * 0.754_877_666_25).fract();
            let ang_j = (cross_mode_angle_48k * (0.60 + 0.80 * frac) * sr_scale).clamp(0.0, 0.45);
            let (s, c) = ang_j.sin_cos();
            cross_sin[j] = s;
            cross_cos[j] = c;
        }
    }

    /// Updates bulk stiffness, vent resistance, and cross-mode coupling without allocating.
    pub fn update_in_place(
        &mut self,
        coupling_scale: f64,
        vent_resistance: f64,
        cross_mode_angle_48k: f64,
        sample_rate_hz: f64,
    ) -> Result<(), &'static str> {
        self.port.k_air = self.k_air_nom * coupling_scale.max(0.01);
        self.port.r_h = vent_resistance.max(0.0);
        self.port.prepare(sample_rate_hz)?;
        self.cross_mode_angle_48k = cross_mode_angle_48k.clamp(0.0, 0.45);
        Self::fill_cross_givens(
            &mut self.cross_cos,
            &mut self.cross_sin,
            self.cross_mode_angle_48k,
            sample_rate_hz,
        );
        self.prepared_sr = sample_rate_hz.max(1000.0);
        if let Some(ref mut cb) = self.mode_bank {
            cb.prepare(sample_rate_hz)?;
        }
        Ok(())
    }

    /// Updates lumped Helmholtz state from solved midpoint pressure `p_cav_mid`, updates physical
    /// vent radiation acceleration LP, and returns `(vent_accel_lp, vent_dissipated_j)`.
    #[inline]
    pub fn commit_port_and_vent(
        &mut self,
        p_cav_mid: f64,
        u_h0: f64,
        y_h: f64,
        dt: f64,
        sr: f64,
    ) -> (f64, f64) {
        let h = 0.5 * dt;
        let u_h_mid = u_h0 - h * y_h * p_cav_mid;
        self.port.p_h = 2.0 * self.port.mass_h * u_h_mid - self.port.p_h;
        self.port.q_h += dt * u_h_mid;
        self.port.steps_executed += 1;

        let vent_diss = self.port.neck_dissipation_j(u_h_mid, dt);
        let raw_accel = (u_h_mid - self.prev_u_h) * sr;
        self.prev_u_h = u_h_mid;
        let a = (1.0 - (-TAU * self.vent_lp_cutoff_hz / sr).exp()).clamp(0.002, 1.0);
        self.vent_lp += a * (raw_accel - self.vent_lp);
        (self.vent_lp, vent_diss)
    }

    /// Advances cylindrical acoustic cavity modes with native exact dissipation and performs
    /// sample-rate-invariant, Nyquist-cull-guarded 2-way Givens exchange across heads.
    pub fn step_cross_modes_with_dissipation(
        &mut self,
        top_bank: &mut ModalBank,
        mut bottom_bank: Option<&mut ModalBank>,
        sample_rate_hz: f64,
    ) -> (f64, u64) {
        let Some(ref mut cb) = self.mode_bank else {
            return (0.0, 0);
        };
        let diss = cb.step_exact_simd_with_dissipation(None);
        let sr_clamped = sample_rate_hz.max(1000.0);
        if self.cross_mode_angle_48k > 0.0 && (sr_clamped - self.prepared_sr).abs() > 1e-6 {
            Self::fill_cross_givens(
                &mut self.cross_cos,
                &mut self.cross_sin,
                self.cross_mode_angle_48k,
                sr_clamped,
            );
            self.prepared_sr = sr_clamped;
        }
        let n_modes = self.pair_top.len().min(cb.padded_len);
        for j in 0..n_modes {
            if cb.omega_prewarped[j] <= 0.0 {
                continue;
            }
            let cs = self.cross_cos[j];
            let sn = self.cross_sin[j];
            let mut pc = cb.p[j];
            let tk = self.pair_top[j];
            if tk < top_bank.padded_len && top_bank.omega_prewarped[tk] > 0.0 {
                let (pt, pc1) = DiracJunction::givens_2way(cs, sn, top_bank.p[tk], pc);
                top_bank.p[tk] = pt;
                pc = pc1;
            }
            if let Some(ref mut bot) = bottom_bank
                && j < self.pair_bottom.len()
            {
                let bk = self.pair_bottom[j];
                if bk < bot.padded_len && bot.omega_prewarped[bk] > 0.0 {
                    let (pb, pc2) = DiracJunction::givens_2way(cs, -sn, bot.p[bk], pc);
                    bot.p[bk] = pb;
                    pc = pc2;
                }
            }
            cb.p[j] = pc;
        }
        (diss, n_modes as u64)
    }

    /// Returns exact total linear cavity energy (lumped Helmholtz + 3D cylindrical modes) in J.
    #[inline]
    pub fn energy_j(&self, net_plate_volume_disp_m3: f64) -> f64 {
        let port_e = self.port.kinetic_energy_j()
            + self.port.coupled_potential_energy_j(net_plate_volume_disp_m3);
        let modes_e = self
            .mode_bank
            .as_ref()
            .map_or(0.0, PassiveSubsystem::hamiltonian_energy_j);
        port_e + modes_e
    }

    /// Resets cavity port, cylindrical modes, and vent state without allocating.
    pub fn reset(&mut self) {
        self.port.reset();
        if let Some(ref mut cb) = self.mode_bank {
            cb.reset();
        }
        self.prev_u_h = 0.0;
        self.vent_lp = 0.0;
    }

    /// Toggles lossless Hamiltonian audit mode.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.port.set_lossless_audit(enabled);
        if let Some(ref mut cb) = self.mode_bank {
            cb.set_lossless_audit(enabled);
        }
    }

    /// Returns merged Gate-G9 primitive usage counters for the cavity port and optional mode bank.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let mut c = self.port.usage_counters();
        if let Some(ref cb) = self.mode_bank {
            c.merge(cb.usage_counters());
        }
        c
    }
}

/// Applies Russo et al. (POMA 2025) downward-first passive Relaxation-SAV (r-SAV) to a
/// unilateral contact SAV scalar `r_sav` (`UnilateralBarrierBedSav` or `MalletContactSav`).
///
/// - **Downward (`|r_sav| >= r_hat = sqrt(2*(V_now + C_0))`)**: snaps `r_sav -> r_hat` directly,
///   strictly dissipating `0.5 * (r_sav^2 - r_hat^2) >= 0` with **zero** required dissipation
///   budget (clearing trapped unloading SAV energy even during silent rests!).
/// - **Upward (`|r_sav| < r_hat`)**: relaxes `r_sav` toward `r_hat` capped by
///   `dissipated_budget_j >= 0`, guaranteeing `step_diss + rsav_diss >= step_diss - budget >= 0`.
/// - **Lossless audit (`lossless == true`)**: strict no-op returning `0.0` (`Delta H == 0`).
///
/// Returns the signed relaxation dissipation `E_sav_before - E_sav_after` (J) to add to the
/// subsystem's physical step dissipation for exact `< 1e-10` Gate-G3 energy balance.
#[inline]
pub fn relax_contact_rsav(
    r_sav: &mut f64,
    v_now: f64,
    shift_c0: f64,
    dissipated_budget_j: f64,
    lossless: bool,
) -> f64 {
    if lossless {
        return 0.0;
    }
    let r_hat = (2.0 * (v_now.max(0.0) + shift_c0)).max(0.0).sqrt();
    let r_cur = *r_sav;
    let e_before = 0.5 * r_cur * r_cur;
    let budget = dissipated_budget_j.max(0.0);
    let max_sq = r_cur * r_cur + 2.0 * budget;
    let r_new = if r_hat * r_hat <= max_sq {
        r_hat
    } else {
        max_sq.max(0.0).sqrt()
    };
    *r_sav = r_new;
    let e_after = 0.5 * r_new * r_new;
    e_before - e_after
}

/// Pure SI stick/mallet kinematics mapping normalized MIDI velocity `vel in [0, 1]` to impact
/// speed in `m / s` via `v_min + (v_max - v_min) * vel^velocity_exp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StickKinematics {
    /// Minimum physical impact speed (`ppp`, `m / s`).
    pub v_min_m_s: f64,
    /// Maximum physical impact speed (`ff`, `m / s`).
    pub v_max_m_s: f64,
    /// Velocity curve exponent `p > 0` (`2.0` = MIDI GM2/DLS2 quadratic; `1.26` = timpani mallet).
    pub velocity_exp: f64,
}

impl StickKinematics {
    /// Standard MIDI GM2/DLS2 quadratic velocity curve (`velocity_exp = 2.0`).
    #[inline]
    pub const fn quadratic(v_min_m_s: f64, v_max_m_s: f64) -> Self {
        Self {
            v_min_m_s,
            v_max_m_s,
            velocity_exp: 2.0,
        }
    }

    /// Maps a finite MIDI velocity in `[0, 1]` to physical stick/mallet impact speed (`m / s`).
    ///
    /// Returns `None` on non-finite velocities (`NaN`, `±inf`) so audio state is never poisoned.
    #[inline]
    pub fn impact_velocity_m_s(&self, midi_velocity: f64) -> Option<f64> {
        if !midi_velocity.is_finite() {
            return None;
        }
        let vel = midi_velocity.clamp(0.015, 1.0);
        let vmin = self.v_min_m_s.max(0.005);
        let vmax = self.v_max_m_s.max(vmin + 0.05);
        let exp = if self.velocity_exp.is_finite() && self.velocity_exp > 0.0 {
            self.velocity_exp
        } else {
            2.0
        };
        Some(vmin + (vmax - vmin) * vel.powf(exp))
    }
}

/// Predicted midpoint contact state for a dual-layer SI [`DualLayerStick`] inside a Schur solve.
#[derive(Clone, Copy, Debug, Default)]
pub struct StickContactPred {
    /// Predicted midpoint indentation `delta_pred` (m).
    pub delta: f64,
    /// Exact dual-layer SAV gradient `g_star = V'(delta) / sqrt(2 * (V(delta) + C_0))`.
    pub g: f64,
    /// Exact dual-layer passive Hunt-Crossley contact resistance `R_hc(delta)` (`N * s / m`).
    pub r_hc: f64,
    /// Active contact flag.
    pub active: bool,
}

/// Shared dual-layer SI drumstick/mallet wrapper over Phase-1 [`MalletContactSav`].
#[derive(Clone, Debug)]
pub struct DualLayerStick {
    /// Underlying Phase-1 dual-layer SAV contact primitive.
    pub sav: MalletContactSav,
    /// SI velocity kinematics `[v_min_m_s, v_max_m_s]`.
    pub kinematics: StickKinematics,
}

impl DualLayerStick {
    /// Constructs a dual-layer SI stick/mallet exciter.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mass_kg: f64,
        outer_k: f64,
        outer_p: f64,
        outer_eta: f64,
        core_k: f64,
        core_p: f64,
        core_eta: f64,
        kinematics: StickKinematics,
    ) -> Self {
        let sav = MalletContactSav::new(mass_kg, outer_k, outer_p, outer_eta)
            .with_inner_core(core_k, core_p, core_eta);
        Self { sav, kinematics }
    }

    /// Launches a phantom-energy-free strike against `head` at `slot` using Phase-1
    /// [`MalletContactSav::strike_surface`]. Returns `false` if `velocity` is non-finite.
    pub fn strike_head(
        &mut self,
        head: &MembraneHead,
        slot: usize,
        velocity: f64,
        standoff_m: f64,
    ) -> bool {
        let Some(v_stick) = self.kinematics.impact_velocity_m_s(velocity) else {
            return false;
        };
        let w_curr = head
            .bank
            .current_port_displacement(&head.strike_accesses[slot]);
        self.sav
            .strike_surface(w_curr - standoff_m.max(1e-6), v_stick, w_curr);
        true
    }

    /// Predicts midpoint indentation and evaluates Phase-1 dual-layer
    /// [`MalletContactSav::sav_gradient_and_damping`] without duplicating contact physics.
    #[inline]
    pub fn predict(
        &self,
        head: &MembraneHead,
        slot: usize,
        w_stick_n: f64,
        half_dt: f64,
    ) -> StickContactPred {
        let v_s0 = head.bank.gather_port_velocity(&head.strike_accesses[slot]);
        let delta = (self.sav.pos_m + half_dt * self.sav.vel_m_s) - (w_stick_n + half_dt * v_s0);
        if !self.sav.active || delta <= 0.0 {
            return StickContactPred {
                delta,
                g: 0.0,
                r_hc: 0.0,
                active: false,
            };
        }
        let (g, r_hc) = self.sav.sav_gradient_and_damping(delta);
        StickContactPred {
            delta,
            g,
            r_hc,
            active: true,
        }
    }

    /// Commits stick position, velocity, `r_sav`, passive grip catch, and returns exact physical
    /// dissipation `dissipated_j >= 0` (J).
    ///
    /// `extra_upward_budget_j` optionally supplies a non-negative fraction of the coupled
    /// drumhead's same-step modal dissipation so any `r_sav < sqrt(2 * C_0)` undershoot on
    /// ultra-soft high-rate unloading still relaxes cleanly back to `sqrt(2 * C_0)` while
    /// preserving exact Gate-G3 passivity (`head_diss + stick_diss >= 0`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_dissipation(
        &mut self,
        head: &MembraneHead,
        slot: usize,
        pred: &StickContactPred,
        f_stick: f64,
        dt: f64,
        catch_pos_m: f64,
        extra_upward_budget_j: f64,
    ) -> f64 {
        let h = 0.5 * dt;
        let lossless = self.sav.lossless_audit;
        let mut diss_j = 0.0_f64;
        self.sav.steps_executed += 1;
        if self.sav.active {
            let inv_m = 1.0 / self.sav.mass_kg;
            if pred.active {
                let v_s_mid = head.bank.gather_port_velocity(&head.strike_accesses[slot]);
                let v_h_mid = self.sav.vel_m_s - h * inv_m * f_stick;
                let v_rel = v_h_mid - v_s_mid;
                self.sav.r_sav += dt * pred.g * v_rel;
                if !lossless {
                    diss_j += dt * pred.r_hc * v_rel * v_rel;
                }
            }
            let v_h_new = self.sav.vel_m_s - dt * inv_m * f_stick;
            self.sav.pos_m += h * (v_h_new + self.sav.vel_m_s);
            self.sav.vel_m_s = v_h_new;
            if !lossless && self.sav.pos_m < -catch_pos_m.abs() && self.sav.vel_m_s < 0.0 {
                // Rebounding stick/mallet caught by player's grip: passive kinetic absorption.
                diss_j += 0.5 * self.sav.mass_kg * self.sav.vel_m_s * self.sav.vel_m_s;
                self.sav.active = false;
                self.sav.vel_m_s = 0.0;
            }
        }
        // Downward-first POMA-2025 r-SAV relaxation: eliminates trapped Hunt-Crossley unloading
        // SAV energy immediately on separation (`r_sav -> sqrt(2 * shift_c0)`) with exact Gate-G3
        // balance and zero effect in lossless audit mode.
        let v_now = if self.sav.active {
            let w_s_new = head
                .bank
                .current_port_displacement(&head.strike_accesses[slot]);
            let d_new = (self.sav.pos_m - w_s_new).max(0.0);
            self.sav.potential(d_new)
        } else {
            0.0
        };
        let rsav_diss = relax_contact_rsav(
            &mut self.sav.r_sav,
            v_now,
            self.sav.shift_c0,
            0.5 * diss_j + extra_upward_budget_j.max(0.0),
            lossless,
        );
        diss_j + rsav_diss
    }

    /// Returns `(kinetic_j, sav_potential_j)` stored in this stick/mallet.
    #[inline]
    pub fn energy_parts_j(&self) -> (f64, f64) {
        let kin = 0.5 * self.sav.mass_kg * self.sav.vel_m_s * self.sav.vel_m_s;
        let sav = 0.5 * self.sav.r_sav * self.sav.r_sav;
        (kin, sav)
    }

    /// Resets stick state without allocating.
    pub fn reset(&mut self) {
        self.sav.reset();
    }

    /// Toggles lossless Hamiltonian audit mode.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.sav.lossless_audit = enabled;
    }
}

/// Shared 16-channel `Fwht16` concert/recital room coupler wrapping Phase-1 [`SubspaceFdnCoupler`].
///
/// Enforces impedance-matched per-channel wave-port angles & stereo radiation weights,
/// continuous RT60 & air-absorption LP preservation across `prepare(sr)`, true dry
/// `body_mic_distance == 0.0` decoupling (`sin_port == 0`, `(wet_l, wet_r) == (0, 0)`),
/// and native exact per-step dissipation accounting.
#[derive(Clone, Debug)]
pub struct MembranophoneHallCoupler {
    /// Underlying Phase-1 orthogonal multi-bank FDN coupler.
    pub coupler: SubspaceFdnCoupler,
    /// Baseline stereo left radiation weights prior to optional BPTT modulation.
    pub base_rad_l: [f64; MEMBRANOPHONE_FDN_CHANNELS],
    /// Baseline stereo right radiation weights prior to optional BPTT modulation.
    pub base_rad_r: [f64; MEMBRANOPHONE_FDN_CHANNELS],
    /// Baseline per-channel Givens port angles at 48 kHz prior to optional BPTT modulation.
    pub base_angles_rad: [f64; MEMBRANOPHONE_FDN_CHANNELS],
    /// Baseline uniform continuous RT60 (seconds).
    pub base_rt60_s: f64,
    /// Current sample rate in Hz.
    sr: f64,
}

/// Default interleaved log-spaced mutually-prime recital hall FDN delays (ms) spanning
/// `6.1–64.1 ms` so both low/mid head+shell channels (`0..8`) and broadband wire/overtone
/// channels (`8..16`) receive authentic early `6–25 ms` floor/wall reflections with zero
/// arithmetic-progression modal beating in long hall tails.
pub const DEFAULT_MEMBRANOPHONE_FDN_DELAYS_MS: [f64; MEMBRANOPHONE_FDN_CHANNELS] = [
    6.1, 8.9, 12.7, 17.9, 23.9, 33.1, 44.3, 58.7,
    7.3, 10.7, 15.1, 21.1, 28.3, 38.9, 50.9, 64.1,
];

impl MembranophoneHallCoupler {
    /// Builds a 16-channel `Fwht16` multi-bank [`SubspaceFdnCoupler`] with optional caller
    /// delay table `delays_ms` (defaults to [`DEFAULT_MEMBRANOPHONE_FDN_DELAYS_MS`] when `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        channel_banks: &[usize; MEMBRANOPHONE_FDN_CHANNELS],
        raw_basis: &[Vec<f64>],
        base_angles_rad: [f64; MEMBRANOPHONE_FDN_CHANNELS],
        delays_ms: Option<&[f64; MEMBRANOPHONE_FDN_CHANNELS]>,
        rt60_s: f64,
        lp_cutoff_hz: f64,
        wet_rad_scale: f64,
        sample_rate_hz: f64,
    ) -> Result<Self, &'static str> {
        let d_ms = delays_ms.unwrap_or(&DEFAULT_MEMBRANOPHONE_FDN_DELAYS_MS);
        if d_ms.iter().any(|&ms| !ms.is_finite() || ms <= 0.0) {
            return Err("MembranophoneHallCoupler requires finite positive FDN delays");
        }
        let delays: Vec<f64> = d_ms.iter().map(|&ms| ms * 1.0e-3).collect();
        let rt60s = [rt60_s.max(0.05); MEMBRANOPHONE_FDN_CHANNELS];
        let fdn = UnitaryFdnBank::new(
            FdnMixerKind::Fwht16,
            &delays,
            &rt60s,
            lp_cutoff_hz.max(0.0),
            sample_rate_hz,
            MEMBRANOPHONE_MAX_SR_HZ,
        )?;
        let mut base_rad_l = [0.0_f64; MEMBRANOPHONE_FDN_CHANNELS];
        let mut base_rad_r = [0.0_f64; MEMBRANOPHONE_FDN_CHANNELS];
        let norm = 1.0 / (MEMBRANOPHONE_FDN_CHANNELS as f64).sqrt();
        // Gentle stereo cross-blend (68% ipsilateral / 32% contralateral) for natural concert width.
        for ch in 0..MEMBRANOPHONE_FDN_CHANNELS {
            let sign = if ch % 4 < 2 { 1.0 } else { -1.0 };
            if ch % 2 == 0 {
                base_rad_l[ch] = 0.68 * norm * sign;
                base_rad_r[ch] = 0.32 * norm * sign;
            } else {
                base_rad_l[ch] = 0.32 * norm * sign;
                base_rad_r[ch] = 0.68 * norm * sign;
            }
        }
        let mut coupler = SubspaceFdnCoupler::from_multi_bank_basis(
            fdn,
            channel_banks,
            raw_basis,
            &base_angles_rad,
            wet_rad_scale.max(0.0),
            sample_rate_hz,
        )?;
        coupler.set_radiation_weights(&base_rad_l, &base_rad_r);
        Ok(Self {
            coupler,
            base_rad_l,
            base_rad_r,
            base_angles_rad,
            base_rt60_s: rt60_s.max(0.05),
            sr: sample_rate_hz,
        })
    }

    /// Maps normalized VST/macro `body_mic_distance in [0.0, 1.0]` to `SubspaceFdnCoupler::room_mix`:
    /// - `0.0` -> `0.0` (strictly dry: zero FDN port coupling and zero wet stereo output!)
    /// - `0.5` (default) -> `1.0` (nominal calibrated concert presence)
    /// - `1.0` -> `2.0` (distant room mic)
    #[inline]
    pub fn set_body_mic_distance(&mut self, body_mic_distance: f64) {
        let d = if body_mic_distance.is_finite() {
            body_mic_distance.clamp(0.0, 1.0)
        } else {
            0.5
        };
        self.coupler.set_room_mix(2.0 * d);
    }

    /// Re-applies continuous RT60, air-absorption LP cutoff, port angles, and wet scale without allocating.
    pub fn update_in_place(
        &mut self,
        angles_rad: [f64; MEMBRANOPHONE_FDN_CHANNELS],
        rt60_s: f64,
        lp_cutoff_hz: f64,
        wet_rad_scale: f64,
        sample_rate_hz: f64,
    ) -> Result<(), &'static str> {
        self.sr = sample_rate_hz;
        self.base_angles_rad = angles_rad;
        self.base_rt60_s = rt60_s.max(0.05);
        self.coupler.prepare(sample_rate_hz)?;
        self.coupler.set_rt60_seconds(self.base_rt60_s);
        self.coupler.set_lp_cutoff_hz(lp_cutoff_hz.max(0.0));
        self.coupler.set_port_angles(&self.base_angles_rad);
        self.coupler.set_radiation_weights(&self.base_rad_l, &self.base_rad_r);
        self.coupler.set_wet_rad_scale(wet_rad_scale.max(0.0));
        Ok(())
    }

    /// Advances one coupled multi-bank FDN step and returns `((wet_l, wet_r), dissipated_j)`.
    #[inline]
    pub fn step_banks(&mut self, banks: &mut [&mut ModalBank]) -> ((f64, f64), f64) {
        self.coupler.step_modal_banks(banks)
    }

    /// Exact stored FDN Hamiltonian energy (including passive 1-pole LP state energy) in J.
    #[inline]
    pub fn energy_j(&self) -> f64 {
        self.coupler.hamiltonian_energy_j()
    }

    /// Resets FDN delay lines and LP state without allocating.
    pub fn reset(&mut self) {
        self.coupler.reset();
    }

    /// Toggles lossless Hamiltonian audit mode.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.coupler.set_lossless_audit(enabled);
    }

    /// Returns Gate-G9 runtime usage counters.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        self.coupler.usage_counters()
    }
}

/// Real radiating modal + FDN snapshot exported by any membranophone for Stage-2 BPTT calibration
/// (`ModalFdnBpttModel::from_membranophone_bptt_bundle`), eliminating generic modal surrogates.
#[derive(Clone, Debug)]
pub struct MembranophoneBpttBundle {
    /// Instrument identifier (e.g. `"snare"`, `"timpani"`).
    pub instrument: String,
    /// Real radiating modal frequencies in Hz (`[n_modes]`).
    pub freq_hz: Vec<f64>,
    /// Real radiating modal decay rates `sigma_s_inv` (`[n_modes]`).
    pub sigma_s_inv: Vec<f64>,
    /// Primary excitation admittance weights (`drive_v`, e.g. stick contact force) (`[n_modes]`).
    pub bw_v: Vec<f64>,
    /// Secondary excitation admittance weights (`drive_h`, e.g. snare wire drive) (`[n_modes]`).
    pub bw_h: Vec<f64>,
    /// Left stereo modal radiation weights (`[n_modes]`).
    pub rad_l: Vec<f64>,
    /// Right stereo modal radiation weights (`[n_modes]`).
    pub rad_r: Vec<f64>,
    /// FDN mixer architecture.
    pub mixer_kind: FdnMixerKind,
    /// FDN delay lengths in seconds (`[fdn_channels]`).
    pub fdn_delays_s: Vec<f64>,
    /// FDN Givens wave-port angles in radians (`[fdn_channels]`).
    pub fdn_phi_rad: Vec<f64>,
    /// FDN passive per-channel feedback gains (`[fdn_channels]`).
    pub fdn_gain: Vec<f64>,
    /// FDN left stereo radiation tap weights (scaled by wet gain) (`[fdn_channels]`).
    pub fdn_rad_l: Vec<f64>,
    /// FDN right stereo radiation tap weights (scaled by wet gain) (`[fdn_channels]`).
    pub fdn_rad_r: Vec<f64>,
    /// Modal index coupled to each FDN channel (`[fdn_channels]`).
    pub fdn_coupled_modes: Vec<usize>,
}

/// Applies a strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto a live [`ModalBank`], its
/// radiation slice, and optional driving-point [`ModalAccess`] ports in place with zero heap
/// allocations, routing through [`PassiveBodyBpttPreset::project_mode_operators`].
///
/// Maps physical mode `k in 0..n_modes` to the exact Stage-2 BPTT bucket index
/// `bucket_offset + (k * bucket_count) / n_modes` so `rad_parity_knots` matches training 1-to-1,
/// and applies `admittance_knots` symmetrically to `drive_accesses` (preserving strict PHS passivity).
#[allow(clippy::too_many_arguments)]
pub fn apply_bptt_to_bank_in_place(
    preset: &PassiveBodyBpttPreset,
    bucket_offset: usize,
    bucket_count: usize,
    n_modes: usize,
    bank: &mut ModalBank,
    rad_weights: &mut [f64],
    drive_accesses: &mut [ModalAccess],
    sample_rate_hz: f64,
) -> Result<(), &'static str> {
    let n = n_modes.min(bank.padded_len).min(rad_weights.len());
    if n == 0 {
        return Ok(());
    }
    let buckets = bucket_count.max(1);
    for k in 0..n {
        let f_hz = bank.freq_hz[k];
        if f_hz <= 0.0 {
            continue;
        }
        let bptt_idx = bucket_offset + (k * buckets) / n;
        let (sig_proj, adm_scale, rad_scale) =
            preset.project_mode_operators(bptt_idx, f_hz, bank.sigma_s_inv[k]);
        bank.sigma_s_inv[k] = sig_proj;
        rad_weights[k] *= rad_scale;
        for acc in drive_accesses.iter_mut() {
            if k < acc.phi.len() {
                acc.phi[k] *= adm_scale;
            }
        }
    }
    for acc in drive_accesses.iter_mut() {
        acc.eff_inv_mass = acc.phi.iter().map(|&v| v * v).sum();
    }
    bank.prepare(sample_rate_hz)?;
    bank.sync_sav_from_state();
    Ok(())
}

/// Applies a strictly passive Stage-2 [`PassiveBodyBpttPreset`] onto a live
/// [`MembranophoneHallCoupler`] in place with zero heap allocations, preserving `0 < phi < pi/4`
/// and `0 < gain < 1` across sample-rate changes.
pub fn apply_bptt_to_hall_in_place(
    preset: &PassiveBodyBpttPreset,
    hall: &mut MembranophoneHallCoupler,
    sample_rate_hz: f64,
) {
    let fc = MEMBRANOPHONE_FDN_CHANNELS.min(preset.fdn_phi_logits.len());
    if fc == 0 {
        return;
    }
    let mut angles = hall.base_angles_rad;
    let mut rad_l = hall.base_rad_l;
    let mut rad_r = hall.base_rad_r;
    for ch in 0..fc {
        let base_phi = hall.base_angles_rad[ch];
        let base_gain = hall.coupler.fdn().gain[ch];
        let (phi_p, gain_p, rad_scale) = preset.project_fdn_channel(ch, base_phi, base_gain);
        angles[ch] = phi_p.clamp(0.0, FRAC_PI_4);
        let tau = hall.coupler.fdn().lens[ch] as f64 / sample_rate_hz.max(1.0);
        let g_clamped = gain_p.clamp(1e-5, 0.999_95);
        let rt60_ch = (-6.907_755_278_982_137 * tau / g_clamped.ln()).clamp(0.02, 20.0);
        hall.coupler.set_channel_rt60_seconds(ch, rt60_ch);
        rad_l[ch] = hall.base_rad_l[ch] * rad_scale;
        rad_r[ch] = hall.base_rad_r[ch] * rad_scale;
    }
    hall.coupler.set_port_angles(&angles);
    hall.coupler.set_radiation_weights(&rad_l, &rad_r);
}
