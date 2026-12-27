//! Physical assembly and allocation-free parameter updates for [`super::SnareDrum`].

use super::builders::{
    build_batter_bank, build_cavity_bank, build_cavity_port, build_hall_fdn, build_resonant_bank,
    build_strike_accesses, build_wire_accesses, build_wire_bed, build_wire_coil_bank,
    match_cavity_pairs, update_hall_fdn_in_place, update_head_bank,
};
use super::spec::SnarePhysicalParams;
use crate::instruments::membranophones::membrane_basis::{
    CircularMembraneMode, RadiationPickupSpec, build_broadband_circular_modes,
    build_piston_area_access, fill_radiation_weights, update_point_access,
};
use crate::phs::{
    HelmholtzCavityPort, MalletContactSav, ModalAccess, ModalBank, ModalNonlinearity,
    PassiveSubsystem, UnilateralBarrierBedSav, UnitaryFdnBank,
};
use std::f64::consts::PI;

/// Number of circular Bessel modes on the batter head (`80` dense + `64` upper stick-crack).
pub const BATTER_MODES: usize = 144;
/// Number of circular Bessel modes on the thinner resonant bottom head (`64` dense + `48` upper).
pub const RESONANT_MODES: usize = 112;
/// Number of higher cylindrical air-cavity acoustic modes coupled across the shell.
pub const CAVITY_MODES: usize = 16;
/// Number of simultaneous unilateral snare-wire contact points along the snare bed.
pub const SNARE_WIRE_POINTS: usize = 12;
/// Number of helical steel wire-coil modes excited by unilateral wire collisions (`12 x 42 + 8 = 512`).
pub const WIRE_COIL_MODES: usize = 512;
/// Number of pre-allocated alternating strike access positions (L/R organic sticking nuance).
pub const STRIKE_SLOTS: usize = 6;
/// Number of `Fwht16` concert hall FDN delay channels.
pub const HALL_FDN_CHANNELS: usize = 16;

/// Nominal 14-inch concert snare drum head radius (m).
pub const SNARE_RADIUS_M: f64 = 0.1778;
/// Nominal 5.5-inch concert snare shell depth (m).
pub const SNARE_DEPTH_M: f64 = 0.140;
/// 10-mil coated Mylar batter head areal density (`kg / m^2`).
pub const BATTER_RHO_S: f64 = 0.35;
/// 3-mil snare-side Mylar resonant head areal density (`kg / m^2`).
pub const RESONANT_RHO_S: f64 = 0.115;
/// Nominal Mylar Berger stretching modulus `E*h / (2*(1-nu^2)*pi*R^2)` (`N / m^3`).
pub const NOMINAL_BERGER_ALPHA: f64 = 5.1e6;
/// Maximum supported sample rate for allocation-free FDN re-discretization.
pub const MAX_SR_HZ: f64 = 96_000.0;

/// Precomputed snare physical state bundle assembled once at construction.
#[derive(Clone, Debug)]
pub(crate) struct SnareAssembly {
    pub batter_modes: Box<[CircularMembraneMode]>,
    pub resonant_modes: Box<[CircularMembraneMode]>,
    pub batter_bank: ModalBank,
    pub resonant_bank: ModalBank,
    pub cavity_bank: ModalBank,
    pub wire_coil_bank: ModalBank,
    pub cavity_port: HelmholtzCavityPort,
    pub stick: MalletContactSav,
    pub wire_bed: UnilateralBarrierBedSav,
    pub hall_fdn: UnitaryFdnBank,
    pub strike_accesses: Box<[ModalAccess]>,
    pub batter_area_acc: ModalAccess,
    pub resonant_area_acc: ModalAccess,
    pub wire_accesses: Box<[ModalAccess]>,
    pub batter_rad_w: Box<[f64]>,
    pub resonant_rad_w: Box<[f64]>,
    pub wire_rad_w: Box<[f64]>,
    pub cavity_pair_b: [usize; CAVITY_MODES],
    pub cavity_pair_r: [usize; CAVITY_MODES],
    pub fdn_batter_modes: [usize; 4],
    pub fdn_resonant_modes: [usize; 4],
    pub fdn_wire_modes: [usize; 8],
}

impl SnareAssembly {
    /// Builds all narrow-waist snare drum subsystems for `params` and `sample_rate_hz`.
    pub fn build(params: &SnarePhysicalParams, sample_rate_hz: f64) -> Result<Self, &'static str> {
        let batter_modes = build_broadband_circular_modes(
            80,
            BATTER_MODES,
            12,
            10,
            118.0,
            SNARE_RADIUS_M,
            BATTER_RHO_S,
            0.015,
        );
        let resonant_modes = build_broadband_circular_modes(
            64,
            RESONANT_MODES,
            10,
            9,
            98.0,
            SNARE_RADIUS_M,
            RESONANT_RHO_S,
            0.018,
        );

        let batter_bank = build_batter_bank(&batter_modes, params, sample_rate_hz)?;
        let resonant_bank = build_resonant_bank(&resonant_modes, params, sample_rate_hz)?;
        let cavity_bank = build_cavity_bank(sample_rate_hz)?;
        let wire_coil_bank = build_wire_coil_bank(params, sample_rate_hz)?;

        let cavity_port = build_cavity_port(params);
        let stick = MalletContactSav::new(
            0.0075,
            params.stick_stiffness_k,
            1.65,
            params.stick_damping_eta,
        );
        let wire_bed = build_wire_bed(params);
        let hall_fdn = build_hall_fdn(params, sample_rate_hz)?;

        let strike_accesses = build_strike_accesses(&batter_modes, &batter_bank, params);
        let batter_area_acc = build_piston_area_access(
            &batter_modes,
            &batter_bank.inv_mass,
            batter_bank.padded_len,
            -1.0,
        );
        let resonant_area_acc = build_piston_area_access(
            &resonant_modes,
            &resonant_bank.inv_mass,
            resonant_bank.padded_len,
            -1.0,
        );
        let wire_accesses = build_wire_accesses(&resonant_modes, &resonant_bank);

        let mut batter_rad_w = vec![0.0_f64; batter_bank.padded_len].into_boxed_slice();
        let mut resonant_rad_w = vec![0.0_f64; resonant_bank.padded_len].into_boxed_slice();
        let mut wire_rad_w = vec![0.0_f64; wire_coil_bank.padded_len].into_boxed_slice();
        super::builders::fill_wire_rad_weights(
            &mut wire_rad_w,
            &wire_coil_bank,
            params.snare_coil_rad_tilt,
        );
        fill_radiation_weights(
            &mut batter_rad_w,
            &batter_modes,
            &batter_bank.freq_hz,
            &batter_bank.inv_mass,
            RadiationPickupSpec {
                radius_m: SNARE_RADIUS_M,
                mic_r_frac: 0.55,
                mic_theta: 4.35,
                rad_tilt: params.snare_body_rad_tilt,
                ref_freq_hz: params.batter_f01_hz,
            },
        );
        fill_radiation_weights(
            &mut resonant_rad_w,
            &resonant_modes,
            &resonant_bank.freq_hz,
            &resonant_bank.inv_mass,
            RadiationPickupSpec {
                radius_m: SNARE_RADIUS_M,
                mic_r_frac: 0.48,
                mic_theta: 3.95,
                rad_tilt: params.snare_body_rad_tilt + 0.15,
                ref_freq_hz: params.batter_f01_hz * params.resonant_freq_ratio,
            },
        );

        let (cavity_pair_b, cavity_pair_r) = match_cavity_pairs(&batter_modes, &resonant_modes);
        Ok(Self {
            batter_modes: batter_modes.into_boxed_slice(),
            resonant_modes: resonant_modes.into_boxed_slice(),
            batter_bank,
            resonant_bank,
            cavity_bank,
            wire_coil_bank,
            cavity_port,
            stick,
            wire_bed,
            hall_fdn,
            strike_accesses,
            batter_area_acc,
            resonant_area_acc,
            wire_accesses,
            batter_rad_w,
            resonant_rad_w,
            wire_rad_w,
            cavity_pair_b,
            cavity_pair_r,
            fdn_batter_modes: [0, 2, 5, 11],
            fdn_resonant_modes: [0, 2, 5, 9],
            fdn_wire_modes: [36, 96, 158, 224, 290, 356, 422, 484],
        })
    }

    /// Re-applies passive SI parameters and re-discretizes without heap allocations.
    pub fn apply_params_in_place(
        &mut self,
        params: &SnarePhysicalParams,
        sample_rate_hz: f64,
        decay_mult: f64,
        bright_shift: f64,
    ) -> Result<(), &'static str> {
        update_head_bank(
            &mut self.batter_bank,
            &self.batter_modes,
            params.batter_f01_hz,
            params.batter_sigma0_s_inv * decay_mult,
            params.batter_sigma_freq_exp,
            params.batter_flex_stiffness,
            sample_rate_hz,
        )?;
        if let Some(ModalNonlinearity::QuarticStretching { alpha, .. }) =
            &mut self.batter_bank.nonlinear
        {
            *alpha = NOMINAL_BERGER_ALPHA * params.batter_berger_scale;
        }
        self.batter_bank.sync_sav_from_state();

        let f01_res = params.batter_f01_hz * params.resonant_freq_ratio;
        update_head_bank(
            &mut self.resonant_bank,
            &self.resonant_modes,
            f01_res,
            params.resonant_sigma0_s_inv * decay_mult,
            params.batter_sigma_freq_exp + 0.12,
            params.batter_flex_stiffness * 0.45,
            sample_rate_hz,
        )?;
        self.cavity_bank.prepare(sample_rate_hz)?;

        for k in 0..WIRE_COIL_MODES {
            let frac = k as f64 / (WIRE_COIL_MODES - 1) as f64;
            let sig = params.snare_coil_sigma0_s_inv * decay_mult * (0.68 + 1.45 * frac.powf(0.92));
            self.wire_coil_bank.sigma_s_inv[k] = sig.max(8.0);
        }
        self.wire_coil_bank.prepare(sample_rate_hz)?;
        super::builders::fill_wire_rad_weights(
            &mut self.wire_rad_w,
            &self.wire_coil_bank,
            params.snare_coil_rad_tilt + bright_shift,
        );

        self.update_cavity_stick_wires(params, sample_rate_hz, f01_res, bright_shift)?;
        update_hall_fdn_in_place(&mut self.hall_fdn, params, sample_rate_hz)
    }

    fn update_cavity_stick_wires(
        &mut self,
        params: &SnarePhysicalParams,
        sample_rate_hz: f64,
        f01_res: f64,
        bright_shift: f64,
    ) -> Result<(), &'static str> {
        let vol = PI * SNARE_RADIUS_M * SNARE_RADIUS_M * SNARE_DEPTH_M;
        let k_nom = 1.204 * 343.2 * 343.2 / vol;
        self.cavity_port.k_air = k_nom * params.cavity_coupling_scale;
        self.cavity_port.r_h = params.cavity_vent_resistance;
        self.cavity_port.prepare(sample_rate_hz)?;

        self.stick.stiffness_k = params.stick_stiffness_k;
        self.stick.damping_eta = params.stick_damping_eta;

        let base_clr = params.snare_wire_clearance_um * 1.0e-6;
        for i in 0..SNARE_WIRE_POINTS {
            let spread = ((i as f64 / (SNARE_WIRE_POINTS - 1) as f64) - 0.5) * 1.0e-5;
            self.wire_bed.clearance_m[i] = base_clr + spread;
            self.wire_bed.stiffness_k[i] = params.snare_wire_stiffness_k;
            self.wire_bed.damping_eta[i] = 0.035;
        }

        let offsets_r = [-0.055, 0.045, -0.025, 0.060, -0.040, 0.020];
        let thetas = [0.22, 2.88, 0.74, 2.38, 1.32, 1.85];
        for s in 0..STRIKE_SLOTS {
            let r = (params.stick_strike_radius_frac + offsets_r[s]).clamp(0.08, 0.68);
            update_point_access(
                &mut self.strike_accesses[s],
                &self.batter_modes,
                &self.batter_bank.inv_mass,
                r,
                thetas[s],
                1.0,
            );
        }

        fill_radiation_weights(
            &mut self.batter_rad_w,
            &self.batter_modes,
            &self.batter_bank.freq_hz,
            &self.batter_bank.inv_mass,
            RadiationPickupSpec {
                radius_m: SNARE_RADIUS_M,
                mic_r_frac: 0.55,
                mic_theta: 4.35,
                rad_tilt: params.snare_body_rad_tilt + bright_shift,
                ref_freq_hz: params.batter_f01_hz,
            },
        );
        fill_radiation_weights(
            &mut self.resonant_rad_w,
            &self.resonant_modes,
            &self.resonant_bank.freq_hz,
            &self.resonant_bank.inv_mass,
            RadiationPickupSpec {
                radius_m: SNARE_RADIUS_M,
                mic_r_frac: 0.48,
                mic_theta: 3.95,
                rad_tilt: params.snare_body_rad_tilt + 0.15 + bright_shift,
                ref_freq_hz: f01_res,
            },
        );
        Ok(())
    }
}
