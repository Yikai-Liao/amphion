//! Physical assembly and allocation-free parameter updates for [`super::SnareDrum`]
//! built strictly on the shared [`crate::instruments::membranophones::chassis`].

use super::builders::{
    BPTT_BATTER_BUCKETS, BPTT_RESONANT_BUCKETS, BPTT_SHELL_BUCKETS, BPTT_WIRE_BUCKETS,
    HALL_WET_SCALE_MULT, SNARE_STRIKE_OFFSETS, batter_tuning, build_hall_coupler, build_wire_bed,
    build_wire_coil_bank, build_wire_accesses, fill_wire_rad_weights, fill_wire_subspace_vectors,
    hall_port_angles, resonant_tuning, update_wire_bed_in_place, wire_coil_sigma,
};
use super::spec::SnarePhysicalParams;
use crate::instruments::PassiveBodyBpttPreset;
use crate::instruments::membranophones::chassis::{
    CylindricalShellWall, DualLayerStick, HeadGeometry, MEMBRANOPHONE_FDN_CHANNELS,
    MembranophoneHallCoupler, MembraneHead, ShellCavity, ShellCavitySpec, ShellWallSpec,
    StickKinematics, apply_bptt_to_bank_in_place, apply_bptt_to_hall_in_place,
};
use crate::phs::{ModalAccess, ModalBank, PassiveSubsystem, UnilateralBarrierBedSav};

/// Number of circular Bessel modes on the batter head (`160` dense through ~2.5 kHz + `64` upper stick-crack).
pub const BATTER_MODES: usize = 224;
/// Number of circular Bessel modes on the thinner resonant bottom head (`112` dense + `48` upper).
pub const RESONANT_MODES: usize = 160;
/// Number of coupled cylindrical wooden shell-wall body modes (`418–700 Hz`, dense overlapping maple shell modes driven by cavity pressure + rim).
pub const SHELL_WALL_MODES: usize = 40;
/// Number of cylindrical air-cavity acoustic modes coupled across the shell (`300 Hz – 5.8 kHz`).
pub const CAVITY_MODES: usize = 48;
/// Number of simultaneous unilateral snare-wire contact points along the snare bed.
pub const SNARE_WIRE_POINTS: usize = 12;
/// Number of helical steel wire-coil modes excited by unilateral wire collisions (`560 Hz – 16.5 kHz`).
pub const WIRE_COIL_MODES: usize = 1024;
/// Number of pre-allocated alternating strike access positions (L/R organic sticking nuance).
pub const STRIKE_SLOTS: usize = 6;
/// Number of `Fwht16` concert hall FDN delay channels.
pub const HALL_FDN_CHANNELS: usize = MEMBRANOPHONE_FDN_CHANNELS;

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
/// Acoustic stick-speed MIDI velocity exponent (`v = v_min + (v_max - v_min) * vel^1.50`):
/// combined with nonlinear unilateral snare-wire engagement and Berger tension stiffening, this
/// delivers authentic concert-snare `pp -> ff` dynamic contrast (~20 dB) without starving medium
/// strokes or inflating `ff` accent crest factor.
const SNARE_VELOCITY_EXP: f64 = 1.50;

/// Precomputed time-invariant Schur port mobilities refreshed allocation-free on every
/// parameter, sample-rate, pitch-bend, BPTT, or lossless-audit update.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SnareSchurMobilities {
    pub y_baa: f64,
    pub y_raa: f64,
    pub y_saa: f64,
    pub y_sa: [f64; STRIKE_SLOTS],
    pub y_ss_head: [f64; STRIKE_SLOTS],
    pub y_wire_area: [f64; SNARE_WIRE_POINTS],
    pub y_wire_wire: [[f64; SNARE_WIRE_POINTS]; SNARE_WIRE_POINTS],
}

impl Default for SnareSchurMobilities {
    fn default() -> Self {
        Self {
            y_baa: 0.0,
            y_raa: 0.0,
            y_saa: 0.0,
            y_sa: [0.0; STRIKE_SLOTS],
            y_ss_head: [0.0; STRIKE_SLOTS],
            y_wire_area: [0.0; SNARE_WIRE_POINTS],
            y_wire_wire: [[0.0; SNARE_WIRE_POINTS]; SNARE_WIRE_POINTS],
        }
    }
}

/// Precomputed snare physical state bundle composed from shared membranophone chassis blocks.
#[derive(Clone, Debug)]
pub(crate) struct SnareAssembly {
    pub batter: MembraneHead,
    pub resonant: MembraneHead,
    pub shell_wall: CylindricalShellWall,
    pub cavity: ShellCavity,
    pub stick: DualLayerStick,
    pub wire_bed: UnilateralBarrierBedSav,
    pub wire_accesses: Box<[ModalAccess]>,
    pub wire_coil_bank: ModalBank,
    pub wire_block_offsets: [usize; SNARE_WIRE_POINTS + 1],
    pub wire_subspace_u: Box<[f64]>,
    pub wire_strand_active: [bool; SNARE_WIRE_POINTS],
    pub wire_rad_w: Box<[f64]>,
    /// Bilinear coefficients and state for physical coiled-steel acoustic dipole radiation
    /// impedance `H_wire(s) = s / (s + 2*pi*f_dipole)`, converting wire velocity into zero-DC
    /// far-field acoustic pressure identically to `MembraneHead::radiate_pressure`.
    pub wire_rad_b0: f64,
    pub wire_rad_a1: f64,
    pub wire_rad_prev_v: f64,
    pub wire_rad_prev_p: f64,
    pub schur_mob: SnareSchurMobilities,
    pub hall: MembranophoneHallCoupler,
}

impl SnareAssembly {
    /// Builds all narrow-waist snare drum subsystems for `params` and `sample_rate_hz`.
    pub fn build(params: &SnarePhysicalParams, sample_rate_hz: f64) -> Result<Self, &'static str> {
        let batter_geom = HeadGeometry {
            radius_m: SNARE_RADIUS_M,
            areal_density_kg_m2: BATTER_RHO_S,
            dense_modes: 160,
            total_modes: BATTER_MODES,
            max_bessel_order: 16,
            radial_count: 11,
            f_max_hz: 16_200.0,
            nominal_f01_hz: 192.0,
            nominal_flex_stiffness: 1.4e-4,
            air_mass_01: 1.08,
            lug_split: 0.015,
            berger_nominal_alpha: Some(NOMINAL_BERGER_ALPHA),
            berger_drift_lambda: 18.0,
            piston_baffle_alpha: 4.2,
            piston_sign: -1.0,
            // Physical contact-patch aperture (~4.6 mm radius) of a hickory concert snare bead
            // on coated Mylar, preserving crisp 1.6-8 kHz head crack while regularizing >10 kHz.
            strike_tip_radius_m: 0.0046,
        };
        let resonant_geom = HeadGeometry {
            radius_m: SNARE_RADIUS_M,
            areal_density_kg_m2: RESONANT_RHO_S,
            dense_modes: 112,
            total_modes: RESONANT_MODES,
            max_bessel_order: 14,
            radial_count: 10,
            f_max_hz: 14_800.0,
            nominal_f01_hz: 192.0 * 1.32,
            nominal_flex_stiffness: 1.4e-4 * 0.45,
            air_mass_01: 1.06,
            lug_split: 0.018,
            berger_nominal_alpha: None,
            berger_drift_lambda: 0.0,
            piston_baffle_alpha: 4.2,
            piston_sign: -1.0,
            strike_tip_radius_m: 0.0,
        };

        let batter = MembraneHead::new(
            batter_geom,
            &batter_tuning(params, 1.0, 0.0),
            &SNARE_STRIKE_OFFSETS,
            sample_rate_hz,
        )?;
        let resonant = MembraneHead::new(
            resonant_geom,
            &resonant_tuning(params, 1.0, 0.0),
            &[],
            sample_rate_hz,
        )?;

        let cavity = ShellCavity::new(
            ShellCavitySpec {
                radius_m: SNARE_RADIUS_M,
                depth_m: SNARE_DEPTH_M,
                volume_m3_override: None,
                vent_radius_m: 0.0040,
                vent_length_m: 0.014,
                vent_lp_cutoff_hz: 65.0,
                cylindrical_mode_count: CAVITY_MODES,
                nom_top_f01_hz: 192.0,
                nom_bottom_ratio: 1.32,
                nom_top_flex: 1.4e-4,
                nom_bottom_flex: 1.4e-4 * 0.45,
                nom_top_air_mass_01: 1.08,
                nom_bottom_air_mass_01: 1.06,
            },
            params.cavity_coupling_scale,
            params.cavity_vent_resistance,
            params.cavity_cross_mode_couple,
            &batter.modes,
            Some(&resonant.modes),
            sample_rate_hz,
        )?;

        let cav_freqs_opt = cavity
            .mode_bank
            .as_ref()
            .map(|cb| &cb.freq_hz[..CAVITY_MODES]);
        let shell_wall = CylindricalShellWall::new(
            ShellWallSpec {
                n_modes: SHELL_WALL_MODES,
                radius_m: SNARE_RADIUS_M,
                depth_m: SNARE_DEPTH_M,
                // 6 mm 7-ply maple drum shell (~4.2 kg/m^2 areal density), ovalizing/bending modes 426-710 Hz.
                areal_density_kg_m2: 4.2,
                f_min_hz: 426.0,
                f_max_hz: 710.0,
                sigma0_s_inv: params.shell_wall_sigma0_s_inv,
                sigma_freq_exp: 0.35,
                rim_couple_angle_48k: params.shell_wall_rim_couple,
                cavity_couple_angle_48k: 0.75 * params.shell_wall_rim_couple,
                cavity_pressure_coupling: 0.45,
                rad_gain: params.shell_wall_rad_gain,
                mic_r_frac: 0.125 / SNARE_RADIUS_M,
                mic_theta: 4.35,
            },
            &batter.modes,
            192.0,
            1.4e-4,
            1.08,
            cav_freqs_opt,
            sample_rate_hz,
        )?;

        // Concert hickory snare drumstick tip inertia (~7.5g effective striking mass):
        // Hertzian outer touch (p=1.60) + progressively hardening inner hardwood bead (p=2.40 > p_outer)
        // so pp strokes stay warm while ff strokes gain crisp wooden bead crack without 0.2 ms spike.
        let stick = DualLayerStick::new(
            0.0075,
            params.stick_stiffness_k,
            1.60,
            params.stick_damping_eta,
            params.stick_core_stiffness_k,
            2.40,
            0.35 * params.stick_damping_eta,
            StickKinematics {
                v_min_m_s: params.stick_v_min_m_s,
                v_max_m_s: params.stick_v_max_m_s,
                velocity_exp: SNARE_VELOCITY_EXP,
            },
        );
        let wire_bed = build_wire_bed(params);
        let wire_accesses = build_wire_accesses(&resonant);
        let (wire_coil_bank, wire_block_offsets) = build_wire_coil_bank(params, sample_rate_hz)?;
        let mut wire_subspace_u = vec![0.0_f64; wire_coil_bank.padded_len].into_boxed_slice();
        let mut wire_strand_active = [false; SNARE_WIRE_POINTS];
        fill_wire_subspace_vectors(
            &mut wire_subspace_u,
            &mut wire_strand_active,
            &wire_coil_bank,
            &wire_block_offsets,
        );
        let mut wire_rad_w = vec![0.0_f64; wire_coil_bank.padded_len].into_boxed_slice();
        fill_wire_rad_weights(&mut wire_rad_w, &wire_coil_bank, params.snare_coil_rad_tilt);
        let (wire_rad_b0, wire_rad_a1) = super::builders::wire_radiation_bilinear(sample_rate_hz);

        let hall = build_hall_coupler(
            &batter,
            &resonant,
            &shell_wall.bank,
            &wire_coil_bank,
            params,
            sample_rate_hz,
        )?;

        let mut asm = Self {
            batter,
            resonant,
            shell_wall,
            cavity,
            stick,
            wire_bed,
            wire_accesses,
            wire_coil_bank,
            wire_block_offsets,
            wire_subspace_u,
            wire_strand_active,
            wire_rad_w,
            wire_rad_b0,
            wire_rad_a1,
            wire_rad_prev_v: 0.0,
            wire_rad_prev_p: 0.0,
            schur_mob: SnareSchurMobilities::default(),
            hall,
        };
        asm.hall.coupler.sync_banks(&[
            &asm.batter.bank,
            &asm.resonant.bank,
            &asm.shell_wall.bank,
            &asm.wire_coil_bank,
        ]);
        asm.refresh_schur_mobilities();
        Ok(asm)
    }

    /// Recomputes precomputed constant Schur mobilities allocation-free from live modal banks.
    pub fn refresh_schur_mobilities(&mut self) {
        self.schur_mob.y_baa = self
            .batter
            .bank
            .port_mobility(&self.batter.area_acc, &self.batter.area_acc);
        self.schur_mob.y_raa = self
            .resonant
            .bank
            .port_mobility(&self.resonant.area_acc, &self.resonant.area_acc);
        self.schur_mob.y_saa = self
            .shell_wall
            .bank
            .port_mobility(&self.shell_wall.area_acc, &self.shell_wall.area_acc);
        for slot in 0..STRIKE_SLOTS {
            let acc_s = &self.batter.strike_accesses[slot];
            self.schur_mob.y_sa[slot] = self.batter.bank.port_mobility(acc_s, &self.batter.area_acc);
            self.schur_mob.y_ss_head[slot] = self.batter.bank.port_mobility(acc_s, acc_s);
        }
        for i in 0..SNARE_WIRE_POINTS {
            self.schur_mob.y_wire_area[i] = self
                .resonant
                .bank
                .port_mobility(&self.wire_accesses[i], &self.resonant.area_acc);
            for j in i..SNARE_WIRE_POINTS {
                let y_ij = self
                    .resonant
                    .bank
                    .port_mobility(&self.wire_accesses[i], &self.wire_accesses[j]);
                self.schur_mob.y_wire_wire[i][j] = y_ij;
                self.schur_mob.y_wire_wire[j][i] = y_ij;
            }
        }
    }

    /// Re-applies all passive SI parameters, optional Stage-2 BPTT overlay, and re-discretizes
    /// without heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_params_in_place(
        &mut self,
        params: &SnarePhysicalParams,
        sample_rate_hz: f64,
        decay_mult: f64,
        bright_shift: f64,
        hard_scale: f64,
        pitch_ratio: f64,
        body_mic_distance: f64,
        bptt_preset: Option<&PassiveBodyBpttPreset>,
    ) -> Result<(), &'static str> {
        self.batter
            .apply_tuning_in_place(&batter_tuning(params, decay_mult, bright_shift), sample_rate_hz)?;
        self.resonant.apply_tuning_in_place(
            &resonant_tuning(params, decay_mult, bright_shift),
            sample_rate_hz,
        )?;
        self.batter.set_pitch_ratio(pitch_ratio);
        self.resonant.set_pitch_ratio(pitch_ratio);

        self.shell_wall.update_in_place(
            params.shell_wall_sigma0_s_inv * decay_mult,
            0.35,
            params.shell_wall_rim_couple,
            0.75 * params.shell_wall_rim_couple,
            params.shell_wall_rad_gain,
            sample_rate_hz,
        )?;
        self.cavity.update_in_place(
            params.cavity_coupling_scale,
            params.cavity_vent_resistance,
            params.cavity_cross_mode_couple,
            sample_rate_hz,
        )?;

        self.stick.kinematics =
            StickKinematics {
                v_min_m_s: params.stick_v_min_m_s,
                v_max_m_s: params.stick_v_max_m_s,
                velocity_exp: SNARE_VELOCITY_EXP,
            };
        self.stick.sav.stiffness_k = (params.stick_stiffness_k * hard_scale).clamp(1e5, 5e8);
        self.stick.sav.damping_eta = params.stick_damping_eta;
        self.stick.sav.set_inner_core(
            (params.stick_core_stiffness_k * hard_scale).clamp(0.0, 2e10),
            2.40,
            0.35 * params.stick_damping_eta,
        );

        update_wire_bed_in_place(&mut self.wire_bed, params, decay_mult);
        for k in 0..WIRE_COIL_MODES {
            let f = self.wire_coil_bank.freq_hz[k];
            self.wire_coil_bank.sigma_s_inv[k] =
                wire_coil_sigma(f, params.snare_coil_sigma0_s_inv, decay_mult);
        }
        self.wire_coil_bank.prepare(sample_rate_hz)?;
        fill_wire_subspace_vectors(
            &mut self.wire_subspace_u,
            &mut self.wire_strand_active,
            &self.wire_coil_bank,
            &self.wire_block_offsets,
        );
        fill_wire_rad_weights(
            &mut self.wire_rad_w,
            &self.wire_coil_bank,
            params.snare_coil_rad_tilt + bright_shift,
        );
        let (wb0, wa1) = super::builders::wire_radiation_bilinear(sample_rate_hz);
        self.wire_rad_b0 = wb0;
        self.wire_rad_a1 = wa1;

        let angles = hall_port_angles(params);
        let wet_scale = HALL_WET_SCALE_MULT * params.hall_fdn_mix;
        self.hall.update_in_place(
            angles,
            params.hall_fdn_rt60_s,
            params.hall_fdn_lp_hz,
            wet_scale,
            sample_rate_hz,
        )?;
        self.hall.set_body_mic_distance(body_mic_distance);

        // Apply optional strictly passive Stage-2 BPTT overlay in place (zero allocations),
        // aligning bucket offsets 1-to-1 with `build_snare_bptt_bundle` and passively scaling
        // strike admittance so `admittance_knots` and `rad_parity_knots` match training exactly.
        if let Some(bptt) = bptt_preset {
            let mut off = 0_usize;
            apply_bptt_to_bank_in_place(
                bptt,
                off,
                BPTT_BATTER_BUCKETS,
                BATTER_MODES,
                &mut self.batter.bank,
                &mut self.batter.rad_weights,
                &mut self.batter.strike_accesses,
                sample_rate_hz,
            )?;
            off += BPTT_BATTER_BUCKETS;
            apply_bptt_to_bank_in_place(
                bptt,
                off,
                BPTT_SHELL_BUCKETS,
                SHELL_WALL_MODES,
                &mut self.shell_wall.bank,
                &mut self.shell_wall.rad_weights,
                &mut [],
                sample_rate_hz,
            )?;
            off += BPTT_SHELL_BUCKETS;
            apply_bptt_to_bank_in_place(
                bptt,
                off,
                BPTT_RESONANT_BUCKETS,
                RESONANT_MODES,
                &mut self.resonant.bank,
                &mut self.resonant.rad_weights,
                &mut [],
                sample_rate_hz,
            )?;
            off += BPTT_RESONANT_BUCKETS;
            apply_bptt_to_bank_in_place(
                bptt,
                off,
                BPTT_WIRE_BUCKETS,
                WIRE_COIL_MODES,
                &mut self.wire_coil_bank,
                &mut self.wire_rad_w,
                &mut [],
                sample_rate_hz,
            )?;
            apply_bptt_to_hall_in_place(bptt, &mut self.hall, sample_rate_hz);
        }
        self.refresh_schur_mobilities();
        Ok(())
    }
}
