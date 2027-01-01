//! Chinese erhu with two steel strings (36 transverse and 4 torsional modes each).
//! A captive three-point bow, three bridge degrees of freedom, two string
//! afterlengths, a separate felt contact, 80 membrane and 8 coupled side-wall
//! modes. The air path spans 132 mm including its 12 mm front volume.
//! Finite-distance pressure observation with optional reflections and coupled room modes.

mod afterlength;
mod felt;
mod finger;
mod practice_room;
mod radiation;

/// Monolithic 16-port Woodbury/Schur solver for bow, strings, bridge, felt pad, skin, and cavity.
pub mod bridge;
/// First-principles modal & waveguide geometry builders.
pub mod geometry;
/// Expressive fretless left-hand & captive-bow right-hand performance controller.
pub mod gesture;
/// SI physical estimates and passive calibration bounds.
pub mod params;
mod schur_ops;
mod stopping;
mod wood;

pub use params::{ERHU_CALIB_DIM, ERHU_PARAM_BOUNDS, ErhuPhysicalSpec};

use crate::MacroParams;
use crate::instruments::chordophones::gpu_tables::ChordophoneGpuBodyTables;
use crate::instruments::{BodyGpuSpec, Instrument, PhysicalParamBound};
use crate::phs::{
    ElastoPlasticBowRibbon, EnergyLedger, HelmholtzCavityPort, LossyBore1D, ModalNonlinearity,
    PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use bridge::ErhuBridgeSolver;
use std::f64::consts::FRAC_PI_4;
use geometry::{
    BuiltPythonSkin, BuiltString, build_cavity_tube, build_helmholtz_cavity, build_python_skin,
    build_room_fdn, build_string, update_string_bow_accesses_stopped,
};
pub use gesture::ErhuMotion;
use gesture::{BowGestureFrame, ErhuGestureController};
use params::{A4_HZ, D4_HZ, ERHU_FDN_CHANNELS};
use radiation::Receiver;

/// Multiphysics Chinese Erhu implementing [`Instrument`] on `crate::phs::*`.
#[derive(Clone, Debug)]
pub struct Erhu {
    sample_rate_hz: f64,
    dt: f64,
    spec: ErhuPhysicalSpec,
    strings: [BuiltString; 2],
    bow: ElastoPlasticBowRibbon,
    skin: BuiltPythonSkin,
    bridge: ErhuBridgeSolver,
    cavity: HelmholtzCavityPort,
    cavity_tube: LossyBore1D,
    room_fdn: UnitaryFdnBank,
    gesture: ErhuGestureController,
    macros: MacroParams,
    lossless_audit: bool,
    receiver: Receiver,
    sample_counter: u64,
    applied_pitch_ratios: [f64; 2],
    output_gain: f64,
    last_dissipated_j: f64,
    last_external_work_j: f64,
    prev_active_str: usize,
    applied_length_ratios: [f64; 2],
    bridge_scales: [f64; 2],
    contact_ratio: f64,
    rest_damped: bool,
    bow_start_m: Option<f64>,
    bow_centre_k: f64,
}

/// Borrowed, read-only state of the acoustic observer. Used to audit the delayed
/// pressure sum and its derivative without storing any additional frame history.
pub struct Observation<'a> {
    /// Physical modal frequencies.
    pub frequencies_hz: &'a [f64],
    /// Mass-normalized post-step modal velocities.
    pub velocities: &'a [f64],
    /// Rear volume flow, in cubic metres per second.
    pub rear_flow: f64,
    /// Front volume-flow projection in delay-major order (stride = number of modes).
    pub front_taps: &'a [f64],
    /// Whole sample delay to the back aperture.
    pub rear_delay: usize,
    /// Coefficients for the two bracketing rear travel times.
    pub rear_coeff: [f64; 2],
    /// Conversion from observer pressure to normalized audio.
    pub pascal_gain: f64,
    /// Sampling rate of the pressure integral.
    pub rate_hz: f64,
}

impl Erhu {
    /// Scale the passive axial shear transfer. Set to zero to isolate the lateral coupling.
    pub fn set_axial_transfer(&mut self, share: f64) -> Result<(), &'static str> {
        if self.sample_counter != 0 || !(0.0..=0.35).contains(&share) {
            return Err("expected axial transfer between zero and 0.35 before performance");
        }
        self.bow.rosin_long_coupling = share;
        Ok(())
    }

    /// Change ribbon size and spatial rosin contrast before starting a performance.
    /// A count of zero selects the rigid, massless limiting case for an ablation.
    pub fn set_hair(&mut self, strands: u16, roughness: f64) -> Result<(), &'static str> {
        if self.sample_counter != 0
            || (strands != 0 && !(80..=260).contains(&strands))
            || !(0.0..=0.35).contains(&roughness)
        {
            return Err("set a plausible bow on a fresh or reset instrument");
        }
        configure_hair(&mut self.bow, strands, roughness);
        self.bow_centre_k = self.bow.hair_stiffness_n_m;
        Ok(())
    }

    /// For a physically planned stroke, locate the contact along the hair from
    /// the frog. None uses the mid-bow limiting case (for unbounded MIDI).
    pub fn set_bow_start(&mut self, position_m: Option<f64>) -> Result<(), &'static str> {
        if self.sample_counter != 0
            || position_m.is_some_and(|x| !(0.015..=HAIR_LENGTH - 0.015).contains(&x))
        {
            return Err("set a valid starting point on the bow before playing");
        }
        self.bow_start_m = position_m;
        Ok(())
    }

    /// The two taut axial segments act in parallel. For a piecewise-linear
    /// displacement their integrated effective mass stays rho*A*L/3, while
    /// k(x) = EA/x + EA/(L-x). The moving constraint does parameter work
    /// 1/2 e² dk at fixed extension; never infer that work from output energy.
    fn follow_hair(&mut self) -> f64 {
        let Some(start) = self.bow_start_m else {
            return 0.;
        };
        let x = (start + self.bow.bow_pos_m).clamp(0.01, HAIR_LENGTH - 0.01);
        let k = self.bow_centre_k * HAIR_LENGTH.powi(2) / (4.0 * x * (HAIR_LENGTH - x));
        let work = 0.5 * (k - self.bow.hair_stiffness_n_m) * self.bow.hair_stretch_m.powi(2);
        self.bow.hair_stiffness_n_m = k;
        self.bow.hair_damping_kg_s = (self.bow.hair_mass_kg * k).sqrt() / 8.;
        work
    }

    /// Single receiver with azimuth relative to the axis of the box, horizontal
    /// range in metres, and elevation in metres relative to the membrane centre.
    pub fn set_receiver_position(
        &mut self,
        degrees: f64,
        range: f64,
        height: f64,
    ) -> Result<(), &'static str> {
        if self.sample_counter != 0
            || !(-72.0..=72.0).contains(&degrees)
            || !(0.20..=1.2).contains(&range)
            || !(-0.45..=0.9).contains(&height)
        {
            return Err("invalid microphone position or performance already active");
        }
        self.receiver.angle = degrees;
        self.receiver.radius_m = range;
        self.receiver.elevation_m = height;
        self.receiver
            .prepare(&self.skin.bank, &self.spec, self.sample_rate_hz);
        Ok(())
    }

    /// Snapshot at the last rendered sample, no allocation.
    pub fn observation(&self) -> Observation<'_> {
        self.receiver.snapshot(&self.skin.bank, self.output_gain)
    }

    /// Apply the radiation subspace of an Amphion passive body preset to the
    /// modes before the flight-time sum. No gain is applied to output audio.
    /// Load after the SI preset and before rendering. Non-observation operators
    /// must be at identity as this path does not fit mechanical damping or the room.
    pub fn apply_radiation_preset(
        &mut self,
        p: &crate::instruments::PassiveBodyBpttPreset,
    ) -> Result<(), &'static str> {
        p.validate()?;
        if p.instrument != "erhu"
            || p.bounds.max_rad_log > 1.8
            || p.damp_knots
                .iter()
                .chain(&p.admittance_knots)
                .chain(&p.fdn_phi_logits)
                .chain(&p.fdn_gain_logits)
                .chain(&p.fdn_rad_log)
                .any(|&v| v != 0.)
        {
            return Err("expected a radiation-only erhu preset");
        }
        if self.sample_counter != 0 {
            return Err("load the radiation preset on a fresh or reset instrument");
        }
        for (i, (&f, &sigma)) in self
            .skin
            .bank
            .freq_hz
            .iter()
            .zip(&self.skin.bank.sigma_s_inv)
            .enumerate()
        {
            let (_, _, scale) = p.project_mode_operators(i, f, sigma);
            self.receiver.set_gain(i, scale);
        }
        self.receiver
            .prepare(&self.skin.bank, &self.spec, self.sample_rate_hz);
        Ok(())
    }
    /// Constructs a concert Erhu with default SI model parameters at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::from_spec(ErhuPhysicalSpec::default(), sample_rate_hz)
    }

    /// Constructs a concert Erhu from a custom passive [`ErhuPhysicalSpec`].
    pub fn from_spec(spec: ErhuPhysicalSpec, sample_rate_hz: f64) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("erhu sample rate must be finite and positive");
        }
        if spec.panel_thickness_m != 0. && !(0.0035..=0.008).contains(&spec.panel_thickness_m) {
            return Err("invalid erhu wall thickness");
        }
        if let Some([r, h, t]) = spec.bridge_dimensions_m {
            if !(0.005..=0.009).contains(&r)
                || !(0.006..=0.012).contains(&h)
                || !(0.0004..=0.004).contains(&t)
                || t >= h
            {
                return Err("invalid erhu bridge geometry");
            }
        }
        felt::validate(&spec)?;
        finger::validate(&spec)?;
        let core_sr = 2.0 * sample_rate_hz;
        let str_d4 = build_string(D4_HZ, spec.tension_d4_n, spec.inharm_b_d4, &spec, core_sr)?;
        let str_a4 = build_string(A4_HZ, spec.tension_a4_n, spec.inharm_b_a4, &spec, core_sr)?;
        let skin = build_python_skin(&spec, core_sr)?;
        let bridge = ErhuBridgeSolver::from_spec(&spec, skin.bank.padded_len);
        let cavity = build_helmholtz_cavity(&spec);
        let cavity_tube = build_cavity_tube(&spec, core_sr)?;
        let room_fdn = build_room_fdn(&spec, sample_rate_hz)?;
        let bow = build_bow(&spec);
        let gesture = ErhuGestureController::new(sample_rate_hz);

        let receiver = Receiver::new(&skin.bank, &spec, sample_rate_hz);
        let mut erhu = Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            spec: spec.clone(),
            strings: [str_d4, str_a4],
            bow_centre_k: bow.hair_stiffness_n_m,
            bow_start_m: None,
            bow,
            skin,
            bridge,
            cavity,
            cavity_tube,
            room_fdn,
            gesture,
            macros: MacroParams::default(),
            lossless_audit: false,
            receiver,
            sample_counter: 0,
            applied_pitch_ratios: [1.0, 1.0],
            output_gain: 0.7,
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            prev_active_str: 0,
            applied_length_ratios: [1.0; 2],
            bridge_scales: [1.0; 2],
            contact_ratio: spec.bow_beta,
            rest_damped: false,
        };
        erhu.apply_room_fdn_angles();
        erhu.refresh_all_caches();
        Ok(erhu)
    }

    /// Diagnostic pluck on a resting instrument. The fraction is measured
    /// from the finger or top nut along the sounding length. The stored elastic
    /// energy is the requested initial energy, outside the subsequent bow work.
    pub fn start_pluck(
        &mut self,
        frame: ErhuMotion,
        side: usize,
        fraction: f64,
        energy_j: f64,
    ) -> Result<(), &'static str> {
        if self.sample_counter != 0
            || side > 1
            || !(0.04..=0.96).contains(&fraction)
            || !(1e-9..=1e-3).contains(&energy_j)
            || frame.damp
            || frame.load_n != 0.
            || frame.velocity_m_s != 0.
        {
            return Err("invalid diagnostic pluck or non-resting engine");
        }
        self.process_motion(&[frame], &mut [0.], &mut [0.])?;
        finger::deflect(&mut self.strings[side], fraction, energy_j);
        Ok(())
    }

    fn refresh_all_caches(&mut self) {
        let dt_sub = 0.5 * self.dt;
        self.bridge.refresh_skin_cache(&self.skin);
        for s in 0..2 {
            let bs = self.bridge_scales[s];
            self.bridge
                .refresh_string_cache(s, &self.strings[s], bs, dt_sub);
        }
    }

    /// Toggles passive left-finger / bow-hair release damping strictly in place (zero alloc)
    /// so unbowed rests settle cleanly to silence without residual steel-string hum.
    fn set_string_release_damping(&mut self, damped: bool) {
        if damped == self.rest_damped {
            return;
        }
        const RELEASE_SCALE: f64 = 32.0;
        let factor = if damped {
            RELEASE_SCALE
        } else {
            1.0 / RELEASE_SCALE
        };
        let core_sr = 2.0 * self.sample_rate_hz;
        for st in &mut self.strings {
            let bank = &mut st.bank;
            for k in 0..params::STRING_TOTAL_MODES {
                bank.sigma_s_inv[k] = (bank.sigma_s_inv[k] * factor).max(0.1);
            }
            let _ = bank.prepare(core_sr);
        }
        self.rest_damped = damped;
        self.refresh_all_caches();
    }

    /// Borrows the active continuous SI physical specification.
    pub fn physical_spec(&self) -> &ErhuPhysicalSpec {
        &self.spec
    }

    /// Exports 256-mode GPU python-skin + 16-ch FWHT FDN tables for Gate G5 verification.
    pub fn gpu_body_tables(&self) -> ChordophoneGpuBodyTables {
        let n = self.skin.bank.freq_hz.len();
        let mut rad_l = Vec::with_capacity(n);
        let mut rad_r = Vec::with_capacity(n);
        for k in 0..n {
            let v =
                self.skin.rad_monopole[k] + self.spec.rad_dipole_weight * self.skin.rad_dipole[k];
            rad_l.push(v);
            rad_r.push(v);
        }
        ChordophoneGpuBodyTables::from_modal_and_fdn(
            &self.skin.bank,
            &self.skin.plunge_access.phi,
            &self.skin.rock_access.phi,
            &rad_l,
            &rad_r,
            &self.room_fdn,
            &self.skin.fdn_coupled_modes,
            256,
            self.sample_rate_hz,
        )
    }

    /// Returns the live stored energy (J) inside the room FDN (excludes internal `cavity_tube`).
    #[inline]
    pub fn room_fdn_energy_j(&self) -> f64 {
        self.room_fdn.hamiltonian_energy_j()
    }

    fn apply_room_fdn_angles(&mut self) {
        let angle = if self.macros.room_mix <= 1e-6 {
            0.0
        } else {
            ((0.018 + 0.065 * self.spec.room_fdn_mix)
                * (2.0 * self.macros.room_mix).clamp(0.0, 2.0)
                * (48_000.0 / self.sample_rate_hz).sqrt())
            .clamp(0.0, FRAC_PI_4)
        };
        for ch in 0..ERHU_FDN_CHANNELS {
            self.room_fdn.set_port_angle(ch, angle);
        }
    }

    /// Rebuilds physics tables in-place after updating `self.spec` (called by `apply_physical_params`).
    fn rebuild_physics_from_spec(&mut self) -> Result<(), &'static str> {
        let sr = self.sample_rate_hz;
        let core_sr = 2.0 * sr;
        let lossless = self.lossless_audit;
        self.strings[0] = build_string(
            D4_HZ,
            self.spec.tension_d4_n,
            self.spec.inharm_b_d4,
            &self.spec,
            core_sr,
        )?;
        self.strings[1] = build_string(
            A4_HZ,
            self.spec.tension_a4_n,
            self.spec.inharm_b_a4,
            &self.spec,
            core_sr,
        )?;
        self.skin = build_python_skin(&self.spec, core_sr)?;
        self.receiver = Receiver::new(&self.skin.bank, &self.spec, sr);
        self.bridge = ErhuBridgeSolver::from_spec(&self.spec, self.skin.bank.padded_len);
        self.cavity = build_helmholtz_cavity(&self.spec);
        self.cavity_tube = build_cavity_tube(&self.spec, core_sr)?;
        self.room_fdn = build_room_fdn(&self.spec, sr)?;
        self.apply_room_fdn_angles();
        self.bow = build_bow(&self.spec);
        self.bow_start_m = None;
        self.bow_centre_k = self.bow.hair_stiffness_n_m;
        self.applied_pitch_ratios = [1.0, 1.0];
        self.rest_damped = false;
        self.restore_open_accesses();
        self.set_lossless_audit(lossless);
        self.refresh_all_caches();
        Ok(())
    }

    fn restore_open_accesses(&mut self) {
        self.applied_length_ratios = [1.0; 2];
        self.bridge_scales = [1.0; 2];
        self.contact_ratio = self.midi_contact();
        for st in &mut self.strings {
            update_string_bow_accesses_stopped(
                &mut st.bow_accesses,
                &st.bank,
                self.contact_ratio,
                1.0,
            );
        }
        self.refresh_all_caches();
    }

    fn midi_contact(&self) -> f64 {
        (self.spec.bow_beta + (self.macros.exciter_position - 0.5) * 0.05).clamp(0.05, 0.14)
    }

    /// Render a section of an explicitly planned physical performance without forcing
    /// string choice, bow direction or a release on every MIDI note boundary.
    /// The entire input block is validated before advancing any physical state.
    pub fn process_motion(
        &mut self,
        input: &[ErhuMotion],
        left: &mut [f32],
        right: &mut [f32],
    ) -> Result<(), &'static str> {
        if input.len() != left.len() || input.len() != right.len() {
            return Err("erhu motion and output lengths differ");
        }
        if !input.iter().all(|m| m.valid(&self.spec)) {
            return Err("invalid erhu motion in SI units");
        }
        if let Some(start) = self.bow_start_m {
            let mut x = start + self.bow.bow_pos_m + self.bow.hair_stretch_m;
            for m in input {
                x += self.dt * m.velocity_m_s;
                if !(0.01..=HAIR_LENGTH - 0.01).contains(&x) {
                    return Err("planned travel exceeds available bow hair");
                }
            }
        }
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        for ((m, l), r) in input.iter().zip(left).zip(right) {
            self.set_string_release_damping(m.damp && !self.lossless_audit);
            let active_string = if m.load_n == 0.0 {
                self.prev_active_str
            } else {
                usize::from(m.load_n < 0.0)
            };
            let length_ratios = m
                .speaking_m
                .map(|length| self.spec.string_length_m / length);
            let tension_ratios = [
                m.tension_n[0] / self.spec.tension_d4_n,
                m.tension_n[1] / self.spec.tension_a4_n,
            ];
            // f ~ sqrt(T) / L, modal inverse mass ~ 1/L, slope transformer ~ sqrt(T/L).
            let g = BowGestureFrame {
                active_string,
                bow_vel_m_s: m.velocity_m_s,
                bow_force_n: m.load_n.abs(),
                pitch_ratios: core::array::from_fn(|i| length_ratios[i] * tension_ratios[i].sqrt()),
            };
            let (x, y) = self.drive(g, length_ratios, m.contact_m / self.spec.string_length_m);
            *l = x as f32;
            *r = y as f32;
        }
        Ok(())
    }

    /// Advances one sample across all coupled multiphysics subsystems and returns stereo `(L, R)`.
    fn step_sample(&mut self) -> (f64, f64) {
        let lossless = self.lossless_audit;
        let friction_macro = 0.65 + 0.70 * self.macros.exciter_friction;
        let g = self.gesture.step(
            &self.spec,
            [
                self.strings[0].char_impedance,
                self.strings[1].char_impedance,
            ],
            friction_macro,
            lossless,
        );

        // A single peg correction per string offsets load-dependent pitch sharpening.
        // This affects the MIDI adapter only. Physical motion specifies its own tension.
        let lengths = g.pitch_ratios;
        let mut tuned = g;
        tuned.pitch_ratios = [
            lengths[0] * (-7.0 / 1200.0_f64).exp2(),
            lengths[1] * (-6.0 / 1200.0_f64).exp2(),
        ];
        self.drive(tuned, lengths, self.midi_contact())
    }

    fn drive(&mut self, g: BowGestureFrame, length_ratios: [f64; 2], pos_beta: f64) -> (f64, f64) {
        let lossless = self.lossless_audit;
        let dt_sub = 0.5 * self.dt;
        let mut step_diss = 0.0_f64;
        let mut tuning_work = 0.0;
        if self.sample_counter % 8 == 0 {
            let position_changed = (pos_beta - self.contact_ratio).abs() > 2e-6;
            for (s, &length) in length_ratios.iter().enumerate() {
                if position_changed
                    || (length - self.applied_length_ratios[s]).abs() > 1e-6
                    || (g.pitch_ratios[s] - self.applied_pitch_ratios[s]).abs() > 1e-6
                {
                    let st = &mut self.strings[s];
                    // A step greater than about 22 cents in 8 samples indicates a new
                    // stopped point. A written slide and vibrato are continuous.
                    let ratio = self.applied_length_ratios[s] / length;
                    if !lossless && (ratio - 1.).abs() > 0.013 {
                        step_diss += stopping::change_stop(st, ratio);
                    }
                    if st.finger.enabled() {
                        let pressed = length > 1.001;
                        if !lossless && ((ratio - 1.).abs() > 0.013 || !pressed) {
                            step_diss += st.finger.clear();
                        }
                        st.finger.pressed = pressed;
                    }
                    // Retuning preserves displacement, not energy. The left hand
                    // supplies or absorbs this work separately from stop damping.
                    tuning_work += st.bank.set_pitch_ratio_work_j(g.pitch_ratios[s]);
                    update_string_bow_accesses_stopped(
                        &mut st.bow_accesses,
                        &st.bank,
                        pos_beta,
                        length,
                    );
                    self.applied_pitch_ratios[s] = g.pitch_ratios[s];
                    self.applied_length_ratios[s] = length;
                    self.bridge_scales[s] = g.pitch_ratios[s] / length.sqrt();
                    self.bridge
                        .refresh_string_cache(s, st, self.bridge_scales[s], dt_sub);
                }
            }
            if position_changed {
                self.contact_ratio = pos_beta;
            }
        }
        self.sample_counter += 1;

        if g.active_string != self.prev_active_str {
            if !lossless {
                step_diss += self.bow.bristle_energy_j();
                self.bow.reset_bristles();
            }
            self.prev_active_str = g.active_string;
        }
        // The resolved elasto-plastic contact produces slip transients. No independent
        // sample-rate random perturbation of bow speed or normal force.
        let v_abs = g.bow_vel_m_s.abs();
        self.bow.v_stribeck = (self.spec.bow_v_stribeck
            * (0.68 + 0.92 * (v_abs / self.spec.bow_vel_scale.max(0.1))))
        .clamp(0.14, 0.72);
        let position_work = self.follow_hair();
        self.bow.bow_vel_m_s = g.bow_vel_m_s;
        self.bow.bow_force_n = g.bow_force_n.max(0.0);
        let beta_scales = self.bridge_scales;

        // 1 & 2. Two exact dt/2 monolithic 16-port Schur + conservative 132 mm bore sub-steps
        // (96 kHz internal at 48 kHz SR) for razor-sharp Helmholtz corners and <1e-12 power balance.
        let tel_a = self.bridge.step(
            &mut self.strings,
            beta_scales,
            g.active_string,
            &mut self.bow,
            &mut self.skin,
            &mut self.cavity,
            dt_sub,
            lossless,
        );
        let (_, bore_diss_a) = self.step_cavity_bore_coupled(dt_sub);
        let tel_b = self.bridge.step(
            &mut self.strings,
            beta_scales,
            g.active_string,
            &mut self.bow,
            &mut self.skin,
            &mut self.cavity,
            dt_sub,
            lossless,
        );
        let (p_window, bore_diss_b) = self.step_cavity_bore_coupled(dt_sub);
        step_diss += tel_a.dissipated_j + tel_b.dissipated_j + bore_diss_a + bore_diss_b;
        let step_work = tel_a.external_work_j + tel_b.external_work_j + position_work + tuning_work;

        // 3. Conservative 2-way Givens wave-port exchange: Python Skin <-> 16-ch Fwht16 FDN.
        // O(16) exact energy delta (only the 16 active delay taps & 16 coupled skin velocities change).
        let (fdn_l, fdn_r, fdn_diss) = if self.macros.room_mix <= 1e-6 {
            (0.0, 0.0, 0.0)
        } else {
            let ((l, r), diss) = self.room_fdn.step_coupled_modal_with_dissipation(
                &mut self.skin.bank.p,
                &self.skin.fdn_coupled_modes,
            );
            (l, r, diss)
        };
        step_diss += fdn_diss;

        self.last_dissipated_j += step_diss;
        self.last_external_work_j += step_work;

        // 4. Physical multipole acoustic radiation (zero post-EQ, zero biquads!).
        self.radiate_stereo(p_window, fdn_l, fdn_r)
    }

    /// Exact conservative 2-way pressure-flow exchange between `HelmholtzCavityPort` and `LossyBore1D`.
    fn step_cavity_bore_coupled(&mut self, dt: f64) -> (f64, f64) {
        let e_before = self.cavity.kinetic_energy_j() + self.cavity_tube.hamiltonian_energy_j();
        let (a0, p0_free) = self.cavity_tube.entrance_implicit_params(0.0, dt);
        let p0_mid_free = 0.5 * (self.cavity_tube.p[0] + p0_free);
        let u_old = self.cavity.p_h / self.cavity.mass_h;
        let denom = 1.0 + (dt) / (4.0 * self.cavity.mass_h * a0);
        let u_mid = (u_old - (0.5 * dt / self.cavity.mass_h) * p0_mid_free) / denom;

        self.cavity.p_h = 2.0 * self.cavity.mass_h * u_mid - self.cavity.p_h;
        let (_, p_rad) = self.cavity_tube.step_port(u_mid, dt);
        let e_after = self.cavity.kinetic_energy_j() + self.cavity_tube.hamiltonian_energy_j();
        let diss = if self.lossless_audit {
            0.0
        } else {
            (e_before - e_after).max(0.0)
        };
        (p_rad, diss)
    }

    /// Observe pressure in air from the skin and rear window at their respective propagation times.
    fn radiate_stereo(&mut self, p_window: f64, fdn_l: f64, fdn_r: f64) -> (f64, f64) {
        let end = &self.cavity_tube.rad_end;
        let flow = 0.5 * (end.v_state + end.v_prev) + p_window / end.r_rad;
        let dry = self.receiver.pressure(&self.skin.bank.p, flow);
        let room = self.macros.room_mix;
        if room <= 1e-6 {
            return (self.output_gain * dry, self.output_gain * dry);
        }
        let [early_l, early_r] = self.receiver.room.reflected(dry);
        let wet = self.spec.room_fdn_mix * self.receiver.room.diffuse_scale;
        let left = self.output_gain * (dry + room * (early_l + wet * fdn_l));
        let right = self.output_gain * (dry + room * (early_r + wet * fdn_r));
        (left, right)
    }
}

const HAIR_LENGTH: f64 = 0.77;
// Axial motion of an idealized triangular tent on the bow hair. The tip
// and frog translate with the stick. For a mid-bow contact the two halves
// contribute in parallel, m_eff=m/3 and k=4EA/L. E and rho are hair
// material priors; count and active length are representative, not measured.
fn configure_hair(bow: &mut ElastoPlasticBowRibbon, strands: u16, roughness: f64) {
    let area = f64::from(strands) * std::f64::consts::PI * 0.0001_f64.powi(2);
    let l = HAIR_LENGTH;
    bow.hair_mass_kg = 1300.0 * area * l / 3.;
    bow.hair_stiffness_n_m = 4. * 5.5e9 * area / l;
    bow.hair_damping_kg_s = (bow.hair_mass_kg * bow.hair_stiffness_n_m).sqrt() / 8.;
    bow.rosin_asperity_depth = roughness;
}

fn build_bow(spec: &ErhuPhysicalSpec) -> ElastoPlasticBowRibbon {
    let mut bow = ElastoPlasticBowRibbon::new(3);
    // Uniform 3-point ribbon weights maximize per-point normal load & chatter margin.
    bow.weights = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0];
    // Scale bristle damping proportionally to sqrt(sigma_0) to preserve critically damped presliding.
    bow.sigma_0 = spec.bow_sigma0_n_m.clamp(3_000.0, 20_000.0);
    bow.sigma_1_base = 0.11 * (bow.sigma_0 / 9_500.0).sqrt();
    bow.sigma_2 = 0.014;
    bow.mu_s = spec.bow_mu_s;
    bow.mu_d = spec.bow_mu_d;
    bow.v_stribeck = spec.bow_v_stribeck;
    bow.breakaway_ratio = 0.70;
    // Spatial roughness is evaluated on the moving bow, never added at the receiver.
    // Mild thermal sensitivity is a fitted approximation, not a measured rosin curve.
    bow.thermal_softening_per_k = 0.007;
    bow.thermal_stribeck_expand = 0.75;
    bow.rosin_grain_wavelength_m = 62e-6;
    configure_hair(&mut bow, 175, 0.070);
    bow.rosin_long_coupling = 0.045;
    bow.bow_force_n = 0.0;
    bow.bow_vel_m_s = 0.0;
    bow.refinement_iters = 0; // Converged by fast 3x3 pre-predictor inside bridge solver!
    bow
}

impl Instrument for Erhu {
    fn prepare(
        &mut self,
        sample_rate_hz: f64,
        _max_block_frames: usize,
    ) -> Result<(), &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("erhu sample rate must be finite and positive");
        }
        self.sample_rate_hz = sample_rate_hz;
        self.dt = 1.0 / sample_rate_hz;
        self.receiver
            .prepare(&self.skin.bank, &self.spec, sample_rate_hz);
        let core_sr = 2.0 * sample_rate_hz;
        self.strings[0].bank.prepare(core_sr)?;
        self.strings[1].bank.prepare(core_sr)?;
        self.skin.bank.prepare(core_sr)?;
        self.cavity.prepare(core_sr)?;
        self.cavity_tube.prepare(core_sr)?;
        self.room_fdn.prepare(sample_rate_hz)?;
        self.apply_room_fdn_angles();
        self.gesture.prepare(sample_rate_hz);
        self.refresh_all_caches();
        Ok(())
    }

    fn reset(&mut self) {
        for st in &mut self.strings {
            st.finger.clear();
        }
        self.strings[0].bank.reset();
        self.strings[1].bank.reset();
        self.strings[0].bank.set_pitch_ratio(1.0);
        self.strings[1].bank.set_pitch_ratio(1.0);
        self.applied_pitch_ratios = [1.0, 1.0];
        self.refresh_all_caches();
        self.bow.reset();
        self.bow.hair_stiffness_n_m = self.bow_centre_k;
        self.bow.hair_damping_kg_s = (self.bow.hair_mass_kg * self.bow_centre_k).sqrt() / 8.;
        self.skin.bank.reset();
        self.bridge.reset();
        self.cavity.reset();
        self.cavity_tube.reset();
        self.room_fdn.reset();
        self.gesture.reset();
        self.sample_counter = 0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.receiver.reset();
        self.prev_active_str = 0;
        self.restore_open_accesses();
        self.set_string_release_damping(false);
    }

    fn note_on(&mut self, note: u8, velocity: f64) {
        self.set_string_release_damping(false);
        self.gesture.note_on(note, velocity);
    }

    fn note_off(&mut self, note: u8) {
        self.gesture.note_off(note);
        if !self.gesture.is_held() && !self.lossless_audit {
            self.set_string_release_damping(true);
        }
    }

    fn set_pedal(&mut self, pedal: f64) {
        self.gesture.set_pedal(pedal);
    }

    fn set_pitch_bend(&mut self, semitones: f64) {
        self.gesture.set_pitch_bend(semitones);
    }

    fn set_expression(&mut self, value: f64) {
        self.gesture.set_expression(value);
    }

    fn set_macros(&mut self, params: &MacroParams) {
        if !params.is_valid() {
            return;
        }
        let was_dry = self.macros.room_mix <= 1e-6;
        let now_dry = params.room_mix <= 1e-6;
        self.macros = *params;
        if was_dry != now_dry {
            self.room_fdn.reset();
            self.receiver.room.reset();
        }
        self.apply_room_fdn_angles();
        // Modulate felt-pad damping & Berger alpha strictly inside passive bounds (identity at 0.5).
        let bright_scale = 2.0_f64.powf((0.5 - params.resonator_brightness) * 1.6);
        self.bridge.pad_damp_perp = (self.spec.felt_pad_damp_ns_m * bright_scale).max(0.2);
        if let Some(ModalNonlinearity::QuarticStretching { alpha, .. }) =
            &mut self.skin.bank.nonlinear
        {
            *alpha = (self.spec.skin_berger_alpha * (2.0 * params.body_nonlinearity)).max(0.0);
        }
        let pos_beta = self.midi_contact();
        self.contact_ratio = pos_beta;
        update_string_bow_accesses_stopped(
            &mut self.strings[0].bow_accesses,
            &self.strings[0].bank,
            pos_beta,
            self.applied_length_ratios[0],
        );
        update_string_bow_accesses_stopped(
            &mut self.strings[1].bow_accesses,
            &self.strings[1].bank,
            pos_beta,
            self.applied_length_ratios[1],
        );
        self.refresh_all_caches();
    }

    fn process_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let n = out_left.len().min(out_right.len());
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        for i in 0..n {
            let (l, r) = self.step_sample();
            out_left[i] = l as f32;
            out_right[i] = r as f32;
        }
    }

    fn set_lossless_audit(&mut self, enabled: bool) {
        if enabled {
            self.set_string_release_damping(false);
        }
        self.lossless_audit = enabled;
        self.strings[0].bank.set_lossless_audit(enabled);
        self.strings[1].bank.set_lossless_audit(enabled);
        self.skin.bank.set_lossless_audit(enabled);
        self.bow.lossless_audit = enabled;
        self.cavity.set_lossless_audit(enabled);
        self.cavity_tube.set_lossless_audit(enabled);
        self.room_fdn.set_lossless_audit(enabled);
        self.refresh_all_caches();
    }

    fn energy_ledger(&self) -> EnergyLedger {
        let skin_total = self.skin.bank.hamiltonian_energy_j();
        let skin_sav = self.skin.bank.sav_energy_j();
        let skin_linear = (skin_total - skin_sav).max(0.0);
        let v_skin = self
            .skin
            .bank
            .current_port_displacement(&self.skin.area_access);
        let cavity_j =
            self.cavity.kinetic_energy_j() + self.cavity.coupled_potential_energy_j(v_skin);
        let linear_j = self.strings[0].bank.hamiltonian_energy_j()
            + self.strings[1].bank.hamiltonian_energy_j()
            + self.strings[0].finger.energy()
            + self.strings[1].finger.energy()
            + skin_linear
            + self.bridge.hamiltonian_energy_j()
            + cavity_j;
        let nonlinear_j = skin_sav + self.bow.hamiltonian_energy_j();
        let wave_j = self.cavity_tube.hamiltonian_energy_j() + self.room_fdn.hamiltonian_energy_j();
        EnergyLedger {
            linear_j,
            nonlinear_j,
            wave_j,
            dissipated_j: self.last_dissipated_j,
            external_work_j: self.last_external_work_j,
        }
    }

    fn primitive_usage(&self) -> PrimitiveUsageCounters {
        let mut c = self.strings[0].bank.usage_counters();
        c.merge(self.strings[1].bank.usage_counters());
        c.merge(self.skin.bank.usage_counters());
        c.merge(self.bridge.ws.usage_counters());
        c.merge(self.cavity.usage_counters());
        c.merge(self.cavity_tube.usage_counters());
        c.merge(self.room_fdn.usage_counters());
        c.exciter_steps += self.bow.steps_executed;
        c
    }

    fn body_gpu_spec(&self) -> Option<BodyGpuSpec> {
        None
    }

    fn physical_param_specs(&self) -> &[PhysicalParamBound] {
        &ERHU_PARAM_BOUNDS
    }

    fn get_physical_params(&self, out: &mut [f64]) {
        self.spec.write_calib_vector(out);
    }

    fn apply_physical_params(&mut self, theta: &[f64]) -> Result<(), &'static str> {
        self.spec.apply_calib_vector(theta)?;
        self.rebuild_physics_from_spec()
    }
}
