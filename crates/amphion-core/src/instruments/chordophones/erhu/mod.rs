//! Multiphysics Chinese **Erhu (二胡)** built strictly on Amphion's closed 4-primitive
//! Port-Hamiltonian narrow waist (`crate::phs::*`): dual stiff steel strings (`28+4` modes),
//! captive 3-pt `ElastoPlasticBowRibbon`, 2-DOF hardwood bridge + felt filter pad (`滤音垫`),
//! 48-mode orthotropic hexagonal ($D_6$) python-skin membrane with Berger SAV,
//! `HelmholtzCavityPort` + `132 mm` `LossyBore1D` rear window, and `Fwht16` `UnitaryFdnBank`.

/// Monolithic 13-port Woodbury/Schur solver for bow, strings, bridge, felt pad, skin, and cavity.
pub mod bridge;
/// First-principles modal & waveguide geometry builders.
pub mod geometry;
/// Expressive fretless left-hand & captive-bow right-hand performance controller.
pub mod gesture;
/// Verified SI physical parameters and passive calibration bounds.
pub mod params;
mod schur_ops;

pub use params::{ERHU_CALIB_DIM, ERHU_PARAM_BOUNDS, ErhuPhysicalSpec};

use crate::MacroParams;
use crate::instruments::chordophones::gpu_tables::ChordophoneGpuBodyTables;
use crate::instruments::{BodyGpuSpec, Instrument, PhysicalParamBound};
use crate::math::simd::dot_f64;
use crate::phs::{
    ElastoPlasticBowRibbon, EnergyLedger, HelmholtzCavityPort, LossyBore1D, ModalNonlinearity,
    PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank,
};
use bridge::ErhuBridgeSolver;
use fearless_simd::Level;
use std::f64::consts::FRAC_PI_4;
use geometry::{
    BuiltPythonSkin, BuiltString, build_cavity_tube, build_helmholtz_cavity, build_python_skin,
    build_room_fdn, build_string, update_string_bow_accesses_stopped,
};
use gesture::ErhuGestureController;
use params::{A4_HZ, D4_HZ, ERHU_FDN_CHANNELS};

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
    simd_level: Level,
    sample_counter: u64,
    applied_pitch_ratios: [f64; 2],
    output_gain: f64,
    bore_couple_kappa: f64,
    last_dissipated_j: f64,
    last_external_work_j: f64,
    rad_mon_alpha: f64,
    rad_dip_alpha: f64,
    rad_mon_lp: f64,
    rad_dip_lp: f64,
    prev_active_str: usize,
    rosin_rng: u64,
    rosin_lp: f64,
    rest_damped: bool,
}

impl Erhu {
    /// Constructs a concert Erhu with verified default SI physical parameters at `sample_rate_hz`.
    pub fn new(sample_rate_hz: f64) -> Result<Self, &'static str> {
        Self::from_spec(ErhuPhysicalSpec::default(), sample_rate_hz)
    }

    /// Constructs a concert Erhu from a custom passive [`ErhuPhysicalSpec`].
    pub fn from_spec(spec: ErhuPhysicalSpec, sample_rate_hz: f64) -> Result<Self, &'static str> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err("erhu sample rate must be finite and positive");
        }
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

        let mut erhu = Self {
            sample_rate_hz,
            dt: 1.0 / sample_rate_hz,
            spec,
            strings: [str_d4, str_a4],
            bow,
            skin,
            bridge,
            cavity,
            cavity_tube,
            room_fdn,
            gesture,
            macros: MacroParams::default(),
            lossless_audit: false,
            simd_level: Level::new(),
            sample_counter: 0,
            applied_pitch_ratios: [1.0, 1.0],
            output_gain: 11.5,
            bore_couple_kappa: 0.12,
            last_dissipated_j: 0.0,
            last_external_work_j: 0.0,
            rad_mon_alpha: 1.0 - (-std::f64::consts::TAU * 1_180.0 / sample_rate_hz).exp(),
            rad_dip_alpha: 1.0 - (-std::f64::consts::TAU * 1_380.0 / sample_rate_hz).exp(),
            rad_mon_lp: 0.0,
            rad_dip_lp: 0.0,
            prev_active_str: 0,
            rosin_rng: 0x517C_C1B7_2722_0A95,
            rosin_lp: 0.0,
            rest_damped: false,
        };
        erhu.refresh_all_caches();
        Ok(erhu)
    }

    fn refresh_all_caches(&mut self) {
        let dt_sub = 0.5 * self.dt;
        self.bridge.refresh_skin_cache(&self.skin);
        for s in 0..2 {
            let bs = self.applied_pitch_ratios[s].sqrt();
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
            let v = self.skin.rad_monopole[k] + self.spec.rad_dipole_weight * self.skin.rad_dipole[k];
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
        self.strings[0] =
            build_string(D4_HZ, self.spec.tension_d4_n, self.spec.inharm_b_d4, &self.spec, core_sr)?;
        self.strings[1] =
            build_string(A4_HZ, self.spec.tension_a4_n, self.spec.inharm_b_a4, &self.spec, core_sr)?;
        self.skin = build_python_skin(&self.spec, core_sr)?;
        self.bridge = ErhuBridgeSolver::from_spec(&self.spec, self.skin.bank.padded_len);
        self.cavity = build_helmholtz_cavity(&self.spec);
        self.cavity_tube = build_cavity_tube(&self.spec, core_sr)?;
        self.room_fdn = build_room_fdn(&self.spec, sr)?;
        self.apply_room_fdn_angles();
        self.bow = build_bow(&self.spec);
        self.applied_pitch_ratios = [1.0, 1.0];
        self.rest_damped = false;
        self.set_lossless_audit(lossless);
        self.refresh_all_caches();
        Ok(())
    }

    /// Advances one sample across all coupled multiphysics subsystems and returns stereo `(L, R)`.
    fn step_sample(&mut self) -> (f64, f64) {
        let dt = self.dt;
        let lossless = self.lossless_audit;
        let friction_macro = 0.65 + 0.70 * self.macros.exciter_friction;
        let g = self.gesture.step(
            &self.spec,
            [self.strings[0].char_impedance, self.strings[1].char_impedance],
            friction_macro,
            lossless,
        );

        let dt_sub = 0.5 * dt;
        // Update continuous fretless pitch ratios & stopped-string bow accesses every 8 samples
        // (100% zero-alloc & block-size invariant!).
        if self.sample_counter % 8 == 0 {
            let pos_beta = (self.spec.bow_beta + (self.macros.exciter_position - 0.5) * 0.05)
                .clamp(0.050, 0.14);
            for s in 0..2 {
                if (g.pitch_ratios[s] - self.applied_pitch_ratios[s]).abs() > 1e-6 {
                    self.strings[s].bank.set_pitch_ratio(g.pitch_ratios[s]);
                    update_string_bow_accesses_stopped(
                        &mut self.strings[s].bow_accesses,
                        &self.strings[s].bank,
                        pos_beta,
                        g.pitch_ratios[s],
                    );
                    self.applied_pitch_ratios[s] = g.pitch_ratios[s];
                    self.bridge.refresh_string_cache(
                        s,
                        &self.strings[s],
                        g.pitch_ratios[s].sqrt(),
                        dt_sub,
                    );
                }
            }
        }
        self.sample_counter += 1;

        let mut step_diss = 0.0_f64;
        if g.active_string != self.prev_active_str {
            if !lossless {
                step_diss += self.bow.hamiltonian_energy_j();
                self.bow.reset();
            }
            self.prev_active_str = g.active_string;
        }
        // Adaptive Gaussian Stribeck thermal softening + subtle horsehair cuticle rosin breath
        // (strictly zero in lossless audit or when bow is lifted).
        let (tex_f, tex_v) = if !lossless && g.bow_force_n > 1e-5 {
            self.rosin_rng = self
                .rosin_rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let white = ((self.rosin_rng >> 33) as f64) * (2.0 / 2_147_483_648.0) - 1.0;
            self.rosin_lp += (1.0 - (-std::f64::consts::TAU * 2_800.0 * dt).exp()) * (white - self.rosin_lp);
            let hp = (white - self.rosin_lp) * 0.5;
            (1.0 + 0.028 * self.rosin_lp, 1.0 + 0.022 * hp)
        } else {
            (1.0, 1.0)
        };
        let v_abs = g.bow_vel_m_s.abs();
        self.bow.v_stribeck = (self.spec.bow_v_stribeck
            * (0.68 + 0.92 * (v_abs / self.spec.bow_vel_scale.max(0.1))))
        .clamp(0.14, 0.72);
        self.bow.bow_vel_m_s = g.bow_vel_m_s * tex_v;
        self.bow.bow_force_n = (g.bow_force_n * tex_f).max(0.0);
        let beta_scales = [
            self.applied_pitch_ratios[0].sqrt(),
            self.applied_pitch_ratios[1].sqrt(),
        ];

        // 1 & 2. Two exact dt/2 monolithic 13-port Schur + conservative 132 mm bore sub-steps
        // (96 kHz internal at 48 kHz SR) for razor-sharp Helmholtz corners and <1e-12 power balance.
        let tel_a = self.bridge.step(
            &mut self.strings, beta_scales, g.active_string, &mut self.bow,
            &mut self.skin, &mut self.cavity, dt_sub, lossless,
        );
        let (_, bore_diss_a) = self.step_cavity_bore_coupled(dt_sub);
        let tel_b = self.bridge.step(
            &mut self.strings, beta_scales, g.active_string, &mut self.bow,
            &mut self.skin, &mut self.cavity, dt_sub, lossless,
        );
        let (p_window, bore_diss_b) = self.step_cavity_bore_coupled(dt_sub);
        step_diss += tel_a.dissipated_j + tel_b.dissipated_j + bore_diss_a + bore_diss_b;
        let step_work = tel_a.external_work_j + tel_b.external_work_j;

        // 3. Conservative 2-way Givens wave-port exchange: Python Skin <-> 16-ch Fwht16 FDN.
        // O(16) exact energy delta (only the 16 active delay taps & 16 coupled skin velocities change).
        let (fdn_l, fdn_r, fdn_diss) = self.step_skin_fdn_coupled(lossless);
        step_diss += fdn_diss;

        self.last_dissipated_j += step_diss;
        self.last_external_work_j += step_work;

        // 4. Physical multipole acoustic radiation (zero post-EQ, zero biquads!).
        self.radiate_stereo(p_window, fdn_l, fdn_r)
    }

    /// Exact O(16) conservative 2-way Givens exchange between `python_skin` and `room_fdn`.
    fn step_skin_fdn_coupled(&mut self, lossless: bool) -> (f64, f64, f64) {
        if self.macros.room_mix <= 1e-6 {
            return (0.0, 0.0, 0.0);
        }
        let mut idx_old = [0_usize; ERHU_FDN_CHANNELS];
        let mut e_before = 0.0_f64;
        if !lossless {
            for ch in 0..ERHU_FDN_CHANNELS {
                let idx = self.room_fdn.offsets[ch] + self.room_fdn.ptrs[ch];
                idx_old[ch] = idx;
                let s = self.room_fdn.buf[idx];
                let p = self.skin.bank.p[self.skin.fdn_coupled_modes[ch]];
                e_before += 0.5 * (s * s + p * p);
            }
        }
        let (fdn_l, fdn_r) = self
            .room_fdn
            .step_coupled_modal(&mut self.skin.bank.p, &self.skin.fdn_coupled_modes);
        let diss = if lossless {
            0.0
        } else {
            let mut e_after = 0.0_f64;
            for ch in 0..ERHU_FDN_CHANNELS {
                let s = self.room_fdn.buf[idx_old[ch]];
                let p = self.skin.bank.p[self.skin.fdn_coupled_modes[ch]];
                e_after += 0.5 * (s * s + p * p);
            }
            (e_before - e_after).max(0.0)
        };
        (fdn_l, fdn_r, diss)
    }

    /// Exact conservative 2-way pressure-flow exchange between `HelmholtzCavityPort` and `LossyBore1D`.
    fn step_cavity_bore_coupled(&mut self, dt: f64) -> (f64, f64) {
        let e_before = self.cavity.kinetic_energy_j() + self.cavity_tube.hamiltonian_energy_j();
        let (a0, p0_free) = self.cavity_tube.entrance_implicit_params(0.0, dt);
        let p0_mid_free = 0.5 * (self.cavity_tube.p[0] + p0_free);
        let k = self.bore_couple_kappa;
        let u_old = self.cavity.p_h / self.cavity.mass_h;
        let denom = 1.0 + (dt * k * k) / (4.0 * self.cavity.mass_h * a0);
        let u_mid = (u_old - (0.5 * dt / self.cavity.mass_h) * k * p0_mid_free) / denom;

        self.cavity.p_h = 2.0 * self.cavity.mass_h * u_mid - self.cavity.p_h;
        let (_, p_rad) = self.cavity_tube.step_port(k * u_mid, dt);
        let e_after = self.cavity.kinetic_energy_j() + self.cavity_tube.hamiltonian_energy_j();
        let diss = if self.lossless_audit {
            0.0
        } else {
            (e_before - e_after).max(0.0)
        };
        (p_rad, diss)
    }

    /// Combines physical Rayleigh baffled monopole/dipole python-skin radiation,
    /// rear carved sound-window (`LevineSchwingerPort`), and `Fwht16` concert-room diffusion.
    ///
    /// Explicit classical analytical radiation law (Board #46 Rule #3): far-field pressure from a
    /// baffled aperture of radius `a = 50.5 mm` obeys Rayleigh / Levine-Schwinger radiation
    /// `Z_mon(s) ~ s / (s + w_mon)` (`w_mon ~ 2*pi*1150 Hz`) and `Z_dip(s) ~ s / (s + w_dip)`
    /// (`w_dip ~ 2*pi*1550 Hz`) projecting monopole volume velocity and dipole moment velocity.
    fn radiate_stereo(&mut self, p_window: f64, fdn_l: f64, fdn_r: f64) -> (f64, f64) {
        let n = self.skin.bank.padded_len;
        let p = &self.skin.bank.p[..n];
        let u_mon = dot_f64(self.simd_level, &self.skin.rad_monopole[..n], p);
        let u_dip = dot_f64(self.simd_level, &self.skin.rad_dipole[..n], p);
        self.rad_mon_lp += self.rad_mon_alpha * (u_mon - self.rad_mon_lp);
        let p_mon = u_mon - self.rad_mon_lp;
        self.rad_dip_lp += self.rad_dip_alpha * (u_dip - self.rad_dip_lp);
        let p_dip = u_dip - self.rad_dip_lp;

        let dry = p_mon
            + self.spec.rad_dipole_weight * p_dip
            + self.spec.rad_window_weight * (0.040 * p_window);
        let wet = if self.macros.room_mix <= 1e-6 {
            0.0
        } else {
            self.spec.room_fdn_mix * (2.0 * self.macros.room_mix)
        };
        let left = self.output_gain * (dry + wet * 4.5 * fdn_l);
        let right = self.output_gain * (dry + wet * 4.5 * fdn_r);
        (left, right)
    }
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
        self.rad_mon_alpha = 1.0 - (-std::f64::consts::TAU * 1_180.0 * self.dt).exp();
        self.rad_dip_alpha = 1.0 - (-std::f64::consts::TAU * 1_380.0 * self.dt).exp();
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
        self.strings[0].bank.reset();
        self.strings[1].bank.reset();
        self.strings[0].bank.set_pitch_ratio(1.0);
        self.strings[1].bank.set_pitch_ratio(1.0);
        self.applied_pitch_ratios = [1.0, 1.0];
        self.refresh_all_caches();
        self.bow.reset();
        self.skin.bank.reset();
        self.bridge.reset();
        self.cavity.reset();
        self.cavity_tube.reset();
        self.room_fdn.reset();
        self.gesture.reset();
        self.sample_counter = 0;
        self.last_dissipated_j = 0.0;
        self.last_external_work_j = 0.0;
        self.rad_mon_lp = 0.0;
        self.rad_dip_lp = 0.0;
        self.prev_active_str = 0;
        self.rosin_rng = 0x517C_C1B7_2722_0A95;
        self.rosin_lp = 0.0;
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
        }
        self.apply_room_fdn_angles();
        // Modulate felt-pad damping & Berger alpha strictly inside passive bounds (identity at 0.5).
        let bright_scale = 2.0_f64.powf((0.5 - params.resonator_brightness) * 1.6);
        self.bridge.pad_damp_perp = (self.spec.felt_pad_damp_ns_m * bright_scale).max(0.2);
        self.bridge.pad_damp_rock = 0.80 * self.bridge.pad_damp_perp;
        if let Some(ModalNonlinearity::QuarticStretching { alpha, .. }) =
            &mut self.skin.bank.nonlinear
        {
            *alpha = (self.spec.skin_berger_alpha * (2.0 * params.body_nonlinearity)).max(0.0);
        }
        let pos_beta = (self.spec.bow_beta + (params.exciter_position - 0.5) * 0.05).clamp(0.050, 0.14);
        update_string_bow_accesses_stopped(
            &mut self.strings[0].bow_accesses,
            &self.strings[0].bank,
            pos_beta,
            self.applied_pitch_ratios[0],
        );
        update_string_bow_accesses_stopped(
            &mut self.strings[1].bow_accesses,
            &self.strings[1].bank,
            pos_beta,
            self.applied_pitch_ratios[1],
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
        let v_skin = self.skin.bank.current_port_displacement(&self.skin.area_access);
        let cavity_j =
            self.cavity.kinetic_energy_j() + self.cavity.coupled_potential_energy_j(v_skin);
        let linear_j = self.strings[0].bank.hamiltonian_energy_j()
            + self.strings[1].bank.hamiltonian_energy_j()
            + skin_linear
            + self.bridge.hamiltonian_energy_j()
            + cavity_j;
        let nonlinear_j = skin_sav + self.bow.hamiltonian_energy_j();
        let wave_j =
            self.cavity_tube.hamiltonian_energy_j() + self.room_fdn.hamiltonian_energy_j();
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
