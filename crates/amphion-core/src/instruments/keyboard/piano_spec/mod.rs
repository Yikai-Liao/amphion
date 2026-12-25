//! Continuous SI physical specifications and calibrated vibroacoustic tables for [`super::ConcertPiano`].

mod calib;
mod defaults;
mod tables;

use serde::{Deserialize, Serialize};
pub use tables::{
    ACTION_SAMPLES, BPTT_UPPER_PROTOS, CALIB_DIM, CanonicalDiscreteSpec, DT_HOST, FDN_CHANNELS,
    FDN_DELAY_SAMPLES, GpuVibroTablesF32, HIGH_DIM, LONG_MODES, MAX_PARTIALS, NUISANCE_DIM,
    NUM_KEYS, RR_NX, RR_NY, SB_MODES, SR_HOST, STAGE1_DIM, SYMP_OSC, UPPER_GPU_MODES,
    VibroOperatorsF64, apply_stage1_to_spec, build_vibro_operators, calibration_param_bounds,
};

/// Orthotropic Sitka spruce soundboard panel geometry and Mindlin-Reissner material constants.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoundboardPanelSpec {
    /// Soundboard length along x (`m`).
    pub length_x_m: f64,
    /// Soundboard maximum width along y (`m`).
    pub width_y_m: f64,
    /// Normalized bight rim taper depth.
    pub bight_curve_depth: f64,
    /// Bight rim taper power exponent.
    pub bight_curve_exp: f64,
    /// Panel thickness at the rim edge (`m`).
    pub thickness_edge_m: f64,
    /// Additional panel thickness at the crown center (`m`).
    pub thickness_crown_add_m: f64,
    /// Crown thickness profile exponent.
    pub crown_shape_exp: f64,
    /// Longitudinal crown radius of curvature (`m`).
    pub crown_radius_l_m: f64,
    /// Radial crown radius of curvature (`m`).
    pub crown_radius_r_m: f64,
    /// Spruce grain angle relative to x-axis (`deg`).
    pub grain_angle_deg: f64,
    /// Sitka spruce density (`kg / m^3`).
    pub density_kg_m3: f64,
    /// Longitudinal Young's modulus `E_L` (`Pa`).
    pub young_l_pa: f64,
    /// Radial Young's modulus `E_R` (`Pa`).
    pub young_r_pa: f64,
    /// In-plane shear modulus `G_LR` (`Pa`).
    pub shear_lr_pa: f64,
    /// Longitudinal-thickness transverse shear modulus `G_LT` (`Pa`).
    pub shear_lt_pa: f64,
    /// Radial-thickness transverse shear modulus `G_RT` (`Pa`).
    pub shear_rt_pa: f64,
    /// Major Poisson ratio `nu_LR`.
    pub poisson_lr: f64,
    /// Longitudinal viscoelastic loss factor `eta_L`.
    pub loss_eta_l: f64,
    /// Radial viscoelastic loss factor `eta_R`.
    pub loss_eta_r: f64,
    /// In-plane shear loss factor `eta_LR`.
    pub loss_eta_lr: f64,
    /// Transverse RT shear loss factor `eta_RT`.
    pub loss_eta_rt_shear: f64,
    /// Mindlin subsonic radiation roll-off reference frequency (`Hz`).
    pub mindlin_ref_freq_hz: f64,
    /// Mindlin radiation roll-off slope exponent.
    pub mindlin_soft_exp: f64,
    /// Inner rim mortise rotational clamping stiffness (`N*m / (rad*m)`).
    pub rim_rot_stiffness_nm_rad_m: f64,
}

/// Scalloped spruce ribs and curved hard-maple bass/treble bridge parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RibAndBridgeSpec {
    /// Number of spruce ribs glued across the grain.
    pub rib_count: usize,
    /// Rib cross-section width (`m`).
    pub rib_width_m: f64,
    /// Rib peak height at center (`m`).
    pub rib_height_center_m: f64,
    /// Edge scalloping taper margin fraction.
    pub rib_scallop_margin: f64,
    /// Rib spruce Young's modulus (`Pa`).
    pub rib_young_pa: f64,
    /// Rib density (`kg / m^3`).
    pub rib_density_kg_m3: f64,
    /// Rib viscoelastic loss factor.
    pub rib_loss_eta: f64,
    /// Long treble bridge width (`m`).
    pub treble_bridge_width_m: f64,
    /// Long treble bridge base height (`m`).
    pub treble_bridge_height_m: f64,
    /// Treble bridge height taper fraction toward C8.
    pub treble_bridge_taper: f64,
    /// Bass apron bridge width (`m`).
    pub bass_bridge_width_m: f64,
    /// Bass apron bridge height (`m`).
    pub bass_bridge_height_m: f64,
    /// Hard-maple bridge Young's modulus (`Pa`).
    pub bridge_young_pa: f64,
    /// Hard-maple bridge density (`kg / m^3`).
    pub bridge_density_kg_m3: f64,
    /// Bridge viscoelastic loss factor.
    pub bridge_loss_eta: f64,
    /// Bass bridge transfer roll-off frequency (`Hz`).
    pub bridge_cutoff_bass_hz: f64,
    /// Treble bridge transfer roll-off frequency (`Hz`).
    pub bridge_cutoff_treble_hz: f64,
    /// Horizontal bridge-pin rocking admittance ratio.
    pub bridge_horiz_admittance_ratio: f64,
}

/// 88-key string speaking length, Railsback stretch, inharmonicity, loss, and coupling laws.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StringScaleSpec {
    /// Bass Railsback flat stretch depth (`cents`).
    pub railsback_low_cents: f64,
    /// Bass Railsback stretch exponent.
    pub railsback_low_exp: f64,
    /// Treble Railsback sharp stretch height (`cents`).
    pub railsback_high_cents: f64,
    /// Treble Railsback stretch exponent.
    pub railsback_high_exp: f64,
    /// Low-register log-inharmonicity slope vs MIDI note.
    pub inharm_low_slope: f64,
    /// Low-register log-inharmonicity intercept.
    pub inharm_low_intercept: f64,
    /// High-register log-inharmonicity slope vs MIDI note.
    pub inharm_high_slope: f64,
    /// High-register log-inharmonicity intercept.
    pub inharm_high_intercept: f64,
    /// Overstrung bass-to-plain-steel break MIDI note.
    pub bass_break_midi: f64,
    /// Maximum bass string speaking length at A0 (`m`).
    pub bass_max_length_m: f64,
    /// Speaking length at the bass break (`m`).
    pub bass_break_length_m: f64,
    /// Plain-steel base transverse wave speed (`m / s`).
    pub plain_wave_speed_base_m_s: f64,
    /// Plain-steel treble wave speed increase (`m / s`).
    pub plain_wave_speed_span_m_s: f64,
    /// Single-wound bass string tension (`N`).
    pub tension_single_bass_n: f64,
    /// Bichord bass string tension (`N`).
    pub tension_bichord_bass_n: f64,
    /// Base trichord string tension (`N`).
    pub tension_trichord_base_n: f64,
    /// Trichord tension slope across keys (`N / key`).
    pub tension_trichord_slope_n: f64,
    /// Music-wire steel Young's modulus (`Pa`).
    pub steel_young_pa: f64,
    /// Music-wire steel density (`kg / m^3`).
    pub steel_density_kg_m3: f64,
    /// Viscous air damping log-slope vs MIDI note.
    pub air_loss_slope: f64,
    /// Viscous air damping log-intercept.
    pub air_loss_intercept: f64,
    /// Steel thermoelastic internal friction loss factor.
    pub thermoelastic_eta: f64,
    /// Fourth-order bending viscoelastic relaxation time (`s`).
    pub bending_visco_tau_s: f64,
    /// Bridge-pin shear loss rate at 1 kHz (`s^-1`).
    pub bridge_pin_shear_1khz_s: f64,
    /// Copper overwinding hysteresis loss rate (`s^-1`).
    pub copper_wrap_loss_s: f64,
    /// Unison detuning in the bass (`cents`).
    pub unison_detune_bass_cents: f64,
    /// Unison detuning in the mid register (`cents`).
    pub unison_detune_mid_cents: f64,
    /// Additional unison detuning span toward C8 (`cents`).
    pub unison_detune_treble_span_cents: f64,
    /// Effective bridge termination footprint fraction in the bass.
    pub bridge_term_frac_bass: f64,
    /// Effective bridge termination footprint fraction in the treble.
    pub bridge_term_frac_treble: f64,
    /// Bridge wave-port admittance scaling ratio.
    pub bridge_port_damping_ratio: f64,
    /// Highest 0-based key index with active longitudinal precursors.
    pub long_precursor_top_key: usize,
    /// Longitudinal-to-bridge coupling gain.
    pub long_coupling_gain: f64,
    /// Longitudinal mode quality factor `Q`.
    pub long_modal_q: f64,
    /// Bridge-pin microslip bristle coupling strength.
    pub pin_microslip_coupling: f64,
    /// Bridge-pin microslip relaxation rate (`s^-1`).
    pub pin_microslip_dissipation_s: f64,
}

/// 2-DOF hammer-shank, C2 curved wool-crown felt, velocity map, and keybed action parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HammerAndActionSpec {
    /// Strike point ratio `x_h / L` at A0.
    pub strike_ratio_bass: f64,
    /// Strike point ratio decrease from A0 to C8.
    pub strike_ratio_treble_drop: f64,
    /// Hammer crown contact arc width at A0 (`m`).
    pub contact_arc_bass_m: f64,
    /// Minimum hammer crown contact arc width in high treble (`m`).
    pub contact_arc_min_m: f64,
    /// Contact arc width taper exponent across keyboard.
    pub contact_arc_exp: f64,
    /// Treble hammer total mass (`kg`).
    pub mass_treble_kg: f64,
    /// Additional hammer mass at A0 (`kg`).
    pub mass_bass_add_kg: f64,
    /// Hammer mass taper exponent across keyboard.
    pub mass_curve_exp: f64,
    /// Fraction of hammer mass concentrated in the head vs shank.
    pub head_mass_fraction: f64,
    /// Shank bending frequency at A0 (`Hz`).
    pub shank_freq_bass_hz: f64,
    /// Shank bending frequency increase from A0 to C8 (`Hz`).
    pub shank_freq_span_hz: f64,
    /// Shank viscous damping ratio `zeta`.
    pub shank_damping_zeta: f64,
    /// Wool-felt power-law exponent `p` at A0.
    pub felt_exponent_bass: f64,
    /// Linear felt exponent increment across keyboard.
    pub felt_exponent_linear_add: f64,
    /// Cubic felt exponent increment in high treble.
    pub felt_exponent_cubic_add: f64,
    /// Reference felt compression depth `u_ref` (`m`).
    pub felt_ref_disp_m: f64,
    /// Felt force at `u_ref` in the bass (`N`).
    pub felt_stiff_bass_n: f64,
    /// Mid-register felt stiffness addition (`N`).
    pub felt_stiff_mid_n: f64,
    /// High-treble felt stiffness addition (`N`).
    pub felt_stiff_treble_n: f64,
    /// Fast viscoelastic felt hysteresis time constant (`s`).
    pub felt_tau_fast_s: f64,
    /// Slow viscoelastic felt hysteresis time constant (`s`).
    pub felt_tau_slow_s: f64,
    /// Fast felt hysteresis weight.
    pub felt_hyst_fast: f64,
    /// Slow felt hysteresis weight.
    pub felt_hyst_slow: f64,
    /// Minimum hammer strike velocity at softest MIDI velocity (`m / s`).
    pub vel_min_m_s: f64,
    /// Hammer velocity span from pp to ff (`m / s`).
    pub vel_span_m_s: f64,
    /// MIDI velocity curve exponent.
    pub vel_curve_exp: f64,
    /// Keybed wood knock pulse duration (`s`).
    pub keybed_pulse_dur_s: f64,
    /// Keybed knock time constant at A0 (`s`).
    pub keybed_tau_bass_s: f64,
    /// Keybed knock time constant drop toward C8 (`s`).
    pub keybed_tau_treble_drop_s: f64,
    /// Keybed knock force amplitude at A0 (`N`).
    pub keybed_force_bass_n: f64,
    /// Keybed knock force amplitude at C8 (`N`).
    pub keybed_force_treble_n: f64,
    /// Parabolic crown curvature depth ratio relative to `felt_ref_disp_m`.
    pub crown_curvature_ratio: f64,
    /// Quintic C2 outer wool-fiber transition depth at A0 (`m`).
    pub felt_c2_transition_bass_m: f64,
    /// Quintic C2 outer wool-fiber transition depth at C8 (`m`).
    pub felt_c2_transition_treble_m: f64,
}

/// Damper felt contact, half-pedaling gap kinematics, and sympathetic harp coupling parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DamperAndPedalSpec {
    /// Highest 0-based key index fitted with a damper (keys above ring freely).
    pub last_damped_key: usize,
    /// Damper contact position ratio along string.
    pub damper_pos_ratio: f64,
    /// Damper felt pad width (`m`).
    pub damper_pad_width_m: f64,
    /// Wedge damper compression power exponent (bass).
    pub damper_alpha_wedge: f64,
    /// Flat damper compression power exponent (mid/treble).
    pub damper_alpha_flat: f64,
    /// Static damper preload compression at A0 (`m`).
    pub damper_preload_bass_m: f64,
    /// Static damper preload compression at last damped key (`m`).
    pub damper_preload_treble_m: f64,
    /// Static damper preload resting force (`N`).
    pub damper_preload_force_n: f64,
    /// Damper felt viscous dissipation rate scale.
    pub damper_dissipation_rate: f64,
    /// Damper lift/drop mechanical slew time constant (`s`).
    pub damper_slew_tau_s: f64,
    /// Fully lifted damper clearance gap (`m`).
    pub open_gap_m: f64,
    /// Open duplex aliquot sympathetic coupling gain.
    pub symp_duplex_open_gain: f64,
    /// Residual damped sympathetic coupling gain.
    pub symp_damped_residual_gain: f64,
    /// Full sustain-pedal sympathetic coupling gain.
    pub symp_pedal_full_gain: f64,
}

/// Air cavity, Patch-Sinc Rayleigh diffraction, stereo microphone geometry, and room FDN parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RadiationAndCavitySpec {
    /// Speed of sound in air (`m / s`).
    pub air_sound_speed_m_s: f64,
    /// Air mass density (`kg / m^3`).
    pub air_density_kg_m3: f64,
    /// Enclosed rim-cavity bulk stiffness (`N / m^5`).
    pub cavity_stiffness_n_m5: f64,
    /// Enclosed cavity acoustic loss factor.
    pub cavity_loss_eta: f64,
    /// Rim skirt acoustic diffraction depth (`m`).
    pub rim_skirt_depth_m: f64,
    /// Back-side dipole diffraction low-pass cutoff (`Hz`).
    pub dipole_lowpass_hz: f64,
    /// Back-side dipole cancellation strength.
    pub dipole_gain: f64,
    /// Open grand lid angle (`deg`).
    pub lid_angle_deg: f64,
    /// Specular lid reflection gain.
    pub lid_reflect_gain: f64,
    /// Left microphone position `[x, y, z]` (`m`).
    pub mic_l_xyz_m: [f64; 3],
    /// Right microphone position `[x, y, z]` (`m`).
    pub mic_r_xyz_m: [f64; 3],
    /// Acoustic pressure (`Pa`) to normalized full-scale output gain.
    pub pa_to_fullscale: f64,
    /// First-order DC-blocking high-pass corner (`Hz`).
    pub dc_blocker_hz: f64,
    /// Core 64-channel FWHT wave-port Givens coupling angle (`rad`).
    pub room_fdn_coupling: f64,
    /// Core 64-channel FWHT low-frequency reverberation time (`s`).
    pub room_fdn_t60_s: f64,
    /// Core FDN high-frequency damping corner (`Hz`).
    pub room_fdn_hf_damping_hz: f64,
    /// Core FDN stereo wet radiation scale.
    pub room_fdn_wet_mix: f64,
}

/// Numerical quadrature, radiation grid, and hammer substepping configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolverConfigSpec {
    /// Soundboard FEM quadrature points along x.
    pub quad_nx: usize,
    /// Soundboard FEM quadrature points along y.
    pub quad_ny: usize,
    /// Rayleigh radiation grid points along x.
    pub rad_grid_nx: usize,
    /// Rayleigh radiation grid points along y.
    pub rad_grid_ny: usize,
    /// Hammer contact substeps per audio frame.
    pub hammer_substeps: usize,
    /// Maximum string partial frequency (`Hz`).
    pub max_part_freq_hz: f64,
    /// Startup FEM assembly worker thread count.
    pub worker_threads: usize,
    /// Default processing block length in frames.
    pub block_frames: usize,
}

/// Complete SI physical specification for an 88-key concert grand piano.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PianoPhysicalSpec {
    /// Human-readable preset identifier.
    pub preset_name: String,
    /// Soundboard panel geometry and Mindlin-Reissner material constants.
    pub panel: SoundboardPanelSpec,
    /// Ribs and bass/treble maple bridges.
    pub ribs_bridge: RibAndBridgeSpec,
    /// 88-key string scale, tuning, and loss parameters.
    pub strings: StringScaleSpec,
    /// 2-DOF hammer-shank and wool-crown felt parameters.
    pub hammer: HammerAndActionSpec,
    /// Damper felt, pedal kinematics, and sympathetic harp coupling.
    pub dampers: DamperAndPedalSpec,
    /// Acoustic radiation, cavity, microphone, and FDN parameters.
    pub radiation: RadiationAndCavitySpec,
    /// Quadrature and substepping settings.
    pub solver: SolverConfigSpec,
}
