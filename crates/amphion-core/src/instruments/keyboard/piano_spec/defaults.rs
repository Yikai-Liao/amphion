//! Yamaha C5 baseline SI defaults and `serde_json` flat/nested spec decoding.

use super::{
    DamperAndPedalSpec, HammerAndActionSpec, NUM_KEYS, PianoPhysicalSpec, RadiationAndCavitySpec,
    RibAndBridgeSpec, SolverConfigSpec, SoundboardPanelSpec, StringScaleSpec,
};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct FlatValueEntry {
    value: f64,
}

#[derive(Deserialize)]
struct FlatSpecFile {
    preset_name: Option<String>,
    solver: Option<BTreeMap<String, FlatValueEntry>>,
    parameters: Option<BTreeMap<String, FlatValueEntry>>,
}

impl PianoPhysicalSpec {
    /// Returns the baseline Yamaha C5 concert grand SI specification.
    pub fn yamaha_c5_concert_grand() -> Self {
        Self {
            preset_name: "yamaha_c5_concert_grand".to_string(),
            panel: default_panel_spec(),
            ribs_bridge: default_rib_bridge_spec(),
            strings: default_string_scale_spec(),
            hammer: default_hammer_spec(),
            dampers: default_damper_spec(),
            radiation: default_radiation_spec(),
            solver: default_solver_spec(),
        }
    }

    /// Parses either nested serde JSON or the flat `{solver, parameters}` SI JSON format.
    pub fn from_json_str(txt: &str, override_threads: Option<usize>) -> Result<Self, &'static str> {
        let mut spec = if let Ok(direct) = serde_json::from_str::<Self>(txt) {
            direct
        } else {
            let flat: FlatSpecFile =
                serde_json::from_str(txt).map_err(|_| "invalid piano physical spec JSON")?;
            let mut val = serde_json::to_value(Self::yamaha_c5_concert_grand())
                .map_err(|_| "failed to initialize default piano spec value")?;
            if let Some(name) = flat.preset_name {
                val["preset_name"] = serde_json::Value::String(name);
            }
            for map in [flat.solver, flat.parameters].into_iter().flatten() {
                for (k, entry) in map {
                    overlay_flat_param(&mut val, &k, entry.value);
                }
            }
            serde_json::from_value(val).map_err(|_| "failed to decode overlaid piano spec")?
        };
        if let Some(th) = override_threads {
            spec.solver.worker_threads = th.clamp(1, 64);
        }
        Ok(spec)
    }

    /// Serializes this physical specification as formatted JSON.
    pub fn to_json_pretty(&self) -> Result<String, &'static str> {
        serde_json::to_string_pretty(self).map_err(|_| "failed to serialize piano physical spec")
    }
}

fn overlay_flat_param(root: &mut serde_json::Value, key: &str, value: f64) {
    let Some((sec, field)) = key.split_once('.') else {
        return;
    };
    if sec == "radiation" {
        let mic_slot = match field {
            "mic_l_x_m" => Some(("mic_l_xyz_m", 0)),
            "mic_l_y_m" => Some(("mic_l_xyz_m", 1)),
            "mic_l_z_m" => Some(("mic_l_xyz_m", 2)),
            "mic_r_x_m" => Some(("mic_r_xyz_m", 0)),
            "mic_r_y_m" => Some(("mic_r_xyz_m", 1)),
            "mic_r_z_m" => Some(("mic_r_xyz_m", 2)),
            _ => None,
        };
        if let Some((arr_key, idx)) = mic_slot {
            if let Some(arr) = root[sec][arr_key].as_array_mut() {
                arr[idx] = serde_json::json!(value);
            }
            return;
        }
    }
    let int_bounds: Option<(usize, usize)> = match key {
        "ribs_bridge.rib_count" => Some((4, 24)),
        "strings.long_precursor_top_key" => Some((0, NUM_KEYS - 1)),
        "dampers.last_damped_key" => Some((40, NUM_KEYS - 1)),
        "solver.quad_nx" => Some((24, 96)),
        "solver.quad_ny" => Some((18, 72)),
        "solver.rad_grid_nx" => Some((32, 160)),
        "solver.rad_grid_ny" => Some((24, 120)),
        "solver.hammer_substeps" => Some((2, 16)),
        "solver.worker_threads" => Some((1, 64)),
        "solver.block_frames" => Some((32, 4096)),
        _ => None,
    };
    if let Some((lo, hi)) = int_bounds {
        let v = (value.round() as usize).clamp(lo, hi);
        root[sec][field] = serde_json::json!(v);
    } else if root.get(sec).and_then(|s| s.get(field)).is_some() {
        root[sec][field] = serde_json::json!(value);
    }
}

fn default_panel_spec() -> SoundboardPanelSpec {
    SoundboardPanelSpec {
        length_x_m: 1.78,
        width_y_m: 1.34,
        bight_curve_depth: 0.42,
        bight_curve_exp: 1.75,
        thickness_edge_m: 0.0071,
        thickness_crown_add_m: 0.0022,
        crown_shape_exp: 0.72,
        crown_radius_l_m: 21.0,
        crown_radius_r_m: 15.5,
        grain_angle_deg: -40.0,
        density_kg_m3: 415.0,
        young_l_pa: 11.8e9,
        young_r_pa: 0.68e9,
        shear_lr_pa: 0.78e9,
        shear_lt_pa: 0.72e9,
        shear_rt_pa: 0.038e9,
        poisson_lr: 0.37,
        loss_eta_l: 0.0115,
        loss_eta_r: 0.0360,
        loss_eta_lr: 0.0420,
        loss_eta_rt_shear: 0.0960,
        mindlin_ref_freq_hz: 3150.0,
        mindlin_soft_exp: 1.62,
        rim_rot_stiffness_nm_rad_m: 1450.0,
    }
}

fn default_rib_bridge_spec() -> RibAndBridgeSpec {
    RibAndBridgeSpec {
        rib_count: 13,
        rib_width_m: 0.022,
        rib_height_center_m: 0.024,
        rib_scallop_margin: 0.16,
        rib_young_pa: 12.4e9,
        rib_density_kg_m3: 410.0,
        rib_loss_eta: 0.0110,
        treble_bridge_width_m: 0.034,
        treble_bridge_height_m: 0.033,
        treble_bridge_taper: 0.22,
        bass_bridge_width_m: 0.036,
        bass_bridge_height_m: 0.040,
        bridge_young_pa: 12.8e9,
        bridge_density_kg_m3: 710.0,
        bridge_loss_eta: 0.0185,
        bridge_cutoff_bass_hz: 2450.0,
        bridge_cutoff_treble_hz: 6800.0,
        bridge_horiz_admittance_ratio: 0.24,
    }
}

fn default_string_scale_spec() -> StringScaleSpec {
    StringScaleSpec {
        railsback_low_cents: 11.0,
        railsback_low_exp: 1.85,
        railsback_high_cents: 15.5,
        railsback_high_exp: 2.10,
        inharm_low_slope: -0.1117,
        inharm_low_intercept: -6.107,
        inharm_high_slope: 0.0886,
        inharm_high_intercept: -13.495,
        bass_break_midi: 48.0,
        bass_max_length_m: 2.02,
        bass_break_length_m: 1.24,
        plain_wave_speed_base_m_s: 338.0,
        plain_wave_speed_span_m_s: 52.0,
        tension_single_bass_n: 1020.0,
        tension_bichord_bass_n: 815.0,
        tension_trichord_base_n: 665.0,
        tension_trichord_slope_n: 1.32,
        steel_young_pa: 2.02e11,
        steel_density_kg_m3: 7850.0,
        air_loss_slope: 0.033,
        air_loss_intercept: -3.65,
        thermoelastic_eta: 1.15e-4,
        bending_visco_tau_s: 1.65e-8,
        bridge_pin_shear_1khz_s: 0.135,
        copper_wrap_loss_s: 1.45,
        unison_detune_bass_cents: 0.32,
        unison_detune_mid_cents: 0.46,
        unison_detune_treble_span_cents: 0.92,
        bridge_term_frac_bass: 0.0016,
        bridge_term_frac_treble: 0.0112,
        bridge_port_damping_ratio: 0.04,
        long_precursor_top_key: 38,
        long_coupling_gain: 0.026,
        long_modal_q: 38.0,
        pin_microslip_coupling: 0.085,
        pin_microslip_dissipation_s: 28.0,
    }
}

fn default_hammer_spec() -> HammerAndActionSpec {
    HammerAndActionSpec {
        strike_ratio_bass: 0.123,
        strike_ratio_treble_drop: 0.046,
        contact_arc_bass_m: 0.0096,
        contact_arc_min_m: 0.00138,
        contact_arc_exp: 1.55,
        mass_treble_kg: 0.00155,
        mass_bass_add_kg: 0.00950,
        mass_curve_exp: 1.58,
        head_mass_fraction: 0.85,
        shank_freq_bass_hz: 1220.0,
        shank_freq_span_hz: 1240.0,
        shank_damping_zeta: 0.24,
        felt_exponent_bass: 2.38,
        felt_exponent_linear_add: 0.54,
        felt_exponent_cubic_add: 0.62,
        felt_ref_disp_m: 5.0e-4,
        felt_stiff_bass_n: 9.2,
        felt_stiff_mid_n: 156.0,
        felt_stiff_treble_n: 1360.0,
        felt_tau_fast_s: 9.5e-5,
        felt_tau_slow_s: 7.8e-4,
        felt_hyst_fast: 0.28,
        felt_hyst_slow: 0.17,
        vel_min_m_s: 0.12,
        vel_span_m_s: 4.85,
        vel_curve_exp: 1.36,
        keybed_pulse_dur_s: 0.028,
        keybed_tau_bass_s: 0.0028,
        keybed_tau_treble_drop_s: 0.0011,
        keybed_force_bass_n: 2.3,
        keybed_force_treble_n: 8.8,
        crown_curvature_ratio: 0.26,
        felt_c2_transition_bass_m: 0.0,
        felt_c2_transition_treble_m: 0.0,
    }
}

fn default_damper_spec() -> DamperAndPedalSpec {
    DamperAndPedalSpec {
        last_damped_key: 68,
        damper_pos_ratio: 0.14,
        damper_pad_width_m: 0.024,
        damper_alpha_wedge: 1.48,
        damper_alpha_flat: 1.72,
        damper_preload_bass_m: 0.00046,
        damper_preload_treble_m: 0.00024,
        damper_preload_force_n: 0.34,
        damper_dissipation_rate: 640.0,
        damper_slew_tau_s: 0.0072,
        open_gap_m: 0.0038,
        symp_duplex_open_gain: 0.064,
        symp_damped_residual_gain: 0.022,
        symp_pedal_full_gain: 0.118,
    }
}

fn default_radiation_spec() -> RadiationAndCavitySpec {
    RadiationAndCavitySpec {
        air_sound_speed_m_s: 343.0,
        air_density_kg_m3: 1.204,
        cavity_stiffness_n_m5: 1.12e5,
        cavity_loss_eta: 0.018,
        rim_skirt_depth_m: 0.26,
        dipole_lowpass_hz: 255.0,
        dipole_gain: 0.52,
        lid_angle_deg: 38.0,
        lid_reflect_gain: 0.24,
        mic_l_xyz_m: [0.86, 0.54, 0.78],
        mic_r_xyz_m: [1.08, 0.72, 0.78],
        pa_to_fullscale: 0.22,
        dc_blocker_hz: 20.0,
        room_fdn_coupling: 0.14,
        room_fdn_t60_s: 1.18,
        room_fdn_hf_damping_hz: 3400.0,
        room_fdn_wet_mix: 0.28,
    }
}

fn default_solver_spec() -> SolverConfigSpec {
    SolverConfigSpec {
        quad_nx: 44,
        quad_ny: 32,
        rad_grid_nx: 112,
        rad_grid_ny: 84,
        hammer_substeps: 4,
        max_part_freq_hz: 15800.0,
        worker_threads: 1,
        block_frames: 512,
    }
}
