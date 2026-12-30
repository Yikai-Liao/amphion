//! Shared 16-channel `Fwht16` concert hall FDN and cross-kettle sympathetic exchange.

use super::kettle::CopperKettle;
use super::spec::{NUM_KETTLES, TimpaniPhysicalParams};
use crate::phs::{FdnMixerKind, PassiveSubsystem, PrimitiveUsageCounters, UnitaryFdnBank};
use std::f64::consts::TAU;

/// Concert hall FDN channel count (`4` wave-port channels per copper kettle).
pub const TIMPANI_FDN_CHANNELS: usize = 16;
const MAX_SR_HZ: f64 = 96_000.0;
const IDENTITY_16: [usize; TIMPANI_FDN_CHANNELS] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Concert hall `UnitaryFdnBank` coupling all 4 kettles via exact orthogonal Givens wave ports.
#[derive(Clone, Debug)]
pub(crate) struct TimpaniHallFdn {
    pub fdn: UnitaryFdnBank,
}

impl TimpaniHallFdn {
    /// Builds the 16-channel `Fwht16` hall FDN pre-allocated for up to 96 kHz.
    pub fn new(params: &TimpaniPhysicalParams, sr: f64) -> Result<Self, &'static str> {
        const PRIMES_MS: [f64; TIMPANI_FDN_CHANNELS] = [
            11.3, 13.7, 16.3, 19.1, 22.3, 25.7, 29.3, 33.1, 37.3, 41.9, 46.7, 52.1, 57.7, 63.1,
            69.1, 75.7,
        ];
        let delays: Vec<f64> = PRIMES_MS.iter().map(|&ms| ms * 1.0e-3).collect();
        let rt60s = vec![params.hall_fdn_rt60_s; TIMPANI_FDN_CHANNELS];
        let mut fdn = UnitaryFdnBank::new(
            FdnMixerKind::Fwht16,
            &delays,
            &rt60s,
            params.hall_fdn_lp_hz,
            sr,
            MAX_SR_HZ,
        )?;
        let angle = params.hall_symp_angle * (48_000.0 / sr).sqrt();
        for ch in 0..TIMPANI_FDN_CHANNELS {
            fdn.set_port_angle(ch, angle);
        }
        Ok(Self { fdn })
    }

    /// Updates hall RT60, HF absorption, and Givens port angles without allocating.
    pub fn update_in_place(
        &mut self,
        params: &TimpaniPhysicalParams,
        sr: f64,
        room_mix_scale: f64,
    ) -> Result<(), &'static str> {
        self.fdn.prepare(sr)?;
        for ch in 0..self.fdn.channels {
            let tau = self.fdn.lens[ch] as f64 / sr;
            self.fdn.gain[ch] = (-6.907_755_278_982_137 * tau / params.hall_fdn_rt60_s)
                .exp()
                .clamp(1e-6, 0.999_999_999);
        }
        self.fdn.lp_alpha = if params.hall_fdn_lp_hz >= 0.48 * sr {
            1.0
        } else {
            (1.0 - (-TAU * params.hall_fdn_lp_hz / sr).exp()).clamp(1e-4, 1.0)
        };
        let angle = if room_mix_scale <= 1e-6 {
            0.0
        } else {
            (params.hall_symp_angle * room_mix_scale.clamp(0.0, 2.0) * (48_000.0 / sr).sqrt())
                .clamp(0.0, 0.25)
        };
        for ch in 0..self.fdn.channels {
            self.fdn.set_port_angle(ch, angle);
        }
        Ok(())
    }

    /// Exchanges energy orthogonally between the 4 kettles' preferred modes and the shared FDN.
    ///
    /// Automatically creates both concert-hall stereo tail and passive cross-kettle sympathetic
    /// ring while conserving total energy `sum_k E_kettle[k] + E_fdn` to machine precision.
    /// Returns `((out_l, out_r), dissipated_j)`.
    pub fn step_coupled_kettles(
        &mut self,
        kettles: &mut [CopperKettle; NUM_KETTLES],
    ) -> ((f64, f64), f64) {
        let mut port_p = [0.0_f64; TIMPANI_FDN_CHANNELS];
        for (k_idx, kettle) in kettles.iter().enumerate() {
            let base = k_idx * 4;
            for j in 0..4 {
                let m = kettle.fdn_coupled_modes[j];
                port_p[base + j] = kettle.membrane.p[m];
            }
        }
        let ((fl, fr), diss_j) = self
            .fdn
            .step_coupled_modal_with_dissipation(&mut port_p, &IDENTITY_16);
        for (k_idx, kettle) in kettles.iter_mut().enumerate() {
            let base = k_idx * 4;
            for j in 0..4 {
                let m = kettle.fdn_coupled_modes[j];
                kettle.membrane.p[m] = port_p[base + j];
            }
        }
        ((fl, fr), diss_j)
    }

    pub fn reset(&mut self) {
        self.fdn.reset();
    }

    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.fdn.set_lossless_audit(enabled);
    }

    pub fn energy_j(&self) -> f64 {
        self.fdn.hamiltonian_energy_j()
    }

    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        self.fdn.usage_counters()
    }
}
