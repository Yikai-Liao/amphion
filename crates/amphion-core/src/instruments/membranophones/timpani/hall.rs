//! Strictly feed-forward orchestral concert hall acoustics (`room::FeedForwardRoom`)
//! for the 4-kettle [`super::Timpani`] (zero feedback into kettle membranes, linear `room_mix`,
//! bit-exact dry passthrough at `room_mix == 0.0`, exact passive energy ledger).

use super::spec::TimpaniPhysicalParams;
use crate::phs::{EnergyLedger, PrimitiveUsageCounters};
use crate::room::{FeedForwardRoom, RoomSpec};

const MAX_SR_HZ: f64 = 192_000.0;

/// Strictly feed-forward concert hall processor wrapping [`FeedForwardRoom`].
#[derive(Clone, Debug)]
pub(crate) struct TimpaniHallFdn {
    room: FeedForwardRoom,
    fdn_steps: u64,
    pending_diss_j: f64,
    lossless_audit: bool,
}

impl TimpaniHallFdn {
    /// Builds the concert hall room processor pre-allocated for up to 192 kHz.
    pub fn new(params: &TimpaniPhysicalParams, sr: f64) -> Result<Self, &'static str> {
        let spec = build_timpani_room_spec(params);
        let room = FeedForwardRoom::new(spec, sr, sr.max(MAX_SR_HZ))?;
        Ok(Self {
            room,
            fdn_steps: 0,
            pending_diss_j: 0.0,
            lossless_audit: false,
        })
    }

    /// Re-discretizes room delays and shelves for `sr` with zero heap allocation.
    pub fn prepare(&mut self, sr: f64) -> Result<(), &'static str> {
        self.room.prepare(sr)?;
        self.pending_diss_j = 0.0;
        Ok(())
    }

    /// Updates hall RT60 and HF crossover frequency without allocating.
    pub fn update_in_place(&mut self, params: &TimpaniPhysicalParams) -> Result<(), &'static str> {
        let rt_lo = params.hall_fdn_rt60_s.clamp(0.05, 20.0);
        let rt_hi = (0.55 * rt_lo).clamp(0.05, 20.0);
        let fc = params.hall_fdn_lp_hz.clamp(100.0, 12_000.0);
        self.room.set_rt60(rt_lo, rt_hi, fc)
    }

    /// Flushes any residual stored room energy into `pending_diss_j` on wet->dry transitions.
    pub fn flush_if_active(&mut self) {
        let e = self.room.fdn_energy_j();
        if e > 0.0 {
            self.pending_diss_j += e;
            self.room.reset();
        }
    }

    /// Processes one stereo dry frame linearly with `mix in [0.0, 1.0]`.
    ///
    /// At `mix == 0.0` or during `lossless_audit`, returns bit-exact `(dry_l, dry_r)` with
    /// `wave_j == 0.0`.
    #[inline]
    pub fn step_stereo(&mut self, dry_l: f64, dry_r: f64, mix: f64) -> ((f64, f64), EnergyLedger) {
        let flushed = self.pending_diss_j;
        self.pending_diss_j = 0.0;
        if self.lossless_audit || mix <= 1e-6 {
            let e = self.room.fdn_energy_j();
            if e > 0.0 {
                self.room.reset();
            }
            return (
                (dry_l, dry_r),
                EnergyLedger {
                    dissipated_j: flushed + e,
                    ..EnergyLedger::default()
                },
            );
        }
        let out = self.room.process_stereo(dry_l, dry_r, mix.clamp(0.0, 1.0));
        self.fdn_steps += 1;
        let mut led = self.room.last_step_energy();
        led.dissipated_j += flushed;
        (out, led)
    }

    pub fn reset(&mut self) {
        self.room.reset();
        self.pending_diss_j = 0.0;
    }

    pub fn set_lossless_audit(&mut self, enabled: bool) {
        self.lossless_audit = enabled;
        if enabled {
            self.room.reset();
            self.pending_diss_j = 0.0;
        }
    }

    pub fn energy_j(&self) -> f64 {
        self.room.fdn_energy_j()
    }

    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        PrimitiveUsageCounters {
            fdn_steps: self.fdn_steps,
            ..PrimitiveUsageCounters::default()
        }
    }
}

fn build_timpani_room_spec(params: &TimpaniPhysicalParams) -> RoomSpec {
    let mut spec = RoomSpec::concert_hall();
    let rt_lo = params.hall_fdn_rt60_s.clamp(0.05, 20.0);
    spec.rt60_low_s = rt_lo;
    spec.rt60_high_s = (0.55 * rt_lo).clamp(0.05, 20.0);
    spec.crossover_hz = params.hall_fdn_lp_hz.clamp(100.0, 12_000.0);
    spec
}
