//! Local low-DOF nonlinear boundary exciters (impact, tribology, aeroacoustic valves).
//!
//! Every exciter is allocation-free during stepping and satisfies exact discrete
//! passivity (Theorem 1 for impacts/barriers/valves; Theorem 2 for elasto-plastic bows).

/// Aeroacoustic woodwind valves: regularized Bernoulli-Poiseuille reed and flute jet-vortex.
pub mod aero_valve;
/// Guaranteed-passive multi-point Dupont elasto-plastic bow ribbon (Theorem 2).
pub mod friction;
/// Contact exciters: MD-SAV mallet, unilateral barrier bed, and pluck exciter.
pub mod impact;
/// Brass 2-DOF outward/transverse lip valve with SAV lip closure.
pub mod lip_valve;
/// ConcertPiano 2-DOF hammer-shank + 7-pt C2 wool-crown Itoh-Abe hammer contact.
pub mod piano_hammer;

pub use aero_valve::{AeroStepResult, JetVortexValve, ReedValve};
pub use friction::{BowRibbonState, BowStepPower, ElastoPlasticBowRibbon, MAX_RIBBON_POINTS};
pub use impact::{MAX_BARRIER_POINTS, MalletContactSav, PluckExciter, UnilateralBarrierBedSav};
pub use lip_valve::LipValve2Dof;
pub use piano_hammer::{CROWN_QUAD_PTS, HammerAction2Dof};

use crate::phs::PrimitiveUsageCounters;

/// van Walstijn, Chatziioannou & Bhanuprakash (JSV 2024) unilateral contact sign guard.
///
/// Prevents spurious tensile sticking forces when quadratised contact variables separate:
/// returns `true` only when penetration is genuinely active or the midpoint SAV state
/// remains non-negative.
#[inline]
pub fn van_walstijn_contact_guard(
    eta_pred: f64,
    r_sav: f64,
    r_mid_cand: f64,
    shift_c0: f64,
) -> bool {
    let r_floor = (2.0 * shift_c0).max(0.0).sqrt();
    if eta_pred <= 0.0 && r_sav <= r_floor * (1.0 + 1e-12) {
        return false;
    }
    r_mid_cand >= 0.0
}

/// Unified local nonlinear boundary exciter enum for declarative instrument graphs.
#[derive(Clone, Debug)]
pub enum PortExciter {
    /// ConcertPiano 2-DOF hammer-shank + 7-pt C2 wool-crown Itoh-Abe discrete-gradient contact.
    PianoHammerItohAbe(Box<HammerAction2Dof>),
    /// Closed-form MD-SAV Hunt-Crossley mallet, drumstick, beater, or clapper.
    MalletHuntCrossleySav(MalletContactSav),
    /// Multi-point unilateral collision bed (snare wires, guitar frets).
    UnilateralBarrierBedSav(Box<UnilateralBarrierBedSav>),
    /// Viscoelastic fingertip/plectrum pluck exciter (tirando/apoyando).
    PluckExciter(PluckExciter),
    /// Guaranteed-passive multi-point Dupont elasto-plastic bow ribbon (Theorem 2).
    ElastoPlasticBowRibbon(ElastoPlasticBowRibbon),
    /// Physically regularized single/double reed valve + SAV curved-lay closure.
    RegularizedReedValve(ReedValve),
    /// Convective flute/flue jet-delay dipole + passive quadratic vortex resistance.
    FluteJetVortexValve(JetVortexValve),
    /// Brass 2-DOF outward/transverse lip valve + SAV closure.
    BrassLipValve2Dof(LipValve2Dof),
}

impl PortExciter {
    /// Resets dynamic exciter state without heap allocation.
    pub fn reset(&mut self) {
        match self {
            Self::PianoHammerItohAbe(e) => e.reset(),
            Self::MalletHuntCrossleySav(e) => e.reset(),
            Self::UnilateralBarrierBedSav(e) => e.reset(),
            Self::PluckExciter(e) => e.reset(),
            Self::ElastoPlasticBowRibbon(e) => e.reset(),
            Self::RegularizedReedValve(e) => e.reset(),
            Self::FluteJetVortexValve(e) => e.reset(),
            Self::BrassLipValve2Dof(e) => e.reset(),
        }
    }

    /// Enables or disables lossless Hamiltonian audit mode on this exciter.
    pub fn set_lossless_audit(&mut self, enabled: bool) {
        match self {
            Self::PianoHammerItohAbe(e) => e.lossless_audit = enabled,
            Self::MalletHuntCrossleySav(e) => e.lossless_audit = enabled,
            Self::UnilateralBarrierBedSav(e) => e.lossless_audit = enabled,
            Self::PluckExciter(e) => e.lossless_audit = enabled,
            Self::ElastoPlasticBowRibbon(e) => e.lossless_audit = enabled,
            Self::RegularizedReedValve(e) => e.lossless_audit = enabled,
            Self::FluteJetVortexValve(e) => e.lossless_audit = enabled,
            Self::BrassLipValve2Dof(e) => e.lossless_audit = enabled,
        }
    }

    /// Returns exact discrete stored kinetic + elastic/SAV/bristle potential energy (J).
    pub fn hamiltonian_energy_j(&self) -> f64 {
        match self {
            Self::PianoHammerItohAbe(e) => e.hamiltonian_energy_j(),
            Self::MalletHuntCrossleySav(e) => e.hamiltonian_energy_j(),
            Self::UnilateralBarrierBedSav(e) => e.hamiltonian_energy_j(),
            Self::PluckExciter(e) => e.hamiltonian_energy_j(),
            Self::ElastoPlasticBowRibbon(e) => e.hamiltonian_energy_j(),
            Self::RegularizedReedValve(e) => e.hamiltonian_energy_j(),
            Self::FluteJetVortexValve(e) => e.hamiltonian_energy_j(),
            Self::BrassLipValve2Dof(e) => e.hamiltonian_energy_j(),
        }
    }

    /// Returns execution counters for Gate G9 primitive-path verification.
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        let exciter_steps = match self {
            Self::PianoHammerItohAbe(e) => e.steps_executed,
            Self::MalletHuntCrossleySav(e) => e.steps_executed,
            Self::UnilateralBarrierBedSav(e) => e.steps_executed,
            Self::PluckExciter(e) => e.steps_executed,
            Self::ElastoPlasticBowRibbon(e) => e.steps_executed,
            Self::RegularizedReedValve(e) => e.steps_executed,
            Self::FluteJetVortexValve(e) => e.steps_executed,
            Self::BrassLipValve2Dof(e) => e.steps_executed,
        };
        PrimitiveUsageCounters {
            exciter_steps,
            ..PrimitiveUsageCounters::default()
        }
    }
}
