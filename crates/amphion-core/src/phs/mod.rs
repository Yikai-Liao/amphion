//! Closed 4-primitive Port-Hamiltonian narrow waist (`PLIM-SAV-PH`).
//!
//! Every energy-storing subsystem and interconnection in Amphion builds strictly
//! from four orthogonal, allocation-free, `#![forbid(unsafe_code)]` primitives:
//!
//! 1. [`ModalBank`] — passive elastodynamic / acoustic modal storage with
//!    adaptive `fearless_simd`, drift-regulated SAV (`DAFx25`), Berger/Kirchhoff-Carrier
//!    quartic stretching, axisymmetric complete-square Airy-stress FvK shells,
//!    and passive r-SAV relaxation (`POMA 2025`).
//! 2. [`Waveguide1D`] — 1D lossy viscothermal bores (`K_d = 5` diffusive poles,
//!    Lefebvre-Scavone toneholes, Levine-Schwinger radiation), Strang-split
//!    MUSCL nonlinear Euler/Webster-Burgers horns with Harrison 4-port piston
//!    valves, unitary FWHT/Givens FDNs, and Helmholtz cavity ports.
//! 3. [`DiracJunction`] — simultaneous `P <= 16` singularity-free Woodbury /
//!    Schur-complement Cayley-Dirac solver, 2-way Cayley/Givens ports, and
//!    exact rank-1 pneumatic cavity coupling.
//! 4. [`PortExciter`] — local low-DOF boundary exciters (7-pt C2 Itoh-Abe piano
//!    hammer, MD-SAV Hunt-Crossley mallet, unilateral snare/fret barrier beds,
//!    viscoelastic pluck, Theorem-2 passive elasto-plastic bow ribbon,
//!    Bernoulli-Poiseuille SAV reed, convective jet-vortex flue, 2-DOF SAV lip).
//!
//! Zero modules under `phs/` import or branch on instrument archetypes.

/// Unitary FWHT/Givens FDN banks and lumped Helmholtz cavity ports.
pub mod cavity_fdn;
/// Strang-split 1D nonlinear Euler-Webster brass horn and Harrison piston valves.
pub mod euler_horn;
/// Local nonlinear boundary exciters (impact, friction, aeroacoustic valves).
pub mod exciter;
/// Power-preserving Dirac junctions and simultaneous `P <= 16` Schur port solver.
pub mod junction;
/// SIMD-padded SoA modal storage and linear discretization backbone.
pub mod modal_bank;
/// Conservative SAV nonlinearities (`QuarticStretching`, `FactoredAiryShell`, r-SAV).
pub mod modal_sav;
/// Shared 3D retarded Rayleigh–Sommerfeld multi-mic acoustic radiation.
pub mod radiation;
/// 1D lossy viscothermal bores, toneholes, and Levine-Schwinger radiation.
pub mod waveguide;

pub use cavity_fdn::{
    FdnMixerKind, HelmholtzCavityPort, MAX_SUBSPACE_BANKS, SubspaceFdnCoupler, UnitaryFdnBank,
};
pub use exciter::{
    AeroStepResult, BowRibbonState, BowStepPower, ElastoPlasticBowRibbon, HammerAction2Dof,
    JetVortexValve, LipValve2Dof, MalletContactSav, PluckExciter, PortExciter, ReedValve,
    UnilateralBarrierBedSav, van_walstijn_contact_guard,
};
pub use junction::{DiracJunction, SchurPortWorkspace};
pub use modal_bank::{ModalAccess, ModalBank, ModalBankSpec, ModalNonlinearity};
pub use radiation::{
    AirMedium, AperturePort3D, Element3D, MicArrayPreset, MicCapsuleSpec, ModalRayleighArray,
    PolarPattern, RayleighMicArray,
};
pub use waveguide::{
    LevineSchwingerPort, LossyBore1D, NonlinearEulerHorn1D, PistonValveJunction, ToneholeNode,
    VISCOTHERMAL_POLES, Waveguide1D,
};

/// Maximum simultaneous physical ports coupled in one Schur-complement step.
///
/// Covers multi-point bow ribbons, dual-polarization bridges, cavities, and SAV
/// ports (`P <= 16`) strictly in stack registers with zero heap allocation.
pub const MAX_SCHUR_PORTS: usize = 16;

/// Single-authority ambient air density at 20 °C, 1 atm (`kg / m^3`).
pub const RHO_AIR: f64 = 1.204;

/// Single-authority speed of sound in dry air at 20 °C (`m / s`).
pub const C_AIR: f64 = 343.2;

/// Single-authority dynamic viscosity of dry air at 20 °C, 1 atm (`Pa * s`, Sutherland's law).
pub const MU_AIR: f64 = 1.825e-5;

/// Padding granularity (lanes) for adaptive `fearless_simd` loops (AVX2/AVX-512/NEON).
pub const SIMD_PAD: usize = crate::math::SIMD_PAD_LANES;

/// Discretization scheme for linear passive modal oscillators.
///
/// Pairing contract:
/// - [`ModalDiscretization::PrewarpedCayley`] and [`ModalDiscretization::RationalCayley`]
///   use unit-energy coordinates `(q, p)` and pair with [`ModalBank::predict_midpoint_simd`]
///   plus [`DiracJunction::solve_schur_ports`] (exact Theorem 1 midpoint passivity).
/// - [`ModalDiscretization::ExactZoh`] uses displacement/velocity coordinates `(x, v)`
///   and pairs with [`ModalBank::step_exact_simd`] plus [`DiracJunction::cayley_2way`]
///   (preserving bit-exact 560-mode Reissner-Mindlin piano soundboard parity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModalDiscretization {
    /// Midpoint tangent pre-warped Cayley rotation:
    /// `a = tan(omega * dt / 2)`, `cos = (1 - a^2)/(1 + a^2)`, `sin = 2a/(1 + a^2)`.
    /// Guarantees `||R||_2 == 1` identically and zero linear pitch warping up to Nyquist.
    PrewarpedCayley,
    /// Rational Cayley without tangent pre-warp (`a = 0.5 * omega * dt`).
    /// Preserves bit-identical 48 kHz upper-mode piano tables.
    RationalCayley,
    /// Exact 2x2 damped harmonic oscillator ZOH transition matrix `(c_qq, c_qv, c_vq, c_vv)`.
    ExactZoh,
}

/// Instantaneous power-balance telemetry emitted by any coupled instrument graph.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnergyLedger {
    /// Stored linear modal + fluid energy (J).
    pub linear_j: f64,
    /// Stored SAV nonlinear elastic, contact, or bristle potential energy (J).
    pub nonlinear_j: f64,
    /// Stored FDN or 1D waveguide acoustic energy (J).
    pub wave_j: f64,
    /// Physical passive dissipation over the step (J, >= 0).
    pub dissipated_j: f64,
    /// External player or pneumatic supply work over the step (J).
    pub external_work_j: f64,
}

impl EnergyLedger {
    /// Total stored discrete Hamiltonian `E^n` in joules.
    #[inline]
    pub fn total_j(&self) -> f64 {
        self.linear_j + self.nonlinear_j + self.wave_j
    }

    /// Exact discrete power-balance residual `Delta E + D - W_ext` given previous total energy.
    #[inline]
    pub fn balance_residual_j(&self, prev_total_j: f64) -> f64 {
        (self.total_j() - prev_total_j) + self.dissipated_j - self.external_work_j
    }
}

/// Zero-allocation runtime execution counters for Gate G9 primitive-path verification.
///
/// Every narrow-waist primitive increments its own plain `u64` step counter without
/// locks, atomics, or heap allocations, allowing [`crate::instruments::Instrument::primitive_usage`]
/// to mechanically prove that synthesized audio executed through `crate::phs::*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrimitiveUsageCounters {
    /// Steps executed through [`ModalBank`] (`step_exact_simd` or `reflect_state_simd`).
    pub modal_bank_steps: u64,
    /// Nonlinear SAV steps executed through [`ModalBank::step_nonlinear_sav_simd`].
    pub modal_sav_steps: u64,
    /// Steps executed through [`LossyBore1D`] or [`NonlinearEulerHorn1D`].
    pub waveguide_steps: u64,
    /// Steps executed through [`UnitaryFdnBank`].
    pub fdn_steps: u64,
    /// Steps executed through [`HelmholtzCavityPort`] / pneumatic cavity coupling.
    pub helmholtz_steps: u64,
    /// Port solves executed through [`DiracJunction`] (`solve_schur_ports`, `cayley_2way_counted`, pneumatic port).
    pub dirac_junction_solves: u64,
    /// Steps executed through [`PortExciter`] boundary exciters.
    pub exciter_steps: u64,
    /// GPU compute kernel dispatches executed through `amphion-gpu` CubeCL kernels.
    pub gpu_kernel_dispatches: u64,
}

impl PrimitiveUsageCounters {
    /// Accumulates `other` into `self` in place.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.modal_bank_steps += other.modal_bank_steps;
        self.modal_sav_steps += other.modal_sav_steps;
        self.waveguide_steps += other.waveguide_steps;
        self.fdn_steps += other.fdn_steps;
        self.helmholtz_steps += other.helmholtz_steps;
        self.dirac_junction_solves += other.dirac_junction_solves;
        self.exciter_steps += other.exciter_steps;
        self.gpu_kernel_dispatches += other.gpu_kernel_dispatches;
    }

    /// Total primitive step count across all narrow-waist domains.
    #[inline]
    pub const fn total_steps(&self) -> u64 {
        self.modal_bank_steps
            + self.modal_sav_steps
            + self.waveguide_steps
            + self.fdn_steps
            + self.helmholtz_steps
            + self.dirac_junction_solves
            + self.exciter_steps
            + self.gpu_kernel_dispatches
    }
}

/// Physical contract implemented by every narrow-waist energy-storing subsystem.
pub trait PassiveSubsystem: Send {
    /// Re-discretizes continuous physical parameters for `sample_rate_hz`.
    fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str>;

    /// Clears all dynamic state without allocating.
    fn reset(&mut self);

    /// Enables or disables lossless Hamiltonian audit mode (zeros physical `R`, keeps `J` and SAV).
    fn set_lossless_audit(&mut self, enabled: bool);

    /// Exact discrete stored Hamiltonian energy in joules.
    fn hamiltonian_energy_j(&self) -> f64;
}
