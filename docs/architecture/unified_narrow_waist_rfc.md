# Amphion Unified Narrow-Waist Multiphysics Architecture RFC (`PLIM-SAV-PH`)

- **Status**: Proposed — Implementation-Ready Specification for Wave 2
- **Baseline Revision**: `45b3852` (`main`, clean `233b249` `ConcertPiano` SOTA baseline)
- **Contract**: `poteto-contract-v2` (`3d9174a69c23234e311d6b7a51b4aab6ab155168c9cb8815d07778f94c93592c`)
- **Synthesizes**:
  - [current_audit.md](file:///home/lyk/code/amphion/docs/architecture/current_audit.md) (Codebase Audit & Candidate A/B Analysis)
  - [01_keyboard_and_chordophones.md](file:///home/lyk/code/amphion/docs/research/01_keyboard_and_chordophones.md) (Keyboard & Chordophones SOTA through Dec. 2026)
  - [02_aerophones_membranophones_idiophones.md](file:///home/lyk/code/amphion/docs/research/02_aerophones_membranophones_idiophones.md) (Aerophones, Membranophones & Idiophones SOTA through Dec. 2026)
- **Target Hardware**: Intel Core i7-11700B (AVX2 / AVX-512) + NVIDIA GeForce RTX 2080 Ti (68 SMs, 22 GiB VRAM, 64 KiB shared memory/SM)
- **Hard Global Constraints**: Rust `2024` across all crates, `#![forbid(unsafe_code)]`, **100% clean-room MIT/Apache-2.0 Rust derived strictly from peer-reviewed equations** (zero code copied from GPL-3.0/unlicensed repos like `unsampled-piano`, `jaxdiffmodal`, `SAV-string-simulations`, `Nemus-Project`, or `DiffGFDN`), **zero** hand-written `.wgsl`/`.cu`/`.spv`, **zero** embedded audio samples, **zero** audio-thread heap allocations (`assert_no_alloc`), **boxed `AmphionSynth` state (`< 256 B` stack frame — fixing the live `SIGABRT` stack overflow observed on default 2 MiB debug stacks in `core`/`cli`/`vst3`!)**, `< 2.667 ms` p99.9 latency per 128-frame block @ 48 kHz, **0 clippy `-D warnings` across all crates**, and **100% preservation of `ConcertPiano 233b249` invariants** (`4.20 dB` SMD MAE, `12.4737` held-out loss, `< 1e-11` Hamiltonian drift, `< 0.05 dB` CPU/GPU parity).

---

## 1. Architectural Thesis & Design Invariants

Amphion replaces its split-brain workspace (legacy `amphion-core` + `wgpu 26`/`fvk_sav.wgsl` + isolated `amphion-piano`) with a **single 3-layer stratified multiphysics architecture** centered on a closed, orthogonal **4-primitive Port-Hamiltonian narrow waist** (`PLIM-SAV-PH`: *Partitioned Linearly-Implicit Multi-Domain SAV + Simultaneous $P \times P$ Schur-Complement Cayley-Dirac Coupling*):

1. **Layer 1 — Unified Dual Compute Runtime (`amphion-gpu` + `amphion-core::simd`)**: Pure-Rust `CubeCL 0.11.4` (`wgpu 30.0.2` ONLY; retires `wgpu 26.0.1` and `fvk_sav.wgsl`) + adaptive-width `fearless_simd` (`f64s`/`f32s` spanning SSE2/AVX2/AVX-512/NEON).
2. **Layer 2 — Closed 4-Primitive Narrow Waist (`amphion-core::phs`)**:
   - **`ModalBank`**: Passive elastodynamic & acoustic modal storage + dispersion-matched exact Cayley / ZOH stepping + power-balanced drift-regulated SAV (`DAFx25`), Berger tension, and axisymmetric nonnegative complete-square Airy-stress FvK coupling.
   - **`Waveguide1D`**: 1D lossy staggered-FDTD / MUSCL nonlinear Euler-Webster tubes ($K_d = 5$ passive diffusive viscothermal states, Lefebvre–Scavone toneholes, Harrison 4-port piston valves, Levine–Schwinger radiation) + unitary FWHT-64 / 2-group Givens FDN + lumped/modal Helmholtz cavities.
   - **`DiracJunction`**: Simultaneous $P \times P$ singularity-free Woodbury / Schur-complement Cayley-Dirac solver + rank-1 pneumatic air-cavity spring + Kelly–Lochbaum wave scattering + passive r-SAV relaxation.
   - **`PortExciter`**: Local low-DOF contact, friction, and aeroacoustic valve constitutive laws (Itoh–Abe 7-pt C2 piano hammer, MD-SAV Hunt–Crossley mallet & sign-preserving unilateral snare/fret barriers, guaranteed-passive 3-pt Dupont elasto-plastic bow ribbon, regularized Bernoulli–Poiseuille single/double reed + SAV lay closure, Verge/Auvray convective jet-delay dipole + vortex drag, Adachi–Sato 2-DOF SAV lip valve).
3. **Layer 3 — Declarative Instrument Recipes (`amphion-core::instruments`)**: 10 instruments across all 5 Hornbostel–Sachs / keyboard families (`ConcertPiano`, `BowedCello`, `ClassicalGuitar`, `Clarinet`, `ConcertFlute`, `Trumpet`, `SnareMembrane`, `Timpani`, `BronzeGong`, `Marimba`). Each new instrument is a pure declarative recipe (`< 300 LOC`) assembling Layer-2 primitives; **zero primitives ever import or branch on `Archetype`**.

```mermaid
flowchart TB
    subgraph L3["Layer 3: Declarative Instrument Recipes (10 Instruments, 5 Families)"]
        direction LR
        R1["Keyboard\nConcertPiano (233b249)"]
        R2["Chordophones\nBowedCello · ClassicalGuitar"]
        R3["Aerophones\nClarinet · ConcertFlute · Trumpet"]
        R4["Membranophones\nSnareMembrane · Timpani"]
        R5["Idiophones\nBronzeGong · Marimba"]
    end

    subgraph L2["Layer 2: Closed 4-Primitive Narrow Waist (amphion-core::phs)"]
        MB["ModalBank\nCayley/ZOH SoA · Adaptive SIMD\nDrift-Reg SAV · Berger · Airy-FvK"]
        WG["Waveguide1D\nKd=5 Viscothermal · Toneholes\nMUSCL Euler-Webster · Valves · FWHT/Givens FDN"]
        DJ["DiracJunction\nP x P Schur-Complement Cayley-Dirac\nRank-1 Pneumatic Cavity · r-SAV"]
        PE["PortExciter\nItoh-Abe Hammer · MD-SAV Mallet/Wire/Fret\n3-pt EP Bow · BP Reed · Jet-Vortex · 2-DOF Lip"]
        MB <--> DJ
        WG <--> DJ
        PE <--> DJ
    end

    subgraph L1["Layer 1: Unified Compute Runtime (#![forbid(unsafe_code)])"]
        SIMD["CPU Adaptive fearless_simd\n(f64x4/f64x8 & f32x8/f32x16)\nBoxed SoA · Zero-Alloc RT"]
        CUBE["CubeCL 0.11.4 (wgpu 30 ONLY)\n1. amphion_modal_body_fdn_kernel (256..64K)\n2. amphion_airy_fvk_shell_kernel (256..1024)\nPersistent Pre-Allocated Staging Ring"]
    end

    subgraph Edges["Thin Adapters & Universal Verification"]
        VST["amphion-vst3 (VST3+CLAP, 12 frozen macros)"]
        CLI["amphion-cli (schema/render/analyze/evaluate/calibrate/verify-gpu)"]
        EVAL["amphion-eval (8-Gate Universal Physics Oracle + CMA-ES/BPTT)"]
    end

    L3 --> L2 --> L1
    L1 --> VST & CLI
    L2 --> EVAL
    EVAL --> CLI
```

---

## 2. Closed Orthogonal Narrow-Waist Primitives (Exact Rust 2024 API Contracts)

All primitives live under `crates/amphion-core/src/phs/` with `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, and **strictly zero heap allocations** after `prepare()`. Every struct stores padded SoA arrays aligned to 8-lane SIMD multiples (`const SIMD_PAD: usize = 8`).

### 2.1 Shared Energy, Port & Discretization Types (`phs/mod.rs`)

```rust
#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Maximum simultaneous physical ports coupled in one Schur-complement step.
/// Covers 3-pt bow + 2-pol bridge + cavity + SAV (P <= 12) in stack registers.
pub const MAX_SCHUR_PORTS: usize = 16;

/// Padding granularity (lanes) for adaptive fearless_simd AVX2/AVX-512/NEON loops.
pub const SIMD_PAD: usize = 8;

/// Discretization scheme for linear passive modal oscillators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModalDiscretization {
    /// Exact midpoint tangent pre-warped Cayley rotation:
    /// a = tan(omega * dt / 2), cos = (1 - a^2)/(1 + a^2), sin = 2a/(1 + a^2).
    /// Guarantees ||R||_2 == 1 identically in f32/f64 and zero pitch warping up to Nyquist.
    PrewarpedCayley,
    /// Exact rational Cayley without tangent pre-warp (a = 0.5 * omega * dt).
    /// Required for bit-identical 48 kHz ConcertPiano 233b249 upper-mode tables.
    RationalCayley,
    /// Exact 2x2 damped harmonic oscillator ZOH transition matrix (c_qq, c_qv, c_vq, c_vv).
    /// Used by ConcertPiano 560-mode Reissner-Mindlin core, sympathetic harp, and longitudinal modes.
    ExactZoh,
}

/// Instantaneous power-balance telemetry emitted by any coupled instrument graph.
#[derive(Clone, Copy, Debug, Default)]
pub struct EnergyLedger {
    /// Stored linear modal + fluid energy (J).
    pub linear_j: f64,
    /// Stored SAV nonlinear elastic/contact/bristle potential energy (J).
    pub nonlinear_j: f64,
    /// Stored FDN / waveguide acoustic energy (J).
    pub wave_j: f64,
    /// Physical passive dissipation over the step (J, >= 0).
    pub dissipated_j: f64,
    /// External player/pneumatic supply work over the step (J).
    pub external_work_j: f64,
}

impl EnergyLedger {
    /// Total stored discrete Hamiltonian E^n (J).
    #[inline]
    pub fn total_j(&self) -> f64 {
        self.linear_j + self.nonlinear_j + self.wave_j
    }
}

/// Physical contract implemented by every narrow-waist energy-storing subsystem.
pub trait PassiveSubsystem: Send {
    /// Re-discretizes continuous physical parameters for `sample_rate_hz` without changing identity.
    fn prepare(&mut self, sample_rate_hz: f64) -> Result<(), &'static str>;
    /// Clears all dynamic state without allocating.
    fn reset(&mut self);
    /// Enables or disables lossless Hamiltonian audit mode (zeros physical R while keeping J & SAV).
    fn set_lossless_audit(&mut self, enabled: bool);
    /// Exact discrete stored energy in joules.
    fn hamiltonian_energy_j(&self) -> f64;
}
```

### 2.2 Primitive 1: `ModalBank` (`phs/modal_bank.rs`)

```rust
/// Owns a bank of M passive unit-mass modal oscillators in SIMD-padded SoA layout,
/// plus optional energy-preserving nonlinear self-coupling (Kirchhoff-Carrier SAV,
/// Berger membrane tension, or axisymmetric complete-square Airy-stress FvK shells).
///
/// Hides:
/// - Discretization (PrewarpedCayley, RationalCayley, ExactZoh) & Nyquist culling (< 0.44 * sr).
/// - Adaptive fearless_simd vectorization across padded lanes (f64x4/f64x8; f32x8/f32x16).
/// - Risse-Helie-Bilbao (DAFx25) skew-symmetric power-balanced SAV drift regulation.
/// - Russo et al. (POMA 2025) passive Relaxation-SAV (r-SAV) clamping.
///
/// Contract:
/// - Caller supplies continuous physical parameters `(freq_hz, decay_s_inv, modal_mass)` once
///   in `ModalBankSpec`; `prepare(sr)` re-discretizes cleanly for any finite positive rate.
/// - `step_predict` / `scatter_impulse` / `reflect_state` are strictly allocation-free,
///   lock-free, and satisfy Theorem 1 (Delta H <= 0 when unforced).
///
/// Failure:
/// - `prepare()` returns `Err` only if `sample_rate_hz` is non-finite/<=0 or spec is invalid.
#[derive(Clone, Debug)]
pub struct ModalBank {
    pub active_modes: usize,
    pub padded_len: usize, // multiple of SIMD_PAD
    pub discretization: ModalDiscretization,
    pub lossless_audit: bool,

    // Continuous physical authority (enables exact sample-rate re-discretization!)
    pub freq_hz: Box<[f64]>,
    pub sigma_s_inv: Box<[f64]>,
    pub inv_mass: Box<[f64]>,

    // Discrete precomputed step matrices (SoA, length = padded_len)
    // In Cayley energy coords (q = omega*sqrt(m)*x, p = sqrt(m)*v):
    //   a_qq = dc * cs, a_qp = dc * sn, a_pq = -dc * sn, a_pp = dc * cs
    // In ExactZoh displacement/velocity coords:
    //   a_qq = c_qq, a_qp = c_qv, a_pq = c_vq, a_pp = c_vv
    pub a_qq: Box<[f64]>,
    pub a_qp: Box<[f64]>,
    pub a_pq: Box<[f64]>,
    pub a_pp: Box<[f64]>,
    pub omega_prewarped: Box<[f64]>,
    pub inv_mid_denom: Box<[f64]>, // 1 / (1 + 0.5*dt*sigma + (0.5*dt*omega)^2) for PLIM-SAV-PH

    // Dynamic state (SoA, length = padded_len)
    pub q: Box<[f64]>,
    pub p: Box<[f64]>,
    // Pre-allocated midpoint predictor scratch (zero alloc on RT thread)
    pub q_mid: Box<[f64]>,
    pub p_mid: Box<[f64]>,

    // Optional built-in nonlinear self-potential (zero cost if None)
    pub nonlinear: Option<ModalNonlinearity>,
}

/// Energy-quadratised conservative self-nonlinearities on a ModalBank.
#[derive(Clone, Debug)]
pub enum ModalNonlinearity {
    /// Kirchhoff-Carrier stiff string or Berger circular membrane quartic stretching:
    /// V(q) = (alpha / 4) * (sum_k gamma_k * q_k^2)^2 >= 0, 1 SAV scalar r.
    QuarticStretching {
        alpha: f64,
        shift_c0: f64,
        drift_lambda: f64,      // Risse-Helie-Bilbao DAFx25 skew-symmetric regulator gain
        gamma: Box<[f64]>,      // length = padded_len (k_n^2 for string, Bessel^2 for membrane)
        g_scratch: Box<[f64]>,  // pre-allocated SAV gradient vector
        r_sav: f64,
    },
    /// Factored nonnegative complete-square Airy-stress shallow-shell FvK potential (#13 §3.4A):
    /// eta_p(q) = sum_{(j,k) in CSR(p)} Gamma_{p,jk} q_j q_k + sum_k kappa_{p,k} q_k
    /// V_shell(q) = 0.25 * sum_{p=0..N_phi} mu_p * eta_p(q)^2 >= 0 (everywhere nonnegative!).
    /// Exploits axisymmetric selection rule m_p = |m_j +/- m_k| (>85% sparse CSR).
    FactoredAiryShell {
        n_airy: usize,
        shift_c0: f64,
        drift_lambda: f64,
        mu_p: Box<[f64]>,              // [n_airy] strictly > 0
        // CSR sparse quadratic coupling per Airy mode p
        row_ptr: Box<[u32]>,           // [n_airy + 1]
        col_j: Box<[u16]>,             // [nnz]
        col_k: Box<[u16]>,             // [nnz]
        gamma_val: Box<[f64]>,         // [nnz]
        // Linear shell curvature term kappa_{p,k} (zero for flat plate, nonzero for curved gong)
        curv_ptr: Box<[u32]>,          // [n_airy + 1]
        curv_mode: Box<[u16]>,
        curv_val: Box<[f64]>,
        // Scratch & state
        eta_scratch: Box<[f64]>,       // [n_airy]
        g_scratch: Box<[f64]>,         // [padded_len]
        r_sav: f64,
    },
}

/// Spatial projection vector (Modalys-style Access) into a ModalBank.
#[derive(Clone, Debug)]
pub struct ModalAccess {
    /// Mode shapes phi_k(x_port) padded to `padded_len`.
    pub phi: Box<[f64]>,
    /// Precomputed inverse effective inertia sum_k phi_k^2 * inv_mass_k (for O(1) Cayley ports).
    pub eff_inv_mass: f64,
    /// Optional contiguous active-mode window [start, end) (e.g., Piano's 48-mode sympathetic window).
    pub window: core::ops::Range<usize>,
}

impl ModalBank {
    /// Pass 1 (PLIM-SAV-PH): SIMD midpoint predictor `A_0^{-1} b^n` into `(q_mid, p_mid)`.
    pub fn predict_midpoint_simd(&mut self, dt: f64);
    /// Evaluates unconstrained port velocity `dot(access.phi, p_mid)` using adaptive fearless_simd.
    pub fn gather_port_velocity(&self, access: &ModalAccess) -> f64;
    /// Evaluates unconstrained port displacement `dot(access.phi, q_mid / omega)` using SIMD.
    pub fn gather_port_displacement(&self, access: &ModalAccess) -> f64;
    /// Pass 3 (PLIM-SAV-PH): Applies port impulse `lambda` and reflects `x^{n+1} = 2*x_mid - x^n`.
    pub fn scatter_and_reflect_simd(&mut self, access: &ModalAccess, impulse: f64, dt: f64);
    /// Direct step for uncoupled / externally forced exact Cayley or ZOH rotation (SIMD).
    pub fn step_exact_simd(&mut self, ext_force_access: Option<(&ModalAccess, f64)>);
    /// Evaluates `(V, grad_V)` + Risse-Helie-Bilbao DAFx25 drift-regulated SAV vector `g_mod`.
    pub fn eval_sav_gradient(&mut self) -> Option<(f64, &[f64], f64)>;
    /// Applies Russo et al. (POMA 2025) closed-form passive Relaxation-SAV (r-SAV) snap.
    pub fn apply_rsav_relaxation(&mut self, dissipated_budget_j: f64);
}
```

### 2.3 Primitive 2: `Waveguide1D` (`phs/waveguide.rs` & `phs/cavity_fdn.rs`)

Unifies **all 1D fluid/acoustic wave propagation media** — Woodwind viscothermal bores + toneholes, Brass nonlinear Euler/Webster-Burgers horns + 4-port piston valves, Marimba quarter-wave resonator tubes, Helmholtz air cavities, and Unitary FWHT-64 / 2-group Givens FDN enclosures:

```rust
/// Number of passive diffusive auxiliary poles matching fractional sqrt(s) viscothermal
/// boundary layers within < 0.5 cents across 50 Hz .. 10 kHz (Thibault & Chabassier 2021).
pub const VISCOTHERMAL_POLES: usize = 5;

/// Passive 1D acoustic wave propagation medium, cavity, or unitary FDN network.
///
/// Hides:
/// - Staggered FDTD grid discretization with automatic CFL enforcement (h >= c * dt).
/// - K_d = 5 strictly passive diffusive viscothermal auxiliary states (zero fractional instability).
/// - Strang-split 2nd-order MUSCL minmod flux-limited nonlinear Euler/Webster-Burgers steepening.
/// - Lefebvre-Scavone (2012) switching tonehole lattices & Harrison (2015) 4-port piston valves.
/// - Passive Levine-Schwinger RL/RLC open-end/bell radiation networks (Silva et al. 2009).
/// - Unitary FWHT-64 or 2-group Givens-Householder FDN networks.
///
/// Contract:
/// - Exposes exact physical entrance pressure/flow port `(p_in, u_in)` and acoustic radiation output.
/// - Strictly allocation-free on audio thread; passive under `lossless_audit = true`.
#[derive(Clone, Debug)]
pub enum Waveguide1D {
    /// Staggered 1D variable-area viscothermal acoustic bore (Clarinet, Flute, Oboe, Sax, Marimba tube).
    LossyBore(LossyBore1D),
    /// Strang-split 1D lossy nonlinear Euler/Webster-Burgers horn (Trumpet, Trombone, French Horn).
    NonlinearEulerHorn(NonlinearEulerHorn1D),
    /// Unitary orthogonal Feedback Delay Network (64-ch FWHT or 8-ch 2-group Givens DiffGFDN).
    UnitaryFdn(UnitaryFdnBank),
    /// Lumped Helmholtz / neck acoustic oscillator coupled to a compressible air cavity (Guitar A0,
    /// Cello f-hole A0, Timpani kettle, Marimba resonator).
    HelmholtzPort(HelmholtzCavityPort),
}

/// Staggered 1D viscothermal acoustic tube with tonehole lattice & Levine-Schwinger radiation.
#[derive(Clone, Debug)]
pub struct LossyBore1D {
    pub n_cells: usize,
    pub dx: f64,
    pub area_p: Box<[f64]>,                         // S(x_l) at pressure nodes [n_cells + 1]
    pub area_u: Box<[f64]>,                         // S(x_{l+1/2}) at velocity nodes [n_cells]
    pub p: Box<[f64]>,                              // acoustic pressure [n_cells + 1]
    pub u: Box<[f64]>,                              // volume velocity [n_cells]
    pub psi_p: Box<[[f64; VISCOTHERMAL_POLES]]>,    // thermal diffusive states [n_cells + 1]
    pub psi_u: Box<[[f64; VISCOTHERMAL_POLES]]>,    // viscous diffusive states [n_cells]
    pub omega_d: [f64; VISCOTHERMAL_POLES],         // diffusive poles omega_m > 0
    pub beta_p: Box<[[f64; VISCOTHERMAL_POLES]]>,   // symmetric coupling weights
    pub beta_u: Box<[[f64; VISCOTHERMAL_POLES]]>,
    pub toneholes: Box<[ToneholeNode]>,             // Lefebvre-Scavone switching toneholes
    pub rad_end: LevineSchwingerPort,               // passive RL/RLC open-end radiation
    pub lossless_audit: bool,
}

/// Lefebvre-Scavone (2012) switching tonehole branch attached to bore cell `cell_idx`.
#[derive(Clone, Copy, Debug)]
pub struct ToneholeNode {
    pub cell_idx: usize,
    pub pad_open: f64,          // smooth [0.0 closed .. 1.0 open] (zero switching click)
    pub radius_m: f64,
    pub chimney_m: f64,
    pub shunt_u: f64,           // chimney volume velocity state
    pub cavity_p: f64,          // closed-pad cavity pressure state
    pub rad_v: f64,             // open-hole radiation RL state
}

/// Strang-split 1D nonlinear isentropic Euler + viscothermal horn + 3 passive piston valves.
#[derive(Clone, Debug)]
pub struct NonlinearEulerHorn1D {
    pub n_cells: usize,
    pub dx: f64,
    pub area: Box<[f64]>,                           // S(x_i) including mouthpiece cup + bell flare
    pub d_area_dx: Box<[f64]>,                      // dS/dx geometric source term
    pub rho: Box<[f64]>,                            // conserved density state [n_cells]
    pub mom: Box<[f64]>,                            // conserved momentum rho*v [n_cells]
    pub rho_next: Box<[f64]>,                       // pre-allocated MUSCL flux scratch
    pub mom_next: Box<[f64]>,
    pub psi_p: Box<[[f64; VISCOTHERMAL_POLES]]>,    // Strang half-step viscothermal states
    pub psi_u: Box<[[f64; VISCOTHERMAL_POLES]]>,
    pub valves: [PistonValveJunction; 3],           // Harrison et al. (2015) 4-port crooks
    pub rad_bell: LevineSchwingerPort,              // flared bell passive 2nd-order radiation
    pub lossless_audit: bool,
}

/// Harrison et al. (2015) power-preserving 4-port piston valve junction with continuous depression.
#[derive(Clone, Debug)]
pub struct PistonValveJunction {
    pub main_cell: usize,
    pub depression: f64,        // [0.0 bypass .. 1.0 full crook]
    pub crook_rho: Box<[f64]>,  // valve loop tubing cells
    pub crook_mom: Box<[f64]>,
}

/// Passive Levine-Schwinger RL/RLC open-end or flared-bell radiation port (Silva et al. 2009).
#[derive(Clone, Copy, Debug)]
pub struct LevineSchwingerPort {
    pub r_rad: f64,
    pub l_rad: f64,
    pub v_state: f64,           // inductive flow state
    pub last_radiated_p: f64,
}

/// Unitary orthogonal mixer family for FDN cavity/room diffusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FdnMixerKind {
    /// 64-channel Fast Walsh-Hadamard Transform (exact 233b249 ConcertPiano FDN).
    Fwht64,
    /// 16-channel Fast Walsh-Hadamard Transform (compact instrument cavities).
    Fwht16,
    /// 8-channel 2-group Givens-Householder reflector (Das et al. IEEE TASLP 2026 DiffGFDN).
    GivensDiffGfdn8 { couple_cos: f64, couple_sin: f64 },
}

/// Pre-allocated unitary FDN supporting 2-way Givens wave-port coupling with a ModalBank.
#[derive(Clone, Debug)]
pub struct UnitaryFdnBank {
    pub channels: usize,
    pub mixer: FdnMixerKind,
    pub buf: Box<[f64]>,        // contiguous delay lines
    pub offsets: Box<[usize]>,
    pub lens: Box<[usize]>,
    pub ptrs: Box<[usize]>,
    pub cos_port: Box<[f64]>,   // 2-way Givens coupling cos(phi_c)
    pub sin_port: Box<[f64]>,   // 2-way Givens coupling sin(phi_c)
    pub gain: Box<[f64]>,       // strictly in (0, 1) (1.0 in lossless_audit)
    pub lp_state: Box<[f64]>,   // optional 1-pole HF absorption (passive)
    pub lp_alpha: f64,
    pub rad_l: Box<[f64]>,
    pub rad_r: Box<[f64]>,
    pub lossless_audit: bool,
}

/// Exact rank-1 pneumatic Helmholtz soundhole/cavity oscillator (Christensen-Vistisen / Brauchler).
#[derive(Clone, Copy, Debug)]
pub struct HelmholtzCavityPort {
    pub q_h: f64,               // soundhole volume displacement
    pub p_h: f64,               // soundhole acoustic momentum
    pub mass_h: f64,            // M_H = rho_0 * L_eff / A_H
    pub r_h: f64,               // viscous + radiation resistance >= 0
    pub k_air: f64,             // bulk air stiffness rho_0 * c_0^2 / V_0
    pub lossless_audit: bool,
}
```

### 2.4 Primitive 3: `DiracJunction` (`phs/junction.rs`)

```rust
/// Power-preserving multi-domain Dirac interconnection primitives & simultaneous P x P
/// singularity-free Woodbury / Schur-complement solver (Theorem 1).
///
/// Hides:
/// - Exact P x P Gaussian elimination with partial pivoting (P <= MAX_SCHUR_PORTS = 16)
///   inside stack registers with zero heap allocations.
/// - Closed-form scalar 2-way Cayley exchange (fast path for P = 2, identical to sota_piano.rs).
/// - Exact Givens wave-port scattering (modal <-> FDN) and rank-1 pneumatic cavity coupling.
/// - Closed-form Kelly-Lochbaum 2/3/4-port scattering for 1D waveguides.
///
/// Contract:
/// - Any skew-symmetric K = -K^T plus passive diagonal R >= 0 guarantees exact discrete
///   energy conservation / passivity (Delta H <= 0) for arbitrary dt > 0.
pub struct DiracJunction;

/// Stack-resident workspace for simultaneous P <= 16 multiphysics port coupling.
#[derive(Clone, Debug)]
pub struct SchurPortWorkspace {
    pub n_ports: usize,
    /// Unconstrained predicted port flows w_0 = V^T z_mid_0.
    pub w0: [f64; MAX_SCHUR_PORTS],
    /// Symmetric positive-semidefinite port mobility matrix Y_port = V^T A_0^{-1} U.
    pub y_port: [[f64; MAX_SCHUR_PORTS]; MAX_SCHUR_PORTS],
    /// Port constitutive matrix K(z*) = J_port(z*) - R_port(z*) (skew + passive diag).
    pub k_port: [[f64; MAX_SCHUR_PORTS]; MAX_SCHUR_PORTS],
    /// Solved midpoint port flows w and port impulses lambda = K(z*) w.
    pub w_sol: [f64; MAX_SCHUR_PORTS],
    pub lambda: [f64; MAX_SCHUR_PORTS],
}

impl DiracJunction {
    /// Fast path (P = 2): Exact 2-way orthogonal Cayley exchange between two subsystems
    /// with effective inverse inertias `(a, b)` and unconstrained flows `(f0, v0)`.
    /// Returns `(f_mid, v_mid)` satisfying `Delta H == 0` identically to machine precision.
    #[inline]
    pub fn cayley_2way(a: f64, b: f64, f0: f64, v0: f64, dt: f64) -> (f64, f64) {
        let det = 1.0 + 0.25 * dt * dt * a * b;
        let f_mid = (f0 - 0.5 * dt * a * v0) / det;
        let v_mid = (v0 + 0.5 * dt * b * f0) / det;
        (f_mid, v_mid)
    }

    /// Exact orthogonal 2x2 Givens wave-port rotation between modal velocity `v` and FDN wave `w`.
    /// Returns `(v_next, w_next)` preserving `v_next^2 + w_next^2 == v^2 + w^2` identically.
    #[inline]
    pub fn givens_2way(cos_phi: f64, sin_phi: f64, v: f64, w: f64) -> (f64, f64) {
        (cos_phi * v + sin_phi * w, cos_phi * w - sin_phi * v)
    }

    /// General simultaneous P x P singularity-free Woodbury / Schur solve:
    ///   (I_P - (dt / 2) * Y_port * K) w = w0,   lambda = K * w.
    /// Unconditionally nonsingular by Theorem 1 whenever K + K^T <= 0.
    pub fn solve_schur_ports(ws: &mut SchurPortWorkspace, dt: f64);

    /// Rank-1 conservative pneumatic air-cavity spring step coupling top/back plate modes
    /// (with piston area access vectors) to a `HelmholtzCavityPort` via exact Cayley midpoint.
    pub fn step_pneumatic_cavity_port(
        cavity: &mut HelmholtzCavityPort,
        top_bank: &mut ModalBank,
        top_area_access: &ModalAccess,
        back_bank: Option<(&mut ModalBank, &ModalAccess)>,
        dt: f64,
    ) -> f64; // returns monopole acoustic pressure contribution
}
```

### 2.5 Primitive 4: `PortExciter` (`phs/exciter/{mod,impact,friction,aero_valve}.rs`)

```rust
/// Local low-DOF nonlinear boundary exciter (contact, tribology, or aeroacoustic valve).
///
/// Hides:
/// - Contact active-set detection, local substepping while in contact, bristle/memory states,
///   unilateral sign guards (van Walstijn et al. JSV 2024), and Bernoulli-Poiseuille flow roots.
///
/// Contract:
/// - Strictly allocation-free on audio thread; every variant satisfies exact discrete passivity
///   (Theorem 1 for impacts/valves; Theorem 2 for Elasto-Plastic bow).
/// - Exposes stored local kinetic + elastic potential energy via `hamiltonian_energy_j()`.
#[derive(Clone, Debug)]
pub enum PortExciter {
    /// ConcertPiano 233b249 bit-exact 2-DOF hammer-shank + 7-pt C2 wool-crown Itoh-Abe contact.
    /// Preserves < 1e-11 lossless Hamiltonian drift & 4.20 dB calibrated SMD MAE identically.
    PianoHammerItohAbe(PianoHammer2Dof),

    /// Closed-form MD-SAV Hunt-Crossley mallet/stick/clapper (Snare, Timpani, Gong, Marimba, Bell):
    /// V(delta) = K / (p+1) * [delta]_+^(p+1), R_HC(delta) = eta * K * [delta]_+^p >= 0.
    /// Zero Newton iterations; van Walstijn (2024) non-negative contact-force guard.
    MalletHuntCrossleySav(MalletSavState),

    /// Multi-point sign-preserving unilateral collision bed (Snare wires: Ducceschi et al. 2023;
    /// Guitar fretboard/fret-buzz barriers: Bilbao & Torin 2015 / van Walstijn et al. 2024).
    UnilateralBarrierBedSav(UnilateralBedState),

    /// Viscoelastic fingertip/plectrum pluck exciter with selectable tirando/apoyando angle
    /// and tangential slip-release threshold (Classical Guitar, Harpsichord).
    PluckExciter(PluckState),

    /// Closed-form guaranteed-passive K_b-point finite-width Dupont Elasto-Plastic bow ribbon
    /// coupled to transverse + torsional string surface velocity (#14 Theorem 2; Matusiak et al. 2025):
    ///   sigma_1* = min(sigma_1_base, 4 * sigma_0 / (gamma* + eps))  => unconditional passivity!
    /// Optional 1-2 scalar refinements inside the P x P Schur port sharpen Helmholtz corners.
    ElastoPlasticBowRibbon(BowRibbonState),

    /// Physically regularized single/double reed valve (Maugeais & Dalmont Acta Acustica 2026)
    /// combining Bernoulli + Poiseuille laminar flow (C^1 at flow reversal, zero sqrt singularity)
    /// with SAV progressive curved-lay closure (Taillard 2025; Darabundit et al. DAFx25).
    RegularizedReedValve(ReedValveState),

    /// Concert Flute / flue organ convective jet-delay dipole + passive quadratic vortex-shedding
    /// resistance R_vortex = rho_0 |u_m| / (2 * alpha_vc^2 * S_emb) >= 0 (Verge 1997; Auvray 2014).
    FluteJetVortexValve(JetVortexState),

    /// Brass 2-DOF outward/transverse lip valve (Adachi & Sato 1996) with SAV lip-collision closure
    /// and Bernoulli-Poiseuille channel flow feeding mouthpiece cup pressure.
    BrassLipValve2Dof(LipValve2DofState),
}

/// Core method signatures on concrete exciter ports (all zero-alloc, inlineable).
impl BowRibbonState {
    /// Computes closed-form passive port impedance `Z_bow* > 0` and memory force `f_mem^n`
    /// for each ribbon point `j in 0..n_points` (K_b = 3 or 5) per Theorem 2.
    pub fn evaluate_passive_port(
        &self,
        v_rel_pred: &[f64; 5],
        dt: f64,
        out_z_bow: &mut [f64; 5],
        out_f_mem: &mut [f64; 5],
        out_gamma: &mut [f64; 5],
    );
    /// Advances bristle deflections `z_j^{n+1}` after the P x P Schur solve returns `v_rel_mid`.
    pub fn commit_bristles(&mut self, v_rel_mid: &[f64; 5], gamma: &[f64; 5], dt: f64);
}

impl ReedValveState {
    /// Exact closed-form Bernoulli-Poiseuille orifice volume velocity (C^1 across delta_p = 0):
    ///   u_f = sgn(dp) * (-R_v + sqrt(R_v^2 + 4 * R_b * |dp|)) / (2 * R_b)
    #[inline]
    pub fn orifice_flow(delta_p: f64, aperture_area: f64, h_eff: f64, width: f64, channel_len: f64) -> f64;
    /// Advances reed mechanics (1-DOF or 2-mode) + SAV curved-lay potential coupled to bore entrance.
    pub fn step_with_bore(&mut self, p_mouth: f64, bore: &mut LossyBore1D, dt: f64) -> f64;
}
```

---

## 3. Unified `CubeCL 0.11.4` GPU Kernel Architecture (Retiring `wgpu 26` + `fvk_sav.wgsl`)

`crates/amphion-gpu` drops `wgpu = "26"` and deletes `fvk_sav.wgsl` + `reference_stage1` completely. The entire workspace compiles **exactly one** GPU/compiler stack (`cubecl = "0.11.4"` $\to$ `wgpu 30.0.2` / `naga 30.0.2`) with `#![forbid(unsafe_code)]` and **zero hand-written shaders**.

### 3.1 Pre-Allocated Persistent Staging & Non-Redundant Audio-Thread Protocol

To eliminate BOTH `amphion-piano`'s per-block `tensor_f32()` allocations AND `amphion-gpu`'s 3× Stage-1 + 2× Stage-2 runtime waste:

```rust
/// Persistent pre-allocated CubeCL buffer ring (zero GPU or heap allocations during process_block).
pub struct GpuStagingRing {
    /// Pre-allocated device buffers overwritten in-place via CubeCL client staging/copy
    /// (capacity sized in `prepare(sr, max_block_frames, spec)`).
    pub core_q_dev: TensorHandle,        // pure SoA [max_frames * core_modes] (coalesced!)
    pub core_v_dev: TensorHandle,        // pure SoA [max_frames * core_modes] (coalesced!)
    pub drive_dev: TensorHandle,         // [max_frames * 4] (fv, fh, core_fdn_l, core_fdn_r)
    pub wg_audio_lr_dev: TensorHandle,   // [n_workgroups * max_frames * 2]
    /// Pre-allocated host-side f32 staging slices (zero Vec::new on audio thread).
    pub host_core_q: Box<[f32]>,
    pub host_core_v: Box<[f32]>,
    pub host_drive: Box<[f32]>,
    pub host_wg_out: Box<[f32]>,
}
```

**Execution Ownership Rule (Eliminating 3×/2× Redundancy)**:
- `AmphionSynth` holds **ONE** body engine handle: `enum BodyBackend { CpuSimd(Box<CpuBodyEngine>), CubeClGpu(Box<CubeClBodyCoProcessor>) }`.
- In `SyncGpu` mode (`--backend gpu` / offline CLI): GPU runs Stage 1 + FDN **once**; CPU body does **not** run.
- In `AsyncRealtimeGpu` mode (`--backend gpu-async` / VST3): A single lock-free `rtrb` worker thread runs the CubeCL kernel on double-buffered persistent buffers (avoiding synchronous `client.read_one()` tail-latency spikes observed at `p99.9 = 5.13–9.02 ms` under host contention in #16!); the audio thread polls non-blockingly and invokes a **lightweight CPU shadow fallback ONLY on a missed block deadline** (rather than unconditionally burning 2× CPU + 1× GPU on every single block!).

### 3.2 Kernel 1: Generalized `amphion_modal_body_fdn_kernel<F: Float>`

Generalizes `amphion-piano`'s proven `amphion_vibroacoustic_4096_kernel` to serve **ALL 10 instruments** without duplicating a single line of GPU code:

- **Compile-Time Specialization (`#[comptime]`)**:
  - `upper_modes: u32` (`3536` for ConcertPiano; `512`–`3584` for Cello/Guitar/Snare/Timpani/Gong/Marimba/Winds bodies)
  - `core_modes: u32` (`560` for ConcertPiano; `0`–`512` for instruments with CPU-coupled core modes)
  - `fdn_channels: u32` (`64` FWHT for ConcertPiano; `16` FWHT or `8` Givens DiffGFDN for chamber/drum bodies)
  - `mixer_kind: u32` (`0 = Fwht64`, `1 = Fwht16`, `2 = GivensDiffGfdn8`)
  - `frames: u32` (`128` for real-time VST3; `512` for streaming offline MIDI render)
  - `lossless: bool` (enables exact GPU Gate-2 lossless conservation verification)
- **Coalesced SoA Memory Layout (Zero Strided Warp Stalls)**:
  - `upper_q: [inst * upper_modes]`, `upper_p: [inst * upper_modes]` (100% coalesced 128-byte cache-line loads).
  - `upper_params`: 7 contiguous SoA planes `[7][upper_modes]` (`cs, sn, dc, bw_v, bw_h, rad_l, rad_r`) loaded **once per block** into registers (register-fused across all `frames`!).
  - `core_q`, `core_v`: split SoA `[frames][core_modes]` (replacing legacy stride-2 interleaved `core_qv` for 2× better L2 coalescing on RTX 2080 Ti!).
  - `fdn_buf`: `[inst * fdn_channels * fdn_stride]` (`fdn_stride = 4096` for ConcertPiano; `2048` for 8/16-ch FDN).
- **Occupancy & Verified Performance on RTX 2080 Ti (68 SMs)**:
  - **ConcertPiano**: `16 WGs × 256 threads = 4,096 modes` (1 instance: `< 0.5 ms` / 128f; 14 instances = `224 WGs = 57,344 modes`, 100% SM saturation: `< 2.667 ms` p99.9; `< 0.05 dB` parity vs `f64` CPU!).
  - **All Other 9 Instruments**: `4–16 WGs × 256 threads = 1,024–4,096` body/radiation/room modes (replacing legacy `fvk_sav.wgsl`'s 1 WG = 1.47% SM bottleneck with 4×–16× higher acoustic resolution AND lower latency!).

### 3.3 Kernel 2: `amphion_airy_fvk_shell_kernel<F: Float>` (Nonnegative Airy-Stress MD-SAV on GPU)

Register-fused CubeCL kernel implementing our **complete-square factored Airy-stress shallow-shell FvK + Hunt–Crossley mallet MD-SAV** breakthrough (#13 §3.4A & §4.3) for **Bronze Gong**, **Cymbal**, and high-mode **Nonlinear Membranes** (and sharing the exact same bilinear CSR contraction for the **Soares et al. 2025 2D complex-modal Blackstock Brass** GPU track!):

- **Workgroup Geometry**: `1 workgroup × 256 threads` per active nonlinear voice (`N_m = 256` flexural modes, `N_phi = 64` Airy stress modes; up to `4` workgroups = `1,024` modes for ultra-dense concert tam-tam).
- **On-Chip Shared Memory Budget (`~28 KiB` < `64 KiB/SM` on RTX 2080 Ti)**:
  - `sh_q[256]`, `sh_p[256]`, `sh_q_mid[256]`, `sh_p_mid[256]` (`4 KiB`)
  - `sh_eta[64]` (Airy stress amplitudes $\eta_p = \sum \Gamma_{pjk} q_j q_k + \sum \kappa_{pk} q_k$, `256 B`)
  - `sh_g_shell[256]`, `sh_g_mallet[256]` (partitioned SAV gradients $M = 2$, `2 KiB`)
  - `sh_red[256]` (`vec4<f32>` parallel tree-reduction buffer for $2\times 2$ Woodbury dot-products + stereo audio sum, `4 KiB`)
  - `sh_mallet_sav[16]` (scalar mallet state $z_H, v_H$, $r_{\text{shell}}, r_{\text{mallet}}$, $2\times 2$ Woodbury inverse $\gamma$, `64 B`)
- **Persistent Block Loop (`for step in 0..substeps`, e.g. 256 substeps = 128 frames @ 96 kHz)**:
  1. **Airy Contraction (`tid < 64` or 4 threads/Airy mode)**: Reads sparse axisymmetric CSR `(col_j, col_k, gamma_val)` (only ~10 nonzeros per mode thanks to $m_p = |m_j \pm m_k|$!) and computes $\eta_p(\mathbf{q}^*)$ and $V_{\text{shell}} = \frac{1}{4}\sum_p \mu_p \eta_p^2 \ge 0$.
  2. **SAV Gradient Scatter (`tid < 256`)**: Computes exact $g_{\text{shell},i}^* = \frac{1}{\sqrt{2(V_{\text{shell}}+C_0)}}\sum_p \mu_p \eta_p(\sum_j \Gamma_{pij} q_j^* + \frac{1}{2}\kappa_{pi})$ plus Risse–Hélie–Bilbao drift regulator $g_{\text{mod},i}$.
  3. **Partitioned Rank-2 Woodbury Solve (Zero Newton Loops!)**: Each thread $i$ computes its decoupled $2\times 2$ Cayley predictor $y_{0,i} = A_{0,i}^{-1} b_i$ and $W_{i,0..2} = A_{0,i}^{-1} U_{i,0..2}$ in registers; one 256-thread shared-memory tree reduction builds the $2\times 2$ SPD matrix $I_2 + U^\top Q W$ and RHS $U^\top Q y_0$; `tid == 0` inverts the $2\times 2$ matrix in closed form; all threads scatter $v_i = y_{0,i} - W_i \gamma$ and reflect $x_i^{n+1} = 2 v_i - x_i^n$.
  4. **Passive r-SAV Clamp & Stereo Output**: `tid == 0` applies closed-form scalar r-SAV clamp within dissipated energy budget and writes stereo frame `[out_l, out_r]` into `wg_audio_lr`.
- **Target Latency**: **`0.35–0.70 ms` per 128-frame block** on RTX 2080 Ti (zero global VRAM round-trips during the 256 substeps!), replacing `gong.rs`'s `1,324 ms/3s` scalar `sin_cos`/`exp` bottleneck with genuine 256-mode nonlinear FvK wave-turbulence physics!

---

## 4. Target Directory & File Naming Blueprint, Complexity Budgets & Wave-2 Ownership

The current repository (`45b3852`) grew as an early exploration without a unified architecture—producing a 6,207-LOC monolith (`sota_piano.rs` with `from_spec` at 1,644 lines / CC ~157 and `step_coupled_core_frame` at 971 lines / CC ~173), marketing/version-polluted names (`sota_piano.rs`, `AmphionMitPiano`, `v6`/`v7`/`v8`), a misnamed shader (`fvk_sav.wgsl`), a disconnected `crates/amphion-piano` binary island, and ~2,300 LOC of hand-rolled JSON/MIDI/WAV/eigensolver duplication.

Wave 2 replaces this with a **first-principles, Hornbostel–Sachs-aligned module hierarchy** where every file has one clear physical or engineering responsibility, idiomatic domain naming, and strict size/complexity ceilings.

### 4.1 First-Principles Target Directory & File Naming Blueprint

```text
amphion/
├── Cargo.toml                           # Single Rust 2024 workspace; 5 crates (retires crates/amphion-piano!)
├── data/
│   └── presets/
│       ├── piano_yamaha_c5_canonical.json   # Relocated 233b249 c=0 156-dim BPTT spec (tables preserved verbatim)
│       └── piano_yamaha_c5_si.json          # Relocated Yamaha C5 SI physical spec (serde JSON)
└── crates/
    ├── amphion-core/                    # #![forbid(unsafe_code)], #![deny(missing_docs)], Rust 2024
    │   └── src/
    │       ├── lib.rs                   (~120 LOC)  Public facade & re-exports
    │       ├── abi.rs                   (~140 LOC)  Archetype (0..=9), PatchState, BlockTelemetryFrame, PhysicsProbe, schema
    │       ├── params.rs                (~220 LOC)  Frozen 12 MacroParams, FNV-1a param_id, PARAM_METADATA
    │       ├── synth.rs                 (~280 LOC)  AmphionSynth (boxed state < 256 B stack, zero-alloc RT lifecycle)
    │       ├── math/                                Pure zero-upward-dependency numerical kernels
    │       │   ├── mod.rs               (~30 LOC)
    │       │   ├── eigen.rs             (~200 LOC)  Cholesky, triangular inverse, Householder tred2 + implicit QL tql2
    │       │   ├── geometry.rs          (~120 LOC)  Circular Bessel roots, C^infty rim profile, axisymmetric selection rules
    │       │   └── simd.rs              (~180 LOC)  Adaptive fearless_simd (f64x4/f64x8, f32x8/f32x16) modal primitives
    │       ├── phs/                                 Closed 4-primitive Port-Hamiltonian narrow waist (0 Archetype refs!)
    │       │   ├── mod.rs               (~140 LOC)  PassiveSubsystem, EnergyLedger, ModalDiscretization, MAX_SCHUR_PORTS
    │       │   ├── modal_bank.rs        (~380 LOC)  ModalBank, ModalAccess, QuarticStretching, CSR FactoredAiryShell, r-SAV
    │       │   ├── waveguide.rs         (~420 LOC)  LossyBore1D (Kd=5 + toneholes), NonlinearEulerHorn1D (MUSCL + valves), LevineSchwingerPort
    │       │   ├── cavity_fdn.rs        (~320 LOC)  UnitaryFdnBank (Fwht64/Fwht16/GivensDiffGfdn8), HelmholtzCavityPort
    │       │   ├── junction.rs          (~220 LOC)  DiracJunction, SchurPortWorkspace (P<=16), cayley_2way, givens_2way, pneumatic port
    │       │   └── exciter/                         Cohesive per-mechanism boundary exciters
    │       │       ├── mod.rs           (~90 LOC)   PortExciter enum, van Walstijn unilateral contact guard
    │       │       ├── impact.rs        (~340 LOC)  HammerAction2Dof (7-pt C2 Itoh-Abe), MalletContactSav, UnilateralBarrierBedSav, PluckExciter
    │       │       ├── friction.rs      (~220 LOC)  ElastoPlasticBowRibbon (3-pt finite ribbon, Theorem 2 passive bound)
    │       │       └── aero_valve.rs    (~340 LOC)  ReedValve (Bernoulli-Poiseuille + SAV lay), JetVortexValve, LipValve2Dof
    │       └── instruments/                         Declarative Hornbostel-Sachs instrument recipes (every file <= 500 LOC!)
    │           ├── mod.rs               (~110 LOC)  Instrument trait & InstrumentFactory
    │           ├── keyboard/
    │           │   ├── mod.rs           (~40 LOC)
    │           │   ├── piano.rs         (~480 LOC)  ConcertPiano orchestrator (88-key, pedals, macro identity mapping -> 233b249)
    │           │   ├── piano_spec.rs    (~360 LOC)  serde PianoPhysicalSpec & CanonicalDiscreteSpec + continuous prepare(sr)
    │           │   ├── soundboard_fem.rs(~480 LOC)  2D Mindlin-Reissner curved-bight ribbed plate assembly & Patch-Sinc Rayleigh
    │           │   └── string_scale.rs  (~420 LOC)  88-key trichord scale, Railsback, duplex/sympathetic harp, longitudinal precursors
    │           ├── chordophones/
    │           │   ├── mod.rs           (~20 LOC)
    │           │   ├── cello.rs         (~280 LOC)  BowedCello (2-pol + torsion, 3-pt EP bow, bridge-hill + 384-mode corpus + A0)
    │           │   └── guitar.rs        (~290 LOC)  ClassicalGuitar (6x 2-pol drift-reg SAV, pluck, fret-buzz, top/back + A0/T1)
    │           ├── aerophones/
    │           │   ├── mod.rs           (~20 LOC)
    │           │   ├── clarinet.rs      (~260 LOC)  Clarinet (Kd=5 bore + 16 Lefebvre-Scavone toneholes + BP-SAV reed)
    │           │   ├── flute.rs         (~240 LOC)  ConcertFlute (parabolic headjoint + 15 toneholes + Verge/Auvray jet-vortex)
    │           │   └── trumpet.rs       (~290 LOC)  Trumpet (MUSCL Euler-Webster horn + 3 Harrison piston valves + 2-DOF SAV lip)
    │           ├── membranophones/
    │           │   ├── mod.rs           (~20 LOC)
    │           │   ├── snare.rs         (~270 LOC)  SnareDrum (batter <-> 16-mode cavity <-> resonant head + Berger + 16-pt SAV wires)
    │           │   └── timpani.rs       (~240 LOC)  Timpani (kettle added-mass M_air + cavity 1:1.5:2:2.5 + pedal T0(t) + mallet)
    │           └── idiophones/
    │               ├── mod.rs           (~20 LOC)
    │               ├── gong.rs          (~270 LOC)  BronzeGong (CSR complete-square Airy-stress FvK 256-mode + beater + CubeCL)
    │               └── marimba.rs       (~240 LOC)  Marimba (undercut Timoshenko 1:4:10 bar <-> Dirac quarter-wave resonator)
    │
    ├── amphion-gpu/                     # #![forbid(unsafe_code)], Rust 2024, cubecl 0.11.4 ONLY (0 .wgsl files!)
    │   └── src/
    │       ├── lib.rs                   (~100 LOC)  Public GPU runtime exports & Vulkan/Metal/DX12 adapter selection
    │       ├── staging.rs               (~220 LOC)  GpuStagingRing (double-buffered persistent host/device SoA staging)
    │       ├── modal_body_kernel.rs     (~300 LOC)  #[cube(launch)] amphion_modal_body_fdn_kernel (256..64K modes + FWHT/Givens)
    │       ├── airy_fvk_kernel.rs       (~300 LOC)  #[cube(launch)] amphion_airy_fvk_shell_kernel (256..1024 FvK + Blackstock)
    │       └── coprocessor.rs           (~240 LOC)  CubeClBodyCoProcessor (sync offline + lock-free rtrb async RT + lazy shadow)
    │
    ├── amphion-eval/                    # #![forbid(unsafe_code)], Rust 2024
    │   └── src/
    │       ├── lib.rs                   (~60 LOC)   Public evaluation, oracle, and calibration exports
    │       ├── metrics.rs               (~420 LOC)  MR-STFT, 24-band ERB MAE, 10-band SMD Welch, chroma/pitch, onsets, artifacts
    │       ├── oracle.rs                (~380 LOC)  Universal 8-Gate Physics & Acoustic Acceptance Oracle (G1..G8)
    │       ├── cma_es.rs                (~280 LOC)  Hansen (mu/mu_w, lambda)-CMA-ES + SplitMix64 RNG
    │       └── bptt.rs                  (~480 LOC)  Reverse-mode BPTT Adam + central FD verifier (reusing ModalBank/UnitaryFdnBank)
    │
    ├── amphion-cli/                     # #![forbid(unsafe_code)], Rust 2024 (single midly + hound + ebur128 authority)
    │   └── src/
    │       ├── main.rs                  (~220 LOC)  clap CLI: schema, render, render-midi, analyze, evaluate, calibrate, verify-gpu
    │       ├── midi.rs                  (~220 LOC)  midly SMF parser, GM routing, block synthesis runner
    │       └── wav.rs                   (~160 LOC)  hound 16/24/32-bit PCM/float WAV I/O + BS.1770-4 conditioning
    │
    └── amphion-vst3/                    # #![forbid(unsafe_code)], Rust 2024
        └── src/
            ├── lib.rs                   (~310 LOC)  Thin nih-plug VST3/CLAP adapter (frozen IDs, 12 macros, Archetype 0..=9)
            └── bundle.rs                (~45 LOC)   Linux/macOS/Windows .vst3 bundle packager
```

### 4.2 Naming Hygiene & Hard Size / Complexity Budgets (Wave-2 CI Policy)

| Governance Metric | Status Quo (`45b3852`) | Wave-2 Target | Hard Ceiling (CI / Review Reject) |
| :--- | :---: | :---: | :---: |
| **Max Rust file length (`src/`)** | 6,207 LOC (`sota_piano.rs`) | **≤ 500 LOC** | **700 LOC** (8.8× smaller than legacy monolith) |
| **Max function length (`src/`)** | 1,644 lines (`from_spec`) | **≤ 80 lines** | **150 lines** (>10× smaller; decompose by physical stage) |
| **Max Cyclomatic Complexity (`CC`)** | ~173 (`step_coupled_core_frame`) | **≤ 10** (per `software-design-philosophy`) | **≤ 20** (for numerical/GPU kernels only) |
| **New declarative instrument recipe LOC** | 6,207 LOC (piano) / 212–293 LOC (1-way toys) | **240–300 LOC** (full multiphysics!) | **350 LOC** (except Piano's 4 decomposed FEM/scale modules) |
| **Banned filename / type tokens** | `sota_piano`, `AmphionMitPiano`, `fvk_sav.wgsl`, `v6`/`v7`/`v8` | **0 occurrences** | Strict ban on marketing (`sota_*`), license (`Mit*`), versioned (`_v7`), or misleading (`fvk_sav.wgsl`) names |
| **Compiler, Lint & Safety Hygiene** | 31 clippy lints in `piano`; missing `forbid(unsafe)` in `core`/`cli`; 2 MiB `SIGABRT` | **0 warnings, 100% `forbid(unsafe_code)`** | `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --check`, default-stack `cargo test --workspace` |

### 4.3 Disjoint Wave-2 File Ownership Map for Parallel Coding

Every Wave-2 coding agent receives **strictly non-overlapping file paths** so parallel execution never causes merge conflicts:

| Wave-2 Owner Role | Exclusive File Ownership | Deliverables & Dependencies |
| :--- | :--- | :--- |
| **`phs-core`** (Substrate Author) | `crates/amphion-core/src/{lib,abi,params,synth}.rs`<br>`crates/amphion-core/src/math/**`<br>`crates/amphion-core/src/phs/**`<br>`crates/amphion-core/src/instruments/mod.rs` | `#![forbid(unsafe_code)]`; 4 narrow-waist primitives + adaptive `fearless_simd` + boxed `< 256 B`-stack `AmphionSynth` + unified `eigen.rs`/`geometry.rs` + frozen 12-macro ABI (`Archetype 0..=9`). **Lands first (Slice 2A)**. |
| **`gpu-cubecl`** (GPU Engine Author) | `crates/amphion-gpu/**` | Retires `wgpu 26` + `fvk_sav.wgsl` completely; implements `CubeCL 0.11.4` `modal_body_kernel.rs`, `airy_fvk_kernel.rs`, `staging.rs` (zero per-block alloc), and non-redundant `coprocessor.rs`. |
| **`piano-migrator`** (Piano Invariant Steward) | `crates/amphion-core/src/instruments/keyboard/**`<br>`data/presets/piano_yamaha_c5_*.json` | Decomposes `sota_piano.rs` (6,207 LOC $\to$ 4 cohesive `<= 480 LOC` files: `piano.rs`, `piano_spec.rs`, `soundboard_fem.rs`, `string_scale.rs`) using `ModalBank` + `UnitaryFdnBank` + `DiracJunction::cayley_2way` + `serde`; adds continuous `prepare(sr)` (bit-exact @ 48 kHz); retires legacy 64-mode piano & `crates/amphion-piano`. |
| **`strings-author`** (Chordophones Author) | `crates/amphion-core/src/instruments/chordophones/**` | Declarative SOTA `cello.rs` (`~280 LOC`) & `guitar.rs` (`~290 LOC`) assembling `ModalBank`, `HelmholtzCavityPort`, `DiracJunction`, `ElastoPlasticBowRibbon`, `PluckExciter`, `UnilateralBarrierBedSav`. |
| **`winds-author`** (Aerophones Author) | `crates/amphion-core/src/instruments/aerophones/**` | Declarative SOTA `clarinet.rs` (`~260 LOC`), `flute.rs` (`~240 LOC`), & `trumpet.rs` (`~290 LOC`) assembling `LossyBore1D`, `NonlinearEulerHorn1D`, `ReedValve`, `JetVortexValve`, `LipValve2Dof`. |
| **`perc-author`** (Membranophones & Idiophones Author) | `crates/amphion-core/src/instruments/membranophones/**`<br>`crates/amphion-core/src/instruments/idiophones/**` | Declarative SOTA `snare.rs` (`~270 LOC`), `timpani.rs` (`~240 LOC`), `gong.rs` (`~270 LOC`), & `marimba.rs` (`~240 LOC`) assembling `ModalBank`, `FactoredAiryShell`, `Waveguide1D`, `MalletContactSav`, `UnilateralBarrierBedSav`. |
| **`eval-cli-vst3`** (Eval, CLI & Plugin Author) | `crates/amphion-eval/**`<br>`crates/amphion-cli/**`<br>`crates/amphion-vst3/**` | Unified `amphion-eval` (8-Gate Universal Physics Oracle + CMA-ES/BPTT + acoustic metrics); restores `amphion analyze` & `amphion evaluate` + adds `calibrate`/`verify-gpu`; updates `amphion-vst3` (`Archetype 0..=9`, frozen VST3/CLAP IDs & 12 ParamIDs). |

### 4.4 Frozen ABI & `ConcertPiano 233b249` Preservation Plan

1. **Frozen VST3 / CLAP & Macro ABI**:
   - `VST3_CLASS_ID = *b"AMPHIONVST3\0\0\0\0\x01"`, `CLAP_ID = "org.amphion.instrument"`, all 12 FNV-1a `ParamID` hashes (`0x777f_4959`..`0xe4e4_d97d`) and `ARCHETYPE_PARAM_ID = 0x2daf_b56d` remain **bit-for-bit identical**.
   - `Archetype` preserves discriminants `0..=3` (`ConcertPiano = 0`, `BowedCello = 1`, `BronzeGong = 2`, `SnareMembrane = 3`) and appends `ClassicalGuitar = 4`, `Clarinet = 5`, `ConcertFlute = 6`, `Trumpet = 7`, `Timpani = 8`, `Marimba = 9`.
   - `PatchState` canonical JSON keys (`archetype`, `params.*`) stay 100% backward compatible.
2. **Exact `ConcertPiano 233b249` Bit/Spectral Parity Strategy**:
   - `data/presets/piano_yamaha_c5_canonical.json` (`post_eq_bypass = true`, `exported_nuisance_c = [0.0; 12]`, 10-dim Stage-1 + 156-dim Stage-2 BPTT) serves as the default preset for `Archetype::ConcertPiano`.
   - **Identity Macro Mapping**: When all 11 normalized macros sit at default `0.5` (and `perf_damping_pedal = 0.0`), every macro scale factor equals **exact `1.0`** (zero perturbation to the calibrated `233b249` spec!). Moving macros smoothly modulates SI scales (`exciter_hardness` $\to$ felt stiffness/C2 depth, `resonator_decay_time` $\to$ string/board loss scale, `body_mic_distance` $\to$ FDN wet/dry & Rayleigh distance, `perf_damping_pedal` $\to$ continuous half-pedaling damper gap).
   - **Sample-Rate Adaptation**: At `sr == 48_000.0`, `ConcertPiano` loads the exact `233b249` `RationalCayley` & `FDN_DELAY_SAMPLES` tables verbatim (reproducing `4.20 dB` SMD MAE and `12.4737` held-out loss identically!). At any non-48 kHz DAW rate (`44.1`, `47.952`, `96 kHz`), `prepare(sr)` extracts continuous `gamma = -ln(proto_decay) * 48000`, `delay_s = fdn_lens / 48000`, `rt60 = -ln(1000) * delay_s / ln(fdn_gain)` and re-discretizes exact passive tables at `sr`.
   - **Retirement of Legacy Piano & Standalone `amphion-piano`**: Once `amphion render-midi --archetype concert_piano`, `amphion verify-gpu`, and `cargo test --workspace` pass all 8 oracle gates + 4-piece SMD `<= 4.20 dB` MAE + `assert_no_alloc` VST3 tests, delete legacy 64-mode piano code and `crates/amphion-piano` (removing dual `wgpu 26`/`30`, all 31 clippy lints, and `sota_piano.rs` permanently).

### 4.5 Concrete LOC Budget (Dramatic Reduction While 2.5× Expanding Instrument Roster)

| Component | Current (`45b3852`) Src LOC | Target Unified Src LOC | Max File LOC | Delta & Architectural Cause |
| :--- | ---: | ---: | :---: | :--- |
| `amphion-core::{math,phs}` (4 narrow-waist primitives + adaptive SIMD + linear algebra) | 0 (scattered) | ~2,650 (13 files) | 420 | Replaces 7 modal loops, 7 FDN loops, 8 inline Cayley ports, 2 eigensolvers, `bow`/`gong`/`snare` ad-hoc solvers |
| `amphion-core::{lib,abi,params,synth,instruments/mod}` | 1,719 | ~870 (5 files) | 280 | Retires legacy 64-mode piano, fat punned `Voice`, and `GpuUploadFrame`/`GpuReadbackFrame` 256-mode ABI |
| `instruments/keyboard/` (`piano`, `piano_spec`, `soundboard_fem`, `string_scale`) | 6,785 (`sota_piano.rs` + `spec.rs`) | ~1,780 (5 files) | 480 | Retires 1,415 LOC hand-written JSON, 131 LOC custom MIDI/WAV, 581 LOC dead code, duplicate ZOH/FWHT/Cayley loops |
| Other 9 Instruments (`cello`, `guitar`, `clarinet`, `flute`, `trumpet`, `snare`, `timpani`, `gong`, `marimba`) | 749 (3 prototypes) | ~2,440 (13 files, `~260 LOC/inst`) | 290 | **< 300 LOC per declarative multiphysics recipe** assembling shared PHS primitives! |
| `amphion-gpu` (Unified `CubeCL 0.11.4` kernels + `staging` + `coprocessor`) | 903 + 1,569 (`piano/main.rs`) = 2,472 | ~1,160 (5 files) | 300 | Retires `wgpu 26`, `fvk_sav.wgsl`, `reference_stage1`, and duplicated provenance/CLI boilerplate |
| `amphion-eval` (8-Gate Universal Oracle + CMA-ES/BPTT + acoustic metrics) | 2,848 (`calibrator` + `oracle`) | ~1,620 (5 files) | 480 | Deduplicates 4 redundant `forward_*`/`simulate_*` loops onto `ModalBank` + restores unified `analyze`/`evaluate` metrics |
| `amphion-cli` + `amphion-vst3` | 770 | ~955 (5 files) | 310 | Restores `analyze`/`evaluate`/`calibrate`/`verify-gpu` CLI subcommands + extends VST3 `Archetype` enum (`0..=9`) |
| **TOTAL WORKSPACE `src/` (Rust+WGSL)** | **15,994** (4 instruments + isolated piano) | **~11,475** (**10 SOTA instruments, 5 families**) | **480** (vs **6,207**!) | **−4,519 LOC (−28.3% absolute reduction while 2.5× expanding instrument count; 12.9× smaller max file size!)** |

---

## 5. Unified Discrete Energy-Balance Theorem & Universal 8-Gate Physics Oracle

### 5.1 Unified `PLIM-SAV-PH` Discrete Energy-Balance Theorem

Let $z^n = [x_{\text{modal}}^n;\; x_{\text{fluid}}^n;\; x_{\text{diff}}^n;\; x_{\text{val/mal}}^n;\; r^n;\; z_{\text{bristle}}^n]$ denote the complete canonical multiphysics state across all active primitives in an instrument graph, with strictly positive-definite quadratic discrete energy:
$$\mathcal{E}^n = \underbrace{\frac{1}{2}(x_{\text{modal}}^n)^\top Q_m x_{\text{modal}}^n}_{\text{ModalBank}} + \underbrace{\frac{1}{2}(x_{\text{fluid}}^n)^\top Q_f x_{\text{fluid}}^n + \frac{1}{2}\|x_{\text{diff}}^n\|_2^2}_{\text{Waveguide1D (Bore/Horn/FDN/Cavity)}} + \underbrace{\frac{1}{2}\sum_{m=1}^{M} (r_m^n)^2}_{\text{Partitioned MD-SAV}} + \underbrace{\frac{1}{2}\sum_{j=1}^{K_b} \sigma_{0,j} (z_{\text{bristle},j}^n)^2}_{\text{Elasto-Plastic Bow Ribbon}}.$$

**Theorem (Universal Multi-Domain Passivity & Exact Discrete Power Balance).**
*Advance one step $\Delta t = k > 0$ using:*
1. *Exact orthogonal linear transport (Prewarped/Rational Cayley `ModalBank`, staggered/unitary `Waveguide1D`, `FdnBank`),*
2. *Simultaneous $P \times P$ Schur-complement `DiracJunction` + Partitioned MD-SAV with Risse–Hélie–Bilbao (`DAFx25`) skew-symmetric drift regulation $g_m = g_{\text{std},m} + g_{\text{mod},m}$ and van Walstijn (`JSV 2024`) unilateral non-negative contact-force guard,*
3. *Theorem-2 guaranteed-passive Elasto-Plastic bow bristle bound $\sigma_{1,j}^* = \min(\sigma_{1,0}, 4\sigma_{0,j}/(\gamma_j^* + \varepsilon))$,*
4. *Passive diffusive viscothermal / radiation / Hunt–Crossley / vortex-shedding dissipation $R^* \succeq 0$, and*
5. *Closed-form Russo (`POMA 2025`) Relaxation-SAV (r-SAV) clamping $\frac{1}{2}(\tilde{r}_m^{n+1})^2 - \frac{1}{2}(r_m^{n+1})^2 \le \theta_m k\,\mathcal{D}^n$ ($\sum \theta_m \le 1$).*

*Then for EVERY $\Delta t > 0$ and EVERY valid predictor state $z^*$:*
1. *The Schur port matrix $(I_P - \frac{k}{2} Y_{\text{port}} K(z^*))$ is **unconditionally nonsingular** (zero Newton iterations, bounded $O(N/W + P^3)$ runtime).*
2. *The total discrete energy satisfies:*
   $$\frac{\mathcal{E}^{n+1} - \mathcal{E}^n}{k} = -\mathcal{D}_{\text{phys}}^n + \mathcal{P}_{\text{ext}}^{n+1/2}, \qquad \mathcal{D}_{\text{phys}}^n \ge 0.$$
   *Consequently:*
   - *For **lossless audit mode** ($R^* = 0$, $u_{\text{ext}} = 0$, $\xi_m = 1$): $\mathcal{E}^{n+1} \equiv \mathcal{E}^n$ **to machine precision** ($< 10^{-11}$ over 12,800 steps in `f64`).*
   - *For **unforced passive struck/plucked instruments** (Piano, Guitar, Snare, Timpani, Gong, Marimba): $\mathcal{E}^{n+1} \le \mathcal{E}^n$ **monotonically at every single discrete step**.*
   - *For **self-sustained bowed/wind instruments** (Cello, Clarinet, Flute, Trumpet): stored energy growth is strictly bounded by physical bow/breath mechanical-pneumatic power $\mathcal{P}_{\text{ext}}^{n+1/2}$, preventing numerical blowup at any control extreme.* $\blacksquare$

### 5.2 Universal 8-Gate Physics & Acoustic Acceptance Oracle (`amphion-eval::oracle`)

Generalizes `amphion-piano/src/oracle.rs` (7 gates) into a **universal, non-hardcoded 8-Gate CI Oracle** enforced automatically across **ALL 10 instruments**:

| Gate | Name | Exact Quantitative Criterion | Applicability |
| :---: | :--- | :--- | :--- |
| **G1** | **Parameter Passivity & `f64 ↔ f32` Sync** | All modal decays $d_m \in (0,1)$, FDN gains $g_c \in (0,1)$, unitary mixers $\|\|S\|\|_2 = 1 \pm 10^{-10}$, viscothermal poles $\omega_m > 0$, `f64 ↔ gpu_f32` table sync max error $\le 5 \times 10^{-6}$. | All 10 instruments |
| **G2** | **Lossless Coupled Conservation** | With `set_lossless_audit(true)` & $u_{\text{ext}} = 0$, relative discrete Hamiltonian drift $\|\mathcal{E}^N - \mathcal{E}^0\| / \mathcal{E}^0 < 10^{-11}$ (`f64`) across contact + free vibration + SAV + Dirac ports + cavities + FDN over 12,800 steps (and `< 1e-4` in `f32` CubeCL). | All 10 instruments |
| **G3** | **Per-Step Dissipative Passivity / Power Balance** | Unforced instruments: $(\mathcal{E}^{n+1}-\mathcal{E}^n)/\mathcal{E}^0 \le 10^{-11}$ at **every single step** (zero subsampling). Self-sustained instruments (Cello, Clarinet, Flute, Trumpet): exact power balance residual $\|\Delta\mathcal{E}^n + k\mathcal{D}^n - k\mathcal{P}_{\text{ext}}^n\| / \mathcal{E}_{\text{ref}} \le 10^{-11}$ (`f64`). | All 10 instruments |
| **G4** | **Clean-Room Purity & Zero Post-EQ** | `#![forbid(unsafe_code)]` on every crate, **0** hand-written `.wgsl`/`.cu`/`.spv`, **0** embedded audio samples, `post_eq_bypass == true`, `exported_nuisance_c == [0.0; 12]` (`L2 == 0.0`). | Whole workspace |
| **G5** | **Cross-Backend CPU `f64` ↔ CubeCL `f32` Parity** | 16-band early & sustain spectral MAE `< 0.05 dB` between `f64` CPU reference and `f32` CubeCL GPU across 9,600 frames (75 × 128f blocks) on RTX 2080 Ti (and Intel/fallback adapter). | All GPU-accelerated instruments |
| **G6** | **Real-Time Audio-Thread & Sample-Rate Contract** | `assert_no_alloc` passes on `process_block`, `note_on/off`, `set_macro_param`, `reset`; 128-frame latency `p99.9 < 2.6667 ms` @ 48 kHz (incl. 14-instance 57,344-mode piano stress); finite audible output & exact pitch invariance at `44.1`, `47.952`, `48`, `96 kHz`; exact block-partition invariance. | All 10 instruments + VST3 |
| **G7** | **Family-Specific Physical & Acoustic Envelope Invariants** | **Piano**: C3 attack $\le 30.0\text{ ms}$, 700 ms drop $\in [7.5, 24.5]\text{ dB}$, Mindlin eigenresidual $< 10^{-10}$, M-orthonormality $< 10^{-13}$.<br>**Cello**: Helmholtz sustain $\ge 0.85\times$ attack, stick-duty $\in [0.15, 0.88]$, $\sum H_{2..6}/H_1 \ge 0.18$, DC $< -60\text{ dBFS}$, pitch $< 10\text{ cents}$.<br>**Guitar**: Dual-pol beating + $A_0/T_1$ split cavity mobility + velocity-triggered fret buzz.<br>**Clarinet**: Odd-harmonic dominance ($H_3 > H_2$) in chalumeau + 12th register overblow.<br>**Flute**: Clean 1st/2nd octave overblow + bounded breath-to-harmonic ratio.<br>**Trumpet**: Dynamic brassiness (spectral centroid rises monotonically from *pp* to *ff* via shock steepening) + harmonic series lock.<br>**Snare**: Broadband wire share $\ge 0.18$ (1.2–8.5 kHz), 300 ms decay $\ge 24\text{ dB}$, verified dual-head cavity transfer.<br>**Timpani**: Kettle-shifted modal pitch ratios within $\pm 30\text{ cents}$ of $1 : 1.5 : 2 : 2.5$ + pedal pitch glide.<br>**Gong**: NoteOff free-ring retention $\ge 95\%$ + delayed *ff* nonlinear FvK bloom (`bloom_hi > 1.2 * early_hi`) + initial softening pitch drop.<br>**Marimba**: Undercut Timoshenko ratios $1 : 4 : 10$ ($\pm 15\text{ cents}$) + coupled resonator decay transfer. | Per instrument family (with explicit negative violating-case tests!) |
| **G8** | **Master Recording & SOTA Benchmark Gate** | **ConcertPiano**: 4-piece 65s SMD 10-band MAE `<= 4.20 dB` (vs Unsampled `5.64 dB`), unseen 5-note held-out loss `<= 12.4737` (`c=0`).<br>**All Other 9 Instruments**: Evaluated via shared `benchmarks/eval_acoustics.py` & `amphion analyze` against real solo `master.wav` + canonical Open-Source Engineering SOTA & Academic SOTA baselines (MR-STFT, 24-band ERB MAE, chroma/pitch cent error, onset recall, RTF) **plus mandatory direct auditory verification**. | All 10 instruments |

---

## 6. Execution Sequence for Wave 2 (Dependency-Ordered Complete Slices)

1. **Slice 2A (`phs-core` + `gpu-cubecl` foundation)**: Land `amphion-core::phs` (4 primitives + adaptive `fearless_simd` + boxed `< 256 B`-stack `AmphionSynth` fixing the 2 MiB `SIGABRT` stack overflow + `Archetype 0..=9`) and unified `amphion-gpu` (`CubeCL 0.11.4` `amphion_modal_body_fdn_kernel` + `amphion_airy_fvk_shell_kernel` + double-buffered `GpuStagingRing`; retire `wgpu 26` + `fvk_sav.wgsl`). Verify `Cargo.lock` has only **one** `wgpu 30.0.2` stack, `cargo clippy --workspace --all-targets -- -D warnings` passes with 0 warnings, and default-stack `cargo test --workspace` is green without `RUST_MIN_STACK`.
2. **Slice 2B (`piano-migrator` — Zero-Regression Anchor)**: Migrate `233b249` `ConcertPiano` onto `phs` + `amphion-gpu` behind `Archetype::ConcertPiano`; verify **all G1–G8 piano invariants** (`4.20 dB` SMD MAE, `12.4737` held-out loss, `< 1e-11` Hamiltonian drift, `< 0.05 dB` parity, `< 2.667 ms` 128f latency, VST3 `assert_no_alloc`); retire legacy 64-mode piano and standalone `crates/amphion-piano`.
3. **Slice 2C (Parallel 4-Family SOTA Wave)**: In parallel on disjoint files, `strings-author` (`cello`, `guitar`), `winds-author` (`clarinet`, `flute`, `trumpet`), `perc-author` (`snare`, `timpani`, `gong`, `marimba`), and `eval-cli-vst3` (`amphion-eval`, restored `amphion analyze`/`evaluate`/`verify-gpu`, updated `amphion-vst3`) land complete declarative recipes passing G1–G8 + direct listening reviews against real masters and SOTA baselines.
