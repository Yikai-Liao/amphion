# Amphion Narrow-Waist Primitives: Formal Proofs, Error Bounds & Verification Traceability

> **Scope**: Formal mathematical derivations, truncation/dispersion/rounding error bounds, discrete Lyapunov passivity proofs, prior-art attribution, and 1-to-1 verification traceability for Layer 1 (`crates/amphion-core/src/math/`) and Layer 2 (`crates/amphion-core/src/phs/`) of Amphion's closed 4-primitive `PLIM-SAV-PH` narrow waist.
>
> **Enforcement**: `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, zero `Archetype` coupling inside `math/` and `phs/`, zero heap allocation on all audio-rate step functions (`assert_no_alloc`), and default 2 MiB stack safety (`size_of::<AmphionSynth>() == 8 B`).

---

## 1. Layer 1 (`math/`): Numerical Kernels & Rounding Bounds

### 1.1 Symmetric Generalized Eigensolver (`math/eigen.rs`)

Given real symmetric matrices $K = K^\top$ and $M = M^\top \succ 0$ of order $N$, `solve_generalized_symmetric_eigen` solves $K V = M V \Lambda$ via:
1. Lower-triangular Cholesky factorization $M = L L^\top$ (`cholesky_lower`),
2. Forward substitution for $L^{-1}$ (`invert_lower_triangular`),
3. Congruence reduction to standard symmetric form $C = L^{-1} K L^{-\top}$,
4. Householder tridiagonalization $C = Q T Q^\top$ (`tred2`) followed by implicit Wilkinson-shift QL diagonalization $T = U \Lambda U^\top$ (`tql2`),
5. Back-transformation $V = L^{-\top} (Q U)$.

**Error Bound (Parlett 1998; Golub & Van Loan §8.7)**: In IEEE-754 binary64 ($\varepsilon_{\text{mach}} = 2^{-52} \approx 2.22 \times 10^{-16}$), orthogonal Householder/QL similarity transformations are backward-stable with normwise residual and $M$-orthonormality defect bounded by:
$$\frac{\|K V - M V \Lambda\|_F}{\|K\|_F \|V\|_F} \le c_1 N \varepsilon_{\text{mach}}, \qquad \|V^\top M V - I_N\|_F \le c_2 N \kappa_2(L) \varepsilon_{\text{mach}}$$
with $c_1, c_2 \sim O(10)$. For well-conditioned mass matrices ($\kappa_2(M) \lesssim 10^2$) at $N = 16$, our strict acceptance envelope is $50 N \varepsilon_{\text{mach}} = 1.776 \times 10^{-13}$; **measured**: backward residual $2.785 \times 10^{-16}$, $M$-orthonormality $1.998 \times 10^{-15}$ (640× tighter than bound).

### 1.2 Integer-Order Bessel $J_m(x)$ and Circular Mode Roots (`math/geometry.rs`)

`bessel_j(order, x)` evaluates $J_m(x)$ with three complementary regimes chosen to avoid alternating-series cancellation and upward-recurrence instability:
- $0 \le x \le 8$: direct power series (max intermediate term $< 4^4/4! \approx 10.7$, losing $< 4$ bits),
- $8 < x \le 500$: Miller's downward three-term recurrence starting at $M_{\text{start}} = 2 \lceil (\max(m, \lceil x \rceil) + 56)/2 \rceil$ with Neumann normalization $J_0(x) + 2 \sum_{k=1}^{\infty} J_{2k}(x) = 1$,
- $x > 500$: Hankel asymptotic expansion through $O((8x)^{-4}) < 4 \times 10^{-15}$.

`bessel_j_roots(max_order, radial_count)` brackets consecutive sign changes on step $\Delta x = \pi/8$ and refines each root with 60 bisection steps ($\Delta x \cdot 2^{-60} \approx 3.4 \times 10^{-19} < \varepsilon_{\text{mach}}$). **Measured** across all 42 roots ($m \in 0..6, n \in 1..6$): $\max_{m,n} |J_m(z_{m,n})| = 4.021 \times 10^{-15}$ (`z01 = 2.404825557696`, `z11 = 3.831705970208`, `z21 = 5.135622301841`).

### 1.3 Adaptive `fearless_simd` ULP Parity (`math/simd.rs`)

All SIMD kernels (`predict_midpoint_f64`, `scatter_midpoint_f64`, `step_exact_f64`, `step_matrix2x2_f32`, `step_cayley_incremental_f32`, `dot_f64`, `dot3_f64`, `modal_energy_f64`) dispatch at runtime via `fearless_simd::dispatch!` across AVX-512, AVX2, SSE2, NEON, or scalar fallback on `SIMD_PAD = 8`-aligned buffers. Because elementwise arithmetic uses identical operation ordering without FMA contraction mismatches, elementwise outputs match scalar references to $\le 4$ ULPs (bit-exact on `step_cayley_incremental_f32`), and horizontal reductions satisfy $|s_{\text{simd}} - s_{\text{scalar}}| \le 16 N \varepsilon_{\text{mach}}$.

### 1.4 Cancellation-Free `f32` Incremental Cayley (`math/simd.rs`, `phs/modal_sav.rs`)

Consider a lossless modal oscillator at angular frequency $\omega$ and time step $\Delta t$ with prewarped Cayley parameter $a = \tan(\frac{1}{2}\omega\Delta t) \approx \frac{1}{2}\omega\Delta t$. For piano bass $A_0$ ($f_0 = 27.5\text{ Hz}$) at $f_s = 96\text{ kHz}$:
$$\theta = \omega \Delta t = 1.800 \times 10^{-3}\text{ rad}, \qquad a^2 = 8.100 \times 10^{-7} \approx 6.79 \, \varepsilon_{f32} \quad (\varepsilon_{f32} = 2^{-23} \approx 1.192 \times 10^{-7}).$$

1. **Failure of naive `f32` Cayley / direct-form cosine**:
   - Storing $c = \frac{1 - a^2}{1 + a^2} = 1 - \frac{2a^2}{1 + a^2}$ directly in `f32` quantizes $c$ to ulp spacing $\frac{1}{2}\varepsilon_{f32} = 2^{-24} \approx 5.96 \times 10^{-8}$, destroying $\approx 20$ of 24 significand bits in the $-2a^2$ term.
   - **Coupled-form radius blowup**: With naive `cs = (1 - a^2)/(1 + a^2)` and `sn = 2a/(1 + a^2)` in `f32`, the per-step unit-circle norm defect is $\delta_{\text{norm}} = |c^2 + s^2 - 1| = O(\varepsilon_{f32})$, yielding secular amplitude error $|r_N - 1| \approx \frac{1}{2} N \delta_{\text{norm}}$ over $N$ steps.
   - **Direct-form biquad pitch breakdown**: In second-order direct-form recurrences $y[n] = 2 c \, y[n-1] - y[n-2]$ whose pole angle is encoded solely in $c = \cos\theta$, rounding $\delta c \sim \varepsilon_{f32}$ induces phase/frequency error $\delta \theta \approx \delta c / \sin\theta = O(\varepsilon_{f32} / (\omega \Delta t))$ (at 27.5 Hz / 96 kHz: $\delta\theta/\theta \approx 1.8\% \approx 31$ cents!).
2. **Incremental Cayley form (`export_cayley_incremental_f32` + `step_cayley_incremental_f32`)**:
   Compute in `f64` before casting once to `f32`:
   $$\Delta c = -\frac{2 a^2}{1 + a^2}, \quad d_{-1} = \operatorname{expm1}(-\sigma \Delta t), \quad \mathrm{dm1} = d_{-1} + \Delta c + d_{-1}\Delta c, \quad \mathrm{sn} = (1 + d_{-1})\frac{2a}{1 + a^2},$$
   and advance in `f32` SIMD via:
   $$q^{n+1} = q^n + (\mathrm{dm1} \cdot q^n + \mathrm{sn} \cdot p^n), \qquad p^{n+1} = p^n + (\mathrm{dm1} \cdot p^n - \mathrm{sn} \cdot q^n).$$
   - Because $\mathrm{dm1} = O((\omega\Delta t)^2)$ is stored at its own floating-point exponent with all 24 bits intact, the exact identity $(1 + \Delta c)^2 + s^2 - 1 = 2\Delta c + \Delta c^2 + s^2 = 0$ holds up to rounding of $\Delta c$, reducing unit-circle norm defect to:
     $$\delta_{\text{norm,inc}} = |2\,\mathrm{dm1} + \mathrm{dm1}^2 + \mathrm{sn}^2| = O(\varepsilon_{f32}(\omega\Delta t)^2).$$
   - Per-step angle error is governed by $\mathrm{sn}$ to full 24-bit relative precision: $\delta\theta = O(\varepsilon_{f32}\omega\Delta t)$.
   - Using `exp_m1` simultaneously eliminates `1 - exp(-sigma*dt)` cancellation on long bass decays ($\text{RT}_{60} = 30\text{ s} \implies \sigma\Delta t = 2.4 \times 10^{-6}$).

**Measured at 27.5 Hz / 96 kHz over 1.0 s (96,000 steps)**:
- Unit-circle norm defect: naive $9.833 \times 10^{-8}$ vs incremental **$2.780 \times 10^{-14}$** (**$3.54 \times 10^6\times$ tighter**).
- Amplitude error after 96,000 steps: naive $4.852 \times 10^{-3}$ (0.49% secular drift) vs incremental **$7.391 \times 10^{-6}$** (**$656\times$ tighter**).
- Cumulative phase error after 96,000 steps: **$6.881 \times 10^{-6}\text{ rad}$** ($< 4 \times 10^{-4}\text{ deg}$).

---

## 2. Layer 2 (`phs/`): Discrete Lyapunov Proofs, Truncation & Physics Benchmarks

### 2.1 Theorem 1: Multi-Domain Discrete Lyapunov Passivity & Unconditional Nonsingularity

Let the coupled state vector $z = (q, p, r, \dots)^\top$ carry quadratic discrete Hamiltonian $H(z) = \frac{1}{2} z^\top z$ (under mass/frequency-normalized coordinates) governed by the midpoint port-Hamiltonian system:
$$\frac{z^{n+1} - z^n}{\Delta t} = (J_0 - R_0) \bar{z} + U \lambda, \qquad \bar{z} = \frac{z^{n+1} + z^n}{2}, \qquad w = V^\top \bar{z}, \qquad \lambda = K(z^*) w,$$
where $J_0^\top = -J_0$, $R_0 = R_0^\top \succeq 0$, $U = V$ (collocated power-conjugate ports), and $K(z^*) = J_{\text{port}}(z^*) - R_{\text{port}}(z^*)$ satisfies $K + K^\top = -2 R_{\text{port}} \preceq 0$.

**Proof of Discrete Energy Balance**: Taking the inner product with $\Delta t \, \bar{z}^\top$:
$$H^{n+1} - H^n = \bar{z}^\top (z^{n+1} - z^n) = \Delta t \Big(\underbrace{\bar{z}^\top J_0 \bar{z}}_{= 0} - \bar{z}^\top R_0 \bar{z} + \underbrace{w^\top J_{\text{port}} w}_{= 0} - w^\top R_{\text{port}} w\Big) = -\Delta t \, \mathcal{D}^{n+1/2} \le 0.$$
In `lossless_audit` mode ($R_0 = 0, R_{\text{port}} = 0$), $H^{n+1} - H^n = 0$ identically to machine precision.

**Proof of Unconditional Nonsingularity (`DiracJunction::solve_schur_ports`)**: Eliminating $\bar{z} = A_0^{-1} b^n + \frac{\Delta t}{2} A_0^{-1} U \lambda$ with $A_0 = I - \frac{\Delta t}{2}(J_0 - R_0)$ yields the $P \times P$ Schur system:
$$\left(I_P - \frac{\Delta t}{2} Y_{\text{port}} K\right) w = w_0, \qquad Y_{\text{port}} = V^\top A_0^{-1} U.$$
Because $A_0 + A_0^\top = 2 I + \Delta t R_0 \succ 0$, the symmetric part of $A_0^{-1}$ is strictly positive definite, so $Y_{\text{port}} = Y_{\text{port}}^\top \succeq 0$. Suppose $(I_P - \frac{\Delta t}{2} Y_{\text{port}} K) x = 0$ for some $x \in \mathbb{R}^P$. Setting $y = K x$:
$$x = \frac{\Delta t}{2} Y_{\text{port}} y \implies 0 \ge x^\top (K + K^\top) x = 2 x^\top y = \Delta t \, y^\top Y_{\text{port}} y \ge 0.$$
Hence $y^\top Y_{\text{port}} y = 0$; since $Y_{\text{port}} \succeq 0$, $Y_{\text{port}} y = 0 \implies x = \frac{\Delta t}{2} Y_{\text{port}} y = 0$. Therefore $\det(I_P - \frac{\Delta t}{2} Y_{\text{port}} K) \ne 0$ for **every** $\Delta t > 0$, $Y_{\text{port}} \succeq 0$, and passive $K$. $\blacksquare$

### 2.2 `ModalBank` Linear Discretization & Dispersion (`phs/modal_bank.rs`)

For each mode $(\omega_k, \sigma_k)$ with normalized coordinates $(q_k, p_k)$ ($q_k = \tilde{\omega}_k \sqrt{m_k} x_k$, $p_k = \sqrt{m_k} \dot{x}_k$):
- **`RationalCayley`**: Midpoint / trapezoidal rule with $\tilde{\omega}_k = \omega_k$ produces discrete pole angle $\theta_k = 2 \arctan(\frac{1}{2}\omega_k \Delta t) = \omega_k \Delta t - \frac{1}{12}(\omega_k \Delta t)^3 + O((\omega_k \Delta t)^5)$, giving exact fractional frequency warping:
  $$\frac{\omega_{\text{num}} - \omega_k}{\omega_k} = -\frac{1}{12}(\omega_k \Delta t)^2 + O((\omega_k \Delta t)^4).$$
- **`PrewarpedCayley`**: Prewarping $\tilde{\omega}_k = \frac{2}{\Delta t}\tan(\frac{1}{2}\omega_k \Delta t)$ cancels bilinear warping identically: $\theta_k = 2\arctan(\tan(\frac{1}{2}\omega_k \Delta t)) \equiv \omega_k \Delta t$ (**0.000 cents** error across the entire passband below Nyquist culling $< 0.44 f_s$). **Measured**: max error $3.844 \times 10^{-13}$ cents up to 21 kHz at 48 kHz.
- **`ExactZoh`**: Closed-form matrix exponential `exact_oscillator_zoh_2x2` matches continuous-time damped harmonic motion to machine precision for arbitrary constant port forcing.

### 2.3 Second-Order Midpoint SAV, DAFx25 Drift Regulation & POMA 2025 r-SAV (`phs/modal_sav.rs`)

For conservative nonlinear modal potentials $V(x) \ge 0$ (`QuarticStretching` and `FactoredAiryShell`), introducing scalar auxiliary variable $r = \sqrt{2(V(x) + C_0)}$ ($C_0 > 0$) and gradient $g(x) = \nabla_x V(x) / \sqrt{2(V(x) + C_0)}$ yields the quadratized skew-symmetric port-Hamiltonian system:
$$\dot{q} = \tilde{\omega} p, \qquad \dot{p} = -\tilde{\omega} q - 2\sigma p - r \, g(x^*), \qquad \dot{r} = g(x^*)^\top p.$$

1. **Order of Accuracy ($O(\Delta t^2)$ via Midpoint Predictor)**: Evaluating $g$ at $q^n$ degrades global trajectory and auxiliary-manifold drift convergence to $O(\Delta t)$. Evaluating $g$ at the Pass-1 linear midpoint predictor $q_{\text{mid}} = A_0^{-1} b^n = q(t^{n+1/2}) + O(\Delta t^2)$ requires zero extra memory and yields exact **$O(\Delta t^2)$** global convergence for both $(q, p)$ and auxiliary drift $\varepsilon = r - \sqrt{2(V(x) + C_0)}$, while the rank-1 Sherman–Morrison solve for $r_{\text{mid}}$ maintains **exact** discrete conservation $H^{n+1} - H^n = -\Delta t \mathcal{D}_{\text{lin}} \le 0$.
2. **Smoothness Condition on $C_0$**: Near a zero crossing of a complete-square potential $V = \frac{1}{2} K \eta^2$, $g'(\eta)|_{\eta=0} = K / \sqrt{2 C_0}$. Choosing $C_0 \ll V_{\max}$ introduces a near-discontinuous $\operatorname{sgn}(\eta)$ boundary layer of width $\sqrt{2 C_0 / K}$ that degrades $O(\Delta t^2)$ convergence (Shen, Xu & Yang 2018; Bilbao 2023). Selecting $C_0 \sim O(V_{\max})$ guarantees $C^\infty$ smoothness and full 2nd-order convergence.
3. **DAFx25 Skew-Symmetric Drift Regulation (Risse, Hélie & Bilbao 2025)**: Replacing $g$ by
   $$g_{\text{mod}} = g(q_{\text{mid}}) - \frac{\lambda \, \varepsilon^n}{\|p_{\text{mid}}\|^2 + \epsilon} p_{\text{mid}}, \qquad \varepsilon^n = r^n - \sqrt{2(V(q^n) + C_0)}, \quad \lambda \ge 0$$
   preserves exact skew-symmetry ($\Delta H \equiv 0$ in lossless mode!) while driving $\dot{\varepsilon} = g_{\text{mod}}^\top p - g^\top p = -\lambda \varepsilon \implies \varepsilon(t) \approx \varepsilon(0) e^{-\lambda t}$. **Critical implementation invariant**: $\varepsilon^n$ MUST be evaluated at $q^n$ (same time stamp as $r^n$), never at $q_{\text{mid}}$ (see §6.2).
4. **POMA 2025 Passive r-SAV (Russo et al. 2025)**: After each dissipative step with physical dissipation budget $\Delta D \ge 0$, `apply_rsav_relaxation` snaps $r^{n+1}$ toward $\hat{r} = \sqrt{2(V(q^{n+1}) + C_0)}$ subject to $\frac{1}{2}(r_{\text{rel}}^2 - (r^{n+1})^2) \le \Delta D$, guaranteeing unconditional passivity (and strictly disabled during `lossless_audit`).
5. **Complete-Square `FactoredAiryShell` & 1:1:2 Internal Resonance**: Storing $V_{\text{shell}}(x) = \frac{1}{4}\sum_p \mu_p \eta_p(x)^2 \ge 0$ with $\mu_p > 0$ and CSR quadratic/curvature factors $\eta_p(x) = \sum \Gamma_{p,jk} x_j x_k + \sum \kappa_{p,k} x_k$ guarantees $V_{\text{shell}} \ge 0$ unconditionally (unlike unfactored quartic tensors $C_{ijkl}$, which can go negative under truncation). With Thomas–Touzé–Chaigne (2005) selection rule $m_p = |m_j \pm m_k|$ and curvature coupling $\eta_0 = \Gamma x_0^2 + \kappa x_1$, the cubic cross-potential $\frac{1}{2}\mu_0 \Gamma \kappa x_0^2 x_1$ drives secular **1:1:2 internal resonance** at $f_{1,\text{eff}} = 2 f_0$ (**measured**: $5422.7\times$ resonant energy transfer vs off-resonant detuning).

### 2.4 Coupled 2-DOF Normal Modes & Helmholtz $A_0$–$T_1$ Split (`phs/junction.rs`, `phs/cavity_fdn.rs`)

- **Skew-Coupled 2-DOF Normal Modes (`DiracJunction::solve_schur_ports`)**: Coupling two unit-mass modes $(\omega_1, \omega_2)$ with skew bond $\alpha$ produces exact coupled secular equation:
  $$\omega^4 - (\omega_1^2 + \omega_2^2 + \alpha^2)\omega^2 + \omega_1^2 \omega_2^2 = 0.$$
  **Measured**: $O(\Delta t^2)$ slopes $(2.016, 2.070)$; normal mode peaks $f_- = 210.68\text{ Hz}$ (err $0.039\text{ c}$), $f_+ = 344.60\text{ Hz}$ (err $0.054\text{ c}$).
- **Christensen–Vistisen (1980) Guitar $A_0$–$T_1$ Split (`step_pneumatic_cavity_port`)**: Coupling a top plate $(f_p, A_p)$ to a Helmholtz cavity $(K_{\text{air}} = \rho_0 c_0^2 / V_{\text{cav}}, M_H = \rho_0 L_{\text{eff}} / S_{\text{hole}})$ gives exact coupled eigenfrequencies:
  $$(\omega^2 - \omega_p^2 - K_{\text{air}} A_p^2)(\omega^2 - \omega_H^2) - \frac{K_{\text{air}}^2 A_p^2}{M_H} = 0, \qquad \omega_H = \sqrt{\frac{K_{\text{air}}}{M_H}}.$$
  **Measured**: uncoupled $A_0 = 158.70\text{ Hz}, T_1 = 180.00\text{ Hz} \to$ coupled split $(157.08, 181.86)\text{ Hz}$, spectral errors $(0.056\text{ c}, 0.008\text{ c})$.

### 2.5 `LossyBore1D`: Thibault–Chabassier $K_d=5$ Diffusive Walls & Levine–Schwinger Radiation (`phs/waveguide.rs`)

In a cylindrical tube of radius $r$, Zwikker–Kosten (1949) viscothermal acoustics adds fractional half-order impedance/admittance operators proportional to $\sqrt{j\omega}$:
$$Z_{\text{visc}}(j\omega) = j\omega \frac{\rho_0}{S} + K_v \sqrt{j\omega}, \qquad Y_{\text{therm}}(j\omega) = j\omega \frac{S}{\rho_0 c_0^2} + K_t \sqrt{j\omega},$$
with $K_v = \frac{2\rho_0\sqrt{\nu}}{r S}$ and $K_t = \frac{2 S (\gamma - 1)\sqrt{\nu}}{r \rho_0 c_0^2 \sqrt{\mathrm{Pr}}}$. Following Thibault & Chabassier (JASA 2021), we approximate $\sqrt{j\omega}$ over $[50\text{ Hz}, 10\text{ kHz}]$ by $K_d = 5$ passive high-pass diffusive poles:
$$\sqrt{j\omega} \approx \sum_{m=1}^{5} \mu_m \frac{j\omega}{j\omega + \omega_m}, \qquad \mu_m > 0, \quad \omega_m = 2\pi f_m > 0,$$
realized in time domain on each staggered pressure/velocity node $x$ with auxiliary states $\psi_m$ by:
$$y_m = \beta_m (x - \psi_m), \qquad \dot{\psi}_m + \omega_m \psi_m = \omega_m x \qquad (\beta_m = K_{v/t} \Delta x \, \mu_m).$$

**Proof of Discrete Passivity**: Discretizing with Crank–Nicolson $\frac{\psi_m^{n+1} - \psi_m^n}{\Delta t} = \omega_m(\bar{x} - \bar{\psi}_m)$ and coupling $\bar{y}_m = \beta_m(\bar{x} - \bar{\psi}_m)$ yields exact pole energy balance:
$$\Delta\!\left(\frac{\beta_m}{2 \omega_m} \psi_m^2\right) + \Delta t \, \bar{x} \, \bar{y}_m = \Delta t \, \beta_m (\bar{x} - \bar{\psi}_m) \bar{\psi}_m + \Delta t \, \beta_m \bar{x}(\bar{x} - \bar{\psi}_m) \implies \text{power absorbed} = \Delta t \, \beta_m (\bar{x} - \bar{\psi}_m)^2 \ge 0.$$
Every pole stores nonnegative energy $\frac{\beta_m}{2\omega_m}\psi_m^2 \ge 0$ and dissipates nonnegative energy $\Delta t \beta_m (\bar{x} - \bar{\psi}_m)^2 \ge 0$ unconditionally for all $\Delta t > 0$.

With Levenberg–Marquardt-optimized poles `DIFFUSIVE_FREQS_HZ = [14.778, 139.53, 707.12, 3583.6, 33835.8] Hz` and `DIFFUSIVE_WEIGHTS = [11.734, 15.891, 33.970, 80.535, 561.487] s^{-1/2}`:
- **Measured Zwikker–Kosten accuracy across 50 Hz–10 kHz**: max phase-speed dispersion **$0.2666$ cents** ($< 0.5\text{ c}$), max attenuation error **$2.01\%$** ($< 3\%$).
- **Levine–Schwinger unflanged open-end RL port** ($R_{\text{rad}} = 1.15 Z_0$, $L_{\text{rad}} = \rho_0 (0.6133 a) / S$): low-$ka$ radiation resistance scales as $\operatorname{Re}(Z_R) = \frac{R_{\text{rad}}(\omega L_{\text{rad}})^2}{R_{\text{rad}}^2 + (\omega L_{\text{rad}})^2} \propto (ka)^2$ (**measured** slope $1.992$ vs exact $2.000$), and closed-open quarter-wave pipe fundamental matches $f_1 = c_0 / (4(L + 0.6133 a)) = 167.09\text{ Hz}$ to **$0.02$ cents** (vs uncorrected $171.60\text{ Hz}$).

### 2.6 `NonlinearEulerHorn1D`: Fubini–Bessel Steepening & Givens Piston Valves (`phs/euler_horn.rs`)

`NonlinearEulerHorn1D` integrates the 1D isentropic Webster–Euler conservation laws ($\rho_t + \frac{1}{S}(S m)_x = 0$, $m_t + \frac{1}{S}(S(m^2/\rho + p(\rho)))_x = p \frac{S_x}{S}$ with $p(\rho) = p_{\text{atm}}[(\rho/\rho_0)^\gamma - 1]$) via Strang splitting: half-step implicit Crank–Nicolson $K_d=5$ Thibault–Chabassier viscothermal walls $\to$ 2nd-order MUSCL minmod flux-limited Rusanov finite-volume step + exact orthogonal `DiracJunction::givens_2way` 4-port piston valve routing $\to$ half-step viscothermal walls.

In the inviscid pre-shock regime ($\sigma_{\text{shock}} = \frac{\beta \omega p_1 x}{\rho_0 c_0^3} \ll 1$, $\beta = \frac{\gamma + 1}{2} = 1.2$), Fubini's exact Bessel expansion gives second-harmonic amplitude ratio:
$$\frac{p_2(x)}{p_1(x)} = \frac{J_2(2\sigma_{\text{shock}})}{2 J_1(\sigma_{\text{shock}})} = \frac{\beta \omega p_1 x}{2 \rho_0 c_0^3} + O(\sigma_{\text{shock}}^3).$$
**Measured** at $f_0 = 350\text{ Hz}, x = 0.72\text{ m}$:
- $p_0 = 600\text{ Pa}$: numerical $0.01146$ vs analytical $0.01191$ ($-3.8\%$),
- $p_0 = 1200\text{ Pa}$: numerical $0.02237$ vs analytical $0.02383$ ($-6.1\%$),
- Amplitude doubling scaling: **$1.951$** (exact $2.000$),
- Viscothermal walls enabled: passive attenuation $p_1 = 1156.7\text{ Pa} < 1220.8\text{ Pa}$ with stable steepening ($r_2 = 0.02296$).

### 2.7 Hertz / Hunt–Crossley Impact & Contact Exciters (`phs/exciter/impact.rs`, `piano_hammer.rs`)

For Hertzian power-law contact $m \ddot{\delta} = -K [\delta]_+^p$ ($p > 0$), energy conservation $\frac{1}{2} m v_0^2 = \frac{K}{p+1} \delta_{\max}^{p+1}$ gives peak compression $\delta_{\max} \propto v_0^{2/(p+1)}$ and exact Landau–Lifshitz contact duration:
$$T_c(v_0) = 2 \int_0^{\delta_{\max}} \frac{d\delta}{\sqrt{v_0^2 - \frac{2K}{m(p+1)}\delta^{p+1}}} = C_p \left(\frac{m}{K}\right)^{\frac{1}{p+1}} v_0^{-\frac{p-1}{p+1}}.$$
*(Note: the true exponent is $-\frac{p-1}{p+1}$, NOT $-\frac{1}{p+1}$: for linear spring $p=1$ the exponent vanishes; for Hertz sphere $p=1.5$ it is $-1/5 = -0.2000$; for marimba/piano $p=2.5$ it is $-3/7 = -0.4286$.)*
- **Measured** (`MalletContactSav` with van Walstijn 2024 non-negative contact guard): $p = 1.5$ slope $= \mathbf{-0.1987}$ (exact $-0.2000$); $p = 2.5$ slope $= \mathbf{-0.4276}$ (exact $-0.4286$).
- **Hunt–Crossley restitution** $f = K[\delta]_+^p (1 + \eta \dot{\delta})$: lossless $e(\eta=0) = 1.0000$, monotone decay $e([0, 0.15, 0.40, 0.90]) = [1.0000, 0.8329, 0.6480, 0.4389]$.
- **`HammerAction2Dof`**: Exact 7-point $C^2$ wool-crown Itoh–Abe discrete gradient $(U(\delta^{n+1}) - U(\delta^n))/(\delta^{n+1} - \delta^n)$ guarantees $\Delta H = 0$ to `< 1e-11` in lossless audit.

### 2.8 Theorem 2: Guaranteed-Passive Dupont Elasto-Plastic Bow Ribbon (`phs/exciter/friction.rs`)

At each finite-width ribbon quadrature point $j \in \{1,\dots,K_b\}$ ($K_b \le 5$), the Dupont elasto-plastic bristle ODE with midpoint discretization is:
$$\frac{z^{n+1} - z^n}{\Delta t} = v_{\text{rel}} - \gamma^* \bar{z}, \qquad f = \sigma_0 \bar{z} + \sigma_1^* \frac{z^{n+1} - z^n}{\Delta t} + \sigma_2 v_{\text{rel}}, \qquad \gamma^* = \frac{\alpha(z, v_{\text{rel}})|v_{\text{rel}}|}{z_{ss}} \ge 0.$$

**Proof of Theorem 2 Passivity Bound (Matusiak, Chatziioannou & van Walstijn, Frontiers 2025)**: Completing the square in the discrete bristle power identity $f \, v_{\text{rel}} - \Delta(\frac{1}{2}\sigma_0 z^2)/\Delta t$ yields exact per-step dissipation:
$$\mathcal{D}_{\text{bristle}} = \sigma_1^* \left(\frac{z^{n+1} - z^n}{\Delta t} + \frac{1}{2}\gamma^* \bar{z}\right)^2 + \gamma^*\left(\sigma_0 - \frac{1}{4}\sigma_1^* \gamma^*\right)\bar{z}^2 + \sigma_2 v_{\text{rel}}^2.$$
Every term is unconditionally nonnegative if and only if $\sigma_0 - \frac{1}{4}\sigma_1^* \gamma^* \ge 0$, which yields the tight closed-form velocity-modulated damping cap implemented in `ElastoPlasticBowRibbon::evaluate_passive_port_full`:
$$\sigma_1^* = \min\!\left(\sigma_{1,\text{base}}, \; \frac{4\sigma_0}{\gamma^* + \varepsilon}\right). \qquad \blacksquare$$
Eliminating $\bar{z}$ produces the exact passive affine port relation $f = Z_{\text{bow}}^* v_{\text{rel}} + f_{\text{mem}}^n$ with $Z_{\text{bow}}^* = \frac{\frac{\Delta t}{2}\sigma_0 + \sigma_1^*}{1 + \frac{\Delta t}{2}\gamma^*} + \sigma_2 > 0$, coupled directly into `DiracJunction::solve_schur_ports`.

**Measured** on a 20-mode C3 cello string ($f_0 = 130.81\text{ Hz}, m_k = 1.25\text{ g}, Z_0 \approx 0.65\text{ N}\cdot\text{s/m}, \beta = 1/9$):
- Per-step discrete power-balance residual: **$1.42 \times 10^{-15}$** across all bow forces,
- Schelleng window: `rms(F=0.02 N) = 0.0001` $\to$ `rms(F=1.0 N) = 0.0073` ($73\times$ jump),
- Helmholtz stick duty cycle: $0.658$ inside Schelleng window $\to$ $0.796$ choked at $F = 15\text{ N}$,
- Pitch: $129.94\text{ Hz}$ ($-11.66$ cents physical bow-compliance flattening, McIntyre & Woodhouse 1979).

### 2.9 Aeroacoustic Valves (`phs/exciter/aero_valve.rs`, `lip_valve.rs`)

- **`ReedValve` & `LipValve2Dof`**: Explicit bore-entrance pumping is unconditionally unstable whenever $\Delta t^2 S_r^2 / (m_r c_0) \gg 1$ (e.g. $\approx 25.8$ for clarinet reed at 48 kHz). `LossyBore1D::entrance_implicit_params` exposes exact node-0 implicit diagonal $a_0$ and unconstrained pressure $p_{0,\text{free}}$, eliminating pumping flow in closed form by adding $+\frac{\Delta t \, S_r^2}{2 a_0}$ to effective valve mass. Both curved-lay reed closure and lip-lip collision use SAV quadratic potentials with exact passive discrete energy balance.
- **`JetVortexValve`**: Advances bore port with $u_{\text{emb}}^{n+1/2}$ first, then updates $u_{\text{emb}}^{n+3/2}$ from $p_0^{n+1}$ with implicit quadratic vortex resistance $R_{\text{vortex}} \ge 0$, conserving exact staggered inertance energy $\frac{1}{2} L_{\text{emb}} u_{\text{emb}}^{n+1/2} u_{\text{emb}}^{n-1/2}$ to `< 1e-11` in lossless audit.

### 2.10 `UnitaryFdnBank` Parseval Norm & Analytical Schroeder RT60 (`phs/cavity_fdn.rs`)

All three zero-allocation mixers (`Fwht64`, `Fwht16`, `GivensDiffGfdn8`) satisfy $S^\top S = I_N$ to machine precision (`||S^T S - I||_F < 1e-14`), guaranteeing exact lossless Parseval conservation. Setting per-channel delay-line gain $g_i = 10^{-3 L_i / (f_s \cdot \text{RT}_{60})}$ yields exact exponential energy decay slope $-60/\text{RT}_{60}\text{ dB/s}$. **Measured** at $\text{RT}_{60} = 0.40\text{ s}$ (exact $-150.00\text{ dB/s}$): state energy slope **$-149.97\text{ dB/s}$**, Schroeder backward integral **$-149.25\text{ dB/s}$**.

---

## 3. 1-to-1 Theorem-to-Test Verification Traceability Matrix

| ID | Formal Claim / Theoretical Bound | Source Implementation | Exact Rust `#[test]` Function | Measured Result (Default 2 MiB Stack) |
|---|---|---|---|---|
| **L1-1** | Generalized eigen backward error & $M$-orthonormality $\le 50 N \varepsilon_{\text{mach}}$ | `math/eigen.rs` | `primitive_theory_verification::l1_eigensolver_backward_residual_and_m_orthonormality_bound` | `max_backward = 2.785e-16`, `max_M_ortho = 1.998e-15` (bound `1.776e-13`) |
| **L1-2** | 42 circular Bessel $J_m$ roots residual $< 10^{-13}$ | `math/geometry.rs` | `primitive_theory_verification::l1_bessel_j_roots_residual_below_1e_13` | `max |J_m(z_mn)| = 4.021e-15` |
| **L1-3** | Adaptive `fearless_simd` vs scalar ULP parity ($\le 16 N \varepsilon$) | `math/simd.rs` | `primitive_theory_verification::l1_adaptive_simd_vs_scalar_ulp_parity` | Bit-exact `f32` inc Cayley; `f64` kernels $\le 4$ ULPs |
| **L1-4** | Cancellation-free `f32` Cayley norm defect $O(\varepsilon_{f32}(\omega\Delta t)^2)$ vs naive $O(\varepsilon_{f32})$ at 27.5 Hz / 96 kHz | `math/simd.rs`, `phs/modal_sav.rs` | `primitive_theory_verification::l1_cancellation_free_f32_cayley_beats_naive_at_27_5hz_96khz` | Norm defect `2.780e-14` vs `9.833e-8` ($3.54\times 10^6\times$); amp err `7.391e-6` vs `4.852e-3` ($656\times$) |
| **L2-1** | `PrewarpedCayley` 0-cent pitch vs `RationalCayley` $-\frac{1}{12}(\omega\Delta t)^2$ | `phs/modal_bank.rs` | `primitive_theory_verification::l2_modal_bank_prewarped_zero_cent_vs_rational_exact_warping` | Max error up to 21 kHz: `3.844e-13 cents` |
| **L2-2** | `QuarticStretching` midpoint SAV $O(\Delta t^2)$ trajectory + aux drift & DAFx25 $\dot{\varepsilon}=-\lambda\varepsilon$ contraction | `phs/modal_sav.rs` | `primitive_theory_verification::l2_quartic_stretching_sav_second_order_convergence_and_drift_regulator` | Traj slopes `(2.015, 2.070)`, drift slopes `(1.999, 2.000)`; $\varepsilon_0=10^{-4} \to 3.181\times 10^{-7}$ (`Delta H/H = 9.42e-15`) |
| **L2-3** | `FactoredAiryShell` $O(\Delta t^2)$ & 1:1:2 internal resonance energy transfer | `phs/modal_sav.rs` | `primitive_theory_verification::l2_factored_airy_shell_convergence_and_1_1_2_internal_resonance` | Slopes `(2.017, 2.070)`; 1:1:2 peak `4.979e-2` vs off-res `9.181e-6` (**`5422.7x`**) |
| **L2-4** | `DiracJunction::solve_schur_ports` $O(\Delta t^2)$ & exact 2-DOF coupled normal modes $\omega_\pm$ | `phs/junction.rs` | `primitive_theory_verification::l2_dirac_schur_ports_exact_coupled_2dof_normal_modes_and_convergence` | Slopes `(2.016, 2.070)`; $f_-$ err `0.039 c`, $f_+$ err `0.054 c` |
| **L2-5** | `HelmholtzCavityPort` exact $A_0$–$T_1$ Christensen–Vistisen split | `phs/cavity_fdn.rs`, `phs/junction.rs` | `primitive_theory_verification::l2_helmholtz_pneumatic_cavity_exact_a0_and_coupled_plate_split` | Coupled split `(157.08, 181.86) Hz`; errs `(0.056 c, 0.008 c)` |
| **L2-6** | `LossyBore1D` $K_d=5$ Zwikker–Kosten dispersion & Levine–Schwinger $(ka)^2$ / $0.6133a$ | `phs/waveguide.rs` | `primitive_theory_verification::l2_lossy_bore_zwikker_kosten_dispersion_and_levine_schwinger_radiation` | Max disp `0.2666 c` (`< 0.5 c`), $\alpha$ err `2.01%`; $(ka)^2$ slope `1.992`; pipe $f_1 = 167.09$ Hz (err `0.02 c`) |
| **L2-7** | `NonlinearEulerHorn1D` Fubini–Bessel 2nd-harmonic steepening & passive viscothermal damping | `phs/euler_horn.rs` | `primitive_theory_verification::l2_nonlinear_euler_horn_fubini_bessel_second_harmonic_steepening` | `0.01146` vs `0.01191` (600 Pa); `0.02237` vs `0.02383` (1200 Pa); $2\times$ scaling `1.951` |
| **L2-8** | `MalletContactSav` Landau–Lifshitz $T_c \propto v_0^{-(p-1)/(p+1)}$ & Hunt–Crossley restitution | `phs/exciter/impact.rs` | `primitive_theory_verification::l2_mallet_hertz_contact_duration_scaling_and_hunt_crossley_restitution` | $p=1.5$: `-0.1987` (exact `-0.2000`); $p=2.5$: `-0.4276` (exact `-0.4286`); $e = [1.000, 0.833, 0.648, 0.439]$ |
| **L2-9** | Theorem 2 `ElastoPlasticBowRibbon` power balance, Helmholtz pitch & Schelleng window | `phs/exciter/friction.rs` | `primitive_theory_verification::l2_elasto_plastic_bow_helmholtz_period_and_schelleng_window` | Power res `1.42e-15`; $73\times$ RMS jump; stick `0.658 -> 0.796`; $f_0$ err `-11.66 c` |
| **L2-10** | `UnitaryFdnBank` orthogonality $\|S^\top S - I\|_F < 10^{-14}$ & analytical Schroeder RT60 | `phs/cavity_fdn.rs` | `primitive_theory_verification::l2_unitary_fdn_parseval_norm_and_analytical_schroeder_rt60` | Exact `-150.00 dB/s` vs energy `-149.97 dB/s`, Schroeder `-149.25 dB/s` |
| **T1-ALL** | Theorem 1 lossless conservation `< 1e-11` over 12,800 steps (all 4 primitives) | `phs/**` | `phs_verification::theorem1_*` (7 tests) | All 7 pass (`< 1e-11` relative drift) |
| **T2-ALL** | Theorem 2 passivity (`<= 1e-11`), zero-alloc RT audit, boxed `< 256 B` stack safety | `phs/**`, `synth.rs` | `phs_verification::theorem2_*`, `all_phs_primitive_step_functions_pass_assert_no_alloc`, `amphion_synth_stack_size_is_boxed_below_256_bytes` | All pass (`size_of::<AmphionSynth>() == 8 B`, 0 RT heap allocs) |

---

## 4. Prior-Art Attribution, Known-Failure Absorption & Novelty Boundary

### 4.1 Verified Prior Art vs. Our Unification & Engineering Synthesis

Every underlying physical-modeling operator in `math/` and `phs/` stands on established peer-reviewed literature; we claim **no false novelty** on individual operators. Our contribution is their **unification into a single closed 4-primitive, `#![forbid(unsafe_code)]`, zero-allocation, Theorem 1/2 energy-audited Rust narrow waist** shared across struck, plucked, bowed, woodwind, brass, and percussion archetypes:

| Mechanism | Prior Art (Verified Citations) | Our Synthesis / Engineering Boundary |
|---|---|---|
| Modal SAV & Quadratized Port-Hamiltonian | Shen, Xu & Yang (*JCP* 2018); Bilbao, Ducceschi & Webb (*JASA* 2023); Ducceschi & Bilbao (*DAFx* 2022) | Unified midpoint-predictor $O(\Delta t^2)$ SAV in SIMD SoA with zero extra state buffers + exact `SchurPortWorkspace` interoperability |
| Skew-Symmetric SAV Drift Regulation | Risse, Hélie & Bilbao (*DAFx* 2025) | Time-aligned $\varepsilon^n = r^n - \sqrt{2(V(q^n)+C_0)}$ integrated directly into midpoint SAV without breaking $\Delta H = 0$ |
| Passive Relaxation-SAV (r-SAV) | Russo, Ducceschi & Bilbao (*POMA* 2025) | Closed-form dissipation-budget clamp gated cleanly off during `lossless_audit` |
| Factored Complete-Square FvK Airy Shell | Thomas, Touzé & Chaigne (*JSV* 2005); Ducceschi & Bilbao (2022) | Sparse CSR `FactoredAiryShell` guaranteeing $V_{\text{shell}} \ge 0$ unconditionally + axisymmetric $m_p = |m_j \pm m_k|$ rule |
| Guaranteed-Passive Elasto-Plastic Bow | Dupont et al. (*IEEE TAC* 2002); Matusiak, Chatziioannou & van Walstijn (*Frontiers* 2025) | Finite-width $K_b \le 5$ ribbon coupled directly into $P \le 16$ `DiracJunction::solve_schur_ports` with machine-epsilon power audit (`1.42e-15`) |
| Non-Negative Contact Guard & 7-pt Itoh–Abe Felt | van Walstijn et al. (*DAFx* 2024); Itoh & Abe (1988); Chabassier et al. (2013) | Unified under `PortExciter` with exact `LosslessAudit` `< 1e-11` verification |
| $K_d=5$ Diffusive Viscothermal Bore | Zwikker & Kosten (1949); Thibault & Chabassier (*JASA* 2021) | LM-optimized 5-pole passive Crank–Nicolson realization shared by BOTH `LossyBore1D` and `NonlinearEulerHorn1D` (`0.2666 c` max dispersion) |
| Switching Tonehole & Open-End Radiation | Lefebvre & Scavone (*JASA* 2012); Silva et al. (*JSV* 2009) | Exact staggered energy accounting (`u * u_prev`, `v * v_prev`) ensuring `< 1e-11` lossless conservation |
| Nonlinear Brass Horn & 4-Port Piston Valves | Bilbao & Chick (*JASA* 2013); Harrison et al. (*JASA* 2015) | Strang-split MUSCL–Rusanov horn with exact orthogonal `givens_2way` crook routing |
| Aeroacoustic Reed / Jet / Lip Valves | Maugeais & Dalmont (2026); Verge & Auvray (1994/2012); Adachi & Sato (*JASA* 1996) | Closed-form node-0 implicit Schur elimination for stiff reed/lip pumping + staggered flute embouchure passivity |
| Unitary FDN & Helmholtz Cavity Coupling | Schlecht & Habets (*IEEE TASLP* 2017/2020); Christensen & Vistisen (*JASA* 1980) | Zero-alloc FWHT64/FWHT16/Givens8 mixers + exact `givens_2way` wave-port and pneumatic coupling |

### 4.2 Absorbed Historical Failure Modes

1. **Default-Stack `SIGABRT` (`#16`)**: Legacy stack-allocated `AmphionSynth` overflowed Linux 2 MiB debug stacks. Absorbed by boxing `SynthState` (`size_of::<AmphionSynth>() == 8 B <= 256 B`).
2. **`f32` Bass Cancellation**: Naive `cos = (1 - a^2)/(1 + a^2)` lost 20 bits at 27.5 Hz / 96 kHz (`0.49%` 1-second amplitude drift). Absorbed by `export_cayley_incremental_f32` + `step_cayley_incremental_f32` (`3.54e6x` norm-defect reduction).
3. **Stiff Bore-Entrance Reed/Lip Blowup**: Explicit reed/lip pumping with $\Delta t^2 S_r^2 / (m_r c_0) \approx 25.8$ diverged immediately. Absorbed by exact node-0 Schur elimination (`entrance_implicit_params`).
4. **Non-Passive Brass Valve Copying & Bell Outflow**: Copying crook state into main bore without orthogonal draining injected energy when depressing valves. Absorbed by `DiracJunction::givens_2way` 4-port mixing and characteristic Rusanov ambient outflow.
5. **Unbounded Raw Quartic Shell Potentials**: Truncated $C_{ijkl}$ FvK tensors can become negative at large deflection, crashing $\sqrt{2(V+C_0)}$. Absorbed by nonnegative complete-square CSR `FactoredAiryShell`.

### 4.3 Explicit Novelty & Validation Scope Boundary

- **Proven here (Layers 1 & 2)**: Mathematical stability, passivity (Theorems 1 & 2), convergence orders ($O(\Delta t^2)$), analytical single-/two-subsystem physics benchmarks, and zero-allocation RT safety for all 4 primitives.
- **Explicitly out of scope here (deferred to Waves 2B/2C/3)**: Full multi-note musical instrument recipes (`instruments/**`), perceptual/objective corpus matching against measured recordings (MAPS/Solos/RWC), and GPU CubeCL cross-backend bit/ULP parity (`crates/amphion-gpu`).

---

## 5. Lessons, Pitfalls & Rejected Alternatives

Every pitfall below was **discovered empirically** while running `primitive_theory_verification.rs` and `phs_verification.rs` rather than assumed away:

1. **Evaluating SAV Gradient at $q^n$ Silently Degrades SAV to $O(\Delta t)$**:
   - *Pitfall*: Initial `step_nonlinear_sav_simd` evaluated $g(q^n)$, which conserved energy to `< 1e-11` (Theorem 1 passed!) yet only converged at $O(\Delta t)$ (slope $\approx 1.0$).
   - *Fix*: Evaluating $g(q_{\text{mid}})$ on Pass-1's linear midpoint predictor lifted BOTH trajectory and auxiliary drift slopes cleanly to `(2.015, 2.070)` and `(1.999, 2.000)` at zero extra memory.
2. **DAFx25 Drift Regulator Time-Offset Trap ($\varepsilon(q_{\text{mid}})$ vs $\varepsilon(q^n)$)**:
   - *Pitfall*: After switching $g$ to $q_{\text{mid}}$, leaving `eps_drift = r^n - sqrt(2(V(q_mid) + C0))` mixed time $t^n$ with $t^{n+1/2}$, introducing a spurious $O(\Delta t)$ offset that *increased* drift by $8\times$ (`8.6e-7 -> 7.1e-6`) when $\lambda = 200$!
   - *Fix*: Computing `eps_drift` from `V(q^n)` (only when `drift_lambda > 0`) restored exact exponential contraction ($\varepsilon_0 = 10^{-4} \to 3.18 \times 10^{-7} \approx 10^{-4} e^{-8}$ at $\Delta H / H = 9.42 \times 10^{-15}$).
3. **Wrong-Sign Diffusive $\sqrt{j\omega}$ Pole Operator (`1/(jw+w_m)` vs `jw/(jw+w_m)`)**:
   - *Pitfall*: A naive low-pass auxiliary sum $\sum \beta_m^2 / (j\omega + \omega_m)$ has *negative* imaginary part (approximating $1/\sqrt{j\omega}$ instead of $\sqrt{j\omega}$), inverting phase-speed dispersion!
   - *Fix*: Replaced with the exact Thibault–Chabassier (2021) high-pass form $\sum \mu_m \frac{j\omega}{j\omega + \omega_m}$ in BOTH `LossyBore1D` and `NonlinearEulerHorn1D`, cutting Zwikker–Kosten phase-speed error to `0.2666 cents` over 50 Hz–10 kHz.
4. **SAV Shift $C_0 \ll V_{\max}$ Creates a $\operatorname{sgn}(\eta)$ Boundary Layer**:
   - *Pitfall*: On `FactoredAiryShell` where a single Airy amplitude $\eta_0$ crosses zero twice per cycle with $V_{\max}/C_0 \approx 2 \times 10^5$, the SAV gradient curvature $g'(0) = K/\sqrt{2 C_0}$ became near-singular, collapsing convergence slopes to `(-0.45, 0.23)`.
   - *Fix*: Sizing $C_0 \sim O(V_{\max})$ restored clean $O(\Delta t^2)$ slopes `(2.017, 2.070)` and a `5422.7x` 1:1:2 internal resonance peak.
5. **Bessel Power Series Cancellation Above $x = 8$ & Premature Asymptotic Cutoff**:
   - *Pitfall*: Evaluating the alternating series up to $x = 14$ and switching to a 3-term Hankel asymptotic at $x = 32$ yielded max root residual `4.45e-13`.
   - *Fix*: Lowering the series cutoff to $x = 8$ and using Miller's downward recurrence up to $x = 500$ improved accuracy $110\times$ to `4.021e-15`.
6. **Stribeck Gaussian Tail Silence & Plasticity vs. Kinematic Stick Metric (`friction.rs`)**:
   - *Pitfall*: Setting default `v_stribeck = 0.05 m/s` at `v_bow = 0.20 m/s` placed rest startup at $4\sigma$ in the Gaussian tail ($e^{-16} \sim 10^{-7}$, essentially zero negative Stribeck slope), preventing self-excitation from rest; additionally, checking `gamma < 1.0` misclassified high-load elastic stick.
   - *Fix*: Setting default `v_stribeck = 0.15 m/s` (matching real rosin Stribeck knee) and reporting kinematic/elastic stiction (`alpha < 0.5 || |v_rel| < 0.1 |v_bow|`) produced immediate Helmholtz stick-slip (`73x` RMS jump, `0.658` stick duty cycle, `1.42e-15` power residual).
7. **Staggered Flute Embouchure Order & Rejected Alternatives**:
   - *Rejected*: Explicit bore-before-embouchure coupling (violated passivity); unboxed `SchurPortWorkspace` inside enum variants (caused `clippy::large_enum_variant` and inflated stack frames); custom `unsafe` SIMD intrinsics (rejected in favor of safe `fearless_simd` under `#![forbid(unsafe_code)]`).
