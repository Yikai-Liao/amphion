//! Deterministic `SplitMix64` RNG and Hansen `(\mu/\mu_w, \lambda)`-CMA-ES optimizer.
//!
//! # Information Hiding & Contract
//! - **Hides**: Evolution paths (`pc`, `ps`), rank-1 + rank-`mu` covariance updates,
//!   cumulative step-size adaptation (`sigma`), and symmetric covariance eigendecomposition
//!   delegated directly to [`amphion_core::math::eigen::symmetric_eigen_tred2_tql2`]
//!   (zero duplicated eigensolver code).
//! - **Contract**: Operates in an arbitrary dynamic dimension `dim >= 1` within symmetric
//!   or box-clamped coordinates `[bounds_lo, bounds_hi]`.

use amphion_core::math::eigen::symmetric_eigen_tred2_tql2;
use std::f64::consts::TAU;

/// Deterministic `SplitMix64` PRNG with Box-Muller Gaussian sampling.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes the generator from a 64-bit seed.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next pseudo-random `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates a standard normal `N(0, 1)` variate via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-15, 1.0 - 1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// Configuration for [`CmaEs`].
#[derive(Clone, Debug)]
pub struct CmaEsConfig {
    /// Search space dimension `D >= 1` (arbitrary model-driven dimension).
    pub dim: usize,
    /// Population size `lambda` (`0` picks Hansen default `4 + floor(3 * ln(D))`).
    pub lambda: usize,
    /// Initial global step size `sigma0 > 0`.
    pub sigma0: f64,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Lower coordinate clamp bound (default `0.0`).
    pub bounds_lo: f64,
    /// Upper coordinate clamp bound (default `1.0`).
    pub bounds_hi: f64,
}

impl CmaEsConfig {
    /// Creates a normalized `[0.0, 1.0]^dim` CMA-ES configuration with Hansen default `lambda`.
    pub fn unit_box(dim: usize, sigma0: f64, seed: u64) -> Self {
        let default_lambda = if dim <= 1 {
            6
        } else {
            (4.0 + (3.0 * (dim as f64).ln()).floor()) as usize
        }
        .max(6);
        Self {
            dim,
            lambda: default_lambda,
            sigma0,
            seed,
            bounds_lo: 0.0,
            bounds_hi: 1.0,
        }
    }
}

/// Hansen `(\mu/\mu_w, \lambda)`-CMA-ES with full covariance matrix adaptation.
#[derive(Clone, Debug)]
pub struct CmaEs {
    dim: usize,
    lambda: usize,
    mu: usize,
    weights: Vec<f64>,
    mu_eff: f64,
    cc: f64,
    cs: f64,
    c1: f64,
    cmu: f64,
    damps: f64,
    chi_n: f64,
    mean: Vec<f64>,
    sigma: f64,
    sigma_min: f64,
    sigma_max: f64,
    bounds_lo: f64,
    bounds_hi: f64,
    pc: Vec<f64>,
    ps: Vec<f64>,
    cov: Vec<f64>,
    /// Column-major orthogonal eigenvectors (`evecs[col * dim + row]`), matching `tred2_tql2`.
    b_cols: Vec<f64>,
    d_vec: Vec<f64>,
    gen_count: usize,
    rng: SplitMix64,
}

impl CmaEs {
    /// Constructs a new CMA-ES instance centered at `initial_mean` (`len == cfg.dim`).
    pub fn new(cfg: CmaEsConfig, initial_mean: &[f64]) -> Result<Self, &'static str> {
        if cfg.dim == 0 {
            return Err("CMA-ES dimension must be >= 1");
        }
        if initial_mean.len() != cfg.dim {
            return Err("initial_mean length must match CmaEsConfig::dim");
        }
        if !(cfg.sigma0.is_finite() && cfg.sigma0 > 0.0 && cfg.bounds_lo <= cfg.bounds_hi) {
            return Err("invalid CMA-ES sigma0 or coordinate bounds");
        }
        let dim = cfg.dim;
        let lambda = if cfg.lambda >= 4 {
            cfg.lambda
        } else {
            (4.0 + (3.0 * (dim.max(2) as f64).ln()).floor()).max(6.0) as usize
        };
        let mu = (lambda / 2).max(1);

        let raw_w: Vec<f64> = (0..mu)
            .map(|i| ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).max(0.0))
            .collect();
        let w_sum: f64 = raw_w.iter().sum::<f64>().max(1e-15);
        let weights: Vec<f64> = raw_w.into_iter().map(|w| w / w_sum).collect();
        let mu_eff = 1.0 / weights.iter().map(|&w| w * w).sum::<f64>();

        let df = dim as f64;
        let cc = (4.0 + mu_eff / df) / (df + 4.0 + 2.0 * mu_eff / df);
        let cs = (mu_eff + 2.0) / (df + mu_eff + 5.0);
        let c1 = 2.0 / ((df + 1.3).powi(2) + mu_eff);
        let cmu = (1.0 - c1)
            .min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff).max(0.0) / ((df + 2.0).powi(2) + mu_eff));
        let damps = 1.0 + 2.0 * (((mu_eff - 1.0) / (df + 1.0)).sqrt() - 1.0).max(0.0) + cs;
        let chi_n = df.sqrt() * (1.0 - 1.0 / (4.0 * df) + 1.0 / (21.0 * df * df));

        let mut cov = vec![0.0_f64; dim * dim];
        let mut b_cols = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            cov[i * dim + i] = 1.0;
            b_cols[i * dim + i] = 1.0;
        }
        let span = (cfg.bounds_hi - cfg.bounds_lo).max(1e-6);
        let mean: Vec<f64> = initial_mean
            .iter()
            .map(|&v| v.clamp(cfg.bounds_lo, cfg.bounds_hi))
            .collect();

        Ok(Self {
            dim,
            lambda,
            mu,
            weights,
            mu_eff,
            cc,
            cs,
            c1,
            cmu,
            damps,
            chi_n,
            mean,
            sigma: cfg.sigma0,
            sigma_min: 1e-4 * span,
            sigma_max: 1.5 * span,
            bounds_lo: cfg.bounds_lo,
            bounds_hi: cfg.bounds_hi,
            pc: vec![0.0; dim],
            ps: vec![0.0; dim],
            cov,
            b_cols,
            d_vec: vec![1.0; dim],
            gen_count: 0,
            rng: SplitMix64::new(cfg.seed),
        })
    }

    /// Returns population size `lambda`.
    #[inline]
    pub fn lambda(&self) -> usize {
        self.lambda
    }

    /// Returns current distribution mean.
    #[inline]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Returns current global step size `sigma`.
    #[inline]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Samples `lambda` candidate vectors clamped to `[bounds_lo, bounds_hi]`.
    pub fn ask(&mut self) -> Vec<Vec<f64>> {
        let mut pop = Vec::with_capacity(self.lambda);
        let mut z = vec![0.0_f64; self.dim];
        for _ in 0..self.lambda {
            for slot in &mut z {
                *slot = self.rng.next_normal();
            }
            let mut x = vec![0.0_f64; self.dim];
            for i in 0..self.dim {
                let mut bd_z = 0.0_f64;
                for j in 0..self.dim {
                    bd_z += self.b_cols[j * self.dim + i] * (self.d_vec[j] * z[j]);
                }
                x[i] = (self.mean[i] + self.sigma * bd_z).clamp(self.bounds_lo, self.bounds_hi);
            }
            pop.push(x);
        }
        pop
    }

    /// Updates mean, evolution paths, covariance matrix, and step size from ranked `losses`.
    pub fn tell(&mut self, pop: &[Vec<f64>], losses: &[f64]) {
        let count = pop.len().min(losses.len()).min(self.lambda);
        if count < self.mu {
            return;
        }
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| losses[a].total_cmp(&losses[b]));

        let old_mean = self.mean.clone();
        self.mean.fill(0.0);
        for (rank, &w) in self.weights.iter().enumerate() {
            let x = &pop[order[rank]];
            for i in 0..self.dim {
                self.mean[i] += w * x[i];
            }
        }

        let inv_sig = 1.0 / self.sigma.max(1e-12);
        let y_w: Vec<f64> = (0..self.dim)
            .map(|i| (self.mean[i] - old_mean[i]) * inv_sig)
            .collect();

        // C^(-1/2) * y_w = B * D^(-1) * B^T * y_w (B stored col-major: B[i, j] = b_cols[j * dim + i])
        let mut bt_y = vec![0.0_f64; self.dim];
        for j in 0..self.dim {
            let col = &self.b_cols[j * self.dim..(j + 1) * self.dim];
            let s: f64 = col.iter().zip(&y_w).map(|(&b, &y)| b * y).sum();
            bt_y[j] = s / self.d_vec[j].max(1e-12);
        }
        let mut invsqrt_y = vec![0.0_f64; self.dim];
        for i in 0..self.dim {
            let mut s = 0.0_f64;
            for j in 0..self.dim {
                s += self.b_cols[j * self.dim + i] * bt_y[j];
            }
            invsqrt_y[i] = s;
        }

        let cs_fac = (self.cs * (2.0 - self.cs) * self.mu_eff).sqrt();
        let mut ps_norm2 = 0.0_f64;
        for i in 0..self.dim {
            self.ps[i] = (1.0 - self.cs) * self.ps[i] + cs_fac * invsqrt_y[i];
            ps_norm2 += self.ps[i] * self.ps[i];
        }
        let ps_norm = ps_norm2.sqrt();
        self.gen_count += 1;

        let hsig_thresh = (1.4 + 2.0 / (self.dim as f64 + 1.0))
            * self.chi_n
            * (1.0 - (1.0 - self.cs).powi(2 * self.gen_count as i32)).sqrt();
        let hsig = if ps_norm < hsig_thresh { 1.0 } else { 0.0 };
        self.update_covariance(&old_mean, &y_w, pop, &order, inv_sig, hsig);

        self.sigma = (self.sigma * ((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)).exp())
            .clamp(self.sigma_min, self.sigma_max);

        let eig_period = if self.dim <= 16 { 1 } else { 4 };
        if self.gen_count % eig_period == 0 {
            self.update_eigen_factors();
        }
    }

    fn update_covariance(
        &mut self,
        old_mean: &[f64],
        y_w: &[f64],
        pop: &[Vec<f64>],
        order: &[usize],
        inv_sig: f64,
        hsig: f64,
    ) {
        let cc_fac = hsig * (self.cc * (2.0 - self.cc) * self.mu_eff).sqrt();
        for i in 0..self.dim {
            self.pc[i] = (1.0 - self.cc) * self.pc[i] + cc_fac * y_w[i];
        }
        let c_old = 1.0 - self.c1 - self.cmu + (1.0 - hsig) * self.c1 * self.cc * (2.0 - self.cc);
        for i in 0..self.dim {
            for j in i..self.dim {
                let mut rank_mu = 0.0_f64;
                for (rank, &w) in self.weights.iter().enumerate() {
                    let x = &pop[order[rank]];
                    rank_mu +=
                        w * ((x[i] - old_mean[i]) * inv_sig) * ((x[j] - old_mean[j]) * inv_sig);
                }
                let val = c_old * self.cov[i * self.dim + j]
                    + self.c1 * self.pc[i] * self.pc[j]
                    + self.cmu * rank_mu;
                self.cov[i * self.dim + j] = val;
                self.cov[j * self.dim + i] = val;
            }
        }
    }

    fn update_eigen_factors(&mut self) {
        if self.dim == 1 {
            self.b_cols[0] = 1.0;
            self.d_vec[0] = self.cov[0].max(1e-12).sqrt();
            return;
        }
        if let Ok((evals, evecs_col)) = symmetric_eigen_tred2_tql2(self.dim, &self.cov) {
            self.b_cols = evecs_col;
            for (slot, &ev) in self.d_vec.iter_mut().zip(&evals) {
                *slot = ev.max(1e-12).sqrt();
            }
        }
    }
}

/// Lightweight reusable Adam optimizer for Stage-2 BPTT parameter updates.
#[derive(Clone, Debug)]
pub struct AdamOptimizer {
    beta1: f64,
    beta2: f64,
    eps: f64,
    step: i32,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl AdamOptimizer {
    /// Initializes Adam moment buffers for `dim` parameters.
    pub fn new(dim: usize, beta1: f64, beta2: f64) -> Self {
        Self {
            beta1,
            beta2,
            eps: 1e-8,
            step: 0,
            m: vec![0.0; dim],
            v: vec![0.0; dim],
        }
    }

    /// Applies one clamped Adam step in place to `params` using `grads` and learning rate `lr`.
    pub fn update(
        &mut self,
        params: &mut [f64],
        grads: &[f64],
        lr: f64,
        min_val: f64,
        max_val: f64,
    ) {
        self.step += 1;
        let bc1 = 1.0 - self.beta1.powi(self.step);
        let bc2 = 1.0 - self.beta2.powi(self.step);
        for i in 0..params.len().min(grads.len()).min(self.m.len()) {
            let g = grads[i].clamp(-10.0, 10.0);
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            params[i] = (params[i] - lr * mh / (vh.sqrt() + self.eps)).clamp(min_val, max_val);
        }
    }
}
