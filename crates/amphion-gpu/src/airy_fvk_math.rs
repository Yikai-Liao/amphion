//! Shared GPU math helpers for Airy-FvK CSR potential evaluation and SPIR-V-safe contact power.
//!
//! # Design & Information Hiding
//! - **Hides**: Pure IEEE-754 arithmetic `x^alpha` (`+,-,*,/,sqrt`) avoiding Khronos
//!   `GLSL.std.450 Pow` on `f64` (undefined in SPIR-V!), algebraic half-integer Hertz/Hunt-Crossley
//!   power fast paths (`1.0..=4.0`), and shared forward CSR potential evaluation.

use cubecl::prelude::*;

/// Evaluates sparse forward Airy potential `V_p = (1/4) * mu_p * eta_p^2` (1 thread/Airy mode).
#[allow(clippy::too_many_arguments)]
#[cube]
pub(crate) fn eval_airy_potential<F: Float>(
    tid: usize,
    na: usize,
    r_s: usize,
    r_e: usize,
    c_s: usize,
    c_e: usize,
    mu_val: F,
    sh_q_src: &Shared<[F]>,
    sh_mu_eta: &mut Shared<[F]>,
    col_j: &Tensor<u32>,
    col_k: &Tensor<u32>,
    gamma_val: &Tensor<F>,
    curv_mode: &Tensor<u32>,
    curv_val: &Tensor<F>,
    #[comptime] write_mu_eta: bool,
) -> F {
    let mut v_part = F::new(0.0_f32);
    if tid < na {
        let mut eta = F::new(0.0_f32);
        for idx in r_s..r_e {
            let j = col_j[idx] as usize;
            let k = col_k[idx] as usize;
            eta += gamma_val[idx] * sh_q_src[j] * sh_q_src[k];
        }
        for idx in c_s..c_e {
            let km = curv_mode[idx] as usize;
            eta += curv_val[idx] * sh_q_src[km];
        }
        let mu_eta = mu_val * eta;
        if write_mu_eta {
            sh_mu_eta[tid] = mu_eta;
        }
        v_part = F::new(0.25_f32) * mu_eta * eta;
    }
    v_part
}

/// SPIR-V-safe `x^alpha` for `x > 0` using only IEEE-754 `+,-,*,/,sqrt` (exact to ~2e-16 in `f64`).
#[cube]
fn pow_arith<F: Float>(x: F, alpha: F) -> F {
    let one = F::new(1.0_f32);
    let two = F::new(2.0_f32);
    let half = F::new(0.5_f32);
    // Full 53-bit f64 LN_2 via exact hi+lo f32 pair (f32::LN_2 - 1.9046543e-9)
    let ln2 = F::new(std::f32::consts::LN_2) - F::new(1.904_654_3e-9_f32);
    let mut u = x;
    let mut k = F::new(0.0_f32);
    while u >= two {
        u *= half;
        k += one;
    }
    while u < half {
        u *= two;
        k -= one;
    }
    // 3 sqrts shrink u into [0.917, 1.091] -> |t| <= 0.0434 -> t^13/13 < 1.5e-19
    u = u.sqrt().sqrt().sqrt();
    let t = (u - one) / (u + one);
    let t2 = t * t;
    let poly_ln = one
        + t2 * (one / F::new(3.0_f32)
            + t2 * (one / F::new(5.0_f32)
                + t2 * (one / F::new(7.0_f32)
                    + t2 * (one / F::new(9.0_f32) + t2 * (one / F::new(11.0_f32))))));
    let ln_x = F::new(16.0_f32) * t * poly_ln + k * ln2;
    let y = alpha * ln_x;
    let mut rem = y;
    let mut scale = one;
    while rem > half * ln2 {
        rem -= ln2;
        scale *= two;
    }
    while rem < -half * ln2 {
        rem += ln2;
        scale *= half;
    }
    let r = rem * F::new(0.25_f32);
    let exp_r = one
        + r * (one
            + r * (half
                + r * (one / F::new(6.0_f32)
                    + r * (one / F::new(24.0_f32)
                        + r * (one / F::new(120.0_f32)
                            + r * (one / F::new(720.0_f32)
                                + r * (one / F::new(5040.0_f32)
                                    + r * (one / F::new(40320.0_f32)))))))));
    let e2 = exp_r * exp_r;
    (e2 * e2) * scale
}

/// Evaluates `x^alpha` for `x > 0`, using algebraic fast paths for half-integers `1.0..=4.0`
/// and SPIR-V-safe pure arithmetic when `avoid_spirv_pow` is set on Vulkan `f64`.
#[cube]
pub(crate) fn pow_contact<F: Float>(
    x: F,
    alpha: F,
    #[comptime] half_int: u32,
    #[comptime] avoid_spirv_pow: bool,
) -> F {
    if comptime!(half_int == 2u32) {
        x
    } else if comptime!(half_int == 3u32) {
        x * x.sqrt()
    } else if comptime!(half_int == 4u32) {
        x * x
    } else if comptime!(half_int == 5u32) {
        let x2 = x * x;
        x2 * x.sqrt()
    } else if comptime!(half_int == 6u32) {
        x * x * x
    } else if comptime!(half_int == 7u32) {
        let x2 = x * x;
        x2 * x * x.sqrt()
    } else if comptime!(half_int == 8u32) {
        let x2 = x * x;
        x2 * x2
    } else if comptime!(avoid_spirv_pow) {
        pow_arith::<F>(x, alpha)
    } else {
        x.powf(alpha)
    }
}

/// 4-way warp-shuffle Airy CSR evaluation: all 256 threads cooperate (4 threads/Airy mode).
#[allow(clippy::too_many_arguments)]
#[cube]
pub(crate) fn eval_airy_potential_4way<F: Float>(
    p_airy: usize,
    sub4: usize,
    na: usize,
    r_s: usize,
    r_e: usize,
    c_s: usize,
    c_e: usize,
    mu_val: F,
    sh_q_src: &Shared<[F]>,
    sh_mu_eta: &mut Shared<[F]>,
    col_j: &Tensor<u32>,
    col_k: &Tensor<u32>,
    gamma_val: &Tensor<F>,
    curv_mode: &Tensor<u32>,
    curv_val: &Tensor<F>,
    #[comptime] write_mu_eta: bool,
) -> F {
    let mut eta_part = F::new(0.0_f32);
    if p_airy < na {
        let mut idx = r_s + sub4;
        while idx < r_e {
            let j = col_j[idx] as usize;
            let k = col_k[idx] as usize;
            eta_part += gamma_val[idx] * sh_q_src[j] * sh_q_src[k];
            idx += 4usize;
        }
        let mut cidx = c_s + sub4;
        while cidx < c_e {
            let km = curv_mode[cidx] as usize;
            eta_part += curv_val[cidx] * sh_q_src[km];
            cidx += 4usize;
        }
    }
    let eta1 = eta_part + plane_shuffle_xor(eta_part, 1u32);
    let eta = eta1 + plane_shuffle_xor(eta1, 2u32);
    let mut v_part = F::new(0.0_f32);
    if p_airy < na && sub4 == 0usize {
        let mu_eta = mu_val * eta;
        if write_mu_eta {
            sh_mu_eta[p_airy] = mu_eta;
        }
        v_part = F::new(0.25_f32) * mu_eta * eta;
    }
    v_part
}

/// Tree-parallel warp-partial reduction (`fixed_n_planes` comptime unrolled for 8/4 warps).
#[cube]
pub(crate) fn sum_planes<F: Float>(
    sh: &Shared<[F]>,
    n_planes: usize,
    #[comptime] fixed_n_planes: u32,
) -> F {
    if comptime!(fixed_n_planes == 8u32) {
        ((sh[0usize] + sh[1usize]) + (sh[2usize] + sh[3usize]))
            + ((sh[4usize] + sh[5usize]) + (sh[6usize] + sh[7usize]))
    } else if comptime!(fixed_n_planes == 4u32) {
        (sh[0usize] + sh[1usize]) + (sh[2usize] + sh[3usize])
    } else {
        let mut acc = F::new(0.0_f32);
        for p in 0..n_planes {
            acc += sh[p];
        }
        acc
    }
}
