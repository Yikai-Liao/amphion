//! A new stopped point changes the set of admissible standing waves.
//!
//! We project mass-normalized velocity (sine basis) and strain (cosine
//! basis) on the shared part of the old/new string, with origin at the
//! bridge. The unplayed interval is released into the hand. This is a
//! contraction between two finite L2 projections, including truncation.
//! It is only used for a *discrete* change of finger. Slow continuous
//! slides and finger rolls retain the moving-coordinate solution.
//! The strain approximation neglects bending energy in the change of basis.
use super::{
    geometry::BuiltString,
    params::{STRING_TORS_MODES, STRING_TRANS_MODES},
};
use std::f64::consts::PI;

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-7 {
        1. - x * x / 6.
    } else {
        x.sin() / x
    }
}

fn project<const N: usize>(q: &mut [f64], p: &mut [f64], r: f64) -> f64 {
    // r = L_new / L_old. The standing waves in the bank are referenced
    // to the opposite endpoint, hence the alternating sign.
    let common = 1.0_f64.min(r);
    let scale = common / r.sqrt();
    let mut out_p = [0.0; N];
    let mut out_q = [0.0; N];
    let mut lost = 0.0;
    for i in 0..N {
        let a = PI * ((i + 1) as f64) * common / r;
        for j in 0..N {
            let b = PI * ((j + 1) as f64) * common;
            let diff = sinc(a - b);
            let sum = sinc(a + b);
            let w = if (i + j) % 2 == 0 { scale } else { -scale };
            out_p[i] += w * (diff - sum) * p[j];
            out_q[i] += w * (diff + sum) * q[j];
        }
        lost += 0.5 * (p[i] * p[i] + q[i] * q[i] - out_p[i] * out_p[i] - out_q[i] * out_q[i]);
    }
    p[..N].copy_from_slice(&out_p);
    q[..N].copy_from_slice(&out_q);
    lost.max(0.)
}

pub(super) fn change_stop(st: &mut BuiltString, ratio: f64) -> f64 {
    let k = STRING_TRANS_MODES;
    let (q, p) = (&mut st.bank.q, &mut st.bank.p);
    project::<STRING_TRANS_MODES>(q, p, ratio)
        + project::<STRING_TORS_MODES>(&mut q[k..], &mut p[k..], ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_does_not_inject_energy() {
        for r in [0.34, 0.71, 0.91, 1.0, 1.12, 1.53, 2.8] {
            let mut p: [f64; 36] = core::array::from_fn(|i| ((7 * i + 2) as f64).sin());
            let mut q: [f64; 36] = core::array::from_fn(|i| ((13 * i + 1) as f64).cos());
            let e = |x: &[f64], y: &[f64]| x.iter().chain(y).map(|v| v * v * 0.5).sum::<f64>();
            let old = e(&p, &q);
            let lost = project::<36>(&mut q, &mut p, r);
            assert!((old - e(&p, &q) - lost).abs() < 1e-12 && lost >= 0.);
        }
    }
}
