//! Geometry shared by the audible circular membrane and plate modes.

use std::f64::consts::PI;

/// Evaluates an integer-order Bessel function by its convergent power series.
fn bessel(order: usize, x: f64) -> f64 {
    let mut term = 1.0;
    for k in 1..=order {
        term *= x / (2.0 * k as f64);
    }
    let mut sum = term;
    for k in 1..100 {
        term *= -0.25 * x * x / (k * (k + order)) as f64;
        sum += term;
        if term.abs() < 1e-16 * sum.abs().max(1e-20) {
            break;
        }
    }
    sum
}

/// Generates the first eight radial roots for eight azimuthal orders.
///
/// These are dimensionless geometry coefficients. MIDI tuning is calculated
/// independently from equal temperament in the voice configuration.
pub(crate) fn circular_roots() -> [f64; 64] {
    let mut roots = [0.0; 64];
    for order in 0..8 {
        let mut low = (order as f64).max(0.01);
        let mut low_value = bessel(order, low);
        for radial in 0..8 {
            let mut high = low + PI / 8.0;
            while low_value * bessel(order, high) > 0.0 {
                high += PI / 8.0;
            }
            for _ in 0..32 {
                let middle = (low + high) * 0.5;
                if low_value * bessel(order, middle) > 0.0 {
                    low = middle;
                    low_value = bessel(order, low);
                } else {
                    high = middle;
                }
            }
            roots[order * 8 + radial] = (low + high) * 0.5;
            low = high + 0.01;
            low_value = bessel(order, low);
        }
    }
    roots.sort_unstable_by(f64::total_cmp);
    roots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_geometry_matches_known_bessel_roots() {
        let roots = circular_roots();
        assert!((roots[0] - 2.404_825_558).abs() < 1e-7);
        assert!((roots[1] / roots[0] - 1.593_34).abs() < 1e-5);
        assert!(roots.windows(2).all(|pair| pair[1] > pair[0]));
    }
}
