//! Mass-normalized axisymmetric shallow-shell Galerkin tables.
//!
//! The radial basis is made from circular Bessel eigenfunctions and all overlap
//! coefficients are evaluated by deterministic Gauss-Legendre quadrature.  This
//! module is deliberately independent of the instrument layer so the cold-path
//! compiler can be reused by CPU and GPU table exporters.

use crate::math::geometry::{axisymmetric_selection_allowed, bessel_j, bessel_j_roots};
use std::f64::consts::PI;

/// Physical shell data required by the Galerkin compiler.
#[derive(Clone, Copy, Debug)]
pub struct ShellPhysicalParameters {
    /// Shell radius in metres.
    pub radius_m: f64,
    /// Shell thickness in metres.
    pub thickness_m: f64,
    /// Spherical curvature radius in metres (must be at least `radius_m`).
    pub curvature_radius_m: f64,
    /// Young's modulus in pascals.
    pub youngs_modulus_pa: f64,
    /// Poisson ratio of the shell material.
    pub poisson_ratio: f64,
    /// Material density in kilograms per cubic metre.
    pub density_kg_m3: f64,
}

/// Ordered circular flexural mode descriptor.
#[derive(Clone, Copy, Debug)]
pub struct ShellFlexuralMode {
    /// Azimuthal nodal diameter index.
    pub azimuthal_m: usize,
    /// Radial Bessel root index.
    pub radial_n: usize,
    /// Flexural frequency in hertz.
    pub frequency_hz: f64,
}

/// Ordered circular Airy stress mode descriptor.
#[derive(Clone, Copy, Debug)]
pub struct ShellAiryMode {
    /// Airy stress azimuthal index.
    pub azimuthal_m: usize,
    /// Airy radial Bessel root index.
    pub radial_n: usize,
}

/// Mass-normalized Galerkin coefficients for a shallow spherical shell.
#[derive(Clone, Debug)]
pub struct ShellGalerkinTables {
    /// Positive Airy modal stiffnesses.
    pub mu_p: Vec<f64>,
    /// Quadratic overlap triples `(p, j, k, Gamma)`.
    pub quadratic: Vec<(usize, usize, usize, f64)>,
    /// Linear curvature overlaps `(p, k, kappa)`.
    pub curvature: Vec<(usize, usize, f64)>,
}

/// Generates the lowest physical circular shallow-shell modes from Bessel roots.
pub fn generate_shallow_shell_modes(
    physical: ShellPhysicalParameters,
    max_modes: usize,
) -> Result<Vec<ShellFlexuralMode>, &'static str> {
    generate_shallow_shell_modes_below(physical, max_modes, f64::INFINITY)
}

/// Generates the lowest modes whose physical dispersion lies below `max_frequency_hz`.
pub fn generate_shallow_shell_modes_below(
    physical: ShellPhysicalParameters,
    max_modes: usize,
    max_frequency_hz: f64,
) -> Result<Vec<ShellFlexuralMode>, &'static str> {
    validate_physical_parameters(physical)?;
    if !max_frequency_hz.is_finite() && max_frequency_hz != f64::INFINITY {
        return Err("invalid modal frequency cutoff");
    }
    let roots = bessel_j_roots(40, 32);
    let bending_rigidity = physical.youngs_modulus_pa * physical.thickness_m.powi(3)
        / (12.0 * (1.0 - physical.poisson_ratio * physical.poisson_ratio));
    let areal_mass = physical.density_kg_m3 * physical.thickness_m;
    let curvature = physical.youngs_modulus_pa / physical.density_kg_m3
        * shallow_shell_curvature(physical).powi(2);
    let mut candidates = Vec::with_capacity(roots.len());
    for root in roots {
        let flexural = bending_rigidity / areal_mass * (root.root / physical.radius_m).powi(4);
        let frequency_hz = (flexural + curvature).sqrt() / (2.0 * PI);
        if frequency_hz <= max_frequency_hz {
            candidates.push(ShellFlexuralMode {
                azimuthal_m: root.azimuthal_m,
                radial_n: root.radial_n,
                frequency_hz,
            });
        }
    }
    candidates.sort_by(|left, right| left.frequency_hz.total_cmp(&right.frequency_hz));
    candidates.truncate(max_modes);
    Ok(candidates)
}

///
/// The bracket is the cylindrical von Kármán/Monge-Ampère radial bracket after
/// azimuthal projection.  The explicit symmetric average makes the reciprocal
/// `j <-> k` symmetry exact in floating-point arithmetic.
pub fn build_galerkin_tables(
    physical: ShellPhysicalParameters,
    flexural: &[ShellFlexuralMode],
    airy: &[ShellAiryMode],
    magnitude_threshold: f64,
) -> Result<ShellGalerkinTables, &'static str> {
    validate_physical_parameters(physical)?;
    let magnitude_threshold = magnitude_threshold.max(1.0e-10);
    let quadrature = gauss_legendre_64();
    let max_order = flexural
        .iter()
        .map(|mode| mode.azimuthal_m)
        .chain(airy.iter().map(|mode| mode.azimuthal_m))
        .max()
        .unwrap_or(0);
    let max_radial = flexural
        .iter()
        .map(|mode| mode.radial_n)
        .chain(airy.iter().map(|mode| mode.radial_n))
        .max()
        .unwrap_or(1);
    let roots = bessel_j_roots(max_order, max_radial);
    let mut flex_shapes = Vec::with_capacity(flexural.len());
    for mode in flexural {
        let root = root_for(&roots, mode.azimuthal_m, mode.radial_n)?;
        let values = normalized_radial_shape(mode.azimuthal_m, root, physical, &quadrature);
        flex_shapes.push((mode.azimuthal_m, values));
    }
    let mut airy_shapes = Vec::with_capacity(airy.len());
    for mode in airy {
        let root = root_for(&roots, mode.azimuthal_m, mode.radial_n)?;
        let values = normalized_radial_shape(mode.azimuthal_m, root, physical, &quadrature);
        airy_shapes.push((mode.azimuthal_m, values));
    }

    let membrane_modulus = physical.youngs_modulus_pa * physical.thickness_m
        / (1.0 - physical.poisson_ratio * physical.poisson_ratio);
    let mut mu_p = Vec::with_capacity(airy.len());
    for (_, shape) in &airy_shapes {
        let norm = weighted_norm(&shape.value, &quadrature, physical.radius_m);
        let stiffness = membrane_modulus * norm / physical.radius_m.powi(2);
        mu_p.push(stiffness);
    }

    let mut quadratic = Vec::new();
    for (p, &(m_p, ref phi)) in airy_shapes.iter().enumerate() {
        let mut row = Vec::new();
        for (j, &(m_j, ref w_j)) in flex_shapes.iter().enumerate() {
            for (k, &(m_k, ref w_k)) in flex_shapes.iter().enumerate().skip(j) {
                if !axisymmetric_selection_allowed(m_p, m_j, m_k) {
                    continue;
                }
                let overlap = bracket_overlap(
                    m_p,
                    m_j,
                    m_k,
                    &phi.value,
                    w_j,
                    w_k,
                    &quadrature,
                    physical.radius_m,
                );
                if overlap.abs() > magnitude_threshold {
                    row.push((j, k, overlap));
                }
            }
        }
        quadratic.extend(row.into_iter().map(|(j, k, value)| (p, j, k, value)));
    }

    let curvature_scale = physical.youngs_modulus_pa / physical.density_kg_m3
        * shallow_shell_curvature(physical).powi(2);
    let mut curvature = Vec::new();
    for (p, (_, phi)) in airy_shapes.iter().enumerate() {
        for (k, &(m_k, ref w_k)) in flex_shapes.iter().enumerate() {
            if m_k != airy[p].azimuthal_m {
                continue;
            }
            let overlap = weighted_product(&phi.value, &w_k.value, &quadrature, physical.radius_m);
            let value = curvature_scale * overlap;
            if value.abs() > magnitude_threshold {
                curvature.push((p, k, value));
            }
        }
    }
    Ok(ShellGalerkinTables {
        mu_p,
        quadratic,
        curvature,
    })
}

fn root_for(
    roots: &[crate::math::geometry::CircularModeRoot],
    azimuthal_m: usize,
    radial_n: usize,
) -> Result<f64, &'static str> {
    roots
        .iter()
        .find(|candidate| candidate.azimuthal_m == azimuthal_m && candidate.radial_n == radial_n)
        .map(|candidate| candidate.root)
        .filter(|root| root.is_finite() && *root > 0.0)
        .ok_or("missing deterministic Bessel root")
}

fn shallow_shell_curvature(physical: ShellPhysicalParameters) -> f64 {
    1.0 / physical.curvature_radius_m
}

fn validate_physical_parameters(physical: ShellPhysicalParameters) -> Result<(), &'static str> {
    if !physical.radius_m.is_finite()
        || !physical.thickness_m.is_finite()
        || !physical.curvature_radius_m.is_finite()
        || !physical.youngs_modulus_pa.is_finite()
        || !physical.density_kg_m3.is_finite()
        || !physical.poisson_ratio.is_finite()
        || physical.radius_m <= 0.0
        || physical.thickness_m <= 0.0
        || physical.curvature_radius_m < physical.radius_m
        || physical.youngs_modulus_pa <= 0.0
        || physical.density_kg_m3 <= 0.0
        || !(0.0 < physical.poisson_ratio && physical.poisson_ratio < 0.5)
    {
        return Err("invalid positive SI shell parameters");
    }
    Ok(())
}

/// Evaluates one mass-normalized cylindrical Monge-Ampere overlap directly.
pub fn evaluate_overlap(
    physical: ShellPhysicalParameters,
    airy: ShellAiryMode,
    left: ShellFlexuralMode,
    right: ShellFlexuralMode,
) -> Result<f64, &'static str> {
    validate_physical_parameters(physical)?;
    if !axisymmetric_selection_allowed(airy.azimuthal_m, left.azimuthal_m, right.azimuthal_m) {
        return Ok(0.0);
    }
    let roots = bessel_j_roots(
        airy.azimuthal_m
            .max(left.azimuthal_m)
            .max(right.azimuthal_m),
        airy.radial_n.max(left.radial_n).max(right.radial_n),
    );
    let root = |m: usize, n: usize| root_for(&roots, m, n);
    let quadrature = gauss_legendre_64();
    let phi = normalized_radial_shape(
        airy.azimuthal_m,
        root(airy.azimuthal_m, airy.radial_n)?,
        physical,
        &quadrature,
    );
    let w_left = normalized_radial_shape(
        left.azimuthal_m,
        root(left.azimuthal_m, left.radial_n)?,
        physical,
        &quadrature,
    );
    let w_right = normalized_radial_shape(
        right.azimuthal_m,
        root(right.azimuthal_m, right.radial_n)?,
        physical,
        &quadrature,
    );
    Ok(bracket_overlap(
        airy.azimuthal_m,
        left.azimuthal_m,
        right.azimuthal_m,
        &phi.value,
        &w_left,
        &w_right,
        &quadrature,
        physical.radius_m,
    ))
}
#[derive(Clone, Debug)]
struct RadialShape {
    value: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
}

fn normalized_radial_shape(
    order: usize,
    root: f64,
    physical: ShellPhysicalParameters,
    quadrature: &[(f64, f64)],
) -> RadialShape {
    let alpha = root / physical.radius_m;
    let mut value = Vec::with_capacity(quadrature.len());
    let mut first = Vec::with_capacity(quadrature.len());
    let mut second = Vec::with_capacity(quadrature.len());
    for &(x, _) in quadrature {
        let radius = (physical.radius_m * x).max(f64::MIN_POSITIVE);
        let argument = alpha * radius;
        let j_m = bessel_j(order, argument);
        let j_next = bessel_j(order + 1, argument);
        let derivative = if order == 0 {
            -alpha * j_next
        } else {
            (order as f64 / radius) * j_m - alpha * j_next
        };
        let second_derivative = -(alpha * alpha - (order * order) as f64 / (radius * radius)) * j_m
            - derivative / radius;
        value.push(j_m);
        first.push(derivative);
        second.push(second_derivative);
    }
    let angular_norm = if order == 0 { 2.0 * PI } else { PI };
    let mass_density = angular_norm * physical.density_kg_m3 * physical.thickness_m;
    let norm = mass_density
        * value
            .iter()
            .zip(quadrature)
            .map(|(&v, &(x, w))| w * x * v * v)
            .sum::<f64>()
        * physical.radius_m
        * physical.radius_m;
    let scale = norm.max(f64::MIN_POSITIVE).sqrt().recip();
    for samples in [&mut value, &mut first, &mut second] {
        for sample in samples.iter_mut() {
            *sample *= scale;
        }
    }
    RadialShape {
        value,
        first,
        second,
    }
}

fn weighted_norm(shape: &[f64], quadrature: &[(f64, f64)], radius: f64) -> f64 {
    shape
        .iter()
        .zip(quadrature)
        .map(|(&v, &(x, w))| w * x * v * v)
        .sum::<f64>()
        * radius
        * radius
}

fn weighted_product(a: &[f64], b: &[f64], quadrature: &[(f64, f64)], radius: f64) -> f64 {
    a.iter()
        .zip(b)
        .zip(quadrature)
        .map(|((&x, &y), &(r, w))| w * r * x * y)
        .sum::<f64>()
        * radius
        * radius
}

#[allow(clippy::too_many_arguments)]
fn bracket_overlap(
    m_p: usize,
    m_j: usize,
    m_k: usize,
    phi: &[f64],
    w_j: &RadialShape,
    w_k: &RadialShape,
    quadrature: &[(f64, f64)],
    radius: f64,
) -> f64 {
    let angular_ccc = angular_cos_cos_cos(m_p, m_j, m_k);
    let angular_css = angular_cos_sin_sin(m_p, m_j, m_k);
    let mut sum = 0.0;
    for index in 0..quadrature.len() {
        let (r_fraction, weight) = quadrature[index];
        let r = r_fraction * radius;
        let radial_cc = w_j.second[index]
            * (w_k.first[index] / r - (m_k * m_k) as f64 * w_k.value[index] / (r * r))
            + w_k.second[index]
                * (w_j.first[index] / r - (m_j * m_j) as f64 * w_j.value[index] / (r * r));
        let left_mixed =
            -((m_j as f64) * w_j.first[index] / r - (m_j as f64) * w_j.value[index] / (r * r));
        let right_mixed =
            -((m_k as f64) * w_k.first[index] / r - (m_k as f64) * w_k.value[index] / (r * r));
        let radial_ss = -2.0 * left_mixed * right_mixed;
        sum +=
            weight * r_fraction * phi[index] * (angular_ccc * radial_cc + angular_css * radial_ss);
    }
    sum * radius * radius
}

fn angular_cos_cos_cos(m_p: usize, m_j: usize, m_k: usize) -> f64 {
    let mut count = 0_u32;
    for sp in [-1_i32, 1] {
        for sj in [-1_i32, 1] {
            for sk in [-1_i32, 1] {
                if sp * m_p as i32 + sj * m_j as i32 + sk * m_k as i32 == 0 {
                    count += 1;
                }
            }
        }
    }
    f64::from(count) * PI / 4.0
}

fn angular_cos_sin_sin(m_p: usize, m_j: usize, m_k: usize) -> f64 {
    let mut sum = 0_i32;
    for sp in [-1_i32, 1] {
        for sj in [-1_i32, 1] {
            for sk in [-1_i32, 1] {
                if sp * m_p as i32 + sj * m_j as i32 + sk * m_k as i32 == 0 {
                    sum -= sj * sk;
                }
            }
        }
    }
    f64::from(sum) * PI / 4.0
}

fn gauss_legendre_64() -> Vec<(f64, f64)> {
    let n = 64;
    let mut result = Vec::with_capacity(n);
    for i in 0..n / 2 {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..16 {
            let (mut p0, mut p1) = (1.0, z);
            for degree in 2..=n {
                let p2 =
                    ((2 * degree - 1) as f64 * z * p1 - (degree - 1) as f64 * p0) / degree as f64;
                p0 = p1;
                p1 = p2;
            }
            derivative = n as f64 * (z * p1 - p0) / (z * z - 1.0);
            let next = z - p1 / derivative;
            if (next - z).abs() <= 1.0e-14 {
                z = next;
                break;
            }
            z = next;
        }
        let weight = 2.0 / ((1.0 - z * z) * derivative * derivative);
        result.push(((1.0 - z) * 0.5, weight * 0.5));
        result.push(((1.0 + z) * 0.5, weight * 0.5));
    }
    result.sort_by(|a, b| a.0.total_cmp(&b.0));
    result
}
