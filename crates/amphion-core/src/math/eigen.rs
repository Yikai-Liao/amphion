//! Clean-room dense symmetric linear algebra and eigensolvers in safe Rust.
//!
//! Provides Cholesky factorization, lower-triangular inversion, Wilkinson
//! Householder tridiagonalization (`tred2`), and implicit QL (`tql2`) for
//! Rayleigh-Ritz plate, bar, and cavity eigenproblems.

/// Computes the lower-triangular Cholesky factor `L` of symmetric positive-definite `m = L * L^T`.
///
/// The matrix `m` is row-major with length `n * n`.
pub fn cholesky_lower(n: usize, m: &[f64]) -> Result<Vec<f64>, &'static str> {
    if m.len() != n * n {
        return Err("matrix slice length must equal n * n");
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = m[i * n + j];
            if !sum.is_finite() {
                return Err("matrix contains non-finite entry");
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 {
                    return Err("matrix is not strictly positive definite");
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Computes Cholesky factor `L` clamping tiny numerical diagonals to `min_diag` for stiff FEM bases.
pub fn cholesky_lower_clamped(
    n: usize,
    m: &[f64],
    min_diag: f64,
) -> Result<Vec<f64>, &'static str> {
    if m.len() != n * n {
        return Err("matrix slice length must equal n * n");
    }
    let floor = min_diag.max(1e-30);
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = m[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + i] = sum.max(floor).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Computes the exact inverse `L^{-1}` of a nonsingular lower-triangular matrix `l` (`n x n`).
pub fn invert_lower_triangular(n: usize, l: &[f64]) -> Result<Vec<f64>, &'static str> {
    if l.len() != n * n {
        return Err("triangular matrix slice length must equal n * n");
    }
    let mut inv = vec![0.0_f64; n * n];
    for i in 0..n {
        let diag = l[i * n + i];
        if !diag.is_finite() || diag.abs() <= 1e-30 {
            return Err("lower-triangular matrix is singular");
        }
        inv[i * n + i] = 1.0 / diag;
        for j in 0..i {
            let mut sum = 0.0_f64;
            for k in j..i {
                sum -= l[i * n + k] * inv[k * n + j];
            }
            inv[i * n + j] = sum / diag;
        }
    }
    Ok(inv)
}

/// Solves the dense symmetric eigenproblem `A * v = lambda * v` using Householder `tred2` + implicit QL `tql2`.
///
/// Returns `(eigenvalues_ascending, eigenvectors_col_major)` where eigenvector `k` occupies
/// `evecs[k * n .. (k + 1) * n]`.
pub fn symmetric_eigen_tred2_tql2(
    n: usize,
    a_in: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if a_in.len() != n * n {
        return Err("matrix slice length must equal n * n");
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if !a_in.iter().all(|v| v.is_finite()) {
        return Err("matrix contains non-finite entry");
    }
    let mut z = a_in.to_vec();
    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];
    tridiagonalize_householder(n, &mut z, &mut d, &mut e);
    accumulate_householder_q(n, &mut z, &mut d, &mut e);
    implicit_ql_tridiag(n, &mut z, &mut d, &mut e);
    Ok(sort_eigenpairs(n, &d, &z))
}

/// Solves the symmetric generalized eigenproblem `K * xi = lambda * M * xi` (`M` SPD).
///
/// Returns `(eigenvalues_ascending, xi_col_major)` normalized so `xi_j^T * M * xi_k = delta_jk`.
pub fn solve_generalized_symmetric_eigen(
    n: usize,
    k_mat: &[f64],
    m_mat: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    let l = cholesky_lower(n, m_mat)?;
    let l_inv = invert_lower_triangular(n, &l)?;
    // Form B = L^{-1} * K * L^{-T} in two triangular multiplies.
    let mut tmp = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..=i {
                acc += l_inv[i * n + p] * k_mat[p * n + j];
            }
            tmp[i * n + j] = acc;
        }
    }
    let mut reduced = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut acc = 0.0_f64;
            for p in 0..=j {
                acc += tmp[i * n + p] * l_inv[j * n + p];
            }
            reduced[i * n + j] = acc;
            reduced[j * n + i] = acc;
        }
    }
    let (evals, y_cols) = symmetric_eigen_tred2_tql2(n, &reduced)?;
    let mut xi_cols = vec![0.0_f64; n * n];
    for mode in 0..n {
        let y_slice = &y_cols[mode * n..(mode + 1) * n];
        let xi_slice = &mut xi_cols[mode * n..(mode + 1) * n];
        // xi = L^{-T} * y
        for row in 0..n {
            let mut acc = 0.0_f64;
            for col in row..n {
                acc += l_inv[col * n + row] * y_slice[col];
            }
            xi_slice[row] = acc;
        }
    }
    Ok((evals, xi_cols))
}

fn tridiagonalize_householder(n: usize, z: &mut [f64], d: &mut [f64], e: &mut [f64]) {
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
            if scale == 0.0 {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l {
                    z[i * n + k] /= scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                let f = z[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                let mut f_acc = 0.0_f64;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j] / h;
                    let mut g_acc = 0.0_f64;
                    for k in 0..=j {
                        g_acc += z[j * n + k] * z[i * n + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * n + j] * z[i * n + k];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i * n + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_j = z[i * n + j];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        z[j * n + k] -= f_j * e[k] + g_j * z[i * n + k];
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
}

fn accumulate_householder_q(n: usize, z: &mut [f64], d: &mut [f64], e: &mut [f64]) {
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        if d[i] != 0.0 && i > 0 {
            for j in 0..i {
                let mut g = 0.0_f64;
                for k in 0..i {
                    g += z[i * n + k] * z[k * n + j];
                }
                for k in 0..i {
                    z[k * n + j] -= g * z[k * n + i];
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for j in 0..i {
            z[j * n + i] = 0.0;
            z[i * n + j] = 0.0;
        }
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
}

fn implicit_ql_tridiag(n: usize, z: &mut [f64], d: &mut [f64], e: &mut [f64]) {
    for l in 0..n {
        let mut iter = 0_usize;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= 1e-14 * dd {
                    break;
                }
                m += 1;
            }
            if m == l || iter >= 80 {
                break;
            }
            iter += 1;
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            let sign_r = if g >= 0.0 { r } else { -r };
            g = d[m] - d[l] + e[l] / (g + sign_r);
            let (mut s, mut c, mut p) = (1.0_f64, 1.0_f64, 0.0_f64);
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for k in 0..n {
                    let fz = z[k * n + i + 1];
                    z[k * n + i + 1] = s * z[k * n + i] + c * fz;
                    z[k * n + i] = c * z[k * n + i] - s * fz;
                }
            }
            if r == 0.0 {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

fn sort_eigenpairs(n: usize, d: &[f64], z: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));
    let mut evals = vec![0.0_f64; n];
    let mut evecs_col = vec![0.0_f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        evals[new_col] = d[old_col];
        for row in 0..n {
            evecs_col[new_col * n + row] = z[row * n + old_col];
        }
    }
    (evals, evecs_col)
}
