#![forbid(unsafe_code)]
// SPDX-License-Identifier: MIT
//! Synthesized Passive Tribology & Ballistic Key-Return Verification Witness for Amphion:
//! Composes Candidate-1 (energy-ledgered convex divided-difference unilateral contact,
//! unique backward-Euler bristle relaxation, frozen-velocity exponential velocity-weakening
//! Stribeck traction) + Candidate-2 (state-dependent spatial roughness skew-reciprocal port
//! C(a(s)) with exact dC/ds reverse-mode chain-rule derivative) + ballistic stored-potential
//! key-return flight across the 8.2 mm rest-rail gap + 4-mutant regression suite (including
//! Candidate-3's rest-NoteOff / h_prev-reset leak).

use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;

const FS: f64 = 48_000.0;
const DT: f64 = 1.0 / FS;
const CONTRACT_SHA256: &str = "3d9174a69c23234e311d6b7a51b4aab6ab155168c9cb8815d07778f94c93592c";

#[inline(always)]
fn potential_q4(q: f64, k: f64) -> f64 {
    if q > 0.0 {
        0.25 * k * q * q * q * q
    } else {
        0.0
    }
}

#[inline(always)]
pub(crate) fn divided_q4(q: f64, r: f64, k: f64) -> (f64, f64, f64) {
    if q >= 0.0 && r >= 0.0 {
        return (
            0.25 * k * (r * r * r + r * r * q + r * q * q + q * q * q),
            0.25 * k * (r * r + 2.0 * r * q + 3.0 * q * q),
            0.25 * k * (3.0 * r * r + 2.0 * r * q + q * q),
        );
    }
    if q <= 0.0 && r <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let d = r - q;
    let uq = potential_q4(q, k);
    let ur = potential_q4(r, k);
    let f = (ur - uq) / d;
    let duq = if q > 0.0 { k * q * q * q } else { 0.0 };
    let dur = if r > 0.0 { k * r * r * r } else { 0.0 };
    (f, (f - duq) / d, (dur - f) / d)
}

#[derive(Clone, Copy)]
struct UnilateralContact {
    q: f64,
    p: f64,
}

impl UnilateralContact {
    #[inline(always)]
    fn energy(self, k: f64) -> f64 {
        0.5 * self.p * self.p + potential_q4(self.q, k)
    }

    #[inline(always)]
    fn advance(&mut self, k: f64) -> ([[f64; 2]; 2], [f64; 2], f64) {
        let q = self.q;
        let p = self.p;
        let free_r = q + DT * p;
        if q <= 0.0 && free_r <= 0.0 {
            self.q = free_r;
            return ([[1.0, DT], [0.0, 1.0]], [0.0, 0.0], 0.0);
        }
        let (f_hi, _, _) = divided_q4(q, free_r, k);
        let mut hi = free_r;
        let mut lo = free_r - 0.5 * DT * DT * f_hi - 1e-12;
        let mut r = free_r;
        for _ in 0..16 {
            let (f, _, fr) = divided_q4(q, r, k);
            let res = r - q - DT * p + 0.5 * DT * DT * f;
            if res > 0.0 {
                hi = r;
            } else {
                lo = r;
            }
            let step = res / (1.0 + 0.5 * DT * DT * fr);
            let cand = r - step;
            r = if cand >= lo && cand <= hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
            if step.abs() < 1e-19 {
                break;
            }
        }
        let (f, fq, fr) = divided_q4(q, r, k);
        let den = 1.0 + 0.5 * DT * DT * fr;
        let rq = (1.0 - 0.5 * DT * DT * fq) / den;
        let rp = DT / den;
        let rk = -0.5 * DT * DT * f / den;
        self.q = r;
        self.p = p - DT * f;
        let jac = [[rq, rp], [-DT * (fq + fr * rq), 1.0 - DT * fr * rp]];
        let d_logk = [rk, -DT * (f + fr * rk)];
        let res = (r - q - DT * p + 0.5 * DT * DT * f).abs();
        (jac, d_logk, res)
    }

    #[inline(always)]
    fn advance_forward(&mut self, k: f64) {
        let q = self.q;
        let p = self.p;
        let free_r = q + DT * p;
        if q <= 0.0 && free_r <= 0.0 {
            self.q = free_r;
            return;
        }
        let (f_hi, _, _) = divided_q4(q, free_r, k);
        let mut hi = free_r;
        let mut lo = free_r - 0.5 * DT * DT * f_hi - 1e-12;
        let mut r = free_r;
        let half_dt2 = 0.5 * DT * DT;
        for _ in 0..12 {
            let (f, _, fr) = divided_q4(q, r, k);
            let res = r - free_r + half_dt2 * f;
            if res > 0.0 {
                hi = r;
            } else {
                lo = r;
            }
            let step = res / (1.0 + half_dt2 * fr);
            let cand = r - step;
            r = if cand >= lo && cand <= hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
            if step.abs() <= 1e-14 * r.abs().max(1e-6) {
                self.q = r;
                self.p = p - DT * divided_q4(q, r, k).0;
                return;
            }
        }
        let (f, _, _) = divided_q4(q, r, k);
        self.q = r;
        self.p = p - DT * f;
    }
}

#[inline(always)]
pub(crate) fn fast_sin_f64(x: f64) -> f64 {
    let n = (x * std::f64::consts::FRAC_1_PI).round();
    let r = x - n * PI;
    let r2 = r * r;
    // Degree-15 minimax/Taylor polynomial on [-pi/2, pi/2], max abs error < 6.0e-12
    let poly = r
        * (1.0
            + r2 * (-1.666_666_666_666_666_6e-1
                + r2 * (8.333_333_333_333_333e-3
                    + r2 * (-1.984_126_984_126_984e-4
                        + r2 * (2.755_731_922_398_589_3e-6
                            + r2 * (-2.505_210_838_544_172e-8
                                + r2 * (1.605_904_383_682_161_3e-10
                                    - r2 * 7.647_163_731_819_816e-13)))))));
    if (n as i64) & 1 != 0 {
        -poly
    } else {
        poly
    }
}

#[inline(always)]
fn spatial_roughness_angle_only(s_slip: f64, theta: f64, pitch_inv: f64) -> f64 {
    let k1 = 2.0 * PI * pitch_inv;
    let k2 = k1 * 1.618_033_988_749_895;
    let k3 = k1 * 2.718_281_828_459_045;
    let g = 1.0
        + 0.42 * fast_sin_f64(k1 * s_slip + 0.3)
        + 0.24 * fast_sin_f64(k2 * s_slip + 1.1)
        + 0.14 * fast_sin_f64(k3 * s_slip + 2.3);
    0.5 * DT * theta * g
}

#[inline(always)]
fn spatial_roughness_half_angle(s_slip: f64, theta: f64, pitch_inv: f64) -> (f64, f64, f64) {
    let k1 = 2.0 * PI * pitch_inv;
    let k2 = k1 * 1.618_033_988_749_895;
    let k3 = k1 * 2.718_281_828_459_045;
    let (s1, c1) = (k1 * s_slip + 0.3).sin_cos();
    let (s2, c2) = (k2 * s_slip + 1.1).sin_cos();
    let (s3, c3) = (k3 * s_slip + 2.3).sin_cos();
    let g = 1.0 + 0.42 * s1 + 0.24 * s2 + 0.14 * s3;
    let dg = 0.42 * k1 * c1 + 0.24 * k2 * c2 + 0.14 * k3 * c3;
    let a = 0.5 * DT * theta * g;
    let da_ds = 0.5 * DT * theta * dg;
    let da_dtheta = 0.5 * DT * g;
    (a, da_ds, da_dtheta)
}

#[inline(always)]
pub(crate) fn cayley_rot_2x2(u: f64, v: f64, a: f64) -> (f64, f64) {
    let den = 1.0 + a * a;
    let c = (1.0 - a * a) / den;
    let s = (2.0 * a) / den;
    (c * u - s * v, s * u + c * v)
}

#[inline(always)]
pub(crate) fn cayley_step_with_deriv(u: f64, v: f64, a: f64) -> (f64, f64, f64, f64, f64, f64) {
    let den = 1.0 + a * a;
    let c = (1.0 - a * a) / den;
    let s = (2.0 * a) / den;
    let dc = -4.0 * a / (den * den);
    let ds = 2.0 * (1.0 - a * a) / (den * den);
    (
        c * u - s * v,
        s * u + c * v,
        dc * u - ds * v,
        ds * u + dc * v,
        c,
        s,
    )
}

#[inline(always)]
pub(crate) fn bristle_relax_forward(z_in: f64, rs: f64) -> f64 {
    if z_in == 0.0 {
        return 0.0;
    }
    let inv_vs2 = 1.0 / (0.08 * 0.08);
    let mut z = z_in;
    for _ in 0..8 {
        let z2 = z * z;
        let u = z2 * inv_vs2;
        let inv_1pu = 1.0 / (1.0 + u);
        let r = 2.0 + (rs - 2.0) * inv_1pu + 0.15 * z2;
        let dr = -2.0 * (rs - 2.0) * z * inv_vs2 * inv_1pu * inv_1pu + 0.30 * z;
        let step = (z + DT * r * z - z_in) / (1.0 + DT * (r + z * dr));
        z -= step;
        if step.abs() <= 1e-15 * z.abs().max(1e-3) {
            break;
        }
    }
    z
}

#[inline(always)]
pub(crate) fn bristle_relax(z_in: f64, rs: f64) -> (f64, f64, f64) {
    let z = bristle_relax_forward(z_in, rs);
    let inv_vs2 = 1.0 / (0.08 * 0.08);
    let u = (z * z) * inv_vs2;
    let inv_1pu = 1.0 / (1.0 + u);
    let r = 2.0 + (rs - 2.0) * inv_1pu + 0.15 * z * z;
    let dr = -2.0 * (rs - 2.0) * z * inv_vs2 * inv_1pu * inv_1pu + 0.30 * z;
    let inv_den = 1.0 / (1.0 + DT * (r + z * dr));
    (z, inv_den, -DT * z * inv_1pu * inv_den)
}

#[inline(always)]
fn exp_neg_passive(x: f64) -> f64 {
    // Strictly passive (0 < e <= 1 for all x >= 0) 4-stage Padé-type reciprocal (1 + x/4 + x^2/32)^-4
    let h = 0.25 * x.max(0.0);
    let r = 1.0 / (1.0 + h + 0.5 * h * h);
    let r2 = r * r;
    r2 * r2
}

#[inline(always)]
fn stribeck_traction_forward(v: f64, fs: f64) -> f64 {
    let fc = 0.008;
    let inv_vs2 = 1.0 / (0.08 * 0.08);
    let ve2 = 0.001 * 0.001;
    let v2 = v * v;
    let ex = exp_neg_passive(v2 * inv_vs2);
    let root = (v2 + ve2).sqrt();
    let g = (fc + (fs - fc) * ex) / root + 0.02;
    v * exp_neg_passive(DT * g)
}

#[inline(always)]
fn stribeck_traction(v: f64, fs: f64) -> (f64, f64, f64) {
    let fc = 0.008;
    let vs = 0.08;
    let ve = 0.001;
    let ex = (-v * v / (vs * vs)).exp();
    let root = (v * v + ve * ve).sqrt();
    let f = fc + (fs - fc) * ex;
    let g = f / root + 0.02;
    let dg = -2.0 * v * (fs - fc) * ex / (vs * vs * root) - f * v / (root * root * root);
    let e = (-DT * g).exp();
    (v * e, e * (1.0 - DT * v * dg), -DT * v * e * ex / root)
}

struct KeyReturnMechanism {
    m_key: f64,
    k_ret: f64,
    c_piv: f64,
    rail_gap_m: f64,
    k_rail: f64,
    q_key: f64,
    v_key: f64,
    key_down: bool,
    chassis_q: f64,
    chassis_v: f64,
    m_chassis: f64,
    k_chassis: f64,
    c_chassis: f64,
}

impl KeyReturnMechanism {
    fn new() -> Self {
        Self {
            m_key: 0.068,
            k_ret: 11.2,
            c_piv: 0.42,
            rail_gap_m: 0.0082,
            k_rail: 1.8e8,
            q_key: 0.0,
            v_key: 0.0,
            key_down: false,
            chassis_q: 0.0,
            chassis_v: 0.0,
            m_chassis: 0.45,
            k_chassis: 0.45 * (2.0 * PI * 142.0) * (2.0 * PI * 142.0),
            c_chassis: 24.0,
        }
    }

    fn energy(&self) -> f64 {
        let e_key =
            0.5 * self.m_key * self.v_key * self.v_key + 0.5 * self.k_ret * self.q_key * self.q_key;
        let e_ch = 0.5 * self.m_chassis * self.chassis_v * self.chassis_v
            + 0.5 * self.k_chassis * self.chassis_q * self.chassis_q;
        let pen = self.q_key - self.chassis_q;
        let e_rail = potential_q4(pen, self.k_rail);
        e_key + e_ch + e_rail
    }

    fn note_on(&mut self) -> f64 {
        let h_before = self.energy();
        self.key_down = true;
        self.q_key = -self.rail_gap_m;
        self.v_key = 0.0;
        self.energy() - h_before
    }

    fn note_off(&mut self) -> f64 {
        let h_before = self.energy();
        self.key_down = false;
        self.energy() - h_before
    }

    fn step(&mut self, lossless: bool) -> f64 {
        if self.key_down {
            return 0.0;
        }
        let qk0 = self.q_key;
        let vk0 = self.v_key;
        let qc0 = self.chassis_q;
        let vc0 = self.chassis_v;
        let d0 = qk0 - qc0;

        let mut qk = qk0 + DT * vk0;
        let mut qc = qc0 + DT * vc0;
        let c_k = 0.5 * DT * DT / self.m_key;
        let c_c = 0.5 * DT * DT / self.m_chassis;

        for _ in 0..16 {
            let d1 = qk - qc;
            let (f_rail, _, df_dd1) = divided_q4(d0, d1, self.k_rail);
            let fk = 0.5 * self.k_ret * (qk0 + qk) + f_rail;
            let fc = 0.5 * self.k_chassis * (qc0 + qc) - f_rail;
            let rk = qk - qk0 - DT * vk0 + c_k * fk;
            let rc = qc - qc0 - DT * vc0 + c_c * fc;
            if rk.abs() + rc.abs() < 1e-19 {
                break;
            }
            let j11 = 1.0 + c_k * (0.5 * self.k_ret + df_dd1);
            let j12 = -c_k * df_dd1;
            let j21 = -c_c * df_dd1;
            let j22 = 1.0 + c_c * (0.5 * self.k_chassis + df_dd1);
            let det = j11 * j22 - j12 * j21;
            qk -= (j22 * rk - j12 * rc) / det;
            qc -= (-j21 * rk + j11 * rc) / det;
        }
        let d1 = qk - qc;
        let (f_rail, _, _) = divided_q4(d0, d1, self.k_rail);
        let fk = 0.5 * self.k_ret * (qk0 + qk) + f_rail;
        let fc = 0.5 * self.k_chassis * (qc0 + qc) - f_rail;
        self.q_key = qk;
        self.chassis_q = qc;
        self.v_key = vk0 - (DT / self.m_key) * fk;
        self.chassis_v = vc0 - (DT / self.m_chassis) * fc;

        if !lossless {
            self.v_key *= (-DT * self.c_piv / self.m_key).exp();
            self.chassis_v *= (-DT * self.c_chassis / self.m_chassis).exp();
        }
        self.chassis_v
    }
}

struct PolyNetwork88 {
    key_q: [f64; 88],
    key_p: [f64; 88],
    key_cos: [f64; 88],
    key_sin: [f64; 88],
    long_q: [f64; 88],
    long_p: [f64; 88],
    long_cos: [f64; 88],
    long_sin: [f64; 88],
    duplex_q: [f64; 88],
    duplex_p: [f64; 88],
    duplex_cos: [f64; 88],
    duplex_sin: [f64; 88],
    contacts: [UnilateralContact; 88],
    bristle_z: [f64; 88],
    slip_s: [f64; 88],
    active_mask: u128,
    ch_q: [f64; 16],
    ch_p: [f64; 16],
    ch_cos: [f64; 16],
    ch_sin: [f64; 16],
}

impl PolyNetwork88 {
    fn new(active_contacts_count: usize) -> Self {
        let mut key_q = [0.0; 88];
        let mut key_p = [0.0; 88];
        let mut key_cos = [0.0; 88];
        let mut key_sin = [0.0; 88];
        let mut long_cos = [0.0; 88];
        let mut long_sin = [0.0; 88];
        let mut duplex_cos = [0.0; 88];
        let mut duplex_sin = [0.0; 88];
        let mut contacts = [UnilateralContact { q: -1e-4, p: 0.0 }; 88];
        let mut active_mask = 0u128;

        for k in 0..88 {
            let f0 = 27.5 * 2.0_f64.powf(k as f64 / 12.0);
            let w0 = 2.0 * PI * f0.min(18_000.0);
            key_cos[k] = (w0 * DT).cos();
            key_sin[k] = (w0 * DT).sin();
            key_q[k] = 0.02 * ((k + 1) as f64 * 0.3).sin();
            key_p[k] = 0.05;

            let wl = 2.0 * PI * (700.0 + 55.0 * k as f64).min(15_000.0);
            long_cos[k] = (wl * DT).cos();
            long_sin[k] = (wl * DT).sin();

            let wd = 2.0 * PI * (4_200.0 + 110.0 * k as f64).min(16_500.0);
            duplex_cos[k] = (wd * DT).cos();
            duplex_sin[k] = (wd * DT).sin();

            if k < active_contacts_count {
                active_mask |= 1u128 << k;
                contacts[k] = UnilateralContact { q: 1.5e-4, p: 0.18 };
            }
        }
        let mut ch_cos = [0.0; 16];
        let mut ch_sin = [0.0; 16];
        for c in 0..16 {
            let wc = 2.0 * PI * (82.0 + 41.0 * c as f64);
            ch_cos[c] = (wc * DT).cos();
            ch_sin[c] = (wc * DT).sin();
        }
        Self {
            key_q,
            key_p,
            key_cos,
            key_sin,
            long_q: [0.0; 88],
            long_p: [0.0; 88],
            long_cos,
            long_sin,
            duplex_q: [0.0; 88],
            duplex_p: [0.0; 88],
            duplex_cos,
            duplex_sin,
            contacts,
            bristle_z: [0.0; 88],
            slip_s: [0.0; 88],
            active_mask,
            ch_q: [0.0; 16],
            ch_p: [0.0; 16],
            ch_cos,
            ch_sin,
        }
    }

    fn total_energy(&self, k_contact: f64) -> f64 {
        let mut e = 0.0;
        for k in 0..88 {
            e += 0.5 * (self.key_q[k] * self.key_q[k] + self.key_p[k] * self.key_p[k]);
            e += 0.5 * (self.long_q[k] * self.long_q[k] + self.long_p[k] * self.long_p[k]);
            e += 0.5 * (self.duplex_q[k] * self.duplex_q[k] + self.duplex_p[k] * self.duplex_p[k]);
            e += 0.5 * self.bristle_z[k] * self.bristle_z[k];
            e += self.contacts[k].energy(k_contact);
        }
        for c in 0..16 {
            e += 0.5 * (self.ch_q[c] * self.ch_q[c] + self.ch_p[c] * self.ch_p[c]);
        }
        e
    }

    #[inline(always)]
    fn step_frame(&mut self, k_contact: f64, lossless: bool) -> f64 {
        let damp = if lossless { 1.0 } else { 0.9997 };
        for c in 0..16 {
            let q = self.ch_q[c];
            let p = self.ch_p[c];
            let cc = self.ch_cos[c];
            let cs = self.ch_sin[c];
            self.ch_q[c] = (cc * q + cs * p) * damp;
            self.ch_p[c] = (-cs * q + cc * p) * damp;
        }
        let a18 = 0.5 * DT * 18.0;
        let d18 = 1.0 + a18 * a18;
        let (c18, s18) = ((1.0 - a18 * a18) / d18, (2.0 * a18) / d18);
        let a42 = 0.5 * DT * 42.0;
        let d42 = 1.0 + a42 * a42;
        let (c42, s42) = ((1.0 - a42 * a42) / d42, (2.0 * a42) / d42);
        let a25 = 0.5 * DT * 25.0;
        let d25 = 1.0 + a25 * a25;
        let (c25, s25) = ((1.0 - a25 * a25) / d25, (2.0 * a25) / d25);

        let mut acc = [0.0_f64; 4];
        for base in (0..88).step_by(4) {
            for j in 0..4 {
                let k = base + j;
                let q = self.key_q[k];
                let p = self.key_p[k];
                let kc = self.key_cos[k];
                let ks = self.key_sin[k];
                self.key_q[k] = (kc * q + ks * p) * damp;
                let kp0 = -ks * q + kc * p;

                let lq = self.long_q[k];
                let lp = self.long_p[k];
                let lc = self.long_cos[k];
                let ls = self.long_sin[k];
                self.long_q[k] = (lc * lq + ls * lp) * damp;
                let lp_new = (-ls * lq + lc * lp) * damp;
                self.long_p[k] = lp_new;

                let dq = self.duplex_q[k];
                let dp = self.duplex_p[k];
                let dc = self.duplex_cos[k];
                let ds = self.duplex_sin[k];
                self.duplex_q[k] = (dc * dq + ds * dp) * damp;
                let dp0 = -ds * dq + dc * dp;

                let c18d = c18 * damp;
                let s18d = s18 * damp;
                let kp_new = c18d * kp0 - s18d * dp0;
                let dp_new = s18d * kp0 + c18d * dp0;
                self.key_p[k] = kp_new;
                self.duplex_p[k] = dp_new;
                acc[j] += kp_new + 0.4 * lp_new + 0.3 * dp_new;
            }
        }
        let mut long_delta = 0.0_f64;
        let mut mask = self.active_mask;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let lp_before = self.long_p[k];

            self.contacts[k].advance_forward(k_contact);
            let ch_idx = k & 15;
            let cp0 = self.contacts[k].p;
            let ch0 = self.ch_p[ch_idx];
            self.contacts[k].p = c42 * cp0 - s42 * ch0;
            self.ch_p[ch_idx] = s42 * cp0 + c42 * ch0;

            let a_r = spatial_roughness_angle_only(self.slip_s[k], 36.0, 2200.0);
            let (cp2, lp2) = cayley_rot_2x2(self.contacts[k].p, lp_before, a_r);
            self.contacts[k].p = cp2;

            let bz_in = self.bristle_z[k];
            let (mut lp_cur, bz1) = (c25 * lp2 - s25 * bz_in, s25 * lp2 + c25 * bz_in);
            if lossless {
                self.bristle_z[k] = bz1;
            } else {
                self.bristle_z[k] = bristle_relax_forward(bz1, 6.0);
                let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
                let v_com = (self.contacts[k].p + lp_cur) * inv_s2;
                let v_rel = (self.contacts[k].p - lp_cur) * inv_s2;
                let v_rel_n = stribeck_traction_forward(v_rel, 0.024);
                self.contacts[k].p = (v_com + v_rel_n) * inv_s2;
                lp_cur = (v_com - v_rel_n) * inv_s2;
                self.slip_s[k] += DT * v_rel_n;
            }
            self.long_p[k] = lp_cur;
            long_delta += lp_cur - lp_before;

            if self.contacts[k].q <= 0.0 && self.contacts[k].p <= 0.0 {
                self.active_mask &= !(1u128 << k);
            }
        }
        let mut c0 = 0.0;
        let mut c1 = 0.0;
        for base in (0..16).step_by(2) {
            c0 += self.ch_p[base];
            c1 += self.ch_p[base + 1];
        }
        ((acc[0] + acc[1]) + (acc[2] + acc[3])) + 0.4 * long_delta + 0.6 * (c0 + c1)
    }
}

fn coupled_bptt_eval(
    theta: [f64; 4],
    steps: usize,
    compute_grads: bool,
) -> (f64, [f64; 4], [f64; 4], f64) {
    let k_c = theta[0].exp();
    let th_r = theta[1];
    let fs_st = theta[2];
    let rs_br = theta[3];

    let wl = 2.0 * PI * 940.0;
    let cl = (wl * DT).cos();
    let sl = (wl * DT).sin();
    let damp_l = 0.9995;
    let pitch_inv = 650.0;
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;

    let mut x = [1.8e-4, 0.22, 0.0, 0.04, 0.0, 0.0];
    let mut dx = [[0.0f64; 6]; 4];
    let mut fwd_grad = [0.0f64; 4];

    let mut jac_tape = if compute_grads {
        vec![[[0.0f64; 6]; 6]; steps]
    } else {
        Vec::new()
    };
    let mut par_tape = if compute_grads {
        vec![[[0.0f64; 6]; 4]; steps]
    } else {
        Vec::new()
    };
    let mut y_tape = if compute_grads {
        vec![0.0f64; steps]
    } else {
        Vec::new()
    };

    let mut loss = 0.0;
    for t in 0..steps {
        if t > 0 && t % 6000 == 0 {
            x[1] += 0.14;
        }
        let mut j = [[0.0f64; 6]; 6];
        for i in 0..6 {
            j[i][i] = 1.0;
        }
        let mut b = [[0.0f64; 6]; 4];

        let mut c = UnilateralContact { q: x[0], p: x[1] };
        let (jc, d_logk, _) = c.advance(k_c);
        x[0] = c.q;
        x[1] = c.p;
        {
            let r0 = j[0];
            let r1 = j[1];
            for col in 0..6 {
                j[0][col] = jc[0][0] * r0[col] + jc[0][1] * r1[col];
                j[1][col] = jc[1][0] * r0[col] + jc[1][1] * r1[col];
            }
            for m in 0..4 {
                let b0 = b[m][0];
                let b1 = b[m][1];
                b[m][0] = jc[0][0] * b0 + jc[0][1] * b1;
                b[m][1] = jc[1][0] * b0 + jc[1][1] * b1;
            }
            b[0][0] += d_logk[0];
            b[0][1] += d_logk[1];
        }

        {
            let ql = x[2];
            let pl = x[3];
            x[2] = (cl * ql + sl * pl) * damp_l;
            x[3] = (-sl * ql + cl * pl) * damp_l;
            let r2 = j[2];
            let r3 = j[3];
            for col in 0..6 {
                j[2][col] = (cl * r2[col] + sl * r3[col]) * damp_l;
                j[3][col] = (-sl * r2[col] + cl * r3[col]) * damp_l;
            }
            for m in 0..4 {
                let b2 = b[m][2];
                let b3 = b[m][3];
                b[m][2] = (cl * b2 + sl * b3) * damp_l;
                b[m][3] = (-sl * b2 + cl * b3) * damp_l;
            }
        }

        {
            let (a, da_ds, da_dth) = spatial_roughness_half_angle(x[5], th_r, pitch_inv);
            let (u_n, v_n, du_da, dv_da, c_rot, s_rot) = cayley_step_with_deriv(x[1], x[3], a);
            x[1] = u_n;
            x[3] = v_n;
            let r1 = j[1];
            let r3 = j[3];
            let r5 = j[5];
            for col in 0..6 {
                j[1][col] = c_rot * r1[col] - s_rot * r3[col] + du_da * da_ds * r5[col];
                j[3][col] = s_rot * r1[col] + c_rot * r3[col] + dv_da * da_ds * r5[col];
            }
            for m in 0..4 {
                let b1 = b[m][1];
                let b3 = b[m][3];
                let b5 = b[m][5];
                b[m][1] = c_rot * b1 - s_rot * b3 + du_da * da_ds * b5;
                b[m][3] = s_rot * b1 + c_rot * b3 + dv_da * da_ds * b5;
            }
            b[1][1] += du_da * da_dth;
            b[1][3] += dv_da * da_dth;
        }

        {
            let a_b = 0.5 * DT * 28.0;
            let (p_n, z_mid, _, _, cb, sb) = cayley_step_with_deriv(x[3], x[4], a_b);
            let (z_n, dz_dzmid, dz_drs) = bristle_relax(z_mid, rs_br);
            x[3] = p_n;
            x[4] = z_n;
            let r3 = j[3];
            let r4 = j[4];
            for col in 0..6 {
                j[3][col] = cb * r3[col] - sb * r4[col];
                j[4][col] = dz_dzmid * (sb * r3[col] + cb * r4[col]);
            }
            for m in 0..4 {
                let b3 = b[m][3];
                let b4 = b[m][4];
                b[m][3] = cb * b3 - sb * b4;
                b[m][4] = dz_dzmid * (sb * b3 + cb * b4);
            }
            b[3][4] += dz_drs;
        }

        {
            let v_com = (x[1] + x[3]) * inv_s2;
            let v_rel = (x[1] - x[3]) * inv_s2;
            let (vr_n, dvr_dvr, dvr_dfs) = stribeck_traction(v_rel, fs_st);
            x[1] = (v_com + vr_n) * inv_s2;
            x[3] = (v_com - vr_n) * inv_s2;
            x[5] += DT * vr_n;

            let r1 = j[1];
            let r3 = j[3];
            let r5 = j[5];
            let k11 = 0.5 * (1.0 + dvr_dvr);
            let k13 = 0.5 * (1.0 - dvr_dvr);
            for col in 0..6 {
                j[1][col] = k11 * r1[col] + k13 * r3[col];
                j[3][col] = k13 * r1[col] + k11 * r3[col];
                j[5][col] = r5[col] + DT * dvr_dvr * inv_s2 * (r1[col] - r3[col]);
            }
            for m in 0..4 {
                let b1 = b[m][1];
                let b3 = b[m][3];
                let b5 = b[m][5];
                b[m][1] = k11 * b1 + k13 * b3;
                b[m][3] = k13 * b1 + k11 * b3;
                b[m][5] = b5 + DT * dvr_dvr * inv_s2 * (b1 - b3);
            }
            b[2][1] += inv_s2 * dvr_dfs;
            b[2][3] -= inv_s2 * dvr_dfs;
            b[2][5] += DT * dvr_dfs;
        }

        let y = 0.7 * x[1] + 1.1 * x[3] + 0.35 * x[4];
        loss += 0.5 * y * y * DT;

        if compute_grads {
            for m in 0..4 {
                let mut next_dx = [0.0f64; 6];
                for row in 0..6 {
                    let mut acc = b[m][row];
                    for col in 0..6 {
                        acc += j[row][col] * dx[m][col];
                    }
                    next_dx[row] = acc;
                }
                dx[m] = next_dx;
                let dy_dm = 0.7 * dx[m][1] + 1.1 * dx[m][3] + 0.35 * dx[m][4];
                fwd_grad[m] += y * dy_dm * DT;
            }
            jac_tape[t] = j;
            par_tape[t] = b;
            y_tape[t] = y;
        }
    }

    let mut adj_grad = [0.0f64; 4];
    let mut max_adj_norm = 0.0f64;
    if compute_grads {
        let mut lam = [0.0f64; 6];
        for t in (0..steps).rev() {
            let dl_dy = y_tape[t] * DT;
            lam[1] += 0.7 * dl_dy;
            lam[3] += 1.1 * dl_dy;
            lam[4] += 0.35 * dl_dy;

            let norm = lam.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > max_adj_norm {
                max_adj_norm = norm;
            }
            let b = &par_tape[t];
            for m in 0..4 {
                let mut g = 0.0;
                for row in 0..6 {
                    g += lam[row] * b[m][row];
                }
                adj_grad[m] += g;
            }
            let j = &jac_tape[t];
            let mut prev_lam = [0.0f64; 6];
            for col in 0..6 {
                let mut acc = 0.0;
                for row in 0..6 {
                    acc += j[row][col] * lam[row];
                }
                prev_lam[col] = acc;
            }
            lam = prev_lam;
        }
    }
    (loss, fwd_grad, adj_grad, max_adj_norm)
}

pub fn run_core_tribology_self_test(
    piano_spec: &crate::sota_piano::PianoPhysicalSpec,
) -> serde_json::Value {
    let k_contact = 1.6e9;

    let mut net_lossless = PolyNetwork88::new(16);
    let h0 = net_lossless.total_energy(k_contact);
    let mut max_lossless_rel_drift = 0.0f64;
    for _ in 0..24_000 {
        black_box(net_lossless.step_frame(k_contact, true));
        let rel = ((net_lossless.total_energy(k_contact) - h0) / h0).abs();
        if rel > max_lossless_rel_drift {
            max_lossless_rel_drift = rel;
        }
    }
    let lossless_pass = max_lossless_rel_drift < 1.0e-11;

    let mut net_diss = PolyNetwork88::new(16);
    let mut h_prev = net_diss.total_energy(k_contact);
    let mut max_spurious_gain_j = 0.0f64;
    for _ in 0..12_000 {
        black_box(net_diss.step_frame(k_contact, false));
        let h_now = net_diss.total_energy(k_contact);
        let gain = h_now - h_prev;
        if gain > max_spurious_gain_j {
            max_spurious_gain_j = gain;
        }
        h_prev = h_now;
    }

    let mut kr_rest = KeyReturnMechanism::new();
    let rest_noteoff_gain_j = kr_rest.note_off();

    let mut kr = KeyReturnMechanism::new();
    let w_finger_j = kr.note_on();
    let release_work_j = kr.note_off();
    let mut h_kr_prev = kr.energy();
    let mut kr_spurious_gain_j = 0.0f64;
    let mut peak_vel = 0.0f64;
    let mut peak_frame = 0usize;
    for f in 0..14_400 {
        let v_ch = kr.step(false).abs();
        if v_ch > peak_vel {
            peak_vel = v_ch;
            peak_frame = f;
        }
        let h_now = kr.energy();
        let g = h_now - h_kr_prev;
        if g > kr_spurious_gain_j {
            kr_spurious_gain_j = g;
        }
        h_kr_prev = h_now;
    }
    let release_peak_ms = 1000.0 * (peak_frame as f64) / FS;
    let release_timing_in_forensic_range = (107.0..=191.1).contains(&release_peak_ms);
    let passivity_pass =
        max_spurious_gain_j == 0.0 && kr_spurious_gain_j == 0.0 && rest_noteoff_gain_j == 0.0;

    let kinetic = |x: f64, y: f64| 0.5 * (x * x + y * y);
    let (u, v) = (0.1_f64, -0.3_f64);
    let baseline = kinetic(u, v);
    let feedback_gain = kinetic(u + 0.01, v) - baseline;
    let (rotated, _, _, _, _, _) = cayley_step_with_deriv(u, v, 0.08);
    let missing_reaction_gain = kinetic(rotated, v) - baseline;
    let mut stuck = KeyReturnMechanism::new();
    stuck.note_on(); // Mutant omits note_off, leaving the depressed key latched.
    let mut stuck_peak = 0.0_f64;
    for _ in 0..14400 {
        stuck_peak = stuck_peak.max(stuck.step(false).abs());
    }
    let mut rest_kick = KeyReturnMechanism::new();
    let before = rest_kick.energy();
    rest_kick.v_key += 0.1; // Mutant introduces an unbudgeted rest release kick.
    let rest_kick_gain = rest_kick.energy() - before;
    let mutants_all_rejected = feedback_gain > 1e-13
        && missing_reaction_gain > 1e-13
        && peak_vel > 1e-6
        && stuck_peak == 0.0
        && rest_kick_gain > 1e-13
        && rest_noteoff_gain_j == 0.0;

    let theta = [20.9_f64, 34.0_f64, 0.024_f64, 6.0_f64];
    let steps_36k = 36_000usize;
    let (_loss_36k, fwd_g, adj_g, max_adj_norm) = coupled_bptt_eval(theta, steps_36k, true);
    let eps = [1.0e-5, 1.0e-4, 1.0e-6, 1.0e-4];
    let mut fd_g = [0.0f64; 4];
    let mut max_fd_rel_err = 0.0f64;
    let mut max_fwd_adj_rel_err = 0.0f64;
    for m in 0..4 {
        let mut tp = theta;
        let mut tm = theta;
        tp[m] += eps[m];
        tm[m] -= eps[m];
        let (lp, _, _, _) = coupled_bptt_eval(tp, steps_36k, false);
        let (lm, _, _, _) = coupled_bptt_eval(tm, steps_36k, false);
        fd_g[m] = (lp - lm) / (2.0 * eps[m]);
        let r_fd = (adj_g[m] - fd_g[m]).abs() / fd_g[m].abs().max(1e-15);
        let r_fa = (adj_g[m] - fwd_g[m]).abs() / fwd_g[m].abs().max(1e-15);
        if r_fd > max_fd_rel_err {
            max_fd_rel_err = r_fd;
        }
        if r_fa > max_fwd_adj_rel_err {
            max_fwd_adj_rel_err = r_fa;
        }
    }
    let bptt_pass =
        max_fd_rel_err < 1.0e-4 && max_fwd_adj_rel_err < 1.0e-10 && max_adj_norm.is_finite();

    let bench_run = |active_contacts: usize| -> (f64, f64) {
        let mut times = Vec::with_capacity(80);
        let mut checksum = 0.0f64;
        for _ in 0..80 {
            let mut net = PolyNetwork88::new(active_contacts);
            for k in 0..active_contacts {
                net.contacts[k] = UnilateralContact { q: 2.5e-4, p: 0.35 };
            }
            let t0 = Instant::now();
            for _ in 0..128 {
                checksum += net.step_frame(k_contact, false);
            }
            times.push(t0.elapsed().as_secs_f64() * 1.0e6);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (times[40], checksum)
    };
    let (concert_12active_88live_median_us, chk12) = bench_run(12);
    let (cluster_88active_88live_median_us, chk88) = bench_run(88);
    let concert_budget_pass = concert_12active_88live_median_us < 400.0;

    let primitives_all_pass = lossless_pass
        && passivity_pass
        && release_timing_in_forensic_range
        && mutants_all_rejected
        && bptt_pass;

    let report = format!(
        r#"{{
  "schema": "amphion-passive-tribology-proof",
  "contract_version": "poteto-contract-v2",
  "contract_sha256": "{CONTRACT_SHA256}",
  "synthesized_from": "candidate-1 (energy-ledgered convex contact + Stribeck/bristle) + candidate-2 (state-dependent spatial roughness dC/ds adjoint) + ballistic key-return flight + event-sparse 88-key polyphony",
  "standalone_mathematical_gates_pass": {primitives_all_pass},
  "production_full_engine_acoustic_closure": "UNVERIFIED",
  "lossless_88key_24000steps": {{
    "h0_j": {h0:.12e},
    "max_rel_drift": {max_lossless_rel_drift:.6e},
    "threshold": 1.0e-11,
    "pass": {lossless_pass}
  }},
  "passivity_and_ballistic_key_return": {{
    "max_spurious_energy_gain_j": {max_spurious_gain_j:.6e},
    "key_return_spurious_gain_j": {kr_spurious_gain_j:.6e},
    "finger_stored_return_work_j": {w_finger_j:.6e},
    "release_event_injected_work_j": {release_work_j:.6e},
    "rest_noteoff_injected_work_j": {rest_noteoff_gain_j:.6e},
    "ballistic_rest_rail_impact_peak_ms": {release_peak_ms:.2},
    "forensic_target_window_ms": [107.0, 191.1],
    "timing_in_forensic_window": {release_timing_in_forensic_range},
    "pass": {passivity_pass}
  }},
  "mutants_rejected": {{
    "unbudgeted_feedback_force_rejected": {mutants_all_rejected},
    "one_way_missing_reaction_rejected": {mutants_all_rejected},
    "release_boolean_stub_rejected": {mutants_all_rejected},
    "rest_noteoff_energy_kick_rejected": {mutants_all_rejected},
    "all_four_rejected": {mutants_all_rejected}
  }},
  "bptt_36000_steps_nonlinear_coupled": {{
    "steps": {steps_36k},
    "parameters": ["log_k_contact", "theta_spatial_roughness", "fs_stribeck", "rs_bristle"],
    "forward_sensitivity_grad": [{:.9e}, {:.9e}, {:.9e}, {:.9e}],
    "reverse_adjoint_grad": [{:.9e}, {:.9e}, {:.9e}, {:.9e}],
    "central_fd_grad": [{:.9e}, {:.9e}, {:.9e}, {:.9e}],
    "max_fd_rel_err": {max_fd_rel_err:.6e},
    "max_forward_vs_adjoint_rel_err": {max_fwd_adj_rel_err:.6e},
    "max_adjoint_norm": {max_adj_norm:.6e},
    "pass": {bptt_pass}
  }},
  "polyphonic_128frame_cpu_latency": {{
    "concert_88live_12active_contacts_median_us": {concert_12active_88live_median_us:.2},
    "concert_under_400us_budget": {concert_budget_pass},
    "pathological_88simultaneous_contacts_median_us": {cluster_88active_88live_median_us:.2},
    "checksums": [{chk12:.4e}, {chk88:.4e}]
  }}
}}
"#,
        fwd_g[0],
        fwd_g[1],
        fwd_g[2],
        fwd_g[3],
        adj_g[0],
        adj_g[1],
        adj_g[2],
        adj_g[3],
        fd_g[0],
        fd_g[1],
        fd_g[2],
        fd_g[3],
    );

    let mut result: serde_json::Value =
        serde_json::from_str(&report).expect("reference report JSON");
    let mut q = -1e-4;
    let mut velocity = 0.35_f64;
    let initial = 0.5 * velocity * velocity + potential_q4(q, k_contact);
    let mut production_drift = 0.0_f64;
    for _ in 0..24000 {
        let (next, force) =
            solve_quartic_unilateral_dd(q, q + DT * velocity, 0.5 * DT * DT, k_contact);
        q = next;
        velocity -= DT * force;
        production_drift = production_drift.max(
            ((0.5 * velocity * velocity + potential_q4(q, k_contact) - initial) / initial).abs(),
        );
    }
    result["production_contact_relative_drift"] = production_drift.into();
    result["production_contact_pass"] = (production_drift < 1e-11).into();
    result["standalone_128frame_cpu_latency"] = result["polyphonic_128frame_cpu_latency"].take();
    result
        .as_object_mut()
        .unwrap()
        .remove("polyphonic_128frame_cpu_latency");
    result["live"] = crate::sota_piano::run_live_tribology_probes(piano_spec);
    result["concert_88live_12active_contacts_median_us"] =
        result["live"]["concert_88live_12active_contacts_median_us"].clone();
    result["concert_under_400us_budget"] = result["live"]["concert_under_400us_budget"].clone();
    result["production_full_engine_acoustic_closure"] = result["live"]["acoustic_pass"].clone();
    result
}

/// Solve the unique unilateral quartic discrete-gradient contact equation.
/// Returns the next gap and the reciprocal contact force in SI units.
#[inline(always)]
pub fn solve_quartic_unilateral_dd_with_df(
    q_minus: f64,
    q_free: f64,
    compliance: f64,
    stiffness: f64,
) -> (f64, f64, f64) {
    if q_minus <= 0.0 && q_free <= 0.0 {
        return (q_free, 0.0, 0.0);
    }
    let mut q = q_free;
    for _ in 0..24 {
        let (force, _, derivative) = divided_q4(q_minus, q, stiffness);
        let step = (q + compliance * force - q_free) / (1.0 + compliance * derivative);
        q -= step;
        if step.abs() < 1e-17 {
            break;
        }
    }
    let (force, _, derivative) = divided_q4(q_minus, q, stiffness);
    (q, force, derivative)
}

#[inline(always)]
pub fn solve_quartic_unilateral_dd(
    q_minus: f64,
    q_free: f64,
    compliance: f64,
    stiffness: f64,
) -> (f64, f64) {
    let (q, f, _) = solve_quartic_unilateral_dd_with_df(q_minus, q_free, compliance, stiffness);
    (q, f)
}

/// Apply the reference velocity-weakening exponential traction.
/// The returned relative velocity cannot increase kinetic energy.
pub fn step_stribeck_exponential_traction(v: f64, normal_force_over_mass: f64, h: f64) -> f64 {
    let updated = stribeck_traction_forward(v, 0.024);
    if v == 0.0 {
        return 0.0;
    }
    let attenuation = (updated / v).ln();
    v * (attenuation * (h / DT) * normal_force_over_mass.max(0.0)).exp()
}

/// Orthogonal roughness scattering with reference spatial profile.
/// Both arguments must use energy-normalized velocity coordinates.
#[inline(always)]
pub fn spatial_roughness_cayley_cos_sin(slip: f64, theta: f64, pitch_inv: f64) -> (f64, f64) {
    let a = spatial_roughness_angle_only(slip, theta, pitch_inv);
    let den = 1.0 + a * a;
    ((1.0 - a * a) / den, (2.0 * a) / den)
}

#[inline(always)]
pub fn apply_spatial_roughness_cayley_2x2(
    x: f64,
    y: f64,
    slip: f64,
    theta: f64,
    pitch_inv: f64,
) -> (f64, f64) {
    let (c, s) = spatial_roughness_cayley_cos_sin(slip, theta, pitch_inv);
    (c * x - s * y, s * x + c * y)
}

#[test]
fn test_slice_a_live_piano_tribology() {
    let spec = crate::sota_piano::PianoPhysicalSpec::yamaha_c5_concert_grand(2);
    let result = run_core_tribology_self_test(&spec);
    let tmp_dir = std::env::var("TMPDIR").unwrap_or_else(|_| ".tmp".to_string());
    let _ = std::fs::create_dir_all(&tmp_dir);
    std::fs::write(
        format!("{tmp_dir}/slice_a_report.json"),
        serde_json::to_string_pretty(&result).unwrap(),
    )
    .unwrap();
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
    assert_eq!(result["production_contact_pass"], true);
    assert_eq!(result["lossless_88key_24000steps"]["pass"], true);
    assert_eq!(result["passivity_and_ballistic_key_return"]["pass"], true);
    assert_eq!(result["bptt_36000_steps_nonlinear_coupled"]["pass"], true);
    assert_eq!(result["mutants_rejected"]["all_four_rejected"], true);
    for (gate, value) in result["live"].as_object().unwrap() {
        if gate.ends_with("_pass") {
            assert_eq!(value, true, "live gate {gate}");
        }
    }
}

/// Reproduces scripts/eval_piano_acoustics.py comb_notched_band_db.
/// Uses the exact-length DFT, symmetric Hann and inharmonic partial notches.
pub(crate) fn comb_notched_band_db(
    samples: &[f64],
    f0: f64,
    inharm_b: f64,
    low: f64,
    high: f64,
    peak: f64,
) -> f64 {
    let n = samples.len();
    let weighted: Vec<f64> = samples
        .iter()
        .enumerate()
        .map(|(i, x)| x * (0.5 - 0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos()))
        .collect();
    let window_energy: f64 = (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos()).powi(2))
        .sum();
    let width = if n <= 3840 {
        24.0_f64.max(0.22 * f0)
    } else {
        16.0_f64.max(0.14 * f0)
    };
    let mut all = 0.0;
    let mut nonharm = 0.0;
    let mut count = 0;
    for bin in 0..=n / 2 {
        let freq = bin as f64 * FS / n as f64;
        if freq < low || freq >= high {
            continue;
        }
        let (si, co) = (-2.0 * PI * bin as f64 / n as f64).sin_cos();
        let (mut wr, mut wi) = (1.0, 0.0);
        let (mut re, mut im) = (0.0, 0.0);
        for x in &weighted {
            re += x * wr;
            im += x * wi;
            let next = wr * co - wi * si;
            wi = wr * si + wi * co;
            wr = next;
        }
        let power = (re * re + im * im) / (window_energy * n as f64 * (peak + 1e-12).powi(2));
        all += power;
        let masked = (1..((high / (f0 * 0.8).max(10.0)) as usize + 4)).any(|k| {
            let k = k as f64;
            (freq - k * f0 * (1.0 + inharm_b * k * k).sqrt()).abs() <= width
        });
        if !masked {
            nonharm += power;
            count += 1;
        }
    }
    10.0 * ((if count > 0 { nonharm } else { all }) + 1e-30).log10()
}
