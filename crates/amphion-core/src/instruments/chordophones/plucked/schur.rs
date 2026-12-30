//! Stack-resident conservative `N+1`-port (`N <= MAX_SCHUR_PORTS - 1`) Woodbury / Schur-complement
//! bridge-slope coupler connecting plucked strings (`q`-coordinate boundary slope force
//! `F = -T dy/dx`) simultaneously to a soundboard [`ModalBank`] + [`ModalAccess`].
//!
//! Guarantees exact zero-work discrete energy conservation (`Delta H == 0` to `< 1e-13`)
//! across both polarizations and supports multi-zone bridge arrays (e.g., Guzheng's 21 movable
//! `雁柱` bridges grouped across 3 spatial soundboard zones of 7 strings each).

use super::string::PluckedString;
use crate::math::simd;
use crate::phs::{
    DiracJunction, MAX_SCHUR_PORTS, ModalAccess, ModalBank, PrimitiveUsageCounters,
    SchurPortWorkspace,
};
use fearless_simd::Level;

/// Stack-resident passive bridge-slope Schur solver for plucked chordophones.
#[derive(Clone, Debug)]
pub struct PluckedSchurBridge {
    ws: SchurPortWorkspace,
    simd_level: Level,
}

impl PluckedSchurBridge {
    /// Creates a pre-allocated zero-heap Schur bridge solver.
    pub fn new() -> Self {
        Self {
            ws: SchurPortWorkspace::new(MAX_SCHUR_PORTS),
            simd_level: Level::new(),
        }
    }

    /// Returns Gate G9 narrow-waist primitive execution counters.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        self.ws.usage_counters()
    }

    /// Exact zero-work conservative midpoint vertical bridge-slope coupling between
    /// `strings` (`len <= MAX_SCHUR_PORTS - 1`) and `(body_bank, body_acc)`.
    ///
    /// Returns the exact vertical bridge impulse `dt * lam_body` (`N * s`).
    pub fn couple_vertical_slice(
        &mut self,
        strings: &mut [PluckedString],
        body_bank: &mut ModalBank,
        body_acc: &ModalAccess,
        c_bridge: f64,
        dt: f64,
        lossless_audit: bool,
    ) -> f64 {
        let n_str = strings.len().min(MAX_SCHUR_PORTS - 1);
        if n_str == 0 || c_bridge <= 0.0 {
            return 0.0;
        }
        let y_b = body_acc.eff_inv_mass;
        if y_b <= 0.0 {
            return 0.0;
        }
        let lvl = self.simd_level;
        let cn = body_bank.padded_len;
        let v_b0 = simd::dot_f64(lvl, &body_acc.phi[..cn], &body_bank.p[..cn]);
        if !lossless_audit
            && v_b0.abs() <= 1e-18
            && strings.iter().take(n_str).all(|s| !s.is_active())
        {
            return 0.0;
        }

        let ports = n_str + 1;
        self.ws.clear(ports);
        for (s, st) in strings.iter().enumerate().take(n_str) {
            let pr = st.vert_bank.pitch_ratio;
            let scale = pr.sqrt();
            let n = st.n_vert.min(st.vert_bank.padded_len);
            let f0 = scale * simd::dot_f64(lvl, &st.bridge_v_beta[..n], &st.vert_bank.q[..n]);
            self.ws.w0[s] = f0;
            self.ws.y_port[s][s] = st.bridge_v_y * pr;
            self.ws.add_skew_coupling(n_str, s, c_bridge);
        }
        self.ws.w0[n_str] = v_b0;
        self.ws.y_port[n_str][n_str] = y_b;

        DiracJunction::solve_schur_ports(&mut self.ws, dt);

        for (s, st) in strings.iter_mut().enumerate().take(n_str) {
            let lam_s = self.ws.lambda[s];
            if lam_s != 0.0 {
                if lam_s.abs() > 1e-15 {
                    st.wake();
                }
                let scale = st.vert_bank.pitch_ratio.sqrt() * dt * lam_s;
                let n = st.n_vert.min(st.vert_bank.padded_len);
                let q = &mut st.vert_bank.q[..n];
                let beta = &st.bridge_v_beta[..n];
                for k in 0..n {
                    q[k] += scale * beta[k];
                }
            }
        }
        let lam_b = self.ws.lambda[n_str];
        if lam_b != 0.0 {
            let dt_lam = dt * lam_b;
            let p = &mut body_bank.p[..cn];
            let phi = &body_acc.phi[..cn];
            for m in 0..cn {
                p[m] += dt_lam * phi[m];
            }
            dt_lam
        } else {
            0.0
        }
    }

    /// Exact zero-work conservative midpoint horizontal bridge-slope coupling between
    /// `strings` (`len <= MAX_SCHUR_PORTS - 1`) and `(body_bank, body_acc)`.
    ///
    /// Returns the exact horizontal bridge impulse `dt * lam_body` (`N * s`).
    pub fn couple_horizontal_slice(
        &mut self,
        strings: &mut [PluckedString],
        body_bank: &mut ModalBank,
        body_acc: &ModalAccess,
        c_horiz: f64,
        dt: f64,
        lossless_audit: bool,
    ) -> f64 {
        let n_str = strings.len().min(MAX_SCHUR_PORTS - 1);
        if n_str == 0 || c_horiz <= 0.0 {
            return 0.0;
        }
        let y_b = body_acc.eff_inv_mass;
        if y_b <= 0.0 {
            return 0.0;
        }
        let lvl = self.simd_level;
        let cn = body_bank.padded_len;
        let v_b0 = simd::dot_f64(lvl, &body_acc.phi[..cn], &body_bank.p[..cn]);
        if !lossless_audit
            && v_b0.abs() <= 1e-18
            && strings.iter().take(n_str).all(|s| !s.is_active())
        {
            return 0.0;
        }

        let ports = n_str + 1;
        self.ws.clear(ports);
        for (s, st) in strings.iter().enumerate().take(n_str) {
            let pr = st.horiz_bank.pitch_ratio;
            let scale = pr.sqrt();
            let n = st.n_horiz.min(st.horiz_bank.padded_len);
            let f0 = scale * simd::dot_f64(lvl, &st.bridge_h_beta[..n], &st.horiz_bank.q[..n]);
            self.ws.w0[s] = f0;
            self.ws.y_port[s][s] = st.bridge_h_y * pr;
            self.ws.add_skew_coupling(n_str, s, c_horiz);
        }
        self.ws.w0[n_str] = v_b0;
        self.ws.y_port[n_str][n_str] = y_b;

        DiracJunction::solve_schur_ports(&mut self.ws, dt);

        for (s, st) in strings.iter_mut().enumerate().take(n_str) {
            let lam_s = self.ws.lambda[s];
            if lam_s != 0.0 {
                if lam_s.abs() > 1e-15 {
                    st.wake();
                }
                let scale = st.horiz_bank.pitch_ratio.sqrt() * dt * lam_s;
                let n = st.n_horiz.min(st.horiz_bank.padded_len);
                let q = &mut st.horiz_bank.q[..n];
                let beta = &st.bridge_h_beta[..n];
                for k in 0..n {
                    q[k] += scale * beta[k];
                }
            }
        }
        let lam_b = self.ws.lambda[n_str];
        if lam_b != 0.0 {
            let dt_lam = dt * lam_b;
            let p = &mut body_bank.p[..cn];
            let phi = &body_acc.phi[..cn];
            for m in 0..cn {
                p[m] += dt_lam * phi[m];
            }
            dt_lam
        } else {
            0.0
        }
    }
}

impl Default for PluckedSchurBridge {
    fn default() -> Self {
        Self::new()
    }
}
