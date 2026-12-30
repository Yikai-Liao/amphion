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

#[derive(Clone, Copy)]
enum BridgePol {
    Vertical,
    Horizontal,
}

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
        self.couple_slice(
            strings,
            body_bank,
            body_acc,
            c_bridge,
            dt,
            lossless_audit,
            BridgePol::Vertical,
        )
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
        self.couple_slice(
            strings,
            body_bank,
            body_acc,
            c_horiz,
            dt,
            lossless_audit,
            BridgePol::Horizontal,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn couple_slice(
        &mut self,
        strings: &mut [PluckedString],
        body_bank: &mut ModalBank,
        body_acc: &ModalAccess,
        c_bridge: f64,
        dt: f64,
        lossless_audit: bool,
        pol: BridgePol,
    ) -> f64 {
        let n_str = strings.len().min(MAX_SCHUR_PORTS - 1);
        let y_b = body_acc.eff_inv_mass;
        if n_str == 0 || c_bridge <= 0.0 || y_b <= 0.0 {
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
            let (bank, beta, y_raw, n_modes) = match pol {
                BridgePol::Vertical => (&st.vert_bank, &st.bridge_v_beta, st.bridge_v_y, st.n_vert),
                BridgePol::Horizontal => {
                    (&st.horiz_bank, &st.bridge_h_beta, st.bridge_h_y, st.n_horiz)
                }
            };
            let pr = bank.pitch_ratio;
            let n = n_modes.min(bank.padded_len);
            self.ws.w0[s] = pr.sqrt() * simd::dot_f64(lvl, &beta[..n], &bank.q[..n]);
            self.ws.y_port[s][s] = y_raw * pr;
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
                let (bank, beta, n_modes) = match pol {
                    BridgePol::Vertical => (&mut st.vert_bank, &st.bridge_v_beta, st.n_vert),
                    BridgePol::Horizontal => (&mut st.horiz_bank, &st.bridge_h_beta, st.n_horiz),
                };
                let scale = bank.pitch_ratio.sqrt() * dt * lam_s;
                let n = n_modes.min(bank.padded_len);
                let q = &mut bank.q[..n];
                for k in 0..n {
                    q[k] += scale * beta[k];
                }
            }
        }
        let lam_b = self.ws.lambda[n_str];
        if lam_b == 0.0 {
            return 0.0;
        }
        let dt_lam = dt * lam_b;
        let p = &mut body_bank.p[..cn];
        let phi = &body_acc.phi[..cn];
        for m in 0..cn {
            p[m] += dt_lam * phi[m];
        }
        dt_lam
    }
}

impl Default for PluckedSchurBridge {
    fn default() -> Self {
        Self::new()
    }
}
