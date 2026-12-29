//! Conservative 7-port Woodbury / Schur-complement saddle bridge-slope coupler for
//! 6-string classical guitar (`6 strings' q-coordinate bridge-slope forces F = -T dy/dx`
//! coupled simultaneously to the spruce top plate's vertical and horizontal bridge admittance).
//!
//! Guarantees exact zero-work discrete energy conservation (`Delta H == 0` to machine precision)
//! across both polarizations, natural sympathetic open-string resonance, and exact per-frame
//! bridge impulse `(impulse_v, impulse_h)` telemetry for Stage-2 passive vibroacoustic BPTT.

use super::body::GuitarBody;
use super::params::NUM_GUITAR_STRINGS;
use super::string::{GUITAR_HORIZ_MODES, GUITAR_VERT_MODES, GuitarString};
use crate::math::simd;
use crate::phs::{DiracJunction, PrimitiveUsageCounters, SchurPortWorkspace};
use fearless_simd::Level;

/// Simultaneous bridge-slope Schur port count: 6 guitar strings + 1 spruce top-plate saddle port.
pub const GUITAR_BRIDGE_PORTS: usize = NUM_GUITAR_STRINGS + 1;

/// Stack-resident passive bridge-slope Schur solver with SIMD gather for [`super::ClassicalGuitar`].
#[derive(Clone, Debug)]
pub struct GuitarSchurBridge {
    ws: SchurPortWorkspace,
    simd_level: Level,
}

impl GuitarSchurBridge {
    /// Creates a pre-allocated zero-heap Schur bridge solver.
    pub fn new() -> Self {
        Self {
            ws: SchurPortWorkspace::new(GUITAR_BRIDGE_PORTS),
            simd_level: Level::new(),
        }
    }

    /// Returns Gate G9 narrow-waist primitive execution counters.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        self.ws.usage_counters()
    }

    /// Exact zero-work 7-port conservative midpoint vertical bridge-slope coupling between all
    /// 6 strings (`vert_bank.q` via `bridge_v_beta`) and `body.top_bank.p` (`bridge_v_acc`).
    ///
    /// Returns the exact vertical bridge impulse `dt * lam_body` (`N * s`) delivered to the top plate.
    pub fn couple_vertical_bridge(
        &mut self,
        strings: &mut [GuitarString],
        body: &mut GuitarBody,
        c_bridge: f64,
        dt: f64,
    ) -> f64 {
        if c_bridge <= 0.0 {
            return 0.0;
        }
        let lvl = self.simd_level;
        self.ws.clear(GUITAR_BRIDGE_PORTS);
        for (s, st) in strings.iter().enumerate().take(NUM_GUITAR_STRINGS) {
            let pr = st.vert_bank.pitch_ratio;
            let scale = pr.sqrt();
            let n = GUITAR_VERT_MODES.min(st.vert_bank.padded_len);
            // Culled modes maintain q[k] == 0.0 and beta[k] == 0.0; dot_f64 is exact & SIMD-accelerated.
            let f0 = scale * simd::dot_f64(lvl, &st.bridge_v_beta[..n], &st.vert_bank.q[..n]);
            self.ws.w0[s] = f0;
            self.ws.y_port[s][s] = st.bridge_v_y * pr;
            self.ws.add_skew_coupling(NUM_GUITAR_STRINGS, s, c_bridge);
        }

        let cn = body.top_bank.padded_len;
        let y_b = body.bridge_v_acc.eff_inv_mass;
        if y_b <= 0.0 {
            return 0.0;
        }
        let v_b0 = simd::dot_f64(lvl, &body.bridge_v_acc.phi[..cn], &body.top_bank.p[..cn]);
        self.ws.w0[NUM_GUITAR_STRINGS] = v_b0;
        self.ws.y_port[NUM_GUITAR_STRINGS][NUM_GUITAR_STRINGS] = y_b;

        DiracJunction::solve_schur_ports(&mut self.ws, dt);

        for (s, st) in strings.iter_mut().enumerate().take(NUM_GUITAR_STRINGS) {
            let lam_s = self.ws.lambda[s];
            if lam_s != 0.0 {
                let scale = st.vert_bank.pitch_ratio.sqrt() * dt * lam_s;
                let n = GUITAR_VERT_MODES.min(st.vert_bank.padded_len);
                let q = &mut st.vert_bank.q[..n];
                let beta = &st.bridge_v_beta[..n];
                for k in 0..n {
                    q[k] += scale * beta[k];
                }
            }
        }
        let lam_b = self.ws.lambda[NUM_GUITAR_STRINGS];
        if lam_b != 0.0 {
            let dt_lam = dt * lam_b;
            let p = &mut body.top_bank.p[..cn];
            let phi = &body.bridge_v_acc.phi[..cn];
            for m in 0..cn {
                p[m] += dt_lam * phi[m];
            }
            dt_lam
        } else {
            0.0
        }
    }

    /// Exact zero-work 7-port conservative midpoint horizontal bridge-slope coupling between all
    /// 6 strings (`horiz_bank.q` via `bridge_h_beta`) and `body.top_bank.p` (`bridge_h_acc`).
    ///
    /// Returns the exact horizontal bridge impulse `dt * lam_body` (`N * s`) delivered to the top plate.
    pub fn couple_horizontal_bridge(
        &mut self,
        strings: &mut [GuitarString],
        body: &mut GuitarBody,
        c_horiz: f64,
        dt: f64,
    ) -> f64 {
        if c_horiz <= 0.0 {
            return 0.0;
        }
        let lvl = self.simd_level;
        self.ws.clear(GUITAR_BRIDGE_PORTS);
        for (s, st) in strings.iter().enumerate().take(NUM_GUITAR_STRINGS) {
            let pr = st.horiz_bank.pitch_ratio;
            let scale = pr.sqrt();
            let n = GUITAR_HORIZ_MODES.min(st.horiz_bank.padded_len);
            let f0 = scale * simd::dot_f64(lvl, &st.bridge_h_beta[..n], &st.horiz_bank.q[..n]);
            self.ws.w0[s] = f0;
            self.ws.y_port[s][s] = st.bridge_h_y * pr;
            self.ws.add_skew_coupling(NUM_GUITAR_STRINGS, s, c_horiz);
        }

        let cn = body.top_bank.padded_len;
        let y_b = body.bridge_h_acc.eff_inv_mass;
        if y_b <= 0.0 {
            return 0.0;
        }
        let v_b0 = simd::dot_f64(lvl, &body.bridge_h_acc.phi[..cn], &body.top_bank.p[..cn]);
        self.ws.w0[NUM_GUITAR_STRINGS] = v_b0;
        self.ws.y_port[NUM_GUITAR_STRINGS][NUM_GUITAR_STRINGS] = y_b;

        DiracJunction::solve_schur_ports(&mut self.ws, dt);

        for (s, st) in strings.iter_mut().enumerate().take(NUM_GUITAR_STRINGS) {
            let lam_s = self.ws.lambda[s];
            if lam_s != 0.0 {
                let scale = st.horiz_bank.pitch_ratio.sqrt() * dt * lam_s;
                let n = GUITAR_HORIZ_MODES.min(st.horiz_bank.padded_len);
                let q = &mut st.horiz_bank.q[..n];
                let beta = &st.bridge_h_beta[..n];
                for k in 0..n {
                    q[k] += scale * beta[k];
                }
            }
        }
        let lam_b = self.ws.lambda[NUM_GUITAR_STRINGS];
        if lam_b != 0.0 {
            let dt_lam = dt * lam_b;
            let p = &mut body.top_bank.p[..cn];
            let phi = &body.bridge_h_acc.phi[..cn];
            for m in 0..cn {
                p[m] += dt_lam * phi[m];
            }
            dt_lam
        } else {
            0.0
        }
    }
}
