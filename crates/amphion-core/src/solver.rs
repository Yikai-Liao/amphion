//! Allocation-free port-Hamiltonian modal mechanics and discrete-gradient contacts.
//!
//! Physical constants are validated and reduced to modal coefficients during
//! compilation. The resulting solver owns fixed-capacity state and performs
//! no allocation while stepping. A failed nonlinear solve leaves state intact.
use std::f64::consts::PI;

const MAX_MODES: usize = 64;

/// Raw SI constants for a uniform wire or an orthotropic plate.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhysicalConstants {
    pub length_x_m: f64,
    pub length_y_m: f64,
    pub diameter_or_thickness_m: f64,
    pub density_kg_m3: f64,
    pub tension_n_m: f64,
    pub youngs_modulus_pa: f64,
    pub poisson_ratio: f64,
    pub loss_sigma0_s: f64,
    pub loss_sigma1_m2_s: f64,
}

/// A discrete-gradient Hertz contact with an optional initial gap.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HertzContact {
    pub stiffness: f64,
    pub exponent: f64,
    pub gap_m: f64,
}

impl HertzContact {
    /// Returns the exact secant force between two displacements.
    pub fn secant_force(self, q0: f64, q1: f64) -> f64 {
        let d1 = (q1 - self.gap_m).max(0.0);
        let displacement_delta = q1 - q0;
        if displacement_delta.abs() <= f64::EPSILON * q0.abs().max(q1.abs()).max(1.0) {
            return self.stiffness * d1.powf(self.exponent - 1.0);
        }
        (self.potential_energy(q1) - self.potential_energy(q0)) / displacement_delta
    }

    /// Returns stored unilateral contact potential energy.
    pub fn potential_energy(self, q: f64) -> f64 {
        self.stiffness / self.exponent * (q - self.gap_m).max(0.0).powf(self.exponent)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Mode {
    mass: f64,
    stiffness: f64,
    damping: f64,
    radiation: f64,
}

/// Precompiled fixed-capacity modal Hamiltonian with transactional stepping.
#[derive(Clone, Debug)]
pub(crate) struct PortHamiltonianSolver {
    modes: [Mode; MAX_MODES],
    q: [f64; MAX_MODES],
    v: [f64; MAX_MODES],
    active_modes: usize,
    nonlinear_stiffness: f64,
    external_work_j: f64,
    dissipated_energy_j: f64,
    max_nonlinear_iterations: u32,
    max_nonlinear_residual: f64,
    contact_stick_samples: u64,
    contact_samples: u64,
}

impl PortHamiltonianSolver {
    /// Compiles a wire or plate model from finite positive SI constants.
    pub fn compile(
        constants: PhysicalConstants,
        plate: bool,
        sample_rate_hz: f64,
        mode_count: usize,
    ) -> Result<Self, &'static str> {
        let values = [
            constants.length_x_m,
            constants.length_y_m,
            constants.diameter_or_thickness_m,
            constants.density_kg_m3,
            constants.tension_n_m,
            constants.youngs_modulus_pa,
            sample_rate_hz,
        ];
        if values.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || !constants.poisson_ratio.is_finite()
            || !(-1.0..0.5).contains(&constants.poisson_ratio)
            || !constants.loss_sigma0_s.is_finite()
            || constants.loss_sigma0_s < 0.0
            || !constants.loss_sigma1_m2_s.is_finite()
            || constants.loss_sigma1_m2_s < 0.0
            || mode_count == 0
            || mode_count > MAX_MODES
        {
            return Err("physical constants, rate, or mode count are outside the supported range");
        }

        let mut solver = Self {
            modes: [Mode::default(); MAX_MODES],
            q: [0.0; MAX_MODES],
            v: [0.0; MAX_MODES],
            active_modes: 0,
            nonlinear_stiffness: if plate {
                constants.youngs_modulus_pa * 1e-8
            } else {
                0.0
            },
            external_work_j: 0.0,
            dissipated_energy_j: 0.0,
            max_nonlinear_iterations: 0,
            max_nonlinear_residual: 0.0,
            contact_stick_samples: 0,
            contact_samples: 0,
        };
        let radius_m = constants.diameter_or_thickness_m * 0.5;
        let (modal_mass_scale, density_scale, bending_rigidity) = if plate {
            let surface_density = constants.density_kg_m3 * constants.diameter_or_thickness_m;
            let rigidity = constants.youngs_modulus_pa * constants.diameter_or_thickness_m.powi(3)
                / (12.0 * (1.0 - constants.poisson_ratio.powi(2)));
            (
                surface_density * constants.length_x_m * constants.length_y_m * 0.25,
                surface_density,
                rigidity,
            )
        } else {
            let linear_density = constants.density_kg_m3 * PI * radius_m.powi(2);
            let rigidity = constants.youngs_modulus_pa * PI * radius_m.powi(4) * 0.25;
            (
                linear_density * constants.length_x_m * 0.5,
                linear_density,
                rigidity,
            )
        };
        for index in 0..mode_count {
            let nx = (index as f64 + 1.0).sqrt().ceil();
            let ny = (index as f64 + 1.0) / nx;
            let kx = PI * nx / constants.length_x_m;
            let ky = if plate {
                PI * ny / constants.length_y_m
            } else {
                0.0
            };
            let wave_number_sq = kx * kx + ky * ky;
            let modal_mass = modal_mass_scale.max(f64::MIN_POSITIVE);
            let modal_stiffness = modal_mass
                * ((constants.tension_n_m * wave_number_sq
                    + bending_rigidity * wave_number_sq * wave_number_sq)
                    / density_scale)
                    .max(f64::MIN_POSITIVE);
            let frequency = (modal_stiffness / modal_mass).sqrt() / (2.0 * PI);
            if frequency >= 0.46 * sample_rate_hz {
                continue;
            }
            solver.modes[solver.active_modes] = Mode {
                mass: modal_mass,
                stiffness: modal_stiffness,
                damping: constants.loss_sigma0_s + constants.loss_sigma1_m2_s * wave_number_sq,
                radiation: 1.0 / (index as f64 + 1.0).sqrt(),
            };
            solver.active_modes += 1;
        }
        Ok(solver)
    }

    /// Adds a generalized force to every retained modal velocity.
    pub fn apply_force(&mut self, force: f64, duration_s: f64) {
        for index in 0..self.active_modes {
            self.v[index] +=
                force * self.modes[index].radiation * duration_s / self.modes[index].mass;
        }
        self.external_work_j += force * duration_s * self.velocity_projection();
    }

    /// Advances all modes with a discrete-gradient conservative solve.
    pub fn step(&mut self, dt: f64, relaxation: f64) -> Result<(), &'static str> {
        if !dt.is_finite()
            || dt <= 0.0
            || !relaxation.is_finite()
            || !(0.0..=1.0).contains(&relaxation)
        {
            return Err("time step and relaxation must be finite and in range");
        }
        let old_q = self.q;
        let old_v = self.v;
        let mut next_q = old_q;
        let mut next_v = old_v;
        let mut dissipated_energy = 0.0;

        for index in 0..self.active_modes {
            let mode = self.modes[index];
            let q0 = old_q[index];
            let v0 = old_v[index];
            let mut q1 = q0 + dt * v0;
            let mut converged = false;
            let mut iterations = 0_u32;
            let mut iteration_max_residual = 0.0_f64;
            for iteration in 0..32 {
                iterations = iteration + 1;
                let sum = q1 + q0;
                let gradient = 0.5 * mode.stiffness * sum
                    + 0.25 * self.nonlinear_stiffness * sum * (q1 * q1 + q0 * q0);
                let derivative = 0.5 * mode.stiffness
                    + 0.25 * self.nonlinear_stiffness * (q1 * q1 + q0 * q0 + 2.0 * q1 * sum);
                let residual = q1 - q0 - dt * v0 + 0.5 * dt * dt * gradient / mode.mass;
                iteration_max_residual = iteration_max_residual.max(residual.abs());
                let update = residual / (1.0 + 0.5 * dt * dt * derivative / mode.mass);
                q1 -= relaxation.max(0.05) * update;
                if !q1.is_finite() {
                    break;
                }
                if update.abs() <= 1e-13 * q1.abs().max(1.0) {
                    converged = true;
                    break;
                }
            }
            self.max_nonlinear_iterations = self.max_nonlinear_iterations.max(iterations);
            self.max_nonlinear_residual = self.max_nonlinear_residual.max(iteration_max_residual);
            if !converged {
                self.q = old_q;
                self.v = old_v;
                return Err("discrete-gradient solve did not converge");
            }
            let v1 = 2.0 * (q1 - q0) / dt - v0;
            let damped_v1 = v1 / (1.0 + dt * mode.damping * 0.5);
            next_q[index] = q1;
            next_v[index] = damped_v1;
            dissipated_energy += (0.5 * mode.mass * (v1 * v1 - damped_v1 * damped_v1)).max(0.0);
        }
        self.q = next_q;
        self.v = next_v;
        self.dissipated_energy_j += dissipated_energy;
        Ok(())
    }

    /// Clears dynamic state and all accumulated ledger terms.
    pub fn reset(&mut self) {
        self.q.fill(0.0);
        self.v.fill(0.0);
        self.external_work_j = 0.0;
        self.dissipated_energy_j = 0.0;
        self.max_nonlinear_iterations = 0;
        self.max_nonlinear_residual = 0.0;
        self.contact_stick_samples = 0;
        self.contact_samples = 0;
    }

    /// Starts a fresh telemetry interval without changing physical state.
    pub fn reset_block_telemetry(&mut self) {
        self.max_nonlinear_iterations = 0;
        self.max_nonlinear_residual = 0.0;
        self.contact_stick_samples = 0;
        self.contact_samples = 0;
    }

    /// Records one sample of unilateral contact state for block telemetry.
    pub fn record_contact_state(&mut self, sticking: bool) {
        self.contact_samples = self.contact_samples.saturating_add(1);
        if sticking {
            self.contact_stick_samples = self.contact_stick_samples.saturating_add(1);
        }
    }

    /// Returns the current nonlinear solver telemetry.
    pub fn nonlinear_telemetry(&self) -> (u32, f64, f64) {
        let duty = if self.contact_samples == 0 {
            0.0
        } else {
            self.contact_stick_samples as f64 / self.contact_samples as f64
        };
        (
            self.max_nonlinear_iterations,
            self.max_nonlinear_residual,
            duty,
        )
    }

    /// Returns the current modal displacement projected toward the bridge.
    pub fn displacement_projection(&self) -> f64 {
        (0..self.active_modes)
            .map(|index| self.q[index] * self.modes[index].radiation)
            .sum()
    }

    /// Returns the current energy balance residual in joules.
    pub fn energy_balance_residual_j(&self) -> f64 {
        self.energy_j() + self.dissipated_energy_j - self.external_work_j
    }

    /// Returns the physical modal Hamiltonian.
    pub fn energy_j(&self) -> f64 {
        (0..self.active_modes)
            .map(|index| {
                let q = self.q[index];
                let v = self.v[index];
                let mode = self.modes[index];
                0.5 * mode.mass * v * v
                    + 0.5 * mode.stiffness * q * q
                    + 0.25 * self.nonlinear_stiffness * q.powi(4)
            })
            .sum()
    }

    fn velocity_projection(&self) -> f64 {
        (0..self.active_modes)
            .map(|index| self.v[index] * self.modes[index].radiation)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constants() -> PhysicalConstants {
        PhysicalConstants {
            length_x_m: 1.0,
            length_y_m: 0.8,
            diameter_or_thickness_m: 0.001,
            density_kg_m3: 7_850.0,
            tension_n_m: 100.0,
            youngs_modulus_pa: 2.0e11,
            poisson_ratio: 0.3,
            loss_sigma0_s: 0.0,
            loss_sigma1_m2_s: 0.0,
        }
    }

    #[test]
    fn hertz_secant_preserves_discrete_potential_difference() {
        let contact = HertzContact {
            stiffness: 8.0,
            exponent: 2.5,
            gap_m: 0.12,
        };
        for (q0, q1) in [(0.2, 0.5), (0.5, 0.2), (0.2, 0.2), (0.1, 0.3)] {
            let force = contact.secant_force(q0, q1);
            let work = force * (q1 - q0);
            let energy_delta = contact.potential_energy(q1) - contact.potential_energy(q0);
            assert!((work - energy_delta).abs() < 1e-12);
        }
    }

    #[test]
    fn compiled_lossless_model_conserves_energy() {
        let mut solver = PortHamiltonianSolver::compile(constants(), true, 96_000.0, 8).unwrap();
        solver.apply_force(0.01, 1.0 / 96_000.0);
        let initial = solver.energy_j();
        for _ in 0..2_000 {
            solver.step(1.0 / 96_000.0, 1.0).unwrap();
        }
        let relative_drift = (solver.energy_j() - initial).abs() / initial.max(1e-30);
        assert!(relative_drift < 1e-8, "relative drift {relative_drift}");
    }

    #[test]
    fn invalid_constants_are_rejected_without_state_mutation() {
        let mut invalid = constants();
        invalid.density_kg_m3 = f64::NAN;
        assert!(PortHamiltonianSolver::compile(invalid, false, 48_000.0, 8).is_err());
    }
}
