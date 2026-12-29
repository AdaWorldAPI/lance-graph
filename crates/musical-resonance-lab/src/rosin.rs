//! Bow-hair / rosin contact state (HYPOTHESIZED thermal + shear memory mechanism).
//! Stick/slip compliance, normal force and contact point are explicit parameters;
//! rosin temperature and shear-work state are separate from string and body motion.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactSolver {
    /// Legacy explicit sign switch at zero relative velocity (reproduces `74dd6b1`).
    ExplicitSignSwitch,
    /// Implicit contact step with static-friction cone bound and kinetic bisection solve.
    ImplicitFrictionBound,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrictionModel {
    /// Legacy velocity-weakening curve times scalar thermal/shear gain.
    LegacyScalarGain,
    /// No contact memory: pure velocity-dependent friction curve.
    Memoryless,
    /// Thermal/shear state only rescales overall friction force (control arm).
    ScalarGain,
    /// Thermal/shear state shifts the velocity scale of velocity weakening while
    /// keeping the friction force bounds `[mu_min, mu_s] * N` unchanged.
    ShapeChanging,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RosinParams {
    pub normal_force: f64,
    pub contact_point: f64,
    pub memory_enabled: bool,
    pub heating_gain: f64,
    pub cooling_rate: f64,
}

impl Default for RosinParams {
    fn default() -> Self {
        Self {
            normal_force: 0.9,
            contact_point: 0.13,
            memory_enabled: true,
            heating_gain: 22.0,
            cooling_rate: 0.35,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RosinState {
    pub excess_temperature: f64,
    pub shear_work: f64,
    pub stick_fraction: f64,
    pub last_friction_force: f64,
    pub contact_stuck: bool,
    pub slip_velocity: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImplicitContactOutcome {
    pub friction_force: f64,
    pub normal_load: f64,
    pub stuck: bool,
    pub slip_velocity: f64,
}

pub const MU_D_MIN: f64 = 0.35;
pub const MU_STATIC: f64 = 1.1;
pub const V_CHAR_BASE: f64 = 0.08;

#[derive(Clone, Copy, Debug)]
pub struct RosinContact {
    pub params: RosinParams,
    pub state: RosinState,
}

impl RosinContact {
    pub fn new(params: RosinParams) -> Self {
        Self {
            params,
            state: RosinState::default(),
        }
    }

    pub fn snapshot(&self) -> RosinState {
        self.state
    }

    pub fn restore(&mut self, s: RosinState) {
        self.state = s;
    }

    pub fn reset(&mut self) {
        self.state = RosinState::default();
    }

    pub fn advance_time_cooling(&mut self, dt: f64) {
        let decay = (-self.params.cooling_rate * dt).exp();
        self.state.excess_temperature *= decay;
        self.state.shear_work *= (-0.05 * dt).exp();
    }

    fn scalar_gain(&self, model: FrictionModel) -> f64 {
        match model {
            FrictionModel::LegacyScalarGain | FrictionModel::ScalarGain => {
                if self.params.memory_enabled {
                    (1.0 - 0.02 * self.state.shear_work - 0.012 * self.state.excess_temperature)
                        .clamp(0.45, 1.1)
                } else {
                    1.0
                }
            }
            FrictionModel::Memoryless | FrictionModel::ShapeChanging => 1.0,
        }
    }

    fn velocity_char(&self, model: FrictionModel) -> f64 {
        match model {
            FrictionModel::ShapeChanging if self.params.memory_enabled => {
                let stretch =
                    (1.0 + 0.02 * self.state.excess_temperature + 0.015 * self.state.shear_work)
                        .clamp(0.4, 2.5);
                V_CHAR_BASE * stretch
            }
            _ => V_CHAR_BASE,
        }
    }

    /// Kinetic friction coefficient magnitude for a given slip speed magnitude.
    pub fn kinetic_mu(&self, slip_abs: f64, model: FrictionModel) -> f64 {
        let vc = self.velocity_char(model);
        let vn = (slip_abs / vc).min(50.0);
        let base = MU_D_MIN + (MU_STATIC - MU_D_MIN) / (1.0 + vn * vn);
        base * self.scalar_gain(model)
    }

    /// Maximum available tangential force magnitude under current normal load.
    pub fn friction_bound(&self, normal_load: f64, model: FrictionModel) -> f64 {
        MU_STATIC * self.scalar_gain(model) * normal_load.max(0.0)
    }

    /// Compute friction force with the legacy explicit sign switch (exact `74dd6b1` path).
    pub fn step(
        &mut self,
        bow_speed: f64,
        string_velocity: f64,
        pressure_scale: f64,
        dt: f64,
    ) -> f64 {
        let slip = bow_speed - string_velocity;
        let v_norm = (slip.abs() / V_CHAR_BASE).min(20.0);
        let mu_dry = MU_D_MIN + 0.75 / (1.0 + v_norm * v_norm);
        let mem_factor = if self.params.memory_enabled {
            (1.0 - 0.02 * self.state.shear_work - 0.012 * self.state.excess_temperature)
                .clamp(0.45, 1.1)
        } else {
            1.0
        };
        let mu = mu_dry * mem_factor;
        let sign = if slip >= 0.0 { 1.0 } else { -1.0 };
        let force = sign * mu * self.params.normal_force * pressure_scale.max(0.0);
        let power = (force.abs() * slip.abs()).min(4.0);
        self.integrate_wear(power, dt);
        self.state.stick_fraction = if slip.abs() < 0.02 { 1.0 } else { 0.0 };
        self.state.last_friction_force = force;
        self.state.contact_stuck = slip.abs() < 0.02;
        self.state.slip_velocity = slip;
        force
    }

    /// Solve one implicit contact step for a linear contact velocity response
    /// `v_next = v_free_contact + y_contact * F` and prescribed bow velocity `bow_speed`.
    /// Stick holds iff required static force `F_stick` lies inside the friction bound;
    /// otherwise solves `slip + y_contact * F(slip) = bow_speed - v_free_contact` by
    /// fixed-count bisection (52 iterations -> <1e-12 m/s bracket width, deterministic).
    pub fn solve_implicit(
        &mut self,
        bow_speed: f64,
        v_free_contact: f64,
        y_contact: f64,
        pressure_scale: f64,
        dt: f64,
        model: FrictionModel,
    ) -> ImplicitContactOutcome {
        let normal_load = (self.params.normal_force * pressure_scale.max(0.0)).max(0.0);
        let rhs = bow_speed - v_free_contact;
        if normal_load <= 1e-12 || y_contact <= 1e-15 {
            let friction_force = 0.0;
            let slip_velocity = bow_speed - v_free_contact;
            self.update_after_solve(friction_force, slip_velocity, false, dt);
            return ImplicitContactOutcome {
                friction_force,
                normal_load,
                stuck: false,
                slip_velocity,
            };
        }
        let f_bound = self.friction_bound(normal_load, model);
        let f_stick = rhs / y_contact;
        if f_stick.abs() <= f_bound {
            // Sticking: contact point velocity equals bow velocity; no sliding power.
            let slip_velocity = 0.0;
            self.update_after_solve(f_stick, slip_velocity, true, dt);
            ImplicitContactOutcome {
                friction_force: f_stick,
                normal_load,
                stuck: true,
                slip_velocity,
            }
        } else {
            // In the slip branch |rhs| > y * mu(0) * N (g(0) < 0), and
            // g(|rhs|) = y * mu(|rhs|) * N >= 0, so [0, |rhs|] always brackets a root.
            let mut hi_b = rhs.abs();
            let mut lo_b = 0.0_f64;
            for _ in 0..52 {
                let m = 0.5 * (lo_b + hi_b);
                let val = m + y_contact * self.kinetic_mu(m, model) * normal_load - rhs.abs();
                if val > 0.0 {
                    hi_b = m;
                } else {
                    lo_b = m;
                }
            }
            let m = 0.5 * (lo_b + hi_b);
            let slip_velocity = if rhs >= 0.0 { m } else { -m };
            let force_mag = self.kinetic_mu(m, model) * normal_load;
            let friction_force = if rhs >= 0.0 { force_mag } else { -force_mag };
            self.update_after_solve(friction_force, slip_velocity, false, dt);
            ImplicitContactOutcome {
                friction_force,
                normal_load,
                stuck: false,
                slip_velocity,
            }
        }
    }

    fn update_after_solve(&mut self, force: f64, slip_velocity: f64, stuck: bool, dt: f64) {
        let power = (force.abs() * slip_velocity.abs()).min(4.0);
        self.integrate_wear(power, dt);
        self.state.stick_fraction = if stuck { 1.0 } else { 0.0 };
        self.state.last_friction_force = force;
        self.state.contact_stuck = stuck;
        self.state.slip_velocity = slip_velocity;
    }

    fn integrate_wear(&mut self, power: f64, dt: f64) {
        let heat = self.params.heating_gain * power * dt;
        self.state.excess_temperature = ((self.state.excess_temperature + heat)
            * (-self.params.cooling_rate * dt).exp())
        .min(80.0);
        self.state.shear_work = (self.state.shear_work + 22.0 * power * dt
            - 0.08 * self.state.shear_work * dt)
            .clamp(0.0, 50.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without load, or without a contact response, nothing holds the string: it slips
    /// at the free relative velocity, no force acts, and the warm state only cools.
    #[test]
    fn a_contact_without_load_or_response_slips_freely() {
        for (pressure_scale, y_contact) in [(0.0, 0.3), (1.0, 0.0)] {
            let mut contact = RosinContact::new(RosinParams::default());
            contact.state.excess_temperature = 2.0;
            contact.state.shear_work = 1.0;
            contact.state.contact_stuck = true;
            let out = contact.solve_implicit(
                0.3,
                0.1,
                y_contact,
                pressure_scale,
                1.0 / 48000.0,
                FrictionModel::ShapeChanging,
            );
            assert_eq!(out.friction_force, 0.0);
            assert_eq!(out.slip_velocity, 0.3 - 0.1);
            assert!(!out.stuck && !contact.state.contact_stuck);
            assert!(contact.state.excess_temperature < 2.0);
            assert!(contact.state.shear_work < 1.0);
        }
    }
}
