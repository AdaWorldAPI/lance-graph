//! Bow-hair / rosin contact state (HYPOTHESIZED thermal + shear memory mechanism).
//! Stick/slip compliance, normal force and contact point are explicit parameters;
//! rosin temperature and shear-work state are separate from string and body motion.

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
}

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

    /// Compute friction force (N, arbitrary mechanical scale) given bow speed and string point velocity.
    pub fn step(
        &mut self,
        bow_speed: f64,
        string_velocity: f64,
        pressure_scale: f64,
        dt: f64,
    ) -> f64 {
        let slip = bow_speed - string_velocity;
        let v_char = 0.08;
        let v_norm = (slip.abs() / v_char).min(20.0);
        // Velocity-weakening friction curve with bounded static coefficient.
        let mu_dry = 0.35 + 0.75 / (1.0 + v_norm * v_norm);
        let mem_factor = if self.params.memory_enabled {
            (1.0 - 0.02 * self.state.shear_work - 0.012 * self.state.excess_temperature)
                .clamp(0.45, 1.1)
        } else {
            1.0
        };
        let mu = mu_dry * mem_factor;
        let sign = if slip >= 0.0 { 1.0 } else { -1.0 };
        let force = sign * mu * self.params.normal_force * pressure_scale.max(0.0);
        // Frictional power dissipates into hair/rosin interface (HYPOTHESIZED).
        let power = (force.abs() * slip.abs()).min(4.0);
        let heat = self.params.heating_gain * power * dt;
        self.state.excess_temperature = ((self.state.excess_temperature + heat)
            * (-self.params.cooling_rate * dt).exp())
        .min(80.0);
        self.state.shear_work = (self.state.shear_work + 22.0 * power * dt
            - 0.08 * self.state.shear_work * dt)
            .clamp(0.0, 50.0);
        self.state.stick_fraction = if slip.abs() < 0.02 { 1.0 } else { 0.0 };
        self.state.last_friction_force = force;
        force
    }
}
