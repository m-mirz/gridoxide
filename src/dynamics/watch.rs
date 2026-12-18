//! What a run says about its machines together: the angle each is compared with, whether they
//! stay in step, and the recordings kept of them.
//!
//! A rotor angle means something only next to another. In an island with an infinite bus that
//! is the bus; in any other, the **centre of inertia**, the machines' mean angle weighted by
//! their inertia. Both are taken anew after every event, as a trip can split an island or take a
//! machine out of one. A disconnected machine is frozen, not swinging, so it counts for nothing.

use std::f64::consts::{PI, TAU};

use num_complex::Complex;

use crate::network::connected_components;

use super::DynamicSystem;

/// A machine fallen out of step with the rest of its island.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossOfSynchronism {
    /// The end of the step in which it showed, seconds.
    pub time: f64,
    /// The machine, in the order of [`SystemSpec::devices`](super::SystemSpec::devices).
    pub unit: usize,
    /// Its rotor angle from the island's reference then, radians.
    pub angle: f64,
}

/// Something a [`Recording`] has a column of. Where there is nothing to say, as of a
/// disconnected machine, the value is NaN.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// A bus's voltage magnitude, per unit.
    Voltage(usize),
    /// A bus's voltage angle from its island's reference, radians, within ±π.
    VoltageAngle(usize),
    /// The mean speed of the machines in a bus's island, weighted by inertia, per unit: its
    /// frequency. One where only an infinite bus holds it.
    Frequency(usize),
    /// A machine's rotor angle from its island's reference, radians. Not wrapped: a machine
    /// that slips a pole is a whole turn further on.
    RotorAngle(usize),
    /// A machine's speed, per unit.
    Speed(usize),
}

/// Chosen quantities of a run, in single precision: what a long run of a large network can keep
/// where a [`Trajectory`](super::Trajectory) of everything cannot.
///
/// The points just before and just after every event are kept whatever the interval, and so are
/// the first and the last.
#[derive(Clone, Debug)]
pub struct Recording {
    pub quantities: Vec<Quantity>,
    pub time: Vec<f64>,
    /// One row per time, each in the order of `quantities`, after one another.
    pub values: Vec<f32>,
    interval: f64,
    /// The number of intervals begun.
    begun: f64,
}

impl Recording {
    /// Keeps the first step in every `interval` seconds; zero keeps every step.
    pub fn new(quantities: Vec<Quantity>, interval: f64) -> Self {
        Self {
            quantities,
            time: Vec::new(),
            values: Vec::new(),
            interval,
            begun: 0.0,
        }
    }

    pub fn row(&self, k: usize) -> &[f32] {
        let n = self.quantities.len();
        &self.values[k * n..(k + 1) * n]
    }

    /// A quantity's values over time, if it is recorded.
    pub fn series(&self, quantity: Quantity) -> Option<Vec<f32>> {
        let column = self.quantities.iter().position(|q| *q == quantity)?;
        Some((0..self.time.len()).map(|k| self.row(k)[column]).collect())
    }

    /// Whether the interval `t` is in is still without a point.
    fn due(&self, t: f64) -> bool {
        // A step ending a rounding error before the interval does ends with it.
        self.interval <= 0.0 || t >= self.begun * self.interval - self.interval * 1e-6
    }
}

/// An island's angle and frequency.
#[derive(Clone, Copy, Debug)]
struct Reference {
    angle: f64,
    /// The machines' mean speed.
    speed: f64,
}

struct Island {
    /// The voltage angle of its infinite bus.
    infinite: Option<f64>,
    /// Its connected machines.
    units: Vec<usize>,
}

/// A machine's place in the state vector.
struct Rotor {
    angle: usize,
    speed: usize,
    inertia: f64,
}

/// The islands as the last event left them, and their references at the last point.
pub(super) struct Watcher {
    rotors: Vec<Option<Rotor>>,
    island_of: Vec<usize>,
    islands: Vec<Island>,
    references: Vec<Option<Reference>>,
    pub(super) loss: Option<LossOfSynchronism>,
}

impl Watcher {
    pub(super) fn new(system: &DynamicSystem) -> Self {
        let layout = system.pattern.layout();
        let rotors = system
            .models
            .iter()
            .enumerate()
            .map(|(d, model)| {
                Some(Rotor {
                    angle: layout.dev_offset[d] + model.angle_index()?,
                    speed: layout.dev_offset[d] + model.speed_index()?,
                    inertia: model.inertia()?,
                })
            })
            .collect();
        let mut watcher = Self {
            rotors,
            island_of: vec![0; layout.n_bus],
            islands: Vec::new(),
            references: Vec::new(),
            loss: None,
        };
        watcher.find_islands(system);
        watcher
    }

    /// Takes the islands anew, after something was switched.
    pub(super) fn find_islands(&mut self, system: &DynamicSystem) {
        self.islands.clear();
        for (i, buses) in connected_components(&system.ybus).into_iter().enumerate() {
            let infinite = buses
                .iter()
                .find(|&&b| system.pattern.is_fixed(b) && system.v_fixed[b].norm() > 0.0)
                .map(|&b| system.v_fixed[b].arg());
            for b in buses {
                self.island_of[b] = i;
            }
            self.islands.push(Island {
                infinite,
                units: Vec::new(),
            });
        }
        for (unit, &bus) in system.pattern.layout().dev_bus.iter().enumerate() {
            if self.rotors[unit].is_some() && system.models[unit].is_connected() {
                self.islands[self.island_of[bus]].units.push(unit);
            }
        }
    }

    /// Looks at the point `(t, x)`: the references, and whether a machine is out of step.
    pub(super) fn look(&mut self, t: f64, x: &[f64]) {
        self.references.clear();
        for island in &self.islands {
            let rotors = || island.units.iter().filter_map(|&u| self.rotors[u].as_ref());
            let inertia: f64 = rotors().map(|r| r.inertia).sum();
            let mean = |at: fn(&Rotor) -> usize| {
                rotors().map(|r| r.inertia * x[at(r)]).sum::<f64>() / inertia
            };
            self.references
                .push(match (island.infinite, island.units.is_empty()) {
                    (None, true) => None,
                    (Some(angle), true) => Some(Reference { angle, speed: 1.0 }),
                    (infinite, false) => Some(Reference {
                        angle: infinite.unwrap_or_else(|| mean(|r| r.angle)),
                        speed: mean(|r| r.speed),
                    }),
                });
        }
        if self.loss.is_some() {
            return;
        }
        for (island, reference) in self.islands.iter().zip(&self.references) {
            let Some(reference) = reference else { continue };
            let angles = || {
                island.units.iter().filter_map(|&unit| {
                    let rotor = self.rotors[unit].as_ref()?;
                    Some((unit, x[rotor.angle] - reference.angle))
                })
            };
            let Some((unit, angle)) = angles().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            else {
                continue;
            };
            let apart = if island.infinite.is_some() {
                angle.abs()
            } else {
                // From the centre of inertia alone a single machine would never be far, and a
                // heavy one would take the centre along.
                let (least, most) = angles().fold((f64::INFINITY, f64::NEG_INFINITY), |m, a| {
                    (m.0.min(a.1), m.1.max(a.1))
                });
                most - least
            };
            if apart > PI && self.loss.is_none_or(|l| angle.abs() > l.angle.abs()) {
                self.loss = Some(LossOfSynchronism {
                    time: t,
                    unit,
                    angle,
                });
            }
        }
    }

    fn value(
        &self,
        quantity: Quantity,
        system: &DynamicSystem,
        x: &[f64],
        v: &[Complex<f64>],
    ) -> Option<f64> {
        let of_bus = |bus: usize| self.references[*self.island_of.get(bus)?];
        let of_unit = |unit: usize| {
            let rotor = self.rotors.get(unit)?.as_ref()?;
            system.models[unit].is_connected().then_some(rotor)
        };
        match quantity {
            Quantity::Voltage(bus) => Some(v.get(bus)?.norm()),
            Quantity::VoltageAngle(bus) => {
                let angle = v.get(bus)?.arg() - of_bus(bus)?.angle;
                Some(angle - TAU * (angle / TAU).round())
            }
            Quantity::Frequency(bus) => Some(of_bus(bus)?.speed),
            Quantity::RotorAngle(unit) => {
                let rotor = of_unit(unit)?;
                let bus = system.pattern.layout().dev_bus[unit];
                Some(x[rotor.angle] - of_bus(bus)?.angle)
            }
            Quantity::Speed(unit) => Some(x[of_unit(unit)?.speed]),
        }
    }

    /// Adds the point last looked at to `recording`, if it is due or `always` is set.
    pub(super) fn record(
        &self,
        recording: &mut Recording,
        always: bool,
        t: f64,
        system: &DynamicSystem,
        x: &[f64],
        v: &[Complex<f64>],
    ) {
        let due = recording.due(t);
        if !due && !always {
            return;
        }
        if recording.interval > 0.0 && due {
            recording.begun = (t / recording.interval + 1e-6).floor() + 1.0;
        }
        recording.time.push(t);
        for &quantity in &recording.quantities {
            let value = self.value(quantity, system, x, v).unwrap_or(f64::NAN);
            recording.values.push(value as f32);
        }
    }
}
