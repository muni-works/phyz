//! `Simulator`: the single-environment stepper.

use numpy::PyArray1;
use phyz::{ContactMaterial, Simulator};
use pyo3::prelude::*;

use crate::model::PyModel;
use crate::state::PyState;

/// Steps one state. `ground` is the height of an infinite ground plane, or
/// `None` for no ground. Contacts (ground and body-body) go through the convex
/// solver that `rollout_gradient` differentiates.
#[pyclass(name = "Simulator", module = "phyz", unsendable)]
pub struct PySimulator {
    inner: Simulator,
    ground: Option<f64>,
    material: ContactMaterial,
}

#[pymethods]
impl PySimulator {
    #[new]
    #[pyo3(signature = (ground = Some(0.0), friction = 0.5, integrator = "euler"))]
    fn new(ground: Option<f64>, friction: f64, integrator: &str) -> PyResult<Self> {
        let inner = match integrator {
            "euler" => Simulator::new(),
            "rk4" => {
                if ground.is_some() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "rk4 has no contact path; pass ground=None or use integrator='euler'",
                    ));
                }
                Simulator::rk4()
            }
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "integrator must be 'euler' or 'rk4', got {other:?}"
                )));
            }
        };
        let material = ContactMaterial { friction, ..Default::default() };
        Ok(Self { inner, ground, material })
    }

    /// Advance `n` steps in place. Returns the realized generalized
    /// acceleration of the last step (length `nv`).
    #[pyo3(signature = (model, state, n = 1))]
    fn step<'py>(
        &self,
        py: Python<'py>,
        model: &PyModel,
        state: &mut PyState,
        n: usize,
    ) -> Bound<'py, PyArray1<f64>> {
        let m = &model.inner;
        let mut acc = phyz::DVec::zeros(m.nv);
        for _ in 0..n {
            match self.ground {
                Some(h) => acc = self.inner.step_with_contacts(m, &mut state.inner, h, &self.material),
                None => {
                    let v0 = state.inner.v.clone();
                    self.inner.step(m, &mut state.inner);
                    acc = &(&state.inner.v - &v0) * (1.0 / m.dt);
                }
            }
        }
        PyArray1::from_slice(py, acc.as_slice())
    }

    fn __repr__(&self) -> String {
        format!("Simulator(ground={:?}, friction={})", self.ground, self.material.friction)
    }
}
