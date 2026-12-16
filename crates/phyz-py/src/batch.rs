//! `BatchSim`: N copies of one model stepped together, off the GIL.

use std::sync::Arc;

use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use phyz::{ContactMaterial, Model, Simulator, State};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::model::{PyModel, ctrl_len};
use crate::state::write;

/// N independent environments sharing one `Model`.
///
/// `step` releases the GIL and splits the batch across `threads` OS threads
/// (default: all cores). Each environment gets a fresh `Simulator` per call,
/// so the contact warm-start cache carries across `substeps` but not across
/// calls; results are deterministic and independent of the thread count, and
/// agree with a single `Simulator` to round-off (~1e-10), not bit for bit.
#[pyclass(name = "BatchSim", module = "phyz")]
pub struct PyBatchSim {
    model: Arc<Model>,
    states: Vec<State>,
    initial: State,
    ground: Option<f64>,
    material: ContactMaterial,
    threads: usize,
}

fn rows<'py>(py: Python<'py>, it: impl Iterator<Item = Vec<f64>>, ncol: usize) -> Bound<'py, PyArray2<f64>> {
    let rows: Vec<Vec<f64>> = it.collect();
    if rows.is_empty() {
        return PyArray2::zeros(py, [0, ncol], false);
    }
    PyArray2::from_vec2(py, &rows).expect("rectangular")
}

#[pymethods]
impl PyBatchSim {
    #[new]
    #[pyo3(signature = (model, num_envs, ground = Some(0.0), friction = 0.5, threads = None))]
    fn new(
        model: &PyModel,
        num_envs: usize,
        ground: Option<f64>,
        friction: f64,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let initial = model.inner.default_state();
        let threads = threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
            .clamp(1, num_envs);
        Ok(Self {
            model: model.inner.clone(),
            states: vec![initial.clone(); num_envs],
            initial,
            ground,
            material: ContactMaterial { friction, ..Default::default() },
            threads,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.states.len()
    }

    /// `(num_envs, nq)` copy of every environment's positions.
    #[getter]
    fn q<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows(py, self.states.iter().map(|s| s.q.as_slice().to_vec()), self.model.nq)
    }
    /// `(num_envs, nv)` copy of every environment's velocities.
    #[getter]
    fn v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows(py, self.states.iter().map(|s| s.v.as_slice().to_vec()), self.model.nv)
    }
    #[getter]
    fn time<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        numpy::PyArray1::from_vec(py, self.states.iter().map(|s| s.time).collect())
    }

    /// Set the state `reset` returns to. Defaults to `model.default_state()`.
    fn set_initial(&mut self, q: PyReadonlyArray1<f64>, v: PyReadonlyArray1<f64>) -> PyResult<()> {
        write(&mut self.initial.q, q.as_slice()?, "q")?;
        write(&mut self.initial.v, v.as_slice()?, "v")
    }

    /// Reset the listed environments (all if `ids` is None) to the initial
    /// state, optionally overriding q/v with `(len(ids), nq)` / `(len(ids), nv)`.
    #[pyo3(signature = (ids = None, q = None, v = None))]
    fn reset(
        &mut self,
        ids: Option<Vec<usize>>,
        q: Option<PyReadonlyArray2<f64>>,
        v: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<()> {
        let ids = ids.unwrap_or_else(|| (0..self.states.len()).collect());
        let qa = q.as_ref().map(|a| a.as_array());
        let va = v.as_ref().map(|a| a.as_array());
        for (k, &i) in ids.iter().enumerate() {
            let s = self
                .states
                .get_mut(i)
                .ok_or_else(|| PyValueError::new_err(format!("env id {i} out of range")))?;
            *s = self.initial.clone();
            if let Some(qa) = &qa {
                let row: Vec<f64> = qa.row(k).iter().copied().collect();
                write(&mut s.q, &row, "q")?;
            }
            if let Some(va) = &va {
                let row: Vec<f64> = va.row(k).iter().copied().collect();
                write(&mut s.v, &row, "v")?;
            }
        }
        Ok(())
    }

    /// Apply `ctrl` (`(num_envs, model.nctrl)`), advance `substeps` steps.
    #[pyo3(signature = (ctrl, substeps = 1))]
    fn step(&mut self, py: Python<'_>, ctrl: PyReadonlyArray2<f64>, substeps: usize) -> PyResult<()> {
        let n = self.states.len();
        let nc = ctrl_len(&self.model);
        let c = ctrl.as_array();
        if c.shape() != [n, nc] {
            return Err(PyValueError::new_err(format!(
                "ctrl: expected shape ({n}, {nc}), got {:?}",
                c.shape()
            )));
        }
        for (s, row) in self.states.iter_mut().zip(c.rows()) {
            for (d, x) in s.ctrl.as_mut_slice().iter_mut().zip(row.iter()) {
                *d = *x;
            }
        }
        let model = &*self.model;
        let (ground, material) = (self.ground, &self.material);
        let chunk = n.div_ceil(self.threads);
        let states = &mut self.states;
        py.detach(|| {
            std::thread::scope(|scope| {
                for part in states.chunks_mut(chunk) {
                    scope.spawn(move || {
                        for s in part.iter_mut() {
                            // One simulator per environment, so no env's
                            // warm-start cache seeds another's solve.
                            let sim = Simulator::new();
                            for _ in 0..substeps {
                                match ground {
                                    Some(h) => {
                                        sim.step_with_contacts(model, s, h, material);
                                    }
                                    None => sim.step(model, s),
                                }
                            }
                        }
                    });
                }
            });
        });
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("BatchSim(num_envs={}, threads={})", self.states.len(), self.threads)
    }
}
