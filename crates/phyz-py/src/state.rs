//! `State`: q, v, ctrl, time.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use phyz::{DVec, State};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Simulation state. Getters return copies; assign a whole array to write.
#[pyclass(name = "State", module = "phyz", skip_from_py_object)]
#[derive(Clone)]
pub struct PyState {
    pub(crate) inner: State,
}

pub(crate) fn write(dst: &mut DVec, src: &[f64], what: &str) -> PyResult<()> {
    if src.len() != dst.len() {
        return Err(PyValueError::new_err(format!(
            "{what}: expected length {}, got {}",
            dst.len(),
            src.len()
        )));
    }
    for (d, s) in dst.as_mut_slice().iter_mut().zip(src) {
        *d = *s;
    }
    Ok(())
}

#[pymethods]
impl PyState {
    #[getter]
    fn q<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.q.as_slice())
    }
    #[setter]
    fn set_q(&mut self, q: PyReadonlyArray1<f64>) -> PyResult<()> {
        write(&mut self.inner.q, q.as_slice()?, "q")
    }
    #[getter]
    fn v<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.v.as_slice())
    }
    #[setter]
    fn set_v(&mut self, v: PyReadonlyArray1<f64>) -> PyResult<()> {
        write(&mut self.inner.v, v.as_slice()?, "v")
    }
    #[getter]
    fn ctrl<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.ctrl.as_slice())
    }
    #[setter]
    fn set_ctrl(&mut self, ctrl: PyReadonlyArray1<f64>) -> PyResult<()> {
        // `State.ctrl` is stored at length max(nv, nu); actuator `a` reads
        // entry `a`. Accept the model's `nctrl` (shorter) and zero the rest.
        let src = ctrl.as_slice()?;
        if src.len() > self.inner.ctrl.len() {
            return Err(PyValueError::new_err(format!(
                "ctrl: expected at most {} entries, got {}",
                self.inner.ctrl.len(),
                src.len()
            )));
        }
        let mut full = vec![0.0; self.inner.ctrl.len()];
        full[..src.len()].copy_from_slice(src);
        write(&mut self.inner.ctrl, &full, "ctrl")
    }
    #[getter]
    fn time(&self) -> f64 {
        self.inner.time
    }
    #[setter]
    fn set_time(&mut self, t: f64) {
        self.inner.time = t;
    }
    /// World pose of every body after the last step: `(nbodies, 3)`
    /// positions. Valid once the state has been stepped.
    #[getter]
    fn body_pos<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let rows: Vec<Vec<f64>> = self
            .inner
            .body_xform
            .iter()
            .map(|x| vec![x.pos.x, x.pos.y, x.pos.z])
            .collect();
        if rows.is_empty() {
            return PyArray2::zeros(py, [0, 3], false);
        }
        PyArray2::from_vec2(py, &rows).expect("rectangular")
    }
    fn copy(&self) -> Self {
        self.clone()
    }
    fn __copy__(&self) -> Self {
        self.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "State(nq={}, nv={}, time={:.4})",
            self.inner.q.len(),
            self.inner.v.len(),
            self.inner.time
        )
    }
}
