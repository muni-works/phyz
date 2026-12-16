//! `Model` and the loaders that produce one.

use std::sync::Arc;

use numpy::{PyArray1, PyArray2};
use phyz::Model;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

use crate::state::PyState;

/// A rigid-body model: kinematic tree, inertias, joints, actuators, geometry.
///
/// Immutable from Python. Shared (not copied) by every `State`,
/// `Simulator` and `BatchSim` built from it.
#[pyclass(name = "Model", module = "phyz", frozen)]
pub struct PyModel {
    pub(crate) inner: Arc<Model>,
    /// Loader notes: MJCF features that were dropped, URDF approximations.
    warnings: Vec<String>,
}

impl PyModel {
    pub(crate) fn new(model: Model, warnings: Vec<String>) -> Self {
        Self { inner: Arc::new(model), warnings }
    }
}

/// Load an MJCF (MuJoCo XML) file. Includes and mesh paths resolve relative
/// to the file. Features phyz does not model are listed in `Model.warnings`
/// rather than silently dropped.
#[pyfunction]
pub fn load_mjcf(path: std::path::PathBuf) -> PyResult<PyModel> {
    let loader = phyz_mjcf::MjcfLoader::from_file(&path)
        .map_err(|e| PyIOError::new_err(format!("{}: {e}", path.display())))?;
    let warnings = loader
        .unsupported()
        .iter()
        .map(|u| format!("<{}>: {}", u.tag, u.detail))
        .collect();
    Ok(PyModel::new(loader.build_model(), warnings))
}

/// Load MJCF from an XML string (no includes or mesh files).
#[pyfunction]
pub fn load_mjcf_string(xml: &str) -> PyResult<PyModel> {
    let loader = phyz_mjcf::MjcfLoader::from_xml_str(xml)
        .map_err(|e| PyValueError::new_err(format!("MJCF: {e}")))?;
    let warnings = loader
        .unsupported()
        .iter()
        .map(|u| format!("<{}>: {}", u.tag, u.detail))
        .collect();
    Ok(PyModel::new(loader.build_model(), warnings))
}

/// Load a URDF file. `floating=True` gives the root link a 6-DOF free joint
/// (legged robots); the default welds it to the world (arms). Meshes are not
/// loaded; see `Model.warnings`.
#[pyfunction]
#[pyo3(signature = (path, floating = false, dt = None))]
pub fn load_urdf(path: std::path::PathBuf, floating: bool, dt: Option<f64>) -> PyResult<PyModel> {
    let options = phyz_urdf::UrdfOptions {
        base: if floating {
            phyz_urdf::BaseKind::Floating
        } else {
            phyz_urdf::BaseKind::Fixed
        },
        dt,
        ..Default::default()
    };
    let urdf = phyz_urdf::load_file(&path, &options)
        .map_err(|e| PyIOError::new_err(format!("{}: {e}", path.display())))?;
    let mut warnings = urdf.warnings;
    for m in &urdf.mesh_refs {
        warnings.push(format!("mesh not loaded on link {:?}", m.link));
    }
    Ok(PyModel::new(urdf.model, warnings))
}

#[pymethods]
impl PyModel {
    /// A fresh state: q = 0, v = 0, ctrl = 0. A free joint's q is
    /// `[wx, wy, wz, x, y, z]` (rotation vector first, then position), so
    /// a floating base sits at its MJCF `pos`; `q[5]` offsets its height.
    fn default_state(&self) -> PyState {
        PyState { inner: self.inner.default_state() }
    }

    /// Generalized position count. A free joint contributes 6 (rotation
    /// vector, then translation), not MuJoCo's 7 (translation, quaternion).
    #[getter]
    fn nq(&self) -> usize {
        self.inner.nq
    }
    /// Generalized velocity count.
    #[getter]
    fn nv(&self) -> usize {
        self.inner.nv
    }
    /// Actuator count (MuJoCo's `nu`). With no actuators, `ctrl` is a
    /// generalized force of length `nv`.
    #[getter]
    fn nu(&self) -> usize {
        self.inner.nu()
    }
    /// Length of the control vector `State.ctrl`: `nu`, or `nv` if the model
    /// has no actuators.
    #[getter]
    fn nctrl(&self) -> usize {
        ctrl_len(&self.inner)
    }
    #[getter]
    fn nbodies(&self) -> usize {
        self.inner.nbodies()
    }
    #[getter]
    fn dt(&self) -> f64 {
        self.inner.dt
    }
    #[getter]
    fn gravity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let g = self.inner.gravity;
        PyArray1::from_slice(py, &[g.x, g.y, g.z])
    }
    #[getter]
    fn body_names(&self) -> Vec<String> {
        self.inner.bodies.iter().map(|b| b.name.clone()).collect()
    }
    /// Body masses in kg, in body order.
    #[getter]
    fn body_mass<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let m: Vec<f64> = self.inner.bodies.iter().map(|b| b.inertia.mass).collect();
        PyArray1::from_vec(py, m)
    }
    /// Per-actuator `[lo, hi]` control range; `[-inf, inf]` where unlimited.
    #[getter]
    fn ctrl_range<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = ctrl_len(&self.inner);
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                self.inner
                    .actuators
                    .get(i)
                    .and_then(|a| a.ctrl_range)
                    .map(|r| r.to_vec())
                    .unwrap_or(vec![f64::NEG_INFINITY, f64::INFINITY])
            })
            .collect();
        PyArray2::from_vec2(py, &rows).expect("rectangular")
    }
    /// What the loader could not represent. Empty is the goal; read this
    /// before trusting a model you did not author.
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "Model(nq={}, nv={}, nu={}, nbodies={}, dt={})",
            self.inner.nq,
            self.inner.nv,
            self.inner.nu(),
            self.inner.nbodies(),
            self.inner.dt
        )
    }
}

pub(crate) fn ctrl_len(m: &Model) -> usize {
    if m.actuators.is_empty() { m.nv } else { m.nu() }
}
