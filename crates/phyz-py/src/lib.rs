//! Python bindings for phyz.
//!
//! The native module is `phyz._phyz`; the `phyz` Python package re-exports
//! it and adds the pure-Python Gymnasium wrappers on top. Everything that
//! computes lives in Rust: this crate only converts between NumPy and the
//! phyz types.

use pyo3::prelude::*;

mod batch;
mod grad;
mod model;
mod simulator;
mod state;

pyo3::create_exception!(_phyz, GradientError, pyo3::exceptions::PyRuntimeError);

#[pymodule]
fn _phyz(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<model::PyModel>()?;
    m.add_class::<state::PyState>()?;
    m.add_class::<simulator::PySimulator>()?;
    m.add_class::<batch::PyBatchSim>()?;
    m.add_class::<grad::PyGradients>()?;
    m.add_function(wrap_pyfunction!(model::load_mjcf, m)?)?;
    m.add_function(wrap_pyfunction!(model::load_mjcf_string, m)?)?;
    m.add_function(wrap_pyfunction!(model::load_urdf, m)?)?;
    m.add_function(wrap_pyfunction!(grad::rollout, m)?)?;
    m.add_function(wrap_pyfunction!(grad::rollout_gradient, m)?)?;
    m.add("GradientError", m.py().get_type::<GradientError>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
