//! The contact adjoint: exact gradients of a rollout through the convex
//! contact solve (`phyz::diff::convex_adjoint_gradient`).

use std::cell::RefCell;

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use phyz::diff::{
    ConvexAdjointError, ConvexContactRollout, FinalStateObjective, convex_adjoint_gradient,
};
use phyz::{ContactMaterial, ContactSolverConfig, DVec, Model, Simulator};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::GradientError;
use crate::model::{PyModel, ctrl_len};

/// Result of `rollout_gradient`. Every array is a fresh NumPy copy.
#[pyclass(name = "Gradients", module = "phyz", frozen)]
pub struct PyGradients {
    /// The objective at the nominal rollout.
    #[pyo3(get)]
    objective: f64,
    #[pyo3(get)]
    d_q0: Py<PyArray1<f64>>,
    #[pyo3(get)]
    d_v0: Py<PyArray1<f64>>,
    /// `(T, model.nctrl)`: dJ/dctrl per step.
    #[pyo3(get)]
    d_ctrl: Py<PyArray2<f64>>,
    /// `(nbodies, 10)`: dJ/d[m, cx, cy, cz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz].
    #[pyo3(get)]
    d_inertia: Py<PyArray2<f64>>,
    /// dJ/d(friction coefficient), one shared scalar. Zero if nothing slips.
    #[pyo3(get)]
    d_friction: f64,
    #[pyo3(get)]
    d_restitution: f64,
}

#[pymethods]
impl PyGradients {
    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "Gradients(objective={:.6}, T={})",
            self.objective,
            self.d_ctrl.bind(py).shape()[0]
        )
    }
}

fn mat<'py>(py: Python<'py>, rows: Vec<Vec<f64>>, ncol: usize) -> Bound<'py, PyArray2<f64>> {
    if rows.is_empty() {
        return PyArray2::zeros(py, [0, ncol], false);
    }
    PyArray2::from_vec2(py, &rows).expect("rectangular")
}

fn vec_of(a: &PyReadonlyArray1<f64>, n: usize, what: &str) -> PyResult<DVec> {
    let s = a.as_slice()?;
    if s.len() != n {
        return Err(PyValueError::new_err(format!("{what}: expected length {n}, got {}", s.len())));
    }
    Ok(DVec::from_slice(s))
}

/// `(T, nctrl)` NumPy controls → the length-`nv` per-step vectors the adjoint
/// takes. With actuators, the first `nu` entries are the actuator controls
/// and the rest are padding the actuator map ignores.
fn ctrl_rows(m: &Model, ctrl: &PyReadonlyArray2<f64>) -> PyResult<Vec<DVec>> {
    let c = ctrl.as_array();
    let nc = ctrl_len(m);
    if c.ncols() != nc {
        return Err(PyValueError::new_err(format!(
            "ctrl: expected shape (T, {nc}), got {:?}",
            c.shape()
        )));
    }
    Ok(c.rows()
        .into_iter()
        .map(|r| {
            let mut u = DVec::zeros(m.nv);
            for (j, x) in r.iter().enumerate() {
                u[j] = *x;
            }
            u
        })
        .collect())
}

/// Roll out `ctrl` (shape `(T, model.nctrl)`) from `(q0, v0)` with contacts.
/// Returns `(qs, vs)` of shapes `(T+1, nq)` and `(T+1, nv)`, initial state
/// included. Same physics as `Simulator.step` and `rollout_gradient`.
#[pyfunction]
#[pyo3(signature = (model, q0, v0, ctrl, ground = Some(0.0), friction = 0.5))]
pub fn rollout<'py>(
    py: Python<'py>,
    model: &PyModel,
    q0: PyReadonlyArray1<f64>,
    v0: PyReadonlyArray1<f64>,
    ctrl: PyReadonlyArray2<f64>,
    ground: Option<f64>,
    friction: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let m = &*model.inner;
    let mut s = m.default_state();
    s.q = vec_of(&q0, m.nq, "q0")?;
    s.v = vec_of(&v0, m.nv, "v0")?;
    let c = ctrl.as_array();
    if c.ncols() != ctrl_len(m) {
        return Err(PyValueError::new_err(format!(
            "ctrl: expected shape (T, {}), got {:?}",
            ctrl_len(m),
            c.shape()
        )));
    }
    let rows: Vec<Vec<f64>> = c.rows().into_iter().map(|r| r.to_vec()).collect();
    let material = ContactMaterial { friction, ..Default::default() };
    let (qs, vs) = py.detach(move || {
        let sim = Simulator::new();
        let mut qs = vec![s.q.as_slice().to_vec()];
        let mut vs = vec![s.v.as_slice().to_vec()];
        for r in rows {
            for (d, x) in s.ctrl.as_mut_slice().iter_mut().zip(&r) {
                *d = *x;
            }
            match ground {
                Some(h) => {
                    sim.step_with_contacts(m, &mut s, h, &material);
                }
                None => sim.step(m, &mut s),
            }
            qs.push(s.q.as_slice().to_vec());
            vs.push(s.v.as_slice().to_vec());
        }
        (qs, vs)
    });
    Ok((mat(py, qs, m.nq), mat(py, vs, m.nv)))
}

/// Exact gradient of a terminal objective `J(q_T, v_T)` through `T` contact
/// steps, by one adjoint pass through the convex contact solve.
///
/// Give the objective one of two ways:
///   * `dq_T` / `dv_T` cotangents: `J = dq_T·q_T + dv_T·v_T`. This is a
///     vector-Jacobian product, what `jax.custom_vjp` wants.
///   * `objective(q_T, v_T) -> (J, dJ/dq_T, dJ/dv_T)`, a Python callable.
///
/// `smooth=True` uses the solver's gradient preset (softer, better-behaved
/// sensitivities); the default differentiates the exact physics `Simulator`
/// steps. Raises `phyz.GradientError` when the solve did not converge or the
/// KKT system is singular: the derivative is refused, never guessed.
#[pyfunction]
#[pyo3(signature = (model, q0, v0, ctrl, *, dq_T = None, dv_T = None, objective = None,
                    ground = 0.0, friction = 0.5, restitution = 0.0, smooth = false))]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub fn rollout_gradient(
    py: Python<'_>,
    model: &PyModel,
    q0: PyReadonlyArray1<f64>,
    v0: PyReadonlyArray1<f64>,
    ctrl: PyReadonlyArray2<f64>,
    dq_T: Option<PyReadonlyArray1<f64>>,
    dv_T: Option<PyReadonlyArray1<f64>>,
    objective: Option<Bound<'_, PyAny>>,
    ground: f64,
    friction: f64,
    restitution: f64,
    smooth: bool,
) -> PyResult<PyGradients> {
    let m = &*model.inner;
    let (nq, nv) = (m.nq, m.nv);
    let q0 = vec_of(&q0, nq, "q0")?;
    let v0 = vec_of(&v0, nv, "v0")?;
    let us = ctrl_rows(m, &ctrl)?;
    let steps = us.len();

    let linear = dq_T.is_some() || dv_T.is_some();
    if linear == objective.is_some() {
        return Err(PyValueError::new_err(
            "give exactly one of: dq_T/dv_T cotangents, or objective=callable",
        ));
    }
    let wq = match &dq_T {
        Some(a) => vec_of(a, nq, "dq_T")?.as_slice().to_vec(),
        None => vec![0.0; nq],
    };
    let wv = match &dv_T {
        Some(a) => vec_of(a, nv, "dv_T")?.as_slice().to_vec(),
        None => vec![0.0; nv],
    };

    // A Python objective is called with the GIL held (we never release it on
    // this path). Its errors are parked here and re-raised after the pass.
    let err: RefCell<Option<PyErr>> = RefCell::new(None);
    let call = |q: &[f64], v: &[f64]| -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let f = objective.as_ref()?;
        let r = f
            .call1((PyArray1::from_slice(py, q), PyArray1::from_slice(py, v)))
            .and_then(|o| o.extract::<(f64, Vec<f64>, Vec<f64>)>());
        match r {
            Ok((j, gq, gv)) if gq.len() == q.len() && gv.len() == v.len() => Some((j, gq, gv)),
            Ok(_) => {
                err.borrow_mut().get_or_insert(PyValueError::new_err(
                    "objective must return (J, dJ/dq of length nq, dJ/dv of length nv)",
                ));
                None
            }
            Err(e) => {
                err.borrow_mut().get_or_insert(e);
                None
            }
        }
    };
    let value = |q: &[f64], v: &[f64]| -> f64 {
        if linear {
            q.iter().zip(&wq).map(|(a, b)| a * b).sum::<f64>()
                + v.iter().zip(&wv).map(|(a, b)| a * b).sum::<f64>()
        } else {
            call(q, v).map_or(f64::NAN, |r| r.0)
        }
    };
    let gradient = |q: &[f64], v: &[f64]| -> (Vec<f64>, Vec<f64>) {
        if linear {
            (wq.clone(), wv.clone())
        } else {
            call(q, v).map_or((vec![0.0; q.len()], vec![0.0; v.len()]), |r| (r.1, r.2))
        }
    };
    let obj = FinalStateObjective { value: &value, gradient: &gradient };
    let ctrl_fn = |t: usize| us[t].clone();
    let rollout = ConvexContactRollout {
        model: m,
        ground_height: ground,
        material: ContactMaterial { friction, restitution, ..Default::default() },
        config: if smooth { ContactSolverConfig::gradients() } else { ContactSolverConfig::simulation() },
        q0,
        v0,
        steps,
        ctrl: &ctrl_fn,
    };
    let g = convex_adjoint_gradient(&rollout, &obj);
    if let Some(e) = err.into_inner() {
        return Err(e);
    }
    let g = g.map_err(|e| GradientError::new_err(describe(&e)))?;

    let nc = ctrl_len(m);
    let d_ctrl: Vec<Vec<f64>> = g.d_ctrl.iter().map(|d| d.as_slice()[..nc].to_vec()).collect();
    let d_inertia: Vec<Vec<f64>> = g.d_inertia.iter().map(|r| r.to_vec()).collect();
    Ok(PyGradients {
        objective: g.objective,
        d_q0: PyArray1::from_slice(py, g.d_q0.as_slice()).unbind(),
        d_v0: PyArray1::from_slice(py, g.d_v0.as_slice()).unbind(),
        d_ctrl: mat(py, d_ctrl, nc).unbind(),
        d_inertia: mat(py, d_inertia, 10).unbind(),
        d_friction: g.d_friction,
        d_restitution: g.d_restitution,
    })
}

fn describe(e: &ConvexAdjointError) -> String {
    match e {
        ConvexAdjointError::Unconverged { step, iterations, residual } => format!(
            "contact solve did not converge at step {step} ({iterations} iterations, residual {residual:.3e}); \
             the gradient there is undefined. Try smooth=True, a shorter horizon, or a different initial state."
        ),
        other => format!("{other:?}"),
    }
}
