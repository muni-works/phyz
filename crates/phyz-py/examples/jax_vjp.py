"""phyz's contact adjoint as a JAX primitive via jax.custom_vjp.

The rollout runs in phyz (Rust). JAX sees a function ctrl -> q_T whose
backward pass is one phyz adjoint, so it composes with jax.grad, optax, etc.

    pip install phyz-*.whl "jax[cpu]"
    python jax_vjp.py
"""

import jax
import jax.numpy as jnp
import numpy as np

import phyz

jax.config.update("jax_enable_x64", True)

model = phyz.load_mjcf_string("""
<mujoco><option timestep="0.002"/><worldbody>
  <body name="base" pos="0 0 0.1"><freejoint/>
    <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    <body name="arm" pos="0.1 0 0"><joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.2"/></body>
  </body></worldbody>
  <actuator><motor joint="hinge" ctrlrange="-5 5"/></actuator></mujoco>""")
q0 = np.zeros(model.nq)
v0 = np.zeros(model.nv)
v0[3] = 0.3  # sliding in x


def _final_q(ctrl):
    qs, _ = phyz.rollout(model, q0, v0, np.asarray(ctrl))
    return qs[-1]


@jax.custom_vjp
def final_q(ctrl):
    return jax.pure_callback(_final_q, jax.ShapeDtypeStruct((model.nq,), jnp.float64), ctrl)


def _fwd(ctrl):
    return final_q(ctrl), ctrl


def _bwd(ctrl, cot):
    def vjp(c, w):
        return phyz.rollout_gradient(model, q0, v0, np.asarray(c), dq_T=np.asarray(w)).d_ctrl

    return (jax.pure_callback(vjp, jax.ShapeDtypeStruct(ctrl.shape, jnp.float64), ctrl, cot),)


final_q.defvjp(_fwd, _bwd)


def loss(ctrl):
    q = final_q(ctrl)
    return (q[3] - 0.05) ** 2 + 0.1 * q[6] ** 2  # base x to 5 cm, arm level


ctrl = jnp.zeros((20, model.nctrl))
for it in range(5):
    val, g = jax.value_and_grad(loss)(ctrl)
    print(f"iter {it}: loss {float(val):.3e}  |grad| {float(jnp.linalg.norm(g)):.3e}")
    ctrl = ctrl - 50.0 * g
