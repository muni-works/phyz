"""phyz: differentiable rigid-body physics.

Everything that computes is Rust (the ``phyz._phyz`` extension). This package
re-exports it and adds Gymnasium wrappers in :mod:`phyz.gym`.

    import phyz
    model = phyz.load_mjcf("scene.xml")
    sim = phyz.Simulator()            # ground plane at z = 0
    state = model.default_state()
    sim.step(model, state, n=100)
    g = phyz.rollout_gradient(model, q0, v0, ctrl, dq_T=w)   # exact contact adjoint
"""

from ._phyz import (  # noqa: F401
    BatchSim,
    GradientError,
    Gradients,
    Model,
    Simulator,
    State,
    __version__,
    load_mjcf,
    load_mjcf_string,
    load_urdf,
    rollout,
    rollout_gradient,
)

__all__ = [
    "BatchSim",
    "GradientError",
    "Gradients",
    "Model",
    "Simulator",
    "State",
    "__version__",
    "load_mjcf",
    "load_mjcf_string",
    "load_urdf",
    "rollout",
    "rollout_gradient",
]
