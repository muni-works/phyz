import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]

# A free-floating box with one actuated hinge arm: nu (1) != nv (7), and it
# touches the ground, so it exercises the actuator map and the contact solve.
BOX_ARM = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="base" pos="0 0 0.12">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
      <body name="arm" pos="0.1 0 0">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hinge" gear="1" ctrlrange="-5 5"/>
  </actuator>
</mujoco>
"""


@pytest.fixture
def repo():
    return REPO


@pytest.fixture
def box_arm():
    import phyz

    return phyz.load_mjcf_string(BOX_ARM)
