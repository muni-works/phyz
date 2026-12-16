"""MuJoCo side and scoring for docs/mujoco-parity.md. Test-only; not part of any crate.

    python -I mj_ref.py <menagerie_dir> <k1_xml> <phyz_parity_binary> [ids...]

Runs each pre-registered model in MuJoCo 3.13.0 as shipped, runs the phyz
harness (crates/phyz/examples/mujoco_parity.rs) on the same file, and prints
one JSON row per model plus a markdown table.
"""
import json, subprocess, sys, math
import numpy as np
import mujoco

MODELS = [
    ("g1", "unitree_g1/scene.xml"), ("h1", "unitree_h1/scene.xml"),
    ("t1", "booster_t1/scene.xml"), ("k1", None),
    ("apollo", "apptronik_apollo/scene.xml"), ("go2", "unitree_go2/scene.xml"),
    ("a1", "unitree_a1/scene.xml"), ("anymal_c", "anybotics_anymal_c/scene.xml"),
    ("barkour_vb", "google_barkour_vb/scene.xml"), ("spot", "boston_dynamics_spot/scene.xml"),
    ("cassie", "agility_cassie/scene.xml"), ("2f85", "robotiq_2f85/scene.xml"),
    ("panda", "franka_emika_panda/scene.xml"), ("shadow", "shadow_hand/scene_right.xml"),
]


def reset(m, d):
    if m.nkey > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    else:
        mujoco.mj_resetData(m, d)


def mujoco_side(path):
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    # Metric 2: contact disabled, constraints (limits, equality) active.
    reset(m, d)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    mujoco.mj_forward(m, d)
    qacc = {}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            qacc[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)] = float(d.qacc[m.jnt_dofadr[j]])
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    # Metrics 3, 4: as shipped, ctrl held.
    reset(m, d)
    n1 = int(round(1.0 / m.opt.timestep))
    xpos = None
    for k in range(1, 5 * n1 + 1):
        mujoco.mj_step(m, d)
        if k == n1:
            xpos = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): d.xpos[b].copy() for b in range(1, m.nbody)}
    finite = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
    return dict(nv=m.nv, qacc=qacc, xpos=xpos, finite=finite)


def rigid_only(path, binary):
    """Diagnostic (not a pre-registered metric): metric 2 with joint damping and
    frictionloss removed from both engines."""
    import os
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    reset(m, d)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS)
    m.dof_damping[:] = 0
    mujoco.mj_forward(m, d)
    out = subprocess.run([binary, path], capture_output=True, text=True, timeout=3600,
                         env=dict(os.environ, PARITY_DIAG="nodamp"))
    try:
        ph = json.loads(out.stdout.strip().splitlines()[-1])["qacc"]
    except Exception:
        return None
    num = den = 0.0
    for j in range(m.njnt):
        if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            a = float(d.qacc[m.jnt_dofadr[j]])
            b = ph.get(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j))
            if b is None:
                return float("inf")
            num, den = max(num, abs(b - a)), max(den, abs(a))
    return num / max(den, 1.0)


def score(mj, ph):
    row = {}
    row["loads"] = bool(ph.get("loads")) and ph.get("nv") == mj["nv"]
    if not ph.get("loads"):
        row.update(first_err=None, finite=False, div_1s=None, note=ph.get("error", ""))
        return row
    num = 0.0
    den = 0.0
    missing = 0
    for name, a in mj["qacc"].items():
        b = ph["qacc"].get(name)
        if b is None:
            missing += 1
            continue
        num = max(num, abs(b - a))
        den = max(den, abs(a))
    if not mj["qacc"]:
        raise RuntimeError("no hinge/slide joints read from MuJoCo")
    row["first_err"] = (num / max(den, 1.0)) if missing == 0 else float("inf")
    row["missing_joints"] = missing
    row["finite"] = bool(ph["finite_5s"])
    div = 0.0
    matched = 0
    for name, p in ph["xpos_1s"].items():
        if name in mj["xpos"] and p is not None and None not in p:
            div = max(div, float(np.linalg.norm(np.array(p) - mj["xpos"][name])))
            matched += 1
        elif name in mj["xpos"]:
            div = float("inf")
    row["div_1s"] = div if matched else float("inf")
    row["matched_bodies"] = matched
    return row


def main():
    menag, k1, binary = sys.argv[1:4]
    only = set(sys.argv[4:])
    rows = []
    for mid, rel in MODELS:
        if only and mid not in only:
            continue
        path = k1 if rel is None else f"{menag}/{rel}"
        mj = mujoco_side(path)
        out = subprocess.run([binary, path], capture_output=True, text=True, timeout=3600)
        try:
            ph = json.loads(out.stdout.strip().splitlines()[-1])
        except Exception:
            ph = {"loads": False, "error": (out.stderr or out.stdout)[-300:]}
        r = score(mj, ph)
        r["id"] = mid
        r["rigid_only_err"] = rigid_only(path, binary) if ph.get("loads") else None
        r["notes"] = ph.get("notes", [])
        r["phyz_wall_s"] = ph.get("wall_s")
        rows.append(r)
        print(json.dumps(r, default=float), flush=True)

    def f(x, fmt):
        return "—" if x is None else ("inf" if x == float("inf") else fmt.format(x))
    print("\n| model | loads | first-step err (≤1e-3) | 5 s finite | div @1 s (≤5 cm) | diag: rigid-only err |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        fe, dv = r.get("first_err"), r.get("div_1s")
        p2 = fe is not None and fe <= 1e-3
        p4 = dv is not None and dv <= 0.05
        print(f"| {r['id']} | {'pass' if r['loads'] else 'FAIL'} | {f(fe, '{:.1e}')} {'pass' if p2 else 'FAIL'} "
              f"| {'pass' if r['finite'] else 'FAIL'} | {f(dv if dv is None else dv*100, '{:.2f}')} cm {'pass' if p4 else 'FAIL'} "
              f"| {f(r.get('rigid_only_err'), '{:.1e}')} |")


if __name__ == "__main__":
    main()
