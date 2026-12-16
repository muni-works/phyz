//! MJCF features the MuJoCo parity lane made real (`docs/mujoco-parity.md`).

use phyz::*;
use phyz_contact::ContactMaterial;

/// A light hinge (head-pitch scale, 2e-3 kg m²) swung into its limit. The
/// historical explicit penalty limit (`k = 1000`, `d = 60`) has `dt·d/M = 30`
/// at 1 ms and diverges; the implicit treatment phyz-mjcf selects stays
/// bounded. This is the mechanism that sent the vendor K1 MJCF to NaN.
#[test]
fn light_joint_hitting_its_limit_stays_bounded_only_when_implicit() {
    let xml = r#"
    <mujoco><option timestep="0.001" gravity="0 0 0"/>
      <worldbody><body name="b"><joint name="j" type="hinge" axis="0 0 1" range="-0.3 0.3"/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="0.002 0.002 0.002"/></body></worldbody>
    </mujoco>"#;
    let loader = phyz_mjcf::MjcfLoader::from_xml_str(xml).unwrap();
    let run = |mode: phyz_model::LimitIntegration| {
        let mut m = loader.build_model();
        m.joints[0].limit_integration = mode;
        let mut s = m.default_state();
        s.v[0] = 5.0;
        let sim = Simulator::new();
        let mut peak = 0.0f64;
        for _ in 0..2000 {
            sim.step(&m, &mut s);
            peak = peak.max(s.v[0].abs());
            if !peak.is_finite() {
                break;
            }
        }
        peak
    };
    let explicit = run(phyz_model::LimitIntegration::Explicit);
    let implicit = run(phyz_model::LimitIntegration::Implicit);
    assert!(
        explicit.is_nan() || explicit >= 1e3,
        "explicit limit did not blow up: peak {explicit}"
    );
    assert!(
        implicit <= 5.0 + 1e-9,
        "implicit limit gained energy: peak {implicit}"
    );
}

/// A four-bar closed with `<equality connect>`: without the equality the
/// coupler falls away; with it the loop stays closed to sub-millimetre.
#[test]
fn equality_connect_closes_a_four_bar_in_the_contact_step() {
    let xml = r#"
    <mujoco><option timestep="0.001"/>
      <worldbody>
        <body name="crank"><joint name="j0" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.01"/>
          <body name="coupler" pos="0 0 -0.2"><joint name="j1" type="hinge" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.01"/>
            <body name="end" pos="0.3 0 0"/></body></body>
        <body name="rocker" pos="0.3 0 0"><joint name="j2" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.01"/></body>
      </worldbody>
      <equality><connect body1="end" body2="rocker" anchor="0 0 0"/></equality>
      <keyframe><key qvel="2 0 0"/></keyframe>
    </mujoco>"#;
    let loader = phyz_mjcf::MjcfLoader::from_xml_str(xml).unwrap();
    let model = loader.build_model();
    assert_eq!(model.equalities.len(), 1);
    let gap = |m: &phyz_model::Model, s: &phyz_model::State| {
        let (x, _) = phyz_rigid::forward_kinematics(m, s);
        let e = m.body_index("end").unwrap();
        let r = m.body_index("rocker").unwrap();
        let p_end = x[e].pos;
        let p_tip = x[r].rot.transpose() * phyz_math::Vec3::new(0.0, 0.0, -0.2) + x[r].pos;
        (p_end - p_tip).norm()
    };
    let run = |m: &phyz_model::Model| {
        let mut s = loader.keyframe_state(m, 0).unwrap();
        let sim = Simulator::new();
        let mut worst = 0.0f64;
        for _ in 0..1000 {
            sim.step_with_contacts(m, &mut s, -10.0, &ContactMaterial::default());
            worst = worst.max(gap(m, &s));
        }
        worst
    };
    let closed = run(&model);
    let mut open = model.clone();
    open.equalities.clear();
    let opened = run(&open);
    assert!(closed < 5e-3, "loop opened to {closed} m");
    assert!(opened > 0.05, "control did not open: {opened} m");
}

/// The vendor Booster K1 MJCF, limp, dropped onto the floor: NaN at 0.54 s
/// before the limit fix. Skipped when the asset tree is absent.
#[test]
fn vendor_k1_mjcf_stays_finite_through_its_first_limit_contacts() {
    let Some(home) = std::env::var_os("HOME") else {
        return;
    };
    let path = std::path::Path::new(&home).join("Developer/booster_assets/robots/K1/K1_22dof.xml");
    if !path.is_file() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let mut model = phyz_mjcf::MjcfLoader::from_file(&path)
        .unwrap()
        .build_model();
    model.dt = 1e-3;
    let mut s = model.default_state();
    let sim = Simulator::new();
    for k in 0..800 {
        sim.step_with_contacts(&model, &mut s, 0.0, &ContactMaterial::default());
        assert!(
            s.q.iter().chain(s.v.iter()).all(|x| x.is_finite()),
            "non-finite at step {k}"
        );
    }
}
