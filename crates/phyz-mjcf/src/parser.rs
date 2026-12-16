//! MJCF XML parser implementation.

use crate::assets::{MeshAsset, parse_mesh};
use crate::attrs::Attrs;
use crate::defaults::{DefaultsManager, ROOT_CLASS};
use crate::inertia::{self, MassProps, Shape};
use crate::orientation::{AngleConfig, parse_orientation, rotation_z_to};
use crate::{MjcfError, Result};
use phyz_math::{GRAVITY, Mat3, Quat, SpatialInertia, SpatialTransform, Vec3};
use phyz_model::{
    Actuator, ContactMaterial, Geometry, Joint, JointType, Model, ModelBuilder, SolImp, SolRef,
};
use quick_xml::Reader;
use quick_xml::events::Event;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// An MJCF feature present in the file that this parser does not implement.
///
/// Collected rather than ignored: a model that silently loses its tendons is
/// far more damaging than one that refuses to load, and callers building RL
/// environments need to know before they train on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedFeature {
    /// The XML tag that triggered it.
    pub tag: String,
    /// What the omission means for the resulting model.
    pub detail: String,
}

/// Parsed body element from MJCF.
#[derive(Debug, Clone)]
struct BodyElement {
    name: String,
    pos: Vec3,
    /// Orientation in the parent frame, from any of MJCF's five spellings.
    rot: Mat3,
    parent_idx: Option<usize>,
    inertial: Option<SpatialInertia>,
    joints: Vec<JointElement>,
    geoms: Vec<GeomElement>,
    /// Class inherited by descendants, from `childclass`.
    childclass: Option<String>,
}

/// Parsed joint element.
#[derive(Debug, Clone)]
struct JointElement {
    name: String,
    joint_type: JointType,
    pos: Vec3,
    axis: Vec3,
    range: Option<[f64; 2]>,
    limited: Option<bool>,
    damping: f64,
    armature: f64,
    stiffness: f64,
    spring_ref: f64,
    friction_loss: f64,
    /// MuJoCo `ref`: the qpos value of the XML pose. phyz's `q = 0` is the XML
    /// pose, so `q_phyz = qpos − ref` everywhere a qpos value enters.
    reference: f64,
}

/// Parsed geom element.
#[derive(Debug, Clone)]
struct GeomElement {
    #[allow(dead_code)]
    name: String,
    geom_type: String,
    size: Vec<f64>,
    pos: Vec3,
    rot: Mat3,
    density: f64,
    mass: Option<f64>,
    /// Set when the geom is `contype="0" conaffinity="0"` — visual only, so it
    /// contributes inertia but never collides.
    collides: bool,
    /// Name of the `<mesh>` asset this geom draws its shape from.
    mesh: Option<String>,
    /// Contact material read off this geom, or `None` when the geom — and the
    /// `<default>` class it resolves through — named none of `friction`,
    /// `solref`, `solimp` or `margin`.
    ///
    /// `None` rather than "MuJoCo's defaults" deliberately: MJCF's default
    /// sliding friction is 1.0 and phyz's is 0.5, so materializing the
    /// defaults here would silently double the friction of every model that
    /// never mentioned it. A geom that says nothing leaves its body on the
    /// scene material, exactly as before this existed.
    material: Option<ContactMaterial>,
}

impl GeomElement {
    /// The inertial shape, or `None` for geoms we cannot integrate (meshes,
    /// planes — a plane has infinite extent and contributes no mass).
    fn shape(&self) -> Option<Shape> {
        let s = &self.size;
        match self.geom_type.as_str() {
            "sphere" => Some(Shape::Sphere {
                radius: *s.first()?,
            }),
            "capsule" => Some(Shape::Capsule {
                radius: *s.first()?,
                half_len: *s.get(1)?,
            }),
            "cylinder" => Some(Shape::Cylinder {
                radius: *s.first()?,
                half_height: *s.get(1)?,
            }),
            "box" => Some(Shape::Box {
                half: Vec3::new(*s.first()?, *s.get(1)?, *s.get(2)?),
            }),
            _ => None,
        }
    }

    fn mass_props(&self) -> Option<MassProps> {
        Some(inertia::mass_props(
            self.shape()?,
            self.pos,
            self.rot,
            self.density,
            self.mass,
        ))
    }
}

/// Parsed actuator element, before joint resolution.
#[derive(Debug, Clone)]
struct ActuatorElement {
    name: String,
    joint_name: String,
    tendon_name: String,
    gear: f64,
    ctrl_range: Option<[f64; 2]>,
    force_range: Option<[f64; 2]>,
    gain: f64,
    bias_q: f64,
    bias_v: f64,
    bias_0: f64,
}

/// A parsed `<keyframe><key>`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Keyframe {
    /// Key name (empty if unnamed).
    pub name: String,
    /// MuJoCo `qpos` (free joints as `pos(3) quat(4)`, ball joints as `quat(4)`).
    pub qpos: Option<Vec<f64>>,
    /// MuJoCo `qvel`.
    pub qvel: Option<Vec<f64>>,
    /// Actuator controls.
    pub ctrl: Option<Vec<f64>>,
}

/// A parsed `<equality>` child.
#[derive(Debug, Clone)]
struct EqualityElement {
    tag: String,
    name: String,
    body1: String,
    body2: String,
    joint1: String,
    joint2: String,
    tendon1: String,
    tendon2: String,
    anchor: Vec3,
    #[allow(dead_code)]
    // weld relpose: parsed, not yet honoured (anchors come from the default pose)
    relpose: Option<Vec<f64>>,
    polycoef: Vec<f64>,
    timeconst: f64,
    active: bool,
}

/// A parsed `<tendon><fixed>`.
#[derive(Debug, Clone, Default)]
struct TendonElement {
    name: String,
    terms: Vec<(String, f64)>,
    stiffness: f64,
    damping: f64,
    spring_length: Option<f64>,
}

/// A parsed `<sensor>` entry.
#[derive(Debug, Clone, PartialEq)]
pub struct SensorElement {
    /// Sensor name, or a generated one.
    pub name: String,
    /// MJCF sensor tag (`jointpos`, `framepos`, `accelerometer`, …).
    pub kind: String,
    /// The `joint`, `site`, or `body` attribute this sensor targets.
    pub target: String,
}

/// MJCF loader.
pub struct MjcfLoader {
    defaults: DefaultsManager,
    bodies: Vec<BodyElement>,
    actuators: Vec<ActuatorElement>,
    sensors: Vec<SensorElement>,
    keyframes: Vec<Keyframe>,
    equalities: Vec<EqualityElement>,
    tendons: Vec<TendonElement>,
    excludes: Vec<(String, String)>,
    /// Geom names named by a `<contact><pair>`.
    pair_geoms: Vec<String>,
    meshes: Vec<MeshAsset>,
    unsupported: Vec<UnsupportedFeature>,
    gravity_vec: Vec3,
    timestep: f64,
    /// `<option integrator="implicit|implicitfast">`: MuJoCo then integrates
    /// actuator velocity feedback implicitly, and so does phyz.
    implicit_integrator: bool,
    angles: AngleConfig,
    #[allow(dead_code)]
    coordinate: String,
    /// Directory of the model file, for resolving asset paths.
    model_dir: Option<PathBuf>,
    /// `compiler/meshdir` (or `assetdir`), relative to `model_dir`.
    meshdir: Option<String>,
}

impl MjcfLoader {
    /// Load MJCF from file path.
    ///
    /// `<include>` and asset paths resolve relative to this file's directory.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let xml_content = fs::read_to_string(path)?;
        Self::load(&xml_content, path.parent())
    }

    /// Load MJCF from XML string.
    ///
    /// `<include>` resolves against the process working directory; use
    /// [`MjcfLoader::from_file`] when a model refers to sibling files.
    pub fn from_xml_str(xml: &str) -> Result<Self> {
        Self::load(xml, None)
    }

    fn load(xml: &str, dir: Option<&Path>) -> Result<Self> {
        // Includes are spliced in before parsing, so the parser below never has
        // to know they exist.
        let xml = crate::include::expand(xml, dir)?;
        let xml = xml.as_str();
        let mut loader = Self {
            defaults: DefaultsManager::new(),
            bodies: Vec::new(),
            actuators: Vec::new(),
            sensors: Vec::new(),
            keyframes: Vec::new(),
            equalities: Vec::new(),
            tendons: Vec::new(),
            excludes: Vec::new(),
            pair_geoms: Vec::new(),
            meshes: Vec::new(),
            unsupported: Vec::new(),
            gravity_vec: Vec3::new(0.0, 0.0, -GRAVITY),
            timestep: 0.002,
            implicit_integrator: false,
            angles: AngleConfig::default(),
            coordinate: "local".to_string(),
            model_dir: dir.map(Path::to_path_buf),
            meshdir: None,
        };

        loader.parse_xml(xml)?;
        Ok(loader)
    }

    /// `<keyframe>` keys, in document order.
    pub fn keyframes(&self) -> &[Keyframe] {
        &self.keyframes
    }

    /// The state a MuJoCo keyframe describes, in `model`'s coordinates.
    ///
    /// `model` must be this loader's [`MjcfLoader::build_model`]. MuJoCo's
    /// `qpos` is converted joint by joint: a free joint's `pos quat` becomes
    /// phyz's `[log-rotation, position]` relative to the joint's rest frame,
    /// a ball joint's `quat` its rotation vector. Velocities are MuJoCo's
    /// `qvel` (free joints: world linear, body angular) re-expressed in phyz's
    /// order `[angular, body linear]`. Missing fields keep the model's default.
    pub fn keyframe_state(&self, model: &Model, idx: usize) -> Option<phyz_model::State> {
        let key = self.keyframes.get(idx)?;
        let mut state = model.default_state();
        let mut qi = 0; // index into MuJoCo qpos
        let mut vi = 0; // index into MuJoCo qvel
        for (j, joint) in model.joints.iter().enumerate() {
            let qo = model.q_offsets[j];
            let vo = model.v_offsets[j];
            match joint.joint_type {
                phyz_model::JointType::Free => {
                    let r0 = joint.parent_to_joint.rot.transpose(); // joint rest → parent
                    let p0 = joint.parent_to_joint.pos;
                    let mut rot = Mat3::identity();
                    if let Some(qp) = key.qpos.as_ref().filter(|qp| qp.len() >= qi + 7) {
                        let x = Vec3::new(qp[qi], qp[qi + 1], qp[qi + 2]);
                        let quat =
                            Quat::new(qp[qi + 3], qp[qi + 4], qp[qi + 5], qp[qi + 6]).normalize();
                        rot = r0.transpose() * quat.to_matrix();
                        let w = phyz_math::quat_log(&Quat::from_matrix(&rot));
                        let p = r0.transpose() * (x - p0);
                        let (w, p) = (w.as_array(), p.as_array());
                        for k in 0..3 {
                            state.q[qo + k] = w[k];
                            state.q[qo + 3 + k] = p[k];
                        }
                    }
                    if let Some(qv) = key.qvel.as_ref().filter(|qv| qv.len() >= vi + 6) {
                        // MuJoCo: [world linear, body angular]; phyz: [angular, body linear].
                        let lin_world = Vec3::new(qv[vi], qv[vi + 1], qv[vi + 2]);
                        let lin_body = ((r0 * rot).transpose() * lin_world).as_array();
                        for k in 0..3 {
                            state.v[vo + k] = qv[vi + 3 + k];
                            state.v[vo + 3 + k] = lin_body[k];
                        }
                    }
                    qi += 7;
                    vi += 6;
                }
                phyz_model::JointType::Ball | phyz_model::JointType::Spherical => {
                    if let Some(qp) = key.qpos.as_ref().filter(|qp| qp.len() >= qi + 4) {
                        let quat =
                            Quat::new(qp[qi], qp[qi + 1], qp[qi + 2], qp[qi + 3]).normalize();
                        let w = phyz_math::quat_log(&quat).as_array();
                        for (k, wk) in w.iter().enumerate() {
                            state.q[qo + k] = *wk;
                        }
                    }
                    if let Some(qv) = key.qvel.as_ref().filter(|qv| qv.len() >= vi + 3) {
                        for k in 0..3 {
                            state.v[vo + k] = qv[vi + k];
                        }
                    }
                    qi += 4;
                    vi += 3;
                }
                _ => {
                    let n = joint.ndof();
                    let r = self.joint_reference(&joint.name);
                    for k in 0..n {
                        if let Some(&x) = key.qpos.as_ref().and_then(|qp| qp.get(qi + k)) {
                            state.q[qo + k] = x - r;
                        }
                        if let Some(&x) = key.qvel.as_ref().and_then(|qv| qv.get(vi + k)) {
                            state.v[vo + k] = x;
                        }
                    }
                    qi += n;
                    vi += n;
                }
            }
        }
        if let Some(ctrl) = &key.ctrl {
            for (k, &c) in ctrl.iter().enumerate().take(state.ctrl.len()) {
                state.ctrl[k] = c;
            }
        }
        Some(state)
    }

    /// MuJoCo `ref` of the named joint (0 if none or unknown).
    fn joint_reference(&self, name: &str) -> f64 {
        self.bodies
            .iter()
            .flat_map(|b| b.joints.iter())
            .find(|j| j.name == name)
            .map_or(0.0, |j| j.reference)
    }

    /// `<mesh>` assets, in document order.
    pub fn meshes(&self) -> &[MeshAsset] {
        &self.meshes
    }

    /// Directory that asset `file` attributes resolve against.
    fn asset_dir(&self) -> Option<PathBuf> {
        match (&self.model_dir, &self.meshdir) {
            (Some(dir), Some(sub)) => Some(dir.join(sub)),
            (Some(dir), None) => Some(dir.clone()),
            (None, Some(sub)) => Some(PathBuf::from(sub)),
            (None, None) => None,
        }
    }

    fn parse_mesh_asset(&mut self, e: &quick_xml::events::BytesStart) -> Result<()> {
        let a = Attrs::read(e, Default::default())?;
        let dir = self.asset_dir();
        let mesh = parse_mesh(&a, dir.as_deref())?;
        if let Some(err) = mesh.load_error.clone() {
            self.note_unsupported("mesh", &format!("mesh '{}' not loaded: {err}", mesh.name));
        }
        self.meshes.push(mesh);
        Ok(())
    }

    /// MJCF features present in the file that this parser dropped.
    ///
    /// Check this before trusting a model for anything quantitative.
    pub fn unsupported(&self) -> &[UnsupportedFeature] {
        &self.unsupported
    }

    /// Parsed `<sensor>` entries. Not yet wired into the model — exposed so
    /// callers can see what the file asked for.
    pub fn sensors(&self) -> &[SensorElement] {
        &self.sensors
    }

    fn note_unsupported(&mut self, tag: &str, detail: &str) {
        let f = UnsupportedFeature {
            tag: tag.to_string(),
            detail: detail.to_string(),
        };
        if !self.unsupported.contains(&f) {
            self.unsupported.push(f);
        }
    }

    fn parse_xml(&mut self, xml: &str) -> Result<()> {
        let mut reader = Reader::from_str(xml);
        reader.config_mut().trim_text(true);

        let mut buf = Vec::new();
        let mut in_worldbody = false;
        let mut in_actuator = false;
        let mut in_sensor = false;
        let mut in_asset = false;
        let mut in_keyframe = false;
        let mut in_equality = false;
        let mut in_tendon = false;
        let mut in_fixed_tendon = false;
        let mut in_contact = false;
        let mut body_stack: Vec<usize> = Vec::new();
        // Stack of `<default>` class names; the outermost is the root class.
        let mut default_stack: Vec<String> = Vec::new();

        loop {
            let event = reader.read_event_into(&mut buf);
            match event {
                Ok(Event::Start(ref e)) | Ok(Event::Empty(ref e)) => {
                    let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
                    let is_empty = matches!(event, Ok(Event::Empty(_)));

                    // Inside <default>, elements *declare* defaults rather than
                    // instantiate anything.
                    if tag == "default" {
                        let a = Attrs::read(e, Default::default())?;
                        let name = a.str_or("class", ROOT_CLASS);
                        let parent = default_stack.last().cloned();
                        self.defaults.declare(&name, parent.as_deref());
                        if !is_empty {
                            default_stack.push(name);
                        }
                        buf.clear();
                        continue;
                    }
                    if let Some(class) = default_stack.last().cloned() {
                        let a = Attrs::read(e, Default::default())?;
                        self.defaults.set(&class, &tag, a.into_own());
                        buf.clear();
                        continue;
                    }

                    match tag.as_str() {
                        "compiler" => self.parse_compiler(e)?,
                        "option" => self.parse_option(e)?,
                        "worldbody" => in_worldbody = true,
                        "actuator" => in_actuator = true,
                        "sensor" => in_sensor = true,
                        "asset" => in_asset = true,
                        "mesh" if in_asset => self.parse_mesh_asset(e)?,
                        "hfield" if in_asset => {
                            self.note_unsupported(
                                "hfield",
                                "heightfields are parsed but phyz-collision has no heightfield \
                                 shape, so the geom is dropped",
                            );
                        }
                        "keyframe" => in_keyframe = !is_empty,
                        "key" if in_keyframe => {
                            let a = Attrs::read(e, Default::default())?;
                            self.keyframes.push(Keyframe {
                                name: a.str_or("name", ""),
                                qpos: a.floats("qpos"),
                                qvel: a.floats("qvel"),
                                ctrl: a.floats("ctrl"),
                            });
                        }
                        "equality" => in_equality = !is_empty,
                        "connect" | "weld" | "joint" | "tendon" if in_equality => {
                            self.parse_equality(e, &tag)?;
                        }
                        "flex" | "distance" if in_equality => self.note_unsupported(
                            "equality",
                            &format!("<{tag}> equality is not supported and is skipped"),
                        ),
                        "tendon" if !in_actuator => in_tendon = !is_empty,
                        "fixed" if in_tendon => {
                            let a = self.attrs_for(e, "tendon", None)?;
                            self.tendons.push(TendonElement {
                                name: a.str_or("name", &format!("tendon_{}", self.tendons.len())),
                                stiffness: a.f64_or("stiffness", 0.0),
                                damping: a.f64_or("damping", 0.0),
                                spring_length: a
                                    .floats("springlength")
                                    .and_then(|v| v.first().copied()),
                                ..Default::default()
                            });
                            if a.range("range").is_some() {
                                self.note_unsupported(
                                    "tendon",
                                    "fixed-tendon `range` limits are not enforced",
                                );
                            }
                            in_fixed_tendon = !is_empty;
                        }
                        "joint" if in_fixed_tendon => {
                            let a = Attrs::read(e, Default::default())?;
                            if let Some(t) = self.tendons.last_mut() {
                                t.terms.push((a.str_or("joint", ""), a.f64_or("coef", 1.0)));
                            }
                        }
                        "spatial" if in_tendon => self.note_unsupported(
                            "tendon",
                            "spatial tendons are not supported; their actuators are skipped",
                        ),
                        "contact" if !in_worldbody => in_contact = !is_empty,
                        "exclude" if in_contact => {
                            let a = Attrs::read(e, Default::default())?;
                            self.excludes
                                .push((a.str_or("body1", ""), a.str_or("body2", "")));
                        }
                        "pair" if in_contact => {
                            let a = Attrs::read(e, Default::default())?;
                            self.pair_geoms.push(a.str_or("geom1", ""));
                            self.pair_geoms.push(a.str_or("geom2", ""));
                            self.note_unsupported(
                                "contact",
                                "<pair>: its geoms are made collidable (worldbody planes are \
                                 the phyz ground), but per-pair condim/friction/solref \
                                 overrides are ignored and the geoms also collide outside \
                                 the pair",
                            );
                        }
                        "body" if in_worldbody => {
                            let idx = self.parse_body(e, body_stack.last().copied())?;
                            body_stack.push(idx);
                            if is_empty {
                                body_stack.pop();
                            }
                        }
                        "joint" | "freejoint" if in_worldbody && !body_stack.is_empty() => {
                            let idx = *body_stack.last().unwrap();
                            self.parse_joint(e, idx, &tag)?;
                        }
                        "inertial" if in_worldbody && !body_stack.is_empty() => {
                            let idx = *body_stack.last().unwrap();
                            self.parse_inertial(e, idx)?;
                        }
                        "geom" if in_worldbody && !body_stack.is_empty() => {
                            let idx = *body_stack.last().unwrap();
                            self.parse_geom(e, idx)?;
                        }
                        "motor" | "position" | "velocity" | "general" if in_actuator => {
                            self.parse_actuator(e, &tag)?;
                        }
                        "site" if in_worldbody => {
                            // Sites carry no dynamics; only sensors reference
                            // them, and those are unresolved anyway.
                        }
                        _ if in_sensor && !tag.is_empty() && tag != "sensor" => {
                            self.parse_sensor(e, &tag)?;
                        }
                        _ => {}
                    }
                }
                Ok(Event::End(ref e)) => {
                    let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
                    match tag.as_str() {
                        "default" => {
                            default_stack.pop();
                        }
                        "body" if in_worldbody && default_stack.is_empty() => {
                            body_stack.pop();
                        }
                        "worldbody" => in_worldbody = false,
                        "actuator" => in_actuator = false,
                        "sensor" => in_sensor = false,
                        "asset" => in_asset = false,
                        "keyframe" => in_keyframe = false,
                        "equality" => in_equality = false,
                        "fixed" => in_fixed_tendon = false,
                        "tendon" if in_tendon && !in_fixed_tendon => in_tendon = false,
                        "contact" => in_contact = false,
                        _ => {}
                    }
                }
                Ok(Event::Eof) => break,
                Err(e) => return Err(MjcfError::XmlError(e)),
                _ => {}
            }
            buf.clear();
        }

        if self.angles.degrees {
            for body in &mut self.bodies {
                for joint in &mut body.joints {
                    if let Some(ref mut range) = joint.range {
                        range[0] = range[0].to_radians();
                        range[1] = range[1].to_radians();
                    }
                    if joint.joint_type == JointType::Hinge {
                        joint.reference = joint.reference.to_radians();
                        joint.spring_ref = joint.spring_ref.to_radians();
                    }
                }
            }
            // `ctrlrange` is never converted: MuJoCo reads it verbatim under
            // `angle="degree"` (checked against MuJoCo 3.13).
        }

        Ok(())
    }

    /// Resolve defaults for `tag` using the element's own `class` attribute if
    /// present, otherwise the enclosing body's `childclass`.
    fn attrs_for(
        &self,
        e: &quick_xml::events::BytesStart,
        tag: &str,
        body_idx: Option<usize>,
    ) -> Result<Attrs> {
        let bare = Attrs::read(e, Default::default())?;
        let explicit = bare.get("class").map(str::to_string);
        let inherited = body_idx.and_then(|i| self.inherited_class(i));
        let class = explicit.or(inherited);
        let defaults = self.defaults.resolve(tag, class.as_deref());
        Attrs::read(e, defaults)
    }

    /// Walk up the body tree for the nearest `childclass`.
    fn inherited_class(&self, body_idx: usize) -> Option<String> {
        let mut cursor = Some(body_idx);
        while let Some(i) = cursor {
            let b = &self.bodies[i];
            if let Some(c) = &b.childclass {
                return Some(c.clone());
            }
            cursor = b.parent_idx;
        }
        None
    }

    fn parse_compiler(&mut self, e: &quick_xml::events::BytesStart) -> Result<()> {
        let a = Attrs::read(e, Default::default())?;
        if let Some(angle) = a.get("angle") {
            self.angles.degrees = angle == "degree";
        }
        if let Some(seq) = a.get("eulerseq") {
            if seq.chars().count() != 3 || !seq.chars().all(|c| "xyzXYZ".contains(c)) {
                return Err(MjcfError::invalid_attr(
                    "compiler",
                    "eulerseq",
                    seq,
                    "expected exactly 3 characters from x/y/z/X/Y/Z",
                ));
            }
            self.angles.eulerseq = seq.to_string();
        }
        if let Some(c) = a.get("coordinate") {
            self.coordinate = c.to_string();
        }
        // meshdir wins over the more general assetdir, matching MuJoCo.
        if let Some(d) = a.get("assetdir") {
            self.meshdir = Some(d.to_string());
        }
        if let Some(d) = a.get("meshdir") {
            self.meshdir = Some(d.to_string());
        }
        Ok(())
    }

    fn parse_option(&mut self, e: &quick_xml::events::BytesStart) -> Result<()> {
        let a = Attrs::read(e, Default::default())?;
        if let Some(g) = a.vec3("gravity") {
            self.gravity_vec = g;
        }
        self.timestep = a.f64_or("timestep", self.timestep);
        if let Some(i) = a.get("integrator") {
            self.implicit_integrator = matches!(i, "implicit" | "implicitfast");
        }
        Ok(())
    }

    fn parse_body(
        &mut self,
        e: &quick_xml::events::BytesStart,
        parent_idx: Option<usize>,
    ) -> Result<usize> {
        let a = self.attrs_for(e, "body", parent_idx)?;
        let name = a.str_or("name", &format!("body_{}", self.bodies.len()));
        let pos = a.vec3_or("pos", Vec3::zeros());
        let rot = parse_orientation(&a, "body", &self.angles)?.unwrap_or_else(Mat3::identity);
        let childclass = a.get("childclass").map(str::to_string);

        let idx = self.bodies.len();
        self.bodies.push(BodyElement {
            name,
            pos,
            rot,
            parent_idx,
            inertial: None,
            joints: Vec::new(),
            geoms: Vec::new(),
            childclass,
        });
        Ok(idx)
    }

    fn parse_joint(
        &mut self,
        e: &quick_xml::events::BytesStart,
        body_idx: usize,
        tag: &str,
    ) -> Result<()> {
        let a = self.attrs_for(e, tag, Some(body_idx))?;
        let name = a.str_or("name", &format!("joint_{body_idx}"));

        // `<freejoint>` is sugar for `<joint type="free">`.
        let joint_type = if tag == "freejoint" {
            JointType::Free
        } else {
            match a.get("type").unwrap_or("hinge") {
                "hinge" => JointType::Hinge,
                "slide" => JointType::Slide,
                "ball" => JointType::Ball,
                "free" => JointType::Free,
                other => {
                    self.note_unsupported(
                        "joint",
                        &format!("joint type '{other}' is unknown; treated as hinge"),
                    );
                    JointType::Hinge
                }
            }
        };

        let axis = a
            .vec3("axis")
            .map(|v| v.normalize())
            .unwrap_or(Vec3::new(0.0, 0.0, 1.0));

        // MuJoCo only applies `range` when `limited` is true (or "auto" with a
        // range present). Honouring that avoids inventing limits.
        let limited = a.bool("limited");
        let range = match limited {
            Some(false) => None,
            _ => a.range("range"),
        };

        self.bodies[body_idx].joints.push(JointElement {
            name,
            joint_type,
            pos: a.vec3_or("pos", Vec3::zeros()),
            axis,
            range,
            limited,
            damping: a.f64_or("damping", 0.0),
            armature: a.f64_or("armature", 0.0),
            stiffness: a.f64_or("stiffness", 0.0),
            spring_ref: a.f64_or("springref", 0.0),
            friction_loss: a.f64_or("frictionloss", 0.0),
            reference: a.f64_or("ref", 0.0),
        });
        Ok(())
    }

    fn parse_inertial(&mut self, e: &quick_xml::events::BytesStart, body_idx: usize) -> Result<()> {
        let a = self.attrs_for(e, "inertial", Some(body_idx))?;
        let pos = a.vec3_or("pos", Vec3::zeros());
        let mass = a.f64_or("mass", 1.0);

        // `fullinertia` is [xx, yy, zz, xy, xz, yz].
        let tensor = match a.floats("fullinertia") {
            Some(v) if v.len() == 6 => {
                Mat3::new(v[0], v[3], v[4], v[3], v[1], v[5], v[4], v[5], v[2])
            }
            _ => {
                let d = a.vec3_or("diaginertia", Vec3::new(0.001, 0.001, 0.001));
                let local = Mat3::from_diagonal(&d);
                match a.floats("quat") {
                    Some(v) if v.len() == 4 => {
                        let r = Quat::new(v[0], v[1], v[2], v[3]).normalize().to_matrix();
                        r * local * r.transpose()
                    }
                    _ => local,
                }
            }
        };

        self.bodies[body_idx].inertial = Some(SpatialInertia::new(mass, pos, tensor));
        Ok(())
    }

    fn parse_geom(&mut self, e: &quick_xml::events::BytesStart, body_idx: usize) -> Result<()> {
        let a = self.attrs_for(e, "geom", Some(body_idx))?;
        let name = a.str_or("name", &format!("geom_{body_idx}"));
        let geom_type = a.str_or("type", "sphere");

        // A mesh geom is kept when its asset loaded; otherwise it is dropped and
        // reported, since an unresolvable mesh has no shape to stand in for it.
        let mesh = a.get("mesh").map(str::to_string);
        if geom_type == "mesh" || mesh.is_some() {
            let named = mesh.as_deref().unwrap_or_default();
            if !self
                .meshes
                .iter()
                .any(|m| m.name == named && m.data.is_some())
            {
                self.note_unsupported(
                    "geom",
                    "mesh geoms whose asset could not be loaded are dropped; the body loses \
                     that collision shape and its inertia contribution",
                );
                return Ok(());
            }
        }

        let mut size = a.floats("size").unwrap_or_else(|| vec![0.05]);
        let mut pos = a.vec3_or("pos", Vec3::zeros());
        let mut rot = parse_orientation(&a, "geom", &self.angles)?.unwrap_or_else(Mat3::identity);

        // `fromto` gives the two endpoints of a capsule/cylinder axis; it
        // overrides pos/quat and supplies the half-length. Cheetah and humanoid
        // are written almost entirely this way.
        if let Some(ft) = a.floats("fromto").filter(|v| v.len() == 6) {
            {
                let p0 = Vec3::new(ft[0], ft[1], ft[2]);
                let p1 = Vec3::new(ft[3], ft[4], ft[5]);
                let axis = p1 - p0;
                let len = (axis.x * axis.x + axis.y * axis.y + axis.z * axis.z).sqrt();
                pos = (p0 + p1) * 0.5;
                let radius = size.first().copied().unwrap_or(0.05);
                size = vec![radius, len * 0.5];
                if len > 1e-12 {
                    rot = rotation_z_to(axis / len);
                }
            }
        }

        let collides = !(a.f64_or("contype", 1.0) == 0.0 && a.f64_or("conaffinity", 1.0) == 0.0);

        self.bodies[body_idx].geoms.push(GeomElement {
            name,
            geom_type,
            size,
            pos,
            rot,
            density: a.f64_or("density", 1000.0),
            mass: a.f64("mass"),
            collides,
            mesh,
            material: geom_material(&a),
        });
        Ok(())
    }

    fn parse_actuator(&mut self, e: &quick_xml::events::BytesStart, tag: &str) -> Result<()> {
        let a = self.attrs_for(e, tag, None)?;
        let joint_name = a.str_or("joint", "");
        let tendon_name = a.str_or("tendon", "");
        if joint_name.is_empty() && tendon_name.is_empty() {
            self.note_unsupported(
                tag,
                "actuator without a `joint` or `tendon` target (site/body transmissions are \
                 not supported); it is kept with zero gain so control indices still line up",
            );
        }

        let gear = a
            .floats("gear")
            .and_then(|v| v.first().copied())
            .unwrap_or(1.0);
        let kp = a.f64_or("kp", 1.0);
        let kv = a.f64_or("kv", 0.0);

        // MuJoCo's affine law: f = gear * (gain*ctrl + bias_q*q + bias_v*v).
        let mut bias_0 = 0.0;
        let (gain, bias_q, bias_v) = match tag {
            "position" => (kp, -kp, -kv),
            "velocity" => (kv.max(1.0), 0.0, -kv.max(1.0)),
            "general" => {
                let gp = a.floats("gainprm").unwrap_or_default();
                let bp = a.floats("biasprm").unwrap_or_default();
                bias_0 = bp.first().copied().unwrap_or(0.0);
                if !gp.is_empty() || !bp.is_empty() {
                    (
                        gp.first().copied().unwrap_or(1.0),
                        bp.get(1).copied().unwrap_or(0.0),
                        bp.get(2).copied().unwrap_or(0.0),
                    )
                } else {
                    (1.0, 0.0, 0.0)
                }
            }
            _ => (1.0, 0.0, 0.0),
        };

        let name = match a.get("name") {
            Some(n) => n.to_string(),
            None => format!("{tag}_{joint_name}{tendon_name}"),
        };

        self.actuators.push(ActuatorElement {
            name,
            joint_name,
            tendon_name,
            gear,
            ctrl_range: a.range("ctrlrange"),
            force_range: a.range("forcerange"),
            gain,
            bias_q,
            bias_v,
            bias_0,
        });
        Ok(())
    }

    fn parse_equality(&mut self, e: &quick_xml::events::BytesStart, tag: &str) -> Result<()> {
        let a = self.attrs_for(e, tag, None)?;
        let timeconst = a
            .floats("solref")
            .and_then(|v| v.first().copied())
            .filter(|t| *t > 0.0)
            .unwrap_or(0.02);
        self.equalities.push(EqualityElement {
            tag: tag.to_string(),
            name: a.str_or("name", &format!("{tag}_{}", self.equalities.len())),
            body1: a.str_or("body1", ""),
            body2: a.str_or("body2", ""),
            joint1: a.str_or("joint1", ""),
            joint2: a.str_or("joint2", ""),
            tendon1: a.str_or("tendon1", ""),
            tendon2: a.str_or("tendon2", ""),
            anchor: a.vec3_or("anchor", Vec3::zeros()),
            relpose: a.floats("relpose"),
            polycoef: a
                .floats("polycoef")
                .unwrap_or_else(|| vec![0.0, 1.0, 0.0, 0.0, 0.0]),
            timeconst,
            active: a.bool("active").unwrap_or(true),
        });
        if a.get("site1").is_some() || a.get("site2").is_some() {
            self.note_unsupported(
                "equality",
                "site-based equality endpoints are not supported; the constraint is skipped",
            );
        }
        Ok(())
    }

    fn parse_sensor(&mut self, e: &quick_xml::events::BytesStart, tag: &str) -> Result<()> {
        let a = Attrs::read(e, Default::default())?;
        let target = a
            .get("joint")
            .or_else(|| a.get("site"))
            .or_else(|| a.get("body"))
            .or_else(|| a.get("objname"))
            .unwrap_or("")
            .to_string();
        let name = a.str_or("name", &format!("{tag}_{target}"));
        self.sensors.push(SensorElement {
            name,
            kind: tag.to_string(),
            target,
        });
        Ok(())
    }

    /// Build a phyz Model from the parsed MJCF.
    pub fn build_model(&self) -> Model {
        let mut builder = ModelBuilder::new()
            .gravity(self.gravity_vec)
            .dt(self.timestep);

        let mut body_map: HashMap<usize, i32> = HashMap::new();
        let mut next_model_idx: i32 = 0;
        let mut joint_name_map: HashMap<String, usize> = HashMap::new();

        for (body_idx, body) in self.bodies.iter().enumerate() {
            let parent = body
                .parent_idx
                .and_then(|p| body_map.get(&p).copied())
                .unwrap_or(-1);

            let parent_to_body = SpatialTransform::new(body.rot.transpose(), body.pos);

            let inertia = self.body_inertia(body);

            if body.joints.is_empty() {
                builder = builder.add_fixed_body(&body.name, parent, parent_to_body, inertia);
                body_map.insert(body_idx, next_model_idx);
                next_model_idx += 1;
            } else {
                // MJCF allows several joints per body; phyz models each as its
                // own single-joint link, with all but the last massless so the
                // body's inertia is not counted more than once.
                let last = body.joints.len() - 1;
                for (joint_idx, joint_elem) in body.joints.iter().enumerate() {
                    let link_name = if body.joints.len() == 1 {
                        body.name.clone()
                    } else {
                        format!("{}_{}", body.name, joint_idx)
                    };

                    // Only the first link carries the body's placement; the
                    // rest are coincident.
                    let base = if joint_idx == 0 {
                        parent_to_body
                    } else {
                        SpatialTransform::identity()
                    };
                    let joint_offset = SpatialTransform::from_translation(joint_elem.pos);
                    let parent_to_joint = base.compose(&joint_offset);

                    let mut joint = match joint_elem.joint_type {
                        JointType::Hinge => Joint::revolute(parent_to_joint),
                        JointType::Slide => Joint::prismatic(parent_to_joint, joint_elem.axis),
                        JointType::Ball => Joint::spherical(parent_to_joint),
                        JointType::Free => Joint::free(parent_to_joint),
                        _ => Joint::revolute(parent_to_joint),
                    };
                    joint.axis = joint_elem.axis;
                    joint.name = joint_elem.name.clone();
                    joint.damping = joint_elem.damping;
                    // MuJoCo: limited="false" disables the range even if given.
                    let r = joint_elem.reference;
                    joint.limits = match joint_elem.limited {
                        Some(false) => None,
                        _ => joint_elem.range.map(|[lo, hi]| [lo - r, hi - r]),
                    };
                    // MuJoCo limits are implicit (soft) constraints; an explicit
                    // penalty limit on a light joint diverges. See
                    // `phyz_model::LimitIntegration`.
                    joint.limit_integration = phyz_model::LimitIntegration::Implicit;
                    joint.armature = joint_elem.armature;
                    joint.stiffness = joint_elem.stiffness;
                    joint.spring_ref = joint_elem.spring_ref - joint_elem.reference;
                    joint.friction_loss = joint_elem.friction_loss;

                    let link_inertia = if joint_idx == last {
                        inertia
                    } else {
                        SpatialInertia::new(1e-9, Vec3::zeros(), Mat3::identity() * 1e-9)
                    };

                    joint_name_map.insert(joint_elem.name.clone(), next_model_idx as usize);
                    let link_parent = if joint_idx == 0 {
                        parent
                    } else {
                        next_model_idx - 1
                    };
                    builder = builder.add_body(&link_name, link_parent, joint, link_inertia);

                    if joint_idx == last {
                        body_map.insert(body_idx, next_model_idx);
                    }
                    next_model_idx += 1;
                }
            }
        }

        let mut model = builder.build();

        // Attach every geom to its body, split into collision and visual sets.
        // Geoms are rarely at the body origin — a `fromto` capsule sits at its
        // midpoint — so each carries its own placement.
        for (body_idx, body) in self.bodies.iter().enumerate() {
            let Some(&model_idx) = body_map.get(&body_idx) else {
                continue;
            };
            let b = &mut model.bodies[model_idx as usize];
            for geom in &body.geoms {
                let Some(geometry) = geom_to_geometry(geom, &self.meshes) else {
                    continue;
                };
                // `GeomInstance::origin` follows the `parent_to_joint`
                // convention: `rot` is the body → shape transform, so a
                // shape→body rotation goes in transposed.
                let instance = phyz_model::GeomInstance {
                    name: Some(geom.name.clone()),
                    origin: SpatialTransform::new(geom.rot.transpose(), geom.pos),
                    geometry,
                };
                if geom.collides || self.pair_geoms.contains(&geom.name) {
                    b.collisions.push(instance);
                } else {
                    b.visuals.push(instance);
                }
            }
            // Fold the body's collision geoms into one body material. phyz's
            // material is per body, MJCF's is per geom, so several geoms on
            // one body have to agree on a single answer; they are combined by
            // the same `ContactMaterial::combine` rule a contacting pair uses
            // (max friction, geometric mean for the stiffness-like terms),
            // which is the rule already documented as the way two materials
            // become one. Geoms that named nothing are skipped rather than
            // contributing MuJoCo's defaults, so one explicit geom does not
            // get averaged away by its silent neighbours.
            b.material = body
                .geoms
                .iter()
                .filter(|g| g.collides || self.pair_geoms.contains(&g.name))
                .filter_map(|g| g.material.clone())
                .reduce(|a, m| ContactMaterial::combine(&a, &m));

            // `geometry` mirrors the first centred collision shape so existing
            // single-shape consumers keep working.
            b.geometry = b
                .collisions
                .iter()
                .find(|g| g.is_centered())
                .or_else(|| b.collisions.first())
                .map(|g| g.geometry.clone());
        }

        // Fixed tendons, by joint index. A term naming an unknown or
        // multi-DOF joint is dropped (MuJoCo rejects those at compile time).
        let tendon_terms = |t: &TendonElement| -> Vec<(usize, f64)> {
            t.terms
                .iter()
                .filter_map(|(name, c)| {
                    let j = *joint_name_map.get(name)?;
                    (model.joints[j].ndof() == 1).then_some((j, *c))
                })
                .collect()
        };
        let tendon_by_name: HashMap<&str, Vec<(usize, f64)>> = self
            .tendons
            .iter()
            .map(|t| (t.name.as_str(), tendon_terms(t)))
            .collect();
        let mut tendons = Vec::new();
        for t in &self.tendons {
            tendons.push(phyz_model::FixedTendon {
                name: t.name.clone(),
                terms: tendon_by_name[t.name.as_str()].clone(),
                stiffness: t.stiffness,
                damping: t.damping,
                // MuJoCo's default rest length is the length at qpos0 (= 0 here).
                spring_length: t.spring_length.unwrap_or(0.0),
            });
        }
        model.tendons = tendons;

        // Every actuator is kept, in order, so `ctrl[k]` is MuJoCo's `ctrl[k]`;
        // one whose transmission phyz cannot represent gets zero gear.
        for act_elem in &self.actuators {
            let joint_idx = joint_name_map.get(&act_elem.joint_name).copied();
            let tendon = tendon_by_name
                .get(act_elem.tendon_name.as_str())
                .cloned()
                .unwrap_or_default();
            let supported = joint_idx.is_some() || !tendon.is_empty();
            // `bias_q·qpos = bias_q·(q + ref)`: the ref shift is a constant.
            let reference = if tendon.is_empty() {
                self.joint_reference(&act_elem.joint_name)
            } else {
                0.0
            };
            model.actuators.push(Actuator {
                name: act_elem.name.clone(),
                joint_name: act_elem.joint_name.clone(),
                joint_idx: joint_idx.unwrap_or(0),
                gear: if supported { act_elem.gear } else { 0.0 },
                ctrl_range: act_elem.ctrl_range,
                gain: act_elem.gain,
                bias_q: act_elem.bias_q,
                bias_v: act_elem.bias_v,
                bias_0: act_elem.bias_0 + act_elem.bias_q * reference,
                force_range: act_elem.force_range,
                tendon,
                implicit_velocity: self.implicit_integrator,
            });
        }

        // Contact exclusions, by body name.
        let body_by_name = |name: &str| -> Option<usize> {
            let i = self.bodies.iter().position(|b| b.name == name)?;
            body_map.get(&i).map(|&m| m as usize)
        };
        for (a, b) in &self.excludes {
            if let (Some(x), Some(y)) = (body_by_name(a), body_by_name(b)) {
                model.contact_exclude.push((x, y));
            }
        }

        // Equalities. Body-frame offsets of the second endpoint are captured
        // at the reference configuration (q = 0, MuJoCo's qpos0), as MuJoCo
        // does.
        let (xforms, _) = phyz_rigid::forward_kinematics(&model, &model.default_state());
        let to_world = |b: Option<usize>, p: Vec3| -> Vec3 {
            match b {
                Some(b) => xforms[b].rot.transpose() * p + xforms[b].pos,
                None => p,
            }
        };
        let from_world = |b: Option<usize>, p: Vec3| -> Vec3 {
            match b {
                Some(b) => xforms[b].rot * (p - xforms[b].pos),
                None => p,
            }
        };
        let world_rot = |b: Option<usize>| -> Mat3 {
            match b {
                Some(b) => xforms[b].rot.transpose(),
                None => Mat3::identity(),
            }
        };
        for eq in self.equalities.iter().filter(|e| e.active) {
            let kind = match eq.tag.as_str() {
                "connect" | "weld" => {
                    let Some(b1) = body_by_name(&eq.body1) else {
                        continue;
                    };
                    let b2 = if eq.body2.is_empty() || eq.body2 == "world" {
                        None
                    } else {
                        match body_by_name(&eq.body2) {
                            Some(b) => Some(b),
                            None => continue,
                        }
                    };
                    let anchor2 = from_world(b2, to_world(Some(b1), eq.anchor));
                    if eq.tag == "connect" {
                        phyz_model::EqualityKind::Connect {
                            body1: b1,
                            body2: b2,
                            anchor1: eq.anchor,
                            anchor2,
                        }
                    } else {
                        phyz_model::EqualityKind::Weld {
                            body1: b1,
                            body2: b2,
                            anchor1: eq.anchor,
                            anchor2,
                            rel_rot: world_rot(Some(b1)).transpose() * world_rot(b2),
                        }
                    }
                }
                "joint" => {
                    let Some(&j1) = joint_name_map.get(&eq.joint1) else {
                        continue;
                    };
                    let c = &eq.polycoef;
                    let mut terms = vec![(j1, 1.0)];
                    if let Some(&j2) = joint_name_map.get(&eq.joint2) {
                        terms.push((j2, -c.get(1).copied().unwrap_or(1.0)));
                    }
                    phyz_model::EqualityKind::Linear {
                        terms,
                        offset: -c.first().copied().unwrap_or(0.0),
                    }
                }
                "tendon" => {
                    let Some(t1) = tendon_by_name.get(eq.tendon1.as_str()) else {
                        continue;
                    };
                    let c = &eq.polycoef;
                    let mut terms = t1.clone();
                    if let Some(t2) = tendon_by_name.get(eq.tendon2.as_str()) {
                        let c1 = c.get(1).copied().unwrap_or(1.0);
                        terms.extend(t2.iter().map(|&(j, k)| (j, -c1 * k)));
                    }
                    phyz_model::EqualityKind::Linear {
                        terms,
                        offset: -c.first().copied().unwrap_or(0.0),
                    }
                }
                _ => continue,
            };
            model.equalities.push(phyz_model::Equality {
                name: eq.name.clone(),
                kind,
                timeconst: eq.timeconst,
            });
        }

        model
    }

    /// The body's inertia: explicit `<inertial>` if present, else derived from
    /// its geoms, else a small placeholder.
    fn body_inertia(&self, body: &BodyElement) -> SpatialInertia {
        if let Some(i) = body.inertial {
            return i;
        }
        let parts: Vec<MassProps> = body.geoms.iter().filter_map(|g| g.mass_props()).collect();
        if let Some(i) = inertia::combine(&parts) {
            return i;
        }
        SpatialInertia::new(
            1.0,
            Vec3::zeros(),
            Mat3::from_diagonal(&Vec3::new(0.001, 0.001, 0.001)),
        )
    }

    /// Joints declaring a non-zero `armature`.
    pub fn armature_joints(&self) -> Vec<String> {
        self.bodies
            .iter()
            .flat_map(|b| b.joints.iter())
            .filter(|j| j.armature != 0.0)
            .map(|j| j.name.clone())
            .collect()
    }
}

/// The contact material a geom's attributes describe, or `None` if it names
/// none of them.
///
/// What is read, and what MuJoCo means by it:
///
/// - **`friction`** — MuJoCo gives three numbers, `slide spin roll`. phyz's
///   friction cone is the sliding one only, so the first component is taken
///   and the spin/roll torsional terms are dropped. For a foot or a wheel
///   the sliding term is the one that decides whether it grips.
/// - **`solref`** — `(timeconst, dampratio)`, straight across.
/// - **`solimp`** — `(dmin, dmax, width[, midpoint, power])`; the trailing two
///   keep [`SolImp::default`]'s values when the file gives only three, which
///   is how MuJoCo's own shorthand reads.
/// - **`margin`** — straight across.
///
/// Every field the geom does not name keeps [`ContactMaterial::default`]'s
/// value, *not* MuJoCo's — notably `stiffness`, `damping` and `restitution`,
/// which MJCF has no geom-level attribute for at all. MuJoCo expresses
/// bounce through `solref` rather than a restitution coefficient, so an
/// imported model's restitution is phyz's default (0, fully inelastic)
/// unless set in code.
///
/// Also not read: `condim` (phyz's cone is always `condim=3` sliding
/// friction), `priority` and `solmix` (the combine rule is fixed), and
/// `gap`.
fn geom_material(a: &Attrs) -> Option<ContactMaterial> {
    let friction = a.floats("friction").and_then(|f| f.first().copied());
    let solref = a.floats("solref").filter(|v| v.len() >= 2);
    let solimp = a.floats("solimp").filter(|v| v.len() >= 3);
    let margin = a.f64("margin");
    if friction.is_none() && solref.is_none() && solimp.is_none() && margin.is_none() {
        return None;
    }

    let d = ContactMaterial::default();
    Some(ContactMaterial {
        friction: friction.unwrap_or(d.friction),
        margin: margin.unwrap_or(d.margin),
        solref: solref.map_or(d.solref, |v| SolRef {
            timeconst: v[0],
            dampratio: v[1],
        }),
        solimp: solimp.map_or(d.solimp, |v| SolImp {
            dmin: v[0],
            dmax: v[1],
            width: v[2],
            midpoint: v.get(3).copied().unwrap_or(d.solimp.midpoint),
            power: v.get(4).copied().unwrap_or(d.solimp.power),
        }),
        ..d
    })
}

/// Convert a parsed GeomElement to a phyz_model Geometry.
///
/// Note the capsule/cylinder unit change: MJCF `size` carries the **half**
/// length, while `Geometry::Capsule::length` is the **full** length (downstream
/// contact code computes `pos.z - length * 0.5 - radius`).
fn geom_to_geometry(geom: &GeomElement, meshes: &[MeshAsset]) -> Option<Geometry> {
    if geom.geom_type == "mesh" || geom.mesh.is_some() {
        let name = geom.mesh.as_deref()?;
        let data = meshes.iter().find(|m| m.name == name)?.data.as_ref()?;
        return Some(Geometry::Mesh {
            vertices: data.vertices.clone(),
            faces: data.faces.clone(),
        });
    }
    let s = &geom.size;
    match geom.geom_type.as_str() {
        "sphere" => Some(Geometry::Sphere {
            radius: s.first().copied().unwrap_or(0.05),
        }),
        "capsule" => Some(Geometry::Capsule {
            radius: s.first().copied().unwrap_or(0.05),
            length: s.get(1).copied().unwrap_or(0.05) * 2.0,
        }),
        "cylinder" => Some(Geometry::Cylinder {
            radius: s.first().copied().unwrap_or(0.05),
            height: s.get(1).copied().unwrap_or(0.05) * 2.0,
        }),
        "box" => Some(Geometry::Box {
            half_extents: if s.len() >= 3 {
                Vec3::new(s[0], s[1], s[2])
            } else {
                Vec3::new(0.05, 0.05, 0.05)
            },
        }),
        "plane" => Some(Geometry::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_mjcf() {
        let mjcf = r#"
        <mujoco>
            <option gravity="0 0 -9.81" timestep="0.001"/>
            <worldbody>
                <body name="link1" pos="0 0 0">
                    <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
                    <joint name="joint1" type="hinge" axis="0 0 1"/>
                </body>
            </worldbody>
        </mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        assert_eq!(model.nbodies(), 1);
        assert_eq!(model.nv, 1);
    }

    #[test]
    fn test_multi_joint_mjcf() {
        let mjcf = r#"
        <mujoco>
            <worldbody>
                <body name="link1" pos="0 0 0">
                    <inertial mass="1.0" diaginertia="0.1 0.1 0.1"/>
                    <joint type="hinge" axis="0 0 1"/>
                    <body name="link2" pos="1 0 0">
                        <inertial mass="0.5" diaginertia="0.05 0.05 0.05"/>
                        <joint type="slide" axis="1 0 0"/>
                    </body>
                </body>
            </worldbody>
        </mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        assert_eq!(model.nbodies(), 2);
        assert_eq!(model.nv, 2);
    }

    #[test]
    fn test_geom_parsing() {
        let mjcf = r#"
        <mujoco>
            <worldbody>
                <body name="ball" pos="0 0 1">
                    <joint type="free"/>
                    <inertial mass="1.0" diaginertia="0.1 0.1 0.1"/>
                    <geom name="ball_geom" type="sphere" size="0.1"/>
                </body>
            </worldbody>
        </mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        assert_eq!(model.nbodies(), 1);
        match &model.bodies[0].geometry {
            Some(Geometry::Sphere { radius }) => assert!((*radius - 0.1).abs() < 1e-10),
            other => panic!("expected sphere, got {other:?}"),
        }
    }

    #[test]
    fn test_actuator_parsing() {
        let mjcf = r#"
        <mujoco>
            <worldbody>
                <body name="link1"><inertial mass="1" diaginertia=".1 .1 .1"/>
                    <joint name="j1" type="hinge" axis="0 0 1"/>
                </body>
            </worldbody>
            <actuator><motor name="m1" joint="j1" gear="100" ctrlrange="-1 1"/></actuator>
        </mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        assert_eq!(model.actuators.len(), 1);
        assert_eq!(model.actuators[0].ctrl_range, Some([-1.0, 1.0]));
        // Motor: f = gear * ctrl
        assert!((model.actuators[0].force_at(0.5, 1.0, 2.0) - 50.0).abs() < 1e-9);
    }

    #[test]
    fn position_and_velocity_actuators_use_the_affine_law() {
        let mjcf = r#"
        <mujoco>
            <worldbody>
                <body name="b"><inertial mass="1" diaginertia=".1 .1 .1"/>
                    <joint name="j1" type="hinge"/>
                </body>
                <body name="c"><inertial mass="1" diaginertia=".1 .1 .1"/>
                    <joint name="j2" type="hinge"/>
                </body>
            </worldbody>
            <actuator>
                <position name="p" joint="j1" kp="10" kv="2"/>
                <velocity name="v" joint="j2" kv="5"/>
            </actuator>
        </mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        let p = &model.actuators[0];
        // kp*(ctrl - q) - kv*v = 10*(1 - 0.5) - 2*0.25 = 4.5
        assert!((p.force_at(1.0, 0.5, 0.25) - 4.5).abs() < 1e-9);
        let v = &model.actuators[1];
        // kv*(ctrl - v) = 5*(2 - 0.5) = 7.5
        assert!((v.force_at(2.0, 0.0, 0.5) - 7.5).abs() < 1e-9);
    }

    #[test]
    fn defaults_classes_are_applied_and_inherited() {
        let mjcf = r#"
        <mujoco>
            <default>
                <joint damping="0.5" limited="true"/>
                <geom density="500" type="capsule"/>
                <default class="stiff">
                    <joint damping="9"/>
                </default>
            </default>
            <worldbody>
                <body name="a">
                    <joint name="ja" range="-1 1"/>
                    <geom size="0.05 0.2"/>
                </body>
                <body name="b" childclass="stiff">
                    <joint name="jb" range="-1 1"/>
                    <geom size="0.05 0.2"/>
                </body>
            </worldbody>
        </mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        assert!(
            (model.joints[0].damping - 0.5).abs() < 1e-12,
            "root default"
        );
        assert!((model.joints[1].damping - 9.0).abs() < 1e-12, "childclass");
        // Root default supplied `type=capsule`, so the geom is a capsule with
        // full length 2 * 0.2.
        match &model.bodies[0].geometry {
            Some(Geometry::Capsule { radius, length }) => {
                assert!((*radius - 0.05).abs() < 1e-12);
                assert!((*length - 0.4).abs() < 1e-12);
            }
            other => panic!("expected capsule, got {other:?}"),
        }
    }

    #[test]
    fn inertia_is_derived_from_geoms_when_inertial_is_absent() {
        let mjcf = r#"
        <mujoco>
            <worldbody>
                <body name="a">
                    <joint type="hinge"/>
                    <geom type="sphere" size="0.5" density="1000"/>
                </body>
            </worldbody>
        </mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        let expect = 1000.0 * 4.0 / 3.0 * std::f64::consts::PI * 0.125;
        assert!(
            (model.bodies[0].inertia.mass - expect).abs() < 1e-6,
            "got {}",
            model.bodies[0].inertia.mass
        );
    }

    #[test]
    fn explicit_geom_mass_beats_density() {
        let mjcf = r#"
        <mujoco><worldbody><body name="a">
            <joint type="hinge"/>
            <geom type="box" size="1 1 1" mass="7"/>
        </body></worldbody></mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        assert!((model.bodies[0].inertia.mass - 7.0).abs() < 1e-12);
    }

    #[test]
    fn fromto_sets_capsule_length_and_centre() {
        let mjcf = r#"
        <mujoco><worldbody><body name="a">
            <joint type="hinge"/>
            <geom type="capsule" fromto="0 0 0  0 0 -1" size="0.05"/>
        </body></worldbody></mujoco>
        "#;
        let loader = MjcfLoader::from_xml_str(mjcf).unwrap();
        let g = &loader.bodies[0].geoms[0];
        assert!((g.size[1] - 0.5).abs() < 1e-12, "half-length from fromto");
        assert!((g.pos.z + 0.5).abs() < 1e-12, "midpoint");
    }

    #[test]
    fn freejoint_tag_is_a_free_joint() {
        let mjcf = r#"
        <mujoco><worldbody><body name="a">
            <freejoint/>
            <geom type="sphere" size="0.1"/>
        </body></worldbody></mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        assert_eq!(model.nv, 6);
    }

    #[test]
    fn unsupported_features_are_reported_not_swallowed() {
        let mjcf = r#"
        <mujoco>
            <asset><mesh name="m" file="x.stl"/></asset>
            <worldbody><body name="a"><joint type="hinge"/>
                <geom type="sphere" size="0.1"/>
            </body></worldbody>
            <tendon><spatial name="t"/></tendon>
            <equality><distance geom1="g" geom2="h"/></equality>
            <contact><pair geom1="g" geom2="h"/></contact>
        </mujoco>
        "#;
        let loader = MjcfLoader::from_xml_str(mjcf).unwrap();
        let tags: Vec<&str> = loader
            .unsupported()
            .iter()
            .map(|u| u.tag.as_str())
            .collect();
        assert!(tags.contains(&"mesh"), "{tags:?}");
        assert!(tags.contains(&"tendon"), "{tags:?}");
        assert!(tags.contains(&"equality"), "{tags:?}");
        assert!(tags.contains(&"contact"), "{tags:?}");
    }

    const COUPLED: &str = r#"
        <mujoco>
            <worldbody>
              <body name="base">
                <body name="a"><joint name="ja" type="hinge" axis="0 1 0" range="-1 1"/>
                  <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/>
                  <body name="tip" pos="0.3 0 0"><geom type="sphere" size="0.02"/></body>
                </body>
                <body name="b"><joint name="jb" type="hinge" axis="0 1 0"/>
                  <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/></body>
              </body>
            </worldbody>
            <equality>
              <joint joint1="ja" joint2="jb" polycoef="0.1 2 0 0 0" solref="0.01 1"/>
              <connect body1="tip" body2="b" anchor="0 0 0"/>
            </equality>
            <tendon><fixed name="split"><joint joint="ja" coef="0.5"/><joint joint="jb" coef="0.5"/></fixed></tendon>
            <contact><exclude body1="a" body2="b"/></contact>
            <actuator>
              <motor joint="ja"/>
              <general tendon="split" gainprm="3" biasprm="0 -3 0"/>
            </actuator>
            <keyframe><key name="home" qpos="0.25 -0.5" ctrl="1 2"/></keyframe>
        </mujoco>
    "#;

    #[test]
    fn equality_tendon_exclude_and_keyframe_are_built() {
        let loader = MjcfLoader::from_xml_str(COUPLED).unwrap();
        assert!(
            loader.unsupported().is_empty(),
            "{:?}",
            loader.unsupported()
        );
        let model = loader.build_model();
        let ja = model.joint_index("ja").unwrap();
        let jb = model.joint_index("jb").unwrap();

        assert_eq!(model.equalities.len(), 2);
        match &model.equalities[0].kind {
            phyz_model::EqualityKind::Linear { terms, offset } => {
                assert_eq!(terms, &vec![(ja, 1.0), (jb, -2.0)]);
                assert_eq!(*offset, -0.1);
            }
            k => panic!("{k:?}"),
        }
        assert_eq!(model.equalities[0].timeconst, 0.01);
        match &model.equalities[1].kind {
            phyz_model::EqualityKind::Connect { anchor2, body2, .. } => {
                // The tip's origin, seen from b at the reference pose.
                assert_eq!(*body2, model.body_index("b"));
                assert!((*anchor2 - Vec3::new(0.3, 0.0, 0.0)).norm() < 1e-12);
            }
            k => panic!("{k:?}"),
        }

        let (a, b) = (
            model.body_index("a").unwrap(),
            model.body_index("b").unwrap(),
        );
        assert_eq!(model.contact_exclude, vec![(a, b)]);

        // Both actuators kept in order; the second is a tendon transmission.
        assert_eq!(model.actuators.len(), 2);
        assert_eq!(model.actuators[1].tendon, vec![(ja, 0.5), (jb, 0.5)]);

        let s = loader.keyframe_state(&model, 0).unwrap();
        assert_eq!(s.q[model.q_offsets[ja]], 0.25);
        assert_eq!(s.q[model.q_offsets[jb]], -0.5);
        assert_eq!(s.ctrl.as_slice(), &[1.0, 2.0]);
        // Tendon actuator: L = 0.5·0.25 + 0.5·(−0.5) = −0.125,
        // f = 3·2 − 3·L = 6.375, split 0.5/0.5; plus the motor's 1 on ja.
        let f = model.actuator_forces_at(&s.ctrl, &s.q, &s.v);
        assert!((f[model.v_offsets[ja]] - (1.0 + 0.5 * 6.375)).abs() < 1e-12);
        assert!((f[model.v_offsets[jb]] - 0.5 * 6.375).abs() < 1e-12);
    }

    #[test]
    fn free_joint_keyframe_round_trips_through_fk() {
        let mjcf = r#"
        <mujoco>
          <worldbody><body name="torso" pos="0 0 1"><freejoint/>
            <geom type="box" size="0.1 0.2 0.3"/></body></worldbody>
          <keyframe><key qpos="0.5 -0.25 0.75 0.9238795 0 0.3826834 0"/></keyframe>
        </mujoco>"#;
        let loader = MjcfLoader::from_xml_str(mjcf).unwrap();
        let model = loader.build_model();
        let s = loader.keyframe_state(&model, 0).unwrap();
        let (x, _) = phyz_rigid::forward_kinematics(&model, &s);
        assert!(
            (x[0].pos - Vec3::new(0.5, -0.25, 0.75)).norm() < 1e-9,
            "{:?}",
            x[0].pos
        );
        // 45° about y: body-to-world rotation is xforms.rot transposed.
        let r = x[0].rot.transpose();
        let expect = Quat::new(0.9238795, 0.0, 0.3826834, 0.0)
            .normalize()
            .to_matrix();
        for i in 0..3 {
            for j in 0..3 {
                assert!((r.get(i, j) - expect.get(i, j)).abs() < 1e-6, "{r:?}");
            }
        }
    }

    #[test]
    fn ball_and_free_keyframes_compose_with_body_quat_like_mujoco() {
        // MuJoCo: body world rotation = R_xml(quat attr) · R(qpos quat).
        let mjcf = r#"
        <mujoco>
          <worldbody>
            <body name="f" pos="0 0 1" quat="0.9238795 0.3826834 0 0"><freejoint/>
              <geom type="box" size="0.1 0.2 0.3"/>
              <body name="b" pos="0.2 0 0" quat="0.7071068 0 0 0.7071068"><joint type="ball"/>
                <geom type="sphere" size="0.05"/></body></body>
          </worldbody>
          <keyframe><key qpos="0 0 1 0.9238795 0.3826834 0 0  0.9238795 0 0.3826834 0"/></keyframe>
        </mujoco>"#;
        let loader = MjcfLoader::from_xml_str(mjcf).unwrap();
        let model = loader.build_model();
        let s = loader.keyframe_state(&model, 0).unwrap();
        let (x, _) = phyz_rigid::forward_kinematics(&model, &s);
        let q = |w, a, b, c| Quat::new(w, a, b, c).normalize().to_matrix();
        let rf = q(0.9238795, 0.3826834, 0.0, 0.0);
        let expect_b =
            rf * q(
                std::f64::consts::FRAC_1_SQRT_2,
                0.0,
                0.0,
                std::f64::consts::FRAC_1_SQRT_2,
            ) * q(0.9238795, 0.0, 0.3826834, 0.0);
        let close = |a: Mat3, b: Mat3| {
            (0..3).all(|i| (0..3).all(|j| (a.get(i, j) - b.get(i, j)).abs() < 1e-6))
        };
        let fb = model.body_index("f").unwrap();
        let bb = model.body_index("b").unwrap();
        assert!(
            close(x[fb].rot.transpose(), rf),
            "free {:?}",
            x[fb].rot.transpose()
        );
        assert!(
            close(x[bb].rot.transpose(), expect_b),
            "ball {:?} vs {expect_b:?}",
            x[bb].rot.transpose()
        );
    }

    #[test]
    fn mjcf_limits_are_implicit() {
        let loader = MjcfLoader::from_xml_str(COUPLED).unwrap();
        let model = loader.build_model();
        for j in model.joints.iter().filter(|j| j.limits.is_some()) {
            assert_eq!(j.limit_integration, phyz_model::LimitIntegration::Implicit);
        }
    }

    #[test]
    fn sensors_are_recorded() {
        let mjcf = r#"
        <mujoco>
            <worldbody><body name="a"><joint name="j" type="hinge"/>
                <geom type="sphere" size="0.1"/></body></worldbody>
            <sensor><jointpos name="jp" joint="j"/><jointvel joint="j"/></sensor>
        </mujoco>
        "#;
        let loader = MjcfLoader::from_xml_str(mjcf).unwrap();
        assert_eq!(loader.sensors().len(), 2);
        assert_eq!(loader.sensors()[0].kind, "jointpos");
        assert_eq!(loader.sensors()[0].target, "j");
    }

    #[test]
    fn visual_only_geoms_do_not_become_collision_shapes() {
        let mjcf = r#"
        <mujoco><worldbody><body name="a"><joint type="hinge"/>
            <geom name="visual" type="box" size="1 1 1" contype="0" conaffinity="0"/>
            <geom name="collider" type="sphere" size="0.2"/>
        </body></worldbody></mujoco>
        "#;
        let model = MjcfLoader::from_xml_str(mjcf).unwrap().build_model();
        match &model.bodies[0].geometry {
            Some(Geometry::Sphere { .. }) => {}
            other => panic!("expected the colliding sphere, got {other:?}"),
        }
    }

    #[test]
    fn test_compiler_degree() {
        let mjcf = r#"
        <mujoco>
            <compiler angle="degree"/>
            <worldbody><body name="link1">
                <inertial mass="1.0" diaginertia="0.1 0.1 0.1"/>
                <joint name="j1" type="hinge" axis="0 0 1" range="-90 90"/>
            </body></worldbody>
        </mujoco>
        "#;
        let loader = MjcfLoader::from_xml_str(mjcf).unwrap();
        assert!(loader.angles.degrees);
        let model = loader.build_model();
        let range = model.joints[0].limits.unwrap();
        assert!((range[0] + std::f64::consts::FRAC_PI_2).abs() < 1e-10);
    }

    #[test]
    fn test_ant_model() {
        let loader = MjcfLoader::from_file("../../models/ant.xml").unwrap();
        let model = loader.build_model();
        assert_eq!(model.nbodies(), 9);
        assert_eq!(model.nv, 14);
        assert!((model.gravity.z + 9.81).abs() < 1e-10);
        assert_eq!(model.actuators.len(), 8, "ant needs 8 leg motors");
    }
}
