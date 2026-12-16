//! Prim transforms: `xformOpOrder` evaluation and rigid poses.

use std::collections::HashMap;

use openusd::usd::Stage;
use openusd::vt::Value;
use phyz_math::{Mat3, SpatialTransform, Vec3};

use crate::{floats, quat_mat};

/// A rigid pose: `rot` is the frame's orientation in its parent and `pos` its
/// origin in parent coordinates, so `x_parent = rot * x_local + pos`.
#[derive(Debug, Clone, PartialEq)]
pub struct Pose {
    /// Orientation of the frame in the parent.
    pub rot: Mat3,
    /// Origin of the frame in parent coordinates.
    pub pos: Vec3,
}

impl Pose {
    /// The identity pose.
    pub fn identity() -> Self {
        Self {
            rot: Mat3::identity(),
            pos: Vec3::zeros(),
        }
    }
    /// `self ∘ other`: `other` is expressed in `self`'s frame.
    pub fn then(&self, other: &Pose) -> Pose {
        Pose {
            rot: self.rot * other.rot,
            pos: self.rot * other.pos + self.pos,
        }
    }
    /// The inverse pose.
    pub fn inverse(&self) -> Pose {
        let rt = self.rot.transpose();
        Pose {
            rot: rt,
            pos: -(rt * self.pos),
        }
    }
    /// Map a point from this frame to the parent.
    pub fn apply(&self, x: Vec3) -> Vec3 {
        self.rot * x + self.pos
    }
    /// Within `tol` of the identity.
    pub fn is_identity(&self, tol: f64) -> bool {
        (self.rot - Mat3::identity()).norm_sq() < tol * tol && self.pos.norm() < tol
    }
    /// phyz's `parent_to_joint` convention: `rot` is the parent → child
    /// coordinate transform (the transpose of the orientation).
    pub fn to_spatial(&self) -> SpatialTransform {
        SpatialTransform::new(self.rot.transpose(), self.pos)
    }
}

/// An affine map `x -> m x + t` (rotation and scale, no shear expected).
#[derive(Debug, Clone)]
struct Affine {
    m: Mat3,
    t: Vec3,
}

impl Affine {
    fn identity() -> Self {
        Self {
            m: Mat3::identity(),
            t: Vec3::zeros(),
        }
    }
    fn then(&self, o: &Affine) -> Affine {
        Affine {
            m: self.m * o.m,
            t: self.m * o.t + self.t,
        }
    }
    fn scale(&self) -> Vec3 {
        Vec3::new(
            self.m.col(0).norm(),
            self.m.col(1).norm(),
            self.m.col(2).norm(),
        )
    }
    fn pose(&self) -> Pose {
        let s = self.scale();
        let c = |i: usize, n: f64| {
            if n > 0.0 {
                self.m.col(i) / n
            } else {
                self.m.col(i)
            }
        };
        Pose {
            rot: Mat3::from_cols(c(0, s.x), c(1, s.y), c(2, s.z)),
            pos: self.t,
        }
    }
}

fn rot_axis(axis: char, deg: f64) -> Mat3 {
    let a = deg.to_radians();
    match axis {
        'X' => Mat3::rotation_x(a),
        'Y' => Mat3::rotation_y(a),
        _ => Mat3::rotation_z(a),
    }
}

/// World transforms of prims, memoised. Translations are converted to metres.
pub(crate) struct Cache<'a> {
    stage: &'a Stage,
    mpu: f64,
    memo: HashMap<String, Affine>,
}

impl<'a> Cache<'a> {
    pub(crate) fn new(stage: &'a Stage, mpu: f64) -> Self {
        Self {
            stage,
            mpu,
            memo: HashMap::new(),
        }
    }

    pub(crate) fn world(&mut self, path: &str) -> Pose {
        self.world_affine(path).pose()
    }

    pub(crate) fn world_scale(&mut self, path: &str) -> Vec3 {
        self.world_affine(path).scale()
    }

    fn world_affine(&mut self, path: &str) -> Affine {
        if let Some(a) = self.memo.get(path) {
            return a.clone();
        }
        let (local, reset) = self.local(path);
        let parent = path.rfind('/').filter(|&i| i > 0).map(|i| &path[..i]);
        let a = match parent {
            Some(p) if !reset => self.world_affine(p).then(&local),
            _ => local,
        };
        self.memo.insert(path.to_string(), a.clone());
        a
    }

    /// The prim's local transform and whether it resets the xform stack.
    fn local(&self, path: &str) -> (Affine, bool) {
        let Ok(prim) = self.stage.prim(path) else {
            return (Affine::identity(), false);
        };
        let order: Vec<String> = match prim.attribute("xformOpOrder").get::<Value>().ok().flatten()
        {
            Some(Value::TokenVec(v)) => v.iter().map(|t| t.as_str().to_string()).collect(),
            _ => return (Affine::identity(), false),
        };
        let mut acc = Affine::identity();
        let mut reset = false;
        for op in order {
            if op == "!resetXformStack!" {
                reset = true;
                acc = Affine::identity();
                continue;
            }
            let (invert, name) = match op.strip_prefix("!invert!") {
                Some(n) => (true, n.to_string()),
                None => (false, op.clone()),
            };
            let Some(v) = prim
                .attribute(name.as_str())
                .get::<Value>()
                .ok()
                .flatten()
                .and_then(|v| floats(&v))
            else {
                continue;
            };
            // "xformOp:rotateXYZ:suffix" -> "rotateXYZ"
            let kind = name
                .trim_start_matches("xformOp:")
                .split(':')
                .next()
                .unwrap_or("")
                .to_string();
            let mut a = match kind.as_str() {
                "translate" if v.len() == 3 => Affine {
                    m: Mat3::identity(),
                    t: Vec3::new(v[0], v[1], v[2]) * self.mpu,
                },
                "scale" if v.len() == 3 => Affine {
                    m: Mat3::from_diagonal(&Vec3::new(v[0], v[1], v[2])),
                    t: Vec3::zeros(),
                },
                "scale" if v.len() == 1 => Affine {
                    m: Mat3::identity() * v[0],
                    t: Vec3::zeros(),
                },
                "orient" if v.len() == 4 => Affine {
                    m: quat_mat(&v),
                    t: Vec3::zeros(),
                },
                "transform" if v.len() == 16 => {
                    // USD matrices are row-vector: p' = p M, translation in row 3.
                    let m = Mat3::new(v[0], v[4], v[8], v[1], v[5], v[9], v[2], v[6], v[10]);
                    Affine {
                        m,
                        t: Vec3::new(v[12], v[13], v[14]) * self.mpu,
                    }
                }
                k if k.starts_with("rotate") && k.len() == 7 && v.len() == 1 => Affine {
                    m: rot_axis(k.chars().nth(6).unwrap(), v[0]),
                    t: Vec3::zeros(),
                },
                k if k.starts_with("rotate") && k.len() == 9 && v.len() == 3 => {
                    // rotateABC: about A first, then B, then C.
                    let ax: Vec<char> = k[6..].chars().collect();
                    let m = rot_axis(ax[2], v[2]) * rot_axis(ax[1], v[1]) * rot_axis(ax[0], v[0]);
                    Affine {
                        m,
                        t: Vec3::zeros(),
                    }
                }
                _ => continue,
            };
            if invert {
                let mi = a.m.try_inverse().unwrap_or_else(Mat3::identity);
                a = Affine {
                    m: mi,
                    t: -(mi * a.t),
                };
            }
            acc = acc.then(&a);
        }
        (acc, reset)
    }
}
