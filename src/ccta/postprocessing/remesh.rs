//! Isotropic remeshing: the same surface with triangles of about one size and shape.
//!
//! The method is the incremental one of Botsch and Kobbelt: split the edges that are too
//! long, collapse the ones that are too short, flip edges until every vertex has about six
//! neighbours, move the vertices within the surface to even the triangles out, and put them
//! back onto the surface the remeshing started from. Sharp edges of that surface are kept:
//! vertices on them only move along them, and where several meet the vertex stays.
//!
//! The steps and their rules follow the uniform remeshing of the Polygon Mesh Processing
//! Library (pmp-library 3.0, MIT licence, Copyright 2011-2020 the Polygon Mesh Processing
//! Library developers, Copyright 2001-2005 by Computer Graphics Group, RWTH Aachen), with
//! three differences:
//!
//! - two vertices inside the surface that may both move are collapsed onto the middle of
//!   their edge, as in the paper, and not one onto the other. Fewer collapses are then
//!   refused for making an edge too long, and the edges come out around the length asked
//!   for and not about a tenth below it;
//! - a collapse or a flip that would turn a face over or leave one without area is not made;
//! - a tetrahedron is not collapsed into two faces back to back.
//!
//! M. Botsch and L. Kobbelt, "A remeshing approach to multiresolution modeling",
//! Eurographics Symposium on Geometry Processing, 2004.

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use rstar::{PointDistance, RTree, RTreeObject, AABB};

use super::halfedge::HalfedgeMesh;
use crate::ccta::discretizing::SurfaceMesh;

/// How often one of the three edge steps goes over all edges within one iteration, at most.
const PASSES: usize = 10;
/// How often the vertices are moved within the surface in one iteration.
const SMOOTHING_STEPS: usize = 5;
/// A triangle with an angle above this is a cap, and the edge across that angle is flipped.
const CAP_ANGLE_DEG: f64 = 170.0;
/// A triangle whose doubled area is no more than this part of the sum of its squared edges
/// has no area to speak of: its corners lie on one line.
const FLAT: f64 = 1e-8;

/// One triangle of the surface the remeshing started from.
struct ReferenceTriangle {
    corners: [Vector3<f64>; 3],
    index: usize,
}

impl RTreeObject for ReferenceTriangle {
    type Envelope = AABB<[f64; 3]>;

    fn envelope(&self) -> Self::Envelope {
        let [a, b, c] = &self.corners;
        let low = a.inf(b).inf(c);
        let high = a.sup(b).sup(c);
        AABB::from_corners([low.x, low.y, low.z], [high.x, high.y, high.z])
    }
}

impl PointDistance for ReferenceTriangle {
    fn distance_2(&self, point: &[f64; 3]) -> f64 {
        let p = Vector3::new(point[0], point[1], point[2]);
        let (closest, _) = closest_on_triangle(&p, &self.corners);
        (closest - p).norm_squared()
    }
}

/// The point of triangle `corners` closest to `p`, and its weights on the three corners.
pub(super) fn closest_on_triangle(
    p: &Vector3<f64>,
    corners: &[Vector3<f64>; 3],
) -> (Vector3<f64>, [f64; 3]) {
    let [a, b, c] = corners;
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (*a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (*b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (*c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let sum = va + vb + vc;
    if sum == 0.0 || sum.is_nan() {
        // A triangle without area: one of its corners is as good as any of its points.
        return (*a, [1.0, 0.0, 0.0]);
    }
    let v = vb / sum;
    let w = vc / sum;
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

/// A point of the reference surface and the surface normal there, if it has one.
type Closest = (Vector3<f64>, Option<Vector3<f64>>);

/// The surface the remeshing started from, to put vertices back onto.
pub(super) struct Reference {
    tree: RTree<ReferenceTriangle>,
    faces: Vec<[usize; 3]>,
    normals: Vec<Vector3<f64>>,
}

impl Reference {
    pub fn new(mesh: &SurfaceMesh, normals: Vec<Vector3<f64>>) -> Self {
        let triangles = mesh
            .faces
            .iter()
            .enumerate()
            .map(|(index, face)| ReferenceTriangle {
                corners: face.map(|v| mesh.vertices[v]),
                index,
            })
            .collect();
        Reference {
            tree: RTree::bulk_load(triangles),
            faces: mesh.faces.clone(),
            normals,
        }
    }

    /// The point of the surface closest to `p` and the surface normal there, taken between
    /// the normals at the corners of the triangle it lies in. No normal if those cancel.
    pub fn closest(&self, p: &Vector3<f64>) -> Option<Closest> {
        let triangle = self.tree.nearest_neighbor([p.x, p.y, p.z])?;
        let (point, weights) = closest_on_triangle(p, &triangle.corners);
        let [a, b, c] = self.faces[triangle.index];
        let normal = self.normals[a] * weights[0]
            + self.normals[b] * weights[1]
            + self.normals[c] * weights[2];
        let length = normal.norm();
        let normal = (length > 0.0 && length.is_finite()).then(|| normal / length);
        Some((point, normal))
    }

    /// How far `p` is from the surface.
    #[cfg(test)]
    pub fn distance(&self, p: &Vector3<f64>) -> f64 {
        self.closest(p)
            .map_or(f64::INFINITY, |(point, _)| (point - p).norm())
    }
}

/// The normal at vertex `v`: the normals of its faces, each weighted by its angle at `v`.
/// The zero vector if they cancel or the faces have no area.
fn vertex_normal(mesh: &HalfedgeMesh, v: usize) -> Vector3<f64> {
    let p0 = mesh.points[v];
    let mut sum = Vector3::zeros();
    for h in mesh.outgoing(v) {
        if mesh.is_boundary_halfedge(h) {
            continue;
        }
        let p1 = mesh.points[mesh.to_vertex(h)] - p0;
        let p2 = mesh.points[mesh.origin(mesh.prev(h))] - p0;
        let denominator = (p1.norm_squared() * p2.norm_squared()).sqrt();
        if denominator > f64::MIN_POSITIVE {
            let angle = (p1.dot(&p2) / denominator).clamp(-1.0, 1.0).acos();
            let cross = p1.cross(&p2);
            let length = cross.norm();
            if length > 0.0 {
                sum += cross * (angle / length);
            }
        }
    }
    let length = sum.norm();
    if length > 0.0 && length.is_finite() {
        sum / length
    } else {
        Vector3::zeros()
    }
}

/// The unit normal of the face on the left of halfedge `h`, the zero vector without area.
fn face_normal(mesh: &HalfedgeMesh, h: usize) -> Vector3<f64> {
    let a = mesh.points[mesh.origin(h)];
    let b = mesh.points[mesh.to_vertex(h)];
    let c = mesh.points[mesh.to_vertex(mesh.next(h))];
    let cross = (b - a).cross(&(c - a));
    let length = cross.norm();
    if length > 0.0 && length.is_finite() {
        cross / length
    } else {
        Vector3::zeros()
    }
}

/// What a remeshing is asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemeshSettings {
    /// The edge length to aim for. Edges end up between 4/5 and 4/3 of it.
    pub target_edge_length: f64,
    /// How often the four steps are gone through.
    pub iterations: usize,
    /// Edges where the surface bends by more than this many degrees are kept as they are:
    /// their vertices only move along them. `None` keeps no edge.
    pub crease_angle_deg: Option<f64>,
}

struct Remesher {
    mesh: HalfedgeMesh,
    reference: Reference,
    target: f64,
    normal: Vec<Vector3<f64>>,
    vertex_feature: Vec<bool>,
    vertex_locked: Vec<bool>,
    edge_feature: Vec<bool>,
}

/// `mesh` with triangles of about one size, `settings.target_edge_length` along their edges.
///
/// The vertices of the result lie on the surface of `mesh`. Open boundaries stay where they
/// are, their edges are split and collapsed along them like any other.
///
/// Expects a mesh as [`super::repair::make_manifold`] returns it, and says what is wrong
/// with it otherwise.
pub fn remesh_uniform(
    mesh: &SurfaceMesh,
    settings: &RemeshSettings,
) -> Result<SurfaceMesh, String> {
    let mut remesher = Remesher::new(mesh, settings)?;
    for _ in 0..settings.iterations {
        remesher.split_long_edges();
        remesher.update_normals();
        remesher.collapse_short_edges();
        remesher.flip_edges();
        remesher.tangential_smoothing(SMOOTHING_STEPS);
    }
    remesher.remove_caps();
    Ok(remesher.mesh.to_surface().0)
}

impl Remesher {
    fn new(mesh: &SurfaceMesh, settings: &RemeshSettings) -> Result<Self, String> {
        if !(settings.target_edge_length > 0.0 && settings.target_edge_length.is_finite()) {
            return Err(format!(
                "the edge length to remesh to has to be above 0, got {}",
                settings.target_edge_length
            ));
        }
        let halfedges = HalfedgeMesh::from_surface(mesh)?;
        let n_vertices = halfedges.vertex_slots();
        let normal: Vec<Vector3<f64>> = (0..n_vertices)
            .map(|v| vertex_normal(&halfedges, v))
            .collect();
        let mut remesher = Remesher {
            reference: Reference::new(mesh, normal.clone()),
            target: settings.target_edge_length,
            normal,
            vertex_feature: vec![false; n_vertices],
            vertex_locked: vec![false; n_vertices],
            edge_feature: vec![false; halfedges.edge_slots()],
            mesh: halfedges,
        };
        if let Some(degrees) = settings.crease_angle_deg {
            remesher.mark_creases(degrees);
        }
        Ok(remesher)
    }

    fn length(&self, a: usize, b: usize) -> f64 {
        (self.mesh.points[a] - self.mesh.points[b]).norm()
    }

    fn is_too_long(&self, a: usize, b: usize) -> bool {
        self.length(a, b) > 4.0 / 3.0 * self.target
    }

    fn is_too_short(&self, a: usize, b: usize) -> bool {
        self.length(a, b) < 4.0 / 5.0 * self.target
    }

    /// Marks the edges where the surface bends by more than `degrees`, and locks the vertices
    /// where such edges end or more than two of them meet.
    fn mark_creases(&mut self, degrees: f64) {
        let threshold = degrees.to_radians().cos();
        for e in 0..self.mesh.edge_slots() {
            if self.mesh.is_boundary_edge(e) {
                continue;
            }
            let n0 = face_normal(&self.mesh, 2 * e);
            let n1 = face_normal(&self.mesh, 2 * e + 1);
            if n0 != Vector3::zeros() && n1 != Vector3::zeros() && n0.dot(&n1) < threshold {
                self.edge_feature[e] = true;
                let (a, b) = self.mesh.edge_vertices(e);
                self.vertex_feature[a] = true;
                self.vertex_feature[b] = true;
            }
        }
        for v in 0..self.mesh.vertex_slots() {
            if self.vertex_feature[v] && self.feature_edges_at(v) != 2 {
                self.vertex_locked[v] = true;
            }
        }
    }

    fn feature_edges_at(&self, v: usize) -> usize {
        self.mesh
            .outgoing(v)
            .filter(|&h| self.edge_feature[h / 2])
            .count()
    }

    fn update_normals(&mut self) {
        let mesh = &self.mesh;
        self.normal = (0..mesh.vertex_slots())
            .into_par_iter()
            .map(|v| vertex_normal(mesh, v))
            .collect();
    }

    /// Puts vertex `v` onto the surface the remeshing started from, with the normal there.
    fn project_to_reference(&mut self, v: usize) {
        if let Some((point, normal)) = self.reference.closest(&self.mesh.points[v]) {
            self.mesh.points[v] = point;
            if let Some(normal) = normal {
                self.normal[v] = normal;
            }
        }
    }

    /// Puts all vertices that may move onto the surface the remeshing started from.
    fn project_free_vertices(&mut self) {
        let free: Vec<usize> = self.free_vertices();
        let (mesh, reference) = (&self.mesh, &self.reference);
        let projected: Vec<Option<Closest>> = free
            .par_iter()
            .map(|&v| reference.closest(&mesh.points[v]))
            .collect();
        for (&v, found) in free.iter().zip(projected) {
            if let Some((point, normal)) = found {
                self.mesh.points[v] = point;
                if let Some(normal) = normal {
                    self.normal[v] = normal;
                }
            }
        }
    }

    /// The vertices that are moved: not on an open boundary and not locked.
    fn free_vertices(&self) -> Vec<usize> {
        self.mesh
            .vertices()
            .filter(|&v| !self.mesh.is_boundary_vertex(v) && !self.vertex_locked[v])
            .collect()
    }

    fn split_long_edges(&mut self) {
        for _ in 0..PASSES {
            let mut done = true;
            for e in 0..self.mesh.edge_slots() {
                let (v0, v1) = self.mesh.edge_vertices(e);
                if !self.is_too_long(v0, v1) {
                    continue;
                }
                let is_feature = self.edge_feature[e];
                let middle = (self.mesh.points[v0] + self.mesh.points[v1]) * 0.5;
                let first_new_edge = self.mesh.edge_slots();
                let v = self.mesh.split_edge(e, middle);
                self.normal.push(vertex_normal(&self.mesh, v));
                self.vertex_feature.push(is_feature);
                self.vertex_locked.push(false);
                self.edge_feature.resize(self.mesh.edge_slots(), false);
                if is_feature {
                    // The other half of the split edge.
                    self.edge_feature[first_new_edge] = true;
                } else {
                    self.project_to_reference(v);
                }
                done = false;
            }
            if done {
                break;
            }
        }
    }

    fn collapse_short_edges(&mut self) {
        for _ in 0..PASSES {
            let mut done = true;
            for e in 0..self.mesh.edge_slots() {
                if self.mesh.is_edge_deleted(e) {
                    continue;
                }
                let h10 = 2 * e;
                let h01 = 2 * e + 1;
                let v0 = self.mesh.to_vertex(h10);
                let v1 = self.mesh.to_vertex(h01);
                if !self.is_too_short(v0, v1) {
                    continue;
                }
                let b0 = self.mesh.is_boundary_vertex(v0);
                let b1 = self.mesh.is_boundary_vertex(v1);
                let (l0, l1) = (self.vertex_locked[v0], self.vertex_locked[v1]);
                let (f0, f1) = (self.vertex_feature[v0], self.vertex_feature[v1]);
                // Whether v0 may move onto v1, and v1 onto v0.
                let mut onto_v1 = true;
                let mut onto_v0 = true;

                // A boundary vertex only moves along its boundary.
                if b0 && b1 {
                    if !self.mesh.is_boundary_edge(e) {
                        continue;
                    }
                } else if b0 {
                    onto_v1 = false;
                } else if b1 {
                    onto_v0 = false;
                }

                // A locked vertex does not move.
                if l0 && l1 {
                    continue;
                } else if l0 {
                    onto_v1 = false;
                } else if l1 {
                    onto_v0 = false;
                }

                // A vertex on a crease only moves along it, and no second crease edge may go
                // with the two edges a collapse removes.
                if f0 && f1 {
                    if !self.edge_feature[e] {
                        continue;
                    }
                    let goes_with =
                        |a: usize, b: usize| self.edge_feature[a / 2] || self.edge_feature[b / 2];
                    if goes_with(self.mesh.prev(h01), self.mesh.next(h10)) {
                        onto_v1 = false;
                    }
                    if goes_with(self.mesh.prev(h10), self.mesh.next(h01)) {
                        onto_v0 = false;
                    }
                } else if f0 {
                    onto_v1 = false;
                } else if f1 {
                    onto_v0 = false;
                }

                if !self.mesh.is_collapse_ok(h01) {
                    continue;
                }
                // Two vertices inside the surface that are both free meet in the middle.
                let in_the_middle = onto_v1 && onto_v0 && !b0 && !b1 && !f0 && !f1;
                // Both ways possible: onto the vertex with more neighbours.
                if onto_v1 && onto_v0 {
                    if self.mesh.valence(v0) < self.mesh.valence(v1) {
                        onto_v0 = false;
                    } else {
                        onto_v1 = false;
                    }
                }
                let (h, moved, target) = if onto_v0 {
                    (h10, v1, v0)
                } else if onto_v1 {
                    (h01, v0, v1)
                } else {
                    continue;
                };
                // No edge that is too long may come of it.
                if in_the_middle {
                    let middle = (self.mesh.points[v0] + self.mesh.points[v1]) * 0.5;
                    let limit = 4.0 / 3.0 * self.target;
                    let too_far = |v: usize| {
                        self.mesh
                            .neighbours(v)
                            .any(|vv| (self.mesh.points[vv] - middle).norm() > limit)
                    };
                    if too_far(v0)
                        || too_far(v1)
                        || self.move_spoils_a_face(v0, &middle, v1)
                        || self.move_spoils_a_face(v1, &middle, v0)
                    {
                        continue;
                    }
                    self.mesh.collapse(h);
                    self.mesh.points[target] = middle;
                    self.project_to_reference(target);
                } else {
                    let onto = self.mesh.points[target];
                    if self
                        .mesh
                        .neighbours(moved)
                        .any(|vv| self.is_too_long(target, vv))
                        || self.move_spoils_a_face(moved, &onto, target)
                    {
                        continue;
                    }
                    self.mesh.collapse(h);
                }
                done = false;
            }
            if done {
                break;
            }
        }
        let kept = self.mesh.garbage_collection();
        self.normal = kept.vertices.iter().map(|&v| self.normal[v]).collect();
        self.vertex_feature = kept
            .vertices
            .iter()
            .map(|&v| self.vertex_feature[v])
            .collect();
        self.vertex_locked = kept
            .vertices
            .iter()
            .map(|&v| self.vertex_locked[v])
            .collect();
        self.edge_feature = kept.edges.iter().map(|&e| self.edge_feature[e]).collect();
    }

    /// Whether moving vertex `v` to `to` turns one of its faces over or leaves it without
    /// area. The faces it shares with `other` do not count: they go with the collapse.
    fn move_spoils_a_face(&self, v: usize, to: &Vector3<f64>, other: usize) -> bool {
        let from = self.mesh.points[v];
        self.mesh.outgoing(v).any(|h| {
            if self.mesh.is_boundary_halfedge(h) {
                return false;
            }
            let a = self.mesh.to_vertex(h);
            let b = self.mesh.to_vertex(self.mesh.next(h));
            if a == other || b == other {
                return false;
            }
            let (pa, pb) = (self.mesh.points[a], self.mesh.points[b]);
            let before = (pa - from).cross(&(pb - from));
            let after = (pa - to).cross(&(pb - to));
            let edges_squared =
                (pa - to).norm_squared() + (pb - to).norm_squared() + (pb - pa).norm_squared();
            before.norm_squared() > 0.0
                && (before.dot(&after) <= 0.0 || after.norm() <= FLAT * edges_squared)
        })
    }

    /// Whether the two faces that the flip of edge `e` makes face the way the two faces at
    /// `e` do now, and both have an area.
    fn flip_keeps_the_faces_up(&self, e: usize) -> bool {
        let p0 = self.mesh.points[self.mesh.to_vertex(2 * e)];
        let p2 = self.mesh.points[self.mesh.to_vertex(self.mesh.next(2 * e))];
        let p1 = self.mesh.points[self.mesh.to_vertex(2 * e + 1)];
        let p3 = self.mesh.points[self.mesh.to_vertex(self.mesh.next(2 * e + 1))];
        let now = (p0 - p1).cross(&(p2 - p1)) + (p1 - p0).cross(&(p3 - p0));
        let across = (p3 - p2).norm_squared();
        let sound = |normal: Vector3<f64>, corner: Vector3<f64>| {
            let edges_squared =
                across + (corner - p2).norm_squared() + (corner - p3).norm_squared();
            normal.dot(&now) > 0.0 && normal.norm() > FLAT * edges_squared
        };
        sound((p2 - p3).cross(&(p1 - p3)), p1) && sound((p3 - p2).cross(&(p0 - p2)), p0)
    }

    /// Flips every edge whose flip brings the number of neighbours of the four vertices
    /// around it closer to six, or to four on an open boundary.
    fn flip_edges(&mut self) {
        let mut valence: Vec<i64> = (0..self.mesh.vertex_slots())
            .map(|v| self.mesh.valence(v) as i64)
            .collect();
        for _ in 0..PASSES {
            let mut done = true;
            for e in 0..self.mesh.edge_slots() {
                if self.edge_feature[e] || self.mesh.is_boundary_edge(e) {
                    continue;
                }
                let v0 = self.mesh.to_vertex(2 * e);
                let v2 = self.mesh.to_vertex(self.mesh.next(2 * e));
                let v1 = self.mesh.to_vertex(2 * e + 1);
                let v3 = self.mesh.to_vertex(self.mesh.next(2 * e + 1));
                let around = [v0, v1, v2, v3];
                if around.iter().any(|&v| self.vertex_locked[v]) {
                    continue;
                }
                let change = [-1, -1, 1, 1];
                let off = |extra: [i64; 4]| -> i64 {
                    (0..4)
                        .map(|i| {
                            let best = if self.mesh.is_boundary_vertex(around[i]) {
                                4
                            } else {
                                6
                            };
                            (valence[around[i]] + extra[i] - best).pow(2)
                        })
                        .sum()
                };
                if off([0; 4]) > off(change)
                    && self.mesh.is_flip_ok(e)
                    && self.flip_keeps_the_faces_up(e)
                {
                    self.mesh.flip(e);
                    for i in 0..4 {
                        valence[around[i]] += change[i];
                    }
                    done = false;
                }
            }
            if done {
                break;
            }
        }
    }

    /// Moves every free vertex within the surface towards where the triangles around it are
    /// most even, `steps` times, and puts the vertices back onto the surface before and
    /// after. A vertex on a crease moves along it, towards the middle of its two neighbours
    /// on the crease.
    fn tangential_smoothing(&mut self, steps: usize) {
        self.project_free_vertices();
        for _ in 0..steps {
            let free = self.free_vertices();
            let this = &*self;
            let moves: Vec<Vector3<f64>> = free
                .par_iter()
                .map(|&v| {
                    if this.vertex_feature[v] {
                        this.move_along_crease(v)
                    } else {
                        let aim = this
                            .minimizer_of_squared_areas(v)
                            .unwrap_or_else(|| this.centroid_of_faces(v));
                        let step = aim - this.mesh.points[v];
                        let n = this.normal[v];
                        step - n * step.dot(&n)
                    }
                })
                .collect();
            for (&v, step) in free.iter().zip(&moves) {
                if step.iter().all(|x| x.is_finite()) {
                    self.mesh.points[v] += step;
                }
            }
            self.update_normals();
        }
        self.project_free_vertices();
    }

    fn move_along_crease(&self, v: usize) -> Vector3<f64> {
        let p = self.mesh.points[v];
        let mut aim = Vector3::zeros();
        let mut tangent = Vector3::zeros();
        let mut weights = 0.0;
        let mut count = 0;
        for h in self.mesh.outgoing(v) {
            if !self.edge_feature[h / 2] {
                continue;
            }
            let q = self.mesh.points[self.mesh.to_vertex(h)];
            let weight = (q - p).norm() / self.target;
            weights += weight;
            aim += (p + q) * (0.5 * weight);
            let direction = (q - p).try_normalize(0.0).unwrap_or_else(Vector3::zeros);
            if count == 0 {
                tangent += direction;
            } else {
                tangent -= direction;
            }
            count += 1;
        }
        let Some(tangent) = tangent.try_normalize(0.0) else {
            return Vector3::zeros();
        };
        if count != 2 || weights.is_nan() || weights <= 0.0 {
            return Vector3::zeros();
        }
        let step = aim / weights - p;
        tangent * step.dot(&tangent)
    }

    /// The point for which the squared areas of the triangles around `v` add up to the
    /// least, each weighted by one over the length of its edge across. Nothing if there is
    /// no single such point.
    fn minimizer_of_squared_areas(&self, v: usize) -> Option<Vector3<f64>> {
        let mut a = Matrix3::zeros();
        let mut b = Vector3::zeros();
        for h in self.mesh.outgoing(v) {
            let p = self.mesh.points[self.mesh.to_vertex(h)];
            let q = self.mesh.points[self.mesh.to_vertex(self.mesh.next(h))];
            let d = q - p;
            let weight = 1.0 / d.norm();
            // The square of "cross product with d", as a matrix.
            let squared = Matrix3::new(
                d.y * d.y + d.z * d.z,
                -d.x * d.y,
                -d.x * d.z,
                -d.x * d.y,
                d.x * d.x + d.z * d.z,
                -d.y * d.z,
                -d.x * d.z,
                -d.y * d.z,
                d.x * d.x + d.y * d.y,
            );
            a += squared * weight;
            b += squared * p * weight;
        }
        let determinant = a.determinant();
        if determinant.is_nan() || determinant.abs() < 1.0e-10 {
            return None;
        }
        let x = a.try_inverse()? * b;
        x.iter().all(|c| c.is_finite()).then_some(x)
    }

    /// The centroid of the triangles around `v`, weighted by their areas.
    fn centroid_of_faces(&self, v: usize) -> Vector3<f64> {
        let p1 = self.mesh.points[v];
        let mut sum = Vector3::zeros();
        let mut weights = 0.0;
        for h in self.mesh.outgoing(v) {
            let p2 = self.mesh.points[self.mesh.to_vertex(h)];
            let p3 = self.mesh.points[self.mesh.to_vertex(self.mesh.next(h))];
            let mut area = (p2 - p1).cross(&(p3 - p1)).norm();
            if area == 0.0 {
                area = 1.0;
            }
            sum += (p1 + p2 + p3) * (area / 3.0);
            weights += area;
        }
        if weights > 0.0 {
            sum / weights
        } else {
            p1
        }
    }

    /// Flips the edge across every angle of more than [`CAP_ANGLE_DEG`].
    fn remove_caps(&mut self) {
        let threshold = CAP_ANGLE_DEG.to_radians().cos();
        for e in 0..self.mesh.edge_slots() {
            if !self.mesh.is_flip_ok(e) {
                continue;
            }
            let a = self.mesh.points[self.mesh.to_vertex(2 * e)];
            let vb = self.mesh.to_vertex(self.mesh.next(2 * e));
            let b = self.mesh.points[vb];
            let c = self.mesh.points[self.mesh.to_vertex(2 * e + 1)];
            let vd = self.mesh.to_vertex(self.mesh.next(2 * e + 1));
            let d = self.mesh.points[vd];
            let cosine = |at: Vector3<f64>| {
                let (to_a, to_c) = ((a - at).norm(), (c - at).norm());
                if to_a > 0.0 && to_c > 0.0 {
                    (a - at).dot(&(c - at)) / (to_a * to_c)
                } else {
                    1.0
                }
            };
            let (at_b, at_d) = (cosine(b), cosine(d));
            let (least, v) = if at_b < at_d { (at_b, vb) } else { (at_d, vd) };
            if least < threshold {
                // A crease that ends in a crease vertex is meant to be there.
                if self.edge_feature[e] && self.vertex_feature[v] {
                    continue;
                }
                let was = self.mesh.points[v];
                if self.edge_feature[e] {
                    self.mesh.points[v] = (a + c) * 0.5;
                }
                // The flip must not make a face without area of the cap's neighbour.
                if self.flip_keeps_the_faces_up(e) {
                    self.mesh.flip(e);
                } else {
                    self.mesh.points[v] = was;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::repair::tests::p;
    use super::super::repair::watertight_and_wound;
    use super::*;

    /// A sphere of the given radius from an octahedron, each face split `splits` times.
    pub fn sphere(radius: f64, splits: usize) -> SurfaceMesh {
        let mut vertices = vec![
            p(1.0, 0.0, 0.0),
            p(-1.0, 0.0, 0.0),
            p(0.0, 1.0, 0.0),
            p(0.0, -1.0, 0.0),
            p(0.0, 0.0, 1.0),
            p(0.0, 0.0, -1.0),
        ];
        let mut faces = vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        for _ in 0..splits {
            let mut middle = std::collections::HashMap::new();
            let mut next = Vec::with_capacity(4 * faces.len());
            for [a, b, c] in faces {
                let mut mid = |u: usize, v: usize| {
                    *middle.entry((u.min(v), u.max(v))).or_insert_with(|| {
                        vertices.push((vertices[u] + vertices[v]).normalize());
                        vertices.len() - 1
                    })
                };
                let (ab, bc, ca) = (mid(a, b), mid(b, c), mid(c, a));
                next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
            }
            faces = next;
        }
        for v in &mut vertices {
            *v *= radius;
        }
        SurfaceMesh { vertices, faces }
    }

    fn edge_lengths(mesh: &SurfaceMesh) -> Vec<f64> {
        let mut lengths = Vec::new();
        for &[a, b, c] in &mesh.faces {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if u < v {
                    lengths.push((mesh.vertices[u] - mesh.vertices[v]).norm());
                }
            }
        }
        lengths
    }

    /// The smallest angle of any face, in degrees.
    fn smallest_angle(mesh: &SurfaceMesh) -> f64 {
        let mut smallest = f64::INFINITY;
        for face in &mesh.faces {
            let corners = face.map(|v| mesh.vertices[v]);
            for k in 0..3 {
                let a = corners[(k + 1) % 3] - corners[k];
                let b = corners[(k + 2) % 3] - corners[k];
                let cosine = a.dot(&b) / (a.norm() * b.norm());
                smallest = smallest.min(cosine.clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        smallest
    }

    fn settings(target: f64, crease: Option<f64>) -> RemeshSettings {
        RemeshSettings {
            target_edge_length: target,
            iterations: 10,
            crease_angle_deg: crease,
        }
    }

    #[test]
    fn closest_point_lies_in_the_face_on_an_edge_or_at_a_corner() {
        let corners = [p(0.0, 0.0, 0.0), p(2.0, 0.0, 0.0), p(0.0, 2.0, 0.0)];
        let cases = [
            (p(0.5, 0.5, 3.0), p(0.5, 0.5, 0.0), [0.5, 0.25, 0.25]),
            (p(1.0, -1.0, 1.0), p(1.0, 0.0, 0.0), [0.5, 0.5, 0.0]),
            (p(-1.0, 1.0, 0.0), p(0.0, 1.0, 0.0), [0.5, 0.0, 0.5]),
            (p(2.0, 2.0, 0.0), p(1.0, 1.0, 0.0), [0.0, 0.5, 0.5]),
            (p(-1.0, -1.0, 0.0), p(0.0, 0.0, 0.0), [1.0, 0.0, 0.0]),
            (p(3.0, -1.0, 0.0), p(2.0, 0.0, 0.0), [0.0, 1.0, 0.0]),
            (p(-1.0, 3.0, 0.0), p(0.0, 2.0, 0.0), [0.0, 0.0, 1.0]),
        ];
        for (from, expected, weights) in cases {
            let (point, found) = closest_on_triangle(&from, &corners);
            assert!((point - expected).norm() < 1e-12, "{from:?}");
            for k in 0..3 {
                assert!((found[k] - weights[k]).abs() < 1e-12, "{from:?}");
            }
        }
    }

    #[test]
    fn sphere_gets_edges_of_the_length_asked_for_and_stays_a_sphere() {
        let mesh = sphere(10.0, 3);
        for target in [1.0, 2.5] {
            let result = remesh_uniform(&mesh, &settings(target, None)).unwrap();
            assert_eq!(watertight_and_wound(&result.faces), (true, true));
            // A sphere: vertices - edges + faces = 2.
            let edges = 3 * result.faces.len() / 2;
            assert_eq!(result.vertices.len() + result.faces.len(), edges + 2);
            let lengths = edge_lengths(&result);
            let mean = lengths.iter().sum::<f64>() / lengths.len() as f64;
            assert!(
                (mean / target - 1.0).abs() < 0.06,
                "mean {mean} for {target}"
            );
            let within = lengths
                .iter()
                .filter(|&&l| l > 0.8 * target && l < 4.0 / 3.0 * target)
                .count();
            assert!(within as f64 > 0.98 * lengths.len() as f64);
            assert!(
                smallest_angle(&result) > 25.0,
                "{}",
                smallest_angle(&result)
            );
            // Every vertex lies on the surface it came from, so close to the sphere.
            let reference = Reference::new(&mesh, vec![Vector3::zeros(); mesh.vertices.len()]);
            for v in &result.vertices {
                assert!(reference.distance(v) < 1e-9);
                assert!((v.norm() - 10.0).abs() < 0.15);
            }
        }
    }

    #[test]
    fn remeshing_is_the_same_every_time() {
        let mesh = sphere(10.0, 2);
        let first = remesh_uniform(&mesh, &settings(2.0, Some(30.0))).unwrap();
        let second = remesh_uniform(&mesh, &settings(2.0, Some(30.0))).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn open_boundary_stays_where_it_is() {
        // A flat square sheet of 4 x 4 quads.
        let n = 5;
        let mut vertices = Vec::new();
        for j in 0..n {
            for i in 0..n {
                vertices.push(p(i as f64, j as f64, 0.0));
            }
        }
        let mut faces = Vec::new();
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                let a = j * n + i;
                faces.push([a, a + 1, a + n + 1]);
                faces.push([a, a + n + 1, a + n]);
            }
        }
        let mesh = SurfaceMesh { vertices, faces };
        let result = remesh_uniform(&mesh, &settings(0.4, None)).unwrap();
        assert!(result.vertices.len() > mesh.vertices.len());
        let area: f64 = result
            .faces
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|v| result.vertices[v]);
                0.5 * (b - a).cross(&(c - a)).norm()
            })
            .sum();
        assert!((area - 16.0).abs() < 1e-9);
        assert!(
            smallest_angle(&result) > 15.0,
            "{}",
            smallest_angle(&result)
        );
        for v in &result.vertices {
            assert!(v.z.abs() < 1e-12);
            assert!(v.x > -1e-12 && v.x < 4.0 + 1e-12 && v.y > -1e-12 && v.y < 4.0 + 1e-12);
        }
        // The four corners are still there.
        for corner in [
            p(0.0, 0.0, 0.0),
            p(4.0, 0.0, 0.0),
            p(0.0, 4.0, 0.0),
            p(4.0, 4.0, 0.0),
        ] {
            assert!(result.vertices.iter().any(|v| (v - corner).norm() < 1e-12));
        }
    }

    /// A cube of the given side from the origin, each side `n` x `n` quads.
    pub fn cube(side: f64, n: usize) -> SurfaceMesh {
        let mut vertices: Vec<Vector3<f64>> = Vec::new();
        let mut index = std::collections::HashMap::new();
        let mut faces = Vec::new();
        let step = side / n as f64;
        // Each side by its corner and the two directions that span it, outward by a x b.
        let sides = [
            (p(0.0, 0.0, 0.0), Vector3::y(), Vector3::x()),
            (p(0.0, 0.0, side), Vector3::x(), Vector3::y()),
            (p(0.0, 0.0, 0.0), Vector3::x(), Vector3::z()),
            (p(0.0, side, 0.0), Vector3::z(), Vector3::x()),
            (p(0.0, 0.0, 0.0), Vector3::z(), Vector3::y()),
            (p(side, 0.0, 0.0), Vector3::y(), Vector3::z()),
        ];
        for (corner, a, b) in sides {
            let mut at = |i: usize, j: usize| {
                let point = corner + a * (i as f64 * step) + b * (j as f64 * step);
                let key = [
                    (point.x / step).round() as i64,
                    (point.y / step).round() as i64,
                    (point.z / step).round() as i64,
                ];
                *index.entry(key).or_insert_with(|| {
                    vertices.push(point);
                    vertices.len() - 1
                })
            };
            for i in 0..n {
                for j in 0..n {
                    let (q0, q1, q2, q3) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                    faces.push([q0, q1, q2]);
                    faces.push([q0, q2, q3]);
                }
            }
        }
        SurfaceMesh { vertices, faces }
    }

    fn volume(mesh: &SurfaceMesh) -> f64 {
        mesh.faces
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|v| mesh.vertices[v]);
                a.dot(&b.cross(&c)) / 6.0
            })
            .sum()
    }

    #[test]
    fn creases_keep_a_cube_a_cube() {
        let mesh = cube(4.0, 4);
        assert_eq!(watertight_and_wound(&mesh.faces), (true, true));
        assert!((volume(&mesh) - 64.0).abs() < 1e-9);
        let kept = remesh_uniform(&mesh, &settings(0.5, Some(30.0))).unwrap();
        assert_eq!(watertight_and_wound(&kept.faces), (true, true));
        assert!((volume(&kept) - 64.0).abs() < 1e-9);
        assert!(smallest_angle(&kept) > 15.0, "{}", smallest_angle(&kept));
        // Without creases the edges of the cube are cut off.
        let rounded = remesh_uniform(&mesh, &settings(0.5, None)).unwrap();
        assert_eq!(watertight_and_wound(&rounded.faces), (true, true));
        assert!(volume(&rounded) < 64.0 - 0.1);
        assert!(volume(&rounded) > 60.0);
    }

    /// Two triangles on the edge from `a` to `c`, with `b` on its left and `d` on its right.
    fn two_faces(
        a: Vector3<f64>,
        b: Vector3<f64>,
        c: Vector3<f64>,
        d: Vector3<f64>,
    ) -> SurfaceMesh {
        SurfaceMesh {
            vertices: vec![a, b, c, d],
            faces: vec![[0, 2, 1], [0, 3, 2]],
        }
    }

    #[test]
    fn flip_that_turns_a_face_over_or_flattens_one_is_not_made() {
        let flippable = |mesh: &SurfaceMesh| {
            let remesher = Remesher::new(mesh, &settings(1.0, None)).unwrap();
            let e = remesher.mesh.find_halfedge(0, 2).unwrap() / 2;
            assert!(remesher.mesh.is_flip_ok(e));
            remesher.flip_keeps_the_faces_up(e)
        };
        let (a, c) = (p(0.0, 0.0, 0.0), p(2.0, 0.0, 0.0));
        // A square on its corner: the other diagonal is as good.
        assert!(flippable(&two_faces(
            a,
            p(1.0, 1.0, 0.0),
            c,
            p(1.0, -1.0, 0.0)
        )));
        // An arrow head with its notch at `c`: the other diagonal lies outside of it.
        assert!(!flippable(&two_faces(
            a,
            p(3.0, 2.0, 0.0),
            c,
            p(3.0, -2.0, 0.0)
        )));
        // A triangle with a vertex in the middle of one side, as a split leaves it: joining
        // the two ends of that side again would be a face without area.
        assert!(!flippable(&two_faces(
            p(1.0, 1.0, 0.0),
            a,
            p(1.0, 0.0, 0.0),
            c
        )));
        // The same with that vertex a hair off the side, as rounding leaves it.
        assert!(!flippable(&two_faces(
            p(1.0, 1.0, 0.0),
            a,
            p(1.0, -1e-13, 0.0),
            c
        )));
    }

    #[test]
    fn collapse_that_turns_a_face_over_or_flattens_one_is_not_made() {
        // A square of four triangles around its centre, vertex 4.
        let mesh = SurfaceMesh {
            vertices: vec![
                p(0.0, 0.0, 0.0),
                p(2.0, 0.0, 0.0),
                p(2.0, 2.0, 0.0),
                p(0.0, 2.0, 0.0),
                p(1.0, 1.0, 0.0),
            ],
            faces: vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        };
        let remesher = Remesher::new(&mesh, &settings(1.0, None)).unwrap();
        // Within the square the centre may go anywhere.
        assert!(!remesher.move_spoils_a_face(4, &p(0.5, 1.5, 0.0), usize::MAX));
        // Outside of it the face on that side is turned over, on its rim it is flattened.
        assert!(remesher.move_spoils_a_face(4, &p(1.0, 3.0, 0.0), usize::MAX));
        assert!(remesher.move_spoils_a_face(4, &p(1.0, 2.0, 0.0), usize::MAX));
        assert!(remesher.move_spoils_a_face(4, &p(1.0, 2.0 - 1e-13, 0.0), usize::MAX));
        // Onto a corner: the two faces at that corner go with the collapse, the other two
        // stay sound.
        assert!(!remesher.move_spoils_a_face(4, &p(0.0, 0.0, 0.0), 0));
        assert!(remesher.move_spoils_a_face(4, &p(0.0, 0.0, 0.0), usize::MAX));
    }

    #[test]
    fn dense_points_on_a_line_leave_no_face_without_area() {
        // A cube whose edges carry many more vertices than its sides: creases full of
        // vertices on one line, which a careless collapse or flip joins into a face.
        let mut mesh = cube(4.0, 2);
        let mut on_edges = HalfedgeMesh::from_surface(&mesh).unwrap();
        for _ in 0..3 {
            for e in 0..on_edges.edge_slots() {
                let (a, b) = on_edges.edge_vertices(e);
                let (pa, pb) = (on_edges.points[a], on_edges.points[b]);
                let on_a_cube_edge =
                    |q: &Vector3<f64>| q.iter().filter(|&&x| x == 0.0 || x == 4.0).count() >= 2;
                let along = (pa - pb).iter().filter(|&&x| x != 0.0).count() == 1;
                if on_a_cube_edge(&pa) && on_a_cube_edge(&pb) && along {
                    on_edges.split_edge(e, (pa + pb) * 0.5);
                }
            }
        }
        mesh = on_edges.to_surface().0;
        assert!(mesh.vertices.len() > 150);
        // Turned out of the axes, so that the vertices of an edge are on one line only as
        // far as rounding goes.
        let turn = nalgebra::Rotation3::from_euler_angles(0.3, 0.5, 0.7);
        for v in &mut mesh.vertices {
            *v = turn * *v;
        }
        for target in [0.5, 1.0, 2.0] {
            let result = remesh_uniform(&mesh, &settings(target, Some(30.0))).unwrap();
            assert_eq!(watertight_and_wound(&result.faces), (true, true));
            assert!((volume(&result) - 64.0).abs() < 1e-9);
            assert!(
                smallest_angle(&result) > 1.0,
                "{target}: {}",
                smallest_angle(&result)
            );
        }
    }

    #[test]
    fn mesh_that_is_no_surface_is_refused() {
        let mut mesh = sphere(1.0, 0);
        mesh.vertices.push(p(0.0, 0.0, 3.0));
        mesh.faces.push([0, 2, 6]); // a third face at the edge 0 - 2
        let error = remesh_uniform(&mesh, &settings(0.5, None)).unwrap_err();
        assert!(error.contains("more than two faces"), "{error}");
        let error = remesh_uniform(&sphere(1.0, 0), &settings(0.0, None)).unwrap_err();
        assert!(error.contains("above 0"), "{error}");
    }
}
