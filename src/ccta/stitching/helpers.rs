//! Planes, rings and the mesh layers behind a ring: the geometry the boundary conditioning
//! and the stitch share.

use crate::ccta::discretizing::SurfaceMesh;
use crate::ccta::labeled_mesh::VertexLookup;
use crate::ccta::labeling::topology::build_adjacency_map;
use crate::ccta::morphing::winding::fix_mesh_winding;
use nalgebra::{DMatrix, Vector3};
use std::collections::BTreeSet;

/// A point in space.
pub type Point = Vector3<f64>;

/// Mean of `points`, the origin for none.
pub fn mean(points: &[Point]) -> Point {
    if points.is_empty() {
        return Point::zeros();
    }
    points.iter().sum::<Point>() / points.len() as f64
}

/// The directions of largest and of smallest spread of a point cloud about its mean: the
/// first and the last right-singular vector of the centred points. Their sign is arbitrary.
pub fn principal_axes(points: &[Point]) -> (Vector3<f64>, Vector3<f64>) {
    let centroid = mean(points);
    // Three rows at least, so that there are three right-singular vectors.
    let rows = points.len().max(3);
    let mut centred = DMatrix::<f64>::zeros(rows, 3);
    for (i, p) in points.iter().enumerate() {
        let d = p - centroid;
        centred[(i, 0)] = d.x;
        centred[(i, 1)] = d.y;
        centred[(i, 2)] = d.z;
    }
    let svd = centred.svd(false, true);
    let v_t = svd.v_t.expect("the right-singular vectors were asked for");
    let mut largest = 0;
    let mut smallest = 0;
    for (i, value) in svd.singular_values.iter().enumerate() {
        if *value > svd.singular_values[largest] {
            largest = i;
        }
        if *value <= svd.singular_values[smallest] {
            smallest = i;
        }
    }
    let row = |i: usize| Vector3::new(v_t[(i, 0)], v_t[(i, 1)], v_t[(i, 2)]);
    (row(largest), row(smallest))
}

/// Project a ring of boundary points onto their best-fit plane.
///
/// Fits a plane (its normal is the direction of minimum variance) and orthogonally projects
/// every point onto it, flattening noise perpendicular to the ring.
pub fn project_to_best_fit_plane(points: &[Point]) -> Vec<Point> {
    if points.len() < 3 {
        return points.to_vec();
    }
    project_onto_plane(points, &mean(points), &plane_normal_svd(points))
}

/// Orthogonally project `points` onto the plane through `origin`.
pub fn project_onto_plane(points: &[Point], origin: &Point, normal: &Vector3<f64>) -> Vec<Point> {
    points
        .iter()
        .map(|p| p - normal * (p - origin).dot(normal))
        .collect()
}

/// Best-fit plane normal for a point cloud (minimum-variance axis). Its sign is arbitrary.
pub fn plane_normal_svd(points: &[Point]) -> Vector3<f64> {
    principal_axes(points).1
}

/// Acute angle in degrees between two planes given their normals.
pub fn angle_between_planes_deg(n1: &Vector3<f64>, n2: &Vector3<f64>) -> f64 {
    n1.dot(n2).abs().clamp(0.0, 1.0).acos().to_degrees()
}

/// `numpy.sign`: -1, 0 or 1.
fn sign(value: f64) -> f64 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        value * 0.0
    }
}

/// `numpy.median`: the middle value, the mean of the two middle ones for an even count.
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

/// Clamp wrong-side points to the IV plane, then enforce a minimum gap.
///
/// Step 1: project any point on the wrong side of the plane onto it. The right side is the
/// one the median point is on.
/// Step 2: if `overshoot` > 0, every point (including freshly clamped ones that now sit
/// exactly on the plane) that is within `overshoot` mm of the plane on the correct side is
/// pushed further away until it is exactly `overshoot` mm from the plane. This creates a
/// clean buffer zone between the aortic boundary ring and the IV ostium plane, avoiding the
/// sharp angle that would otherwise form.
pub fn clamp_to_plane(
    points: &[Point],
    plane_origin: &Point,
    plane_normal: &Vector3<f64>,
    overshoot: f64,
) -> Vec<Point> {
    if points.is_empty() {
        return Vec::new();
    }
    let dists: Vec<f64> = points
        .iter()
        .map(|p| (p - plane_origin).dot(plane_normal))
        .collect();
    let correct_sign = sign(median(&dists));

    let mut clamped: Vec<Point> = points.to_vec();
    for (p, &dist) in clamped.iter_mut().zip(&dists) {
        if sign(dist) != correct_sign && dist != 0.0 {
            *p -= plane_normal * dist;
        }
    }
    if overshoot > 0.0 {
        for p in &mut clamped {
            let signed_dist = correct_sign * (*p - plane_origin).dot(plane_normal);
            if signed_dist < overshoot {
                let deficit = overshoot - signed_dist;
                *p += plane_normal * (deficit * correct_sign);
            }
        }
    }
    clamped
}

/// Slide a plane along its normal until it clears a set of points.
///
/// The boundary plane of an anomalous ostium can cut straight through the IV ostial frame.
/// This re-orients `normal` to point along `outward` (toward the aorta), then translates the
/// plane far enough that every point in `points` sits at least `overshoot` mm behind it.
///
/// Returns the shifted origin, the outward-oriented normal, and how far the plane moved
/// (`0.0` when it already cleared the points).
pub fn shift_plane_clear_of(
    origin: &Point,
    normal: &Vector3<f64>,
    points: &[Point],
    outward: &Vector3<f64>,
    overshoot: f64,
) -> (Point, Vector3<f64>, f64) {
    let mut n = normal / normal.norm();
    if n.dot(outward) < 0.0 {
        n = -n;
    }
    let worst = points
        .iter()
        .map(|p| (p - origin).dot(&n))
        .fold(f64::NEG_INFINITY, f64::max);
    if worst <= -overshoot {
        return (*origin, n, 0.0);
    }
    let shift = worst + overshoot;
    (origin + n * shift, n, shift)
}

/// Move the mesh vertices sitting at `old_pts` to `new_pts`.
///
/// Returns the vertices that actually moved, which callers need as seeds for
/// [`enforce_layer_gap_from_plane`]. A point that is no vertex of the mesh is passed over.
pub fn write_ring_to_mesh(
    mesh: &mut SurfaceMesh,
    old_pts: &[Point],
    new_pts: &[Point],
) -> BTreeSet<usize> {
    let lookup = VertexLookup::new(mesh);
    let mut moved = BTreeSet::new();
    for (old, new) in old_pts.iter().zip(new_pts) {
        if let Some(idx) = lookup.vertex((old.x, old.y, old.z)) {
            mesh.vertices[idx] = *new;
            moved.insert(idx);
        }
    }
    moved
}

/// Push neighboring mesh rings radially away from the IV ring center.
///
/// The boundary ring was clamped toward the IV plane, which can leave second- and
/// third-layer aortic vertices sitting closer to the coronary axis than the boundary ring
/// itself, creating a visible ridge. The fix is to push those vertices outward *within* the
/// IV plane (i.e. along the aortic surface, away from the coronary center), not
/// perpendicular to it.
///
/// Ring k is displaced by `k * layer_step_mm` in the radial direction: the projection of the
/// vertex onto the IV plane, measured from the IV ring centre (`plane_origin`), gives the
/// outward direction.
pub fn enforce_layer_gap_from_plane(
    mesh: &mut SurfaceMesh,
    seed_indices: &BTreeSet<usize>,
    plane_origin: &Point,
    plane_normal: &Vector3<f64>,
    layer_step_mm: f64,
    n_rings: usize,
) {
    let adjacency = build_adjacency_map(&mesh.faces);
    let mut frontier = seed_indices.clone();
    let mut visited = seed_indices.clone();

    for ring in 1..=n_rings {
        let push_dist = ring as f64 * layer_step_mm;
        let mut next_frontier = BTreeSet::new();
        for vi in &frontier {
            for nb in adjacency.get(vi).into_iter().flatten() {
                if !visited.contains(nb) {
                    next_frontier.insert(*nb);
                }
            }
        }
        for &vi in &next_frontier {
            let p = mesh.vertices[vi];
            // The vertex on the IV plane gives its lateral position.
            let projected = p - plane_normal * (p - plane_origin).dot(plane_normal);
            // From the IV ring centre outward, within the IV plane.
            let radial = projected - plane_origin;
            let r_norm = radial.norm();
            if r_norm < 1e-10 {
                continue;
            }
            mesh.vertices[vi] = p + radial * (push_dist / r_norm);
        }
        visited.extend(next_frontier.iter().copied());
        frontier = next_frontier;
        if frontier.is_empty() {
            break;
        }
    }
}

/// Six times the signed volume the faces enclose, as `trimesh` integrates it. Only its sign
/// means something for a mesh that is not closed.
fn signed_volume6(mesh: &SurfaceMesh) -> f64 {
    mesh.faces
        .iter()
        .map(|&[a, b, c]| {
            let (a, b, c) = (mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]);
            (b - a).cross(&(c - a)).x * (a.x + b.x + c.x)
        })
        .sum()
}

/// Make the faces wind consistently and point outward, like `trimesh.Trimesh.fix_normals()`.
///
/// The faces of each connected part are flipped to wind the way its first face does (see
/// [`fix_mesh_winding`]); then all faces are reversed if the volume they enclose comes out
/// negative.
pub fn fast_fix_normals(mesh: &mut SurfaceMesh) {
    mesh.faces = fix_mesh_winding(std::mem::take(&mut mesh.faces));
    if signed_volume6(mesh) < 0.0 {
        for face in &mut mesh.faces {
            face.reverse();
        }
    }
}

/// Signed area of a polygon projected onto the plane with the given normal.
///
/// Positive = CCW when viewed from the normal direction.
pub fn signed_area_projected(pts: &[Point], normal: &Vector3<f64>) -> f64 {
    let reference = if normal.x.abs() < 0.9 {
        Vector3::new(1.0, 0.0, 0.0)
    } else {
        Vector3::new(0.0, 1.0, 0.0)
    };
    let u = normal.cross(&reference);
    let u = u / u.norm();
    let v = normal.cross(&u);
    let n = pts.len();
    let us: Vec<f64> = pts.iter().map(|p| p.dot(&u)).collect();
    let vs: Vec<f64> = pts.iter().map(|p| p.dot(&v)).collect();
    let sum: f64 = (0..n)
        .map(|i| us[i] * vs[(i + 1) % n] - us[(i + 1) % n] * vs[i])
        .sum();
    0.5 * sum
}

/// Compute a polygon's outward normal via Newell's method.
///
/// The resulting normal points in the direction from which the polygon appears CCW, so
/// `signed_area_projected(pts, &newell_normal(pts))` is always positive for any
/// non-degenerate polygon. A polygon without area gives the z axis.
pub fn newell_normal(pts: &[Point]) -> Vector3<f64> {
    let n = pts.len();
    let mut normal: Vector3<f64> = Vector3::zeros();
    for i in 0..n {
        let c = pts[i];
        let nx = pts[(i + 1) % n];
        normal.x += (c.y - nx.y) * (c.z + nx.z);
        normal.y += (c.z - nx.z) * (c.x + nx.x);
        normal.z += (c.x - nx.x) * (c.y + nx.y);
    }
    let length = normal.norm();
    if length > 1e-10 {
        normal / length
    } else {
        Vector3::new(0.0, 0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn p(x: f64, y: f64, z: f64) -> Point {
        Point::new(x, y, z)
    }

    /// Rings of `n` vertices at the given radii in the plane z = 0, joined by two faces per
    /// quad. The first ring is the open rim.
    pub(crate) fn concentric_rings(radii: &[f64], n: usize) -> SurfaceMesh {
        let mut vertices = Vec::new();
        for &r in radii {
            for i in 0..n {
                let a = i as f64 * std::f64::consts::TAU / n as f64;
                vertices.push(p(r * a.cos(), r * a.sin(), 0.0));
            }
        }
        let mut faces = Vec::new();
        for layer in 0..radii.len() - 1 {
            for i in 0..n {
                let a = layer * n + i;
                let b = layer * n + (i + 1) % n;
                faces.push([a, b, a + n]);
                faces.push([b, b + n, a + n]);
            }
        }
        SurfaceMesh { vertices, faces }
    }

    #[test]
    fn plane_normal_of_a_tilted_ring() {
        let ring: Vec<Point> = (0..12)
            .map(|i| {
                let a = i as f64 * std::f64::consts::TAU / 12.0;
                p(2.0 * a.cos(), 2.0 * a.sin(), 0.5 * 2.0 * a.cos())
            })
            .collect();
        let normal = plane_normal_svd(&ring);
        let expected = Vector3::new(-0.5, 0.0, 1.0).normalize();
        assert_relative_eq!(normal.dot(&expected).abs(), 1.0, epsilon = 1e-12);
        for q in project_to_best_fit_plane(&ring) {
            assert_relative_eq!((q - mean(&ring)).dot(&normal), 0.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn clamp_projects_the_wrong_side_and_keeps_the_gap() {
        let origin = Point::zeros();
        let normal = Vector3::z();
        let pts = [p(0.0, 0.0, 1.0), p(1.0, 0.0, 1.0), p(0.5, 0.0, -0.5)];
        let out = clamp_to_plane(&pts, &origin, &normal, 0.0);
        assert_eq!(out[2], p(0.5, 0.0, 0.0));
        assert_eq!(&out[..2], &pts[..2]);

        let pts = [p(0.0, 0.0, 3.0), p(0.0, 0.0, 0.3), p(0.0, 0.0, -0.5)];
        let out = clamp_to_plane(&pts, &origin, &normal, 1.0);
        assert_relative_eq!(out[0].z, 3.0);
        assert_relative_eq!(out[1].z, 1.0);
        assert_relative_eq!(out[2].z, 1.0);
    }

    #[test]
    fn clamp_follows_the_side_of_the_median() {
        let pts = [p(0.0, 0.0, -2.0), p(1.0, 0.0, -1.0), p(0.5, 0.0, 0.5)];
        let out = clamp_to_plane(&pts, &Point::zeros(), &Vector3::z(), 0.5);
        assert_relative_eq!(out[0].z, -2.0);
        assert_relative_eq!(out[1].z, -1.0);
        assert_relative_eq!(out[2].z, -0.5);
    }

    #[test]
    fn plane_shifts_until_the_points_are_behind() {
        let pts: Vec<Point> = [-0.5, 0.5]
            .iter()
            .flat_map(|&z| [p(0.3, 0.0, z), p(-0.3, 0.1, z)])
            .collect();
        let (origin, normal, moved) =
            shift_plane_clear_of(&Point::zeros(), &-Vector3::z(), &pts, &Vector3::z(), 0.5);
        assert_eq!(normal, Vector3::z());
        assert_relative_eq!(moved, 1.0);
        assert!(pts
            .iter()
            .all(|q| (q - origin).dot(&normal) <= -0.5 + 1e-12));
        let (_, _, again) = shift_plane_clear_of(&origin, &normal, &pts, &Vector3::z(), 0.5);
        assert_eq!(again, 0.0);
    }

    #[test]
    fn ring_is_written_where_it_was() {
        let mut mesh = concentric_rings(&[1.0, 2.0], 4);
        let old = [mesh.vertices[1], p(9.0, 9.0, 9.0), mesh.vertices[3]];
        let new = [p(0.0, 5.0, 0.0), p(1.0, 1.0, 1.0), p(0.0, -5.0, 0.0)];
        let moved = write_ring_to_mesh(&mut mesh, &old, &new);
        assert_eq!(moved, BTreeSet::from([1, 3]));
        assert_eq!(mesh.vertices[1], new[0]);
        assert_eq!(mesh.vertices[3], new[2]);
    }

    #[test]
    fn layers_are_pushed_outward_in_the_plane() {
        let mut mesh = concentric_rings(&[1.0, 2.0, 3.0], 4);
        let before = mesh.clone();
        let seeds = BTreeSet::from([0, 1, 2, 3]);
        enforce_layer_gap_from_plane(&mut mesh, &seeds, &Point::zeros(), &Vector3::z(), 0.1, 2);
        for i in 0..4 {
            assert_eq!(mesh.vertices[i], before.vertices[i]);
            assert_relative_eq!(mesh.vertices[4 + i].norm(), 2.1, epsilon = 1e-12);
            assert_relative_eq!(mesh.vertices[8 + i].norm(), 3.2, epsilon = 1e-12);
            assert_eq!(mesh.vertices[8 + i].z, 0.0);
        }
    }

    #[test]
    fn newell_normal_sees_the_ring_counter_clockwise() {
        let ring: Vec<Point> = (0..8)
            .map(|i| {
                let a = i as f64 * std::f64::consts::TAU / 8.0;
                p(a.cos(), 0.3, a.sin())
            })
            .collect();
        let normal = newell_normal(&ring);
        assert_relative_eq!(normal.y.abs(), 1.0, epsilon = 1e-12);
        assert!(signed_area_projected(&ring, &normal) > 0.0);
        assert!(signed_area_projected(&ring, &-normal) < 0.0);
        assert_eq!(newell_normal(&ring[..1]), Vector3::z());
    }

    #[test]
    fn normals_are_fixed_to_point_outward() {
        // A tetrahedron with one face flipped, then all of them.
        let vertices = vec![
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(0.0, 1.0, 0.0),
            p(0.0, 0.0, 1.0),
        ];
        let outward = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        for flipped in [vec![1], vec![0, 1, 2, 3]] {
            let mut faces = outward.clone();
            for &f in &flipped {
                faces[f].reverse();
            }
            let mut mesh = SurfaceMesh {
                vertices: vertices.clone(),
                faces,
            };
            fast_fix_normals(&mut mesh);
            assert!(signed_volume6(&mesh) > 0.0);
            for (face, expected) in mesh.faces.iter().zip(&outward) {
                let mut rotations =
                    (0..3).map(|r| [expected[r], expected[(r + 1) % 3], expected[(r + 2) % 3]]);
                assert!(rotations.any(|rotated| rotated == *face));
            }
        }
    }
}
