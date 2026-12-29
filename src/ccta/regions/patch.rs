//! Closing a hole in a vessel wall with a patch that follows the wall.

use crate::ccta::discretizing::SurfaceMesh;
use nalgebra::Vector3;

/// The point of the open polyline `line` nearest to `point`, on the first of its segments
/// that is nearest.
pub fn closest_on_polyline(point: &Vector3<f64>, line: &[Vector3<f64>]) -> Vector3<f64> {
    if line.len() == 1 {
        return line[0];
    }
    let mut nearest = (f64::INFINITY, *point);
    for segment in line.windows(2) {
        let along = segment[1] - segment[0];
        let t =
            ((point - segment[0]).dot(&along) / along.norm_squared().max(1e-24)).clamp(0.0, 1.0);
        let foot = segment[0] + t * along;
        let distance = (foot - point).norm();
        if distance < nearest.0 {
            nearest = (distance, foot);
        }
    }
    nearest.1
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let n = values.len() as f64;
    values.sum::<f64>() / n
}

/// Closes the open ring `ring` of `mesh` (vertices in walk order) with a patch on the wall of
/// the vessel with the centerline points `axis`, and returns the mesh with the patch. The
/// vertices of the patch are appended, so the first of them is `mesh.vertices.len()`.
///
/// Meant for the hole a removed side branch leaves in its parent: a flat fan would cut a chord
/// through the parent's lumen. The ring is shrunk towards its centroid in layers, and every
/// layer vertex is pushed away from the axis to the wall radius, taken from the ring's own
/// distance to the axis. Only this ring is closed. A ring of fewer than three vertices is left
/// open, the mesh comes back as it is.
pub fn fill_ring_on_vessel_wall(
    mesh: &SurfaceMesh,
    ring: &[usize],
    axis: &[Vector3<f64>],
) -> SurfaceMesh {
    let n = ring.len();
    if n < 3 {
        return mesh.clone();
    }
    let points: Vec<Vector3<f64>> = ring.iter().map(|&v| mesh.vertices[v]).collect();

    let feet: Vec<Vector3<f64>> = points
        .iter()
        .map(|p| closest_on_polyline(p, axis))
        .collect();
    let radii: Vec<f64> = points
        .iter()
        .zip(&feet)
        .map(|(p, f)| (p - f).norm())
        .collect();
    let mean_radius = mean(radii.iter().copied());
    // Where a vertex sits on the axis (an ostium as wide as its parent) the patch goes the
    // way the ring lies from the axis on average.
    let outward_sum: Vector3<f64> = (0..n)
        .map(|i| (points[i] - feet[i]) / radii[i].max(1e-12))
        .sum();
    let mean_outward = outward_sum / n as f64;
    let mean_outward = mean_outward / mean_outward.norm().max(1e-12);

    let centroid = points.iter().sum::<Vector3<f64>>() / n as f64;
    let edge = mean((0..n).map(|i| (points[(i + 1) % n] - points[i]).norm()));
    let span = mean(points.iter().map(|p| (p - centroid).norm()));
    let layers = (span / edge.max(1e-12)).round_ties_even().clamp(1.0, 30.0) as usize;

    let onto_wall = |flat: Vector3<f64>, radius: f64| -> Vector3<f64> {
        let foot = closest_on_polyline(&flat, axis);
        let out = flat - foot;
        let distance = out.norm();
        let direction = if distance > 0.25 * radius {
            out / distance.max(1e-12)
        } else {
            mean_outward
        };
        foot + radius * direction
    };

    let base = mesh.vertices.len();
    let mut vertices = mesh.vertices.clone();
    for layer in 1..layers {
        let t = 1.0 - layer as f64 / layers as f64;
        for i in 0..n {
            let flat = centroid + t * (points[i] - centroid);
            vertices.push(onto_wall(flat, t * radii[i] + (1.0 - t) * mean_radius));
        }
    }
    let center = vertices.len();
    vertices.push(onto_wall(centroid, mean_radius));

    // Vertex `i` of layer `layer`, layer 0 being the ring itself.
    let at = |layer: usize, i: usize| match layer {
        0 => ring[i % n],
        _ => base + (layer - 1) * n + i % n,
    };
    let mut patch: Vec<[usize; 3]> = Vec::with_capacity(2 * n * layers);
    for layer in 0..layers - 1 {
        for i in 0..n {
            let (a, b) = (at(layer, i), at(layer, i + 1));
            let (c, d) = (at(layer + 1, i), at(layer + 1, i + 1));
            patch.push([a, b, d]);
            patch.push([a, d, c]);
        }
    }
    for i in 0..n {
        patch.push([at(layers - 1, i), at(layers - 1, i + 1), center]);
    }

    // The patch walks the ring edge ring[0] -> ring[1]. A consistently wound mesh walks it
    // the other way in the face that is already on that edge.
    let (r0, r1) = (ring[0], ring[1]);
    let same_way = mesh
        .faces
        .iter()
        .any(|f| (0..3).any(|k| (f[k], f[(k + 1) % 3]) == (r0, r1)));
    if same_way {
        for face in &mut patch {
            face.reverse();
        }
    }

    let mut faces = mesh.faces.clone();
    faces.extend(patch);
    SurfaceMesh { vertices, faces }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::boundary::{open_boundary_edges, order_boundary_rings};
    use super::*;
    use std::collections::BTreeSet;
    use std::f64::consts::TAU;

    /// A tube of radius 2 around the z axis from z = 0 to 10, `m` vertices per ring of
    /// vertices and a ring every 0.5, open at both ends.
    pub(crate) fn tube(m: usize) -> SurfaceMesh {
        let rings = 21;
        let mut vertices = Vec::new();
        for r in 0..rings {
            for i in 0..m {
                let a = TAU * i as f64 / m as f64;
                vertices.push(Vector3::new(2.0 * a.cos(), 2.0 * a.sin(), 0.5 * r as f64));
            }
        }
        let mut faces = Vec::new();
        for r in 0..rings - 1 {
            for i in 0..m {
                let (a, b) = (r * m + i, r * m + (i + 1) % m);
                faces.push([a, b, b + m]);
                faces.push([a, b + m, a + m]);
            }
        }
        SurfaceMesh { vertices, faces }
    }

    /// The tube without the faces around a patch of its wall, and the ring of that hole.
    fn holed_tube() -> (SurfaceMesh, Vec<usize>) {
        let mut mesh = tube(24);
        let gone = |v: usize| (8..=12).contains(&(v / 24)) && (v % 24) <= 4;
        mesh.faces.retain(|f| !f.iter().any(|&v| gone(v)));
        let seeds: BTreeSet<usize> = [7 * 24 + 2].into();
        let rings = order_boundary_rings(&mesh.faces, &mesh.vertices, &seeds, None);
        assert_eq!(rings.len(), 1);
        (mesh, rings[0].clone())
    }

    fn axis() -> Vec<Vector3<f64>> {
        vec![Vector3::zeros(), Vector3::new(0.0, 0.0, 10.0)]
    }

    #[test]
    fn test_closest_point_is_clamped_to_the_polyline() {
        let line = [
            Vector3::zeros(),
            Vector3::new(4.0, 0.0, 0.0),
            Vector3::new(4.0, 4.0, 0.0),
        ];
        let closest = |x: f64, y: f64| closest_on_polyline(&Vector3::new(x, y, 1.0), &line);
        assert_eq!(closest(1.0, 2.0), Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(closest(-3.0, 0.0), Vector3::zeros());
        assert_eq!(closest(5.0, 3.0), Vector3::new(4.0, 3.0, 0.0));
        assert_eq!(closest(9.0, 9.0), Vector3::new(4.0, 4.0, 0.0));
        assert_eq!(closest_on_polyline(&Vector3::x(), &line[1..2]), line[1]);
    }

    #[test]
    fn test_patch_closes_the_ring_and_lies_on_the_wall() {
        let (mesh, ring) = holed_tube();
        let patched = fill_ring_on_vessel_wall(&mesh, &ring, &axis());

        // Only this hole is closed: the two ends of the tube stay open.
        let open = open_boundary_edges(&patched.faces);
        assert_eq!(open.len(), 48);
        assert!(open.iter().flatten().all(|v| !(24..20 * 24).contains(v)));
        assert!(patched.vertices.len() > mesh.vertices.len());
        assert_eq!(patched.vertices[..mesh.vertices.len()], mesh.vertices[..]);
        assert_eq!(patched.faces[..mesh.faces.len()], mesh.faces[..]);
        for v in &patched.vertices[mesh.vertices.len()..] {
            assert!((v.x.hypot(v.y) - 2.0).abs() < 1e-9, "{v:?} is off the wall");
        }
    }

    #[test]
    fn test_patch_is_wound_like_the_mesh_whichever_way_the_ring_runs() {
        let (mesh, ring) = holed_tube();
        let mut reversed = ring.clone();
        reversed.reverse();
        for ring in [ring, reversed] {
            let patched = fill_ring_on_vessel_wall(&mesh, &ring, &axis());
            for face in &patched.faces[mesh.faces.len()..] {
                let [a, b, c] = face.map(|v| patched.vertices[v]);
                let normal = (b - a).cross(&(c - a));
                let centre = (a + b + c) / 3.0;
                let outward = Vector3::new(centre.x, centre.y, 0.0);
                assert!(normal.dot(&outward) > 0.0, "face {face:?} points inward");
            }
        }
    }

    #[test]
    fn test_too_short_a_ring_is_left_open() {
        let (mesh, ring) = holed_tube();
        assert_eq!(fill_ring_on_vessel_wall(&mesh, &ring[..2], &axis()), mesh);
    }
}
