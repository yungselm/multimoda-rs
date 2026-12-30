//! What is done to a stitched mesh afterwards: closing holes, repairing, remeshing and
//! smoothing (`multimodars/ccta/postprocessing.py`).
//!
//! [`fill_ring_on_vessel_wall`](crate::ccta::regions::patch::fill_ring_on_vessel_wall), the
//! fourth function of that Python module, lives with the other region patches.

mod halfedge;
pub mod holes;
pub mod remesh;
pub mod repair;

use std::collections::HashSet;

use nalgebra::Vector3;

use crate::ccta::discretizing::SurfaceMesh;
use crate::ccta::morphing::fill_holes::fill_holes_fan;
use crate::report::Report;

pub use remesh::RemeshSettings;
pub use repair::{fix_normals, is_watertight};

/// Holes with more edges than this are left open by [`fix_and_remesh_stitched_mesh`].
pub const MAX_HOLE_EDGES: usize = 1000;
/// Edges where the surface bends by more than this many degrees are kept by the remeshing.
pub const CREASE_ANGLE_DEG: f64 = 30.0;
/// How often [`postprocess_stitched_mesh`] goes over the vertices when smoothing.
pub const TAUBIN_ITERATIONS: usize = 10;

/// Fill holes by fan-triangulating each boundary loop to its centroid.
///
/// One centroid vertex per loop, weighted by edge length, and fan faces wound like the faces
/// around the loop (see [`fill_holes_fan`]). Afterwards the faces are made to wind
/// consistently and closed parts to face outward ([`fix_normals`]).
pub fn manual_hole_fill(mesh: &SurfaceMesh) -> SurfaceMesh {
    let (vertices, faces) = fill_holes_fan(&mesh.vertices, &mesh.faces);
    let mut filled = SurfaceMesh { vertices, faces };
    fix_normals(&mut filled);
    filled
}

/// The lengths of the edges of `mesh`, each edge once (`trimesh.Trimesh.edges_unique_length`).
fn unique_edge_lengths(mesh: &SurfaceMesh) -> Vec<f64> {
    let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(3 * mesh.faces.len() / 2);
    let mut lengths = Vec::with_capacity(3 * mesh.faces.len() / 2);
    for &[a, b, c] in &mesh.faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if seen.insert((u.min(v), u.max(v))) {
                lengths.push((mesh.vertices[u] - mesh.vertices[v]).norm());
            }
        }
    }
    lengths
}

/// The value below which `percent` percent of `values` lie, taken between the two values
/// around that place (`numpy.percentile`). Nothing for no values.
fn percentile(values: &[f64], percent: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let place = percent / 100.0 * (sorted.len() - 1) as f64;
    let below = place.floor() as usize;
    let above = (below + 1).min(sorted.len() - 1);
    let t = place - below as f64;
    let (a, b) = (sorted[below], sorted[above]);
    // The two halves as numpy computes them, each from the nearer value.
    Some(if t >= 0.5 {
        b - (b - a) * (1.0 - t)
    } else {
        a + (b - a) * t
    })
}

/// `n` with a comma between every three digits, as Python's `{:,}` writes it.
fn with_thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

fn python_bool(value: bool) -> &'static str {
    if value {
        "True"
    } else {
        "False"
    }
}

/// One line on the state of the mesh after a step.
fn log(report: &mut dyn Report, label: &str, mesh: &SurfaceMesh) {
    report.info(&format!(
        "[{label:35}] verts={:>7}  faces={:>7}  watertight={}",
        with_thousands(mesh.vertices.len()),
        with_thousands(mesh.faces.len()),
        python_bool(is_watertight(mesh)),
    ));
}

/// The length of the diagonal of the box around the vertices that have a face.
fn bounding_box_diagonal(mesh: &SurfaceMesh) -> f64 {
    let mut low = Vector3::repeat(f64::INFINITY);
    let mut high = Vector3::repeat(f64::NEG_INFINITY);
    for &v in mesh.faces.iter().flatten() {
        low = low.inf(&mesh.vertices[v]);
        high = high.sup(&mesh.vertices[v]);
    }
    if mesh.faces.is_empty() {
        0.0
    } else {
        (high - low).norm()
    }
}

/// Fill holes and remesh a stitched mesh.
///
/// 1. Repair: at most two faces at an edge, one fan of faces at a vertex, no face twice and
///    none without area ([`repair::make_manifold`]).
/// 2. Close holes with flat patches, all holes of up to [`MAX_HOLE_EDGES`] edges
///    ([`holes::close_holes`]).
/// 3. Isotropic remesh to `target_edge_length_mm` ([`remesh::remesh_uniform`]), keeping
///    edges where the surface bends by more than [`CREASE_ANGLE_DEG`] degrees.
/// 4. Make the faces wind consistently and face outward ([`fix_normals`]), and if the mesh
///    is not watertight then, repair and close holes once more.
///
/// Without a `target_edge_length_mm` the 25th percentile of the edge lengths of `mesh` is
/// taken: the fine end of its edges, so that the resolution of the intravascular part sets
/// the target and not the coarser CCTA part. `remesh_iterations` is how often the remeshing
/// goes through its steps. What is done and the state of the mesh after each step are told
/// to `report`.
///
/// A mesh without faces, one of which no face is left after the repair, and a target that is
/// not above 0 are errors.
pub fn fix_and_remesh_stitched_mesh(
    mesh: &SurfaceMesh,
    target_edge_length_mm: Option<f64>,
    remesh_iterations: usize,
    report: &mut dyn Report,
) -> Result<SurfaceMesh, String> {
    if mesh.faces.is_empty() {
        return Err("the mesh has no faces, there is nothing to remesh".to_string());
    }
    log(report, "input", mesh);

    let target = match target_edge_length_mm {
        Some(target) => target,
        None => {
            let target =
                percentile(&unique_edge_lengths(mesh), 25.0).expect("a mesh with faces has edges");
            report.info(&format!("  auto target edge length = {target:.4} mm (P25)"));
            target
        }
    };
    if !(target > 0.0 && target.is_finite()) {
        return Err(format!(
            "the edge length to remesh to has to be above 0, got {target}"
        ));
    }

    let mut filled = repair::make_manifold(mesh);
    report.info("  non-manifold edges/vertices repaired");
    if filled.faces.is_empty() {
        return Err("no face of the mesh is left after the repair".to_string());
    }
    holes::close_holes(&mut filled, MAX_HOLE_EDGES);
    report.info("  holes closed");
    log(report, "after hole fill", &filled);

    let diagonal = bounding_box_diagonal(&filled);
    report.info(&format!(
        "  target edge={target:.4} mm  ({:.4}% of bbox diag={diagonal:.2} mm)",
        target / diagonal * 100.0
    ));
    let settings = RemeshSettings {
        target_edge_length: target,
        iterations: remesh_iterations,
        crease_angle_deg: Some(CREASE_ANGLE_DEG),
    };
    let mut remeshed = remesh::remesh_uniform(&filled, &settings)?;
    fix_normals(&mut remeshed);
    log(report, "after remesh", &remeshed);

    // A hole that was too large before may be small enough in the new edges.
    if !is_watertight(&remeshed) {
        remeshed = repair::make_manifold(&remeshed);
        holes::close_holes(&mut remeshed, MAX_HOLE_EDGES);
        fix_normals(&mut remeshed);
        log(report, "after post-remesh fix", &remeshed);
    }
    Ok(remeshed)
}

/// Smooths `mesh` without shrinking it much: each step moves every vertex towards the mean
/// of its neighbours, by `lamb` of the way in every first step and back out by `nu` of the
/// way in every second one (`trimesh.smoothing.filter_taubin` with its default operator).
///
/// The neighbours of a vertex are the vertices its faces' edges lead to from it, each as
/// often as there is such an edge. A vertex without a face stays where it is.
pub fn filter_taubin(mesh: &mut SurfaceMesh, lamb: f64, nu: f64, iterations: usize) {
    let n = mesh.vertices.len();
    // The neighbours of each vertex one after the other, in ascending order.
    let mut first = vec![0usize; n + 1];
    for &[a, b, c] in &mesh.faces {
        for v in [a, b, c] {
            first[v + 1] += 1;
        }
    }
    for v in 0..n {
        first[v + 1] += first[v];
    }
    let mut neighbours = vec![0usize; 3 * mesh.faces.len()];
    let mut filled = first.clone();
    for &[a, b, c] in &mesh.faces {
        for (from, to) in [(a, b), (b, c), (c, a)] {
            neighbours[filled[from]] = to;
            filled[from] += 1;
        }
    }
    for v in 0..n {
        neighbours[first[v]..first[v + 1]].sort_unstable();
    }

    for step in 0..iterations {
        let moved: Vec<Vector3<f64>> = (0..n)
            .map(|v| {
                let of_vertex = &neighbours[first[v]..first[v + 1]];
                if of_vertex.is_empty() {
                    return mesh.vertices[v];
                }
                let weight = 1.0 / of_vertex.len() as f64;
                let mean: Vector3<f64> = of_vertex.iter().map(|&w| mesh.vertices[w] * weight).sum();
                let towards = mean - mesh.vertices[v];
                if step % 2 == 0 {
                    mesh.vertices[v] + towards * lamb
                } else {
                    mesh.vertices[v] - towards * nu
                }
            })
            .collect();
        mesh.vertices = moved;
    }
}

/// Remesh and smooth a stitched mesh: [`fix_and_remesh_stitched_mesh`], then
/// [`filter_taubin`] with `lamb`, `nu` and [`TAUBIN_ITERATIONS`] steps.
pub fn postprocess_stitched_mesh(
    mesh: &SurfaceMesh,
    target_edge_length_mm: Option<f64>,
    remesh_iterations: usize,
    lamb: f64,
    nu: f64,
    report: &mut dyn Report,
) -> Result<SurfaceMesh, String> {
    let mut result =
        fix_and_remesh_stitched_mesh(mesh, target_edge_length_mm, remesh_iterations, report)?;
    filter_taubin(&mut result, lamb, nu, TAUBIN_ITERATIONS);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::repair::tests::{p, tetrahedron};
    use super::repair::watertight_and_wound;
    use super::*;
    use crate::report::Collected;

    fn volume(mesh: &SurfaceMesh) -> f64 {
        mesh.faces
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|v| mesh.vertices[v]);
                a.dot(&b.cross(&c)) / 6.0
            })
            .sum()
    }

    /// A tube along z, open at both ends, facing outward.
    fn tube(n: usize, rings: usize, radius: f64, length: f64) -> SurfaceMesh {
        let mut vertices = Vec::new();
        for r in 0..rings {
            let z = length * r as f64 / (rings - 1) as f64;
            for i in 0..n {
                let angle = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                vertices.push(p(radius * angle.cos(), radius * angle.sin(), z));
            }
        }
        let mut faces = Vec::new();
        for r in 0..rings - 1 {
            for i in 0..n {
                let j = (i + 1) % n;
                let (a, b, c, d) = (r * n + i, r * n + j, (r + 1) * n + i, (r + 1) * n + j);
                faces.push([a, b, d]);
                faces.push([a, d, c]);
            }
        }
        SurfaceMesh { vertices, faces }
    }

    #[test]
    fn percentile_is_the_one_of_numpy() {
        // numpy.percentile([1, 2, 4, 8, 16], q) for q = 0, 25, 40, 50, 90, 100.
        let values = [8.0, 1.0, 16.0, 2.0, 4.0];
        let expected = [
            (0.0, 1.0),
            (25.0, 2.0),
            (40.0, 3.2),
            (50.0, 4.0),
            (90.0, 12.8),
            (100.0, 16.0),
        ];
        for (percent, value) in expected {
            let found = percentile(&values, percent).unwrap();
            assert!((found - value).abs() < 1e-12, "{percent}: {found}");
        }
        assert_eq!(percentile(&[3.0], 25.0), Some(3.0));
        assert_eq!(percentile(&[], 25.0), None);
    }

    #[test]
    fn numbers_are_written_as_python_writes_them() {
        assert_eq!(with_thousands(0), "0");
        assert_eq!(with_thousands(999), "999");
        assert_eq!(with_thousands(1000), "1,000");
        assert_eq!(with_thousands(26673), "26,673");
        assert_eq!(with_thousands(1234567), "1,234,567");
    }

    #[test]
    fn each_edge_is_measured_once() {
        let lengths = unique_edge_lengths(&tetrahedron());
        assert_eq!(lengths.len(), 6);
        let unit = lengths.iter().filter(|&&l| (l - 1.0).abs() < 1e-12).count();
        assert_eq!(unit, 3);
    }

    #[test]
    fn hole_is_filled_around_a_middle_vertex_and_the_mesh_turned_outward() {
        let mut mesh = tetrahedron();
        mesh.faces.pop();
        for face in &mut mesh.faces {
            face.reverse();
        }
        let filled = manual_hole_fill(&mesh);
        assert_eq!(filled.vertices.len(), 5);
        assert_eq!(filled.faces.len(), 6);
        assert_eq!(watertight_and_wound(&filled.faces), (true, true));
        assert!((volume(&filled) - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn taubin_steps_are_those_of_trimesh() {
        // trimesh.smoothing.filter_taubin(tetrahedron, lamb=0.5, nu=0.5, iterations=3).
        let mut mesh = tetrahedron();
        filter_taubin(&mut mesh, 0.5, 0.5, 3);
        let (low, high) = (11.0 / 54.0, 7.0 / 18.0);
        let expected = [
            p(low, low, low),
            p(high, low, low),
            p(low, high, low),
            p(low, low, high),
        ];
        for (found, wanted) in mesh.vertices.iter().zip(expected) {
            assert!((found - wanted).norm() < 1e-12, "{found:?}");
        }
        // A vertex without a face is left alone.
        let mut loose = tetrahedron();
        loose.vertices.push(p(7.0, 7.0, 7.0));
        filter_taubin(&mut loose, 0.5, 0.5, 4);
        assert_eq!(loose.vertices[4], p(7.0, 7.0, 7.0));
    }

    #[test]
    fn open_tube_comes_back_closed_and_evenly_meshed() {
        let mesh = tube(24, 11, 2.0, 10.0);
        let mut report = Collected::default();
        let result = fix_and_remesh_stitched_mesh(&mesh, Some(0.5), 10, &mut report).unwrap();
        assert_eq!(watertight_and_wound(&result.faces), (true, true));
        // The cylinder under a polygon of 24 corners, less what the remeshing cuts off the
        // rims of the caps where it does not keep them.
        let polygon = 0.5 * 24.0 * 2.0 * 2.0 * (2.0 * std::f64::consts::PI / 24.0).sin();
        let volume = volume(&result);
        assert!(volume > 0.0);
        assert!((volume / (polygon * 10.0) - 1.0).abs() < 0.01, "{volume}");
        let lengths = unique_edge_lengths(&result);
        let mean = lengths.iter().sum::<f64>() / lengths.len() as f64;
        assert!((mean / 0.5 - 1.0).abs() < 0.2, "{mean}");
        assert_eq!(
            report.infos,
            vec![
                "[input                              ] verts=    264  faces=    480  watertight=False"
                    .to_string(),
                "  non-manifold edges/vertices repaired".to_string(),
                "  holes closed".to_string(),
                "[after hole fill                    ] verts=    264  faces=    524  watertight=True"
                    .to_string(),
                "  target edge=0.5000 mm  (4.3519% of bbox diag=11.49 mm)".to_string(),
                format!(
                    "[after remesh                       ] verts={:>7}  faces={:>7}  watertight=True",
                    with_thousands(result.vertices.len()),
                    with_thousands(result.faces.len())
                ),
            ]
        );
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn target_is_the_lower_quartile_of_the_edges_if_none_is_given() {
        let mesh = tube(24, 11, 2.0, 10.0);
        let mut report = Collected::default();
        fix_and_remesh_stitched_mesh(&mesh, None, 1, &mut report).unwrap();
        // The edges around the tube are the shortest: 2 * 2 * sin(pi / 24).
        let around = 4.0 * (std::f64::consts::PI / 24.0).sin();
        assert_eq!(
            report.infos[1],
            format!("  auto target edge length = {around:.4} mm (P25)")
        );
    }

    #[test]
    fn smoothing_follows_the_remeshing() {
        let mesh = tube(24, 11, 2.0, 10.0);
        let mut report = Collected::default();
        let plain = fix_and_remesh_stitched_mesh(&mesh, Some(0.5), 5, &mut report).unwrap();
        let smooth = postprocess_stitched_mesh(&mesh, Some(0.5), 5, 0.5, 0.5, &mut report).unwrap();
        assert_eq!(smooth.faces, plain.faces);
        assert_ne!(smooth.vertices, plain.vertices);
        let mut expected = plain.clone();
        filter_taubin(&mut expected, 0.5, 0.5, TAUBIN_ITERATIONS);
        assert_eq!(smooth, expected);
    }

    #[test]
    fn what_cannot_be_remeshed_is_said() {
        let mut report = Collected::default();
        let empty = SurfaceMesh {
            vertices: vec![p(0.0, 0.0, 0.0)],
            faces: vec![],
        };
        let error = fix_and_remesh_stitched_mesh(&empty, None, 10, &mut report).unwrap_err();
        assert!(error.contains("no faces"), "{error}");
        let error =
            fix_and_remesh_stitched_mesh(&tetrahedron(), Some(0.0), 10, &mut report).unwrap_err();
        assert!(error.contains("above 0"), "{error}");
        let flat = SurfaceMesh {
            vertices: vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(2.0, 0.0, 0.0)],
            faces: vec![[0, 1, 2]],
        };
        let error = fix_and_remesh_stitched_mesh(&flat, Some(0.5), 10, &mut report).unwrap_err();
        assert!(error.contains("after the repair"), "{error}");
    }
}
