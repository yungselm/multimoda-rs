//! Closing holes with flat patches: every open boundary loop gets the triangulation of its
//! own vertices that bends least against its surroundings.
//!
//! The triangulation is the minimum weight one of Barequet and Sharir, with the weight of
//! Liepa: first the largest angle between neighbouring triangles, then the area.
//!
//! P. Liepa, "Filling holes in meshes", Eurographics Symposium on Geometry Processing, 2003.

use std::collections::HashMap;

use nalgebra::Vector3;

use crate::ccta::discretizing::SurfaceMesh;

/// What a triangulation costs: how far its sharpest fold is from flat (`1 - cos` of the angle
/// between the normals of two neighbours, 0 for none and 2 for a fold back onto itself), and
/// its area. The fold counts first.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Weight {
    fold: f64,
    area: f64,
}

impl Weight {
    const NONE: Weight = Weight {
        fold: 0.0,
        area: 0.0,
    };
    const IMPOSSIBLE: Weight = Weight {
        fold: f64::INFINITY,
        area: f64::INFINITY,
    };

    fn is_less_than(&self, other: &Weight) -> bool {
        self.fold < other.fold || (self.fold == other.fold && self.area < other.area)
    }

    fn with(&self, other: &Weight) -> Weight {
        Weight {
            fold: self.fold.max(other.fold),
            area: self.area + other.area,
        }
    }
}

/// How far two unit normals are from pointing the same way. A face without area has no
/// normal (the zero vector) and counts as folded back.
fn fold_between(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    if *a == Vector3::zeros() || *b == Vector3::zeros() {
        2.0
    } else {
        1.0 - a.dot(b).clamp(-1.0, 1.0)
    }
}

/// The unit normal and the area of a triangle; the zero vector if it has no area.
fn normal_and_area(a: &Vector3<f64>, b: &Vector3<f64>, c: &Vector3<f64>) -> (Vector3<f64>, f64) {
    let cross = (b - a).cross(&(c - a));
    let length = cross.norm();
    if length > 0.0 && length.is_finite() {
        (cross / length, 0.5 * length)
    } else {
        (Vector3::zeros(), 0.0)
    }
}

/// The open boundary loops of a mesh in which every boundary vertex has one boundary edge
/// coming in and one going out (see [`super::repair::make_manifold`]). Each loop runs against
/// the faces along it, the way a patch that closes it has to run, and starts at its vertex
/// with the lowest number. Boundary edges that are no such loop are left out.
pub fn hole_loops(faces: &[[usize; 3]]) -> Vec<Vec<usize>> {
    let mut directed: HashMap<(usize, usize), usize> = HashMap::with_capacity(3 * faces.len());
    for (f, &[a, b, c]) in faces.iter().enumerate() {
        for edge in [(a, b), (b, c), (c, a)] {
            directed.insert(edge, f);
        }
    }
    // Against the face edge a -> b the loop goes b -> a.
    let mut following: HashMap<usize, usize> = HashMap::new();
    let mut tangled = false;
    for &(a, b) in directed.keys() {
        if !directed.contains_key(&(b, a)) && following.insert(b, a).is_some() {
            tangled = true;
        }
    }
    let mut starts: Vec<usize> = following.keys().copied().collect();
    starts.sort_unstable();
    let mut loops = Vec::new();
    for start in starts {
        if !following.contains_key(&start) {
            continue;
        }
        let mut ring = Vec::new();
        let mut at = start;
        let closed = loop {
            match following.remove(&at) {
                Some(next) => {
                    ring.push(at);
                    at = next;
                    if at == start {
                        break true;
                    }
                }
                None => break false,
            }
        };
        if closed && ring.len() >= 3 && !tangled {
            loops.push(ring);
        }
    }
    loops
}

/// Closes every open boundary loop of at most `max_edges` edges with a flat patch of
/// triangles between its own vertices, wound like the faces around it, and returns how many
/// loops were closed. Larger loops stay open.
///
/// The patch is the triangulation of the loop with the least fold against the faces around
/// it and within itself, and among those the one with the least area. A loop that cannot be
/// triangulated without an edge the mesh already has (two of its vertices that are
/// neighbours across the surface) is closed with a fan around a new vertex in its middle.
///
/// Expects a mesh as [`super::repair::make_manifold`] returns it.
pub fn close_holes(mesh: &mut SurfaceMesh, max_edges: usize) -> usize {
    let loops = hole_loops(&mesh.faces);
    if loops.is_empty() {
        return 0;
    }
    let mut face_at: HashMap<(usize, usize), usize> = HashMap::with_capacity(3 * mesh.faces.len());
    for (f, &[a, b, c]) in mesh.faces.iter().enumerate() {
        for edge in [(a, b), (b, c), (c, a)] {
            face_at.insert(edge, f);
        }
    }
    let mut closed = 0;
    for ring in loops {
        if ring.len() > max_edges {
            continue;
        }
        let n = ring.len();
        let points: Vec<Vector3<f64>> = ring.iter().map(|&v| mesh.vertices[v]).collect();
        // The normal of the face behind each edge of the loop, from vertex i to i + 1.
        let behind: Vec<Vector3<f64>> = (0..n)
            .map(|i| {
                let face = mesh.faces[face_at[&(ring[(i + 1) % n], ring[i])]];
                let [a, b, c] = face.map(|v| mesh.vertices[v]);
                normal_and_area(&a, &b, &c).0
            })
            .collect();
        // Two vertices of the loop that are neighbours already cannot be joined once more.
        let position: HashMap<usize, usize> =
            ring.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut taken = vec![false; n * n];
        for &(a, b) in face_at.keys() {
            if let (Some(&i), Some(&j)) = (position.get(&a), position.get(&b)) {
                taken[i * n + j] = true;
                taken[j * n + i] = true;
            }
        }
        match flattest_triangulation(&points, &behind, &taken) {
            Some(triangles) => {
                mesh.faces
                    .extend(triangles.into_iter().map(|t| t.map(|i| ring[i])));
            }
            None => {
                let middle = mesh.vertices.len();
                mesh.vertices
                    .push(points.iter().sum::<Vector3<f64>>() / n as f64);
                mesh.faces
                    .extend((0..n).map(|i| [ring[i], ring[(i + 1) % n], middle]));
            }
        }
        closed += 1;
    }
    closed
}

/// The triangulation of the polygon `points` with the least weight, as triangles of indices
/// into it that run the way the polygon does. `behind[i]` is the normal of what lies behind
/// the edge from `i` to `i + 1`, and `taken[i * n + j]` says that `i` and `j` may not be
/// joined. Nothing if no triangulation is left.
fn flattest_triangulation(
    points: &[Vector3<f64>],
    behind: &[Vector3<f64>],
    taken: &[bool],
) -> Option<Vec<[usize; 3]>> {
    let n = points.len();
    if n < 3 {
        return None;
    }
    // For the part of the polygon from i to k (i < k): the weight of its best triangulation,
    // the vertex m of the triangle (i, m, k) in it, and that triangle's normal.
    let mut weight = vec![Weight::IMPOSSIBLE; n * n];
    let mut apex = vec![usize::MAX; n * n];
    let mut normal = vec![Vector3::zeros(); n * n];
    for i in 0..n - 1 {
        weight[i * n + i + 1] = Weight::NONE;
        normal[i * n + i + 1] = behind[i];
    }
    for span in 2..n {
        for i in 0..n - span {
            let k = i + span;
            let closing = i == 0 && k == n - 1;
            // The side from i to k is a new edge, unless it is the last edge of the polygon.
            if !closing && taken[i * n + k] {
                continue;
            }
            let mut best = Weight::IMPOSSIBLE;
            let mut best_m = usize::MAX;
            let mut best_normal = Vector3::zeros();
            for m in i + 1..k {
                let left = weight[i * n + m];
                let right = weight[m * n + k];
                if left.fold.is_infinite() || right.fold.is_infinite() {
                    continue;
                }
                let (triangle_normal, area) = normal_and_area(&points[i], &points[m], &points[k]);
                let mut fold = fold_between(&triangle_normal, &normal[i * n + m])
                    .max(fold_between(&triangle_normal, &normal[m * n + k]));
                if closing {
                    fold = fold.max(fold_between(&triangle_normal, &behind[n - 1]));
                }
                let total = left.with(&right).with(&Weight { fold, area });
                if total.is_less_than(&best) {
                    best = total;
                    best_m = m;
                    best_normal = triangle_normal;
                }
            }
            weight[i * n + k] = best;
            apex[i * n + k] = best_m;
            normal[i * n + k] = best_normal;
        }
    }
    if apex[n - 1] == usize::MAX {
        return None;
    }
    let mut triangles = Vec::with_capacity(n - 2);
    let mut parts = vec![(0, n - 1)];
    while let Some((i, k)) = parts.pop() {
        if k - i < 2 {
            continue;
        }
        let m = apex[i * n + k];
        triangles.push([i, m, k]);
        parts.push((m, k));
        parts.push((i, m));
    }
    Some(triangles)
}

#[cfg(test)]
mod tests {
    use super::super::repair::tests::{p, tetrahedron};
    use super::super::repair::{is_watertight, watertight_and_wound};
    use super::*;

    /// A tube of `rings` rings of `n` vertices along z, open at both ends, facing outward.
    pub fn tube(n: usize, rings: usize, radius: f64, length: f64) -> SurfaceMesh {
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
    fn closed_mesh_has_no_hole() {
        let mut mesh = tetrahedron();
        assert!(hole_loops(&mesh.faces).is_empty());
        assert_eq!(close_holes(&mut mesh, 1000), 0);
        assert_eq!(mesh, tetrahedron());
    }

    #[test]
    fn loop_runs_against_the_faces_from_its_lowest_vertex() {
        let mut mesh = tetrahedron();
        let gone = mesh.faces.pop().unwrap();
        assert_eq!(gone, [0, 3, 2]);
        assert_eq!(hole_loops(&mesh.faces), vec![vec![0, 3, 2]]);
    }

    #[test]
    fn missing_face_is_put_back() {
        let mut mesh = tetrahedron();
        mesh.faces.pop();
        assert_eq!(close_holes(&mut mesh, 1000), 1);
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(watertight_and_wound(&mesh.faces), (true, true));
        assert!((volume(&mesh) - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn tube_ends_get_flat_caps_of_their_own_vertices() {
        let mut mesh = tube(24, 6, 2.0, 10.0);
        let n_vertices = mesh.vertices.len();
        let n_faces = mesh.faces.len();
        assert_eq!(hole_loops(&mesh.faces).len(), 2);
        assert_eq!(close_holes(&mut mesh, 1000), 2);
        assert_eq!(mesh.vertices.len(), n_vertices);
        assert_eq!(mesh.faces.len(), n_faces + 2 * 22);
        assert_eq!(watertight_and_wound(&mesh.faces), (true, true));
        // The volume of the prism over a regular polygon of 24 corners.
        let polygon = 0.5 * 24.0 * 2.0 * 2.0 * (2.0 * std::f64::consts::PI / 24.0).sin();
        assert!((volume(&mesh) - polygon * 10.0).abs() < 1e-9);
        // The caps are flat.
        for face in &mesh.faces[n_faces..] {
            let z: Vec<f64> = face.iter().map(|&v| mesh.vertices[v].z).collect();
            assert!(z[0] == z[1] && z[1] == z[2]);
        }
    }

    #[test]
    fn larger_loops_stay_open() {
        let mut mesh = tube(24, 6, 2.0, 10.0);
        let before = mesh.clone();
        assert_eq!(close_holes(&mut mesh, 23), 0);
        assert_eq!(mesh, before);
        assert_eq!(close_holes(&mut mesh, 24), 2);
        assert!(is_watertight(&mesh));
    }

    #[test]
    fn patch_bends_as_little_as_it_can() {
        // A square hole in a flat sheet with one corner lifted: of the two ways to split the
        // square, the one along the fold is flat on both sides of it.
        let points = [
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 1.0, 1.0),
            p(0.0, 1.0, 0.0),
        ];
        let up = Vector3::z();
        let lifted = normal_and_area(&points[1], &points[2], &points[3]).0;
        let behind = [up, lifted, lifted, up];
        let triangles = flattest_triangulation(&points, &behind, &[false; 16]).unwrap();
        let mut sorted: Vec<[usize; 3]> = triangles.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![[0, 1, 3], [1, 2, 3]]);
        // With that split not allowed, the other one is taken.
        let mut taken = [false; 16];
        taken[4 + 3] = true;
        taken[3 * 4 + 1] = true;
        let mut other = flattest_triangulation(&points, &behind, &taken).unwrap();
        other.sort_unstable();
        assert_eq!(other, vec![[0, 1, 2], [0, 2, 3]]);
    }

    #[test]
    fn two_vertices_that_are_neighbours_already_are_not_joined_again() {
        // A tetrahedron without the two faces at the edge 0 - 1. The hole has four edges,
        // and of its two diagonals the one from 2 to 3 is an edge of the mesh: a patch along
        // it would be the two faces that are there, once more.
        let mut mesh = tetrahedron();
        mesh.faces.retain(|f| !(f.contains(&0) && f.contains(&1)));
        assert_eq!(mesh.faces.len(), 2);
        assert_eq!(hole_loops(&mesh.faces), vec![vec![0, 2, 1, 3]]);
        assert_eq!(close_holes(&mut mesh, 1000), 1);
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(watertight_and_wound(&mesh.faces), (true, true));
        assert!((volume(&mesh) - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn polygon_with_no_free_diagonal_has_no_triangulation() {
        let points = [
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(1.0, 1.0, 0.0),
            p(0.0, 1.0, 0.0),
        ];
        let behind = [Vector3::z(); 4];
        let mut taken = [false; 16];
        for (i, j) in [(0, 2), (2, 0), (1, 3), (3, 1)] {
            taken[i * 4 + j] = true;
        }
        assert!(flattest_triangulation(&points, &behind, &taken).is_none());
        assert!(flattest_triangulation(&points[..2], &behind[..2], &[false; 4]).is_none());
    }

    #[test]
    fn sheet_gets_a_back_side() {
        // One triangle: its outline is a hole, closed by the same triangle turned over.
        let mut mesh = SurfaceMesh {
            vertices: vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(0.0, 1.0, 0.0)],
            faces: vec![[0, 1, 2]],
        };
        assert_eq!(close_holes(&mut mesh, 1000), 1);
        assert_eq!(mesh.faces, vec![[0, 1, 2], [0, 2, 1]]);
    }
}
