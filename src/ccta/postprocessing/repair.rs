//! Making a triangle mesh a surface again: at most two faces at an edge, wound the same way,
//! and one fan of faces at every vertex. Holes can only be closed and edges only be split,
//! collapsed and flipped on such a mesh.

use std::collections::{HashMap, HashSet, VecDeque};

use nalgebra::Vector3;

use crate::ccta::discretizing::{coord_key, SurfaceMesh};
use crate::ccta::morphing::winding::fix_mesh_winding;

/// An edge by its two vertices, the smaller first.
fn edge_key(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// Twice the area of a face.
fn double_area(vertices: &[Vector3<f64>], face: &[usize; 3]) -> f64 {
    let [a, b, c] = face.map(|v| vertices[v]);
    (b - a).cross(&(c - a)).norm()
}

/// The surface of `mesh`, repaired:
///
/// 1. vertices with the same coordinates become one;
/// 2. faces without area and faces that are there twice go;
/// 3. where more than two faces meet at an edge, the smallest of them go until two are left;
/// 4. the faces of each connected part are wound the same way, and where that cannot be
///    done (a strip with a half twist) the smaller face of a pair that disagrees goes;
/// 5. a vertex where two fans of faces touch becomes one vertex per fan;
/// 6. vertices without a face go.
///
/// Which way a part winds is that of its first face: use [`fix_normals`] to turn closed parts
/// outward.
pub fn make_manifold(mesh: &SurfaceMesh) -> SurfaceMesh {
    let (mut vertices, mut faces) = merged_vertices(mesh);
    faces = without_null_and_double_faces(&vertices, faces);
    loop {
        faces = without_faces_at_crowded_edges(&vertices, faces);
        let (wound, disagreeing) = wound_alike(&vertices, faces);
        faces = wound;
        if disagreeing.is_empty() {
            break;
        }
        let gone: HashSet<usize> = disagreeing.into_iter().collect();
        faces = faces
            .into_iter()
            .enumerate()
            .filter(|(f, _)| !gone.contains(f))
            .map(|(_, face)| face)
            .collect();
    }
    one_fan_per_vertex(&mut vertices, &mut faces);
    without_unused_vertices(&vertices, &faces)
}

/// Step 1 of [`make_manifold`]: the first of the vertices at a position stands for all.
fn merged_vertices(mesh: &SurfaceMesh) -> (Vec<Vector3<f64>>, Vec<[usize; 3]>) {
    let mut first: HashMap<[u64; 3], usize> = HashMap::with_capacity(mesh.vertices.len());
    let mut vertices = Vec::with_capacity(mesh.vertices.len());
    let renamed: Vec<usize> = mesh
        .vertices
        .iter()
        .map(|p| {
            *first.entry(coord_key(p.x, p.y, p.z)).or_insert_with(|| {
                vertices.push(*p);
                vertices.len() - 1
            })
        })
        .collect();
    let faces = mesh.faces.iter().map(|f| f.map(|v| renamed[v])).collect();
    (vertices, faces)
}

/// Step 2 of [`make_manifold`].
fn without_null_and_double_faces(
    vertices: &[Vector3<f64>],
    faces: Vec<[usize; 3]>,
) -> Vec<[usize; 3]> {
    let mut seen: HashSet<[usize; 3]> = HashSet::with_capacity(faces.len());
    faces
        .into_iter()
        .filter(|face| {
            let area = double_area(vertices, face);
            if !(area > 0.0 && area.is_finite()) {
                return false;
            }
            let mut sorted = *face;
            sorted.sort_unstable();
            seen.insert(sorted)
        })
        .collect()
}

/// How many faces each edge has.
fn edge_face_counts(faces: &[[usize; 3]]) -> HashMap<(usize, usize), usize> {
    let mut counts = HashMap::with_capacity(3 * faces.len() / 2);
    for &[a, b, c] in faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *counts.entry(edge_key(u, v)).or_insert(0) += 1;
        }
    }
    counts
}

/// Step 3 of [`make_manifold`]: of the faces at an edge with more than two, the smallest go
/// first, each only while one of its edges still has more than two.
fn without_faces_at_crowded_edges(
    vertices: &[Vector3<f64>],
    faces: Vec<[usize; 3]>,
) -> Vec<[usize; 3]> {
    let mut counts = edge_face_counts(&faces);
    let edges = |face: &[usize; 3]| {
        let [a, b, c] = *face;
        [edge_key(a, b), edge_key(b, c), edge_key(c, a)]
    };
    let mut candidates: Vec<(f64, usize)> = faces
        .iter()
        .enumerate()
        .filter(|(_, face)| edges(face).iter().any(|e| counts[e] > 2))
        .map(|(f, face)| (double_area(vertices, face), f))
        .collect();
    if candidates.is_empty() {
        return faces;
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut gone = vec![false; faces.len()];
    for (_, f) in candidates {
        let of_face = edges(&faces[f]);
        if of_face.iter().any(|e| counts[e] > 2) {
            gone[f] = true;
            for e in of_face {
                *counts.get_mut(&e).expect("an edge of a counted face") -= 1;
            }
        }
    }
    faces
        .into_iter()
        .enumerate()
        .filter(|&(f, _)| !gone[f])
        .map(|(_, face)| face)
        .collect()
}

/// Step 4 of [`make_manifold`]: the faces, each connected part wound as its first face, and
/// the faces to take out because their part cannot be wound one way: of two neighbours that
/// still run along their edge in the same direction, the smaller one.
///
/// Expects at most two faces at an edge.
fn wound_alike(
    vertices: &[Vector3<f64>],
    mut faces: Vec<[usize; 3]>,
) -> (Vec<[usize; 3]>, Vec<usize>) {
    // The face on the other side of each edge of each face, and whether the two run along it
    // in the same direction.
    let mut across: Vec<[Option<(usize, bool)>; 3]> = vec![[None; 3]; faces.len()];
    let mut open: HashMap<(usize, usize), (usize, usize, bool)> =
        HashMap::with_capacity(3 * faces.len() / 2);
    for (f, &[a, b, c]) in faces.iter().enumerate() {
        for (k, (u, v)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            let forward = u < v;
            match open.remove(&edge_key(u, v)) {
                Some((g, j, other_forward)) => {
                    let same = forward == other_forward;
                    across[f][k] = Some((g, same));
                    across[g][j] = Some((f, same));
                }
                None => {
                    open.insert(edge_key(u, v), (f, k, forward));
                }
            }
        }
    }

    let mut turned: Vec<Option<bool>> = vec![None; faces.len()];
    let mut disagreeing = Vec::new();
    for start in 0..faces.len() {
        if turned[start].is_some() {
            continue;
        }
        turned[start] = Some(false);
        let mut queue = VecDeque::from([start]);
        while let Some(f) = queue.pop_front() {
            let own = turned[f].expect("a queued face has its winding");
            for (g, same) in across[f].into_iter().flatten() {
                // Two faces that run along their edge the same way must be turned unlike.
                let wanted = own ^ same;
                match turned[g] {
                    None => {
                        turned[g] = Some(wanted);
                        queue.push_back(g);
                    }
                    Some(is) if is != wanted => {
                        let smaller = if double_area(vertices, &faces[g])
                            < double_area(vertices, &faces[f])
                        {
                            g
                        } else {
                            f
                        };
                        disagreeing.push(smaller);
                    }
                    Some(_) => {}
                }
            }
        }
    }
    for (face, turn) in faces.iter_mut().zip(&turned) {
        if *turn == Some(true) {
            face.reverse();
        }
    }
    disagreeing.sort_unstable();
    disagreeing.dedup();
    (faces, disagreeing)
}

/// Step 5 of [`make_manifold`]: where the faces at a vertex are more than one fan (faces
/// joined by an edge at that vertex), every fan after the first gets a vertex of its own at
/// the same position, appended to `vertices`.
///
/// Expects at most two faces at an edge.
fn one_fan_per_vertex(vertices: &mut Vec<Vector3<f64>>, faces: &mut [[usize; 3]]) {
    // The corners at each vertex, as (face, corner).
    let mut first = vec![0usize; vertices.len() + 1];
    for face in faces.iter() {
        for &v in face {
            first[v + 1] += 1;
        }
    }
    for v in 0..vertices.len() {
        first[v + 1] += first[v];
    }
    let mut corners = vec![(0usize, 0usize); 3 * faces.len()];
    let mut filled = first.clone();
    for (f, face) in faces.iter().enumerate() {
        for (k, &v) in face.iter().enumerate() {
            corners[filled[v]] = (f, k);
            filled[v] += 1;
        }
    }

    let n_original = vertices.len();
    for v in 0..n_original {
        let at_vertex = &corners[first[v]..first[v + 1]];
        if at_vertex.len() < 2 {
            continue;
        }
        // Fans: faces that share an edge at this vertex belong together.
        let mut fan: Vec<usize> = (0..at_vertex.len()).collect();
        fn root(fan: &mut [usize], mut i: usize) -> usize {
            while fan[i] != i {
                fan[i] = fan[fan[i]];
                i = fan[i];
            }
            i
        }
        let mut by_neighbour: HashMap<usize, usize> = HashMap::with_capacity(2 * at_vertex.len());
        for (i, &(f, k)) in at_vertex.iter().enumerate() {
            for other in [faces[f][(k + 1) % 3], faces[f][(k + 2) % 3]] {
                match by_neighbour.get(&other) {
                    Some(&j) => {
                        let (a, b) = (root(&mut fan, i), root(&mut fan, j));
                        // The fan keeps the number of its first face.
                        fan[a.max(b)] = a.min(b);
                    }
                    None => {
                        by_neighbour.insert(other, i);
                    }
                }
            }
        }
        let mut vertex_of_fan: HashMap<usize, usize> = HashMap::new();
        for (i, &(f, k)) in at_vertex.iter().enumerate() {
            let r = root(&mut fan, i);
            let vertex = if r == root(&mut fan, 0) {
                v
            } else {
                *vertex_of_fan.entry(r).or_insert_with(|| {
                    vertices.push(vertices[v]);
                    vertices.len() - 1
                })
            };
            faces[f][k] = vertex;
        }
    }
}

/// Step 6 of [`make_manifold`].
fn without_unused_vertices(vertices: &[Vector3<f64>], faces: &[[usize; 3]]) -> SurfaceMesh {
    let mut used = vec![false; vertices.len()];
    for face in faces {
        for &v in face {
            used[v] = true;
        }
    }
    let mut renamed = vec![usize::MAX; vertices.len()];
    let mut kept = Vec::with_capacity(vertices.len());
    for (v, point) in vertices.iter().enumerate() {
        if used[v] {
            renamed[v] = kept.len();
            kept.push(*point);
        }
    }
    SurfaceMesh {
        vertices: kept,
        faces: faces.iter().map(|f| f.map(|v| renamed[v])).collect(),
    }
}

// ---- what trimesh says about a mesh, and its fix_normals ----------------------------------

/// Whether every edge of `faces` belongs to exactly two faces, and whether every two faces
/// that share an edge run along it in opposite directions (`trimesh.graph.is_watertight`).
pub fn watertight_and_wound<'a>(faces: impl IntoIterator<Item = &'a [usize; 3]>) -> (bool, bool) {
    let mut directions: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let mut n_edges = 0usize;
    for &[a, b, c] in faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            n_edges += 1;
            let entry = directions.entry(edge_key(u, v)).or_insert((0, 0));
            if u < v {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    let pairs = directions
        .values()
        .filter(|&&(forward, backward)| forward + backward == 2)
        .count();
    let wound = directions
        .values()
        .all(|&(forward, backward)| forward + backward != 2 || forward == 1);
    (2 * pairs == n_edges, wound)
}

/// Whether every edge of the mesh belongs to exactly two faces
/// (`trimesh.Trimesh.is_watertight`). A mesh without faces is not.
pub fn is_watertight(mesh: &SurfaceMesh) -> bool {
    !mesh.faces.is_empty() && watertight_and_wound(&mesh.faces).0
}

/// Six times the volume the faces enclose, negative if they face inward.
fn signed_volume6<'a>(
    vertices: &[Vector3<f64>],
    faces: impl IntoIterator<Item = &'a [usize; 3]>,
) -> f64 {
    faces
        .into_iter()
        .map(|face| {
            let [a, b, c] = face.map(|v| vertices[v]);
            a.dot(&b.cross(&c))
        })
        .sum()
}

/// How many parts the vertices fall into when joined along the edges
/// (`trimesh.Trimesh.body_count`). A vertex without a face is a part of its own.
fn body_count(mesh: &SurfaceMesh) -> usize {
    let mut part: Vec<usize> = (0..mesh.vertices.len()).collect();
    fn root(part: &mut [usize], mut i: usize) -> usize {
        while part[i] != i {
            part[i] = part[part[i]];
            i = part[i];
        }
        i
    }
    let mut count = mesh.vertices.len();
    for &[a, b, c] in &mesh.faces {
        for (u, v) in [(a, b), (b, c)] {
            let (ru, rv) = (root(&mut part, u), root(&mut part, v));
            if ru != rv {
                part[ru] = rv;
                count -= 1;
            }
        }
    }
    count
}

/// The faces in groups joined across edges that have exactly two faces
/// (`trimesh.graph.connected_components` of `face_adjacency`). A face without such an edge
/// is in no group.
fn face_groups(faces: &[[usize; 3]]) -> Vec<Vec<usize>> {
    let mut at_edge: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (f, &[a, b, c]) in faces.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            at_edge.entry(edge_key(u, v)).or_default().push(f);
        }
    }
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); faces.len()];
    for pair in at_edge.values().filter(|at| at.len() == 2) {
        // A face with the same edge twice is no neighbour of itself.
        if pair[0] != pair[1] {
            neighbours[pair[0]].push(pair[1]);
            neighbours[pair[1]].push(pair[0]);
        }
    }
    let mut seen = vec![false; faces.len()];
    let mut groups = Vec::new();
    for start in 0..faces.len() {
        if seen[start] || neighbours[start].is_empty() {
            continue;
        }
        seen[start] = true;
        let mut group = vec![start];
        let mut at = 0;
        while at < group.len() {
            for &g in &neighbours[group[at]] {
                if !seen[g] {
                    seen[g] = true;
                    group.push(g);
                }
            }
            at += 1;
        }
        groups.push(group);
    }
    groups
}

/// Makes the faces wind consistently and closed parts face outward
/// (`trimesh.Trimesh.fix_normals()`).
///
/// The faces of each connected part are turned to wind as its first face does. Then, if the
/// vertices are one connected part, all faces are reversed if the mesh is watertight and the
/// volume it encloses comes out negative. Otherwise every group of at least four faces that
/// is watertight and wound consistently by itself is reversed if its own volume is negative.
/// An open part keeps the winding of its first face.
pub fn fix_normals(mesh: &mut SurfaceMesh) {
    let multibody = body_count(mesh) > 1;
    mesh.faces = fix_mesh_winding(std::mem::take(&mut mesh.faces));
    if !multibody {
        if is_watertight(mesh) && signed_volume6(&mesh.vertices, &mesh.faces) < 0.0 {
            for face in &mut mesh.faces {
                face.reverse();
            }
        }
        return;
    }
    for group in face_groups(&mesh.faces) {
        if group.len() < 4 {
            continue;
        }
        let of_group = || group.iter().map(|&f| &mesh.faces[f]);
        let (tight, wound) = watertight_and_wound(of_group());
        if tight && wound && signed_volume6(&mesh.vertices, of_group()) < 0.0 {
            for &f in &group {
                mesh.faces[f].reverse();
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn p(x: f64, y: f64, z: f64) -> Vector3<f64> {
        Vector3::new(x, y, z)
    }

    /// A tetrahedron that faces outward.
    pub fn tetrahedron() -> SurfaceMesh {
        SurfaceMesh {
            vertices: vec![
                p(0.0, 0.0, 0.0),
                p(1.0, 0.0, 0.0),
                p(0.0, 1.0, 0.0),
                p(0.0, 0.0, 1.0),
            ],
            faces: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
        }
    }

    /// `mesh` and a copy of it moved by `by`, as one mesh.
    pub fn with_copy(mesh: &SurfaceMesh, by: Vector3<f64>) -> SurfaceMesh {
        let n = mesh.vertices.len();
        let mut both = mesh.clone();
        both.vertices.extend(mesh.vertices.iter().map(|v| v + by));
        both.faces
            .extend(mesh.faces.iter().map(|f| f.map(|v| v + n)));
        both
    }

    fn volume(mesh: &SurfaceMesh) -> f64 {
        signed_volume6(&mesh.vertices, &mesh.faces) / 6.0
    }

    #[test]
    fn sound_mesh_comes_back_as_it_is() {
        let mesh = tetrahedron();
        assert_eq!(make_manifold(&mesh), mesh);
    }

    #[test]
    fn vertices_at_one_position_become_one() {
        // Every face with corners of its own, as a file of loose triangles has them.
        let closed = tetrahedron();
        let soup = SurfaceMesh {
            vertices: closed
                .faces
                .iter()
                .flat_map(|f| f.map(|v| closed.vertices[v]))
                .collect(),
            faces: (0..4).map(|f| [3 * f, 3 * f + 1, 3 * f + 2]).collect(),
        };
        assert!(!is_watertight(&soup));
        let repaired = make_manifold(&soup);
        assert_eq!(repaired.vertices.len(), 4);
        assert_eq!(repaired.faces.len(), 4);
        assert!(is_watertight(&repaired));
    }

    #[test]
    fn faces_without_area_and_double_faces_go() {
        let mut mesh = tetrahedron();
        mesh.vertices.push(p(0.5, 0.0, 0.0));
        mesh.faces.push([0, 1, 4]); // three points on one line
        mesh.faces.push([1, 0, 2]); // the first face again, turned over
        mesh.faces.push([2, 2, 3]);
        let repaired = make_manifold(&mesh);
        assert_eq!(repaired, tetrahedron());
    }

    #[test]
    fn smallest_faces_at_a_crowded_edge_go() {
        // A small fin on an edge of the tetrahedron: three faces at that edge.
        let mut mesh = tetrahedron();
        mesh.vertices.push(p(0.5, -0.1, -0.1));
        mesh.faces.push([0, 1, 4]);
        let repaired = make_manifold(&mesh);
        assert_eq!(repaired, tetrahedron());
    }

    #[test]
    fn faces_are_wound_as_the_first_of_their_part() {
        let mut mesh = tetrahedron();
        mesh.faces[2].reverse();
        mesh.faces[3].reverse();
        let repaired = make_manifold(&mesh);
        assert_eq!(repaired, tetrahedron());
        assert!(watertight_and_wound(&repaired.faces).1);
    }

    #[test]
    fn strip_with_a_half_twist_is_cut_open() {
        // A Moebius strip of five quads: around it the faces cannot all wind one way.
        let n = 5;
        let mut vertices = Vec::new();
        for i in 0..n {
            let angle = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            let half = angle / 2.0;
            for side in [-0.3, 0.3] {
                let r = 1.0 + side * half.cos();
                vertices.push(p(r * angle.cos(), r * angle.sin(), side * half.sin()));
            }
        }
        let mut faces = Vec::new();
        for i in 0..n {
            let (a, b) = (2 * i, 2 * i + 1);
            // The last quad joins the first with its two sides swapped.
            let (c, d) = if i + 1 < n {
                (2 * i + 2, 2 * i + 3)
            } else {
                (1, 0)
            };
            faces.push([a, c, b]);
            faces.push([b, c, d]);
        }
        let mesh = SurfaceMesh { vertices, faces };
        assert!(!watertight_and_wound(&make_manifold(&mesh).faces).0);
        let repaired = make_manifold(&mesh);
        assert!(repaired.faces.len() < mesh.faces.len());
        assert!(repaired.faces.len() >= mesh.faces.len() - 2);
        assert!(watertight_and_wound(&repaired.faces).1);
        assert!(
            crate::ccta::postprocessing::halfedge::HalfedgeMesh::from_surface(&repaired).is_ok()
        );
    }

    #[test]
    fn vertex_shared_by_two_fans_becomes_two() {
        // Two tetrahedra that touch in one corner: a corner of the second is put at the
        // origin, where the first has one.
        let mut both = with_copy(&tetrahedron(), p(-1.0, -1.0, -1.0));
        both.vertices[5] = p(0.0, 0.0, 0.0);
        let repaired = make_manifold(&both);
        // Merged into one vertex first, then split into one per fan.
        assert_eq!(repaired.vertices.len(), 8);
        assert_eq!(repaired.faces.len(), 8);
        assert!(
            crate::ccta::postprocessing::halfedge::HalfedgeMesh::from_surface(&repaired).is_ok()
        );
        let at_origin = repaired.vertices.iter().filter(|v| v.norm() == 0.0).count();
        assert_eq!(at_origin, 2);
    }

    #[test]
    fn vertices_without_a_face_go() {
        let mut mesh = tetrahedron();
        mesh.vertices.insert(0, p(9.0, 9.0, 9.0));
        for face in &mut mesh.faces {
            *face = face.map(|v| v + 1);
        }
        assert_eq!(make_manifold(&mesh), tetrahedron());
    }

    #[test]
    fn watertight_and_wound_are_told_apart() {
        let closed = tetrahedron();
        assert_eq!(watertight_and_wound(&closed.faces), (true, true));
        let mut turned = closed.clone();
        turned.faces[0].reverse();
        assert_eq!(watertight_and_wound(&turned.faces), (true, false));
        let open = &closed.faces[..3];
        assert_eq!(watertight_and_wound(open), (false, true));
        assert!(!is_watertight(&SurfaceMesh {
            vertices: vec![],
            faces: vec![]
        }));
    }

    #[test]
    fn closed_mesh_is_turned_outward() {
        let mut mesh = tetrahedron();
        for face in &mut mesh.faces {
            face.reverse();
        }
        mesh.faces[1].reverse();
        assert!(volume(&mesh) != volume(&tetrahedron()));
        fix_normals(&mut mesh);
        assert_eq!(watertight_and_wound(&mesh.faces), (true, true));
        assert!((volume(&mesh) - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn each_closed_part_is_turned_outward_by_itself() {
        let mut both = with_copy(&tetrahedron(), p(5.0, 0.0, 0.0));
        for face in &mut both.faces[4..] {
            face.reverse();
        }
        assert!(volume(&both).abs() < 1e-12);
        fix_normals(&mut both);
        assert!((volume(&both) - 2.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn open_part_keeps_the_winding_of_its_first_face() {
        // An inverted tetrahedron without its last face, next to a closed one: trimesh turns
        // only what is closed.
        let mut both = with_copy(&tetrahedron(), p(5.0, 0.0, 0.0));
        for face in &mut both.faces[4..] {
            face.reverse();
        }
        both.faces.pop();
        let before = both.clone();
        fix_normals(&mut both);
        assert_eq!(both, before);

        // One open part alone is not turned either, whatever its volume says.
        let mut open = tetrahedron();
        for face in &mut open.faces {
            face.reverse();
        }
        open.faces.pop();
        let before = open.clone();
        fix_normals(&mut open);
        assert_eq!(open, before);
    }

    #[test]
    fn loose_vertex_makes_the_mesh_two_bodies() {
        assert_eq!(body_count(&tetrahedron()), 1);
        let mut mesh = tetrahedron();
        mesh.vertices.push(p(3.0, 3.0, 3.0));
        assert_eq!(body_count(&mesh), 2);
        // Turned outward all the same, as a group of faces that is closed.
        for face in &mut mesh.faces {
            face.reverse();
        }
        fix_normals(&mut mesh);
        assert!((volume(&mesh) - 1.0 / 6.0).abs() < 1e-12);
    }
}
