//! Removing a side branch from the mesh and its centerline.

use super::patch::{closest_on_polyline, fill_ring_on_vessel_wall};
use super::trim::{remove_vertices, Removal};
use crate::ccta::discretizing::SurfaceMesh;
use crate::ccta::labeled_mesh::LabeledMesh;
use crate::ccta::labeling::vessel_of_centerline;
use crate::report::Report;
use crate::types::native::Centerline;
use nalgebra::Vector3;
use std::collections::{BTreeMap, BTreeSet};

/// Cuts side branch `branch_id` off the mesh and off `centerline`, with every branch growing
/// out of it, and closes its ostium. Returns the mesh and the centerline without them.
///
/// The branch's vertices are its label (`labeled.branches`) of the vessel `centerline`
/// belongs to. Branch ids are not renumbered: the removed branches are dropped from the
/// labels and the centerline, the others keep their id.
///
/// With `fill_hole` the ostium is closed with a patch on the wall of the parent branch, and
/// the patch joins the labels most of the ostium rim carries. A branch that also touches the
/// mesh elsewhere leaves a second opening there, which is closed on its own on the wall of
/// the nearest remaining branch, with a message. Without `fill_hole` the openings stay, as
/// `rims`.
///
/// Fails for branch 0, a branch that is not in `centerline`, and a vessel without branch
/// labels.
pub fn remove_branch(
    labeled: &LabeledMesh,
    centerline: &Centerline,
    branch_id: u32,
    fill_hole: bool,
    report: &mut dyn Report,
) -> Result<(LabeledMesh, Centerline), String> {
    if branch_id == 0 {
        return Err("branch 0 is the main vessel and cannot be removed".to_string());
    }
    let vessel = vessel_of_centerline(labeled, centerline)?;
    let split = labeled.branches.get(&vessel).ok_or_else(|| {
        format!(
            "results has no '{}', run label_branches_pair first",
            vessel.branches_key()
        )
    })?;
    let mut shortened = centerline.clone();
    let removed = shortened.remove_branches(&[branch_id])?;

    let mut vertices: BTreeSet<usize> = removed
        .iter()
        .filter_map(|k| split.get(k))
        .flatten()
        .copied()
        .collect();
    vertices.extend(detached_fragments(&labeled.mesh, &vertices));

    // Every opening as it is: a branch that also touches the mesh elsewhere (a vessel lying
    // against another) leaves an opening there too, and one ring through both would span a
    // patch between them.
    let mut trimmed = if vertices.is_empty() {
        labeled.clone()
    } else {
        let removal = Removal {
            names: &["_remove_branch_points"],
            points: vertices.len(),
        };
        remove_vertices(labeled, &vertices, None, &removal, report)
    };
    if let Some(split) = trimmed.branches.get_mut(&vessel) {
        split.retain(|k, _| !removed.contains(k));
    }

    let rings = trimmed.rims.clone();
    if fill_hole && !rings.is_empty() {
        let position = |p: &crate::types::native::CenterlinePoint| {
            Vector3::new(p.contour_point.x, p.contour_point.y, p.contour_point.z)
        };
        let branch_points = |centerline: &Centerline, k: u32| -> Vec<Vector3<f64>> {
            let points = centerline.points.iter().filter(|p| p.branch_id == k);
            points.map(position).collect()
        };
        let parent = centerline.branch_parents()[branch_id as usize]
            .ok_or_else(|| format!("branch {branch_id} has no parent branch"))?;
        let axes: BTreeMap<u32, Vec<Vector3<f64>>> = shortened
            .branch_ids()
            .into_iter()
            .map(|k| (k, branch_points(&shortened, k)))
            .collect();
        // The ostium is the opening nearest the branch's start, on its parent.
        let start = branch_points(centerline, branch_id)[0];
        let centroids: Vec<Vector3<f64>> = rings
            .iter()
            .map(|ring| {
                let sum: Vector3<f64> = ring.iter().map(|&v| trimmed.mesh.vertices[v]).sum();
                sum / ring.len() as f64
            })
            .collect();
        let ostium = first_minimum(centroids.iter().map(|c| (c - start).norm()));

        let mut n_added = 0;
        for (i, ring) in rings.iter().enumerate() {
            let on = if i == ostium {
                parent
            } else {
                // Elsewhere the patch follows the wall of the nearest branch.
                let ids: Vec<u32> = axes.keys().copied().collect();
                let nearest =
                    first_minimum(axes.values().map(|axis| {
                        (closest_on_polyline(&centroids[i], axis) - centroids[i]).norm()
                    }));
                let on = ids[nearest];
                let gap = (centroids[i] - centroids[ostium]).norm();
                report.info(&format!(
                    "Warning: {vessel} branch {branch_id} also left an opening of {} points \
                     {gap:.1} mm from its ostium (it touches the mesh there), closed on \
                     {vessel} branch {on}",
                    ring.len(),
                    vessel = vessel.upper(),
                ));
                on
            };
            let first_new = trimmed.mesh.vertices.len();
            trimmed.mesh = fill_ring_on_vessel_wall(&trimmed.mesh, ring, &axes[&on]);
            let added: Vec<usize> = (first_new..trimmed.mesh.vertices.len()).collect();

            // The patch is part of the wall it closes: it gets the labels most of the rim has
            // (the vessel, the parent's branch, the distal region).
            let on_ring: BTreeSet<usize> = ring.iter().copied().collect();
            for label in trimmed.labels_mut() {
                let shared = label.iter().filter(|v| on_ring.contains(v)).count();
                if 2 * shared > on_ring.len() {
                    label.extend(&added);
                }
            }
            n_added += added.len();
        }
        // The rims are closed now, and keeping them would describe holes that are gone.
        trimmed.rims.clear();
        report.info(&format!("Closed the ostium with {n_added} patch vertices"));
    }

    report.info(&format!(
        "Removed {} branch(es) {removed:?} ({} vertices)",
        vessel.upper(),
        vertices.len()
    ));
    Ok((trimmed, shortened))
}

/// Index of the first of the smallest values.
fn first_minimum(values: impl Iterator<Item = f64>) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, value) in values.enumerate() {
        if value < best.1 {
            best = (i, value);
        }
    }
    best.0
}

/// The kept vertices that only hung on to the mesh through `removed`.
///
/// Vertices of the branch its labels missed (a wide distal end) would be left floating once
/// the branch is cut off. Of the connected pieces that touch the removed vertices the largest
/// is the parent vessel (of pieces of the same size the one with the lowest vertex), and the
/// others are returned.
fn detached_fragments(mesh: &SurfaceMesh, removed: &BTreeSet<usize>) -> BTreeSet<usize> {
    let n = mesh.vertices.len();
    let mut keep = vec![true; n];
    for &v in removed {
        keep[v] = false;
    }

    // Pieces of the kept faces, as a forest in which every vertex points at a lower one.
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut v: usize) -> usize {
        while parent[v] != v {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        v
    }
    for face in mesh.faces.iter().filter(|f| f.iter().all(|&v| keep[v])) {
        for k in 0..3 {
            let (a, b) = (
                root(&mut parent, face[k]),
                root(&mut parent, face[(k + 1) % 3]),
            );
            parent[a.max(b)] = a.min(b);
        }
    }
    let piece: Vec<usize> = (0..n).map(|v| root(&mut parent, v)).collect();

    let touching: BTreeSet<usize> = mesh
        .faces
        .iter()
        .filter(|f| f.iter().any(|&v| !keep[v]))
        .flatten()
        .filter(|&&v| keep[v])
        .map(|&v| piece[v])
        .collect();
    if touching.len() <= 1 {
        return BTreeSet::new();
    }
    let mut sizes = vec![0usize; n];
    for &p in &piece {
        sizes[p] += 1;
    }
    // A piece is named by its lowest vertex, so the first of the largest is the lowest.
    let mut largest = (0, 0);
    for &p in &touching {
        if sizes[p] > largest.1 {
            largest = (p, sizes[p]);
        }
    }
    (0..n)
        .filter(|&v| keep[v] && piece[v] != largest.0 && touching.contains(&piece[v]))
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::boundary::open_boundary_edges;
    use super::super::patch::tests::tube;
    use super::*;
    use crate::ccta::labeled_mesh::{region, Vessel};
    use crate::report::Collected;
    use crate::types::native::{CenterlinePoint, ContourPoint};

    fn point(x: f64, y: f64, z: f64, branch_id: u32) -> CenterlinePoint {
        CenterlinePoint {
            contour_point: ContourPoint {
                frame_index: 0,
                point_index: 0,
                x,
                y,
                z,
                aortic: false,
            },
            tangent: Vector3::z(),
            branch_id,
            radius: 0.0,
        }
    }

    /// Branch 0 runs up the z axis from 0 to 10, branch 1 leaves it at z = 5 along x.
    pub(crate) fn centerline() -> Centerline {
        let mut points: Vec<CenterlinePoint> =
            (0..=10).map(|i| point(0.0, 0.0, i as f64, 0)).collect();
        points.extend((1..=6).map(|i| point(i as f64, 0.0, 5.0, 1)));
        Centerline {
            points,
            branch_start_indices: vec![0, 11],
        }
    }

    /// The tube around the z axis as the RCA main vessel, with a side branch along x: the
    /// wall vertices around (2, 0, 5) are taken out and a second, narrow tube is joined to
    /// the rim of that hole. Returns the mesh and the vertices of the side branch.
    pub(crate) fn branched_tube() -> LabeledMesh {
        let m = 24;
        let mut mesh = tube(m);
        let n_main = mesh.vertices.len();
        let gone = |v: usize| (9..=11).contains(&(v / m)) && (v % m <= 1 || v % m == m - 1);
        mesh.faces.retain(|f| !f.iter().any(|&v| gone(v)));
        let ring = super::super::boundary::order_boundary_rings(
            &mesh.faces,
            &mesh.vertices,
            &BTreeSet::from([8 * m]),
            None,
        )
        .remove(0);

        // Rings of the side branch: the hole's rim moved outward along x, layer by layer.
        let k = ring.len();
        let layers = 8;
        for layer in 1..=layers {
            for &v in &ring {
                let p = mesh.vertices[v];
                mesh.vertices.push(Vector3::new(
                    2.0 + 0.5 * layer as f64,
                    0.6 * p.y,
                    5.0 + 0.6 * (p.z - 5.0),
                ));
            }
        }
        let at = |layer: usize, i: usize| match layer {
            0 => ring[i % k],
            _ => n_main + (layer - 1) * k + i % k,
        };
        // Wound against the mesh's own face on the first rim edge.
        let (r0, r1) = (ring[0], ring[1]);
        let same_way = mesh
            .faces
            .iter()
            .any(|f| (0..3).any(|j| (f[j], f[(j + 1) % 3]) == (r0, r1)));
        for layer in 0..layers {
            for i in 0..k {
                let (a, b) = (at(layer, i), at(layer, i + 1));
                let (c, d) = (at(layer + 1, i), at(layer + 1, i + 1));
                let mut quad = [[a, b, d], [a, d, c]];
                if same_way {
                    quad.iter_mut().for_each(|f| f.reverse());
                }
                mesh.faces.extend(quad);
            }
        }

        let n = mesh.vertices.len();
        let side: Vec<usize> = (n_main..n).collect();
        let main: Vec<usize> = (0..n_main).filter(|&v| !gone(v)).collect();
        // The vertices in the hole have no face left: they belong to no label.
        let mut labeled = LabeledMesh::new(mesh);
        labeled.set_region("rca_points", main.iter().chain(&side).copied().collect());
        labeled.set_region(region::DISTAL, main.clone());
        labeled
            .branches
            .insert(Vessel::Rca, BTreeMap::from([(0, main), (1, side)]));
        labeled
    }

    #[test]
    fn test_branch_is_cut_off_and_its_ostium_closed_on_the_parent_wall() {
        let labeled = branched_tube();
        let n_side = labeled.branches[&Vessel::Rca][&1].len();
        let mut report = Collected::default();
        let (trimmed, shortened) =
            remove_branch(&labeled, &centerline(), 1, true, &mut report).unwrap();

        assert_eq!(shortened.branch_ids(), [0]);
        assert_eq!(
            shortened.branch_start_indices.len(),
            2,
            "ids are not renumbered"
        );
        assert_eq!(
            trimmed.branches[&Vessel::Rca]
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            [0]
        );
        assert!(trimmed.rims.is_empty());
        // Only the two ends of the main tube are open.
        assert_eq!(open_boundary_edges(&trimmed.mesh.faces).len(), 48);

        // The patch lies on the wall of the main vessel and carries its labels.
        let n_before = labeled.mesh.vertices.len() - n_side;
        let patch: Vec<usize> = (n_before..trimmed.mesh.vertices.len()).collect();
        assert!(!patch.is_empty());
        for &v in &patch {
            let p = trimmed.mesh.vertices[v];
            assert!((p.x.hypot(p.y) - 2.0).abs() < 1e-9);
        }
        for label in [
            trimmed.region("rca_points"),
            trimmed.region(region::DISTAL),
            &trimmed.branches[&Vessel::Rca][&0],
        ] {
            assert!(patch.iter().all(|v| label.contains(v)));
            assert!(label.windows(2).all(|w| w[0] < w[1]));
        }

        let last = report.infos.len() - 1;
        assert_eq!(
            report.infos[0],
            "Applying removal of '['_remove_branch_points']'"
        );
        assert_eq!(report.infos[1], format!("Removed {n_side}"));
        assert_eq!(
            report.infos[last - 1],
            format!("Closed the ostium with {} patch vertices", patch.len())
        );
        assert_eq!(
            report.infos[last],
            format!("Removed RCA branch(es) [1] ({n_side} vertices)")
        );
    }

    #[test]
    fn test_hole_stays_open_as_a_rim_when_not_filled() {
        let labeled = branched_tube();
        let mut report = Collected::default();
        let (trimmed, _) = remove_branch(&labeled, &centerline(), 1, false, &mut report).unwrap();
        assert_eq!(trimmed.rims.len(), 1);
        let open = open_boundary_edges(&trimmed.mesh.faces);
        assert_eq!(open.len(), 48 + trimmed.rims[0].len());
        assert!(!report.infos.iter().any(|m| m.starts_with("Closed")));
    }

    #[test]
    fn test_vertices_the_label_missed_go_with_the_branch() {
        // The last ring of the side branch is not labelled: it would be left floating.
        let mut labeled = branched_tube();
        let side = labeled.branches[&Vessel::Rca][&1].clone();
        let k = side.len() / 8;
        let labelled: Vec<usize> = side[..side.len() - k].to_vec();
        labeled
            .branches
            .get_mut(&Vessel::Rca)
            .unwrap()
            .insert(1, labelled.clone());

        let removed: BTreeSet<usize> = labelled.iter().copied().collect();
        let loose = detached_fragments(&labeled.mesh, &removed);
        assert_eq!(loose, side[side.len() - k..].iter().copied().collect());

        let mut report = Collected::default();
        let (trimmed, _) = remove_branch(&labeled, &centerline(), 1, true, &mut report).unwrap();
        assert_eq!(open_boundary_edges(&trimmed.mesh.faces).len(), 48);
        let last = report.infos.len() - 1;
        assert_eq!(
            report.infos[last],
            format!("Removed RCA branch(es) [1] ({} vertices)", side.len())
        );
    }

    #[test]
    fn test_what_cannot_be_removed() {
        let labeled = branched_tube();
        let mut report = Collected::default();
        let mut remove = |labeled: &LabeledMesh, k| {
            remove_branch(labeled, &centerline(), k, true, &mut report).unwrap_err()
        };
        assert_eq!(
            remove(&labeled, 0),
            "branch 0 is the main vessel and cannot be removed"
        );
        assert_eq!(remove(&labeled, 7), "centerline has no branch 7");
        let mut unlabelled = labeled.clone();
        unlabelled.branches.clear();
        assert_eq!(
            remove(&unlabelled, 1),
            "results has no 'rca_branches', run label_branches_pair first"
        );
        unlabelled.regions.clear();
        assert_eq!(
            remove(&unlabelled, 1),
            "results has no 'rca_points' or 'lca_points'"
        );
    }
}
