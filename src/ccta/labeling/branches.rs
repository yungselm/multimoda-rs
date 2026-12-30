//! Splits the vertices of a coronary between the branches of its centerline.

use crate::ccta::labeled_mesh::{LabeledMesh, Vessel};
use crate::report::Report;
use crate::types::native::Centerline;
use nalgebra::Vector3;
use rstar::RTree;
use std::collections::BTreeMap;

fn tree_of<'a>(
    points: impl Iterator<Item = &'a crate::types::native::CenterlinePoint>,
) -> RTree<[f64; 3]> {
    RTree::bulk_load(
        points
            .map(|p| [p.contour_point.x, p.contour_point.y, p.contour_point.z])
            .collect(),
    )
}

/// Squared distance from each of `vertices` to the nearest point of `tree`.
fn squared_distances(
    labeled: &LabeledMesh,
    vertices: &[usize],
    tree: &RTree<[f64; 3]>,
) -> Vec<f64> {
    vertices
        .iter()
        .map(|&i| {
            let v = &labeled.mesh.vertices[i];
            let p = [v.x, v.y, v.z];
            tree.nearest_neighbor(p).map_or(f64::INFINITY, |n| {
                (n[0] - p[0]).powi(2) + (n[1] - p[1]).powi(2) + (n[2] - p[2]).powi(2)
            })
        })
        .collect()
}

/// The coronary whose points lie nearest to `centerline`, by the mean distance of about 2000
/// of them: `count` is how many points a coronary has and `point` gives one of them.
fn nearest_vessel(
    count: impl Fn(Vessel) -> usize,
    point: impl Fn(Vessel, usize) -> Vector3<f64>,
    centerline: &Centerline,
) -> Result<Vessel, String> {
    let tree = tree_of(centerline.points.iter());
    let mut nearest: Option<(Vessel, f64)> = None;
    for vessel in Vessel::ALL {
        let points = count(vessel);
        if points == 0 {
            continue;
        }
        let mut sum = 0.0;
        let mut sampled = 0usize;
        for index in (0..points).step_by((points / 2000).max(1)) {
            let p = point(vessel, index);
            let p = [p.x, p.y, p.z];
            let squared = tree.nearest_neighbor(p).map_or(f64::INFINITY, |n| {
                (n[0] - p[0]).powi(2) + (n[1] - p[1]).powi(2) + (n[2] - p[2]).powi(2)
            });
            sum += squared.sqrt();
            sampled += 1;
        }
        let mean = sum / sampled as f64;
        if nearest.is_none_or(|(_, best)| mean < best) {
            nearest = Some((vessel, mean));
        }
    }
    nearest
        .map(|(vessel, _)| vessel)
        .ok_or_else(|| "results has no 'rca_points' or 'lca_points'".to_string())
}

/// The coronary whose labelled vertices lie nearest to `centerline`, by the mean distance of
/// about 2000 of them. Fails if neither coronary has vertices.
pub fn vessel_of_centerline(
    labeled: &LabeledMesh,
    centerline: &Centerline,
) -> Result<Vessel, String> {
    nearest_vessel(
        |vessel| labeled.region(vessel.points_region()).len(),
        |vessel, index| labeled.mesh.vertices[labeled.region(vessel.points_region())[index]],
        centerline,
    )
}

/// [`vessel_of_centerline`] for the points of the two coronaries as they are listed, for a
/// caller that has no mesh: every `len / 2000`-th point of a list is measured. Fails if both
/// lists are empty.
pub fn vessel_of_points(
    rca: &[Vector3<f64>],
    lca: &[Vector3<f64>],
    centerline: &Centerline,
) -> Result<Vessel, String> {
    let points = |vessel| match vessel {
        Vessel::Rca => rca,
        Vessel::Lca => lca,
    };
    nearest_vessel(
        |vessel| points(vessel).len(),
        |vessel, index| points(vessel)[index],
        centerline,
    )
}

/// Gives every vertex of a coronary to one branch of `centerline` and stores the split in
/// `labeled.branches`, with a list for every branch id of the centerline.
///
/// A sphere of `sphere_radius_mm` rolled along each branch collects its candidates. A vertex
/// several branches collect goes to the one closest to the main vessel in the branch tree (a
/// parent before its children, so the parent keeps its wall at a junction), then to the
/// nearest of those. A vertex no sphere reaches goes to the nearest branch.
///
/// Without `vessel` it is the one whose vertices lie nearest to the centerline. Returns the
/// vessel that was labelled.
pub fn label_branches(
    labeled: &mut LabeledMesh,
    centerline: &Centerline,
    vessel: Option<Vessel>,
    sphere_radius_mm: f64,
    report: &mut dyn Report,
) -> Result<Vessel, String> {
    let vessel = match vessel {
        Some(vessel) => vessel,
        None => vessel_of_centerline(labeled, centerline)?,
    };
    let name = vessel.points_region();
    let vertices = labeled
        .regions
        .get(name)
        .ok_or_else(|| format!("results has no '{name}'"))?
        .clone();

    let ids = centerline.branch_ids();
    let parents = centerline.branch_parents();
    let depth = |mut k: u32| {
        let mut depth = 0;
        while let Some(Some(parent)) = parents.get(k as usize) {
            depth += 1;
            k = *parent;
        }
        depth
    };

    // Per branch: how deep it sits in the tree and how far each vertex is from it (squared).
    let mut branches = Vec::with_capacity(ids.len());
    for &k in &ids {
        if vertices.is_empty() {
            return Err(
                "find_centerline_bounded_points failed because `Centerline` is empty".to_string(),
            );
        }
        let tree = tree_of(centerline.points.iter().filter(|p| p.branch_id == k));
        if tree.size() == 0 {
            return Err(format!("branch_id {k} not found in centerline"));
        }
        branches.push((k, depth(k), squared_distances(labeled, &vertices, &tree)));
    }

    let reach = sphere_radius_mm * sphere_radius_mm;
    let mut split: BTreeMap<u32, Vec<usize>> = ids.iter().map(|&k| (k, Vec::new())).collect();
    for (i, &vertex) in vertices.iter().enumerate() {
        // Of the branches whose sphere reaches the vertex the first with the lowest
        // (depth, distance), of all branches the first with the lowest distance otherwise.
        let mut claimed: Option<(u32, (usize, f64))> = None;
        let mut nearest: Option<(u32, f64)> = None;
        for (k, depth, squared) in &branches {
            let distance = squared[i].sqrt();
            if squared[i] <= reach && claimed.is_none_or(|(_, best)| (*depth, distance) < best) {
                claimed = Some((*k, (*depth, distance)));
            }
            if nearest.is_none_or(|(_, best)| distance < best) {
                nearest = Some((*k, distance));
            }
        }
        let owner = claimed.map(|(k, _)| k).or(nearest.map(|(k, _)| k));
        if let Some(owner) = owner {
            split.entry(owner).or_default().push(vertex);
        }
    }

    report.info(&format!("\nBranch labeling for '{name}':"));
    for (k, branch) in &split {
        report.info(&format!("  branch {k}: {}", branch.len()));
    }
    labeled.branches.insert(vessel, split);
    Ok(vessel)
}

/// Splits both coronaries by the branches of their centerlines (see [`label_branches`]), the
/// RCA first.
pub fn label_branches_pair(
    labeled: &mut LabeledMesh,
    centerline_rca: &Centerline,
    centerline_lca: &Centerline,
    sphere_radius_mm: f64,
    report: &mut dyn Report,
) -> Result<(), String> {
    for (vessel, centerline) in [(Vessel::Rca, centerline_rca), (Vessel::Lca, centerline_lca)] {
        label_branches(labeled, centerline, Some(vessel), sphere_radius_mm, report)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccta::discretizing::SurfaceMesh;
    use crate::report::Collected;
    use crate::types::native::{CenterlinePoint, ContourPoint};
    use nalgebra::Vector3;

    fn point(x: f64, y: f64, branch_id: u32) -> CenterlinePoint {
        CenterlinePoint {
            contour_point: ContourPoint {
                frame_index: 0,
                point_index: 0,
                x,
                y,
                z: 0.0,
                aortic: false,
            },
            tangent: Vector3::x(),
            branch_id,
            radius: 0.0,
        }
    }

    /// Branch 0 runs along x from 0 to 10, branch 1 leaves it at x = 5 along y, up to y = 5.
    fn centerline() -> Centerline {
        let mut points: Vec<CenterlinePoint> = (0..=10).map(|i| point(i as f64, 0.0, 0)).collect();
        points.extend((1..=5).map(|i| point(5.0, i as f64, 1)));
        Centerline {
            points,
            branch_start_indices: vec![0, 11],
        }
    }

    /// Loose vertices in the z = 0 plane, the first `n_rca` of them labelled RCA.
    fn labeled(vertices: &[(f64, f64)], n_rca: usize) -> LabeledMesh {
        let coords: Vec<_> = vertices.iter().map(|&(x, y)| (x, y, 0.0)).collect();
        let mut labeled = LabeledMesh::new(SurfaceMesh::new(&coords, Vec::new()).unwrap());
        labeled.set_region("rca_points", (0..n_rca).collect());
        labeled.set_region("lca_points", (n_rca..vertices.len()).collect());
        labeled
    }

    #[test]
    fn test_parent_keeps_the_junction_and_the_nearest_branch_takes_the_rest() {
        let vertices = [
            (1.0, 0.5),  // 0: only the main branch reaches it
            (5.0, 0.8),  // 1: both reach it, the side branch is nearer: the parent keeps it
            (5.0, 4.0),  // 2: only the side branch reaches it
            (6.0, 9.0),  // 3: no sphere reaches it, the side branch is nearest
            (14.0, 0.0), // 4: no sphere reaches it, the main branch is nearest
        ];
        let mut labeled = labeled(&vertices, 5);
        let mut report = Collected::default();
        let vessel = label_branches(
            &mut labeled,
            &centerline(),
            Some(Vessel::Rca),
            1.5,
            &mut report,
        )
        .unwrap();

        assert_eq!(vessel, Vessel::Rca);
        let split = &labeled.branches[&Vessel::Rca];
        assert_eq!(split[&0], [0, 1, 4]);
        assert_eq!(split[&1], [2, 3]);
        assert_eq!(
            report.infos,
            [
                "\nBranch labeling for 'rca_points':",
                "  branch 0: 3",
                "  branch 1: 2"
            ]
        );
    }

    #[test]
    fn test_every_branch_gets_a_list() {
        let mut labeled = labeled(&[(1.0, 0.5)], 1);
        label_branches(
            &mut labeled,
            &centerline(),
            Some(Vessel::Rca),
            1.5,
            &mut Collected::default(),
        )
        .unwrap();
        let split = &labeled.branches[&Vessel::Rca];
        assert_eq!(split.keys().copied().collect::<Vec<_>>(), [0, 1]);
        assert!(split[&1].is_empty());
    }

    #[test]
    fn test_vessel_is_the_one_nearest_the_centerline() {
        // The RCA vertices are far away, the LCA vertices lie along the centerline.
        let vertices = [(50.0, 50.0), (60.0, 50.0), (2.0, 0.5), (5.0, 3.0)];
        let mut labeled = labeled(&vertices, 2);
        assert_eq!(
            vessel_of_centerline(&labeled, &centerline()),
            Ok(Vessel::Lca)
        );

        let vessel = label_branches(
            &mut labeled,
            &centerline(),
            None,
            1.5,
            &mut Collected::default(),
        )
        .unwrap();
        assert_eq!(vessel, Vessel::Lca);
        assert_eq!(labeled.branches[&Vessel::Lca][&0], [2]);
        assert_eq!(labeled.branches[&Vessel::Lca][&1], [3]);
        assert!(!labeled.branches.contains_key(&Vessel::Rca));
    }

    #[test]
    fn test_vessel_of_points_measures_the_lists_as_they_are() {
        let far = [Vector3::new(50.0, 50.0, 0.0), Vector3::new(60.0, 50.0, 0.0)];
        let near = [Vector3::new(5.0, 3.0, 0.0), Vector3::new(2.0, 0.5, 0.0)];
        let centerline = centerline();
        assert_eq!(vessel_of_points(&far, &near, &centerline), Ok(Vessel::Lca));
        assert_eq!(vessel_of_points(&near, &far, &centerline), Ok(Vessel::Rca));
        // A vessel without points is not a candidate, and equally near lists give the RCA.
        assert_eq!(vessel_of_points(&[], &far, &centerline), Ok(Vessel::Lca));
        assert_eq!(vessel_of_points(&near, &near, &centerline), Ok(Vessel::Rca));
        assert!(vessel_of_points(&[], &[], &centerline)
            .unwrap_err()
            .contains("no 'rca_points' or 'lca_points'"));
    }

    #[test]
    fn test_pair_labels_both_vessels_with_their_own_centerline() {
        // The LCA centerline is the RCA one moved 20 up in y.
        let mut centerline_lca = centerline();
        for p in &mut centerline_lca.points {
            p.contour_point.y += 20.0;
        }
        let vertices = [(1.0, 0.5), (5.0, 4.0), (2.0, 20.5), (5.0, 23.0)];
        let mut labeled = labeled(&vertices, 2);
        let mut report = Collected::default();
        label_branches_pair(
            &mut labeled,
            &centerline(),
            &centerline_lca,
            1.5,
            &mut report,
        )
        .unwrap();

        assert_eq!(labeled.branches[&Vessel::Rca][&0], [0]);
        assert_eq!(labeled.branches[&Vessel::Rca][&1], [1]);
        assert_eq!(labeled.branches[&Vessel::Lca][&0], [2]);
        assert_eq!(labeled.branches[&Vessel::Lca][&1], [3]);
        assert_eq!(report.infos[0], "\nBranch labeling for 'rca_points':");
        assert_eq!(report.infos[3], "\nBranch labeling for 'lca_points':");
    }

    #[test]
    fn test_fails_without_labelled_vertices() {
        let mut unlabelled =
            LabeledMesh::new(SurfaceMesh::new(&[(0.0, 0.0, 0.0)], Vec::new()).unwrap());
        assert!(vessel_of_centerline(&unlabelled, &centerline())
            .unwrap_err()
            .contains("no 'rca_points' or 'lca_points'"));
        let result = label_branches(
            &mut unlabelled,
            &centerline(),
            Some(Vessel::Lca),
            1.5,
            &mut Collected::default(),
        );
        assert!(result.unwrap_err().contains("no 'lca_points'"));
    }
}
