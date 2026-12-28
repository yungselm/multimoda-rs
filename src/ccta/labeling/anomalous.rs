//! Splits the pullback branch of a coronary into what lies before, in and after the segment
//! the intravascular frames cover.

use super::branches::vessel_of_centerline;
use super::pullback::find_points_by_cl_region_rs;
use super::topology::{build_adjacency_map, largest_component};
use crate::ccta::labeled_mesh::{region, LabeledMesh, VertexLookup, Vessel};
use crate::report::Report;
use crate::types::native::{Centerline, Frame};
use std::collections::BTreeMap;

/// Vertices of a vessel by where they sit relative to the pullback segment, see
/// [`find_points_by_cl_region_rs`].
#[derive(Debug, Clone, Default, PartialEq)]
struct PullbackSplit {
    proximal: Vec<usize>,
    distal: Vec<usize>,
    anomalous: Vec<usize>,
    off_path: Vec<usize>,
}

/// Splits the pullback branch into a proximal, an anomalous and a distal region.
///
/// The `frames`, aligned to branch `branch_id`, show where along that branch the anomalous
/// (intramural) segment begins and ends. Only the pullback path is split: the branch and its
/// parent branches, each up to the junction the path leaves it at
/// ([`Centerline::branch_path`]). Every other vertex of the vessel goes to
/// [`region::OFF_PATH`] and keeps its branch label.
///
/// The vessel is the one `centerline` belongs to. It has to be the centerline the branches
/// were labelled with ([`super::label_branches`]), with all its branches.
///
/// Sets [`region::PROXIMAL`], [`region::DISTAL`], [`region::ANOMALOUS`] and
/// [`region::OFF_PATH`]. Vertices of the three path regions that are not connected to the
/// rest of their region are taken from the vessel and its branches and given to the aorta.
/// [`region::AORTA`] is every vertex outside the coronaries and their removed regions.
pub fn label_anomalous_region(
    labeled: &mut LabeledMesh,
    centerline: &Centerline,
    frames: &[Frame],
    branch_id: u32,
    report: &mut dyn Report,
) -> Result<(), String> {
    let vessel = pullback_vessel(labeled, centerline, branch_id)?;
    let split = split_along_pullback(labeled, vessel, centerline, frames, branch_id)?;
    apply_split(labeled, vessel, branch_id, split, report);
    Ok(())
}

/// The vessel `centerline` belongs to, after checking that `branch_id` and the branch labels
/// fit the centerline.
fn pullback_vessel(
    labeled: &LabeledMesh,
    centerline: &Centerline,
    branch_id: u32,
) -> Result<Vessel, String> {
    let vessel = vessel_of_centerline(labeled, centerline)?;
    let branches = labeled.branches.get(&vessel).ok_or_else(|| {
        format!(
            "results has no '{}', run label_branches_pair first",
            vessel.branches_key()
        )
    })?;
    let labelled: Vec<u32> = branches.keys().copied().collect();
    if !labelled.contains(&branch_id) {
        return Err(format!(
            "branch {branch_id} is not labelled for {} (branches {labelled:?})",
            vessel.upper()
        ));
    }
    let known = centerline.branch_ids();
    let unknown: Vec<u32> = labelled
        .into_iter()
        .filter(|k| !known.contains(k))
        .collect();
    if !unknown.is_empty() {
        return Err(format!(
            "{} branches {unknown:?} are not in the centerline. Pass the centerline the \
             branches were labelled with, not get_branch(...)",
            vessel.upper()
        ));
    }
    Ok(vessel)
}

fn split_along_pullback(
    labeled: &LabeledMesh,
    vessel: Vessel,
    centerline: &Centerline,
    frames: &[Frame],
    branch_id: u32,
) -> Result<PullbackSplit, String> {
    let branches = &labeled.branches[&vessel];
    let branch_points: BTreeMap<u32, _> = branches
        .iter()
        .map(|(&k, vertices)| (k, labeled.coords(vertices)))
        .collect();
    let regions = find_points_by_cl_region_rs(centerline, branch_id, frames, &branch_points)?;

    // The split works on coordinates: back to the vertices of the vessel at those places.
    let lookup = VertexLookup::new(&labeled.mesh);
    let all: Vec<usize> = branches.values().flatten().copied().collect();
    let of_vessel = labeled.mask(&all);
    let vertices = |points: &[(f64, f64, f64)]| -> Vec<usize> {
        let mut found = lookup.vertices(points).unwrap_or_default();
        found.retain(|&i| of_vessel[i]);
        found
    };
    Ok(PullbackSplit {
        proximal: vertices(&regions.proximal),
        distal: vertices(&regions.distal),
        anomalous: vertices(&regions.anomalous),
        off_path: vertices(&regions.off_path),
    })
}

/// Writes the regions of `raw` into `labeled`, see [`label_anomalous_region`].
fn apply_split(
    labeled: &mut LabeledMesh,
    vessel: Vessel,
    branch_id: u32,
    raw: PullbackSplit,
    report: &mut dyn Report,
) {
    // The split goes by distance alone, so a region can hold vertices that are not connected
    // to its main part on the mesh.
    let adjacency = build_adjacency_map(&labeled.mesh.faces);
    let proximal = largest_component(&adjacency, &raw.proximal);
    let distal = largest_component(&adjacency, &raw.distal);
    let anomalous = largest_component(&adjacency, &raw.anomalous);

    // The vertices dropped there are still labelled as the vessel, which keeps them out of
    // the aorta below and so out of every region that is scaled: they go to the aorta.
    let mut is_dropped = vec![false; labeled.mesh.vertices.len()];
    for (before, after) in [
        (&raw.proximal, &proximal),
        (&raw.distal, &distal),
        (&raw.anomalous, &anomalous),
    ] {
        let kept = labeled.mask(after);
        for &i in before.iter().filter(|&&i| !kept[i]) {
            is_dropped[i] = true;
        }
    }
    let dropped = is_dropped.iter().filter(|&&d| d).count();
    if dropped > 0 {
        let points_region = vessel.points_region();
        if let Some(vertices) = labeled.regions.get_mut(points_region) {
            vertices.retain(|&i| !is_dropped[i]);
        }
        for vertices in labeled.branches.entry(vessel).or_default().values_mut() {
            vertices.retain(|&i| !is_dropped[i]);
        }
        report.info(&format!(
            "  {dropped} island point(s) reassigned from '{points_region}' sub-regions to aorta_points"
        ));
    }

    labeled.set_region(region::PROXIMAL, proximal);
    labeled.set_region(region::DISTAL, distal);
    labeled.set_region(region::ANOMALOUS, anomalous);
    labeled.set_region(region::OFF_PATH, raw.off_path);

    // The vertices the occlusion removal took from the coronaries stay out of the aorta:
    // they are regions of their own, and who wants the whole aortic wall adds them.
    let mut is_coronary = vec![false; labeled.mesh.vertices.len()];
    let coronary_regions = [
        Vessel::Rca.points_region(),
        Vessel::Lca.points_region(),
        Vessel::Rca.removed_region(),
        Vessel::Lca.removed_region(),
        region::PROXIMAL,
        region::DISTAL,
        region::ANOMALOUS,
    ];
    for name in coronary_regions {
        for &i in labeled.region(name) {
            is_coronary[i] = true;
        }
    }
    let aorta = (0..is_coronary.len())
        .filter(|&i| !is_coronary[i])
        .collect();
    labeled.set_region(region::AORTA, aorta);

    report.info(&format!(
        "\nApplying anomalous labeling on {} branch {branch_id} based on aligned intravascular frames...",
        vessel.upper()
    ));
    for name in [
        region::PROXIMAL,
        region::DISTAL,
        region::ANOMALOUS,
        region::OFF_PATH,
    ] {
        report.info(&format!("{name}: {}", labeled.region(name).len()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccta::discretizing::SurfaceMesh;
    use crate::report::Collected;
    use crate::types::native::{CenterlinePoint, Contour, ContourPoint, ContourType};
    use nalgebra::Vector3;

    /// A 3x3 grid in the z = 0 plane:
    ///
    /// ```text
    /// 6--7--8
    /// |/ |/ |
    /// 3--4--5
    /// |/ |/ |
    /// 0--1--2
    /// ```
    fn grid() -> SurfaceMesh {
        let vertices: Vec<_> = (0..9)
            .map(|i| ((i % 3) as f64, (i / 3) as f64, 0.0))
            .collect();
        let faces = vec![
            [0, 1, 3],
            [1, 4, 3],
            [1, 2, 4],
            [2, 5, 4],
            [3, 4, 6],
            [4, 7, 6],
            [4, 5, 7],
            [5, 8, 7],
        ];
        SurfaceMesh::new(&vertices, faces).unwrap()
    }

    /// Aorta {3, 7}, RCA {1, 2, 4, 5, 8} as branch 0 {1, 2, 4, 8} and branch 1 {5}, removed
    /// from the RCA {0}, removed from the LCA {6}.
    fn labeled() -> LabeledMesh {
        let mut labeled = LabeledMesh::new(grid());
        labeled.set_region(region::AORTA, vec![3, 7]);
        labeled.set_region("rca_points", vec![1, 2, 4, 5, 8]);
        labeled.set_region("lca_points", vec![]);
        labeled.set_region("rca_removed_points", vec![0]);
        labeled.set_region("lca_removed_points", vec![6]);
        labeled.branches.insert(
            Vessel::Rca,
            BTreeMap::from([(0, vec![1, 2, 4, 8]), (1, vec![5])]),
        );
        labeled
    }

    /// Vertex 8 of the proximal part is an island: its neighbours 5 and 7 are not proximal.
    fn split() -> PullbackSplit {
        PullbackSplit {
            proximal: vec![1, 2, 8],
            distal: vec![],
            anomalous: vec![4],
            off_path: vec![5],
        }
    }

    fn applied() -> (LabeledMesh, Collected) {
        let mut labeled = labeled();
        let mut report = Collected::default();
        apply_split(&mut labeled, Vessel::Rca, 0, split(), &mut report);
        (labeled, report)
    }

    /// One point per branch id, all next to the RCA vertices of the grid.
    fn centerline(branch_ids: &[u32]) -> Centerline {
        let n_branches = branch_ids.iter().max().map_or(0, |&k| k as usize + 1);
        let mut points = Vec::new();
        let mut branch_start_indices = Vec::new();
        for k in 0..n_branches as u32 {
            branch_start_indices.push(points.len());
            if branch_ids.contains(&k) {
                points.push(CenterlinePoint {
                    contour_point: ContourPoint {
                        frame_index: 0,
                        point_index: 0,
                        x: 1.5 + k as f64 * 0.1,
                        y: 0.5,
                        z: 0.0,
                        aortic: false,
                    },
                    tangent: Vector3::x(),
                    branch_id: k,
                    radius: 0.0,
                });
            }
        }
        Centerline {
            points,
            branch_start_indices,
        }
    }

    #[test]
    fn test_island_vertex_moves_from_the_vessel_to_the_aorta() {
        let (labeled, report) = applied();
        assert_eq!(labeled.region(region::AORTA), [3, 7, 8]);
        assert_eq!(labeled.region("rca_points"), [1, 2, 4, 5]);
        assert_eq!(
            labeled.branches[&Vessel::Rca],
            BTreeMap::from([(0, vec![1, 2, 4]), (1, vec![5])])
        );
        assert_eq!(labeled.region(region::PROXIMAL), [1, 2]);
        assert_eq!(labeled.region(region::ANOMALOUS), [4]);
        assert!(labeled.region(region::DISTAL).is_empty());
        assert_eq!(labeled.region(region::OFF_PATH), [5]);
        assert_eq!(
            report.infos,
            [
                "  1 island point(s) reassigned from 'rca_points' sub-regions to aorta_points",
                "\nApplying anomalous labeling on RCA branch 0 based on aligned intravascular frames...",
                "proximal_points: 2",
                "distal_points: 0",
                "anomalous_points: 1",
                "off_path_points: 1",
            ]
        );
    }

    #[test]
    fn test_removed_vertices_stay_out_of_the_aorta() {
        let (labeled, _) = applied();
        assert!(!labeled.region(region::AORTA).contains(&0));
        assert!(!labeled.region(region::AORTA).contains(&6));
        assert_eq!(labeled.region("rca_removed_points"), [0]);
        assert_eq!(labeled.region("lca_removed_points"), [6]);
    }

    #[test]
    fn test_five_classes_hold_every_vertex_once() {
        let (labeled, _) = applied();
        let mut all: Vec<usize> = [
            region::AORTA,
            "rca_points",
            "lca_points",
            "rca_removed_points",
            "lca_removed_points",
        ]
        .iter()
        .flat_map(|name| labeled.region(name).to_vec())
        .collect();
        all.sort_unstable();
        assert_eq!(all, (0..9).collect::<Vec<_>>());
    }

    #[test]
    fn test_nothing_is_reported_dropped_without_islands() {
        let mut labeled = labeled();
        let mut report = Collected::default();
        let connected = PullbackSplit {
            proximal: vec![1, 2],
            distal: vec![8],
            anomalous: vec![4],
            off_path: vec![5],
        };
        apply_split(&mut labeled, Vessel::Rca, 0, connected, &mut report);
        assert_eq!(labeled.region("rca_points"), [1, 2, 4, 5, 8]);
        assert_eq!(labeled.region(region::AORTA), [3, 7]);
        assert!(report.infos[0].starts_with("\nApplying anomalous labeling"));
    }

    #[test]
    fn test_rejects_a_branch_that_is_not_labelled() {
        let error = pullback_vessel(&labeled(), &centerline(&[0, 1]), 2).unwrap_err();
        assert_eq!(error, "branch 2 is not labelled for RCA (branches [0, 1])");
    }

    #[test]
    fn test_rejects_a_centerline_without_the_labelled_branches() {
        let error = pullback_vessel(&labeled(), &centerline(&[0]), 0).unwrap_err();
        assert!(error.starts_with("RCA branches [1] are not in the centerline."));
    }

    #[test]
    fn test_requires_branch_labels() {
        let mut labeled = labeled();
        labeled.branches.clear();
        let error = pullback_vessel(&labeled, &centerline(&[0]), 0).unwrap_err();
        assert_eq!(
            error,
            "results has no 'rca_branches', run label_branches_pair first"
        );
    }

    #[test]
    fn test_accepts_the_centerline_the_branches_were_labelled_with() {
        assert_eq!(
            pullback_vessel(&labeled(), &centerline(&[0, 1]), 1),
            Ok(Vessel::Rca)
        );
    }

    /// A strip of quads along x, `n` columns of two vertices (y = -0.5 and 0.5): vertex
    /// `2 * x` and `2 * x + 1` sit at column `x`.
    fn strip(n: usize) -> SurfaceMesh {
        let vertices: Vec<_> = (0..2 * n)
            .map(|i| ((i / 2) as f64, (i % 2) as f64 - 0.5, 0.0))
            .collect();
        let faces = (0..n - 1)
            .flat_map(|x| {
                let (a, b, c, d) = (2 * x, 2 * x + 1, 2 * x + 2, 2 * x + 3);
                [[a, c, b], [b, c, d]]
            })
            .collect();
        SurfaceMesh::new(&vertices, faces).unwrap()
    }

    #[test]
    fn test_splits_a_vessel_by_the_frames() {
        // A straight vessel along x with a centerline point per column, frames over
        // columns 8 to 12.
        let n = 21;
        let mut labeled = LabeledMesh::new(strip(n));
        let all: Vec<usize> = (0..2 * n).collect();
        labeled.set_region("rca_points", all.clone());
        labeled
            .branches
            .insert(Vessel::Rca, BTreeMap::from([(0, all)]));
        let centerline = Centerline {
            points: (0..n)
                .map(|i| CenterlinePoint {
                    contour_point: ContourPoint {
                        frame_index: i as u32,
                        point_index: i as u32,
                        x: i as f64,
                        y: 0.0,
                        z: 0.0,
                        aortic: false,
                    },
                    tangent: Vector3::x(),
                    branch_id: 0,
                    radius: 0.0,
                })
                .collect(),
            branch_start_indices: vec![0],
        };
        let frames: Vec<Frame> = (8..=12)
            .map(|x| Frame {
                id: x,
                centroid: (x as f64, 0.0, 0.0),
                lumen: Contour {
                    id: x,
                    original_frame: x,
                    points: Vec::new(),
                    centroid: None,
                    aortic_thickness: None,
                    pulmonary_thickness: None,
                    kind: ContourType::Lumen,
                },
                extras: std::collections::HashMap::new(),
                reference_point: None,
                structures: Vec::new(),
            })
            .collect();

        label_anomalous_region(
            &mut labeled,
            &centerline,
            &frames,
            0,
            &mut Collected::default(),
        )
        .unwrap();

        let column = |i: &usize| i / 2;
        assert!(!labeled.region(region::PROXIMAL).is_empty());
        assert!(!labeled.region(region::ANOMALOUS).is_empty());
        assert!(!labeled.region(region::DISTAL).is_empty());
        assert!(labeled
            .region(region::PROXIMAL)
            .iter()
            .map(column)
            .all(|x| x < 9));
        assert!(labeled
            .region(region::ANOMALOUS)
            .iter()
            .map(column)
            .all(|x| (7..=13).contains(&x)));
        assert!(labeled
            .region(region::DISTAL)
            .iter()
            .map(column)
            .all(|x| x > 11));
        assert!(labeled.region(region::OFF_PATH).is_empty());
        assert!(labeled.region(region::AORTA).is_empty());
        let mut split: Vec<usize> = [region::PROXIMAL, region::ANOMALOUS, region::DISTAL]
            .iter()
            .flat_map(|name| labeled.region(name).to_vec())
            .collect();
        split.sort_unstable();
        assert_eq!(split, labeled.region("rca_points"));
    }
}
