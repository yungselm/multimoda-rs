//! Labels the vertices of a CCTA mesh as aorta, RCA or LCA.

use super::coronary::{
    find_aortic_points, find_centerline_bounded_points, reclassify_labels, split_occluded_points,
    LABEL_AORTA, LABEL_LCA, LABEL_LCA_REMOVED, LABEL_RCA, LABEL_RCA_REMOVED,
};
use super::pullback::clean_up_non_section_points;
use crate::ccta::discretizing::{coord_key, SurfaceMesh};
use crate::ccta::labeled_mesh::{region, LabeledMesh, Vessel};
use crate::io::read_geometrical::{read_mesh, ReadMeshError};
use crate::report::Report;
use crate::types::native::Centerline;
use std::collections::HashSet;
use std::path::Path;

type Coords3 = (f64, f64, f64);

/// The mesh to label, read from the file at `path` with [`read_mesh`]. Says how large the
/// mesh is, or why it could not be read before that error is returned.
pub fn read_ccta_mesh(path: &Path, report: &mut dyn Report) -> Result<SurfaceMesh, ReadMeshError> {
    match read_mesh(path, report) {
        Ok(mesh) => {
            report.info(&format!(
                "Loaded mesh: {} vertices, {} faces",
                mesh.vertices.len(),
                mesh.faces.len()
            ));
            Ok(mesh)
        }
        Err(error) => {
            report.info(&format!(
                "Error reading CCTA mesh from {}: {error}",
                path.display()
            ));
            Err(error)
        }
    }
}

/// Says how large a mesh to label is that was handed over and not read from a file.
pub fn provided_ccta_mesh(mesh: &SurfaceMesh, report: &mut dyn Report) {
    report.info(&format!(
        "Using provided mesh: {} vertices, {} faces",
        mesh.vertices.len(),
        mesh.faces.len()
    ));
}

/// How one coronary is found on the mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct CoronarySettings {
    /// Radius in mm of the sphere rolled along the centerline: vertices inside it are
    /// candidates for the vessel.
    pub sphere_radius_mm: f64,
    /// Whether the vessel leaves the aorta at an acute angle (e.g. an intramural course), so
    /// that its sphere also collects vertices of the aortic wall. They are removed by casting
    /// rays from the centerlines.
    pub acute_takeoff: bool,
    /// Length in mm of the centerline, from its proximal end, examined for those vertices.
    pub takeoff_range_mm: f64,
}

impl Default for CoronarySettings {
    fn default() -> Self {
        Self {
            sphere_radius_mm: 3.0,
            acute_takeoff: false,
            takeoff_range_mm: 60.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LabelSettings {
    pub rca: CoronarySettings,
    pub lca: CoronarySettings,
    /// Step in mm along the coronary centerline between the rays of the occlusion removal.
    pub step_size_mm: f64,
    /// Distance below which a point counts as a vertex when the faces around the coronary
    /// are collected for the occlusion removal.
    pub tolerance: f64,
}

impl Default for LabelSettings {
    fn default() -> Self {
        Self {
            rca: CoronarySettings::default(),
            lca: CoronarySettings::default(),
            step_size_mm: 1.0,
            tolerance: 1e-6,
        }
    }
}

/// Labels every vertex of `mesh` as aorta, RCA or LCA.
///
/// A sphere rolled along each coronary centerline collects its vertices. For a vessel with an
/// acute takeoff the vertices hidden from the centerlines are taken out again and kept as
/// their own region ([`Vessel::removed_region`]). Islands are then cleaned up, first by the
/// labels around each vertex in space and at last by the labels of its neighbours on the mesh.
///
/// The centerlines are used as they are: they have to be oriented, resampled and smoothed.
/// The result has the regions [`region::AORTA`] and, for both coronaries,
/// [`Vessel::points_region`] and [`Vessel::removed_region`]; together they hold every vertex
/// once.
pub fn label_geometry(
    mesh: SurfaceMesh,
    centerline_aorta: &Centerline,
    centerline_rca: &Centerline,
    centerline_lca: &Centerline,
    settings: &LabelSettings,
    report: &mut dyn Report,
) -> Result<LabeledMesh, String> {
    let points: Vec<Coords3> = mesh.vertices.iter().map(|v| (v.x, v.y, v.z)).collect();

    let rca_found = find_centerline_bounded_points(
        centerline_rca.clone(),
        &points,
        settings.rca.sphere_radius_mm,
    )?;
    let lca_found = find_centerline_bounded_points(
        centerline_lca.clone(),
        &points,
        settings.lca.sphere_radius_mm,
    )?;
    report.info(&format!("\nRCA points found: {}", rca_found.len()));
    report.info(&format!("LCA points found: {}", lca_found.len()));

    let mut remove_occluded = |vessel: Vessel,
                               found: Vec<Coords3>,
                               centerline: &Centerline,
                               coronary: &CoronarySettings| {
        if !coronary.acute_takeoff {
            return (found, Vec::new());
        }
        let (kept, removed) = split_occluded_points(
            &points,
            &mesh.faces,
            &found,
            centerline,
            centerline_aorta,
            coronary.takeoff_range_mm,
            settings.step_size_mm,
            settings.tolerance,
            report,
        );
        report.info(&format!(
            "{}: relabeled {} points in intramural course",
            vessel.upper(),
            removed.len()
        ));
        (kept, removed)
    };
    let (rca_kept, rca_removed) =
        remove_occluded(Vessel::Rca, rca_found, centerline_rca, &settings.rca);
    let (lca_kept, lca_removed) =
        remove_occluded(Vessel::Lca, lca_found, centerline_lca, &settings.lca);

    // Coronary points with mostly aortic points around them go to the aorta. The radius and
    // the ratio come from patient data; this only cleans up roughly, the reclassification
    // below does the rest.
    report.info("\nRemoving LCA and RCA island points...");
    report.info(&format!(
        "length before: {}",
        lca_kept.len() + rca_kept.len()
    ));
    let aortic = find_aortic_points(&points, &rca_kept, &lca_kept);
    let (lca_cleaned, aortic) = clean_up_non_section_points(lca_kept, aortic, 2.0, 0.4);
    let (rca_cleaned, _) = clean_up_non_section_points(rca_kept, aortic, 2.0, 0.4);
    report.info(&format!(
        "length after: {}",
        lca_cleaned.len() + rca_cleaned.len()
    ));

    report.info("\nApplying final reclassification based on adjacency map...");
    let mut labels = vec![LABEL_AORTA; points.len()];
    // In this order: a later list takes a vertex from an earlier one.
    for (label, list) in [
        (LABEL_RCA, &rca_cleaned),
        (LABEL_LCA, &lca_cleaned),
        (LABEL_RCA_REMOVED, &rca_removed),
        (LABEL_LCA_REMOVED, &lca_removed),
    ] {
        let listed: HashSet<[u64; 3]> = list.iter().map(|&(x, y, z)| coord_key(x, y, z)).collect();
        for (i, &(x, y, z)) in points.iter().enumerate() {
            if listed.contains(&coord_key(x, y, z)) {
                labels[i] = label;
            }
        }
    }
    let labels = reclassify_labels(&mesh.faces, &labels);

    let mut labeled = LabeledMesh::new(mesh);
    for (label, name) in [
        (LABEL_AORTA, region::AORTA),
        (LABEL_RCA, Vessel::Rca.points_region()),
        (LABEL_LCA, Vessel::Lca.points_region()),
        (LABEL_RCA_REMOVED, Vessel::Rca.removed_region()),
        (LABEL_LCA_REMOVED, Vessel::Lca.removed_region()),
    ] {
        let vertices: Vec<usize> = (0..labels.len()).filter(|&i| labels[i] == label).collect();
        report.info(&format!("{name}:{}", vertices.len()));
        labeled.set_region(name, vertices);
    }
    Ok(labeled)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::report::Collected;
    use crate::types::native::{CenterlinePoint, ContourPoint};
    use nalgebra::Vector3;
    use std::f64::consts::TAU;

    /// A straight centerline from `start` along `direction`, one point per mm.
    fn line(start: [f64; 3], direction: [f64; 3], n: usize) -> Centerline {
        let d = Vector3::from(direction);
        Centerline {
            points: (0..n)
                .map(|i| {
                    let p = Vector3::from(start) + d * i as f64;
                    CenterlinePoint {
                        contour_point: ContourPoint {
                            frame_index: i as u32,
                            point_index: i as u32,
                            x: p.x,
                            y: p.y,
                            z: p.z,
                            aortic: false,
                        },
                        tangent: d,
                        branch_id: 0,
                        radius: 0.0,
                    }
                })
                .collect(),
            branch_start_indices: vec![0],
        }
    }

    /// An open tube of radius `r` around the line from `start` along `direction` (a unit
    /// axis), with `rings` rings 1 mm apart, added to `vertices` and `faces`.
    fn add_tube(
        vertices: &mut Vec<Coords3>,
        faces: &mut Vec<[usize; 3]>,
        start: [f64; 3],
        direction: [f64; 3],
        r: f64,
        rings: usize,
    ) {
        const M: usize = 12;
        let d = Vector3::from(direction);
        let u = if d.x.abs() < 0.9 {
            Vector3::x().cross(&d).normalize()
        } else {
            Vector3::y().cross(&d).normalize()
        };
        let v = d.cross(&u);
        let first = vertices.len();
        for ring in 0..rings {
            let centre = Vector3::from(start) + d * ring as f64;
            for k in 0..M {
                let a = TAU * k as f64 / M as f64;
                let p = centre + (u * a.cos() + v * a.sin()) * r;
                vertices.push((p.x, p.y, p.z));
            }
        }
        for ring in 0..rings - 1 {
            for k in 0..M {
                let a = first + ring * M + k;
                let b = first + ring * M + (k + 1) % M;
                let (c, d) = (a + M, b + M);
                faces.push([a, b, c]);
                faces.push([b, d, c]);
            }
        }
    }

    /// An aorta along z with one coronary leaving it along +x and one along -x. The three
    /// tubes are not connected.
    pub(crate) fn heart() -> (SurfaceMesh, Centerline, Centerline, Centerline) {
        let (mut vertices, mut faces) = (Vec::new(), Vec::new());
        add_tube(
            &mut vertices,
            &mut faces,
            [0.0; 3],
            [0.0, 0.0, 1.0],
            10.0,
            30,
        );
        add_tube(
            &mut vertices,
            &mut faces,
            [20.0, 0.0, 15.0],
            [1.0, 0.0, 0.0],
            1.5,
            20,
        );
        add_tube(
            &mut vertices,
            &mut faces,
            [-20.0, 0.0, 15.0],
            [-1.0, 0.0, 0.0],
            1.5,
            20,
        );
        (
            SurfaceMesh::new(&vertices, faces).unwrap(),
            line([0.0; 3], [0.0, 0.0, 1.0], 30),
            line([20.0, 0.0, 15.0], [1.0, 0.0, 0.0], 20),
            line([-20.0, 0.0, 15.0], [-1.0, 0.0, 0.0], 20),
        )
    }

    #[test]
    fn test_labels_each_tube_as_its_vessel() {
        let (mesh, aorta, rca, lca) = heart();
        let mut report = Collected::default();
        let labeled = label_geometry(
            mesh,
            &aorta,
            &rca,
            &lca,
            &LabelSettings::default(),
            &mut report,
        )
        .unwrap();

        let aorta_vertices: Vec<usize> = (0..360).collect();
        let rca_vertices: Vec<usize> = (360..600).collect();
        let lca_vertices: Vec<usize> = (600..840).collect();
        assert_eq!(labeled.region(region::AORTA), aorta_vertices);
        assert_eq!(labeled.region("rca_points"), rca_vertices);
        assert_eq!(labeled.region("lca_points"), lca_vertices);
        assert!(labeled.region("rca_removed_points").is_empty());
        assert!(labeled.region("lca_removed_points").is_empty());
        assert!(labeled.branches.is_empty());
    }

    #[test]
    fn test_reports_what_the_python_function_printed() {
        let (mesh, aorta, rca, lca) = heart();
        let mut report = Collected::default();
        label_geometry(
            mesh,
            &aorta,
            &rca,
            &lca,
            &LabelSettings::default(),
            &mut report,
        )
        .unwrap();
        assert_eq!(
            report.infos,
            [
                "\nRCA points found: 240",
                "LCA points found: 240",
                "\nRemoving LCA and RCA island points...",
                "length before: 480",
                "length after: 480",
                "\nApplying final reclassification based on adjacency map...",
                "aorta_points:360",
                "rca_points:240",
                "lca_points:240",
                "rca_removed_points:0",
                "lca_removed_points:0",
            ]
        );
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn test_every_vertex_gets_one_label() {
        let (mesh, aorta, rca, lca) = heart();
        let n = mesh.vertices.len();
        // Spheres wide enough to reach the aortic wall, and the occlusion removal on.
        let settings = LabelSettings {
            rca: CoronarySettings {
                sphere_radius_mm: 11.0,
                acute_takeoff: true,
                takeoff_range_mm: 10.0,
            },
            lca: CoronarySettings {
                sphere_radius_mm: 11.0,
                ..CoronarySettings::default()
            },
            ..LabelSettings::default()
        };
        let mut report = Collected::default();
        let labeled = label_geometry(mesh, &aorta, &rca, &lca, &settings, &mut report).unwrap();

        let mut all: Vec<usize> = labeled.regions.values().flatten().copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..n).collect::<Vec<_>>());
        assert!(report
            .infos
            .iter()
            .any(|m| m.starts_with("RCA: relabeled ")));
        assert!(!report
            .infos
            .iter()
            .any(|m| m.starts_with("LCA: relabeled ")));
    }

    #[test]
    fn test_fails_without_a_centerline() {
        let (mesh, aorta, rca, _) = heart();
        let empty = Centerline {
            points: Vec::new(),
            branch_start_indices: vec![0],
        };
        let result = label_geometry(
            mesh,
            &aorta,
            &rca,
            &empty,
            &LabelSettings::default(),
            &mut Collected::default(),
        );
        assert!(result.unwrap_err().contains("is empty"));
    }
}
