//! Cutting a labelled mesh at the plane of a slice, with its labels kept in step.

use crate::ccta::discretizing::cutting::{cut_mesh_at_plane, CutPlane, Keep};
use crate::ccta::discretizing::SurfaceMesh;
use crate::ccta::labeled_mesh::{LabeledMesh, Vessel};
use crate::report::Report;
use crate::types::native::{Centerline, Contour, DiscretizedVesselTree};
use std::collections::BTreeSet;

/// A labelled mesh cut by [`cut_labeled_mesh`].
#[derive(Debug, Clone, PartialEq)]
pub struct LabeledCut {
    /// The cut mesh with every label and rim carried over to it.
    pub labeled: LabeledMesh,
    /// The ring vertices on the plane, in order.
    pub ring: Vec<usize>,
    /// The cap closing the ring as a mesh of its own (the ring in order, then the centre),
    /// `None` when the cut was left open.
    pub cap: Option<SurfaceMesh>,
    /// Whether the side along the plane normal stayed.
    pub kept_distal: bool,
    /// Vertices of the input mesh that stayed.
    pub n_kept: usize,
}

/// Cuts the mesh at `plane` (see [`cut_mesh_at_plane`], which is given `search_radius_factor`
/// times the plane's radius to search in) and carries the labels over: vertices that were
/// cut away leave them, and the new vertices of the ring and the cap join the labels most of
/// the ring's kept neighbours carry. With `cap` false the ring is left open.
pub fn cut_labeled_mesh(
    labeled: &LabeledMesh,
    plane: &CutPlane,
    keep: Keep,
    search_radius_factor: f64,
    snap_fraction: f64,
    cap: bool,
) -> Result<LabeledCut, String> {
    let cut = cut_mesh_at_plane(
        &labeled.mesh,
        plane,
        search_radius_factor * plane.radius,
        keep,
        snap_fraction,
    )?;
    let mut faces = cut.faces;
    if !cap {
        faces.retain(|face| !face.contains(&cut.centroid));
    }

    let n = cut.vertices.len();
    let mut kept = vec![false; n];
    for &new in cut.old_to_new.iter().flatten() {
        kept[new] = true;
    }
    let n_kept = kept.iter().filter(|&&k| k).count();
    let added: Vec<usize> = (0..n)
        .filter(|&v| !kept[v] && (cap || v != cut.centroid))
        .collect();

    // The kept vertices next to the ring decide which labels the new vertices get.
    let mut on_ring = vec![false; n];
    for &v in &cut.ring {
        on_ring[v] = true;
    }
    let neighbours: BTreeSet<usize> = faces
        .iter()
        .filter(|face| face.iter().any(|&v| on_ring[v]))
        .flatten()
        .copied()
        .filter(|&v| kept[v] && !on_ring[v])
        .collect();

    let cap_mesh = cap.then(|| {
        let order: Vec<usize> = cut.ring.iter().copied().chain([cut.centroid]).collect();
        let mut local = vec![usize::MAX; n];
        for (i, &v) in order.iter().enumerate() {
            local[v] = i;
        }
        SurfaceMesh {
            vertices: order.iter().map(|&v| cut.vertices[v]).collect(),
            faces: cut.cap_faces.iter().map(|f| f.map(|v| local[v])).collect(),
        }
    });

    let mesh = SurfaceMesh {
        vertices: cut.vertices,
        faces,
    };
    let mut carried = labeled.carried_to(mesh, &cut.old_to_new);
    for label in carried.labels_mut() {
        let shared = label.iter().filter(|v| neighbours.contains(v)).count();
        if 2 * shared > neighbours.len() {
            label.extend(&added);
            label.sort_unstable();
            label.dedup();
        }
    }

    let mut ring = cut.ring;
    if !cap {
        // Without its faces the centre of the cap is no part of the mesh.
        let mut used = vec![false; n];
        for &v in carried.mesh.faces.iter().flatten() {
            used[v] = true;
        }
        let mut new_index = vec![None; n];
        let mut vertices = Vec::new();
        for v in (0..n).filter(|&v| used[v]) {
            new_index[v] = Some(vertices.len());
            vertices.push(carried.mesh.vertices[v]);
        }
        let faces = carried
            .mesh
            .faces
            .iter()
            .map(|face| face.map(|v| new_index[v].unwrap_or(0)))
            .collect();
        carried = carried.carried_to(SurfaceMesh { vertices, faces }, &new_index);
        ring = ring.iter().filter_map(|&v| new_index[v]).collect();
    }

    Ok(LabeledCut {
        labeled: carried,
        ring,
        cap: cap_mesh,
        kept_distal: cut.kept_distal,
        n_kept,
    })
}

/// A vessel of the discretized tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeVessel {
    Aorta,
    Coronary(Vessel),
}

impl TreeVessel {
    /// `"aorta"`, `"rca"` or `"lca"`.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "aorta" => Ok(Self::Aorta),
            _ => Vessel::from_name(name)
                .map(Self::Coronary)
                .ok_or_else(|| format!("vessel must be 'aorta', 'rca' or 'lca', got '{name}'")),
        }
    }

    /// As messages write it: `"aorta"`, `"RCA"` or `"LCA"`.
    fn written(self) -> &'static str {
        match self {
            Self::Aorta => "aorta",
            Self::Coronary(vessel) => vessel.upper(),
        }
    }
}

/// Why [`cut_at_slice`] could not cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SliceError {
    /// The slice index is beyond the slices of the vessel.
    OutOfRange(String),
    /// Anything else: no such branch, no ring to cut, a centerline that does not fit.
    Invalid(String),
}

impl std::fmt::Display for SliceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfRange(message) | Self::Invalid(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for SliceError {}

impl From<String> for SliceError {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}

/// The slice `slice_idx` of a vessel of the tree: an index into the contours of the aorta or
/// of branch `branch_id` of a coronary, counted from the distal end when negative.
pub fn tree_slice(
    tree: &DiscretizedVesselTree,
    vessel: TreeVessel,
    branch_id: u32,
    slice_idx: isize,
) -> Result<&Contour, SliceError> {
    let contours = match vessel {
        TreeVessel::Aorta => &tree.discretized_aorta,
        TreeVessel::Coronary(coronary) => {
            let branches = match coronary {
                Vessel::Rca => &tree.rca,
                Vessel::Lca => &tree.lca,
            };
            let branch = branches.get(&branch_id).ok_or_else(|| {
                let ids: Vec<u32> = branches.keys().copied().collect();
                SliceError::Invalid(format!(
                    "{} has no branch {branch_id} (branches {ids:?})",
                    coronary.upper()
                ))
            })?;
            &branch.contours
        }
    };
    let n = contours.len() as isize;
    if !(-n <= slice_idx && slice_idx < n) {
        return Err(SliceError::OutOfRange(format!(
            "slice_idx {slice_idx} out of range ({n} slices)"
        )));
    }
    Ok(&contours[slice_idx.rem_euclid(n) as usize])
}

/// A mesh and its centerline cut by [`cut_at_slice`].
#[derive(Debug, Clone, PartialEq)]
pub struct SliceCut {
    pub labeled: LabeledMesh,
    pub centerline: Centerline,
    /// The cap as a mesh of its own, for export: the ring in order, then the centre, with the
    /// faces pointing out of the kept mesh.
    pub cap: SurfaceMesh,
}

/// Cuts the mesh and `centerline` at a slice of the tree and closes the cut with a flat cap.
///
/// Only the plane of the slice is taken from the tree, so the mesh may have been scaled,
/// smoothed or remeshed since it was discretized. Only the vessel ring around the slice
/// centre is cut; branches leaving the dropped part are dropped with it. The centerline (the
/// whole one of this vessel, which the tree was discretized with) is cut at the slice centre
/// on the same side, so its new end lies on the cap. Branches that went with the dropped part
/// are removed from the centerline and the branch labels, the others keep their id.
///
/// Fails if no closed ring of the mesh encloses the slice centre (the plane cuts a junction),
/// the ring does not separate the mesh or is not star-shaped around its centroid, the slice
/// centre is further from the centerline than the slice radius, or the kept part would be
/// cut off from the rest of the centerline.
pub fn cut_at_slice(
    labeled: &LabeledMesh,
    tree: &DiscretizedVesselTree,
    centerline: &Centerline,
    vessel: TreeVessel,
    slice_idx: isize,
    branch_id: u32,
    keep: Keep,
    search_radius_factor: f64,
    snap_fraction: f64,
    report: &mut dyn Report,
) -> Result<SliceCut, SliceError> {
    let branch_id = match vessel {
        TreeVessel::Aorta => 0,
        TreeVessel::Coronary(_) => branch_id,
    };
    let plane = CutPlane::from_contour(tree_slice(tree, vessel, branch_id, slice_idx)?)?;
    let cut = cut_labeled_mesh(
        labeled,
        &plane,
        keep,
        search_radius_factor,
        snap_fraction,
        true,
    )?;

    // The centerline is cut on the side the mesh kept, and ends on the slice centre.
    let mut shortened = centerline.clone();
    let removed = shortened.cut_branch(branch_id, plane.origin, cut.kept_distal, plane.radius)?;

    let mut cut_mesh = cut.labeled;
    if let TreeVessel::Coronary(coronary) = vessel {
        if let Some(split) = cut_mesh.branches.get_mut(&coronary) {
            split.retain(|k, _| !removed.contains(k));
        }
    }
    let mut message =
        format!(
        "Cut {} at slice {slice_idx}: kept the {} side, {} of {} vertices, cap with {} ring points",
        vessel.written(),
        if cut.kept_distal { "distal" } else { "proximal" },
        cut.n_kept,
        labeled.mesh.vertices.len(),
        cut.ring.len(),
    );
    if !removed.is_empty() {
        message.push_str(&format!(", removed branch(es) {removed:?}"));
    }
    report.info(&message);

    Ok(SliceCut {
        labeled: cut_mesh,
        centerline: shortened,
        cap: cut.cap.unwrap_or_else(|| SurfaceMesh {
            vertices: Vec::new(),
            faces: Vec::new(),
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::super::boundary::open_boundary_edges;
    use super::super::branch::tests::{branched_tube, centerline};
    use super::*;
    use crate::ccta::labeled_mesh::region;
    use crate::report::Collected;
    use crate::types::native::{ContourPoint, ContourType, DiscretizedBranch};
    use nalgebra::Vector3;
    use std::collections::BTreeMap;
    use std::f64::consts::TAU;

    /// A circle of radius 2 around `centre` in the plane across `axis` (x or z), as a slice.
    fn slice(centre: Vector3<f64>, along_x: bool) -> Contour {
        let points = (0..40)
            .map(|i| {
                let a = TAU * i as f64 / 40.0;
                let offset = if along_x {
                    Vector3::new(0.0, 1.2 * a.cos(), 1.2 * a.sin())
                } else {
                    Vector3::new(2.0 * a.cos(), 2.0 * a.sin(), 0.0)
                };
                let p = centre + offset;
                ContourPoint {
                    frame_index: 0,
                    point_index: i as u32,
                    x: p.x,
                    y: p.y,
                    z: p.z,
                    aortic: false,
                }
            })
            .collect();
        Contour {
            id: 0,
            original_frame: 0,
            points,
            centroid: Some((centre.x, centre.y, centre.z)),
            aortic_thickness: None,
            pulmonary_thickness: None,
            kind: ContourType::Lumen,
        }
    }

    /// Slices of the branched tube: the main vessel every mm from z = 1 to 9, branch 1 at
    /// x = 3.25, 4.25 and 5.25.
    fn tree() -> DiscretizedVesselTree {
        let main = (1..=9)
            .map(|z| slice(Vector3::new(0.0, 0.0, z as f64 + 0.25), false))
            .collect();
        let side = [3.25, 4.25, 5.25]
            .map(|x| slice(Vector3::new(x, 0.0, 5.0), true))
            .to_vec();
        let branch = |contours| DiscretizedBranch {
            contours,
            ..Default::default()
        };
        DiscretizedVesselTree {
            discretized_aorta: Vec::new(),
            spacing: 1.0,
            rca: BTreeMap::from([(0, branch(main)), (1, branch(side))]),
            lca: BTreeMap::new(),
            ao_rca: (0.0, 0.0, 0.0),
            ao_lca: (0.0, 0.0, 0.0),
            pts_cusp_rcc: None,
            pts_cusp_lcc: None,
            pts_cusp_acc: None,
            index_stj_slice: None,
            index_aa: None,
        }
    }

    fn rca() -> TreeVessel {
        TreeVessel::Coronary(Vessel::Rca)
    }

    #[test]
    fn test_main_vessel_is_cut_flat_and_capped_and_the_branch_beyond_goes() {
        let labeled = branched_tube();
        let mut report = Collected::default();
        // Slice 1 lies at z = 2.25, below the side branch: keeping the proximal side drops it.
        let cut = cut_at_slice(
            &labeled,
            &tree(),
            &centerline(),
            rca(),
            1,
            0,
            Keep::Proximal,
            2.0,
            0.2,
            &mut report,
        )
        .unwrap();

        let mesh = &cut.labeled.mesh;
        let used: BTreeSet<usize> = mesh.faces.iter().flatten().copied().collect();
        assert!(used.iter().all(|&v| mesh.vertices[v].z <= 2.25 + 1e-9));
        // One end of the tube is open, the cut is closed.
        assert_eq!(open_boundary_edges(&mesh.faces).len(), 24);
        assert_eq!(
            cut.labeled.branches[&Vessel::Rca]
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            [0]
        );
        assert_eq!(cut.centerline.branch_ids(), [0]);
        let end = cut.centerline.points.last().unwrap().contour_point;
        assert_eq!((end.x, end.y, end.z), (0.0, 0.0, 2.25));

        // The cap: the ring on the plane and its centre, labelled like the wall next to it.
        let ring = cut.cap.vertices.len() - 1;
        assert_eq!(cut.cap.faces.len(), ring);
        assert!(cut.cap.vertices.iter().all(|v| (v.z - 2.25).abs() < 1e-9));
        let on_plane: Vec<usize> = (0..mesh.vertices.len())
            .filter(|&v| used.contains(&v) && (mesh.vertices[v].z - 2.25).abs() < 1e-9)
            .collect();
        assert_eq!(on_plane.len(), ring + 1);
        for label in [
            cut.labeled.region("rca_points"),
            cut.labeled.region(region::DISTAL),
            &cut.labeled.branches[&Vessel::Rca][&0],
        ] {
            assert!(on_plane.iter().all(|v| label.contains(v)));
            assert!(label.windows(2).all(|w| w[0] < w[1]));
        }
        assert_eq!(report.infos.len(), 1);
        assert!(
            report.infos[0].starts_with("Cut RCA at slice 1: kept the proximal side, "),
            "{}",
            report.infos[0]
        );
        assert!(report.infos[0].ends_with(", removed branch(es) [1]"));
    }

    #[test]
    fn test_side_branch_is_cut_and_the_larger_side_is_the_vessel() {
        let labeled = branched_tube();
        let mut report = Collected::default();
        let cut = cut_at_slice(
            &labeled,
            &tree(),
            &centerline(),
            rca(),
            -2,
            1,
            Keep::Larger,
            2.0,
            0.2,
            &mut report,
        )
        .unwrap();
        let mesh = &cut.labeled.mesh;
        let used: BTreeSet<usize> = mesh.faces.iter().flatten().copied().collect();
        assert!(used.iter().all(|&v| mesh.vertices[v].x <= 4.25 + 1e-9));
        assert_eq!(open_boundary_edges(&mesh.faces).len(), 48);
        assert_eq!(cut.centerline.branch_ids(), [0, 1]);
        let end = cut.centerline.points.last().unwrap().contour_point;
        assert_eq!((end.x, end.y, end.z), (4.25, 0.0, 5.0));
        // The cap is labelled as the side branch, not as the main vessel.
        let centre = mesh.vertices.len() - 1;
        assert!(cut.labeled.branches[&Vessel::Rca][&1].contains(&centre));
        assert!(!cut.labeled.branches[&Vessel::Rca][&0].contains(&centre));
        assert!(report.infos[0].contains("kept the proximal side"));
        assert!(!report.infos[0].contains("removed branch"));
    }

    #[test]
    fn test_open_cut_has_a_rim_and_no_centre() {
        let mut labeled = branched_tube();
        labeled.rims = vec![vec![0, 1, 2], vec![20 * 24, 20 * 24 + 1]];
        let plane = CutPlane::from_contour(&tree().rca[&0].contours[1]).unwrap();
        let capped = cut_labeled_mesh(&labeled, &plane, Keep::Proximal, 2.0, 0.2, true).unwrap();
        let open = cut_labeled_mesh(&labeled, &plane, Keep::Proximal, 2.0, 0.2, false).unwrap();

        assert!(open.cap.is_none() && capped.cap.is_some());
        assert_eq!(open.n_kept, capped.n_kept);
        assert_eq!(open.ring.len(), capped.ring.len());
        // The unused vertices (the centre of the cap, and here the hole's) are gone.
        let used: BTreeSet<usize> = open.labeled.mesh.faces.iter().flatten().copied().collect();
        assert_eq!(used.len(), open.labeled.mesh.vertices.len());
        // The ring is the open edge at the plane.
        let edges = open_boundary_edges(&open.labeled.mesh.faces);
        assert_eq!(edges.len(), 24 + open.ring.len());
        for i in 0..open.ring.len() {
            let (a, b) = (open.ring[i], open.ring[(i + 1) % open.ring.len()]);
            assert!(edges.contains(&[a.min(b), a.max(b)]));
            assert!((open.labeled.mesh.vertices[a].z - 2.25).abs() < 1e-9);
        }
        // A rim follows the mesh: its vertices are renumbered, what was cut away leaves it.
        for cut in [&open, &capped] {
            let rims = &cut.labeled.rims;
            assert_eq!(rims.len(), 2);
            assert!(rims[1].is_empty());
            let places: Vec<_> = rims[0]
                .iter()
                .map(|&v| cut.labeled.mesh.vertices[v])
                .collect();
            assert_eq!(places, labeled.mesh.vertices[..3]);
        }
    }

    #[test]
    fn test_slices_are_found_by_vessel_branch_and_index() {
        let tree = tree();
        let centre =
            |vessel, branch, idx| tree_slice(&tree, vessel, branch, idx).map(|c| c.centroid);
        assert_eq!(centre(rca(), 0, 0), Ok(Some((0.0, 0.0, 1.25))));
        assert_eq!(centre(rca(), 0, -1), Ok(Some((0.0, 0.0, 9.25))));
        assert_eq!(centre(rca(), 1, -3), Ok(Some((3.25, 0.0, 5.0))));
        assert_eq!(
            centre(rca(), 0, 9),
            Err(SliceError::OutOfRange(
                "slice_idx 9 out of range (9 slices)".to_string()
            ))
        );
        assert!(matches!(
            centre(rca(), 0, -10),
            Err(SliceError::OutOfRange(_))
        ));
        assert_eq!(
            centre(rca(), 5, 0),
            Err(SliceError::Invalid(
                "RCA has no branch 5 (branches [0, 1])".to_string()
            ))
        );
        assert_eq!(
            centre(TreeVessel::Coronary(Vessel::Lca), 0, 0),
            Err(SliceError::Invalid(
                "LCA has no branch 0 (branches [])".to_string()
            ))
        );
        assert!(matches!(
            centre(TreeVessel::Aorta, 3, 0),
            Err(SliceError::OutOfRange(_))
        ));

        assert_eq!(TreeVessel::from_name("aorta"), Ok(TreeVessel::Aorta));
        assert_eq!(
            TreeVessel::from_name("lca"),
            Ok(TreeVessel::Coronary(Vessel::Lca))
        );
        assert_eq!(
            TreeVessel::from_name("pulmonary"),
            Err("vessel must be 'aorta', 'rca' or 'lca', got 'pulmonary'".to_string())
        );
    }

    #[test]
    fn test_a_cut_that_cannot_be_made_is_an_error() {
        let labeled = branched_tube();
        let mut report = Collected::default();
        let mut cut = |centerline: &Centerline, idx, branch, keep| {
            cut_at_slice(
                &labeled,
                &tree(),
                centerline,
                rca(),
                idx,
                branch,
                keep,
                2.0,
                0.2,
                &mut report,
            )
            .map(|_| ())
        };
        assert!(cut(&centerline(), 3, 0, Keep::Larger).is_ok());
        // Keeping the tip of the side branch would cut it off from its junction.
        let err = cut(&centerline(), 1, 1, Keep::Distal).unwrap_err();
        assert!(err.to_string().contains("drops the junction"), "{err}");
        // A centerline that runs elsewhere.
        let mut moved = centerline();
        for p in &mut moved.points {
            p.contour_point.y += 30.0;
        }
        let err = cut(&moved, 3, 0, Keep::Larger).unwrap_err();
        assert!(err.to_string().contains("mm from branch 0"), "{err}");
    }
}
