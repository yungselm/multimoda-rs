//! The CCTA workflow in four calls: label the mesh, scale it to the pullback, stitch the
//! pullback in, and build a wall mesh.
//!
//! One function for each convenience function of the Python module
//! `multimodars/ccta/__init__.py`, under the same name. Each chains steps that can also be
//! called one by one, in the order and with the settings the Python function used, and adds
//! no computation of its own.

use std::collections::BTreeMap;
use std::fmt;

use crate::ccta::discretizing::SurfaceMesh;
use crate::ccta::labeled_mesh::{region, LabeledMesh, Vessel};
use crate::ccta::labeling::{self, LabelSettings};
use crate::ccta::postprocessing::manual_hole_fill;
use crate::ccta::regions::{keep_regions, remove_regions};
use crate::ccta::scaling::{self, RemovedPointsError};
use crate::ccta::stitching::side_branches::concatenate;
use crate::ccta::stitching::stitch::{
    stitch_ccta_to_intravascular, StitchSettings, StitchTree, Stitched,
};
use crate::report::Report;
use crate::types::native::{Centerline, Frame, Geometry};

/// Default radius in mm of the sphere [`label`] splits a vessel into its branches with, the
/// default of [`labeling::label_branches`].
pub const BRANCH_SPHERE_RADIUS_MM: f64 = 3.0;

/// Frames at the distal and at the proximal end of the pullback that [`scale`] compares the
/// ends of the anomalous segment with (see [`scaling::find_distal_and_proximal_scaling`]).
pub const DISTAL_FRAMES: usize = 3;
pub const PROXIMAL_FRAMES: usize = 2;

/// Rings [`stitch`] reduces the opening of the removal to: a rim at each end of the removed
/// segment.
pub const STITCH_BOUNDARIES: usize = 2;

/// Rings [`create_wall_mesh`] reduces the rim of each part it takes from the mesh to.
const PART_BOUNDARIES: usize = 1;

/// Why a pipeline stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum PipelineError {
    /// The mesh has no label of this name (a `KeyError` in Python).
    MissingLabel(String),
    /// A step failed (a `ValueError` in Python).
    Failed(String),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PipelineError::MissingLabel(name) => write!(f, "the mesh has no label '{name}'"),
            PipelineError::Failed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for PipelineError {}

impl From<String> for PipelineError {
    fn from(message: String) -> Self {
        PipelineError::Failed(message)
    }
}

impl From<RemovedPointsError> for PipelineError {
    fn from(error: RemovedPointsError) -> Self {
        match error {
            RemovedPointsError::MissingLabel(name) => PipelineError::MissingLabel(name),
            ambiguous => PipelineError::Failed(ambiguous.to_string()),
        }
    }
}

/// The vertices of a region that has to be there, also if it is empty.
fn labelled<'a>(labeled: &'a LabeledMesh, name: &str) -> Result<&'a [usize], PipelineError> {
    labeled
        .regions
        .get(name)
        .map(Vec::as_slice)
        .ok_or_else(|| PipelineError::MissingLabel(name.to_string()))
}

// ---------------------------------------------------------------------------
// label
// ---------------------------------------------------------------------------

/// What [`label`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct Labelled {
    pub labeled: LabeledMesh,
    /// The centerlines as they were used: the aorta oriented by its highest point, the
    /// coronaries oriented to the aorta.
    pub centerline_aorta: Centerline,
    pub centerline_rca: Centerline,
    pub centerline_lca: Centerline,
}

/// Labels the vertices of a CCTA mesh: aorta and coronaries, each coronary by branch, and
/// for a vessel with an acute takeoff the pullback branch by proximal, anomalous and distal.
///
/// The centerlines are oriented first, the aorta by its highest point and the coronaries to
/// the aorta. They are otherwise used as they are: trim, resample and smooth them before
/// ([`crate::ccta::centerline_prep::prepare_centerline`]). Then
/// [`labeling::label_geometry`], [`labeling::label_branches`] for both coronaries (with a
/// sphere of `branch_sphere_radius_mm`, by default [`BRANCH_SPHERE_RADIUS_MM`]; the spheres
/// of `settings` are the ones the vessels are found with) and, if a vessel of `settings`
/// has an acute takeoff,
/// [`labeling::label_anomalous_region`] for branch `branch_id` of that vessel (the RCA if
/// both have one) with the `frames` aligned to it. Without an acute takeoff `frames` and
/// `branch_id` are not used.
#[allow(clippy::too_many_arguments)]
pub fn label(
    mesh: SurfaceMesh,
    centerline_aorta: &Centerline,
    centerline_rca: &Centerline,
    centerline_lca: &Centerline,
    frames: &[Frame],
    settings: &LabelSettings,
    branch_sphere_radius_mm: f64,
    branch_id: u32,
    report: &mut dyn Report,
) -> Result<Labelled, String> {
    let mut centerline_aorta = centerline_aorta.clone();
    centerline_aorta.orient_by_max_z();
    let mut centerline_rca = centerline_rca.clone();
    centerline_rca.orient_to_reference(&centerline_aorta);
    let mut centerline_lca = centerline_lca.clone();
    centerline_lca.orient_to_reference(&centerline_aorta);

    let mut labeled = labeling::label_geometry(
        mesh,
        &centerline_aorta,
        &centerline_rca,
        &centerline_lca,
        settings,
        report,
    )?;
    for (vessel, centerline) in [
        (Vessel::Rca, &centerline_rca),
        (Vessel::Lca, &centerline_lca),
    ] {
        labeling::label_branches(
            &mut labeled,
            centerline,
            Some(vessel),
            branch_sphere_radius_mm,
            report,
        )?;
    }
    if settings.rca.acute_takeoff || settings.lca.acute_takeoff {
        let pullback = if settings.rca.acute_takeoff {
            &centerline_rca
        } else {
            &centerline_lca
        };
        labeling::label_anomalous_region(&mut labeled, pullback, frames, branch_id, report)?;
    }

    Ok(Labelled {
        labeled,
        centerline_aorta,
        centerline_rca,
        centerline_lca,
    })
}

// ---------------------------------------------------------------------------
// scale
// ---------------------------------------------------------------------------

/// Scales the distal, the aortic and the proximal region of the mesh to the pullback, in
/// this order. Only vertices move: every label names the same vertices afterwards.
///
/// The adjustments are found first, on the mesh as it is: proximal and distal by
/// [`scaling::find_distal_and_proximal_scaling`] from the anomalous region and the first
/// [`PROXIMAL_FRAMES`] and last [`DISTAL_FRAMES`] frames, aortic by
/// [`scaling::find_aorta_scaling`] from the vertices taken out of the coronary of the
/// pullback where it runs in the aortic wall. Each region is then moved by
/// [`scaling::scale_region_centerline_morphing`]: distal and proximal around `cl_vessel`, a
/// labelled vertex around its own branch, and the aorta with the vertices taken out of
/// both coronaries around `cl_aorta`.
///
/// `vessel` is the coronary of the pullback. Without it, it is found from the labels: the
/// vessel vertices were taken out of ([`scaling::vessel_of_removed_points`]) for the aortic
/// scaling, the vessel `cl_vessel` runs in ([`labeling::vessel_of_centerline`]) for the
/// branch labels. It has to be given if vertices were taken out of both coronaries.
///
/// Only the pullback branch is scaled: branches off the pullback path keep their size.
///
/// Fails with [`PipelineError::MissingLabel`] if the mesh has no anomalous, distal, proximal
/// or aorta region or no region of vertices taken out of a coronary, and if a step fails. A
/// step that fails after another has moved a region leaves that region moved.
pub fn scale(
    labeled: &mut LabeledMesh,
    cl_vessel: &Centerline,
    cl_aorta: &Centerline,
    frames: &[Frame],
    vessel: Option<Vessel>,
    report: &mut dyn Report,
) -> Result<(), PipelineError> {
    let anomalous = labeled.coords(labelled(labeled, region::ANOMALOUS)?);
    let (proximal_scaling, distal_scaling) = scaling::find_distal_and_proximal_scaling(
        frames,
        cl_vessel,
        &anomalous,
        DISTAL_FRAMES,
        PROXIMAL_FRAMES,
        report,
    )?;

    let removed_from = scaling::vessel_of_removed_points(vessel, |vessel| {
        labeled.regions.get(vessel.removed_region()).map(Vec::len)
    })?;
    let removed = labelled(labeled, removed_from.removed_region())?;
    let aortic_scaling =
        scaling::find_aorta_scaling(frames, cl_aorta, &labeled.coords(removed), report)?;

    let vessel = match vessel {
        Some(vessel) => vessel,
        None => labeling::vessel_of_centerline(labeled, cl_vessel)?,
    };
    let branches = labeled.branches.get(&vessel).cloned().unwrap_or_default();
    let no_branches = BTreeMap::new();

    let distal = labelled(labeled, region::DISTAL)?.to_vec();
    labeled.mesh.vertices = scaling::scale_region_centerline_morphing(
        &labeled.mesh.vertices,
        &distal,
        cl_vessel,
        distal_scaling,
        Some(&branches),
        report,
    )?;

    // The vertices taken out of a coronary lie in the aortic wall and move with it.
    let mut aortic = labelled(labeled, region::AORTA)?.to_vec();
    for vessel in Vessel::ALL {
        aortic.extend(labeled.region(vessel.removed_region()));
    }
    labeled.mesh.vertices = scaling::scale_region_centerline_morphing(
        &labeled.mesh.vertices,
        &aortic,
        cl_aorta,
        aortic_scaling,
        Some(&no_branches),
        report,
    )?;

    let proximal = labelled(labeled, region::PROXIMAL)?.to_vec();
    labeled.mesh.vertices = scaling::scale_region_centerline_morphing(
        &labeled.mesh.vertices,
        &proximal,
        cl_vessel,
        proximal_scaling,
        Some(&branches),
        report,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// stitch
// ---------------------------------------------------------------------------

/// What [`stitch`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct StitchedMesh {
    /// The mesh and its labels after the regions were removed, which is what was stitched.
    /// `None` if the regions hold no vertex: then the mesh was stitched as it was given.
    pub removed: Option<LabeledMesh>,
    /// The stitch, the holes left in its `mesh` filled.
    pub stitched: Stitched,
}

/// Stitches the intravascular geometry into the CCTA mesh.
///
/// The regions `region_remove` are cut out of the mesh with [`remove_regions`], which leaves
/// a rim at each end of the removed segment ([`STITCH_BOUNDARIES`] rings). The rest is
/// joined to `geometry` by [`stitch_ccta_to_intravascular`], and the holes still open are
/// closed by [`manual_hole_fill`]. The result is not remeshed or smoothed (see
/// [`crate::ccta::postprocessing::postprocess_stitched_mesh`]).
///
/// Only the pullback branch is cut. A branch leaving the removed segment is cut off from the
/// vessel: with `tree` it is joined to the intravascular wall, without it stays loose.
///
/// If the regions hold no vertex, `labeled` is stitched as it is, with the rims it has.
pub fn stitch(
    labeled: &LabeledMesh,
    geometry: &Geometry,
    region_remove: &[&str],
    tree: Option<&StitchTree>,
    settings: &StitchSettings,
    report: &mut dyn Report,
) -> Result<StitchedMesh, String> {
    let removed = remove_regions(labeled, region_remove, Some(STITCH_BOUNDARIES), report);
    let mut stitched = stitch_ccta_to_intravascular(
        geometry,
        removed.as_ref().unwrap_or(labeled),
        tree,
        settings,
        report,
    )?;
    stitched.mesh = manual_hole_fill(&stitched.mesh);
    Ok(StitchedMesh { removed, stitched })
}

// ---------------------------------------------------------------------------
// create_wall_mesh
// ---------------------------------------------------------------------------

/// `mesh` with the vertices of `region` moved by `adjustment` mm around `centerline`.
fn scaled(
    mesh: SurfaceMesh,
    region: &[usize],
    centerline: &Centerline,
    adjustment: f64,
    report: &mut dyn Report,
) -> Result<SurfaceMesh, PipelineError> {
    let vertices = scaling::scale_region_centerline_morphing(
        &mesh.vertices,
        region,
        centerline,
        adjustment,
        Some(&BTreeMap::new()),
        report,
    )?;
    Ok(SurfaceMesh {
        vertices,
        faces: mesh.faces,
    })
}

/// A mesh of the vessel walls: the aorta and the two coronaries, each scaled outwards around
/// its centerline, one after the other in one mesh. The parts are not joined.
///
/// The aorta is the aorta region with the vertices taken out of both coronaries, its ostia
/// closed by [`manual_hole_fill`]. With `frames` it is scaled by what
/// [`scaling::find_aortic_wall_scaling`] finds, which is made for an anomalous coronary;
/// `aortic_scaling` is then not used. Without frames it is scaled by `aortic_scaling`. Each
/// coronary is scaled by `coronary_scaling`. All of them are radius adjustments in mm.
///
/// A part whose regions hold no vertex is the whole mesh instead: scaled as a whole for the
/// aorta, not scaled for a coronary. The labels of `labeled` do not fit the returned mesh.
///
/// Fails if neither `frames` nor `aortic_scaling` is given, with
/// [`PipelineError::MissingLabel`] if frames are given and the mesh has no aorta region or
/// if it has no region of a coronary, and if a step fails.
#[allow(clippy::too_many_arguments)]
pub fn create_wall_mesh(
    labeled: &LabeledMesh,
    frames: Option<&[Frame]>,
    cl_aorta: &Centerline,
    cl_rca: &Centerline,
    cl_lca: &Centerline,
    aortic_scaling: Option<f64>,
    coronary_scaling: f64,
    report: &mut dyn Report,
) -> Result<SurfaceMesh, PipelineError> {
    let aortic_scaling = match (frames, aortic_scaling) {
        (None, None) => {
            return Err(PipelineError::Failed(
                "Either provide frames or aortic scaling".to_string(),
            ))
        }
        (Some(frames), _) => {
            let aorta = labeled.coords(labelled(labeled, region::AORTA)?);
            scaling::find_aortic_wall_scaling(frames, cl_aorta, &aorta, report)?
        }
        (None, Some(given)) => given,
    };
    // The aorta with its ostia closed is scaled as a whole.
    let aortic = [
        region::AORTA,
        Vessel::Rca.removed_region(),
        Vessel::Lca.removed_region(),
    ];
    let aorta = keep_regions(labeled, &aortic, Some(PART_BOUNDARIES), report);
    let aorta = manual_hole_fill(aorta.as_ref().map_or(&labeled.mesh, |kept| &kept.mesh));
    let all: Vec<usize> = (0..aorta.vertices.len()).collect();
    let mut parts = vec![scaled(aorta, &all, cl_aorta, aortic_scaling, report)?];

    for (vessel, centerline) in [(Vessel::Rca, cl_rca), (Vessel::Lca, cl_lca)] {
        let name = vessel.points_region();
        let kept = keep_regions(labeled, &[name], Some(PART_BOUNDARIES), report);
        let part = kept.as_ref().unwrap_or(labeled);
        let region = labelled(part, name)?;
        parts.push(scaled(
            part.mesh.clone(),
            region,
            centerline,
            coronary_scaling,
            report,
        )?);
    }
    Ok(concatenate(&parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccta::labeling::geometry::tests::heart;
    use crate::report::Collected;
    use crate::types::native::CenterlinePoint;

    /// The points of a centerline in reverse order, as a centerline that runs the other way.
    fn reversed(centerline: &Centerline) -> Centerline {
        let mut points: Vec<CenterlinePoint> = centerline.points.clone();
        points.reverse();
        Centerline {
            points,
            branch_start_indices: centerline.branch_start_indices.clone(),
        }
    }

    #[test]
    fn test_label_is_the_steps_in_turn_on_oriented_centerlines() {
        let (mesh, aorta, rca, lca) = heart();
        let settings = LabelSettings::default();
        // not the default, and not the sphere the vessels are found with
        let radius = 2.0;

        let mut report = Collected::default();
        let labelled = label(
            mesh.clone(),
            &reversed(&aorta),
            &reversed(&rca),
            &reversed(&lca),
            &[],
            &settings,
            radius,
            0,
            &mut report,
        )
        .unwrap();

        let mut oriented_aorta = reversed(&aorta);
        oriented_aorta.orient_by_max_z();
        let mut oriented_rca = reversed(&rca);
        oriented_rca.orient_to_reference(&oriented_aorta);
        let mut oriented_lca = reversed(&lca);
        oriented_lca.orient_to_reference(&oriented_aorta);
        assert_eq!(labelled.centerline_aorta, oriented_aorta);
        assert_eq!(labelled.centerline_rca, oriented_rca);
        assert_eq!(labelled.centerline_lca, oriented_lca);

        let mut steps = Collected::default();
        let mut expected = labeling::label_geometry(
            mesh,
            &oriented_aorta,
            &oriented_rca,
            &oriented_lca,
            &settings,
            &mut steps,
        )
        .unwrap();
        labeling::label_branches(
            &mut expected,
            &oriented_rca,
            Some(Vessel::Rca),
            radius,
            &mut steps,
        )
        .unwrap();
        labeling::label_branches(
            &mut expected,
            &oriented_lca,
            Some(Vessel::Lca),
            radius,
            &mut steps,
        )
        .unwrap();
        assert_eq!(labelled.labeled, expected);
        assert_eq!(report, steps);
        // without an acute takeoff the pullback is not looked at
        assert!(!labelled.labeled.regions.contains_key(region::ANOMALOUS));
        assert_eq!(labelled.labeled.branches.len(), 2);
    }

    #[test]
    fn test_label_splits_the_pullback_branch_of_the_vessel_with_an_acute_takeoff() {
        let (mesh, aorta, rca, lca) = heart();
        let mut settings = LabelSettings::default();
        settings.lca.acute_takeoff = true;
        // The split needs frames: that it is asked for them shows that it is reached.
        let error = label(
            mesh,
            &aorta,
            &rca,
            &lca,
            &[],
            &settings,
            BRANCH_SPHERE_RADIUS_MM,
            0,
            &mut Collected::default(),
        )
        .unwrap_err();
        assert!(error.contains("requires at least one frame"), "{error}");
    }

    #[test]
    fn test_scale_names_the_label_it_misses() {
        let (mesh, aorta, rca, _) = heart();
        let mut labeled = LabeledMesh::new(mesh);
        let before = labeled.clone();
        let error = scale(
            &mut labeled,
            &rca,
            &aorta,
            &[],
            None,
            &mut Collected::default(),
        );
        assert_eq!(
            error,
            Err(PipelineError::MissingLabel("anomalous_points".to_string()))
        );
        assert_eq!(labeled, before);

        // With the label, the search for the scaling is reached and fails without frames.
        labeled.set_region(region::ANOMALOUS, vec![0, 1, 2]);
        let error = scale(
            &mut labeled,
            &rca,
            &aorta,
            &[],
            None,
            &mut Collected::default(),
        );
        assert!(matches!(error, Err(PipelineError::Failed(_))), "{error:?}");
    }

    #[test]
    fn test_stitch_without_rims_is_refused_by_the_stitch() {
        let (mesh, ..) = heart();
        let labeled = LabeledMesh::new(mesh);
        let geometry = Geometry {
            frames: Vec::new(),
            label: String::new(),
            master_reference: None,
        };
        let mut report = Collected::default();
        let error = stitch(
            &labeled,
            &geometry,
            &[region::ANOMALOUS],
            None,
            &StitchSettings::default(),
            &mut report,
        );
        // nothing was removed, so nothing is reported, and the mesh is stitched as it is
        assert!(error.is_err());
        assert!(report.infos.is_empty());
    }

    fn labelled_heart() -> (LabeledMesh, Centerline, Centerline, Centerline) {
        let (mesh, aorta, rca, lca) = heart();
        let labelled = label(
            mesh,
            &aorta,
            &rca,
            &lca,
            &[],
            &LabelSettings::default(),
            BRANCH_SPHERE_RADIUS_MM,
            0,
            &mut Collected::default(),
        )
        .unwrap();
        (
            labelled.labeled,
            labelled.centerline_aorta,
            labelled.centerline_rca,
            labelled.centerline_lca,
        )
    }

    #[test]
    fn test_wall_mesh_is_the_three_parts_scaled_one_after_the_other() {
        let (labeled, aorta, rca, lca) = labelled_heart();
        let mut report = Collected::default();
        let wall = create_wall_mesh(
            &labeled,
            None,
            &aorta,
            &rca,
            &lca,
            Some(1.5),
            0.5,
            &mut report,
        )
        .unwrap();

        let mut steps = Collected::default();
        let mut expected = Vec::new();
        let keys = [
            region::AORTA,
            Vessel::Rca.removed_region(),
            Vessel::Lca.removed_region(),
        ];
        let kept = keep_regions(&labeled, &keys, Some(1), &mut steps).unwrap();
        let filled = manual_hole_fill(&kept.mesh);
        // the two ends of the aorta are closed, with a vertex each
        assert_eq!(filled.vertices.len(), kept.mesh.vertices.len() + 2);
        let all: Vec<usize> = (0..filled.vertices.len()).collect();
        expected.push(SurfaceMesh {
            vertices: scaling::scale_region_centerline_morphing(
                &filled.vertices,
                &all,
                &aorta,
                1.5,
                None,
                &mut steps,
            )
            .unwrap(),
            faces: filled.faces,
        });
        for (vessel, centerline) in [(Vessel::Rca, &rca), (Vessel::Lca, &lca)] {
            let name = vessel.points_region();
            let kept = keep_regions(&labeled, &[name], Some(1), &mut steps).unwrap();
            expected.push(SurfaceMesh {
                vertices: scaling::scale_region_centerline_morphing(
                    &kept.mesh.vertices,
                    kept.region(name),
                    centerline,
                    0.5,
                    None,
                    &mut steps,
                )
                .unwrap(),
                faces: kept.mesh.faces.clone(),
            });
        }
        assert_eq!(wall, concatenate(&expected));
        assert_eq!(report, steps);

        // every part grew: the aorta's radius of 10 by 1.5, a coronary's by 0.5
        let aorta_part = &expected[0];
        let widest = |mesh: &SurfaceMesh| {
            mesh.vertices
                .iter()
                .map(|v| v.x.hypot(v.y))
                .fold(0.0, f64::max)
        };
        assert!((widest(aorta_part) - 11.5).abs() < 1e-9);
    }

    #[test]
    fn test_wall_mesh_needs_frames_or_a_scaling_and_the_labels() {
        let (labeled, aorta, rca, lca) = labelled_heart();
        let mut report = Collected::default();
        let mut wall = |labeled: &LabeledMesh, frames: Option<&[Frame]>, given: Option<f64>| {
            create_wall_mesh(labeled, frames, &aorta, &rca, &lca, given, 1.0, &mut report)
        };

        assert_eq!(
            wall(&labeled, None, None),
            Err(PipelineError::Failed(
                "Either provide frames or aortic scaling".to_string()
            ))
        );
        // frames come first: without a round lumen in them no scaling is found
        assert_eq!(
            wall(&labeled, Some(&[]), Some(1.0)),
            Err(PipelineError::Failed(
                "No coronary reference point found".to_string()
            ))
        );

        let mut without_aorta = labeled.clone();
        without_aorta.regions.remove(region::AORTA);
        assert_eq!(
            wall(&without_aorta, Some(&[]), None),
            Err(PipelineError::MissingLabel("aorta_points".to_string()))
        );
        // a given scaling does not need the aorta label, the coronaries need theirs
        let mut without_lca = labeled.clone();
        without_lca.regions.remove(Vessel::Lca.points_region());
        assert_eq!(
            wall(&without_lca, None, Some(1.0)),
            Err(PipelineError::MissingLabel("lca_points".to_string()))
        );

        // a coronary without vertices contributes the whole mesh, as it is
        let mut empty_lca = labeled.clone();
        empty_lca.set_region(Vessel::Lca.points_region(), Vec::new());
        let whole = wall(&empty_lca, None, Some(1.0)).unwrap();
        let n = labeled.mesh.vertices.len();
        assert_eq!(
            whole.vertices[whole.vertices.len() - n..],
            labeled.mesh.vertices
        );
    }
}
