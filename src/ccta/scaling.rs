//! Fitting the labelled CCTA mesh to the intravascular pullback: by how much a region has to
//! grow or shrink around its centerline, moving it, and moving the discretized tree along.
//!
//! One function for each function of the Python module `multimodars/ccta/scaling.py`, under
//! the same name. The search for the best adjustment itself is in
//! [`crate::ccta::morphing::scaling`].
//!
//! The Python `sync_results_to_mesh` has no counterpart: here a label names vertices by their
//! number, which stays the same when the vertices move.

use crate::ccta::labeled_mesh::Vessel;
use crate::ccta::morphing::scaling::{
    centerline_based_aortic_diameter_optimization, centerline_based_diameter_optimization,
    centerline_based_wall_diameter_optimization, morph_point,
};
use crate::report::{python_float, rounded_to_cents, Report};
use crate::types::native::{Centerline, Contour, ContourType, DiscretizedVesselTree, Frame};
use nalgebra::Vector3;
use rayon::prelude::*;
use rstar::primitives::GeomWithData;
use rstar::RTree;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::ops::Range;

type Coords3 = (f64, f64, f64);

/// Elliptic ratio below which a lumen counts as round, which marks the end of the intramural
/// course (see [`find_aortic_wall_scaling`]).
pub const ROUND_LUMEN_RATIO: f64 = 1.3;

/// Smallest distance to a vertex [`sync_tree_to_mesh`] weighs with, so that a point on a
/// vertex follows that vertex without dividing by zero.
const MIN_FOLLOW_DISTANCE: f64 = 1e-9;

const EMPTY_CENTERLINE: &str = "the centerline has no points";

/// The vertices of a mesh with those of `region` moved by `radius_adjustment_mm` away from
/// (positive) or towards (negative) the nearest point of `centerline`.
///
/// With `branches` (the branch labels of the vessel, branch id to vertices), a labelled vertex
/// is moved around its own branch of `centerline` and not around the nearest point of any
/// branch, which near a junction can belong to the wrong one. Vertices without a label, or
/// with the label of a branch `centerline` does not have, are moved around all of it. A vertex
/// with several labels takes the highest branch id.
///
/// A negative adjustment never brings a vertex closer to its centerline point than 10 % of
/// its distance to it (see [`morph_point`]). How many vertices were stopped there is reported.
///
/// Reports that nothing was scaled if `region` is empty. Fails if `region` names a vertex the
/// mesh does not have, or if there is something to scale and `centerline` is empty.
pub fn scale_region_centerline_morphing(
    vertices: &[Vector3<f64>],
    region: &[usize],
    centerline: &Centerline,
    radius_adjustment_mm: f64,
    branches: Option<&BTreeMap<u32, Vec<usize>>>,
    report: &mut dyn Report,
) -> Result<Vec<Vector3<f64>>, String> {
    let mut region = region.to_vec();
    region.sort_unstable();
    region.dedup();
    if let Some(&beyond) = region.last().filter(|&&v| v >= vertices.len()) {
        return Err(format!(
            "region vertex {beyond} is not a vertex of the mesh, which has {}",
            vertices.len()
        ));
    }

    let mut scaled = vertices.to_vec();
    if region.is_empty() {
        report.info("Warning: No vertices found for scaling region");
        return Ok(scaled);
    }
    if centerline.points.is_empty() {
        return Err(EMPTY_CENTERLINE.to_string());
    }

    report.info(&format!(
        "\nScaling {} vertices around {centerline}",
        region.len()
    ));
    report.info(&format!(
        "Radius adjustment: {} mm",
        python_float(rounded_to_cents(radius_adjustment_mm))
    ));

    let own_branch = branch_of_vertices(centerline, branches);
    let moved: Vec<Vector3<f64>> = region
        .par_iter()
        .map(|&v| {
            let axis = own_branch.get(&v).cloned();
            let axis = axis.map_or(&centerline.points[..], |range| &centerline.points[range]);
            let at = vertices[v];
            let (x, y, z) = morph_point(axis, (at.x, at.y, at.z), radius_adjustment_mm);
            Vector3::new(x, y, z)
        })
        .collect();

    if radius_adjustment_mm < 0.0 {
        // A vertex that was stopped moved less than asked. One on the centerline did not move
        // at all.
        let clamped = region
            .iter()
            .zip(&moved)
            .filter(|(&v, to)| {
                let distance = (*to - vertices[v]).norm();
                distance > 0.0 && distance < -radius_adjustment_mm - 1e-9
            })
            .count();
        if clamped > 0 {
            report.info(&format!(
                "Warning: {clamped} of {} vertices would have come closer to their centerline \
                 than 10% of their distance to it (or through it); they were stopped there, \
                 and scaling back by {} mm will not return them exactly",
                region.len(),
                python_float(-radius_adjustment_mm)
            ));
        }
    }

    for (&v, to) in region.iter().zip(moved) {
        scaled[v] = to;
    }
    Ok(scaled)
}

/// For every labelled vertex the points of its branch in `centerline`. Labels of branches
/// the centerline does not have are left out.
fn branch_of_vertices(
    centerline: &Centerline,
    branches: Option<&BTreeMap<u32, Vec<usize>>>,
) -> HashMap<usize, Range<usize>> {
    let mut own_branch = HashMap::new();
    for (&branch_id, labelled) in branches.into_iter().flatten() {
        let Some(range) = centerline.branch_range(branch_id).filter(|r| !r.is_empty()) else {
            continue;
        };
        for &v in labelled {
            own_branch.insert(v, range.clone());
        }
    }
    own_branch
}

/// The lumen points of `frames`, one frame after the other.
fn lumen_points(frames: &[Frame]) -> Vec<Coords3> {
    frames
        .iter()
        .flat_map(|frame| frame.lumen.points.iter().map(|p| (p.x, p.y, p.z)))
        .collect()
}

fn scaling_message(name: &str, scaling: f64) -> String {
    format!(
        "{name} scaling: {} mm",
        python_float(rounded_to_cents(scaling))
    )
}

/// The radius adjustments in mm, `(proximal, distal)`, that bring the two ends of the
/// anomalous segment closest to the pullback.
///
/// The reference of the proximal end are the lumen points of the first `prox_range` frames,
/// that of the distal end those of the last `dist_range` frames. Each is compared with the
/// quarter of `anomalous_points` nearest to it (see
/// [`centerline_based_diameter_optimization`]).
///
/// Fails if a range is 0, if `centerline` is empty, or if an end has nothing to compare: no
/// anomalous points for it or no lumen points in its frames.
pub fn find_distal_and_proximal_scaling(
    frames: &[Frame],
    centerline: &Centerline,
    anomalous_points: &[Coords3],
    dist_range: usize,
    prox_range: usize,
    report: &mut dyn Report,
) -> Result<(f64, f64), String> {
    if dist_range == 0 || prox_range == 0 {
        return Err("dist_range and prox_range must be at least 1 frame".to_string());
    }
    if centerline.points.is_empty() {
        return Err(EMPTY_CENTERLINE.to_string());
    }
    let distal = lumen_points(&frames[frames.len().saturating_sub(dist_range)..]);
    let proximal = lumen_points(&frames[..prox_range.min(frames.len())]);
    let n_section = (0.25 * anomalous_points.len() as f64).ceil() as usize;

    report.info("\nFinding best proximal/distal radial scaling factors...");
    let (prox_scaling, dist_scaling) = centerline_based_diameter_optimization(
        anomalous_points,
        n_section,
        n_section,
        centerline,
        &proximal,
        &distal,
    );
    let nothing_to_compare = |end: &str, reference: &[Coords3]| {
        format!(
            "Nothing to compare for the {end} scaling: {} anomalous points and {} lumen points \
             in the {end} frames",
            anomalous_points.len(),
            reference.len()
        )
    };
    let prox_scaling = prox_scaling.ok_or_else(|| nothing_to_compare("proximal", &proximal))?;
    let dist_scaling = dist_scaling.ok_or_else(|| nothing_to_compare("distal", &distal))?;
    report.info(&scaling_message("Proximal", prox_scaling));
    report.info(&scaling_message("Distal", dist_scaling));
    Ok((prox_scaling, dist_scaling))
}

/// The points of the wall on the side of the coronary, from the last frame that has an aortic
/// thickness. `None` if no frame has one.
///
/// The `Wall` contour of such a frame is built in two halves: the lumen moved outwards by
/// 1 mm (point index below half the number of lumen points), and the block of the aortic
/// wall. Only the first half follows the shape of the vessel, so only it is a reference for
/// scaling. The number of lumen points is taken from the first frame.
///
/// Fails if a frame with an aortic thickness has no `Wall` contour or an empty one.
pub fn extract_wall_from_frames(frames: &[Frame]) -> Result<Option<Vec<Coords3>>, String> {
    let Some(first) = frames.first() else {
        return Ok(None);
    };
    let half = first.lumen.points.len() / 2;

    let mut reference = None;
    for frame in frames {
        if frame.lumen.aortic_thickness.is_none() {
            continue;
        }
        let wall = frame
            .extras
            .get(&ContourType::Wall)
            .ok_or_else(|| format!("No Wall extras found for frame {}", frame.id))?;
        if wall.points.is_empty() {
            return Err(format!("Empty Wall extras for frame {}", frame.id));
        }
        let straight = wall
            .points
            .iter()
            .filter(|p| (p.point_index as usize) < half);
        reference = Some(straight.map(|p| (p.x, p.y, p.z)).collect());
    }
    Ok(reference)
}

/// Why [`vessel_of_removed_points`] could not say which removed points to use.
#[derive(Debug, Clone, PartialEq)]
pub enum RemovedPointsError {
    /// There is no label of this name (a `KeyError` in Python).
    MissingLabel(String),
    /// Vertices were taken out of both coronaries and no vessel was named (a `ValueError`
    /// in Python).
    Ambiguous,
}

impl fmt::Display for RemovedPointsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RemovedPointsError::MissingLabel(name) => write!(f, "there is no label '{name}'"),
            RemovedPointsError::Ambiguous => write!(
                f,
                "Both '{}' and '{}' hold points: name the vessel of the pullback, \
                 vessel=\"rca\" or vessel=\"lca\"",
                Vessel::Rca.removed_region(),
                Vessel::Lca.removed_region()
            ),
        }
    }
}

impl std::error::Error for RemovedPointsError {}

/// The vessel whose removed points [`find_aorta_scaling`] is to be called with: the
/// vertices taken out of that coronary where it runs in the aortic wall
/// ([`Vessel::removed_region`]).
///
/// `count` gives the number of points removed from a vessel, `None` if there is no such
/// label. A `vessel` that is given is taken, and its label has to be there. Otherwise it is
/// the vessel that has removed points. If both have some, the pullback could be in either
/// and the vessel has to be named. If neither has any, it is the first whose label is there,
/// so that the search itself says that it has nothing to compare.
pub fn vessel_of_removed_points(
    vessel: Option<Vessel>,
    count: impl Fn(Vessel) -> Option<usize>,
) -> Result<Vessel, RemovedPointsError> {
    if let Some(vessel) = vessel {
        return match count(vessel) {
            Some(_) => Ok(vessel),
            None => Err(RemovedPointsError::MissingLabel(
                vessel.removed_region().to_string(),
            )),
        };
    }
    let labelled: Vec<(Vessel, usize)> = Vessel::ALL
        .into_iter()
        .filter_map(|vessel| count(vessel).map(|points| (vessel, points)))
        .collect();
    let holding: Vec<Vessel> = labelled
        .iter()
        .filter(|(_, points)| *points > 0)
        .map(|(vessel, _)| *vessel)
        .collect();
    match (holding.as_slice(), labelled.first()) {
        ([vessel], _) => Ok(*vessel),
        ([], Some((vessel, _))) => Ok(*vessel),
        ([], None) => Err(RemovedPointsError::MissingLabel(format!(
            "{} or {}",
            Vessel::Rca.removed_region(),
            Vessel::Lca.removed_region()
        ))),
        _ => Err(RemovedPointsError::Ambiguous),
    }
}

/// The radius adjustment in mm of the aortic region that brings `intramural_points` (the
/// vertices taken out of the coronary where it runs in the aortic wall) closest to the wall
/// of the pullback (see [`extract_wall_from_frames`]).
///
/// Fails if no frame has an aortic wall, if `cl_aorta` is empty, or if there is nothing to
/// compare: no intramural points or no wall points.
pub fn find_aorta_scaling(
    frames: &[Frame],
    cl_aorta: &Centerline,
    intramural_points: &[Coords3],
    report: &mut dyn Report,
) -> Result<f64, String> {
    let reference = extract_wall_from_frames(frames)?
        .ok_or("No aortic wall points found in frames for scaling reference")?;
    if cl_aorta.points.is_empty() {
        return Err(EMPTY_CENTERLINE.to_string());
    }

    report.info("\nFinding best aortic radial scaling factor...");
    let scaling =
        centerline_based_aortic_diameter_optimization(intramural_points, &reference, cl_aorta)
            .ok_or_else(|| {
                format!(
                    "Nothing to compare for the aortic scaling: {} points removed from the \
                     coronary and {} wall points in the frames",
                    intramural_points.len(),
                    reference.len()
                )
            })?;
    report.info(&scaling_message("Aortic", scaling));
    Ok(scaling)
}

/// The radius adjustment in mm that brings the aortic wall to the coronary where its
/// intramural course ends, for an anomalous coronary.
///
/// The course ends at the first frame with a round lumen (elliptic ratio below
/// [`ROUND_LUMEN_RATIO`]). The reference is the point a quarter of the way around that lumen,
/// which faces the aorta (see [`centerline_based_wall_diameter_optimization`]).
///
/// Fails if no frame has a round lumen, or if there is nothing to compare it with: no aorta
/// points or an empty `cl_aorta`.
pub fn find_aortic_wall_scaling(
    frames: &[Frame],
    cl_aorta: &Centerline,
    aorta_points: &[Coords3],
    report: &mut dyn Report,
) -> Result<f64, String> {
    report.info("\nFinding best aortic wall radial scaling factor...");
    let round = frames
        .iter()
        .find(|frame| is_round(&frame.lumen))
        .ok_or("No coronary reference point found")?;
    report.info(&format!(
        "elliptic ratio <{ROUND_LUMEN_RATIO} for frame index {}",
        round.id
    ));
    let reference = &round.lumen.points[round.lumen.points.len() / 4];
    let reference = (reference.x, reference.y, reference.z);
    if aorta_points.is_empty() || cl_aorta.points.is_empty() {
        return Err(format!(
            "Nothing to compare for the aortic wall scaling: {} aorta points and {} centerline \
             points",
            aorta_points.len(),
            cl_aorta.points.len()
        ));
    }

    let scaling = centerline_based_wall_diameter_optimization(cl_aorta, &reference, aorta_points);
    report.info(&scaling_message("Aortic wall", scaling));
    Ok(scaling)
}

fn is_round(lumen: &Contour) -> bool {
    !lumen.points.is_empty() && lumen.elliptic_ratio() < ROUND_LUMEN_RATIO
}

/// Moves the contours of `tree` along with the mesh they were cut from, `old_vertices` being
/// that mesh and `new_vertices` the same vertices where they are now.
///
/// The contours lie on the surface, but their points are no vertices, so they cannot be
/// looked up. Each point moves by what its `k` nearest of `old_vertices` moved, the nearer
/// the more (weighted by one over the distance). That follows every scaling of a region
/// without knowing which region a contour belongs to.
///
/// Every contour of the aorta and of the branches is moved, `ao_rca` and `ao_lca` are moved,
/// and the reference points are computed from the moved contours
/// ([`DiscretizedVesselTree::calculate_ref_pts`]). `k` is at most the number of vertices.
///
/// The centroid of a contour is the centerline point it was cut at, which is not the middle
/// of its points. It moves by what the points of its contour moved on average: with them if
/// they are shifted, not at all if they only move away from it.
///
/// Returns whether anything moved: if no vertex did, the tree is left as it is. Fails if the
/// two lists differ in length or `k` is 0.
pub fn sync_tree_to_mesh(
    tree: &mut DiscretizedVesselTree,
    old_vertices: &[Vector3<f64>],
    new_vertices: &[Vector3<f64>],
    k: usize,
) -> Result<bool, String> {
    if old_vertices.len() != new_vertices.len() {
        return Err(
            "sync_tree_to_mesh needs meshes with the same vertices, only moved".to_string(),
        );
    }
    if k == 0 {
        return Err("k must be at least 1 vertex".to_string());
    }
    let shift: Vec<Vector3<f64>> = new_vertices
        .iter()
        .zip(old_vertices)
        .map(|(new, old)| new - old)
        .collect();
    if shift.iter().all(|s| s.x == 0.0 && s.y == 0.0 && s.z == 0.0) {
        return Ok(false);
    }

    let lookup = RTree::bulk_load(
        old_vertices
            .iter()
            .enumerate()
            .map(|(i, v)| GeomWithData::new([v.x, v.y, v.z], i))
            .collect(),
    );
    let follow = |(x, y, z): Coords3| -> Coords3 {
        let nearest: Vec<(usize, f64)> = lookup
            .nearest_neighbor_iter([x, y, z])
            .take(k)
            .map(|vertex| {
                let [vx, vy, vz] = *vertex.geom();
                let distance = ((x - vx).powi(2) + (y - vy).powi(2) + (z - vz).powi(2)).sqrt();
                (vertex.data, 1.0 / distance.max(MIN_FOLLOW_DISTANCE))
            })
            .collect();
        let total: f64 = nearest.iter().map(|&(_, weight)| weight).sum();
        let moved = nearest
            .iter()
            .fold(Vector3::zeros(), |sum: Vector3<f64>, &(i, weight)| {
                sum + shift[i] * (weight / total)
            });
        (x + moved.x, y + moved.y, z + moved.z)
    };
    let move_contours = |contours: &mut [Contour]| {
        contours.par_iter_mut().for_each(|contour| {
            let mut moved = Vector3::zeros();
            for point in &mut contour.points {
                let (x, y, z) = follow((point.x, point.y, point.z));
                moved += Vector3::new(x - point.x, y - point.y, z - point.z);
                (point.x, point.y, point.z) = (x, y, z);
            }
            if let Some(centroid) = contour
                .centroid
                .as_mut()
                .filter(|_| !contour.points.is_empty())
            {
                let by = moved / contour.points.len() as f64;
                *centroid = (centroid.0 + by.x, centroid.1 + by.y, centroid.2 + by.z);
            }
        });
    };

    move_contours(&mut tree.discretized_aorta);
    for branch in tree.rca.values_mut().chain(tree.lca.values_mut()) {
        move_contours(&mut branch.contours);
    }
    tree.ao_rca = follow(tree.ao_rca);
    tree.ao_lca = follow(tree.ao_lca);
    *tree = tree.clone().calculate_ref_pts();
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::Collected;
    use crate::types::native::{ContourPoint, DiscretizedBranch};
    use std::collections::HashMap;

    fn v(x: f64, y: f64, z: f64) -> Vector3<f64> {
        Vector3::new(x, y, z)
    }

    #[test]
    fn test_removed_points_are_those_of_the_vessel_that_has_some() {
        let of = |vessel, rca: Option<usize>, lca: Option<usize>| {
            vessel_of_removed_points(vessel, |v| match v {
                Vessel::Rca => rca,
                Vessel::Lca => lca,
            })
        };
        let missing = |name: &str| Err(RemovedPointsError::MissingLabel(name.to_string()));

        // the vessel that has removed points
        assert_eq!(of(None, Some(4), Some(0)), Ok(Vessel::Rca));
        assert_eq!(of(None, Some(0), Some(4)), Ok(Vessel::Lca));
        assert_eq!(of(None, None, Some(4)), Ok(Vessel::Lca));
        // neither has: the first label there is, for the search to say it has nothing
        assert_eq!(of(None, Some(0), Some(0)), Ok(Vessel::Rca));
        assert_eq!(of(None, None, Some(0)), Ok(Vessel::Lca));
        assert_eq!(
            of(None, None, None),
            missing("rca_removed_points or lca_removed_points")
        );
        // both have: the vessel has to be named
        assert_eq!(
            of(None, Some(4), Some(2)),
            Err(RemovedPointsError::Ambiguous)
        );
        let asked = RemovedPointsError::Ambiguous.to_string();
        assert!(
            asked.contains("vessel=\"rca\" or vessel=\"lca\""),
            "{asked}"
        );
        assert_eq!(of(Some(Vessel::Lca), Some(4), Some(2)), Ok(Vessel::Lca));
        // a named vessel is taken as it is, and its label has to be there
        assert_eq!(of(Some(Vessel::Lca), Some(4), Some(0)), Ok(Vessel::Lca));
        assert_eq!(
            of(Some(Vessel::Lca), Some(4), None),
            missing("lca_removed_points")
        );
    }

    /// Branch 0 along x at y = 0, branch 1 along x at y = 10.
    fn two_branches() -> Centerline {
        let mut centerline = Centerline::from_coordinates(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [1.0, 10.0, 0.0],
            ],
            false,
        )
        .unwrap();
        for point in &mut centerline.points[3..] {
            point.branch_id = 1;
        }
        centerline.branch_start_indices = vec![0, 3];
        centerline
    }

    fn close(a: Vector3<f64>, b: Vector3<f64>) -> bool {
        (a - b).norm() < 1e-12
    }

    #[test]
    fn test_only_the_region_moves() {
        let vertices = vec![v(1.0, 2.0, 0.0), v(1.0, -3.0, 0.0), v(2.0, 0.0, 1.0)];
        let mut report = Collected::default();
        let scaled = scale_region_centerline_morphing(
            &vertices,
            &[1, 0, 1],
            &two_branches(),
            0.5,
            None,
            &mut report,
        )
        .unwrap();
        assert!(close(scaled[0], v(1.0, 2.5, 0.0)));
        assert!(close(scaled[1], v(1.0, -3.5, 0.0)));
        assert_eq!(scaled[2], vertices[2]);
        assert_eq!(
            report.infos,
            [
                "\nScaling 2 vertices around Centerline(len=5, spacing=1.00 mm, branches=2)",
                "Radius adjustment: 0.5 mm",
            ]
        );
    }

    #[test]
    fn test_labelled_vertex_moves_around_its_own_branch() {
        // Nearest to branch 1 (2 away), but labelled branch 0 (8 away).
        let vertices = vec![v(1.0, 8.0, 0.0)];
        let centerline = two_branches();
        let labels = |branch: u32| BTreeMap::from([(branch, vec![0])]);
        let scale = |branches: Option<&BTreeMap<u32, Vec<usize>>>| {
            let mut report = Collected::default();
            scale_region_centerline_morphing(
                &vertices,
                &[0],
                &centerline,
                1.0,
                branches,
                &mut report,
            )
            .unwrap()[0]
        };
        assert!(close(scale(None), v(1.0, 7.0, 0.0)));
        assert!(close(scale(Some(&labels(1))), v(1.0, 7.0, 0.0)));
        assert!(close(scale(Some(&labels(0))), v(1.0, 9.0, 0.0)));
        // A branch the centerline does not have: around all of it.
        assert!(close(scale(Some(&labels(7))), v(1.0, 7.0, 0.0)));
    }

    #[test]
    fn test_stopped_vertices_are_reported() {
        let vertices = vec![v(1.0, 2.0, 0.0), v(1.0, 0.5, 0.0), v(1.0, 0.0, 0.0)];
        let mut report = Collected::default();
        let scaled = scale_region_centerline_morphing(
            &vertices,
            &[0, 1, 2],
            &two_branches(),
            -1.0,
            None,
            &mut report,
        )
        .unwrap();
        assert!(close(scaled[0], v(1.0, 1.0, 0.0)));
        assert!(close(scaled[1], v(1.0, 0.05, 0.0)));
        assert_eq!(scaled[2], vertices[2]);
        assert_eq!(report.infos.len(), 3);
        assert!(report.infos[2].starts_with("Warning: 1 of 3 vertices"));
        assert!(report.infos[2].contains("scaling back by 1.0 mm"));
    }

    #[test]
    fn test_empty_region_is_reported_and_needs_no_centerline() {
        let vertices = vec![v(1.0, 2.0, 0.0)];
        let nothing = Centerline {
            points: Vec::new(),
            branch_start_indices: Vec::new(),
        };
        let mut report = Collected::default();
        let scaled =
            scale_region_centerline_morphing(&vertices, &[], &nothing, 1.0, None, &mut report);
        assert_eq!(scaled.unwrap(), vertices);
        assert_eq!(
            report.infos,
            ["Warning: No vertices found for scaling region"]
        );

        let failed =
            scale_region_centerline_morphing(&vertices, &[0], &nothing, 1.0, None, &mut report);
        assert_eq!(failed.unwrap_err(), EMPTY_CENTERLINE);
        let beyond = scale_region_centerline_morphing(
            &vertices,
            &[1],
            &two_branches(),
            1.0,
            None,
            &mut report,
        );
        assert!(beyond.unwrap_err().contains("region vertex 1"));
    }

    fn contour(id: u32, points: &[Coords3], kind: ContourType, thickness: Option<f64>) -> Contour {
        let points = points
            .iter()
            .enumerate()
            .map(|(k, &(x, y, z))| ContourPoint {
                frame_index: id,
                point_index: k as u32,
                x,
                y,
                z,
                aortic: false,
            })
            .collect();
        let mut contour = Contour {
            id,
            original_frame: id,
            points,
            centroid: None,
            aortic_thickness: thickness,
            pulmonary_thickness: None,
            kind,
        };
        contour.compute_centroid();
        contour
    }

    /// An ellipse around the x axis at `x`, with half axes `a` (y) and `b` (z).
    fn ellipse(x: f64, a: f64, b: f64, n: usize) -> Vec<Coords3> {
        (0..n)
            .map(|k| {
                let angle = std::f64::consts::TAU * k as f64 / n as f64;
                (x, a * angle.cos(), b * angle.sin())
            })
            .collect()
    }

    fn frame(
        id: u32,
        lumen: &[Coords3],
        wall: Option<&[Coords3]>,
        thickness: Option<f64>,
    ) -> Frame {
        let mut extras = HashMap::new();
        if let Some(wall) = wall {
            extras.insert(
                ContourType::Wall,
                contour(id, wall, ContourType::Wall, None),
            );
        }
        let lumen = contour(id, lumen, ContourType::Lumen, thickness);
        Frame {
            id,
            centroid: lumen.centroid.unwrap(),
            lumen,
            extras,
            reference_point: None,
            structures: Vec::new(),
        }
    }

    #[test]
    fn test_wall_reference_is_the_first_half_of_the_last_wall() {
        let lumen = ellipse(0.0, 1.0, 1.0, 8);
        let wall_a = ellipse(0.0, 2.0, 2.0, 8);
        let wall_b = ellipse(1.0, 3.0, 3.0, 8);
        let frames = [
            frame(0, &lumen, Some(&wall_a), Some(1.0)),
            frame(1, &lumen, Some(&wall_b), Some(1.0)),
            // No thickness: its wall is not looked at.
            frame(2, &lumen, None, None),
        ];
        let reference = extract_wall_from_frames(&frames).unwrap().unwrap();
        assert_eq!(reference, wall_b[..4]);

        assert_eq!(extract_wall_from_frames(&frames[2..]), Ok(None));
        assert_eq!(extract_wall_from_frames(&[]), Ok(None));
        let missing = [frame(5, &lumen, None, Some(1.0))];
        assert_eq!(
            extract_wall_from_frames(&missing).unwrap_err(),
            "No Wall extras found for frame 5"
        );
        let empty = [frame(6, &lumen, Some(&[]), Some(1.0))];
        assert_eq!(
            extract_wall_from_frames(&empty).unwrap_err(),
            "Empty Wall extras for frame 6"
        );
    }

    /// A straight centerline along x.
    fn x_axis(n: usize) -> Centerline {
        let points: Vec<[f64; 3]> = (0..n).map(|i| [i as f64, 0.0, 0.0]).collect();
        Centerline::from_coordinates(&points, false).unwrap()
    }

    /// Rings of radius `radius` around the x axis at x = 0, 1, ..., 9.
    fn tube(radius: f64) -> Vec<Coords3> {
        (0..10)
            .flat_map(|i| ellipse(i as f64, radius, radius, 16))
            .collect()
    }

    #[test]
    fn test_ends_are_scaled_to_the_frames() {
        // The vessel has radius 2, the pullback 2.5 at its start and 1.5 at its end.
        let frames = [
            frame(0, &ellipse(0.0, 2.5, 2.5, 16), None, None),
            frame(1, &ellipse(1.0, 2.5, 2.5, 16), None, None),
            frame(2, &ellipse(8.0, 1.5, 1.5, 16), None, None),
            frame(3, &ellipse(9.0, 1.5, 1.5, 16), None, None),
        ];
        let mut report = Collected::default();
        let (proximal, distal) =
            find_distal_and_proximal_scaling(&frames, &x_axis(10), &tube(2.0), 2, 2, &mut report)
                .unwrap();
        assert!((proximal - 0.5).abs() < 1e-9);
        assert!((distal + 0.5).abs() < 1e-9);
        assert_eq!(
            report.infos,
            [
                "\nFinding best proximal/distal radial scaling factors...",
                "Proximal scaling: 0.5 mm",
                "Distal scaling: -0.5 mm",
            ]
        );

        // One anomalous point goes to the proximal end and leaves none for the distal one.
        let (axis, vessel) = (x_axis(10), tube(2.0));
        let mut find = |frames: &[Frame], anomalous: &[Coords3]| {
            find_distal_and_proximal_scaling(frames, &axis, anomalous, 2, 2, &mut report)
                .unwrap_err()
        };
        assert_eq!(
            find(&frames, &vessel[..1]),
            "Nothing to compare for the distal scaling: 1 anomalous points and 32 lumen points \
             in the distal frames"
        );
        assert!(find(&frames, &[])
            .starts_with("Nothing to compare for the proximal scaling: 0 anomalous points"));
        assert!(find(&[], &vessel).contains("0 lumen points"));

        let none =
            find_distal_and_proximal_scaling(&frames, &x_axis(10), &tube(2.0), 0, 2, &mut report);
        assert!(none.unwrap_err().contains("at least 1"));
    }

    #[test]
    fn test_aorta_is_scaled_to_the_wall() {
        let lumen = ellipse(4.0, 1.0, 1.0, 16);
        // The half of the wall that counts lies at radius 2.3.
        let wall = ellipse(4.0, 2.3, 2.3, 16);
        let frames = [frame(0, &lumen, Some(&wall), Some(1.0))];
        let intramural: Vec<Coords3> = ellipse(4.0, 2.0, 2.0, 16)[..8].to_vec();
        let mut report = Collected::default();
        let scaling = find_aorta_scaling(&frames, &x_axis(10), &intramural, &mut report).unwrap();
        assert!((scaling - 0.3).abs() < 1e-9);
        assert_eq!(report.infos[1], "Aortic scaling: 0.3 mm");

        let bare = [frame(0, &lumen, None, None)];
        assert_eq!(
            find_aorta_scaling(&bare, &x_axis(10), &intramural, &mut report).unwrap_err(),
            "No aortic wall points found in frames for scaling reference"
        );
        assert_eq!(
            find_aorta_scaling(&frames, &x_axis(10), &[], &mut report).unwrap_err(),
            "Nothing to compare for the aortic scaling: 0 points removed from the coronary \
             and 8 wall points in the frames"
        );
    }

    #[test]
    fn test_aortic_wall_is_scaled_to_the_first_round_lumen() {
        let frames = [
            frame(3, &ellipse(2.0, 3.0, 1.0, 16), None, None),
            frame(4, &ellipse(3.0, 1.0, 1.0, 16), None, None),
        ];
        // A quarter around frame 4 is (3, 0, 1). The aortic wall is 0.4 short of it.
        let aorta = [(3.0, 0.0, 0.6), (3.0, 0.0, -5.0)];
        let mut report = Collected::default();
        let scaling = find_aortic_wall_scaling(&frames, &x_axis(10), &aorta, &mut report).unwrap();
        assert!((scaling - 0.4).abs() < 1e-9);
        assert_eq!(
            report.infos,
            [
                "\nFinding best aortic wall radial scaling factor...",
                "elliptic ratio <1.3 for frame index 4",
                "Aortic wall scaling: 0.4 mm",
            ]
        );
        assert_eq!(
            find_aortic_wall_scaling(&frames[..1], &x_axis(10), &aorta, &mut report).unwrap_err(),
            "No coronary reference point found"
        );
        assert_eq!(
            find_aortic_wall_scaling(&frames, &x_axis(10), &[], &mut report).unwrap_err(),
            "Nothing to compare for the aortic wall scaling: 0 aorta points and 10 centerline \
             points"
        );
    }

    fn small_tree() -> DiscretizedVesselTree {
        let ring = |x: f64, y: f64| {
            contour(0, &ellipse(x, 1.0, 1.0, 8), ContourType::Lumen, None).translated(y)
        };
        let branch = |y: f64| DiscretizedBranch {
            contours: vec![ring(0.0, y), ring(1.0, y)],
            ..Default::default()
        };
        DiscretizedVesselTree {
            discretized_aorta: vec![ring(0.0, 0.0), ring(1.0, 0.0)],
            spacing: 1.0,
            rca: BTreeMap::from([(0, branch(5.0))]),
            lca: BTreeMap::from([(0, branch(-5.0))]),
            ao_rca: (0.0, 0.0, 0.0),
            ao_lca: (0.0, 0.0, 0.0),
            pts_cusp_rcc: None,
            pts_cusp_lcc: None,
            pts_cusp_acc: None,
            index_stj_slice: None,
            index_aa: None,
        }
        .calculate_ref_pts()
    }

    trait Translated {
        fn translated(self, y: f64) -> Self;
    }

    impl Translated for Contour {
        fn translated(mut self, y: f64) -> Self {
            for point in &mut self.points {
                point.y += y;
            }
            self.compute_centroid();
            self
        }
    }

    /// The points of every contour of the tree as mesh vertices.
    fn tree_vertices(tree: &DiscretizedVesselTree) -> Vec<Vector3<f64>> {
        let branches = tree.rca.values().chain(tree.lca.values());
        tree.discretized_aorta
            .iter()
            .chain(branches.flat_map(|b| &b.contours))
            .flat_map(|c| c.points.iter().map(|p| v(p.x, p.y, p.z)))
            .collect()
    }

    #[test]
    fn test_tree_follows_a_shifted_mesh() {
        let before = small_tree();
        let old = tree_vertices(&before);
        let by = v(1.0, -2.0, 0.5);
        let new: Vec<_> = old.iter().map(|p| p + by).collect();

        let mut tree = before.clone();
        assert_eq!(sync_tree_to_mesh(&mut tree, &old, &new, 4), Ok(true));
        for (moved, was) in tree_vertices(&tree).iter().zip(&old) {
            assert!(close(*moved, was + by));
        }
        let centroid = tree.rca[&0].contours[1].centroid.unwrap();
        let was = before.rca[&0].contours[1].centroid.unwrap();
        assert!(close(
            v(centroid.0, centroid.1, centroid.2),
            v(was.0, was.1, was.2) + by
        ));
        let (ostium, was) = (
            tree.rca[&0].ostium.clone().unwrap(),
            before.rca[&0].ostium.clone().unwrap(),
        );
        let (to, from) = (ostium.main_ref, was.main_ref);
        assert!(close(v(to.0, to.1, to.2), v(from.0, from.1, from.2) + by));
        assert!((tree.ao_rca.0 - before.ao_rca.0 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_point_on_a_vertex_follows_that_vertex() {
        // Only the vertex under the first aorta point moves. With one neighbour the point goes
        // all the way with it, with more it is still almost there: the vertex outweighs the
        // others by far.
        let before = small_tree();
        let old = tree_vertices(&before);
        let mut new = old.clone();
        new[0] += v(0.0, 0.0, 3.0);
        for k in [1, 4, 1000] {
            let mut tree = before.clone();
            assert_eq!(sync_tree_to_mesh(&mut tree, &old, &new, k), Ok(true));
            let moved = &tree.discretized_aorta[0].points[0];
            let was = &before.discretized_aorta[0].points[0];
            assert!((moved.z - was.z - 3.0).abs() < 1e-6, "k = {k}");
            // The neighbour on the ring is not on a moved vertex and stays.
            let neighbour = &tree.discretized_aorta[0].points[1];
            assert!((neighbour.z - before.discretized_aorta[0].points[1].z).abs() < 1e-6);
        }
    }

    #[test]
    fn test_centroid_keeps_its_place_in_the_contour() {
        // The centroid of a contour is the centerline point, here 0.3 off the middle.
        let mut before = small_tree();
        let off_centre = |c: &mut Contour| {
            let (x, y, z) = c.centroid.unwrap();
            c.centroid = Some((x, y + 0.3, z));
        };
        before.discretized_aorta.iter_mut().for_each(off_centre);
        let old = tree_vertices(&before);
        let centroid = |tree: &DiscretizedVesselTree| {
            let (x, y, z) = tree.discretized_aorta[0].centroid.unwrap();
            v(x, y, z)
        };

        // Shifted with the mesh.
        let by = v(1.0, -2.0, 0.5);
        let shifted: Vec<_> = old.iter().map(|p| p + by).collect();
        let mut tree = before.clone();
        assert_eq!(sync_tree_to_mesh(&mut tree, &old, &shifted, 1), Ok(true));
        assert!(close(centroid(&tree), centroid(&before) + by));

        // Left where it is when the aorta only grows around its axis.
        let grow = |p: &Vector3<f64>| match p.y.abs() < 2.0 {
            true => v(p.x, 1.5 * p.y, 1.5 * p.z),
            false => *p,
        };
        let grown: Vec<_> = old.iter().map(grow).collect();
        let mut tree = before.clone();
        assert_eq!(sync_tree_to_mesh(&mut tree, &old, &grown, 1), Ok(true));
        assert!(close(centroid(&tree), centroid(&before)));
        let rim = &tree.discretized_aorta[0].points[0];
        assert!((rim.y.hypot(rim.z) - 1.5).abs() < 1e-12);
    }

    #[test]
    fn test_unmoved_mesh_leaves_the_tree() {
        let before = small_tree();
        let old = tree_vertices(&before);
        let mut tree = before.clone();
        assert_eq!(sync_tree_to_mesh(&mut tree, &old, &old, 4), Ok(false));
        assert_eq!(tree, before);
        assert!(sync_tree_to_mesh(&mut tree, &old, &old[1..], 4).is_err());
        assert!(sync_tree_to_mesh(&mut tree, &old, &old, 0).is_err());
    }
}
