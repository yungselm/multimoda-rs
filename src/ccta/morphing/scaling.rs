use crate::types::native::{Centerline, CenterlinePoint};
use nalgebra::Point3;
use rayon::prelude::*;
use std::collections::HashSet;

/// Smallest share of its distance to the centerline a point keeps when a negative
/// `radius_adjustment_mm` would bring it closer (see [`centerline_based_diameter_morphing`]).
pub const MIN_RADIUS_FRACTION: f64 = 0.1;

type Coords3 = (f64, f64, f64);

pub fn centerline_based_wall_diameter_optimization(
    centerline: &Centerline,
    ref_point_coronary: &Coords3,
    aortic_points: &[Coords3],
) -> f64 {
    if centerline.points.is_empty() || aortic_points.is_empty() {
        return 0.0;
    }

    let closest_cl = match centerline.points.iter().min_by(|a, b| {
        let dist_a = super::calculate_squared_distance(*a, ref_point_coronary);
        let dist_b = super::calculate_squared_distance(*b, ref_point_coronary);
        dist_a
            .partial_cmp(&dist_b)
            .unwrap_or(std::cmp::Ordering::Equal)
    }) {
        Some(pt) => pt,
        None => return 0.0,
    };

    let closest_aortic: &Coords3 = match aortic_points.iter().min_by(|a, b| {
        let dist_a = super::calculate_squared_distance(*a, ref_point_coronary);
        let dist_b = super::calculate_squared_distance(*b, ref_point_coronary);
        dist_a
            .partial_cmp(&dist_b)
            .unwrap_or(std::cmp::Ordering::Equal)
    }) {
        Some(pt) => pt,
        None => return 0.0,
    };

    let ref_point = Point3::new(
        ref_point_coronary.0,
        ref_point_coronary.1,
        ref_point_coronary.2,
    );
    let closest_cl_point = Point3::new(
        closest_cl.contour_point.x,
        closest_cl.contour_point.y,
        closest_cl.contour_point.z,
    );
    let closest_aortic_point = Point3::new(closest_aortic.0, closest_aortic.1, closest_aortic.2);

    // vector centerline point to coronary point
    let vector = ref_point - closest_cl_point;
    let Some(unit) = vector.try_normalize(0.0) else {
        return 0.0;
    };

    // project (ref_point_coronary - closest_aortic) onto unit direction
    // minimizes ||closest_aortic + t*unit - ref_point_coronary||², constrained t >= 0
    let to_ref = ref_point - closest_aortic_point;
    let t = to_ref.dot(&unit);

    t.max(0.0)
}

/// The radius adjustment in mm, between -2 and 2 in steps of 0.1, that brings `points` closest
/// to `reference_points` when they are moved around `centerline`
/// ([`centerline_based_diameter_morphing`], [`symmetric_nn_distance`]).
///
/// `None` if there is nothing to compare: no points, no reference points or no centerline.
fn best_adjustment(
    points: &[Coords3],
    reference_points: &[Coords3],
    centerline: &Centerline,
) -> Option<f64> {
    if centerline.points.is_empty() {
        return None;
    }
    let start = -2.0f64;
    let end = 2.0f64;
    let step = 0.1f64;
    let steps = ((end - start) / step).round() as i32; // (4.0 / 0.1) => 40

    let mut min_dist = f64::MAX;
    let mut scaling_best = None;

    for i in 0..=steps {
        let x = start + i as f64 * step;
        let temp_points = centerline_based_diameter_morphing(centerline, points, x);
        let dist = symmetric_nn_distance(reference_points, &temp_points);
        if dist < min_dist {
            min_dist = dist;
            scaling_best = Some(x);
        }
    }
    scaling_best
}

/// The radius adjustment of the aortic region that brings `intramural_points` closest to
/// `reference_points`. `None` if there is nothing to compare (see [`best_adjustment`]).
pub fn centerline_based_aortic_diameter_optimization(
    intramural_points: &[Coords3],
    reference_points: &[Coords3],
    centerline: &Centerline,
) -> Option<f64> {
    best_adjustment(intramural_points, reference_points, centerline)
}

/// The radius adjustments `(proximal, distal)` of the two ends of the anomalous segment.
///
/// The proximal end are the `n_proximal` of `anomalous_points` nearest to
/// `proximal_reference`, the distal end the `n_distal` of the remaining ones nearest to
/// `distal_reference`. Each is `None` if there is nothing to compare (see
/// [`best_adjustment`]).
pub fn centerline_based_diameter_optimization(
    anomalous_points: &[Coords3],
    n_proximal: usize,
    n_distal: usize,
    centerline: &Centerline,
    proximal_reference: &[Coords3],
    distal_reference: &[Coords3],
) -> (Option<f64>, Option<f64>) {
    let (proximal_points, anomalous_points_new) =
        find_region_points(anomalous_points, proximal_reference, n_proximal);
    let (distal_points, _) = find_region_points(&anomalous_points_new, distal_reference, n_distal);

    (
        best_adjustment(&proximal_points, proximal_reference, centerline),
        best_adjustment(&distal_points, distal_reference, centerline),
    )
}

fn find_region_points(
    anomalous_points: &[Coords3],
    reference_points: &[Coords3],
    n_points: usize,
) -> (Vec<Coords3>, Vec<Coords3>) {
    if anomalous_points.is_empty() || reference_points.is_empty() || n_points == 0 {
        return (Vec::new(), anomalous_points.to_vec());
    }

    let mut indexed_dists: Vec<(usize, f64)> = anomalous_points
        .iter()
        .enumerate()
        .map(|(i, a_pt)| {
            let min_sq = reference_points
                .iter()
                .map(|r_pt| super::calculate_squared_distance(a_pt, r_pt))
                .fold(f64::INFINITY, |m, v| if v < m { v } else { m });
            (i, min_sq)
        })
        .collect();

    indexed_dists.sort_by(|(i1, d1), (i2, d2)| {
        d1.partial_cmp(d2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| i1.cmp(i2))
    });

    let take = n_points.min(anomalous_points.len());
    let selected_slice = &indexed_dists[..take];

    let selected_indices: HashSet<usize> = selected_slice.iter().map(|(i, _)| *i).collect();

    let selected_points: Vec<Coords3> = selected_slice
        .iter()
        .map(|(i, _)| anomalous_points[*i])
        .collect();

    let remaining_points: Vec<Coords3> = anomalous_points
        .iter()
        .enumerate()
        .filter_map(|(i, pt)| {
            if selected_indices.contains(&i) {
                None
            } else {
                Some(*pt)
            }
        })
        .collect();

    (selected_points, remaining_points)
}

/// Symmetric average nearest-neighbor distance between two point sets.
/// Returns sqrt of average squared distance for readability (i.e., RMS of nearest neighbor distances).
/// If either set is empty returns f64::INFINITY.
fn symmetric_nn_distance(a: &[Coords3], b: &[Coords3]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return f64::INFINITY;
    }

    let sum_a_to_b: f64 = a
        .par_iter()
        .map(|pa| {
            b.iter()
                .map(|pb| super::calculate_squared_distance(pa, pb))
                .fold(f64::INFINITY, |m, v| if v < m { v } else { m })
        })
        .sum();

    let avg_a_to_b = sum_a_to_b / (a.len() as f64);

    let sum_b_to_a: f64 = b
        .par_iter()
        .map(|pb| {
            a.iter()
                .map(|pa| super::calculate_squared_distance(pb, pa))
                .fold(f64::INFINITY, |m, v| if v < m { v } else { m })
        })
        .sum();

    let avg_b_to_a = sum_b_to_a / (b.len() as f64);

    ((avg_a_to_b + avg_b_to_a) / 2.0).sqrt()
}

/// Moves every point radially by `radius_adjustment_mm`, away from (positive) or towards
/// (negative) its nearest centerline point.
///
/// A point is never moved closer to its centerline point than [`MIN_RADIUS_FRACTION`] of its
/// distance to it: a larger negative adjustment would carry it through the centerline to the
/// opposite side, which no adjustment back can undo. Points stopped there end up less than
/// `|radius_adjustment_mm|` from where they were, and scaling back by the opposite adjustment
/// does not return them exactly. Points that are not stopped (and keep their nearest centerline
/// point) do return exactly. A point on the centerline itself is not moved.
pub fn centerline_based_diameter_morphing(
    centerline: &Centerline,
    points: &[Coords3],
    radius_adjustment_mm: f64,
) -> Vec<Coords3> {
    points
        .par_iter()
        .map(|point| morph_point(&centerline.points, *point, radius_adjustment_mm))
        .collect()
}

/// One point of [`centerline_based_diameter_morphing`], moved away from or towards the nearest
/// of `axis`, which must not be empty: a whole centerline or the points of one branch.
pub fn morph_point(axis: &[CenterlinePoint], point: Coords3, radius_adjustment_mm: f64) -> Coords3 {
    let closest_cl_point = find_closest_centerline_point_optimized(axis, point);
    let p = Point3::new(point.0, point.1, point.2);
    let cl_point = Point3::new(
        closest_cl_point.contour_point.x,
        closest_cl_point.contour_point.y,
        closest_cl_point.contour_point.z,
    );

    let offset = p - cl_point;
    let radius = offset.norm();
    match offset.try_normalize(0.0) {
        Some(unit) => {
            let new_radius = (radius + radius_adjustment_mm).max(MIN_RADIUS_FRACTION * radius);
            let moved = cl_point + unit * new_radius;
            (moved.x, moved.y, moved.z)
        }
        None => point,
    }
}

fn find_closest_centerline_point_optimized(
    axis: &[CenterlinePoint],
    point: Coords3,
) -> &CenterlinePoint {
    let mut min_distance_squared = f64::MAX;
    let mut closest_point = &axis[0];

    for centerline_point in axis {
        let distance_squared = super::calculate_squared_distance(&point, centerline_point);
        if distance_squared < min_distance_squared {
            min_distance_squared = distance_squared;
            closest_point = centerline_point;
        }
    }

    closest_point
}

#[cfg(test)]
mod tests {
    use crate::types::native::{CenterlinePoint, ContourPoint};
    use nalgebra::Vector3;

    use super::*;

    #[test]
    fn test_centerline_based_diameter_morphing() {
        let centerline = Centerline {
            points: vec![
                CenterlinePoint {
                    contour_point: ContourPoint {
                        frame_index: 0,
                        point_index: 0,
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                        aortic: false,
                    },
                    tangent: Vector3::new(1.0, 0.0, 0.0),
                    branch_id: 0,
                    radius: 0.0,
                },
                CenterlinePoint {
                    contour_point: ContourPoint {
                        frame_index: 1,
                        point_index: 1,
                        x: 1.0,
                        y: 0.0,
                        z: 0.0,
                        aortic: false,
                    },
                    tangent: Vector3::new(1.0, 0.0, 0.0),
                    branch_id: 0,
                    radius: 0.0,
                },
            ],
            branch_start_indices: vec![0],
        };

        let points = vec![
            (1.0, 1.0, 0.0), // Point at (1,1,0) - closest to centerline point (1,0,0)
        ];

        let result = centerline_based_diameter_morphing(&centerline, &points, 1.0);

        // The point should move from (1,1,0) to (1,2,0) - same direction but 1 unit further
        assert_eq!(result.len(), 1);
        let new_point = result[0];
        assert!((new_point.0 - 1.0).abs() < 1e-6);
        assert!((new_point.1 - 2.0).abs() < 1e-6);
        assert!((new_point.2 - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_negative_adjustment() {
        let centerline = Centerline {
            points: vec![CenterlinePoint {
                contour_point: ContourPoint {
                    frame_index: 0,
                    point_index: 0,
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    aortic: false,
                },
                tangent: Vector3::new(1.0, 0.0, 0.0),
                branch_id: 0,
                radius: 0.0,
            }],
            branch_start_indices: vec![0],
        };

        let points = vec![(2.0, 0.0, 0.0)];

        let result = centerline_based_diameter_morphing(&centerline, &points, -0.5);

        // Should move toward centerline by 0.5 units
        let new_point = result[0];
        assert!((new_point.0 - 1.5).abs() < 1e-6);
        assert!((new_point.1 - 0.0).abs() < 1e-6);
        assert!((new_point.2 - 0.0).abs() < 1e-6);
    }

    /// Single centerline point at the origin.
    fn origin_centerline() -> Centerline {
        Centerline {
            points: vec![CenterlinePoint {
                contour_point: ContourPoint {
                    frame_index: 0,
                    point_index: 0,
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    aortic: false,
                },
                tangent: Vector3::new(1.0, 0.0, 0.0),
                branch_id: 0,
                radius: 0.0,
            }],
            branch_start_indices: vec![0],
        }
    }

    #[test]
    fn test_adjustment_beyond_the_radius_is_clamped() {
        let centerline = origin_centerline();
        // 2 mm from the centerline: -3 mm would carry it 1 mm past it.
        let result = centerline_based_diameter_morphing(&centerline, &[(2.0, 0.0, 0.0)], -3.0);
        let p = result[0];
        assert!((p.0 - MIN_RADIUS_FRACTION * 2.0).abs() < 1e-12);
        assert!(p.1.abs() < 1e-12 && p.2.abs() < 1e-12);
    }

    #[test]
    fn test_adjustment_within_the_radius_is_undone_by_its_opposite() {
        let centerline = origin_centerline();
        let points = vec![(0.0, 1.5, 0.0), (0.0, 0.0, -2.5)];
        let there = centerline_based_diameter_morphing(&centerline, &points, -1.2);
        let back = centerline_based_diameter_morphing(&centerline, &there, 1.2);
        for (a, b) in points.iter().zip(&back) {
            assert!((a.0 - b.0).abs() < 1e-12);
            assert!((a.1 - b.1).abs() < 1e-12);
            assert!((a.2 - b.2).abs() < 1e-12);
        }
    }

    #[test]
    fn test_best_adjustment_closes_the_gap_to_the_reference() {
        let centerline = origin_centerline();
        let points = [(0.0, 2.0, 0.0), (2.0, 0.0, 0.0)];
        let reference = [(0.0, 2.4, 0.0), (2.4, 0.0, 0.0)];
        let best = centerline_based_aortic_diameter_optimization(&points, &reference, &centerline);
        assert!((best.unwrap() - 0.4).abs() < 1e-9);
    }

    #[test]
    fn test_nothing_to_compare_gives_no_adjustment() {
        let centerline = origin_centerline();
        let nothing = Centerline {
            points: Vec::new(),
            branch_start_indices: Vec::new(),
        };
        let points = [(0.0, 2.0, 0.0), (2.0, 0.0, 0.0)];
        let aortic = centerline_based_aortic_diameter_optimization;
        assert_eq!(aortic(&[], &points, &centerline), None);
        assert_eq!(aortic(&points, &[], &centerline), None);
        assert_eq!(aortic(&points, &points, &nothing), None);

        // One point: it goes to the proximal end, none is left for the distal one.
        let ends = centerline_based_diameter_optimization(
            &points[..1],
            1,
            1,
            &centerline,
            &points[..1],
            &points[..1],
        );
        assert_eq!(ends, (Some(0.0), None));
    }

    #[test]
    fn test_point_on_the_centerline_is_not_moved() {
        let centerline = origin_centerline();
        let result = centerline_based_diameter_morphing(&centerline, &[(0.0, 0.0, 0.0)], -1.0);
        assert_eq!(result[0], (0.0, 0.0, 0.0));
    }
}
