//! Boundary preparation for stitching: ring conditioning.
//!
//! Cutting a labelled region out of a mesh leaves an open rim that later steps stitch
//! against. This module conditions each of its rings (flattening, smoothing, respacing,
//! densifying, and orienting) so it is ready for the actual stitch. The rings themselves come
//! from [`crate::ccta::regions::boundary`].
//!
//! A ring is the list of its points in walk order. Its vertices in the mesh are found by
//! their coordinates, so a ring has to be passed on exactly as a function returned it.

use super::fitpack::splprep;
use super::helpers::{
    angle_between_planes_deg, clamp_to_plane, enforce_layer_gap_from_plane, mean, newell_normal,
    plane_normal_svd, principal_axes, project_onto_plane, project_to_best_fit_plane,
    shift_plane_clear_of, signed_area_projected, write_ring_to_mesh, Point,
};
use crate::ccta::discretizing::{coord_key, SurfaceMesh};
use crate::ccta::labeled_mesh::VertexLookup;
use crate::ccta::labeling::topology::build_adjacency_map;
use crate::ccta::regions::order_boundary_rings;
use crate::report::Report;
use crate::types::native::ContourPoint;
use nalgebra::Vector3;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Start of the key of one rim in the Python `results` dictionary: `"boundary_points_1"`,
/// `"boundary_points_2"`, ...
pub const BOUNDARY_RING_PREFIX: &str = "boundary_points_";

/// Share of a ring's points that have to be aortic for the ring to be the ostium.
pub const OSTIUM_MIN_FRACTION: f64 = 0.25;

fn key(p: &Point) -> [u64; 3] {
    coord_key(p.x, p.y, p.z)
}

/// `numpy.linspace(0, stop, num)`, with or without `stop` itself.
pub(super) fn linspace(stop: f64, num: usize, endpoint: bool) -> Vec<f64> {
    let div = if endpoint { num.saturating_sub(1) } else { num };
    let mut values: Vec<f64> = if div == 0 {
        (0..num).map(|k| k as f64 * stop).collect()
    } else {
        let step = stop / div as f64;
        if step == 0.0 {
            (0..num).map(|k| k as f64 / div as f64 * stop).collect()
        } else {
            (0..num).map(|k| k as f64 * step).collect()
        }
    };
    if endpoint && num > 1 {
        values[num - 1] = stop;
    }
    values
}

/// Lengths of the segments of a polyline and the length up to each of its points.
pub(super) fn arc_lengths(points: &[Point]) -> (Vec<f64>, Vec<f64>) {
    let seg_len: Vec<f64> = points.windows(2).map(|w| (w[1] - w[0]).norm()).collect();
    let mut cum = Vec::with_capacity(points.len());
    let mut total = 0.0;
    cum.push(total);
    for length in &seg_len {
        total += length;
        cum.push(total);
    }
    (seg_len, cum)
}

/// `numpy.searchsorted(sorted, value, side="right")`: how many entries are not above `value`.
pub(super) fn searchsorted_right(sorted: &[f64], value: f64) -> usize {
    sorted.partition_point(|entry| *entry <= value)
}

/// `numpy.interp(x, xp, fp)` for ascending `xp`.
pub(super) fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    if x < xp[0] {
        return fp[0];
    }
    let j = searchsorted_right(xp, x) - 1;
    if j == n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

// ---------------------------------------------------------------------------
// Ring retrieval / end assignment
// ---------------------------------------------------------------------------

/// The boundary rings of a mesh that only has its rim points in one flat list (results built
/// before the rings were stored one by one, or by hand): the rims of the mesh that hold one
/// of the points, each in walk order, largest first.
pub fn boundary_rings_from_flat(mesh: &SurfaceMesh, flat: &[Point]) -> Vec<Vec<Point>> {
    let lookup = VertexLookup::new(mesh);
    let seeds: BTreeSet<usize> = flat
        .iter()
        .filter_map(|p| lookup.vertex((p.x, p.y, p.z)))
        .collect();
    order_boundary_rings(&mesh.faces, &mesh.vertices, &seeds, None)
        .into_iter()
        .map(|ring| ring.iter().map(|&i| mesh.vertices[i]).collect())
        .collect()
}

/// Choose which whole ring stitches to each end of the intravascular mesh.
///
/// Of every way to hand two distinct rings to the proximal and distal ends, the pairing with
/// the smallest total centroid distance wins. Assigning whole rings, rather than each
/// boundary point independently, means a stray point that happens to sit nearer the far
/// centroid can no longer tear one ring across both seams.
///
/// Returns the index of the proximal ring, of the distal ring, and of any rings left over.
/// `None` for fewer than two rings.
pub fn assign_rings_to_ends(
    rings: &[Vec<Point>],
    prox_centroid: &Point,
    dist_centroid: &Point,
) -> Option<(usize, usize, Vec<usize>)> {
    if rings.len() < 2 {
        return None;
    }
    let centroids: Vec<Point> = rings.iter().map(|r| mean(r)).collect();
    let mut best_cost = f64::INFINITY;
    let mut best = (0, 1);
    for i in 0..rings.len() {
        for j in 0..rings.len() {
            if i == j {
                continue;
            }
            let cost =
                (centroids[i] - prox_centroid).norm() + (centroids[j] - dist_centroid).norm();
            if cost < best_cost {
                best_cost = cost;
                best = (i, j);
            }
        }
    }
    let leftover = (0..rings.len())
        .filter(|&k| k != best.0 && k != best.1)
        .collect();
    Some((best.0, best.1, leftover))
}

// ---------------------------------------------------------------------------
// Ring conditioning
// ---------------------------------------------------------------------------

/// Laplacian smoothing of a closed boundary ring.
///
/// Each vertex is blended toward the midpoint of its two ring neighbors, `iterations` times.
/// `alpha` is the weight kept on the original position (0 = full Laplacian, 1 = no-op).
/// Since the input is already coplanar, the result stays on the same plane.
pub fn smooth_ring_laplacian(points: &[Point], iterations: usize, alpha: f64) -> Vec<Point> {
    let n = points.len();
    let mut pts = points.to_vec();
    if n < 3 {
        return pts;
    }
    for _ in 0..iterations {
        let prev = pts.clone();
        for i in 0..n {
            let neighbor_avg = (prev[(i + n - 1) % n] + prev[(i + 1) % n]) / 2.0;
            pts[i] = prev[i] * alpha + neighbor_avg * (1.0 - alpha);
        }
    }
    pts
}

/// Mean distance from a ring's centroid: its effective radius.
///
/// Preferred over perimeter as a size measure for a noisy ring: radial noise averages out
/// here, whereas it inflates path length, so perimeter would read a jagged ring as much
/// larger than a smooth one of the same diameter.
pub fn ring_calibre(pts: &[Point]) -> f64 {
    let centroid = mean(pts);
    pts.iter().map(|p| (p - centroid).norm()).sum::<f64>() / pts.len() as f64
}

/// Laplacian-smooth a closed ring without shrinking it.
///
/// Plain Laplacian smoothing pulls every vertex toward the midpoint of its two neighbours,
/// which contracts a closed ring on every pass. For an evenly spaced ring of *n* points the
/// calibre drops by roughly `(alpha + (1 - alpha) * cos(2*pi/n)) ** iterations`, so coarse
/// rings lose the most: about 16 % at 17 points versus 6 % at 29 and under 1 % at 100. That
/// is far too much for a boundary ring, whose diameter has to keep matching the vessel.
///
/// This smooths as before, then scales the result about its centroid to restore the original
/// calibre, removing jaggedness without losing diameter.
pub fn smooth_ring_preserving_size(points: &[Point], iterations: usize, alpha: f64) -> Vec<Point> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let before = ring_calibre(points);
    let smoothed = smooth_ring_laplacian(points, iterations, alpha);
    let after = ring_calibre(&smoothed);
    if before <= 0.0 || after <= 0.0 {
        return smoothed;
    }
    let centroid = mean(&smoothed);
    smoothed
        .iter()
        .map(|p| centroid + (p - centroid) * (before / after))
        .collect()
}

/// Locate `count` evenly spaced arc-length samples on the closed polyline `pts`.
///
/// Returns `(i, j, t)` per sample: it lies a fraction `t` of the way from `pts[i]` to
/// `pts[j]`, so any per-vertex quantity `v` resamples exactly like the points do, as
/// `v[i] + t * (v[j] - v[i])`. Sample 0 is `pts[0]` itself. `None` when the ring has no
/// length.
pub fn even_arclength_samples(pts: &[Point], count: usize) -> Option<Vec<(usize, usize, f64)>> {
    let mut closed = pts.to_vec();
    closed.extend(pts.first());
    let (seg_len, cum) = arc_lengths(&closed);
    let perimeter = *cum.last()?;
    if perimeter.is_nan() || perimeter <= 0.0 {
        return None;
    }
    let samples = linspace(perimeter, count, false)
        .into_iter()
        .map(|target| {
            let i = (searchsorted_right(&cum, target) - 1).min(seg_len.len() - 1);
            let span = seg_len[i];
            let t = if span > 0.0 {
                (target - cum[i]) / span
            } else {
                0.0
            };
            (i, (i + 1) % pts.len(), t)
        })
        .collect();
    Some(samples)
}

/// Resample a closed ring to evenly spaced points along its own perimeter.
///
/// Walks the ring as a closed polyline and places `n_out` samples (as many as it has points
/// for `None`) at equal arc-length intervals, so clustered vertices spread out and sparse
/// stretches fill in. Index 0 stays exactly where it was, preserving any start point the
/// caller already chose. Unlike [`smooth_ring_laplacian`] this does not shrink the ring:
/// every sample lands on the original polygon.
pub fn redistribute_ring_evenly(points: &[Point], n_out: Option<usize>) -> Vec<Point> {
    let count = n_out.unwrap_or(points.len());
    if points.len() < 3 || count < 3 {
        return points.to_vec();
    }
    match even_arclength_samples(points, count) {
        None => points.to_vec(),
        Some(samples) => samples
            .into_iter()
            .map(|(i, j, t)| points[i] + (points[j] - points[i]) * t)
            .collect(),
    }
}

/// Flatten `ring` onto its best-fit plane, smooth it, and respace it evenly.
///
/// The size-preserving smoother matters here: plain Laplacian smoothing shrinks a coarse
/// ring badly (~16% at 17 points), which showed up as a distal seam pinched well inside the
/// vessel. The result is written back into `mesh` so it stays the mesh's real open edge.
pub fn flatten_smooth_respace(mesh: &mut SurfaceMesh, ring: &[Point]) -> Vec<Point> {
    let pts = redistribute_ring_evenly(
        &smooth_ring_preserving_size(&project_to_best_fit_plane(ring), 5, 0.5),
        None,
    );
    write_ring_to_mesh(mesh, ring, &pts);
    pts
}

/// Where the direction of [`toward_aorta`] comes from, as the messages name it.
pub const FROM_AORTA_POINTS: &str = "aorta_points centroid";
pub const FROM_VESSEL_AXIS: &str = "vessel axis (no aorta_points)";
pub const FROM_NOTHING: &str = "unavailable";

/// Direction from the ostial ring into the aorta, and how it was derived.
///
/// Taken from the labelled aortic surface: the vector from the ring centroid to the aortic
/// centroid points into the aortic lumen whatever the take-off angle. The vessel axis is
/// *not* a usable substitute here: an anomalous coronary runs inside the aortic wall, so the
/// lumen lies roughly perpendicular to the axis and the axis can point away from the aorta
/// entirely. `fallback` is only used when no aortic points are available.
pub fn toward_aorta(
    ring_centroid: &Point,
    aorta_pts: &[Point],
    fallback: Option<&Vector3<f64>>,
) -> (Option<Vector3<f64>>, &'static str) {
    let any = |v: &Vector3<f64>| v.iter().any(|c| *c != 0.0);
    if !aorta_pts.is_empty() {
        let direction = mean(aorta_pts) - ring_centroid;
        if any(&direction) {
            return (Some(direction), FROM_AORTA_POINTS);
        }
    }
    match fallback {
        Some(fallback) if any(fallback) => (Some(*fallback), FROM_VESSEL_AXIS),
        _ => (None, FROM_NOTHING),
    }
}

/// Keep an ostial boundary ring clear of the IV ostial frame.
///
/// Two corrections, both along a plane normal:
///
/// 1. *Whole-plane shift.* An anomalous ostium can leave the ring's own plane cutting
///    straight through the IV ostial frame. When that happens the plane is slid toward the
///    aorta (the direction coming from [`toward_aorta`]) until it clears every frame point
///    by `overshoot` mm, and the ring is re-projected onto the shifted plane.
/// 2. *Per-point clamp.* Where the two planes meet at an angle of `angle_threshold_deg` or
///    more, individual points on the wrong side of, or too close to, the IV plane are
///    clamped, and the two mesh layers behind them are pushed out to avoid a ridge.
///
/// Returns the conditioned ring, which is written into `mesh`. Without frame points, or with
/// fewer than three ring points, nothing changes.
#[allow(clippy::too_many_arguments)]
pub fn condition_ostium_ring(
    mesh: &mut SurfaceMesh,
    ring: &[Point],
    prox_centroid: &Point,
    iv_frame_pts: Option<&[Point]>,
    outward: Option<&Vector3<f64>>,
    angle_threshold_deg: f64,
    overshoot: f64,
    aorta_pts: &[Point],
    report: &mut dyn Report,
) -> Vec<Point> {
    let Some(iv_pts) = iv_frame_pts.filter(|pts| !pts.is_empty() && ring.len() >= 3) else {
        return ring.to_vec();
    };
    let original = ring;
    let mut ring = ring.to_vec();

    // 1. Slide the ring's own plane clear of the ostial frame.
    let ring_centroid = mean(&ring);
    let (aorta_dir, dir_source) = toward_aorta(&ring_centroid, aorta_pts, outward);
    if let Some(aorta_dir) = aorta_dir {
        let (shifted_origin, shifted_normal, moved) = shift_plane_clear_of(
            &ring_centroid,
            &plane_normal_svd(&ring),
            iv_pts,
            &aorta_dir,
            overshoot,
        );
        if moved > 0.0 {
            report.info(&format!(
                "Ostium: boundary plane cut the IV frame; moved it {moved:.2} mm \
                 toward the aorta (direction from {dir_source})."
            ));
            ring = project_onto_plane(&ring, &shifted_origin, &shifted_normal);
        }
    }

    // 2. Clamp individual points against the IV plane when the planes are steep.
    let iv_normal = plane_normal_svd(iv_pts);
    let mut clamped = false;
    if angle_between_planes_deg(&plane_normal_svd(&ring), &iv_normal) >= angle_threshold_deg {
        ring = clamp_to_plane(&ring, prox_centroid, &iv_normal, overshoot);
        clamped = true;
    }

    let moved_indices = write_ring_to_mesh(mesh, original, &ring);
    if clamped && !moved_indices.is_empty() {
        enforce_layer_gap_from_plane(mesh, &moved_indices, prox_centroid, &iv_normal, 0.1, 2);
    }
    ring
}

/// `(start, length)` of the longest contiguous run of `true` in a circular list, allowing
/// wraparound.
pub fn largest_circular_true_run(mask: &[bool]) -> (usize, usize) {
    let n = mask.len();
    if !mask.iter().any(|&m| m) {
        return (0, 0);
    }
    if mask.iter().all(|&m| m) {
        return (0, n);
    }
    let (mut best_start, mut best_len) = (0, 0);
    let mut i = 0;
    while i < n {
        if !mask[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < i + n && mask[j % n] {
            j += 1;
        }
        if j - i > best_len {
            best_start = i;
            best_len = j - i;
        }
        i = j;
    }
    (best_start % n, best_len.min(n))
}

/// Split a ring into its aorta-facing half and coronary-facing half.
///
/// Classifies each point by which side of `center` it falls on along `aorta_direction` (a
/// full 3-D half-space test, so a steeply bent, non-planar ring splits correctly). The ring
/// is rotated to start at the largest aorta-facing run ("Half A"; everything else is
/// "Half B"). Using the single largest run, rather than every positively-classified point,
/// keeps stray misclassified points near the transition out of Half A, since it gets a hard
/// geometric correction while Half B only gets a gentle one.
///
/// Each half is in the ring's own walk order; the end of Half A is adjacent to the start of
/// Half B, and the end of Half B to the start of Half A.
pub fn split_ring_by_aorta_direction(
    ring: &[Point],
    center: &Point,
    aorta_direction: &Vector3<f64>,
) -> (Vec<Point>, Vec<Point>) {
    let n = ring.len();
    let is_aorta: Vec<bool> = ring
        .iter()
        .map(|p| (p - center).dot(aorta_direction) > 0.0)
        .collect();
    let (best_start, best_len) = largest_circular_true_run(&is_aorta);
    let at = |k: usize| ring[(best_start + k) % n];
    (
        (0..best_len).map(at).collect(),
        (best_len..n).map(at).collect(),
    )
}

/// The IV ostial frame's own aortic-side lumen points, in order.
///
/// Uses each point's own `aortic` flag (ground truth from the imaging labelling) rather than
/// assuming any fixed point-index split. Takes the largest contiguous run of aortic points
/// (allowing wraparound), so a stray mislabeled point near the transition can't fragment it.
pub fn ostium_aortic_side_points(iv_frame_pts: &[ContourPoint]) -> Vec<Point> {
    let mask: Vec<bool> = iv_frame_pts.iter().map(|p| p.aortic).collect();
    let n = mask.len();
    let (start, length) = largest_circular_true_run(&mask);
    (0..length)
        .map(|k| {
            let p = &iv_frame_pts[(start + k) % n];
            Point::new(p.x, p.y, p.z)
        })
        .collect()
}

/// Resample an open polyline to `n_out` evenly (by arc length) spaced points, keeping both
/// endpoints exactly.
///
/// Unlike [`redistribute_ring_evenly`] (which treats its input as a closed loop), this does
/// not wrap the last point back to the first: it is for an arc, not a ring.
pub fn resample_open_polyline(points: &[Point], n_out: usize) -> Vec<Point> {
    let n = points.len();
    if n < 2 || n_out < 2 {
        return points.to_vec();
    }
    let (_, cum) = arc_lengths(points);
    let total = cum[n - 1];
    if total.is_nan() || total <= 0.0 {
        return vec![points[0]; n_out];
    }
    linspace(total, n_out, true)
        .into_iter()
        .map(|target| {
            let k = searchsorted_right(&cum, target)
                .saturating_sub(1)
                .min(n - 2);
            let span = cum[k + 1] - cum[k];
            let frac = if span <= 0.0 {
                0.0
            } else {
                (target - cum[k]) / span
            };
            points[k] + (points[k + 1] - points[k]) * frac
        })
        .collect()
}

/// Build Half A's target: the ostium's own aorta-side contour, scaled up.
///
/// A uniformly scaled copy of `aorta_side_pts` (the IV frame's own aortic lumen points, from
/// [`ostium_aortic_side_points`]) about `center` - same shape and angles, no CCTA data
/// involved - just enlarged so its mean radius grows by `distance` (the measured aortic wall
/// thickness).
///
/// Resampled to as many points as `target_ring_half` has, and reversed if needed so its ends
/// line up with those of `target_ring_half`: matched by nearest endpoints, since the IV
/// frame's own point order has no relationship to the CCTA ring's mesh-walk order.
pub fn duplicate_ostium_half_offset(
    aorta_side_pts: &[Point],
    center: &Point,
    distance: f64,
    target_ring_half: &[Point],
) -> Vec<Point> {
    let mean_radius = aorta_side_pts
        .iter()
        .map(|p| (p - center).norm())
        .sum::<f64>()
        / aorta_side_pts.len() as f64;
    let scaled: Vec<Point> = if mean_radius > 1e-9 {
        aorta_side_pts
            .iter()
            .map(|p| center + (p - center) * (1.0 + distance / mean_radius))
            .collect()
    } else {
        aorta_side_pts.to_vec()
    };
    let mut resampled = resample_open_polyline(&scaled, target_ring_half.len());

    if let (Some(ref_first), Some(ref_last), Some(first), Some(last)) = (
        target_ring_half.first(),
        target_ring_half.last(),
        resampled.first(),
        resampled.last(),
    ) {
        let d_forward = (ref_first - first).norm() + (ref_last - last).norm();
        let d_reversed = (ref_first - last).norm() + (ref_last - first).norm();
        if d_reversed < d_forward {
            resampled.reverse();
        }
    }
    resampled
}

/// Fit a non-periodic cubic spline through an open arc and resample it.
///
/// Unlike [`project_to_best_fit_plane`], this does not flatten the arc onto a single plane,
/// so real non-planar 3-D curvature survives. With `smoothing` > 0 the fitted curve need not
/// pass through every point (the sum of its squared distances from them is at most
/// `smoothing`), which is what lets it iron out an island or other outlier. Endpoints are
/// preserved exactly regardless, since callers rely on them as fixed junctions to the ring's
/// other half.
///
/// The curve is the one of `scipy.interpolate.splprep`, see [`super::fitpack`]. An arc of
/// fewer than four points, or one with two successive points at the same place, is left
/// untouched.
pub fn fit_open_spline_ring(
    points: &[Point],
    smoothing: f64,
    report: &mut dyn Report,
) -> Vec<Point> {
    let n = points.len();
    if n < 4 {
        return points.to_vec();
    }
    let data: Vec<[f64; 3]> = points.iter().map(|p| [p.x, p.y, p.z]).collect();
    let Ok(curve) = splprep(&data, smoothing, 3) else {
        // Degenerate arc (coincident or repeated points): leave it untouched.
        return points.to_vec();
    };
    if let Some(warning) = curve.warning {
        report.warn(warning.message());
    }
    let mut out: Vec<Point> = curve
        .splev(&linspace(1.0, n, true))
        .into_iter()
        .map(|[x, y, z]| Point::new(x, y, z))
        .collect();
    out[0] = points[0];
    out[n - 1] = points[n - 1];
    out
}

/// `count` points strictly between `p0` and `p1` on a cubic Hermite arc.
///
/// The arc leaves `p0` along `tangent0` and arrives at `p1` along `tangent1` (unit vectors,
/// scaled to the chord length, which keeps the arc from looping), so it continues the curves
/// on either side without a kink. The points are evenly spaced by arc length; each one's
/// arc-length fraction (0 at `p0`, 1 at `p1`) is returned alongside.
pub fn hermite_arc(
    p0: &Point,
    tangent0: &Vector3<f64>,
    p1: &Point,
    tangent1: &Vector3<f64>,
    count: usize,
) -> (Vec<Point>, Vec<f64>) {
    let u: Vec<f64> = (1..=count).map(|i| i as f64 / (count + 1) as f64).collect();
    let chord = (p1 - p0).norm();
    let curve: Vec<Point> = linspace(1.0, 64.max(8 * (count + 1)), true)
        .into_iter()
        .map(|s| {
            let (s2, s3) = (s * s, s * s * s);
            p0 * (2.0 * s3 - 3.0 * s2 + 1.0)
                + tangent0 * ((s3 - 2.0 * s2 + s) * chord)
                + p1 * (-2.0 * s3 + 3.0 * s2)
                + tangent1 * ((s3 - s2) * chord)
        })
        .collect();
    let (_, arc) = arc_lengths(&curve);
    let length = arc[arc.len() - 1];
    if length.is_nan() || length <= 0.0 {
        return (vec![*p0; count], u);
    }
    let points = u
        .iter()
        .map(|fraction| {
            let target = fraction * length;
            let coordinate = |k: usize| {
                let values: Vec<f64> = curve.iter().map(|p| p[k]).collect();
                interp(target, &arc, &values)
            };
            Point::new(coordinate(0), coordinate(1), coordinate(2))
        })
        .collect();
    (points, u)
}

/// Replace the two Half A / Half B seams with smooth arcs.
///
/// The closed ring `half_a + half_b` has two seams: Half A's end into Half B's start, and
/// Half B's end back round into Half A's start. At each one, the `seam_points_a` Half A
/// points and `seam_points_b` Half B points nearest the seam are replaced - one-for-one, so
/// the count is unchanged - by a [`hermite_arc`] between the last kept point on either side,
/// following each half's own direction there. Nothing outside those ranges moves, so Half
/// A's mid-section keeps its exact offset from the IV ostium, which a whole-ring smoothing
/// pass would not.
///
/// Each half has to keep at least two points (the arcs take their tangents from them), so
/// larger counts are reduced, with a message.
///
/// Returns the blended ring, still in `half_a + half_b` order, and each point's Half A
/// weight: 1 on Half A's kept mid-section, 0 on Half B's, easing between the two
/// (half-cosine) along each arc.
pub fn blend_half_seams(
    half_a: &[Point],
    half_b: &[Point],
    seam_points_a: usize,
    seam_points_b: usize,
    report: &mut dyn Report,
) -> (Vec<Point>, Vec<f64>) {
    let (a, b) = (half_a, half_b);
    let (n_a, n_b) = (a.len(), b.len());
    let k_a = seam_points_a.min(n_a.saturating_sub(2) / 2);
    let k_b = seam_points_b.min(n_b.saturating_sub(2) / 2);
    if (k_a, k_b) != (seam_points_a, seam_points_b) {
        report.info(&format!(
            "Warning: seam points ({seam_points_a}, {seam_points_b}) are more than Half A \
             ({n_a} points) / Half B ({n_b} points) can give; using ({k_a}, {k_b})."
        ));
    }

    let mut ring: Vec<Point> = a.iter().chain(b).copied().collect();
    let mut weight: Vec<f64> = vec![1.0; n_a];
    weight.resize(n_a + n_b, 0.0);
    if k_a + k_b == 0 || n_a < 2 || n_b < 2 {
        return (ring, weight);
    }

    let unit = |v: Vector3<f64>, fallback: Vector3<f64>| {
        let norm = v.norm();
        if norm > 1e-12 {
            v / norm
        } else {
            fallback
        }
    };
    let mut blend = |p_prev: Point,
                     p0: Point,
                     p1: Point,
                     p_next: Point,
                     slots: Vec<usize>,
                     weight_of_u: &dyn Fn(f64) -> f64| {
        let chord = unit(p1 - p0, Vector3::zeros());
        let (pts, u) = hermite_arc(
            &p0,
            &unit(p0 - p_prev, chord),
            &p1,
            &unit(p_next - p1, chord),
            slots.len(),
        );
        for ((slot, point), fraction) in slots.into_iter().zip(pts).zip(u) {
            ring[slot] = point;
            weight[slot] = weight_of_u(fraction);
        }
    };
    let pi = std::f64::consts::PI;
    // Seam 1: Half A's end -> Half B's start.
    blend(
        a[n_a - k_a - 2],
        a[n_a - k_a - 1],
        b[k_b],
        b[k_b + 1],
        (n_a - k_a..n_a + k_b).collect(),
        &|u| 0.5 * (1.0 + (pi * u).cos()),
    );
    // Seam 2: Half B's end -> round to Half A's start.
    blend(
        b[n_b - k_b - 2],
        b[n_b - k_b - 1],
        a[k_a],
        a[k_a + 1],
        (n_a + n_b - k_b..n_a + n_b).chain(0..k_a).collect(),
        &|u| 0.5 * (1.0 - (pi * u).cos()),
    );
    (ring, weight)
}

/// Fade a rim's displacement into the surrounding mesh over `n_layers`.
///
/// Replacing a rim wholesale (e.g. a duplicated, offset "neo-ostium") can leave it far from
/// where the mesh's next layer of vertices still sits: too large a jump for
/// [`enforce_layer_gap_from_plane`]'s small nudges, and enough to fold the faces bridging the
/// two. Assumes `mesh` already has the rim at `new_ring_pts` (i.e. run after
/// [`write_ring_to_mesh`]); finds each rim vertex's displacement (`new - old`) and propagates
/// a decreasing fraction of it outward through the mesh, so the mesh eases into the new
/// position over several rings instead of jumping straight to it.
///
/// Pass the whole rim: every rim vertex is a seed and is never moved again as some other
/// seed's neighbour, and a vertex bordering two differently displaced rim stretches follows
/// their average rather than only one.
pub fn taper_ring_displacement(
    mesh: &mut SurfaceMesh,
    old_ring_pts: &[Point],
    new_ring_pts: &[Point],
    n_layers: usize,
) {
    let lookup = VertexLookup::new(mesh);
    let mut layer_disp: BTreeMap<usize, Vector3<f64>> = BTreeMap::new();
    for (old, new) in old_ring_pts.iter().zip(new_ring_pts) {
        if let Some(idx) = lookup.vertex((new.x, new.y, new.z)) {
            layer_disp.insert(idx, new - old);
        }
    }
    if layer_disp.is_empty() {
        return;
    }

    let adjacency = build_adjacency_map(&mesh.faces);
    let mut visited: BTreeSet<usize> = layer_disp.keys().copied().collect();
    for layer in 1..=n_layers {
        let weight = 1.0 - layer as f64 / (n_layers + 1) as f64;
        let mut next_layer_disp: BTreeMap<usize, Vec<Vector3<f64>>> = BTreeMap::new();
        for (vi, disp) in &layer_disp {
            let mut neighbours: Vec<usize> =
                adjacency.get(vi).into_iter().flatten().copied().collect();
            neighbours.sort_unstable();
            for nb in neighbours {
                if !visited.contains(&nb) {
                    next_layer_disp.entry(nb).or_default().push(*disp);
                }
            }
        }
        let mut averaged = BTreeMap::new();
        for (vi, disps) in next_layer_disp {
            let avg = disps.iter().sum::<Vector3<f64>>() / disps.len() as f64;
            mesh.vertices[vi] += avg * weight;
            averaged.insert(vi, avg);
        }
        visited.extend(averaged.keys().copied());
        layer_disp = averaged;
        if layer_disp.is_empty() {
            break;
        }
    }
}

/// How [`condition_ostium_ring_two_half`] conditions the ring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoHalfSettings {
    /// Distance in mm the aorta-side contour is grown by. `None` takes `clamp_overshoot`.
    pub aortic_thickness: Option<f64>,
    pub clamp_overshoot: f64,
    /// The new ring is clamped to the IV plane when it meets that plane at this angle or a
    /// larger one.
    pub angle_threshold_deg: f64,
    /// Smoothing of the spline through Half B. `None` takes half its number of points.
    pub smoothing: Option<f64>,
    /// Mesh layers the displacement of the rim is faded over.
    pub taper_layers: usize,
    /// Points of Half A and of Half B replaced by a smooth arc at each seam.
    pub seam_points_a: usize,
    pub seam_points_b: usize,
}

impl TwoHalfSettings {
    pub fn new(aortic_thickness: Option<f64>, clamp_overshoot: f64) -> Self {
        Self {
            aortic_thickness,
            clamp_overshoot,
            angle_threshold_deg: 45.0,
            smoothing: None,
            taper_layers: 3,
            seam_points_a: 2,
            seam_points_b: 4,
        }
    }
}

/// Condition an anomalous ostial ring as two anatomically different halves.
///
/// A steep-angle (e.g. anomalous, intramural) takeoff can leave the ring's aorta-facing half
/// almost perpendicular to its coronary-facing half: not a single circle, oval, or even
/// necessarily planar shape, so treating the whole ring with one shape assumption fights the
/// real geometry. Instead:
///
/// * The aorta-facing half - identified from each IV ostial frame point's own `aortic` flag
///   (ground truth, tested in full 3-D so it doesn't require planarity) - is replaced
///   wholesale by [`duplicate_ostium_half_offset`]: a scaled-up copy of the ostium's own
///   aorta-side contour, its mean radius grown by the aortic thickness (falling back to the
///   clamp overshoot). None of the CCTA mesh's own geometry there survives: only the trusted
///   IV shape, just bigger.
/// * The coronary-facing half keeps its own shape: [`fit_open_spline_ring`] only irons out an
///   island or other outlier, it doesn't pull points toward an idealised target.
///
/// Replacing Half A wholesale - and moving Half B's rim along the seam arcs below - can
/// leave the rim far from where the mesh's next layer of vertices still is;
/// [`taper_ring_displacement`] fades that jump in over a few rings instead of leaving an
/// abrupt fold.
///
/// The per-point IV-plane clamp from [`condition_ostium_ring`] still runs as a safety net,
/// but not its whole-ring plane-shift-and-reproject step, which would undo the point of
/// treating the two halves separately.
///
/// Joining the two independently-built halves leaves sharp kinks at the two seams where they
/// meet, even though each half is smooth on its own. [`blend_half_seams`] replaces a few
/// points of each half either side of each seam with a smooth arc, and leaves everything
/// else in place, so Half A's mid-section keeps its exact offset from the IV ostium. The
/// arcs are built after the clamp, so it can't flatten them back into a kink; they run
/// between clamped points but are not re-clamped themselves.
///
/// Returns the conditioned ring (written into `mesh`) and each ring point's Half A weight:
/// 1 on Half A's mid-section, 0 on Half B's, easing between along the seam arcs, so the
/// stitch can confine its fillet to Half A. The weights are `None` when the ring couldn't be
/// split and is returned unchanged.
pub fn condition_ostium_ring_two_half(
    mesh: &mut SurfaceMesh,
    ring: &[Point],
    prox_centroid: &Point,
    iv_frame_pts: Option<&[ContourPoint]>,
    settings: &TwoHalfSettings,
    report: &mut dyn Report,
) -> (Vec<Point>, Option<Vec<f64>>) {
    let unchanged = || (ring.to_vec(), None);
    let Some(iv_frame_pts) = iv_frame_pts.filter(|pts| !pts.is_empty() && ring.len() >= 6) else {
        return unchanged();
    };
    let iv_arr: Vec<Point> = iv_frame_pts
        .iter()
        .map(|p| Point::new(p.x, p.y, p.z))
        .collect();
    let center = prox_centroid;
    let iv_normal = plane_normal_svd(&iv_arr);
    let aorta_side = ostium_aortic_side_points(iv_frame_pts);
    if aorta_side.len() < 2 {
        return unchanged();
    }

    // In-plane direction, used only to decide which ring points are Half A vs Half B - kept
    // strictly in the ostial plane so the split doesn't depend on how far off-plane a given
    // CCTA ring point happens to be.
    let mut aorta_direction = mean(&aorta_side) - center;
    aorta_direction -= iv_normal * aorta_direction.dot(&iv_normal);
    let norm = aorta_direction.norm();
    if norm.is_nan() || norm < 1e-9 {
        return unchanged();
    }
    aorta_direction /= norm;

    let (half_a, half_b) = split_ring_by_aorta_direction(ring, center, &aorta_direction);
    if half_a.len() < 2 || half_b.len() < 2 {
        return unchanged();
    }

    let distance = settings
        .aortic_thickness
        .unwrap_or(settings.clamp_overshoot);
    let duplicated_a = duplicate_ostium_half_offset(&aorta_side, center, distance, &half_a);
    let spline_smoothing = settings.smoothing.unwrap_or(0.5 * half_b.len() as f64);
    let conditioned_b = fit_open_spline_ring(&half_b, spline_smoothing, report);

    let original: Vec<Point> = half_a.iter().chain(&half_b).copied().collect();
    let n_a = duplicated_a.len();
    let mut new_ring: Vec<Point> = duplicated_a;
    new_ring.extend(conditioned_b);

    // Safety net: clamp any point behind (or too close in front of) the IV plane, same as
    // the per-point step in condition_ostium_ring.
    if angle_between_planes_deg(&plane_normal_svd(&new_ring), &iv_normal)
        >= settings.angle_threshold_deg
    {
        new_ring = clamp_to_plane(&new_ring, center, &iv_normal, settings.clamp_overshoot);
    }

    let (mut new_ring, mut half_a_weight) = blend_half_seams(
        &new_ring[..n_a],
        &new_ring[n_a..],
        settings.seam_points_a,
        settings.seam_points_b,
        report,
    );

    // Half A (a genuine resample) and Half B (spline-fit only, no resample) don't share a
    // spacing scale on their own; redistribute the whole combined ring evenly by arc length
    // so every point on the border - both halves together - sits the same distance from its
    // neighbours. The Half A weights are resampled alongside, so they stay with their points.
    if let Some(samples) = even_arclength_samples(&new_ring, new_ring.len()) {
        let (pts, weights) = (new_ring, half_a_weight);
        new_ring = samples
            .iter()
            .map(|&(i, j, t)| pts[i] + (pts[j] - pts[i]) * t)
            .collect();
        half_a_weight = samples
            .iter()
            .map(|&(i, j, t)| weights[i] + t * (weights[j] - weights[i]))
            .collect();
    }

    let moved_indices = write_ring_to_mesh(mesh, &original, &new_ring);
    // Half A's rim was replaced wholesale (see above), and the seam arcs can move Half B's
    // rim a long way too, so the rim can sit far from where the mesh's next layers still
    // are; fade that displacement inward over a few layers instead of leaving an abrupt
    // jump. The whole rim goes in, with its *actual final* positions (post-clamp / blend /
    // redistribute), so every rim vertex that moved pulls the mesh behind it along -
    // otherwise the faces behind an un-faded stretch (e.g. a seam arc) fold through the IV
    // tube.
    taper_ring_displacement(mesh, &original, &new_ring, settings.taper_layers);
    if !moved_indices.is_empty() {
        enforce_layer_gap_from_plane(mesh, &moved_indices, center, &iv_normal, 0.1, 2);
    }
    (new_ring, Some(half_a_weight))
}

/// Carry per-point `weights` of `ring` over to `new_ring`.
///
/// `new_ring` holds `ring`'s points in any order (e.g. rotated to a new start or reversed),
/// plus possibly new ones between them, e.g. inserted by [`densify_boundary`]. Known points
/// are matched by coordinate; new ones interpolate linearly between their nearest known
/// neighbours along `new_ring`.
pub fn carry_ring_weights(ring: &[Point], weights: &[f64], new_ring: &[Point]) -> Vec<f64> {
    let weight_of: HashMap<[u64; 3], f64> = ring
        .iter()
        .zip(weights)
        .map(|(p, &w)| (key(p), w))
        .collect();
    let n = new_ring.len();
    let carried: Vec<Option<f64>> = new_ring
        .iter()
        .map(|p| weight_of.get(&key(p)).copied().filter(|w| !w.is_nan()))
        .collect();
    let known: Vec<usize> = (0..n).filter(|&i| carried[i].is_some()).collect();
    if known.is_empty() {
        return vec![0.0; n];
    }
    if known.len() == n {
        return carried.into_iter().flatten().collect();
    }
    // The known points once more before and after, for the points between the last and the
    // first of them.
    let mut xp = Vec::with_capacity(3 * known.len());
    let mut fp = Vec::with_capacity(3 * known.len());
    for turn in [-1.0, 0.0, 1.0] {
        for &i in &known {
            xp.push(i as f64 + turn * n as f64);
            fp.push(carried[i].unwrap_or(0.0));
        }
    }
    (0..n).map(|i| interp(i as f64, &xp, &fp)).collect()
}

/// Insert points along a boundary ring until it holds `target_n` vertices.
///
/// New points are placed on the ring's own edges, so the rim keeps its shape, and the
/// surplus goes to the longest edges first to keep spacing even.
///
/// A subdivided edge belongs to exactly one surviving face, so that face is replaced by a
/// fan onto its opposite ("third") vertex:
///
/// ```text
///         C                       C
///        / \                    / | \  \
///       /   \        ->        /  |  \    \
///      A-----B                A--P1---P2---B
/// ```
///
/// Without this the new points would be T-junctions on an edge no face knows about, and the
/// stitched mesh could not close. A face carrying two rim edges has no corner off the
/// subdivision, so it fans from the polygon centroid instead, avoiding zero-area triangles.
///
/// The new vertices follow those of the mesh, the fans its other faces. Returns the densified
/// ring in walk order. A ring of fewer than three points, with `target_n` points already or
/// not on the mesh is returned as it is, the latter two with a message.
pub fn densify_boundary(
    mesh: &mut SurfaceMesh,
    ring: &[Point],
    target_n: usize,
    report: &mut dyn Report,
) -> Vec<Point> {
    let n = ring.len();
    if n < 3 || target_n <= n {
        if target_n < n {
            report.info(&format!(
                "Warning: boundary ring has {n} points, more than the target {target_n}; \
                 leaving it as it is (reducing it would need edge collapses on the CCTA mesh)."
            ));
        }
        return ring.to_vec();
    }
    let extra = target_n - n;

    let lookup = VertexLookup::new(mesh);
    let on_mesh: Option<Vec<usize>> = ring
        .iter()
        .map(|p| lookup.vertex((p.x, p.y, p.z)))
        .collect();
    let Some(idx) = on_mesh else {
        report.info("Warning: boundary ring is not on the mesh; skipping densification.");
        return ring.to_vec();
    };

    // Undirected edge -> incident faces, so each ring edge can find its face(s).
    let undirected = |a: usize, b: usize| (a.min(b), a.max(b));
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            edge_faces.entry(undirected(a, b)).or_default().push(fi);
        }
    }

    // Spread the extra points over the ring, longest edge first.
    let edges: Vec<(usize, usize)> = (0..n).map(|i| (idx[i], idx[(i + 1) % n])).collect();
    let lengths: Vec<f64> = edges
        .iter()
        .map(|&(a, b)| (mesh.vertices[b] - mesh.vertices[a]).norm())
        .collect();
    let mut counts = vec![extra / n; n];
    let mut longest_first: Vec<usize> = (0..n).collect();
    longest_first.sort_by(|&a, &b| lengths[b].total_cmp(&lengths[a]));
    for &e in longest_first.iter().take(extra % n) {
        counts[e] += 1;
    }

    let mut vertices = mesh.vertices.clone();
    let mut inserted: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (&(a, b), &count) in edges.iter().zip(&counts) {
        let (pa, pb) = (mesh.vertices[a], mesh.vertices[b]);
        let ids = (1..=count)
            .map(|j| {
                vertices.push(pa + (pb - pa) * (j as f64 / (count + 1) as f64));
                vertices.len() - 1
            })
            .collect();
        inserted.insert((a, b), ids);
    }

    // Inserted vertices of the directed edge a -> b (reversed if stored b -> a).
    let points_on = |a: usize, b: usize| -> Vec<usize> {
        match inserted.get(&(a, b)) {
            Some(ids) if !ids.is_empty() => ids.clone(),
            _ => match inserted.get(&(b, a)) {
                Some(ids) if !ids.is_empty() => ids.iter().rev().copied().collect(),
                _ => Vec::new(),
            },
        }
    };

    let mut touched: BTreeSet<usize> = BTreeSet::new();
    for (&(a, b), ids) in &inserted {
        if !ids.is_empty() {
            touched.extend(edge_faces.get(&undirected(a, b)).into_iter().flatten());
        }
    }

    let mut faces: Vec<[usize; 3]> = mesh
        .faces
        .iter()
        .enumerate()
        .filter(|(fi, _)| !touched.contains(fi))
        .map(|(_, f)| *f)
        .collect();
    for &fi in &touched {
        let f = mesh.faces[fi];
        let mut poly: Vec<usize> = Vec::new();
        let mut on_subdivided: Vec<usize> = Vec::new();
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            poly.push(a);
            let mids = points_on(a, b);
            if !mids.is_empty() {
                on_subdivided.extend([a, b]);
            }
            poly.extend(mids);
        }
        match f.iter().find(|v| !on_subdivided.contains(v)) {
            Some(apex) => {
                let r = poly.iter().position(|v| v == apex).unwrap_or(0);
                poly.rotate_left(r);
                for i in 1..poly.len() - 1 {
                    faces.push([poly[0], poly[i], poly[i + 1]]);
                }
            }
            None => {
                let centroid = poly.iter().map(|&v| vertices[v]).sum::<Point>() / poly.len() as f64;
                vertices.push(centroid);
                let c = vertices.len() - 1;
                for i in 0..poly.len() {
                    faces.push([c, poly[i], poly[(i + 1) % poly.len()]]);
                }
            }
        }
    }

    let mut dense = Vec::with_capacity(target_n);
    for edge in &edges {
        dense.push(vertices[edge.0]);
        dense.extend(inserted[edge].iter().map(|&j| vertices[j]));
    }
    mesh.vertices = vertices;
    mesh.faces = faces;
    dense
}

/// Order boundary points into a connected ring by walking mesh edges.
///
/// Starting from the first point in `points`, the function follows edges to unvisited
/// boundary neighbours (the lowest vertex of them) until no further boundary neighbour can be
/// reached. If that does not visit every point, the points are ordered by their angle about
/// their centroid in their best-fit plane instead.
///
/// Points that are no vertices of the mesh are left out, unless none is one: then the points
/// come back as they are.
pub fn order_points_list(mesh: &SurfaceMesh, points: &[Point]) -> Vec<Point> {
    if points.len() <= 1 {
        return points.to_vec();
    }
    let lookup = VertexLookup::new(mesh);
    let mut boundary_indices = Vec::new();
    let mut idx_to_pt: HashMap<usize, Point> = HashMap::new();
    for pt in points {
        if let Some(idx) = lookup.vertex((pt.x, pt.y, pt.z)) {
            boundary_indices.push(idx);
            idx_to_pt.insert(idx, *pt);
        }
    }
    if boundary_indices.is_empty() {
        return points.to_vec();
    }

    let boundary_set: HashSet<usize> = boundary_indices.iter().copied().collect();
    let adjacency = build_adjacency_map(&mesh.faces);

    let start = boundary_indices[0];
    let mut ordered = vec![start];
    let mut visited = HashSet::from([start]);
    let mut current = start;
    while let Some(next) = adjacency
        .get(&current)
        .into_iter()
        .flatten()
        .copied()
        .filter(|n| boundary_set.contains(n) && !visited.contains(n))
        .min()
    {
        current = next;
        ordered.push(current);
        visited.insert(current);
    }
    if visited.len() == boundary_indices.len() {
        return ordered.iter().map(|i| idx_to_pt[i]).collect();
    }

    // Broken connectivity: fall back to plane-fit + counterclockwise projection.
    let pts: Vec<Point> = boundary_indices.iter().map(|i| idx_to_pt[i]).collect();
    let centroid = mean(&pts);
    let (u, normal) = principal_axes(&pts);
    let v = normal.cross(&u);
    let angles: Vec<f64> = pts
        .iter()
        .map(|p| {
            let centred = p - centroid;
            centred.dot(&v).atan2(centred.dot(&u))
        })
        .collect();
    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|&a, &b| angles[a].total_cmp(&angles[b]));
    order.into_iter().map(|k| pts[k]).collect()
}

/// Rotate a boundary ring so the point with the highest z-value is first.
pub fn adjust_start_point_by_z(boundary_pts: &[Point]) -> Vec<Point> {
    let mut start = 0;
    for (i, p) in boundary_pts.iter().enumerate() {
        if p.z > boundary_pts[start].z {
            start = i;
        }
    }
    rotated(boundary_pts, start)
}

/// Rotate a boundary ring so the point nearest to `iv_pt` is first.
pub fn rotate_to_nearest_iv(boundary_pts: &[Point], iv_pt: &Point) -> Vec<Point> {
    let mut start = 0;
    let mut nearest = f64::INFINITY;
    for (i, p) in boundary_pts.iter().enumerate() {
        let distance = (p - iv_pt).norm();
        if distance < nearest {
            nearest = distance;
            start = i;
        }
    }
    rotated(boundary_pts, start)
}

fn rotated(ring: &[Point], start: usize) -> Vec<Point> {
    let mut ring = ring.to_vec();
    ring.rotate_left(start);
    ring
}

/// The ring walked the other way round, from the same first point.
fn reversed_from_start(ring: &[Point]) -> Vec<Point> {
    ring.iter()
        .take(1)
        .chain(ring.iter().skip(1).rev())
        .copied()
        .collect()
}

/// Subsample IV points to match the boundary ring count (every `point_step`-th), then compare
/// total point-wise distance for the ring as-is vs reversed (index 0 kept fixed), and return
/// the nearer of the two. Works reliably when both rings start near the same spatial location
/// (i.e. after [`rotate_to_nearest_iv`]).
pub fn fix_ring_direction_by_distance(
    boundary_pts: &[Point],
    iv_pts: &[Point],
    point_step: usize,
) -> Vec<Point> {
    let iv_sub: Vec<Point> = iv_pts
        .iter()
        .step_by(point_step.max(1))
        .take(boundary_pts.len())
        .copied()
        .collect();
    let reversed_pts = reversed_from_start(boundary_pts);
    let total_dist =
        |pts: &[Point]| -> f64 { pts.iter().zip(&iv_sub).map(|(b, iv)| (b - iv).norm()).sum() };
    if total_dist(&reversed_pts) < total_dist(boundary_pts) {
        reversed_pts
    } else {
        boundary_pts.to_vec()
    }
}

/// Match the CCTA boundary ring's winding direction to the IV ring.
///
/// Uses Newell's method on the IV ring to get a reference normal that by construction makes
/// the IV ring appear CCW. Projecting the CCTA ring onto that same normal gives a negative
/// signed area when it winds in the opposite direction, in which case the ring is reversed
/// (keeping index 0 fixed).
pub fn fix_ring_direction_by_winding(boundary_pts: &[Point], iv_pts: &[Point]) -> Vec<Point> {
    let normal = newell_normal(iv_pts);
    if signed_area_projected(boundary_pts, &normal) < 0.0 {
        reversed_from_start(boundary_pts)
    } else {
        boundary_pts.to_vec()
    }
}

/// Whether a boundary ring is the ostium on the aortic wall: at least `min_fraction` of its
/// points are aortic.
///
/// A ring left by removing the vessel up to the aorta (the proximal region included) runs
/// partly over aortic vertices; one left inside the vessel (only the overlap removed) has
/// none.
pub fn ring_is_ostium(ring: &[Point], aorta_points: &[Point], min_fraction: f64) -> bool {
    if ring.is_empty() || aorta_points.is_empty() {
        return false;
    }
    let aorta: HashSet<[u64; 3]> = aorta_points.iter().map(key).collect();
    let on_aorta = ring.iter().filter(|p| aorta.contains(&key(p))).count();
    on_aorta as f64 >= min_fraction * ring.len() as f64
}

/// What [`prepare_prox_dist_boundary_pts`] does to the two rings.
#[derive(Debug, Clone, PartialEq)]
pub struct RingPreparation<'a> {
    /// Whether the proximal ring is the ostium. `None` decides by the ring itself (see
    /// [`ring_is_ostium`]) and says so.
    pub proximal_is_ostium: Option<bool>,
    /// Lumen points of the most proximal intravascular frame.
    pub proximal_iv_frame_pts: Option<&'a [ContourPoint]>,
    pub ostium_angle_threshold_deg: f64,
    pub clamp_overshoot: f64,
    /// Number of points each ring is densified to, `None` leaves the rings as they are.
    pub target_n: Option<usize>,
    /// Direction from the distal to the proximal end of the intravascular segment.
    pub prox_outward: Option<Vector3<f64>>,
    /// Whether the proximal ring starts at its highest point (`"highest_z"`). An ostial ring
    /// is then conditioned as two halves.
    pub prox_highest_z: bool,
    pub proximal_aortic_thickness: Option<f64>,
    pub seam_points_a: usize,
    pub seam_points_b: usize,
    /// Ends that were cut flat at a tree contour and are only densified.
    pub clean_proximal: bool,
    pub clean_distal: bool,
}

impl Default for RingPreparation<'_> {
    fn default() -> Self {
        Self {
            proximal_is_ostium: None,
            proximal_iv_frame_pts: None,
            ostium_angle_threshold_deg: 45.0,
            clamp_overshoot: 1.0,
            target_n: None,
            prox_outward: None,
            prox_highest_z: false,
            proximal_aortic_thickness: None,
            seam_points_a: 2,
            seam_points_b: 4,
            clean_proximal: false,
            clean_distal: false,
        }
    }
}

/// The two rings [`prepare_prox_dist_boundary_pts`] made ready for the stitch.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedRings {
    pub prox_pts: Vec<Point>,
    pub dist_pts: Vec<Point>,
    /// Half A weight of each proximal point from the two-half conditioning (see
    /// [`blend_half_seams`]), `None` whenever that did not run.
    pub prox_half_a_weight: Option<Vec<f64>>,
}

/// Pick and condition the two boundary rings that will be stitched.
///
/// Both rims get [`flatten_smooth_respace`], then are densified to `target_n` points so the
/// stitch is a clean strip. An ostial proximal ring additionally gets the plane handling in
/// [`condition_ostium_ring`] before densification.
///
/// A `"highest_z"` ostial proximal ring skips all of that in favour of
/// [`condition_ostium_ring_two_half`] instead: a steep-angle (e.g. anomalous, intramural)
/// takeoff can leave that ring's aorta-facing half almost perpendicular to its
/// coronary-facing half, so a single flatten-smooth-or-clamp treatment fights the real
/// geometry. This has only been observed on the ostial proximal ring: the distal ring always
/// takes the plain path above.
///
/// A ring whose end was cut flat at a tree contour (see [`super::end_cuts`]) is only
/// densified.
///
/// `rings` are the boundary rings of `mesh` in walk order, `aorta_points` its aortic
/// vertices. The conditioned rings are written into `mesh`.
///
/// Fails for fewer than two rings.
pub fn prepare_prox_dist_boundary_pts(
    mesh: &mut SurfaceMesh,
    rings: &[Vec<Point>],
    aorta_points: &[Point],
    prox_centroid: &Point,
    dist_centroid: &Point,
    settings: &RingPreparation,
    report: &mut dyn Report,
) -> Result<PreparedRings, String> {
    let Some((prox, dist, leftover)) = assign_rings_to_ends(rings, prox_centroid, dist_centroid)
    else {
        return Err(format!(
            "Stitching needs a proximal and a distal boundary ring, but {} were found. \
             Re-run the removal with target_boundaries=2 so both rims are kept as separate rings.",
            rings.len()
        ));
    };
    let (prox_ring, dist_ring) = (&rings[prox], &rings[dist]);
    if !leftover.is_empty() {
        let sizes: Vec<String> = leftover
            .iter()
            .map(|&k| rings[k].len().to_string())
            .collect();
        report.info(&format!(
            "Warning: {} boundary ring(s) [{}] are not adjacent to either IV end and are \
             left unstitched.",
            leftover.len(),
            sizes.join(", ")
        ));
    }

    let proximal_is_ostium = settings.proximal_is_ostium.unwrap_or_else(|| {
        let is_ostium = ring_is_ostium(prox_ring, aorta_points, OSTIUM_MIN_FRACTION);
        report.info(proximal_ring_message(is_ostium));
        is_ostium
    });

    let mut prox_half_a_weight = None;
    let mut prox_pts;
    if settings.prox_highest_z && proximal_is_ostium {
        let two_half = TwoHalfSettings {
            angle_threshold_deg: settings.ostium_angle_threshold_deg,
            seam_points_a: settings.seam_points_a,
            seam_points_b: settings.seam_points_b,
            ..TwoHalfSettings::new(settings.proximal_aortic_thickness, settings.clamp_overshoot)
        };
        (prox_pts, prox_half_a_weight) = condition_ostium_ring_two_half(
            mesh,
            prox_ring,
            prox_centroid,
            settings.proximal_iv_frame_pts,
            &two_half,
            report,
        );
    } else if settings.clean_proximal {
        prox_pts = prox_ring.clone();
    } else {
        prox_pts = flatten_smooth_respace(mesh, prox_ring);
        if proximal_is_ostium {
            let iv_pts: Option<Vec<Point>> = settings
                .proximal_iv_frame_pts
                .map(|pts| pts.iter().map(|p| Point::new(p.x, p.y, p.z)).collect());
            prox_pts = condition_ostium_ring(
                mesh,
                &prox_pts,
                prox_centroid,
                iv_pts.as_deref(),
                settings.prox_outward.as_ref(),
                settings.ostium_angle_threshold_deg,
                settings.clamp_overshoot,
                aorta_points,
                report,
            );
        }
    }

    let mut dist_pts = if settings.clean_distal {
        dist_ring.clone()
    } else {
        flatten_smooth_respace(mesh, dist_ring)
    };

    // Densify last, so inserted points interpolate between final positions.
    if let Some(target_n) = settings.target_n.filter(|&n| n > 0) {
        let conditioned_prox = prox_pts.clone();
        prox_pts = densify_boundary(mesh, &prox_pts, target_n, report);
        dist_pts = densify_boundary(mesh, &dist_pts, target_n, report);
        if let Some(weights) = prox_half_a_weight.as_mut() {
            *weights = carry_ring_weights(&conditioned_prox, weights, &prox_pts);
        }
    }

    Ok(PreparedRings {
        prox_pts,
        dist_pts,
        prox_half_a_weight,
    })
}

/// What is said about the proximal ring when it was not said whether it is the ostium.
pub fn proximal_ring_message(is_ostium: bool) -> &'static str {
    if is_ostium {
        "Proximal ring is the ostium on the aorta."
    } else {
        "Proximal ring is inside the vessel, not the ostium."
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::Collected;
    use approx::assert_relative_eq;
    use std::f64::consts::TAU;

    fn p(x: f64, y: f64, z: f64) -> Point {
        Point::new(x, y, z)
    }

    /// `n` points on a circle around the z axis, counterclockwise seen from +z, the first
    /// at the angle `phase`.
    fn circle(n: usize, radius: f64, z: f64, phase: f64) -> Vec<Point> {
        (0..n)
            .map(|i| {
                let a = phase + i as f64 * TAU / n as f64;
                p(radius * a.cos(), radius * a.sin(), z)
            })
            .collect()
    }

    /// A tube of radius 1 along z with a ring of `n` vertices at z = 0, 1, ..., `layers`,
    /// open at both ends.
    fn tube(n: usize, layers: usize) -> SurfaceMesh {
        let vertices: Vec<Point> = (0..=layers)
            .flat_map(|layer| circle(n, 1.0, layer as f64, 0.05))
            .collect();
        let mut faces = Vec::new();
        for layer in 0..layers {
            for i in 0..n {
                let a = layer * n + i;
                let b = layer * n + (i + 1) % n;
                faces.push([a, b, a + n]);
                faces.push([b, b + n, a + n]);
            }
        }
        SurfaceMesh { vertices, faces }
    }

    /// The rim of `mesh` at height `z`, in walk order.
    fn rim_at(mesh: &SurfaceMesh, z: f64) -> Vec<Point> {
        let seed: Vec<Point> = mesh
            .vertices
            .iter()
            .filter(|v| (v.z - z).abs() < 1e-9)
            .take(1)
            .copied()
            .collect();
        boundary_rings_from_flat(mesh, &seed).remove(0)
    }

    fn is_vertex(mesh: &SurfaceMesh, point: &Point) -> bool {
        VertexLookup::new(mesh)
            .vertex((point.x, point.y, point.z))
            .is_some()
    }

    fn assert_points_eq(got: &[Point], want: &[Point], epsilon: f64) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).norm() <= epsilon, "{g:?} is not {w:?}");
        }
    }

    /// Whether `b` is `a` from another start, walked the same or the other way.
    fn same_loop(a: &[Point], b: &[Point]) -> bool {
        let n = a.len();
        let Some(at) = b.iter().position(|q| *q == a[0]) else {
            return false;
        };
        n == b.len()
            && ((0..n).all(|k| b[(at + k) % n] == a[k])
                || (0..n).all(|k| b[(at + n - k) % n] == a[k]))
    }

    fn iv_frame(points: &[Point], aortic: impl Fn(&Point) -> bool) -> Vec<ContourPoint> {
        points
            .iter()
            .enumerate()
            .map(|(i, q)| ContourPoint {
                frame_index: 0,
                point_index: i as u32,
                x: q.x,
                y: q.y,
                z: q.z,
                aortic: aortic(q),
            })
            .collect()
    }

    #[test]
    fn numpy_helpers_count_as_numpy_does() {
        assert_eq!(linspace(1.0, 5, true), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(linspace(1.0, 4, false), vec![0.0, 0.25, 0.5, 0.75]);
        assert_eq!(searchsorted_right(&[0.0, 1.0, 1.0, 2.0], 1.0), 3);
        assert_eq!(searchsorted_right(&[0.0, 1.0, 1.0, 2.0], -1.0), 0);
        let (xp, fp) = ([0.0, 1.0, 3.0], [10.0, 20.0, 0.0]);
        assert_eq!(interp(-5.0, &xp, &fp), 10.0);
        assert_eq!(interp(0.5, &xp, &fp), 15.0);
        assert_eq!(interp(2.0, &xp, &fp), 10.0);
        assert_eq!(interp(9.0, &xp, &fp), 0.0);
        let (segments, cumulative) =
            arc_lengths(&[p(0.0, 0.0, 0.0), p(3.0, 4.0, 0.0), p(3.0, 4.0, 2.0)]);
        assert_eq!(segments, vec![5.0, 2.0]);
        assert_eq!(cumulative, vec![0.0, 5.0, 7.0]);
    }

    #[test]
    fn rings_of_a_flat_list_are_the_whole_rims() {
        let mesh = tube(12, 3);
        // One point of each rim and one that is no vertex.
        let flat = [
            mesh.vertices[5],
            mesh.vertices[3 * 12 + 2],
            p(9.0, 9.0, 9.0),
        ];
        let rings = boundary_rings_from_flat(&mesh, &flat);
        assert_eq!(rings.len(), 2);
        for ring in &rings {
            assert_eq!(ring.len(), 12);
            assert!(ring.iter().all(|q| q.z == ring[0].z));
            // Walk order: every point is next to the one before it.
            for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                assert_relative_eq!((a - b).norm(), 2.0 * (TAU / 24.0).sin(), epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn rings_go_to_the_nearer_end_as_a_whole() {
        let mut low = circle(8, 1.0, 0.0, 0.0);
        let high = circle(8, 1.0, 5.0, 0.0);
        // A stray point of the lower ring next to the upper centroid does not split it.
        low[0] = p(0.0, 0.0, 4.0);
        let far = circle(8, 1.0, 40.0, 0.0);
        let (prox, dist) = (p(0.0, 0.0, 5.2), p(0.0, 0.0, 0.3));
        let rings = vec![low.clone(), high.clone()];
        assert_eq!(
            assign_rings_to_ends(&rings, &prox, &dist),
            Some((1, 0, vec![]))
        );
        assert_eq!(
            assign_rings_to_ends(&rings, &dist, &prox),
            Some((0, 1, vec![]))
        );
        let rings = vec![far, low.clone(), high];
        assert_eq!(
            assign_rings_to_ends(&rings, &prox, &dist),
            Some((2, 1, vec![0]))
        );
        assert_eq!(assign_rings_to_ends(&[low], &prox, &dist), None);
        assert_eq!(assign_rings_to_ends(&[], &prox, &dist), None);
    }

    #[test]
    fn smoothing_keeps_the_calibre_of_a_ring() {
        assert_relative_eq!(
            ring_calibre(&circle(17, 2.0, 1.0, 0.3)),
            2.0,
            epsilon = 1e-12
        );
        // A jagged ring: every other point further out.
        let ring: Vec<Point> = (0..17)
            .map(|i| {
                let a = i as f64 * TAU / 17.0;
                let r = if i % 2 == 0 { 2.3 } else { 1.7 };
                p(r * a.cos(), r * a.sin(), 0.0)
            })
            .collect();
        let roughness = |pts: &[Point]| -> f64 {
            let radii: Vec<f64> = pts.iter().map(|q| (q - mean(pts)).norm()).collect();
            let mid = radii.iter().sum::<f64>() / radii.len() as f64;
            radii.iter().map(|r| (r - mid).abs()).fold(0.0, f64::max)
        };
        let plain = smooth_ring_laplacian(&ring, 5, 0.5);
        let kept = smooth_ring_preserving_size(&ring, 5, 0.5);
        assert!(ring_calibre(&plain) < 0.9 * ring_calibre(&ring));
        assert_relative_eq!(ring_calibre(&kept), ring_calibre(&ring), epsilon = 1e-12);
        assert!(roughness(&kept) < 0.5 * roughness(&ring));
        // Too few points to smooth.
        assert_eq!(
            smooth_ring_preserving_size(&ring[..2], 5, 0.5),
            ring[..2].to_vec()
        );
        assert_eq!(smooth_ring_laplacian(&ring, 5, 1.0), ring);
    }

    #[test]
    fn redistributing_spaces_a_ring_evenly_from_its_first_point() {
        // A square of side 2 with its points crowded on the first side.
        let ring = [
            p(0.0, 0.0, 0.0),
            p(0.1, 0.0, 0.0),
            p(0.2, 0.0, 0.0),
            p(2.0, 0.0, 0.0),
            p(2.0, 2.0, 0.0),
            p(0.0, 2.0, 0.0),
        ];
        let want = [
            p(0.0, 0.0, 0.0),
            p(1.0, 0.0, 0.0),
            p(2.0, 0.0, 0.0),
            p(2.0, 1.0, 0.0),
            p(2.0, 2.0, 0.0),
            p(1.0, 2.0, 0.0),
            p(0.0, 2.0, 0.0),
            p(0.0, 1.0, 0.0),
        ];
        assert_points_eq(&redistribute_ring_evenly(&ring, Some(8)), &want, 1e-12);
        let same_count = redistribute_ring_evenly(&ring, None);
        assert_eq!(same_count.len(), 6);
        assert_eq!(same_count[0], ring[0]);
        assert_relative_eq!(
            (same_count[1] - same_count[0]).norm(),
            8.0 / 6.0,
            epsilon = 1e-12
        );
        // Nothing to respace.
        assert_eq!(
            redistribute_ring_evenly(&ring[..2], Some(8)),
            ring[..2].to_vec()
        );
        assert_eq!(redistribute_ring_evenly(&ring, Some(2)), ring.to_vec());
        let one_place = [p(1.0, 1.0, 1.0); 5];
        assert_eq!(
            redistribute_ring_evenly(&one_place, None),
            one_place.to_vec()
        );
        // The samples say between which points they lie.
        let samples = even_arclength_samples(&ring, 8).unwrap();
        assert_eq!(samples[0], (0, 1, 0.0));
        assert_eq!((samples[7].0, samples[7].1), (5, 0));
        assert_relative_eq!(samples[7].2, 0.5, epsilon = 1e-12);
    }

    #[test]
    fn flattening_writes_the_ring_into_the_mesh() {
        let mut mesh = tube(16, 3);
        // A rim that is neither flat nor smooth.
        for i in 0..16 {
            mesh.vertices[i].z += if i % 2 == 0 { 0.2 } else { -0.2 };
        }
        let seed = [mesh.vertices[0]];
        let ring = boundary_rings_from_flat(&mesh, &seed).remove(0);
        let before = mesh.vertices.len();
        let flat = flatten_smooth_respace(&mut mesh, &ring);
        assert_eq!(flat.len(), 16);
        assert_eq!(mesh.vertices.len(), before);
        assert!(flat.iter().all(|q| is_vertex(&mesh, q)));
        let normal = plane_normal_svd(&flat);
        let centroid = mean(&flat);
        for q in &flat {
            assert_relative_eq!((q - centroid).dot(&normal), 0.0, epsilon = 1e-9);
        }
        let step = (flat[1] - flat[0]).norm();
        for (a, b) in flat.iter().zip(flat.iter().cycle().skip(1)) {
            assert_relative_eq!((a - b).norm(), step, epsilon = 1e-6);
        }
    }

    #[test]
    fn direction_to_the_aorta_comes_from_its_points_first() {
        let centroid = p(1.0, 0.0, 0.0);
        let aorta = [p(1.0, 0.0, 4.0), p(1.0, 2.0, 6.0)];
        let axis = Vector3::new(0.0, 1.0, 0.0);
        assert_eq!(
            toward_aorta(&centroid, &aorta, Some(&axis)),
            (Some(Vector3::new(0.0, 1.0, 5.0)), FROM_AORTA_POINTS)
        );
        assert_eq!(
            toward_aorta(&centroid, &[], Some(&axis)),
            (Some(axis), FROM_VESSEL_AXIS)
        );
        // Aortic points around the ring itself say nothing.
        assert_eq!(
            toward_aorta(&centroid, &[centroid], Some(&axis)),
            (Some(axis), FROM_VESSEL_AXIS)
        );
        assert_eq!(
            toward_aorta(&centroid, &[], Some(&Vector3::zeros())),
            (None, FROM_NOTHING)
        );
        assert_eq!(toward_aorta(&centroid, &[], None), (None, FROM_NOTHING));
    }

    #[test]
    fn ostium_plane_is_moved_clear_of_the_frame() {
        let mut mesh = tube(16, 6);
        let ring = rim_at(&mesh, 6.0);
        // A frame tilted by 30 degrees about the x axis through the middle of the rim: the
        // plane of the rim cuts it, its highest point is 0.3 above.
        let frame: Vec<Point> = circle(20, 0.6, 0.0, 0.0)
            .iter()
            .map(|q| {
                p(
                    q.x,
                    q.y * (TAU / 12.0).cos(),
                    6.0 + q.y * (TAU / 12.0).sin(),
                )
            })
            .collect();
        let aorta = [p(0.0, 0.0, 30.0)];
        let centre = p(0.0, 0.0, 6.0);
        let mut report = Collected::default();
        let out = condition_ostium_ring(
            &mut mesh,
            &ring,
            &centre,
            Some(&frame),
            None,
            45.0,
            1.0,
            &aorta,
            &mut report,
        );
        assert_eq!(
            report.infos,
            vec![
                "Ostium: boundary plane cut the IV frame; moved it 1.30 mm toward the aorta \
                 (direction from aorta_points centroid)."
            ]
        );
        assert_eq!(out.len(), ring.len());
        for (new, old) in out.iter().zip(&ring) {
            assert_relative_eq!(new.z, 7.3, epsilon = 1e-9);
            assert_relative_eq!(new.x, old.x, epsilon = 1e-9);
            assert!(is_vertex(&mesh, new));
        }

        // Planes at 30 degrees are clamped with a threshold below that: the whole ring
        // ends up at least the overshoot off the plane of the frame.
        let mut mesh = tube(16, 6);
        let normal = plane_normal_svd(&frame);
        let out = condition_ostium_ring(
            &mut mesh,
            &ring,
            &centre,
            Some(&frame),
            None,
            20.0,
            1.0,
            &aorta,
            &mut Collected::default(),
        );
        for q in &out {
            assert!((q - centre).dot(&normal).abs() >= 1.0 - 1e-9);
        }

        // No frame, nothing to do.
        let mut mesh = tube(16, 6);
        let mut report = Collected::default();
        let out = condition_ostium_ring(
            &mut mesh,
            &ring,
            &centre,
            None,
            None,
            45.0,
            1.0,
            &aorta,
            &mut report,
        );
        assert_eq!(out, ring);
        assert_eq!(mesh, tube(16, 6));
        assert!(report.infos.is_empty());
    }

    #[test]
    fn longest_run_wraps_around() {
        let run = |text: &str| {
            let mask: Vec<bool> = text.chars().map(|c| c == '1').collect();
            largest_circular_true_run(&mask)
        };
        assert_eq!(run(""), (0, 0));
        assert_eq!(run("000"), (0, 0));
        assert_eq!(run("111"), (0, 3));
        assert_eq!(run("101101"), (2, 2));
        assert_eq!(run("01101110"), (4, 3));
        assert_eq!(run("11001"), (4, 3));
    }

    #[test]
    fn ring_is_split_into_the_half_at_the_aorta_and_the_rest() {
        // Ten points: those at 288, 324, 0, 36 and 72 degrees are on the +x side.
        let ring = circle(10, 1.0, 0.0, 0.0);
        let (half_a, half_b) =
            split_ring_by_aorta_direction(&ring, &p(0.0, 0.0, 0.0), &Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(half_a, [ring[8], ring[9], ring[0], ring[1], ring[2]]);
        assert_eq!(half_b, ring[3..8]);
        // A stray point on the far side does not join Half A.
        let mut stray = ring.clone();
        stray[5] = p(0.2, 0.0, 0.0);
        let (half_a, half_b) =
            split_ring_by_aorta_direction(&stray, &p(0.0, 0.0, 0.0), &Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(half_a.len(), 5);
        assert!(half_b.contains(&stray[5]));
    }

    #[test]
    fn aortic_side_of_a_frame_is_its_longest_flagged_run() {
        let points = circle(10, 1.0, 0.0, 0.0);
        // Flags 1 1 0 1 0 0 0 0 1 1: the run from 8 to 1.
        let flagged = [0, 1, 3, 8, 9];
        let mut frame = iv_frame(&points, |_| false);
        for i in flagged {
            frame[i].aortic = true;
        }
        assert_eq!(
            ostium_aortic_side_points(&frame),
            [points[8], points[9], points[0], points[1]]
        );
        assert!(ostium_aortic_side_points(&iv_frame(&points, |_| false)).is_empty());
    }

    #[test]
    fn open_polyline_is_resampled_by_length_between_its_ends() {
        let line = [p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(4.0, 0.0, 0.0)];
        let out = resample_open_polyline(&line, 5);
        let want: Vec<Point> = (0..5).map(|i| p(i as f64, 0.0, 0.0)).collect();
        assert_points_eq(&out, &want, 1e-12);
        assert_eq!((out[0], out[4]), (line[0], line[2]));
        assert_eq!(resample_open_polyline(&line[..1], 5), line[..1].to_vec());
        assert_eq!(resample_open_polyline(&line, 1), line.to_vec());
        let one_place = [p(1.0, 1.0, 1.0); 3];
        assert_eq!(resample_open_polyline(&one_place, 4), vec![one_place[0]; 4]);
    }

    #[test]
    fn aortic_half_is_the_frame_side_grown_by_the_thickness() {
        // Half of a frame of radius 0.5, from angle 0 to 180 degrees.
        let side: Vec<Point> = circle(40, 0.5, 2.0, 0.0)[..=20].to_vec();
        let centre = p(0.0, 0.0, 2.0);
        // The ring half it replaces runs the other way round and has 9 points.
        let target: Vec<Point> = (0..9)
            .map(|i| p(1.5 - 0.375 * i as f64, 0.3, 2.4))
            .rev()
            .collect();
        let out = duplicate_ostium_half_offset(&side, &centre, 0.8, &target);
        assert_eq!(out.len(), 9);
        // Ends matched to the nearest ends of the target: reversed.
        assert_points_eq(
            &[out[0], out[8]],
            &[p(-1.3, 0.0, 2.0), p(1.3, 0.0, 2.0)],
            1e-9,
        );
        for q in &out {
            assert_relative_eq!(q.z, 2.0, epsilon = 1e-12);
            let radius = (q - centre).norm();
            assert!((1.3 * (TAU / 80.0).cos() - 1e-9..=1.3 + 1e-9).contains(&radius));
        }
    }

    #[test]
    fn spline_keeps_the_ends_and_leaves_unusable_arcs() {
        let mut report = Collected::default();
        // Points on a line come back evenly spaced on it.
        let line: Vec<Point> = [0.0, 1.0, 3.0, 4.0, 7.0, 10.0]
            .iter()
            .map(|&x| p(x, 2.0 * x, 1.0))
            .collect();
        let want: Vec<Point> = (0..6)
            .map(|i| p(2.0 * i as f64, 4.0 * i as f64, 1.0))
            .collect();
        assert_points_eq(&fit_open_spline_ring(&line, 0.0, &mut report), &want, 1e-9);

        // An outlier on an arc is ironed out, the ends stay where they are.
        let mut arc: Vec<Point> = circle(24, 2.0, 0.0, 0.0)[..12].to_vec();
        let clean = arc.clone();
        arc[6] *= 1.3;
        let smooth = fit_open_spline_ring(&arc, 0.5 * 12.0, &mut report);
        assert_eq!((smooth[0], smooth[11]), (arc[0], arc[11]));
        let off = |pts: &[Point]| -> f64 {
            pts.iter()
                .map(|q| (q.norm() - 2.0).abs())
                .fold(0.0, f64::max)
        };
        assert!(off(&smooth) < 0.5 * off(&arc));
        assert!(off(&fit_open_spline_ring(&clean, 0.0, &mut report)) < 1e-3);

        // Too short, or twice at the same place.
        assert_eq!(
            fit_open_spline_ring(&line[..3], 0.0, &mut report),
            line[..3].to_vec()
        );
        let repeated = [line[0], line[1], line[1], line[2], line[3]];
        assert_eq!(
            fit_open_spline_ring(&repeated, 0.0, &mut report),
            repeated.to_vec()
        );
        assert_eq!(report, Collected::default());
    }

    #[test]
    fn hermite_arc_is_evenly_spaced_and_leaves_along_the_tangents() {
        // Straight on: the points divide the chord.
        let (a, b) = (p(1.0, 1.0, 1.0), p(5.0, 1.0, 1.0));
        let along = Vector3::new(1.0, 0.0, 0.0);
        let (points, fractions) = hermite_arc(&a, &along, &b, &along, 3);
        assert_points_eq(
            &points,
            &[p(2.0, 1.0, 1.0), p(3.0, 1.0, 1.0), p(4.0, 1.0, 1.0)],
            1e-9,
        );
        assert_eq!(fractions, vec![0.25, 0.5, 0.75]);

        // Round a corner: in the plane of the tangents, evenly spaced, bending the right way.
        let (a, b) = (p(0.0, 0.0, 0.0), p(1.0, 1.0, 0.0));
        let (out, up) = (Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 1.0, 0.0));
        let (points, _) = hermite_arc(&a, &out, &b, &up, 7);
        assert_eq!(points.len(), 7);
        let all: Vec<Point> = [a].into_iter().chain(points.clone()).chain([b]).collect();
        let steps: Vec<f64> = all.windows(2).map(|w| (w[1] - w[0]).norm()).collect();
        for step in &steps {
            assert_relative_eq!(*step, steps[0], max_relative = 0.02);
        }
        for q in &points {
            assert_eq!(q.z, 0.0);
            assert!(q.y < q.x);
        }
        // The first step leaves along the first tangent rather than along the chord.
        assert!((points[0] - a).normalize().dot(&out) > 0.95);
        assert!(hermite_arc(&a, &out, &b, &up, 0).0.is_empty());
    }

    #[test]
    fn seams_are_blended_and_the_rest_stays() {
        let ring = circle(16, 1.0, 0.0, 0.0);
        // Half A lifted off the plane of Half B: a kink at each seam.
        let half_a: Vec<Point> = ring[..8].iter().map(|q| p(q.x, q.y, 1.0)).collect();
        let half_b = ring[8..].to_vec();
        let mut report = Collected::default();
        let (blended, weights) = blend_half_seams(&half_a, &half_b, 2, 1, &mut report);
        assert_eq!(report, Collected::default());
        assert_eq!((blended.len(), weights.len()), (16, 16));
        // Seam 1 takes the places 6 to 8, seam 2 the places 15, 0 and 1.
        let untouched: Vec<usize> = (2..6).chain(9..15).collect();
        let original: Vec<Point> = half_a.iter().chain(&half_b).copied().collect();
        for &i in &untouched {
            assert_eq!(blended[i], original[i]);
            assert_eq!(weights[i], if i < 8 { 1.0 } else { 0.0 });
        }
        for i in [6, 7, 8, 15, 0, 1] {
            assert!(weights[i] > 0.0 && weights[i] < 1.0);
            assert!(blended[i].z > 0.0 && blended[i].z < 1.0);
        }
        // Falling from Half A to Half B at the first seam, rising again at the second.
        assert!(weights[6] > weights[7] && weights[7] > weights[8]);
        assert!(weights[15] < weights[0] && weights[0] < weights[1]);

        // No seam points: the halves one after the other.
        let (plain, weights) = blend_half_seams(&half_a, &half_b, 0, 0, &mut report);
        assert_eq!(plain, original);
        assert_eq!(weights, [vec![1.0; 8], vec![0.0; 8]].concat());

        // More than the halves can give.
        let (_, weights) = blend_half_seams(&half_a, &half_b, 99, 99, &mut report);
        assert_eq!(
            report.infos,
            vec![
                "Warning: seam points (99, 99) are more than Half A (8 points) / Half B \
                 (8 points) can give; using (3, 3)."
            ]
        );
        // Two points of each half keep their weight.
        assert_eq!(weights.iter().filter(|w| **w == 1.0).count(), 2);
        assert_eq!(weights.iter().filter(|w| **w == 0.0).count(), 2);
    }

    #[test]
    fn displacement_of_a_rim_fades_over_the_layers_behind_it() {
        let mut mesh = tube(12, 6);
        let untouched = mesh.clone();
        let old: Vec<Point> = mesh.vertices[..12].to_vec();
        let shift = Vector3::new(0.4, 0.0, -1.2);
        let new: Vec<Point> = old.iter().map(|q| q + shift).collect();
        write_ring_to_mesh(&mut mesh, &old, &new);
        taper_ring_displacement(&mut mesh, &old, &new, 3);
        for (layer, share) in [1.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0].iter().enumerate() {
            for i in 0..12 {
                let v = layer * 12 + i;
                let moved = mesh.vertices[v] - untouched.vertices[v];
                assert_relative_eq!((moved - shift * *share).norm(), 0.0, epsilon = 1e-12);
            }
        }
        // A ring that is not on the mesh moves nothing.
        let mut mesh = untouched.clone();
        taper_ring_displacement(&mut mesh, &old, &new, 3);
        assert_eq!(mesh, untouched);
    }

    #[test]
    fn two_half_conditioning_replaces_the_aortic_half_and_weights_it() {
        let mut mesh = tube(24, 6);
        let ring = rim_at(&mesh, 6.0);
        // The ostial frame half a millimetre below the rim; its +y side is aortic.
        let centre = p(0.0, 0.0, 5.5);
        let frame = iv_frame(&circle(20, 0.6, 5.5, 0.1), |q| q.y > 0.0);
        let settings = TwoHalfSettings::new(Some(0.8), 1.0);
        let mut report = Collected::default();
        let (out, weights) = condition_ostium_ring_two_half(
            &mut mesh,
            &ring,
            &centre,
            Some(&frame),
            &settings,
            &mut report,
        );
        let weights = weights.unwrap();
        assert_eq!((out.len(), weights.len()), (24, 24));
        assert_eq!(mesh.vertices.len(), tube(24, 6).vertices.len());
        assert!(out.iter().all(|q| is_vertex(&mesh, q)));
        assert!(weights.iter().all(|w| (0.0..=1.0).contains(w)));
        let (mut on_a, mut on_b) = (0, 0);
        for (q, &w) in out.iter().zip(&weights) {
            let radius = (q - centre).xy().norm();
            if w == 1.0 {
                // The side of the frame, grown from 0.6 to 1.4, in the plane of the frame. A
                // point lies on a chord of that arc, so a little inside it.
                on_a += 1;
                assert!(q.y > 0.0);
                assert_relative_eq!(q.z, 5.5, epsilon = 1e-9);
                assert!((1.35..=1.4 + 1e-9).contains(&radius), "{q:?} at {radius}");
            } else if w == 0.0 {
                // The coronary half keeps its own shape.
                on_b += 1;
                assert!(q.y < 0.0);
                assert_relative_eq!(q.z, 6.0, epsilon = 1e-6);
                assert_relative_eq!(radius, 1.0, epsilon = 0.1);
            }
        }
        assert!(
            on_a >= 4 && on_b >= 2,
            "{on_a} points on Half A, {on_b} on Half B"
        );
        // Evenly spaced along the new ring.
        let steps: Vec<f64> = out
            .iter()
            .zip(out.iter().cycle().skip(1))
            .map(|(a, b)| (a - b).norm())
            .collect();
        let longest = steps.iter().copied().fold(0.0, f64::max);
        let shortest = steps.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            longest < 1.25 * shortest,
            "steps from {shortest} to {longest}"
        );
        // The layer behind the rim followed the aortic half outwards.
        let widest = |mesh: &SurfaceMesh| -> f64 {
            mesh.vertices
                .iter()
                .filter(|v| (v.z - 5.0).abs() < 0.45)
                .map(|v| v.xy().norm())
                .fold(0.0, f64::max)
        };
        assert!(widest(&mesh) > widest(&tube(24, 6)) + 0.1);

        // Without a frame, or without an aortic side, the ring is left alone.
        let mut mesh = tube(24, 6);
        let unchanged = (ring.clone(), None);
        assert_eq!(
            condition_ostium_ring_two_half(&mut mesh, &ring, &centre, None, &settings, &mut report),
            unchanged
        );
        let no_side = iv_frame(&circle(20, 0.6, 5.5, 0.1), |_| false);
        assert_eq!(
            condition_ostium_ring_two_half(
                &mut mesh,
                &ring,
                &centre,
                Some(&no_side),
                &settings,
                &mut report
            ),
            unchanged
        );
        assert_eq!(mesh, tube(24, 6));
    }

    #[test]
    fn weights_follow_their_points_and_fill_in_between() {
        let ring = circle(4, 1.0, 0.0, 0.0);
        let weights = [1.0, 0.0, 0.0, 1.0];
        // From another start and the other way round.
        let turned = [ring[2], ring[1], ring[0], ring[3]];
        assert_eq!(
            carry_ring_weights(&ring, &weights, &turned),
            vec![0.0, 0.0, 1.0, 1.0]
        );
        // New points between the known ones, also between the last and the first.
        let mid = |a: usize, b: usize| (ring[a] + ring[b]) / 2.0;
        let denser = [
            mid(3, 0),
            ring[0],
            mid(0, 1),
            ring[1],
            ring[2],
            mid(2, 3),
            mid(2, 3) * 0.9,
            ring[3],
        ];
        let carried = carry_ring_weights(&ring, &weights, &denser);
        let want = [1.0, 1.0, 0.5, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        for (got, want) in carried.iter().zip(want) {
            assert_relative_eq!(*got, want, epsilon = 1e-12);
        }
        // Nothing known.
        assert_eq!(
            carry_ring_weights(&ring, &weights, &[mid(0, 1), mid(1, 2)]),
            vec![0.0, 0.0]
        );
    }

    #[test]
    fn densifying_adds_points_on_the_rim_and_faces_that_use_them() {
        let untouched = tube(16, 3);
        let mut mesh = untouched.clone();
        let ring = rim_at(&mesh, 0.0);
        let mut report = Collected::default();
        let dense = densify_boundary(&mut mesh, &ring, 24, &mut report);
        assert_eq!(report, Collected::default());
        assert_eq!(dense.len(), 24);
        assert_eq!(dense[0], ring[0]);
        assert_eq!(mesh.vertices.len(), untouched.vertices.len() + 8);
        assert_eq!(mesh.faces.len(), untouched.faces.len() + 8);
        // The old vertices and the faces off the rim are where they were.
        assert_eq!(
            mesh.vertices[..untouched.vertices.len()],
            untouched.vertices[..]
        );
        for q in &dense {
            assert!(is_vertex(&mesh, q));
            assert_relative_eq!(q.z, 0.0, epsilon = 1e-12);
            let radius = q.xy().norm();
            assert!(((TAU / 32.0).cos() - 1e-12..=1.0 + 1e-12).contains(&radius));
        }
        // The dense ring is the open rim of the mesh now: no point left hanging on an edge.
        let rim = rim_at(&mesh, 0.0);
        assert!(same_loop(&dense, &rim));
        assert_eq!(rim_at(&mesh, 3.0).len(), 16);
        // The old points are all still in it, in their order.
        let kept: Vec<Point> = dense.iter().filter(|q| ring.contains(q)).copied().collect();
        assert_eq!(kept, ring);

        // More new points than edges: several on one edge.
        let mut mesh = untouched.clone();
        let dense = densify_boundary(&mut mesh, &ring, 50, &mut report);
        assert_eq!(dense.len(), 50);
        assert!(same_loop(&dense, &rim_at(&mesh, 0.0)));
        assert_eq!(mesh.faces.len(), untouched.faces.len() + 34);

        // Nothing to add.
        let mut mesh = untouched.clone();
        assert_eq!(densify_boundary(&mut mesh, &ring, 16, &mut report), ring);
        assert_eq!(
            densify_boundary(&mut mesh, &ring[..2], 16, &mut report),
            ring[..2].to_vec()
        );
        assert_eq!(report, Collected::default());
        assert_eq!(densify_boundary(&mut mesh, &ring, 10, &mut report), ring);
        let away: Vec<Point> = ring
            .iter()
            .map(|q| q + Vector3::new(0.0, 0.0, 9.0))
            .collect();
        assert_eq!(densify_boundary(&mut mesh, &away, 20, &mut report), away);
        assert_eq!(
            report.infos,
            vec![
                "Warning: boundary ring has 16 points, more than the target 10; leaving it as \
                 it is (reducing it would need edge collapses on the CCTA mesh).",
                "Warning: boundary ring is not on the mesh; skipping densification.",
            ]
        );
        assert_eq!(mesh, untouched);
    }

    #[test]
    fn points_are_ordered_along_the_edges_of_the_mesh() {
        let mesh = tube(12, 2);
        let rim: Vec<Point> = mesh.vertices[..12].to_vec();
        let shuffled: Vec<Point> = [7, 2, 11, 0, 5, 9, 1, 4, 10, 3, 8, 6]
            .iter()
            .map(|&i| rim[i])
            .collect();
        let ordered = order_points_list(&mesh, &shuffled);
        assert_eq!(ordered[0], rim[7]);
        assert!(same_loop(&ordered, &rim));
        // Of the two ways round, the one to the vertex with the lower number.
        assert_eq!(ordered[1], rim[6]);
        // Not all of a rim: the points are put in order around their middle.
        let part: Vec<Point> = [0, 6, 3, 9].iter().map(|&i| rim[i]).collect();
        let around = order_points_list(&mesh, &part);
        assert!(same_loop(&around, &[rim[0], rim[3], rim[6], rim[9]]));
        // Not on the mesh, or nothing to order.
        let away = [p(5.0, 5.0, 5.0), p(6.0, 5.0, 5.0)];
        assert_eq!(order_points_list(&mesh, &away), away.to_vec());
        assert_eq!(order_points_list(&mesh, &rim[..1]), rim[..1].to_vec());
    }

    #[test]
    fn rings_start_and_run_as_the_intravascular_ring_does() {
        let mut ring = circle(8, 1.0, 0.0, 0.0);
        ring[5].z = 0.7;
        ring[2].z = 0.7;
        // The first of the highest points.
        let from_top = adjust_start_point_by_z(&ring);
        assert_eq!(from_top[0], ring[2]);
        assert!(same_loop(&from_top, &ring));
        assert_eq!(from_top[1], ring[3]);
        let from_nearest = rotate_to_nearest_iv(&ring, &p(-1.1, 0.1, 0.0));
        assert_eq!((from_nearest[0], from_nearest[1]), (ring[4], ring[5]));

        let ring = circle(8, 1.0, 0.0, 0.0);
        let iv = circle(16, 0.8, 0.2, 0.0);
        let backwards: Vec<Point> = [0, 7, 6, 5, 4, 3, 2, 1].iter().map(|&i| ring[i]).collect();
        // Every second intravascular point lies next to a ring point.
        assert_eq!(fix_ring_direction_by_distance(&backwards, &iv, 2), ring);
        assert_eq!(fix_ring_direction_by_distance(&ring, &iv, 2), ring);
        assert_eq!(fix_ring_direction_by_winding(&backwards, &iv), ring);
        assert_eq!(fix_ring_direction_by_winding(&ring, &iv), ring);
    }

    #[test]
    fn ostium_is_a_ring_with_enough_aortic_points() {
        let ring = circle(8, 1.0, 0.0, 0.0);
        let far = p(9.0, 9.0, 9.0);
        assert!(ring_is_ostium(&ring, &[ring[0], ring[5], far], 0.25));
        assert!(!ring_is_ostium(&ring, &[ring[0], far], 0.25));
        assert!(ring_is_ostium(&ring, &[ring[0], far], 0.125));
        assert!(!ring_is_ostium(&ring, &[], 0.25));
        assert!(!ring_is_ostium(&[], &[far], 0.25));
    }

    #[test]
    fn preparing_conditions_and_densifies_both_rings() {
        let untouched = tube(16, 6);
        let rings = vec![rim_at(&untouched, 0.0), rim_at(&untouched, 6.0)];
        let (prox, dist) = (p(0.0, 0.0, 6.5), p(0.0, 0.0, -0.5));

        let mut mesh = untouched.clone();
        let mut report = Collected::default();
        let settings = RingPreparation {
            target_n: Some(24),
            ..RingPreparation::default()
        };
        let out = prepare_prox_dist_boundary_pts(
            &mut mesh,
            &rings,
            &[],
            &prox,
            &dist,
            &settings,
            &mut report,
        )
        .unwrap();
        // Not said whether the proximal ring is the ostium: decided from the ring, and said.
        assert_eq!(
            report.infos,
            vec!["Proximal ring is inside the vessel, not the ostium."]
        );
        assert_eq!((out.prox_pts.len(), out.dist_pts.len()), (24, 24));
        assert_eq!(out.prox_half_a_weight, None);
        for (points, z) in [(&out.prox_pts, 6.0), (&out.dist_pts, 0.0)] {
            assert!(same_loop(points, &rim_at(&mesh, z)));
            for q in points {
                assert_relative_eq!(q.z, z, epsilon = 1e-9);
            }
        }

        // Ends cut flat before are only densified: the old points stay where they are.
        let mut mesh = untouched.clone();
        let settings = RingPreparation {
            proximal_is_ostium: Some(false),
            target_n: Some(24),
            clean_proximal: true,
            clean_distal: true,
            ..RingPreparation::default()
        };
        let mut report = Collected::default();
        let out = prepare_prox_dist_boundary_pts(
            &mut mesh,
            &rings,
            &[],
            &prox,
            &dist,
            &settings,
            &mut report,
        )
        .unwrap();
        assert_eq!(report, Collected::default());
        assert!(rings[1].iter().all(|q| out.prox_pts.contains(q)));
        assert!(rings[0].iter().all(|q| out.dist_pts.contains(q)));

        // An ostial ring that starts at its highest point is conditioned as two halves, and
        // the weights are carried over to the points densifying adds.
        let mut mesh = untouched.clone();
        let frame = iv_frame(&circle(20, 0.6, 5.5, 0.1), |q| q.y > 0.0);
        let settings = RingPreparation {
            proximal_is_ostium: Some(true),
            proximal_iv_frame_pts: Some(&frame),
            target_n: Some(40),
            prox_highest_z: true,
            proximal_aortic_thickness: Some(0.8),
            ..RingPreparation::default()
        };
        let out = prepare_prox_dist_boundary_pts(
            &mut mesh,
            &rings,
            &[],
            &p(0.0, 0.0, 5.5),
            &dist,
            &settings,
            &mut Collected::default(),
        )
        .unwrap();
        let weights = out.prox_half_a_weight.unwrap();
        assert_eq!((out.prox_pts.len(), weights.len()), (40, 40));
        assert!(weights.iter().all(|w| (0.0..=1.0).contains(w)));
        assert!(weights.contains(&1.0) && weights.contains(&0.0));
    }

    #[test]
    fn preparing_needs_two_rings_and_names_the_ones_left_over() {
        let untouched = tube(16, 6);
        let rings = vec![rim_at(&untouched, 0.0), rim_at(&untouched, 6.0)];
        let (prox, dist) = (p(0.0, 0.0, 6.5), p(0.0, 0.0, -0.5));
        let settings = RingPreparation {
            proximal_is_ostium: Some(false),
            ..RingPreparation::default()
        };
        let mut mesh = untouched.clone();
        let mut report = Collected::default();
        let failed = prepare_prox_dist_boundary_pts(
            &mut mesh,
            &rings[..1],
            &[],
            &prox,
            &dist,
            &settings,
            &mut report,
        );
        assert_eq!(
            failed,
            Err(
                "Stitching needs a proximal and a distal boundary ring, but 1 were found. \
                 Re-run the removal with target_boundaries=2 so both rims are kept as separate \
                 rings."
                    .to_string()
            )
        );
        assert_eq!(mesh, untouched);

        let mut three = rings.clone();
        three.push(circle(5, 1.0, 40.0, 0.0));
        let out = prepare_prox_dist_boundary_pts(
            &mut mesh,
            &three,
            &[],
            &prox,
            &dist,
            &settings,
            &mut report,
        )
        .unwrap();
        assert_eq!(
            report.infos,
            vec![
                "Warning: 1 boundary ring(s) [5] are not adjacent to either IV end and are left \
                 unstitched."
            ]
        );
        assert_eq!((out.prox_pts.len(), out.dist_pts.len()), (16, 16));
        assert_eq!(
            proximal_ring_message(true),
            "Proximal ring is the ostium on the aorta."
        );
    }
}
