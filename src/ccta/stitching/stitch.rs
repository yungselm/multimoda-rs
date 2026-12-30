//! The stitch: an aligned intravascular geometry is joined into the CCTA mesh its segment was
//! removed from.
//!
//! [`stitch_ccta_to_intravascular`] conditions the two rims the removal left (see
//! [`super::boundary`]), or cuts them clean at a contour of the discretized tree (see
//! [`super::end_cuts`]), joins each to an end frame of the intravascular lumen with a strip
//! of triangles ([`stitch_rings`]), reconnects the side branches that left the removed
//! segment (see [`super::side_branches`]) and merges everything into one surface.

use super::boundary::{
    adjust_start_point_by_z, assign_rings_to_ends, carry_ring_weights,
    fix_ring_direction_by_distance, fix_ring_direction_by_winding, prepare_prox_dist_boundary_pts,
    ring_is_ostium, rotate_to_nearest_iv, RingPreparation, OSTIUM_MIN_FRACTION,
};
use super::end_cuts::{cut_clean_ends, end_target, End};
use super::helpers::{fast_fix_normals, plane_normal_svd, Point};
use super::side_branches::{
    reconnect_side_branches_report, side_branch_targets, BranchKey, ReconnectSettings,
};
use crate::ccta::discretizing::{coord_key, SurfaceMesh};
use crate::ccta::labeled_mesh::{region, LabeledMesh, VertexLookup, Vessel};
use crate::converters::contour_surface;
use crate::report::Report;
use crate::types::native::{
    downsample_contour_points, Centerline, Contour, DiscretizedVesselTree, Geometry,
};
use nalgebra::Vector3;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Vertices closer than this (mm) are one vertex of the stitched mesh, and a triangle lower
/// than this is left out of it.
const MERGE_TOLERANCE: f64 = 0.001;
/// Decimals a coordinate is rounded to when vertices are merged: [`MERGE_TOLERANCE`].
const MERGE_DIGITS: i32 = 3;
/// A cross product shorter than this has no direction (trimesh's `tol.zero`).
const ZERO_LENGTH: f64 = 1e-13;

// ---------------------------------------------------------------------------
// The stitch
// ---------------------------------------------------------------------------

/// How [`stitch_ccta_to_intravascular`] joins the two meshes.
#[derive(Debug, Clone, PartialEq)]
pub struct StitchSettings {
    /// Points each intravascular contour is downsampled to before stitching. Also sets the
    /// stitching resolution.
    pub n_points_iv_cont: usize,
    /// Whether the proximal / distal boundary ring starts at its highest point
    /// (`"highest_z"`) instead of at the point nearest intravascular point 0
    /// (`"nearest_iv"`). On an ostial proximal ring it also selects the two-half ostium.
    pub prox_highest_z: bool,
    pub dist_highest_z: bool,
    /// Whether the proximal ring is the ostium on the aortic wall; only then are the ostium
    /// corrections applied. `None` decides from the ring: it is the ostium when at least a
    /// quarter of its points are aortic.
    pub proximal_is_ostium: Option<bool>,
    /// Minimum distance (mm) every proximal boundary point is kept from the intravascular
    /// plane, and the fallback Half A offset when the ostial frame has no aortic thickness.
    pub clamp_overshoot: f64,
    /// Points the CCTA ring is densified to, as a fraction of `n_points_iv_cont`.
    pub boundary_point_ratio: f64,
    /// Rounds the strip between the two-half ostium's Half A and the intravascular ring into
    /// an arc, this share of each strut's length high. `0` is a direct strip.
    pub fillet_bulge: f64,
    /// Intermediate rings each fillet arc is built from.
    pub fillet_layers: usize,
    /// How many Half A / Half B points either side of each seam of the two-half ostium are
    /// replaced by a smooth arc.
    pub seam_points_a: usize,
    pub seam_points_b: usize,
    /// Contour each side branch is cut at. A branch not listed takes the first contour that
    /// joins it. Only used with a tree.
    pub branch_cut_slices: BTreeMap<BranchKey, i64>,
    /// With a tree, the contour the proximal (unless it is the ostium) and the distal rim are
    /// cut at. `None` takes the one nearest the opening with the whole old rim on the
    /// opening's side.
    pub proximal_cut_slice: Option<i64>,
    pub distal_cut_slice: Option<i64>,
}

impl Default for StitchSettings {
    fn default() -> Self {
        Self {
            n_points_iv_cont: 100,
            prox_highest_z: false,
            dist_highest_z: false,
            proximal_is_ostium: None,
            clamp_overshoot: 0.5,
            boundary_point_ratio: 1.0,
            fillet_bulge: 0.0,
            fillet_layers: 2,
            seam_points_a: 2,
            seam_points_b: 4,
            branch_cut_slices: BTreeMap::new(),
            proximal_cut_slice: None,
            distal_cut_slice: None,
        }
    }
}

/// The discretized tree of the mesh before the removal (moved along with any scaling since)
/// and the whole centerline of each vessel, the ones the tree was discretized with.
#[derive(Debug, Clone, Copy)]
pub struct StitchTree<'a> {
    pub tree: &'a DiscretizedVesselTree,
    pub centerlines: &'a BTreeMap<Vessel, &'a Centerline>,
}

/// The surfaces [`stitch_ccta_to_intravascular`] merged into one.
#[derive(Debug, Clone, PartialEq)]
pub struct StitchParts {
    /// The CCTA mesh with its rims conditioned or cut, and the reconnected side branches cut
    /// at their contours.
    pub ccta: SurfaceMesh,
    /// The strip between the proximal rim and the first intravascular frame.
    pub prox_patch: SurfaceMesh,
    /// The strip between the distal rim and the last intravascular frame.
    pub dist_patch: SurfaceMesh,
    /// The intravascular lumen surface, with a hole for every reconnected side branch.
    pub iv_wall: SurfaceMesh,
    /// The strips bridging each reconnected side branch to its hole.
    pub bridges: Vec<SurfaceMesh>,
}

/// What [`stitch_ccta_to_intravascular`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct Stitched {
    /// The stitched surface.
    pub mesh: SurfaceMesh,
    /// The ordered rings that were stitched.
    pub prox_boundary_points: Vec<Point>,
    pub dist_boundary_points: Vec<Point>,
    /// The intravascular lumen points in the stitched mesh: those of the frames, or with a
    /// tree the vertices of the wall (the rims of its holes were moved).
    pub iv_points: Vec<Point>,
    /// The mesh and its labels after the ends were cut clean, `None` without a tree.
    pub cut: Option<LabeledMesh>,
    /// The contour each end was cut at.
    pub clean_ends: BTreeMap<End, usize>,
    /// Places of the vertices of the CCTA mesh and of the intravascular wall that
    /// reconnecting the side branches removed or moved.
    pub dropped: Vec<Point>,
    /// The contour each reconnected side branch was cut at.
    pub branch_cut_slices: Vec<(BranchKey, usize)>,
    /// Why each other side branch was left loose.
    pub not_reconnected: Vec<(BranchKey, String)>,
    pub parts: StitchParts,
}

fn place(point: (f64, f64, f64)) -> Point {
    Point::new(point.0, point.1, point.2)
}

fn lumen_points(contour: &Contour) -> Vec<Point> {
    contour
        .points
        .iter()
        .map(|p| Point::new(p.x, p.y, p.z))
        .collect()
}

/// Stitch an aligned intravascular geometry into a CCTA mesh.
///
/// Each of the two open boundary rings left in the mesh by the removal (with two target
/// boundaries) is joined to one end of the intravascular lumen by a triangulated patch. Each
/// ring is assigned to an end as a whole, by whichever pairing of rings to the proximal and
/// distal frame centroids is closest overall. The rings are conditioned first (flattened,
/// smoothed, respaced and densified, with an ostial proximal ring also kept clear of the
/// intravascular plane), and the result is merged into one surface and its three- and
/// four-sided holes are closed, but it is not remeshed.
///
/// With `prox_highest_z` and an ostial proximal ring the proximal ring is treated as a
/// two-half ostium instead: its aorta-facing Half A is rebuilt from the ostial frame's own
/// aorta-side contour, offset by the frame's aortic thickness, while its coronary-facing
/// Half B keeps the CCTA's shape. The seam points and the fillet only apply in this mode.
///
/// `geometry` is the intravascular geometry aligned to the CCTA, its first frame the
/// proximal (ostial) end. `labeled` is the CCTA mesh with the region to stitch over removed,
/// its `rims` the open boundary rings in walk order.
///
/// With `tree`, the distal rim, and the proximal one unless it is the ostium, are not
/// conditioned but replaced by a planar cut at a contour of the branch they lie on (see
/// [`cut_clean_ends`]), and side branches that leave the removed segment (loose pieces of
/// the mesh, labelled off-path) are cut at a contour and joined to a hole in the
/// intravascular wall (see [`reconnect_side_branches_report`]). Without it they stay loose.
///
/// Fails if the mesh has fewer than two rims, a clean rim cannot be cut, or a ring or an
/// end frame has fewer than three points.
pub fn stitch_ccta_to_intravascular(
    geometry: &Geometry,
    labeled: &LabeledMesh,
    tree: Option<&StitchTree>,
    settings: &StitchSettings,
    report: &mut dyn Report,
) -> Result<Stitched, String> {
    // Only the lumen is stitched.
    let mut iv = geometry.clone();
    for frame in &mut iv.frames {
        frame.lumen.points =
            downsample_contour_points(&frame.lumen.points, settings.n_points_iv_cont);
        frame.extras.clear();
    }
    let (Some(first), Some(last)) = (iv.frames.first(), iv.frames.last()) else {
        return Err("the intravascular geometry has no frames".to_string());
    };
    let mut iv_points: Vec<Point> = iv
        .frames
        .iter()
        .flat_map(|frame| lumen_points(&frame.lumen))
        .collect();
    let prox_centroid = place(first.centroid);
    let dist_centroid = place(last.centroid);
    let proximal_frame_pts = first.lumen.points.clone();
    let proximal_aortic_thickness = first.lumen.aortic_thickness;
    let n_proximal = first.lumen.points.len();
    let n_distal = last.lumen.points.len();

    // Vessel axis: outward for the proximal patch points toward the first frame, and the
    // other way for the distal patch. Needed before the rings are prepared, since the ostium
    // plane is slid along the proximal outward direction.
    let prox_outward = prox_centroid - dist_centroid;
    let dist_outward = dist_centroid - prox_centroid;

    let ratio = (settings.boundary_point_ratio * n_proximal as f64).round_ties_even();
    let target_n = (ratio as i64).max(3) as usize;

    let mut proximal_is_ostium = settings.proximal_is_ostium;
    let mut clean_ends = BTreeMap::new();
    let mut cut = None;
    if let Some(with) = tree {
        let ends = cut_clean_ends(
            labeled,
            with.tree,
            &prox_centroid,
            &dist_centroid,
            proximal_is_ostium,
            settings.proximal_cut_slice,
            settings.distal_cut_slice,
            report,
        )?;
        proximal_is_ostium = Some(ends.proximal_is_ostium);
        if !ends.used.is_empty() {
            clean_ends = ends.used;
            cut = Some(ends.labeled);
        }
    }
    let labeled = cut.as_ref().unwrap_or(labeled);

    let rings: Vec<Vec<Point>> = labeled
        .rims
        .iter()
        .filter(|rim| !rim.is_empty())
        .map(|rim| rim.iter().map(|&v| labeled.mesh.vertices[v]).collect())
        .collect();
    let aorta: Vec<Point> = labeled
        .region(region::AORTA)
        .iter()
        .map(|&v| labeled.mesh.vertices[v])
        .collect();
    let mut mesh = labeled.mesh.clone();
    let prepared = prepare_prox_dist_boundary_pts(
        &mut mesh,
        &rings,
        &aorta,
        &prox_centroid,
        &dist_centroid,
        &RingPreparation {
            proximal_is_ostium,
            proximal_iv_frame_pts: Some(&proximal_frame_pts),
            clamp_overshoot: settings.clamp_overshoot,
            target_n: Some(target_n),
            prox_outward: Some(prox_outward),
            prox_highest_z: settings.prox_highest_z,
            proximal_aortic_thickness,
            seam_points_a: settings.seam_points_a,
            seam_points_b: settings.seam_points_b,
            clean_proximal: clean_ends.contains_key(&End::Proximal),
            clean_distal: clean_ends.contains_key(&End::Distal),
            ..RingPreparation::default()
        },
        report,
    )?;
    let conditioned_prox = prepared.prox_pts.clone();
    let (mut prox_pts, mut dist_pts) = (prepared.prox_pts, prepared.dist_pts);
    let step = |n_iv: usize, ring: &[Point]| n_iv.checked_div(ring.len()).unwrap_or(1).max(1);
    let prox_point_step = step(n_proximal, &prox_pts);
    let dist_point_step = step(n_distal, &dist_pts);

    // Start points.
    if settings.prox_highest_z || settings.dist_highest_z {
        iv.sort_frame_points_by_z();
    }
    let end_points = |index: usize| lumen_points(&iv.frames[index].lumen);
    let proximal_points = end_points(0);
    let distal_points = end_points(iv.frames.len() - 1);
    let started = |ring: &[Point], highest_z: bool, iv_pts: &[Point]| match iv_pts.first() {
        _ if highest_z => adjust_start_point_by_z(ring),
        Some(iv_pt) => rotate_to_nearest_iv(ring, iv_pt),
        None => ring.to_vec(),
    };
    prox_pts = started(&prox_pts, settings.prox_highest_z, &proximal_points);
    dist_pts = started(&dist_pts, settings.dist_highest_z, &distal_points);

    // The winding direction of each boundary ring against its intravascular ring, with the
    // method that matches how its start point was chosen.
    let directed = |ring: &[Point], highest_z: bool, iv_pts: &[Point], point_step: usize| {
        if highest_z {
            fix_ring_direction_by_winding(ring, iv_pts)
        } else {
            fix_ring_direction_by_distance(ring, iv_pts, point_step)
        }
    };
    prox_pts = directed(
        &prox_pts,
        settings.prox_highest_z,
        &proximal_points,
        prox_point_step,
    );
    dist_pts = directed(
        &dist_pts,
        settings.dist_highest_z,
        &distal_points,
        dist_point_step,
    );

    // Stitch each boundary ring to its intravascular ring. The fillet only ever rounds the
    // ostium's Half A, so the distal seam is always a direct strip.
    let fillet_weight = match &prepared.prox_half_a_weight {
        Some(weight) => Some(carry_ring_weights(&conditioned_prox, weight, &prox_pts)),
        None => {
            if settings.fillet_bulge > 0.0 {
                report.info(
                    "Warning: fillet_bulge only rounds the ostium's Half A, which needs \
                     prox_start_mode='highest_z' and an ostial proximal ring (one that \
                     splits into two halves); stitching without it.",
                );
            }
            None
        }
    };
    let prox_fillet = Fillet {
        bulge: if fillet_weight.is_some() {
            settings.fillet_bulge
        } else {
            0.0
        },
        layers: settings.fillet_layers,
        weight: fillet_weight,
        direction: Some(ostium_away_direction(&iv)),
    };
    let prox_patch = stitch_rings(
        &prox_pts,
        &proximal_points,
        Some(&prox_outward),
        &prox_fillet,
    )?;
    let dist_patch = stitch_rings(
        &dist_pts,
        &distal_points,
        Some(&dist_outward),
        &Fillet::default(),
    )?;

    let mut wall = lumen_surface(&iv)?;
    wall.faces = unique_faces(&wall.faces);
    wall.faces = nondegenerate_faces(&wall, MERGE_TOLERANCE);

    let mut bridges = Vec::new();
    let mut branch_cut_slices = Vec::new();
    let mut not_reconnected = Vec::new();
    let mut dropped = Vec::new();
    if let Some(with) = tree {
        let ccta = LabeledMesh {
            mesh,
            regions: labeled.regions.clone(),
            branches: labeled.branches.clone(),
            rims: Vec::new(),
        };
        let iv_rings: Vec<Vec<Point>> = iv
            .frames
            .iter()
            .map(|frame| lumen_points(&frame.lumen))
            .collect();
        let reconnect = ReconnectSettings {
            cut_slices: settings.branch_cut_slices.clone(),
            ..ReconnectSettings::default()
        };
        let reconnection = reconnect_side_branches_report(
            &ccta,
            &iv_rings,
            with.tree,
            with.centerlines,
            &reconnect,
            report,
        )?;
        // Both meshes come back changed, or neither does.
        if let (Some(new_ccta), Some(new_wall)) = (reconnection.ccta_mesh, reconnection.iv_mesh) {
            let key = |p: &Point| coord_key(p.x, p.y, p.z);
            let mut seen: HashSet<[u64; 3]> = new_ccta
                .vertices
                .iter()
                .chain(&new_wall.vertices)
                .map(key)
                .collect();
            for vertex in ccta.mesh.vertices.iter().chain(&wall.vertices) {
                if seen.insert(key(vertex)) {
                    dropped.push(*vertex);
                }
            }
            mesh = new_ccta;
            wall = new_wall;
        } else {
            mesh = ccta.mesh;
        }
        bridges = reconnection.bridges;
        branch_cut_slices = reconnection.cut_slices;
        not_reconnected = reconnection.not_reconnected;
        // The holes' rim vertices moved, so the lumen points are those of the wall.
        iv_points = wall.vertices.clone();
    }
    fast_fix_normals(&mut wall);

    let mut all = vec![&mesh, &prox_patch, &dist_patch, &wall];
    all.extend(&bridges);
    let mut stitched = merge_vertices(&joined(&all), MERGE_DIGITS);
    if !is_watertight(&stitched) {
        fill_small_holes(&mut stitched);
    }
    stitched.faces = unique_faces(&stitched.faces);
    stitched.faces = nondegenerate_faces(&stitched, MERGE_TOLERANCE);
    let mut stitched = without_unreferenced_vertices(&stitched);
    fast_fix_normals(&mut stitched);

    Ok(Stitched {
        mesh: stitched,
        prox_boundary_points: prox_pts,
        dist_boundary_points: dist_pts,
        iv_points,
        cut,
        clean_ends,
        dropped,
        branch_cut_slices,
        not_reconnected,
        parts: StitchParts {
            ccta: mesh,
            prox_patch,
            dist_patch,
            iv_wall: wall,
            bridges,
        },
    })
}

/// Unit normal of the ostial frame of the intravascular geometry, pointing away from the
/// rest of it: the side the ostial fillet bulges to, so it rounds the seam off toward the
/// aorta instead of folding back into the vessel.
pub fn ostium_away_direction(geometry: &Geometry) -> Vector3<f64> {
    let Some((frame, rest)) = geometry.frames.split_first() else {
        return Vector3::zeros();
    };
    let mut normal = plane_normal_svd(&lumen_points(&frame.lumen));
    if !rest.is_empty() {
        let middle = rest.iter().map(|f| place(f.centroid)).sum::<Point>() / rest.len() as f64;
        if normal.dot(&(place(frame.centroid) - middle)) < 0.0 {
            normal = -normal;
        }
    }
    normal
}

// ---------------------------------------------------------------------------
// Joining two rings
// ---------------------------------------------------------------------------

/// How the strip between a boundary ring and its intravascular ring is rounded.
#[derive(Debug, Clone, PartialEq)]
pub struct Fillet {
    /// With a positive bulge and rings of equal point count, each strut from a boundary
    /// point to its intravascular point is an arc this share of its length high instead of a
    /// straight line. `0` always gives the direct strip.
    pub bulge: f64,
    /// Intermediate rings each arc is built from.
    pub layers: usize,
    /// How much of the bulge each strut gets, one value per boundary point (`0` straight,
    /// `1` the full bulge). The stitch passes the ostium's Half A weights here, which is
    /// what confines the fillet to Half A. `None` gives every strut the full bulge.
    pub weight: Option<Vec<f64>>,
    /// The side the arcs bulge to (see [`fillet_arc_layers`]). `None` takes the outward
    /// direction of the patch; with neither, the direct strip is used.
    pub direction: Option<Vector3<f64>>,
}

impl Default for Fillet {
    fn default() -> Self {
        Self {
            bulge: 0.0,
            layers: 2,
            weight: None,
            direction: None,
        }
    }
}

/// Stitch an intravascular lumen ring to a CCTA boundary ring as a closed triangle strip.
///
/// Walks both rings together, each step advancing whichever ring is further behind in
/// normalised perimeter position and emitting one triangle for that advance. This produces
/// exactly `boundary_pts.len() + iv_pts.len()` triangles (a complete annulus with no gaps)
/// for any ratio between the two counts. Equal counts give the obvious quad strip (two
/// triangles per segment); unequal counts spread the extra triangles evenly around the ring
/// instead of bunching them.
///
/// `outward_direction` is the vessel-axis direction that should point outward for this
/// patch; the whole patch is flipped when its average normal disagrees.
///
/// The patch has the boundary vertices first, then (with a [`Fillet`]) the rings of the
/// arcs, then the intravascular vertices.
///
/// Fails for a ring of fewer than three points.
pub fn stitch_rings(
    boundary_pts: &[Point],
    iv_pts: &[Point],
    outward_direction: Option<&Vector3<f64>>,
    fillet: &Fillet,
) -> Result<SurfaceMesh, String> {
    let (n_b, n_iv) = (boundary_pts.len(), iv_pts.len());
    if n_b < 3 || n_iv < 3 {
        return Err(format!(
            "Need at least 3 points per ring to stitch (got boundary={n_b}, iv={n_iv})."
        ));
    }

    let direction = fillet.direction.as_ref().or(outward_direction);
    if let (true, true, Some(direction)) = (fillet.bulge > 0.0, n_b == n_iv, direction) {
        let weight = fillet.weight.clone().unwrap_or_else(|| vec![1.0; n_b]);
        if weight.iter().any(|&w| w != 0.0) {
            if weight.len() != n_b {
                return Err(format!(
                    "the fillet needs one weight per boundary point (got {} for {n_b})",
                    weight.len()
                ));
            }
            let bulge_fraction: Vec<f64> = weight.iter().map(|w| fillet.bulge * w).collect();
            return Ok(stitch_rings_rounded(
                boundary_pts,
                iv_pts,
                outward_direction,
                &bulge_fraction,
                fillet.layers,
                direction,
            ));
        }
    }

    let mut vertices = boundary_pts.to_vec();
    vertices.extend(iv_pts);
    let mut faces = Vec::with_capacity(n_b + n_iv);
    let (mut i, mut j) = (0, 0);
    while i < n_b || j < n_iv {
        // Advance whichever ring is behind; ties go to the boundary ring.
        let take_boundary =
            j >= n_iv || (i < n_b && (i + 1) as f64 / n_b as f64 <= (j + 1) as f64 / n_iv as f64);
        if take_boundary {
            faces.push([i % n_b, (i + 1) % n_b, n_b + j % n_iv]);
            i += 1;
        } else {
            faces.push([i % n_b, n_b + (j + 1) % n_iv, n_b + j % n_iv]);
            j += 1;
        }
    }
    let mut patch = SurfaceMesh { vertices, faces };
    orient_patch(&mut patch, outward_direction);
    Ok(patch)
}

/// Flip the faces of `patch` if its average normal disagrees with `outward_direction`: the
/// strip is internally consistent, but may face inward as a whole (the proximal
/// intravascular lumen winds opposite the distal one seen from a fixed direction). For a
/// roughly flat annulus the average normal is a reliable indicator, so it is compared
/// against the known outward axis.
fn orient_patch(patch: &mut SurfaceMesh, outward_direction: Option<&Vector3<f64>>) {
    let Some(outward) = outward_direction else {
        return;
    };
    let total: Vector3<f64> = patch
        .faces
        .iter()
        .map(|face| face_normal(&patch.vertices, face))
        .sum();
    if total.dot(outward) < 0.0 {
        for face in &mut patch.faces {
            face.reverse();
        }
    }
}

/// Unit normal of a face, zero for a face without area.
fn face_normal(vertices: &[Point], face: &[usize; 3]) -> Vector3<f64> {
    let cross = face_cross(vertices, face);
    let length = cross.norm();
    if length > ZERO_LENGTH {
        cross / length
    } else {
        Vector3::zeros()
    }
}

fn face_cross(vertices: &[Point], face: &[usize; 3]) -> Vector3<f64> {
    let [a, b, c] = face.map(|v| vertices[v]);
    (b - a).cross(&(c - b))
}

/// The `n_layers` intermediate rings of a rounded seam from `start` to `end`.
///
/// Each pair `start[i]` to `end[i]` gets its own arc, used to round the direct seam between
/// a CCTA boundary point and its intravascular point into a small fillet instead of a sharp
/// straight strut. The arc bulges perpendicular to the pair's chord, on the side
/// `bulge_direction` points to (its part perpendicular to the chord, so the side follows
/// each chord's own orientation), with a sine profile: zero at both endpoints, which stay
/// exactly where they are, and `bulge_fraction[i]` times the chord length at the midpoint. A
/// chord parallel to `bulge_direction` has no such side and stays straight.
///
/// The rings are ordered from `start` to `end`.
pub fn fillet_arc_layers(
    start: &[Point],
    end: &[Point],
    bulge_direction: &Vector3<f64>,
    bulge_fraction: &[f64],
    n_layers: usize,
) -> Vec<Vec<Point>> {
    let away = bulge_direction / bulge_direction.norm();
    let struts: Vec<(Vector3<f64>, f64, Vector3<f64>)> = start
        .iter()
        .zip(end)
        .map(|(from, to)| {
            let chord = to - from;
            let length = chord.norm();
            let axis = if length > 1e-9 {
                chord / length
            } else {
                Vector3::zeros()
            };
            let side = away - axis * axis.dot(&away);
            let side_len = side.norm();
            let side = if side_len > 1e-6 {
                side / side_len
            } else {
                Vector3::zeros()
            };
            (chord, length, side)
        })
        .collect();
    (1..=n_layers)
        .map(|layer| {
            let t = layer as f64 / (n_layers + 1) as f64;
            let profile = (std::f64::consts::PI * t).sin();
            start
                .iter()
                .zip(&struts)
                .zip(bulge_fraction)
                .map(|((from, (chord, length, side)), fraction)| {
                    from + chord * t + side * (profile * (fraction * length))
                })
                .collect()
        })
        .collect()
}

/// Like [`stitch_rings`], but with a rounded fillet instead of a direct strut between each
/// boundary point and its corresponding intravascular point.
///
/// Needs rings of equal point count: a one-to-one correspondence, so every point pair gets
/// its own arc, bulging by its own entry of `bulge_fraction` to the `bulge_direction` side.
/// Builds `n_layers` intermediate rings between the boundary ring and the intravascular ring
/// (see [`fillet_arc_layers`]) and triangulates each consecutive pair of rings as an
/// ordinary quad strip, so the two original rings' points stay exactly where they were (the
/// aortic-thickness correction is untouched) and only the surface between them curves.
fn stitch_rings_rounded(
    boundary_pts: &[Point],
    iv_pts: &[Point],
    outward_direction: Option<&Vector3<f64>>,
    bulge_fraction: &[f64],
    n_layers: usize,
    bulge_direction: &Vector3<f64>,
) -> SurfaceMesh {
    let n = boundary_pts.len();
    let arcs = fillet_arc_layers(
        boundary_pts,
        iv_pts,
        bulge_direction,
        bulge_fraction,
        n_layers,
    );
    let mut vertices = boundary_pts.to_vec();
    vertices.extend(arcs.iter().flatten());
    vertices.extend(iv_pts);

    let mut faces = Vec::with_capacity(2 * n * (n_layers + 1));
    for layer in 0..=n_layers {
        let (base0, base1) = (layer * n, (layer + 1) * n);
        for i in 0..n {
            let i2 = (i + 1) % n;
            faces.push([base0 + i, base0 + i2, base1 + i]);
            faces.push([base0 + i2, base1 + i2, base1 + i]);
        }
    }
    let mut patch = SurfaceMesh { vertices, faces };
    orient_patch(&mut patch, outward_direction);
    patch
}

// ---------------------------------------------------------------------------
// What a stitch with a tree would cut
// ---------------------------------------------------------------------------

/// The branch an end of the opening is cut on and the contour taken by default (`None` if
/// no contour has the whole rim on the opening's side).
pub type EndTarget = (Vessel, u32, Option<usize>);

/// What [`stitch_ccta_to_intravascular`] with a tree would cut.
#[derive(Debug, Clone, PartialEq)]
pub struct CutTargets {
    pub distal: EndTarget,
    /// `None` when the proximal rim is the ostium, which is not cut.
    pub proximal: Option<EndTarget>,
    /// The side branches the stitch would try to reconnect.
    pub side_branches: Vec<BranchKey>,
}

/// What [`stitch_ccta_to_intravascular`] with a tree would cut, to choose its contours
/// before stitching. The arguments are those of the stitch.
///
/// Fails if the mesh has fewer than two rims, or a rim's vertices carry no branch label.
pub fn stitch_cut_targets(
    geometry: &Geometry,
    labeled: &LabeledMesh,
    tree: &DiscretizedVesselTree,
    proximal_is_ostium: Option<bool>,
) -> Result<CutTargets, String> {
    let rims: Vec<&Vec<usize>> = labeled.rims.iter().filter(|rim| !rim.is_empty()).collect();
    let rings: Vec<Vec<Point>> = rims
        .iter()
        .map(|rim| rim.iter().map(|&v| labeled.mesh.vertices[v]).collect())
        .collect();
    if rings.len() < 2 {
        return Err(format!(
            "results holds {} boundary ring(s), the stitch needs two \
             (remove_labeled_points_from_mesh with target_boundaries=2)",
            rings.len()
        ));
    }
    let (Some(first), Some(last)) = (geometry.frames.first(), geometry.frames.last()) else {
        return Err("the intravascular geometry has no frames".to_string());
    };
    let Some((prox, dist, _)) =
        assign_rings_to_ends(&rings, &place(first.centroid), &place(last.centroid))
    else {
        return Err("the boundary rings could not be assigned to the two ends".to_string());
    };
    let proximal_is_ostium = proximal_is_ostium.unwrap_or_else(|| {
        let aorta: Vec<Point> = labeled
            .region(region::AORTA)
            .iter()
            .map(|&v| labeled.mesh.vertices[v])
            .collect();
        ring_is_ostium(&rings[prox], &aorta, OSTIUM_MIN_FRACTION)
    });
    Ok(CutTargets {
        distal: end_target(labeled, tree, End::Distal, rims[dist])?,
        proximal: if proximal_is_ostium {
            None
        } else {
            Some(end_target(labeled, tree, End::Proximal, rims[prox])?)
        },
        side_branches: side_branch_targets(labeled, tree),
    })
}

/// The labels of the mesh that was stitched, on the stitched mesh: what the Python
/// dictionary says after a stitch, by vertex.
///
/// `labeled` is the mesh [`stitch_ccta_to_intravascular`] was given and `stitched` what it
/// made of it. A vertex that is still at its place keeps its regions and its branch; those
/// that cutting the ends removed are gone, and those that reconnecting the side branches
/// removed or moved (`stitched.dropped`) lose their labels. The intravascular lumen points
/// become the pullback region ([`region::ANOMALOUS`]) and join the region of `vessel`, the
/// coronary the pullback lies in. The stitched mesh has no rims.
pub fn stitched_labels(labeled: &LabeledMesh, stitched: &Stitched, vessel: Vessel) -> LabeledMesh {
    let source = stitched.cut.as_ref().unwrap_or(labeled);
    let lookup = VertexLookup::new(&stitched.mesh);
    let dropped: HashSet<[u64; 3]> = stitched
        .dropped
        .iter()
        .map(|p| coord_key(p.x, p.y, p.z))
        .collect();
    let new_index: Vec<Option<usize>> = source
        .mesh
        .vertices
        .iter()
        .map(|v| {
            if dropped.contains(&coord_key(v.x, v.y, v.z)) {
                None
            } else {
                lookup.vertex((v.x, v.y, v.z))
            }
        })
        .collect();
    let mut on_stitched = source.carried_to(stitched.mesh.clone(), &new_index);
    on_stitched.rims.clear();

    let lumen: Vec<(f64, f64, f64)> = stitched.iv_points.iter().map(|p| (p.x, p.y, p.z)).collect();
    let lumen = lookup.vertices_on_mesh(&lumen);
    let mut of_vessel = on_stitched.region(vessel.points_region()).to_vec();
    of_vessel.extend(&lumen);
    on_stitched.set_region(vessel.points_region(), of_vessel);
    on_stitched.set_region(region::ANOMALOUS, lumen);
    on_stitched
}

// ---------------------------------------------------------------------------
// The surfaces and their merge
// ---------------------------------------------------------------------------

/// The lumen surface of a geometry: a tube with a quad strip, split into two triangles each,
/// between every two consecutive lumen contours, facing away from the lumen.
///
/// Fails for fewer than two frames, or frames that differ in their number of lumen points.
pub fn lumen_surface(geometry: &Geometry) -> Result<SurfaceMesh, String> {
    let contours: Vec<&Contour> = geometry.frames.iter().map(|frame| &frame.lumen).collect();
    if contours.len() < 2 {
        return Err("Need at least two contours to build a mesh.".to_string());
    }
    let n = contours[0].points.len();
    if contours.iter().any(|contour| contour.points.len() != n) {
        return Err("the intravascular frames differ in their number of lumen points".to_string());
    }
    contour_surface(&contours)
}

/// The meshes one after the other in one mesh. No vertices are merged.
fn joined(meshes: &[&SurfaceMesh]) -> SurfaceMesh {
    let mut out = SurfaceMesh {
        vertices: Vec::new(),
        faces: Vec::new(),
    };
    for mesh in meshes {
        let offset = out.vertices.len();
        out.vertices.extend(&mesh.vertices);
        out.faces
            .extend(mesh.faces.iter().map(|face| face.map(|v| v + offset)));
    }
    out
}

/// The faces without those that have the vertices of an earlier one
/// (`trimesh.Trimesh.unique_faces`).
pub(crate) fn unique_faces(faces: &[[usize; 3]]) -> Vec<[usize; 3]> {
    let mut seen = HashSet::with_capacity(faces.len());
    faces
        .iter()
        .filter(|face| {
            let mut sorted = **face;
            sorted.sort_unstable();
            seen.insert(sorted)
        })
        .copied()
        .collect()
}

/// The faces that are higher than `height` over both edges at their first vertex
/// (`trimesh.Trimesh.nondegenerate_faces` with `tol.merge` at `height`).
pub(crate) fn nondegenerate_faces(mesh: &SurfaceMesh, height: f64) -> Vec<[usize; 3]> {
    mesh.faces
        .iter()
        .filter(|face| {
            let [a, b, c] = face.map(|v| mesh.vertices[v]);
            let twice_area = face_cross(&mesh.vertices, face).norm();
            [b - a, c - a].iter().all(|edge| {
                let length = edge.norm();
                length > height && twice_area / length > height
            })
        })
        .copied()
        .collect()
}

/// The mesh with the vertices that agree to `digits` decimals made one, the first of them
/// (`trimesh.Trimesh.merge_vertices`). Vertices no face uses are left out.
pub(crate) fn merge_vertices(mesh: &SurfaceMesh, digits: i32) -> SurfaceMesh {
    let mut referenced = vec![mesh.faces.is_empty(); mesh.vertices.len()];
    for &v in mesh.faces.iter().flatten() {
        referenced[v] = true;
    }
    let scale = 10f64.powi(digits);
    let cell = |p: &Point| [p.x, p.y, p.z].map(|value| (value * scale).round_ties_even() as i64);
    let mut first: HashMap<[i64; 3], usize> = HashMap::new();
    let mut vertices = Vec::new();
    let mut new_index = vec![0; mesh.vertices.len()];
    for (v, vertex) in mesh.vertices.iter().enumerate() {
        if referenced[v] {
            new_index[v] = *first.entry(cell(vertex)).or_insert_with(|| {
                vertices.push(*vertex);
                vertices.len() - 1
            });
        }
    }
    SurfaceMesh {
        vertices,
        faces: mesh
            .faces
            .iter()
            .map(|face| face.map(|v| new_index[v]))
            .collect(),
    }
}

/// The mesh without the vertices no face uses.
pub(crate) fn without_unreferenced_vertices(mesh: &SurfaceMesh) -> SurfaceMesh {
    let mut referenced = vec![false; mesh.vertices.len()];
    for &v in mesh.faces.iter().flatten() {
        referenced[v] = true;
    }
    let mut new_index = vec![0; mesh.vertices.len()];
    let mut vertices = Vec::new();
    for (v, vertex) in mesh.vertices.iter().enumerate() {
        if referenced[v] {
            new_index[v] = vertices.len();
            vertices.push(*vertex);
        }
    }
    SurfaceMesh {
        vertices,
        faces: mesh
            .faces
            .iter()
            .map(|face| face.map(|v| new_index[v]))
            .collect(),
    }
}

/// The edges of the faces, face by face, each from its first vertex to its second.
fn face_edges(faces: &[[usize; 3]]) -> impl Iterator<Item = (usize, usize)> + '_ {
    faces.iter().flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
}

/// How many faces each edge belongs to, by its two vertices in ascending order.
fn edge_uses(faces: &[[usize; 3]]) -> HashMap<(usize, usize), usize> {
    let mut uses = HashMap::with_capacity(3 * faces.len());
    for (a, b) in face_edges(faces) {
        *uses.entry((a.min(b), a.max(b))).or_default() += 1;
    }
    uses
}

/// Whether every edge of the mesh belongs to exactly two faces
/// (`trimesh.Trimesh.is_watertight`).
fn is_watertight(mesh: &SurfaceMesh) -> bool {
    !mesh.faces.is_empty() && edge_uses(&mesh.faces).values().all(|&count| count == 2)
}

/// Close the holes of three and of four edges (`trimesh.Trimesh.fill_holes`). Larger holes
/// stay open.
///
/// A hole is a cycle of edges that belong to one face only. A four-sided one is split along
/// the diagonal trimesh takes. The new faces are wound against the faces around them.
pub(crate) fn fill_small_holes(mesh: &mut SurfaceMesh) {
    if mesh.faces.len() < 3 {
        return;
    }
    let uses = edge_uses(&mesh.faces);
    let mut boundary: Vec<(usize, usize)> = face_edges(&mesh.faces)
        .filter(|&(a, b)| uses[&(a.min(b), a.max(b))] == 1)
        .collect();
    if boundary.len() < 3 {
        return;
    }
    // The order trimesh hands them to networkx in.
    boundary.sort_by_key(|&(a, b)| (a.max(b), a.min(b)));
    let holes = cycle_basis(&boundary);
    let quads = || holes.iter().filter(|hole| hole.len() == 4);
    let mut new_faces: Vec<[usize; 3]> = holes
        .iter()
        .filter(|hole| hole.len() == 3)
        .map(|hole| [hole[0], hole[1], hole[2]])
        .collect();
    new_faces.extend(quads().map(|hole| [hole[0], hole[1], hole[2]]));
    new_faces.extend(quads().map(|hole| [hole[2], hole[3], hole[0]]));

    // A new face that runs along an edge the way the face behind that edge does is wound the
    // wrong way round.
    let along: HashSet<(usize, usize)> = boundary.into_iter().collect();
    for face in &mut new_faces {
        let [a, b, c] = *face;
        if [(a, b), (b, c), (c, a)]
            .iter()
            .any(|edge| along.contains(edge))
        {
            face.reverse();
        }
    }
    mesh.faces.extend(new_faces);
}

/// A cycle basis of the graph of `edges` (`networkx.cycle_basis`, which trimesh finds the
/// holes with): the same cycles, each with its vertices in the same order.
// The three cases stand as they do in networkx.
#[allow(clippy::map_entry)]
fn cycle_basis(edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    // Nodes and neighbours in the order the edges name them.
    let mut nodes = Vec::new();
    let mut neighbours: HashMap<usize, Vec<usize>> = HashMap::new();
    for &(u, v) in edges {
        for node in [u, v] {
            neighbours.entry(node).or_insert_with(|| {
                nodes.push(node);
                Vec::new()
            });
        }
        for (from, to) in [(u, v), (v, u)] {
            let list = neighbours.get_mut(&from).expect("added above");
            if !list.contains(&to) {
                list.push(to);
            }
        }
    }

    let mut cycles = Vec::new();
    let mut done: HashSet<usize> = HashSet::new();
    // One connected part after the other, from the node named last.
    while let Some(root) = nodes.pop() {
        if done.contains(&root) {
            continue;
        }
        let mut stack = vec![root];
        let mut pred: HashMap<usize, usize> = HashMap::from([(root, root)]);
        let mut used: HashMap<usize, HashSet<usize>> = HashMap::from([(root, HashSet::new())]);
        // Walk the spanning tree, finding cycles.
        while let Some(z) = stack.pop() {
            for &nbr in &neighbours[&z] {
                if !used.contains_key(&nbr) {
                    pred.insert(nbr, z);
                    stack.push(nbr);
                    used.insert(nbr, HashSet::from([z]));
                } else if nbr == z {
                    cycles.push(vec![z]);
                } else if !used[&z].contains(&nbr) {
                    let seen_from = &used[&nbr];
                    let mut cycle = vec![nbr, z];
                    let mut p = pred[&z];
                    while !seen_from.contains(&p) {
                        cycle.push(p);
                        p = pred[&p];
                    }
                    cycle.push(p);
                    cycles.push(cycle);
                    used.get_mut(&nbr).expect("checked above").insert(z);
                }
            }
        }
        done.extend(pred.keys());
    }
    cycles
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::Collected;
    use crate::types::native::{ContourPoint, ContourType, DiscretizedBranch, Frame};
    use approx::assert_relative_eq;
    use std::f64::consts::{PI, TAU};

    fn p(x: f64, y: f64, z: f64) -> Point {
        Point::new(x, y, z)
    }

    /// `n` points on a circle of `radius` around the z axis at height `z`, anticlockwise seen
    /// from above, the first at `phase`.
    fn circle(n: usize, radius: f64, z: f64, phase: f64) -> Vec<Point> {
        (0..n)
            .map(|i| {
                let a = phase + i as f64 * TAU / n as f64;
                p(radius * a.cos(), radius * a.sin(), z)
            })
            .collect()
    }

    fn contour(id: u32, points: &[Point], aortic_thickness: Option<f64>) -> Contour {
        let middle = points.iter().sum::<Point>() / points.len() as f64;
        Contour {
            id,
            original_frame: id,
            points: points
                .iter()
                .enumerate()
                .map(|(i, q)| ContourPoint {
                    frame_index: id,
                    point_index: i as u32,
                    x: q.x,
                    y: q.y,
                    z: q.z,
                    aortic: q.x > 0.0,
                })
                .collect(),
            centroid: Some((middle.x, middle.y, middle.z)),
            aortic_thickness,
            pulmonary_thickness: None,
            kind: ContourType::Lumen,
        }
    }

    /// An intravascular vessel of `radius` with a frame of `n` points at each of `heights`.
    fn vessel(n: usize, radius: f64, heights: &[f64]) -> Geometry {
        Geometry {
            frames: heights
                .iter()
                .enumerate()
                .map(|(k, &z)| Frame {
                    id: k as u32,
                    centroid: (0.0, 0.0, z),
                    lumen: contour(k as u32, &circle(n, radius, z, 0.1), None),
                    extras: HashMap::new(),
                    reference_point: None,
                    structures: Vec::new(),
                })
                .collect(),
            label: "test".to_string(),
            master_reference: None,
        }
    }

    /// Rings of `n` points one after the other, each joined to the next by a strip.
    fn strips(rings: &[Vec<Point>]) -> SurfaceMesh {
        let n = rings[0].len();
        let mut faces = Vec::new();
        for layer in 0..rings.len() - 1 {
            for i in 0..n {
                let (a, b) = (layer * n + i, layer * n + (i + 1) % n);
                faces.push([a, b, a + n]);
                faces.push([b, b + n, a + n]);
            }
        }
        SurfaceMesh {
            vertices: rings.iter().flatten().copied().collect(),
            faces,
        }
    }

    /// The edges that belong to one face only, and whether any belongs to more than two.
    fn open_edges(mesh: &SurfaceMesh) -> (Vec<(usize, usize)>, bool) {
        let uses = edge_uses(&mesh.faces);
        let crowded = uses.values().any(|&count| count > 2);
        let mut open: Vec<(usize, usize)> = uses
            .into_iter()
            .filter(|(_, count)| *count == 1)
            .map(|(edge, _)| edge)
            .collect();
        open.sort_unstable();
        (open, crowded)
    }

    /// Whether every edge two faces share is walked the other way round by the second.
    fn winds_one_way(mesh: &SurfaceMesh) -> bool {
        let along: Vec<(usize, usize)> = face_edges(&mesh.faces).collect();
        let set: HashSet<(usize, usize)> = along.iter().copied().collect();
        set.len() == along.len()
    }

    fn mean_normal(mesh: &SurfaceMesh) -> Vector3<f64> {
        mesh.faces
            .iter()
            .map(|face| face_normal(&mesh.vertices, face))
            .sum()
    }

    #[test]
    fn strip_has_a_triangle_per_point_and_no_gap() {
        for (n_b, n_iv) in [(8, 8), (8, 16), (16, 8), (7, 20), (3, 3), (3, 40)] {
            let boundary = circle(n_b, 2.0, 0.0, 0.0);
            let iv = circle(n_iv, 1.0, -0.5, 0.3);
            let patch = stitch_rings(&boundary, &iv, None, &Fillet::default()).unwrap();
            assert_eq!(patch.vertices.len(), n_b + n_iv);
            assert_eq!(&patch.vertices[..n_b], &boundary[..]);
            assert_eq!(&patch.vertices[n_b..], &iv[..]);
            assert_eq!(patch.faces.len(), n_b + n_iv, "{n_b} to {n_iv}");
            // Open along the two rings only, and every face reaches from one to the other.
            let (open, crowded) = open_edges(&patch);
            assert!(!crowded && winds_one_way(&patch));
            assert_eq!(open.len(), n_b + n_iv);
            assert!(open.iter().all(|&(a, b)| (a < n_b) == (b < n_b)));
            for face in &patch.faces {
                let on_boundary = face.iter().filter(|&&v| v < n_b).count();
                assert!(on_boundary == 1 || on_boundary == 2);
            }
        }
    }

    #[test]
    fn patch_faces_the_outward_direction() {
        let boundary = circle(12, 2.0, 0.0, 0.0);
        let iv = circle(12, 1.0, 0.0, 0.0);
        for outward in [Vector3::z(), -Vector3::z(), Vector3::new(0.3, 0.1, 1.0)] {
            let patch = stitch_rings(&boundary, &iv, Some(&outward), &Fillet::default()).unwrap();
            assert!(mean_normal(&patch).dot(&outward) > 0.0);
            // The rings walked the other way round give the same side.
            let back: Vec<Point> = boundary.iter().rev().copied().collect();
            let iv_back: Vec<Point> = iv.iter().rev().copied().collect();
            let patch = stitch_rings(&back, &iv_back, Some(&outward), &Fillet::default()).unwrap();
            assert!(mean_normal(&patch).dot(&outward) > 0.0);
        }
    }

    #[test]
    fn ring_of_two_points_is_refused() {
        let ring = circle(8, 1.0, 0.0, 0.0);
        assert_eq!(
            stitch_rings(&ring[..2], &ring, None, &Fillet::default()),
            Err("Need at least 3 points per ring to stitch (got boundary=2, iv=8).".to_string())
        );
        assert_eq!(
            stitch_rings(&ring, &ring[..2], None, &Fillet::default()),
            Err("Need at least 3 points per ring to stitch (got boundary=8, iv=2).".to_string())
        );
    }

    #[test]
    fn fillet_rounds_the_weighted_struts_and_keeps_both_rings() {
        let n = 8;
        let boundary = circle(n, 2.0, 0.0, 0.0);
        let iv = circle(n, 1.0, -1.0, 0.0);
        let weight: Vec<f64> = (0..n).map(|i| if i < 4 { 1.0 } else { 0.0 }).collect();
        let fillet = Fillet {
            bulge: 0.3,
            layers: 2,
            weight: Some(weight.clone()),
            direction: Some(Vector3::z()),
        };
        let patch = stitch_rings(&boundary, &iv, Some(&Vector3::z()), &fillet).unwrap();
        assert_eq!(patch.vertices.len(), 4 * n);
        assert_eq!(patch.faces.len(), 2 * 3 * n);
        assert_eq!(&patch.vertices[..n], &boundary[..]);
        assert_eq!(&patch.vertices[3 * n..], &iv[..]);
        let (open, crowded) = open_edges(&patch);
        assert!(!crowded && winds_one_way(&patch));
        assert_eq!(open.len(), 2 * n);
        assert!(mean_normal(&patch).dot(&Vector3::z()) > 0.0);
        for i in 0..n {
            let chord = iv[i] - boundary[i];
            for (layer, t) in [(1, 1.0 / 3.0), (2, 2.0 / 3.0)] {
                let off = patch.vertices[layer * n + i] - boundary[i] - chord * t;
                // A sine over the strut, this share of its length high at the middle.
                let height = (PI * t).sin() * 0.3 * weight[i] * chord.norm();
                assert_relative_eq!(off.norm(), height, epsilon = 1e-12);
                assert_relative_eq!(off.dot(&chord), 0.0, epsilon = 1e-12);
                assert!(weight[i] == 0.0 || off.z > 0.0);
            }
        }

        // Without a weight every strut is rounded, to the outward side if no other is given.
        let all = Fillet {
            bulge: 0.3,
            layers: 1,
            ..Fillet::default()
        };
        let patch = stitch_rings(&boundary, &iv, Some(&Vector3::z()), &all).unwrap();
        assert_eq!(patch.vertices.len(), 3 * n);
        assert!((0..n).all(|i| patch.vertices[n + i].z > -0.5));

        // No side to bulge to, no strut with a weight, or rings of different counts: the
        // direct strip.
        let up = Vector3::z();
        let direct = |boundary: &[Point], outward, fillet: &Fillet| {
            stitch_rings(boundary, &iv, outward, fillet)
                .unwrap()
                .vertices
                .len()
        };
        assert_eq!(direct(&boundary, None, &all), 2 * n);
        let none = Fillet {
            weight: Some(vec![0.0; n]),
            ..fillet.clone()
        };
        assert_eq!(direct(&boundary, Some(&up), &none), 2 * n);
        assert_eq!(
            direct(&circle(n + 2, 2.0, 0.0, 0.0), None, &fillet),
            2 * n + 2
        );
        let short = Fillet {
            weight: Some(vec![1.0; 3]),
            ..fillet
        };
        assert_eq!(
            stitch_rings(&boundary, &iv, None, &short),
            Err("the fillet needs one weight per boundary point (got 3 for 8)".to_string())
        );
    }

    #[test]
    fn strut_along_the_bulge_direction_stays_straight() {
        let start = [p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(2.0, 0.0, 0.0)];
        // Along the direction, across it, and no strut at all.
        let end = [p(0.0, 0.0, 2.0), p(1.0, 2.0, 0.0), p(2.0, 0.0, 0.0)];
        let layers = fillet_arc_layers(&start, &end, &(Vector3::z() * 5.0), &[0.5; 3], 3);
        assert_eq!(layers.len(), 3);
        let middle = &layers[1];
        assert_relative_eq!((middle[0] - p(0.0, 0.0, 1.0)).norm(), 0.0, epsilon = 1e-12);
        assert_relative_eq!((middle[1] - p(1.0, 1.0, 1.0)).norm(), 0.0, epsilon = 1e-12);
        assert_eq!(middle[2], start[2]);
        assert!(fillet_arc_layers(&start, &end, &Vector3::z(), &[0.5; 3], 0).is_empty());
    }

    #[test]
    fn ostial_fillet_points_away_from_the_rest_of_the_vessel() {
        let down = vessel(16, 1.0, &[0.0, -1.0, -2.0]);
        assert_relative_eq!(
            (ostium_away_direction(&down) - Vector3::z()).norm(),
            0.0,
            epsilon = 1e-9
        );
        let up = vessel(16, 1.0, &[0.0, 1.0, 2.0]);
        assert_relative_eq!(
            (ostium_away_direction(&up) + Vector3::z()).norm(),
            0.0,
            epsilon = 1e-9
        );
    }

    #[test]
    fn lumen_surface_faces_away_from_the_lumen() {
        let n = 12;
        let mut geometry = vessel(n, 1.0, &[0.0, 1.0, 2.5]);
        for reversed in [false, true] {
            if reversed {
                for frame in &mut geometry.frames {
                    frame.lumen.points.reverse();
                }
            }
            let wall = lumen_surface(&geometry).unwrap();
            assert_eq!((wall.vertices.len(), wall.faces.len()), (3 * n, 4 * n));
            assert!(winds_one_way(&wall));
            for face in &wall.faces {
                let centre = face.iter().map(|&v| wall.vertices[v]).sum::<Point>() / 3.0;
                let outwards = p(centre.x, centre.y, 0.0);
                assert!(face_normal(&wall.vertices, face).dot(&outwards) > 0.0);
            }
        }
        geometry.frames[1].lumen.points.pop();
        assert_eq!(
            lumen_surface(&geometry),
            Err("the intravascular frames differ in their number of lumen points".to_string())
        );
        geometry.frames.truncate(1);
        assert_eq!(
            lumen_surface(&geometry),
            Err("Need at least two contours to build a mesh.".to_string())
        );
    }

    /// A tetrahedron facing outwards.
    fn tetrahedron() -> SurfaceMesh {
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

    #[test]
    fn faces_are_filtered_as_trimesh_does() {
        let faces = [[0, 1, 2], [2, 0, 1], [1, 0, 2], [0, 1, 3], [3, 1, 0]];
        assert_eq!(unique_faces(&faces), vec![[0, 1, 2], [0, 1, 3]]);

        let mesh = SurfaceMesh {
            vertices: vec![
                p(0.0, 0.0, 0.0),
                p(1.0, 0.0, 0.0),
                p(0.0, 1.0, 0.0),
                // Too near vertex 0, and too near the edge from 0 to 1.
                p(0.0005, 0.0, 0.0),
                p(0.5, 0.0005, 0.0),
            ],
            faces: vec![[0, 1, 2], [0, 3, 2], [3, 0, 2], [0, 1, 4], [1, 1, 2]],
        };
        assert_eq!(nondegenerate_faces(&mesh, MERGE_TOLERANCE), vec![[0, 1, 2]]);
        // For trimesh's own tolerance only the face without area is none.
        assert_eq!(nondegenerate_faces(&mesh, 1e-8).len(), 4);
    }

    #[test]
    fn vertices_within_the_tolerance_become_the_first_of_them() {
        let mesh = SurfaceMesh {
            vertices: vec![
                p(9.0, 9.0, 9.0),
                p(0.0, 0.0, 0.0),
                p(1.0, 0.0, 0.0),
                p(0.0, 1.0, 0.0),
                p(1.0002, 0.0, -0.0004),
                p(0.0, 0.0, 1.0),
                // Half a step rounds to the even neighbour: 0.0015 to 0.002, 0.0005 to 0.
                p(0.0005, 0.0, 0.0),
                p(0.0015, 0.0, 0.0),
            ],
            faces: vec![[1, 2, 3], [4, 5, 3], [6, 7, 5]],
        };
        let merged = merge_vertices(&mesh, MERGE_DIGITS);
        // Vertex 0 is in no face; 4 is vertex 2 and 6 is vertex 1.
        assert_eq!(merged.vertices.len(), 5);
        assert_eq!(merged.vertices[1], p(1.0, 0.0, 0.0));
        assert_eq!(merged.vertices[4], p(0.0015, 0.0, 0.0));
        assert_eq!(merged.faces, vec![[0, 1, 2], [1, 3, 2], [0, 4, 3]]);

        let unused = SurfaceMesh {
            vertices: mesh.vertices.clone(),
            faces: vec![[5, 3, 2]],
        };
        let kept = without_unreferenced_vertices(&unused);
        assert_eq!(
            kept.vertices,
            vec![p(1.0, 0.0, 0.0), p(0.0, 1.0, 0.0), p(0.0, 0.0, 1.0)]
        );
        assert_eq!(kept.faces, vec![[2, 1, 0]]);
    }

    #[test]
    fn cycles_are_those_of_networkx() {
        // Reference values from networkx 3.4.2, the edges in the order trimesh gives them.
        let cycles = |mut edges: Vec<(usize, usize)>| {
            edges.sort_by_key(|&(a, b)| (a.max(b), a.min(b)));
            cycle_basis(&edges)
        };
        assert_eq!(
            cycles(vec![(0, 1), (1, 2), (3, 2), (0, 3)]),
            vec![vec![0, 1, 2, 3]]
        );
        assert_eq!(
            cycles(vec![(5, 9), (9, 2), (2, 7), (7, 5)]),
            vec![vec![2, 7, 5, 9]]
        );
        assert_eq!(
            cycles(vec![
                (0, 1),
                (1, 2),
                (2, 0),
                (2, 3),
                (3, 4),
                (4, 2),
                (10, 11),
                (11, 12),
                (12, 13),
                (13, 10)
            ]),
            vec![vec![10, 11, 12, 13], vec![2, 3, 4], vec![0, 1, 2]]
        );
        assert_eq!(
            cycles(vec![
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 0),
                (7, 6),
                (6, 5),
                (5, 7)
            ]),
            vec![vec![5, 6, 7], vec![0, 1, 2, 3, 4]]
        );
        assert_eq!(
            cycles(vec![(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]),
            vec![vec![0, 2, 3], vec![0, 1, 2]]
        );
    }

    #[test]
    fn holes_of_three_and_four_edges_are_closed() {
        let closed = tetrahedron();
        assert!(is_watertight(&closed) && winds_one_way(&closed));
        let empty = SurfaceMesh {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        assert!(!is_watertight(&empty));

        // A face missing: closed again, wound like the others.
        for missing in 0..4 {
            let mut open = closed.clone();
            let face = open.faces.remove(missing);
            assert!(!is_watertight(&open));
            fill_small_holes(&mut open);
            assert!(is_watertight(&open) && winds_one_way(&open));
            let mut filled = open.faces[3];
            let first = filled.iter().position(|&v| v == face[0]).unwrap();
            filled.rotate_left(first);
            assert_eq!(filled, face);
        }

        // A cube without its top: closed with two triangles, along the diagonal trimesh takes.
        let corners: Vec<Point> = (0..8)
            .map(|k| p((k & 1) as f64, ((k >> 1) & 1) as f64, ((k >> 2) & 1) as f64))
            .collect();
        let quads = [
            [0, 2, 3, 1],
            [0, 1, 5, 4],
            [1, 3, 7, 5],
            [3, 2, 6, 7],
            [2, 0, 4, 6],
        ];
        let mut cube = SurfaceMesh {
            vertices: corners,
            faces: quads
                .iter()
                .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
                .collect(),
        };
        assert!(winds_one_way(&cube) && !is_watertight(&cube));
        fill_small_holes(&mut cube);
        assert_eq!(cube.faces.len(), 12);
        assert!(is_watertight(&cube) && winds_one_way(&cube));
        let top = &cube.faces[10..];
        assert!(top
            .iter()
            .all(|face| face.contains(&5) && face.contains(&6)));
        assert_eq!(top.iter().filter(|face| face.contains(&7)).count(), 1);

        // A hole of five edges stays open.
        let mut fan = SurfaceMesh {
            vertices: circle(5, 1.0, 0.0, 0.0),
            faces: Vec::new(),
        };
        fan.vertices.push(p(0.0, 0.0, 1.0));
        fan.faces = (0..5).map(|i| [i, (i + 1) % 5, 5]).collect();
        fill_small_holes(&mut fan);
        assert_eq!(fan.faces.len(), 5);
    }

    /// A CCTA mesh with an opening between two rims of `n` points (around the z axis, at
    /// z = 0 and at z = -3), each rim the inner ring of a flat annulus.
    fn opening(n: usize) -> LabeledMesh {
        let annulus = |radii: [f64; 3], z: f64| {
            let rings: Vec<Vec<Point>> = radii.iter().map(|&r| circle(n, r, z, 0.0)).collect();
            strips(&rings)
        };
        let mesh = joined(&[
            &annulus([2.0, 3.0, 4.0], 0.0),
            &annulus([1.5, 2.5, 3.5], -3.0),
        ]);
        let mut labeled = LabeledMesh::new(mesh);
        labeled.rims = vec![(0..n).collect(), (3 * n..4 * n).collect()];
        labeled
    }

    #[test]
    fn opening_is_closed_by_the_intravascular_vessel() {
        let n = 24;
        let geometry = vessel(n, 1.0, &[0.0, -1.0, -2.0, -3.0]);
        let mut report = Collected::default();
        let settings = StitchSettings::default();
        let out =
            stitch_ccta_to_intravascular(&geometry, &opening(n), None, &settings, &mut report)
                .unwrap();
        assert_eq!(report.warnings, Vec::<String>::new());

        // Each rim went to the end it lies at, as many points as the frames have.
        assert_eq!(out.prox_boundary_points.len(), n);
        assert_eq!(out.dist_boundary_points.len(), n);
        assert!(out.prox_boundary_points.iter().all(|q| q.z.abs() < 1e-9));
        assert!(out
            .dist_boundary_points
            .iter()
            .all(|q| (q.z + 3.0).abs() < 1e-9));
        assert_eq!(out.iv_points.len(), 4 * n);
        assert_eq!((out.cut, out.clean_ends.len()), (None, 0));
        assert!(out.dropped.is_empty() && out.not_reconnected.is_empty());

        // The parts: a strip per end, the wall, and the mesh with its rims in place.
        assert_eq!(out.parts.prox_patch.faces.len(), 2 * n);
        assert_eq!(out.parts.dist_patch.faces.len(), 2 * n);
        assert_eq!(out.parts.iv_wall.faces.len(), 2 * 3 * n);
        assert!(out.parts.bridges.is_empty());
        assert!(mean_normal(&out.parts.prox_patch).z > 0.0);
        assert!(mean_normal(&out.parts.dist_patch).z < 0.0);

        // One surface, open only at the outer rings of the two annuli.
        let (open, crowded) = open_edges(&out.mesh);
        assert!(!crowded && winds_one_way(&out.mesh));
        assert_eq!(open.len(), 2 * n);
        for (a, b) in open {
            for v in [a, b] {
                let radius = out.mesh.vertices[v].xy().norm();
                assert!((radius - 4.0).abs() < 1e-9 || (radius - 3.5).abs() < 1e-9);
            }
        }
        assert_eq!(out.mesh.vertices.len(), 6 * n + 4 * n);
        assert_eq!(out.mesh.faces.len(), 8 * n + 4 * n + 6 * n);
    }

    #[test]
    fn labels_follow_their_vertices_onto_the_stitched_mesh() {
        let n = 24;
        let geometry = vessel(n, 1.0, &[0.0, -1.0, -2.0, -3.0]);
        let mut labeled = opening(n);
        // The upper annulus is the aorta, the lower one the distal part of the LCA.
        labeled.set_region(region::AORTA, (0..3 * n).collect());
        labeled.set_region(Vessel::Lca.points_region(), (3 * n..6 * n).collect());
        labeled.set_region(region::DISTAL, (3 * n..6 * n).collect());
        labeled
            .branches
            .insert(Vessel::Lca, BTreeMap::from([(0, (3 * n..6 * n).collect())]));
        let settings = StitchSettings::default();
        let out = stitch_ccta_to_intravascular(
            &geometry,
            &labeled,
            None,
            &settings,
            &mut Collected::default(),
        )
        .unwrap();

        let on = stitched_labels(&labeled, &out, Vessel::Lca);
        assert_eq!(on.mesh, out.mesh);
        assert!(on.rims.is_empty());
        let heights = |vertices: &[usize]| -> Vec<f64> {
            vertices.iter().map(|&v| on.mesh.vertices[v].z).collect()
        };
        // The rims were conditioned, so their vertices moved: the two outer rings of each
        // annulus are where they were and keep their labels.
        let aorta = on.region(region::AORTA);
        assert!(aorta.len() >= 2 * n && aorta.len() <= 3 * n);
        assert!(heights(aorta).iter().all(|z| z.abs() < 1e-9));
        let distal = on.region(region::DISTAL);
        assert!(distal.len() >= 2 * n && distal.len() <= 3 * n);
        assert!(heights(distal).iter().all(|z| (z + 3.0).abs() < 1e-9));
        assert_eq!(on.branches[&Vessel::Lca][&0], distal);

        // The lumen is the pullback region and part of its vessel, which keeps what it had.
        let lumen = on.region(region::ANOMALOUS);
        assert_eq!(lumen.len(), 4 * n);
        let radii: Vec<f64> = lumen
            .iter()
            .map(|&v| on.mesh.vertices[v].xy().norm())
            .collect();
        assert!(radii.iter().all(|r| (r - 1.0).abs() < 1e-9));
        let of_vessel = on.region(Vessel::Lca.points_region());
        assert_eq!(of_vessel.len(), lumen.len() + distal.len());
        assert!(lumen.iter().chain(distal).all(|v| of_vessel.contains(v)));
        assert!(on.region(Vessel::Rca.points_region()).is_empty());
    }

    #[test]
    fn labels_of_what_the_clean_cut_removed_are_gone() {
        let n = 24;
        let (labeled, tree) = cut_vessel(n);
        let geometry = vessel(n, 0.8, &[3.0, 4.0, 5.0, 6.0, 7.0]);
        let centerlines = BTreeMap::new();
        let with = StitchTree {
            tree: &tree,
            centerlines: &centerlines,
        };
        let out = stitch_ccta_to_intravascular(
            &geometry,
            &labeled,
            Some(&with),
            &StitchSettings::default(),
            &mut Collected::default(),
        )
        .unwrap();

        let on = stitched_labels(&labeled, &out, Vessel::Rca);
        // Every vertex of the cut mesh is in the stitched one and still of branch 0.
        let cut = out.cut.as_ref().expect("the ends were cut");
        let branch = &on.branches[&Vessel::Rca][&0];
        assert_eq!(branch.len(), cut.mesh.vertices.len());
        // The ends are cut at contours 5 and 14, which lie at z = 2.75 and z = 7.25.
        assert_eq!(
            out.clean_ends,
            BTreeMap::from([(End::Proximal, 5), (End::Distal, 14)])
        );
        assert!(branch.iter().all(|&v| {
            let z = on.mesh.vertices[v].z;
            z <= 2.75 + 1e-9 || z >= 7.25 - 1e-9
        }));
        let lumen = on.region(region::ANOMALOUS);
        assert_eq!(lumen.len(), out.iv_points.len());
        assert!(lumen.iter().all(|v| !branch.contains(v)));
        assert_eq!(on.region(Vessel::Rca.points_region()), lumen);
    }

    #[test]
    fn stitch_says_what_it_cannot_do() {
        let n = 24;
        let geometry = vessel(n, 1.0, &[0.0, -1.0, -2.0, -3.0]);
        let mut report = Collected::default();
        let mut stitch = |labeled: &LabeledMesh, geometry: &Geometry, settings: &StitchSettings| {
            stitch_ccta_to_intravascular(geometry, labeled, None, settings, &mut report)
        };

        let mut one_rim = opening(n);
        one_rim.rims.truncate(1);
        let error = stitch(&one_rim, &geometry, &StitchSettings::default()).unwrap_err();
        assert!(
            error.starts_with(
                "Stitching needs a proximal and a distal boundary ring, but 1 were found."
            ),
            "{error}"
        );
        let no_frames = Geometry {
            frames: Vec::new(),
            ..geometry.clone()
        };
        assert_eq!(
            stitch(&opening(n), &no_frames, &StitchSettings::default()).unwrap_err(),
            "the intravascular geometry has no frames"
        );
        let one_frame = vessel(n, 1.0, &[0.0]);
        assert_eq!(
            stitch(&opening(n), &one_frame, &StitchSettings::default()).unwrap_err(),
            "Need at least two contours to build a mesh."
        );

        // A fillet needs the two-half ostium, which this opening has not.
        let fillet = StitchSettings {
            fillet_bulge: 0.3,
            ..StitchSettings::default()
        };
        let out = stitch(&opening(n), &geometry, &fillet).unwrap();
        assert_eq!(out.parts.prox_patch.vertices.len(), 2 * n);
        assert!(report
            .infos
            .iter()
            .any(|said| said.starts_with("Warning: fillet_bulge only rounds the ostium's Half A")));
    }

    /// A vessel of radius 1 along z from 0 to 10 with the part between z = 3 and z = 7
    /// removed, a ring every half millimetre: the mesh labelled as RCA branch 0 with its two
    /// rims, and the tree with a contour at z = 0.25, 0.75, ..., 9.75.
    fn cut_vessel(n: usize) -> (LabeledMesh, DiscretizedVesselTree) {
        let piece = |from: usize, to: usize| {
            let rings: Vec<Vec<Point>> = (from..=to)
                .map(|k| circle(n, 1.0, 0.5 * k as f64, 0.0))
                .collect();
            strips(&rings)
        };
        let (proximal, distal) = (piece(0, 6), piece(14, 20));
        let n_proximal = proximal.vertices.len();
        let mesh = joined(&[&proximal, &distal]);
        let all: Vec<usize> = (0..mesh.vertices.len()).collect();
        let mut labeled = LabeledMesh::new(mesh);
        labeled.rims = vec![
            (n_proximal - n..n_proximal).collect(),
            (n_proximal..n_proximal + n).collect(),
        ];
        labeled
            .branches
            .insert(Vessel::Rca, BTreeMap::from([(0, all)]));

        let contours = (0..20)
            .map(|k| contour(k, &circle(n, 1.0, 0.25 + 0.5 * k as f64, 0.0), None))
            .collect();
        let tree = DiscretizedVesselTree {
            discretized_aorta: Vec::new(),
            spacing: 0.5,
            rca: BTreeMap::from([(
                0,
                DiscretizedBranch {
                    contours,
                    ..DiscretizedBranch::default()
                },
            )]),
            lca: BTreeMap::new(),
            ao_rca: (0.0, 0.0, 0.0),
            ao_lca: (0.0, 0.0, 0.0),
            pts_cusp_rcc: None,
            pts_cusp_lcc: None,
            pts_cusp_acc: None,
            index_stj_slice: None,
            index_aa: None,
        };
        (labeled, tree)
    }

    #[test]
    fn tree_says_where_the_ends_are_cut_and_cuts_them() {
        let n = 24;
        let (labeled, tree) = cut_vessel(n);
        let geometry = vessel(n, 0.8, &[3.0, 4.0, 5.0, 6.0, 7.0]);

        // The contours nearest the opening that have the whole rim on its side: the last
        // below z = 3 and the first above z = 7.
        let targets = stitch_cut_targets(&geometry, &labeled, &tree, None).unwrap();
        assert_eq!(targets.proximal, Some((Vessel::Rca, 0, Some(5))));
        assert_eq!(targets.distal, (Vessel::Rca, 0, Some(14)));
        assert!(targets.side_branches.is_empty());
        let ostial = stitch_cut_targets(&geometry, &labeled, &tree, Some(true)).unwrap();
        assert_eq!(ostial.proximal, None);
        let mut one_rim = labeled.clone();
        one_rim.rims.truncate(1);
        assert_eq!(
            stitch_cut_targets(&geometry, &one_rim, &tree, None),
            Err("results holds 1 boundary ring(s), the stitch needs two \
                 (remove_labeled_points_from_mesh with target_boundaries=2)"
                .to_string())
        );

        let centerlines = BTreeMap::new();
        let with = StitchTree {
            tree: &tree,
            centerlines: &centerlines,
        };
        let mut report = Collected::default();
        let settings = StitchSettings {
            distal_cut_slice: Some(15),
            ..StitchSettings::default()
        };
        let out =
            stitch_ccta_to_intravascular(&geometry, &labeled, Some(&with), &settings, &mut report)
                .unwrap();
        assert_eq!(report.warnings, Vec::<String>::new());
        assert_eq!(
            out.clean_ends,
            BTreeMap::from([(End::Proximal, 5), (End::Distal, 15)])
        );
        // The rims are now at the planes of those contours.
        assert!(out
            .prox_boundary_points
            .iter()
            .all(|q| (q.z - 2.75).abs() < 1e-9));
        assert!(out
            .dist_boundary_points
            .iter()
            .all(|q| (q.z - 7.75).abs() < 1e-9));
        let cut = out.cut.expect("the ends were cut");
        let heights: Vec<f64> = cut.mesh.vertices.iter().map(|v| v.z).collect();
        assert!(heights
            .iter()
            .all(|&z| z <= 2.75 + 1e-9 || z >= 7.75 - 1e-9));
        assert_eq!(cut.rims.iter().filter(|rim| !rim.is_empty()).count(), 2);
        // No side branch: nothing reconnected, the lumen points are those of the wall.
        assert!(out.dropped.is_empty() && out.branch_cut_slices.is_empty());
        assert_eq!(out.iv_points, out.parts.iv_wall.vertices);

        // One surface, open only at the two far ends of the vessel.
        let (open, crowded) = open_edges(&out.mesh);
        assert!(!crowded && winds_one_way(&out.mesh));
        assert_eq!(open.len(), 2 * n);
        for (a, b) in open {
            for v in [a, b] {
                let z = out.mesh.vertices[v].z;
                assert!(z.abs() < 1e-9 || (z - 10.0).abs() < 1e-9);
            }
        }
    }
}
