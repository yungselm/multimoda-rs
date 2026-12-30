//! Reconnect side branches that leave the replaced segment to the intravascular wall.
//!
//! When the anomalous segment is cut out of the CCTA mesh, a side branch leaving it loses its
//! junction: it stays in the mesh as a loose piece (the labelling leaves such branches in
//! `"off_path_points"`). [`reconnect_side_branches_report`] joins every such piece to the
//! intravascular wall that replaces the segment:
//!
//! 1. The CCTA piece is cut at the plane of one of the branch's contours in the discretized
//!    tree, and everything between that plane and the parent vessel is removed. The cut
//!    leaves a clean, planar rim. Unless a contour is chosen, the first one from the parent
//!    outwards that joins the branch is taken: next to the parent the plane usually still
//!    crosses the junction.
//! 2. That rim is carried back along the branch centerline to the branch's first point, one
//!    layer per centerline point, each turned to lie across the centerline there. Where each
//!    rim point, followed from layer to layer, first crosses the intravascular wall gives the
//!    hole, and the wall inside it is removed. A branch wider than the intravascular vessel
//!    is narrowed to at most `max_hole_fraction` of its circumference, and a hole running
//!    past an end of the intravascular segment is moved in, clear of the two rings at that
//!    end. The hole's rim is snapped onto that outline, since the intravascular grid is
//!    coarse along the vessel (one ring per frame).
//! 3. The cut rim is bridged to the hole through the layers short of the wall: a strip
//!    between each two consecutive layers, then one from the last layer to the hole's rim.
//!    All come from the same contour and so have about the same shape, and the bridge
//!    follows the branch even where it bends.
//!
//! The tree must match the mesh: after scaling the mesh, move it along with
//! [`crate::ccta::scaling::sync_tree_to_mesh`].

use super::boundary::{arc_lengths, densify_boundary, interp, linspace};
use super::helpers::{mean, plane_normal_svd, Point};
use crate::ccta::discretizing::cutting::{cut_mesh_at_plane, CutPlane, Keep};
use crate::ccta::discretizing::{coord_key, SurfaceMesh};
use crate::ccta::labeled_mesh::{region, LabeledMesh, VertexLookup, Vessel};
use crate::ccta::regions::{clean_open_boundary, CleanSettings};
use crate::report::Report;
use crate::types::native::{Centerline, Contour, DiscretizedBranch, DiscretizedVesselTree};
use nalgebra::{Matrix3, Vector2, Vector3};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const OVERLAPS: &str = "its hole would overlap or touch the hole of ";
const MIN_PIECE_VERTICES: usize = 20;
/// A hole running past an end of the intravascular segment is squeezed to fit, down to this
/// share of the length of the part on that side of its middle.
const MIN_END_SQUEEZE: f64 = 0.5;
/// Distance in mm a squeezed hole keeps from the rings it may not reach.
const END_CLEARANCE: f64 = 1e-3;
/// Rim vertices of a hole sharper than this (cosine of the corner, 0.5 is 60 degrees) are
/// cut away. The rim is laid on the outline afterwards, so blunter corners need no cleaning,
/// and cleaning them eats the wall up to the next hole or the end of the segment.
const RIM_SPIKE_COS: f64 = 0.5;
const RIM_INTO_END: &str = "cleaning its rim would cut into the end of the intravascular segment";
/// Contours tried for a side branch without a chosen cut slice.
const MAX_AUTO_CONTOURS: usize = 20;
/// Rings at each end of the intravascular segment a hole keeps clear of.
const END_RINGS: usize = 2;

/// A side branch: its vessel and its branch id in the centerline.
pub type BranchKey = (Vessel, u32);

/// A point on the wall as `(s, a)`, see [`Footprint`].
type Sa = Vector2<f64>;
/// A ring carried along a path: one ring per layer, the same number of points in each.
pub type Layers = Vec<Vec<Point>>;

/// How [`reconnect_side_branches_report`] joins the branches.
#[derive(Debug, Clone, PartialEq)]
pub struct ReconnectSettings {
    /// Contour index each branch is cut at. If that cut fails (the plane crosses the rim left
    /// by the removal, or a junction) or the cut rim reaches into the intravascular lumen,
    /// the branch is left loose with a warning naming the key to set; no other contour is
    /// tried. For a branch not listed, its contours are tried from the first on (up to 20)
    /// and the first that joins the branch is taken; one that would cut off a branch growing
    /// out of it ends the search.
    pub cut_slices: BTreeMap<BranchKey, i64>,
    /// Largest share of the intravascular circumference a hole may span; a wider footprint is
    /// narrowed towards the branch side.
    pub max_hole_fraction: f64,
    /// The intravascular frames are often a millimetre or more apart, so a hole would cover a
    /// single ring. Before cutting, rings are interpolated between the frames until they are
    /// at most this far apart. The surface stays the same and the end rings stay where they
    /// are, so the proximal and distal patches still join it.
    pub max_ring_spacing_mm: f64,
}

impl Default for ReconnectSettings {
    fn default() -> Self {
        Self {
            cut_slices: BTreeMap::new(),
            max_hole_fraction: 0.5,
            max_ring_spacing_mm: 0.25,
        }
    }
}

/// What [`reconnect_side_branches_report`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct Reconnection {
    /// The CCTA mesh with the joined pieces cut at their contours. `None` when nothing is
    /// reconnected: the mesh stays as it is.
    pub ccta_mesh: Option<SurfaceMesh>,
    /// The intravascular mesh with the holes: densified, the rim vertices of the holes moved
    /// onto the imprints. `None` when nothing is reconnected: the caller's mesh stays as it
    /// is.
    pub iv_mesh: Option<SurfaceMesh>,
    /// The strips bridging each branch to its hole. Vertices are shared by coordinate, so
    /// the parts join when vertices at the same place are merged.
    pub bridges: Vec<SurfaceMesh>,
    /// Contour each joined branch was cut at, in the order they were joined.
    pub cut_slices: Vec<(BranchKey, usize)>,
    /// Why each branch was left loose, in the order they were found.
    pub not_reconnected: Vec<(BranchKey, String)>,
}

/// `(vessel, branch_id)` of every side branch the stitch would try to reconnect (the branches
/// the loose `"off_path_points"` pieces of the mesh start with), the keys of
/// [`ReconnectSettings::cut_slices`].
pub fn side_branch_targets(ccta: &LabeledMesh, tree: &DiscretizedVesselTree) -> Vec<BranchKey> {
    off_path_pieces(ccta)
        .iter()
        .flat_map(|piece| root_branches(ccta, piece, tree))
        .collect()
}

/// Join loose CCTA side branches to the intravascular wall, saying which contour each branch
/// was cut at and why the others were left loose.
///
/// `ccta` is the CCTA mesh with the segment removed and its labels. A connected piece other
/// than the largest, most of whose vertices are `"off_path_points"`, is a side branch cut off
/// by the removal; the branch labels name the branch of each piece. Other pieces (e.g. the
/// distal vessel, which the stitch joins) are left alone. `iv_rings` are the lumen points of
/// the intravascular frames, proximal to distal, the same number in each. `tree` is the
/// discretized tree of the mesh before the removal, synced to any scaling since; a contour of
/// each branch gives the cut plane. `centerlines` are the whole centerlines `tree` was
/// discretized with: the cut rim is carried back along its branch's centerline, a layer at
/// each point to the branch's first point (on the parent vessel), and the bridge runs through
/// the layers.
///
/// A piece that cannot be reconnected is left as it is, with a warning.
///
/// Two branches leaving side by side can share a stub and so one loose piece; each is cut and
/// joined on its own, and the piece is reconnected only if all of them can be. Two of them
/// whose holes would overlap (a double branch on one trunk) are joined through one hole
/// instead: each is carried towards the wall until the two meet, there they run into one
/// trunk ring around both, and the trunk is joined to the wall like a single branch.
/// Otherwise a branch is refused (with a warning naming the other branch) if its hole would
/// overlap or touch another's (two rims keep at least one wall vertex between them), or if
/// its bridge would cut through another branch or its bridge.
///
/// A hole keeps clear of the two rings at each end of the intravascular segment (the end
/// ring joins the stitch's patch, the next becomes the hole's rim). A footprint running past
/// them is moved in: ring points that missed the wall are brought to the furthest that met
/// it, and the rest of that side is squeezed towards the footprint's middle, down to half its
/// length. A branch needing more than that is left loose.
///
/// Fails for frames that cannot make a wall (fewer than two, or with different numbers of
/// points), a spacing that is no positive number, and a loose branch of a vessel without a
/// centerline.
pub fn reconnect_side_branches_report(
    ccta: &LabeledMesh,
    iv_rings: &[Vec<Point>],
    tree: &DiscretizedVesselTree,
    centerlines: &BTreeMap<Vessel, &Centerline>,
    settings: &ReconnectSettings,
    report: &mut dyn Report,
) -> Result<Reconnection, String> {
    let n_per_frame = iv_rings.first().map_or(0, Vec::len);
    if iv_rings.len() < 2 || n_per_frame < 3 {
        return Err(
            "the intravascular wall needs at least two frames of at least three points".to_string(),
        );
    }
    if iv_rings.iter().any(|ring| ring.len() != n_per_frame) {
        return Err("the intravascular frames differ in their number of lumen points".to_string());
    }
    if !(settings.max_ring_spacing_mm.is_finite() && settings.max_ring_spacing_mm > 0.0) {
        return Err(format!(
            "max_ring_spacing_mm must be a positive number, got {}",
            settings.max_ring_spacing_mm
        ));
    }
    let pieces = off_path_pieces(ccta);
    let roots: Vec<Vec<BranchKey>> = pieces
        .iter()
        .map(|piece| root_branches(ccta, piece, tree))
        .collect();
    for (vessel, _) in roots.iter().flatten() {
        if !centerlines.contains_key(vessel) {
            return Err(format!(
                "no centerline of the {} given, which a loose side branch belongs to",
                vessel.upper()
            ));
        }
    }

    let rings = densify_rings(iv_rings, settings.max_ring_spacing_mm);
    let lumen = Lumen::new(&rings);
    let iv_vertices: Vec<Point> = rings.iter().flatten().copied().collect();
    let iv_faces = tube_faces(&rings);
    let ctx = Context {
        lumen: &lumen,
        // The wall before any hole, for the imprints.
        wall: SurfaceMesh {
            vertices: iv_vertices.clone(),
            faces: iv_faces.clone(),
        },
        ccta,
        tree,
        centerlines,
        settings,
    };
    let mut state = WallState {
        frame: (0..iv_vertices.len()).map(|i| i / n_per_frame).collect(),
        owner: vec![None; iv_vertices.len()],
        vertices: iv_vertices,
        faces: iv_faces,
        names: Vec::new(),
    };
    let mut ccta_faces = ccta.mesh.faces.clone();
    let mut joined: Vec<Joined> = Vec::new();
    let mut not_reconnected: Vec<(BranchKey, String)> = Vec::new();

    for (piece, roots) in pieces.iter().zip(&roots) {
        if roots.is_empty() {
            report.warn(&format!(
                "a loose CCTA piece of {} vertices belongs to no labelled side branch, left as \
                 it is",
                piece.len()
            ));
            continue;
        }
        // Every branch the piece starts with is reconnected, or none: cutting one drops the
        // stub the others hang off.
        match join_piece(&ctx, &state, &ccta_faces, piece, roots, &joined, report) {
            Err((reason, (vessel, branch_id))) => {
                let name = branch_name((vessel, branch_id));
                let siblings: Vec<String> = roots
                    .iter()
                    .filter(|(_, b)| *b != branch_id)
                    .map(|&key| branch_name(key))
                    .collect();
                let also = if siblings.is_empty() {
                    String::new()
                } else {
                    format!(
                        " (nor {}, which leave the same loose piece)",
                        siblings.join(", ")
                    )
                };
                report.warn(&format!("{name}: {reason}, not reconnected{also}"));
                match not_reconnected
                    .iter_mut()
                    .find(|(key, _)| *key == (vessel, branch_id))
                {
                    Some(entry) => entry.1 = reason,
                    None => not_reconnected.push(((vessel, branch_id), reason)),
                }
                for &key in roots {
                    if !not_reconnected.iter().any(|(k, _)| *k == key) {
                        not_reconnected.push((
                            key,
                            format!(
                                "leaves the same loose piece as {name}, which was not reconnected"
                            ),
                        ));
                    }
                }
            }
            Ok((new_state, done)) => {
                state = new_state;
                let in_piece: HashSet<usize> = piece.iter().copied().collect();
                ccta_faces.retain(|face| !in_piece.contains(&face[0]));
                for j in &done {
                    report.info(&format!(
                        "Reconnected {}: cut at contour {}, rims of {} and {} points",
                        j.name, j.slice_idx, j.n_ring, j.n_rim
                    ));
                }
                joined.extend(done);
            }
        }
    }

    if joined.is_empty() {
        return Ok(Reconnection {
            ccta_mesh: None,
            iv_mesh: None,
            bridges: Vec::new(),
            cut_slices: Vec::new(),
            not_reconnected,
        });
    }
    let mut parts = vec![with_faces(&ccta.mesh.vertices, &ccta_faces)];
    parts.extend(joined.iter().map(|j| j.piece.clone()));
    Ok(Reconnection {
        ccta_mesh: Some(concatenate(&parts)),
        iv_mesh: Some(with_faces(&state.vertices, &state.faces)),
        cut_slices: joined.iter().map(|j| (j.key, j.slice_idx)).collect(),
        bridges: joined.into_iter().map(|j| j.bridge).collect(),
        not_reconnected,
    })
}

/// `"RCA branch 3"`.
fn branch_name((vessel, branch_id): BranchKey) -> String {
    format!("{} branch {branch_id}", vessel.upper())
}

/// `cut_slices[('rca', 3)]`, the way the argument is written in Python.
fn cut_slices_key((vessel, branch_id): BranchKey) -> String {
    format!("cut_slices[('{}', {branch_id})]", vessel.name())
}

fn nodes(tree: &DiscretizedVesselTree, vessel: Vessel) -> &BTreeMap<u32, DiscretizedBranch> {
    match vessel {
        Vessel::Rca => &tree.rca,
        Vessel::Lca => &tree.lca,
    }
}

/// Where a contour was cut: its centroid, the middle of its points when it has none.
fn contour_centre(contour: &Contour) -> Point {
    match contour.centroid {
        Some((x, y, z)) => Point::new(x, y, z),
        None => {
            let points: Vec<Point> = contour
                .points
                .iter()
                .map(|p| Point::new(p.x, p.y, p.z))
                .collect();
            mean(&points)
        }
    }
}

/// The mesh of `faces` with the vertices none of them uses left out.
fn with_faces(vertices: &[Point], faces: &[[usize; 3]]) -> SurfaceMesh {
    let mut used = vec![false; vertices.len()];
    for face in faces {
        for &v in face {
            used[v] = true;
        }
    }
    let mut new_index = vec![0; vertices.len()];
    let mut kept = Vec::new();
    for (i, vertex) in vertices.iter().enumerate() {
        if used[i] {
            new_index[i] = kept.len();
            kept.push(*vertex);
        }
    }
    SurfaceMesh {
        vertices: kept,
        faces: faces
            .iter()
            .map(|face| face.map(|v| new_index[v]))
            .collect(),
    }
}

/// The meshes one after the other in one mesh. No vertices are merged.
pub(crate) fn concatenate(meshes: &[SurfaceMesh]) -> SurfaceMesh {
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

/// What every branch of [`reconnect_side_branches_report`] is joined with.
struct Context<'a> {
    lumen: &'a Lumen,
    wall: SurfaceMesh,
    ccta: &'a LabeledMesh,
    tree: &'a DiscretizedVesselTree,
    centerlines: &'a BTreeMap<Vessel, &'a Centerline>,
    settings: &'a ReconnectSettings,
}

/// The intravascular wall as holes are cut into it. `owner` gives, per vertex, the index in
/// `names` of the branch whose hole (or the band of vertices around its rim) it belongs to.
/// `frame` gives the (densified) frame each vertex lies on, also for vertices added to a rim.
#[derive(Debug, Clone)]
struct WallState {
    vertices: Vec<Point>,
    faces: Vec<[usize; 3]>,
    owner: Vec<Option<usize>>,
    frame: Vec<usize>,
    names: Vec<String>,
}

/// A side branch joined to the wall.
#[derive(Debug, Clone)]
struct Joined {
    name: String,
    key: BranchKey,
    slice_idx: usize,
    /// The branch, cut at its contour and left open there.
    piece: SurfaceMesh,
    bridge: SurfaceMesh,
    n_ring: usize,
    n_rim: usize,
}

/// A hole cut for a ring, not yet part of the wall state.
struct Hole {
    faces: Vec<[usize; 3]>,
    removed: Vec<usize>,
    rim: Vec<usize>,
    rim_pts: Vec<Point>,
}

impl Hole {
    /// Make the hole part of `state` as `name`'s. Returns its rim size.
    fn commit(self, state: &mut WallState, name: &str) -> usize {
        let index = state.names.len();
        state.names.push(name.to_string());
        for (&v, point) in self.rim.iter().zip(&self.rim_pts) {
            state.vertices[v] = *point;
        }
        // The hole, its rim and the vertices next to the rim are this branch's.
        let rim: HashSet<usize> = self.rim.iter().copied().collect();
        for face in &self.faces {
            if face.iter().any(|v| rim.contains(v)) {
                for &v in face {
                    state.owner[v] = Some(index);
                }
            }
        }
        for &v in &self.removed {
            state.owner[v] = Some(index);
        }
        state.faces = self.faces;
        self.rim.len()
    }
}

// ---------------------------------------------------------------------------
// The intravascular wall
// ---------------------------------------------------------------------------

/// `rings` with rings interpolated between neighbouring frames until their centroids are at
/// most `max_spacing` apart.
fn densify_rings(rings: &[Vec<Point>], max_spacing: f64) -> Vec<Vec<Point>> {
    let centroids: Vec<Point> = rings.iter().map(|ring| mean(ring)).collect();
    let mut out = vec![rings[0].clone()];
    for i in 0..rings.len() - 1 {
        let gap = (centroids[i + 1] - centroids[i]).norm();
        let n = ((gap / max_spacing).ceil() as usize).max(1);
        for step in 1..=n {
            let t = step as f64 / n as f64;
            out.push(
                rings[i]
                    .iter()
                    .zip(&rings[i + 1])
                    .map(|(a, b)| a * (1.0 - t) + b * t)
                    .collect(),
            );
        }
    }
    out
}

/// Quad-strip faces between consecutive rings, wound outward (as the intravascular mesh of a
/// geometry is).
fn tube_faces(rings: &[Vec<Point>]) -> Vec<[usize; 3]> {
    let (k, n) = (rings.len(), rings[0].len());
    let corners = |i: usize, j: usize| {
        let (a, b) = (i * n + j, i * n + (j + 1) % n);
        (a, b, b + n, a + n)
    };
    let mut faces = Vec::with_capacity(2 * (k - 1) * n);
    for i in 0..k - 1 {
        for j in 0..n {
            let (a, b, _, d) = corners(i, j);
            faces.push([a, b, d]);
        }
    }
    for i in 0..k - 1 {
        for j in 0..n {
            let (_, b, c, d) = corners(i, j);
            faces.push([b, c, d]);
        }
    }
    let vertex = |v: usize| rings[v / n][v % n];
    let tri = faces[0].map(vertex);
    let normal = (tri[1] - tri[0]).cross(&(tri[2] - tri[0]));
    let middle = (tri[0] + tri[1] + tri[2]) / 3.0;
    if normal.dot(&(middle - mean(&rings[0]))) < 0.0 {
        for face in &mut faces {
            face.reverse();
        }
    }
    faces
}

/// The intravascular lumen as rings: centroid, axis and contour per ring.
struct Lumen {
    centroids: Vec<Point>,
    tangents: Vec<Vector3<f64>>,
    /// The points of each ring from its centroid.
    rings: Vec<Vec<Vector3<f64>>>,
    arclength: Vec<f64>,
    radii: Vec<f64>,
}

impl Lumen {
    fn new(rings: &[Vec<Point>]) -> Self {
        let centroids: Vec<Point> = rings.iter().map(|ring| mean(ring)).collect();
        let k = centroids.len();
        // As numpy.gradient: the difference to the neighbour at the ends, half the
        // difference between the two neighbours elsewhere.
        let tangents = (0..k)
            .map(|i| {
                let slope = if i == 0 {
                    centroids[1] - centroids[0]
                } else if i == k - 1 {
                    centroids[k - 1] - centroids[k - 2]
                } else {
                    (centroids[i + 1] - centroids[i - 1]) / 2.0
                };
                slope / slope.norm()
            })
            .collect();
        let rings: Vec<Vec<Vector3<f64>>> = rings
            .iter()
            .zip(&centroids)
            .map(|(ring, centroid)| ring.iter().map(|p| p - centroid).collect())
            .collect();
        let radii = rings
            .iter()
            .map(|ring| ring.iter().map(|p| p.norm()).sum::<f64>() / ring.len() as f64)
            .collect();
        Self {
            arclength: arc_lengths(&centroids).1,
            centroids,
            tangents,
            rings,
            radii,
        }
    }

    fn length(&self) -> f64 {
        self.arclength[self.arclength.len() - 1]
    }

    /// The frame whose centroid is nearest to `point`.
    fn nearest_frame(&self, point: &Point) -> usize {
        let mut nearest = 0;
        let mut best = f64::INFINITY;
        for (i, centroid) in self.centroids.iter().enumerate() {
            let distance = (point - centroid).norm_squared();
            if distance < best {
                best = distance;
                nearest = i;
            }
        }
        nearest
    }

    /// Arc length along the lumen axis of `point`, from the first ring.
    fn position(&self, point: &Point) -> f64 {
        let frame = self.nearest_frame(point);
        self.arclength[frame] + (point - self.centroids[frame]).dot(&self.tangents[frame])
    }

    /// Per frame, `direction` made normal to the frame's tangent, and the tangent crossed
    /// with that: the two in-plane axes of each frame.
    fn basis(&self, direction: &Vector3<f64>) -> (Vec<Vector3<f64>>, Vec<Vector3<f64>>) {
        let d: Vec<Vector3<f64>> = self
            .tangents
            .iter()
            .map(|tangent| {
                let across = direction - tangent * tangent.dot(direction);
                // Zero only where `direction` runs along the vessel, far from the branch.
                across / across.norm().max(1e-12)
            })
            .collect();
        let e = self
            .tangents
            .iter()
            .zip(&d)
            .map(|(tangent, d)| tangent.cross(d))
            .collect();
        (d, e)
    }

    /// Positions along the axis a hole must lie strictly between: past the `end_rings` rings
    /// at each end. The end ring joins the stitch's patch and the one next to it becomes the
    /// hole's rim at the nearest.
    fn hole_span(&self, end_rings: usize) -> (f64, f64) {
        let k = self.rings.len();
        if k < 2 * end_rings + 1 {
            return (f64::INFINITY, f64::NEG_INFINITY);
        }
        let along = |frame: usize| {
            self.rings[frame]
                .iter()
                .map(move |p| self.arclength[frame] + p.dot(&self.tangents[frame]))
        };
        (
            (0..end_rings)
                .flat_map(along)
                .fold(f64::NEG_INFINITY, f64::max),
            (0..end_rings)
                .flat_map(|i| along(k - 1 - i))
                .fold(f64::INFINITY, f64::min),
        )
    }

    /// Radial distance of `point` outside the wall (negative inside): its distance from the
    /// axis of the nearest frame, less the radius of that frame's contour point most in its
    /// direction.
    fn outside_by(&self, point: &Point) -> f64 {
        let frame = self.nearest_frame(point);
        let q = point - self.centroids[frame];
        let tangent = &self.tangents[frame];
        let radial = q - tangent * q.dot(tangent);
        let mut wall = 0.0;
        let mut most = f64::NEG_INFINITY;
        for p in &self.rings[frame] {
            let radius = p.norm();
            let towards = p.dot(&radial) / radius.max(1e-12);
            if towards > most {
                most = towards;
                wall = radius;
            }
        }
        radial.norm() - wall
    }
}

// ---------------------------------------------------------------------------
// The loose pieces and their branches
// ---------------------------------------------------------------------------

/// Number of the connected part each vertex belongs to, by the faces. Parts are numbered in
/// the order of their first vertex.
fn connected_labels(n_vertices: usize, faces: &[[usize; 3]]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..n_vertices).collect();
    fn find(parent: &mut [usize], mut v: usize) -> usize {
        while parent[v] != v {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        v
    }
    for face in faces {
        let a = find(&mut parent, face[0]);
        for &v in &face[1..] {
            let b = find(&mut parent, v);
            if a != b {
                // The lower root stays, so that a part is known by its first vertex.
                let (low, high) = if a < b { (a, b) } else { (b, a) };
                parent[high] = low;
            }
        }
    }
    let mut label = vec![usize::MAX; n_vertices];
    let mut next = 0;
    let mut labels = Vec::with_capacity(n_vertices);
    for v in 0..n_vertices {
        let root = find(&mut parent, v);
        if label[root] == usize::MAX {
            label[root] = next;
            next += 1;
        }
        labels.push(label[root]);
    }
    labels
}

/// Vertex indices of every connected piece but the largest (and those of fewer than
/// [`MIN_PIECE_VERTICES`] vertices).
pub fn loose_pieces(mesh: &SurfaceMesh) -> Vec<Vec<usize>> {
    let n = mesh.vertices.len();
    let labels = connected_labels(n, &mesh.faces);
    let mut used = vec![false; n];
    for face in &mesh.faces {
        for &v in face {
            used[v] = true;
        }
    }
    let n_parts = labels.iter().max().map_or(0, |m| m + 1);
    let mut parts: Vec<Vec<usize>> = vec![Vec::new(); n_parts];
    for v in 0..n {
        if used[v] {
            parts[labels[v]].push(v);
        }
    }
    let mut main = 0;
    for (c, part) in parts.iter().enumerate() {
        if part.len() > parts[main].len() {
            main = c;
        }
    }
    parts
        .into_iter()
        .enumerate()
        .filter(|(c, part)| *c != main && part.len() >= MIN_PIECE_VERTICES)
        .map(|(_, part)| part)
        .collect()
}

/// The loose pieces most of whose vertices are `"off_path_points"`.
fn off_path_pieces(ccta: &LabeledMesh) -> Vec<Vec<usize>> {
    let off_path: HashSet<usize> = ccta.region(region::OFF_PATH).iter().copied().collect();
    loose_pieces(&ccta.mesh)
        .into_iter()
        .filter(|piece| 2 * piece.iter().filter(|v| off_path.contains(v)).count() > piece.len())
        .collect()
}

/// `(vessel, branch id)` of each side branch a loose piece starts with, most vertices first.
///
/// The piece holds the cut-off branches and the branches growing out of them. A branch it
/// starts with is one whose parent is not in the piece (the main vessel aside: a strip of it
/// may stay on a piece) and that has at least [`MIN_PIECE_VERTICES`] vertices in it. Usually
/// that is one branch; two that leave the removed segment side by side can share a stub and
/// so one piece.
fn root_branches(
    ccta: &LabeledMesh,
    piece: &[usize],
    tree: &DiscretizedVesselTree,
) -> Vec<BranchKey> {
    let in_piece: HashSet<usize> = piece.iter().copied().collect();
    let mut found: Vec<(usize, Vessel, u32)> = Vec::new();
    for vessel in Vessel::ALL {
        let Some(branches) = ccta.branches.get(&vessel) else {
            continue;
        };
        let votes: BTreeMap<u32, usize> = branches
            .iter()
            .map(|(&k, vertices)| (k, vertices.iter().filter(|v| in_piece.contains(v)).count()))
            .collect();
        let present = |k: u32| k != 0 && votes.get(&k).is_some_and(|&v| v > 0);
        for (&k, &count) in &votes {
            if !present(k) || count < MIN_PIECE_VERTICES {
                continue;
            }
            let Some(node) = nodes(tree, vessel).get(&k) else {
                continue;
            };
            if node.parent.is_some_and(|(parent, _)| present(parent)) {
                continue;
            }
            found.push((count, vessel, k));
        }
    }
    // Most vertices first; of two with as many, the RCA before the LCA and the higher branch
    // before the lower one.
    found.sort_by(|a, b| (b.0, b.1.name(), b.2).cmp(&(a.0, a.1.name(), a.2)));
    found
        .into_iter()
        .map(|(_, vessel, k)| (vessel, k))
        .collect()
}

/// Branches growing out of `branch_id` that the loose piece holds and the cut piece has lost
/// ([`MIN_PIECE_VERTICES`] of their vertices or more): they leave the branch before the cut.
fn branches_cut_off(
    ctx: &Context,
    piece: &[usize],
    cut_piece: &SurfaceMesh,
    (vessel, branch_id): BranchKey,
) -> Vec<u32> {
    let nodes = nodes(ctx.tree, vessel);
    let mut below = BTreeSet::from([branch_id]);
    let mut grown = true;
    while grown {
        grown = false;
        for (&k, node) in nodes {
            if !below.contains(&k) && node.parent.is_some_and(|(p, _)| below.contains(&p)) {
                below.insert(k);
                grown = true;
            }
        }
    }
    below.remove(&branch_id);
    if below.is_empty() {
        return Vec::new();
    }
    let key = |p: &Point| coord_key(p.x, p.y, p.z);
    let vertices = &ctx.ccta.mesh.vertices;
    let in_piece: HashSet<usize> = piece.iter().copied().collect();
    let after: HashSet<[u64; 3]> = cut_piece.vertices.iter().map(key).collect();
    let Some(labels) = ctx.ccta.branches.get(&vessel) else {
        return Vec::new();
    };
    below
        .into_iter()
        .filter(|k| {
            let lost: HashSet<[u64; 3]> = labels
                .get(k)
                .into_iter()
                .flatten()
                .filter(|v| in_piece.contains(v))
                .map(|&v| key(&vertices[v]))
                .filter(|place| !after.contains(place))
                .collect();
            lost.len() >= MIN_PIECE_VERTICES
        })
        .collect()
}

/// Cut `piece` at the plane of `contour`, keeping the distal side.
///
/// Returns the cut piece, left open at the cut, and its rim (ordered, on the plane), or why
/// the cut failed.
fn cut_branch(
    vertices: &[Point],
    faces: &[[usize; 3]],
    piece: &[usize],
    contour: &Contour,
) -> Result<(SurfaceMesh, Vec<Point>), String> {
    let mut local = vec![usize::MAX; vertices.len()];
    for (i, &v) in piece.iter().enumerate() {
        local[v] = i;
    }
    let piece_mesh = SurfaceMesh {
        vertices: piece.iter().map(|&v| vertices[v]).collect(),
        faces: faces
            .iter()
            .filter(|face| local[face[0]] != usize::MAX)
            .map(|face| face.map(|v| local[v]))
            .collect(),
    };
    let plane = CutPlane::from_contour(contour)?;
    let cut = cut_mesh_at_plane(&piece_mesh, &plane, 2.0 * plane.radius, Keep::Distal, 0.2)?;
    // Drop the cap: the cut stays open for the bridge.
    let open_faces: Vec<[usize; 3]> = cut
        .faces
        .iter()
        .filter(|face| !face.contains(&cut.centroid))
        .copied()
        .collect();
    // Only what hangs off this ring: a sibling sharing the piece's stub may not be separated
    // from the branch by the cut, and is cut on its own.
    let labels = connected_labels(cut.vertices.len(), &open_faces);
    let of_ring: HashSet<usize> = cut.ring.iter().map(|&v| labels[v]).collect();
    let open_faces: Vec<[usize; 3]> = open_faces
        .into_iter()
        .filter(|face| of_ring.contains(&labels[face[0]]))
        .collect();
    let ring = cut.ring.iter().map(|&v| cut.vertices[v]).collect();
    Ok((with_faces(&cut.vertices, &open_faces), ring))
}

/// `start`, then the points of the branch's centerline proximal of it, back to the branch's
/// first point.
pub fn branch_path(centerline: &Centerline, branch_id: u32, start: &Point) -> Vec<Point> {
    let cl: Vec<Point> = centerline
        .points
        .iter()
        .filter(|p| p.branch_id == branch_id)
        .map(|p| Point::new(p.contour_point.x, p.contour_point.y, p.contour_point.z))
        .collect();
    let mut path = vec![*start];
    if cl.is_empty() {
        return path;
    }
    let mut nearest = 0;
    for (i, p) in cl.iter().enumerate() {
        if (p - start).norm() < (cl[nearest] - start).norm() {
            nearest = i;
        }
    }
    // Leave out the nearest point if it lies distal of `start`.
    let ahead = if nearest + 1 < cl.len() {
        cl[nearest + 1] - cl[nearest]
    } else if nearest > 0 {
        cl[nearest] - cl[nearest - 1]
    } else {
        Vector3::zeros()
    };
    let last = if (cl[nearest] - start).dot(&ahead) > 0.0 {
        nearest.checked_sub(1)
    } else {
        Some(nearest)
    };
    if let Some(last) = last {
        path.extend(cl[..=last].iter().rev());
    }
    path
}

// ---------------------------------------------------------------------------
// From the cut ring to the wall
// ---------------------------------------------------------------------------

/// `ring` carried along the polyline `path` (which starts at the ring's centre), one layer
/// per path point, the first layer `ring` itself.
///
/// Each layer lies across the path, turned from the one before by the smallest rotation
/// taking the path's direction there to the direction here (so the ring does not spin about
/// the path). The direction is taken over a window of the ring's radius, so a noisy
/// centerline does not make the layers wobble. A layer that would not lie wholly ahead of the
/// last one kept (the path bends tighter than the ring is wide, or repeats a point) is left
/// out.
///
/// The ring faces along the path. Where the path first runs within the ring's plane, it faces
/// the side the path ends on.
pub fn sweep_ring(ring: &[Point], path: &[Point]) -> Layers {
    let mut layers = vec![ring.to_vec()];
    if path.len() < 2 {
        return layers;
    }
    let rel: Vec<Vector3<f64>> = ring.iter().map(|p| p - path[0]).collect();
    let middle = mean(&rel);
    let radius = rel.iter().map(|r| (r - middle).norm()).sum::<f64>() / rel.len() as f64;
    let tangents = path_tangents(path, radius.max(1e-6));
    // The cut plane's normal, pointing along the path. A path that leaves the ring within
    // its plane does not say to which side at first: its whole course does.
    let mut facing = plane_normal_svd(&rel);
    let mut along = facing.dot(&tangents[0]);
    if along.abs() < 1e-9 {
        along = facing.dot(&(path[path.len() - 1] - path[0]));
    }
    if along < 0.0 {
        facing = -facing;
    }

    let mut rotation = Matrix3::identity();
    for (point, tangent) in path.iter().zip(&tangents).skip(1) {
        let Some(turn) = min_rotation(&facing, tangent) else {
            continue;
        };
        let turned = turn * rotation;
        let candidate: Vec<Point> = rel.iter().map(|r| point + turned * r).collect();
        let last = &layers[layers.len() - 1];
        let ahead = |direction: &Vector3<f64>| {
            candidate
                .iter()
                .zip(last)
                .map(|(c, l)| (c - l).dot(direction))
                .fold(f64::INFINITY, f64::min)
        };
        if ahead(&facing) <= 1e-6 || ahead(tangent) <= 1e-6 {
            continue;
        }
        layers.push(candidate);
        rotation = turned;
        facing = *tangent;
    }
    layers
}

/// Unit direction of the polyline `path` at each of its points, from the points `window`
/// behind and ahead of it along the path (clamped to its ends).
fn path_tangents(path: &[Point], window: f64) -> Vec<Vector3<f64>> {
    let s = arc_lengths(path).1;
    let total = s[s.len() - 1];
    if total < 1e-12 {
        return vec![Vector3::new(1.0, 0.0, 0.0); path.len()];
    }
    let at = |q: f64| {
        let q = q.clamp(0.0, total);
        let coordinate = |k: usize| {
            let values: Vec<f64> = path.iter().map(|p| p[k]).collect();
            interp(q, &s, &values)
        };
        Point::new(coordinate(0), coordinate(1), coordinate(2))
    };
    s.iter()
        .map(|&here| {
            let t = at(here + window) - at(here - window);
            t / t.norm().max(1e-12)
        })
        .collect()
}

/// Smallest rotation taking unit vector `a` to unit vector `b` (Rodrigues), or `None` when
/// `b` points (almost) opposite `a`.
fn min_rotation(a: &Vector3<f64>, b: &Vector3<f64>) -> Option<Matrix3<f64>> {
    let v = a.cross(b);
    let c = a.dot(b);
    if c < -1.0 + 1e-6 {
        return None;
    }
    let vx = Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0);
    Some(Matrix3::identity() + vx + vx * vx / (1.0 + c))
}

/// Distance along the unit `direction` from `origin` to the triangle, infinite where the ray
/// misses it (Moller-Trumbore).
fn ray_triangle_t(origin: &Point, direction: &Vector3<f64>, triangle: &[Point; 3]) -> f64 {
    let v0 = triangle[0];
    let e1 = triangle[1] - v0;
    let e2 = triangle[2] - v0;
    let p = direction.cross(&e2);
    let det = e1.dot(&p);
    if det.abs() <= 1e-12 {
        return f64::INFINITY;
    }
    let inv = 1.0 / det;
    let rel = origin - v0;
    let u = rel.dot(&p) * inv;
    let q = rel.cross(&e1);
    let v = q.dot(direction) * inv;
    let t = q.dot(&e2) * inv;
    let eps = 1e-9;
    if u >= -eps && v >= -eps && u + v <= 1.0 + eps && t >= -eps {
        t
    } else {
        f64::INFINITY
    }
}

/// Lowest and highest corner of the box around `points`.
fn bounds<'a>(points: impl IntoIterator<Item = &'a Point>) -> (Point, Point) {
    let mut lo = Point::repeat(f64::INFINITY);
    let mut hi = Point::repeat(f64::NEG_INFINITY);
    for p in points {
        lo = lo.inf(p);
        hi = hi.sup(p);
    }
    (lo, hi)
}

/// Whether the box `lo`-`hi` and the box around `points` share a place.
fn in_box(points: &[Point], lo: &Point, hi: &Point) -> bool {
    let (low, high) = bounds(points);
    (0..3).all(|k| high[k] >= lo[k] && low[k] <= hi[k])
}

fn triangles(mesh: &SurfaceMesh) -> Vec<[Point; 3]> {
    mesh.faces
        .iter()
        .map(|face| face.map(|v| mesh.vertices[v]))
        .collect()
}

/// Where the points of a ring first meet the wall on their way through the layers.
struct Imprint {
    /// Each point's imprint. A point that never meets the wall stays in the last layer.
    points: Vec<Point>,
    /// Whether it met the wall at all.
    hit: Vec<bool>,
    /// How far along its way through the layers it got there.
    reach: Vec<f64>,
}

/// Follow each ring point through `layers` (from [`sweep_ring`]) and find where it first
/// meets the `wall` surface.
fn imprint(layers: &Layers, wall: &SurfaceMesh) -> Imprint {
    let n = layers[0].len();
    let mut out = layers[layers.len() - 1].clone();
    let mut hit = vec![false; n];
    let mut travelled = vec![0.0; n];
    let mut reach: Vec<f64> = (0..n)
        .map(|j| layers.windows(2).map(|w| (w[1][j] - w[0][j]).norm()).sum())
        .collect();
    let triangles = triangles(wall);
    for pair in layers.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let todo: Vec<usize> = (0..n).filter(|&j| !hit[j]).collect();
        if todo.is_empty() {
            break;
        }
        // Only the triangles around this step.
        let (lo, hi) = bounds(todo.iter().flat_map(|&j| [&a[j], &b[j]]));
        let near: Vec<&[Point; 3]> = triangles
            .iter()
            .filter(|triangle| in_box(&triangle[..], &lo, &hi))
            .collect();
        for &j in &todo {
            let step = b[j] - a[j];
            let length = step.norm();
            if length > 1e-12 && !near.is_empty() {
                let direction = step / length;
                let dist = near
                    .iter()
                    .map(|triangle| ray_triangle_t(&a[j], &direction, triangle))
                    .fold(f64::INFINITY, f64::min);
                if dist <= length {
                    out[j] = a[j] + direction * dist;
                    hit[j] = true;
                    reach[j] = travelled[j] + dist;
                }
            }
            travelled[j] += length;
        }
    }
    Imprint {
        points: out,
        hit,
        reach,
    }
}

/// The leading `layers` every point of which is still on its way to its imprint (`reach`,
/// from [`imprint`]), by more than a quarter of the typical step between layers: the bridge's
/// rings. The first layer (the cut ring) is always kept.
fn layers_short_of_wall(layers: &Layers, reach: &[f64]) -> Layers {
    if layers.len() < 2 {
        return layers.clone();
    }
    let n = layers[0].len();
    let steps: Vec<Vec<f64>> = layers
        .windows(2)
        .map(|w| (0..n).map(|j| (w[1][j] - w[0][j]).norm()).collect())
        .collect();
    let mut typical: Vec<f64> = steps
        .iter()
        .map(|row| row.iter().sum::<f64>() / n as f64)
        .collect();
    typical.sort_by(f64::total_cmp);
    let half = typical.len() / 2;
    let median = if typical.len() % 2 == 1 {
        typical[half]
    } else {
        (typical[half - 1] + typical[half]) / 2.0
    };
    let gap = 0.25 * median;
    let mut travelled = vec![0.0; n];
    let mut end = 1;
    for row in &steps {
        for (so_far, step) in travelled.iter_mut().zip(row) {
            *so_far += step;
        }
        if !(0..n).all(|j| travelled[j] < reach[j] - gap) {
            break;
        }
        end += 1;
    }
    layers[..end].to_vec()
}

/// Whether the surfaces `a` and `b` cut through each other: an edge of one passes through a
/// triangle of the other (touching at an edge's end does not count).
fn meshes_cross(a: &SurfaceMesh, b: &SurfaceMesh) -> bool {
    if a.faces.is_empty() || b.faces.is_empty() {
        return false;
    }
    let used = |mesh: &SurfaceMesh| -> Vec<Point> {
        mesh.faces
            .iter()
            .flatten()
            .map(|&v| mesh.vertices[v])
            .collect()
    };
    let (a_lo, a_hi) = bounds(&used(a));
    let (b_lo, b_hi) = bounds(&used(b));
    let (lo, hi) = (a_lo.sup(&b_lo), a_hi.inf(&b_hi));
    if (0..3).any(|k| lo[k] > hi[k]) {
        return false;
    }
    edges_pierce(a, b, &lo, &hi) || edges_pierce(b, a, &lo, &hi)
}

/// Whether an edge of `a` passes through a triangle of `b`, looking only within the box
/// `lo`-`hi` both lie in.
fn edges_pierce(a: &SurfaceMesh, b: &SurfaceMesh, lo: &Point, hi: &Point) -> bool {
    let triangles: Vec<[Point; 3]> = triangles(b)
        .into_iter()
        .filter(|triangle| in_box(&triangle[..], lo, hi))
        .collect();
    if triangles.is_empty() {
        return false;
    }
    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for face in &a.faces {
        for k in 0..3 {
            let (v, w) = (face[k], face[(k + 1) % 3]);
            edges.insert((v.min(w), v.max(w)));
        }
    }
    edges.into_iter().any(|(v, w)| {
        let (from, to) = (a.vertices[v], a.vertices[w]);
        if !in_box(&[from, to], lo, hi) {
            return false;
        }
        let step = to - from;
        let length = step.norm();
        if length <= 1e-12 {
            return false;
        }
        let direction = step / length;
        triangles.iter().any(|triangle| {
            let t = ray_triangle_t(&from, &direction, triangle);
            t > 1e-6 * length && t < (1.0 - 1e-6) * length
        })
    })
}

/// Even-odd test of the point `xy` against the closed polygon `poly`.
fn in_polygon(xy: &Sa, poly: &[Sa]) -> bool {
    let (x, y) = (xy.x, xy.y);
    let mut crossings = 0;
    for (i, p1) in poly.iter().enumerate() {
        let p2 = &poly[(i + 1) % poly.len()];
        if (p1.y > y) != (p2.y > y) {
            let dy = if p2.y != p1.y { p2.y - p1.y } else { 1e-12 };
            let x_at = p1.x + (y - p1.y) * (p2.x - p1.x) / dy;
            if x < x_at {
                crossings += 1;
            }
        }
    }
    crossings % 2 == 1
}

/// Signed area (twice) of the closed polygon `xy`, positive anticlockwise.
fn area_2d(xy: &[Sa]) -> f64 {
    let n = xy.len();
    let forward: f64 = (0..n).map(|i| xy[i].x * xy[(i + 1) % n].y).sum();
    let backward: f64 = (0..n).map(|i| xy[i].y * xy[(i + 1) % n].x).sum();
    forward - backward
}

fn highest(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(f64::NEG_INFINITY, f64::max)
}

/// -1, 0 or 1, as `numpy.sign`.
fn sign(value: f64) -> i8 {
    if value > 0.0 {
        1
    } else if value < 0.0 {
        -1
    } else {
        0
    }
}

/// `numpy.interp(x, xp, fp, period=period)`: `fp` goes on round the period.
fn interp_periodic(x: f64, xp: &[f64], fp: &[f64], period: f64) -> f64 {
    let mut pairs: Vec<(f64, f64)> = xp
        .iter()
        .zip(fp)
        .map(|(&angle, &value)| (angle.rem_euclid(period), value))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = pairs.len();
    let mut angles = Vec::with_capacity(n + 2);
    let mut values = Vec::with_capacity(n + 2);
    angles.push(pairs[n - 1].0 - period);
    values.push(pairs[n - 1].1);
    for (angle, value) in &pairs {
        angles.push(*angle);
        values.push(*value);
    }
    angles.push(pairs[0].0 + period);
    values.push(pairs[0].1);
    interp(x.rem_euclid(period), &angles, &values)
}

/// A hole outline on the intravascular wall, around the side facing a branch.
///
/// A point on the wall is given as `(s, a)`: arc length along the lumen axis, and arc length
/// around it from the side facing the branch, measured on a circle of the lumen's radius at
/// the branch. The outline is built from points on (or, where a wide branch misses the wall,
/// outside) the wall, each placed on the wall in the direction it lies from the axis. Its arc
/// is narrowed towards the branch side to at most a fraction of the circumference, and an
/// end running past an end of the lumen is moved in, clear of its rings there (see
/// [`Footprint::fit_between_ends`]).
struct Footprint<'a> {
    lumen: &'a Lumen,
    /// The two in-plane axes of each frame: towards the branch, and across.
    d: Vec<Vector3<f64>>,
    e: Vec<Vector3<f64>>,
    radius: f64,
    /// Share of its width the outline was narrowed to.
    narrowed: f64,
    /// How far (mm) each end that met the wall past the lumen's end was moved in.
    moved_in: Vec<(&'static str, f64)>,
    /// The end the outline cannot be fitted at, and by how far it runs past it.
    overrun: Option<(&'static str, f64)>,
    outline: Vec<Sa>,
    /// Outline points still where their point met the wall.
    kept: Vec<bool>,
    /// Angle and radius of the contour points of the frames asked for, by angle.
    ring_angles: RefCell<HashMap<usize, AnglesAndRadii>>,
}

/// The angles of a frame's contour points about its axis, ascending, and their radii.
type AnglesAndRadii = (Vec<f64>, Vec<f64>);

/// The order of a rim, its new positions in that order and the rim index of each outline
/// point (see [`Footprint::anchor`]).
type Anchored = (Vec<usize>, Vec<Point>, Vec<usize>);

impl<'a> Footprint<'a> {
    /// The outline of `points`, around the side `towards` lies on. `hit` says which points
    /// met the wall.
    fn new(
        lumen: &'a Lumen,
        points: &[Point],
        towards: &Point,
        max_fraction: f64,
        hit: &[bool],
    ) -> Self {
        let frame = lumen.nearest_frame(&mean(points));
        let (d, e) = lumen.basis(&(towards - lumen.centroids[frame]));
        let mut footprint = Self {
            lumen,
            d,
            e,
            radius: lumen.radii[frame],
            narrowed: 1.0,
            moved_in: Vec::new(),
            overrun: None,
            outline: Vec::new(),
            kept: Vec::new(),
            ring_angles: RefCell::new(HashMap::new()),
        };
        let sa: Vec<Sa> = points
            .iter()
            .map(|p| footprint.wall_coords(p, lumen.nearest_frame(p)))
            .collect();
        let limit = std::f64::consts::PI * max_fraction * footprint.radius;
        let widest = highest(sa.iter().map(|p| p.y.abs()));
        if widest > 0.0 {
            footprint.narrowed = (limit / widest).min(1.0);
        }
        let along: Vec<f64> = sa.iter().map(|p| p.x).collect();
        let s = footprint.fit_between_ends(&along, hit);
        footprint.kept = s
            .iter()
            .zip(&along)
            .map(|(moved, was)| footprint.narrowed == 1.0 && moved == was)
            .collect();
        footprint.outline = s
            .iter()
            .zip(&sa)
            .map(|(&s, p)| Sa::new(s, p.y * footprint.narrowed))
            .collect();
        footprint
    }

    /// Outline positions `s` along the lumen, kept clear of its ends.
    ///
    /// Past an end (see [`Lumen::hole_span`]), points that missed the wall (not `hit`: they
    /// have no imprint, only the place the sweep ended) are brought in to the furthest point
    /// that met it, and what still runs past is squeezed towards the outline's middle until
    /// it fits. The other side stays as it is.
    ///
    /// Sets `moved_in`, and `overrun` when the outline cannot be fitted: its middle lies past
    /// the end, or its part on that side would be squeezed to less than [`MIN_END_SQUEEZE`]
    /// of its length.
    fn fit_between_ends(&mut self, s: &[f64], hit: &[bool]) -> Vec<f64> {
        let (lo, hi) = self.lumen.hole_span(END_RINGS);
        let core: Vec<f64> = if hit.iter().any(|&h| h) {
            s.iter()
                .zip(hit)
                .filter(|(_, &h)| h)
                .map(|(&s, _)| s)
                .collect()
        } else {
            s.to_vec()
        };
        let middle = 0.5
            * (core.iter().copied().fold(f64::INFINITY, f64::min) + highest(core.iter().copied()));
        let mut out = s.to_vec();
        let mut moved = Vec::new();
        for (end, bound, sign) in [("proximal", lo, -1.0), ("distal", hi, 1.0)] {
            if highest(s.iter().map(|&s| sign * (s - bound))) < 0.0 {
                continue;
            }
            let past = highest(core.iter().map(|&c| sign * (c - bound)));
            let room = sign * (bound - middle) - END_CLEARANCE;
            let reach = highest(core.iter().map(|&c| sign * (c - middle)));
            if room <= 0.0 || room < MIN_END_SQUEEZE * reach {
                self.overrun = Some((end, past.max(0.0)));
                return s.to_vec();
            }
            for (moved_to, &was) in out.iter_mut().zip(s) {
                if sign * (was - middle) > 0.0 {
                    let off = (sign * (was - middle)).min(reach);
                    *moved_to = middle + sign * off * (room / reach).min(1.0);
                }
            }
            if past > -END_CLEARANCE {
                moved.push((end, past + END_CLEARANCE));
            }
        }
        self.moved_in = moved;
        out
    }

    /// `(s, a)` of a wall point on the ring of `frame`.
    fn wall_coords(&self, point: &Point, frame: usize) -> Sa {
        let lumen = self.lumen;
        let q = point - lumen.centroids[frame];
        let s = lumen.arclength[frame] + q.dot(&lumen.tangents[frame]);
        let theta = q.dot(&self.e[frame]).atan2(q.dot(&self.d[frame]));
        Sa::new(s, theta * self.radius)
    }

    fn contains(&self, sa: &Sa) -> bool {
        in_polygon(sa, &self.outline)
    }

    /// The point of the contour of `frame` at the angle `theta` from the branch side.
    fn wall_point(&self, frame: usize, theta: f64) -> Point {
        let mut cache = self.ring_angles.borrow_mut();
        let (angles, radii) = cache.entry(frame).or_insert_with(|| {
            let ring = &self.lumen.rings[frame];
            let mut by_angle: Vec<(f64, f64)> = ring
                .iter()
                .map(|p| (p.dot(&self.e[frame]).atan2(p.dot(&self.d[frame])), p.norm()))
                .collect();
            by_angle.sort_by(|a, b| a.0.total_cmp(&b.0));
            by_angle.into_iter().unzip()
        });
        let r = interp_periodic(theta, angles, radii, std::f64::consts::TAU);
        self.lumen.centroids[frame]
            + (self.d[frame] * theta.cos() + self.e[frame] * theta.sin()) * r
    }

    /// 3D wall point at `(s, a)`, interpolated between the two frames around it.
    fn to_wall(&self, sa: &Sa) -> Point {
        let arclength = &self.lumen.arclength;
        let index: Vec<f64> = (0..arclength.len()).map(|i| i as f64).collect();
        let k = interp(sa.x, arclength, &index);
        let k0 = (k.floor().max(0.0) as usize).min(arclength.len() - 2);
        let f = k - k0 as f64;
        let theta = sa.y / self.radius;
        self.wall_point(k0, theta) * (1.0 - f) + self.wall_point(k0 + 1, theta) * f
    }

    /// Lay the hole's rim, `rim` (ordered wall points, each on its frame), onto the outline.
    ///
    /// Outline point `j` gets one rim vertex of its own, placed exactly at `anchors[j]`; the
    /// rim vertices between two of those are spread evenly along the outline between them.
    /// The rim keeps its order: it is turned to run the same way as the outline and started
    /// at the vertex nearest outline point 0.
    ///
    /// Returns the order of `rim` that does that, the new rim positions in that order and
    /// the rim index of each outline point, or why the rim cannot hold the outline.
    fn anchor(
        &self,
        rim: &[Point],
        frames: &[usize],
        anchors: &[Point],
    ) -> Result<Anchored, String> {
        let (n, m) = (self.outline.len(), rim.len());
        if m < n {
            return Err(format!(
                "the hole's rim has {m} points, fewer than the {n} of the branch ring; lower \
                 max_ring_spacing_mm"
            ));
        }
        let sa: Vec<Sa> = rim
            .iter()
            .zip(frames)
            .map(|(p, &frame)| self.wall_coords(p, frame))
            .collect();
        let mut order: Vec<usize> = (0..m).collect();
        if sign(area_2d(&sa)) != sign(area_2d(&self.outline)) {
            order.reverse();
        }
        let mut closed = self.outline.clone();
        closed.push(self.outline[0]);
        let mut along = vec![0.0];
        for pair in closed.windows(2) {
            along.push(along[along.len() - 1] + (pair[1] - pair[0]).norm());
        }
        let total = along[n];
        let mut param: Vec<f64> = order
            .iter()
            .map(|&i| polyline_param(&sa[i], &closed, &along))
            .collect();
        // Start at the vertex nearest outline point 0.
        let mut start = 0;
        let mut smallest = f64::INFINITY;
        for (i, &p) in param.iter().enumerate() {
            let gap = p.min(total - p);
            if gap < smallest {
                smallest = gap;
                start = i;
            }
        }
        order.rotate_left(start);
        param.rotate_left(start);
        for p in &mut param {
            *p = p.rem_euclid(total);
        }
        param[0] = 0.0;
        let mut at = vec![0usize; n];
        for j in 1..n {
            let mut nearest = 0;
            for (i, &p) in param.iter().enumerate() {
                if (p - along[j]).abs() < (param[nearest] - along[j]).abs() {
                    nearest = i;
                }
            }
            at[j] = nearest.max(at[j - 1] + 1).min(m - (n - j));
        }
        let mut laid = Vec::with_capacity(m);
        for j in 0..n {
            let end = if j + 1 < n { at[j + 1] } else { m };
            let count = end - at[j];
            for step in 0..count {
                let f = step as f64 / count as f64;
                laid.push(self.to_wall(&(closed[j] * (1.0 - f) + closed[j + 1] * f)));
            }
        }
        for (j, &i) in at.iter().enumerate() {
            laid[i] = anchors[j];
        }
        Ok((order, laid, at))
    }
}

/// Arc length along the polyline `closed` (cumulative lengths `along`) of the nearest point
/// to `point`.
fn polyline_param(point: &Sa, closed: &[Sa], along: &[f64]) -> f64 {
    let mut nearest = f64::INFINITY;
    let mut param = 0.0;
    for (k, pair) in closed.windows(2).enumerate() {
        let d = pair[1] - pair[0];
        let dd = d.norm_squared().max(1e-24);
        let rel = point - pair[0];
        let t = (rel.dot(&d) / dd).clamp(0.0, 1.0);
        let dist = (rel - d * t).norm();
        if dist < nearest {
            nearest = dist;
            param = along[k] + t * dd.sqrt();
        }
    }
    param
}

/// Insert vertices along the hole's `rim` until it has `n` (see [`densify_boundary`]), added
/// to `state`.
///
/// Returns the faces and the rim, in order. An added vertex lies on the frame of the nearest
/// rim vertex.
fn densify_rim(
    state: &mut WallState,
    faces: Vec<[usize; 3]>,
    rim: &[usize],
    n: usize,
    report: &mut dyn Report,
) -> (Vec<[usize; 3]>, Vec<usize>) {
    let old = state.vertices.len();
    let mut mesh = SurfaceMesh {
        vertices: std::mem::take(&mut state.vertices),
        faces,
    };
    let rim_pts: Vec<Point> = rim.iter().map(|&v| mesh.vertices[v]).collect();
    let ring = densify_boundary(&mut mesh, &rim_pts, n, report);
    for added in &mesh.vertices[old..] {
        let mut nearest = 0;
        for (i, p) in rim_pts.iter().enumerate() {
            if (p - added).norm_squared() < (rim_pts[nearest] - added).norm_squared() {
                nearest = i;
            }
        }
        state.owner.push(None);
        state.frame.push(state.frame[rim[nearest]]);
    }
    let lookup = VertexLookup::new(&mesh);
    let dense_rim = ring
        .iter()
        .filter_map(|p| lookup.vertex((p.x, p.y, p.z)))
        .collect();
    state.vertices = mesh.vertices;
    (mesh.faces, dense_rim)
}

/// Remove the intravascular wall inside `footprint`.
///
/// Returns the remaining faces, the removed vertices and the hole's rim, or why there is no
/// hole. Neither the hole nor its rim may reach a vertex an earlier hole owns (its hole, rim
/// or the band around the rim), so two holes keep at least one vertex between their rims.
#[allow(clippy::type_complexity)]
fn cut_footprint(
    state: &WallState,
    footprint: &Footprint,
    report: &mut dyn Report,
) -> Result<(Vec<[usize; 3]>, Vec<usize>, Vec<usize>), String> {
    let mut hole: BTreeSet<usize> = (0..state.vertices.len())
        .filter(|&v| footprint.contains(&footprint.wall_coords(&state.vertices[v], state.frame[v])))
        .collect();
    if hole.is_empty() {
        return Err("its footprint covers no intravascular vertex".to_string());
    }
    let last = footprint.lumen.centroids.len() - 1;
    if hole
        .iter()
        .any(|&v| state.frame[v] <= 1 || state.frame[v] + 1 >= last)
    {
        return Err("its footprint reaches the end of the intravascular segment".to_string());
    }

    // Before the rim: a hole inside an earlier one has no rim of its own.
    let overlaps = |owner: usize| format!("{OVERLAPS}{}", state.names[owner]);
    if let Some(owner) = hole.iter().find_map(|&v| state.owner[v]) {
        return Err(overlaps(owner));
    }

    let in_hole = |face: &[usize; 3], hole: &BTreeSet<usize>| face.iter().any(|v| hole.contains(v));
    let mut seeds = BTreeSet::new();
    let mut kept = Vec::with_capacity(state.faces.len());
    for face in &state.faces {
        if in_hole(face, &hole) {
            seeds.extend(face.iter().filter(|v| !hole.contains(v)));
        } else {
            kept.push(*face);
        }
    }
    let settings = CleanSettings {
        despike_cos: RIM_SPIKE_COS,
        ..CleanSettings::new(Some(1))
    };
    let (extra, rings) = clean_open_boundary(&kept, &state.vertices, &seeds, &settings, report);
    if !extra.is_empty() {
        if extra
            .iter()
            .any(|&v| state.frame[v] == 0 || state.frame[v] == last)
        {
            return Err(RIM_INTO_END.to_string());
        }
        kept.retain(|face| !in_hole(face, &extra));
        hole.extend(extra);
    }
    let Some(rim) = rings.into_iter().next() else {
        return Err("the hole has no clean rim".to_string());
    };
    if let Some(owner) = hole.iter().chain(&rim).find_map(|&v| state.owner[v]) {
        return Err(overlaps(owner));
    }
    Ok((kept, hole.into_iter().collect(), rim))
}

/// Triangle strip between the branch's cut `ring` and the hole's `rim`, with `ring[j]` joined
/// to `rim[at[j]]`.
///
/// Between two such pairs, the first half of the rim vertices fan to `ring[j]`, the second
/// half to `ring[j + 1]`, so nothing twists. The winding matches that of the stitch between
/// two rings.
fn anchored_bridge(ring: &[Point], rim: &[Point], at: &[usize]) -> SurfaceMesh {
    SurfaceMesh {
        vertices: ring.iter().chain(rim).copied().collect(),
        faces: anchored_faces(ring.len(), rim.len(), at),
    }
}

/// The faces of [`anchored_bridge`] for a ring of `n` points followed by a rim of `m`.
fn anchored_faces(n: usize, m: usize, at: &[usize]) -> Vec<[usize; 3]> {
    let mut faces = Vec::new();
    for j in 0..n {
        let (b0, b1) = (j, (j + 1) % n);
        let end = if j + 1 < n { at[j + 1] } else { m };
        let run: Vec<usize> = (at[j]..=end).map(|k| n + k % m).collect();
        let mid = (run.len().max(1) - 1) / 2;
        for t in 0..mid {
            faces.push([b0, run[t + 1], run[t]]);
        }
        if let Some(&across) = run.get(mid) {
            faces.push([b0, b1, across]);
        }
        for t in mid..run.len().saturating_sub(1) {
            faces.push([b1, run[t + 1], run[t]]);
        }
    }
    faces
}

/// The faces of a strip between two rings of `n` points, point `j` joined to point `j`.
fn one_to_one_faces(n: usize) -> Vec<[usize; 3]> {
    let at: Vec<usize> = (0..n).collect();
    anchored_faces(n, n, &at)
}

/// The bridge from the cut ring (`layers[0]`) to the hole's `rim`: a strip between each two
/// consecutive `layers`, point `j` joined to point `j`, then [`anchored_bridge`] from the
/// last layer to the rim.
fn layered_bridge(layers: &Layers, rim: &[Point], at: &[usize]) -> SurfaceMesh {
    let (k, n) = (layers.len(), layers[0].len());
    let one_to_one = one_to_one_faces(n);
    let mut faces = Vec::new();
    for i in 0..k - 1 {
        faces.extend(one_to_one.iter().map(|face| face.map(|v| v + i * n)));
    }
    faces.extend(
        anchored_faces(n, rim.len(), at)
            .into_iter()
            .map(|face| face.map(|v| v + (k - 1) * n)),
    );
    SurfaceMesh {
        vertices: layers.iter().flatten().chain(rim).copied().collect(),
        faces,
    }
}

/// The tube through `layers`, point `j` joined to point `j` (nothing for a single layer).
fn ring_strips(layers: &Layers) -> Option<SurfaceMesh> {
    let (k, n) = (layers.len(), layers[0].len());
    if k < 2 {
        return None;
    }
    let one_to_one = one_to_one_faces(n);
    Some(SurfaceMesh {
        vertices: layers.iter().flatten().copied().collect(),
        faces: (0..k - 1)
            .flat_map(|i| one_to_one.iter().map(move |face| face.map(|v| v + i * n)))
            .collect(),
    })
}

/// The bridge from `ring` to the wall along `path` (which starts at the ring's centre), what
/// to say about it and the hole it ends in, or why not. `state` is not changed but for
/// vertices added to a rim.
fn hole_for_ring(
    ctx: &Context,
    state: &mut WallState,
    name: &str,
    hint: &str,
    ring: &[Point],
    path: &[Point],
    report: &mut dyn Report,
) -> Result<(SurfaceMesh, Vec<String>, Hole), String> {
    let lumen = ctx.lumen;
    let max_fraction = ctx.settings.max_hole_fraction;
    // The cut rim, carried back along the branch centerline to its first point (one layer
    // per centerline point, each turned to face along the centerline), leaves its imprint on
    // the wall where each point first meets it. The layers short of the wall become the
    // bridge's rings.
    let layers = sweep_ring(ring, path);
    let imprint = imprint(&layers, &ctx.wall);
    let layers = layers_short_of_wall(&layers, &imprint.reach);
    let mut notes = Vec::new();
    let hit = &imprint.hit;
    let missed = hit.iter().filter(|&&h| !h).count();
    if missed > 0 {
        notes.push(format!(
            "{name}: {missed} of {} ring points miss the intravascular wall (branch wider than \
             the vessel)",
            hit.len()
        ));
    }
    let footprint = Footprint::new(lumen, &imprint.points, &mean(ring), max_fraction, hit);
    if let Some((end, past)) = footprint.overrun {
        return Err(format!(
            "its footprint runs {past:.1} mm past the {end} end of the intravascular segment, \
             too far to move the hole in; {hint} (a contour further out often leaves a shorter \
             footprint)"
        ));
    }
    let (mut new_faces, hole, mut rim) = cut_footprint(state, &footprint, report)?;
    if footprint.narrowed < 1.0 {
        notes.push(format!(
            "{name}: narrowed the hole to {:.0}% of its width ({:.0}% of the intravascular \
             circumference)",
            footprint.narrowed * 100.0,
            max_fraction * 100.0
        ));
    }
    for (end, mm) in &footprint.moved_in {
        notes.push(format!(
            "{name}: its footprint ran {mm:.1} mm past the {end} end of the intravascular \
             segment, moved that end of the hole in"
        ));
    }
    if rim.len() < footprint.outline.len() {
        // A small branch on a coarse wall: one rim vertex per ring point.
        (new_faces, rim) = densify_rim(state, new_faces, &rim, footprint.outline.len(), report);
    }
    // Each ring point's imprint becomes a rim vertex (where narrowing or shortening moved
    // the outline, the outline's point does).
    let anchors: Vec<Point> = (0..footprint.outline.len())
        .map(|j| {
            if hit[j] && footprint.kept[j] {
                imprint.points[j]
            } else {
                footprint.to_wall(&footprint.outline[j])
            }
        })
        .collect();
    let rim_pts: Vec<Point> = rim.iter().map(|&v| state.vertices[v]).collect();
    let rim_frames: Vec<usize> = rim.iter().map(|&v| state.frame[v]).collect();
    let (order, rim_pts, at) = footprint.anchor(&rim_pts, &rim_frames, &anchors)?;
    let bridge = layered_bridge(&layers, &rim_pts, &at);
    let hole = Hole {
        faces: new_faces,
        removed: hole,
        rim: order.into_iter().map(|i| rim[i]).collect(),
        rim_pts,
    };
    Ok((bridge, notes, hole))
}

// ---------------------------------------------------------------------------
// Two branches on one trunk
// ---------------------------------------------------------------------------

/// Where two branches run into one, see [`trunk`].
struct Trunk {
    /// Each branch's rings, from its cut to where the two meet.
    tubes: [Layers; 2],
    /// Each branch's strip from its last ring to its half of the trunk ring.
    pants: [SurfaceMesh; 2],
    /// The ring around both, and the way from its centre to the wall.
    ring: Vec<Point>,
    path: Vec<Point>,
}

/// The centre of `ring`, then the points of `path` after the one nearest it.
fn path_ahead(path: &[Point], ring: &[Point]) -> Vec<Point> {
    let centre = mean(ring);
    let mut nearest = 0;
    for (i, p) in path.iter().enumerate() {
        if (p - centre).norm() < (path[nearest] - centre).norm() {
            nearest = i;
        }
    }
    let mut ahead = vec![centre];
    ahead.extend(path.iter().skip(nearest + 1));
    ahead
}

/// `n` points evenly along the polyline `line`, ends included.
fn resampled<const D: usize>(
    line: &[nalgebra::SVector<f64, D>],
    n: usize,
) -> Vec<nalgebra::SVector<f64, D>> {
    let mut s = vec![0.0];
    for pair in line.windows(2) {
        s.push(s[s.len() - 1] + (pair[1] - pair[0]).norm());
    }
    let coordinates: Vec<Vec<f64>> = (0..D)
        .map(|k| line.iter().map(|p| p[k]).collect())
        .collect();
    linspace(s[s.len() - 1], n, true)
        .into_iter()
        .map(|q| nalgebra::SVector::<f64, D>::from_fn(|k, _| interp(q, &s, &coordinates[k])))
        .collect()
}

/// The corners of the convex hull of `points`, anticlockwise. `None` for points that span no
/// area.
fn convex_hull(points: &[Sa]) -> Option<Vec<Sa>> {
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    sorted.dedup();
    if sorted.len() < 3 {
        return None;
    }
    let turn = |o: &Sa, a: &Sa, b: &Sa| (a - o).perp(&(b - o));
    let half = |points: &mut dyn Iterator<Item = &Sa>| {
        let mut chain: Vec<Sa> = Vec::new();
        for p in points {
            while chain.len() >= 2
                && turn(&chain[chain.len() - 2], &chain[chain.len() - 1], p) <= 0.0
            {
                chain.pop();
            }
            chain.push(*p);
        }
        chain.pop();
        chain
    };
    let mut hull = half(&mut sorted.iter());
    hull.extend(half(&mut sorted.iter().rev()));
    (hull.len() >= 3 && area_2d(&hull) > 0.0).then_some(hull)
}

/// Run the two `tubes` (each a branch's rings on its way to the wall along its path) into
/// one trunk ring.
///
/// The tubes are shortened from the wall's side until they do not cross and the trunk ring,
/// a step ahead of their last rings, lies outside the lumen.
fn trunk(lumen: &Lumen, mut tubes: [Layers; 2], paths: &[Vec<Point>; 2]) -> Result<Trunk, String> {
    loop {
        let strips = [ring_strips(&tubes[0]), ring_strips(&tubes[1])];
        let crossing = match &strips {
            [Some(a), Some(b)] => meshes_cross(a, b),
            _ => false,
        };
        if !crossing {
            let made = trunk_ring(&tubes, paths)?;
            if made.ring.iter().all(|p| lumen.outside_by(p) > 0.0) {
                return Ok(made);
            }
        }
        if tubes.iter().all(|tube| tube.len() < 2) {
            return Err(
                "the two branches meet inside the intravascular lumen; choose contours further \
                 out with cut_slices"
                    .to_string(),
            );
        }
        for tube in &mut tubes {
            if tube.len() > 1 {
                tube.pop();
            }
        }
    }
}

/// The trunk ring a step ahead of the last rings of the two `tubes`: the hull around both,
/// seen along their common direction. A seam across it, between the two, closes each half
/// into a loop for that branch's strip.
fn trunk_ring(tubes: &[Layers; 2], paths: &[Vec<Point>; 2]) -> Result<Trunk, String> {
    let ends: [&Vec<Point>; 2] = [&tubes[0][tubes[0].len() - 1], &tubes[1][tubes[1].len() - 1]];
    let ahead = [
        path_ahead(&paths[0], ends[0]),
        path_ahead(&paths[1], ends[1]),
    ];
    if ahead.iter().any(|a| a.len() < 2) {
        return Err("a branch has no centerline left towards the wall".to_string());
    }
    let mut t: Vector3<f64> = Vector3::zeros();
    for a in &ahead {
        let heading = a[1] - a[0];
        t += heading / heading.norm().max(1e-12);
    }
    if t.norm() < 1e-6 {
        return Err("the two branches run against each other".to_string());
    }
    let t = t / t.norm();
    let other = if t.x.abs() < 0.9 {
        Vector3::new(1.0, 0.0, 0.0)
    } else {
        Vector3::new(0.0, 1.0, 0.0)
    };
    let e1 = t.cross(&other);
    let e1 = e1 / e1.norm();
    let e2 = t.cross(&e1);
    let centres = [mean(ends[0]), mean(ends[1])];
    let origin = (centres[0] + centres[1]) * 0.5;
    let flat = |points: &[Point]| -> Vec<Sa> {
        points
            .iter()
            .map(|p| Sa::new((p - origin).dot(&e1), (p - origin).dot(&e2)))
            .collect()
    };
    let middle_of = |points: &[Sa]| points.iter().sum::<Sa>() / points.len() as f64;

    let flats = [flat(ends[0]), flat(ends[1])];
    let both: Vec<Sa> = flats.iter().flatten().copied().collect();
    let no_trunk = || "the two cut rings do not span a trunk".to_string();
    let hull = convex_hull(&both).ok_or_else(no_trunk)?;
    let mids = [middle_of(&flats[0]), middle_of(&flats[1])];
    let across = mids[1] - mids[0];
    if across.norm() < 1e-6 {
        return Err("the two branches lie on top of each other".to_string());
    }
    let across = across / across.norm();
    let middle = (mids[0] + mids[1]) * 0.5;
    // Where the line between the two leaves the hull.
    let h = hull.len();
    let side: Vec<f64> = hull.iter().map(|p| (p - middle).dot(&across)).collect();
    let ends_at: Vec<usize> = (0..h)
        .filter(|&i| (side[i] < 0.0) != (side[(i + 1) % h] < 0.0))
        .collect();
    let &[i, j] = &ends_at[..] else {
        return Err(no_trunk());
    };
    let crossing = |i: usize| {
        let (a, b) = (hull[i], hull[(i + 1) % h]);
        let f = side[i] / (side[i] - side[(i + 1) % h]);
        a + (b - a) * f
    };
    // Along the hull from its crossing after vertex i to the one after j.
    let arc = |i: usize, j: usize| {
        let mut points = vec![crossing(i)];
        let mut k = (i + 1) % h;
        loop {
            points.push(hull[k]);
            if k == j {
                break;
            }
            k = (k + 1) % h;
        }
        points.push(crossing(j));
        points
    };
    let mut arcs = [arc(i, j), arc(j, i)];
    let leaning = arcs[0]
        .iter()
        .map(|p| (p - middle).dot(&across))
        .sum::<f64>();
    if leaning / arcs[0].len() as f64 > 0.0 {
        arcs.swap(0, 1);
    }
    let counts = [ends[0].len(), ends[1].len()];
    let half = |k: usize| {
        let mut points = resampled(&arcs[k], counts[k] + 1);
        points.pop();
        points
    };
    let halves = [half(0), half(1)];
    let ring_flat: Vec<Sa> = halves.iter().flatten().copied().collect();
    let r = ring_flat.len();
    let spacing = (0..r)
        .map(|k| (ring_flat[(k + 1) % r] - ring_flat[k]).norm())
        .sum::<f64>()
        / r as f64;
    let (p, q) = (halves[0][0], halves[1][0]);
    let n_seam =
        (((q - p).norm() / spacing.max(1e-9)).round_ties_even() as i64 - 1).max(1) as usize;
    let along: Vec<f64> = (1..=n_seam)
        .map(|k| k as f64 / (n_seam + 1) as f64)
        .collect();
    let seam_flat: Vec<Sa> = along.iter().map(|&f| p + (q - p) * f).collect();

    let spread = |k: usize| {
        flats[k].iter().map(|f| (f - mids[k]).norm()).sum::<f64>() / flats[k].len() as f64
    };
    let radius = (spread(0) + spread(1)) / 2.0;
    let step = 0.5 * radius;
    let front = highest(
        ends.iter()
            .flat_map(|e| e.iter())
            .map(|p| (p - origin).dot(&t)),
    );
    let base = origin + t * (front + step);
    let lifted = |point: &Sa, back: f64| base + e1 * point.x + e2 * point.y - t * back;

    let ring: Vec<Point> = ring_flat.iter().map(|point| lifted(point, 0.0)).collect();
    // The seam rises towards the branches: their carina.
    let seam: Vec<Point> = seam_flat
        .iter()
        .zip(&along)
        .map(|(point, f)| lifted(point, step * (std::f64::consts::PI * f).sin()))
        .collect();
    let n0 = counts[0];
    let first: Vec<Point> = ring[..=n0]
        .iter()
        .chain(seam.iter().rev())
        .copied()
        .collect();
    let second: Vec<Point> = ring[n0..]
        .iter()
        .chain(&ring[..1])
        .chain(&seam)
        .copied()
        .collect();
    let pants = [
        strip_to_loop(ends[0], first, &flat),
        strip_to_loop(ends[1], second, &flat),
    ];

    let centre = mean(&ring);
    let ways = [resampled(&ahead[0], 12), resampled(&ahead[1], 12)];
    let mut path = vec![centre];
    path.extend(
        ways[0]
            .iter()
            .zip(&ways[1])
            .map(|(a, b)| (a + b) * 0.5)
            .filter(|way| (way - centre).dot(&t) > 0.5 * step),
    );
    if path.len() < 2 {
        return Err("the common trunk has no way left to the wall".to_string());
    }
    Ok(Trunk {
        tubes: tubes.clone(),
        pants,
        ring,
        path,
    })
}

/// Strip from `ring` to the closed `loop_pts` ahead of it, both seen in the plane `flat`
/// maps to: the loop is taken the way the ring runs, from the point nearest the ring's
/// first, and the two are paired by their share of the way round.
fn strip_to_loop(
    ring: &[Point],
    mut loop_pts: Vec<Point>,
    flat: &dyn Fn(&[Point]) -> Vec<Sa>,
) -> SurfaceMesh {
    let ring_flat = flat(ring);
    let mut loop_flat = flat(&loop_pts);
    if sign(area_2d(&ring_flat)) != sign(area_2d(&loop_flat)) {
        loop_pts.reverse();
        loop_flat.reverse();
    }
    let mut start = 0;
    for (i, p) in loop_flat.iter().enumerate() {
        if (p - ring_flat[0]).norm() < (loop_flat[start] - ring_flat[0]).norm() {
            start = i;
        }
    }
    loop_pts.rotate_left(start);
    let n = ring.len();
    let steps: Vec<f64> = (0..n)
        .map(|k| (ring[(k + 1) % n] - ring[k]).norm())
        .collect();
    // As numpy sums them up: one after the other.
    let mut cumulative = Vec::with_capacity(n);
    let mut total = 0.0;
    for step in &steps {
        cumulative.push(total);
        total += step;
    }
    let at: Vec<usize> = cumulative
        .iter()
        .map(|so_far| ((so_far / total * loop_pts.len() as f64) as usize).min(loop_pts.len() - 1))
        .collect();
    anchored_bridge(ring, &loop_pts, &at)
}

// ---------------------------------------------------------------------------
// Joining
// ---------------------------------------------------------------------------

/// The branch of `done` whose hole `reason` says is in the way.
fn overlapped<'a>(reason: &str, done: &'a [Joined]) -> Option<&'a Joined> {
    let at = reason.find(OVERLAPS)?;
    let name = reason[at + OVERLAPS.len()..].trim_end_matches(')');
    done.iter().find(|j| j.name == name)
}

/// The contours a branch is tried at: the chosen one, or the first ones from the parent
/// outwards.
fn candidates(ctx: &Context, key: BranchKey, n_contours: usize) -> (Option<i64>, Vec<usize>) {
    match ctx.settings.cut_slices.get(&key) {
        Some(&chosen) => (Some(chosen), vec![chosen.max(0) as usize]),
        None => (None, (0..n_contours.min(MAX_AUTO_CONTOURS)).collect()),
    }
}

/// Join every branch `piece` starts with. Returns the new wall state and the joined
/// branches, or why one could not be joined and which.
///
/// Two branches whose holes overlap (a double branch on one trunk) are tried again as a
/// pair, see [`join_pair`].
#[allow(clippy::type_complexity)]
fn join_piece(
    ctx: &Context,
    state: &WallState,
    faces: &[[usize; 3]],
    piece: &[usize],
    roots: &[BranchKey],
    joined: &[Joined],
    report: &mut dyn Report,
) -> Result<(WallState, Vec<Joined>), (String, BranchKey)> {
    let mut pair: Option<(Joined, BranchKey)> = None;
    'again: loop {
        let mut trial = state.clone();
        let mut done: Vec<Joined> = Vec::new();
        for &key in roots {
            if pair.as_ref().is_some_and(|(_, second)| *second == key) {
                continue;
            }
            let others: Vec<&Joined> = joined.iter().chain(&done).collect();
            if let Some((first, second)) = pair.as_ref().filter(|(first, _)| first.key == key) {
                match join_pair(
                    ctx, &mut trial, faces, piece, first, *second, &others, report,
                ) {
                    Ok(both) => done.extend(both),
                    Err(both) => {
                        let reason = format!(
                            "its hole would overlap that of {}, which leaves the same loose \
                             piece, and the two could not be joined on a common trunk ({both})",
                            branch_name(*second)
                        );
                        return Err((reason, key));
                    }
                }
                continue;
            }
            match join_branch(ctx, &mut trial, faces, piece, key, &others, report) {
                Ok(out) => done.push(out),
                Err(out) => {
                    let first = if pair.is_none() {
                        overlapped(&out, &done)
                    } else {
                        None
                    };
                    match first {
                        None => return Err((out, key)),
                        Some(first) => {
                            pair = Some((first.clone(), key));
                            continue 'again;
                        }
                    }
                }
            }
        }
        return Ok((trial, done));
    }
}

/// Cut one branch of `piece`, cut its hole into `state` and bridge the two, or say why not
/// (`state` is then left as it was).
///
/// The branch is cut at the contour chosen in the settings. Without a choice the contours are
/// tried from the parent outwards and the first that joins the branch without cutting off a
/// branch growing out of it is taken (up to [`MAX_AUTO_CONTOURS`]).
fn join_branch(
    ctx: &Context,
    state: &mut WallState,
    faces: &[[usize; 3]],
    piece: &[usize],
    key: BranchKey,
    others: &[&Joined],
    report: &mut dyn Report,
) -> Result<Joined, String> {
    let lumen = ctx.lumen;
    let (vessel, branch_id) = key;
    let contours = nodes(ctx.tree, vessel)
        .get(&branch_id)
        .map_or(&[][..], |node| &node.contours[..]);
    if contours.is_empty() {
        return Err("it has no contours in the discretized tree".to_string());
    }
    let origin = lumen.position(&contour_centre(&contours[0]));
    if !(0.0..=lumen.length()).contains(&origin) {
        let (gap, place) = if origin < 0.0 {
            (-origin, "before")
        } else {
            (origin - lumen.length(), "after")
        };
        return Err(format!(
            "it leaves its parent {gap:.1} mm {place} the intravascular segment, where there is \
             no intravascular wall to join it to"
        ));
    }

    let (chosen, candidates) = candidates(ctx, key, contours.len());
    if let Some(chosen) = chosen.filter(|&c| c < 0 || c >= contours.len() as i64) {
        return Err(format!(
            "cut slice {chosen} out of range ({} contours)",
            contours.len()
        ));
    }
    let mut reasons: Vec<(usize, String)> = Vec::new();
    for &slice_idx in &candidates {
        let mut trial = state.clone();
        match join_branch_at(
            ctx, &mut trial, faces, piece, key, slice_idx, others, report,
        ) {
            Ok(out) => {
                let lost = branches_cut_off(ctx, piece, &out.piece, key);
                if let Some(first_lost) = lost.first() {
                    if chosen.is_some() {
                        let names: Vec<String> = lost.iter().map(u32::to_string).collect();
                        report.info(&format!(
                            "Warning: the cut of {} at contour {slice_idx} also cuts off {} \
                             branch {}, which leaves it before the cut and is not in the \
                             stitched mesh",
                            branch_name(key),
                            vessel.upper(),
                            names.join(", ")
                        ));
                    } else {
                        // So would every contour further out.
                        return Err(format!(
                            "none of its contours 0 to {} could be joined, and a cut from \
                             contour {slice_idx} on would cut off {} branch {first_lost}, which \
                             leaves it before; choose a plane with {}",
                            slice_idx as i64 - 1,
                            vessel.upper(),
                            cut_slices_key(key)
                        ));
                    }
                }
                *state = trial;
                return Ok(out);
            }
            Err(why) => reasons.push((slice_idx, why)),
        }
    }
    if chosen.is_some() {
        return Err(reasons.swap_remove(0).1);
    }
    // The reason of the first contour that could be cut says most: next to the parent the
    // plane still crosses the junction.
    let last = candidates[candidates.len() - 1];
    let (k, why) = reasons
        .iter()
        .find(|(_, why)| !why.starts_with("cutting at"))
        .unwrap_or(&reasons[reasons.len() - 1]);
    Err(format!(
        "none of its contours 0 to {last} could be joined (contour {k}: {why})"
    ))
}

/// [`join_branch`] at contour `slice_idx` (on failure `state` may be partly changed).
#[allow(clippy::too_many_arguments)]
fn join_branch_at(
    ctx: &Context,
    state: &mut WallState,
    faces: &[[usize; 3]],
    piece: &[usize],
    key: BranchKey,
    slice_idx: usize,
    others: &[&Joined],
    report: &mut dyn Report,
) -> Result<Joined, String> {
    let lumen = ctx.lumen;
    let (vessel, branch_id) = key;
    let name = branch_name(key);
    let hint = format!("choose another plane with {}", cut_slices_key(key));
    let contour = &nodes(ctx.tree, vessel)[&branch_id].contours[slice_idx];

    let (piece_mesh, branch_pts) = cut_branch(&ctx.ccta.mesh.vertices, faces, piece, contour)
        .map_err(|why| format!("cutting at contour {slice_idx} failed ({why}), {hint}"))?;
    if branch_pts.iter().any(|p| lumen.outside_by(p) < 0.0) {
        return Err(format!(
            "contour {slice_idx} reaches into the intravascular lumen, {hint}"
        ));
    }

    let path = branch_path(
        ctx.centerlines[&vessel],
        branch_id,
        &contour_centre(contour),
    );
    let (bridge, notes, hole) =
        hole_for_ring(ctx, state, &name, &hint, &branch_pts, &path, report)?;
    for other in others {
        if meshes_cross(&bridge, &other.bridge)
            || meshes_cross(&bridge, &other.piece)
            || meshes_cross(&piece_mesh, &other.bridge)
        {
            return Err(format!(
                "its bridge to the wall would cross {} or its bridge; {hint} nearer the parent \
                 vessel, or of {}",
                other.name, other.name
            ));
        }
    }

    // Only now: a contour that is not taken says nothing.
    for note in &notes {
        report.info(note);
    }
    let n_rim = hole.commit(state, &name);
    Ok(Joined {
        name,
        key,
        slice_idx,
        piece: piece_mesh,
        bridge,
        n_ring: branch_pts.len(),
        n_rim,
    })
}

/// Join `first` and the branch `second`, which leave the same loose piece and whose holes
/// overlap, through one hole (`state` has neither's yet), or say why not.
///
/// Each is cut at its own contour (`first` where it was cut before) and carried towards the
/// wall until the two meet. There they run into one trunk ring around both, and the trunk is
/// joined to the wall like a single branch.
#[allow(clippy::too_many_arguments)]
fn join_pair(
    ctx: &Context,
    state: &mut WallState,
    faces: &[[usize; 3]],
    piece: &[usize],
    first: &Joined,
    second: BranchKey,
    others: &[&Joined],
    report: &mut dyn Report,
) -> Result<Vec<Joined>, String> {
    let n_contours = nodes(ctx.tree, second.0)
        .get(&second.1)
        .map_or(0, |node| node.contours.len());
    let (chosen, candidates) = candidates(ctx, second, n_contours);
    let mut reasons: Vec<(usize, String)> = Vec::new();
    for &slice_idx in &candidates {
        let mut trial = state.clone();
        match join_pair_at(
            ctx, &mut trial, faces, piece, first, second, slice_idx, others, report,
        ) {
            Ok(out) => {
                *state = trial;
                return Ok(out);
            }
            Err(why) => reasons.push((slice_idx, why)),
        }
    }
    let Some(last) = reasons.last() else {
        return Err("it has no contours in the discretized tree".to_string());
    };
    let (k, why) = reasons
        .iter()
        .find(|(_, why)| !why.starts_with("cutting"))
        .unwrap_or(last);
    Err(if chosen.is_none() {
        format!("contour {k}: {why}")
    } else {
        why.clone()
    })
}

/// [`join_pair`] with the second branch cut at contour `slice_idx`.
#[allow(clippy::too_many_arguments)]
fn join_pair_at(
    ctx: &Context,
    state: &mut WallState,
    faces: &[[usize; 3]],
    piece: &[usize],
    first: &Joined,
    second: BranchKey,
    slice_idx: usize,
    others: &[&Joined],
    report: &mut dyn Report,
) -> Result<Vec<Joined>, String> {
    let lumen = ctx.lumen;
    let second_name = branch_name(second);
    let name = format!("{} and {second_name}", first.name);
    let hint = "choose other planes with cut_slices";
    let mut pieces = Vec::new();
    let mut tubes = Vec::new();
    let mut paths = Vec::new();
    for ((vessel, branch_id), k) in [(first.key, first.slice_idx), (second, slice_idx)] {
        let branch = branch_name((vessel, branch_id));
        let contour = nodes(ctx.tree, vessel)
            .get(&branch_id)
            .and_then(|node| node.contours.get(k))
            .ok_or_else(|| format!("cutting {branch} at contour {k} failed (no such contour)"))?;
        let (piece_mesh, ring) = cut_branch(&ctx.ccta.mesh.vertices, faces, piece, contour)
            .map_err(|why| format!("cutting {branch} at contour {k} failed ({why})"))?;
        if ring.iter().any(|p| lumen.outside_by(p) < 0.0) {
            return Err(format!(
                "contour {k} of {branch} reaches into the intravascular lumen"
            ));
        }
        let path = branch_path(
            ctx.centerlines[&vessel],
            branch_id,
            &contour_centre(contour),
        );
        let layers = sweep_ring(&ring, &path);
        let reach = imprint(&layers, &ctx.wall).reach;
        tubes.push(layers_short_of_wall(&layers, &reach));
        pieces.push(piece_mesh);
        paths.push(path);
    }
    let [tube_a, tube_b]: [Layers; 2] = tubes.try_into().expect("two branches");
    let paths: [Vec<Point>; 2] = paths.try_into().expect("two branches");

    let trunk = trunk(lumen, [tube_a, tube_b], &paths)?;
    let (to_wall, notes, hole) =
        hole_for_ring(ctx, state, &name, hint, &trunk.ring, &trunk.path, report)?;
    let bridge_of = |k: usize, extra: Option<&SurfaceMesh>| {
        let mut parts: Vec<SurfaceMesh> = ring_strips(&trunk.tubes[k]).into_iter().collect();
        parts.push(trunk.pants[k].clone());
        parts.extend(extra.cloned());
        concatenate(&parts)
    };
    let bridges = [bridge_of(0, Some(&to_wall)), bridge_of(1, None)];
    for other in others {
        if bridges
            .iter()
            .any(|bridge| meshes_cross(bridge, &other.bridge) || meshes_cross(bridge, &other.piece))
            || pieces.iter().any(|part| meshes_cross(part, &other.bridge))
        {
            return Err(format!(
                "the common trunk would cross {} or its bridge; {hint}",
                other.name
            ));
        }
    }

    for note in &notes {
        report.info(note);
    }
    report.info(&format!(
        "{name} leave the wall through one hole: joined on a common trunk of {} points",
        trunk.ring.len()
    ));
    let n_rim = hole.commit(state, &name);
    let [bridge_a, bridge_b] = bridges;
    let mut pieces = pieces.into_iter();
    let mut joined = |name: String, key, slice_idx, bridge, k: usize| Joined {
        name,
        key,
        slice_idx,
        piece: pieces.next().expect("two branches"),
        bridge,
        n_ring: trunk.tubes[k][0].len(),
        n_rim,
    };
    Ok(vec![
        joined(first.name.clone(), first.key, first.slice_idx, bridge_a, 0),
        joined(second_name, second, slice_idx, bridge_b, 1),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::Collected;
    use crate::types::native::{CenterlinePoint, ContourPoint, ContourType};
    use approx::assert_relative_eq;
    use std::f64::consts::{PI, TAU};

    fn p(x: f64, y: f64, z: f64) -> Point {
        Point::new(x, y, z)
    }

    /// `n` points on a circle of `radius` around `centre`, anticlockwise about `axis`
    /// (0 = x, 2 = z).
    fn circle(n: usize, radius: f64, centre: Point, axis: usize) -> Vec<Point> {
        (0..n)
            .map(|i| {
                let a = i as f64 * TAU / n as f64;
                let (u, v) = (radius * a.cos(), radius * a.sin());
                centre
                    + match axis {
                        0 => Vector3::new(0.0, u, v),
                        _ => Vector3::new(u, v, 0.0),
                    }
            })
            .collect()
    }

    /// A tube through `rings`, open at both ends.
    fn tube(rings: &[Vec<Point>]) -> SurfaceMesh {
        SurfaceMesh {
            vertices: rings.iter().flatten().copied().collect(),
            faces: tube_faces(rings),
        }
    }

    /// Rings of radius 1.5 around the z axis, one per millimetre from 0 to `length`.
    fn iv_rings(length: usize) -> Vec<Vec<Point>> {
        (0..=length)
            .map(|k| circle(40, 1.5, p(0.0, 0.0, k as f64), 2))
            .collect()
    }

    fn contour(id: u32, points: &[Point], centre: Point) -> Contour {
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
                    aortic: false,
                })
                .collect(),
            centroid: Some((centre.x, centre.y, centre.z)),
            aortic_thickness: None,
            pulmonary_thickness: None,
            kind: ContourType::Lumen,
        }
    }

    fn centerline_point(q: Point, tangent: Vector3<f64>, branch_id: u32) -> CenterlinePoint {
        CenterlinePoint {
            contour_point: ContourPoint {
                frame_index: 0,
                point_index: 0,
                x: q.x,
                y: q.y,
                z: q.z,
                aortic: false,
            },
            tangent,
            radius: 1.0,
            branch_id,
        }
    }

    /// A vessel far from everything else (the largest piece of the mesh) and a loose side
    /// branch of radius 0.5 leaving the z axis at height `at` along x, from x = 2.5 to 10:
    /// the labelled mesh, the tree with a contour of the branch at x = 3.25, 4.25, ..., 9.25
    /// and the centerline, with the branch from the axis outwards.
    fn scene(at: f64) -> (LabeledMesh, DiscretizedVesselTree, Centerline) {
        let far: Vec<Vec<Point>> = (0..40)
            .map(|k| circle(16, 2.0, p(50.0, 0.0, k as f64), 2))
            .collect();
        let branch: Vec<Vec<Point>> = (0..16)
            .map(|k| circle(16, 0.5, p(2.5 + 0.5 * k as f64, 0.0, at), 0))
            .collect();
        let n_far = 40 * 16;
        let mesh = concatenate(&[tube(&far), tube(&branch)]);
        let n = mesh.vertices.len();
        let mut labeled = LabeledMesh::new(mesh);
        labeled
            .regions
            .insert(region::OFF_PATH.to_string(), (n_far..n).collect());
        labeled.branches.insert(
            Vessel::Rca,
            BTreeMap::from([(0, (0..n_far).collect()), (1, (n_far..n).collect())]),
        );

        let contours = (0..7)
            .map(|k| {
                let centre = p(3.25 + k as f64, 0.0, at);
                contour(k, &circle(16, 0.5, centre, 0), centre)
            })
            .collect();
        let tree = DiscretizedVesselTree {
            discretized_aorta: Vec::new(),
            spacing: 1.0,
            rca: BTreeMap::from([
                (0, DiscretizedBranch::default()),
                (
                    1,
                    DiscretizedBranch {
                        contours,
                        parent: Some((0, 10)),
                        ..DiscretizedBranch::default()
                    },
                ),
            ]),
            lca: BTreeMap::new(),
            ao_rca: (0.0, 0.0, 0.0),
            ao_lca: (0.0, 0.0, 0.0),
            pts_cusp_rcc: None,
            pts_cusp_lcc: None,
            pts_cusp_acc: None,
            index_stj_slice: None,
            index_aa: None,
        };

        let mut points: Vec<CenterlinePoint> = (0..=20)
            .map(|k| centerline_point(p(0.0, 0.0, k as f64), Vector3::z(), 0))
            .collect();
        points.extend(
            (0..=20).map(|k| centerline_point(p(0.5 * k as f64, 0.0, at), Vector3::x(), 1)),
        );
        let centerline = Centerline {
            points,
            branch_start_indices: vec![0, 21],
        };
        (labeled, tree, centerline)
    }

    fn reconnect(
        scene: &(LabeledMesh, DiscretizedVesselTree, Centerline),
        settings: &ReconnectSettings,
    ) -> (Reconnection, Collected) {
        let mut report = Collected::default();
        let centerlines = BTreeMap::from([(Vessel::Rca, &scene.2)]);
        let out = reconnect_side_branches_report(
            &scene.0,
            &iv_rings(20),
            &scene.1,
            &centerlines,
            settings,
            &mut report,
        )
        .unwrap();
        (out, report)
    }

    /// The edges of the meshes together, vertices at the same place taken as one, that
    /// belong to one face only, and whether any edge belongs to more than two.
    #[allow(clippy::type_complexity)]
    fn open_edges(meshes: &[&SurfaceMesh]) -> (Vec<(Point, Point)>, bool) {
        let key = |q: &Point| coord_key(q.x, q.y, q.z);
        let mut uses: HashMap<([u64; 3], [u64; 3]), (usize, Point, Point)> = HashMap::new();
        for mesh in meshes {
            for face in &mesh.faces {
                for k in 0..3 {
                    let (a, b) = (mesh.vertices[face[k]], mesh.vertices[face[(k + 1) % 3]]);
                    let edge = if key(&a) < key(&b) {
                        (key(&a), key(&b))
                    } else {
                        (key(&b), key(&a))
                    };
                    uses.entry(edge).or_insert((0, a, b)).0 += 1;
                }
            }
        }
        let crowded = uses.values().any(|(count, _, _)| *count > 2);
        let open = uses
            .into_values()
            .filter(|(count, _, _)| *count == 1)
            .map(|(_, a, b)| (a, b))
            .collect();
        (open, crowded)
    }

    #[test]
    fn rings_are_added_between_frames_and_the_tube_faces_outwards() {
        let rings = [
            circle(8, 1.0, p(0.0, 0.0, 0.0), 2),
            circle(8, 1.0, p(0.0, 0.0, 2.0), 2),
            circle(8, 2.0, p(0.0, 0.0, 2.3), 2),
        ];
        let dense = densify_rings(&rings, 0.5);
        // Four steps over the first gap, one over the second.
        assert_eq!(dense.len(), 6);
        assert_eq!(dense[0], rings[0]);
        assert_eq!(dense[4], rings[1]);
        assert_eq!(dense[5], rings[2]);
        assert_relative_eq!(mean(&dense[1]).z, 0.5, epsilon = 1e-12);
        assert_relative_eq!(
            (dense[2][0] - p(1.0, 0.0, 1.0)).norm(),
            0.0,
            epsilon = 1e-12
        );

        let faces = tube_faces(&dense);
        assert_eq!(faces.len(), 2 * 5 * 8);
        let vertices: Vec<Point> = dense.iter().flatten().copied().collect();
        for face in &faces {
            let [a, b, c] = face.map(|v| vertices[v]);
            let normal = (b - a).cross(&(c - a));
            let middle = (a + b + c) / 3.0;
            assert!(normal.dot(&p(middle.x, middle.y, 0.0)) > 0.0);
        }
        // The other way round, the faces still face outwards.
        let reversed: Vec<Vec<Point>> = dense
            .iter()
            .map(|ring| ring.iter().rev().copied().collect())
            .collect();
        let vertices: Vec<Point> = reversed.iter().flatten().copied().collect();
        let [a, b, c] = tube_faces(&reversed)[0].map(|v| vertices[v]);
        assert!((b - a).cross(&(c - a)).dot(&p(a.x, a.y, 0.0)) > 0.0);
    }

    #[test]
    fn lumen_places_points_along_and_across_the_vessel() {
        let lumen = Lumen::new(&iv_rings(20));
        assert_relative_eq!(lumen.length(), 20.0, epsilon = 1e-12);
        assert_eq!(lumen.nearest_frame(&p(0.3, 0.1, 7.4)), 7);
        assert_relative_eq!(lumen.position(&p(0.3, 0.1, 7.4)), 7.4, epsilon = 1e-12);
        assert_relative_eq!(lumen.position(&p(0.0, 0.0, -3.0)), -3.0, epsilon = 1e-12);
        assert_relative_eq!(lumen.outside_by(&p(2.5, 0.0, 4.0)), 1.0, epsilon = 1e-12);
        assert_relative_eq!(lumen.outside_by(&p(0.5, 0.0, 4.2)), -1.0, epsilon = 1e-12);
        // Past the two rings at each end.
        let (lo, hi) = lumen.hole_span(2);
        assert_relative_eq!(lo, 1.0, epsilon = 1e-12);
        assert_relative_eq!(hi, 19.0, epsilon = 1e-12);
        assert_eq!(
            Lumen::new(&iv_rings(3)).hole_span(2),
            (f64::INFINITY, f64::NEG_INFINITY)
        );
        // The two axes of a frame are across the vessel and across each other.
        let (d, e) = lumen.basis(&Vector3::new(1.0, 0.0, 5.0));
        assert_relative_eq!((d[3] - Vector3::x()).norm(), 0.0, epsilon = 1e-12);
        assert_relative_eq!((e[3] - Vector3::y()).norm(), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn loose_pieces_are_all_but_the_largest_and_the_tiny() {
        let large: Vec<Vec<Point>> = (0..6)
            .map(|k| circle(8, 1.0, p(0.0, 0.0, k as f64), 2))
            .collect();
        let small: Vec<Vec<Point>> = (0..3)
            .map(|k| circle(8, 1.0, p(9.0, 0.0, k as f64), 2))
            .collect();
        let tiny: Vec<Vec<Point>> = (0..2)
            .map(|k| circle(8, 1.0, p(20.0, 0.0, k as f64), 2))
            .collect();
        // The small piece first, and a vertex no face uses.
        let mut mesh = concatenate(&[tube(&small), tube(&large), tube(&tiny)]);
        mesh.vertices.push(p(99.0, 0.0, 0.0));
        assert_eq!(loose_pieces(&mesh), vec![(0..24).collect::<Vec<usize>>()]);
        assert_eq!(connected_labels(mesh.vertices.len(), &mesh.faces)[24], 1);

        let mut labeled = LabeledMesh::new(mesh);
        assert!(off_path_pieces(&labeled).is_empty());
        labeled
            .regions
            .insert(region::OFF_PATH.to_string(), (0..13).collect());
        assert_eq!(off_path_pieces(&labeled).len(), 1);
        labeled
            .regions
            .insert(region::OFF_PATH.to_string(), (0..12).collect());
        assert!(off_path_pieces(&labeled).is_empty());
    }

    #[test]
    fn piece_starts_with_the_branches_whose_parent_it_does_not_hold() {
        let (mut labeled, mut tree, _) = scene(10.0);
        let piece = off_path_pieces(&labeled).remove(0);
        assert_eq!(piece.len(), 16 * 16);
        assert_eq!(
            root_branches(&labeled, &piece, &tree),
            vec![(Vessel::Rca, 1)]
        );
        assert_eq!(side_branch_targets(&labeled, &tree), vec![(Vessel::Rca, 1)]);

        // Its far half is another branch growing out of it: not a branch it starts with.
        let half = piece[piece.len() / 2];
        let branches = labeled.branches.get_mut(&Vessel::Rca).unwrap();
        branches.insert(1, (piece[0]..half).collect());
        branches.insert(2, (half..piece[0] + piece.len()).collect());
        let child = DiscretizedBranch {
            parent: Some((1, 3)),
            ..DiscretizedBranch::default()
        };
        tree.rca.insert(2, child);
        assert_eq!(
            root_branches(&labeled, &piece, &tree),
            vec![(Vessel::Rca, 1)]
        );
        // Side by side on the main vessel, both are, the one with more vertices first.
        tree.rca.get_mut(&2).unwrap().parent = Some((0, 9));
        let branches = labeled.branches.get_mut(&Vessel::Rca).unwrap();
        branches.insert(1, (piece[0]..half - 16).collect());
        branches.insert(2, (half - 16..piece[0] + piece.len()).collect());
        assert_eq!(
            root_branches(&labeled, &piece, &tree),
            vec![(Vessel::Rca, 2), (Vessel::Rca, 1)]
        );
        // A branch the tree does not know, or with a handful of vertices, is none.
        tree.rca.remove(&2);
        assert_eq!(
            root_branches(&labeled, &piece, &tree),
            vec![(Vessel::Rca, 1)]
        );
    }

    #[test]
    fn path_runs_from_the_cut_back_to_the_start_of_the_branch() {
        let (_, _, centerline) = scene(10.0);
        let path = branch_path(&centerline, 1, &p(3.25, 0.0, 10.0));
        assert_eq!(path.len(), 8);
        assert_eq!(path[0], p(3.25, 0.0, 10.0));
        // The nearest point, at 3.5, lies distal of the start and is left out.
        assert_eq!(path[1], p(3.0, 0.0, 10.0));
        assert_eq!(path[7], p(0.0, 0.0, 10.0));
        // A start before the branch, or a branch without points: the start alone.
        assert_eq!(branch_path(&centerline, 1, &p(-1.0, 0.0, 10.0)).len(), 1);
        assert_eq!(branch_path(&centerline, 7, &p(3.0, 0.0, 10.0)).len(), 1);
    }

    #[test]
    fn smallest_rotation_takes_one_direction_to_the_other() {
        let a = Vector3::new(1.0, 2.0, -0.5).normalize();
        let b = Vector3::new(-0.3, 1.0, 2.0).normalize();
        let turn = min_rotation(&a, &b).unwrap();
        assert_relative_eq!((turn * a - b).norm(), 0.0, epsilon = 1e-12);
        assert_relative_eq!(
            (turn * turn.transpose() - Matrix3::identity()).norm(),
            0.0,
            epsilon = 1e-12
        );
        // What lies along the axis of the turn stays.
        let axis = a.cross(&b).normalize();
        assert_relative_eq!((turn * axis - axis).norm(), 0.0, epsilon = 1e-12);
        assert_eq!(min_rotation(&a, &a), Some(Matrix3::identity()));
        assert_eq!(min_rotation(&a, &-a), None);
    }

    #[test]
    fn ring_is_carried_along_a_path_facing_along_it() {
        let ring = circle(12, 0.5, p(4.0, 0.0, 0.0), 0);
        // Straight back along x: every layer the ring itself, moved.
        let straight: Vec<Point> = (0..5).map(|k| p(4.0 - k as f64, 0.0, 0.0)).collect();
        let layers = sweep_ring(&ring, &straight);
        assert_eq!(layers.len(), 5);
        assert_eq!(layers[0], ring);
        for (k, layer) in layers.iter().enumerate() {
            for (moved, was) in layer.iter().zip(&ring) {
                assert_relative_eq!(
                    (moved - was - Vector3::new(-(k as f64), 0.0, 0.0)).norm(),
                    0.0,
                    epsilon = 1e-9
                );
            }
        }
        // Round a quarter circle of radius 3 to the y direction: each layer lies across the
        // path there and keeps its shape.
        let bent: Vec<Point> = (0..=12)
            .map(|k| {
                let a = k as f64 * PI / 24.0;
                p(4.0 - 3.0 * a.sin(), 3.0 - 3.0 * a.cos(), 0.0)
            })
            .collect();
        let layers = sweep_ring(&ring, &bent);
        assert!(layers.len() > 8);
        let tangents = path_tangents(&bent, 0.5);
        let last = &layers[layers.len() - 1];
        let facing = plane_normal_svd(last);
        assert!(facing.dot(&tangents[12]).abs() > 0.999);
        for q in last {
            assert_relative_eq!((q - mean(last)).norm(), 0.5, epsilon = 1e-9);
        }
        // A repeated point adds no layer, a path of one point leaves the ring alone.
        let stuttering = [straight[0], straight[1], straight[1], straight[2]];
        assert_eq!(sweep_ring(&ring, &stuttering).len(), 3);
        assert_eq!(sweep_ring(&ring, &straight[..1]), vec![ring.clone()]);
        assert_eq!(path_tangents(&[straight[0]; 3], 0.5), vec![Vector3::x(); 3]);
    }

    #[test]
    fn ring_left_sideways_faces_where_the_path_ends() {
        // The path climbs within the ring's plane (x = 4) before it turns towards -x, so its
        // first direction does not say which way the ring faces.
        let ring = circle(12, 0.5, p(4.0, 0.0, 0.0), 0);
        let mut path: Vec<Point> = (0..=8).map(|k| p(4.0, 0.0, 0.5 * k as f64)).collect();
        path.extend((1..=8).map(|k| p(4.0 - 0.5 * k as f64, 0.0, 4.0)));
        let layers = sweep_ring(&ring, &path);
        // No layer while the ring would move within its own plane, then one per point from
        // where the path runs straight.
        assert!(layers.len() >= 5, "{} layers", layers.len());
        let last = &layers[layers.len() - 1];
        assert_relative_eq!((mean(last) - p(0.0, 0.0, 4.0)).norm(), 0.0, epsilon = 1e-9);
        for (q, was) in last.iter().zip(&ring) {
            assert_relative_eq!(q.x, 0.0, epsilon = 1e-9);
            // Turned up and back down again, the ring comes out as it went in.
            assert_relative_eq!(
                (q - was - Vector3::new(-4.0, 0.0, 4.0)).norm(),
                0.0,
                epsilon = 1e-9
            );
        }
        // The same path the other way round: the ring faces +x.
        let mirrored: Vec<Point> = path.iter().map(|q| p(8.0 - q.x, q.y, q.z)).collect();
        let layers = sweep_ring(&ring, &mirrored);
        assert!(layers.len() >= 5);
        assert_relative_eq!(mean(&layers[layers.len() - 1]).x, 8.0, epsilon = 1e-9);
    }

    #[test]
    fn ray_meets_a_triangle_within_its_corners() {
        let triangle = [p(0.0, 0.0, 2.0), p(4.0, 0.0, 2.0), p(0.0, 4.0, 2.0)];
        let up = Vector3::z();
        assert_relative_eq!(
            ray_triangle_t(&p(1.0, 1.0, 0.0), &up, &triangle),
            2.0,
            epsilon = 1e-12
        );
        assert_eq!(
            ray_triangle_t(&p(3.0, 3.0, 0.0), &up, &triangle),
            f64::INFINITY
        );
        // Behind the origin, and along the plane of the triangle.
        assert_eq!(
            ray_triangle_t(&p(1.0, 1.0, 3.0), &up, &triangle),
            f64::INFINITY
        );
        assert_eq!(
            ray_triangle_t(&p(-1.0, 1.0, 2.0), &Vector3::x(), &triangle),
            f64::INFINITY
        );
    }

    #[test]
    fn ring_leaves_its_imprint_where_it_meets_the_wall() {
        let wall = tube(&densify_rings(&iv_rings(20), 0.25));
        let ring = circle(12, 0.5, p(4.0, 0.0, 10.1), 0);
        let path: Vec<Point> = (0..=8)
            .map(|k| p(4.0 - 0.5 * k as f64, 0.0, 10.1))
            .collect();
        let layers = sweep_ring(&ring, &path);
        let imprint = imprint(&layers, &wall);
        assert!(imprint.hit.iter().all(|&h| h));
        for ((on_wall, from), reach) in imprint.points.iter().zip(&ring).zip(&imprint.reach) {
            // Straight along x onto the wall, which is a polygon of 40 sides.
            assert_relative_eq!(on_wall.y, from.y, epsilon = 1e-9);
            assert_relative_eq!(on_wall.z, from.z, epsilon = 1e-9);
            let radius = on_wall.xy().norm();
            assert!((1.5 * (PI / 40.0).cos() - 1e-9..=1.5 + 1e-9).contains(&radius));
            assert_relative_eq!(*reach, from.x - on_wall.x, epsilon = 1e-9);
        }
        // The layers at 4, 3.5, 3, 2.5 and 2 are short of the wall, the one at 1.5 is not.
        let short = layers_short_of_wall(&layers, &imprint.reach);
        assert_eq!(short.len(), 5);
        assert_eq!(short[0], ring);

        // A ring wider than the vessel misses with its outer points, which stay in the
        // last layer.
        let wide = circle(12, 2.0, p(4.0, 0.0, 10.1), 0);
        let layers = sweep_ring(&wide, &path);
        let imprint = super::imprint(&layers, &wall);
        assert!(imprint.hit.iter().any(|&h| h) && imprint.hit.iter().any(|&h| !h));
        for (j, &hit) in imprint.hit.iter().enumerate() {
            if !hit {
                assert_eq!(imprint.points[j], layers[layers.len() - 1][j]);
            }
        }
    }

    #[test]
    fn surfaces_cross_when_an_edge_goes_through_a_face() {
        let along_z = tube(&[
            circle(8, 1.0, p(0.0, 0.0, -3.0), 2),
            circle(8, 1.0, p(0.0, 0.0, 3.0), 2),
        ]);
        let along_x = tube(&[
            circle(8, 0.4, p(-3.0, 0.0, 0.0), 0),
            circle(8, 0.4, p(3.0, 0.0, 0.0), 0),
        ]);
        assert!(meshes_cross(&along_z, &along_x));
        assert!(meshes_cross(&along_x, &along_z));
        // Next to each other, with boxes that overlap or not.
        let beside = tube(&[
            circle(8, 0.4, p(-3.0, 1.6, 0.0), 0),
            circle(8, 0.4, p(3.0, 1.6, 0.0), 0),
        ]);
        assert!(!meshes_cross(&along_z, &beside));
        let away = tube(&[
            circle(8, 0.4, p(-3.0, 9.0, 0.0), 0),
            circle(8, 0.4, p(3.0, 9.0, 0.0), 0),
        ]);
        assert!(!meshes_cross(&along_z, &away));
        // Two parts of one tube that share a ring only touch.
        let upper = tube(&[
            circle(8, 1.0, p(0.0, 0.0, 3.0), 2),
            circle(8, 1.0, p(0.0, 0.0, 5.0), 2),
        ]);
        assert!(!meshes_cross(&along_z, &upper));
        let nothing = SurfaceMesh {
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        assert!(!meshes_cross(&along_z, &nothing));
    }

    #[test]
    fn flat_helpers_count_as_numpy_does() {
        let square = [
            Sa::new(0.0, 0.0),
            Sa::new(2.0, 0.0),
            Sa::new(2.0, 2.0),
            Sa::new(0.0, 2.0),
        ];
        assert_eq!(area_2d(&square), 8.0);
        let clockwise: Vec<Sa> = square.iter().rev().copied().collect();
        assert_eq!(area_2d(&clockwise), -8.0);
        assert!(in_polygon(&Sa::new(1.0, 1.0), &square));
        assert!(!in_polygon(&Sa::new(3.0, 1.0), &square));
        assert!(!in_polygon(&Sa::new(1.0, -0.1), &square));
        assert_eq!((sign(-2.0), sign(0.0), sign(0.3)), (-1, 0, 1));

        // Radius by angle, on round the circle.
        let (angles, radii) = ([-3.0, -1.0, 1.0, 3.0], [1.0, 2.0, 4.0, 2.0]);
        assert_relative_eq!(
            interp_periodic(0.0, &angles, &radii, TAU),
            3.0,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            interp_periodic(TAU, &angles, &radii, TAU),
            3.0,
            epsilon = 1e-12
        );
        // Between the last angle and the first, a turn on.
        let gap = TAU - 6.0;
        let want = 2.0 + (PI - 3.0) / gap * (1.0 - 2.0);
        assert_relative_eq!(
            interp_periodic(PI, &angles, &radii, TAU),
            want,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            interp_periodic(-PI, &angles, &radii, TAU),
            want,
            epsilon = 1e-12
        );

        let mut closed = square.to_vec();
        closed.push(square[0]);
        let along = [0.0, 2.0, 4.0, 6.0, 8.0];
        assert_relative_eq!(
            polyline_param(&Sa::new(2.5, 0.5), &closed, &along),
            2.5,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            polyline_param(&Sa::new(0.5, 3.0), &closed, &along),
            5.5,
            epsilon = 1e-12
        );

        let line = [Sa::new(0.0, 0.0), Sa::new(1.0, 0.0), Sa::new(1.0, 3.0)];
        let even = resampled(&line, 5);
        let want = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (1.0, 2.0), (1.0, 3.0)];
        for (got, (x, y)) in even.iter().zip(want) {
            assert_relative_eq!((got - Sa::new(x, y)).norm(), 0.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn hull_goes_anticlockwise_round_the_outer_points() {
        let points = [
            Sa::new(0.0, 0.0),
            Sa::new(1.0, 1.0),
            Sa::new(2.0, 0.0),
            Sa::new(1.0, 0.0),
            Sa::new(2.0, 2.0),
            Sa::new(0.0, 2.0),
            Sa::new(2.0, 2.0),
        ];
        let hull = convex_hull(&points).unwrap();
        assert_eq!(
            hull,
            vec![
                Sa::new(0.0, 0.0),
                Sa::new(2.0, 0.0),
                Sa::new(2.0, 2.0),
                Sa::new(0.0, 2.0)
            ]
        );
        assert!(area_2d(&hull) > 0.0);
        assert_eq!(convex_hull(&points[..2]), None);
        assert_eq!(convex_hull(&[points[0], points[3], points[2]]), None);
    }

    #[test]
    fn strip_joins_every_ring_point_to_its_rim_point() {
        // A ring of 4 and a rim of 10: ring point j at rim point 0, 2, 5 and 7.
        let at = [0, 2, 5, 7];
        let faces = anchored_faces(4, 10, &at);
        assert_eq!(faces.len(), 4 + 10);
        for (j, &rim) in at.iter().enumerate() {
            assert!(faces
                .iter()
                .any(|face| face.contains(&j) && face.contains(&(4 + rim))));
        }
        // A closed strip: an edge along the ring or along the rim belongs to one face,
        // every edge between the two to two.
        let mut uses: HashMap<(usize, usize), usize> = HashMap::new();
        for face in &faces {
            for k in 0..3 {
                let (a, b) = (face[k], face[(k + 1) % 3]);
                *uses.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        for ((a, b), count) in uses {
            let across = a < 4 && b >= 4;
            assert_eq!(count, if across { 2 } else { 1 }, "edge {a}-{b}");
        }

        let layers = vec![
            circle(6, 1.0, p(0.0, 0.0, 0.0), 2),
            circle(6, 1.0, p(0.0, 0.0, 1.0), 2),
        ];
        let strips = ring_strips(&layers).unwrap();
        assert_eq!((strips.vertices.len(), strips.faces.len()), (12, 12));
        assert!(ring_strips(&layers[..1].to_vec()).is_none());
        let rim = circle(9, 2.0, p(0.0, 0.0, 2.0), 2);
        let bridge = layered_bridge(&layers, &rim, &[0, 1, 3, 4, 6, 7]);
        assert_eq!(
            (bridge.vertices.len(), bridge.faces.len()),
            (21, 12 + 6 + 9)
        );
        // Open at the cut ring and at the rim only.
        let (open, crowded) = open_edges(&[&bridge]);
        assert!(!crowded);
        assert_eq!(open.len(), 6 + 9);
        assert!(open
            .iter()
            .all(|(a, b)| a.z == b.z && (a.z == 0.0 || a.z == 2.0)));
    }

    #[test]
    fn two_rings_run_into_one_trunk_ring_around_both() {
        // Two branches side by side along -x, their last rings at x = 4.
        let tubes = [
            vec![circle(12, 0.5, p(4.0, -0.6, 0.0), 0)],
            vec![circle(10, 0.5, p(4.0, 0.6, 0.0), 0)],
        ];
        let paths = [
            (0..=8)
                .map(|k| p(4.0 - 0.5 * k as f64, -0.6, 0.0))
                .collect::<Vec<_>>(),
            (0..=8)
                .map(|k| p(4.0 - 0.5 * k as f64, 0.6, 0.0))
                .collect::<Vec<_>>(),
        ];
        let trunk = trunk_ring(&tubes, &paths).unwrap();
        // As many points as the two rings together, half a radius ahead of them.
        assert_eq!(trunk.ring.len(), 22);
        for q in &trunk.ring {
            assert_relative_eq!(q.x, 3.75, epsilon = 1e-9);
            assert!(q.y.abs() <= 1.1 + 1e-9 && q.z.abs() <= 0.5 + 1e-9);
        }
        // The first branch's half lies on its side.
        assert!(mean(&trunk.ring[..12]).y < 0.0 && mean(&trunk.ring[12..]).y > 0.0);
        // The way on starts at the ring's centre and leads along the two paths.
        assert_relative_eq!(trunk.path[0].x, 3.75, epsilon = 1e-9);
        assert!((trunk.path[0] - p(3.75, 0.0, 0.0)).norm() < 0.1);
        assert!(trunk.path.len() > 2);
        assert!(trunk.path.windows(2).all(|w| w[1].x < w[0].x));
        // Each strip closes its ring onto its half of the trunk ring and the seam: with the
        // other one it leaves only the two cut rings and the trunk ring open.
        let (open, crowded) = open_edges(&[&trunk.pants[0], &trunk.pants[1]]);
        assert!(!crowded);
        assert_eq!(open.len(), 12 + 10 + 22);

        // Running against each other, or on top of each other, they make no trunk.
        let against = [
            paths[0].clone(),
            paths[1].iter().map(|q| p(8.0 - q.x, q.y, q.z)).collect(),
        ];
        assert_eq!(
            trunk_ring(&tubes, &against).err(),
            Some("the two branches run against each other".to_string())
        );
        let same = [tubes[0].clone(), tubes[0].clone()];
        assert_eq!(
            trunk_ring(&same, &[paths[0].clone(), paths[0].clone()]).err(),
            Some("the two branches lie on top of each other".to_string())
        );
        let no_way = [paths[0][..1].to_vec(), paths[1].clone()];
        assert_eq!(
            trunk_ring(&tubes, &no_way).err(),
            Some("a branch has no centerline left towards the wall".to_string())
        );
    }

    #[test]
    fn loose_branch_is_cut_and_bridged_to_a_hole_in_the_wall() {
        let scene = scene(10.1);
        let (out, report) = reconnect(&scene, &ReconnectSettings::default());
        assert_eq!(report.warnings, Vec::<String>::new());
        assert_eq!(out.cut_slices, vec![((Vessel::Rca, 1), 0)]);
        assert!(out.not_reconnected.is_empty());
        assert_eq!(out.bridges.len(), 1);
        let said = &report.infos[report.infos.len() - 1];
        assert!(
            // The cut goes through the 32 edges between two rings of 16.
            said.starts_with("Reconnected RCA branch 1: cut at contour 0, rims of 32 and "),
            "{said}"
        );

        let (ccta, iv) = (out.ccta_mesh.unwrap(), out.iv_mesh.unwrap());
        // The branch now starts at the plane of the contour, the other vessel is untouched.
        let branch: Vec<&Point> = ccta.vertices.iter().filter(|v| v.x < 20.0).collect();
        let nearest = branch.iter().map(|v| v.x).fold(f64::INFINITY, f64::min);
        assert_relative_eq!(nearest, 3.25, epsilon = 1e-9);
        assert_eq!(ccta.vertices.iter().filter(|v| v.x > 20.0).count(), 40 * 16);
        // The wall has a hole facing the branch.
        let wall = tube(&densify_rings(&iv_rings(20), 0.25));
        assert!(iv.faces.len() < wall.faces.len());
        assert!(!iv
            .vertices
            .iter()
            .any(|v| v.x > 1.45 && v.y.abs() < 0.1 && (v.z - 10.1).abs() < 0.1));

        // Together the three are one surface: open only at the ends of the wall, of the
        // branch and of the other vessel.
        let (open, crowded) = open_edges(&[&ccta, &iv, &out.bridges[0]]);
        assert!(!crowded);
        let at_an_end = |q: &Point| q.z == 0.0 || q.z == 20.0 || q.x == 10.0 || q.x > 20.0;
        for (a, b) in &open {
            assert!(
                at_an_end(a) && at_an_end(b),
                "open edge from {a:?} to {b:?}"
            );
        }
        // The bridge neither enters the lumen nor leaves the reach of the branch.
        let lumen = Lumen::new(&iv_rings(20));
        for v in &out.bridges[0].vertices {
            assert!(lumen.outside_by(v) > -0.05, "{v:?}");
            assert!(v.x <= 3.25 + 1e-9 && (v.z - 10.1).abs() < 0.75 && v.y.abs() < 0.75);
        }
    }

    #[test]
    fn chosen_contour_is_taken_or_the_branch_left_loose() {
        let scene = scene(10.1);
        let chosen = |slice: i64| ReconnectSettings {
            cut_slices: BTreeMap::from([((Vessel::Rca, 1), slice)]),
            ..ReconnectSettings::default()
        };
        let (out, _) = reconnect(&scene, &chosen(3));
        assert_eq!(out.cut_slices, vec![((Vessel::Rca, 1), 3)]);
        let nearest = out
            .ccta_mesh
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.x)
            .fold(f64::INFINITY, f64::min);
        assert_relative_eq!(nearest, 6.25, epsilon = 1e-9);

        let (out, report) = reconnect(&scene, &chosen(99));
        let reason = "cut slice 99 out of range (7 contours)".to_string();
        assert_eq!(out.not_reconnected, vec![((Vessel::Rca, 1), reason)]);
        assert_eq!(
            report.warnings,
            vec!["RCA branch 1: cut slice 99 out of range (7 contours), not reconnected"]
        );
        assert_eq!((out.ccta_mesh, out.iv_mesh), (None, None));
        assert!(out.bridges.is_empty() && out.cut_slices.is_empty());
    }

    #[test]
    fn branch_beyond_the_segment_or_at_its_end_is_left_loose() {
        let (out, report) = reconnect(&scene(30.0), &ReconnectSettings::default());
        let reason = &out.not_reconnected[0].1;
        assert_eq!(
            reason,
            "it leaves its parent 10.0 mm after the intravascular segment, where there is no \
             intravascular wall to join it to"
        );
        assert_eq!(report.warnings.len(), 1);
        // On the last ring there is no room for a hole.
        let (out, _) = reconnect(&scene(19.9), &ReconnectSettings::default());
        assert_eq!(out.ccta_mesh, None);
        let reason = &out.not_reconnected[0].1;
        assert!(
            reason.starts_with(
                "none of its contours 0 to 6 could be joined (contour 0: its footprint runs "
            ) && reason.contains(" mm past the distal end of the intravascular segment, too far"),
            "{reason}"
        );
    }

    #[test]
    fn unusable_input_is_refused() {
        let scene = scene(10.1);
        let settings = ReconnectSettings::default();
        let centerlines = BTreeMap::from([(Vessel::Rca, &scene.2)]);
        let mut report = Collected::default();
        let mut run =
            |rings: &[Vec<Point>], centerlines: &BTreeMap<Vessel, &Centerline>, settings| {
                reconnect_side_branches_report(
                    &scene.0,
                    rings,
                    &scene.1,
                    centerlines,
                    settings,
                    &mut report,
                )
                .err()
            };
        assert_eq!(
            run(&iv_rings(20)[..1], &centerlines, &settings),
            Some(
                "the intravascular wall needs at least two frames of at least three points"
                    .to_string()
            )
        );
        let mut ragged = iv_rings(20);
        ragged[4].pop();
        assert_eq!(
            run(&ragged, &centerlines, &settings),
            Some("the intravascular frames differ in their number of lumen points".to_string())
        );
        assert_eq!(
            run(&iv_rings(20), &BTreeMap::new(), &settings),
            Some(
                "no centerline of the RCA given, which a loose side branch belongs to".to_string()
            )
        );
        let no_spacing = ReconnectSettings {
            max_ring_spacing_mm: 0.0,
            ..ReconnectSettings::default()
        };
        assert_eq!(
            run(&iv_rings(20), &centerlines, &no_spacing),
            Some("max_ring_spacing_mm must be a positive number, got 0".to_string())
        );
    }
}
