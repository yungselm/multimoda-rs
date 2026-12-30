//! Bindings for the stitch: conditioning the rims of the opening and cutting them clean.
//!
//! A ring is a list of `(x, y, z)` tuples in walk order, a mesh a `trimesh.Trimesh`. A
//! function that changes the mesh returns a new one.
use super::results::{
    array, drop_points, labeled_mesh_with_rings, labels_on, listed, surface_mesh, trimesh, Rings,
};
use crate::report::PyReport;
use crate::types::{PyCenterline, PyContourPoint, PyDiscretizedVesselTree, PyFrame, PyGeometry};
use multimodars::ccta::discretizing::SurfaceMesh;
use multimodars::ccta::labeled_mesh::{LabeledMesh, VertexLookup, Vessel};
use multimodars::ccta::regions;
use multimodars::ccta::stitching::boundary::{self, RingPreparation, TwoHalfSettings};
use multimodars::ccta::stitching::end_cuts::{self, End};
use multimodars::ccta::stitching::helpers::{self, Point};
use multimodars::ccta::stitching::side_branches::{self, ReconnectSettings};
use multimodars::ccta::stitching::stitch::{self, Fillet, StitchSettings, StitchTree, Stitched};
use multimodars::types::native::{Centerline, ContourPoint, DiscretizedVesselTree};
use nalgebra::Vector3;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::collections::{BTreeMap, BTreeSet};

type Point3D = (f64, f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_normal_svd, m)?)?;
    m.add_function(wrap_pyfunction!(clamp_to_plane, m)?)?;
    m.add_function(wrap_pyfunction!(shift_plane_clear_of, m)?)?;
    m.add_function(wrap_pyfunction!(enforce_layer_gap_from_plane, m)?)?;
    m.add_function(wrap_pyfunction!(fast_fix_normals, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_rings, m)?)?;
    m.add_function(wrap_pyfunction!(assign_rings_to_ends, m)?)?;
    m.add_function(wrap_pyfunction!(ring_calibre, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_ring_preserving_size, m)?)?;
    m.add_function(wrap_pyfunction!(redistribute_ring_evenly, m)?)?;
    m.add_function(wrap_pyfunction!(toward_aorta, m)?)?;
    m.add_function(wrap_pyfunction!(condition_ostium_ring, m)?)?;
    m.add_function(wrap_pyfunction!(fit_open_spline_ring, m)?)?;
    m.add_function(wrap_pyfunction!(blend_half_seams, m)?)?;
    m.add_function(wrap_pyfunction!(condition_ostium_ring_two_half, m)?)?;
    m.add_function(wrap_pyfunction!(carry_ring_weights, m)?)?;
    m.add_function(wrap_pyfunction!(densify_boundary, m)?)?;
    m.add_function(wrap_pyfunction!(order_points_list, m)?)?;
    m.add_function(wrap_pyfunction!(adjust_start_point_by_z, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_to_nearest_iv, m)?)?;
    m.add_function(wrap_pyfunction!(fix_ring_direction_by_distance, m)?)?;
    m.add_function(wrap_pyfunction!(fix_ring_direction_by_winding, m)?)?;
    m.add_function(wrap_pyfunction!(ring_is_ostium, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_prox_dist_boundary_pts, m)?)?;
    m.add_function(wrap_pyfunction!(cut_clean_ends, m)?)?;
    m.add_function(wrap_pyfunction!(end_target, m)?)?;
    m.add_function(wrap_pyfunction!(side_branch_targets, m)?)?;
    m.add_function(wrap_pyfunction!(loose_pieces, m)?)?;
    m.add_function(wrap_pyfunction!(branch_path, m)?)?;
    m.add_function(wrap_pyfunction!(sweep_ring, m)?)?;
    m.add_function(wrap_pyfunction!(reconnect_side_branches_report, m)?)?;
    m.add_function(wrap_pyfunction!(stitch_rings, m)?)?;
    m.add_function(wrap_pyfunction!(stitch_parts, m)?)?;
    m.add_function(wrap_pyfunction!(stitch_cut_targets, m)?)?;
    Ok(())
}

/// A point: a tuple, list or array of three numbers.
fn point(value: &Bound<'_, PyAny>) -> PyResult<Point> {
    let [x, y, z]: [f64; 3] = listed(value)?.extract()?;
    Ok(Point::new(x, y, z))
}

/// A list of points, or an array with a point in each row.
fn points(value: &Bound<'_, PyAny>) -> PyResult<Vec<Point>> {
    let rows: Vec<[f64; 3]> = listed(value)?.extract()?;
    Ok(rows.into_iter().map(Point::from).collect())
}

/// Points as the list of tuples a ring is in Python.
fn tuples(points: &[Point]) -> Vec<Point3D> {
    points.iter().map(|p| (p.x, p.y, p.z)).collect()
}

/// A numpy array of floats with one axis.
fn floats<'py>(py: Python<'py>, values: Vec<f64>) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "float64")?;
    py.import("numpy")?
        .call_method("asarray", (values,), Some(&kwargs))
}

fn vector<'py>(py: Python<'py>, v: &Vector3<f64>) -> PyResult<Bound<'py, PyAny>> {
    floats(py, vec![v.x, v.y, v.z])
}

/// The place of an object with `x`, `y` and `z`, like a `PyContourPoint`.
fn place(value: &Bound<'_, PyAny>) -> PyResult<Point> {
    Ok(Point::new(
        value.getattr("x")?.extract()?,
        value.getattr("y")?.extract()?,
        value.getattr("z")?.extract()?,
    ))
}

fn places(values: &Bound<'_, PyAny>) -> PyResult<Vec<Point>> {
    values.try_iter()?.map(|value| place(&value?)).collect()
}

fn contour_points(points: Option<Vec<PyContourPoint>>) -> Option<Vec<ContourPoint>> {
    points.map(|points| points.iter().map(ContourPoint::from).collect())
}

/// The points under `key` of `results`, none if there is no such key or nothing under it.
fn labelled(results: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<Point>> {
    match results.get_item(key)? {
        Some(value) if !value.is_none() => points(&value),
        _ => Ok(Vec::new()),
    }
}

/// The per-ring lists `boundary_points_<n>` of `results` that are not empty, each in walk
/// order.
fn stored_rings(results: &Bound<'_, PyDict>) -> PyResult<Vec<Vec<Point>>> {
    let mut rings = Vec::new();
    let mut n = 1;
    while let Some(value) = results.get_item(format!("{}{n}", boundary::BOUNDARY_RING_PREFIX))? {
        let ring = points(&value)?;
        if !ring.is_empty() {
            rings.push(ring);
        }
        n += 1;
    }
    Ok(rings)
}

/// The boundary rings stored in `results`, each in walk order: the per-ring lists, or if
/// there are none the rims of the mesh that hold a point of the flat `boundary_points`. The
/// mesh is only asked for in the latter case.
fn rings_of(
    results: &Bound<'_, PyDict>,
    mesh: impl FnOnce() -> PyResult<SurfaceMesh>,
) -> PyResult<Vec<Vec<Point>>> {
    let rings = stored_rings(results)?;
    if !rings.is_empty() {
        return Ok(rings);
    }
    let flat = labelled(results, "boundary_points")?;
    if flat.is_empty() {
        return Ok(Vec::new());
    }
    Ok(boundary::boundary_rings_from_flat(&mesh()?, &flat))
}

/// `results` with its mesh, labels and rims. Results that only have the flat list of rim
/// points get the rims of the mesh that hold one of them.
fn labeled_with_rims(results: &Bound<'_, PyDict>) -> PyResult<(LabeledMesh, Rings)> {
    let (mut labeled, rings) = labeled_mesh_with_rings(results)?;
    if !rings.has_ring_keys() {
        let seeds: BTreeSet<usize> = labeled.rims.iter().flatten().copied().collect();
        labeled.rims = if seeds.is_empty() {
            Vec::new()
        } else {
            regions::order_boundary_rings(&labeled.mesh.faces, &labeled.mesh.vertices, &seeds, None)
        };
    }
    Ok((labeled, rings))
}

/// The centerlines of a mapping from `"rca"` / `"lca"` to `PyCenterline`.
fn native_centerlines(centerlines: &Bound<'_, PyAny>) -> PyResult<BTreeMap<Vessel, Centerline>> {
    let mut native = BTreeMap::new();
    for item in centerlines.call_method0("items")?.try_iter()? {
        let (name, centerline): (String, PyRef<'_, PyCenterline>) = item?.extract()?;
        if let Some(vessel) = Vessel::from_name(&name) {
            native.insert(vessel, centerline.to_rust_centerline());
        }
    }
    Ok(native)
}

/// The contour chosen for each branch, from a dictionary by `(vessel, branch_id)`. A key
/// that names no branch is never asked for and is left out.
fn chosen_slices(cut_slices: Option<&Bound<'_, PyAny>>) -> PyResult<BTreeMap<(Vessel, u32), i64>> {
    let mut chosen = BTreeMap::new();
    let Some(given) = cut_slices.filter(|given| !given.is_none()) else {
        return Ok(chosen);
    };
    for item in given.call_method0("items")?.try_iter()? {
        let (key, slice): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
        let Ok((name, branch_id)) = key.extract::<(String, i64)>() else {
            continue;
        };
        if let (Some(vessel), Ok(branch_id)) = (Vessel::from_name(&name), u32::try_from(branch_id))
        {
            chosen.insert((vessel, branch_id), slice.extract()?);
        }
    }
    Ok(chosen)
}

/// The tree a stitch reconnects side branches with, the centerlines it was discretized with
/// and the contours chosen for its branches, as the core takes them.
pub(super) struct TreeInput {
    pub tree: Option<DiscretizedVesselTree>,
    pub centerlines: BTreeMap<Vessel, Centerline>,
    pub branch_cut_slices: BTreeMap<(Vessel, u32), i64>,
}

impl TreeInput {
    /// Without a tree the centerlines and the chosen contours are not looked at. A tree
    /// without centerlines is a `ValueError`.
    pub(super) fn new(
        py: Python<'_>,
        tree: Option<&PyRef<'_, PyDiscretizedVesselTree>>,
        centerlines: Option<&Bound<'_, PyAny>>,
        branch_cut_slices: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let tree = tree.map(|tree| tree.to_native(py)).transpose()?;
        let centerlines = centerlines.filter(|given| !given.is_none());
        let (centerlines, branch_cut_slices) = match (&tree, centerlines) {
            (Some(_), None) => {
                return Err(PyValueError::new_err(
                    "reconnecting side branches with a tree needs the vessel centerlines \
                     (centerlines={\"rca\": rca_cl, \"lca\": lca_cl})",
                ));
            }
            (Some(_), Some(given)) => (
                native_centerlines(given)?,
                chosen_slices(branch_cut_slices)?,
            ),
            (None, _) => (BTreeMap::new(), BTreeMap::new()),
        };
        Ok(Self {
            tree,
            centerlines,
            branch_cut_slices,
        })
    }
}

/// `results` with the mesh, labels and rims a stitch of `results["mesh"]` works on, and how
/// its rims are stored. With a tree the rims are read like [`labeled_with_rims`] reads them,
/// without one like [`rings_of`].
pub(super) fn stitch_labels(
    results: &Bound<'_, PyDict>,
    with_tree: bool,
) -> PyResult<(LabeledMesh, Rings)> {
    if with_tree {
        return labeled_with_rims(results);
    }
    let (mut labeled, rings) = labeled_mesh_with_rings(results)?;
    let lookup = VertexLookup::new(&labeled.mesh);
    labeled.rims = rings_of(results, || Ok(labeled.mesh.clone()))?
        .iter()
        .map(|ring| {
            ring.iter()
                .filter_map(|p| lookup.vertex((p.x, p.y, p.z)))
                .collect()
        })
        .collect();
    Ok((labeled, rings))
}

/// What a stitch returns to Python: the results with the stitched mesh, and the surfaces it
/// was merged from.
///
/// `results` and `labeled` are what was stitched, `rings` how the rims of `results` are
/// stored, given for a stitch with a tree. Results whose ends were cut are a copy with the
/// cut mesh's labels and rims; otherwise `results` itself is updated.
pub(super) fn stitched_results<'py>(
    py: Python<'py>,
    results: &Bound<'py, PyDict>,
    labeled: &LabeledMesh,
    rings: Option<&Rings>,
    stitched: &Stitched,
    with_tree: bool,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let updated = match (&stitched.cut, rings) {
        (Some(cut), Some(rings)) => rings.trimmed(results, labeled, cut)?,
        _ => results.clone(),
    };
    if !stitched.dropped.is_empty() {
        drop_points(&updated, &tuples(&stitched.dropped))?;
    }
    updated.set_item(
        "prox_boundary_points",
        tuples(&stitched.prox_boundary_points),
    )?;
    updated.set_item(
        "dist_boundary_points",
        tuples(&stitched.dist_boundary_points),
    )?;
    let iv_points = PyList::new(py, tuples(&stitched.iv_points))?;
    updated.set_item("anomalous_points", &iv_points)?;
    let under = |key: &str| {
        updated
            .get_item(key)?
            .ok_or_else(|| PyKeyError::new_err(key.to_string()))
    };
    let rca_points = iv_points
        .as_any()
        .add(under("distal_points")?)?
        .add(under("proximal_points")?)?;
    updated.set_item("rca_points", rca_points)?;
    updated.set_item("mesh", trimesh(py, &stitched.mesh)?)?;
    if with_tree {
        let cut_slices = PyDict::new(py);
        for end in [End::Distal, End::Proximal] {
            if let Some(slice) = stitched.clean_ends.get(&end) {
                cut_slices.set_item(end.name(), slice)?;
            }
        }
        for ((vessel, branch_id), slice) in &stitched.branch_cut_slices {
            cut_slices.set_item((vessel.name(), *branch_id), *slice)?;
        }
        updated.set_item("cut_slices", cut_slices)?;
        let not_reconnected = PyDict::new(py);
        for ((vessel, branch_id), reason) in &stitched.not_reconnected {
            not_reconnected.set_item((vessel.name(), *branch_id), reason)?;
        }
        updated.set_item("not_reconnected", not_reconnected)?;
    }

    let parts = PyDict::new(py);
    parts.set_item("ccta", trimesh(py, &stitched.parts.ccta)?)?;
    parts.set_item("prox_patch", trimesh(py, &stitched.parts.prox_patch)?)?;
    parts.set_item("dist_patch", trimesh(py, &stitched.parts.dist_patch)?)?;
    parts.set_item("iv_wall", trimesh(py, &stitched.parts.iv_wall)?)?;
    let bridges = stitched
        .parts
        .bridges
        .iter()
        .map(|bridge| trimesh(py, bridge))
        .collect::<PyResult<Vec<_>>>()?;
    parts.set_item("bridges", bridges)?;
    Ok((updated, parts))
}

// ---------------------------------------------------------------------------
// Planes and layers
// ---------------------------------------------------------------------------

/// Best-fit plane normal of a point cloud: the direction in which it spreads the least.
/// The sign of the normal is arbitrary.
///
/// Parameters
/// ----------
/// pts : (N, 3) array or list of tuple
///
/// Returns
/// -------
/// (3,) array
#[pyfunction]
pub fn plane_normal_svd<'py>(
    py: Python<'py>,
    pts: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    vector(py, &helpers::plane_normal_svd(&points(pts)?))
}

/// Clamp wrong-side points to a plane, then enforce a minimum gap.
///
/// Points on the other side of the plane than the median point are projected
/// onto it. With *overshoot* > 0, every point within *overshoot* mm of the
/// plane is then pushed away from it until it is exactly that far.
///
/// Parameters
/// ----------
/// points : list of tuple
/// plane_origin, plane_normal : (3,) array
/// overshoot : float, optional
///
/// Returns
/// -------
/// list of tuple
#[pyfunction]
#[pyo3(signature = (points, plane_origin, plane_normal, overshoot = 0.0))]
pub fn clamp_to_plane(
    points: &Bound<'_, PyAny>,
    plane_origin: &Bound<'_, PyAny>,
    plane_normal: &Bound<'_, PyAny>,
    overshoot: f64,
) -> PyResult<Vec<Point3D>> {
    let ring = self::points(points)?;
    let clamped = helpers::clamp_to_plane(
        &ring,
        &point(plane_origin)?,
        &point(plane_normal)?,
        overshoot,
    );
    Ok(tuples(&clamped))
}

/// Slide a plane along its normal until it clears a set of points.
///
/// *normal* is turned to point along *outward*, then the plane is moved far
/// enough that every point in *points* sits at least *overshoot* mm behind it.
///
/// Returns
/// -------
/// ((3,) array, (3,) array, float)
///     The shifted origin, the outward normal, and how far the plane moved
///     (``0.0`` when it already cleared the points).
#[pyfunction]
pub fn shift_plane_clear_of<'py>(
    py: Python<'py>,
    origin: &Bound<'py, PyAny>,
    normal: &Bound<'py, PyAny>,
    points: &Bound<'py, PyAny>,
    outward: &Bound<'py, PyAny>,
    overshoot: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, f64)> {
    let (origin, normal, moved) = helpers::shift_plane_clear_of(
        &point(origin)?,
        &point(normal)?,
        &self::points(points)?,
        &point(outward)?,
        overshoot,
    );
    Ok((vector(py, &origin)?, vector(py, &normal)?, moved))
}

/// Push the mesh layers around *seed_indices* radially away from *plane_origin*.
///
/// Layer k of neighbours of the seed vertices is moved by ``k * layer_step_mm``
/// within the plane, away from *plane_origin*.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
/// seed_indices : set of int
/// plane_origin, plane_normal : (3,) array
/// layer_step_mm : float, optional
/// n_rings : int, optional
///
/// Returns
/// -------
/// trimesh.Trimesh
#[pyfunction]
#[pyo3(signature = (mesh, seed_indices, plane_origin, plane_normal, layer_step_mm = 0.1, n_rings = 2))]
pub fn enforce_layer_gap_from_plane<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    seed_indices: &Bound<'py, PyAny>,
    plane_origin: &Bound<'py, PyAny>,
    plane_normal: &Bound<'py, PyAny>,
    layer_step_mm: f64,
    n_rings: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let mut surface = surface_mesh(mesh)?;
    let mut seeds = BTreeSet::new();
    for seed in seed_indices.try_iter()? {
        let seed: usize = seed?.extract()?;
        if seed >= surface.vertices.len() {
            return Err(PyIndexError::new_err(format!(
                "index {seed} is out of bounds for {} vertices",
                surface.vertices.len()
            )));
        }
        seeds.insert(seed);
    }
    helpers::enforce_layer_gap_from_plane(
        &mut surface,
        &seeds,
        &point(plane_origin)?,
        &point(plane_normal)?,
        layer_step_mm,
        n_rings,
    );
    trimesh(py, &surface)
}

/// Make the faces of *mesh* wind consistently and point outward, in place.
///
/// Stands in for ``trimesh.Trimesh.fix_normals()``: the faces of each connected
/// part are flipped to wind the way its first face does, then all faces are
/// reversed if the volume they enclose comes out negative.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
///     Its ``faces`` are replaced.
#[pyfunction]
pub fn fast_fix_normals(mesh: &Bound<'_, PyAny>) -> PyResult<()> {
    let mut surface = surface_mesh(mesh)?;
    helpers::fast_fix_normals(&mut surface);
    let faces = mesh.getattr("faces")?;
    let kwargs = PyDict::new(mesh.py());
    kwargs.set_item("dtype", faces.getattr("dtype")?)?;
    let fixed = mesh
        .py()
        .import("numpy")?
        .call_method("asarray", (&surface.faces,), Some(&kwargs))?
        .call_method1("reshape", (-1, 3))?;
    mesh.setattr("faces", fixed)
}

// ---------------------------------------------------------------------------
// Rings
// ---------------------------------------------------------------------------

/// The boundary rings stored in *results*, each in walk order.
///
/// Prefers the per-ring ``boundary_points_<n>`` lists. If only the flat
/// ``boundary_points`` is present (a results dict built before ring grouping,
/// or by hand), the rings are recovered from the open edges of *mesh*.
///
/// Returns
/// -------
/// list of list of tuple
#[pyfunction]
pub fn boundary_rings(
    results: &Bound<'_, PyDict>,
    mesh: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<Point3D>>> {
    let rings = rings_of(results, || surface_mesh(mesh))?;
    Ok(rings.iter().map(|ring| tuples(ring)).collect())
}

/// Choose which whole ring stitches to each end of the intravascular mesh.
///
/// Of every way to hand two distinct rings to the proximal and distal ends,
/// the pairing with the smallest total centroid distance wins.
///
/// Returns
/// -------
/// (list, list, list of int)
///     The proximal ring, the distal ring, and the indices of any rings left
///     over.
///
/// Raises
/// ------
/// IndexError
///     For fewer than two rings.
#[pyfunction]
pub fn assign_rings_to_ends(
    rings: Vec<Bound<'_, PyAny>>,
    prox_centroid: &Bound<'_, PyAny>,
    dist_centroid: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Point3D>, Vec<Point3D>, Vec<usize>)> {
    let rings: Vec<Vec<Point>> = rings.iter().map(points).collect::<PyResult<_>>()?;
    let (prox, dist, leftover) =
        boundary::assign_rings_to_ends(&rings, &point(prox_centroid)?, &point(dist_centroid)?)
            .ok_or_else(|| PyIndexError::new_err("list index out of range"))?;
    Ok((tuples(&rings[prox]), tuples(&rings[dist]), leftover))
}

/// Mean distance of a ring's points from their centroid: its effective radius.
#[pyfunction]
pub fn ring_calibre(pts: &Bound<'_, PyAny>) -> PyResult<f64> {
    Ok(boundary::ring_calibre(&points(pts)?))
}

/// Laplacian-smooth a closed ring without shrinking it: the smoothed ring is
/// scaled about its centroid back to the calibre it had.
///
/// Parameters
/// ----------
/// points : list of tuple
/// iterations : int, optional
///     Number of smoothing passes.
/// alpha : float, optional
///     Weight kept on the original position (0 = full Laplacian, 1 = no-op).
///
/// Returns
/// -------
/// list of tuple
#[pyfunction]
#[pyo3(signature = (points, iterations = 5, alpha = 0.5))]
pub fn smooth_ring_preserving_size(
    points: &Bound<'_, PyAny>,
    iterations: usize,
    alpha: f64,
) -> PyResult<Vec<Point3D>> {
    let ring = self::points(points)?;
    Ok(tuples(&boundary::smooth_ring_preserving_size(
        &ring, iterations, alpha,
    )))
}

/// Resample a closed ring to *n_out* points (as many as it has by default)
/// evenly spaced along its own perimeter. Point 0 stays where it is.
#[pyfunction]
#[pyo3(signature = (points, n_out = None))]
pub fn redistribute_ring_evenly(
    points: &Bound<'_, PyAny>,
    n_out: Option<usize>,
) -> PyResult<Vec<Point3D>> {
    let ring = self::points(points)?;
    Ok(tuples(&boundary::redistribute_ring_evenly(&ring, n_out)))
}

/// Direction from the ostial ring into the aorta, and how it was derived.
///
/// The vector from *ring_centroid* to the centroid of *aorta_pts*; *fallback*
/// only when there are no aortic points.
///
/// Returns
/// -------
/// ((3,) array or None, str)
#[pyfunction]
pub fn toward_aorta<'py>(
    py: Python<'py>,
    ring_centroid: &Bound<'py, PyAny>,
    aorta_pts: Option<&Bound<'py, PyAny>>,
    fallback: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Option<Bound<'py, PyAny>>, &'static str)> {
    let aorta = aorta_pts.map(points).transpose()?.unwrap_or_default();
    let fallback = fallback.map(point).transpose()?;
    let (direction, source) =
        boundary::toward_aorta(&point(ring_centroid)?, &aorta, fallback.as_ref());
    let direction = direction.map(|d| vector(py, &d)).transpose()?;
    Ok((direction, source))
}

/// Keep an ostial boundary ring clear of the IV ostial frame.
///
/// The ring's plane is slid toward the aorta until it clears every frame
/// point by *overshoot* mm, and where it meets the frame's plane at
/// *angle_threshold_deg* or more, single points are clamped to that plane and
/// the two mesh layers behind them pushed out.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
/// ring : list of tuple
/// prox_centroid : tuple
///     Centroid of the most proximal intravascular frame.
/// iv_frame_pts : list of PyContourPoint or None
///     Lumen points of that frame. ``None`` leaves ring and mesh as they are.
/// outward : (3,) array or None
///     Direction to the aorta when there are no *aorta_pts*.
/// angle_threshold_deg, overshoot : float
/// aorta_pts : list of tuple, optional
///
/// Returns
/// -------
/// (list of tuple, trimesh.Trimesh)
///     The conditioned ring and the mesh with it.
#[pyfunction]
#[pyo3(signature = (
    mesh, ring, prox_centroid, iv_frame_pts, outward, angle_threshold_deg, overshoot,
    aorta_pts = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn condition_ostium_ring<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    ring: &Bound<'py, PyAny>,
    prox_centroid: &Bound<'py, PyAny>,
    iv_frame_pts: Option<&Bound<'py, PyAny>>,
    outward: Option<&Bound<'py, PyAny>>,
    angle_threshold_deg: f64,
    overshoot: f64,
    aorta_pts: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Vec<Point3D>, Bound<'py, PyAny>)> {
    let mut surface = surface_mesh(mesh)?;
    let ring = points(ring)?;
    let iv_pts = iv_frame_pts.map(places).transpose()?;
    let outward = outward.map(point).transpose()?;
    let aorta = aorta_pts.map(points).transpose()?.unwrap_or_default();
    let mut report = PyReport::new(py);
    let conditioned = boundary::condition_ostium_ring(
        &mut surface,
        &ring,
        &point(prox_centroid)?,
        iv_pts.as_deref(),
        outward.as_ref(),
        angle_threshold_deg,
        overshoot,
        &aorta,
        &mut report,
    );
    let conditioned = report.finish_with(Ok(conditioned))?;
    Ok((tuples(&conditioned), trimesh(py, &surface)?))
}

/// Fit a non-periodic cubic smoothing spline through an open arc and resample
/// it at as many points, as ``scipy.interpolate.splprep`` / ``splev`` do. The
/// end points stay exactly where they are.
///
/// Parameters
/// ----------
/// points : list of tuple
/// smoothing : float, optional
///     Largest sum of squared distances of the points from the curve; 0
///     passes the curve through every point.
///
/// Returns
/// -------
/// list of tuple
///     *points* as they are for fewer than four of them, or when two
///     successive points are at the same place.
#[pyfunction]
#[pyo3(signature = (points, smoothing = 0.0))]
pub fn fit_open_spline_ring(
    py: Python<'_>,
    points: &Bound<'_, PyAny>,
    smoothing: f64,
) -> PyResult<Vec<Point3D>> {
    let arc = self::points(points)?;
    let mut report = PyReport::new(py);
    let fitted = boundary::fit_open_spline_ring(&arc, smoothing, &mut report);
    Ok(tuples(&report.finish_with(Ok(fitted))?))
}

/// Replace the two seams between Half A and Half B of a ring with smooth arcs.
///
/// At each seam the *seam_points_a* Half A points and *seam_points_b* Half B
/// points nearest to it are replaced, one for one, by a cubic Hermite arc
/// between the last kept point on either side. Each half keeps at least two
/// points; larger counts are reduced, with a message.
///
/// Returns
/// -------
/// (list of tuple, (N,) array)
///     The blended ring in ``half_a + half_b`` order, and each point's Half A
///     weight: 1 on Half A's kept points, 0 on Half B's, easing between the
///     two along each arc.
#[pyfunction]
pub fn blend_half_seams<'py>(
    py: Python<'py>,
    half_a: &Bound<'py, PyAny>,
    half_b: &Bound<'py, PyAny>,
    seam_points_a: i64,
    seam_points_b: i64,
) -> PyResult<(Vec<Point3D>, Bound<'py, PyAny>)> {
    let mut report = PyReport::new(py);
    let blended = boundary::blend_half_seams(
        &points(half_a)?,
        &points(half_b)?,
        seam_points_a.max(0) as usize,
        seam_points_b.max(0) as usize,
        &mut report,
    );
    let (ring, weight) = report.finish_with(Ok(blended))?;
    Ok((tuples(&ring), floats(py, weight)?))
}

/// Condition an anomalous ostial ring as two anatomically different halves.
///
/// The aorta-facing half (found from the ``aortic`` flags of the frame points)
/// is replaced by a copy of the frame's own aorta-side contour, grown by
/// *aortic_thickness* (or *clamp_overshoot*). The coronary-facing half keeps
/// its shape, smoothed by a spline. The seams between the two are replaced by
/// smooth arcs, the ring is respaced evenly, written into the mesh, and its
/// displacement is faded into the mesh over *taper_layers* layers.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
/// ring : list of tuple
/// prox_centroid : tuple
/// iv_frame_pts : list of PyContourPoint or None
/// aortic_thickness : float or None
/// clamp_overshoot : float
/// angle_threshold_deg : float, optional
/// smoothing : float, optional
///     Smoothing of the spline through the coronary-facing half, by default
///     half its number of points.
/// taper_layers : int, optional
/// seam_points_a, seam_points_b : int, optional
///
/// Returns
/// -------
/// (list of tuple, trimesh.Trimesh, (N,) array or None)
///     The conditioned ring, the mesh with it, and each ring point's Half A
///     weight. The weights are ``None`` when the ring could not be split; ring
///     and mesh are then unchanged.
#[pyfunction]
#[pyo3(signature = (
    mesh, ring, prox_centroid, iv_frame_pts, aortic_thickness, clamp_overshoot,
    angle_threshold_deg = 45.0, smoothing = None, taper_layers = 3,
    seam_points_a = 2, seam_points_b = 4,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn condition_ostium_ring_two_half<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    ring: &Bound<'py, PyAny>,
    prox_centroid: &Bound<'py, PyAny>,
    iv_frame_pts: Option<Vec<PyContourPoint>>,
    aortic_thickness: Option<f64>,
    clamp_overshoot: f64,
    angle_threshold_deg: f64,
    smoothing: Option<f64>,
    taper_layers: usize,
    seam_points_a: i64,
    seam_points_b: i64,
) -> PyResult<(Vec<Point3D>, Bound<'py, PyAny>, Option<Bound<'py, PyAny>>)> {
    let mut surface = surface_mesh(mesh)?;
    let ring = points(ring)?;
    let iv_pts = contour_points(iv_frame_pts);
    let settings = TwoHalfSettings {
        aortic_thickness,
        clamp_overshoot,
        angle_threshold_deg,
        smoothing,
        taper_layers,
        seam_points_a: seam_points_a.max(0) as usize,
        seam_points_b: seam_points_b.max(0) as usize,
    };
    let mut report = PyReport::new(py);
    let conditioned = boundary::condition_ostium_ring_two_half(
        &mut surface,
        &ring,
        &point(prox_centroid)?,
        iv_pts.as_deref(),
        &settings,
        &mut report,
    );
    let (conditioned, weight) = report.finish_with(Ok(conditioned))?;
    let Some(weight) = weight else {
        return Ok((tuples(&conditioned), mesh.clone(), None));
    };
    Ok((
        tuples(&conditioned),
        trimesh(py, &surface)?,
        Some(floats(py, weight)?),
    ))
}

/// Carry per-point *weights* of *ring* over to *new_ring*.
///
/// *new_ring* holds the points of *ring* in any order, plus possibly new ones
/// between them. Known points are matched by coordinate; new ones interpolate
/// linearly between their nearest known neighbours along *new_ring*.
///
/// Returns
/// -------
/// (N,) array
#[pyfunction]
pub fn carry_ring_weights<'py>(
    py: Python<'py>,
    ring: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    new_ring: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let weights: Vec<f64> = listed(weights)?.extract()?;
    floats(
        py,
        boundary::carry_ring_weights(&points(ring)?, &weights, &points(new_ring)?),
    )
}

/// Insert points along a boundary ring until it holds *target_n* vertices.
///
/// New points are placed on the ring's own edges, the surplus on the longest
/// edges first. The face of a subdivided edge is replaced by a fan onto its
/// opposite vertex, or onto its centroid when two of its edges are subdivided.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
/// ring : list of tuple
///     A rim of *mesh* in walk order.
/// target_n : int
///
/// Returns
/// -------
/// (trimesh.Trimesh, list of tuple)
///     The rebuilt mesh and the densified ring in walk order. *mesh* itself
///     and the ring as it is when the ring already has *target_n* points or
///     more (with a message), fewer than three points, or is not on the mesh.
#[pyfunction]
pub fn densify_boundary<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    ring: &Bound<'py, PyAny>,
    target_n: i64,
) -> PyResult<(Bound<'py, PyAny>, Vec<Point3D>)> {
    let mut surface = surface_mesh(mesh)?;
    let n_vertices = surface.vertices.len();
    let ring = points(ring)?;
    let mut report = PyReport::new(py);
    let dense =
        boundary::densify_boundary(&mut surface, &ring, target_n.max(0) as usize, &mut report);
    let dense = report.finish_with(Ok(dense))?;
    let rebuilt = if surface.vertices.len() == n_vertices {
        mesh.clone()
    } else {
        trimesh(py, &surface)?
    };
    Ok((rebuilt, tuples(&dense)))
}

/// Order boundary points into a connected ring by walking mesh edges.
///
/// Starting from the first point in *points*, the walk follows edges to
/// unvisited boundary neighbours (the lowest vertex of them) until no further
/// boundary neighbour can be reached. If that does not visit every point, the
/// points are ordered by their angle about their centroid in their best-fit
/// plane instead.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
///     The mesh whose edge connectivity is used for traversal.
/// points : list of tuple
///     Boundary point coordinates to order.
///
/// Returns
/// -------
/// list of tuple
///     The points reordered so that consecutive entries share a mesh edge.
///     Points that are no vertices of *mesh* are left out, unless none is one.
#[pyfunction]
pub fn order_points_list(
    mesh: &Bound<'_, PyAny>,
    points: &Bound<'_, PyAny>,
) -> PyResult<Vec<Point3D>> {
    let ring = self::points(points)?;
    if ring.len() <= 1 {
        return Ok(tuples(&ring));
    }
    Ok(tuples(&boundary::order_points_list(
        &surface_mesh(mesh)?,
        &ring,
    )))
}

/// Rotate a boundary ring so the point with the highest z-value is first.
#[pyfunction]
pub fn adjust_start_point_by_z(boundary_pts: &Bound<'_, PyAny>) -> PyResult<Vec<Point3D>> {
    Ok(tuples(&boundary::adjust_start_point_by_z(&points(
        boundary_pts,
    )?)))
}

/// Rotate a boundary ring so the point nearest to *iv_pt* is first.
#[pyfunction]
pub fn rotate_to_nearest_iv(
    boundary_pts: &Bound<'_, PyAny>,
    iv_pt: &Bound<'_, PyAny>,
) -> PyResult<Vec<Point3D>> {
    Ok(tuples(&boundary::rotate_to_nearest_iv(
        &points(boundary_pts)?,
        &place(iv_pt)?,
    )))
}

/// The ring as it is or reversed (point 0 kept), whichever lies nearer, point
/// for point, to every *point_step*-th point of *iv_pts*.
#[pyfunction]
pub fn fix_ring_direction_by_distance(
    boundary_pts: &Bound<'_, PyAny>,
    iv_pts: &Bound<'_, PyAny>,
    point_step: usize,
) -> PyResult<Vec<Point3D>> {
    Ok(tuples(&boundary::fix_ring_direction_by_distance(
        &points(boundary_pts)?,
        &places(iv_pts)?,
        point_step,
    )))
}

/// The ring as it is, or reversed (point 0 kept) when it winds against the
/// ring *iv_pts*.
#[pyfunction]
pub fn fix_ring_direction_by_winding(
    boundary_pts: &Bound<'_, PyAny>,
    iv_pts: &Bound<'_, PyAny>,
) -> PyResult<Vec<Point3D>> {
    Ok(tuples(&boundary::fix_ring_direction_by_winding(
        &points(boundary_pts)?,
        &places(iv_pts)?,
    )))
}

/// Whether a boundary ring is the ostium on the aortic wall: at least
/// *min_fraction* of its points are ``results["aorta_points"]``.
#[pyfunction]
#[pyo3(signature = (ring, results, min_fraction = 0.25))]
pub fn ring_is_ostium(
    ring: &Bound<'_, PyAny>,
    results: &Bound<'_, PyDict>,
    min_fraction: f64,
) -> PyResult<bool> {
    Ok(boundary::ring_is_ostium(
        &points(ring)?,
        &labelled(results, "aorta_points")?,
        min_fraction,
    ))
}

/// Pick and condition the two boundary rings that will be stitched.
///
/// Both rims are flattened onto their best-fit plane, smoothed and respaced
/// evenly, then densified to *target_n* points so the stitch is a clean strip.
/// An ostial proximal ring is additionally kept clear of the proximal
/// intravascular frame before densification.
///
/// A ``"highest_z"`` ostial proximal ring is conditioned as two halves
/// instead (which takes *seam_points_a* / *seam_points_b*): a steep-angle
/// (e.g. anomalous, intramural) takeoff can leave that ring's aorta-facing
/// half almost perpendicular to its coronary-facing half.
///
/// A ring whose end is in *clean_ends* (``"proximal"`` / ``"distal"``) was cut
/// flat at a tree contour and is only densified.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
/// results : dict
///     Its boundary rings and ``"aorta_points"`` are read.
/// prox_centroid, dist_centroid : tuple
///     Centroids of the end frames of the intravascular segment.
/// proximal_is_ostium : bool, optional
///     ``None`` decides by the proximal ring itself and prints the decision.
/// proximal_iv_frame_pts : list of PyContourPoint, optional
/// ostium_angle_threshold_deg, clamp_overshoot : float, optional
/// target_n : int, optional
/// prox_outward : (3,) array, optional
/// prox_start_mode : {"nearest_iv", "highest_z"}, optional
/// proximal_aortic_thickness : float, optional
/// seam_points_a, seam_points_b : int, optional
/// clean_ends : collection of str, optional
///
/// Returns
/// -------
/// (list, list, trimesh.Trimesh, (N,) array or None)
///     The proximal ring, the distal ring, the mesh with them, and each
///     proximal point's Half A weight from the two-half conditioning (``None``
///     whenever that did not run).
///
/// Raises
/// ------
/// ValueError
///     If fewer than two boundary rings are found.
#[pyfunction]
#[pyo3(signature = (
    mesh, results, prox_centroid, dist_centroid,
    proximal_is_ostium = None, proximal_iv_frame_pts = None,
    ostium_angle_threshold_deg = 45.0, clamp_overshoot = 1.0, target_n = None,
    prox_outward = None, prox_start_mode = "nearest_iv", proximal_aortic_thickness = None,
    seam_points_a = 2, seam_points_b = 4, clean_ends = None,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn prepare_prox_dist_boundary_pts<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    results: &Bound<'py, PyDict>,
    prox_centroid: &Bound<'py, PyAny>,
    dist_centroid: &Bound<'py, PyAny>,
    proximal_is_ostium: Option<bool>,
    proximal_iv_frame_pts: Option<Vec<PyContourPoint>>,
    ostium_angle_threshold_deg: f64,
    clamp_overshoot: f64,
    target_n: Option<i64>,
    prox_outward: Option<&Bound<'py, PyAny>>,
    prox_start_mode: &str,
    proximal_aortic_thickness: Option<f64>,
    seam_points_a: i64,
    seam_points_b: i64,
    clean_ends: Option<&Bound<'py, PyAny>>,
) -> PyResult<(
    Vec<Point3D>,
    Vec<Point3D>,
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
)> {
    let mut surface = surface_mesh(mesh)?;
    let rings = rings_of(results, || Ok(surface.clone()))?;
    let aorta = labelled(results, "aorta_points")?;
    let iv_pts = contour_points(proximal_iv_frame_pts);
    let clean = |end: &str| -> PyResult<bool> {
        match clean_ends {
            Some(ends) => ends.contains(end),
            None => Ok(false),
        }
    };
    let settings = RingPreparation {
        proximal_is_ostium,
        proximal_iv_frame_pts: iv_pts.as_deref(),
        ostium_angle_threshold_deg,
        clamp_overshoot,
        target_n: target_n.map(|n| n.max(0) as usize),
        prox_outward: prox_outward.map(point).transpose()?,
        prox_highest_z: prox_start_mode == "highest_z",
        proximal_aortic_thickness,
        seam_points_a: seam_points_a.max(0) as usize,
        seam_points_b: seam_points_b.max(0) as usize,
        clean_proximal: clean("proximal")?,
        clean_distal: clean("distal")?,
    };
    let mut report = PyReport::new(py);
    let prepared = boundary::prepare_prox_dist_boundary_pts(
        &mut surface,
        &rings,
        &aorta,
        &point(prox_centroid)?,
        &point(dist_centroid)?,
        &settings,
        &mut report,
    );
    let prepared = report.finish(prepared)?;
    let weight = prepared
        .prox_half_a_weight
        .map(|weight| floats(py, weight))
        .transpose()?;
    Ok((
        tuples(&prepared.prox_pts),
        tuples(&prepared.dist_pts),
        trimesh(py, &surface)?,
        weight,
    ))
}

// ---------------------------------------------------------------------------
// Clean ends
// ---------------------------------------------------------------------------

/// Replace the distal rim, and the proximal one unless it is the ostium, by a
/// planar cut at a contour of the vessel each rim lies on.
///
/// The vessel (and branch) of a rim is the one most of its vertices are
/// labelled with. A rim's contour is *distal_cut_slice* /
/// *proximal_cut_slice* (an index into that branch's contours), or by default
/// the contour nearest the opening that has the whole rim on the opening's
/// side: the first one distal of the distal rim, the last one proximal of the
/// proximal rim. The contour used is printed.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
///     ``results["mesh"]``.
/// results : dict
///     Results after the removal, with the rims and the branch labels.
/// tree : PyDiscretizedVesselTree
/// prox_centroid, dist_centroid : tuple
///     Centroids of the end frames of the intravascular segment.
/// proximal_is_ostium : bool or None
///     ``None`` decides by the proximal rim itself and prints the decision.
/// proximal_cut_slice, distal_cut_slice : int, optional
///
/// Returns
/// -------
/// (trimesh.Trimesh, dict, dict, bool)
///     The cut mesh, *results* updated to it (the cut rims stored in place of
///     the old ones), the contour each end was cut at (by ``"proximal"`` /
///     ``"distal"``) and whether the proximal rim is the ostium. With fewer
///     than two rims nothing is cut and *mesh* and *results* come back as
///     they are.
///
/// Raises
/// ------
/// ValueError
///     If a rim's vertices carry no branch label, no contour has the whole rim
///     on the opening's side, the cut fails, or it leaves part of the old rim
///     behind. The message names the argument to choose another contour with.
#[pyfunction]
#[pyo3(signature = (
    mesh, results, tree, prox_centroid, dist_centroid, proximal_is_ostium,
    proximal_cut_slice = None, distal_cut_slice = None,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn cut_clean_ends<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    results: &Bound<'py, PyDict>,
    tree: PyRef<'py, PyDiscretizedVesselTree>,
    prox_centroid: &Bound<'py, PyAny>,
    dist_centroid: &Bound<'py, PyAny>,
    proximal_is_ostium: Option<bool>,
    proximal_cut_slice: Option<i64>,
    distal_cut_slice: Option<i64>,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
    bool,
)> {
    let (labeled, rings) = labeled_with_rims(results)?;
    let tree = tree.to_native(py)?;
    let mut report = PyReport::new(py);
    let cut = end_cuts::cut_clean_ends(
        &labeled,
        &tree,
        &point(prox_centroid)?,
        &point(dist_centroid)?,
        proximal_is_ostium,
        proximal_cut_slice,
        distal_cut_slice,
        &mut report,
    );
    let cut = report.finish(cut)?;
    let used = PyDict::new(py);
    if cut.used.is_empty() {
        return Ok((mesh.clone(), results.clone(), used, cut.proximal_is_ostium));
    }
    for end in [End::Distal, End::Proximal] {
        if let Some(slice) = cut.used.get(&end) {
            used.set_item(end.name(), slice)?;
        }
    }
    let updated = rings.trimmed(results, &labeled, &cut.labeled)?;
    let mesh = updated
        .get_item("mesh")?
        .ok_or_else(|| PyValueError::new_err("the cut results have no mesh"))?;
    Ok((mesh, updated, used, cut.proximal_is_ostium))
}

/// ``(vessel, branch id, default contour)`` the *end* rim *ring* is cut on.
/// The default is ``None`` when no contour has the whole rim on the opening's
/// side.
///
/// Parameters
/// ----------
/// results : dict
///     Results with ``"mesh"`` and the branch labels.
/// tree : PyDiscretizedVesselTree
/// end : {"proximal", "distal"}
/// ring : list of tuple
///
/// Raises
/// ------
/// ValueError
///     If the vertices of *ring* carry no branch label.
#[pyfunction]
pub fn end_target<'py>(
    py: Python<'py>,
    results: &Bound<'py, PyDict>,
    tree: PyRef<'py, PyDiscretizedVesselTree>,
    end: &str,
    ring: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let end = End::from_name(end).map_err(PyValueError::new_err)?;
    let (labeled, _) = labeled_mesh_with_rings(results)?;
    let lookup = VertexLookup::new(&labeled.mesh);
    let ring: Vec<usize> = points(ring)?
        .iter()
        .filter_map(|p| lookup.vertex((p.x, p.y, p.z)))
        .collect();
    let (vessel, branch_id, default) =
        end_cuts::end_target(&labeled, &tree.to_native(py)?, end, &ring)
            .map_err(PyValueError::new_err)?;
    (vessel.name(), branch_id, default).into_pyobject(py)
}

// ---------------------------------------------------------------------------
// Side branches
// ---------------------------------------------------------------------------

/// ``(vessel, branch_id)`` of every side branch the stitch would try to
/// reconnect (the branches the loose ``"off_path_points"`` pieces of
/// *ccta_mesh* start with), the keys of *cut_slices*.
///
/// Parameters
/// ----------
/// ccta_mesh : trimesh.Trimesh
///     CCTA mesh with the segment removed.
/// results : dict
///     Labelled results with ``"off_path_points"`` and the branch labels.
/// tree : PyDiscretizedVesselTree
///
/// Returns
/// -------
/// list of (str, int)
#[pyfunction]
pub fn side_branch_targets(
    py: Python<'_>,
    ccta_mesh: &Bound<'_, PyAny>,
    results: &Bound<'_, PyDict>,
    tree: PyRef<'_, PyDiscretizedVesselTree>,
) -> PyResult<Vec<(&'static str, u32)>> {
    let labeled = labels_on(ccta_mesh, results)?;
    Ok(
        side_branches::side_branch_targets(&labeled, &tree.to_native(py)?)
            .into_iter()
            .map(|(vessel, branch_id)| (vessel.name(), branch_id))
            .collect(),
    )
}

/// Join loose CCTA side branches to the intravascular wall, also saying which
/// contour each branch was cut at and why the others were left loose.
///
/// A connected piece of *ccta_mesh* other than the largest, most of whose
/// vertices are ``"off_path_points"``, is a side branch cut off by the
/// removal. It is cut at the plane of one of its contours in *tree*, the cut
/// rim is carried back along the branch centerline to the intravascular wall,
/// the wall inside its imprint is removed and the two rims are bridged.
///
/// Parameters
/// ----------
/// ccta_mesh : trimesh.Trimesh
///     CCTA mesh with the segment removed.
/// iv_mesh : trimesh.Trimesh
///     Intravascular lumen surface. Only returned as it is when nothing is
///     reconnected: the wall is built from *iv_frames*.
/// iv_frames : list of PyFrame
///     The frames *iv_mesh* was built from, proximal to distal.
/// results : dict
///     Labelled results with ``"off_path_points"`` and the branch labels
///     (``"rca_branches"`` / ``"lca_branches"``).
/// tree : PyDiscretizedVesselTree
///     Discretized tree of the mesh before the removal, synced to any scaling
///     since.
/// centerlines : mapping of str to PyCenterline
///     Whole centerline of each vessel (``"rca"`` / ``"lca"``).
/// cut_slices : dict of (str, int) to int, optional
///     Contour index each branch is cut at, by ``(vessel, branch_id)``.
/// max_hole_fraction : float, optional
///     Largest share of the intravascular circumference a hole may span.
/// max_ring_spacing_mm : float, optional
///     Rings are interpolated between the frames until they are at most this
///     far apart.
///
/// Returns
/// -------
/// (trimesh.Trimesh, trimesh.Trimesh, list of trimesh.Trimesh, dict, dict)
///     The CCTA mesh with the pieces cut at their contours, the intravascular
///     mesh with the holes, the bridging strips, the contour each joined
///     branch was cut at and why each other branch was left loose, both by
///     ``(vessel, branch_id)``. *ccta_mesh* and *iv_mesh* themselves when
///     nothing is reconnected.
///
/// Raises
/// ------
/// ValueError
///     If the frames cannot make a wall (fewer than two, or with different
///     numbers of points), *max_ring_spacing_mm* is no positive number, or a
///     loose branch belongs to a vessel without a centerline.
#[pyfunction]
#[pyo3(signature = (
    ccta_mesh, iv_mesh, iv_frames, results, tree, centerlines,
    cut_slices = None, max_hole_fraction = 0.5, max_ring_spacing_mm = 0.25,
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn reconnect_side_branches_report<'py>(
    py: Python<'py>,
    ccta_mesh: &Bound<'py, PyAny>,
    iv_mesh: &Bound<'py, PyAny>,
    iv_frames: Vec<PyFrame>,
    results: &Bound<'py, PyDict>,
    tree: PyRef<'py, PyDiscretizedVesselTree>,
    centerlines: &Bound<'py, PyAny>,
    cut_slices: Option<&Bound<'py, PyAny>>,
    max_hole_fraction: f64,
    max_ring_spacing_mm: f64,
) -> PyResult<(
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Vec<Bound<'py, PyAny>>,
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
)> {
    let labeled = labels_on(ccta_mesh, results)?;
    let rings: Vec<Vec<Point>> = iv_frames
        .iter()
        .map(|frame| {
            let points = &frame.lumen.points;
            points.iter().map(|p| Point::new(p.x, p.y, p.z)).collect()
        })
        .collect();
    let native = native_centerlines(centerlines)?;
    let centerlines: BTreeMap<Vessel, &Centerline> = native.iter().map(|(v, c)| (*v, c)).collect();
    let settings = ReconnectSettings {
        cut_slices: chosen_slices(cut_slices)?,
        max_hole_fraction,
        max_ring_spacing_mm,
    };

    let mut report = PyReport::new(py);
    let out = side_branches::reconnect_side_branches_report(
        &labeled,
        &rings,
        &tree.to_native(py)?,
        &centerlines,
        &settings,
        &mut report,
    );
    let out = report.finish(out)?;

    let used = PyDict::new(py);
    for ((vessel, branch_id), slice) in &out.cut_slices {
        used.set_item((vessel.name(), *branch_id), *slice)?;
    }
    let not_reconnected = PyDict::new(py);
    for ((vessel, branch_id), reason) in &out.not_reconnected {
        not_reconnected.set_item((vessel.name(), *branch_id), reason)?;
    }
    let mesh_or = |mesh: &Option<SurfaceMesh>, given: &Bound<'py, PyAny>| match mesh {
        Some(mesh) => trimesh(py, mesh),
        None => Ok(given.clone()),
    };
    Ok((
        mesh_or(&out.ccta_mesh, ccta_mesh)?,
        mesh_or(&out.iv_mesh, iv_mesh)?,
        out.bridges
            .iter()
            .map(|bridge| trimesh(py, bridge))
            .collect::<PyResult<_>>()?,
        used,
        not_reconnected,
    ))
}

/// Vertex indices of every connected piece of *mesh* but the largest, those of
/// fewer than 20 vertices left out.
///
/// Returns
/// -------
/// list of (N,) int array
#[pyfunction]
pub fn loose_pieces<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "int64")?;
    let numpy = py.import("numpy")?;
    side_branches::loose_pieces(&surface_mesh(mesh)?)
        .into_iter()
        .map(|piece| numpy.call_method("asarray", (piece,), Some(&kwargs)))
        .collect()
}

/// *start*, then the points of the branch's centerline proximal of it, back
/// to the branch's first point.
///
/// Parameters
/// ----------
/// centerline : PyCenterline
///     Whole centerline of the vessel.
/// branch_id : int
/// start : (3,) array
///     Where the path starts, the centroid of the contour the branch is cut at.
///
/// Returns
/// -------
/// (N, 3) array
#[pyfunction]
pub fn branch_path<'py>(
    py: Python<'py>,
    centerline: PyRef<'py, PyCenterline>,
    branch_id: u32,
    start: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let path =
        side_branches::branch_path(&centerline.to_rust_centerline(), branch_id, &point(start)?);
    array(py, tuples(&path), "float64", 3)
}

/// *ring* carried along the polyline *path* (which starts at the ring's
/// centre), one layer per path point, the first layer *ring* itself.
///
/// Each layer lies across the path, turned from the one before by the
/// smallest rotation taking the path's direction there to the direction here.
/// A layer that would not lie wholly ahead of the last one kept is left out.
///
/// Parameters
/// ----------
/// ring : (N, 3) array
/// path : (M, 3) array
///
/// Returns
/// -------
/// (layers, N, 3) array
#[pyfunction]
pub fn sweep_ring<'py>(
    py: Python<'py>,
    ring: &Bound<'py, PyAny>,
    path: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let layers = side_branches::sweep_ring(&points(ring)?, &points(path)?);
    let shape = (layers.len(), layers[0].len(), 3);
    let flat: Vec<Point3D> = layers.iter().flat_map(|layer| tuples(layer)).collect();
    array(py, flat, "float64", 3)?.call_method1("reshape", shape)
}

// ---------------------------------------------------------------------------
// The stitch
// ---------------------------------------------------------------------------

/// Stitch an intravascular lumen ring to a CCTA boundary ring as a closed
/// triangle strip.
///
/// Walks both rings together, each step advancing whichever ring is further
/// behind in normalised perimeter position and emitting one triangle for that
/// advance. This produces exactly ``len(boundary_pts) + len(iv_pts)``
/// triangles (a complete annulus with no gaps) for any ratio between the two
/// counts.
///
/// Parameters
/// ----------
/// boundary_pts : list of tuple
///     Ordered CCTA boundary vertices.
/// iv_pts : list of PyContourPoint
///     Ordered intravascular lumen points (with ``x`` / ``y`` / ``z``).
/// outward_direction : (3,) array, optional
///     Vessel-axis direction that should point outward for this patch; the
///     whole patch is flipped when its average normal disagrees.
/// fillet_bulge : float, optional
///     When > 0 and the two rings have equal point count, each strut from a
///     boundary point to its intravascular point is an arc this share of its
///     length high. ``0`` (default) always gives the direct strip.
/// fillet_layers : int, optional
///     Intermediate rings each arc is built from (default 2).
/// fillet_weight : (N,) array, optional
///     How much of *fillet_bulge* each strut gets, one value per boundary
///     point. ``None`` gives every strut the full bulge.
/// fillet_direction : (3,) array, optional
///     The side the arcs bulge to. Defaults to *outward_direction*; with
///     neither, the direct strip is used.
///
/// Returns
/// -------
/// trimesh.Trimesh
///     Patch mesh with the boundary vertices first, then the rings of the
///     arcs, then the intravascular vertices.
///
/// Raises
/// ------
/// ValueError
///     If a ring has fewer than three points.
#[pyfunction]
#[pyo3(signature = (
    boundary_pts, iv_pts, outward_direction = None, fillet_bulge = 0.0, fillet_layers = 2,
    fillet_weight = None, fillet_direction = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn stitch_rings<'py>(
    py: Python<'py>,
    boundary_pts: &Bound<'py, PyAny>,
    iv_pts: &Bound<'py, PyAny>,
    outward_direction: Option<&Bound<'py, PyAny>>,
    fillet_bulge: f64,
    fillet_layers: i64,
    fillet_weight: Option<&Bound<'py, PyAny>>,
    fillet_direction: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let outward = outward_direction.map(point).transpose()?;
    let weight: Option<Vec<f64>> = match fillet_weight {
        Some(weight) => Some(listed(weight)?.extract()?),
        None => None,
    };
    let fillet = Fillet {
        bulge: fillet_bulge,
        layers: fillet_layers.max(0) as usize,
        weight,
        direction: fillet_direction.map(point).transpose()?,
    };
    let patch = stitch::stitch_rings(
        &points(boundary_pts)?,
        &places(iv_pts)?,
        outward.as_ref(),
        &fillet,
    )
    .map_err(PyValueError::new_err)?;
    trimesh(py, &patch)
}

/// Stitch an aligned intravascular geometry into a CCTA mesh, and return the
/// surfaces that were merged as well.
///
/// The arguments are those of
/// :func:`multimodars.ccta.stitching.stitch_ccta_to_intravascular`, which
/// documents them and returns the first of the two dictionaries.
///
/// Returns
/// -------
/// (dict, dict)
///     The results of the stitch, and its parts: ``"ccta"`` (the CCTA mesh
///     with its rims conditioned or cut and the reconnected side branches cut
///     at their contours), ``"prox_patch"`` and ``"dist_patch"`` (the strips
///     to the end frames), ``"iv_wall"`` (the intravascular lumen surface,
///     with a hole for every reconnected side branch) and ``"bridges"`` (the
///     strips bridging each reconnected side branch to its hole).
///
/// Raises
/// ------
/// ValueError
///     If *results* holds fewer than two boundary rings, *tree* is given
///     without *centerlines*, or a clean rim cannot be cut.
#[pyfunction]
#[pyo3(signature = (
    iv_mesh, mesh, results, n_points_iv_cont = 100, prox_start_mode = "nearest_iv",
    dist_start_mode = "nearest_iv", proximal_is_ostium = None, clamp_overshoot = 0.5,
    boundary_point_ratio = 1.0, fillet_bulge = 0.0, fillet_layers = 2, seam_points_a = 2,
    seam_points_b = 4, tree = None, centerlines = None, branch_cut_slices = None,
    proximal_cut_slice = None, distal_cut_slice = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn stitch_parts<'py>(
    py: Python<'py>,
    iv_mesh: PyRef<'py, PyGeometry>,
    mesh: &Bound<'py, PyAny>,
    results: &Bound<'py, PyDict>,
    n_points_iv_cont: usize,
    prox_start_mode: &str,
    dist_start_mode: &str,
    proximal_is_ostium: Option<bool>,
    clamp_overshoot: f64,
    boundary_point_ratio: f64,
    fillet_bulge: f64,
    fillet_layers: i64,
    seam_points_a: i64,
    seam_points_b: i64,
    tree: Option<PyRef<'py, PyDiscretizedVesselTree>>,
    centerlines: Option<&Bound<'py, PyAny>>,
    branch_cut_slices: Option<&Bound<'py, PyAny>>,
    proximal_cut_slice: Option<i64>,
    distal_cut_slice: Option<i64>,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let TreeInput {
        tree: native_tree,
        centerlines: native,
        branch_cut_slices,
    } = TreeInput::new(py, tree.as_ref(), centerlines, branch_cut_slices)?;
    let by_vessel: BTreeMap<Vessel, &Centerline> = native.iter().map(|(v, c)| (*v, c)).collect();
    let with_tree = native_tree.as_ref().map(|tree| StitchTree {
        tree,
        centerlines: &by_vessel,
    });

    // With a tree the ends are cut on the mesh of the results, whose labels say on which
    // branch. Without one the rims of the given mesh are conditioned.
    let (labeled, rings) = if with_tree.is_some() {
        let (labeled, rings) = labeled_with_rims(results)?;
        (labeled, Some(rings))
    } else {
        let mut labeled = labels_on(mesh, results)?;
        let lookup = VertexLookup::new(&labeled.mesh);
        let rims = rings_of(results, || Ok(labeled.mesh.clone()))?
            .iter()
            .map(|ring| {
                ring.iter()
                    .filter_map(|p| lookup.vertex((p.x, p.y, p.z)))
                    .collect()
            })
            .collect();
        labeled.rims = rims;
        (labeled, None)
    };

    let settings = StitchSettings {
        n_points_iv_cont,
        prox_highest_z: prox_start_mode == "highest_z",
        dist_highest_z: dist_start_mode == "highest_z",
        proximal_is_ostium,
        clamp_overshoot,
        boundary_point_ratio,
        fillet_bulge,
        fillet_layers: fillet_layers.max(0) as usize,
        seam_points_a: seam_points_a.max(0) as usize,
        seam_points_b: seam_points_b.max(0) as usize,
        branch_cut_slices,
        proximal_cut_slice,
        distal_cut_slice,
    };
    let mut report = PyReport::new(py);
    let stitched = stitch::stitch_ccta_to_intravascular(
        &iv_mesh.to_rust_geometry()?,
        &labeled,
        with_tree.as_ref(),
        &settings,
        &mut report,
    );
    let stitched = report.finish(stitched)?;

    stitched_results(
        py,
        results,
        &labeled,
        rings.as_ref(),
        &stitched,
        with_tree.is_some(),
    )
}

/// What the stitch with *tree* would cut, to choose its contours before
/// stitching.
///
/// Parameters
/// ----------
/// iv_mesh : PyGeometry
///     Intravascular geometry aligned to the CCTA.
/// results : dict
///     Results of the removal, with their ``"mesh"``.
/// tree : PyDiscretizedVesselTree
///     Discretized tree of the mesh before the removal.
/// proximal_is_ostium : bool, optional
///     Whether the proximal ring is the ostium. ``None`` decides from the ring.
///
/// Returns
/// -------
/// dict
///     ``"distal"`` and ``"proximal"``: ``(vessel, branch_id, default)``, the
///     branch whose contours the cut slices index and the contour taken
///     without them (``None`` if none has the whole rim on the opening's
///     side). ``"proximal"`` is ``None`` when the proximal rim is the ostium,
///     which is not cut. ``"side_branches"``: the ``(vessel, branch_id)`` of
///     the side branches the stitch would try to reconnect.
///
/// Raises
/// ------
/// ValueError
///     If *results* holds fewer than two boundary rings, or a rim's vertices
///     carry no branch label.
#[pyfunction]
#[pyo3(signature = (iv_mesh, results, tree, proximal_is_ostium = None))]
pub fn stitch_cut_targets<'py>(
    py: Python<'py>,
    iv_mesh: PyRef<'py, PyGeometry>,
    results: &Bound<'py, PyDict>,
    tree: PyRef<'py, PyDiscretizedVesselTree>,
    proximal_is_ostium: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let (labeled, _) = labeled_with_rims(results)?;
    let targets = stitch::stitch_cut_targets(
        &iv_mesh.to_rust_geometry()?,
        &labeled,
        &tree.to_native(py)?,
        proximal_is_ostium,
    )
    .map_err(PyValueError::new_err)?;
    let named =
        |(vessel, branch_id, default): stitch::EndTarget| (vessel.name(), branch_id, default);
    let out = PyDict::new(py);
    out.set_item("distal", named(targets.distal))?;
    out.set_item("proximal", targets.proximal.map(named))?;
    let side_branches: Vec<(&str, u32)> = targets
        .side_branches
        .iter()
        .map(|(vessel, branch_id)| (vessel.name(), *branch_id))
        .collect();
    out.set_item("side_branches", side_branches)?;
    Ok(out)
}
