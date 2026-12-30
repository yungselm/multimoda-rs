//! Bindings for fitting the labelled mesh to the pullback: finding the scaling of a region,
//! scaling it, and moving the labels and the discretized tree along with the mesh.
use super::results::{array, is_point_list, listed};
use crate::report::PyReport;
use crate::types::{PyCenterline, PyDiscretizedVesselTree, PyFrame};
use multimodars::ccta::discretizing::SurfaceMesh;
use multimodars::ccta::labeled_mesh::{VertexLookup, Vessel};
use multimodars::ccta::scaling::{self, RemovedPointsError};
use multimodars::types::native::Frame;
use nalgebra::Vector3;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::BTreeMap;

type Point3D = (f64, f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scale_region_centerline_morphing, m)?)?;
    m.add_function(wrap_pyfunction!(find_distal_and_proximal_scaling, m)?)?;
    m.add_function(wrap_pyfunction!(find_aorta_scaling, m)?)?;
    m.add_function(wrap_pyfunction!(find_aortic_wall_scaling, m)?)?;
    m.add_function(wrap_pyfunction!(sync_results_to_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(sync_tree_to_mesh, m)?)?;
    Ok(())
}

/// The vertices of a `trimesh.Trimesh`.
fn vertices_of(mesh: &Bound<'_, PyAny>) -> PyResult<Vec<Vector3<f64>>> {
    let vertices: Vec<[f64; 3]> = listed(&mesh.getattr("vertices")?)?.extract()?;
    Ok(vertices.into_iter().map(Vector3::from).collect())
}

/// Finds vertices by where they are.
fn lookup_of(vertices: &[Vector3<f64>]) -> VertexLookup {
    VertexLookup::new(&SurfaceMesh {
        vertices: vertices.to_vec(),
        faces: Vec::new(),
    })
}

/// A list (or array) of points.
fn points_of(points: &Bound<'_, PyAny>) -> PyResult<Vec<Point3D>> {
    let points: Vec<[f64; 3]> = listed(points)?.extract()?;
    Ok(points.into_iter().map(|[x, y, z]| (x, y, z)).collect())
}

/// The points under `key` of `results`, a `KeyError` if there are none.
fn labelled_points(results: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<Point3D>> {
    let points = results
        .get_item(key)?
        .ok_or_else(|| PyKeyError::new_err(key.to_string()))?;
    points_of(&points)
}

/// The vessel of a ``vessel`` argument, ``"rca"`` or ``"lca"``.
pub(super) fn vessel_named(name: Option<&str>) -> PyResult<Option<Vessel>> {
    name.map(|name| {
        Vessel::from_name(name).ok_or_else(|| {
            PyValueError::new_err(format!("vessel must be 'rca' or 'lca', got '{name}'"))
        })
    })
    .transpose()
}

pub(super) fn removed_points_error(error: RemovedPointsError) -> PyErr {
    match error {
        RemovedPointsError::MissingLabel(name) => PyKeyError::new_err(name),
        ambiguous => PyValueError::new_err(ambiguous.to_string()),
    }
}

pub(super) fn native_frames(frames: &[PyFrame]) -> PyResult<Vec<Frame>> {
    frames.iter().map(PyFrame::to_rust_frame).collect()
}

/// Scale a mesh region radially around its centerline.
///
/// Each vertex in *region_points* is displaced along the direction from the
/// nearest centerline point outward (positive *radius_adjustment_mm*) or
/// inward (negative).
///
/// Without *branch_points* the nearest point may lie on any branch, so a
/// vertex near a junction can be pushed away from the wrong branch.  With
/// *branch_points* (``results["rca_branches"]`` / ``results["lca_branches"]``
/// from :func:`label_branches`), each labelled vertex is morphed around its
/// own branch (``centerline.get_branch(branch_id)``) instead.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
///     The original mesh.  A copy is returned; the input is not modified.
/// region_points : list of tuple
///     ``(x, y, z)`` coordinates of the vertices to be scaled.  Only vertices
///     present in this list are moved.
/// centerline : PyCenterline
///     Centerline of the vessel region used as the morphing axis.
/// radius_adjustment_mm : float
///     Radial change in millimetres (diameter changes by twice this).
///     Positive values expand the lumen; negative values contract it.
/// branch_points : dict of int to list of tuple, optional
///     Branch id -> vertices, as labelled by :func:`label_branches`.  Vertices
///     without a label, or labelled with a branch *centerline* does not have,
///     are morphed around the whole *centerline*.
///
/// Returns
/// -------
/// trimesh.Trimesh
///     A new mesh with the selected region scaled.
///
/// Raises
/// ------
/// ValueError
///     If there are vertices to scale and *centerline* has no points.
///
/// Warns
/// -----
/// If no vertices matching *region_points* are found in the mesh, a warning
/// is printed and the unmodified copy is returned.
///
/// Notes
/// -----
/// A negative *radius_adjustment_mm* never brings a vertex closer to its
/// nearest centerline point than 10 % of its distance to it: going further
/// would carry it through the centerline to the opposite side, which scaling
/// back cannot undo.  The number of vertices stopped there is printed.  They
/// move less than ``abs(radius_adjustment_mm)``, so scaling back by
/// ``-radius_adjustment_mm`` does not return them exactly; every other vertex
/// returns exactly (as long as its nearest centerline point stays the same).
#[pyfunction]
#[pyo3(signature = (mesh, region_points, centerline, radius_adjustment_mm, branch_points = None))]
pub fn scale_region_centerline_morphing<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    region_points: &Bound<'py, PyAny>,
    centerline: &PyCenterline,
    radius_adjustment_mm: f64,
    branch_points: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let vertices = vertices_of(mesh)?;
    let lookup = lookup_of(&vertices);
    let region = lookup.vertices_on_mesh(&points_of(region_points)?);
    let mut branches = BTreeMap::new();
    for (branch_id, labelled) in branch_points.into_iter().flatten() {
        // Anything but a branch id cannot be a branch of the centerline.
        if let Ok(branch_id) = branch_id.extract::<u32>() {
            branches.insert(branch_id, lookup.vertices_on_mesh(&points_of(&labelled)?));
        }
    }

    let mut report = PyReport::new(py);
    let scaled = scaling::scale_region_centerline_morphing(
        &vertices,
        &region,
        &centerline.to_rust_centerline(),
        radius_adjustment_mm,
        Some(&branches),
        &mut report,
    );
    let scaled = report.finish(scaled)?;

    let scaled_mesh = mesh.call_method0("copy")?;
    if !region.is_empty() {
        let rows: Vec<[f64; 3]> = scaled.iter().map(|v| [v.x, v.y, v.z]).collect();
        // Assigning the array clears the cache of the mesh.
        scaled_mesh.setattr("vertices", array(py, rows, "float64", 3)?)?;
    }
    Ok(scaled_mesh)
}

/// Compute the optimal radial scaling factors for the proximal and distal segments.
///
/// Collects lumen wall points from the first *prox_range* and last *dist_range*
/// imaging frames as reference geometry, then finds the scaling factors that
/// best match the two ends of the anomalous segment to those references.
///
/// Parameters
/// ----------
/// frames : list of PyFrame
///     Ordered intravascular imaging frames for the vessel.
/// centerline : PyCenterline
///     Centerline of the vessel region.
/// results : dict
///     Labelled results dictionary containing ``"anomalous_points"``.
/// dist_range : int, optional
///     Number of frames from the distal end used as the distal reference.
///     Default is ``3``.
/// prox_range : int, optional
///     Number of frames from the proximal end used as the proximal reference.
///     Default is ``2``.
///
/// Returns
/// -------
/// prox_scaling : float
///     Optimal radial scaling factor for the proximal segment.
/// dist_scaling : float
///     Optimal radial scaling factor for the distal segment.
///
/// Raises
/// ------
/// ValueError
///     If *dist_range* or *prox_range* is 0, if *centerline* has no points, or
///     if an end has nothing to compare: no anomalous points for it or no
///     lumen points in its frames.
#[pyfunction]
#[pyo3(signature = (frames, centerline, results, dist_range = 3, prox_range = 2))]
pub fn find_distal_and_proximal_scaling(
    py: Python<'_>,
    frames: Vec<PyFrame>,
    centerline: &PyCenterline,
    results: &Bound<'_, PyDict>,
    dist_range: usize,
    prox_range: usize,
) -> PyResult<(f64, f64)> {
    let anomalous_points = labelled_points(results, "anomalous_points")?;
    let frames = native_frames(&frames)?;
    let mut report = PyReport::new(py);
    let found = scaling::find_distal_and_proximal_scaling(
        &frames,
        &centerline.to_rust_centerline(),
        &anomalous_points,
        dist_range,
        prox_range,
        &mut report,
    );
    report.finish(found)
}

/// Compute the optimal radial scaling factor for the aortic region.
///
/// Extracts reconstructed wall points from the intravascular frames (using
/// ``aortic_thickness`` and the ``"Wall"`` extras) as a reference, then finds
/// the factor that best aligns the removed RCA points to those references.
///
/// Only the half of the ``"Wall"`` contour on the side of the coronary is
/// used (``point_index`` below half the number of lumen points): the lumen
/// moved outwards by 1 mm, which follows the shape of the vessel.  The other
/// half is the block of the aortic wall.  The wall of the last frame that has
/// an ``aortic_thickness`` is taken.
///
/// Parameters
/// ----------
/// frames : list of PyFrame
///     Intravascular imaging frames containing ``aortic_thickness`` and
///     ``extras["Wall"]`` data.
/// cl_aorta : PyCenterline
///     Centerline of the aortic region.
/// results : dict
///     Labelled results dictionary containing ``"rca_removed_points"`` or
///     ``"lca_removed_points"``.
/// vessel : str, optional
///     Coronary of the pullback, ``"rca"`` or ``"lca"``: its removed points
///     are compared. By default the vessel that has removed points; needed
///     if both have.
///
/// Returns
/// -------
/// float
///     Optimal radial scaling factor for the aortic segment.
///
/// Raises
/// ------
/// KeyError
///     If *results* has neither ``"rca_removed_points"`` nor
///     ``"lca_removed_points"``, or not those of *vessel*.
/// ValueError
///     If both hold points and no *vessel* is given, if no frame has an
///     ``aortic_thickness``, if a frame that has one has no ``"Wall"`` extras
///     or empty ones, if *cl_aorta* has no points, or if there is nothing to
///     compare: the removed points are empty.
#[pyfunction]
#[pyo3(signature = (frames, cl_aorta, results, vessel = None))]
pub fn find_aorta_scaling(
    py: Python<'_>,
    frames: Vec<PyFrame>,
    cl_aorta: &PyCenterline,
    results: &Bound<'_, PyDict>,
    vessel: Option<&str>,
) -> PyResult<f64> {
    let mut removed = BTreeMap::new();
    for vessel in Vessel::ALL {
        if results.contains(vessel.removed_region())? {
            removed.insert(vessel, labelled_points(results, vessel.removed_region())?);
        }
    }
    let vessel = scaling::vessel_of_removed_points(vessel_named(vessel)?, |vessel| {
        removed.get(&vessel).map(Vec::len)
    })
    .map_err(removed_points_error)?;
    let intramural_points = removed.remove(&vessel).unwrap_or_default();
    let frames = native_frames(&frames)?;
    let mut report = PyReport::new(py);
    let found = scaling::find_aorta_scaling(
        &frames,
        &cl_aorta.to_rust_centerline(),
        &intramural_points,
        &mut report,
    );
    report.finish(found)
}

/// Compute the optimal radial scaling factor for the aortic wall region.
/// This is created for anomalous coronaries, and tries to optimize the aortic wall
/// to the point on the first quarter towards the aortic wall of the first round
/// lumen (marking the end of the intramural course).
///
/// End of the intramural course is defined as the first lumen with an elliptic ratio <1.3
///
/// Parameters
/// ----------
/// frames : list of PyFrame
///     Intravascular imaging frames.
/// cl_aorta : PyCenterline
///     Centerline of the aortic region.
/// results : dict
///     Labelled results dictionary containing ``"aorta_points"``.
///
/// Returns
/// -------
/// float
///     Optimal radial scaling factor for the aortic wall.
///
/// Raises
/// ------
/// ValueError
///     If no frame has a lumen with an elliptic ratio <1.3, or if there is
///     nothing to compare it with: ``"aorta_points"`` is empty or *cl_aorta*
///     has no points.
#[pyfunction]
pub fn find_aortic_wall_scaling(
    py: Python<'_>,
    frames: Vec<PyFrame>,
    cl_aorta: &PyCenterline,
    results: &Bound<'_, PyDict>,
) -> PyResult<f64> {
    let aorta_points = labelled_points(results, "aorta_points")?;
    let frames = native_frames(&frames)?;
    let mut report = PyReport::new(py);
    let found = scaling::find_aortic_wall_scaling(
        &frames,
        &cl_aorta.to_rust_centerline(),
        &aorta_points,
        &mut report,
    );
    report.finish(found)
}

/// Update all coordinate lists in *results* after vertices have been moved.
///
/// Use this after :func:`scale_region_centerline_morphing` to keep the stored
/// point lists consistent with the new vertex positions.  The two meshes must
/// have the same vertex count and ordering (only positions change, no vertices
/// are added or removed).
///
/// Parameters
/// ----------
/// results : dict
///     Results dict whose coordinate lists should be refreshed.
/// old_mesh : trimesh.Trimesh
///     The mesh whose vertex positions match the current coordinate lists.
/// new_mesh : trimesh.Trimesh
///     The mesh with updated vertex positions (same indices, new coordinates).
///
/// Returns
/// -------
/// dict
///     Updated *results* with ``"mesh"`` replaced by *new_mesh* and all
///     coordinate lists remapped to the new vertex positions.  That is every
///     list of points, the boundary rings included, and every list in a
///     ``"..._branches"`` dictionary.  A list keeps its order.  Points that
///     are not vertices of *old_mesh* are left out.
///
/// Raises
/// ------
/// ValueError
///     If the two meshes differ in their number of vertices.
#[pyfunction]
pub fn sync_results_to_mesh<'py>(
    results: &Bound<'py, PyDict>,
    old_mesh: &Bound<'py, PyAny>,
    new_mesh: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let old = vertices_of(old_mesh)?;
    let new = vertices_of(new_mesh)?;
    if old.len() != new.len() {
        return Err(PyValueError::new_err(
            "sync_results_to_mesh needs meshes with the same vertices, only moved",
        ));
    }
    let lookup = lookup_of(&old);
    // A list keeps its order. What is no point of the old mesh is left out.
    let remap = |points: &Bound<'py, PyList>| -> Vec<Point3D> {
        points
            .iter()
            .filter_map(|point| point.extract::<[f64; 3]>().ok())
            .filter_map(|[x, y, z]| lookup.vertex((x, y, z)))
            .map(|vertex| (new[vertex].x, new[vertex].y, new[vertex].z))
            .collect()
    };
    let is_branch_map = |key: &Bound<'py, PyAny>| {
        key.extract::<String>()
            .is_ok_and(|key| key.ends_with("_branches"))
    };

    let updated = results.copy()?;
    for (key, value) in results.iter() {
        if let Ok(branches) = value.cast::<PyDict>() {
            if !is_branch_map(&key) {
                continue;
            }
            let moved = PyDict::new(results.py());
            for (branch, points) in branches.iter() {
                match points.cast::<PyList>() {
                    Ok(points) if is_point_list(points) => moved.set_item(branch, remap(points))?,
                    _ => moved.set_item(branch, points)?,
                }
            }
            updated.set_item(key, moved)?;
        } else if is_point_list(&value) {
            updated.set_item(key, remap(value.cast::<PyList>()?))?;
        }
    }
    updated.set_item("mesh", new_mesh)?;
    Ok(updated)
}

/// Move the contours of a discretized tree along with the mesh they were cut from.
///
/// The tree's contours lie on the mesh surface, but are not mesh vertices, so
/// unlike :func:`sync_results_to_mesh` they cannot be looked up by position.
/// Each contour point instead moves by the displacement of its *k* nearest
/// vertices of *old_mesh* (weighted by inverse distance), which follows any
/// region scaling - proximal, distal, aortic or the remaining vessels - without
/// knowing which region a contour belongs to.  Use it after every
/// :func:`scale_region_centerline_morphing`, next to
/// :func:`sync_results_to_mesh`, so the stitch (which reads the tree) sees the
/// scaled vessels.
///
/// Parameters
/// ----------
/// tree : PyDiscretizedVesselTree
///     Tree discretized on *old_mesh* (or on a mesh synced to it).  Updated in
///     place.
/// old_mesh, new_mesh : trimesh.Trimesh
///     The mesh before and after the vertices were moved, with the same vertex
///     count and ordering.
/// k : int, optional
///     Number of nearest vertices each contour point follows (default 4), at
///     most the number of vertices.
///
/// Returns
/// -------
/// PyDiscretizedVesselTree
///     *tree*, with every contour (aorta and branches) and its centroid and
///     the two ostium points moved, and the reference points recomputed.  A
///     centroid (the centerline point its contour was cut at) moves by what
///     the points of its contour moved on average.  If no vertex moved, the
///     tree is left as it is.
///
/// Raises
/// ------
/// ValueError
///     If the two meshes differ in their number of vertices, or *k* is 0.
#[pyfunction]
#[pyo3(signature = (tree, old_mesh, new_mesh, k = 4))]
pub fn sync_tree_to_mesh<'py>(
    py: Python<'py>,
    tree: Bound<'py, PyDiscretizedVesselTree>,
    old_mesh: &Bound<'py, PyAny>,
    new_mesh: &Bound<'py, PyAny>,
    k: usize,
) -> PyResult<Bound<'py, PyDiscretizedVesselTree>> {
    let old = vertices_of(old_mesh)?;
    let new = vertices_of(new_mesh)?;
    let mut native = tree.borrow().to_native(py)?;
    let moved =
        scaling::sync_tree_to_mesh(&mut native, &old, &new, k).map_err(PyValueError::new_err)?;
    if moved {
        tree.borrow_mut().update_from_native(py, &native);
    }
    Ok(tree)
}
