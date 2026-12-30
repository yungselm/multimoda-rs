//! Bindings for changing which part of the labelled mesh there is: removing or keeping
//! labelled regions, removing a side branch, cutting at a slice, and the rims that opens.
use super::results::{array, labeled_mesh_with_rings, listed, surface_mesh, trimesh};
use crate::report::PyReport;
use crate::types::{PyCenterline, PyContour, PyDiscretizedVesselTree};
use multimodars::ccta::discretizing::cutting::{CutPlane, Keep};
use multimodars::ccta::discretizing::SurfaceMesh;
use multimodars::ccta::labeled_mesh::VertexLookup;
use multimodars::ccta::regions;
use multimodars::ccta::regions::{CleanSettings, SliceError, TreeVessel};
use nalgebra::Vector3;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeSet;

type Point3D = (f64, f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(remove_labeled_points_from_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(keep_labeled_points_from_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(extract_region_with_border_faces, m)?)?;
    m.add_function(wrap_pyfunction!(remove_branch, m)?)?;
    m.add_function(wrap_pyfunction!(cut_at_slice, m)?)?;
    m.add_function(wrap_pyfunction!(cut_labelled_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(open_boundary_edges, m)?)?;
    m.add_function(wrap_pyfunction!(order_boundary_rings, m)?)?;
    m.add_function(wrap_pyfunction!(clean_open_boundary, m)?)?;
    m.add_function(wrap_pyfunction!(fill_ring_on_vessel_wall, m)?)?;
    m.add_class::<PyLabelledCut>()?;
    Ok(())
}

/// One name or a list of names.
pub(super) fn names(keys: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    match keys.extract::<String>() {
        Ok(key) => Ok(vec![key]),
        Err(_) => keys.extract(),
    }
}

/// The faces and vertices of two arrays (or nested lists) as a mesh.
fn mesh_of(faces: &Bound<'_, PyAny>, vertices: &Bound<'_, PyAny>) -> PyResult<SurfaceMesh> {
    let vertices: Vec<[f64; 3]> = listed(vertices)?.extract()?;
    let vertices: Vec<Point3D> = vertices.into_iter().map(|[x, y, z]| (x, y, z)).collect();
    let faces: Vec<[usize; 3]> = listed(faces)?.extract()?;
    SurfaceMesh::new(&vertices, faces).map_err(PyValueError::new_err)
}

/// Vertex indices given as a set, a list or an array; none for `None`.
fn indices(seeds: Option<&Bound<'_, PyAny>>) -> PyResult<BTreeSet<usize>> {
    let Some(seeds) = seeds.filter(|seeds| !seeds.is_none()) else {
        return Ok(BTreeSet::new());
    };
    listed(seeds)?
        .try_iter()?
        .map(|seed| seed?.extract::<usize>())
        .collect()
}

fn slice_error(error: SliceError) -> PyErr {
    match error {
        SliceError::OutOfRange(message) => PyIndexError::new_err(message),
        SliceError::Invalid(message) => PyValueError::new_err(message),
    }
}

/// Remove one or more labeled regions of vertices from the mesh.
///
/// Deletes the vertices stored under *region_keys* (and the faces that use
/// them) from the mesh and updates every vertex list in *results* to the
/// trimmed mesh.
///
/// Parameters
/// ----------
/// results : dict
///     Dictionary containing at minimum the key ``"mesh"``. Every vertex list
///     (``"aorta_points"``, ``"distal_points"``, each branch in
///     ``"rca_branches"``, ...) is updated to the trimmed mesh.
/// region_keys : str or list of str
///     Key(s) in *results* whose point lists should be removed from the mesh.
///     Defaults to ``"anomalous_points"``.
/// target_boundaries : int or None
///     Number of open-boundary rings the removal is expected to create.
///     Removing a single blob leaves one ring (default); removing a region
///     that splits the surface (e.g. aorta + intramural wall) can leave two.
///     The rim is cleaned and reduced to this many rings before it is stored
///     (surplus rings are joined); ``None`` keeps every ring as it is.
///     Rims of branches off the pullback path (``"off_path_points"``) that
///     leave the removed region are not counted: they stay as they are, with
///     a warning, for the stitch to reconnect.
///
/// Returns
/// -------
/// dict
///     A new dict with ``"mesh"`` replaced by the trimmed mesh, all
///     *region_keys* cleared, and every other vertex list updated to it, in
///     vertex order. The open boundary exposed by the removal is stored both
///     per ring - ``"boundary_points_1"``, ``"boundary_points_2"``, ... in walk
///     order - and flattened into ``"boundary_points"``; rings stored by an
///     earlier call are replaced. Vertices that cannot be part of a clean ring
///     are removed from the mesh with the region. *results* itself is returned
///     if *region_keys* hold no vertex of the mesh.
///
/// Warns
/// -----
/// UserWarning
///     If vertices off the pullback path border the removed region.
#[pyfunction]
#[pyo3(signature = (results, region_keys = None, target_boundaries = Some(1)))]
pub fn remove_labeled_points_from_mesh<'py>(
    py: Python<'py>,
    results: &Bound<'py, PyDict>,
    region_keys: Option<&Bound<'py, PyAny>>,
    target_boundaries: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let keys = match region_keys {
        Some(keys) => names(keys)?,
        None => vec!["anomalous_points".to_string()],
    };
    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
    let (labeled, rings) = labeled_mesh_with_rings(results)?;
    let mut report = PyReport::new(py);
    let trimmed = regions::remove_regions(&labeled, &keys, target_boundaries, &mut report);
    match report.finish_with(Ok(trimmed))? {
        Some(trimmed) => rings.trimmed(results, &labeled, &trimmed),
        None => Ok(results.clone()),
    }
}

/// Keep only the labeled region of vertices and remove everything else.
///
/// Keeps the vertices stored under *region_key* and the faces between them,
/// and updates every vertex list in *results* to the trimmed mesh.
///
/// Parameters
/// ----------
/// results : dict
///     Dictionary containing at minimum the key ``"mesh"``. Every vertex list
///     (``"aorta_points"``, ``"distal_points"``, each branch in
///     ``"rca_branches"``, ...) is updated to the trimmed mesh.
/// region_key : str or list of str
///     Key (or list of keys) in *results* whose point lists define the
///     vertices to *keep*. With several keys the union is kept.
/// target_boundaries : int or None
///     Number of open-boundary rings the trim is expected to leave. The rim
///     is cleaned and reduced to this many rings before it is stored;
///     ``None`` keeps every ring as it is.
///
/// Returns
/// -------
/// dict
///     A new dict with ``"mesh"`` replaced by the trimmed mesh and every
///     vertex list updated to it, in vertex order. The open boundary is stored
///     both per ring - ``"boundary_points_1"``, ``"boundary_points_2"``, ... in
///     walk order - and flattened into ``"boundary_points"``. *results* itself
///     is returned if *region_key* holds no vertex of the mesh.
#[pyfunction]
#[pyo3(signature = (results, region_key, target_boundaries = Some(1)))]
pub fn keep_labeled_points_from_mesh<'py>(
    py: Python<'py>,
    results: &Bound<'py, PyDict>,
    region_key: &Bound<'py, PyAny>,
    target_boundaries: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let keys = names(region_key)?;
    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
    let (labeled, rings) = labeled_mesh_with_rings(results)?;
    let mut report = PyReport::new(py);
    let trimmed = regions::keep_regions(&labeled, &keys, target_boundaries, &mut report);
    match report.finish_with(Ok(trimmed))? {
        Some(trimmed) => rings.trimmed(results, &labeled, &trimmed),
        None => Ok(results.clone()),
    }
}

/// Return a sub-mesh with every face that touches at least one vertex in
/// *region_points*.
///
/// Unlike :func:`keep_labeled_points_from_mesh`, which only keeps faces whose
/// vertices *all* belong to the region, a face is taken as soon as one of its
/// vertices does. The result therefore includes the thin ring of
/// neighbouring vertices that share a face with the region, so that meshes of
/// different labels overlap seamlessly when exported side by side.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
///     Mesh to take the region from.
/// region_points : list of (float, float, float)
///     Vertices of the region. Points that are no vertex of *mesh* are
///     ignored.
///
/// Returns
/// -------
/// trimesh.Trimesh
///     The sub-mesh, empty if no point is a vertex of *mesh*.
#[pyfunction]
pub fn extract_region_with_border_faces<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    region_points: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let surface = surface_mesh(mesh)?;
    let points: Vec<[f64; 3]> = listed(region_points)?.extract()?;
    let points: Vec<Point3D> = points.into_iter().map(|[x, y, z]| (x, y, z)).collect();
    let region = VertexLookup::new(&surface).vertices_on_mesh(&points);
    if region.is_empty() {
        return py.import("trimesh")?.getattr("Trimesh")?.call0();
    }
    trimesh(py, &regions::extract_with_border_faces(&surface, &region))
}

/// Cut a side branch off the mesh and the centerline, and close its ostium.
///
/// The branch's vertices are its label from :func:`~multimodars.label_branches`
/// (``results["rca_branches"][branch_id]`` or the LCA's, whichever vessel
/// *centerline* belongs to). Every branch growing out of *branch_id* is
/// removed with it, and so are vertices that only hung on to the mesh through
/// the branch.
///
/// Branch ids are not renumbered: the removed branches are dropped from the
/// vessel's branch labels and from the returned centerline, the other branches
/// keep their id.
///
/// Parameters
/// ----------
/// results : dict
///     Labelled results with ``"mesh"`` and the per-branch labels.
/// centerline : PyCenterline
///     Whole centerline of the vessel the branch belongs to.
/// branch_id : int
///     Side branch to remove (not 0, the main vessel).
/// fill_hole : bool, optional
///     Close the ostium with a patch following the parent vessel's wall
///     (default). With ``False`` the hole stays open and its rim is stored
///     as ``"boundary_points_1"`` / ``"boundary_points"``. A branch that
///     also touches the mesh elsewhere leaves a second opening there
///     (``"boundary_points_2"``), which is closed on its own, on the wall of
///     the nearest remaining branch of the vessel, with a printed warning.
///
/// Returns
/// -------
/// (dict, PyCenterline)
///     A new dict (mesh without the branch, every vertex list updated to it,
///     patch vertices added to the labels most of the ostium rim carries) and
///     the centerline without the removed branches.
///
/// Raises
/// ------
/// ValueError
///     If *branch_id* is 0 or not in *centerline*, or the branches were not
///     labelled.
#[pyfunction]
#[pyo3(signature = (results, centerline, branch_id, fill_hole = true))]
pub fn remove_branch<'py>(
    py: Python<'py>,
    results: &Bound<'py, PyDict>,
    centerline: &PyCenterline,
    branch_id: u32,
    fill_hole: bool,
) -> PyResult<(Bound<'py, PyDict>, PyCenterline)> {
    let (labeled, rings) = labeled_mesh_with_rings(results)?;
    let mut report = PyReport::new(py);
    let removed = regions::remove_branch(
        &labeled,
        &centerline.to_rust_centerline(),
        branch_id,
        fill_hole,
        &mut report,
    );
    let (trimmed, shortened) = report.finish(removed)?;
    let updated = rings.trimmed(results, &labeled, &trimmed)?;
    Ok((updated, PyCenterline::from(shortened)))
}

/// Cut the mesh and its centerline at a slice of the discretized tree, capping the cut.
///
/// Only the slice's plane is taken from *tree* (through the contour's
/// centroid, normal to it), so ``results["mesh"]`` may have been scaled,
/// smoothed or remeshed since :func:`~multimodars.discretize_vessel_tree`.
/// Only the vessel ring around the slice centre is cut, every other part of
/// the mesh crossing the plane is left alone. Ring vertices lie exactly on
/// the plane, and the ring is closed with a flat fan around its centroid, so
/// the end is a clean planar inlet/outlet. Branches leaving the dropped part
/// are dropped with it.
///
/// The centerline is cut at the slice centre on the same side, so its new end
/// point lies exactly on the cap. Branches removed with the dropped part are
/// removed from the centerline and the branch labels too, the others keep
/// their id. *tree* is not changed: its slices beyond the cut are stale.
///
/// Parameters
/// ----------
/// results : dict
///     Results with ``"mesh"`` and its vertex labels.
/// tree : PyDiscretizedVesselTree
///     Discretized tree giving the plane.
/// centerline : PyCenterline
///     Whole centerline of *vessel*, the one *tree* was discretized with.
/// vessel : {"aorta", "rca", "lca"}
///     Vessel to cut: ``tree.discretized_aorta`` or the branch
///     ``tree.<vessel>[branch_id]``.
/// slice_idx : int
///     Index into that vessel's ``contours`` list (negative counts from the
///     distal end). Not the contour ``id``: end slices may have been trimmed.
/// branch_id : int, optional
///     Branch of *vessel* (ignored for the aorta). Default 0, the main vessel.
/// keep : {"larger", "proximal", "distal"}, optional
///     Side of the plane that stays: the one with the larger surface area
///     (default, independent of the centerline direction), or the side
///     against / along the centerline direction.
/// search_radius_factor : float, optional
///     Only the mesh within this multiple of the slice radius from its
///     centre is cut. Raise it if the vessel has widened since discretizing.
/// snap_fraction : float, optional
///     Vertices closer to the plane than this fraction of a crossed edge are
///     moved onto it instead of splitting the edge, avoiding sliver
///     triangles. ``0`` splits every crossed edge.
///
/// Returns
/// -------
/// (dict, PyCenterline, trimesh.Trimesh)
///     A new dict with the cut and capped ``"mesh"`` and every vertex list
///     updated to it (removed vertices dropped, snapped ones moved, the new
///     ring and cap vertices added to the labels the ring's neighbours carry),
///     the cut centerline, and a copy of the cap as its own mesh for export:
///     its vertices are the ring in order, then the centre, with the faces'
///     normals pointing out of the kept mesh.
///
/// Raises
/// ------
/// ValueError
///     If no closed ring of the mesh encloses the slice centre (the plane
///     cuts a junction, choose a slice further from it), the ring does not
///     separate the mesh, or the ring is not star-shaped around its centroid.
///     If the slice centre is further from *centerline* than the slice
///     radius, or the kept part would be cut off from the rest of the
///     centerline.
/// IndexError
///     If *slice_idx* is beyond the slices of the vessel.
#[pyfunction]
#[pyo3(signature = (
    results, tree, centerline, vessel, slice_idx,
    branch_id = 0, keep = "larger", search_radius_factor = 2.0, snap_fraction = 0.2,
))]
pub fn cut_at_slice<'py>(
    py: Python<'py>,
    results: &Bound<'py, PyDict>,
    tree: &PyDiscretizedVesselTree,
    centerline: &PyCenterline,
    vessel: &str,
    slice_idx: isize,
    branch_id: u32,
    keep: &str,
    search_radius_factor: f64,
    snap_fraction: f64,
) -> PyResult<(Bound<'py, PyDict>, PyCenterline, Bound<'py, PyAny>)> {
    let vessel = TreeVessel::from_name(vessel).map_err(PyValueError::new_err)?;
    let branch_id = match vessel {
        TreeVessel::Aorta => 0,
        TreeVessel::Coronary(_) => branch_id,
    };
    let tree = tree.to_native(py)?;
    // What is wrong with the slice is said before anything is read.
    regions::tree_slice(&tree, vessel, branch_id, slice_idx).map_err(slice_error)?;
    let (labeled, rings) = labeled_mesh_with_rings(results)?;
    let labeled = rings.with_seams(labeled);
    let keep = Keep::from_name(keep).map_err(PyValueError::new_err)?;

    let mut report = PyReport::new(py);
    let cut = regions::cut_at_slice(
        &labeled,
        &tree,
        &centerline.to_rust_centerline(),
        vessel,
        slice_idx,
        branch_id,
        keep,
        search_radius_factor,
        snap_fraction,
        &mut report,
    );
    let cut = report.finish_with(cut.map_err(slice_error))?;
    let (updated, _) = rings.cut(results, cut.labeled)?;
    let cap = trimesh(py, &cut.cap)?;
    Ok((updated, PyCenterline::from(cut.centerline), cap))
}

/// A labelled mesh cut by :func:`cut_labelled_mesh`.
///
/// Attributes
/// ----------
/// results : dict
///     The results with the cut ``"mesh"`` and every vertex list updated to it.
/// ring : list of (float, float, float)
///     The ring vertices on the plane, in order.
/// cap : trimesh.Trimesh or None
///     The cap closing the ring (ring in order, then the centre), or ``None``
///     when the cut was left open.
/// kept_side : str
///     ``"proximal"`` or ``"distal"``, the side that stayed.
/// n_kept : int
///     Vertices of the input mesh that stayed.
#[pyclass(name = "LabelledCut")]
pub struct PyLabelledCut {
    #[pyo3(get, set)]
    pub results: Py<PyDict>,
    #[pyo3(get, set)]
    pub ring: Vec<Point3D>,
    #[pyo3(get, set)]
    pub cap: Option<Py<PyAny>>,
    #[pyo3(get, set)]
    pub kept_side: String,
    #[pyo3(get, set)]
    pub n_kept: usize,
}

#[pymethods]
impl PyLabelledCut {
    #[new]
    #[pyo3(signature = (results, ring, cap, kept_side, n_kept))]
    fn new(
        results: Py<PyDict>,
        ring: Vec<Point3D>,
        cap: Option<Py<PyAny>>,
        kept_side: String,
        n_kept: usize,
    ) -> Self {
        Self {
            results,
            ring,
            cap,
            kept_side,
            n_kept,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "LabelledCut(ring={} points, cap={}, kept_side={:?}, n_kept={})",
            self.ring.len(),
            if self.cap.is_some() { "mesh" } else { "None" },
            self.kept_side,
            self.n_kept,
        )
    }
}

/// Cut ``results["mesh"]`` at the plane of *contour* and update the labels.
///
/// See :func:`~multimodars.cut_at_slice` for *keep*, *search_radius_factor*
/// and *snap_fraction*. Removed vertices are dropped from every vertex list
/// and snapped ones moved; the new ring (and cap) vertices join the labels
/// most of the ring's kept neighbours carry. With *cap* ``False`` the ring is
/// left open.
///
/// Parameters
/// ----------
/// results : dict
///     Results with ``"mesh"`` and its vertex labels.
/// contour : PyContour
///     A contour of a discretized tree. Only its plane is used.
/// keep : {"larger", "proximal", "distal"}
///     Side of the plane that stays.
/// search_radius_factor : float, optional
///     Only the mesh within this multiple of the contour radius from its
///     centroid is cut.
/// snap_fraction : float, optional
///     Fraction of a crossed edge within which its end vertex is moved onto
///     the plane.
/// cap : bool, optional
///     Close the ring with a flat fan (default) or leave it open.
///
/// Returns
/// -------
/// LabelledCut
///     The new results, the ring, the cap and which side stayed.
///
/// Raises
/// ------
/// ValueError
///     If no closed ring of the mesh encloses the contour's centroid, the ring
///     does not separate the mesh, or the cap would fold over.
#[pyfunction]
#[pyo3(signature = (
    results, contour, keep,
    search_radius_factor = 2.0, snap_fraction = 0.2, cap = true,
))]
pub fn cut_labelled_mesh<'py>(
    py: Python<'py>,
    results: &Bound<'py, PyDict>,
    contour: PyContour,
    keep: &str,
    search_radius_factor: f64,
    snap_fraction: f64,
    cap: bool,
) -> PyResult<PyLabelledCut> {
    let (labeled, rings) = labeled_mesh_with_rings(results)?;
    let labeled = rings.with_seams(labeled);
    let keep = Keep::from_name(keep).map_err(PyValueError::new_err)?;
    let plane =
        CutPlane::from_contour(&contour.to_rust_contour()?).map_err(PyValueError::new_err)?;
    let cut = regions::cut_labeled_mesh(
        &labeled,
        &plane,
        keep,
        search_radius_factor,
        snap_fraction,
        cap,
    )
    .map_err(PyValueError::new_err)?;

    let (updated, labeled) = rings.cut(results, cut.labeled)?;
    let cap = match &cut.cap {
        Some(cap) => Some(trimesh(py, cap)?.unbind()),
        None => None,
    };
    Ok(PyLabelledCut {
        results: updated.unbind(),
        ring: labeled.coords(&cut.ring),
        cap,
        kept_side: if cut.kept_distal {
            "distal"
        } else {
            "proximal"
        }
        .to_string(),
        n_kept: cut.n_kept,
    })
}

/// Edges that belong to exactly one face, i.e. the open boundary of the mesh.
///
/// Parameters
/// ----------
/// faces : (F, 3) array of int
///     Mesh faces.
///
/// Returns
/// -------
/// (E, 2) array of int
///     The open edges, each with its lower vertex first, in ascending order.
#[pyfunction]
pub fn open_boundary_edges<'py>(
    py: Python<'py>,
    faces: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let faces: Vec<[usize; 3]> = listed(faces)?.extract()?;
    array(py, regions::open_boundary_edges(&faces), "int64", 2)
}

/// Report the open-boundary rings of *faces* in walk order, without changing the mesh.
///
/// Read-only counterpart to :func:`clean_open_boundary`: it reports the rings
/// the faces have, where that function also says which vertices to delete to
/// get clean ones. A ring starts at its lowest vertex and leaves it towards
/// the lower of its two neighbours.
///
/// Parameters
/// ----------
/// faces : (F, 3) array of int
///     Mesh faces.
/// vertices : (N, 3) array of float
///     Mesh vertices.
/// seeds : set of int, optional
///     Vertices on the rims of interest: only rims holding one of them are
///     reported. ``None`` (or empty) reports every rim.
/// target_n : int, optional
///     Reduce the rings to this many by joining them at their nearest ends.
///     ``None`` reports every ring found.
///
/// Returns
/// -------
/// list of list of int
///     Vertex indices of each ring, the largest ring first.
#[pyfunction]
#[pyo3(signature = (faces, vertices, seeds = None, target_n = None))]
pub fn order_boundary_rings(
    faces: &Bound<'_, PyAny>,
    vertices: &Bound<'_, PyAny>,
    seeds: Option<&Bound<'_, PyAny>>,
    target_n: Option<usize>,
) -> PyResult<Vec<Vec<usize>>> {
    let mesh = mesh_of(faces, vertices)?;
    let seeds = indices(seeds)?;
    Ok(regions::order_boundary_rings(
        &mesh.faces,
        &mesh.vertices,
        &seeds,
        target_n,
    ))
}

/// Find the rim vertices that cannot be part of a clean ring.
///
/// Stragglers, dangling hairs, pinch junctions and sharp spikes are returned
/// to be deleted from the mesh, with the rings the mesh has without them.
/// Deleting a vertex removes its faces and so exposes a new rim: the rim is
/// derived again from the remaining faces until nothing more is rejected.
///
/// Parameters
/// ----------
/// faces : (F, 3) array of int
///     Mesh faces, without those of the removed region.
/// vertices : (N, 3) array of float
///     Mesh vertices.
/// seeds : set of int
///     Vertices on the rim of interest, so that other openings (the aorta
///     inlet) are left alone. Empty cleans every rim.
/// target_n : int, optional
///     Number of rings the rim should end up as; surplus rings are joined at
///     their nearest ends, with a printed warning. ``None`` keeps every ring.
/// despike_cos : float, optional
///     A rim vertex whose two edges enclose an angle with a cosine above this
///     is a spike.
/// max_rounds : int, optional
///     Bound on the number of times the rim is derived again.
///
/// Returns
/// -------
/// (set of int, list of list of int)
///     The vertices to delete from the mesh, and the rings in walk order.
#[pyfunction]
#[pyo3(signature = (faces, vertices, seeds, target_n = Some(1), despike_cos = 0.0, max_rounds = 64))]
pub fn clean_open_boundary(
    py: Python<'_>,
    faces: &Bound<'_, PyAny>,
    vertices: &Bound<'_, PyAny>,
    seeds: Option<&Bound<'_, PyAny>>,
    target_n: Option<usize>,
    despike_cos: f64,
    max_rounds: usize,
) -> PyResult<(BTreeSet<usize>, Vec<Vec<usize>>)> {
    let mesh = mesh_of(faces, vertices)?;
    let seeds = indices(seeds)?;
    let settings = CleanSettings {
        target: target_n,
        despike_cos,
        max_rounds,
    };
    let mut report = PyReport::new(py);
    let cleaned =
        regions::clean_open_boundary(&mesh.faces, &mesh.vertices, &seeds, &settings, &mut report);
    report.finish_with(Ok(cleaned))
}

/// Close one boundary ring with a patch that follows the wall of a vessel.
///
/// Meant for the hole a removed side branch leaves on its parent vessel: a
/// flat fan would cut a chord through the parent's lumen. The ring is shrunk
/// towards its centroid in concentric layers, and every layer vertex is pushed
/// radially away from the parent centerline *axis* to the wall radius,
/// interpolated from the ring's own distance to the axis. Only this ring is
/// closed, and the mesh's other open boundaries are left alone.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
///     Mesh with the open ring.
/// ring : list of int
///     Vertex indices of the ring in walk order.
/// axis : (M, 3) array
///     Centerline points of the parent vessel, in order.
///
/// Returns
/// -------
/// (trimesh.Trimesh, (K, 3) array)
///     The patched mesh, and the coordinates of the vertices the patch added.
///     A ring of fewer than three vertices is left open: *mesh* itself comes
///     back, with no added vertices.
///
/// Raises
/// ------
/// IndexError
///     If *ring* names a vertex that is not in *mesh*.
/// ValueError
///     If *axis* is empty.
#[pyfunction]
pub fn fill_ring_on_vessel_wall<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    ring: &Bound<'py, PyAny>,
    axis: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let ring: Vec<usize> = listed(ring)?.extract()?;
    if ring.len() < 3 {
        let none: Vec<[f64; 3]> = Vec::new();
        return Ok((mesh.clone(), array(py, none, "float64", 3)?));
    }
    let surface = surface_mesh(mesh)?;
    let n = surface.vertices.len();
    if let Some(v) = ring.iter().find(|&&v| v >= n) {
        return Err(PyIndexError::new_err(format!(
            "ring vertex {v} is out of bounds for a mesh with {n} vertices"
        )));
    }
    let axis: Vec<[f64; 3]> = listed(axis)?.extract()?;
    if axis.is_empty() {
        return Err(PyValueError::new_err("axis must hold at least one point"));
    }
    let axis: Vec<Vector3<f64>> = axis.into_iter().map(Vector3::from).collect();

    let patched = regions::fill_ring_on_vessel_wall(&surface, &ring, &axis);
    let added: Vec<[f64; 3]> = patched.vertices[n..]
        .iter()
        .map(|v| [v.x, v.y, v.z])
        .collect();
    Ok((trimesh(py, &patched)?, array(py, added, "float64", 3)?))
}
