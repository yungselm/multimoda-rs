//! Bindings for labeling a mesh: which vertices belong to the aorta, the coronaries, their
//! branches and the pullback segment. The mesh itself is not changed.
use std::collections::{HashMap, HashSet};

use super::results::{labeled_mesh, new_results, surface_mesh, trimesh, write_labels, Labels};
use crate::io::{python_path, read_mesh_error};
use crate::report::PyReport;
use crate::types::{PyCenterline, PyFrame};
use multimodars::ccta::discretizing::SurfaceMesh;
use multimodars::ccta::labeled_mesh::Vessel;
use multimodars::ccta::labeling::{self, coronary, topology, CoronarySettings, LabelSettings};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Point3D = (f64, f64, f64);
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(label_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(label_branches, m)?)?;
    m.add_function(wrap_pyfunction!(label_branches_pair, m)?)?;
    m.add_function(wrap_pyfunction!(label_anomalous_region, m)?)?;
    m.add_function(wrap_pyfunction!(find_centerline_bounded_points, m)?)?;
    m.add_function(wrap_pyfunction!(build_adjacency_map, m)?)?;
    Ok(())
}

/// The settings of the labelling from the arguments of the Python functions, each pair being
/// `(rca, lca)`.
pub(super) fn label_settings(
    acute_takeoff: (bool, bool),
    range_mm_takeoff: (f64, f64),
    step_size_mm: f64,
    bounding_sphere_radius_mm: (f64, f64),
    tolerance_float: f64,
) -> LabelSettings {
    LabelSettings {
        rca: CoronarySettings {
            sphere_radius_mm: bounding_sphere_radius_mm.0,
            acute_takeoff: acute_takeoff.0,
            takeoff_range_mm: range_mm_takeoff.0,
        },
        lca: CoronarySettings {
            sphere_radius_mm: bounding_sphere_radius_mm.1,
            acute_takeoff: acute_takeoff.1,
            takeoff_range_mm: range_mm_takeoff.1,
        },
        step_size_mm,
        tolerance: tolerance_float,
    }
}

/// The CCTA mesh from `source`, a `trimesh.Trimesh` or the path of an STL file: as the core
/// takes it and as the results hold it (the object passed in, or the mesh read).
///
/// What reading the file warns about is a `RuntimeWarning`, as it is in `read_mesh`; a given
/// mesh is announced on `report`.
pub(super) fn ccta_mesh<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    report: &mut PyReport<'py>,
) -> PyResult<(SurfaceMesh, Bound<'py, PyAny>)> {
    if source.is_instance(&py.import("trimesh")?.getattr("Trimesh")?)? {
        let surface = surface_mesh(source)?;
        labeling::provided_ccta_mesh(&surface, report);
        return Ok((surface, source.clone()));
    }
    let path = python_path(py, source)?;
    let mut reading = PyReport::with_runtime_warnings(py);
    let read = labeling::read_ccta_mesh(&path, &mut reading);
    let surface = reading.finish_with(read.map_err(read_mesh_error))?;
    let mesh = trimesh(py, &surface)?;
    Ok((surface, mesh))
}

/// Label the vertices of a mesh as aorta, RCA or LCA.
///
/// The computation behind :func:`multimodars.label_geometry`, which documents the
/// parameters.
///
/// Parameters
/// ----------
/// path_ccta_geometry : Path, str or trimesh.Trimesh
///     The CCTA surface mesh, or the STL file to read it from with
///     :func:`multimodars.io.read_geometrical.read_mesh`.
/// centerline_aorta, centerline_rca, centerline_lca : PyCenterline
///     Prepared centerlines.
///
/// Returns
/// -------
/// dict
///     ``"mesh"`` (the object passed in, or the mesh read) and the vertex lists ``"aorta_points"``,
///     ``"rca_points"``, ``"lca_points"``, ``"rca_removed_points"`` and
///     ``"lca_removed_points"``, each in the order of the mesh vertices.
#[pyfunction]
#[pyo3(signature = (
    path_ccta_geometry, centerline_aorta, centerline_rca, centerline_lca,
    acute_takeoff_rca = false, acute_takeoff_lca = false,
    range_mm_takeoff_rca = 60.0, range_mm_takeoff_lca = 60.0,
    step_size_mm = 1.0,
    bounding_sphere_radius_mm_rca = 3.0, bounding_sphere_radius_mm_lca = 3.0,
    tolerance_float = 1e-6,
))]
pub fn label_geometry<'py>(
    py: Python<'py>,
    path_ccta_geometry: &Bound<'py, PyAny>,
    centerline_aorta: &PyCenterline,
    centerline_rca: &PyCenterline,
    centerline_lca: &PyCenterline,
    acute_takeoff_rca: bool,
    acute_takeoff_lca: bool,
    range_mm_takeoff_rca: f64,
    range_mm_takeoff_lca: f64,
    step_size_mm: f64,
    bounding_sphere_radius_mm_rca: f64,
    bounding_sphere_radius_mm_lca: f64,
    tolerance_float: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = label_settings(
        (acute_takeoff_rca, acute_takeoff_lca),
        (range_mm_takeoff_rca, range_mm_takeoff_lca),
        step_size_mm,
        (bounding_sphere_radius_mm_rca, bounding_sphere_radius_mm_lca),
        tolerance_float,
    );
    let mut report = PyReport::new(py);
    let (surface, mesh) = ccta_mesh(py, path_ccta_geometry, &mut report)?;
    let labeled = labeling::label_geometry(
        surface,
        &centerline_aorta.to_rust_centerline(),
        &centerline_rca.to_rust_centerline(),
        &centerline_lca.to_rust_centerline(),
        &settings,
        &mut report,
    );
    new_results(&mesh, &report.finish(labeled)?)
}

/// Split a coronary's vertices into one label per centerline branch.
///
/// The computation behind :func:`multimodars.label_branches`, which documents the
/// parameters. ``results`` is changed in place and returned.
#[pyfunction]
#[pyo3(signature = (centerline, results, vessel = None, bounding_sphere_radius_mm = 3.0))]
pub fn label_branches<'py>(
    py: Python<'py>,
    centerline: &PyCenterline,
    results: Bound<'py, PyDict>,
    vessel: Option<&str>,
    bounding_sphere_radius_mm: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let vessel = match vessel {
        None => None,
        Some(name) => {
            let vessel = Vessel::from_name(name).ok_or_else(|| {
                PyValueError::new_err(format!("vessel must be 'rca' or 'lca', got '{name}'"))
            })?;
            if !results.contains(vessel.points_region())? {
                return Err(PyKeyError::new_err(vessel.points_region()));
            }
            Some(vessel)
        }
    };
    let mut labeled = labeled_mesh(&results)?;
    let before = Labels::of(&labeled);
    let mut report = PyReport::new(py);
    let labelled = labeling::label_branches(
        &mut labeled,
        &centerline.to_rust_centerline(),
        vessel,
        bounding_sphere_radius_mm,
        &mut report,
    );
    report.finish(labelled)?;
    write_labels(&results, &before, &labeled)?;
    Ok(results)
}

/// Split both coronaries' vertices into one label per centerline branch.
///
/// The computation behind :func:`multimodars.label_branches_pair`, which documents the
/// parameters: :func:`label_branches` for the RCA, then for the LCA. ``results`` is changed
/// in place and returned, and left as it was if either vessel fails.
#[pyfunction]
#[pyo3(signature = (rca_cl, lca_cl, results, bounding_sphere_radius_mm = 3.0))]
pub fn label_branches_pair<'py>(
    py: Python<'py>,
    rca_cl: &PyCenterline,
    lca_cl: &PyCenterline,
    results: Bound<'py, PyDict>,
    bounding_sphere_radius_mm: f64,
) -> PyResult<Bound<'py, PyDict>> {
    for vessel in Vessel::ALL {
        if !results.contains(vessel.points_region())? {
            return Err(PyKeyError::new_err(vessel.points_region()));
        }
    }
    let mut labeled = labeled_mesh(&results)?;
    let before = Labels::of(&labeled);
    let mut report = PyReport::new(py);
    let labelled = labeling::label_branches_pair(
        &mut labeled,
        &rca_cl.to_rust_centerline(),
        &lca_cl.to_rust_centerline(),
        bounding_sphere_radius_mm,
        &mut report,
    );
    report.finish(labelled)?;
    write_labels(&results, &before, &labeled)?;
    Ok(results)
}

/// Split the pullback branch into proximal, anomalous and distal regions.
///
/// The computation behind :func:`multimodars.label_anomalous_region`, which documents the
/// parameters. ``results`` is changed in place and returned.
#[pyfunction]
#[pyo3(signature = (centerline, frames, results, branch_id = 0))]
pub fn label_anomalous_region<'py>(
    py: Python<'py>,
    centerline: &PyCenterline,
    frames: Vec<PyFrame>,
    results: Bound<'py, PyDict>,
    branch_id: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let frames: Vec<multimodars::types::native::frame::Frame> = frames
        .into_iter()
        .map(|f| f.to_rust_frame())
        .collect::<Result<_, _>>()?;
    let mut labeled = labeled_mesh(&results)?;
    let before = Labels::of(&labeled);
    let mut report = PyReport::new(py);
    let labelled = labeling::label_anomalous_region(
        &mut labeled,
        &centerline.to_rust_centerline(),
        &frames,
        branch_id,
        &mut report,
    );
    report.finish(labelled)?;
    write_labels(&results, &before, &labeled)?;
    Ok(results)
}

/// Find points bounded by spheres along a coronary vessel centerline.
///
/// Parameters
/// ----------
/// centerline : PyCenterline
///     Centerline of the vessel.
/// points : list of tuple of float
///     List of ``(x, y, z)`` point coordinates.
/// radius : float
///     Radius of the bounding spheres around each centerline point.
///
/// Returns
/// -------
/// bounded_points : list of tuple of float
///     Filtered points that are inside the bounding spheres.
///
/// Examples
/// --------
/// >>> import multimodars as mm
/// >>>
/// >>> # Load centerline and point cloud
/// >>> centerline = mm.load_centerline("path/to/centerline.json")
/// >>> points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), ...]  # or mesh.vertices.tolist()
/// >>>
/// >>> # Find points bounded by centerline spheres
/// >>> bounded_points = mm.find_centerline_bounded_points(centerline, points, 2.0)
/// >>> print(f"Found {len(bounded_points)} points inside vessel bounds")
#[pyfunction]
#[pyo3(signature = (centerline, points, radius))]
pub fn find_centerline_bounded_points(
    centerline: PyCenterline,
    points: Vec<Point3D>,
    radius: f64,
) -> PyResult<Vec<Point3D>> {
    let rust_centerline = centerline.to_rust_centerline();

    let result_points = coronary::find_centerline_bounded_points(rust_centerline, &points, radius)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    Ok(result_points)
}

/// Build a vertex adjacency map from a triangle mesh face list.
///
/// For each triangle face, all three undirected edges are recorded so that
/// every vertex maps to the set of vertices it shares an edge with.
///
/// Parameters
/// ----------
/// faces : list of list of int
///     Triangle faces, each represented as a three-element array of vertex
///     indices ``[v0, v1, v2]``.
///
/// Returns
/// -------
/// adjacency_map : dict of int to set of int
///     Mapping from each vertex index to the set of its directly connected
///     neighbour vertex indices.
///
/// Examples
/// --------
/// >>> import multimodars as mm
/// >>>
/// >>> faces = [[0, 1, 2], [1, 2, 3]]
/// >>> adj = mm.build_adjacency_map(faces)
/// >>> print(adj[1])  # {0, 2, 3}
#[pyfunction]
pub fn build_adjacency_map(faces: Vec<[usize; 3]>) -> HashMap<usize, HashSet<usize>> {
    topology::build_adjacency_map(&faces)
}
