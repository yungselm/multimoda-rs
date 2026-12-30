//! Bindings for the CCTA workflow in four calls: `label`, `scale`, `stitch` and
//! `create_wall_mesh` of the Python module `multimodars.ccta`.
//!
//! Each reads the `results` dictionary once, runs the pipeline of the core and writes the
//! dictionary the single steps of the pipeline would have left.
use super::centerlines::load_centerline;
use super::labeling::{ccta_mesh, label_settings};
use super::regions::names;
use super::results::{array, labeled_mesh_with_rings, new_results_in_steps, trimesh};
use super::scaling::{native_frames, sync_results_to_mesh, vessel_named};
use super::stitching::{stitch_labels, stitched_results, TreeInput};
use crate::report::PyReport;
use crate::types::{PyCenterline, PyDiscretizedVesselTree, PyFrame, PyGeometry};
use multimodars::ccta::labeled_mesh::Vessel;
use multimodars::ccta::pipeline::{self, PipelineError};
use multimodars::ccta::stitching::stitch::{StitchSettings, StitchTree};
use multimodars::types::native::Centerline;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(label, m)?)?;
    m.add_function(wrap_pyfunction!(scale, m)?)?;
    m.add_function(wrap_pyfunction!(stitch, m)?)?;
    m.add_function(wrap_pyfunction!(create_wall_mesh, m)?)?;
    Ok(())
}

/// A label the results do not have is a `KeyError`, as it was when Python looked it up.
fn pipeline_error(error: PipelineError) -> PyErr {
    match error {
        PipelineError::MissingLabel(name) => PyKeyError::new_err(name),
        PipelineError::Failed(message) => PyValueError::new_err(message),
    }
}

/// Label the vertices of a CCTA mesh: aorta, coronaries, branches and pullback regions.
///
/// The computation behind :func:`multimodars.ccta.label`, which documents the parameters.
/// The centerlines are loaded in the order aorta, RCA, LCA, then the mesh. The frames are
/// only read if a vessel has an acute takeoff.
///
/// Returns
/// -------
/// tuple
///     The results dictionary and the aorta, RCA and LCA centerlines as they were used,
///     oriented.
#[pyfunction]
#[pyo3(signature = (
    path_ccta_geometry, path_centerline_aorta, path_centerline_rca, path_centerline_lca,
    aligned_frames,
    acute_takeoff_rca = false, acute_takeoff_lca = false,
    range_mm_takeoff_rca = 60.0, range_mm_takeoff_lca = 60.0,
    step_size_mm = 1.0,
    bounding_sphere_radius_mm_rca = 3.0, bounding_sphere_radius_mm_lca = 3.0,
    tolerance_float = 1e-6,
    branch_id = 0,
    bounding_sphere_radius_mm_branches = 3.0,
))]
#[allow(clippy::too_many_arguments)]
pub fn label<'py>(
    py: Python<'py>,
    path_ccta_geometry: &Bound<'py, PyAny>,
    path_centerline_aorta: &Bound<'py, PyAny>,
    path_centerline_rca: &Bound<'py, PyAny>,
    path_centerline_lca: &Bound<'py, PyAny>,
    aligned_frames: &Bound<'py, PyAny>,
    acute_takeoff_rca: bool,
    acute_takeoff_lca: bool,
    range_mm_takeoff_rca: f64,
    range_mm_takeoff_lca: f64,
    step_size_mm: f64,
    bounding_sphere_radius_mm_rca: f64,
    bounding_sphere_radius_mm_lca: f64,
    tolerance_float: f64,
    branch_id: u32,
    bounding_sphere_radius_mm_branches: f64,
) -> PyResult<(Bound<'py, PyDict>, PyCenterline, PyCenterline, PyCenterline)> {
    let loaded = |source: &Bound<'py, PyAny>, name: &str| -> PyResult<Centerline> {
        Ok(load_centerline(py, source, name)?
            .borrow()
            .to_rust_centerline())
    };
    let aorta = loaded(path_centerline_aorta, "Aorta")?;
    let rca = loaded(path_centerline_rca, "RCA")?;
    let lca = loaded(path_centerline_lca, "LCA")?;
    let settings = label_settings(
        (acute_takeoff_rca, acute_takeoff_lca),
        (range_mm_takeoff_rca, range_mm_takeoff_lca),
        step_size_mm,
        (bounding_sphere_radius_mm_rca, bounding_sphere_radius_mm_lca),
        tolerance_float,
    );
    let frames = if acute_takeoff_rca || acute_takeoff_lca {
        native_frames(&aligned_frames.extract::<Vec<PyFrame>>()?)?
    } else {
        Vec::new()
    };

    let mut report = PyReport::new(py);
    let (surface, mesh) = ccta_mesh(py, path_ccta_geometry, &mut report)?;
    let labelled = pipeline::label(
        surface,
        &aorta,
        &rca,
        &lca,
        &frames,
        &settings,
        bounding_sphere_radius_mm_branches,
        branch_id,
        &mut report,
    );
    let labelled = report.finish(labelled)?;
    Ok((
        new_results_in_steps(&mesh, &labelled.labeled)?,
        PyCenterline::from(&labelled.centerline_aorta),
        PyCenterline::from(&labelled.centerline_rca),
        PyCenterline::from(&labelled.centerline_lca),
    ))
}

/// Scale the distal, aortic and proximal regions of the mesh to the pullback.
///
/// The computation behind :func:`multimodars.ccta.scale`, which documents the parameters.
/// ``results`` is not changed: the mesh of the returned dictionary is a copy with the
/// vertices moved, and every list of points follows it as
/// :func:`multimodars.sync_results_to_mesh` moves it.
#[pyfunction]
#[pyo3(signature = (results, cl_vessel, cl_aorta, aligned_frames, vessel = None))]
pub fn scale<'py>(
    py: Python<'py>,
    results: &Bound<'py, PyDict>,
    cl_vessel: &PyCenterline,
    cl_aorta: &PyCenterline,
    aligned_frames: Vec<PyFrame>,
    vessel: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let vessel = vessel_named(vessel)?;
    let mesh = results
        .get_item("mesh")?
        .ok_or_else(|| PyKeyError::new_err("mesh"))?;
    // Points that are no vertex of the mesh are left out, as the single steps leave them out.
    let (mut labeled, _) = labeled_mesh_with_rings(results)?;
    let frames = native_frames(&aligned_frames)?;

    let mut report = PyReport::new(py);
    let scaled = pipeline::scale(
        &mut labeled,
        &cl_vessel.to_rust_centerline(),
        &cl_aorta.to_rust_centerline(),
        &frames,
        vessel,
        &mut report,
    );
    report.finish_with(scaled.map_err(pipeline_error))?;

    let rows: Vec<[f64; 3]> = labeled
        .mesh
        .vertices
        .iter()
        .map(|v| [v.x, v.y, v.z])
        .collect();
    let moved = mesh.call_method0("copy")?;
    // Assigning the array clears the cache of the mesh.
    moved.setattr("vertices", array(py, rows, "float64", 3)?)?;
    sync_results_to_mesh(results, &mesh, &moved)
}

/// Remove labelled regions from the mesh and stitch the intravascular geometry in.
///
/// The computation behind :func:`multimodars.ccta.stitch`, which documents the parameters.
/// The returned dictionary is what
/// :func:`multimodars.ccta.stitching.stitch_ccta_to_intravascular` returns for the results
/// of the removal, its mesh hole-filled. ``results`` is not changed, unless the regions hold
/// no vertex: then it is stitched as it is and updated.
#[pyfunction]
#[pyo3(signature = (
    results, geometry, region_remove = None, prox_start_mode = "highest_z",
    dist_start_mode = "nearest_iv", tree = None, centerlines = None,
    branch_cut_slices = None, proximal_cut_slice = None, distal_cut_slice = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn stitch<'py>(
    py: Python<'py>,
    results: &Bound<'py, PyDict>,
    geometry: PyRef<'py, PyGeometry>,
    region_remove: Option<&Bound<'py, PyAny>>,
    prox_start_mode: &str,
    dist_start_mode: &str,
    tree: Option<PyRef<'py, PyDiscretizedVesselTree>>,
    centerlines: Option<&Bound<'py, PyAny>>,
    branch_cut_slices: Option<&Bound<'py, PyAny>>,
    proximal_cut_slice: Option<i64>,
    distal_cut_slice: Option<i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let keys = match region_remove {
        Some(keys) => names(keys)?,
        None => vec![
            "anomalous_points".to_string(),
            "proximal_points".to_string(),
        ],
    };
    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
    let input = TreeInput::new(py, tree.as_ref(), centerlines, branch_cut_slices)?;
    let by_vessel: BTreeMap<Vessel, &Centerline> =
        input.centerlines.iter().map(|(v, c)| (*v, c)).collect();
    let with_tree = input.tree.as_ref().map(|tree| StitchTree {
        tree,
        centerlines: &by_vessel,
    });
    let (labeled, rings) = stitch_labels(results, with_tree.is_some())?;
    let settings = StitchSettings {
        prox_highest_z: prox_start_mode == "highest_z",
        dist_highest_z: dist_start_mode == "highest_z",
        branch_cut_slices: input.branch_cut_slices.clone(),
        proximal_cut_slice,
        distal_cut_slice,
        ..StitchSettings::default()
    };

    let mut report = PyReport::new(py);
    let made = pipeline::stitch(
        &labeled,
        &geometry.to_rust_geometry()?,
        &keys,
        with_tree.as_ref(),
        &settings,
        &mut report,
    );
    let made = report.finish(made)?;

    // The results of the removal are a copy; what held no vertex to remove is as it was.
    let (results, labeled, rings) = match &made.removed {
        Some(removed) => (
            rings.trimmed(results, &labeled, removed)?,
            removed,
            rings.after_trim(&labeled, removed),
        ),
        None => (results.clone(), &labeled, rings),
    };
    let stored = with_tree.is_some().then_some(&rings);
    let (stitched, _parts) = stitched_results(
        py,
        &results,
        labeled,
        stored,
        &made.stitched,
        with_tree.is_some(),
    )?;
    Ok(stitched)
}

/// Build a mesh of the vessel walls from the aorta and the two coronaries.
///
/// The computation behind :func:`multimodars.ccta.create_wall_mesh`, which documents the
/// parameters. ``results`` is changed in place and returned: its mesh is replaced, its
/// labels stay as they are.
#[pyfunction]
#[pyo3(signature = (
    frames, cl_aorta, cl_rca, cl_lca, results, aortic_scaling = None, coronary_scaling = 1.0,
))]
#[allow(clippy::too_many_arguments)]
pub fn create_wall_mesh<'py>(
    py: Python<'py>,
    frames: Option<Vec<PyFrame>>,
    cl_aorta: &PyCenterline,
    cl_rca: &PyCenterline,
    cl_lca: &PyCenterline,
    results: Bound<'py, PyDict>,
    aortic_scaling: Option<f64>,
    coronary_scaling: f64,
) -> PyResult<Bound<'py, PyDict>> {
    if frames.is_none() && aortic_scaling.is_none() {
        return Err(PyValueError::new_err(
            "Either provide frames or aortic scaling",
        ));
    }
    let (labeled, _) = labeled_mesh_with_rings(&results)?;
    let frames = frames.as_deref().map(native_frames).transpose()?;

    let mut report = PyReport::new(py);
    let wall = pipeline::create_wall_mesh(
        &labeled,
        frames.as_deref(),
        &cl_aorta.to_rust_centerline(),
        &cl_rca.to_rust_centerline(),
        &cl_lca.to_rust_centerline(),
        aortic_scaling,
        coronary_scaling,
        &mut report,
    );
    let wall = report.finish_with(wall.map_err(pipeline_error))?;
    results.set_item("mesh", trimesh(py, &wall)?)?;
    Ok(results)
}
