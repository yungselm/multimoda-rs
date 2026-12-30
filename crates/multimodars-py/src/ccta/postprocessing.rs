//! Bindings for what is done to a stitched mesh afterwards: closing holes, repairing,
//! remeshing and smoothing.
use multimodars::ccta::postprocessing;
use multimodars::report::{Report, Silent};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::results::{surface_mesh, trimesh};
use crate::report::PyReport;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(manual_hole_fill, m)?)?;
    m.add_function(wrap_pyfunction!(fix_and_remesh_stitched_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(postprocess_stitched_mesh, m)?)?;
    Ok(())
}

/// Fill holes by fan-triangulating each boundary loop to its centroid.
///
/// One centroid vertex per loop, weighted by edge length, and fan faces wound
/// like the faces around the loop.  Afterwards the faces are made to wind
/// consistently and closed parts to face outward, as
/// ``trimesh.Trimesh.fix_normals`` does.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
///     Mesh with open boundary loops.
///
/// Returns
/// -------
/// trimesh.Trimesh
///     A new mesh with every loop closed.  The vertices of *mesh* come first,
///     in their order, then one vertex per loop.
#[pyfunction]
pub fn manual_hole_fill<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let surface = surface_mesh(mesh)?;
    trimesh(py, &postprocessing::manual_hole_fill(&surface))
}

/// How often to go through the remeshing steps, which cannot be a negative number of times.
fn iterations(remesh_iterations: i64) -> PyResult<usize> {
    usize::try_from(remesh_iterations).map_err(|_| {
        PyValueError::new_err(format!(
            "remesh_iterations cannot be negative, got {remesh_iterations}"
        ))
    })
}

/// Fill holes and remesh a stitched mesh.
///
/// Steps
/// -----
/// 1. Repair non-manifold edges/vertices: at most two faces at an edge (the
///    smallest of more go), one fan of faces at a vertex, no face twice and
///    none without area.
/// 2. Close holes - flat fill (all holes of up to 1000 edges).
/// 3. Isotropic remesh to ``target_edge_length_mm``.  Edges where the surface
///    bends by more than 30 degrees are kept.
/// 4. Make the faces wind consistently and face outward; if the mesh is not
///    watertight then, repair and close holes once more.
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
///     Input trimesh (the stitched surface).
/// target_edge_length_mm : float, optional
///     Target edge length in mm for the isotropic remesh.  If ``None``,
///     uses the 25th-percentile edge length of the input mesh (preserves
///     the fine IV-mesh resolution as reference).
/// remesh_iterations : int, optional
///     Number of isotropic remeshing iterations (default 10).
/// verbose : bool, optional
///     Print progress info.
///
/// Returns
/// -------
/// trimesh.Trimesh
///     The remeshed surface, a new mesh.
///
/// Raises
/// ------
/// ValueError
///     If *mesh* has no faces or none with an area, if
///     ``target_edge_length_mm`` is not above 0, or if ``remesh_iterations`` is
///     negative.
#[pyfunction]
#[pyo3(signature = (mesh, *, target_edge_length_mm=None, remesh_iterations=10, verbose=false))]
pub fn fix_and_remesh_stitched_mesh<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    target_edge_length_mm: Option<f64>,
    remesh_iterations: i64,
    verbose: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let surface = surface_mesh(mesh)?;
    let iterations = iterations(remesh_iterations)?;
    let mut printed = PyReport::new(py);
    let mut silent = Silent;
    let report: &mut dyn Report = if verbose { &mut printed } else { &mut silent };
    let remeshed = postprocessing::fix_and_remesh_stitched_mesh(
        &surface,
        target_edge_length_mm,
        iterations,
        report,
    );
    trimesh(py, &printed.finish(remeshed)?)
}

/// Remesh and smooth a stitched mesh.
///
/// A separate, explicit step from :func:`~multimodars.ccta.stitch` - call this
/// on its result when the heavier remesh/smooth pass is wanted.  The mesh is
/// remeshed as by :func:`fix_and_remesh_stitched_mesh` and then smoothed with
/// ten steps of the Taubin filter (``trimesh.smoothing.filter_taubin``).
///
/// Parameters
/// ----------
/// mesh : trimesh.Trimesh
///     Input stitched mesh.
/// target_edge_length_mm : float, optional
///     Passed to :func:`fix_and_remesh_stitched_mesh`.
/// remesh_iterations : int, optional
///     Passed to :func:`fix_and_remesh_stitched_mesh`.
/// lamb : float, optional
///     How far a vertex moves towards the mean of its neighbours in every
///     first smoothing step, as a fraction of the way (default 0.5).
/// nu : float, optional
///     How far it moves back out in every second step (default 0.5).
/// verbose : bool, optional
///     Passed to :func:`fix_and_remesh_stitched_mesh`.
///
/// Returns
/// -------
/// trimesh.Trimesh
///     The remeshed and smoothed surface, a new mesh.
///
/// Raises
/// ------
/// ValueError
///     As :func:`fix_and_remesh_stitched_mesh`.
#[pyfunction]
#[pyo3(signature = (mesh, *, target_edge_length_mm=None, remesh_iterations=10, lamb=0.5, nu=0.5, verbose=false))]
pub fn postprocess_stitched_mesh<'py>(
    py: Python<'py>,
    mesh: &Bound<'py, PyAny>,
    target_edge_length_mm: Option<f64>,
    remesh_iterations: i64,
    lamb: f64,
    nu: f64,
    verbose: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let surface = surface_mesh(mesh)?;
    let iterations = iterations(remesh_iterations)?;
    let mut printed = PyReport::new(py);
    let mut silent = Silent;
    let report: &mut dyn Report = if verbose { &mut printed } else { &mut silent };
    let smoothed = postprocessing::postprocess_stitched_mesh(
        &surface,
        target_edge_length_mm,
        iterations,
        lamb,
        nu,
        report,
    );
    trimesh(py, &printed.finish(smoothed)?)
}
