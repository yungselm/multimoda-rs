//! Bindings for reading and writing geometry files.
use std::path::PathBuf;

use crate::ccta::results::{labels_on, trimesh};
use crate::report::PyReport;
use crate::types::PyCenterline;
use multimodars::io::read_geometrical::{self, ReadMeshError};
use multimodars::io::write_geometries::{self, ExportError};
use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(centerline_to_obj, m)?)?;
    m.add_function(wrap_pyfunction!(export_section_stl, m)?)?;
    Ok(())
}

/// `path` as `pathlib.Path(path)` writes it, which is how the messages name a file.
pub fn python_path(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<PathBuf> {
    let path = py.import("pathlib")?.getattr("Path")?.call1((path,))?;
    Ok(PathBuf::from(path.str()?.to_string()))
}

/// The Python error for a mesh file that could not be read.
pub fn read_mesh_error(error: ReadMeshError) -> PyErr {
    match error {
        ReadMeshError::NotFound(message) => PyFileNotFoundError::new_err(message),
        ReadMeshError::Unreadable(message) => PyRuntimeError::new_err(message),
    }
}

/// Load a mesh from an STL file and attempt lightweight repairs.
///
/// - Accepts Path or str.
/// - The file is a binary or a text STL file. The solids of a text file become one mesh.
/// - Performs basic cleanups and attempts to fill small holes.
/// - Returns a Trimesh even if not watertight (warns in that case).
///
/// Parameters
/// ----------
/// path : Path or str
///     The STL file.
///
/// Returns
/// -------
/// trimesh.Trimesh
///     The mesh: vertices of the file that agree to eight decimals are one
///     vertex, double faces and faces without area are removed, the faces
///     wind consistently and outwards, and holes of three or four edges are
///     closed.
///
/// Raises
/// ------
/// FileNotFoundError
///     If there is no file at *path*.
/// RuntimeError
///     If the file is not an STL file or cannot be read.
///
/// Warns
/// -----
/// RuntimeWarning
///     If the mesh is not watertight after the repairs.
#[pyfunction]
pub fn read_mesh<'py>(py: Python<'py>, path: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let path = python_path(py, path)?;
    let mut report = PyReport::with_runtime_warnings(py);
    let mesh = read_geometrical::read_mesh(&path, &mut report);
    let mesh = report.finish_with(mesh.map_err(read_mesh_error))?;
    trimesh(py, &mesh)
}

/// Write out a centerline as an OBJ with:
///   - vertex positions (v x y z)
///   - vertex normals (vn nx ny nz), if normals are set
///   - a single poly-line (l 1 2 3 ... N)
///
/// Parameters
/// ----------
/// cl : PyCenterline
///     The centerline to write. Points with a coordinate that is not finite
///     are left out.
/// filename : str or Path
///     Path to write (e.g. "my_centerline.obj").
///
/// Raises
/// ------
/// TypeError
///     If *cl* is not a PyCenterline.
/// OSError
///     If the file cannot be written.
#[pyfunction]
pub fn centerline_to_obj(py: Python<'_>, cl: &PyCenterline, filename: PathBuf) -> PyResult<()> {
    let mut report = PyReport::new(py);
    let written =
        write_geometries::centerline_to_obj(&cl.to_rust_centerline(), &filename, &mut report);
    report.finish_with(written.map_err(PyErr::from))
}

/// Export the mesh (or a labeled sub-region) as an STL file.
///
/// Parameters
/// ----------
/// results : dict
///     Labeled results dictionary containing ``"mesh"`` and the point-label
///     lists produced by :func:`multimodars.ccta.label` / :func:`multimodars.ccta.scale`.
/// type : str, optional
///     Which region to export.  One of:
///
///     * ``"all"``   - the full mesh as-is.
///     * ``"aorta"`` - only the aorta region.
///     * ``"rca"``   - only the RCA region (includes adjacent aorta ring).
///     * ``"lca"``   - only the LCA region (includes adjacent aorta ring).
///
///     Default is ``"all"``.
/// output_dir : Path, str, or None, optional
///     Directory in which to write the STL file.  Defaults to the current
///     working directory when ``None``.
///
/// Raises
/// ------
/// ValueError
///     If *type* is none of the four regions.
/// KeyError
///     If *results* has no ``"mesh"``.
/// OSError
///     If the directory cannot be made or the file not be written.
#[pyfunction]
#[pyo3(signature = (results, r#type = "all", output_dir = None))]
pub fn export_section_stl(
    py: Python<'_>,
    results: &Bound<'_, PyDict>,
    r#type: &str,
    output_dir: Option<PathBuf>,
) -> PyResult<()> {
    let mesh = results
        .get_item("mesh")?
        .ok_or_else(|| PyKeyError::new_err("mesh"))?;
    let labeled = labels_on(&mesh, results)?;
    let output_dir = output_dir.unwrap_or_else(|| PathBuf::from("."));
    let mut report = PyReport::new(py);
    let written = write_geometries::export_section_stl(&labeled, r#type, &output_dir, &mut report);
    report.finish_with(match written {
        Ok(_) => Ok(()),
        Err(ExportError::Io(error)) => Err(PyErr::from(error)),
        Err(error @ ExportError::UnknownType(_)) => Err(PyValueError::new_err(error.to_string())),
    })
}
