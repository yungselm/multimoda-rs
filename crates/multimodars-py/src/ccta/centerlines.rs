//! Bindings for loading a centerline and preparing it for the CCTA steps.
use std::path::Path;

use crate::report::PyReport;
use crate::types::PyCenterline;
use multimodars::ccta::centerline_prep::{self, PrepareSettings};
use multimodars::intravascular::io::input::CenterlineFileError;
use multimodars::report::Report;
use multimodars::types::native::Centerline;
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(load_centerline, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_centerline, m)?)?;
    m.add_function(wrap_pyfunction!(numpy_to_centerline, m)?)?;
    m.add_function(wrap_pyfunction!(find_sharp_angles, m)?)?;
    Ok(())
}

/// Find the sharp angles of a centerline branch and say how many there are.
///
/// The computation behind :func:`multimodars.find_sharp_angles`, which documents
/// the parameters.
#[pyfunction]
#[pyo3(signature = (cl, branch_id, cos_threshold = 0.0))]
fn find_sharp_angles(
    py: Python<'_>,
    cl: PyRef<'_, PyCenterline>,
    branch_id: u32,
    cos_threshold: f64,
) -> PyResult<Vec<usize>> {
    let mut report = PyReport::new(py);
    let positions = cl
        .to_rust_centerline()
        .find_sharp_angles(branch_id, cos_threshold);
    report.info(&format!(
        "Branch {branch_id}: {} sharp angle(s) at point_index {positions:?}",
        positions.len()
    ));
    report.finish(Ok(positions))
}

/// The rows of an ``(N, 3)`` array, read with ``numpy.asarray(arr, dtype=float)``.
fn points_of_array(py: Python<'_>, arr: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 3]>> {
    let numpy = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", py.get_type::<pyo3::types::PyFloat>())?;
    let arr = numpy.call_method("asarray", (arr,), Some(&kwargs))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape.len() != 2 || shape[1] != 3 {
        return Err(PyValueError::new_err("Input must be a (N,3) array"));
    }
    arr.call_method0("tolist")?.extract()
}

fn centerline_of_array(
    py: Python<'_>,
    arr: &Bound<'_, PyAny>,
    aortic: bool,
) -> PyResult<Centerline> {
    Centerline::from_coordinates(&points_of_array(py, arr)?, aortic).map_err(PyValueError::new_err)
}

/// Build a centerline from an array of points.
///
/// The computation behind :func:`multimodars.numpy_to_centerline`, which documents the
/// parameters.
#[pyfunction]
#[pyo3(signature = (arr, aortic = false))]
pub fn numpy_to_centerline(
    py: Python<'_>,
    arr: &Bound<'_, PyAny>,
    aortic: bool,
) -> PyResult<PyCenterline> {
    Ok(PyCenterline::from(&centerline_of_array(py, arr, aortic)?))
}

/// Load a centerline from a file, an array of points or an existing centerline.
///
/// The computation behind :func:`multimodars.load_centerline`, which documents the
/// parameters.
///
/// Raises
/// ------
/// RuntimeError
///     If a ``.vtp`` file cannot be read.
/// FileNotFoundError
///     If a text file does not exist.
/// ValueError
///     If a text file or an array does not hold at least two ``x, y, z`` points.
#[pyfunction]
pub fn load_centerline<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyCenterline>> {
    let mut report = PyReport::new(py);
    let given = |report: &mut PyReport, points: usize| {
        report.info(&format!(
            "Using provided {name} centerline: {points} points"
        ));
    };

    if let Ok(centerline) = source.cast::<PyCenterline>() {
        given(&mut report, centerline.borrow().points.len());
        return report.finish_with(Ok(centerline.clone()));
    }
    if source.is_instance(&py.import("numpy")?.getattr("ndarray")?)? {
        let centerline = centerline_of_array(py, source, false)?;
        given(&mut report, centerline.points.len());
        return report.finish_with(Bound::new(py, PyCenterline::from(&centerline)));
    }

    let path = source.str()?.to_string();
    let loaded = centerline_prep::load_centerline(Path::new(&path), name, &mut report);
    let loaded = loaded.map_err(|error| match error {
        CenterlineFileError::NotFound(_) => PyFileNotFoundError::new_err(error.to_string()),
        CenterlineFileError::Vtp(message) => PyRuntimeError::new_err(message),
        CenterlineFileError::Text(message) => PyValueError::new_err(message),
    });
    report.finish_with(loaded.and_then(|cl| Bound::new(py, PyCenterline::from(&cl))))
}

/// Run the standard branch/order/smooth preparation on a centerline.
///
/// The computation behind :func:`multimodars.prepare_centerline`, which documents the
/// parameters.
#[pyfunction]
#[pyo3(signature = (
    centerline, ref_centerline = None, spacing_mm = None,
    branch_spacing_tolerance = 2.0, rm_start_mm = 0.0, smooth_sigma = 2.5,
))]
pub fn prepare_centerline(
    centerline: &PyCenterline,
    ref_centerline: Option<&PyCenterline>,
    spacing_mm: Option<f64>,
    branch_spacing_tolerance: f64,
    rm_start_mm: f64,
    smooth_sigma: f64,
) -> PyCenterline {
    let settings = PrepareSettings {
        spacing_mm,
        branch_spacing_tolerance,
        rm_start_mm,
        smooth_sigma,
    };
    let reference = ref_centerline.map(PyCenterline::to_rust_centerline);
    let prepared = centerline_prep::prepare_centerline(
        &centerline.to_rust_centerline(),
        reference.as_ref(),
        &settings,
    );
    PyCenterline::from(&prepared)
}
