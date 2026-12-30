//! Bindings for the converters between numpy arrays, the `Py*` objects and meshes
//! (`multimodars/_converters.py`).
//!
//! The arrays are read and written here, and so is everything that depends on what kind of
//! Python object came in (a list or an array, text or bytes for a phase). What is done with
//! the numbers is the core's `multimodars::converters`.

use crate::ccta::results::trimesh;
use crate::report::PyReport;
use crate::types::{
    PyCenterline, PyContour, PyContourPoint, PyContourType, PyFrame, PyGeometry, PyGeometryPair,
    PyInputData, PyRecord, PyStructure,
};
use multimodars::converters::{
    self, geometry_from_rows, input_contours_from_rows, layer_from_rows, merge_structure_rows,
    reference_points_from_rows, structures_from_rows, structures_to_rows, ConvertError, Table,
};
use multimodars::types::native::{ContourType, Structure};
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyUnicodeDecodeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyFloat, PyList, PySlice, PyTuple};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(to_array, m)?)?;
    m.add_function(wrap_pyfunction!(numpy_to_inputdata, m)?)?;
    m.add_function(wrap_pyfunction!(numpy_to_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(array_to_pyinputdata, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_to_frames_array, m)?)?;
    m.add_function(wrap_pyfunction!(geometry_to_trimesh, m)?)?;
    m.add_function(wrap_pyfunction!(structure_to_trimesh, m)?)?;
    Ok(())
}

fn convert_error(error: ConvertError) -> PyErr {
    match error {
        ConvertError::Value(message) => PyValueError::new_err(message),
        ConvertError::Overflow(message) => PyOverflowError::new_err(message),
    }
}

// ---------------------------------------------------------------------------
// Arrays in
// ---------------------------------------------------------------------------

fn numpy(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("numpy")
}

/// `numpy.asarray(value, dtype=float)`.
fn float_array<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", py.get_type::<PyFloat>())?;
    numpy(py)?.call_method("asarray", (value,), Some(&kwargs))
}

fn shape(array: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    array.getattr("shape")?.extract()
}

/// The numbers of a float array as a table. An array of one dimension is one row.
fn table_of(name: &str, array: &Bound<'_, PyAny>) -> PyResult<Table> {
    let (rows, width) = match shape(array)?[..] {
        [] => (1, 1),
        [width] => (1, width),
        [rows, width] => (rows, width),
        _ => {
            return Err(PyValueError::new_err(format!(
                "{name} must have rows of numbers, got shape {}",
                array.getattr("shape")?.repr()?
            )))
        }
    };
    let bytes = array.call_method0("tobytes")?;
    let values = bytes
        .cast::<PyBytes>()?
        .as_bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|number| f64::from_ne_bytes(*number))
        .collect();
    Ok(Table::new(rows, width, values))
}

/// Whether `array` is a numpy array with named fields.
fn has_fields(array: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Ok(dtype) = array.getattr("dtype") else {
        return Ok(false);
    };
    match dtype.getattr("names") {
        Ok(names) => names.is_truthy(),
        Err(_) => Ok(false),
    }
}

fn dimensions(array: &Bound<'_, PyAny>) -> PyResult<usize> {
    array.getattr("ndim")?.extract()
}

/// The fields of a structured array side by side:
/// `numpy.vstack([array[name] for name in array.dtype.names]).T`.
fn fields_side_by_side<'py>(array: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = array.py();
    let columns = PyList::empty(py);
    for name in array.getattr("dtype")?.getattr("names")?.try_iter()? {
        columns.append(array.get_item(name?)?)?;
    }
    numpy(py)?.call_method1("vstack", (columns,))?.getattr("T")
}

fn is_value_or_type_error(error: &PyErr, py: Python<'_>) -> bool {
    error.is_instance_of::<PyValueError>(py) || error.is_instance_of::<PyTypeError>(py)
}

/// The rows `[frame_index, x, y, z]` of a layer. `None` is no rows, a structured array is
/// read field by field, one row may come without the outer dimension.
fn layer_table(array: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Table> {
    let Some(array) = array.filter(|array| !array.is_none()) else {
        return Ok(Table::empty());
    };
    let py = array.py();
    let mut array = array.clone();
    if has_fields(&array)? && dimensions(&array)? == 1 {
        array = fields_side_by_side(&array).map_err(|cause| {
            if !is_value_or_type_error(&cause, py) {
                return cause;
            }
            let error =
                PyValueError::new_err(format!("Could not convert structured array for {name}"));
            error.set_cause(py, Some(cause));
            error
        })?;
    }
    table_of(name, &float_array(&array)?)
}

/// Rows read with `numpy.asarray(array, dtype=float)`, `None` is no rows.
fn rows_table(array: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Table> {
    match array.filter(|array| !array.is_none()) {
        Some(array) => table_of(name, &float_array(array)?),
        None => Ok(Table::empty()),
    }
}

/// The rows of every kind of a `structures` dictionary, in its order.
fn structure_tables(structures: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<(String, Table)>> {
    let Some(structures) = structures else {
        return Ok(Vec::new());
    };
    if !structures.is_truthy()? {
        return Ok(Vec::new());
    }
    let mut tables = Vec::new();
    for item in structures.call_method0("items")?.try_iter()? {
        let (kind, rows): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
        let Ok(kind) = kind.extract::<String>() else {
            return Err(PyTypeError::new_err(format!(
                "structures keys must be kind names, got {}",
                kind.repr()?
            )));
        };
        let name = format!("structures[{}]", multimodars::report::python_repr(&kind));
        tables.push((kind, rows_table(Some(&rows), &name)?));
    }
    Ok(tables)
}

/// The structures a `structures` dictionary of arrays describes.
fn structures_from_arrays(structures: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<PyStructure>> {
    let mut all = Vec::new();
    for (kind, rows) in structure_tables(structures)? {
        let of_kind = structures_from_rows(&kind, &rows).map_err(convert_error)?;
        all.extend(of_kind.iter().map(PyStructure::from));
    }
    Ok(all)
}

// ---------------------------------------------------------------------------
// Arrays out
// ---------------------------------------------------------------------------

/// `table` as a float array of its shape.
fn array_of<'py>(py: Python<'py>, table: &Table) -> PyResult<Bound<'py, PyAny>> {
    let numpy = numpy(py)?;
    if table.is_empty() {
        return numpy.call_method1("zeros", ((table.len(), table.width()),));
    }
    let bytes: Vec<u8> = table
        .values()
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    numpy
        .call_method1("frombuffer", (PyBytes::new(py, &bytes), "float64"))?
        .call_method1("reshape", ((table.len(), table.width()),))?
        // The array of a buffer cannot be written to.
        .call_method0("copy")
}

/// The rows `[frame_index, x, y, z]` of `points`.
fn point_rows<'a>(points: impl IntoIterator<Item = &'a PyContourPoint>) -> Table {
    let values: Vec<f64> = points
        .into_iter()
        .flat_map(|p| [p.frame_index as f64, p.x, p.y, p.z])
        .collect();
    Table::new(values.len() / 4, 4, values)
}

fn structure_rows<'a>(
    structures: impl IntoIterator<Item = &'a PyStructure>,
) -> Vec<(String, Table)> {
    let structures: Vec<Structure> = structures
        .into_iter()
        .map(PyStructure::to_rust_structure)
        .collect();
    structures_to_rows(&structures)
}

/// A dictionary from kind to rows `[frame, x, y, z, contour, closed]`.
fn structures_dict<'py>(
    py: Python<'py>,
    structures: &[(String, Table)],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (kind, rows) in structures {
        dict.set_item(kind, array_of(py, rows)?)?;
    }
    Ok(dict)
}

/// The layers of a frame by name: the lumen, the extras under their name in lower case and
/// the reference point, all numbered as the lumen is. A later layer of the same name
/// replaces an earlier one.
fn frame_tables(frame: &PyFrame) -> Vec<(String, Table)> {
    let mut tables: Vec<(String, Table)> = Vec::new();
    let mut set = |name: String, table: Table| match tables.iter_mut().find(|(n, _)| *n == name) {
        Some((_, existing)) => *existing = table,
        None => tables.push((name, table)),
    };
    set("lumen".to_string(), point_rows(&frame.lumen.points));
    // The extras are not kept in an order: the known ones first, others by name.
    let mut names: Vec<&String> = frame.extras.keys().collect();
    let rank = |name: &str| {
        ["Eem", "Catheter", "Wall"]
            .iter()
            .position(|known| *known == name)
            .unwrap_or(3)
    };
    names.sort_by(|a, b| rank(a).cmp(&rank(b)).then(a.cmp(b)));
    for name in names {
        set(name.to_lowercase(), point_rows(&frame.extras[name].points));
    }
    // A reference point carries the original frame it was set on. Its row is numbered like
    // the lumen rows of its frame, which is where `numpy_to_geometry` puts it back.
    let number = frame
        .lumen
        .points
        .first()
        .map_or(frame.id, |point| point.frame_index);
    let reference: Vec<[f64; 4]> = frame
        .reference_point
        .iter()
        .map(|point| [number as f64, point.x, point.y, point.z])
        .collect();
    set("reference".to_string(), Table::from_rows(&reference));
    tables
}

fn tables_dict<'py>(py: Python<'py>, tables: &[(String, Table)]) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, table) in tables {
        dict.set_item(name, array_of(py, table)?)?;
    }
    Ok(dict)
}

fn frame_to_numpy<'py>(py: Python<'py>, frame: &PyFrame) -> PyResult<Bound<'py, PyDict>> {
    let dict = tables_dict(py, &frame_tables(frame))?;
    dict.set_item(
        "structures",
        structures_dict(py, &structure_rows(&frame.structures))?,
    )?;
    Ok(dict)
}

fn geometry_to_numpy<'py>(py: Python<'py>, geometry: &PyGeometry) -> PyResult<Bound<'py, PyDict>> {
    let mut layers: Vec<(String, Table)> = ["lumen", "eem", "catheter", "wall", "reference"]
        .iter()
        .map(|name| (name.to_string(), Table::empty()))
        .collect();
    let mut structures = Vec::new();
    for frame in &geometry.frames {
        merge_structure_rows(&mut structures, structure_rows(&frame.structures));
        for (name, rows) in frame_tables(frame) {
            if let Some((_, layer)) = layers.iter_mut().find(|(known, _)| *known == name) {
                if layer.is_empty() {
                    *layer = rows;
                } else if !rows.is_empty() {
                    let mut values = layer.values().to_vec();
                    values.extend(rows.values());
                    *layer = Table::new(layer.len() + rows.len(), 4, values);
                }
            }
        }
    }
    let dict = tables_dict(py, &layers)?;
    dict.set_item("structures", structures_dict(py, &structures)?)?;
    Ok(dict)
}

fn input_data_to_numpy<'py>(py: Python<'py>, input: &PyInputData) -> PyResult<Bound<'py, PyDict>> {
    let all_points = |contours: &[PyContour]| point_rows(contours.iter().flat_map(|c| &c.points));
    let dict = PyDict::new(py);
    dict.set_item("lumen", array_of(py, &all_points(&input.lumen))?)?;
    let eem = input.eem.as_deref().unwrap_or_default();
    dict.set_item("eem", array_of(py, &all_points(eem))?)?;
    dict.set_item(
        "reference",
        array_of(py, &point_rows(&input.reference_points))?,
    )?;
    dict.set_item("diastole", input.diastole)?;
    dict.set_item("label", &input.label)?;
    if let Some(records) = input.record.as_ref().filter(|records| !records.is_empty()) {
        let rows = PyList::empty(py);
        for record in records {
            let row = PyList::empty(py);
            row.append(record.frame)?;
            row.append(&record.phase)?;
            row.append(record.measurement_1.unwrap_or(f64::NAN))?;
            row.append(record.measurement_2.unwrap_or(f64::NAN))?;
            rows.append(row)?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", py.get_type::<PyAny>())?;
        let records = numpy(py)?.call_method("array", (rows,), Some(&kwargs))?;
        dict.set_item("records", records)?;
    }
    dict.set_item(
        "structures",
        structures_dict(py, &structure_rows(&input.structures))?,
    )?;
    Ok(dict)
}

/// Convert a ``Py*`` object into numpy arrays.
///
/// The computation behind :func:`multimodars.to_array`, which documents the parameters.
///
/// Raises
/// ------
/// TypeError
///     If ``generic`` is not one of the supported multimodars types.
#[pyfunction]
pub fn to_array<'py>(py: Python<'py>, generic: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(contour) = generic.cast::<PyContour>() {
        return array_of(py, &point_rows(&contour.borrow().points));
    }
    if let Ok(centerline) = generic.cast::<PyCenterline>() {
        let centerline = centerline.borrow();
        let rows = point_rows(centerline.points.iter().map(|p| &p.contour_point));
        return array_of(py, &rows);
    }
    if let Ok(frame) = generic.cast::<PyFrame>() {
        return Ok(frame_to_numpy(py, &frame.borrow())?.into_any());
    }
    if let Ok(geometry) = generic.cast::<PyGeometry>() {
        return Ok(geometry_to_numpy(py, &geometry.borrow())?.into_any());
    }
    if let Ok(pair) = generic.cast::<PyGeometryPair>() {
        let pair = pair.borrow();
        let both = (
            geometry_to_numpy(py, &pair.geom_a)?,
            geometry_to_numpy(py, &pair.geom_b)?,
        );
        return Ok(both.into_pyobject(py)?.into_any());
    }
    if let Ok(input) = generic.cast::<PyInputData>() {
        return Ok(input_data_to_numpy(py, &input.borrow())?.into_any());
    }
    Err(PyTypeError::new_err(format!(
        "Unsupported type for to_array: {}",
        generic.get_type().repr()?
    )))
}

/// Convert a geometry to a dictionary of arrays by frame.
///
/// The computation behind :func:`multimodars.geometry_to_frames_array`, which documents the
/// parameters.
#[pyfunction]
pub fn geometry_to_frames_array<'py>(
    py: Python<'py>,
    geometry: PyRef<'py, PyGeometry>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    for frame in &geometry.frames {
        result.set_item(frame.id.to_string(), tables_dict(py, &frame_tables(frame))?)?;
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

/// Python's `int(value)`.
fn python_int<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    py.get_type::<pyo3::types::PyInt>().call1((value,))
}

/// Python's `float(value)`.
fn python_float(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    let py = value.py();
    py.get_type::<PyFloat>().call1((value,))?.extract()
}

/// The phase of a record of `numpy_to_inputdata`: bytes as text, a number as `"D"` for 0
/// and `"S"` otherwise, anything else as `str` shows it.
fn phase_of(value: &Bound<'_, PyAny>) -> PyResult<String> {
    let py = value.py();
    if value.is_instance_of::<PyBytes>() || value.is_instance_of::<PyByteArray>() {
        return match value.call_method1("decode", ("utf-8",)) {
            Ok(text) => text.extract(),
            Err(error) if error.is_instance_of::<PyUnicodeDecodeError>(py) => {
                Ok(value.str()?.to_string())
            }
            Err(error) => Err(error),
        };
    }
    let numpy = numpy(py)?;
    let is_number = numpy
        .call_method1("issubdtype", (value.get_type(), numpy.getattr("number")?))?
        .is_truthy()?;
    if is_number {
        let diastole = python_int(value)?.eq(0)?;
        Ok(if diastole { "D" } else { "S" }.to_string())
    } else {
        Ok(value.str()?.to_string())
    }
}

/// A measurement of a record of `numpy_to_inputdata`: `None` for what is no number.
fn optional_float(value: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    match python_float(value) {
        Ok(number) => Ok((!number.is_nan()).then_some(number)),
        Err(error) if is_value_or_type_error(&error, value.py()) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The records of `numpy_to_inputdata` from rows
/// `[frame, phase, measurement_1, measurement_2]`, of which the last two may be missing.
fn records_from_array(record: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<PyRecord>>> {
    let Some(record) = record.filter(|record| !record.is_none()) else {
        return Ok(None);
    };
    let py = record.py();
    let mut array = record.clone();
    if has_fields(&array)? && dimensions(&array)? == 1 {
        match fields_side_by_side(&array) {
            Ok(side_by_side) => array = side_by_side,
            // Then every element is taken as a row.
            Err(error) if is_value_or_type_error(&error, py) => {}
            Err(error) => return Err(error),
        }
    }
    let mut array = numpy(py)?.call_method1("asarray", (array,))?;
    if array.getattr("size")?.extract::<usize>()? == 0 {
        return Ok(None);
    }
    if dimensions(&array)? == 1 {
        array = array.call_method1("reshape", (1, -1))?;
    }
    let mut records = Vec::new();
    for row in array.try_iter()? {
        let row = row?;
        let frame = python_int(&row.get_item(0)?)?;
        let length: usize = row.getattr("shape")?.get_item(0)?.extract()?;
        let phase = if length > 1 {
            phase_of(&row.get_item(1)?)?
        } else {
            String::new()
        };
        let measurement = |index: usize| -> PyResult<Option<f64>> {
            if length > index {
                optional_float(&row.get_item(index)?)
            } else {
                Ok(None)
            }
        };
        let (measurement_1, measurement_2) = (measurement(2)?, measurement(3)?);
        records.push(PyRecord {
            frame: frame.extract()?,
            phase,
            measurement_1,
            measurement_2,
        });
    }
    Ok((!records.is_empty()).then_some(records))
}

fn has_frame_and_phase(item: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(item.hasattr("frame")? && item.hasattr("phase")?)
}

/// A record of `array_to_pyinputdata` from `fields` in the order
/// `frame, phase, measurement_1, measurement_2`. A measurement that is missing is `None`.
fn record_of(
    frame: &Bound<'_, PyAny>,
    phase: &Bound<'_, PyAny>,
    measurement_1: Option<&Bound<'_, PyAny>>,
    measurement_2: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRecord> {
    let frame = python_int(frame)?;
    let phase = phase.str()?.to_string();
    let measurement_1 = measurement_1.map(python_float).transpose()?;
    let measurement_2 = measurement_2.map(python_float).transpose()?;
    Ok(PyRecord {
        frame: frame.extract()?,
        phase,
        measurement_1,
        measurement_2,
    })
}

/// The records of `array_to_pyinputdata`: `PyRecord` objects as they are, a structured
/// array by its fields, any other array or sequence row by row.
fn parse_records(records: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<PyRecord>>> {
    let Some(records) = records.filter(|records| !records.is_none()) else {
        return Ok(None);
    };
    let py = records.py();
    let is_sequence = records.is_instance_of::<PyList>() || records.is_instance_of::<PyTuple>();
    if is_sequence && records.len()? > 0 && has_frame_and_phase(&records.get_item(0)?)? {
        return records.extract().map(Some);
    }

    if records.is_instance(&numpy(py)?.getattr("ndarray")?)? {
        if has_fields(records)? {
            let names: Vec<String> = records.getattr("dtype")?.getattr("names")?.extract()?;
            let field = |name: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
                for candidate in [name.to_string(), name.to_lowercase(), name.to_uppercase()] {
                    if names.contains(&candidate) {
                        return records.get_item(candidate).map(Some);
                    }
                }
                Ok(None)
            };
            let either = |name: &str, short: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
                match field(name)? {
                    Some(values) => Ok(Some(values)),
                    None => field(short),
                }
            };
            let measurements_1 = either("measurement_1", "m1")?;
            let measurements_2 = either("measurement_2", "m2")?;
            let (Some(frames), Some(phases)) = (field("frame")?, field("phase")?) else {
                return Err(PyValueError::new_err(
                    "Structured records must contain 'frame' and 'phase'",
                ));
            };
            let mut out = Vec::new();
            for index in 0..frames.len()? {
                let first = measurements_1
                    .as_ref()
                    .map(|values| values.get_item(index))
                    .transpose()?;
                let second = measurements_2
                    .as_ref()
                    .map(|values| values.get_item(index))
                    .transpose()?;
                out.push(record_of(
                    &frames.get_item(index)?,
                    &phases.get_item(index)?,
                    first.as_ref(),
                    second.as_ref(),
                )?);
            }
            return Ok(Some(out));
        }
        let mut array = records.clone();
        if dimensions(&array)? == 1 {
            array = array.call_method1("reshape", (1, -1))?;
        }
        let mut out = Vec::new();
        for row in array.try_iter()? {
            let row = row?;
            let length = row.len()?;
            // Not there, `None` or a float that is no number.
            let measurement = |index: usize| -> PyResult<Option<Bound<'_, PyAny>>> {
                if length <= index {
                    return Ok(None);
                }
                let value = row.get_item(index)?;
                let nan = value.is_instance_of::<PyFloat>() && value.extract::<f64>()?.is_nan();
                Ok((!value.is_none() && !nan).then_some(value))
            };
            out.push(record_of(
                &row.get_item(0)?,
                &row.get_item(1)?,
                measurement(2)?.as_ref(),
                measurement(3)?.as_ref(),
            )?);
        }
        return Ok(Some(out));
    }

    if is_sequence {
        let mut out = Vec::new();
        for item in records.try_iter()? {
            let item = item?;
            if has_frame_and_phase(&item)? {
                out.push(item.extract()?);
                continue;
            }
            let length = item.len()?;
            let measurement = |index: usize| -> PyResult<Option<Bound<'_, PyAny>>> {
                if length <= index {
                    return Ok(None);
                }
                let value = item.get_item(index)?;
                Ok((!value.is_none()).then_some(value))
            };
            out.push(record_of(
                &item.get_item(0)?,
                &item.get_item(1)?,
                measurement(2)?.as_ref(),
                measurement(3)?.as_ref(),
            )?);
        }
        return Ok(Some(out));
    }
    Err(PyValueError::new_err("Unsupported records format"))
}

// ---------------------------------------------------------------------------
// Arrays into objects
// ---------------------------------------------------------------------------

/// Build a ``PyInputData`` from numpy arrays.
///
/// The computation behind :func:`multimodars.numpy_to_inputdata`, which documents the
/// parameters.
///
/// Raises
/// ------
/// ValueError
///     If ``lumen_arr`` is empty, rows do not have the numbers they need or two reference
///     points are on one frame.
/// OverflowError
///     If a frame index is negative.
#[pyfunction]
#[pyo3(signature = (lumen_arr, reference_points, diastole, record=None, eem_arr=None, label=None, structures=None, master_reference=None))]
pub fn numpy_to_inputdata(
    lumen_arr: Option<&Bound<'_, PyAny>>,
    reference_points: Option<&Bound<'_, PyAny>>,
    diastole: &Bound<'_, PyAny>,
    record: Option<&Bound<'_, PyAny>>,
    eem_arr: Option<&Bound<'_, PyAny>>,
    label: Option<&Bound<'_, PyAny>>,
    structures: Option<&Bound<'_, PyAny>>,
    master_reference: Option<u32>,
) -> PyResult<PyInputData> {
    let lumen = layer_table(lumen_arr, "lumen_arr")?;
    let eem = layer_table(eem_arr, "eem_arr")?;
    let reference = rows_table(reference_points, "reference_points")?;
    let contours = input_contours_from_rows(&lumen, &eem, &reference).map_err(convert_error)?;
    let record = records_from_array(record)?;
    // `label or ""`.
    let label = match label {
        Some(label) if label.is_truthy()? => label.extract()?,
        _ => String::new(),
    };
    Ok(PyInputData {
        lumen: contours.lumen.iter().map(PyContour::from).collect(),
        eem: contours
            .eem
            .map(|eem| eem.iter().map(PyContour::from).collect()),
        record,
        reference_points: contours
            .reference_points
            .iter()
            .map(PyContourPoint::from)
            .collect(),
        master_reference,
        diastole: diastole.is_truthy()?,
        label,
        structures: structures_from_arrays(structures)?,
    })
}

/// Build a ``PyGeometry`` from numpy arrays.
///
/// The computation behind :func:`multimodars.numpy_to_geometry`, which documents the
/// parameters.
///
/// Raises
/// ------
/// ValueError
///     If ``lumen_arr`` is empty, rows do not have the numbers they need, two reference
///     points are on one frame or ``master_reference`` is not the frame of a reference
///     point.
/// OverflowError
///     If a frame index is negative.
#[pyfunction]
#[pyo3(signature = (lumen_arr, eem_arr=None, catheter_arr=None, wall_arr=None, reference_arr=None, label=String::new(), structures=None, master_reference=None))]
pub fn numpy_to_geometry(
    py: Python<'_>,
    lumen_arr: Option<&Bound<'_, PyAny>>,
    eem_arr: Option<&Bound<'_, PyAny>>,
    catheter_arr: Option<&Bound<'_, PyAny>>,
    wall_arr: Option<&Bound<'_, PyAny>>,
    reference_arr: Option<&Bound<'_, PyAny>>,
    label: String,
    structures: Option<&Bound<'_, PyAny>>,
    master_reference: Option<u32>,
) -> PyResult<PyGeometry> {
    let lumen = layer_table(lumen_arr, "lumen_arr")?;
    let eem = layer_table(eem_arr, "eem_arr")?;
    let catheter = layer_table(catheter_arr, "catheter_arr")?;
    let wall = layer_table(wall_arr, "wall_arr")?;
    let reference = rows_table(reference_arr, "reference_arr")?;
    let structures = structure_tables(structures)?;
    let mut report = PyReport::new(py);
    let geometry = geometry_from_rows(
        &lumen,
        &eem,
        &catheter,
        &wall,
        &reference,
        &structures,
        &label,
        master_reference,
        &mut report,
    );
    report.finish_with(geometry.map(PyGeometry::from).map_err(convert_error))
}

/// The contours of one layer of `array_to_pyinputdata`: a list of `PyContour` as it is, or
/// an array or sequence of rows that start with `[frame_index, x, y, z]`.
fn layer_contours(layer: Option<&Bound<'_, PyAny>>, kind: ContourType) -> PyResult<Vec<PyContour>> {
    let Some(layer) = layer.filter(|layer| !layer.is_none()) else {
        return Ok(Vec::new());
    };
    let py = layer.py();
    if layer.is_instance_of::<PyList>() && layer.len()? > 0 {
        let first = layer.get_item(0)?;
        if first.hasattr("points")? && first.hasattr("id")? {
            return layer.extract();
        }
    }

    let numpy = numpy(py)?;
    let mut array = layer.clone();
    if array.is_instance_of::<PyList>() || array.is_instance_of::<PyTuple>() {
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", py.get_type::<PyAny>())?;
        array = numpy.call_method("asarray", (array,), Some(&kwargs))?;
    }
    if array.is_instance(&numpy.getattr("ndarray")?)? && has_fields(&array)? {
        array = fields_side_by_side(&array).map_err(|cause| {
            if !is_value_or_type_error(&cause, py) {
                return cause;
            }
            let error = PyValueError::new_err(format!(
                "Could not convert structured array for layer: {}",
                cause.value(py)
            ));
            error.set_cause(py, Some(cause));
            error
        })?;
    }
    let mut array = numpy.call_method1("asarray", (array,))?;
    if array.getattr("size")?.extract::<usize>()? == 0 {
        return Ok(Vec::new());
    }
    if dimensions(&array)? == 1 {
        if shape(&array)?[0] != 4 {
            return Err(PyValueError::new_err(format!(
                "layer 1D array must have length 4, got {}",
                array.getattr("shape")?.repr()?
            )));
        }
        array = array.call_method1("reshape", (1, -1))?;
    }
    let shape = shape(&array)?;
    if shape.len() != 2 || shape[1] < 4 {
        return Err(PyValueError::new_err(format!(
            "layer must be (N,4)-like, got shape {}",
            array.getattr("shape")?.repr()?
        )));
    }
    // Only the first four columns are read.
    let columns = array.get_item((PySlice::full(py), PySlice::new(py, 0, 4, 1)))?;
    let rows = table_of("layer", &float_array(&columns)?)?;
    let contours = layer_from_rows(&rows, kind).map_err(convert_error)?;
    Ok(contours.iter().map(PyContour::from).collect())
}

/// Create a ``PyInputData`` from ``Py*`` objects or numpy arrays.
///
/// The computation behind :func:`multimodars._converters.array_to_pyinputdata`, which
/// documents the parameters.
///
/// Raises
/// ------
/// ValueError
///     If a layer array has an incompatible shape or the records an unsupported format.
#[pyfunction]
#[pyo3(signature = (lumen=None, eem=None, records=None, reference=None, diastole=None, label=None, structures=None))]
pub fn array_to_pyinputdata(
    lumen: Option<&Bound<'_, PyAny>>,
    eem: Option<&Bound<'_, PyAny>>,
    records: Option<&Bound<'_, PyAny>>,
    reference: Option<&Bound<'_, PyAny>>,
    diastole: Option<&Bound<'_, PyAny>>,
    label: Option<&Bound<'_, PyAny>>,
    structures: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyInputData> {
    let lumen = layer_contours(lumen, ContourType::Lumen)?;
    let eem = layer_contours(eem, ContourType::Eem)?;
    let record = parse_records(records)?;
    let reference = rows_table(reference, "reference")?;
    let reference_points = reference_points_from_rows(&reference).map_err(convert_error)?;
    Ok(PyInputData {
        lumen,
        eem: (!eem.is_empty()).then_some(eem),
        record,
        reference_points: reference_points.iter().map(PyContourPoint::from).collect(),
        master_reference: None,
        // `bool(diastole)` and `str(label)`, with the defaults `True` and `""`.
        diastole: match diastole {
            Some(diastole) => diastole.is_truthy()?,
            None => true,
        },
        label: match label {
            Some(label) => label.str()?.to_string(),
            None => String::new(),
        },
        structures: structures_from_arrays(structures)?,
    })
}

// ---------------------------------------------------------------------------
// Geometries into meshes
// ---------------------------------------------------------------------------

/// Build a surface from one contour type across all frames.
///
/// The computation behind :func:`multimodars.geometry_to_trimesh`, which documents the
/// parameters.
///
/// Raises
/// ------
/// ValueError
///     If fewer than two frames have a contour of the type, or the contours differ in their
///     number of points.
#[pyfunction]
#[pyo3(signature = (geometry, contour_type=None))]
pub fn geometry_to_trimesh<'py>(
    py: Python<'py>,
    geometry: PyRef<'py, PyGeometry>,
    contour_type: Option<PyContourType>,
) -> PyResult<Bound<'py, PyAny>> {
    let contour_type = contour_type.map_or(ContourType::Lumen, ContourType::from);
    let mesh = converters::geometry_to_mesh(&geometry.to_rust_geometry()?, contour_type)
        .map_err(PyValueError::new_err)?;
    trimesh(py, &mesh)
}

/// Meshes of one in-wall structure kind, one convex hull per cluster of its cloud.
///
/// The computation behind :func:`multimodars.structure_to_trimesh`, which documents the
/// parameters.
///
/// Raises
/// ------
/// ValueError
///     If ``kind`` is ``"sidebranch"``.
#[pyfunction]
#[pyo3(signature = (geometry, kind, link_distance=1.0))]
pub fn structure_to_trimesh<'py>(
    py: Python<'py>,
    geometry: PyRef<'py, PyGeometry>,
    kind: &str,
    link_distance: f64,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let geometry = geometry.to_rust_geometry()?;
    let meshes = py
        .detach(|| converters::structure_to_meshes(&geometry, kind, link_distance))
        .map_err(PyValueError::new_err)?;
    meshes.iter().map(|mesh| trimesh(py, mesh)).collect()
}
