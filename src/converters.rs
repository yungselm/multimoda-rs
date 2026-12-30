//! Tables of numbers into contours, frames and geometries and back, and geometries into
//! meshes: the port of `multimodars/_converters.py`.
//!
//! A [`Table`] is what a two-dimensional numpy array holds. The functions here do what the
//! Python converters did with such arrays once they were read, with the same results down
//! to the rounding of a centroid ([`mean`] adds like `numpy.mean`). Reading the arrays and
//! building the Python objects is left to the binding.

pub mod hull;

use crate::ccta::discretizing::SurfaceMesh;
use crate::report::{python_repr, Report};
use crate::types::native::{
    Contour, ContourPoint, ContourType, Frame, Geometry, Structure, StructureKind,
};
use nalgebra::{DMatrix, Vector3};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

type Point = Vector3<f64>;

/// A cross product shorter than this has no direction (trimesh's `tol.zero`).
const ZERO_LENGTH: f64 = 1e-13;
/// A cluster of structure points thinner than this (its smallest singular value) is flat.
const FLAT_CLUSTER: f64 = 1e-9;

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

/// Rows of numbers that all have the same length, what a two-dimensional numpy array holds.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    rows: usize,
    width: usize,
    values: Vec<f64>,
}

impl Table {
    /// `values` row after row.
    ///
    /// # Panics
    /// If `values` does not hold `rows` times `width` numbers.
    pub fn new(rows: usize, width: usize, values: Vec<f64>) -> Self {
        assert_eq!(rows * width, values.len(), "a table of {rows} x {width}");
        Self {
            rows,
            width,
            values,
        }
    }

    /// No rows, of four columns.
    pub fn empty() -> Self {
        Self::new(0, 4, Vec::new())
    }

    pub fn from_rows<const N: usize>(rows: &[[f64; N]]) -> Self {
        Self::new(rows.len(), N, rows.iter().flatten().copied().collect())
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.rows
    }

    /// Whether the table holds no number at all (numpy's `arr.size == 0`).
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn row(&self, index: usize) -> &[f64] {
        &self.values[index * self.width..(index + 1) * self.width]
    }

    pub fn rows(&self) -> impl Iterator<Item = &[f64]> {
        (0..self.rows).map(|index| self.row(index))
    }

    /// All numbers, row after row.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The shape as numpy shows it: `(rows, width)`.
    pub fn shape(&self) -> String {
        format!("({}, {})", self.rows, self.width)
    }

    /// `other` below the rows of this table. A table without numbers takes the width of
    /// the other one.
    fn append(&mut self, other: &Table) {
        if self.is_empty() {
            *self = other.clone();
        } else if !other.is_empty() {
            assert_eq!(self.width, other.width, "tables of different widths");
            self.rows += other.rows;
            self.values.extend(&other.values);
        }
    }
}

/// Why rows could not be converted, named after the Python error the converters raise.
#[derive(Debug, Clone, PartialEq)]
pub enum ConvertError {
    /// A `ValueError`.
    Value(String),
    /// An `OverflowError`: a frame number that does not fit.
    Overflow(String),
}

impl fmt::Display for ConvertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConvertError::Value(message) | ConvertError::Overflow(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ConvertError {}

fn value_error<T>(message: impl Into<String>) -> Result<T, ConvertError> {
    Err(ConvertError::Value(message.into()))
}

// ---------------------------------------------------------------------------
// Numbers as Python and numpy read them
// ---------------------------------------------------------------------------

/// `values` added up the way numpy adds a float array (pairwise, in blocks of eight), so
/// that the sum rounds exactly like `numpy.sum`.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        values.iter().fold(0.0, |sum, value| sum + value)
    } else if n <= 128 {
        let mut partial = [0.0; 8];
        partial.copy_from_slice(&values[..8]);
        let whole = n - n % 8;
        for block in values[8..whole].as_chunks::<8>().0 {
            for (sum, value) in partial.iter_mut().zip(block) {
                *sum += value;
            }
        }
        let mut sum = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
            + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
        for value in &values[whole..] {
            sum += value;
        }
        sum
    } else {
        let mut half = n / 2;
        half -= half % 8;
        pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
    }
}

/// The mean of `values`, rounded exactly like `numpy.mean` of a float array. `NaN` for no
/// values.
pub fn mean(values: &[f64]) -> f64 {
    pairwise_sum(values) / values.len() as f64
}

/// The mean of `values` added one after the other, which is how `numpy.mean` adds an array
/// of Python objects.
fn mean_in_sequence(values: &[f64]) -> f64 {
    let Some((first, rest)) = values.split_first() else {
        return f64::NAN;
    };
    rest.iter().fold(*first, |sum, value| sum + value) / values.len() as f64
}

/// The frame a row is grouped under: numpy's `astype(int)` of its first number.
fn frame_key(value: f64) -> i64 {
    if value.is_finite() && value.abs() < 9.2e18 {
        value.trunc() as i64
    } else {
        // What a cast gives for a number that is none or does not fit.
        i64::MIN
    }
}

/// Python's `int(value)`.
fn python_int(value: f64) -> Result<i64, ConvertError> {
    if value.is_nan() {
        value_error("cannot convert float NaN to integer")
    } else if value.is_infinite() {
        Err(ConvertError::Overflow(
            "cannot convert float infinity to integer".to_string(),
        ))
    } else {
        Ok(value.trunc().clamp(-9.2e18, 9.2e18) as i64)
    }
}

/// `int(value)` as the frame number of a point, which is not negative.
fn frame_index(value: f64) -> Result<u32, ConvertError> {
    u32::try_from(python_int(value)?).map_err(|_| {
        ConvertError::Overflow("out of range integral type conversion attempted".to_string())
    })
}

fn point(frame: u32, index: usize, row: &[f64]) -> ContourPoint {
    ContourPoint {
        frame_index: frame,
        point_index: index as u32,
        x: row[1],
        y: row[2],
        z: row[3],
        aortic: false,
    }
}

// ---------------------------------------------------------------------------
// Rows into contours
// ---------------------------------------------------------------------------

/// The rows of one layer (lumen, EEM, ...) by the frame they belong to.
struct Layer<'a> {
    rows: &'a Table,
    /// The indices of the rows of every frame, in the order of the rows.
    frames: BTreeMap<i64, Vec<usize>>,
}

impl<'a> Layer<'a> {
    /// Fails if the rows are not `[frame_index, x, y, z]`.
    fn new(name: &str, rows: &'a Table) -> Result<Self, ConvertError> {
        let mut frames: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        if !rows.is_empty() {
            if rows.width() != 4 {
                return value_error(format!(
                    "{name} must have rows [frame_index, x, y, z], got shape {}",
                    rows.shape()
                ));
            }
            for (index, row) in rows.rows().enumerate() {
                frames.entry(frame_key(row[0])).or_default().push(index);
            }
        }
        Ok(Self { rows, frames })
    }

    /// The contour of the rows of `frame` in row order, `None` if there are none. Its
    /// centroid is the mean of its points as `average` takes it.
    fn contour(
        &self,
        frame: i64,
        kind: ContourType,
        average: fn(&[f64]) -> f64,
    ) -> Result<Option<Contour>, ConvertError> {
        let Some(indices) = self.frames.get(&frame) else {
            return Ok(None);
        };
        let mut points = Vec::with_capacity(indices.len());
        for (position, &index) in indices.iter().enumerate() {
            let row = self.rows.row(index);
            points.push(point(frame_index(row[0])?, position, row));
        }
        let column = |axis: usize| -> f64 {
            let values: Vec<f64> = indices
                .iter()
                .map(|&index| self.rows.row(index)[axis])
                .collect();
            average(&values)
        };
        let centroid = (column(1), column(2), column(3));
        let id = frame_index(frame as f64)?;
        Ok(Some(Contour {
            id,
            original_frame: id,
            points,
            centroid: Some(centroid),
            aortic_thickness: None,
            pulmonary_thickness: None,
            kind,
        }))
    }
}

/// Reference points from rows `[frame_index, x, y, z(, auto)]`.
///
/// Columns after the fourth (HolOrama's auto flag) are ignored. Fails for rows of fewer
/// than four numbers and for two rows on one frame.
pub fn reference_points_from_rows(rows: &Table) -> Result<Vec<ContourPoint>, ConvertError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    if rows.width() < 4 {
        return value_error(format!(
            "reference rows must be [frame_index, x, y, z], got shape {}",
            rows.shape()
        ));
    }
    let frames: HashSet<i64> = rows.rows().map(|row| frame_key(row[0])).collect();
    if frames.len() != rows.len() {
        return value_error("at most one reference point per frame");
    }
    rows.rows()
        .map(|row| Ok(point(frame_index(row[0])?, 0, row)))
        .collect()
}

/// The structures of one kind from rows `[frame, x, y, z]` or
/// `[frame, x, y, z, contour, closed]`.
///
/// Rows with the same `(frame, contour)` are one structure in row order, the structures
/// come in the order of their first row. `contour` defaults to 0 and `closed` to 1; a
/// structure is closed if `closed` of its first row is not zero.
pub fn structures_from_rows(kind: &str, rows: &Table) -> Result<Vec<Structure>, ConvertError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    if rows.width() != 4 && rows.width() != 6 {
        return value_error(format!(
            "structures[{}] must have rows [frame, x, y, z] or \
             [frame, x, y, z, contour, closed], got shape {}",
            python_repr(kind),
            rows.shape()
        ));
    }
    let mut group_of: HashMap<(i64, i64), usize> = HashMap::new();
    let mut groups: Vec<(bool, Vec<ContourPoint>)> = Vec::new();
    for row in rows.rows() {
        let (contour, closed) = if rows.width() == 6 {
            (row[4], row[5])
        } else {
            (0.0, 1.0)
        };
        let key = (python_int(row[0])?, python_int(contour)?);
        let group = *group_of.entry(key).or_insert_with(|| {
            groups.push((closed != 0.0, Vec::new()));
            groups.len() - 1
        });
        let frame = frame_index(row[0])?;
        let points = &mut groups[group].1;
        points.push(point(frame, points.len(), row));
    }
    let kind = StructureKind::from_name(kind);
    Ok(groups
        .into_iter()
        .map(|(closed, points)| Structure::new(kind.clone(), closed, points))
        .collect())
}

/// What [`input_contours_from_rows`] makes of the arrays of an input.
#[derive(Debug, Clone, PartialEq)]
pub struct InputContours {
    /// One lumen contour per frame, in frame order.
    pub lumen: Vec<Contour>,
    /// The EEM contours of the frames that have a lumen, `None` if there is none.
    pub eem: Option<Vec<Contour>>,
    pub reference_points: Vec<ContourPoint>,
}

/// The contours and reference points of an input from rows `[frame_index, x, y, z]`: the
/// grouping of `numpy_to_inputdata`.
///
/// The rows of a frame are one contour in row order, with the frame number as id and the
/// mean of its points as centroid. EEM rows on a frame without lumen rows are left out.
///
/// Fails without lumen rows, and for reference rows [`reference_points_from_rows`] refuses.
pub fn input_contours_from_rows(
    lumen: &Table,
    eem: &Table,
    reference: &Table,
) -> Result<InputContours, ConvertError> {
    let reference_points = reference_points_from_rows(reference)?;
    if lumen.is_empty() {
        return value_error("lumen_arr cannot be empty");
    }
    let lumen = Layer::new("lumen_arr", lumen)?;
    let eem = Layer::new("eem_arr", eem)?;
    let mut lumen_contours = Vec::with_capacity(lumen.frames.len());
    let mut eem_contours = Vec::new();
    for &frame in lumen.frames.keys() {
        let Some(contour) = lumen.contour(frame, ContourType::Lumen, mean)? else {
            continue;
        };
        lumen_contours.push(contour);
        if let Some(contour) = eem.contour(frame, ContourType::Eem, mean)? {
            eem_contours.push(contour);
        }
    }
    Ok(InputContours {
        lumen: lumen_contours,
        eem: (!eem_contours.is_empty()).then_some(eem_contours),
        reference_points,
    })
}

/// One contour of `kind` per frame from rows that start with `[frame_index, x, y, z]`: a
/// layer of `array_to_pyinputdata`.
///
/// Unlike [`input_contours_from_rows`] this takes rows of more than four numbers, refuses a
/// frame number that is none, and takes the centroid by adding the points one after the
/// other.
pub fn layer_from_rows(rows: &Table, kind: ContourType) -> Result<Vec<Contour>, ConvertError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    if rows.width() < 4 {
        return value_error(format!(
            "layer must be (N,4)-like, got shape {}",
            rows.shape()
        ));
    }
    let mut frames: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (index, row) in rows.rows().enumerate() {
        frames.entry(python_int(row[0])?).or_default().push(index);
    }
    let layer = Layer { rows, frames };
    let mut contours = Vec::with_capacity(layer.frames.len());
    for &frame in layer.frames.keys() {
        contours.extend(layer.contour(frame, kind, mean_in_sequence)?);
    }
    Ok(contours)
}

/// A geometry from rows `[frame_index, x, y, z]`, grouped by frame: `numpy_to_geometry`.
///
/// Every frame with lumen rows becomes a frame of the geometry, in frame order, with the
/// rows of the other layers on the same frame as its extras and the lumen centroid as its
/// centroid. `reference` holds rows as for [`reference_points_from_rows`], `structures`
/// the rows of every kind as for [`structures_from_rows`]; a reference point or structure
/// goes to the frame with its frame number and is dropped with a warning if there is none.
///
/// Fails without lumen rows, for rows of the wrong length, two reference points on one
/// frame, and a `master_reference` that is not the frame of a reference point.
pub fn geometry_from_rows(
    lumen: &Table,
    eem: &Table,
    catheter: &Table,
    wall: &Table,
    reference: &Table,
    structures: &[(String, Table)],
    label: &str,
    master_reference: Option<u32>,
    report: &mut dyn Report,
) -> Result<Geometry, ConvertError> {
    if lumen.is_empty() {
        return value_error("lumen_arr cannot be empty");
    }
    let mut references: BTreeMap<u32, ContourPoint> = reference_points_from_rows(reference)?
        .into_iter()
        .map(|point| (point.frame_index, point))
        .collect();
    let mut frame_structures: BTreeMap<u32, Vec<Structure>> = BTreeMap::new();
    for (kind, rows) in structures {
        for structure in structures_from_rows(kind, rows)? {
            let frame = structure.points[0].frame_index;
            frame_structures.entry(frame).or_default().push(structure);
        }
    }
    let lumen = Layer::new("lumen_arr", lumen)?;
    let extras = [
        (ContourType::Eem, Layer::new("eem_arr", eem)?),
        (ContourType::Catheter, Layer::new("catheter_arr", catheter)?),
        (ContourType::Wall, Layer::new("wall_arr", wall)?),
    ];

    let mut frames = Vec::with_capacity(lumen.frames.len());
    for &frame in lumen.frames.keys() {
        let Some(contour) = lumen.contour(frame, ContourType::Lumen, mean)? else {
            continue;
        };
        let mut frame_extras = HashMap::new();
        for (kind, layer) in &extras {
            if let Some(extra) = layer.contour(frame, *kind, mean)? {
                frame_extras.insert(*kind, extra);
            }
        }
        frames.push(Frame {
            id: contour.id,
            centroid: contour.centroid.unwrap_or((0.0, 0.0, 0.0)),
            reference_point: references.remove(&contour.id),
            structures: frame_structures.remove(&contour.id).unwrap_or_default(),
            lumen: contour,
            extras: frame_extras,
        });
    }

    if !frame_structures.is_empty() {
        let dropped: usize = frame_structures.values().map(Vec::len).sum();
        report.warn(&format!(
            "dropped {dropped} structure(s) whose frame has no lumen rows"
        ));
    }
    if !references.is_empty() {
        let dropped: Vec<u32> = references.keys().copied().collect();
        report.warn(&format!(
            "dropped reference point(s) on frame(s) {dropped:?} without lumen rows"
        ));
    }

    if let Some(master) = master_reference {
        let on: Vec<u32> = frames
            .iter()
            .filter_map(|frame| frame.reference_point.map(|point| point.frame_index))
            .collect();
        if !on.contains(&master) {
            return value_error(format!(
                "no reference point on original frame {master} in '{label}', \
                 references are on {on:?}"
            ));
        }
    }
    Ok(Geometry {
        frames,
        label: label.to_string(),
        master_reference,
    })
}

// ---------------------------------------------------------------------------
// Contours into rows
// ---------------------------------------------------------------------------

/// The rows `[frame_index, x, y, z]` of `points`.
pub fn points_to_rows<'a>(points: impl IntoIterator<Item = &'a ContourPoint>) -> Table {
    let values: Vec<f64> = points
        .into_iter()
        .flat_map(|p| [p.frame_index as f64, p.x, p.y, p.z])
        .collect();
    Table::new(values.len() / 4, 4, values)
}

/// The rows `[frame, x, y, z, contour, closed]` of `structures` by kind, the kinds in the
/// order they come up.
///
/// `contour` counts the structures of one frame, whatever their kind, from 0; a structure is
/// on the frame of its first point. Structures without points are left out.
pub fn structures_to_rows<'a>(
    structures: impl IntoIterator<Item = &'a Structure>,
) -> Vec<(String, Table)> {
    let mut by_kind: Vec<(String, Vec<f64>)> = Vec::new();
    let mut per_frame: HashMap<u32, usize> = HashMap::new();
    for structure in structures {
        let Some(first) = structure.points.first() else {
            continue;
        };
        let counter = per_frame.entry(first.frame_index).or_insert(0);
        let contour = *counter as f64;
        *counter += 1;
        let closed = if structure.closed { 1.0 } else { 0.0 };
        let kind = structure.kind.name();
        let position = match by_kind.iter().position(|(name, _)| name == kind) {
            Some(position) => position,
            None => {
                by_kind.push((kind.to_string(), Vec::new()));
                by_kind.len() - 1
            }
        };
        by_kind[position].1.extend(
            structure
                .points
                .iter()
                .flat_map(|p| [p.frame_index as f64, p.x, p.y, p.z, contour, closed]),
        );
    }
    by_kind
        .into_iter()
        .map(|(kind, values)| (kind, Table::new(values.len() / 6, 6, values)))
        .collect()
}

/// Adds the rows of `other` to those of the same kind in `target`, new kinds at the end.
pub fn merge_structure_rows(target: &mut Vec<(String, Table)>, other: Vec<(String, Table)>) {
    for (kind, rows) in other {
        match target.iter_mut().find(|(name, _)| *name == kind) {
            Some((_, existing)) => existing.append(&rows),
            None => target.push((kind, rows)),
        }
    }
}

// ---------------------------------------------------------------------------
// Geometries into meshes
// ---------------------------------------------------------------------------

fn face_normal(vertices: &[Point], face: &[usize; 3]) -> Point {
    let [a, b, c] = face.map(|v| vertices[v]);
    let cross = (b - a).cross(&(c - b));
    let length = cross.norm();
    if length > ZERO_LENGTH {
        cross / length
    } else {
        Point::zeros()
    }
}

/// A tube through `contours`: a quad strip, split into two triangles each, between every
/// two consecutive contours, facing away from the centroid of the first one.
///
/// Fails for fewer than two contours, contours without points, and contours that differ in
/// their number of points.
pub fn contour_surface(contours: &[&Contour]) -> Result<SurfaceMesh, String> {
    if contours.len() < 2 {
        return Err("Need at least two contours to build a mesh.".to_string());
    }
    let n = contours[0].points.len();
    if n == 0 {
        return Err("the contours have no points".to_string());
    }
    if contours.iter().any(|contour| contour.points.len() != n) {
        return Err("the contours differ in their number of points".to_string());
    }
    let vertices: Vec<Point> = contours
        .iter()
        .flat_map(|contour| contour.points.iter().map(|p| Point::new(p.x, p.y, p.z)))
        .collect();
    let mut faces = Vec::with_capacity(2 * n * (contours.len() - 1));
    for i in 0..contours.len() - 1 {
        let (base_i, base_j) = (i * n, (i + 1) * n);
        for j in 0..n {
            let j1 = (j + 1) % n;
            // Quad corners: a and b on contour i, c and d on contour i + 1.
            let (a, b, c, d) = (base_i + j, base_i + j1, base_j + j1, base_j + j);
            faces.push([a, b, d]);
            faces.push([b, c, d]);
        }
    }
    // The first ring's centroid lies inside: if the first face looks at it, the whole tube
    // is wound inward.
    let (x, y, z) = contours[0].centroid.unwrap_or((0.0, 0.0, 0.0));
    let inside = Point::new(x, y, z);
    let first = faces[0];
    let centre = first.iter().map(|&v| vertices[v]).sum::<Point>() / 3.0;
    if face_normal(&vertices, &first).dot(&(centre - inside)) < 0.0 {
        for face in &mut faces {
            face.reverse();
        }
    }
    Ok(SurfaceMesh { vertices, faces })
}

/// The surface of one contour type across all frames: `geometry_to_trimesh`.
///
/// Frames without a contour of `contour_type` are left out. See [`contour_surface`] for the
/// mesh and for what fails.
pub fn geometry_to_mesh(
    geometry: &Geometry,
    contour_type: ContourType,
) -> Result<SurfaceMesh, String> {
    let contours: Vec<&Contour> = geometry
        .frames
        .iter()
        .filter_map(|frame| match contour_type {
            ContourType::Lumen => Some(&frame.lumen),
            other => frame.extras.get(&other),
        })
        .collect();
    contour_surface(&contours)
}

/// Whether `points` lie in one plane: the smallest singular value of the points around
/// their mean is below [`FLAT_CLUSTER`].
fn is_flat(points: &[Point]) -> bool {
    let count = points.len() as f64;
    let centre = points.iter().fold(Point::zeros(), |sum, p| sum + p) / count;
    let centred = DMatrix::from_fn(points.len(), 3, |row, axis| {
        points[row][axis] - centre[axis]
    });
    let smallest = centred
        .singular_values()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    smallest.is_nan() || smallest < FLAT_CLUSTER
}

/// The convex hull of `points` as a mesh of its corners, in the order of the points.
/// `None` if the points enclose no volume.
fn hull_mesh(points: &[Point]) -> Option<SurfaceMesh> {
    let faces = hull::convex_hull(points)?;
    let mut corners: Vec<usize> = faces.iter().flatten().copied().collect();
    corners.sort_unstable();
    corners.dedup();
    let position: HashMap<usize, usize> = corners
        .iter()
        .enumerate()
        .map(|(position, &corner)| (corner, position))
        .collect();
    let mesh = SurfaceMesh {
        vertices: corners.iter().map(|&corner| points[corner]).collect(),
        faces: faces
            .iter()
            .map(|face| face.map(|corner| position[&corner]))
            .collect(),
    };
    // Around the first corner, so that the place of the cloud does not blur its volume.
    let origin = mesh.vertices[0];
    let volume: f64 = mesh
        .faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.map(|v| mesh.vertices[v] - origin);
            a.dot(&b.cross(&c)) / 6.0
        })
        .sum();
    (volume > 0.0).then_some(mesh)
}

/// Meshes of one in-wall structure kind, one convex hull per cluster of its cloud:
/// `structure_to_trimesh`.
///
/// The clouds of `kind` on all frames are pooled. Points up to `link_distance` apart are
/// linked, every connected cluster becomes the convex hull of its points, in the order of
/// the first point of each cluster. Clusters of fewer than four points and clusters that lie
/// in one plane are left out. `kind` is read like a structure's kind (`"calcium"` is
/// `"calcification"`).
///
/// Fails for side branches, which are not closed structures.
pub fn structure_to_meshes(
    geometry: &Geometry,
    kind: &str,
    link_distance: f64,
) -> Result<Vec<SurfaceMesh>, String> {
    let kind = StructureKind::from_name(kind);
    if kind == StructureKind::Sidebranch {
        return Err("side branches are not meshed as closed structures".to_string());
    }
    let points: Vec<Point> = geometry
        .frames
        .iter()
        .flat_map(|frame| &frame.structures)
        .filter(|structure| structure.kind == kind)
        .flat_map(|structure| &structure.points)
        .map(|p| Point::new(p.x, p.y, p.z))
        .collect();
    if points.len() < 4 {
        return Ok(Vec::new());
    }
    let mut meshes = Vec::new();
    for members in hull::clusters(&points, link_distance) {
        if members.len() < 4 {
            continue;
        }
        let cluster: Vec<Point> = members.iter().map(|&member| points[member]).collect();
        if is_flat(&cluster) {
            continue;
        }
        meshes.extend(hull_mesh(&cluster));
    }
    Ok(meshes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::Collected;

    fn ring(frame: f64, radius: f64, z: f64, n: usize) -> Vec<[f64; 4]> {
        (0..n)
            .map(|k| {
                let angle = k as f64 * std::f64::consts::TAU / n as f64;
                [frame, radius * angle.cos(), radius * angle.sin(), z]
            })
            .collect()
    }

    fn rings(frames: &[f64], radius: f64, n: usize) -> Table {
        let rows: Vec<[f64; 4]> = frames
            .iter()
            .flat_map(|&frame| ring(frame, radius, frame, n))
            .collect();
        Table::from_rows(&rows)
    }

    fn value<T: fmt::Debug>(result: Result<T, ConvertError>) -> String {
        match result.unwrap_err() {
            ConvertError::Value(message) => message,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn sums_round_like_numpy() {
        // numpy.sum(numpy.arange(n) / 7.0) for these n.
        let expected = [
            (1, 0.0),
            (7, 3.0),
            (8, 4.0),
            (9, 5.142857142857142),
            (100, 707.1428571428571),
            (128, 1161.142857142857),
            (129, 1179.4285714285716),
            (1000, 71357.14285714286),
        ];
        for (n, sum) in expected {
            let values: Vec<f64> = (0..n).map(|k| k as f64 / 7.0).collect();
            assert_eq!(pairwise_sum(&values), sum, "the sum of {n} numbers");
        }
        assert_eq!(mean(&[1.0, 2.0, 4.0]), 7.0 / 3.0);
        assert!(mean(&[]).is_nan());
        assert_eq!(mean_in_sequence(&[0.1, 0.2, 0.3]), (0.1 + 0.2 + 0.3) / 3.0);
    }

    #[test]
    fn frame_numbers_are_read_like_python() {
        assert_eq!(frame_index(3.7), Ok(3));
        assert_eq!(frame_index(-0.5), Ok(0));
        assert_eq!(
            frame_index(f64::NAN),
            Err(ConvertError::Value(
                "cannot convert float NaN to integer".to_string()
            ))
        );
        assert!(matches!(frame_index(-1.0), Err(ConvertError::Overflow(_))));
        assert!(matches!(
            frame_index(f64::INFINITY),
            Err(ConvertError::Overflow(_))
        ));
        assert!(matches!(frame_index(5e9), Err(ConvertError::Overflow(_))));
        assert_eq!(frame_key(-2.9), -2);
        assert_eq!(frame_key(f64::NAN), i64::MIN);
    }

    #[test]
    fn input_contours_are_grouped_by_frame() {
        let mut rows = ring(12.0, 1.0, 1.0, 4);
        rows.extend(ring(10.4, 2.0, 0.0, 3));
        rows.push([12.9, 9.0, 9.0, 9.0]);
        let lumen = Table::from_rows(&rows);
        let eem = Table::from_rows(&[[12.0, 1.0, 2.0, 3.0], [99.0, 0.0, 0.0, 0.0]]);
        let reference = Table::from_rows(&[[12.0, 1.0, 0.0, 1.0, 1.0], [10.0, 2.0, 0.0, 0.0, 0.0]]);
        let input = input_contours_from_rows(&lumen, &eem, &reference).unwrap();

        let ids: Vec<u32> = input.lumen.iter().map(|c| c.id).collect();
        assert_eq!(ids, vec![10, 12]);
        let second = &input.lumen[1];
        assert_eq!(second.original_frame, 12);
        assert_eq!(second.kind, ContourType::Lumen);
        assert_eq!(second.points.len(), 5);
        let indices: Vec<u32> = second.points.iter().map(|p| p.point_index).collect();
        assert_eq!(indices, vec![0, 1, 2, 3, 4]);
        assert_eq!(second.points[4].x, 9.0);
        assert_eq!(second.points[4].frame_index, 12);
        let (x, _, z) = second.centroid.unwrap();
        assert!((x - 9.0 / 5.0).abs() < 1e-15);
        assert_eq!(z, mean(&[1.0, 1.0, 1.0, 1.0, 9.0]));

        let eem = input.eem.unwrap();
        assert_eq!(eem.len(), 1);
        assert_eq!((eem[0].id, eem[0].kind), (12, ContourType::Eem));
        let on: Vec<u32> = input
            .reference_points
            .iter()
            .map(|p| p.frame_index)
            .collect();
        assert_eq!(on, vec![12, 10]);

        let none = input_contours_from_rows(&lumen, &Table::empty(), &Table::empty()).unwrap();
        assert_eq!(none.eem, None);
        assert!(none.reference_points.is_empty());
    }

    #[test]
    fn input_contours_refuse_bad_rows() {
        let lumen = rings(&[0.0, 1.0], 1.0, 4);
        let empty = Table::empty();
        let call = |lumen: &Table, eem: &Table, reference: &Table| {
            value(input_contours_from_rows(lumen, eem, reference))
        };
        assert_eq!(call(&empty, &empty, &empty), "lumen_arr cannot be empty");
        assert_eq!(
            call(&Table::new(3, 0, Vec::new()), &empty, &empty),
            "lumen_arr cannot be empty"
        );
        // The reference rows are looked at first.
        assert_eq!(
            call(&empty, &empty, &Table::from_rows(&[[1.0, 2.0, 3.0]])),
            "reference rows must be [frame_index, x, y, z], got shape (1, 3)"
        );
        assert_eq!(
            call(
                &lumen,
                &empty,
                &Table::from_rows(&[[1.0, 0.0, 0.0, 0.0], [1.6, 0.0, 0.0, 0.0]])
            ),
            "at most one reference point per frame"
        );
        assert_eq!(
            call(&Table::from_rows(&[[1.0, 2.0, 3.0]]), &empty, &empty),
            "lumen_arr must have rows [frame_index, x, y, z], got shape (1, 3)"
        );
        assert_eq!(
            call(&lumen, &Table::from_rows(&[[1.0; 5]]), &empty),
            "eem_arr must have rows [frame_index, x, y, z], got shape (1, 5)"
        );
        assert_eq!(
            call(
                &Table::from_rows(&[[f64::NAN, 0.0, 0.0, 0.0]]),
                &empty,
                &empty
            ),
            "cannot convert float NaN to integer"
        );
        assert!(matches!(
            input_contours_from_rows(&Table::from_rows(&[[-1.0, 0.0, 0.0, 0.0]]), &empty, &empty),
            Err(ConvertError::Overflow(_))
        ));
    }

    #[test]
    fn layers_take_more_columns_and_add_in_sequence() {
        let rows = Table::from_rows(&[
            [4.0, 0.1, 1.0, 0.0, 7.0],
            [2.0, 5.0, 5.0, 5.0, 7.0],
            [4.0, 0.2, 2.0, 0.0, 7.0],
            [4.0, 0.3, 4.0, 0.0, 7.0],
        ]);
        let contours = layer_from_rows(&rows, ContourType::Eem).unwrap();
        assert_eq!(contours.len(), 2);
        assert_eq!((contours[0].id, contours[1].id), (2, 4));
        assert_eq!(contours[1].kind, ContourType::Eem);
        assert_eq!(contours[1].centroid.unwrap().0, (0.1 + 0.2 + 0.3) / 3.0);
        assert_eq!(contours[1].points[2].point_index, 2);
        assert!(layer_from_rows(&Table::empty(), ContourType::Lumen)
            .unwrap()
            .is_empty());
        assert_eq!(
            value(layer_from_rows(
                &Table::from_rows(&[[0.0; 3]; 4]),
                ContourType::Lumen
            )),
            "layer must be (N,4)-like, got shape (4, 3)"
        );
        assert_eq!(
            value(layer_from_rows(
                &Table::from_rows(&[[f64::NAN, 0.0, 0.0, 0.0]]),
                ContourType::Lumen
            )),
            "cannot convert float NaN to integer"
        );
    }

    #[test]
    fn structures_are_grouped_by_frame_and_contour() {
        let rows = Table::from_rows(&[
            [3.0, 0.0, 0.0, 3.0, 0.0, 1.0],
            [3.0, 1.0, 0.0, 3.0, 1.0, 0.0],
            [3.0, 0.0, 1.0, 3.0, 0.0, 0.0],
            [5.0, 2.0, 2.0, 5.0, 0.0, 7.0],
            [3.0, 1.0, 1.0, 3.0, 1.0, 1.0],
        ]);
        let structures = structures_from_rows("calcium", &rows).unwrap();
        assert_eq!(structures.len(), 3);
        assert!(structures
            .iter()
            .all(|s| s.kind == StructureKind::Calcification));
        let sizes: Vec<usize> = structures.iter().map(|s| s.points.len()).collect();
        assert_eq!(sizes, vec![2, 2, 1]);
        // Closed as the first row of each says.
        let closed: Vec<bool> = structures.iter().map(|s| s.closed).collect();
        assert_eq!(closed, vec![true, false, true]);
        assert_eq!(structures[0].points[1].point_index, 1);
        assert_eq!(structures[0].points[1].y, 1.0);
        assert_eq!(structures[2].points[0].frame_index, 5);

        let plain = Table::from_rows(&[[3.0, 0.0, 0.0, 3.0], [4.0, 1.0, 0.0, 3.0]]);
        let structures = structures_from_rows("fibrous_cap", &plain).unwrap();
        assert_eq!(structures.len(), 2);
        assert!(structures.iter().all(|s| s.closed));
        assert_eq!(
            structures[0].kind,
            StructureKind::Custom("fibrous_cap".to_string())
        );

        assert!(structures_from_rows("lipid", &Table::empty())
            .unwrap()
            .is_empty());
        assert_eq!(
            value(structures_from_rows(
                "lipid",
                &Table::from_rows(&[[0.0; 5]; 3])
            )),
            "structures['lipid'] must have rows [frame, x, y, z] or \
             [frame, x, y, z, contour, closed], got shape (3, 5)"
        );
    }

    #[test]
    fn structure_rows_count_the_contours_of_a_frame() {
        let rows = Table::from_rows(&[
            [3.0, 0.0, 0.0, 3.0, 0.0, 1.0],
            [3.0, 1.0, 0.0, 3.0, 4.0, 0.0],
            [5.0, 2.0, 2.0, 5.0, 2.0, 1.0],
        ]);
        let mut structures = structures_from_rows("lipid", &rows).unwrap();
        structures.insert(
            1,
            Structure::new(StructureKind::Calcification, true, Vec::new()),
        );
        structures.extend(
            structures_from_rows("calcium", &Table::from_rows(&[[3.0, 9.0, 9.0, 3.0]])).unwrap(),
        );
        let by_kind = structures_to_rows(&structures);
        assert_eq!(by_kind.len(), 2);
        assert_eq!(by_kind[0].0, "lipid");
        assert_eq!(
            by_kind[0].1,
            Table::from_rows(&[
                [3.0, 0.0, 0.0, 3.0, 0.0, 1.0],
                [3.0, 1.0, 0.0, 3.0, 1.0, 0.0],
                [5.0, 2.0, 2.0, 5.0, 0.0, 1.0],
            ])
        );
        assert_eq!(by_kind[1].0, "calcification");
        assert_eq!(
            by_kind[1].1,
            Table::from_rows(&[[3.0, 9.0, 9.0, 3.0, 2.0, 1.0]])
        );

        let mut merged = structures_to_rows(&structures[..1]);
        merge_structure_rows(&mut merged, structures_to_rows(&structures[2..]));
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].1.len(), 3);
        assert_eq!(
            points_to_rows(&structures[0].points),
            Table::from_rows(&[[3.0, 0.0, 0.0, 3.0]])
        );
        assert_eq!(points_to_rows(&[]).shape(), "(0, 4)");
    }

    #[test]
    fn geometry_from_rows_builds_the_frames() {
        let lumen = rings(&[5.0, 2.0, 3.0], 1.0, 6);
        let eem = rings(&[2.0, 5.0, 9.0], 2.0, 6);
        let wall = rings(&[3.0], 3.0, 4);
        let reference = Table::from_rows(&[[3.0, 1.0, 0.0, 3.0], [9.0, 0.0, 0.0, 0.0]]);
        let structures = vec![
            (
                "lipid".to_string(),
                Table::from_rows(&[[5.0, 0.0, 0.0, 5.0], [8.0, 0.0, 0.0, 8.0]]),
            ),
            (
                "calcium".to_string(),
                Table::from_rows(&[[5.0, 1.0, 0.0, 5.0], [7.0, 0.0, 0.0, 7.0]]),
            ),
        ];
        let mut report = Collected::default();
        let geometry = geometry_from_rows(
            &lumen,
            &eem,
            &Table::empty(),
            &wall,
            &reference,
            &structures,
            "rows",
            Some(3),
            &mut report,
        )
        .unwrap();

        let ids: Vec<u32> = geometry.frames.iter().map(|frame| frame.id).collect();
        assert_eq!(ids, vec![2, 3, 5]);
        assert_eq!(
            (geometry.label.as_str(), geometry.master_reference),
            ("rows", Some(3))
        );
        let [first, second, third] = &geometry.frames[..] else {
            panic!()
        };
        assert_eq!(first.centroid, first.lumen.centroid.unwrap());
        assert_eq!(first.extras.len(), 1);
        assert_eq!(first.extras[&ContourType::Eem].points.len(), 6);
        assert_eq!(first.extras[&ContourType::Eem].id, 2);
        assert_eq!(second.extras.len(), 1);
        assert_eq!(second.extras[&ContourType::Wall].kind, ContourType::Wall);
        assert_eq!(second.reference_point.unwrap().x, 1.0);
        assert_eq!(first.reference_point, None);
        let kinds: Vec<&str> = third.structures.iter().map(|s| s.kind.name()).collect();
        assert_eq!(kinds, vec!["lipid", "calcification"]);
        assert!(second.structures.is_empty());
        assert!(report.infos.is_empty());
        assert_eq!(
            report.warnings,
            vec![
                "dropped 2 structure(s) whose frame has no lumen rows".to_string(),
                "dropped reference point(s) on frame(s) [9] without lumen rows".to_string(),
            ]
        );

        let again = |master: Option<u32>| {
            geometry_from_rows(
                &lumen,
                &Table::empty(),
                &Table::empty(),
                &Table::empty(),
                &reference,
                &[],
                "rows",
                master,
                &mut Collected::default(),
            )
        };
        assert_eq!(
            value(again(Some(9))),
            "no reference point on original frame 9 in 'rows', references are on [3]"
        );
        assert_eq!(again(None).unwrap().master_reference, None);
        assert_eq!(
            value(geometry_from_rows(
                &Table::empty(),
                &eem,
                &Table::empty(),
                &Table::empty(),
                &Table::from_rows(&[[0.0; 2]]),
                &[],
                "",
                None,
                &mut Collected::default(),
            )),
            "lumen_arr cannot be empty"
        );
    }

    fn geometry(frames: &[f64], n: usize) -> Geometry {
        geometry_from_rows(
            &rings(frames, 1.0, n),
            &rings(&frames[1..], 2.0, n),
            &Table::empty(),
            &Table::empty(),
            &Table::empty(),
            &[],
            "",
            None,
            &mut Collected::default(),
        )
        .unwrap()
    }

    #[test]
    fn tube_faces_away_from_the_first_centroid() {
        let n = 12;
        let mut tube = geometry(&[0.0, 1.0, 2.5], n);
        for reversed in [false, true] {
            if reversed {
                for frame in &mut tube.frames {
                    frame.lumen.points.reverse();
                }
            }
            let mesh = geometry_to_mesh(&tube, ContourType::Lumen).unwrap();
            assert_eq!((mesh.vertices.len(), mesh.faces.len()), (3 * n, 4 * n));
            for face in &mesh.faces {
                let centre = face.iter().map(|&v| mesh.vertices[v]).sum::<Point>() / 3.0;
                let outwards = Point::new(centre.x, centre.y, 0.0);
                assert!(face_normal(&mesh.vertices, face).dot(&outwards) > 0.0);
            }
        }
        // The EEM is on two of the three frames only.
        let eem = geometry_to_mesh(&tube, ContourType::Eem).unwrap();
        assert_eq!((eem.vertices.len(), eem.faces.len()), (2 * n, 2 * n));
        assert_eq!(eem.vertices[0].z, 1.0);
        assert_eq!(
            geometry_to_mesh(&tube, ContourType::Wall),
            Err("Need at least two contours to build a mesh.".to_string())
        );
        tube.frames[1].lumen.points.pop();
        assert_eq!(
            geometry_to_mesh(&tube, ContourType::Lumen),
            Err("the contours differ in their number of points".to_string())
        );
        for frame in &mut tube.frames {
            frame.lumen.points.clear();
        }
        assert_eq!(
            geometry_to_mesh(&tube, ContourType::Lumen),
            Err("the contours have no points".to_string())
        );
    }

    #[test]
    fn structures_become_one_hull_per_cluster() {
        // Two rings of calcium around x = 0 on frames 0 and 1, two around x = 10 on frames
        // 1 and 2, a flat patch of lipid and three points of a custom kind.
        let shifted = |frame: f64, x: f64| -> Vec<[f64; 4]> {
            ring(frame, 1.0, frame, 12)
                .into_iter()
                .map(|[f, px, py, pz]| [f, px + x, py, pz])
                .collect()
        };
        let mut calcium = shifted(0.0, 0.0);
        calcium.extend(shifted(1.0, 0.0));
        calcium.extend(shifted(1.0, 10.0));
        calcium.extend(shifted(2.0, 10.0));
        let structures = vec![
            ("calcification".to_string(), Table::from_rows(&calcium)),
            (
                "lipid".to_string(),
                Table::from_rows(&ring(2.0, 1.0, 2.0, 9)),
            ),
            ("cap".to_string(), Table::from_rows(&ring(0.0, 1.0, 0.0, 3))),
        ];
        let geometry = geometry_from_rows(
            &rings(&[0.0, 1.0, 2.0], 3.0, 8),
            &Table::empty(),
            &Table::empty(),
            &Table::empty(),
            &Table::empty(),
            &structures,
            "",
            None,
            &mut Collected::default(),
        )
        .unwrap();

        let meshes = structure_to_meshes(&geometry, "calcium", 1.0).unwrap();
        assert_eq!(meshes.len(), 2);
        for (mesh, x) in meshes.iter().zip([0.0, 10.0]) {
            assert_eq!((mesh.vertices.len(), mesh.faces.len()), (24, 44));
            let centre = mesh.vertices.iter().sum::<Point>() / 24.0;
            assert!((centre.x - x).abs() < 1e-12);
            // Corners in the order of the points.
            assert_eq!(mesh.vertices[0].x, x + 1.0);
        }
        // Too short a link leaves every point alone, a long one joins both clusters.
        assert!(structure_to_meshes(&geometry, "calcium", 0.2)
            .unwrap()
            .is_empty());
        let joined = structure_to_meshes(&geometry, "calcification", 20.0).unwrap();
        assert_eq!(joined.len(), 1);
        assert!(joined[0].vertices.len() < 48);

        assert!(structure_to_meshes(&geometry, "lipid", 5.0)
            .unwrap()
            .is_empty());
        assert!(structure_to_meshes(&geometry, "cap", 5.0)
            .unwrap()
            .is_empty());
        assert!(structure_to_meshes(&geometry, "macrophage", 5.0)
            .unwrap()
            .is_empty());
        for branch in ["sidebranch", "branch", " Branch "] {
            assert_eq!(
                structure_to_meshes(&geometry, branch, 1.0),
                Err("side branches are not meshed as closed structures".to_string())
            );
        }
    }
}
