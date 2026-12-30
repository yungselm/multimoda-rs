//! The Python `results` dictionary and the core's [`LabeledMesh`], one made from the other.
//!
//! `results["mesh"]` is a `trimesh.Trimesh`. A label is a list of `(x, y, z)` tuples, the
//! coordinates of its vertices; `"rca_branches"` and `"lca_branches"` map branch ids to such
//! lists. The core names vertices by their index instead.
//!
//! The rims of the openings a removal left are ordered lists: `"boundary_points_1"`,
//! `"boundary_points_2"`, ... hold one ring each in walk order, `"boundary_points"` all of
//! them one after the other.

use std::collections::{BTreeMap, HashSet};

use multimodars::ccta::discretizing::SurfaceMesh;
use multimodars::ccta::labeled_mesh::{LabeledMesh, VertexLookup, Vessel};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Key of all rim points in one list.
const RIMS_KEY: &str = "boundary_points";
/// Start of the key of one rim: `"boundary_points_1"`, `"boundary_points_2"`, ...
const RIM_PREFIX: &str = "boundary_points_";

type Point3D = (f64, f64, f64);

/// The regions of the labelling in the order the Python functions added them to `results`.
/// Other regions follow by name.
const KEY_ORDER: [&str; 9] = [
    "aorta_points",
    "rca_points",
    "lca_points",
    "rca_removed_points",
    "lca_removed_points",
    "proximal_points",
    "distal_points",
    "anomalous_points",
    "off_path_points",
];

/// The labels of a [`LabeledMesh`], to see afterwards which of them a function changed.
pub struct Labels {
    regions: BTreeMap<String, Vec<usize>>,
    branches: BTreeMap<Vessel, BTreeMap<u32, Vec<usize>>>,
}

impl Labels {
    pub fn of(labeled: &LabeledMesh) -> Self {
        Self {
            regions: labeled.regions.clone(),
            branches: labeled.branches.clone(),
        }
    }

    /// No labels: with this as what was there before, every label is written.
    fn none() -> Self {
        Self {
            regions: BTreeMap::new(),
            branches: BTreeMap::new(),
        }
    }
}

/// A numpy array as nested lists; anything else as it is.
pub fn listed<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if value.hasattr("tolist")? {
        value.call_method0("tolist")
    } else {
        Ok(value.clone())
    }
}

/// A list of rows as a numpy array of `dtype` with `width` columns, also when it is empty.
pub fn array<'py, T>(
    py: Python<'py>,
    rows: T,
    dtype: &str,
    width: usize,
) -> PyResult<Bound<'py, PyAny>>
where
    T: IntoPyObject<'py>,
{
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype)?;
    py.import("numpy")?
        .call_method("asarray", (rows,), Some(&kwargs))?
        .call_method1("reshape", (-1, width))
}

/// `mesh` as a `trimesh.Trimesh`, built as it is (`process=False`).
pub fn trimesh<'py>(py: Python<'py>, mesh: &SurfaceMesh) -> PyResult<Bound<'py, PyAny>> {
    let vertices: Vec<[f64; 3]> = mesh.vertices.iter().map(|v| [v.x, v.y, v.z]).collect();
    let kwargs = PyDict::new(py);
    kwargs.set_item("vertices", array(py, vertices, "float64", 3)?)?;
    kwargs.set_item("faces", array(py, &mesh.faces, "int64", 3)?)?;
    kwargs.set_item("process", false)?;
    py.import("trimesh")?
        .getattr("Trimesh")?
        .call((), Some(&kwargs))
}

/// The vertices and faces of a `trimesh.Trimesh`.
pub fn surface_mesh(mesh: &Bound<'_, PyAny>) -> PyResult<SurfaceMesh> {
    let vertices: Vec<[f64; 3]> = listed(&mesh.getattr("vertices")?)?.extract()?;
    let faces: Vec<[usize; 3]> = listed(&mesh.getattr("faces")?)?.extract()?;
    let vertices: Vec<Point3D> = vertices.into_iter().map(|[x, y, z]| (x, y, z)).collect();
    SurfaceMesh::new(&vertices, faces).map_err(PyValueError::new_err)
}

/// Whether `key` holds the ordered points of a boundary ring (`"boundary_points"`,
/// `"boundary_points_1"`, `"prox_boundary_points"`, ...), which is not a label.
fn is_ring_key(key: &str) -> bool {
    key.contains("boundary_points")
}

/// Whether `value` is a list of points, going by its first entry like the Python helpers do.
pub fn is_point_list(value: &Bound<'_, PyAny>) -> bool {
    let Ok(list) = value.cast::<PyList>() else {
        return false;
    };
    match list.iter().next() {
        None => true,
        Some(first) => first.extract::<[f64; 3]>().is_ok(),
    }
}

/// `results` as a [`LabeledMesh`]: its mesh, every list of points as a region and the branch
/// labels. Boundary rings and everything that is not a label are left out.
///
/// Fails if a label holds a point that is not a vertex of the mesh, which happens when the
/// mesh was changed without its labels (see `sync_results_to_mesh`).
pub fn labeled_mesh(results: &Bound<'_, PyDict>) -> PyResult<LabeledMesh> {
    read_labels(results, true).map(|(labeled, _)| labeled)
}

/// The ordered point lists of a `results` dictionary that came with the [`LabeledMesh`] read
/// by [`labeled_mesh_with_rings`], to write them back the way they were stored.
pub struct Rings {
    /// Whether every rim has a key of its own.
    per_ring: bool,
    /// Whether all rim points are stored in one list as well.
    flat: bool,
    /// Ordered lists that are no rims of a removal (`"prox_boundary_points"` and
    /// `"dist_boundary_points"` of a stitch), with their key.
    seams: Vec<(String, Vec<usize>)>,
}

/// `results` as a [`LabeledMesh`] with its rims, for the functions that change the mesh.
///
/// Unlike [`labeled_mesh`] this drops points that are not vertices of the mesh from every
/// list, as these functions always did. A dictionary with only the flat `"boundary_points"`
/// has one rim, the list as it is.
pub fn labeled_mesh_with_rings(results: &Bound<'_, PyDict>) -> PyResult<(LabeledMesh, Rings)> {
    let (mut labeled, lookup) = read_labels(results, false)?;
    let ordered = |key: &str| -> PyResult<Option<Vec<usize>>> {
        let Some(value) = results.get_item(key)? else {
            return Ok(None);
        };
        if !is_point_list(&value) {
            return Ok(None);
        }
        let points: Vec<[f64; 3]> = value.extract()?;
        let on_mesh = |[x, y, z]: [f64; 3]| lookup.vertex((x, y, z));
        Ok(Some(points.into_iter().filter_map(on_mesh).collect()))
    };

    while let Some(rim) = ordered(&format!("{RIM_PREFIX}{}", labeled.rims.len() + 1))? {
        labeled.rims.push(rim);
    }
    let per_ring = !labeled.rims.is_empty();
    let flat = results.contains(RIMS_KEY)?;
    if !per_ring {
        labeled.rims.extend(ordered(RIMS_KEY)?);
    }

    let mut seams = Vec::new();
    for key in results.keys() {
        let Ok(key) = key.extract::<String>() else {
            continue;
        };
        if is_ring_key(&key) && !key.starts_with(RIMS_KEY) {
            if let Some(seam) = ordered(&key)? {
                seams.push((key, seam));
            }
        }
    }
    let rings = Rings {
        per_ring,
        flat,
        seams,
    };
    Ok((labeled, rings))
}

/// Writes the rims of `labeled` into `results`: one key per rim if `per_ring`, all of them in
/// one list if `flat`. Keys of rims from before are removed first, so that a rim that is gone
/// cannot be taken for one that is there.
fn write_rims(
    results: &Bound<'_, PyDict>,
    labeled: &LabeledMesh,
    per_ring: bool,
    flat: bool,
) -> PyResult<()> {
    if per_ring {
        for key in results.keys() {
            let stale = key
                .extract::<String>()
                .is_ok_and(|key| key.starts_with(RIM_PREFIX));
            if stale {
                results.del_item(key)?;
            }
        }
        for (n, rim) in labeled.rims.iter().enumerate() {
            results.set_item(format!("{RIM_PREFIX}{}", n + 1), labeled.coords(rim))?;
        }
    }
    if flat {
        let all: Vec<usize> = labeled.rims.iter().flatten().copied().collect();
        results.set_item(RIMS_KEY, labeled.coords(&all))?;
    }
    Ok(())
}

/// A copy of `results` with `mesh` and every label of `labeled`.
fn updated_results<'py>(
    results: &Bound<'py, PyDict>,
    labeled: &LabeledMesh,
) -> PyResult<Bound<'py, PyDict>> {
    let updated = results.copy()?;
    updated.set_item("mesh", trimesh(results.py(), &labeled.mesh)?)?;
    write_labels(&updated, &Labels::none(), labeled)?;
    Ok(updated)
}

impl Rings {
    /// Whether `results` stored every rim under a key of its own.
    pub fn has_ring_keys(&self) -> bool {
        self.per_ring
    }

    /// A copy of `results` for a mesh that lost vertices: with the mesh, labels and rims of
    /// `after`, which replace the rims `results` had. `before` is the mesh that was read.
    pub fn trimmed<'py>(
        &self,
        results: &Bound<'py, PyDict>,
        before: &LabeledMesh,
        after: &LabeledMesh,
    ) -> PyResult<Bound<'py, PyDict>> {
        let updated = updated_results(results, after)?;
        write_rims(&updated, after, true, true)?;
        // A vertex that stayed is where it was.
        let lookup = VertexLookup::new(&after.mesh);
        for (key, seam) in &self.seams {
            let mut points = before.coords(seam);
            points.retain(|&point| lookup.vertex(point).is_some());
            updated.set_item(key, points)?;
        }
        Ok(updated)
    }

    /// How the rims are stored in the results [`Rings::trimmed`] writes for `after`, which is
    /// what reading those results again would give: a key per rim and all of them in one
    /// list, and of every seam the vertices that stayed.
    pub fn after_trim(&self, before: &LabeledMesh, after: &LabeledMesh) -> Rings {
        let seams = if self.seams.is_empty() {
            Vec::new()
        } else {
            let lookup = VertexLookup::new(&after.mesh);
            let stayed = |seam: &Vec<usize>| -> Vec<usize> {
                let points = before.coords(seam);
                points
                    .into_iter()
                    .filter_map(|p| lookup.vertex(p))
                    .collect()
            };
            let carried = |(key, seam): &(String, Vec<usize>)| (key.clone(), stayed(seam));
            self.seams.iter().map(carried).collect()
        };
        Rings {
            per_ring: !after.rims.is_empty(),
            flat: true,
            seams,
        }
    }

    /// `labeled` with the seams as rims after its own, so that a cut carries them along
    /// (see [`Rings::cut`]).
    pub fn with_seams(&self, mut labeled: LabeledMesh) -> LabeledMesh {
        let seams = self.seams.iter().map(|(_, seam)| seam.clone());
        labeled.rims.extend(seams);
        labeled
    }

    /// A copy of `results` for a mesh that was cut: with the mesh, labels and rims of
    /// `after`, the rims stored the way `results` had them. `after` comes from the mesh of
    /// [`Rings::with_seams`]. Also returns `after` without the seams.
    pub fn cut<'py>(
        &self,
        results: &Bound<'py, PyDict>,
        mut after: LabeledMesh,
    ) -> PyResult<(Bound<'py, PyDict>, LabeledMesh)> {
        let seams = after.rims.split_off(after.rims.len() - self.seams.len());
        let updated = updated_results(results, &after)?;
        write_rims(&updated, &after, self.per_ring, self.flat)?;
        for ((key, _), seam) in self.seams.iter().zip(&seams) {
            updated.set_item(key, after.coords(seam))?;
        }
        Ok((updated, after))
    }
}

/// The mesh of `results`, its labels and the lookup of its vertices. `strict` fails on a
/// point that is not a vertex of the mesh, otherwise such points are left out.
fn read_labels(results: &Bound<'_, PyDict>, strict: bool) -> PyResult<(LabeledMesh, VertexLookup)> {
    let mesh = results
        .get_item("mesh")?
        .ok_or_else(|| PyKeyError::new_err("mesh"))?;
    read_labels_on(&mesh, results, strict)
}

/// The labels of `results` on `mesh`, which need not be `results["mesh"]`: every vertex at
/// the place of a labelled point has the label, points that are no vertex of the mesh are
/// left out.
pub fn labels_on(mesh: &Bound<'_, PyAny>, results: &Bound<'_, PyDict>) -> PyResult<LabeledMesh> {
    read_labels_on(mesh, results, false).map(|(labeled, _)| labeled)
}

fn read_labels_on(
    mesh: &Bound<'_, PyAny>,
    results: &Bound<'_, PyDict>,
    strict: bool,
) -> PyResult<(LabeledMesh, VertexLookup)> {
    let mut labeled = LabeledMesh::new(surface_mesh(mesh)?);
    let lookup = VertexLookup::new(&labeled.mesh);
    let vertices = |name: &str, value: &Bound<'_, PyAny>| -> PyResult<Vec<usize>> {
        let points: Vec<[f64; 3]> = value.extract()?;
        let points: Vec<Point3D> = points.into_iter().map(|[x, y, z]| (x, y, z)).collect();
        if !strict {
            return Ok(lookup.vertices_on_mesh(&points));
        }
        lookup.vertices(&points).map_err(|missing| {
            PyValueError::new_err(format!(
                "results[{name}] has {missing} of {} points that are not vertices of \
                 results['mesh']. Was the mesh changed without its labels?",
                points.len()
            ))
        })
    };

    for (key, value) in results.iter() {
        let Ok(key) = key.extract::<String>() else {
            continue;
        };
        if key == "mesh" || is_ring_key(&key) {
            continue;
        }
        if let Ok(branches) = value.cast::<PyDict>() {
            let Some(vessel) = key.strip_suffix("_branches").and_then(Vessel::from_name) else {
                continue;
            };
            let mut split = BTreeMap::new();
            for (branch, points) in branches.iter() {
                let branch: u32 = branch.extract()?;
                split.insert(branch, vertices(&format!("'{key}'][{branch}"), &points)?);
            }
            labeled.branches.insert(vessel, split);
        } else if is_point_list(&value) {
            let region = vertices(&format!("'{key}'"), &value)?;
            labeled.regions.insert(key, region);
        }
    }
    Ok((labeled, lookup))
}

/// Writes the labels of `after` that differ from `before` into `results`, and removes those
/// that are gone. A label that did not change keeps the list it had.
pub fn write_labels(
    results: &Bound<'_, PyDict>,
    before: &Labels,
    after: &LabeledMesh,
) -> PyResult<()> {
    for name in before.regions.keys() {
        if !after.regions.contains_key(name) && results.contains(name)? {
            results.del_item(name)?;
        }
    }
    for vessel in before.branches.keys() {
        if !after.branches.contains_key(vessel) && results.contains(vessel.branches_key())? {
            results.del_item(vessel.branches_key())?;
        }
    }

    let known = KEY_ORDER.iter().copied();
    let others = after.regions.keys().map(String::as_str);
    for name in known.chain(others.filter(|name| !KEY_ORDER.contains(name))) {
        let Some(vertices) = after.regions.get(name) else {
            continue;
        };
        if before.regions.get(name) != Some(vertices) {
            results.set_item(name, after.coords(vertices))?;
        }
    }
    for (vessel, split) in &after.branches {
        if before.branches.get(vessel) != Some(split) {
            let split: BTreeMap<u32, Vec<Point3D>> = split
                .iter()
                .map(|(&branch, vertices)| (branch, after.coords(vertices)))
                .collect();
            results.set_item(vessel.branches_key(), split)?;
        }
    }
    Ok(())
}

/// A new `results` dictionary: `mesh` and every label of `labeled`.
pub fn new_results<'py>(
    mesh: &Bound<'py, PyAny>,
    labeled: &LabeledMesh,
) -> PyResult<Bound<'py, PyDict>> {
    let results = PyDict::new(mesh.py());
    results.set_item("mesh", mesh)?;
    write_labels(&results, &Labels::none(), labeled)?;
    Ok(results)
}

/// A new `results` dictionary with `mesh` and every label of `labeled`, the keys in the order
/// the steps of the label pipeline add them: the regions of the geometry, the branches, then
/// the regions along the pullback.
pub fn new_results_in_steps<'py>(
    mesh: &Bound<'py, PyAny>,
    labeled: &LabeledMesh,
) -> PyResult<Bound<'py, PyDict>> {
    // The first five keys are those of the geometry.
    let (geometry, pullback): (BTreeMap<_, _>, BTreeMap<_, _>) = labeled
        .regions
        .clone()
        .into_iter()
        .partition(|(name, _)| KEY_ORDER[..5].contains(&name.as_str()));
    let results = PyDict::new(mesh.py());
    results.set_item("mesh", mesh)?;
    // Each step writes what the labels named as there before do not hold.
    let steps = [
        (pullback, labeled.branches.clone()),
        (labeled.regions.clone(), BTreeMap::new()),
        (geometry, labeled.branches.clone()),
    ];
    for (regions, branches) in steps {
        write_labels(&results, &Labels { regions, branches }, labeled)?;
    }
    Ok(results)
}

/// Bit pattern of a place, `-0.0` folded into `0.0`.
fn place_key((x, y, z): Point3D) -> [u64; 3] {
    [x, y, z].map(|value| (value + 0.0).to_bits())
}

/// `points` without those at the places `gone`: the list itself if it holds none of them,
/// and anything that is no list as it is.
fn without_places<'py>(
    points: &Bound<'py, PyAny>,
    gone: &HashSet<[u64; 3]>,
) -> PyResult<Bound<'py, PyAny>> {
    let Ok(list) = points.cast::<PyList>() else {
        return Ok(points.clone());
    };
    let stays = |point: &Bound<'py, PyAny>| match point.extract::<Point3D>() {
        Ok(point) => !gone.contains(&place_key(point)),
        Err(_) => true,
    };
    if list.iter().all(|point| stays(&point)) {
        return Ok(points.clone());
    }
    let left: Vec<Bound<'py, PyAny>> = list.iter().filter(stays).collect();
    Ok(PyList::new(points.py(), left)?.into_any())
}

/// Removes the points at the places `dropped` from every list of points in `results`, the
/// branch lists and the rings included.
pub fn drop_points(results: &Bound<'_, PyDict>, dropped: &[Point3D]) -> PyResult<()> {
    let gone: HashSet<[u64; 3]> = dropped.iter().copied().map(place_key).collect();
    let mut changed = Vec::new();
    for (name, value) in results.iter() {
        let is_branches = name
            .extract::<String>()
            .is_ok_and(|name| name.ends_with("_branches"));
        if let (true, Ok(branches)) = (is_branches, value.cast::<PyDict>()) {
            let filtered = PyDict::new(results.py());
            for (branch, points) in branches.iter() {
                filtered.set_item(branch, without_places(&points, &gone)?)?;
            }
            changed.push((name, filtered.into_any()));
        } else if is_point_list(&value) {
            changed.push((name, without_places(&value, &gone)?));
        }
    }
    for (name, value) in changed {
        results.set_item(name, value)?;
    }
    Ok(())
}
