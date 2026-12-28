//! The Python `results` dictionary and the core's [`LabeledMesh`], one made from the other.
//!
//! `results["mesh"]` is a `trimesh.Trimesh`. A label is a list of `(x, y, z)` tuples, the
//! coordinates of its vertices; `"rca_branches"` and `"lca_branches"` map branch ids to such
//! lists. The core names vertices by their index instead.

use std::collections::BTreeMap;

use multimodars::ccta::discretizing::SurfaceMesh;
use multimodars::ccta::labeled_mesh::{LabeledMesh, VertexLookup, Vessel};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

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
}

/// The vertices and faces of a `trimesh.Trimesh`.
pub fn surface_mesh(mesh: &Bound<'_, PyAny>) -> PyResult<SurfaceMesh> {
    let vertices: Vec<[f64; 3]> = mesh
        .getattr("vertices")?
        .call_method0("tolist")?
        .extract()?;
    let faces: Vec<[usize; 3]> = mesh.getattr("faces")?.call_method0("tolist")?.extract()?;
    let vertices: Vec<Point3D> = vertices.into_iter().map(|[x, y, z]| (x, y, z)).collect();
    SurfaceMesh::new(&vertices, faces).map_err(PyValueError::new_err)
}

/// Whether `key` holds the ordered points of a boundary ring (`"boundary_points"`,
/// `"boundary_points_1"`, `"prox_boundary_points"`, ...), which is not a label.
fn is_ring_key(key: &str) -> bool {
    key.contains("boundary_points")
}

/// Whether `value` is a list of points, going by its first entry like the Python helpers do.
fn is_point_list(value: &Bound<'_, PyAny>) -> bool {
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
    let mesh = results
        .get_item("mesh")?
        .ok_or_else(|| PyKeyError::new_err("mesh"))?;
    let mut labeled = LabeledMesh::new(surface_mesh(&mesh)?);
    let lookup = VertexLookup::new(&labeled.mesh);
    let vertices = |name: &str, value: &Bound<'_, PyAny>| -> PyResult<Vec<usize>> {
        let points: Vec<[f64; 3]> = value.extract()?;
        let points: Vec<Point3D> = points.into_iter().map(|[x, y, z]| (x, y, z)).collect();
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
    Ok(labeled)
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
    let nothing = Labels {
        regions: BTreeMap::new(),
        branches: BTreeMap::new(),
    };
    write_labels(&results, &nothing, labeled)?;
    Ok(results)
}
