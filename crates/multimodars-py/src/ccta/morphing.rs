//! Bindings for morphing a mesh: finding the scaling of a region along a centerline and
//! closing holes.
use crate::types::PyCenterline;
use multimodars::ccta::discretizing::SurfaceMesh;
use multimodars::ccta::morphing::{fill_holes, scaling};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Point3D = (f64, f64, f64);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(find_proximal_distal_scaling, m)?)?;
    m.add_function(wrap_pyfunction!(fill_holes_fan, m)?)?;
    Ok(())
}

/// Find the optimal diameter scaling for the proximal and distal regions.
///
/// Parameters
/// ----------
/// anomalous_points : list of tuple of float
///     ``(x, y, z)`` coordinates of the anomalous vessel region.
/// n_proximal : int
///     Number of proximal points used for comparison.
/// n_distal : int
///     Number of distal points used for comparison.
/// centerline : PyCenterline
///     Centerline of the vessel region.
/// proximal_reference : list of tuple of float
///     Reference ``(x, y, z)`` points from the CCTA mesh for the proximal region.
/// distal_reference : list of tuple of float
///     Reference ``(x, y, z)`` points for the distal region.
///
/// Returns
/// -------
/// proximal_scaling : float
///     Optimal scaling distance for the proximal region.
/// distal_scaling : float
///     Optimal scaling distance for the distal region.
///
/// Raises
/// ------
/// ValueError
///     If an end has nothing to compare: no anomalous points for it, no
///     reference points or an empty centerline.
///
/// Examples
/// --------
/// >>> import multimodars as mm
#[pyfunction]
pub fn find_proximal_distal_scaling(
    anomalous_points: Vec<Point3D>,
    n_proximal: usize,
    n_distal: usize,
    centerline: PyCenterline,
    proximal_reference: Vec<Point3D>,
    distal_reference: Vec<Point3D>,
) -> PyResult<(f64, f64)> {
    let rust_centerline = centerline.to_rust_centerline();
    let (prox_dist, distal_dist) = scaling::centerline_based_diameter_optimization(
        &anomalous_points,
        n_proximal,
        n_distal,
        &rust_centerline,
        &proximal_reference,
        &distal_reference,
    );
    let nothing_to_compare = |end: &str| {
        PyValueError::new_err(format!(
            "Nothing to compare for the {end} scaling: no anomalous points for it, no \
             reference points or an empty centerline"
        ))
    };
    Ok((
        prox_dist.ok_or_else(|| nothing_to_compare("proximal"))?,
        distal_dist.ok_or_else(|| nothing_to_compare("distal"))?,
    ))
}

/// Close every open boundary loop with a fan of triangles around its centroid.
///
/// Each loop gets one new vertex, its edge-length-weighted centroid, and one
/// triangle per loop edge, wound like the faces around the loop. A closed mesh
/// comes back unchanged.
///
/// Parameters
/// ----------
/// vertices : list of (float, float, float)
///     Mesh vertices.
/// faces : list of [int, int, int]
///     Mesh faces.
///
/// Returns
/// -------
/// (list of (float, float, float), list of [int, int, int])
///     Vertices (the input ones first, then one centroid per loop) and faces
///     (the input ones first, then the fans).
#[pyfunction]
pub fn fill_holes_fan(
    vertices: Vec<Point3D>,
    faces: Vec<[usize; 3]>,
) -> PyResult<(Vec<Point3D>, Vec<[usize; 3]>)> {
    let mesh =
        SurfaceMesh::new(&vertices, faces).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let (v, f) = fill_holes::fill_holes_fan(&mesh.vertices, &mesh.faces);
    Ok((v.iter().map(|p| (p.x, p.y, p.z)).collect(), f))
}
