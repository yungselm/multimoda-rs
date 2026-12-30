//! The arrays that cross the interface: points, numbers, meshes and strings.

use crate::{c_string, expect_output, invalid, slice, Failure, Outcome};
use multimodars::ccta::discretizing::SurfaceMesh;
use nalgebra::Vector3;
use std::ffi::{c_char, CString};

/// `count` points, `data` holding x, y and z of one after the other.
#[repr(C)]
pub struct MmPoints {
    pub data: *mut f64,
    pub count: usize,
}

/// `count` whole numbers: vertices of a mesh, branch ids, counts.
#[repr(C)]
pub struct MmInts {
    pub data: *mut i32,
    pub count: usize,
}

/// A triangle mesh: x, y and z of each vertex, and the three vertices of each face.
#[repr(C)]
pub struct MmMesh {
    pub vertices: *mut f64,
    pub vertex_count: usize,
    pub faces: *mut i32,
    pub face_count: usize,
}

/// A triangle mesh of the caller, laid out like [`MmMesh`]. Only read.
#[repr(C)]
pub struct MmMeshView {
    pub vertices: *const f64,
    pub vertex_count: usize,
    pub faces: *const i32,
    pub face_count: usize,
}

fn leak<T>(values: Vec<T>) -> *mut T {
    if values.is_empty() {
        return std::ptr::null_mut();
    }
    Box::into_raw(values.into_boxed_slice()).cast()
}

unsafe fn reclaim<T>(data: *mut T, len: usize) {
    if !data.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(data, len)));
    }
}

impl MmPoints {
    pub(crate) fn new(points: impl IntoIterator<Item = [f64; 3]>) -> Self {
        let data: Vec<f64> = points.into_iter().flatten().collect();
        Self {
            count: data.len() / 3,
            data: leak(data),
        }
    }

    pub(crate) fn of_vectors<'a>(points: impl IntoIterator<Item = &'a Vector3<f64>>) -> Self {
        Self::new(points.into_iter().map(|p| [p.x, p.y, p.z]))
    }
}

impl MmInts {
    pub(crate) fn new(values: impl IntoIterator<Item = usize>) -> Self {
        let data: Vec<i32> = values.into_iter().map(crate::int).collect();
        Self {
            count: data.len(),
            data: leak(data),
        }
    }
}

impl MmMesh {
    pub(crate) fn new(mesh: &SurfaceMesh) -> Self {
        let vertices: Vec<f64> = mesh.vertices.iter().flat_map(|v| [v.x, v.y, v.z]).collect();
        let faces: Vec<i32> = mesh
            .faces
            .iter()
            .flatten()
            .map(|&v| crate::int(v))
            .collect();
        Self {
            vertex_count: mesh.vertices.len(),
            vertices: leak(vertices),
            face_count: mesh.faces.len(),
            faces: leak(faces),
        }
    }
}

/// Writes an output of the interface.
pub(crate) unsafe fn put<T>(out: *mut T, value: T) {
    out.write(value);
}

/// Frees the points and leaves an empty array. Null and an empty array are nothing to free.
#[no_mangle]
pub unsafe extern "C" fn mm_points_free(points: *mut MmPoints) {
    if let Some(points) = points.as_mut() {
        reclaim(points.data, 3 * points.count);
        *points = MmPoints {
            data: std::ptr::null_mut(),
            count: 0,
        };
    }
}

/// Frees the numbers and leaves an empty array.
#[no_mangle]
pub unsafe extern "C" fn mm_ints_free(ints: *mut MmInts) {
    if let Some(ints) = ints.as_mut() {
        reclaim(ints.data, ints.count);
        *ints = MmInts {
            data: std::ptr::null_mut(),
            count: 0,
        };
    }
}

/// Frees the mesh and leaves an empty one.
#[no_mangle]
pub unsafe extern "C" fn mm_mesh_free(mesh: *mut MmMesh) {
    if let Some(mesh) = mesh.as_mut() {
        reclaim(mesh.vertices, 3 * mesh.vertex_count);
        reclaim(mesh.faces, 3 * mesh.face_count);
        *mesh = MmMesh {
            vertices: std::ptr::null_mut(),
            vertex_count: 0,
            faces: std::ptr::null_mut(),
            face_count: 0,
        };
    }
}

/// Frees a string this library returned.
#[no_mangle]
pub unsafe extern "C" fn mm_string_free(string: *mut c_char) {
    if !string.is_null() {
        drop(CString::from_raw(string));
    }
}

/// A string the caller owns.
pub(crate) fn string_out(text: &str) -> *mut c_char {
    c_string(text).into_raw()
}

// ---------------------------------------------------------------------------
// Arrays of the caller
// ---------------------------------------------------------------------------

/// Points of the caller, three numbers each.
pub(crate) unsafe fn points<'a>(
    data: *const f64,
    count: usize,
    what: &str,
) -> Result<&'a [[f64; 3]], Failure> {
    slice(data.cast::<[f64; 3]>(), count, what)
}

pub(crate) unsafe fn vectors(
    data: *const f64,
    count: usize,
    what: &str,
) -> Result<Vec<Vector3<f64>>, Failure> {
    Ok(points(data, count, what)?
        .iter()
        .map(|&p| Vector3::from(p))
        .collect())
}

pub(crate) unsafe fn tuples(
    data: *const f64,
    count: usize,
    what: &str,
) -> Result<Vec<(f64, f64, f64)>, Failure> {
    Ok(points(data, count, what)?
        .iter()
        .map(|&[x, y, z]| (x, y, z))
        .collect())
}

/// One point of the caller.
pub(crate) unsafe fn point(data: *const f64, what: &str) -> Result<(f64, f64, f64), Failure> {
    match data.cast::<[f64; 3]>().as_ref() {
        Some(&[x, y, z]) => Ok((x, y, z)),
        None => invalid(format!("{what} is null")),
    }
}

/// Vertices of a mesh of `vertex_count` vertices, as the caller lists them.
pub(crate) unsafe fn vertices(
    data: *const i32,
    count: usize,
    vertex_count: usize,
    what: &str,
) -> Result<Vec<usize>, Failure> {
    slice(data, count, what)?
        .iter()
        .map(|&vertex| match usize::try_from(vertex) {
            Ok(vertex) if vertex < vertex_count => Ok(vertex),
            _ => invalid(format!(
                "{what} names vertex {vertex}, the mesh has {vertex_count} vertices"
            )),
        })
        .collect()
}

/// The mesh of the caller. Fails if a face names a vertex the mesh does not have.
pub(crate) unsafe fn surface(mesh: *const MmMeshView) -> Result<SurfaceMesh, Failure> {
    let Some(mesh) = mesh.as_ref() else {
        return invalid("mesh is null");
    };
    let vertices = vectors(mesh.vertices, mesh.vertex_count, "mesh.vertices")?;
    let faces = slice(mesh.faces.cast::<[i32; 3]>(), mesh.face_count, "mesh.faces")?;
    let faces = faces
        .iter()
        .map(|face| {
            let mut corners = [0usize; 3];
            for (corner, &vertex) in corners.iter_mut().zip(face) {
                *corner = match usize::try_from(vertex) {
                    Ok(vertex) if vertex < vertices.len() => vertex,
                    _ => {
                        return invalid(format!(
                            "a face names vertex {vertex}, the mesh has {} vertices",
                            vertices.len()
                        ))
                    }
                };
            }
            Ok(corners)
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(SurfaceMesh { vertices, faces })
}

/// Hands a mesh to the caller.
pub(crate) unsafe fn put_mesh(out: *mut MmMesh, mesh: &SurfaceMesh) -> Outcome {
    expect_output(out, "the mesh to write to")?;
    put(out, MmMesh::new(mesh));
    Ok(())
}
