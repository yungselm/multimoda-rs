//! Reading a mesh from a file, `multimodars/io/read_geometrical.py`.

use crate::ccta::discretizing::SurfaceMesh;
use crate::ccta::postprocessing::repair::{fix_normals, is_watertight};
use crate::ccta::stitching::stitch::{
    fill_small_holes, merge_vertices, nondegenerate_faces, unique_faces,
    without_unreferenced_vertices,
};
use crate::io::stl::{parse_stl, Triangle};
use crate::report::Report;
use std::fmt;
use std::path::Path;

/// Vertices of a file that agree to this many decimals are one vertex, and a face has to be
/// higher than ten to the minus this (`trimesh.constants.tol.merge`).
const MERGE_DIGITS: i32 = 8;

/// Why [`read_mesh`] gave no mesh. Shown as the message of the Python error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadMeshError {
    /// There is nothing at the path, a `FileNotFoundError` in Python.
    NotFound(String),
    /// What is there could not be read as a mesh, a `RuntimeError` in Python.
    Unreadable(String),
}

impl fmt::Display for ReadMeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadMeshError::NotFound(message) | ReadMeshError::Unreadable(message) => {
                f.write_str(message)
            }
        }
    }
}

impl std::error::Error for ReadMeshError {}

/// Load a mesh from an STL file and attempt lightweight repairs.
///
/// - The file is binary or text STL, told apart by its content. Other formats are refused.
/// - The vertices of each solid of the file that agree to eight decimals become one vertex.
///   The solids of a text file are not joined to each other.
/// - Double faces, the vertices no face uses and faces without area are removed, the faces
///   are wound consistently and outwards, and holes of three and four edges are closed.
/// - Returns the mesh even if it is not watertight, and warns in that case.
pub fn read_mesh(path: &Path, report: &mut dyn Report) -> Result<SurfaceMesh, ReadMeshError> {
    let shown = path.display();
    if !path.exists() {
        return Err(ReadMeshError::NotFound(format!(
            "Geometry file not found: {shown}"
        )));
    }
    let failed =
        |why: String| ReadMeshError::Unreadable(format!("Failed to load mesh from {shown}: {why}"));

    let file_type = path
        .extension()
        .map(|extension| extension.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if file_type != "stl" {
        return Err(failed(format!(
            "file_type '{file_type}' not supported, only STL files can be read"
        )));
    }
    let bytes = std::fs::read(path).map_err(|error| failed(error.to_string()))?;
    let solids = parse_stl(&bytes).map_err(failed)?;

    let mut mesh = loaded(&solids);
    mesh.faces = unique_faces(&mesh.faces);
    mesh = without_unreferenced_vertices(&mesh);
    mesh.faces = nondegenerate_faces(&mesh, 10f64.powi(-MERGE_DIGITS));
    fix_normals(&mut mesh);
    fill_small_holes(&mut mesh);

    if !is_watertight(&mesh) {
        report.warn(&format!(
            "Mesh from {shown} is not watertight after repairs"
        ));
    }
    Ok(mesh)
}

/// The solids as one mesh, the way `trimesh.load(path, force="mesh")` hands them over: a
/// triangle with a coordinate that is no finite number is left out, and the vertices of each
/// solid are merged.
fn loaded(solids: &[Vec<Triangle>]) -> SurfaceMesh {
    let mut mesh = SurfaceMesh {
        vertices: Vec::new(),
        faces: Vec::new(),
    };
    for triangles in solids {
        let mut solid = SurfaceMesh {
            vertices: Vec::with_capacity(3 * triangles.len()),
            faces: Vec::with_capacity(triangles.len()),
        };
        for triangle in triangles {
            if triangle.iter().all(|v| v.iter().all(|c| c.is_finite())) {
                let first = solid.vertices.len();
                solid.vertices.extend(triangle);
                solid.faces.push([first, first + 1, first + 2]);
            }
        }
        if solid.faces.is_empty() {
            continue;
        }
        let solid = merge_vertices(&solid, MERGE_DIGITS);
        let offset = mesh.vertices.len();
        mesh.vertices.extend(solid.vertices);
        mesh.faces
            .extend(solid.faces.iter().map(|face| face.map(|v| v + offset)));
    }
    mesh
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ccta::postprocessing::repair::tests::tetrahedron;
    use crate::io::stl::binary_stl;
    use crate::report::Collected;
    use nalgebra::Vector3;
    use std::path::PathBuf;

    /// A folder of its own for one test, removed when the test is over.
    pub(crate) struct Folder(pub PathBuf);

    impl Folder {
        pub(crate) fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("multimodars_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Folder(path)
        }

        pub(crate) fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn read(path: &Path) -> (Result<SurfaceMesh, ReadMeshError>, Collected) {
        let mut report = Collected::default();
        let mesh = read_mesh(path, &mut report);
        (mesh, report)
    }

    fn volume(mesh: &SurfaceMesh) -> f64 {
        mesh.faces
            .iter()
            .map(|face| {
                let [a, b, c] = face.map(|v| mesh.vertices[v]);
                a.dot(&b.cross(&c)) / 6.0
            })
            .sum()
    }

    #[test]
    fn closed_mesh_comes_back_with_shared_vertices_and_no_message() {
        let folder = Folder::new("read_closed");
        let written = tetrahedron();
        let (mesh, report) = read(&folder.file("t.stl", &binary_stl(&written)));
        let mesh = mesh.unwrap();
        // The vertices in the order the faces of the file name them first.
        let [a, b, c, d] = [0, 1, 2, 3].map(|v| written.vertices[v]);
        assert_eq!(mesh.vertices, [a, c, b, d]);
        assert_eq!(mesh.faces, [[0, 1, 2], [0, 2, 3], [2, 1, 3], [0, 3, 1]]);
        assert_eq!(report, Collected::default());
    }

    #[test]
    fn extension_may_be_upper_case() {
        let folder = Folder::new("read_upper");
        let (mesh, _) = read(&folder.file("T.STL", &binary_stl(&tetrahedron())));
        assert_eq!(mesh.unwrap().faces.len(), 4);
    }

    #[test]
    fn damage_is_repaired() {
        let folder = Folder::new("read_damage");
        let whole = tetrahedron();
        assert!(volume(&whole) > 0.0);

        // Inside out, one face twice, and a face without area.
        let mut damaged = whole.clone();
        for face in &mut damaged.faces {
            face.reverse();
        }
        damaged.faces.push(damaged.faces[1]);
        damaged.faces.push([0, 0, 1]);
        let (mesh, report) = read(&folder.file("damaged.stl", &binary_stl(&damaged)));
        let mesh = mesh.unwrap();
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.faces.len(), 4);
        assert!(is_watertight(&mesh));
        assert!((volume(&mesh) - volume(&whole)).abs() < 1e-12);
        assert!(report.warnings.is_empty());

        // A hole of three edges is closed.
        let mut open = whole.clone();
        open.faces.pop();
        let (mesh, report) = read(&folder.file("open.stl", &binary_stl(&open)));
        let mesh = mesh.unwrap();
        assert_eq!(mesh.faces.len(), 4);
        assert!(is_watertight(&mesh));
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn mesh_that_stays_open_is_returned_with_a_warning() {
        let folder = Folder::new("read_open");
        let mut open = tetrahedron();
        open.faces.truncate(2);
        let path = folder.file("open.stl", &binary_stl(&open));
        let (mesh, report) = read(&path);
        assert_eq!(mesh.unwrap().faces.len(), 2);
        assert_eq!(
            report.warnings,
            [format!(
                "Mesh from {} is not watertight after repairs",
                path.display()
            )]
        );
        assert!(report.infos.is_empty());

        // So is a file that says it holds no triangle.
        let (mesh, report) = read(&folder.file("none.stl", b"solid a\nendsolid a\n"));
        let mesh = mesh.unwrap();
        assert!(mesh.vertices.is_empty() && mesh.faces.is_empty());
        assert_eq!(report.warnings.len(), 1);
    }

    #[test]
    fn triangle_with_a_number_that_is_not_finite_is_left_out() {
        let folder = Folder::new("read_nan");
        let mut bytes = binary_stl(&tetrahedron());
        bytes[96..100].copy_from_slice(&f32::NAN.to_le_bytes());
        let (mesh, _) = read(&folder.file("nan.stl", &bytes));
        let mesh = mesh.unwrap();
        // The three faces that are left have a hole of three edges, which is closed.
        assert_eq!(mesh.faces.len(), 4);
        assert!(mesh
            .vertices
            .iter()
            .all(|v| v.iter().all(|c| c.is_finite())));
    }

    #[test]
    fn solids_of_a_text_file_are_not_joined() {
        let folder = Folder::new("read_solids");
        let text = |mesh: &SurfaceMesh| {
            let mut text = String::from("solid s\n");
            for face in &mesh.faces {
                text.push_str("facet normal 0 0 0\nouter loop\n");
                for &v in face {
                    let p: Vector3<f64> = mesh.vertices[v];
                    text.push_str(&format!("vertex {} {} {}\n", p.x, p.y, p.z));
                }
                text.push_str("endloop\nendfacet\n");
            }
            text + "endsolid s\n"
        };
        let one = text(&tetrahedron());
        let (mesh, report) = read(&folder.file("two.stl", format!("{one}{one}").as_bytes()));
        let mesh = mesh.unwrap();
        assert_eq!(mesh.vertices.len(), 8);
        assert_eq!(mesh.faces.len(), 8);
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn what_cannot_be_read_says_why() {
        let folder = Folder::new("read_errors");
        let missing = folder.0.join("not_there.stl");
        assert_eq!(
            read(&missing).0.unwrap_err(),
            ReadMeshError::NotFound(format!("Geometry file not found: {}", missing.display()))
        );

        let message = |path: &Path| match read(path).0.unwrap_err() {
            ReadMeshError::Unreadable(message) => message
                .strip_prefix(&format!("Failed to load mesh from {}: ", path.display()))
                .expect("names the file")
                .to_string(),
            other => panic!("{other:?}"),
        };
        let bytes = binary_stl(&tetrahedron());
        assert_eq!(
            message(&folder.file("mesh.obj", &bytes)),
            "file_type 'obj' not supported, only STL files can be read"
        );
        assert_eq!(
            message(&folder.file("mesh", &bytes)),
            "file_type '' not supported, only STL files can be read"
        );
        assert!(message(&folder.file("cut.stl", &bytes[..bytes.len() - 7]))
            .starts_with("not an STL file"));
        assert!(message(&folder.file("text.stl", b"no mesh\n")).starts_with("not an STL file"));
        assert_eq!(
            message(&folder.file("order.stl", b"endsolid a\nsolid a\n")),
            "`endsolid` precedes `solid`!"
        );
        let directory = folder.0.join("folder.stl");
        std::fs::create_dir(&directory).unwrap();
        assert!(!message(&directory).is_empty());
    }
}
