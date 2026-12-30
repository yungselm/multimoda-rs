//! Writing geometry files, `multimodars/io/write_geometries.py`.

use crate::ccta::discretizing::SurfaceMesh;
use crate::ccta::labeled_mesh::{region, LabeledMesh, Vessel};
use crate::ccta::regions::trim::{extract_with_border_faces, keep_regions};
use crate::io::stl::binary_stl;
use crate::report::{python_repr, Report};
use crate::types::native::Centerline;
use std::borrow::Cow;
use std::fmt;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// `error` with the path it happened at, as the errors of Python name the file.
fn at_path(error: std::io::Error, path: &Path) -> std::io::Error {
    std::io::Error::new(
        error.kind(),
        format!("{error}: {}", python_repr(&path.display().to_string())),
    )
}

/// Write out a centerline as an OBJ with:
///   - vertex positions (`v x y z`)
///   - vertex normals (`vn nx ny nz`), the tangents, if any tangent is set
///   - a single poly-line (`l 1 2 3 ... N`)
///
/// A point with a coordinate that is no finite number is left out. Says how many points
/// were written.
pub fn centerline_to_obj(
    centerline: &Centerline,
    path: &Path,
    report: &mut dyn Report,
) -> std::io::Result<()> {
    let finite = |v: &[f64; 3]| v.iter().all(|c| c.is_finite());
    let good: Vec<_> = centerline
        .points
        .iter()
        .filter(|point| {
            let at = &point.contour_point;
            finite(&[at.x, at.y, at.z])
        })
        .collect();

    let mut text = String::new();
    for point in &good {
        let at = &point.contour_point;
        let _ = writeln!(text, "v {:.6} {:.6} {:.6}", at.x, at.y, at.z);
    }
    let tangents: Vec<[f64; 3]> = good
        .iter()
        .map(|point| [point.tangent.x, point.tangent.y, point.tangent.z])
        .collect();
    if tangents.iter().any(finite) {
        for tangent in &tangents {
            let [x, y, z] = if finite(tangent) { *tangent } else { [0.0; 3] };
            let _ = writeln!(text, "vn {x:.6} {y:.6} {z:.6}");
        }
    }
    let indices: Vec<String> = (1..=good.len()).map(|i| i.to_string()).collect();
    let _ = writeln!(text, "l {}", indices.join(" "));

    std::fs::write(path, text).map_err(|error| at_path(error, path))?;
    report.info(&format!(
        "Wrote {} valid points to {}",
        good.len(),
        python_repr(&path.display().to_string())
    ));
    Ok(())
}

/// Why [`export_section_stl`] wrote no file.
#[derive(Debug)]
pub enum ExportError {
    /// The section asked for is none of `all`, `aorta`, `rca` and `lca`, a `ValueError` in
    /// Python.
    UnknownType(String),
    /// The folder could not be made or the file not be written, an `OSError` in Python.
    Io(std::io::Error),
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExportError::UnknownType(kind) => write!(
                f,
                "Unknown export type {}. Choose one of: 'all', 'aorta', 'rca', 'lca'.",
                python_repr(kind)
            ),
            ExportError::Io(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ExportError {}

impl From<std::io::Error> for ExportError {
    fn from(error: std::io::Error) -> Self {
        ExportError::Io(error)
    }
}

/// Export the mesh (or a labeled sub-region) as a binary STL file `<kind>.stl` in
/// `output_dir`, which is made if it is not there. Returns the path of the file.
///
/// `kind` is one of:
///
/// * `"all"`   - the full mesh as-is.
/// * `"aorta"` - only the aorta region: its vertices and the aortic wall the occlusion
///   removal took from the coronaries, and the faces between them.
/// * `"rca"`   - only the RCA region (includes adjacent aorta ring).
/// * `"lca"`   - only the LCA region (includes adjacent aorta ring).
///
/// A coronary without labelled vertices gives a file without faces. `"aorta"` gives the
/// full mesh if no vertex has one of its labels.
pub fn export_section_stl(
    labeled: &LabeledMesh,
    kind: &str,
    output_dir: &Path,
    report: &mut dyn Report,
) -> Result<PathBuf, ExportError> {
    std::fs::create_dir_all(output_dir).map_err(|error| at_path(error, output_dir))?;
    let mesh =
        section(labeled, kind, report).ok_or_else(|| ExportError::UnknownType(kind.to_string()))?;
    let path = output_dir.join(format!("{kind}.stl"));
    std::fs::write(&path, binary_stl(&mesh)).map_err(|error| at_path(error, &path))?;
    Ok(path)
}

/// The part of the mesh [`export_section_stl`] writes for `kind`, `None` for a kind there is
/// not.
fn section<'a>(
    labeled: &'a LabeledMesh,
    kind: &str,
    report: &mut dyn Report,
) -> Option<Cow<'a, SurfaceMesh>> {
    if kind == "all" {
        return Some(Cow::Borrowed(&labeled.mesh));
    }
    if kind == "aorta" {
        let regions = [
            region::AORTA,
            Vessel::Rca.removed_region(),
            Vessel::Lca.removed_region(),
        ];
        return Some(match keep_regions(labeled, &regions, Some(1), report) {
            Some(kept) => Cow::Owned(kept.mesh),
            None => Cow::Borrowed(&labeled.mesh),
        });
    }
    let vertices = labeled.region(Vessel::from_name(kind)?.points_region());
    Some(Cow::Owned(if vertices.is_empty() {
        SurfaceMesh {
            vertices: Vec::new(),
            faces: Vec::new(),
        }
    } else {
        extract_with_border_faces(&labeled.mesh, vertices)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccta::postprocessing::repair::tests::{tetrahedron, with_copy};
    use crate::io::read_geometrical::tests::Folder;
    use crate::io::stl::parse_stl;
    use crate::report::Collected;
    use crate::types::native::{Centerline, ContourPoint};
    use nalgebra::Vector3;

    fn centerline(points: &[(f64, f64, f64)]) -> Centerline {
        Centerline::from_contour_points(
            points
                .iter()
                .enumerate()
                .map(|(i, &(x, y, z))| ContourPoint {
                    frame_index: i as u32,
                    point_index: i as u32,
                    x,
                    y,
                    z,
                    aortic: false,
                })
                .collect(),
        )
    }

    #[test]
    fn centerline_is_written_with_its_tangents_and_one_line() {
        let folder = Folder::new("obj_centerline");
        let path = folder.0.join("it's.obj");
        let mut line = centerline(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.5), (2.0, 0.25, 1.0)]);
        line.points[0].tangent = Vector3::new(1.0, 0.0, 0.0);
        line.points[1].tangent = Vector3::new(f64::NAN, 0.0, 0.0);
        line.points[2].tangent = Vector3::new(-0.0, 0.6, 0.8000004);
        let mut report = Collected::default();
        centerline_to_obj(&line, &path, &mut report).unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "v 0.000000 0.000000 0.000000\n\
             v 1.000000 0.000000 0.500000\n\
             v 2.000000 0.250000 1.000000\n\
             vn 1.000000 0.000000 0.000000\n\
             vn 0.000000 0.000000 0.000000\n\
             vn -0.000000 0.600000 0.800000\n\
             l 1 2 3\n"
        );
        assert_eq!(
            report.infos,
            [format!("Wrote 3 valid points to \"{}\"", path.display())]
        );
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn points_that_are_not_finite_are_left_out_and_tangents_only_written_if_set() {
        let folder = Folder::new("obj_gaps");
        let path = folder.0.join("line.obj");
        let mut line = centerline(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]);
        line.points[1].contour_point.y = f64::INFINITY;
        for point in &mut line.points {
            point.tangent = Vector3::new(f64::NAN, f64::NAN, f64::NAN);
        }
        let mut report = Collected::default();
        centerline_to_obj(&line, &path, &mut report).unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "v 0.000000 0.000000 0.000000\nv 2.000000 0.000000 0.000000\nl 1 2\n"
        );
        assert_eq!(
            report.infos,
            [format!("Wrote 2 valid points to '{}'", path.display())]
        );

        // Nowhere to write to.
        let nowhere = folder.0.join("missing").join("line.obj");
        let error = centerline_to_obj(&line, &nowhere, &mut report).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
        assert!(error
            .to_string()
            .ends_with(&format!(": '{}'", nowhere.display())));
        assert_eq!(report.infos.len(), 1);
    }

    /// Two tetrahedra, the first labelled aorta and the second RCA, joined by one face that
    /// has two aorta vertices and one of the RCA.
    fn labelled() -> LabeledMesh {
        let mut mesh = with_copy(&tetrahedron(), Vector3::new(5.0, 0.0, 0.0));
        mesh.faces.push([1, 2, 4]);
        let mut labeled = LabeledMesh::new(mesh);
        labeled.set_region(region::AORTA, vec![0, 1, 2, 3]);
        labeled.set_region("rca_points", vec![4, 5, 6, 7]);
        labeled
    }

    fn triangles(path: &Path) -> Vec<[Vector3<f64>; 3]> {
        let solids = parse_stl(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(solids.len(), 1);
        solids.into_iter().next().unwrap()
    }

    #[test]
    fn each_section_is_written_to_a_file_of_its_name() {
        let folder = Folder::new("stl_sections");
        let out = folder.0.join("made").join("on the way");
        let labeled = labelled();
        let mut report = Collected::default();
        let mut export = |kind: &str| export_section_stl(&labeled, kind, &out, &mut report);

        let all = export("all").unwrap();
        assert_eq!(all, out.join("all.stl"));
        assert_eq!(std::fs::read(&all).unwrap(), binary_stl(&labeled.mesh));

        // The faces between aorta vertices only.
        let aorta = triangles(&export("aorta").unwrap());
        assert_eq!(aorta.len(), 4);
        assert!(aorta.iter().flatten().all(|v| v.x <= 1.0));

        // Every face that touches the vessel, the joining face included.
        let rca = triangles(&export("rca").unwrap());
        assert_eq!(rca.len(), 5);
        assert_eq!(rca.iter().flatten().filter(|v| v.x <= 1.0).count(), 2);

        // No vertex has the label: a file without faces.
        let lca = export("lca").unwrap();
        assert_eq!(std::fs::read(&lca).unwrap().len(), 84);
    }

    #[test]
    fn aorta_of_a_mesh_without_labels_is_the_whole_mesh() {
        let folder = Folder::new("stl_no_labels");
        let labeled = LabeledMesh::new(tetrahedron());
        let mut report = Collected::default();
        let path = export_section_stl(&labeled, "aorta", &folder.0, &mut report).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), binary_stl(&labeled.mesh));
    }

    #[test]
    fn unknown_section_and_a_folder_that_cannot_be_made_are_errors() {
        let folder = Folder::new("stl_errors");
        let labeled = labelled();
        let mut report = Collected::default();
        for (kind, shown) in [("RCA", "'RCA'"), ("aorta's", "\"aorta's\""), ("", "''")] {
            let error = export_section_stl(&labeled, kind, &folder.0, &mut report).unwrap_err();
            assert!(matches!(error, ExportError::UnknownType(_)));
            assert_eq!(
                error.to_string(),
                format!(
                    "Unknown export type {shown}. Choose one of: 'all', 'aorta', 'rca', 'lca'."
                )
            );
        }
        assert_eq!(std::fs::read_dir(&folder.0).unwrap().count(), 0);

        let file = folder.file("taken", b"x");
        let error = export_section_stl(&labeled, "all", &file, &mut report).unwrap_err();
        assert!(matches!(error, ExportError::Io(_)));
        assert!(error
            .to_string()
            .ends_with(&format!(": '{}'", file.display())));
    }
}
