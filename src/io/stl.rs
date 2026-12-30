//! The STL file format: triangles that share no vertices, as bytes or as text.
//!
//! [`parse_stl`] takes from a file what `trimesh.load` takes from it, and [`binary_stl`]
//! writes what `trimesh.Trimesh.export` writes to a `.stl` file.

use crate::ccta::discretizing::SurfaceMesh;
use nalgebra::Vector3;

/// The header of a binary file: 80 bytes of anything and the number of triangles.
const HEADER_BYTES: usize = 84;
/// One triangle of a binary file: normal, three vertices, two bytes of attributes.
const TRIANGLE_BYTES: usize = 50;
/// Below this length a normal is written as zero (`trimesh.constants.tol.zero`).
const ZERO: f64 = 1.0e-13;

/// Three corners of a triangle.
pub type Triangle = [Vector3<f64>; 3];

/// The triangles of an STL file, one list per `solid`. A binary file is one solid.
///
/// The file is binary if its length is that of the triangle count in its header, whatever
/// its first bytes say. Otherwise it is read as text, from every `solid` to its `endsolid`.
/// Normals are not read. Fails on a file that is neither.
pub fn parse_stl(bytes: &[u8]) -> Result<Vec<Vec<Triangle>>, String> {
    if let Some(triangles) = parse_binary(bytes) {
        return Ok(vec![triangles]);
    }
    let solids = parse_text(&String::from_utf8_lossy(bytes))?;
    if solids.is_empty() {
        return Err(
            "not an STL file: its length does not fit the triangle count of a binary file \
             and it has no `solid` ... `endsolid` text"
                .to_string(),
        );
    }
    Ok(solids.into_iter().flatten().collect())
}

/// The triangles of a binary file, or `None` if the length does not fit its header.
fn parse_binary(bytes: &[u8]) -> Option<Vec<Triangle>> {
    let count = u32::from_le_bytes(bytes.get(80..HEADER_BYTES)?.try_into().ok()?) as usize;
    let body = &bytes[HEADER_BYTES..];
    if count.checked_mul(TRIANGLE_BYTES)? != body.len() {
        return None;
    }
    let number = |at: &[u8]| f64::from(f32::from_le_bytes([at[0], at[1], at[2], at[3]]));
    let (triangles, _) = body.as_chunks::<TRIANGLE_BYTES>();
    Some(
        triangles
            .iter()
            .map(|triangle| {
                // The first twelve bytes are the normal.
                [12, 24, 36].map(|start| {
                    Vector3::new(
                        number(&triangle[start..]),
                        number(&triangle[start + 4..]),
                        number(&triangle[start + 8..]),
                    )
                })
            })
            .collect(),
    )
}

/// The solids of a text file, as `trimesh.exchange.stl.load_stl_ascii` finds them: `None`
/// for a solid without a vertex. No solid at all if no `solid` is closed by an `endsolid`.
fn parse_text(text: &str) -> Result<Vec<Option<Vec<Triangle>>>, String> {
    let text = text.trim().to_lowercase();
    let mut solids = Vec::new();
    let mut position = 0;
    while position <= text.len() {
        let (Some(start), Some(end)) = (
            text[position..].find("solid").map(|at| at + position),
            text[position..].find("endsolid").map(|at| at + position),
        ) else {
            break;
        };
        position = end + "endsolid".len();
        if start > end {
            return Err("`endsolid` precedes `solid`!".to_string());
        }
        solids.push(solid_triangles(&text[start..end])?);
    }
    Ok(solids)
}

/// The triangles of the text of one solid: the numbers behind every `vertex` up to the end
/// of its line, three by three.
fn solid_triangles(solid: &str) -> Result<Option<Vec<Triangle>>, String> {
    let mut numbers: Vec<f64> = Vec::new();
    'lines: for after in solid.split("vertex").skip(1) {
        let line = match after.find('\n') {
            Some(end) => &after[..end],
            None => after,
        };
        for word in line.split_whitespace() {
            match word.parse::<f64>() {
                Ok(number) => numbers.push(number),
                // numpy stops reading at the first word that is no number.
                Err(_) => break 'lines,
            }
        }
    }
    if numbers.len() < 3 {
        return Ok(None);
    }
    if !numbers.len().is_multiple_of(3) {
        return Err("incorrect number of vertices".to_string());
    }
    let vertices: Vec<Vector3<f64>> = numbers
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[x, y, z]| Vector3::new(x, y, z))
        .collect();
    if !vertices.len().is_multiple_of(3) {
        return Err(format!(
            "a solid has {} vertices, which is not three for every triangle",
            vertices.len()
        ));
    }
    Ok(Some(vertices.as_chunks::<3>().0.to_vec()))
}

/// The unit normal of a triangle the way trimesh computes it, zero for a triangle without
/// area.
fn normal(triangle: &Triangle) -> Vector3<f64> {
    let [a, b, c] = triangle;
    let cross = (b - a).cross(&(c - b));
    let length = (cross.x * cross.x + cross.y * cross.y + cross.z * cross.z).sqrt();
    if length > ZERO {
        cross * (1.0 / length)
    } else {
        Vector3::zeros()
    }
}

/// `mesh` as the bytes of a binary STL file: an empty header, the number of faces, and for
/// every face its normal and its corners as 32-bit numbers.
pub fn binary_stl(mesh: &SurfaceMesh) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER_BYTES + TRIANGLE_BYTES * mesh.faces.len());
    bytes.resize(80, 0);
    bytes.extend((mesh.faces.len() as u32).to_le_bytes());
    for face in &mesh.faces {
        let triangle = face.map(|v| mesh.vertices[v]);
        for vector in std::iter::once(&normal(&triangle)).chain(&triangle) {
            for value in [vector.x, vector.y, vector.z] {
                bytes.extend((value as f32).to_le_bytes());
            }
        }
        bytes.extend([0, 0]);
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f64, y: f64, z: f64) -> Vector3<f64> {
        Vector3::new(x, y, z)
    }

    fn two_triangles() -> SurfaceMesh {
        SurfaceMesh {
            vertices: vec![
                p(0.0, 0.0, 0.0),
                p(1.5, 0.0, 0.0),
                p(0.0, 0.25, 0.0),
                p(1.5, 0.25, 2.0),
            ],
            faces: vec![[0, 1, 2], [1, 3, 2]],
        }
    }

    const TEXT: &str = "solid one\n facet normal 0 0 1\n  outer loop\n   vertex 0 0 0\n   \
        vertex 1.5e0 0 0\n   vertex 0 2.5E-1 0\n  endloop\n endfacet\nendsolid one\n";

    #[test]
    fn binary_file_holds_what_was_written() {
        let mesh = two_triangles();
        let bytes = binary_stl(&mesh);
        assert_eq!(bytes.len(), 84 + 2 * 50);
        assert!(bytes[..80].iter().all(|&b| b == 0));
        assert_eq!(bytes[80..84], [2, 0, 0, 0]);
        // The normal of the first face is +z.
        let normal: Vec<f32> = bytes[84..96]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert_eq!(normal, [0.0, 0.0, 1.0]);

        let solids = parse_stl(&bytes).unwrap();
        assert_eq!(solids.len(), 1);
        let expected: Vec<Triangle> = mesh
            .faces
            .iter()
            .map(|face| face.map(|v| mesh.vertices[v]))
            .collect();
        assert_eq!(solids[0], expected);
    }

    #[test]
    fn numbers_come_back_as_the_32_bit_values_of_the_file() {
        let mesh = SurfaceMesh {
            vertices: vec![
                p(0.1, 0.2, 0.3),
                p(1.0e-9, 123456.79, -7.7),
                p(4.0, 5.0, 6.0),
            ],
            faces: vec![[0, 1, 2]],
        };
        let solids = parse_stl(&binary_stl(&mesh)).unwrap();
        assert_eq!(
            solids[0][0][0],
            p(0.1f32 as f64, 0.2f32 as f64, 0.3f32 as f64)
        );
        assert_eq!(solids[0][0][1].y, 123456.79f32 as f64);
    }

    #[test]
    fn triangle_without_area_gets_a_zero_normal() {
        let mesh = SurfaceMesh {
            vertices: vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(2.0, 0.0, 0.0)],
            faces: vec![[0, 1, 2], [0, 0, 1]],
        };
        let bytes = binary_stl(&mesh);
        assert!(bytes[84..96].iter().all(|&b| b == 0));
        assert!(bytes[134..146].iter().all(|&b| b == 0));
    }

    #[test]
    fn file_that_starts_with_solid_is_binary_if_its_length_fits() {
        let mut bytes = binary_stl(&two_triangles());
        bytes[..5].copy_from_slice(b"solid");
        assert_eq!(parse_stl(&bytes).unwrap()[0].len(), 2);
    }

    #[test]
    fn text_is_read_whatever_its_case_and_line_ends() {
        let expected = vec![vec![[
            p(0.0, 0.0, 0.0),
            p(1.5, 0.0, 0.0),
            p(0.0, 0.25, 0.0),
        ]]];
        assert_eq!(parse_stl(TEXT.as_bytes()).unwrap(), expected);
        assert_eq!(parse_stl(TEXT.to_uppercase().as_bytes()).unwrap(), expected);
        assert_eq!(
            parse_stl(TEXT.replace('\n', "\r\n").as_bytes()).unwrap(),
            expected
        );
        assert_eq!(
            parse_stl(format!("\n\n  {TEXT}\n").as_bytes()).unwrap(),
            expected
        );
    }

    #[test]
    fn every_solid_of_a_text_file_is_read_and_empty_ones_are_left_out() {
        let text = format!("{TEXT}solid empty\nendsolid empty\n{TEXT}");
        let solids = parse_stl(text.as_bytes()).unwrap();
        assert_eq!(solids.len(), 2);
        assert_eq!(solids[0], solids[1]);

        // A file that only says it is empty is still an STL file.
        assert_eq!(
            parse_stl(b"solid a\nendsolid a\n").unwrap(),
            Vec::<Vec<Triangle>>::new()
        );
        let mut no_triangles = vec![0u8; 84];
        no_triangles[..5].copy_from_slice(b"empty");
        assert_eq!(
            parse_stl(&no_triangles).unwrap(),
            vec![Vec::<Triangle>::new()]
        );
    }

    #[test]
    fn what_is_no_stl_file_is_refused() {
        for bytes in [
            &b""[..],
            &[0u8; 40][..],
            b"this is no mesh at all\n",
            // No `endsolid`: the file was cut off.
            &TEXT.as_bytes()[..TEXT.len() - 13],
        ] {
            let error = parse_stl(bytes).unwrap_err();
            assert!(error.starts_with("not an STL file"), "{error}");
        }
        let whole = binary_stl(&two_triangles());
        assert!(parse_stl(&whole[..whole.len() - 30]).is_err());
        let mut longer = whole.clone();
        longer.extend([0u8; 10]);
        assert!(parse_stl(&longer).is_err());

        assert_eq!(
            parse_stl(b"endsolid a\nsolid a\n").unwrap_err(),
            "`endsolid` precedes `solid`!"
        );
        let two_numbers = TEXT.replace("vertex 0 2.5E-1 0", "vertex 0 2.5E-1");
        assert_eq!(
            parse_stl(two_numbers.as_bytes()).unwrap_err(),
            "incorrect number of vertices"
        );
        let two_vertices = TEXT.replace("   vertex 0 2.5E-1 0\n", "");
        assert_eq!(
            parse_stl(two_vertices.as_bytes()).unwrap_err(),
            "a solid has 2 vertices, which is not three for every triangle"
        );
    }
}
