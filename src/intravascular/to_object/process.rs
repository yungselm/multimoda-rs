use super::interpolation::interpolate_contours;
use super::write_mtl::{create_mtl_for_contour_type, write_mtl_geometry};
use crate::intravascular::io::output;
use crate::intravascular::processing::process_utils::{
    extract_contours_by_type, get_contour_type_name,
};
use crate::types::native::contour::ContourType;
use crate::types::native::geometry::Geometry;
use crate::types::native::GeometryPair;
use anyhow::anyhow;
use std::path::Path;

/// Processes a given case by reading diastolic and systolic contours, aligning them,
/// computing displacements and UV coordinates, and finally writing out the OBJ, MTL, and texture files.
/// Additionally it can be specified how many interpolation steps should be used to generate the final meshes
/// used for the animation in blender.
pub fn process_case(
    case_name: &str,
    geometries: GeometryPair,
    output_dir: &str,
    interpolation_steps: usize,
    watertight: bool,
    contour_types: &[ContourType], // Specify which contour types to process
) -> anyhow::Result<GeometryPair> {
    std::fs::create_dir_all(output_dir)?;

    // Interpolation and displacements match frames by index, so only the overlap is written
    let facing = geometries.overlapping()?;

    // Interpolate between two geometries by creating new geometries with coordinates
    // in between the two geometries.
    let interpolated_geometries = interpolate_contours(
        &facing.geom_a,
        &facing.geom_b,
        interpolation_steps,
        contour_types,
    )?;

    // Use the new write_mtl_geometry that returns a HashMap
    let uv_coords_map = write_mtl_geometry(
        &interpolated_geometries,
        output_dir,
        case_name,
        contour_types,
    );

    // Write specified contour types using UV coordinates from the map
    println!("\nSaving files for '{}' to '{}'", case_name, output_dir);
    for contour_type in contour_types {
        if let Some(uv_coords) = uv_coords_map.get(contour_type) {
            output::write_geometry_vec_to_obj(
                *contour_type,
                case_name,
                output_dir,
                &interpolated_geometries,
                uv_coords,
                watertight,
            )?;
        } else {
            eprintln!("Warning: No UV coordinates found for contour type {contour_type:?}");
        }
    }

    Ok(geometries)
}

/// Writes a single [`Geometry`] to OBJ files (one per contour type) without interpolation or UV textures.
pub fn write_single_geometry(
    case_name: &str,
    geometry: Geometry,
    output_dir: &str,
    watertight: bool,
    contour_types: &[ContourType],
) -> anyhow::Result<Geometry> {
    std::fs::create_dir_all(output_dir)?;

    println!("\nSaving files for '{case_name}' to '{output_dir}'");
    for &contour_type in contour_types {
        let contours = contour_type.get_contours(&geometry);
        if contours.is_empty() {
            eprintln!("Warning: No contours found for type {contour_type:?}, skipping");
            continue;
        }

        let type_name = format!("{contour_type}").to_lowercase();
        let obj_filename = format!("{case_name}_{type_name}.obj");
        let mtl_filename = format!("{case_name}_{type_name}.mtl");
        let obj_path = Path::new(output_dir).join(&obj_filename);
        let mtl_path = Path::new(output_dir).join(&mtl_filename);

        create_mtl_for_contour_type(contour_type, &mtl_path)?;

        output::write_obj_mesh_without_uv(
            &contours,
            obj_path.to_str().unwrap(),
            &mtl_filename,
            watertight,
        )?;

        println!("Successfully wrote {} to {}", type_name, obj_path.display());
    }

    Ok(geometry)
}

/// Writes `geometry` as OBJ meshes into the folder `output_path`, one per contour type with
/// its material file and without a texture: `lumen.obj` with `lumen.mtl` and so on, with
/// `filename_prefix` and an underscore in front if it is not empty. The folder is made if it
/// is not there. A contour type the geometry has no contours of is skipped with a warning.
pub fn to_obj(
    geometry: &Geometry,
    output_path: &str,
    watertight: bool,
    contour_types: &[ContourType],
    filename_prefix: &str,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(output_path)
        .map_err(|e| anyhow!("Could not create output directory '{output_path}': {e}"))?;

    for &contour_type in contour_types {
        let contours = extract_contours_by_type(geometry, contour_type);
        if contours.is_empty() {
            eprintln!("Warning: No contours found for type {contour_type:?}, skipping");
            continue;
        }

        let type_name = get_contour_type_name(contour_type);
        let stem = if filename_prefix.is_empty() {
            type_name.to_string()
        } else {
            format!("{filename_prefix}_{type_name}")
        };
        let mtl_filename = format!("{stem}.mtl");
        let obj_path = Path::new(output_path).join(format!("{stem}.obj"));
        let mtl_path = Path::new(output_path).join(&mtl_filename);

        create_mtl_for_contour_type(contour_type, &mtl_path)
            .map_err(|e| anyhow!("Failed to create mtl for geometry: {e}"))?;
        let obj_file = obj_path
            .to_str()
            .ok_or_else(|| anyhow!("Invalid path for OBJ file"))?;
        output::write_obj_mesh_without_uv(&contours, obj_file, &mtl_filename, watertight)
            .map_err(|e| anyhow!("Failed to write {type_name} OBJ: {e}"))?;

        println!("Successfully wrote {} to {}", type_name, obj_path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intravascular::io::output::MATERIAL_NAME;
    use crate::intravascular::utils::test_utils::dummy_geometry;
    use std::collections::BTreeSet;

    fn folder(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("multimodars_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn names(dir: &Path) -> BTreeSet<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect()
    }

    #[test]
    fn test_to_obj_writes_a_mesh_and_its_material_per_contour_type() {
        let mut geometry = dummy_geometry();
        for frame in &mut geometry.frames {
            let mut wall = frame.lumen.clone();
            wall.kind = ContourType::Wall;
            frame.extras.insert(ContourType::Wall, wall);
        }
        // the folder is made, also below one that is not there yet
        let dir = folder("to_obj").join("nested");
        let out = dir.to_str().unwrap();
        // the geometry has no EEM: skipped
        let types = [ContourType::Lumen, ContourType::Eem, ContourType::Wall];

        to_obj(&geometry, out, true, &types, "").unwrap();
        let expected = ["lumen.mtl", "lumen.obj", "wall.mtl", "wall.obj"];
        assert_eq!(names(&dir), expected.map(String::from).into());

        to_obj(&geometry, out, false, &[ContourType::Lumen], "rest").unwrap();
        assert!(names(&dir).contains("rest_lumen.obj") && names(&dir).contains("rest_lumen.mtl"));

        // The OBJ names its material file without a folder and uses the material it defines.
        for stem in ["lumen", "wall", "rest_lumen"] {
            let obj = std::fs::read_to_string(dir.join(format!("{stem}.obj"))).unwrap();
            let mtl = std::fs::read_to_string(dir.join(format!("{stem}.mtl"))).unwrap();
            assert!(
                obj.lines().any(|l| l == format!("mtllib {stem}.mtl")),
                "{stem}"
            );
            assert!(
                obj.lines().any(|l| l == format!("usemtl {MATERIAL_NAME}")),
                "{stem}"
            );
            assert_eq!(
                mtl.lines().next(),
                Some(format!("newmtl {MATERIAL_NAME}").as_str())
            );
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn test_to_obj_says_which_folder_it_could_not_make() {
        let file = folder("to_obj_file");
        std::fs::write(&file, "in the way").unwrap();
        let below = file.join("out");
        let error = to_obj(
            &dummy_geometry(),
            below.to_str().unwrap(),
            true,
            &[ContourType::Lumen],
            "",
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.starts_with("Could not create output directory '"),
            "{error}"
        );
        let _ = std::fs::remove_file(file);
    }
}
