use anyhow::{anyhow, Context, Result};
use crossbeam::thread;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::intravascular::io::input::InputData;
use crate::intravascular::io::output;
use crate::intravascular::processing::align_between;
use crate::intravascular::processing::align_within;
use crate::intravascular::processing::align_within::AlignLog;
use crate::intravascular::processing::postprocessing as postprocess;
use crate::intravascular::processing::preprocessing;
use crate::intravascular::processing::preprocessing::ProcessingOptions;
use crate::intravascular::to_object;
use crate::types::native::contour::ContourType;
use crate::types::native::geometry::Geometry;
use crate::types::native::GeometryPair;

// tolerance of distance between frames [mm], that counts as 0
const TOLERANCE: f64 = 0.03;

type AlignedGeoms4 = (
    Geometry,
    Geometry,
    Geometry,
    Geometry,
    Vec<AlignLog>,
    Vec<AlignLog>,
    Vec<AlignLog>,
    Vec<AlignLog>,
    bool,
    bool,
    bool,
    bool,
);
type AlignedGeoms2 = (Geometry, Geometry, Vec<AlignLog>, Vec<AlignLog>, bool, bool);
type FullProcessResult = (
    GeometryPair,
    GeometryPair,
    GeometryPair,
    GeometryPair,
    Vec<AlignLog>,
    Vec<AlignLog>,
    Vec<AlignLog>,
    Vec<AlignLog>,
);
type DoublePairProcessResult = (
    GeometryPair,
    GeometryPair,
    Vec<AlignLog>,
    Vec<AlignLog>,
    Vec<AlignLog>,
    Vec<AlignLog>,
);

fn maybe_postprocess(
    pair: &GeometryPair,
    tolerance: f64,
    anomalous: bool,
    postprocessing: bool,
) -> anyhow::Result<GeometryPair> {
    if postprocessing {
        postprocess::postprocess_geom_pair(pair, tolerance, anomalous)
            .with_context(|| format!("Failed postprocessing of {}", pair.label))
    } else {
        Ok(pair.clone())
    }
}

/// Sets new master references on a pair and re-runs the between-alignment around them.
///
/// `None` keeps a geometry's current master. With `postprocessing` the pair is resampled
/// again, as in the processing pipelines. Run it before centerline alignment, the
/// between-alignment works on pullback coordinates.
pub fn realign_pair_rs(
    pair: &GeometryPair,
    master_a: Option<u32>,
    master_b: Option<u32>,
    range_deg: f64,
    step_deg: f64,
    sample_size: usize,
    postprocessing: bool,
) -> Result<GeometryPair> {
    let mut geom_a = pair.geom_a.clone();
    let mut geom_b = pair.geom_b.clone();
    if let Some(master) = master_a {
        geom_a.set_master_reference(master)?;
    }
    if let Some(master) = master_b {
        geom_b.set_master_reference(master)?;
    }
    let anomalous = [&geom_a, &geom_b].iter().any(|g| {
        g.master_frame_idx()
            .is_ok_and(|i| align_within::is_anomalous_coronary(&g.frames[i]))
    });

    let mut realigned = align_between::align_between_geometries(
        &mut geom_a,
        &mut geom_b,
        range_deg,
        step_deg,
        sample_size,
    )?;
    realigned.label = pair.label.clone();
    maybe_postprocess(&realigned, TOLERANCE, anomalous, postprocessing)
}

pub fn full_processing_rs(
    labels: Vec<String>,
    image_center: (f64, f64),
    radius: f64,
    n_points: u32,
    input_path_a: Option<&str>,
    input_path_b: Option<&str>,
    input_data_a: Option<InputData>,
    input_data_b: Option<InputData>,
    input_data_c: Option<InputData>,
    input_data_d: Option<InputData>,
    write_obj: bool,
    interpolation_steps: usize,
    contour_types: Vec<ContourType>,
    watertight: bool,
    output_path_a: &str,
    output_path_b: &str,
    output_path_c: &str,
    output_path_d: &str,
    step_deg: f64,
    range_deg: f64,
    smooth: bool,
    bruteforce: bool,
    sample_size: usize,
    postprocessing: bool,
    master_references: Vec<Option<u32>>,
) -> Result<FullProcessResult> {
    let mut geometries = preprocessing::prepare_n_geometries(
        &labels,
        image_center,
        radius,
        n_points,
        Some(
            vec![input_data_a, input_data_b, input_data_c, input_data_d]
                .into_iter()
                .flatten()
                .collect(),
        ),
        true, // not used for full
        input_path_a.map(Path::new),
        input_path_b.map(Path::new),
        ProcessingOptions::Full,
        &master_references,
    )
    .context("Failed to prepare geometries for full processing")?;

    if geometries.len() != 4 {
        return Err(anyhow!(
            "Full processing requires exactly 4 geometries, got {}",
            geometries.len()
        ));
    }

    let mut geom_a = geometries.remove(0);
    let mut geom_b = geometries.remove(0);
    let mut geom_c = geometries.remove(0);
    let mut geom_d = geometries.remove(0);

    let (
        mut geom_a,
        mut geom_b,
        mut geom_c,
        mut geom_d,
        logs_a,
        logs_b,
        logs_c,
        logs_d,
        bool_a,
        bool_b,
        bool_c,
        bool_d,
    ) = thread::scope(|s| -> Result<AlignedGeoms4> {
        let geom_a_handle = s.spawn(|_| -> anyhow::Result<_> {
            let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                &mut geom_a,
                step_deg,
                range_deg,
                smooth,
                bruteforce,
                sample_size,
            )
            .context("Failed to align frames within geometry A")?;
            Ok((geom, logs, anomalous_bool))
        });

        let geom_b_handle = s.spawn(|_| -> anyhow::Result<_> {
            let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                &mut geom_b,
                step_deg,
                range_deg,
                smooth,
                bruteforce,
                sample_size,
            )
            .context("Failed to align frames within geometry B")?;
            Ok((geom, logs, anomalous_bool))
        });

        let geom_c_handle = s.spawn(|_| -> anyhow::Result<_> {
            let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                &mut geom_c,
                step_deg,
                range_deg,
                smooth,
                bruteforce,
                sample_size,
            )
            .context("Failed to align frames within geometry C")?;
            Ok((geom, logs, anomalous_bool))
        });

        let geom_d_handle = s.spawn(|_| -> anyhow::Result<_> {
            let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                &mut geom_d,
                step_deg,
                range_deg,
                smooth,
                bruteforce,
                sample_size,
            )
            .context("Failed to align frames within geometry D")?;
            Ok((geom, logs, anomalous_bool))
        });

        let (geom_a, logs_a, bool_a) = geom_a_handle.join().unwrap()?;
        let (geom_b, logs_b, bool_b) = geom_b_handle.join().unwrap()?;
        let (geom_c, logs_c, bool_c) = geom_c_handle.join().unwrap()?;
        let (geom_d, logs_d, bool_d) = geom_d_handle.join().unwrap()?;

        Ok((
            geom_a, geom_b, geom_c, geom_d, logs_a, logs_b, logs_c, logs_d, bool_a, bool_b, bool_c,
            bool_d,
        ))
    })
    .map_err(|e| anyhow!("Thread execution failed: {e:?}"))??;

    // First parallel batch: AB and CD (independent pairs)
    let (geom_pair_ab, geom_pair_cd) = thread::scope(|s| -> Result<(GeometryPair, GeometryPair)> {
        let geompair_ab_handle = s.spawn(|_| -> anyhow::Result<_> {
            align_between::align_between_geometries(
                &mut geom_a,
                &mut geom_b,
                range_deg,
                step_deg,
                sample_size,
            )
            .context(format!(
                "Failed to align frames between geometry {} and {}",
                geom_a.label, geom_b.label
            ))
        });

        let geompair_cd_handle = s.spawn(|_| -> anyhow::Result<_> {
            align_between::align_between_geometries(
                &mut geom_c,
                &mut geom_d,
                range_deg,
                step_deg,
                sample_size,
            )
            .context(format!(
                "Failed to align frames between geometry {} and {}",
                geom_c.label, geom_d.label
            ))
        });

        let geom_pair_ab = geompair_ab_handle.join().unwrap()?;
        let geom_pair_cd = geompair_cd_handle.join().unwrap()?;

        Ok((geom_pair_ab, geom_pair_cd))
    })
    .map_err(|e| anyhow!("Thread execution failed: {e:?}"))??;

    // Second parallel batch: AC and BD (independent pairs)
    let (geom_pair_ac, geom_pair_bd) = thread::scope(|s| -> Result<(GeometryPair, GeometryPair)> {
        let geompair_ac_handle = s.spawn(|_| -> anyhow::Result<_> {
            align_between::align_between_geometries(
                &mut geom_a,
                &mut geom_c,
                range_deg,
                step_deg,
                sample_size,
            )
            .context(format!(
                "Failed to align frames between geometry {} and {}",
                geom_a.label, geom_c.label
            ))
        });

        let geompair_bd_handle = s.spawn(|_| -> anyhow::Result<_> {
            align_between::align_between_geometries(
                &mut geom_b,
                &mut geom_d,
                range_deg,
                step_deg,
                sample_size,
            )
            .context(format!(
                "Failed to align frames between geometry {} and {}",
                geom_b.label, geom_d.label
            ))
        });

        let geom_pair_ac = geompair_ac_handle.join().unwrap()?;
        let geom_pair_bd = geompair_bd_handle.join().unwrap()?;

        Ok((geom_pair_ac, geom_pair_bd))
    })
    .map_err(|e| anyhow!("Thread execution failed: {e:?}"))??;

    // safety, if any pair is anomalous try to build wall with aortic thickness, fallback anyways just wall 1mm offset.
    let anomalous = bool_a || bool_b || bool_c || bool_d;

    let geom_ab_postprocessed =
        maybe_postprocess(&geom_pair_ab, TOLERANCE, anomalous, postprocessing)?;
    let geom_cd_postprocessed =
        maybe_postprocess(&geom_pair_cd, TOLERANCE, anomalous, postprocessing)?;
    let geom_ac_postprocessed =
        maybe_postprocess(&geom_pair_ac, TOLERANCE, anomalous, postprocessing)?;
    let geom_bd_postprocessed =
        maybe_postprocess(&geom_pair_bd, TOLERANCE, anomalous, postprocessing)?;

    let ab_label = geom_ab_postprocessed.label.clone();
    let geom_ab_final = if write_obj {
        to_object::process_case(
            &ab_label,
            geom_ab_postprocessed,
            output_path_a,
            interpolation_steps,
            watertight,
            &contour_types,
        )
        .context("process case failed for geom_ab")?
    } else {
        geom_ab_postprocessed
    };

    let cd_label = geom_cd_postprocessed.label.clone();
    let geom_cd_final = if write_obj {
        to_object::process_case(
            &cd_label,
            geom_cd_postprocessed,
            output_path_b,
            interpolation_steps,
            watertight,
            &contour_types,
        )
        .context("process case failed for geom_cd")?
    } else {
        geom_cd_postprocessed
    };

    let ac_label = geom_ac_postprocessed.label.clone();
    let geom_ac_final = if write_obj {
        to_object::process_case(
            &ac_label,
            geom_ac_postprocessed,
            output_path_c,
            interpolation_steps,
            watertight,
            &contour_types,
        )
        .context("process case failed for geom_ac")?
    } else {
        geom_ac_postprocessed
    };

    let bd_label = geom_bd_postprocessed.label.clone();
    let geom_bd_final = if write_obj {
        to_object::process_case(
            &bd_label,
            geom_bd_postprocessed,
            output_path_d,
            interpolation_steps,
            watertight,
            &contour_types,
        )
        .context("process case failed for geom_bd")?
    } else {
        geom_bd_postprocessed
    };

    Ok((
        geom_ab_final,
        geom_cd_final,
        geom_ac_final,
        geom_bd_final,
        logs_a,
        logs_b,
        logs_c,
        logs_d,
    ))
}

pub fn double_pair_processing_rs(
    labels: Vec<String>,
    image_center: (f64, f64),
    radius: f64,
    n_points: u32,
    input_path_a: Option<&str>,
    input_path_b: Option<&str>,
    input_data_a: Option<InputData>,
    input_data_b: Option<InputData>,
    input_data_c: Option<InputData>,
    input_data_d: Option<InputData>,
    write_obj: bool,
    interpolation_steps: usize,
    contour_types: Vec<ContourType>,
    watertight: bool,
    output_path_a: &str,
    output_path_b: &str,
    step_deg: f64,
    range_deg: f64,
    smooth: bool,
    bruteforce: bool,
    sample_size: usize,
    postprocessing: bool,
    master_references: Vec<Option<u32>>,
) -> Result<DoublePairProcessResult> {
    let mut geometries = preprocessing::prepare_n_geometries(
        &labels,
        image_center,
        radius,
        n_points,
        Some(
            vec![input_data_a, input_data_b, input_data_c, input_data_d]
                .into_iter()
                .flatten()
                .collect(),
        ),
        true, // not used for full
        input_path_a.map(Path::new),
        input_path_b.map(Path::new),
        ProcessingOptions::Full,
        &master_references,
    )
    .context("Failed to prepare geometries for full processing")?;

    if geometries.len() != 4 {
        return Err(anyhow!(
            "Double Pair processing requires exactly 4 geometries, got {}",
            geometries.len()
        ));
    }

    let mut geom_a = geometries.remove(0);
    let mut geom_b = geometries.remove(0);
    let mut geom_c = geometries.remove(0);
    let mut geom_d = geometries.remove(0);

    let (
        mut geom_a,
        mut geom_b,
        mut geom_c,
        mut geom_d,
        logs_a,
        logs_b,
        logs_c,
        logs_d,
        bool_a,
        bool_b,
        bool_c,
        bool_d,
    ) = thread::scope(|s| -> Result<AlignedGeoms4> {
        let geom_a_handle = s.spawn(|_| -> anyhow::Result<_> {
            let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                &mut geom_a,
                step_deg,
                range_deg,
                smooth,
                bruteforce,
                sample_size,
            )
            .context("Failed to align frames within geometry A")?;
            Ok((geom, logs, anomalous_bool))
        });

        let geom_b_handle = s.spawn(|_| -> anyhow::Result<_> {
            let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                &mut geom_b,
                step_deg,
                range_deg,
                smooth,
                bruteforce,
                sample_size,
            )
            .context("Failed to align frames within geometry B")?;
            Ok((geom, logs, anomalous_bool))
        });

        let geom_c_handle = s.spawn(|_| -> anyhow::Result<_> {
            let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                &mut geom_c,
                step_deg,
                range_deg,
                smooth,
                bruteforce,
                sample_size,
            )
            .context("Failed to align frames within geometry C")?;
            Ok((geom, logs, anomalous_bool))
        });

        let geom_d_handle = s.spawn(|_| -> anyhow::Result<_> {
            let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                &mut geom_d,
                step_deg,
                range_deg,
                smooth,
                bruteforce,
                sample_size,
            )
            .context("Failed to align frames within geometry D")?;
            Ok((geom, logs, anomalous_bool))
        });

        let (geom_a, logs_a, bool_a) = geom_a_handle.join().unwrap()?;
        let (geom_b, logs_b, bool_b) = geom_b_handle.join().unwrap()?;
        let (geom_c, logs_c, bool_c) = geom_c_handle.join().unwrap()?;
        let (geom_d, logs_d, bool_d) = geom_d_handle.join().unwrap()?;

        Ok((
            geom_a, geom_b, geom_c, geom_d, logs_a, logs_b, logs_c, logs_d, bool_a, bool_b, bool_c,
            bool_d,
        ))
    })
    .map_err(|e| anyhow!("Thread execution failed: {e:?}"))??;

    // First parallel batch: AB and CD (independent pairs)
    let (geom_pair_ab, geom_pair_cd) = thread::scope(|s| -> Result<(GeometryPair, GeometryPair)> {
        let geompair_ab_handle = s.spawn(|_| -> anyhow::Result<_> {
            align_between::align_between_geometries(
                &mut geom_a,
                &mut geom_b,
                range_deg,
                step_deg,
                sample_size,
            )
            .context(format!(
                "Failed to align frames between geometry {} and {}",
                geom_a.label, geom_b.label
            ))
        });

        let geompair_cd_handle = s.spawn(|_| -> anyhow::Result<_> {
            align_between::align_between_geometries(
                &mut geom_c,
                &mut geom_d,
                range_deg,
                step_deg,
                sample_size,
            )
            .context(format!(
                "Failed to align frames between geometry {} and {}",
                geom_c.label, geom_d.label
            ))
        });

        let geom_pair_ab = geompair_ab_handle.join().unwrap()?;
        let geom_pair_cd = geompair_cd_handle.join().unwrap()?;

        Ok((geom_pair_ab, geom_pair_cd))
    })
    .map_err(|e| anyhow!("Thread execution failed: {e:?}"))??;

    let anomalous = bool_a || bool_b || bool_c || bool_d;

    let geom_ab_postprocessed =
        maybe_postprocess(&geom_pair_ab, TOLERANCE, anomalous, postprocessing)?;
    let geom_cd_postprocessed =
        maybe_postprocess(&geom_pair_cd, TOLERANCE, anomalous, postprocessing)?;

    let ab_label = geom_ab_postprocessed.label.clone();
    let geom_ab_final = if write_obj {
        to_object::process_case(
            &ab_label,
            geom_ab_postprocessed,
            output_path_a,
            interpolation_steps,
            watertight,
            &contour_types,
        )
        .context("process case failed for geom_ab")?
    } else {
        geom_ab_postprocessed
    };

    let cd_label = geom_cd_postprocessed.label.clone();
    let geom_cd_final = if write_obj {
        to_object::process_case(
            &cd_label,
            geom_cd_postprocessed,
            output_path_b,
            interpolation_steps,
            watertight,
            &contour_types,
        )
        .context("process case failed for geom_cd")?
    } else {
        geom_cd_postprocessed
    };

    Ok((geom_ab_final, geom_cd_final, logs_a, logs_b, logs_c, logs_d))
}

pub fn pair_processing_rs(
    labels: Vec<String>,
    image_center: (f64, f64),
    radius: f64,
    n_points: u32,
    input_path_a: Option<&str>,
    input_data_a: Option<InputData>,
    input_data_b: Option<InputData>,
    write_obj: bool,
    interpolation_steps: usize,
    contour_types: Vec<ContourType>,
    watertight: bool,
    output_path: &str,
    step_deg: f64,
    range_deg: f64,
    smooth: bool,
    bruteforce: bool,
    sample_size: usize,
    postprocessing: bool,
    master_references: Vec<Option<u32>>,
) -> Result<(GeometryPair, Vec<AlignLog>, Vec<AlignLog>)> {
    let mut geometries = preprocessing::prepare_n_geometries(
        &labels,
        image_center,
        radius,
        n_points,
        Some(
            vec![input_data_a, input_data_b]
                .into_iter()
                .flatten()
                .collect(),
        ),
        true, // not used for pair
        input_path_a.map(Path::new),
        None,
        ProcessingOptions::Pair,
        &master_references,
    )
    .context("Failed to prepare geometries for pair processing")?;

    if geometries.len() != 2 {
        return Err(anyhow!(
            "Single Pair processing requires exactly 2 geometries, got {}",
            geometries.len()
        ));
    }

    let mut geom_a = geometries.remove(0);
    let mut geom_b = geometries.remove(0);

    let (mut geom_a, mut geom_b, logs_a, logs_b, bool_a, bool_b) =
        thread::scope(|s| -> Result<AlignedGeoms2> {
            let geom_a_handle = s.spawn(|_| -> anyhow::Result<_> {
                let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                    &mut geom_a,
                    step_deg,
                    range_deg,
                    smooth,
                    bruteforce,
                    sample_size,
                )
                .context("Failed to align frames within geometry A")?;
                Ok((geom, logs, anomalous_bool))
            });

            let geom_b_handle = s.spawn(|_| -> anyhow::Result<_> {
                let (geom, logs, anomalous_bool) = align_within::align_frames_in_geometry(
                    &mut geom_b,
                    step_deg,
                    range_deg,
                    smooth,
                    bruteforce,
                    sample_size,
                )
                .context("Failed to align frames within geometry B")?;
                Ok((geom, logs, anomalous_bool))
            });

            let (geom_a, logs_a, bool_a) = geom_a_handle.join().unwrap()?;
            let (geom_b, logs_b, bool_b) = geom_b_handle.join().unwrap()?;

            Ok((geom_a, geom_b, logs_a, logs_b, bool_a, bool_b))
        })
        .map_err(|e| anyhow!("Thread execution failed: {e:?}"))??;

    let geom_pair = align_between::align_between_geometries(
        &mut geom_a,
        &mut geom_b,
        range_deg,
        step_deg,
        sample_size,
    )
    .context(format!(
        "Failed to align frames between geometry {} and {}",
        geom_a.label, geom_b.label
    ))
    .context("Failed to align geom_a and geom_b")?;

    let anomalous = bool_a || bool_b;

    let geom_pair_postprocessed =
        maybe_postprocess(&geom_pair, TOLERANCE, anomalous, postprocessing)?;

    let pair_label = geom_pair_postprocessed.label.clone();
    let geom_pair_final = if write_obj {
        to_object::process_case(
            &pair_label,
            geom_pair_postprocessed,
            output_path,
            interpolation_steps,
            watertight,
            &contour_types,
        )
        .context("process case failed for geom_ab")?
    } else {
        geom_pair_postprocessed
    };

    Ok((geom_pair_final, logs_a, logs_b))
}

pub fn single_processing_rs(
    labels: Vec<String>,
    image_center: (f64, f64),
    radius: f64,
    n_points: u32,
    input_path_a: Option<&str>,
    input_data_a: Option<InputData>,
    diastole: bool,
    write_obj: bool,
    watertight: bool,
    contour_types: Vec<ContourType>,
    output_path: &str,
    step_deg: f64,
    range_deg: f64,
    smooth: bool,
    bruteforce: bool,
    sample_size: usize,
    master_references: Vec<Option<u32>>,
) -> Result<(Geometry, Vec<AlignLog>)> {
    let mut geom = preprocessing::prepare_n_geometries(
        &labels,
        image_center,
        radius,
        n_points,
        Some(vec![input_data_a].into_iter().flatten().collect()),
        diastole,
        input_path_a.map(Path::new),
        None,
        ProcessingOptions::Single,
        &master_references,
    )
    .context("Failed to prepare geometry for single processing")?;

    if geom.len() != 1 {
        return Err(anyhow!(
            "Single processing requires exactly 1 geometry, got {}",
            geom.len()
        ));
    }

    let (geom, logs, _) = align_within::align_frames_in_geometry(
        &mut geom[0],
        step_deg,
        range_deg,
        smooth,
        bruteforce,
        sample_size,
    )
    .context("Failed to align frames within geometry")?;

    // TODO: postprocessing geometry (resample)

    if write_obj {
        // Create output directory
        std::fs::create_dir_all(output_path)?;

        // Write each contour type to OBJ
        for contour_type in &contour_types {
            let contours = extract_contours_by_type(&geom, *contour_type);

            if contours.is_empty() {
                eprintln!("Warning: No contours found for type {contour_type:?}, skipping");
                continue;
            }

            let type_name = get_contour_type_name(*contour_type);
            let obj_filename = format!("{}_{}.obj", type_name, geom.label);
            let mtl_filename = format!("{}_{}.mtl", type_name, geom.label);
            let obj_path = Path::new(output_path).join(&obj_filename);
            let mtl_path = Path::new(output_path).join(&mtl_filename);

            // Create appropriate MTL file based on contour type
            create_mtl_for_contour_type(*contour_type, &mtl_path, &obj_filename)?;

            // Write OBJ without UV coordinates
            output::write_obj_mesh_without_uv(
                &contours,
                obj_path.to_str().unwrap(),
                mtl_path.to_str().unwrap(),
                watertight,
            )
            .context(format!("Failed to write OBJ for {type_name}"))?;
        }

        println!(
            "Successfully wrote OBJ files for geometry {} to {}",
            geom.label, output_path
        );
    }

    Ok((geom, logs))
}

pub use crate::intravascular::processing::process_utils::{
    extract_contours_by_type, get_contour_type_name,
};

/// Helper function to create appropriate MTL file for each contour type
pub fn create_mtl_for_contour_type(
    contour_type: ContourType,
    mtl_path: &Path,
    _obj_filename: &str,
) -> anyhow::Result<()> {
    let mut mtl_file = File::create(mtl_path)?;

    match contour_type {
        ContourType::Lumen | ContourType::Eem => {
            // For lumen and EEM: white material (displacement-like)
            writeln!(
                mtl_file,
                "newmtl material\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0"
            )?;
        }
        ContourType::Catheter => {
            // For catheter: black material
            writeln!(
                mtl_file,
                "newmtl material\nKa 0.0 0.0 0.0\nKd 0.0 0.0 0.0\nKs 0.0 0.0 0.0"
            )?;
        }
        ContourType::Wall => {
            // For wall: semi-transparent material
            writeln!(
                mtl_file,
                "newmtl material\nKa 0.5 0.5 0.5\nKd 0.5 0.5 0.5\nKs 0.0 0.0 0.0\nd 0.7"
            )?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod entry_tests {
    use super::*;
    use crate::intravascular::utils::test_utils::dummy_geometry_custom;
    use crate::types::native::ContourPoint;
    use approx::assert_relative_eq;

    /// `n` frames 1 mm apart with a reference on every frame in `refs`.
    fn geometry(label: &str, n: usize, refs: &[u32]) -> Geometry {
        let mut geom = dummy_geometry_custom(1.0, n);
        geom.label = label.to_string();
        for (i, frame) in geom.frames.iter_mut().enumerate() {
            frame.reference_point = refs.contains(&(i as u32)).then_some(ContourPoint {
                frame_index: i as u32,
                point_index: 0,
                x: 3.0,
                y: 1.0,
                z: frame.centroid.2,
                aortic: false,
            });
        }
        geom
    }

    #[test]
    fn test_realign_pair_moves_b_onto_the_new_masters() -> Result<()> {
        let mut geom_a = geometry("a", 6, &[1, 4]);
        let mut geom_b = geometry("b", 6, &[1, 4]);
        geom_b.translate_geometry((0.3, -0.2, 0.0));
        let pair = align_between::align_between_geometries(&mut geom_a, &mut geom_b, 30.0, 1.0, 6)?;
        assert_eq!(pair.overlap()?, (0..6, 0..6));

        // A keeps its master on frame 1, B switches to frame 4
        let realigned = realign_pair_rs(&pair, None, Some(4), 30.0, 1.0, 6, false)?;

        assert_eq!(realigned.label, pair.label);
        assert_eq!(realigned.geom_a.frames.len(), 6);
        assert_eq!(realigned.geom_b.frames.len(), 6, "no frame is trimmed");
        let ca = realigned.geom_a.frames[1].centroid;
        let cb = realigned.geom_b.frames[4].centroid;
        assert_relative_eq!(ca.0, cb.0, epsilon = 1e-6);
        assert_relative_eq!(ca.1, cb.1, epsilon = 1e-6);
        assert_relative_eq!(ca.2, cb.2, epsilon = 1e-6);
        assert_eq!(realigned.overlap()?, (0..3, 3..6));

        // with postprocessing the pair is resampled, still nothing is trimmed
        let resampled = realign_pair_rs(&pair, None, Some(4), 30.0, 1.0, 6, true)?;
        assert_eq!(resampled.geom_b.frames.len(), 6);
        assert_eq!(resampled.overlap()?, (0..3, 3..6));

        assert!(realign_pair_rs(&pair, Some(2), None, 30.0, 1.0, 6, false).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod full_processing_tests {
    use super::full_processing_rs;
    use crate::intravascular::io::input::InputData;
    use crate::types::native::contour::ContourType;
    use std::collections::HashMap;

    const REST: &str = "data/fixtures/ivus_rest";
    const STRESS: &str = "data/fixtures/ivus_stress";

    const LABELS: [&str; 4] = ["rest_dia", "rest_sys", "stress_dia", "stress_sys"];

    fn lumen_only() -> Vec<ContourType> {
        vec![ContourType::Lumen]
    }

    fn fast_full(
        labels: Vec<String>,
        input_path_a: Option<&str>,
        input_path_b: Option<&str>,
        input_data: [Option<InputData>; 4],
    ) -> anyhow::Result<(String, String, String, String)> {
        let [a, b, c, d] = input_data;
        let (ab, cd, ac, bd, ..) = full_processing_rs(
            labels,
            (4.5, 4.5),
            0.5,
            20,
            input_path_a,
            input_path_b,
            a,
            b,
            c,
            d,
            false,
            0,
            lumen_only(),
            true,
            "output/rest",
            "output/stress",
            "output/diastole",
            "output/systole",
            90.0,
            90.0,
            false,
            false,
            20,
            false,
            Vec::new(),
        )?;
        Ok((ab.label, cd.label, ac.label, bd.label))
    }

    fn build_input(dir: &str, diastole: bool, label: &str) -> InputData {
        let mut names: HashMap<ContourType, &str> = HashMap::new();
        names.insert(ContourType::Lumen, "lumen");
        InputData::process_directory(dir, names, diastole, label).unwrap()
    }

    #[test]
    fn test_file_full_labels() {
        let labels = LABELS.iter().map(|s| s.to_string()).collect();
        let (ab, cd, ac, bd) =
            fast_full(labels, Some(REST), Some(STRESS), [None, None, None, None]).unwrap();

        assert_eq!(ab, "rest_dia - rest_sys");
        assert_eq!(cd, "stress_dia - stress_sys");
        assert_eq!(ac, "rest_dia - stress_dia");
        assert_eq!(bd, "rest_sys - stress_sys");
    }

    #[test]
    fn test_array_full_labels() {
        let input_a = build_input(REST, true, "rest_dia");
        let input_b = build_input(REST, false, "rest_sys");
        let input_c = build_input(STRESS, true, "stress_dia");
        let input_d = build_input(STRESS, false, "stress_sys");

        let (ab, cd, ac, bd) = fast_full(
            vec![],
            None,
            None,
            [Some(input_a), Some(input_b), Some(input_c), Some(input_d)],
        )
        .unwrap();

        assert_eq!(ab, "rest_dia - rest_sys");
        assert_eq!(cd, "stress_dia - stress_sys");
        assert_eq!(ac, "rest_dia - stress_dia");
        assert_eq!(bd, "rest_sys - stress_sys");
    }

    #[test]
    fn test_file_and_array_full_same_labels() {
        let labels = LABELS.iter().map(|s| s.to_string()).collect();
        let (file_ab, file_cd, file_ac, file_bd) =
            fast_full(labels, Some(REST), Some(STRESS), [None, None, None, None]).unwrap();

        let input_a = build_input(REST, true, "rest_dia");
        let input_b = build_input(REST, false, "rest_sys");
        let input_c = build_input(STRESS, true, "stress_dia");
        let input_d = build_input(STRESS, false, "stress_sys");

        let (arr_ab, arr_cd, arr_ac, arr_bd) = fast_full(
            vec![],
            None,
            None,
            [Some(input_a), Some(input_b), Some(input_c), Some(input_d)],
        )
        .unwrap();

        assert_eq!(file_ab, arr_ab);
        assert_eq!(file_cd, arr_cd);
        assert_eq!(file_ac, arr_ac);
        assert_eq!(file_bd, arr_bd);
    }
}
