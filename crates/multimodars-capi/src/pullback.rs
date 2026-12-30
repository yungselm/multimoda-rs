//! The pullback: loading its frames, reading them, and aligning them to a centerline.

use crate::arrays::{point, put, string_out, tuples, MmInts, MmPoints};
use crate::centerline::MmCenterline;
use crate::{
    boxed, expect_output, failed, frame_number, guard, handle, handle_mut, index, invalid,
    optional_text, release, slice, text, Failure, Outcome,
};
use multimodars::converters::{input_contours_from_rows, Table};
use multimodars::intravascular::centerline_align::{align_combined_rs, align_manual_rs};
use multimodars::intravascular::entry::{
    pair_processing_rs, realign_pair_rs, single_processing_rs,
};
use multimodars::intravascular::io::input::InputData;
use multimodars::types::native::{Contour, ContourType, Geometry, GeometryPair};
use std::ffi::c_char;

/// The frames of one pullback.
pub struct MmGeometry(pub(crate) Geometry);

/// Two pullbacks of the same vessel, in Python usually diastole (`geom_a`) and systole
/// (`geom_b`).
pub struct MmGeometryPair(pub(crate) GeometryPair);

fn geometry_out(geometry: Geometry) -> *mut MmGeometry {
    boxed(MmGeometry(geometry))
}

fn pair_out(pair: GeometryPair) -> *mut MmGeometryPair {
    boxed(MmGeometryPair(pair))
}

fn anyhow_failed<T>(error: impl std::fmt::Debug + std::fmt::Display) -> Result<T, Failure> {
    failed(format!("{error:#}"))
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// How the frames of a pullback are aligned to each other when it is loaded.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MmPullbackSettings {
    pub step_rotation_deg: f64,
    pub range_rotation_deg: f64,
    pub sample_size: usize,
    pub image_center: [f64; 2],
    /// Of the catheter, in mm.
    pub radius: f64,
    /// Points of the catheter contour.
    pub n_points: u32,
    pub bruteforce: i32,
    pub smooth: i32,
    /// Only for a pair: whether its two geometries are resampled to each other.
    pub postprocessing: i32,
}

const DEFAULT_PULLBACK_SETTINGS: MmPullbackSettings = MmPullbackSettings {
    step_rotation_deg: 0.5,
    range_rotation_deg: 90.0,
    sample_size: 200,
    image_center: [4.5, 4.5],
    radius: 0.5,
    n_points: 20,
    bruteforce: 0,
    smooth: 1,
    postprocessing: 1,
};

/// The settings `from_file_single` has in Python when none are given. `from_file_singlepair`
/// has a `sample_size` of 500 there.
#[no_mangle]
pub unsafe extern "C" fn mm_pullback_settings_init(settings: *mut MmPullbackSettings) {
    if !settings.is_null() {
        put(settings, DEFAULT_PULLBACK_SETTINGS);
    }
}

unsafe fn pullback_settings(settings: *const MmPullbackSettings) -> MmPullbackSettings {
    settings
        .as_ref()
        .copied()
        .unwrap_or(DEFAULT_PULLBACK_SETTINGS)
}

/// `from_file_single`: loads one phase of the pullback in a folder (diastole if `diastole`
/// is not 0) and aligns its frames to each other. `label` may be null for the name of the
/// folder. `master_reference` is the frame of the reference point the pullback is aligned
/// by, negative for the most proximal one. No OBJ files are written.
#[no_mangle]
pub unsafe extern "C" fn mm_from_file_single(
    input_path: *const c_char,
    label: *const c_char,
    diastole: i32,
    settings: *const MmPullbackSettings,
    master_reference: i64,
    out: *mut *mut MmGeometry,
) -> i32 {
    guard(|| {
        let input_path = text(input_path, "input_path")?;
        let labels: Vec<String> = optional_text(label, "label")?
            .map(str::to_string)
            .into_iter()
            .collect();
        let settings = pullback_settings(settings);
        let master = frame_number(master_reference, "master_reference")?;
        expect_output(out, "out")?;
        let loaded = single_processing_rs(
            labels,
            (settings.image_center[0], settings.image_center[1]),
            settings.radius,
            settings.n_points,
            Some(input_path),
            None,
            diastole != 0,
            false,
            true,
            Vec::new(),
            "",
            settings.step_rotation_deg,
            settings.range_rotation_deg,
            settings.smooth != 0,
            settings.bruteforce != 0,
            settings.sample_size,
            master.map(|frame| vec![Some(frame)]).unwrap_or_default(),
        );
        match loaded {
            Ok((geometry, _)) => put(out, geometry_out(geometry)),
            Err(error) => return anyhow_failed(error),
        }
        Ok(())
    })
}

/// `from_file_singlepair`: loads diastole and systole of the pullback in a folder, aligns
/// the frames of each and the two to each other. The labels may both be null for the name
/// of the folder. The master references are as for [`mm_from_file_single`], one per phase.
#[no_mangle]
pub unsafe extern "C" fn mm_from_file_singlepair(
    input_path: *const c_char,
    label_a: *const c_char,
    label_b: *const c_char,
    settings: *const MmPullbackSettings,
    master_reference_a: i64,
    master_reference_b: i64,
    out: *mut *mut MmGeometryPair,
) -> i32 {
    guard(|| {
        let input_path = text(input_path, "input_path")?;
        let labels = match (
            optional_text(label_a, "label_a")?,
            optional_text(label_b, "label_b")?,
        ) {
            (Some(a), Some(b)) => vec![a.to_string(), b.to_string()],
            (None, None) => Vec::new(),
            _ => return invalid("give both labels or none"),
        };
        let settings = pullback_settings(settings);
        let master_a = frame_number(master_reference_a, "master_reference_a")?;
        let master_b = frame_number(master_reference_b, "master_reference_b")?;
        let masters = if master_a.is_some() || master_b.is_some() {
            vec![master_a, master_b]
        } else {
            Vec::new()
        };
        expect_output(out, "out")?;
        let loaded = pair_processing_rs(
            labels,
            (settings.image_center[0], settings.image_center[1]),
            settings.radius,
            settings.n_points,
            Some(input_path),
            None,
            None,
            false,
            0,
            Vec::new(),
            true,
            "",
            settings.step_rotation_deg,
            settings.range_rotation_deg,
            settings.smooth != 0,
            settings.bruteforce != 0,
            settings.sample_size,
            settings.postprocessing != 0,
            masters,
        );
        match loaded {
            Ok((pair, _, _)) => put(out, pair_out(pair)),
            Err(error) => return anyhow_failed(error),
        }
        Ok(())
    })
}

/// Rows of four numbers, `[frame, x, y, z]`.
unsafe fn rows(data: *const f64, count: usize, what: &str) -> Result<Table, Failure> {
    let rows = slice(data.cast::<[f64; 4]>(), count, what)?;
    Ok(Table::from_rows(rows))
}

/// `numpy_to_inputdata` and `from_array_single` in one: a pullback from the points of its
/// contours and aligns its frames to each other. `lumen`, `eem` and `reference_points` are
/// rows of four numbers, `[frame, x, y, z]`; the rows of a frame are one contour in their
/// order. There may be no EEM rows. `label` may be null.
#[no_mangle]
pub unsafe extern "C" fn mm_from_array_single(
    lumen: *const f64,
    lumen_count: usize,
    eem: *const f64,
    eem_count: usize,
    reference_points: *const f64,
    reference_point_count: usize,
    label: *const c_char,
    settings: *const MmPullbackSettings,
    master_reference: i64,
    out: *mut *mut MmGeometry,
) -> i32 {
    guard(|| {
        let lumen = rows(lumen, lumen_count, "lumen")?;
        let eem = rows(eem, eem_count, "eem")?;
        let reference = rows(reference_points, reference_point_count, "reference_points")?;
        let label = optional_text(label, "label")?.unwrap_or("").to_string();
        let settings = pullback_settings(settings);
        let master = frame_number(master_reference, "master_reference")?;
        expect_output(out, "out")?;

        let contours = match input_contours_from_rows(&lumen, &eem, &reference) {
            Ok(contours) => contours,
            Err(error) => return failed(error),
        };
        let flat = |contours: Vec<Contour>| -> Vec<_> {
            contours
                .into_iter()
                .flat_map(|contour| contour.points)
                .collect()
        };
        let input = InputData::new(
            flat(contours.lumen),
            contours.eem.map(flat),
            None,
            contours.reference_points,
            master,
            true,
            label,
            Vec::new(),
        );
        let input = match input {
            Ok(input) => input,
            Err(error) => return anyhow_failed(error),
        };
        let loaded = single_processing_rs(
            Vec::new(),
            (settings.image_center[0], settings.image_center[1]),
            settings.radius,
            settings.n_points,
            None,
            Some(input),
            true,
            false,
            true,
            Vec::new(),
            "",
            settings.step_rotation_deg,
            settings.range_rotation_deg,
            settings.smooth != 0,
            settings.bruteforce != 0,
            settings.sample_size,
            Vec::new(),
        );
        match loaded {
            Ok((geometry, _)) => put(out, geometry_out(geometry)),
            Err(error) => return anyhow_failed(error),
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Handles
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn mm_geometry_clone(
    geometry: *const MmGeometry,
    out: *mut *mut MmGeometry,
) -> i32 {
    guard(|| {
        let geometry = handle(geometry, "geometry")?;
        expect_output(out, "out")?;
        put(out, geometry_out(geometry.0.clone()));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_geometry_free(geometry: *mut MmGeometry) {
    release(geometry);
}

#[no_mangle]
pub unsafe extern "C" fn mm_geometry_pair_clone(
    pair: *const MmGeometryPair,
    out: *mut *mut MmGeometryPair,
) -> i32 {
    guard(|| {
        let pair = handle(pair, "pair")?;
        expect_output(out, "out")?;
        put(out, pair_out(pair.0.clone()));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_geometry_pair_free(pair: *mut MmGeometryPair) {
    release(pair);
}

/// `GeometryPair.geom_a`: a copy of the first geometry of the pair.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_pair_geom_a(
    pair: *const MmGeometryPair,
    out: *mut *mut MmGeometry,
) -> i32 {
    guard(|| {
        let pair = handle(pair, "pair")?;
        expect_output(out, "out")?;
        put(out, geometry_out(pair.0.geom_a.clone()));
        Ok(())
    })
}

/// `GeometryPair.geom_b`: a copy of the second geometry of the pair.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_pair_geom_b(
    pair: *const MmGeometryPair,
    out: *mut *mut MmGeometry,
) -> i32 {
    guard(|| {
        let pair = handle(pair, "pair")?;
        expect_output(out, "out")?;
        put(out, geometry_out(pair.0.geom_b.clone()));
        Ok(())
    })
}

/// `GeometryPair.geom_a = geometry`: puts a copy of the geometry in the place of the first of
/// the pair, in place. Nothing is aligned again.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_pair_set_geom_a(
    pair: *mut MmGeometryPair,
    geometry: *const MmGeometry,
) -> i32 {
    guard(|| {
        let geometry = handle(geometry, "geometry")?.0.clone();
        handle_mut(pair, "pair")?.0.geom_a = geometry;
        Ok(())
    })
}

/// `GeometryPair.geom_b = geometry`: the same for the second geometry of the pair.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_pair_set_geom_b(
    pair: *mut MmGeometryPair,
    geometry: *const MmGeometry,
) -> i32 {
    guard(|| {
        let geometry = handle(geometry, "geometry")?.0.clone();
        handle_mut(pair, "pair")?.0.geom_b = geometry;
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Master references
// ---------------------------------------------------------------------------

/// `Geometry.master_reference`: the frame of the reference point that places the pullback,
/// -1 if it is the most proximal one.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_master_reference(
    geometry: *const MmGeometry,
    out: *mut i64,
) -> i32 {
    guard(|| {
        let geometry = handle(geometry, "geometry")?;
        expect_output(out, "out")?;
        put(out, geometry.0.master_reference.map_or(-1, i64::from));
        Ok(())
    })
}

/// Sets `Geometry.master_reference`, in place. A negative frame is none: the most proximal
/// reference point. Fails if the frame has no reference point.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_set_master_reference(
    geometry: *mut MmGeometry,
    frame: i64,
) -> i32 {
    guard(|| {
        let geometry = handle_mut(geometry, "geometry")?;
        match frame_number(frame, "frame")? {
            Some(frame) => match geometry.0.set_master_reference(frame) {
                Ok(()) => {}
                Err(error) => return anyhow_failed(error),
            },
            None => geometry.0.master_reference = None,
        }
        Ok(())
    })
}

/// `Geometry.reference_frames`: the frames that have a reference point, in frame order.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_reference_frames(
    geometry: *const MmGeometry,
    out: *mut MmInts,
) -> i32 {
    guard(|| {
        let geometry = handle(geometry, "geometry")?;
        expect_output(out, "out")?;
        let frames = geometry.0.reference_frames();
        put(out, MmInts::new(frames.into_iter().map(|f| f as usize)));
        Ok(())
    })
}

/// `GeometryPair.set_master_references`: sets the master references of a pair and aligns
/// its two geometries to each other again around them, in place. A negative frame keeps
/// the one a geometry has. To be done before the pair is aligned to a centerline. In
/// Python `range_rotation_deg` is 90, `step_rotation_deg` 0.5, `sample_size` 500 and
/// `postprocessing` true.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_pair_set_master_references(
    pair: *mut MmGeometryPair,
    master_a: i64,
    master_b: i64,
    range_rotation_deg: f64,
    step_rotation_deg: f64,
    sample_size: usize,
    postprocessing: i32,
) -> i32 {
    guard(|| {
        let pair = handle_mut(pair, "pair")?;
        let master_a = frame_number(master_a, "master_a")?;
        let master_b = frame_number(master_b, "master_b")?;
        let realigned = realign_pair_rs(
            &pair.0,
            master_a,
            master_b,
            range_rotation_deg,
            step_rotation_deg,
            sample_size,
            postprocessing != 0,
        );
        match realigned {
            Ok(realigned) => pair.0 = realigned,
            Err(error) => return anyhow_failed(error),
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------

/// One frame of a pullback.
#[repr(C)]
pub struct MmFrame {
    /// Its number in the geometry.
    pub id: u32,
    /// Its number in the recording.
    pub original_frame: u32,
    pub centroid: [f64; 3],
    /// 1 if the frame has a reference point, which is then `reference_point`.
    pub has_reference_point: i32,
    pub reference_point: [f64; 3],
    /// The frame of the recording the reference point was set on.
    pub reference_frame: u32,
    pub structure_count: usize,
}

pub const MM_LUMEN: i32 = 0;
pub const MM_EEM: i32 = 1;
pub const MM_CATHETER: i32 = 2;
pub const MM_WALL: i32 = 3;

unsafe fn frame_of<'a>(
    geometry: *const MmGeometry,
    frame: usize,
) -> Result<&'a multimodars::types::native::Frame, Failure> {
    let geometry = handle(geometry, "geometry")?;
    match geometry.0.frames.get(frame) {
        Some(frame) => Ok(frame),
        None => invalid(format!("frame {frame} of {}", geometry.0.frames.len())),
    }
}

/// How many frames the pullback has. They are in the order of the pullback.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_frame_count(
    geometry: *const MmGeometry,
    out: *mut usize,
) -> i32 {
    guard(|| {
        let geometry = handle(geometry, "geometry")?;
        expect_output(out, "out")?;
        put(out, geometry.0.frames.len());
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_geometry_frame(
    geometry: *const MmGeometry,
    frame: usize,
    out: *mut MmFrame,
) -> i32 {
    guard(|| {
        let frame = frame_of(geometry, frame)?;
        expect_output(out, "out")?;
        let (x, y, z) = frame.centroid;
        let reference = frame.reference_point.as_ref();
        put(
            out,
            MmFrame {
                id: frame.id,
                original_frame: frame.lumen.original_frame,
                centroid: [x, y, z],
                has_reference_point: i32::from(reference.is_some()),
                reference_point: reference.map_or([0.0; 3], |p| [p.x, p.y, p.z]),
                reference_frame: reference.map_or(0, |p| p.frame_index),
                structure_count: frame.structures.len(),
            },
        );
        Ok(())
    })
}

/// The points of a contour of a frame: `MM_LUMEN`, `MM_EEM`, `MM_CATHETER` or `MM_WALL`.
/// None if the frame has no such contour.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_frame_contour(
    geometry: *const MmGeometry,
    frame: usize,
    kind: i32,
    out: *mut MmPoints,
) -> i32 {
    guard(|| {
        let frame = frame_of(geometry, frame)?;
        let contour = match kind {
            MM_LUMEN => Some(&frame.lumen),
            MM_EEM => frame.extras.get(&ContourType::Eem),
            MM_CATHETER => frame.extras.get(&ContourType::Catheter),
            MM_WALL => frame.extras.get(&ContourType::Wall),
            other => {
                return invalid(format!(
                    "kind must be MM_LUMEN, MM_EEM, MM_CATHETER or MM_WALL, got {other}"
                ))
            }
        };
        expect_output(out, "out")?;
        let points = contour.into_iter().flat_map(|contour| &contour.points);
        put(out, MmPoints::new(points.map(|p| [p.x, p.y, p.z])));
        Ok(())
    })
}

/// A structure drawn on a frame: what it is (`"calcification"`, `"sidebranch"`, ..., freed
/// with `mm_string_free`), whether its outline is closed, and its points.
#[no_mangle]
pub unsafe extern "C" fn mm_geometry_frame_structure(
    geometry: *const MmGeometry,
    frame: usize,
    structure: usize,
    out_kind: *mut *mut c_char,
    out_closed: *mut i32,
    out_points: *mut MmPoints,
) -> i32 {
    guard(|| {
        let frame = frame_of(geometry, frame)?;
        let Some(found) = frame.structures.get(structure) else {
            return invalid(format!(
                "structure {structure} of {}",
                frame.structures.len()
            ));
        };
        expect_output(out_kind, "out_kind")?;
        expect_output(out_closed, "out_closed")?;
        expect_output(out_points, "out_points")?;
        put(out_kind, string_out(found.kind.name()));
        put(out_closed, i32::from(found.closed));
        put(
            out_points,
            MmPoints::new(found.points.iter().map(|p| [p.x, p.y, p.z])),
        );
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Alignment to a centerline
// ---------------------------------------------------------------------------

/// What both kinds of pullback are aligned with.
struct Combined {
    main_ref_pt: (f64, f64, f64),
    counterclockwise_ref_pt: (f64, f64, f64),
    clockwise_ref_pt: (f64, f64, f64),
    points: Vec<(f64, f64, f64)>,
    angle_step_deg: f64,
    angle_range_deg: f64,
    index_range: usize,
    align_wall_anomalous: bool,
}

unsafe fn combined(
    main_ref_pt: *const f64,
    counterclockwise_ref_pt: *const f64,
    clockwise_ref_pt: *const f64,
    points: *const f64,
    point_count: usize,
    angle_step_deg: f64,
    angle_range_deg: f64,
    index_range: i64,
    align_wall_anomalous: i32,
) -> Result<Combined, Failure> {
    Ok(Combined {
        main_ref_pt: point(main_ref_pt, "main_ref_pt")?,
        counterclockwise_ref_pt: point(counterclockwise_ref_pt, "counterclockwise_ref_pt")?,
        clockwise_ref_pt: point(clockwise_ref_pt, "clockwise_ref_pt")?,
        points: tuples(points, point_count, "points")?,
        angle_step_deg,
        angle_range_deg,
        index_range: index(index_range, "index_range")?,
        align_wall_anomalous: align_wall_anomalous != 0,
    })
}

impl Combined {
    fn align<T>(&self, centerline: &MmCenterline, target: T) -> Result<(T, f64, f64), Failure>
    where
        T: multimodars::intravascular::centerline_align::align::Processable,
    {
        let aligned = align_combined_rs(
            centerline.0.clone(),
            target,
            self.main_ref_pt,
            self.counterclockwise_ref_pt,
            self.clockwise_ref_pt,
            &self.points,
            self.angle_step_deg.to_radians(),
            self.angle_range_deg.to_radians(),
            self.index_range,
            false,
            true,
            0,
            "",
            Vec::new(),
            "None",
            self.align_wall_anomalous,
        );
        match aligned {
            Ok((target, spacing_mm, rotation)) => Ok((target, spacing_mm, rotation.to_degrees())),
            Err(error) => failed(error),
        }
    }
}

unsafe fn put_alignment(
    out_spacing_mm: *mut f64,
    out_rotation_deg: *mut f64,
    spacing_mm: f64,
    rotation_deg: f64,
) -> Outcome {
    // Both may be left out.
    if !out_spacing_mm.is_null() {
        put(out_spacing_mm, spacing_mm);
    }
    if !out_rotation_deg.is_null() {
        put(out_rotation_deg, rotation_deg);
    }
    Ok(())
}

/// `align_combined` for one pullback: places its frames along `centerline` (one branch,
/// see `mm_centerline_get_branch`), the frame of the master reference at `main_ref_pt`,
/// and turns them until they fit the surface `points` of the vessel best. The three
/// reference points are those of the tree (see `MmReferenceTriplet`). In Python
/// `angle_step_deg` is 1, `angle_range_deg` 15 and `index_range` 2.
///
/// `out_spacing_mm` (the distance between the frames) and `out_rotation_deg` (by how much
/// the pullback was turned) may be null. No OBJ files are written.
#[no_mangle]
pub unsafe extern "C" fn mm_align_combined(
    centerline: *const MmCenterline,
    geometry: *const MmGeometry,
    main_ref_pt: *const f64,
    counterclockwise_ref_pt: *const f64,
    clockwise_ref_pt: *const f64,
    points: *const f64,
    point_count: usize,
    angle_step_deg: f64,
    angle_range_deg: f64,
    index_range: i64,
    align_wall_anomalous: i32,
    out: *mut *mut MmGeometry,
    out_spacing_mm: *mut f64,
    out_rotation_deg: *mut f64,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        let geometry = handle(geometry, "geometry")?;
        let with = combined(
            main_ref_pt,
            counterclockwise_ref_pt,
            clockwise_ref_pt,
            points,
            point_count,
            angle_step_deg,
            angle_range_deg,
            index_range,
            align_wall_anomalous,
        )?;
        expect_output(out, "out")?;
        let (aligned, spacing_mm, rotation_deg) = with.align(centerline, geometry.0.clone())?;
        put(out, geometry_out(aligned));
        put_alignment(out_spacing_mm, out_rotation_deg, spacing_mm, rotation_deg)
    })
}

/// `align_combined` for a pair: as [`mm_align_combined`], placed by its first geometry.
#[no_mangle]
pub unsafe extern "C" fn mm_align_combined_pair(
    centerline: *const MmCenterline,
    pair: *const MmGeometryPair,
    main_ref_pt: *const f64,
    counterclockwise_ref_pt: *const f64,
    clockwise_ref_pt: *const f64,
    points: *const f64,
    point_count: usize,
    angle_step_deg: f64,
    angle_range_deg: f64,
    index_range: i64,
    align_wall_anomalous: i32,
    out: *mut *mut MmGeometryPair,
    out_spacing_mm: *mut f64,
    out_rotation_deg: *mut f64,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        let pair = handle(pair, "pair")?;
        let with = combined(
            main_ref_pt,
            counterclockwise_ref_pt,
            clockwise_ref_pt,
            points,
            point_count,
            angle_step_deg,
            angle_range_deg,
            index_range,
            align_wall_anomalous,
        )?;
        expect_output(out, "out")?;
        let (aligned, spacing_mm, rotation_deg) = with.align(centerline, pair.0.clone())?;
        put(out, pair_out(aligned));
        put_alignment(out_spacing_mm, out_rotation_deg, spacing_mm, rotation_deg)
    })
}

fn manual<T>(
    centerline: &MmCenterline,
    target: T,
    rotation_angle_deg: f64,
    ref_point: (f64, f64, f64),
    align_wall_anomalous: bool,
) -> Result<(T, f64, f64), Failure>
where
    T: multimodars::intravascular::centerline_align::align::Processable,
{
    let aligned = align_manual_rs(
        centerline.0.clone(),
        target,
        rotation_angle_deg,
        ref_point,
        false,
        true,
        0,
        "",
        Vec::new(),
        "None",
        align_wall_anomalous,
    );
    match aligned {
        Ok((target, spacing_mm, rotation)) => Ok((target, spacing_mm, rotation.to_degrees())),
        Err(error) => failed(error),
    }
}

/// `align_manual` for one pullback: places its frames along `centerline`, the frame of the
/// master reference at `ref_point`, turned by `rotation_angle_deg`. Nothing is searched.
/// The outputs are those of [`mm_align_combined`].
#[no_mangle]
pub unsafe extern "C" fn mm_align_manual(
    centerline: *const MmCenterline,
    geometry: *const MmGeometry,
    rotation_angle_deg: f64,
    ref_point: *const f64,
    align_wall_anomalous: i32,
    out: *mut *mut MmGeometry,
    out_spacing_mm: *mut f64,
    out_rotation_deg: *mut f64,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        let geometry = handle(geometry, "geometry")?;
        let ref_point = point(ref_point, "ref_point")?;
        expect_output(out, "out")?;
        let (aligned, spacing_mm, rotation_deg) = manual(
            centerline,
            geometry.0.clone(),
            rotation_angle_deg,
            ref_point,
            align_wall_anomalous != 0,
        )?;
        put(out, geometry_out(aligned));
        put_alignment(out_spacing_mm, out_rotation_deg, spacing_mm, rotation_deg)
    })
}

/// `align_manual` for a pair: as [`mm_align_manual`], placed by its first geometry.
#[no_mangle]
pub unsafe extern "C" fn mm_align_manual_pair(
    centerline: *const MmCenterline,
    pair: *const MmGeometryPair,
    rotation_angle_deg: f64,
    ref_point: *const f64,
    align_wall_anomalous: i32,
    out: *mut *mut MmGeometryPair,
    out_spacing_mm: *mut f64,
    out_rotation_deg: *mut f64,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        let pair = handle(pair, "pair")?;
        let ref_point = point(ref_point, "ref_point")?;
        expect_output(out, "out")?;
        let (aligned, spacing_mm, rotation_deg) = manual(
            centerline,
            pair.0.clone(),
            rotation_angle_deg,
            ref_point,
            align_wall_anomalous != 0,
        )?;
        put(out, pair_out(aligned));
        put_alignment(out_spacing_mm, out_rotation_deg, spacing_mm, rotation_deg)
    })
}
