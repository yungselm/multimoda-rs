//! Centerlines: reading, preparing, and the branches of one.

use crate::arrays::{points, put, string_out, MmInts, MmPoints};
use crate::{
    boxed, expect_output, failed, guard, handle, index, optional, release, text, Messages,
};
use multimodars::ccta::centerline_prep::{self, PrepareSettings};
use multimodars::intravascular::io::output::write_centerline_vtp;
use multimodars::types::native::Centerline;
use std::ffi::c_char;
use std::path::Path;

/// A centerline with its branches, branch 0 being the main vessel.
pub struct MmCenterline(pub(crate) Centerline);

pub(crate) fn centerline_out(centerline: Centerline) -> *mut MmCenterline {
    boxed(MmCenterline(centerline))
}

/// How [`mm_prepare_centerline`] prepares a centerline.
#[repr(C)]
pub struct MmPrepareSettings {
    /// Arc length between the points after resampling, in mm. 0 or less keeps the points.
    pub spacing_mm: f64,
    pub branch_spacing_tolerance: f64,
    /// Arc length cut off the start of branch 0, in mm.
    pub rm_start_mm: f64,
    /// Half-width of the Gaussian smoothing kernel in points. 0 does not smooth.
    pub smooth_sigma: f64,
}

/// The settings `prepare_centerline` has in Python when none are given.
#[no_mangle]
pub unsafe extern "C" fn mm_prepare_settings_init(settings: *mut MmPrepareSettings) {
    if settings.is_null() {
        return;
    }
    let defaults = PrepareSettings::default();
    put(
        settings,
        MmPrepareSettings {
            spacing_mm: defaults.spacing_mm.unwrap_or(0.0),
            branch_spacing_tolerance: defaults.branch_spacing_tolerance,
            rm_start_mm: defaults.rm_start_mm,
            smooth_sigma: defaults.smooth_sigma,
        },
    );
}

/// `load_centerline`: reads a `.vtp` file with its branches, any other file as text with one
/// point `x,y,z` per line. `name` is what the messages call it ("Aorta", "RCA", "LCA").
#[no_mangle]
pub unsafe extern "C" fn mm_load_centerline(
    path: *const c_char,
    name: *const c_char,
    out: *mut *mut MmCenterline,
) -> i32 {
    guard(|| {
        let path = text(path, "path")?;
        let name = text(name, "name")?;
        expect_output(out, "out")?;
        match centerline_prep::load_centerline(Path::new(path), name, &mut Messages) {
            Ok(centerline) => put(out, centerline_out(centerline)),
            Err(error) => return failed(error),
        }
        Ok(())
    })
}

/// `numpy_to_centerline`: a centerline of one branch through `count` points, three numbers
/// each. `aortic` marks its points as lying on the aortic side.
#[no_mangle]
pub unsafe extern "C" fn mm_centerline_from_points(
    data: *const f64,
    count: usize,
    aortic: i32,
    out: *mut *mut MmCenterline,
) -> i32 {
    guard(|| {
        let points = points(data, count, "points")?;
        expect_output(out, "out")?;
        put(
            out,
            centerline_out(Centerline::from_coordinates(points, aortic != 0)?),
        );
        Ok(())
    })
}

/// `write_centerline_vtp`: writes the centerline with its branches to a `.vtp` file.
#[no_mangle]
pub unsafe extern "C" fn mm_write_centerline_vtp(
    centerline: *const MmCenterline,
    path: *const c_char,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        let path = text(path, "path")?;
        match write_centerline_vtp(&centerline.0, path) {
            Ok(()) => Ok(()),
            Err(error) => failed(format!("{error:#}")),
        }
    })
}

/// `prepare_centerline`: finds the branches, cuts off the start, resamples, orients and
/// smooths. `reference` is the prepared aorta for a coronary and null for the aorta itself.
/// `settings` may be null for those of [`mm_prepare_settings_init`].
#[no_mangle]
pub unsafe extern "C" fn mm_prepare_centerline(
    centerline: *const MmCenterline,
    reference: *const MmCenterline,
    settings: *const MmPrepareSettings,
    out: *mut *mut MmCenterline,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        let reference = optional(reference).map(|reference| &reference.0);
        expect_output(out, "out")?;
        let settings = match settings.as_ref() {
            Some(given) => PrepareSettings {
                spacing_mm: (given.spacing_mm > 0.0).then_some(given.spacing_mm),
                branch_spacing_tolerance: given.branch_spacing_tolerance,
                rm_start_mm: given.rm_start_mm,
                smooth_sigma: given.smooth_sigma,
            },
            None => PrepareSettings::default(),
        };
        let prepared = centerline_prep::prepare_centerline(&centerline.0, reference, &settings);
        put(out, centerline_out(prepared));
        Ok(())
    })
}

/// A copy of the centerline.
#[no_mangle]
pub unsafe extern "C" fn mm_centerline_clone(
    centerline: *const MmCenterline,
    out: *mut *mut MmCenterline,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        expect_output(out, "out")?;
        put(out, centerline_out(centerline.0.clone()));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn mm_centerline_free(centerline: *mut MmCenterline) {
    release(centerline);
}

/// `Centerline.branch_ids`: the ids of the branches that have points, ascending.
#[no_mangle]
pub unsafe extern "C" fn mm_centerline_branch_ids(
    centerline: *const MmCenterline,
    out: *mut MmInts,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        expect_output(out, "out")?;
        let ids = centerline.0.branch_ids();
        put(out, MmInts::new(ids.into_iter().map(|id| id as usize)));
        Ok(())
    })
}

/// The points of one branch, from its start to its end. None if there is no such branch.
#[no_mangle]
pub unsafe extern "C" fn mm_centerline_branch_points(
    centerline: *const MmCenterline,
    branch_id: u32,
    out: *mut MmPoints,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        expect_output(out, "out")?;
        let range = centerline.0.branch_range(branch_id).unwrap_or_default();
        let branch = centerline.0.points[range].iter().map(|point| {
            let at = &point.contour_point;
            [at.x, at.y, at.z]
        });
        put(out, MmPoints::new(branch));
        Ok(())
    })
}

/// `Centerline.find_sharp_angles`: the points of a branch, counted from its start, where it
/// turns sharper than an angle with the cosine `cos_threshold`.
#[no_mangle]
pub unsafe extern "C" fn mm_centerline_find_sharp_angles(
    centerline: *const MmCenterline,
    branch_id: u32,
    cos_threshold: f64,
    out: *mut MmInts,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        expect_output(out, "out")?;
        // The core counts the points through all branches, this interface within the branch.
        let start = centerline
            .0
            .branch_range(branch_id)
            .map_or(0, |range| range.start);
        let sharp = centerline.0.find_sharp_angles(branch_id, cos_threshold);
        put(
            out,
            MmInts::new(sharp.into_iter().map(|point| point - start)),
        );
        Ok(())
    })
}

/// `Centerline.split_branch`: a copy with the branch split at one of its points, counted
/// from the start of the branch as `mm_centerline_find_sharp_angles` gives them. The
/// branches are numbered anew. A copy as it is if there is no such branch, or the point is
/// not between its two ends.
#[no_mangle]
pub unsafe extern "C" fn mm_centerline_split_branch(
    centerline: *const MmCenterline,
    branch_id: u32,
    point_index: i64,
    out: *mut *mut MmCenterline,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        let point_index = index(point_index, "point_index")?;
        expect_output(out, "out")?;
        let mut split = centerline.0.clone();
        if let Some(range) = split.branch_range(branch_id) {
            if point_index < range.len() {
                split.split_branch(branch_id, range.start + point_index);
            }
        }
        put(out, centerline_out(split));
        Ok(())
    })
}

/// `Centerline.merge_branches`: a copy with two branches joined into one. The branches are
/// numbered anew.
#[no_mangle]
pub unsafe extern "C" fn mm_centerline_merge_branches(
    centerline: *const MmCenterline,
    branch_id_a: u32,
    branch_id_b: u32,
    out: *mut *mut MmCenterline,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        expect_output(out, "out")?;
        let mut merged = centerline.0.clone();
        merged.merge_branches(branch_id_a, branch_id_b);
        put(out, centerline_out(merged));
        Ok(())
    })
}

/// `Centerline.get_branch`: one branch as a centerline of its own, numbered as branch 0.
/// With `with_parents` it is the way from the start of the vessel through its parent
/// branches to the end of the branch.
#[no_mangle]
pub unsafe extern "C" fn mm_centerline_get_branch(
    centerline: *const MmCenterline,
    branch_id: u32,
    with_parents: i32,
    out: *mut *mut MmCenterline,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        expect_output(out, "out")?;
        let branch = if with_parents != 0 {
            centerline.0.branch_path(branch_id)?
        } else {
            centerline.0.get_branch(branch_id)?
        };
        put(out, centerline_out(branch));
        Ok(())
    })
}

/// `str(centerline)`: `Centerline(len=288, spacing=1.00 mm, branches=4)`. Freed with
/// `mm_string_free`.
#[no_mangle]
pub unsafe extern "C" fn mm_centerline_description(
    centerline: *const MmCenterline,
    out: *mut *mut c_char,
) -> i32 {
    guard(|| {
        let centerline = handle(centerline, "centerline")?;
        expect_output(out, "out")?;
        put(out, string_out(&centerline.0.to_string()));
        Ok(())
    })
}
